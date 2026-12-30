#!/usr/bin/env python3
"""test_moe.py — kernels/moe (moe.h) on synthetic layers of the 2.8 pack's shapes, one GPU (no checkpoint needed):
384 experts × (w1, w3 [5120 → 2304], w2 [2304 → 5120]) with random trellis words at a width an expert (w1 = w3 K 2.5 /
3 / 3.5 / 4, w2 K 3 / 3.5 / 4 — plan-2.8-pe.json's mix, or --plan's layer), random fp16 suh / svh (some svh3 large: the
up clamp runs), a random bf16 router with bias / bias_vl, image rows; the drafter's MoE (128 experts top-3, K 4) too.
Layers in slots: 0 / 1 EP rank 0 / 1, 2 / 3 TP rank 0 / 1, 4 / 5 the drafter EP rank 0 / 1 (the ranks on one GPU; the
all-reduce as an fp32 add, rank order).
1. W': the kernel's decode of every (side, width) present == the CPU reference (tests/cpu/moe_ref.h), bitwise — EP whole
   matrices and TP slices
2. routing: logits dec == prefill kind == T 1 == the CPU's fixed chain (bitwise); ids / w vs the CPU rule on the
   kernel's logits (ids exact; w bitwise, libm vs CUDA expf / log1pf ulps counted); both ranks the same
3. plan: members = this rank's pairs grouped by local expert ascending, pairs ascending; items of ≤ 16 / 64
4. the experts through the raw probe (dec 24 rows and prefill 8192, EP rank 0): the up / down MMA sums vs fp64 GEMMs on
   the exact operands; xd vs the CPU epilogue on the raw sums (expf ulps counted), dq and out bitwise vs the CPU
5. the MoE output vs an fp64 reference of the official formula (the weight W_eff in the original basis, bf16 at the
   official rounding places): EP (ranks summed), TP (ranks summed), the drafter — 8 rows
6. bits: dec rows alone == batched (24), dec == prefill kind (24), prefill 8192 rows == dec, prefill 2 × 4096 == 8192,
   poisoned scratch, a repeat — EP and TP; the drafter dec 20 / prefill 20
7. ms (CUDA graph replay, L2 flushed before each; EP rank 0, TP rank 0): dec M 1 / 6 / 24 and prefill 8192 — route,
   experts (up + down), combine, all; vs the byte floor of the distinct local experts (237 GB/s) and a plain read of the
   same bytes; prefill vs the FLOP floor (103 TFLOPS); the drafter dec M 5 / 20. --routes FILE: dec M 6 / 24 also on
   real 1214 routing windows (int16 [N][6 rows][6 slots], layer 10 of the KL run)
  tools/agent.sh k1 python3 engine/tests/test_moe.py --build      (compile, no GPU lock)
  tools/agent.sh k1 --gpu python3 engine/tests/test_moe.py [--routes /work/k1-routes-L10.i16] [--plan /work/plan-2.8-pe.json]
  --no-time: checks only
  --q8: only the official precision's prompt-chunk experts (moe.h q8 = kMoeQ8Fp8U, kernels/moe/q8_pf.cuh; TP and EP
  rank 0): the w1 / w3 e4m3 operands + scale words (a UE8M0 byte a 32-block, act_quant's block) == torch's act_quant
  rule on the fp32 rotation (bitwise), the up / down F vs
  fp64 on the kernels' own operands × the e4m3 weights, the up epilogue's xd8 (bytes + s) vs torch on the raw F (expf
  ulps counted), dq == the CPU down epilogue on the raw F (bitwise); rows 0 / 4095 / 8191 alone, 2 × 4096 and a
  poisoned repeat == 8192 (bitwise); out vs A16 (rel, information); then ms prefill 8192 A16 vs q8 (experts, all)
  --patches '+a,+b': these patches on for every check (1 … 6) — a same-bits prompt patch then meets the CPU / fp64 /
  dec checks itself
  --pf-ab 'a;b;a+b': after the checks (no section 7), each arm (patches joined by +) off vs on at prompt chunk 8192
  (TP rank 0, EP rank 0): dq and out fp32 / bf16 bitwise, experts ms (graph, L2 flushed, median of 7) and the stage
  split (moe_test_stages: rot | up | down) of the base and of each arm; the base's empty up grids alone. An arm written
  '=a' is checked for bits only (8192 TP / EP; no ms, no --pf-t: an arm a log already timed)
  --route-tc: P4754 moe_route_tc (prefill rule): the logits vs fp64 (2048 rows; random rows and rows with outlier
  channels) for the base chain and the tensor-core chain in fp32 ulps of Σ|x·w|, the top-6 vs the fp64 choice and
  base vs tc (8192 rows), rows alone / 2 × 4096 == 8192 (bitwise), route ms base vs tc"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--build", action="store_true", help="build the extension only (no GPU work)")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--seed", type=int, default=1214)
ap.add_argument("--plan", default="", help="plan-2.8-pe.json: the widths of --layer's experts (else the pack's mix)")
ap.add_argument("--layer", type=int, default=10)
ap.add_argument("--routes", default="", help="real routing windows (int16 [N][6][6]) for dec M 6 / 24 ms")
ap.add_argument("--small", action="store_true", help="with --routes: also TP dec M 1 … 5 on the windows' first M rows "
                "(experts, floor, plain read; the verify widths of one sequence)")
ap.add_argument("--q", action="store_true", help="P2711 moe_dec_q only: off vs on bitwise (random routing T 7 … 49 on TP / "
                "EP / drafter slots, the raw probe, graph replays; with --routes real routing T 1 … 6, 12, 24) and experts µs "
                "off vs on on the real windows (TP rank 0)")
ap.add_argument("--qm", default="1,2,3,4,6,12,24", help="--q: the real-routing widths (rows: the first M of ⌈M / 6⌉ windows)")
ap.add_argument("--q8", action="store_true", help="the official precision (q8 Q8FU) only: its checks and prefill 8192 "
                "ms A16 vs q8")
ap.add_argument("--patches", default="", help="'+a,+b': patches on for every check")
ap.add_argument("--pf-ab", default="", help="'a;b;a+b': prompt-chunk arms off vs on (bits, ms, stages)")
ap.add_argument("--route-tc", action="store_true", help="P4754 moe_route_tc: precision vs fp64, routing, ms")
ap.add_argument("--dec", action="store_true", help="with --routes: P4900 moe_t8, P4902 moe_rot_ld and P2711 + P4904 from "
                "1 row — bits vs the base (every arm, TP / EP / drafter slots, random T 1 … 8, real routing M 1 / 2 / 4 / "
                "6, a graph replayed twice), then experts µs (real routing M 1 / 2 / 4 / 6; the drafter 5 / 20)")
ap.add_argument("--moe2", action="store_true", help="with --routes: the wave-2 decode patches P4941 moe_q_rot, P4942 "
                "moe_ef, P4943 moe_q_all, P4944 moe_q_comb (P4940 / P4945 / P4946 / P4947 retired) — bits vs the 12-29 "
                "merged defaults (TP / EP / drafter slots, random T 1 … 48, real routing M 1 … 24, poisoned, graphs "
                "replayed twice), then µs: experts on real routing M 1 … 24 (each arm), experts + combine vs the fold, the "
                "drafter T 5 / 20, the chain old vs all new T 1 … 48")
ap.add_argument("--fold2", action="store_true", help="with --moe2: P4944 moe_q_comb (combine units at the queue's end) on "
                "the current defaults — bits vs the separate combine, then the fold's µs (real routing M 1 … 24; experts + "
                "combine separate: moe2-r2-u1) and the drafter's T 20 with it (separate: moe2-r2-u3)")
ap.add_argument("--time-only", action="store_true", help="--router2 / --qt8 / --dec: their µs only (the bit checks "
                "passed in an earlier run of the same code: say which in the log)")
ap.add_argument("--pat", action="store_true", help="with --routes: the decode kernels' weight loads alone vs floors")
ap.add_argument("--router2", action="store_true", help="P4925 moe_router2: logits / ids / w / plan vs the base (TP / EP / "
                "drafter slots, T 1 … 128), route µs T 2 / 6 / 24 (drafter 5 / 20)")
ap.add_argument("--qt8", action="store_true", help="with --routes: P4904 moe_q_t8 under P2711 — bits (random T 8 … 48 "
                "on TP / EP / drafter slots, real routing M 8 / 12 / 24) and experts µs P2711 vs P2711 + P4904")
ap.add_argument("--diag-route", action="store_true", help="with --diag: also the route's router | plan alone")
ap.add_argument("--diag", action="store_true", help="with --routes: the decode kind's cost split (TP rank 0, real "
                "routing M 1 / 2 / 4 / 6, the base below P2711): rot | up | down alone vs their byte floors, the "
                "knockouts (no MMA, no decode), the test forms (transposed chain, 2 CTAs an SM: bits vs the base, µs) "
                "and the route's router | plan alone at T 1 / 6 / 24")
ap.add_argument("--ko", default="", help="'up:1,2;dn:8': the base prompt-kind up / down (TP rank 0, 8192 rows) vs its "
                "knockout forms (moe.cu PLUS_KO_LIST; a PLUS_MOE_KO build), each stage alone, alternated (ms only)")
ap.add_argument("--pf-base", default="", help="'+a,+b': with --pf-ab / --route-ab, patches on for both sides of every arm "
                "(an arm then measures itself on top of them)")
ap.add_argument("--stages-on", action="store_true", help="with --pf-ab: the stage split (rot | up | down) of each arm on")
ap.add_argument("--ab-rounds", type=int, default=3, help="with --pf-ab: alternation rounds of 7 replays each side (default 3: "
                "medians of 21)")
ap.add_argument("--route-ab", default="", help="'a;b': prompt-kind route arms (router + top-6 + plan, TP rank 0) off vs on "
                "at 8192 / 4096 rows and the --pf-t row counts: logits / ids / w / plan bitwise, ms (graph, L2 flushed, "
                "alternated, median of 21) vs the router's FMA floor")
ap.add_argument("--pf-t", default="", help="with --pf-ab: also these prompt-chunk row counts (TP rank 0, e.g. the final "
                "chunk's layers 20 … 39: 128,509,1144,1779,2414) — each arm's bits (dq, out) and experts ms off vs on, "
                "vs the weight-byte floor of the distinct experts, the all-bytes floor and the MMA floor")
a = ap.parse_args()
if a.ko:
    ext.FLAGS = ext.FLAGS + ["-DPLUS_MOE_KO"]

t0 = time.time()
m = ext.load("moe", ["src/kernels/moe/moe.cu", "src/model/patches.cc"], log=a.log)
if a.build:
    print(f"[moe] built ({time.time() - t0:.0f} s)")
    sys.exit(0)

dev = "cuda"
H, I = 5120, 2304
GBS, TFS = 237e9, 103e12  # GB10 read bandwidth, f16 MMA peak (gb10 bounds)
EMPTY = torch.empty(0, device=dev)
EMPTY_C = torch.empty(0)
fails = []


def ok(cond, what):
    print(f"[moe] {'ok  ' if cond else 'FAIL'} {what}", flush=True)
    if not cond:
        fails.append(what)


def bits_eq(x, y):
    return x.shape == y.shape and bool(torch.equal(x.contiguous().view(torch.int16 if x.element_size() == 2 else torch.int32),
                                                   y.contiguous().view(torch.int16 if y.element_size() == 2 else torch.int32)))


gen = torch.Generator(device=dev).manual_seed(a.seed)


def rnd_i16(*shape):
    return torch.randint(0, 65536, shape, dtype=torch.int32, device=dev, generator=gen).to(torch.int16)


def rnd_sv(n_rows, n, lo, hi):  # ±U(lo, hi) as fp16
    s = torch.randint(0, 2, (n_rows, n), device=dev, generator=gen).float() * 2 - 1
    return (s * (lo + (hi - lo) * torch.rand(n_rows, n, device=dev, generator=gen))).half()


# ---- the layers --------------------------------------------------------------------------------------------------
def widths(E, main):
    if not main:
        return [8] * E, [8] * E  # the drafter: K 4
    if a.plan:
        L = json.load(open(a.plan))["layers"][a.layer]
        return [int(round(2 * w)) for w in L["up"]], [int(round(2 * w)) for w in L["down"]]
    # the pack's mix (plan-2.8-pe.json widths_hist_matrices), every width present on both EP ranks
    pu, pd = torch.tensor([0.864, 0.087, 0.034, 0.015]), torch.tensor([0.805, 0.119, 0.076])
    ku = (torch.multinomial(pu, E, True, generator=torch.Generator().manual_seed(a.seed)) + 5).tolist()
    kd = (torch.multinomial(pd, E, True, generator=torch.Generator().manual_seed(a.seed + 1)) + 6).tolist()
    for r in range(2):
        for i, k in enumerate((5, 6, 7, 8)):
            ku[r * E // 2 + i] = k
        for i, k in enumerate((6, 7, 8)):
            kd[r * E // 2 + 4 + i] = k
    return ku, kd


class Layer:
    def __init__(self, E, K, main):
        self.E, self.K, self.main = E, K, main
        self.ku, self.kd = widths(E, main)
        self.T1 = [rnd_i16(H // 16, I // 16, 8 * self.ku[e]) for e in range(E)]
        self.T3 = [rnd_i16(H // 16, I // 16, 8 * self.ku[e]) for e in range(E)]
        self.T2 = [rnd_i16(I // 16, H // 16, 8 * self.kd[e]) for e in range(E)]
        self.suh1, self.suh3 = rnd_sv(E, H, 0.01, 0.03), rnd_sv(E, H, 0.01, 0.03)
        self.svh1, self.svh3 = rnd_sv(E, I, 0.5, 1.5), rnd_sv(E, I, 0.5, 9.0)
        self.suh2, self.svh2 = rnd_sv(E, I, 0.01, 0.03), rnd_sv(E, H, 0.5, 1.5)
        self.router = (torch.randn(E, H, device=dev, generator=gen) * 0.02).bfloat16()
        self.bias = (torch.rand(E, device=dev, generator=gen) * 0.2 - 0.1).contiguous()
        self.bias_vl = (torch.rand(E, device=dev, generator=gen) * 0.2 - 0.1).contiguous() if main else EMPTY
        self.slots = {}

    def put(self, slot, split, rank):
        """pack this rank's experts (EP: [E/2 r, +E/2) whole; TP: every expert's half) into a slot"""
        E, ne = self.E, self.E // 2 if split == 0 else self.E
        e0, ni, c0 = (rank * E // 2, I, 0) if split == 0 else (0, I // 2, rank * I // 2)
        t0_, tn = c0 // 16, ni // 16
        wu = sum(2 * m.q_words(ni, self.ku[e0 + le]) for le in range(ne))
        wd = sum(m.q_words(ni, self.kd[e0 + le]) for le in range(ne))
        gu = torch.empty(wu, dtype=torch.int32, device=dev)
        dd = torch.empty(wd, dtype=torch.int32, device=dev)
        eu, ed, ou, od = [], [], 0, 0
        for le in range(ne):
            e = e0 + le
            w1 = self.T1[e][:, t0_:t0_ + tn].contiguous()
            w3 = self.T3[e][:, t0_:t0_ + tn].contiguous()
            w2 = self.T2[e][t0_:t0_ + tn].contiguous()
            pg, pd_ = m.pack(ni, w1, w3, w2)
            gu[ou:ou + pg.numel()].copy_(pg)
            dd[od:od + pd_.numel()].copy_(pd_)
            eu.append([ou, self.ku[e]]), ed.append([od, self.kd[e]])
            ou += pg.numel()
            od += pd_.numel()
        sl = slice(e0, e0 + ne)
        keep = dict(gu=gu, d=dd, eu=torch.tensor(eu, dtype=torch.int32, device=dev),
                    ed=torch.tensor(ed, dtype=torch.int32, device=dev),
                    suh1=self.suh1[sl].contiguous(), suh3=self.suh3[sl].contiguous(),
                    svh1=self.svh1[sl, c0:c0 + ni].contiguous(), svh3=self.svh3[sl, c0:c0 + ni].contiguous(),
                    suh2=self.suh2[sl, c0:c0 + ni].contiguous(), svh2=self.svh2[sl].contiguous())
        m.set_layer(slot, E, self.K, split, rank, self.router, self.bias, self.bias_vl, keep["gu"], keep["d"],
                    keep["eu"], keep["ed"], keep["suh1"], keep["suh3"], keep["svh1"], keep["svh3"], keep["suh2"],
                    keep["svh2"])
        self.slots[slot] = dict(split=split, rank=rank, e0=e0, ne=ne, ni=ni, c0=c0, **keep)

    def packed(self, slot, le, mat):  # a local expert's packed matrix (0 w1, 1 w3, 2 w2), its width
        S = self.slots[slot]
        if mat < 2:
            off, k2 = S["eu"][le].tolist()
            q = m.q_words(S["ni"], k2)
            return S["gu"][off + mat * q:off + (mat + 1) * q], k2
        off, k2 = S["ed"][le].tolist()
        return S["d"][off:off + m.q_words(S["ni"], k2)], k2


t1 = time.time()
MAIN = Layer(384, 6, True)
for slot, split, rank in ((0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)):
    MAIN.put(slot, split, rank)
DRAFT = Layer(128, 3, False)
for slot, rank in ((4, 0), (5, 1)):
    DRAFT.put(slot, 0, rank)
LAY = {0: MAIN, 1: MAIN, 2: MAIN, 3: MAIN, 4: DRAFT, 5: DRAFT}
for s, r in ((0, 8192), (1, 128), (2, 8192), (3, 128), (4, 128), (5, 128)):
    m.scratch(s, r)
print(f"[moe] layers packed: main up {sorted(set(MAIN.ku))} down {sorted(set(MAIN.kd))} (k2), drafter K 4 · scratch EP "
      f"8192 rows {m.scratch_bytes(0, 8192) / 2**30:.2f} GiB, TP {m.scratch_bytes(2, 8192) / 2**30:.2f} GiB, 128 rows "
      f"{m.scratch_bytes(0, 128) / 2**20:.1f} MiB ({time.time() - t1:.0f} s)", flush=True)

Y = torch.randn(8192, H, device=dev, generator=gen).bfloat16()
for _p in filter(None, a.patches.split(",")):
    m.patch(_p.lstrip("+-"), not _p.startswith("-"))
    print(f"[moe] patch {_p} for every check", flush=True)
IMG = (torch.arange(8192, device=dev) % 5 == 2).to(torch.uint8)


def img_of(slot, T, r0=0):  # the image flags of rows r0 … r0 + T − 1 of Y (a row keeps its flag wherever it is called)
    return IMG[r0:r0 + T].contiguous() if LAY[slot].main else EMPTY


def route(slot, y, dec, r0=0):
    T, K = y.shape[0], LAY[slot].K
    ids = torch.empty(T, K, dtype=torch.int32, device=dev)
    wts = torch.empty(T, K, device=dev)
    m.route_into(slot, y, img_of(slot, T, r0), dec, ids, wts)
    return ids, wts


def forward(slot, y, dec, r0=0):
    ids, wts = route(slot, y, dec, r0)
    m.experts(slot, y, ids, wts, dec)
    out = torch.empty(y.shape[0], H, device=dev)
    m.combine_into(slot, ids, EMPTY, out)
    return ids, wts, out


# ---- ms helpers (graph replay, L2 flushed: section 7 and --q8) ----------------------------------------------------
flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)  # 256 MiB, read-only flush
fsink = torch.empty((), dtype=torch.int32, device=dev)


def timed(fn, n=15, pre=None):  # pre: after the flush, before the timed replay (e.g. a weight read into L2)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()  # warm
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(n):
        torch.amax(flush, dim=0, out=fsink)
        if pre is not None:
            pre()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts) * 1e3  # µs


def local_bytes(slot, les):
    L, S = LAY[slot], LAY[slot].slots[slot]
    ni, b = S["ni"], 0
    for le in les:
        e = S["e0"] + le
        b += (2 * m.q_words(ni, L.ku[e]) + m.q_words(ni, L.kd[e])) * 4 + (3 * H + 3 * ni) * 2
    return b


def case(slot, T, dec, y=None, ids_in=None):
    L, S = LAY[slot], LAY[slot].slots[slot]
    K = L.K
    y = Y[:T].contiguous() if y is None else y
    ids = torch.empty(T, K, dtype=torch.int32, device=dev)
    wts = torch.empty(T, K, device=dev)
    out = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
    img = img_of(slot, T)
    m.route_into(slot, y, img, dec, ids, wts)
    if ids_in is not None:
        ids.copy_(ids_in)
        m.plan_ids(slot, ids, wts, dec)
    torch.cuda.synchronize()
    info = m.info(slot)
    les = torch.unique(m.lid(slot, T * K)[m.members(slot, info[2]).long()]).to(torch.int32).contiguous()
    nrep = 5 if T > 128 else 15
    ids2, wts2 = torch.empty_like(ids), torch.empty_like(wts)
    us_rt = timed(lambda: m.route_into(slot, y, img, dec, ids2, wts2), nrep) if ids_in is None else float("nan")
    if ids_in is not None:
        m.plan_ids(slot, ids, wts, dec)
    us_ex = timed(lambda: m.experts(slot, y, ids, wts, dec), nrep)
    us_cb = timed(lambda: m.combine_into(slot, ids, EMPTY, out), nrep)
    if ids_in is None:
        def all_():
            m.route_into(slot, y, img, dec, ids, wts)
            m.experts(slot, y, ids, wts, dec)
            m.combine_into(slot, ids, EMPTY, out)
        us_all = timed(all_, nrep)
    else:
        us_all = float("nan")
    us_rd = timed(lambda: m.read_experts(slot, les), nrep)
    fl = local_bytes(slot, les.tolist()) / GBS * 1e6
    return dict(nm=info[2], ne=len(les), items=info[0], rt=us_rt, ex=us_ex, cb=us_cb, all=us_all, rd=us_rd, fl=fl,
                tf=info[2] * 3 * 2 * H * S["ni"] / 1e12)


# ---- the official precision (q8): checks -----------------------------------------------------------------------------
KHAD = torch.tensor(0.088388347648, dtype=torch.float32)
I448 = torch.tensor(1.0 / 448.0, dtype=torch.float32)  # fl(1/448) (the kernels' 1.0f / 448.0f)
E4 = torch.float8_e4m3fn
_kk = torch.arange(128, device=dev)
SLOT = (_kk & ~15) | (((_kk & 7) >> 1) << 2) | (_kk & 1) | (((_kk & 15) >> 3) << 1)  # q8_slot: storage place of k
RX8 = 2 * H + 512


def fwht32(x):  # fp32 H128 along the last dim, ascending strides (fwht128's operations)
    sh = x.shape
    x = x.float().reshape(-1, sh[-1] // 128, 128)
    s_ = 1
    while s_ < 128:
        x = x.view(*x.shape[:-1], 128 // (2 * s_), 2, s_)
        lo, hi = x[..., 0, :], x[..., 1, :]
        x = torch.stack((lo + hi, lo - hi), dim=-2).reshape(*x.shape[:-3], 128)
        s_ *= 2
    return x.reshape(sh)


def quant_u(x):  # fp32 [n, k] → (bytes in q8_slot order uint8 [n, k], scale words int32 [n, k / 128]): act_quant (Q8FU)
    # block 32 (model.py:27 fp8_block_size): a UE8M0 e a 32-block, a 128-block's 4 as one word (byte i = block i)
    n_, k_ = x.shape
    xb = x.view(n_, k_ // 128, 4, 32)
    am = xb.abs().amax(-1)
    b_ = (torch.maximum(am, torch.tensor(1e-4, dtype=torch.float32, device=dev)) * I448.to(dev)).view(torch.int32)
    e_ = ((b_ >> 23) & 0xFF) + ((b_ & 0x7FFFFF) != 0).to(torch.int32)
    inv = ((254 - e_) << 23).view(torch.float32)
    q = torch.clamp(xb * inv.unsqueeze(-1), -448.0, 448.0).to(E4).view(n_, k_ // 128, 128)
    by = torch.empty(n_, k_ // 128, 128, dtype=torch.uint8, device=dev)
    by[:, :, SLOT] = q.view(torch.uint8)
    sw = e_[..., 0] | (e_[..., 1] << 8) | (e_[..., 2] << 16) | (e_[..., 3] << 24)
    return by.reshape(n_, k_), sw


def deq(by, sw):  # bytes in slot order [n, k] + scale words [n, k / 128] → (q fp64 in k order, s fp64 [n, k / 32])
    n_, k_ = by.shape
    v = by.view(n_, k_ // 128, 128)[:, :, SLOT].contiguous().view(E4).float().double().reshape(n_, k_)
    w = sw.view(torch.int32).long() & 0xFFFFFFFF
    e = torch.stack([(w >> (8 * i)) & 0xFF for i in range(4)], -1).reshape(n_, k_ // 32)
    return v, torch.pow(2.0, (e - 127).double())


def ref8(v, sc, w8):  # Σ_b s_b · (q_b @ W8_b), fp64: v [k], sc [k / 32], w8 [k, n]
    k_ = v.shape[0]
    acc = (v.view(k_ // 32, 32).unsqueeze(-1) * w8.view(k_ // 32, 32, -1)).sum(1)
    return (sc.view(-1, 1) * acc).sum(0)


def forward8(slot, y, r0=0):
    ids, wts = route(slot, y, False, r0)
    m.experts8(slot, y, ids, wts)
    out = torch.empty(y.shape[0], H, device=dev)
    m.combine_into(slot, ids, EMPTY, out)
    return ids, wts, out


def q8_checks(slot, tag):
    t1 = time.time()
    L, S = LAY[slot], LAY[slot].slots[slot]
    K, ni, c0 = L.K, S["ni"], S["c0"]
    T0 = 256
    P = T0 * K
    y = Y[:T0].contiguous()
    ru = torch.zeros(P, 2, ni, device=dev)
    rd = torch.zeros(P, H, device=dev)
    m.raw(ru, rd)
    ids, wts = route(slot, y, False)
    m.experts8(slot, y, ids, wts)
    torch.cuda.synchronize()
    m.raw(EMPTY, EMPTY)
    nm = m.info(slot)[2]
    mem = m.members(slot, nm).long()
    e = m.lid(slot, P).long()[mem] + S["e0"]
    tok = mem // K
    xh8 = m.xh_bytes(slot, nm * RX8).view(nm, RX8)
    RD = ni + 128
    xd8 = m.xd_bytes(slot, nm * RD).view(nm, RD)
    # 1. the w1 / w3 operands: torch's act_quant on the fp32 rotation == the kernel's bytes and s (every member)
    bad_op = 0
    for mat, suh in ((0, L.suh1), (1, L.suh3)):
        x = fwht32(y[tok].float() * suh[e].float()) * KHAD.to(dev)
        by, sc = quant_u(x)
        bad_op += int((xh8[:, mat * H:(mat + 1) * H] != by).sum())
        got_s = xh8[:, 2 * H + 160 * mat:2 * H + 160 * (mat + 1)].contiguous().view(torch.int32)
        bad_op += int((got_s != sc).sum())
    # 2. F vs fp64 on the kernels' own operands × the e4m3 weights (16 members)
    wu = wd = 0.0
    for i in range(0, nm, max(1, nm // 16))[:16]:
        ee = int(e[i])
        le = ee - S["e0"]
        for mat in (0, 1):
            v, sc = deq(xh8[i:i + 1, mat * H:(mat + 1) * H], xh8[i:i + 1, 2 * H + 160 * mat:2 * H + 160 * (mat + 1)]
                        .contiguous().view(torch.int32))
            pk, k2 = L.packed(slot, le, mat)
            w8 = m.wprime(pk, ni, k2, False).float().to(E4).float().double()
            r = ref8(v[0], sc[0], w8)
            wu = max(wu, float((ru[i, mat].double() - r).abs().max() / r.pow(2).mean().sqrt()))
        v, sc = deq(xd8[i:i + 1, :ni], xd8[i:i + 1, ni:ni + 4 * (ni // 128)].contiguous().view(torch.int32))
        pk, k2 = L.packed(slot, le, 2)
        w8 = m.wprime(pk, ni, k2, True).float().to(E4).float().double()
        r = ref8(v[0], sc[0], w8)
        wd = max(wd, float((rd[i].double() - r).abs().max() / r.pow(2).mean().sqrt()))
    # 3. the up epilogue on the raw F (torch fp32) → xd8 bytes + s; 4. dq == the CPU down epilogue on the raw F
    sv1, sv3 = L.svh1[e, c0:c0 + ni].float(), L.svh3[e, c0:c0 + ni].float()
    su2 = L.suh2[e, c0:c0 + ni].float()
    w = wts.flatten()[mem].float().unsqueeze(1)
    g = (fwht32(ru[:nm, 0]) * KHAD.to(dev) * sv1).bfloat16().float().clamp(max=10.0)
    u = (fwht32(ru[:nm, 1]) * KHAD.to(dev) * sv3).bfloat16().float().clamp(-10.0, 10.0)
    sg = g / (1.0 + torch.exp(-g))
    av = (w * (sg * u)).bfloat16().float()
    xa = fwht32(av * su2) * KHAD.to(dev)
    by, sc = quant_u(xa)
    gs = xd8[:, ni:ni + 4 * (ni // 128)].contiguous().view(torch.int32)
    dblk = ((xd8[:, :ni].view(nm, ni // 128, 128) != by.view(nm, ni // 128, 128)).any(-1) | (gs != sc))
    nblk = dblk.numel()
    dq = m.dq(slot, P)
    rq = m.ref_dn_epi(rd[:nm].cpu(), L.svh2[e].float().cpu())
    dq_bad = int((rq != dq[mem].float().cpu()).sum())
    ok(bad_op == 0 and wu < 1e-4 and wd < 1e-4 and int(dblk.sum()) <= max(2, nblk // 200) and dq_bad == 0,
       f"q8 {tag} ({T0} rows, {nm} members): w1 / w3 operands == act_quant on the fp32 rotation ({bad_op} bytes / s "
       f"differ) · F vs fp64 on the own operands, max |Δ|/rms up {wu:.1e} down {wd:.1e} · xd8 vs torch on the raw F: "
       f"{int(dblk.sum())}/{nblk} 128-blocks differ (expf ulps) · dq == the CPU down epilogue ({dq_bad} differ)")
    # 5. bits: rows alone == inside 8192, 2 × 4096 == 8192, poisoned repeat
    _, _, o8 = forward8(slot, Y)
    alone = all(bits_eq(forward8(slot, Y[i:i + 1].contiguous(), i)[2], o8[i:i + 1]) for i in (0, 4095, 8191))
    _, _, oa = forward8(slot, Y[:4096].contiguous())
    _, _, ob = forward8(slot, Y[4096:].contiguous(), 4096)
    m.poison(slot)
    _, _, op_ = forward8(slot, Y)
    res = [alone, bits_eq(torch.cat([oa, ob]), o8), bits_eq(op_, o8)]
    _, _, o16 = forward(slot, Y, False)
    ok(all(res), f"q8 {tag}: rows 0 / 4095 / 8191 alone == inside 8192, 2 × 4096 == 8192, poisoned repeat — bitwise "
       f"{res}; out vs A16 rel {float((o8.double() - o16.double()).norm() / o16.double().norm()):.2e} ({time.time() - t1:.0f} s)")


# ---- P2711 moe_dec_q (--q): off vs on -------------------------------------------------------------------------------
def q_out(slot, T, on, y=None, ids_in=None, graph=False):
    """route (or the given ids), poison, experts (patch on / off), combine fp32 → out, xd of the members, dq of the
    local pairs; graph: the experts call captured once and replayed twice (the counters back at 0 each time)"""
    L = LAY[slot]
    y = Y[:T].contiguous() if y is None else y
    ids = torch.empty(T, L.K, dtype=torch.int32, device=dev)
    wts = torch.empty(T, L.K, device=dev)
    m.route_into(slot, y, img_of(slot, T), True, ids, wts)
    if ids_in is not None:
        ids.copy_(ids_in)
        m.plan_ids(slot, ids, wts, True)
    m.patch("moe_dec_q", on)
    m.poison(slot)
    if graph:
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                m.experts(slot, y, ids, wts, True)
        torch.cuda.current_stream().wait_stream(s)
        g.replay()
        m.poison(slot)
        g.replay()
    else:
        m.experts(slot, y, ids, wts, True)
    out = torch.empty(T, H, device=dev)
    m.combine_into(slot, ids, EMPTY, out)
    info = m.info(slot)
    mem = m.members(slot, info[2]).long()
    m.patch("moe_dec_q", False)
    return out, m.xd(slot, info[2]), m.dq(slot, T * L.K)[mem]


def q_same(slot, T, **kw):
    b = q_out(slot, T, False, **kw)
    q = q_out(slot, T, True, **kw)
    q2 = q_out(slot, T, True, **kw)  # again: the counters were reset by the first call
    return all(bits_eq(x, z) for x, z in zip(b, q)) and all(bits_eq(x, z) for x, z in zip(b, q2))


if a.q:
    t1 = time.time()
    res = {}
    # the queue runs at 8 ≤ T ≤ 48 (p2711 kTMin / kTMax; outside: the base in both arms — the edges 7 / 49 shown)
    for slot, tag, Ts in ((2, "TP r0", (1, 7, 8, 9, 12, 16, 24, 32, 47, 48, 49, 128)), (3, "TP r1", (8, 24, 48)),
                          (0, "EP r0", (8, 12, 24, 48)), (4, "drafter r0", (8, 20, 40))):
        res[tag] = {T: q_same(slot, T) for T in Ts}
        ok(all(res[tag].values()), f"P2711 {tag} random routing: out, xd, dq off == on (twice), poisoned — {res[tag]}")
    gq = all(bits_eq(x, z) for x, z in zip(q_out(2, 24, False), q_out(2, 24, True, graph=True)))
    ok(gq, "P2711 TP r0 T 24: graph captured once, replayed twice == off")
    for on in (False, True):  # raw probe (dec 24, EP rank 0)
        P24 = 24 * 6
        ru, rd = torch.full((P24, 2, I), float("nan"), device=dev), torch.full((P24, H), float("nan"), device=dev)
        m.raw(ru, rd)
        q_out(0, 24, on)
        m.raw(EMPTY, EMPTY)
        if not on:
            ru0, rd0 = ru, rd
    ok(bits_eq(ru, ru0) and bits_eq(rd, rd0), "P2711 raw probe (EP r0 T 24): up / down MMA sums off == on")
    if a.routes:
        win = torch.frombuffer(bytearray(open(a.routes, "rb").read()), dtype=torch.int16).view(-1, 6, 6).to(torch.int32)

        def wins(M, j):
            nwin = (M + 5) // 6
            return torch.cat([win[(5 * j + q) * 7 % win.shape[0]] for q in range(nwin)])[:M].to(dev).contiguous()

        MS = tuple(int(x) for x in a.qm.split(","))
        rr = {M: all(q_same(2, M, ids_in=wins(M, j)) for j in range(5)) for M in MS}
        ok(all(rr.values()), f"P2711 TP r0 real routing (5 windows a width): out, xd, dq off == on — {rr}")
        for M in MS:
            arm = {}
            for on in (False, True):
                m.patch("moe_dec_q", on)
                arm[on] = [case(2, M, True, ids_in=wins(M, j)) for j in range(5)]
            m.patch("moe_dec_q", False)
            ex0, ex1 = (statistics.mean(r["ex"] for r in arm[o]) for o in (False, True))
            fl, ne, it = (statistics.mean(r[k] for r in arm[False]) for k in ("fl", "ne", "items"))
            d = [r1["ex"] - r0["ex"] for r0, r1 in zip(arm[False], arm[True])]
            print(f"[moe] P2711 TP dec M {M:2d} real routing (5 windows): {ne:.1f} experts, {it:.1f} items · experts off "
                  f"{ex0:6.1f} → on {ex1:6.1f} µs (Δ {ex1 - ex0:+.1f}; windows {min(d):+.1f} … {max(d):+.1f}) · floor "
                  f"{fl:6.1f} µs ({ex0 / fl:.2f}× → {ex1 / fl:.2f}×)", flush=True)
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)

if a.diag:  # the decode kind's cost split (moe_test_stages / moe_test_ko / moe_test_route: tests only)
    t1 = time.time()
    win = torch.frombuffer(bytearray(open(a.routes, "rb").read()), dtype=torch.int16).view(-1, 6, 6).to(torch.int32)
    m.patch("moe_dec_q", False)  # (≥ 8 rows only; here the base at every width)
    m.patch("moe_t8", False)  # the base forms (the transposed one is the t8 arm)
    m.patch("moe_rot_ld", False)
    S2 = LAY[2].slots[2]
    ni2 = S2["ni"]

    def dg_wins(M, j):
        nwin = (M + 5) // 6
        return torch.cat([win[(5 * j + q) * 7 % win.shape[0]] for q in range(nwin)])[:M].to(dev).contiguous()

    def dg_set(M, ids_in):  # the plan of the given ids on slot 2 (TP rank 0) → ids, wts, the local experts used
        y = Y[:M].contiguous()
        ids = torch.empty(M, 6, dtype=torch.int32, device=dev)
        wts = torch.empty(M, 6, device=dev)
        m.route_into(2, y, img_of(2, M), True, ids, wts)
        ids.copy_(ids_in)
        m.plan_ids(2, ids, wts, True)
        torch.cuda.synchronize()
        info = m.info(2)
        les = torch.unique(m.lid(2, M * 6)[m.members(2, info[2]).long()]).tolist()
        return y, ids, wts, les, info

    def dg_out(y, ids, wts, M, ko):  # poison, experts in a form, combine fp32 → out, xd by member, dq by pair
        m.ko(ko, -1)
        m.poison(2)
        m.experts(2, y, ids, wts, True)
        out = torch.empty(M, H, device=dev)
        m.combine_into(2, ids, EMPTY, out)
        info = m.info(2)
        r = (out, m.xd(2, info[2]), m.dq(2, M * 6)[m.members(2, info[2]).long()])
        m.ko(0, -1)
        return r

    us0 = timed(lambda: fsink.zero_())
    print(f"[moe] diag: a one-kernel graph (memset) {us0:5.1f} µs — every µs below includes one such graph launch",
          flush=True)
    FORMS = (("t8", 4),)
    for M in (1, 2, 4, 6):
        acc, bitsok = {}, {f: True for f, _ in FORMS}
        for j in range(5):
            y, ids, wts, les, info = dg_set(M, dg_wins(M, j))
            bu = sum(2 * m.q_words(ni2, MAIN.ku[e]) * 4 + (2 * H + 3 * ni2) * 2 for e in les)
            bd = sum(m.q_words(ni2, MAIN.kd[e]) * 4 + H * 2 for e in les)
            base = dg_out(y, ids, wts, M, 0)
            for f, ko in FORMS:
                bitsok[f] &= all(bits_eq(x, z) for x, z in zip(base, dg_out(y, ids, wts, M, ko)))
            m.experts(2, y, ids, wts, True)  # xh / xd hold this window's operands for the stages alone
            row = dict(ne=len(les), it=info[0], fu=bu / GBS * 1e6, fd=bd / GBS * 1e6, fl=(bu + bd) / GBS * 1e6)
            arms = (("ex", 14, 0), ("rot", 2, 0), ("up", 4, 0), ("dn", 8, 0), ("rot+up", 6, 0),
                    ("up.nomma", 4, 1), ("up.nodec", 4, 2), ("dn.nomma", 8, 1), ("dn.nodec", 8, 2),
                    ("up.t8", 4, 4), ("dn.t8", 8, 4), ("ex.t8", 14, 4))
            for name, sg, ko in arms:
                m.stages(sg)
                m.ko(ko, -1)
                row[name] = timed(lambda: m.experts(2, y, ids, wts, True))
            m.stages(14)
            m.ko(0, -1)
            lt = torch.tensor(les, dtype=torch.int32, device=dev)
            row["rd"] = timed(lambda: m.read_experts(2, lt))
            for k_, v_ in row.items():
                acc.setdefault(k_, []).append(v_)
        r = {k_: statistics.mean(v_) for k_, v_ in acc.items()}
        print(f"[moe] diag TP M {M}: {r['ne']:.1f} experts, {r['it']:.1f} items · floor all {r['fl']:.1f} / up {r['fu']:.1f} "
              f"/ down {r['fd']:.1f} µs · plain read {r['rd']:.1f} · experts {r['ex']:.1f} ({r['ex'] / r['fl']:.2f}×)",
              flush=True)
        print(f"[moe] diag TP M {M}: alone rot {r['rot']:.1f} · up {r['up']:.1f} ({r['up'] / r['fu']:.2f}× its floor) · "
              f"down {r['dn']:.1f} ({r['dn'] / r['fd']:.2f}×) · rot+up {r['rot+up']:.1f} · sum of three "
              f"{r['rot'] + r['up'] + r['dn']:.1f} (− 2 graph launches {r['rot'] + r['up'] + r['dn'] - 2 * us0:.1f})",
              flush=True)
        print(f"[moe] diag TP M {M}: knockouts up no-MMA {r['up.nomma']:.1f} · no-decode {r['up.nodec']:.1f} · down "
              f"no-MMA {r['dn.nomma']:.1f} · no-decode {r['dn.nodec']:.1f}", flush=True)
        print(f"[moe] diag TP M {M}: the transposed form (P4900's) up {r['up.t8']:.1f} · down {r['dn.t8']:.1f} · experts "
              f"{r['ex.t8']:.1f} (base {r['ex']:.1f})", flush=True)
        ok(all(bitsok.values()), f"diag TP M {M} (5 windows): out fp32, xd, dq of the forms == the base, poisoned — {bitsok}")
    if a.diag_route:  # (12-29 u1.log has it: router alone 20.6 / 25.2 / 44.0, plan alone 10.2 / 10.2 / 14.3 µs)
        for T in (1, 6, 24):
            y = Y[:T].contiguous()
            ids = torch.empty(T, 6, dtype=torch.int32, device=dev)
            wts = torch.empty(T, 6, device=dev)
            rr = {}
            for name, mk in (("router+plan", 3), ("router", 1), ("plan", 2)):
                m.route_mask(mk, -1)
                rr[name] = timed(lambda: m.route_into(2, y, img_of(2, T), True, ids, wts))
            m.route_mask(3, -1)
            print(f"[moe] diag route T {T:2d}: router+plan {rr['router+plan']:.1f} · router alone {rr['router']:.1f} · "
                  f"plan alone {rr['plan']:.1f} µs (router floor {384 * H * 2 / GBS * 1e6:.1f})", flush=True)
    print(f"[moe] diag done ({time.time() - t1:.0f} s)", flush=True)
    if not (a.router2 or a.qt8 or a.dec):
        print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
        sys.exit(1 if fails else 0)

if a.pat:  # the decode kernels' weight loads alone (moe_read_pattern) vs the byte floors and a plain read (TP r0)
    win = torch.frombuffer(bytearray(open(a.routes, "rb").read()), dtype=torch.int16).view(-1, 6, 6).to(torch.int32)
    ni2 = LAY[2].slots[2]["ni"]
    for M in (1, 2, 4, 6):
        acc = {}
        for j in range(5):
            y = Y[:M].contiguous()
            ids = torch.empty(M, 6, dtype=torch.int32, device=dev)
            wts = torch.empty(M, 6, device=dev)
            m.route_into(2, y, img_of(2, M), True, ids, wts)
            ids.copy_(win[(5 * j) * 7 % win.shape[0]][:M].to(dev))
            m.plan_ids(2, ids, wts, True)
            torch.cuda.synchronize()
            info = m.info(2)
            les = torch.unique(m.lid(2, M * 6)[m.members(2, info[2]).long()]).tolist()
            lt = torch.tensor(les, dtype=torch.int32, device=dev)
            row = dict(fu=sum(2 * m.q_words(ni2, MAIN.ku[e]) * 4 for e in les) / GBS * 1e6,
                       fd=sum(m.q_words(ni2, MAIN.kd[e]) * 4 for e in les) / GBS * 1e6)
            row["up"] = timed(lambda: m.read_pattern(2, M, True))
            row["dn"] = timed(lambda: m.read_pattern(2, M, False))
            row["rd"] = timed(lambda: m.read_experts(2, lt))
            for k_, v_ in row.items():
                acc.setdefault(k_, []).append(v_)
        r = {k_: statistics.mean(v_) for k_, v_ in acc.items()}
        print(f"[moe] pat TP M {M}: the decode kernels' weight loads alone (no decode / MMA / operands; 8 groups in "
              f"flight a warp) up {r['up']:.1f} vs its packed-word floor {r['fu']:.1f} µs ({r['up'] / r['fu']:.2f}×) · "
              f"down {r['dn']:.1f} vs {r['fd']:.1f} ({r['dn'] / r['fd']:.2f}×) · plain read of all {r['rd']:.1f} vs "
              f"{r['fu'] + r['fd']:.1f} (words only; incl. a 4.1 µs graph launch each)", flush=True)

if a.router2:  # P4925 moe_router2: logits / ids / w / plan vs the base, then route µs (router + plan)
    t1 = time.time()

    def r2_out(slot, T, on, y):
        m.patch("moe_router2", on)
        ids, wts = route(slot, y, True)
        torch.cuda.synchronize()
        info = m.info(slot)
        r = [m.logits(slot, T), ids, wts, torch.tensor(info), m.items(slot, info[0]), m.members(slot, info[2]),
             m.lid(slot, T * LAY[slot].K)]
        m.patch("moe_router2", False)
        return r
    for slot, tag, Ts in () if a.time_only else ((2, "TP r0", (1, 2, 3, 4, 5, 6, 7, 8, 9, 24, 64, 127, 128)),
                                                 (0, "EP r0", (2, 6, 24, 128)), (1, "EP r1", (6,)),
                                                 (4, "drafter r0", (2, 5, 20, 40)), (5, "drafter r1", (5,))):
        res = {T: all(bits_eq(x, z) for x, z in zip(r2_out(slot, T, False, Y[:T].contiguous()),
                                                    r2_out(slot, T, True, Y[:T].contiguous()))) for T in Ts}
        ok(all(res.values()), f"P4925 {tag}: logits, ids, w, plan (info, items, members, local ids) == the base "
           f"(image rows bias_vl) — {res}")
    if not (a.no_time or fails):  # P4925 forced from 1 row (route_mask r2min 1): where it pays — kR2Min 12 (u5.log)
        for T in (6, 8, 12, 16, 20, 24):
            y = Y[:T].contiguous()
            ids = torch.empty(T, 6, dtype=torch.int32, device=dev)
            wts = torch.empty(T, 6, device=dev)
            rt = {}
            for on in (False, True):
                m.patch("moe_router2", on)
                m.route_mask(3, 1)
                rt[on] = timed(lambda: m.route_into(2, y, img_of(2, T), True, ids, wts))
            m.patch("moe_router2", False)
            m.route_mask(3, -1)
            print(f"[moe] P4925 route TP T {T:2d}: router + plan base {rt[False]:.1f} → {rt[True]:.1f} µs "
                  f"({rt[True] - rt[False]:+.1f}; incl. a 4.1 µs graph launch)", flush=True)
        # the new defaults together (P4900 + P4902 + P4904 + P4925 at their rows) vs all four off (P2711 on in both),
        # route + experts + combine fp32, random routing
        for T in (1, 4, 6, 24):
            y = Y[:T].contiguous()
            ids = torch.empty(T, 6, dtype=torch.int32, device=dev)
            wts = torch.empty(T, 6, device=dev)
            o32 = torch.empty(T, H, device=dev)

            def all_():
                m.route_into(2, y, img_of(2, T), True, ids, wts)
                m.experts(2, y, ids, wts, True)
                m.combine_into(2, ids, EMPTY, o32)
            at = {}
            for on in (False, True):
                for n_ in ("moe_t8", "moe_rot_ld", "moe_q_t8", "moe_router2"):
                    m.patch(n_, on)
                m.patch("moe_dec_q", True)
                at[on] = timed(all_)
            print(f"[moe] new defaults TP T {T:2d} random routing: route + experts + combine {at[False]:.1f} → {at[True]:.1f} µs "
                  f"({at[True] - at[False]:+.1f})", flush=True)
    print(f"[moe] P4925 {'ok' if not fails else 'FAILED'} ({time.time() - t1:.0f} s)", flush=True)
    if not (a.qt8 or a.dec):
        print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
        sys.exit(1 if fails else 0)

if a.qt8:  # P4904 moe_q_t8 under P2711: bits (P2711 alone vs with P4904) and experts µs (real routing M 8 / 12 / 24)
    t1 = time.time()

    def qt_out(slot, T, t8, y=None, ids_in=None):
        m.patch("moe_q_t8", t8)
        r = q_out(slot, T, True, y=y, ids_in=ids_in)  # (P2711 on inside, off after)
        m.patch("moe_q_t8", False)
        return r

    def qt_same(slot, T, **kw):
        b = qt_out(slot, T, False, **kw)
        return all(bits_eq(x, z) for x, z in zip(b, qt_out(slot, T, True, **kw))) and \
            all(bits_eq(x, z) for x, z in zip(b, qt_out(slot, T, True, **kw)))
    for slot, tag, Ts in () if a.time_only else ((2, "TP r0", (8, 9, 12, 16, 24, 32, 48)), (3, "TP r1", (8, 24, 48)),
                                                 (0, "EP r0", (8, 24, 48)), (4, "drafter r0", (8, 20, 40))):
        res = {T: qt_same(slot, T) for T in Ts}
        ok(all(res.values()), f"P4904 {tag} random routing: out, xd, dq P2711 == P2711 + P4904 (twice), poisoned — {res}")
    win = torch.frombuffer(bytearray(open(a.routes, "rb").read()), dtype=torch.int16).view(-1, 6, 6).to(torch.int32)

    def qwins(M, j):
        nwin = (M + 5) // 6
        return torch.cat([win[(5 * j + q) * 7 % win.shape[0]] for q in range(nwin)])[:M].to(dev).contiguous()
    rr = {} if a.time_only else {M: all(qt_same(2, M, ids_in=qwins(M, j)) for j in range(5)) for M in (8, 12, 24)}
    ok(all(rr.values()), f"P4904 TP r0 real routing (5 windows a width): out, xd, dq == P2711 — {rr}")
    if not (a.no_time or fails):
        for M in (8, 12, 24):
            arm = {}
            for t8 in (False, True):
                m.patch("moe_dec_q", True)
                m.patch("moe_q_t8", t8)
                arm[t8] = [case(2, M, True, ids_in=qwins(M, j)) for j in range(5)]
            m.patch("moe_dec_q", False)
            m.patch("moe_q_t8", False)
            ex0, ex1 = (statistics.mean(r["ex"] for r in arm[o]) for o in (False, True))
            fl, ne = (statistics.mean(r[k] for r in arm[False]) for k in ("fl", "ne"))
            print(f"[moe] P4904 TP dec M {M:2d} real routing: {ne:.1f} experts · experts P2711 {ex0:7.1f} → + P4904 "
                  f"{ex1:7.1f} µs ({ex1 - ex0:+.1f}) · floor {fl:7.1f} ({ex0 / fl:.2f}× → {ex1 / fl:.2f}×)", flush=True)
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    if not a.dec:
        sys.exit(1 if fails else 0)

if a.dec:  # P4900 moe_t8, P4902 moe_rot_ld (+ P4904 under P2711): bits vs the base, then µs
    t1 = time.time()
    PAT = ("moe_t8", "moe_rot_ld")

    def set_p(on, q=False, qmin=-1):  # on: the patch names on (the others off); q: P2711 (+ P4904) from qmin rows
        for n_ in PAT:
            m.patch(n_, n_ in on)
        m.patch("moe_dec_q", q)
        m.patch("moe_q_t8", q)
        m.ko(0, qmin)

    def run_all(slot, T, y, ids_in=None, graph=False):
        """route (or the given ids' plan), poison, experts, combine fp32 and bf16 (+ a bf16 add) → the views"""
        L = LAY[slot]
        img = img_of(slot, T)
        ids = torch.empty(T, L.K, dtype=torch.int32, device=dev)
        wts = torch.empty(T, L.K, device=dev)
        add = (Y[T:2 * T] * 0.5).contiguous()
        o32 = torch.empty(T, H, device=dev)
        o16 = torch.empty(T, H, dtype=torch.bfloat16, device=dev)

        def chain():
            if ids_in is None:
                m.route_into(slot, y, img, True, ids, wts)
            else:
                m.plan_ids(slot, ids, wts, True)
            m.experts(slot, y, ids, wts, True)
            m.combine_into(slot, ids, EMPTY, o32)
            m.combine_into(slot, ids, add, o16)
        if ids_in is not None:
            m.route_into(slot, y, img, True, ids, wts)
            ids.copy_(ids_in)
        m.poison(slot)
        if graph:  # captured once, replayed twice (P2711's counters back at 0 each time)
            torch.cuda.synchronize()
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            g_ = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s_):
                with torch.cuda.graph(g_, stream=s_):
                    chain()
            torch.cuda.current_stream().wait_stream(s_)
            g_.replay()
            m.poison(slot)
            g_.replay()
        else:
            chain()
        torch.cuda.synchronize()
        info = m.info(slot)
        mem = m.members(slot, info[2])
        P_ = T * L.K
        return [o32, o16, m.xd(slot, info[2]), m.dq(slot, P_)[mem.long()], ids.clone(), wts.clone(), mem]

    ARMS = (("t8", ("moe_t8",), False), ("rot_ld", ("moe_rot_ld",), False), ("both", PAT, False),
            ("queue+t8 from 1 row", (), True))

    def same(slot, T, y, ids_in=None):
        set_p(())
        b = run_all(slot, T, y, ids_in)
        r = {}
        for nm_, on, q in ARMS:
            set_p(on, q, 1 if q else -1)
            r[nm_] = all(bits_eq(x, z) for x, z in zip(b, run_all(slot, T, y, ids_in)))
        set_p(PAT)
        r["both.graph"] = all(bits_eq(x, z) for x, z in zip(b, run_all(slot, T, y, ids_in, graph=True)))
        set_p(())
        return r

    win = torch.frombuffer(bytearray(open(a.routes, "rb").read()), dtype=torch.int16).view(-1, 6, 6).to(torch.int32)

    def wins(M, j):
        nwin = (M + 5) // 6
        return torch.cat([win[(5 * j + q) * 7 % win.shape[0]] for q in range(nwin)])[:M].to(dev).contiguous()

    for slot, tag, Ts in () if a.time_only else ((2, "TP r0", (1, 2, 3, 5, 7, 8)), (3, "TP r1", (1, 6, 8)),
                                                 (0, "EP r0", (1, 6, 8)), (4, "drafter r0", (1, 5, 8))):
        res = {T: same(slot, T, Y[:T].contiguous()) for T in Ts}
        bad = {T: [k_ for k_, v_ in r.items() if not v_] for T, r in res.items() if not all(r.values())}
        ok(not bad, f"P4900 / P4902 / P2711+P4904 from 1 row, {tag} random routing T {Ts}: out fp32 / bf16 (+ add), "
           f"xd, dq, ids, w, members == the base (each arm, both, both in a graph replayed twice) — differing: {bad}")
    rr = {} if a.time_only else {M: all(all(same(2, M, Y[:M].contiguous(), ids_in=wins(M, j)).values()) for j in range(5))
                                 for M in (1, 2, 4, 6)}
    ok(all(rr.values()), f"the same, TP r0 real routing M 1 / 2 / 4 / 6 (5 windows) — {rr}")
    if a.no_time or fails:
        print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
        sys.exit(1 if fails else 0)

    # µs: experts (TP r0 real routing) — the base dec path, P4902, P4900 + P4902, P2711 + P4904 from 1 row
    S2 = LAY[2].slots[2]
    ni2 = S2["ni"]
    XARMS = (("base", (), False), ("rot_ld", ("moe_rot_ld",), False), ("t8+rot_ld", PAT, False),
             ("queue+t8", (), True))
    for M in (1, 2, 4, 6):
        acc = {}
        for j in range(5):
            set_p(())
            y = Y[:M].contiguous()
            ids = torch.empty(M, 6, dtype=torch.int32, device=dev)
            wts = torch.empty(M, 6, device=dev)
            m.route_into(2, y, img_of(2, M), True, ids, wts)
            ids.copy_(wins(M, j))
            m.plan_ids(2, ids, wts, True)
            torch.cuda.synchronize()
            info = m.info(2)
            les = torch.unique(m.lid(2, M * 6)[m.members(2, info[2]).long()]).tolist()
            bu = sum(2 * m.q_words(ni2, MAIN.ku[e]) * 4 + (2 * H + 3 * ni2) * 2 for e in les)
            bd = sum(m.q_words(ni2, MAIN.kd[e]) * 4 + H * 2 for e in les)
            row = dict(fu=bu / GBS * 1e6, fd=bd / GBS * 1e6, fl=(bu + bd) / GBS * 1e6, ne=len(les))
            m.experts(2, y, ids, wts, True)
            for nm_, on, q in XARMS:
                set_p(on, q, 1 if q else -1)
                row[nm_] = timed(lambda: m.experts(2, y, ids, wts, True))
                if nm_ == "t8+rot_ld":
                    for st, sn in ((2, "rot"), (4, "up"), (8, "dn")):
                        m.stages(st)
                        row[f"{nm_}.{sn}"] = timed(lambda: m.experts(2, y, ids, wts, True))
                    m.stages(14)
            for k_, v_ in row.items():
                acc.setdefault(k_, []).append(v_)
        set_p(())
        r = {k_: statistics.mean(v_) for k_, v_ in acc.items()}
        print(f"[moe] dec TP M {M}: {r['ne']:.1f} experts · floor {r['fl']:.1f} (up {r['fu']:.1f} · down {r['fd']:.1f}) µs · "
              + " · ".join(f"{nm_} {r[nm_]:.1f}" for nm_, _, _ in XARMS) + f" ({r['base'] / r['fl']:.2f}× → t8+rot_ld "
              f"{r['t8+rot_ld'] / r['fl']:.2f}×) · alone (t8+rot_ld) rot {r['t8+rot_ld.rot']:.1f} · up "
              f"{r['t8+rot_ld.up']:.1f} · down {r['t8+rot_ld.dn']:.1f}", flush=True)
    for T in (5, 20):  # the drafter (EP r0, random routing): experts, the base vs P4900 + P4902 (T 5) / P2711 + P4904 (T 20)
        r = {}
        for nm_, on, q in (("base", (), T >= 8), ("patched", PAT, T >= 8)):
            set_p(on, q)
            m.patch("moe_q_t8", q and nm_ == "patched")
            r[nm_] = case(4, T, True)
        set_p(())
        print(f"[moe] dec drafter EP r0 M {T:2d}: experts {'P2711' if T >= 8 else 'base'} {r['base']['ex']:.1f} → "
              f"{'+ P4904' if T >= 8 else 'P4900 + P4902'} {r['patched']['ex']:.1f} µs · floor {r['base']['fl']:.1f}",
              flush=True)
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)

if a.moe2:  # wave 2 (stream moe2): P4941 … P4944 — bits vs the merged defaults, then µs (each arm, the chain)
    t1 = time.time()
    # (P4940 moe_route3 / P4946 / P4947 retired: moe2-r2-u2; P4945 moe_dn_fit retired: moe2-r2-u1)
    NEW = ("moe_q_rot", "moe_ef", "moe_q_all", "moe_q_comb")
    # --fold2: only P4944 toggled, every other patch at its default (P4941 / P4942 / P4943 on since u1)
    TST = ("moe_q_comb",) if a.fold2 else NEW

    def setp(on):  # the given patches under test on, the others off
        for n_ in TST:
            m.patch(n_, n_ in on)

    win = torch.frombuffer(bytearray(open(a.routes, "rb").read()), dtype=torch.int16).view(-1, 6, 6).to(torch.int32)

    def wins(M, j):
        nwin = (M + 5) // 6
        return torch.cat([win[(5 * j + q) * 7 % win.shape[0]] for q in range(nwin)])[:M].to(dev).contiguous()

    def cap(fn):  # fn captured once, replayed twice (the counters back at 0 each time)
        torch.cuda.synchronize()
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        g_ = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s_):
            with torch.cuda.graph(g_, stream=s_):
                fn()
        torch.cuda.current_stream().wait_stream(s_)
        g_.replay()
        g_.replay()
        torch.cuda.synchronize()

    # ---- bits 2: the experts arms — out fp32 (+ fp32 add) / bf16 (+ bf16 add) / fp32 (no add), xd, dq, members ------
    def e_out(slot, T, y, on, fold=False, ids_in=None, graph=False):
        L = LAY[slot]
        ids = torch.empty(T, L.K, dtype=torch.int32, device=dev)
        wts = torch.empty(T, L.K, device=dev)
        setp(())
        m.route_into(slot, y, img_of(slot, T), True, ids, wts)
        if ids_in is not None:
            ids.copy_(ids_in)
            m.plan_ids(slot, ids, wts, True)
        setp(on)
        a16 = (Y[T:2 * T] * 0.5).contiguous()
        a32 = (Y[2 * T:3 * T].float() * 0.25).contiguous()
        o = [torch.full((T, H), float("nan"), device=dev), torch.full((T, H), float("nan"), device=dev).bfloat16(),
             torch.full((T, H), float("nan"), device=dev)]

        def chain():
            if fold:
                m.experts_comb_into(slot, y, ids, wts, True, a32, o[0])
                m.experts_comb_into(slot, y, ids, wts, True, a16, o[1])
                m.experts_comb_into(slot, y, ids, wts, True, EMPTY, o[2])
            else:
                m.experts(slot, y, ids, wts, True)
                m.combine_into(slot, ids, a32, o[0])
                m.combine_into(slot, ids, a16, o[1])
                m.combine_into(slot, ids, EMPTY, o[2])
        m.poison(slot)
        cap(chain) if graph else chain()
        torch.cuda.synchronize()
        info = m.info(slot)
        mem = m.members(slot, info[2])
        r = o + [m.xd(slot, info[2]), m.dq(slot, T * L.K)[mem.long()], mem]
        setp(())
        return r

    EARMS = ((("rot", ("moe_q_rot",), False), ("ef", ("moe_ef",), False), ("all", ("moe_q_all",), False),
              ("all+rot+ef", ("moe_q_all", "moe_q_rot", "moe_ef"), False), ("comb", ("moe_q_comb",), True),
              ("all+comb", ("moe_q_all", "moe_q_comb"), True), ("every", NEW, True)) if not a.fold2 else
             (("comb", ("moe_q_comb",), True),))
    GARM = NEW if not a.fold2 else ("moe_q_comb",)

    def e_same(slot, T, y, ids_in=None):
        b = e_out(slot, T, y, (), ids_in=ids_in)
        return [nm_ for nm_, on, fold in EARMS
                if not all(bits_eq(x, z) for x, z in zip(b, e_out(slot, T, y, on, fold, ids_in=ids_in)))]

    for slot, tag, Ts in ((2, "TP r0", (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 47, 48)), (3, "TP r1", (1, 6, 24)),
                          (0, "EP r0", (1, 3, 6, 24, 48)), (1, "EP r1", (1, 6, 24)), (4, "drafter r0", (1, 3, 5, 8, 20, 40)),
                          (5, "drafter r1", (5, 20))):
        bad = {T: d for T in Ts if (d := e_same(slot, T, Y[:T].contiguous()))}
        ok(not bad, f"{'+'.join(x for x, _, _ in EARMS)} {tag} random routing T {Ts}: out (fp32 + fp32 add, bf16 + bf16 "
           f"add, fp32 alone), xd, dq, members == the base (every arm, poisoned) — differing: {bad}")
    bad = {(M, j): d for M in (1, 2, 3, 4, 6, 12, 24) for j in range(5)
           if (d := e_same(2, M, Y[:M].contiguous(), ids_in=wins(M, j)))}
    ok(not bad, f"the same, TP r0 real routing M 1 / 2 / 3 / 4 / 6 / 12 / 24 (5 windows) — differing: {bad}")
    gb = {(slot, T): all(bits_eq(x, z) for x, z in zip(e_out(slot, T, Y[:T].contiguous(), ()),
                                                       e_out(slot, T, Y[:T].contiguous(), GARM, True, graph=True)))
          for slot, T in ((2, 1), (2, 6), (2, 24), (2, 48), (0, 6), (1, 24), (4, 5), (4, 20))}
    ok(all(gb.values()), f"{'+'.join(GARM)} (the fold) in a graph replayed twice == the base — {gb}")
    print(f"[moe] moe2 bits {'ok' if not fails else 'FAILED'} ({time.time() - t1:.0f} s)", flush=True)
    if a.no_time or fails:
        print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
        sys.exit(1 if fails else 0)
    if a.fold2:  # P4944's fold µs (experts + combine separate on these defaults: moe2-r2-u1 "best + combine")
        for M in (1, 2, 3, 4, 6, 12, 24):
            acc = []
            for j in range(5):
                setp(())
                y = Y[:M].contiguous()
                ids = torch.empty(M, 6, dtype=torch.int32, device=dev)
                wts = torch.empty(M, 6, device=dev)
                m.route_into(2, y, img_of(2, M), True, ids, wts)
                ids.copy_(wins(M, j))
                m.plan_ids(2, ids, wts, True)
                o32 = torch.empty(M, H, device=dev)
                a32 = (Y[M:2 * M].float() * 0.25).contiguous()
                setp(("moe_q_comb",))
                acc.append(timed(lambda: m.experts_comb_into(2, y, ids, wts, True, a32, o32)))
                setp(())
            print(f"[moe] moe2 fold2 TP M {M:2d} real routing: experts + combine in the queue (P4944, combine units) "
                  f"{statistics.mean(acc):.1f} µs (incl. a ~4.1 µs graph launch; separate: moe2-r2-u1 'best + combine')",
                  flush=True)
        for T in (20,):  # the drafter's queue (T ≥ 8) with the fold (its defaults, separate: moe2-r2-u3 1626.9)
            L = LAY[4]
            y = Y[:T].contiguous()
            ids = torch.empty(T, L.K, dtype=torch.int32, device=dev)
            wts = torch.empty(T, L.K, device=dev)
            o32 = torch.empty(T, H, device=dev)
            a32 = (Y[T:2 * T].float() * 0.25).contiguous()
            setp(("moe_q_comb",))

            def all_():
                m.route_into(4, y, img_of(4, T), True, ids, wts)
                m.experts_comb_into(4, y, ids, wts, True, a32, o32)
            us = timed(all_)
            setp(())
            print(f"[moe] moe2 fold2 drafter EP r0 T {T:2d} random routing: route + experts + combine with the fold "
                  f"{us:.1f} µs (separate: moe2-r2-u3 1626.9)", flush=True)
        print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
        sys.exit(1 if fails else 0)

    # ---- µs 2: the experts on real routing (TP r0, 5 windows a width), each arm; experts + combine vs the fold --------
    S2 = LAY[2].slots[2]
    ni2 = S2["ni"]
    SMALL = (("base", ()), ("ef", ("moe_ef",)), ("all", ("moe_q_all",)), ("all+rot", ("moe_q_all", "moe_q_rot")),
             ("all+ef", ("moe_q_all", "moe_ef")), ("all+rot+ef", ("moe_q_all", "moe_q_rot", "moe_ef")))
    BIG = (("base", ()), ("rot", ("moe_q_rot",)), ("ef", ("moe_ef",)), ("rot+ef", ("moe_q_rot", "moe_ef")))
    for M in (1, 2, 3, 4, 6, 12, 24):
        arms = SMALL if M <= 3 else BIG
        best = ("moe_q_all", "moe_q_rot", "moe_ef") if M <= 3 else ("moe_q_rot", "moe_ef")
        acc = {}
        for j in range(5):
            setp(())
            y = Y[:M].contiguous()
            ids = torch.empty(M, 6, dtype=torch.int32, device=dev)
            wts = torch.empty(M, 6, device=dev)
            m.route_into(2, y, img_of(2, M), True, ids, wts)
            ids.copy_(wins(M, j))
            m.plan_ids(2, ids, wts, True)
            torch.cuda.synchronize()
            info = m.info(2)
            les = torch.unique(m.lid(2, M * 6)[m.members(2, info[2]).long()]).to(torch.int32).contiguous()
            row = dict(fl=local_bytes(2, les.tolist()) / GBS * 1e6, ne=len(les))
            row["rd"] = timed(lambda: m.read_experts(2, les))
            for nm_, on in arms:
                setp(on)
                row[nm_] = timed(lambda: m.experts(2, y, ids, wts, True))
            o32 = torch.empty(M, H, device=dev)
            a32 = (Y[M:2 * M].float() * 0.25).contiguous()

            def sep():
                m.experts(2, y, ids, wts, True)
                m.combine_into(2, ids, a32, o32)
            setp(best)
            row["ex+comb"] = timed(sep)
            setp(best + ("moe_q_comb",))
            row["fold"] = timed(lambda: m.experts_comb_into(2, y, ids, wts, True, a32, o32))
            setp(())
            for k_, v_ in row.items():
                acc.setdefault(k_, []).append(v_)
        r = {k_: statistics.mean(v_) for k_, v_ in acc.items()}
        print(f"[moe] moe2 experts TP M {M:2d} real routing: {r['ne']:.1f} experts · floor {r['fl']:.1f} · plain read "
              f"{r['rd']:.1f} µs · " + " · ".join(f"{nm_} {r[nm_]:.1f}" for nm_, _ in arms) +
              f" · best ({'+'.join(x[4:] for x in best)}) + combine {r['ex+comb']:.1f} → fold {r['fold']:.1f} "
              f"({r['fold'] - r['ex+comb']:+.1f}) (incl. a ~4.1 µs graph launch each)", flush=True)

    # ---- µs 3: the drafter (EP r0, random routing): route + experts + combine, each form ------------------------------
    def chain_us(slot, T, on):
        L = LAY[slot]
        y = Y[:T].contiguous()
        ids = torch.empty(T, L.K, dtype=torch.int32, device=dev)
        wts = torch.empty(T, L.K, device=dev)
        o32 = torch.empty(T, H, device=dev)
        a32 = (Y[T:2 * T].float() * 0.25).contiguous()
        setp(on)

        def all_():
            m.route_into(slot, y, img_of(slot, T), True, ids, wts)
            m.experts_comb_into(slot, y, ids, wts, True, a32, o32)  # (= experts + combine unless P4944 folds)
        r = timed(all_)
        setp(())
        return r
    DR = (("base", ()), ("ef", ("moe_ef",)),
          ("all+rot+ef", ("moe_q_all", "moe_q_rot", "moe_ef")), ("all+rot+ef+comb", ("moe_q_all", "moe_q_rot", "moe_ef", "moe_q_comb")),
          ("every", NEW))
    for T in (5, 20):
        r = {nm_: chain_us(4, T, on) for nm_, on in DR}
        print(f"[moe] moe2 drafter EP r0 T {T:2d} random routing: route + experts + combine " +
              " · ".join(f"{nm_} {r[nm_]:.1f}" for nm_, _ in DR) + " µs", flush=True)
    # ---- µs 4: the chain old (merged defaults) vs every wave-2 patch on, TP r0 random routing --------------------------
    for T in (1, 2, 3, 4, 6, 12, 24, 48):
        old, new = chain_us(2, T, ()), chain_us(2, T, NEW)
        y = Y[:T].contiguous()
        ids = torch.empty(T, 6, dtype=torch.int32, device=dev)
        wts = torch.empty(T, 6, device=dev)
        o32 = torch.empty(T, H, device=dev)
        a32 = (Y[T:2 * T].float() * 0.25).contiguous()
        setp(NEW)  # the parts alone (the launch boundary between the route and the experts: chain − parts + one launch)
        m.route_into(2, y, img_of(2, T), True, ids, wts)
        p_rt = timed(lambda: m.route_into(2, y, img_of(2, T), True, ids, wts))
        p_ex = timed(lambda: m.experts_comb_into(2, y, ids, wts, True, a32, o32))
        setp(())
        print(f"[moe] moe2 chain TP r0 T {T:2d} random routing: route + experts + combine old {old:.1f} → every new "
              f"{new:.1f} µs ({new - old:+.1f}); new parts alone route {p_rt:.1f} + experts {p_ex:.1f} (chain − parts "
              f"+ 4.1 = {new - p_rt - p_ex + 4.1:+.1f}: the boundary)", flush=True)
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)

if a.q8:  # its checks, then ms prefill 8192 A16 (as served by default) vs q8, then the end
    q8_checks(2, "TP rank 0")
    q8_checks(0, "EP rank 0")
    if a.no_time or fails:
        print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
        sys.exit(1 if fails else 0)

if a.q8:
    for slot, tag in ((2, "TP"), (0, "EP")):
        S = LAY[slot].slots[slot]
        T, K = 8192, LAY[slot].K
        img = img_of(slot, T)
        ids = torch.empty(T, K, dtype=torch.int32, device=dev)
        wts = torch.empty(T, K, device=dev)
        out = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
        for name, q8 in (("A16", False), ("q8 fp8u", True)):
            ex_ = m.experts8 if q8 else (lambda s_, y_, i_, w_: m.experts(s_, y_, i_, w_, False))

            def all_():
                m.route_into(slot, Y, img, False, ids, wts)
                ex_(slot, Y, ids, wts)
                m.combine_into(slot, ids, EMPTY, out)
            m.route_into(slot, Y, img, False, ids, wts)
            torch.cuda.synchronize()
            nm = m.info(slot)[2]
            us_ex = timed(lambda: ex_(slot, Y, ids, wts), 7)
            us_all = timed(all_, 7)
            tf = nm * 3 * 2 * H * S["ni"] / 1e12
            print(f"[moe] q8 {tag} prefill 8192 {name:8s}: experts {us_ex / 1e3:6.2f} ms ({tf / (us_ex * 1e-6):.1f} "
                  f"TFLOPS) · all {us_all / 1e3:6.2f} ms", flush=True)
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)

# ---- 1. W' ----------------------------------------------------------------------------------------------------------
t1 = time.time()
bad, n = 0, 0
for slot in (0, 3):
    S, seen = MAIN.slots[slot], set()
    for le in range(S["ne"]):
        e = S["e0"] + le
        for mat in (0, 1, 2):
            k2 = MAIN.ku[e] if mat < 2 else MAIN.kd[e]
            if (mat, k2) in seen:
                continue
            seen.add((mat, k2))
            pk, _ = MAIN.packed(slot, le, mat)
            tr = (MAIN.T1, MAIN.T3, MAIN.T2)[mat][e]
            tr = tr[:, S["c0"] // 16:(S["c0"] + S["ni"]) // 16] if mat < 2 else tr[S["c0"] // 16:(S["c0"] + S["ni"]) // 16]
            ref = m.ref_wprime(tr.contiguous().cpu())
            got = m.wprime(pk, S["ni"], k2, mat == 2).float().cpu()
            bad += int((got != ref).sum())
            n += 1
pk, _ = DRAFT.packed(4, 3, 2)
bad += int((m.wprime(pk, I, 8, True).float().cpu() != m.ref_wprime(DRAFT.T2[3].contiguous().cpu())).sum())
ok(bad == 0, f"W': {n + 1} packed matrices (every side × width, EP whole and TP rank-1 slices, the drafter's) == the CPU "
   f"decode, bitwise ({bad} values differ; {time.time() - t1:.0f} s)")

# ---- 2. routing -----------------------------------------------------------------------------------------------------
y24 = Y[:24].contiguous()
ids_d, w_d = route(0, y24, True)
lp_d = m.logits(0, 24)
ids_p, w_p = route(0, y24, False)
lp_p = m.logits(0, 24)
_ = route(0, y24[:1].contiguous(), True)
lp_1 = m.logits(0, 1)
lp_c = m.ref_logits(y24.cpu(), MAIN.router.cpu())
ok(bits_eq(lp_d, lp_p) and bits_eq(lp_d[:1], lp_1) and bits_eq(lp_d.cpu(), lp_c),
   "router logits: dec == prefill kind == T 1 == the CPU's fixed fmaf chain + xor tree (bitwise)")
rid, rw = m.ref_route(lp_d.cpu(), MAIN.bias.cpu(), MAIN.bias_vl.cpu(), IMG[:24].cpu(), 6)
dw = (w_d.cpu() != rw).sum().item()
ulp = ((w_d.cpu().view(torch.int32) - rw.view(torch.int32)).abs().max().item())
ok(torch.equal(ids_d.cpu(), rid) and bits_eq(ids_d, ids_p) and bits_eq(w_d, w_p) and ulp <= 2,
   f"routing: ids == the CPU rule on the kernel's logits, dec == prefill kind; w differ in {dw}/{w_d.numel()} "
   f"(≤ {ulp} fp32 ulp: CUDA vs libm expf / log1pf / sqrt)")
ids_1, w_1 = route(1, y24, True)
ok(bits_eq(ids_1, ids_d) and bits_eq(w_1, w_d), "routing: EP rank 1 == rank 0 (ids, w bitwise)")
noimg = torch.zeros(24, dtype=torch.uint8)
rid0, _ = m.ref_route(lp_d.cpu(), MAIN.bias.cpu(), MAIN.bias_vl.cpu(), noimg, 6)
ok(not torch.equal(rid0, rid), "routing: image rows take bias_vl (their choice differs from bias for some row)")


# ---- 3. plan --------------------------------------------------------------------------------------------------------
def plan_check(slot, T, ids, dec):
    S, K = LAY[slot].slots[slot], LAY[slot].K
    P = T * K
    info = m.info(slot)
    mem = m.members(slot, info[2]).cpu()
    lid = m.lid(slot, P).cpu()
    idf = ids.flatten().cpu()
    exp_l = torch.where((idf >= S["e0"]) & (idf < S["e0"] + S["ne"]), idf - S["e0"], torch.full_like(idf, -1))
    el, ml, ll = exp_l.tolist(), mem.tolist(), lid.tolist()
    want = sorted((el[p], p) for p in range(P) if el[p] >= 0)
    its = m.items(slot, info[0]).cpu().tolist()
    R = 16 if dec else 64
    cover = []
    for e, f, c, _ in its:
        cover += list(range(f, f + c))
        if c > R or c < 1 or any(ll[ml[x]] != e for x in range(f, f + c)):
            return False
    return (ll == el and [p for _, p in want] == ml and cover == list(range(len(want)))
            and info[1] == len(set(e for e, _ in want)))


route(0, y24, True)  # slot 0's plan is the last call's (T 1 above): plan these 24 rows again
ok(plan_check(0, 24, ids_d, True), "plan (dec 24, EP rank 0): local ids, members by (local expert, pair), items ≤ 16")
ids_8k, w_8k = route(0, Y, False)
ok(plan_check(0, 8192, ids_8k, False), "plan (prefill 8192, EP rank 0): the same rule, items ≤ 64")
m.plan_ids(2, ids_8k, w_8k, False)
ok(plan_check(2, 8192, ids_8k, False), "moe_plan_ids (prefill 8192, TP rank 0): every pair, the same rule")

# ---- 4. experts through the raw probe -------------------------------------------------------------------------------
HADS = 0.088388347648


def fwht64(x):  # unnormalized 128-blocks along the last dim, fp64
    sh = x.shape
    x = x.double().reshape(-1, sh[-1] // 128, 128)
    s = 1
    while s < 128:
        x = x.view(*x.shape[:-1], 128 // (2 * s), 2, s)
        lo, hi = x[..., 0, :], x[..., 1, :]
        x = torch.stack((lo + hi, lo - hi), dim=-2).reshape(*x.shape[:-3], 128)
        s *= 2
    return x.reshape(sh)


def probe(slot, y, dec, sample=None):
    L, S = LAY[slot], LAY[slot].slots[slot]
    T, K, ni = y.shape[0], L.K, S["ni"]
    P = T * K
    ru = torch.zeros(P, 2, ni, device=dev)
    rd = torch.zeros(P, H, device=dev)
    m.raw(ru, rd)
    ids, wts = route(slot, y, dec)
    m.experts(slot, y, ids, wts, dec)
    out = torch.empty(T, H, device=dev)
    m.combine_into(slot, ids, EMPTY, out)
    torch.cuda.synchronize()
    m.raw(EMPTY, EMPTY)
    info = m.info(slot)
    nm = info[2]
    mem = m.members(slot, nm).long()
    le = m.lid(slot, P).long()[mem]
    e = le + S["e0"]
    xd = m.xd(slot, nm).float()
    dq = m.dq(slot, P)
    sel = torch.arange(nm, device=dev) if sample is None else torch.randperm(nm, device=dev, generator=gen)[:sample].sort()[0]
    ms = sel.cpu()
    c0 = S["c0"]
    # the up epilogue on the raw sums (CPU) vs xd
    ec = e[sel]
    rx = m.ref_up_epi(ru[sel].cpu(), L.svh1[ec, c0:c0 + ni].float().cpu(), L.svh3[ec, c0:c0 + ni].float().cpu(),
                      L.suh2[ec, c0:c0 + ni].float().cpu(), wts.flatten()[mem[sel]].cpu())
    dblk = (rx.view(-1, ni // 128, 128) != xd[sel].cpu().view(-1, ni // 128, 128)).any(-1)
    rel_x = float(((rx - xd[sel].cpu()).norm() / rx.norm()))
    # the down epilogue / combine: exact
    rq = m.ref_dn_epi(rd[sel].cpu(), L.svh2[ec].float().cpu())
    dq_bad = int((rq != dq[mem[sel]].float().cpu()).sum())
    # the MMA sums vs fp64 GEMMs on the exact operands (16 members)
    worst_u = worst_d = 0.0
    for i in sel[:16].tolist():
        t, ex = int(mem[i]) // K, int(e[i])
        ll = ex - S["e0"]
        xr = y[t].float().cpu().unsqueeze(0)
        for mat, suh in ((0, L.suh1), (1, L.suh3)):
            xh = m.ref_rotate(xr, suh[ex].float().cpu().unsqueeze(0)).to(dev).double()
            pk, k2 = L.packed(slot, ll, mat)
            g64 = (xh @ m.wprime(pk, ni, k2, False).double())[0]
            worst_u = max(worst_u, float((g64 - ru[i, mat].double()).norm() / g64.norm()))
        pk, k2 = L.packed(slot, ll, 2)
        d64 = (xd[i].double().unsqueeze(0) @ m.wprime(pk, ni, k2, True).double())[0]
        worst_d = max(worst_d, float((d64 - rd[i].double()).norm() / d64.norm()))
    # combine: exact (all rows)
    rc = m.ref_combine(dq.float().cpu(), ids.cpu(), S["e0"], S["ne"], EMPTY_C)
    out_bad = int((rc != out.cpu()).sum())
    return dict(nm=nm, n=len(ms), dblk=int(dblk.sum()), nblk=dblk.numel(), rel_x=rel_x, dq_bad=dq_bad, wu=worst_u,
                wd=worst_d, out_bad=out_bad)


for T, dec, smp in ((24, True, None), (8192, False, 512)):
    t1 = time.time()
    r = probe(0, Y[:T].contiguous(), dec, smp)
    kind = "dec" if dec else "prefill"
    ok(r["wu"] < 1e-5 and r["wd"] < 1e-5,
       f"{kind} {T} (EP rank 0, {r['nm']} members): MMA sums vs fp64 GEMMs on the exact operands, rel ≤ "
       f"{max(r['wu'], r['wd']):.1e} (up / down)")
    ok(r["dblk"] <= max(2, r["nblk"] // 200),
       f"{kind} {T}: xd vs the CPU epilogue on the raw sums — {r['dblk']}/{r['nblk']} 128-blocks differ (expf ulps; "
       f"rel {r['rel_x']:.1e})")
    ok(r["dq_bad"] == 0 and r["out_bad"] == 0,
       f"{kind} {T}: dq ({r['n']} members) and out (all rows) == the CPU down epilogue / expert-order combine, bitwise "
       f"({r['dq_bad']} / {r['out_bad']} differ; {time.time() - t1:.0f} s)")


# ---- 5. vs the official formula (fp64) --------------------------------------------------------------------------------
def ref_rows(L, y, ids, wts):
    """the official MoE on W_eff (fp64 GEMMs; bf16 at the linears' outputs, a; the expert sum fp32 in id order)"""
    T, K = ids.shape
    out = torch.zeros(T, H, dtype=torch.float32, device=dev)
    for t in range(T):
        x = y[t].double()
        for k in sorted(range(K), key=lambda k: int(ids[t, k])):
            e, w = int(ids[t, k]), wts[t, k].float()
            le = e - (e // (L.E // 2)) * (L.E // 2)
            slot = [s for s in L.slots if L.slots[s]["split"] == 0 and L.slots[s]["e0"] <= e < L.slots[s]["e0"] + L.slots[s]["ne"]][0]

            def lin(v, mat, suh, svh):
                pk, k2 = L.packed(slot, le, mat)
                wp = m.wprime(pk, I, k2, mat == 2).double()
                return (fwht64(fwht64(v * suh.double()) @ wp) / 128 * svh.double()).float()
            g = lin(x, 0, L.suh1[e], L.svh1[e]).bfloat16().float()
            u = lin(x, 1, L.suh3[e], L.svh3[e]).bfloat16().float()
            u = u.clamp(-10, 10)
            g = g.clamp(max=10)
            av = (w * (g / (1 + torch.exp(-g)) * u)).bfloat16().float()
            d = lin(av.double(), 2, L.suh2[e], L.svh2[e]).bfloat16().float()
            out[t] = out[t] + d
    return out


def rel(x, r):
    return float((x.double() - r.double()).norm() / r.double().norm())


t1 = time.time()
y8 = Y[:8].contiguous()
ids0, w0, o0 = forward(0, y8, True)
_, _, o1 = forward(1, y8, True)
_, _, o2 = forward(2, y8, True)
_, _, o3 = forward(3, y8, True)
rf = ref_rows(MAIN, y8, ids0, w0)
ok(rel(o0 + o1, rf) < 1e-2 and rel(o2 + o3, rf) < 1e-2,
   f"MoE vs the official formula (fp64, 8 rows): EP rel {rel(o0 + o1, rf):.1e}, TP rel {rel(o2 + o3, rf):.1e}, "
   f"EP vs TP {rel(o2 + o3, o0 + o1):.1e} ({time.time() - t1:.0f} s)")
y4 = Y[:4].contiguous()
idsd, wd_, od4 = forward(4, y4, True)
_, _, od5 = forward(5, y4, True)
rfd = ref_rows(DRAFT, y4, idsd, wd_)
ok(rel(od4 + od5, rfd) < 1e-2, f"drafter MoE (128 top-3, K 4) vs the official formula (fp64, 4 rows): rel "
   f"{rel(od4 + od5, rfd):.1e}")


# ---- 6. bits --------------------------------------------------------------------------------------------------------
def bits(slot, tag):
    t1 = time.time()
    y24 = Y[:24].contiguous()
    i24, w24, o24 = forward(slot, y24, True)
    alone = all(bits_eq(forward(slot, y24[t:t + 1].contiguous(), True, t)[2], o24[t:t + 1]) for t in range(24))
    _, _, op = forward(slot, y24, False)
    res = [alone, bits_eq(op, o24)]
    if slot in (0, 2):
        _, _, o8k = forward(slot, Y, False)
        _, _, oa = forward(slot, Y[:4096].contiguous(), False)
        _, _, ob = forward(slot, Y[4096:].contiguous(), False, 4096)
        m.poison(slot)
        _, _, o8p = forward(slot, Y, False)
        m.poison(slot)
        _, _, o24p = forward(slot, y24, True)
        res += [bits_eq(o8k[:24], o24), bits_eq(torch.cat([oa, ob]), o8k), bits_eq(o8p, o8k), bits_eq(o24p, o24)]
    ok(all(res), f"{tag}: dec rows alone == batched (24), dec == prefill kind" +
       (", prefill 8192 rows == dec, 2 × 4096 == 8192, poisoned + repeated (prefill 8192, dec 24)" if len(res) > 2 else "")
       + f" — bitwise {res} ({time.time() - t1:.0f} s)")


bits(0, "EP rank 0")
bits(2, "TP rank 0")

y20 = Y[:20].contiguous()
o20 = forward(4, y20, True)[2]
ok(all(bits_eq(forward(4, y20[t:t + 1].contiguous(), True)[2], o20[t:t + 1]) for t in range(20)) and
   bits_eq(forward(4, y20, False)[2], o20), "drafter: dec rows alone == batched (20), dec == prefill kind — bitwise")


# ---- --pf-ab / --route-tc: the prompt-chunk patches (P4750 …) ---------------------------------------------------------
XHF = []  # P4970's full-size xh (the "xhfull" arm: one range, its own buffer of every pair; tests only)


def set_arm(arm, on):
    for nm_ in arm.split("+"):
        if nm_ == "xhfull":
            if on and not XHF:
                XHF.append(torch.empty(8192 * 6, 2 * H, dtype=torch.float16, device=dev))
            m.xh_ext(XHF[0] if on else EMPTY, 8192 * 6 if on else 0)
        else:
            m.patch(nm_, on)


def pf_out(slot, ids, wts, y=None):  # experts + combine fp32 / bf16 at 8192 rows (or y's), dq
    T = ids.shape[0]
    y = Y if y is None else y
    m.poison(slot)
    m.experts(slot, y, ids, wts, False)
    of = torch.empty(T, H, device=dev)
    ob = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
    m.combine_into(slot, ids, EMPTY, of)
    m.combine_into(slot, ids, EMPTY, ob)
    loc = m.lid(slot, T * LAY[slot].K) >= 0  # dq: this rank's pairs only (moe.h: another rank's rows are not written)
    return of, ob, m.dq(slot, T * LAY[slot].K)[loc]


def stage_ms(slot, ids, wts):  # rot | up | down of one call (cumulative launch sets)
    st_ = {}
    for mk in (2, 6, 14):
        m.stages(mk)
        st_[mk] = timed(lambda: m.experts(slot, Y, ids, wts, False), 7)
    m.stages(31)
    return dict(rot=st_[2], up=st_[6] - st_[2], down=st_[14] - st_[6])


def timed_ab(fn, arm, rounds=3, n=7, setter=None):
    """fn off vs on (arm's patches; or setter(on)), each captured as its own graph, replays alternated: rounds × n each
    (L2 flushed before each) → the two medians (µs)"""
    gs = []
    setter = setter or (lambda on: set_arm(arm, on))
    for on in (False, True):
        setter(on)
        torch.cuda.synchronize()
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            fn()
        torch.cuda.current_stream().wait_stream(s_)
        g_ = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_):
            fn()
        gs.append(g_)
    setter(False)
    ts = [[], []]
    for _ in range(rounds):
        for k_, g_ in enumerate(gs):
            for _ in range(n):
                torch.amax(flush, dim=0, out=fsink)
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                e0.record()
                g_.replay()
                e1.record()
                torch.cuda.synchronize()
                ts[k_].append(e0.elapsed_time(e1))
    return statistics.median(ts[0]) * 1e3, statistics.median(ts[1]) * 1e3


if a.pf_ab or a.route_tc or a.ko or a.route_ab:
    for _p in filter(None, a.patches.split(",")):
        m.patch(_p.lstrip("+-"), _p.startswith("-"))  # back to the defaults for the arms
    for _p in filter(None, a.pf_base.split(",")):
        m.patch(_p.lstrip("+-"), not _p.startswith("-"))
        print(f"[moe] pf-base {_p} on both sides of every arm", flush=True)
    arms = [x.lstrip("=") for x in a.pf_ab.split(";") if x]
    bits_only = {x[1:] for x in a.pf_ab.split(";") if x.startswith("=")}  # '=a': bits only (timed in a log already)
    for slot, tag in ((2, "TP"), (0, "EP")):
        if not arms:
            break
        T, K = 8192, LAY[slot].K
        ids, wts = route(slot, Y, False)
        torch.cuda.synchronize()
        nm_ = m.info(slot)[2]
        tf = nm_ * 3 * 2 * H * LAY[slot].slots[slot]["ni"] / 1e12
        base = pf_out(slot, ids, wts)
        for arm in arms:
            set_arm(arm, True)
            got = pf_out(slot, ids, wts)
            set_arm(arm, False)
            eq = [bits_eq(x, y) for x, y in zip(base, got)]
            ok(all(eq), f"{arm} {tag} prompt 8192: out fp32 / out bf16 / dq == off, bitwise {eq} "
               f"({int((base[0] != got[0]).sum())} out values differ)")
            del got
        if slot != 2:
            continue  # ms: TP rank 0 (the engine's split)
        for arm in arms:  # experts off vs on alternated (3 rounds × 7), and the down alone the same way
            if arm in bits_only:
                continue
            t_off, t_on = timed_ab(lambda: m.experts(slot, Y, ids, wts, False), arm, rounds=a.ab_rounds)
            m.stages(8)
            d_off, d_on = timed_ab(lambda: m.experts(slot, Y, ids, wts, False), arm, rounds=a.ab_rounds)
            m.stages(31)
            print(f"[moe] pf-ab {tag} +{arm} (alternated, median of {7 * a.ab_rounds} each): experts {t_off / 1e3:.2f} → {t_on / 1e3:.2f} ms "
                  f"({(t_on - t_off) / 1e3:+.2f}; FLOP floor {tf / TFS * 1e3:.2f}) · the down alone {d_off / 1e3:.2f} → "
                  f"{d_on / 1e3:.2f} ms ({(d_on - d_off) / 1e3:+.2f})", flush=True)
            if a.stages_on:
                set_arm(arm, True)
                st = stage_ms(slot, ids, wts)
                set_arm(arm, False)
                print(f"[moe] pf-ab {tag} +{arm} stages (on): rot {st['rot'] / 1e3:.2f} | up {st['up'] / 1e3:.2f} | down "
                      f"{st['down'] / 1e3:.2f} ms", flush=True)
        if slot == 2 and a.pf_t:  # the final chunk's row counts (layers 20 … 39), TP rank 0
            ni_ = LAY[slot].slots[slot]["ni"]
            for T2 in [int(x) for x in a.pf_t.split(",") if x]:
                y2 = Y[:T2].contiguous()
                ids2, wts2 = route(slot, y2, False)
                torch.cuda.synchronize()
                info2 = m.info(slot)
                les2 = torch.unique(m.lid(slot, T2 * K)[m.members(slot, info2[2]).long()]).to(torch.int32)
                wb = local_bytes(slot, les2.tolist())
                ab = wb + info2[2] * (2 * 4 * H + 2 * 2 * ni_ + 2 * H) + T2 * 2 * H  # + xh w/r, xd w/r, dq w, y once
                tf2 = info2[2] * 3 * 2 * H * ni_ / 1e12
                b2 = pf_out(slot, ids2, wts2, y2)
                for arm in arms:
                    if arm in bits_only:
                        continue
                    set_arm(arm, True)
                    g2 = pf_out(slot, ids2, wts2, y2)
                    set_arm(arm, False)
                    eq = [bits_eq(x, y) for x, y in zip(b2, g2)]
                    ok(all(eq), f"{arm} TP prompt {T2}: out fp32 / out bf16 / dq == off, bitwise {eq}")
                    t_off, t_on = timed_ab(lambda: m.experts(slot, y2, ids2, wts2, False), arm, rounds=a.ab_rounds)
                    print(f"[moe] pf-t TP {T2} rows ({info2[2]} pairs, {len(les2)} experts, {info2[0]} items) +{arm}: "
                          f"experts {t_off / 1e3:.2f} → {t_on / 1e3:.2f} ms ({(t_on - t_off) / 1e3:+.2f}) · weight-byte "
                          f"floor {wb / GBS * 1e3:.2f} · all-bytes floor {ab / GBS * 1e3:.2f} · MMA floor "
                          f"{tf2 / TFS * 1e3:.2f} ms ({t_off / 1e3 / (max(ab / GBS, tf2 / TFS) * 1e3):.2f}× → "
                          f"{t_on / 1e3 / (max(ab / GBS, tf2 / TFS) * 1e3):.2f}× the larger)", flush=True)
                del b2
        del base
    for arm in [x for x in a.route_ab.split(";") if x]:  # prompt-kind route arms (TP rank 0)
        slot = 2
        for T2 in [8192, 4096] + [int(x) for x in a.pf_t.split(",") if x]:
            y2 = Y[:T2].contiguous()
            img2 = img_of(slot, T2)
            outs = []
            for on in (False, True):
                set_arm(arm, on)
                ii, ww = route(slot, y2, False)
                torch.cuda.synchronize()
                inf = m.info(slot)
                outs.append((m.logits(slot, T2).clone(), ii, ww, m.members(slot, inf[2]).clone(), m.items(slot, inf[0]).clone()))
            set_arm(arm, False)
            eq = [bits_eq(x, y) for x, y in zip(*outs)]
            ok(all(eq), f"route {arm} TP prompt {T2}: logits / ids / w / members / items == off, bitwise {eq}")
            ids3, wts3 = torch.empty(T2, 6, dtype=torch.int32, device=dev), torch.empty(T2, 6, device=dev)
            r_off, r_on = timed_ab(lambda: m.route_into(slot, y2, img2, False, ids3, wts3), arm)
            print(f"[moe] route-ab TP {T2} rows +{arm} (alternated, median of 21 each): route (router + top-6 + plan) "
                  f"{r_off / 1e3:.3f} → {r_on / 1e3:.3f} ms ({(r_on - r_off) / 1e3:+.3f}; the router's FMA floor "
                  f"{T2 * 384 * H / 12.8e12 * 1e3:.3f} ms at 128 FMA / clk / SM × 48 × 2.09 GHz)", flush=True)
    if a.ko:  # the base up / down vs knockout forms, each stage alone (TP rank 0, 8192 rows; moe.cu PLUS_KO_LIST)
        slot = 2
        ids, wts = route(slot, Y, False)
        m.experts(slot, Y, ids, wts, False)  # xh / xd filled once (the up alone reads the last range's xh)
        torch.cuda.synchronize()
        for part in filter(None, a.ko.split(";")):
            side, masks = part.split(":")
            mk = 4 if side == "up" else 8
            for ko in [int(x) for x in masks.split(",") if x]:
                m.stages(mk)
                kw = (ko, 0) if side == "up" else (0, ko)
                t_b, t_k = timed_ab(lambda: m.experts(slot, Y, ids, wts, False), "",
                                    setter=lambda on: m.ko_pf(*(kw if on else (0, 0))))
                m.stages(31)
                print(f"[moe] ko TP {side} alone, knockout {ko:3d} (alternated, median of 21 each): {t_b / 1e3:.2f} → "
                      f"{t_k / 1e3:.2f} ms ({(t_k - t_b) / 1e3:+.2f})", flush=True)
        m.ko_pf(0, 0)
    if a.route_tc:
        t1 = time.time()
        slot, T = 2, 8192
        img = img_of(slot, T)
        ids_b, w_b = route(slot, Y, False)
        lp_b = m.logits(slot, T)
        m.patch("moe_route_tc", True)
        ids_t, w_t = route(slot, Y, False)
        lp_t = m.logits(slot, T)
        _ = route(slot, Y[:24].contiguous(), False)
        lp_24 = m.logits(slot, 24)
        _ = route(slot, Y[:4096].contiguous(), False)
        lp_a = m.logits(slot, 4096)
        _ = route(slot, Y[4096:].contiguous(), False, 4096)
        lp_c = m.logits(slot, 4096)
        ok(bits_eq(lp_24, lp_t[:24]) and bits_eq(torch.cat([lp_a, lp_c]), lp_t),
           "route_tc: logits rows of 24 / 2 × 4096 == the same rows inside 8192 (bitwise: row-wise, batch invariant)")
        ok(not bits_eq(lp_b, lp_t), "route_tc: the logits differ from the dec chain's (another sum order: the prefill rule)")
        rt_b = rt_t = None
        m.patch("moe_route_tc", False)
        W64 = MAIN.router.double()
        Wa = MAIN.router.double().abs()
        bias, bias_vl = MAIN.bias.double(), MAIN.bias_vl.double()

        def choose(l, rows):  # the official rule on fp64 logits → ids [n, 6], the 6th − 7th gap
            sp = torch.where(l > 20, l, torch.log1p(torch.exp(l)))
            sc_ = sp.sqrt() + torch.where(IMG[rows].bool()[:, None], bias_vl[None], bias[None])
            v, i = torch.sort(sc_, dim=1, descending=True, stable=True)
            return i[:, :6].sort(dim=1).values, (v[:, 5] - v[:, 6])

        def prec(tag, y, n=2048):
            for on in (False, True):
                m.patch("moe_route_tc", on)
                ii, _ = route(slot, y, False)
                lp = m.logits(slot, y.shape[0])
                if on:
                    lpt, idt = lp, ii
                else:
                    lpb, idb = lp, ii
            m.patch("moe_route_tc", False)
            rows = torch.arange(n, device=dev)
            yd = y[:n].double()
            res, l64, sabs = {}, 0, 0
            for h in range(2):
                ks = slice(h * 2560, (h + 1) * 2560)
                r64 = yd[:, ks] @ W64[:, ks].T
                sab = yd[:, ks].abs() @ Wa[:, ks].T
                l64, sabs = l64 + r64, sabs + sab
                u = sab * 2.0 ** -24
                for nm2, lp in (("base", lpb), ("tc", lpt)):
                    e = (lp[:n, h].double() - r64).abs() / u.clamp_min(1e-300)
                    res[(nm2, h)] = (float(e.max()), float(e.pow(2).mean().sqrt()), float(e.mean()))
            u = sabs * 2.0 ** -24
            full = {}
            for nm2, lp in (("base", lpb), ("tc", lpt)):
                lf = (lp[:n, 0] + lp[:n, 1]).double()  # route_row's fp32 add of the halves
                e = (lf - l64).abs() / u
                full[nm2] = (float(e.max()), float(e.pow(2).mean().sqrt()))
            i64, gap = choose(l64, rows)
            ib, it_ = idb[:n].long().sort(dim=1).values, idt[:n].long().sort(dim=1).values
            db, dt = (ib != i64).any(1), (it_ != i64).any(1)
            dbt = (idb.long().sort(dim=1).values != idt.long().sort(dim=1).values).any(1)
            near = gap < 1e-6
            print(f"[moe] route_tc {tag}: |logit − fp64| in fp32 ulps of Σ|x·w| (max / rms / mean) — half 0 base "
                  f"{res[('base', 0)][0]:.2f} / {res[('base', 0)][1]:.3f} / {res[('base', 0)][2]:.3f}, tc {res[('tc', 0)][0]:.2f} / "
                  f"{res[('tc', 0)][1]:.3f} / {res[('tc', 0)][2]:.3f}; half 1 base {res[('base', 1)][0]:.2f} / "
                  f"{res[('base', 1)][1]:.3f} / {res[('base', 1)][2]:.3f}, tc {res[('tc', 1)][0]:.2f} / {res[('tc', 1)][1]:.3f} / "
                  f"{res[('tc', 1)][2]:.3f}; full logit (halves added) base {full['base'][0]:.2f} / {full['base'][1]:.3f}, tc "
                  f"{full['tc'][0]:.2f} / {full['tc'][1]:.3f}", flush=True)
            print(f"[moe] route_tc {tag}: top-6 set ≠ the fp64 choice in {int(db.sum())} (base) / {int(dt.sum())} (tc) of {n} "
                  f"rows; base ≠ tc in {int(dbt.sum())} of {y.shape[0]} rows; fp64 6th − 7th score gap < 1e-6 in "
                  f"{int(near.sum())} rows (min gap {float(gap.min()):.2e}; rows ≠ fp64 among them base "
                  f"{int((db & near).sum())}, tc {int((dt & near).sum())})", flush=True)
            return max(res[('tc', 0)][1], res[('tc', 1)][1]) <= max(res[('base', 0)][1], res[('base', 1)][1]) and \
                full['tc'][1] <= full['base'][1], int(dt.sum()) <= int(db.sum())

        g2 = torch.Generator(device=dev).manual_seed(a.seed + 7)
        yo = Y.float()
        ch = torch.randperm(H, device=dev, generator=g2)[:8]
        yo[:, ch] *= 40.0  # outlier channels (massive activations)
        yo *= torch.exp(torch.randn(8192, 1, device=dev, generator=g2) * 0.5)  # row-norm spread
        yo = yo.bfloat16().contiguous()
        r1 = prec("random rows", Y)
        r2 = prec("outlier rows", yo)
        ok(r1[0] and r2[0], "route_tc: the tensor-core logits' rms error vs fp64 (each half, and the full logit) ≤ the "
           "base chain's on both row sets")
        ok(r1[1] and r2[1], "route_tc: top-6 sets ≠ fp64 for no more rows than the base chain (2048 rows, both sets)")
        ids2, wts2 = torch.empty(T, 6, dtype=torch.int32, device=dev), torch.empty(T, 6, device=dev)
        r_off, r_on = timed_ab(lambda: m.route_into(slot, Y, img, False, ids2, wts2), "moe_route_tc")
        print(f"[moe] route_tc (alternated, median of 21 each): route (router + top-6 + plan) prefill 8192 "
              f"{r_off / 1e3:.3f} → {r_on / 1e3:.3f} ms ({(r_on - r_off) / 1e3:+.3f}; tensor-core floor of the router "
              f"{8192 * 384 * 5120 * 2 / TFS * 1e3:.3f} ms)", flush=True)
        print(f"[moe] route_tc done ({time.time() - t1:.0f} s)", flush=True)
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)

if a.no_time or fails:
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)

# ---- 7. ms ----------------------------------------------------------------------------------------------------------
RB = 384 * H * 2
for slot, tag in ((0, "EP"), (2, "TP")):
    for T in (1, 6, 24):
        r = case(slot, T, True)
        print(f"[moe] {tag} dec M {T:2d}: {r['ne']:3d} local experts, {r['nm']:3d} pairs · experts {r['ex']:7.1f} µs · "
              f"floor {r['fl']:6.1f} µs ({r['ex'] / r['fl']:.2f}×) · plain read {r['rd']:6.1f} µs · route {r['rt']:5.1f} "
              f"µs (router floor {RB / GBS * 1e6:.1f}) · combine {r['cb']:5.1f} µs · all {r['all']:7.1f} µs "
              f"({r['all'] / r['fl']:.2f}× floor)", flush=True)
    r = case(slot, 8192, False)
    print(f"[moe] {tag} prefill 8192: {r['ne']} local experts, {r['nm']} pairs, {r['items']} items · experts "
          f"{r['ex'] / 1e3:.2f} ms · {r['tf']:.2f} TFLOP → {r['tf'] / (r['ex'] * 1e-6):.1f} TFLOPS (FLOP floor "
          f"{r['tf'] / TFS * 1e3:.2f} ms, {r['ex'] * 1e-3 / (r['tf'] / TFS * 1e3):.2f}×) · byte floor {r['fl'] / 1e3:.2f} ms · "
          f"route {r['rt'] / 1e3:.2f} ms · combine {r['cb'] / 1e3:.2f} ms · all {r['all'] / 1e3:.2f} ms", flush=True)
if a.routes:
    win = torch.frombuffer(bytearray(open(a.routes, "rb").read()), dtype=torch.int16).view(-1, 6, 6).to(torch.int32)
    for slot, tag in ((0, "EP"), (2, "TP")):
        for M, nwin in ((6, 1), (24, 4)):
            rs = []
            for j in range(5):
                ii = torch.cat([win[(5 * j + q) * 7 % win.shape[0]] for q in range(nwin)]).to(dev).contiguous()
                rs.append(case(slot, M, True, ids_in=ii))
            ex, fl, ne = (statistics.mean(r[k] for r in rs) for k in ("ex", "fl", "ne"))
            print(f"[moe] {tag} dec M {M:2d} real routing (layer 10, 5 windows): {ne:.1f} local experts · experts "
                  f"{ex:7.1f} µs · floor {fl:6.1f} µs ({ex / fl:.2f}×)", flush=True)
    if a.small:  # one sequence's verify widths: the first M rows of a window (TP rank 0, as the engine runs)
        for M in (1, 2, 3, 4, 5, 6):
            rs = [case(2, M, True, ids_in=win[(5 * j) * 7 % win.shape[0]][:M].to(dev).contiguous()) for j in range(5)]
            ex, fl, ne, rd, it = (statistics.mean(r[k] for r in rs) for k in ("ex", "fl", "ne", "rd", "items"))
            print(f"[moe] TP dec M {M} real routing (first {M} rows of 5 windows): {ne:.1f} experts, {it:.1f} items · "
                  f"experts {ex:6.1f} µs · floor {fl:6.1f} µs ({ex / fl:.2f}×) · plain read {rd:6.1f} µs "
                  f"({ex / rd:.2f}× it)", flush=True)
for T in (5, 20):
    r = case(4, T, True)
    print(f"[moe] drafter EP dec M {T:2d}: {r['ne']:3d} local experts · experts {r['ex']:6.1f} µs · floor {r['fl']:6.1f} µs "
          f"({r['ex'] / r['fl']:.2f}×) · route {r['rt']:5.1f} µs · all {r['all']:6.1f} µs", flush=True)
print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
sys.exit(1 if fails else 0)
