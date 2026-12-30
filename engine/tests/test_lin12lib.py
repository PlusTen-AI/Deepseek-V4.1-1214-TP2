#!/usr/bin/env python3
"""test_lin12lib.py — the linear library's 12-bit copy paths P774 lin12_exc, P775 lin12_split_pf, P776 lin12_add and P777
lin_dec_deep on random weights, in any engine's tree (no checkpoint; built through tests/bind/tune.cpp like
tools/tune.py). Each case runs the patch off (the path it replaces) and on in one process and compares every output
byte; ms per call.
  python3 engine/tests/test_lin12lib.py [--build] [--no-time] [--only exc,split,add,addt,base,parts,deep,dec,cmp]
  (addt: add's ms; base: the replaced split path's ms and the split-1 shared down's)
  exc    P774: a 3072 × 6912 matrix with 22 % dead columns (2^-18 below the rest — Hy4.1's layer-0 dense down, rank half):
         off = the 12-bit copy (every dead value an exception), on = the copy refused (the bf16 copy alone); M 1 / 8 / 32
         (decode kernel, weights cold) and 200 / 8192 (prefill) bitwise equal, and equal to a bf16-only Lin. A normal
         matrix (no dead columns) keeps its copy with the patch on.
  split  P775: 12-bit-only Lins with K splits — bf16 outputs 768 × 3072 (split 2: a shared expert's gate / up rank half;
         Row and Small), 512 × 3072 split 3 / 4, 256 × 2560 split 5 / 8 (off = 64-row passes of the decode kernel);
         fp32 outputs 144 × 3072 split 8 (idx.proj), 1024 × 4096 split 2 (off = the splits through y) — on = P098's
         kernel in a cluster: M 129 / 200 / 2048 / 8192 bitwise; ms on at the engine's M (base: the replaced ms).
  add    P776: lin_forward_add vs bf16(fadd(float(add), lin_forward_f32)) (torch's IEEE fp32 add, round to nearest even)
         — 3072 × 1536 (Hy4.1's latent up) at M 200 / 8192, and 768 × 3072 split 2 (P775's epilogue) at M 8192;
         ms at 2048 (a lane's call): old = lin_forward_f32 (+ the add pass, by its bytes), new = lin_forward_add.
  dec    (--only dec) the decode shapes (rank halves, 12-bit copies, weights cold) at M 1 / 8 / 32: warps a CTA 1 / 2
         (P115 / P165's kernel) vs 4 (lin_kernel), bitwise; the shared gate ‖ up as one P671 launch vs two calls;
         ms against the byte floor (237 GB/s).
  parts  the shared gate ‖ up as one lin_forward_parts call == two lin_forward calls at M 1 … 8192 (P115 off).
  deep   P777: decode 12-bit grids ≤ one CTA an SM, off == on at M 1 / 8 / 32 / 64; ms on at 1 / 8 / 32 (off: recorded).
  ws     (--only ws) P781 lin12_ws (warp-specialized 256 × 128 tiles): == the current path (P098 with P900's table;
         P778 / P779's GLU) at M 129 … 8192 — Hy4.1's split-1 lane shapes (qkva, ldown, shared down, idx.iq, dense gate),
         the shared expert's GLU (split 2), odd shapes and planted exceptions; ms of WS_T's rows
  s2     (--only s2) P779 lin12_cl_sum (split 2) / P780 lin12_seq (splits 3+ forced): == the current path at M 300 / 2048 / 8192
         (GLU, bf16, add, fp32 shapes); ms: Hy4.1's GLU 768 × 3072 S 2 and idx.proj 144 × 3072 S 8 at 2048, router
         512 × 3072 S 4 at 1024.
  cmp    (--only cmp, timing only) the 12-bit copy's prefill kernel (P098, P775) vs the bf16 copy's (P004 / the base
         K-split kernel) at M 8192 on Hy4.1's BF16 shapes (rank halves), each pair bitwise equal; TF/s against bf16 103.
--build: compile only."""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--only", default="exc,split,add,addt,base,parts,deep,glu,bias")
a = ap.parse_args()
# --only ws: the library with its test forms (P781's knockouts: tests/bind/linear_tf.cu = linear.cu + PLUS_LIN_TEST_FORMS)
LIN_SRC = "tests/bind/linear_tf.cu" if "ws" in a.only.split(",") else "src/kernels/linear/linear.cu"
LM = ext.load("tune", [LIN_SRC, "src/core/weights.cc", "src/model/patches.cc"], log="/tmp/build-tune.log")
if a.build:
    print("[lin12] built")
    sys.exit(0)

torch.manual_seed(0)
BF16, NONE, BOTH, ONLY = 0, 0, 1, 2
COLD = 256 << 20
dev = torch.device("cuda")
fails = []


def say(s):
    print(f"[lin12] {s}", flush=True)


def check(name, ok, extra=""):
    say(f"{name}: {'ok' if ok else 'FAIL'}{' · ' + extra if extra else ''}")
    if not ok:
        fails.append(name)


def same(u, v):
    return torch.equal(u.contiguous().view(torch.uint8), v.contiguous().view(torch.uint8))


def make(w, mode, split=0):
    return LM.make(BF16, w.view(torch.uint8), torch.empty(0, dtype=torch.uint8), w.shape[1], split, mode)


def x_of(k, M=8192):
    return torch.randn(M, k, device=dev).bfloat16().contiguous()


def ms(groups, x, M, f32=False, iters=None):
    it = iters or (200 if M <= 64 else 20)
    return min(LM.bench(groups, x, M, f32, it) for _ in range(3))


def run(h, x, M, f32=False):
    return LM.run([h], x, M, f32)[0]


only = set(a.only.split(","))

# ---- P774 lin12_exc -------------------------------------------------------------------------------------------------
if "exc" in only:
    n, k = 3072, 6912
    w = torch.randn(n, k) * 0.01
    dead = torch.rand(k) < 0.22
    w[:, dead] = torch.randn(n, int(dead.sum())) * 4e-8
    w = w.bfloat16()
    ng = 1 if a.no_time else max(1, COLD // (n * k * 2) + 1)
    LM.patch_set("lin12_exc", False)
    off = [make(w, ONLY)] + ([] if a.no_time else [make(w, ONLY) for _ in range(ng - 1)])
    LM.patch_set("lin12_exc", True)
    on = [make(w, ONLY)] + ([] if a.no_time else [make(w, ONLY) for _ in range(ng - 1)])
    ref = make(w, NONE)
    i_off, i_on = LM.info(off[0]), LM.info(on[0])  # n, k, split, npad, bf16 copy, 12-bit copy
    check("exc copies", i_off[5] == 1 and i_off[4] == 0 and i_on[5] == 0 and i_on[4] == 1,
          f"off: 12-bit {i_off[5]} bf16 {i_off[4]} · on: 12-bit {i_on[5]} bf16 {i_on[4]} · split {i_on[2]}")
    wn = (torch.randn(1024, k) * 0.01).bfloat16()
    i_n = LM.info(make(wn, ONLY))
    check("exc normal matrix keeps its copy", i_n[5] == 1 and i_n[4] == 0)
    x = x_of(k)
    for M in (1, 8, 32, 200, 8192):
        yo, yn, yr = run(off[0], x, M), run(on[0], x, M), run(ref, x, M)
        check(f"exc {n}×{k} M {M} on == off == bf16", same(yo, yn) and same(yn, yr))
    if not a.no_time:
        for M in (1, 8, 32, 8192):
            t_off = ms([[h] for h in (off if M <= 64 else off[:1])], x, M)
            t_on = ms([[h] for h in (on if M <= 64 else on[:1])], x, M)
            say(f"exc {n}×{k} M {M}: off (12-bit, {22:.0f} % exceptions) {t_off:.4f} ms · on (bf16) {t_on:.4f} ms")
    LM.patch_set("lin12_exc", False)

# ---- P775 lin12_split_pf --------------------------------------------------------------------------------------------
LIN_DEC, LIN_PF = 0, 1
if "split" in only:
    # (n, k, split, fp32 out): bf16 — off = 64-row decode passes; fp32 — off = P098's splits through y (read back)
    for n, k, sp, f32 in ((768, 3072, 0, False), (512, 3072, 3, False), (512, 3072, 4, False), (256, 2560, 5, False),
                          (256, 2560, 8, False), (144, 3072, 0, True), (1024, 4096, 2, True)):
        w = (torch.randn(n, k) * 0.02).bfloat16()
        h = make(w, ONLY, sp)
        S = LM.info(h)[2]
        x = x_of(k)
        for M in (129, 200, 2048, 8192):
            LM.patch_set("lin12_split_pf", False)
            yo = run(h, x, M, f32)
            LM.patch_set("lin12_split_pf", True)
            for tile in ((0, 1) if S == 2 and not f32 else (1,)):  # the cluster's tile: Row (S 2, bf16) / Small
                LM.force(LIN_PF, tile)
                check(f"split {n}×{k} S {S}{' f32' if f32 else ''} M {M} tile {tile} on == off", same(yo, run(h, x, M, f32)))
            LM.force(LIN_PF, -1)
        Mt = 2048 if f32 else 8192  # the engine's call: idx.proj a lane (2,048 rows), the shared gate / up a chunk
        if not a.no_time and (n == 768 or n == 144):
            t_off = None
            if "base" in only:  # the replaced path's ms: recorded (run 1: 2.884 ms; run 5: fp32 0.168 ms)
                LM.patch_set("lin12_split_pf", False)
                t_off = ms([[h]], x, Mt, f32)
            LM.patch_set("lin12_split_pf", True)
            t = []
            for tile in ((0, 1) if not f32 else (1,)):
                LM.force(LIN_PF, tile)
                t.append(f"{'Row' if tile == 0 else 'Small'} {ms([[h]], x, Mt, f32):.3f} ms")
            LM.force(LIN_PF, -1)
            say(f"split {n}×{k} S {S}{' f32' if f32 else ''} M {Mt}: " + (f"off {t_off:.3f} ms · " if t_off else "")
                + f"on (cluster) {' · '.join(t)}")
    if not a.no_time and "base" in only:
        wd = (torch.randn(3072, 768) * 0.02).bfloat16()
        hd = make(wd, ONLY)
        say(f"split-1 P098 3072×768 (shared down) M 8192: {ms([[hd]], x_of(768), 8192):.3f} ms")
    LM.patch_set("lin12_split_pf", False)

# ---- P776 lin12_add -------------------------------------------------------------------------------------------------
if "add" in only:
    LM.patch_set("lin12_split_pf", True)
    for n, k, Ms in ((3072, 1536, (200, 8192)), (768, 3072, (8192,))):
        w = (torch.randn(n, k) * 0.02).bfloat16()
        h = make(w, ONLY)
        x = x_of(k)
        add = (torch.randn(8192, n, device=dev) * 0.5).bfloat16().contiguous()
        for M in Ms:
            check(f"add {n}×{k} M {M} takes", LM.add_takes(h, M))
            z = run(h, x, M, True)
            ref = (add[:M].float() + z).bfloat16()
            check(f"add {n}×{k} S {LM.info(h)[2]} M {M} == bf16(add + f32)", same(LM.run_add(h, x, add, M), ref))
        if not a.no_time and n == 3072 and "addt" in only:
            M = 2048  # the engine's call: one P260 lane of a chunk (kCols)
            t_f32 = ms([[h]], x, M, True)
            t_add = M * n * (2 + 4 + 2) / 237e9 * 1e3  # the add pass's bytes (bf16 + fp32 in, bf16 out) at 237 GB/s
            t_new = min(LM.bench_add([h], x, add, M, 20) for _ in range(3))
            say(f"add {n}×{k} M {M}: old lin_forward_f32 {t_f32:.3f} ms (+ add pass ≥ {t_add:.3f} ms, bytes est.) · "
                f"new lin_forward_add {t_new:.3f} ms")
    LM.patch_set("lin12_split_pf", False)

# ---- P098 vs the bf16 copy (timing) --------------------------------------------------------------------------------
if "cmp" in only:
    LM.patch_set("lin12_split_pf", True)
    M = 8192
    for name, n, k, f32 in (("qkva", 1600, 3072, False), ("ldown", 1536, 3072, False), ("dense.gu", 6912, 3072, False),
                            ("dense.down", 3072, 6912, False), ("shared.gu", 768, 3072, False),
                            ("shared.down", 3072, 768, False), ("lup", 3072, 1536, True), ("idx.iq", 2048, 1024, False)):
        w = (torch.randn(n, k) * 0.02).bfloat16()
        h12, hb = make(w, ONLY), make(w, NONE)
        x = x_of(k)
        ok = same(run(h12, x, M, f32), run(hb, x, M, f32))
        t12, tb = ms([[h12]], x, M, f32), ms([[hb]], x, M, f32)
        fl = 2 * M * n * k / 103e12 * 1e3
        check(f"cmp {name} {n}×{k} S {LM.info(h12)[2]} 12-bit == bf16", ok,
              f"12-bit {t12:.3f} ms ({fl / t12 * 103:.0f} TF/s) · bf16 {tb:.3f} ms ({fl / tb * 103:.0f} TF/s) · floor {fl:.3f}")
    LM.patch_set("lin12_split_pf", False)

# ---- decode: warps a CTA (P115 / P165 kernel 1 · 2, lin_kernel 4) and the shared gate ‖ up as one launch (P671) -----
if "dec" in only:
    LM.patch_set("lin_small", True)  # the P115 branch reachable; the warps forced through P900's family 0
    for name, n, k, f32, parts in (("qkva", 1600, 3072, False, 1), ("ldown", 1536, 3072, False, 1),
                                   ("lup", 3072, 1536, True, 1), ("shared.gate", 768, 3072, False, 1),
                                   ("shared.gate+up", 768, 3072, False, 2), ("shared.down", 3072, 768, False, 1),
                                   ("idx.iq", 2048, 1024, False, 1), ("dense.gate", 6912, 3072, False, 1)):
        w = (torch.randn(n, k) * 0.02).bfloat16()
        ng = max(1, COLD // (n * k * parts * 3 // 2) + 1)
        groups = [[make(w, ONLY) for _ in range(parts)] for _ in range(ng)]
        x = x_of(k, 64)
        fl = n * k * parts * 1.5 / 237e9 * 1e3
        for M in (1, 8, 32):
            LM.force(LIN_DEC, 4)
            ref = LM.run(groups[0], x, M, f32)
            res = []
            for wv in (4, 2, 1):
                LM.force(LIN_DEC, wv)
                if wv != 4:
                    check(f"dec {name} M {M} warps {wv} == 4", all(same(u, v) for u, v in zip(LM.run(groups[0], x, M, f32), ref)))
                res.append(f"w{wv} {ms(groups, x, M, f32) * 1000:.1f}")
            sep = None
            if parts == 2:  # one Lin a call (the engine now): lin_kernel each
                LM.force(LIN_DEC, 4)
                sep = sum(ms([[g[i]] for g in groups], x, M, f32) for i in range(2)) * 1000
            say(f"dec {name} {parts}×{n}×{k} M {M}: " + " · ".join(res) + " µs" +
                (f" · separate calls {sep:.1f} µs" if sep else "") + f" · floor {fl * 1000:.1f} µs")
        LM.force(LIN_DEC, -1)
    LM.patch_set("lin_small", False)

# ---- the shared gate ‖ up as one call (Hy4.1 moe.shared: lin_forward_parts) == two lin_forward calls, P115 off ------
if "parts" in only:
    LM.patch_set("lin12_split_pf", True)
    w1, w2 = (torch.randn(768, 3072) * 0.02).bfloat16(), (torch.randn(768, 3072) * 0.02).bfloat16()
    hg, hu = make(w1, ONLY), make(w2, ONLY)
    x = x_of(3072)
    for M in (1, 8, 32, 64, 2048, 8192):
        y2 = LM.run([hg, hu], x, M, False)
        check(f"parts 2×768×3072 M {M} == two calls", same(y2[0], run(hg, x, M)) and same(y2[1], run(hu, x, M)))
    LM.patch_set("lin12_split_pf", False)

# ---- P778 lin12_glu: the shared expert's gate ‖ up ‖ SiLU · up as one launch --------------------------------------
if "glu" in only:
    LM.patch_set("lin12_split_pf", True)
    for n, k, sp in ((768, 3072, 0), (768, 3072, 1), (512, 3072, 4)):
        g_w, u_w = (torch.randn(n, k) * 0.02).bfloat16(), (torch.randn(n, k) * 0.02).bfloat16()
        hg, hu = make(g_w, ONLY, sp), make(u_w, ONLY, sp)
        S = LM.info(hg)[2]
        x = x_of(k)
        for M in (129, 200, 2048, 8192):
            check(f"glu {n}×{k} S {S} M {M} takes", LM.glu_takes(hg, hu, M))
            g1, u1 = run(hg, x, M), run(hu, x, M)
            gf = g1.float()
            ref = ((gf / (1 + torch.exp(-gf))).bfloat16().float() * u1.float()).bfloat16()
            tiles = (0, 1) if S == 2 else (1,)
            for tile in tiles:
                LM.force(LIN_PF, tile)
                check(f"glu {n}×{k} S {S} M {M} tile {tile} == silu_mul(gate, up)", same(LM.run_glu(hg, hu, x, M), ref))
            LM.force(LIN_PF, -1)
        for M in ((2048,) if not a.no_time and n == 768 and S == 2 else ()):  # P4783: a lane's call (8192: run 1)
            t_sep = ms([[hg]], x, M) + ms([[hu]], x, M)
            g1, u1 = run(hg, x, M), run(hu, x, M)
            t_silu = M * n * 6 / 237e9 * 1e3  # misc.cu's pass: g, u in, a out (bytes at 237 GB/s)
            r = []
            for tile in (0, 1):
                LM.force(LIN_PF, tile)
                r.append(f"{'Row' if tile == 0 else 'Small'} {min(LM.bench_glu(hg, hu, x, M, 20) for _ in range(3)):.3f}")
            LM.force(LIN_PF, -1)
            say(f"glu {n}×{k} S {S} M {M}: old gate + up {t_sep:.3f} ms (+ SiLU pass ≥ {t_silu:.3f} by bytes) · "
                f"new {' · '.join(r)} ms · floor {2 * 2 * M * n * k / 103e12 * 1e3:.3f}")
            wd = (torch.randn(3072, n) * 0.02).bfloat16()
            hd = make(wd, ONLY)
            say(f"shared down 3072×{n} M {M} (rule): {ms([[hd]], x_of(n), M):.3f} ms")
    LM.patch_set("lin12_split_pf", False)

# ---- lin_forward_bias (Hy4.1 P2803: the Engram projection 15360 × 768 a rank, rank 0's bias) -------------------------
if "bias" in only:
    n, k = 15360, 768
    w = (torch.randn(n, k) * 0.02).bfloat16()
    h = make(w, ONLY)
    x = x_of(k)
    bias = (torch.randn(n, device=dev) * 0.1).bfloat16()
    for M in (129, 1024, 2048, 8192):
        z = run(h, x, M, True)
        check(f"bias {n}×{k} M {M} == bf16(f32 + bias)", same(LM.run_bias(h, x, bias, M), (z + bias.float()).bfloat16()))
        check(f"bias {n}×{k} M {M} none == bf16(f32)", same(LM.run_bias(h, x, torch.empty(0, dtype=torch.bfloat16, device=dev), M),
                                                         z.bfloat16()))
    if not a.no_time:
        t_old = 2 * ms([[h]], x, 1024, True)  # the engine's two 1024-row passes into fp32 scratch (a 2048-row lane)
        t_pass = 2048 * n * (4 + 2) / 237e9 * 1e3  # bias_round: fp32 in, bf16 out
        t_new = min(LM.bench_bias(h, x, bias, 2048, 20) for _ in range(3))
        say(f"bias {n}×{k} a 2048-row lane: old 2 × lin_forward_f32(1024) {t_old:.3f} ms (+ bias_round ≥ {t_pass:.3f} by "
            f"bytes) · new lin_forward_bias(2048) {t_new:.3f} ms · floor {2 * 2048 * n * k / 103e12 * 1e3:.3f}")

# ---- the latent up's add (P776) at a lane's 2048 rows: Row vs Small (the rule) ---------------------------------------
if "lupt" in only:
    n, k = 3072, 1536
    w = (torch.randn(n, k) * 0.02).bfloat16()
    h = make(w, ONLY)
    x = x_of(k)
    add = (torch.randn(8192, n, device=dev) * 0.5).bfloat16().contiguous()
    z = run(h, x, 2048, True)
    ref = (add[:2048].float() + z).bfloat16()
    r = []
    for tile in (0, 1):
        LM.p098_tile(tile)
        check(f"lupt tile {tile} == bf16(add + f32)", same(LM.run_add(h, x, add, 2048), ref))
        if not a.no_time:
            r.append(f"{'Row' if tile == 0 else 'Small'} {min(LM.bench_add([h], x, add, 2048, 20) for _ in range(3)):.3f}")
    LM.p098_tile(-1)
    if r:
        say(f"lup add 3072×1536 M 2048: " + " · ".join(r) + f" ms · floor {2 * 2048 * n * k / 103e12 * 1e3:.3f}")

# ---- P777 lin_dec_deep: decode 12-bit grids of ≤ one CTA an SM with a 96 KB budget ---------------------------------
if "deep" in only:
    for name, n, k, f32 in (("qkva", 1600, 3072, False), ("ldown", 1536, 3072, False), ("lup", 3072, 1536, True),
                            ("shared.down", 3072, 768, False), ("idx.iq", 2048, 1024, False)):
        w = (torch.randn(n, k) * 0.02).bfloat16()
        ng = max(1, COLD // (n * k * 3 // 2) + 1)
        groups = [[make(w, ONLY)] for _ in range(ng)]
        x = x_of(k, 64)
        fl = n * k * 1.5 / 237e9 * 1e6
        r = []
        for M in (1, 8, 32, 64):
            LM.patch_set("lin_dec_deep", False)
            yo = run(groups[0][0], x, M, f32)
            LM.patch_set("lin_dec_deep", True)
            check(f"deep {name} M {M} on == off", same(yo, run(groups[0][0], x, M, f32)))
            if not a.no_time and M < 64:
                r.append(f"M {M} {ms(groups, x, M, f32) * 1000:.1f}")
            LM.patch_set("lin_dec_deep", False)
        if r:
            say(f"deep {name} {n}×{k} on: " + " · ".join(r) + f" µs · floor {fl:.1f} µs")

# ---- speed2 (--only s2): P779 lin12_cl_sum (P775's split-2 sum, every partner value read at once) and P780 lin12_seq
#      (Row8's chains in turn, no cluster: the engine's rule takes split 8; forced here for 3 / 4 / 5 too) — each bitwise the current path (P775 on, P900's table) at
#      M 300 / 2048 / 8192; ms at the engine's rows: the shared gate ‖ up GLU (split 2) and idx.proj (144 × 3072 split 8
#      fp32) a lane's 2048, the router (512 × 3072 split 4 fp32, P261 SP) 1024
if "s2" in only:
    def reset():
        LM.patch_set("lin12_cl_sum", False), LM.patch_set("lin12_seq", False), LM.p098_tile(-1)

    def form(name):  # after reset: "p779" / "p780", " Row" / " Small" forces the cluster's tile
        reset()
        LM.patch_set("lin12_cl_sum" if name.startswith("p779") else "lin12_seq", True)
        if name.endswith("Row") or name.endswith("Small"):
            LM.p098_tile(0 if name.endswith("Row") else 1)

    LM.patch_set("lin12_split_pf", True)
    MS = (300, 2048, 8192)
    fl = lambda M, n, k, c=1: c * 2 * M * n * k / 103e12 * 1e3
    for n, k, sp, kind in ((768, 3072, 0, "glu"), (768, 3072, 0, "bf16"), (768, 3072, 0, "add"), (1024, 4096, 2, "f32"),
                           (512, 3072, 3, "bf16"), (512, 3072, 4, "bf16"), (256, 2560, 5, "bf16"), (256, 2560, 8, "bf16"),
                           (512, 3072, 4, "add"), (512, 3072, 4, "glu"), (144, 3072, 0, "f32"), (512, 3072, 0, "f32")):
        w = (torch.randn(n, k) * 0.02).bfloat16()
        h = make(w, ONLY, sp)
        h2 = make((torch.randn(n, k) * 0.02).bfloat16(), ONLY, sp) if kind == "glu" else None
        S = LM.info(h)[2]
        x = x_of(k)
        add = (torch.randn(8192, n, device=dev) * 0.5).bfloat16().contiguous()
        call = ((lambda M: LM.run_add(h, x, add, M)) if kind == "add" else (lambda M: LM.run_glu(h, h2, x, M))
                if kind == "glu" else (lambda M: run(h, x, M, kind == "f32")))
        forms = ("p780",) if S >= 3 else ("p779",) if kind in ("f32", "add") else ("p779 Row", "p779 Small")
        for M in MS:
            reset()
            ref = call(M)
            for f in forms:
                form(f)
                check(f"s2 {kind} {n}×{k} S {S} M {M} {f} == current", same(call(M), ref))
        Mt = {(768, "glu"): 2048, (144, "f32"): 2048, (512, "f32"): 1024}.get((n, kind))
        if not a.no_time and Mt:
            bench = ((lambda: min(LM.bench_glu(h, h2, x, Mt, 20) for _ in range(3))) if kind == "glu"
                     else (lambda: ms([[h]], x, Mt, True)))
            r = []
            for f in ("current", forms[0]):
                reset() if f == "current" else form(f)
                r.append(f"{f} {bench():.3f}")
            say(f"s2 {kind} {n}×{k} S {S} M {Mt}: " + " · ".join(r) + f" ms · floor {fl(Mt, n, k, 2 if kind == 'glu' else 1):.3f}")
    reset()
    LM.patch_set("lin12_split_pf", False)

# ---- round 3 (--only ws): P781 lin12_ws --------------------------------------------------------------------------------
# bits: every call P781 takes == the current path (P098 with P900's table; P778 / P779 for the GLU), the split-1 rule's
# refusals forced; ms (--ws-time): the calls named, P781 against its own record (u1 / u3: results/runs/2026-12-30-hy41-r3
# /pflin), the knockouts at ldown / shared.down
# timed: P781's final code at the served calls (u7; P098's arm and the knockouts are in u1 — WS_CUR / WS_KO_ON off)
WS_T = {"qkva": (8192,), "ldown": (1024, 2048, 8192), "shared.down": (2048, 8192), "shared.glu": (2048, 8192),
        "idx.iq": (2048,), "dense.gate": (8192,)}
WS_CUR, WS_KO_ON = False, False
WS_KO = (("ko1 no MMA", 1), ("ko2 no copies", 2), ("ko4 no store", 4))
if "ws" in only:
    def ws(on, ko=0, gm=0):
        LM.patch_set("lin12_ws", on)
        LM.p781_test(ko, gm)

    fl = lambda M, n, k: 2 * M * n * k / 103e12 * 1e3
    # (name, n, k, split (0: the rule), kind, bit Ms)
    CASES = (("qkva", 1600, 3072, 0, "bf16", (129, 300, 1024, 2048, 8192)),
             ("ldown", 1536, 3072, 0, "bf16", (129, 300, 1024, 2048, 8192)),
             ("shared.down", 3072, 768, 0, "bf16", (129, 300, 2048, 8192)),
             ("shared.glu", 768, 3072, 0, "glu", (129, 300, 2048, 8192)),
             ("idx.iq", 2048, 1024, 0, "bf16", (300, 2048)),
             ("dense.gate", 6912, 3072, 0, "bf16", (300, 8192)),
             ("odd", 1000, 512, 1, "bf16", (129, 300, 1000)),
             ("odd glu", 1000, 512, 0, "glu", (129, 1000)),
             ("exceptions", 1536, 3072, 0, "bf16", (300, 2048)),
             ("exceptions glu", 768, 3072, 0, "glu", (300, 2048)))
    for name, n, k, sp, kind, bms in CASES:
        def wmat():
            w = torch.randn(n, k) * 0.02
            if name.startswith("exceptions"):  # 0.05 % of the values 2^-20 below: exception entries (P774 keeps it)
                idx = torch.randperm(n * k)[: n * k // 2000]
                w.view(-1)[idx] *= 2.0 ** -20
            return w.bfloat16()
        h = make(wmat(), ONLY, sp)
        h2 = make(wmat(), ONLY, sp) if kind == "glu" else None
        S = LM.info(h)[2]
        x = x_of(k)
        call = (lambda M: LM.run_glu(h, h2, x, M)) if kind == "glu" else (lambda M: run(h, x, M))
        bad = []
        for M in bms:
            ws(False)
            ref = call(M)
            ws(True)
            LM.p781_force(True)
            if not same(call(M), ref):
                bad.append(f"M {M}")
            LM.p781_force(False)
        ws(False)
        check(f"ws {name} {n}×{k} S {S} {kind} == current", not bad,
              f"M {' / '.join(map(str, bms))}" + (" — differs: " + ", ".join(bad) if bad else ""))
        if not a.no_time:
            for M in WS_T.get(name, ()):
                bench = ((lambda: min(LM.bench_glu(h, h2, x, M, 20) for _ in range(3))) if kind == "glu"
                         else (lambda: ms([[h]], x, M)))
                r = []
                for lab, on, ko in ([("current", False, 0)] if WS_CUR else []) + [("ws", True, 0)] + (
                        [(l_, True, k_) for l_, k_ in WS_KO] if WS_KO_ON and name in ("ldown", "shared.down") else []):
                    ws(on, ko)
                    r.append(f"{lab} {bench():.4f}")
                ws(False)
                say(f"ws {name} {n}×{k} S {S} {kind} M {M}: " + " · ".join(r) +
                    f" ms · floor {fl(M, n, k) * (2 if kind == 'glu' else 1):.4f}")
        del x
    ws(False)

say(f"{'all ok' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
