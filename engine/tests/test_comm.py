#!/usr/bin/env python3
"""test_comm.py — collectives micro test on both ranks (TP=2; through tools/tp2.sh, which appends --rank/--head-ip):
  XX_TREE=comm tools/tp2.sh comm python3 engine/tests/test_comm.py [--parts …]      (XX_ = the engine's prefix)
Common (core/comm, kernels/comm through the engine's Comm; no weights): tools/common_check.sh runs --parts bits when
kernels/comm, core/comm.* or core/transport.h change (TP2, beside test_frame); exit 1 when a bits check fails.
Parts:
  bits     all-reduce bf16 / fp32 (LL, fused, large paths; P077 on/off), reduce-scatters bf16 (P261) / fp32 (P905)
           (this rank's half against the expected sum and the all-reduce's own half; LL, fused, large by kernels and
           by P131's copy engines, async P075; the peer's half left as sent), row-piece all-gathers (P076, LL / fused /
           large, plain and async P075) and P710 row exchanges (the pair's half-bytes form) against NCCL and the
           expected values — bitwise
  zar      P760 ar_zc: zero-copy rows (zc_alloc) as [parts][M][N/parts], the posts + the take vs all_reduce_f32 +
           f32_to_bf16 (bf16 and fp32 sums) — bitwise, eager and in a CUDA graph (replays, then an eager call); then µs
           a call back to back and behind a weight-stream stand-in (wo_b's bytes in the parts' column blocks) vs the base
  dec      the decode / verify step's collectives at M = 1 / 4 / 8: µs per call back-to-back and behind a weight-stream
           stand-in, the transport's phase times (RdmaAR::probe), the step totals; --dec-variants to compare
  lat      decode sizes: µs per call back-to-back, and the cost added behind a weight-stream stand-in kernel (the way
           a collective sits between two GEMMs), P077 off / on; all-gathers of the candidate split points; logits
  bw       large all-reduces (8 / 50 / 134 MB): GB/s with the large-call tuning variants (--variants chunkKB/copy/add/
           ahead/xfer), the transport alone (xfer = 1) and NCCL; the staging size per call is XX_RDMA_STAGING_MB (--env)
  overlap  a prefill-size all-reduce on the comm stream (P075) under a compute-bound GEMM loop on the compute stream
  w1       world 1 alone (one GPU, no --head-ip; tools/agent.sh): Comm(Topo{world 1}) — all-reduces (bf16, fp32, async)
           leave the buffer as it is, row-piece all-gathers put this rank's part at off and leave the rest, an in-place
           gather changes nothing, the flat all-gather copies — bitwise; exit 1 when one differs
Rank 0 prints one line per measurement."""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default="", help="the head's address (tools/tp2.sh passes it; --parts w1: none)")
ap.add_argument("--port", type=int, default=29651)
ap.add_argument("--parts", default="bits,lat,bw,overlap")
ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--reps", type=int, default=21)
ap.add_argument("--env", default="", help="K=V,… set before init (XX_RDMA_LL_MAX, XX_RDMA_STAGING_MB, …)")
ap.add_argument("--variants", default="", help="bw: chunkKB/copy/add/ahead/xfer list instead of the built-in one")
ap.add_argument("--dec-variants", default="", help="dec: variants after the base (dec_variants())")
ap.add_argument("--rounds", type=int, default=3, help="dec: rounds over the variants (best kept)")
ap.add_argument("--patches", default="", help="patches switched on at the start (comma list), e.g. for bits")
a = ap.parse_args()
for kv in filter(None, a.env.split(",")):
    os.environ[kv.split("=")[0]] = kv.split("=", 1)[1]
os.environ.setdefault(ext.nm.env("RDMA_TIMEOUT_S"), "30")  # a lost peer traps instead of hanging
R0 = a.rank == 0
PARTS = set(a.parts.split(","))


def say(*x):
    if R0:
        print(*x, flush=True)


m = ext.load("commtest", ["src/core/comm.cc", "src/kernels/comm/rdma_ar.cu", "src/model/patches.cc", "tests/comm_k.cu"],
             log=f"/tmp/comm_build{a.rank}.log", ldflags=["-lnccl", "-libverbs"])
dev = "cuda"
if PARTS == {"w1"}:  # world 1 (comm.h): every collective this rank's own part — bitwise, no peer
    import gc  # noqa: E402
    m.init_world(1, 0, "", 0)
    for p in ("rdma_ar", "rdma_gather", "ar_pdl", "ar_lanes"):  # the served defaults: change nothing at world 1
        m.set_patch(p, True)
    bad = []

    def gen1(n, j, dt):
        g = torch.Generator(device=dev).manual_seed(104729 * n + j)
        return (torch.randn(n, generator=g, device=dev) * torch.exp2(
            torch.randint(-12, 12, (n,), generator=g, device=dev).float())).to(dt)

    def eq(x, y):
        return torch.equal(x.view(torch.uint8), y.view(torch.uint8))
    for dt, n in ((torch.bfloat16, 4096), (torch.bfloat16, 999), (torch.float32, 8192), (torch.float32, 1001)):
        x = gen1(n, 1, dt)
        t = x.clone()
        m.ar(t)
        tk = m.ar_async(t)
        m.join(tk)
        torch.cuda.synchronize()
        if not eq(t, x):
            bad.append(f"all-reduce {dt} n={n}")
    for M, widths in ((1, (512, 2048, 1024)), (64, (2048, 2048, 512)), (300, (4096, 1024, 2048))):
        for async_ in (False, True):
            src = [gen1(M * w // 4, 3 + j, torch.float32).view(torch.uint8).view(M, w) for j, w in enumerate(widths)]
            wa, wb = 2 * widths[0] + 32, 2 * widths[1] + 16 + 2 * widths[2]
            A = torch.full((M, wa), 0xA5, dtype=torch.uint8, device=dev)
            B = torch.full((M, wb), 0x5A, dtype=torch.uint8, device=dev)
            offs = [16, 0, 2 * widths[1] + 16]
            m.join(m.ag([src[0], src[1], src[2]], [A, B, B], offs, [widths[0], widths[1], widths[2]], M, async_))
            torch.cuda.synchronize()
            EA, EB = torch.full_like(A, 0xA5), torch.full_like(B, 0x5A)
            EA[:, 16:16 + widths[0]] = src[0]
            EB[:, :widths[1]] = src[1]
            EB[:, offs[2]:offs[2] + widths[2]] = src[2]
            if not (eq(A, EA) and eq(B, EB)):
                bad.append(f"all-gather rows M={M} {'async' if async_ else 'plain'}")
        D = gen1(M * 4096 // 4, 9, torch.float32).view(torch.uint8).view(M, 4096)  # in place: rank 0's part is there
        D0 = D.clone()
        m.ag([D[:, 1024:2048]], [D], [1024], [1024], M, False)
        torch.cuda.synchronize()
        if not eq(D, D0):
            bad.append(f"in-place all-gather M={M}")
    for dt in (torch.bfloat16, torch.float32):
        s1, r1 = gen1(1536, 11, dt), torch.zeros(1536, dtype=dt, device=dev)
        m.ag_flat(s1, r1)
        torch.cuda.synchronize()
        if not eq(r1, s1):
            bad.append(f"flat all-gather {dt}")
    m.barrier()
    m.close()
    gc.collect()
    for b in bad:
        print(f"[w1] FAIL {b}", flush=True)
    print(f"[comm] world 1 · {'OK' if not bad else f'{len(bad)} failures'}", flush=True)
    sys.exit(1 if bad else 0)
if not a.head_ip:
    raise SystemExit("--head-ip: the head's address (tools/tp2.sh passes it)")
m.init(a.rank, a.head_ip, a.port)
for p in ("rdma_ar", "rdma_gather", "ar_pdl", "ar_lanes") + tuple(filter(None, a.patches.split(","))):
    m.set_patch(p, True)


def gen(n, r, j, dt):
    """rank r's input, variant j — mixed magnitudes, the same on both nodes"""
    g = torch.Generator(device=dev).manual_seed(7919 * n + 31 * j + r)
    x = torch.randn(n, generator=g, device=dev)
    e = torch.randint(-12, 12, (n,), generator=g, device=dev).float()
    return (x * torch.exp2(e)).to(dt)


def same(x, y):
    return torch.equal(x.view(torch.int16) if x.dtype == torch.bfloat16 else x.view(torch.int32),
                       y.view(torch.int16) if y.dtype == torch.bfloat16 else y.view(torch.int32))


fails = 0


def check(ok, what):
    global fails
    if not ok:
        fails += 1
        say(f"[bits] FAIL {what}")


if "bits" in PARTS:
    # all-reduce: rows × width so every path is hit (LL ≤ 16 KiB, fused ≤ 1 MiB, large); odd sizes too
    cases = [(torch.bfloat16, n) for n in (4096, 6144, 4 * 6144, 64 * 4096, 512 * 6144, 4096 * 4096 + 64, 999)] + \
            [(torch.float32, n) for n in (4096, 8192, 4 * 8192, 64 * 8192, 2048 * 8192, 1001)]
    for dt, n in cases:
        x0, x1 = gen(n, 0, 1, dt), gen(n, 1, 1, dt)
        exp = (x0.float() + x1.float()).to(dt)
        mine = x0 if a.rank == 0 else x1
        res = {}
        for name, pat in (("nccl", {"rdma_ar": False}), ("rdma", {"rdma_ar": True, "ar_pdl": False}),
                          ("rdma+pdl", {"rdma_ar": True, "ar_pdl": True})):
            for k, v in pat.items():
                m.set_patch(k, v)
            t = mine.clone()
            m.ar(t)
            torch.cuda.synchronize()
            res[name] = t
            check(same(t, exp), f"all-reduce {dt} n={n} {name}")
        t = mine.clone()
        tk = m.ar_async(t)  # P075 ticket
        m.join(tk)
        torch.cuda.synchronize()
        check(same(t, exp), f"all-reduce async {dt} n={n}")
    m.set_patch("rdma_ar", True)
    # reduce-scatters (P261 bf16, P905 fp32): buf [2·h]; this rank's half == the expected sum == the all-reduce's
    # bytes of that half (the old path), every transport path; RDMA leaves the peer's half as sent
    ce0 = m.patch_on("rdma_ce")
    for dt, h in [(torch.bfloat16, h) for h in (2048, 32 * 4096, 2048 * 5120)] + \
                 [(torch.float32, h) for h in (1024, 1001, 32 * 8192, 2048 * 5120)]:
        x0, x1 = gen(2 * h, 0, 5, dt), gen(2 * h, 1, 5, dt)
        exp = (x0.float() + x1.float()).to(dt)
        mine = x0 if a.rank == 0 else x1
        own, peer = slice(a.rank * h, (a.rank + 1) * h), slice((1 - a.rank) * h, (2 - a.rank) * h)
        t = mine.clone()
        m.ar(t)  # the old path: the all-reduce of the whole buffer
        torch.cuda.synchronize()
        ref = t[own].clone()
        for name, pat, async_ in (("nccl", {"rdma_ar": False}, False),
                                  ("rdma", {"rdma_ar": True, "rdma_ce": False}, False),
                                  ("rdma+ce", {"rdma_ar": True, "rdma_ce": True}, False),
                                  ("rdma+ce async", {"rdma_ar": True, "rdma_ce": True}, True)):
            for k, v in pat.items():
                m.set_patch(k, v)
            t = mine.clone()
            m.join(m.rs(t, async_))
            torch.cuda.synchronize()
            check(same(t[own], exp[own]) and same(t[own], ref), f"reduce-scatter {dt} h={h} {name}")
            if name != "nccl":
                check(same(t[peer], mine[peer]), f"reduce-scatter {dt} h={h} {name}: the peer's half changed")
        say(f"[bits] reduce-scatter {dt} h={h}: own half == all-reduce's ({'ok' if same(t[own], ref) else 'DIFF'})")
    m.set_patch("rdma_ar", True)
    m.set_patch("rdma_ce", ce0)
    # row-piece all-gathers: 3 pieces into 2 buffers (one shared), bf16 / fp32 / raw bytes; sentinel elsewhere
    for M, widths in ((1, (512, 2048, 1024)), (4, (512, 1024, 1024)), (64, (2048, 2048, 512)), (300, (4096, 1024, 2048)),
                      (2048, (2048, 2048, 1024))):
        def run(name, async_=False):
            src = [gen(M * w // 4, a.rank, 3 + j, torch.float32).view(torch.uint8).view(M, w) for j, w in enumerate(widths)]
            # piece 0 → buffer A at [r·w0], pieces 1, 2 → buffer B (row = [p1 r0 | p1 r1 | pad 16 | p2 r0 | p2 r1])
            wa, wb = 2 * widths[0] + 32, 2 * widths[1] + 16 + 2 * widths[2]
            A = torch.full((M, wa), 0xA5, dtype=torch.uint8, device=dev)
            B = torch.full((M, wb), 0x5A, dtype=torch.uint8, device=dev)
            offs = [16, 0, 2 * widths[1] + 16]
            tk = m.ag([src[0], src[1], src[2]], [A, B, B], offs, [widths[0], widths[1], widths[2]], M, async_)
            m.join(tk)
            torch.cuda.synchronize()
            # expected
            peer = [gen(M * w // 4, 1 - a.rank, 3 + j, torch.float32).view(torch.uint8).view(M, w)
                    for j, w in enumerate(widths)]
            ex = {0: src, 1: peer} if a.rank == 0 else {0: peer, 1: src}
            EA = torch.full_like(A, 0xA5)
            EB = torch.full_like(B, 0x5A)
            for r in (0, 1):
                EA[:, 16 + r * widths[0]:16 + (r + 1) * widths[0]] = ex[r][0]
                EB[:, r * widths[1]:(r + 1) * widths[1]] = ex[r][1]
                o = offs[2] + r * widths[2]
                EB[:, o:o + widths[2]] = ex[r][2]
            check(torch.equal(A, EA) and torch.equal(B, EB), f"all-gather M={M} widths={widths} {name}")
        for name, pat in (("nccl", {"rdma_gather": False}), ("rdma", {"rdma_gather": True, "ar_pdl": False}),
                          ("rdma+pdl", {"rdma_gather": True, "ar_pdl": True})):
            for k, v in pat.items():
                m.set_patch(k, v)
            run(name)
        run("async", True)
    # P710 row exchange (comm.h exchange_rows): rank r's part = rows [r·h, (r+1)·h) ∩ [0, M), h = ⌈M / 2⌉. Checked: the
    # own slot = this rank's pieces in every row, the peer's slot = the peer's pieces in the own part; elsewhere the peer
    # slot keeps its sentinel — over RDMA but one row on rank 1 when M is odd (row h − 1, the peer's bytes); NCCL: the
    # gather (every row). Shapes: LL / fused / large (P131 copy engines from 1 MiB async, 16 MiB plain) paths, odd M,
    # and the DSA partials' form (Nano: fp32 [M, 4096] → [M, 2·4096] and lse [M, 16] → [M, 32], not in place; Flash's
    # 8192 + 32: a lane's half over the 32 MiB staging — two calls), and an in-place piece (src = the own slot)
    for M, widths in ((1, (512, 1024)), (5, (512, 1024)), (64, (2048, 512)), (301, (4096, 1024)),
                      (2048, (16384, 64)), (2047, (16384, 64)), (2048, (32768, 128))):
        def xrun(name, async_=False, inplace=False):
            h = (M + 1) // 2
            lo, hi = a.rank * h, min(M, (a.rank + 1) * h)
            src = [gen(M * w // 4, a.rank, 13 + j, torch.float32).view(torch.uint8).view(M, w) for j, w in enumerate(widths)]
            peer = [gen(M * w // 4, 1 - a.rank, 13 + j, torch.float32).view(torch.uint8).view(M, w)
                    for j, w in enumerate(widths)]
            D = [torch.full((M, 2 * w), 0x5A, dtype=torch.uint8, device=dev) for w in widths]
            if inplace:  # piece 0's source is its own slot
                D[0][:, a.rank * widths[0]:(a.rank + 1) * widths[0]] = src[0]
                s0 = D[0][:, a.rank * widths[0]:(a.rank + 1) * widths[0]]
            else:
                s0 = src[0]
            m.join(m.xg([s0, src[1]], D, [0, 0], list(widths), M, async_))
            torch.cuda.synchronize()
            ok, extra = True, 0
            for j, w in enumerate(widths):
                own = D[j][:, a.rank * w:(a.rank + 1) * w]
                pv = D[j][:, (1 - a.rank) * w:(2 - a.rank) * w]
                ok = ok and torch.equal(own, src[j]) and torch.equal(pv[lo:hi], peer[j][lo:hi])
                out = torch.ones(M, dtype=torch.bool, device=dev)
                out[lo:hi] = False
                eqp, sen = (pv == peer[j]).all(dim=1), (pv == 0x5A).all(dim=1)
                ok = ok and bool((eqp | sen)[out].all())
                if j == 0:
                    extra = int(eqp[out].sum())
            lim = M - (hi - lo) if name == "nccl" else (1 if (a.rank == 1 and M % 2) else 0)
            check(ok and extra <= lim, f"exchange M={M} widths={widths} {name}{' in place' if inplace else ''}"
                  f" (peer rows outside the own part {extra}, ≤ {lim})")
        for name, pat in (("nccl", {"rdma_gather": False}), ("rdma", {"rdma_gather": True, "ar_pdl": False}),
                          ("rdma+pdl", {"rdma_gather": True, "ar_pdl": True})):
            for k, v in pat.items():
                m.set_patch(k, v)
            xrun(name)
        xrun("async", True)
        xrun("async", True, True)
    # flat all-gather (logits rows: R × 100608 fp32 per rank; P800's 520-byte candidate rows: 8-byte aligned, LL)
    for R, w in ((1, 100608), (4, 100608), (33, 100608), (1, 130), (3, 130), (16, 130)):
        x = gen(R * w, a.rank, 9, torch.float32)
        outs = []
        for on in (False, True):
            m.set_patch("rdma_gather", on)
            y = torch.full((2 * R * w,), -1.0, device=dev)
            m.ag_flat(x, y)
            torch.cuda.synchronize()
            outs.append(y)
        x0, x1 = gen(R * w, 0, 9, torch.float32), gen(R * w, 1, 9, torch.float32)
        check(same(outs[0], torch.cat([x0, x1])) and same(outs[1], outs[0]), f"flat all-gather R={R} × {w * 4} B")
    m.set_patch("rdma_gather", True)
    say(f"[bits] {'all equal (NCCL = RDMA = expected, PDL on/off, async)' if not fails else f'{fails} FAILED'}")

if "lat" in PARTS:
    it, rp = a.iters, a.reps
    PRE = 8 << 20  # stand-in: 8 MB of weights (a rotation of 8 buffers, 64 MB > L2) before each collective
    base = m.time_pre(PRE, it, rp)[0]
    say(f"[lat] stand-in alone (8 MB read, PDL launch): {base:.1f} µs")
    rows = [("bf16 o_proj / dense", 4096, False), ("bf16 MoE [lat‖shared]", 6144, False),
            ("fp32 HCA VHA z", 8192, True), ("fp32 DSA VHA z", 4096, True)]
    for M in (1, 4):
        for name, w, f32 in rows:
            n = M * w
            out = []
            for pdl in (False, True):
                m.set_patch("ar_pdl", pdl)
                b2b = m.time_ar(n, f32, it, rp, 0)[0]
                ctx = m.time_ar(n, f32, it, rp, PRE)[0] - base
                out.append(f"b2b {b2b:5.1f} · after GEMM +{ctx:5.1f}")
            say(f"[lat] AR {name:22s} M={M} {n * (4 if f32 else 2) / 1024:6.1f} KiB · PDL off: {out[0]} · on: {out[1]} µs")
    m.set_patch("ar_pdl", True)
    # all-gathers: candidate split points (bytes per row per rank, pieces)
    ags = [("HCA front kv‖ckv", (512, 1024, 1024)), ("MoE front router‖fc1", (2048, 2048)), ("MoE tail fout", (4096,)),
           ("one bf16 row 4096", (8192,))]
    for M in (1, 4):
        for name, ws in ags:
            out = []
            for pdl in (False, True):
                m.set_patch("ar_pdl", pdl)
                b2b = m.time_ag(list(ws), M, it, rp, 0)[0]
                ctx = m.time_ag(list(ws), M, it, rp, PRE)[0] - base
                out.append(f"b2b {b2b:5.1f} · after GEMM +{ctx:5.1f}")
            say(f"[lat] AG {name:22s} M={M} {M * sum(ws) / 1024:5.1f} KiB/rank · PDL off: {out[0]} · on: {out[1]} µs")
    m.set_patch("ar_pdl", True)
    for R, w in ((1, 130), (4, 130)):  # P800's candidate rows (520 B)
        x = torch.zeros(R * w, device=dev)
        y = torch.zeros(2 * R * w, device=dev)
        res = []
        for on in (False, True):
            m.set_patch("rdma_gather", on)
            for _ in range(3):
                m.ag_flat(x, y)
            m.barrier()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(200):
                m.ag_flat(x, y)
            e1.record()
            torch.cuda.synchronize()
            res.append(e0.elapsed_time(e1) * 1000 / 200)
        say(f"[lat] candidate all-gather R={R} ({R * w * 4} B/rank): NCCL {res[0]:.1f} µs → RDMA {res[1]:.1f} µs")
    for R in (1, 4, 16):
        n = R * 100608
        x = torch.zeros(n, device=dev)
        y = torch.zeros(2 * n, device=dev)
        res = []
        for on in (False, True):
            m.set_patch("rdma_gather", on)
            for _ in range(3):
                m.ag_flat(x, y)
            m.barrier()
            torch.cuda.synchronize()
            t = time.perf_counter()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(50):
                m.ag_flat(x, y)
            e1.record()
            torch.cuda.synchronize()
            res.append(e0.elapsed_time(e1) * 1000 / 50)
        say(f"[lat] logits all-gather R={R} ({n * 4 / 1024:.0f} KiB/rank): NCCL {res[0]:.1f} µs → RDMA {res[1]:.1f} µs")
    m.set_patch("rdma_gather", True)

# the decode / verify step's collectives (one lane, P700 halves): (name, kind, bf16/fp32 elements or piece bytes per row,
# calls a step). HCA ×37, DSA ×6, MoE ×42, dense FFN ×1, embedding (P702) ×1.
DEC = [("HCA kv|ckv AG", "ag", (512, 1024, 1024), 37), ("HCA z f32 AR", "f32", 8192, 37),
       ("o_proj bf16 AR", "bf16", 4096, 44), ("DSA z f32 AR", "f32", 4096, 6),
       ("MoE router|fc1 AG", "ag", (1024, 1024, 1024, 32), 42), ("MoE lat|sh AR", "bf16", 6144, 42),
       ("MoE fc2 AG", "ag", (4096,), 42), ("embed AG", "ag", (8192,), 1)]


def tune_base():
    m.tune_small(-2, -2, 0, 4096, -2, -2)  # P120's plan (LL limits, block sizes)


def dec_variants():
    """(name, tokens) — the base first. A variant is tokens joined by "+": llA/B (LL limits, KiB, all-reduce /
    all-gather), fcN (the fused all-reduce in at most N chunks), lsN (one-block LL calls on two rails above N bytes),
    lbN (LL KiB per block), fbN (fused all-reduce KiB per block), patch names"""
    return [("base", [])] + [(v, v.split("+")) for v in filter(None, a.dec_variants.split(","))]


def dec_setup(tokens, extra):
    for n in extra:
        m.set_patch(n, False)
    tune_base()
    for t in tokens:
        if t.startswith("ll"):
            x, y = (int(u) for u in t[2:].split("/"))
            m.tune_small(x << 10, y << 10, -1, -1, -1, -1)
        elif t.startswith("fc"):
            m.tune_small(-1, -1, int(t[2:]), -1, -1, -1)
        elif t.startswith("ls"):
            m.tune_small(-1, -1, -1, int(t[2:]), -1, -1)
        elif t.startswith("lb"):
            m.tune_small(-1, -1, -1, -1, int(t[2:]) << 10, -1)
        elif t.startswith("fb"):
            m.tune_small(-1, -1, -1, -1, -1, int(t[2:]) << 10)
        else:
            m.set_patch(t, True)


def dec_call(kind, w, M, probe=False):
    """b2b µs (median of reps) of one decode collective, or its phase stamps"""
    if kind == "ag":
        return m.probe_ag(list(w), M, a.iters) if probe else m.time_ag(list(w), M, a.iters, a.reps, 0)[0]
    return m.probe_ar(M * w, kind == "f32", a.iters) if probe else m.time_ar(M * w, kind == "f32", a.iters, a.reps, 0)[0]


if "zar" in PARTS:
    # P760 ar_zc: rows in a zc_alloc region as [parts][M][N/parts], the posts + the take == all_reduce_f32 then
    # f32_to_bf16 (bf16 y) and the fp32 sum (y32) — bitwise; eager (P119's host count), then in a CUDA graph (the device
    # count, P708's replay count); y with a row stride above N. Then µs added behind a weight-stream stand-in (wo_b's
    # bytes: the producer before the all-reduce, split in the parts' column blocks) vs the base: the all-reduce + the
    # f32_to_bf16 kernel
    N, MAXR = 5120, 64
    own = m.zc_tensor(2 * MAXR * N)
    check(own.numel() > 0, "zar: no zero-copy region (zc_alloc)")
    if own.numel():
        def slot(k, M):  # two slots alternating: a partial is rewritten only after a later call (rdma_ar.h P760)
            return own[k * MAXR * N:k * MAXR * N + M * N]

        def blocks(x, P):  # row-major [M][N] → [P][M][N/P] (the producer's column blocks)
            M_ = x.shape[0]
            return x.view(M_, P, N // P).transpose(0, 1).contiguous().view(-1)
        k, nb = 0, 0
        for M in (1, 2, 6, 24, 64):
            for P in (1, 2, 4):
                ok_ = m.zar_ok(slot(k, M), M, N, P)
                check(ok_, f"zar_ok M={M} P={P}")
                if not ok_:
                    continue
                x0, x1 = gen(M * N, 0, 11 + P, torch.float32), gen(M * N, 1, 11 + P, torch.float32)
                mine = (x0 if a.rank == 0 else x1).view(M, N)
                ref = mine.clone()
                m.ar(ref)  # the base all-reduce (also: a later call before the slot is rewritten)
                s_ = slot(k, M)
                s_.copy_(blocks(mine, P))
                y = torch.full((M, N + 64), -7.0, dtype=torch.bfloat16, device=dev)
                y32 = torch.full((M, N + 4), -7.0, device=dev)
                m.zar(s_, M, N, P, y, y32)
                torch.cuda.synchronize()
                good = same(y32[:, :N].contiguous(), ref) and same(y[:, :N].contiguous(), ref.to(torch.bfloat16)) and \
                    bool((y[:, N:] == -7.0).all()) and bool((y32[:, N:] == -7.0).all())
                check(good, f"zar eager M={M} P={P}")
                nb += good
                k ^= 1
        say(f"[zar] eager: {nb} cases bitwise all_reduce_f32 + f32_to_bf16 (M 1 … 64, parts 1 / 2 / 4)")
        # graph: two calls (parts 1 on slot 0, parts 2 on slot 1) captured once, replayed with new rows each time
        for M in (6, 24):
            ya = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
            yb = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
            e32 = torch.empty(0, device=dev)
            torch.cuda.synchronize()
            m.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                m.zar(slot(0, M), M, N, 1, ya, e32)
                m.zar(slot(1, M), M, N, 2, yb, e32)
            good = True
            for it in range(3):
                xa = [gen(M * N, r, 40 + it, torch.float32).view(M, N) for r in (0, 1)]
                xb = [gen(M * N, r, 50 + it, torch.float32).view(M, N) for r in (0, 1)]
                m.barrier()  # (a later call: the previous replay's partials are read — rewritable)
                slot(0, M).copy_(xa[a.rank].reshape(-1))
                slot(1, M).copy_(blocks(xb[a.rank], 2))
                torch.cuda.synchronize()
                g.replay()
                if it:
                    m.replayed(2)  # (the first launch ran the calls its capture counted)
                torch.cuda.synchronize()
                good &= same(ya, (xa[0] + xa[1]).to(torch.bfloat16)) and same(yb, (xb[0] + xb[1]).to(torch.bfloat16))
            ra = gen(4096, a.rank, 77, torch.float32)  # an eager all-reduce after the replays (the counts agree)
            rb = ra.clone()
            m.ar(rb)
            torch.cuda.synchronize()
            good &= same(rb, gen(4096, 0, 77, torch.float32) + gen(4096, 1, 77, torch.float32))
            check(good, f"zar graph M={M}")
            say(f"[zar] graph M={M}: 3 replays of parts 1 + parts 2 bitwise, then an eager all-reduce — "
                f"{'ok' if good else 'DIFF'}")
            del g
        if not fails:
            PRE = 4096 * 5120 // 2  # wo_b's 4-bit bytes on a rank: the producer the all-reduce follows
            for pre in (0, PRE):
                bp = m.time_pre(pre, a.iters, a.reps)[0] if pre else 0.0
                for M in (6, 24):
                    out = [f"{nm} {m.time_zar(own, M, N, P, md, a.iters, a.reps, pre)[0] - bp:.1f}"
                           for nm, md, P in (("AR+f2b", 0, 1), ("zar", 1, 1), ("zar2", 1, 2), ("zar4", 1, 4))]
                    say(f"[zar] M={M} ({M * N * 4 // 1024} KiB fp32) µs a call " +
                        (f"added behind a {pre / 1e6:.1f} MB stand-in (in the parts' column blocks): " if pre else
                         "back to back: ") + " · ".join(out))

if "dec" in PARTS:
    # back to back, every variant of a line measured in turn, --rounds times (best kept: the nodes run other work)
    say(f"[dec] GPU <-> CPU round trip through pinned memory: {m.ping(20000) / 1e3:.2f} µs")
    VAR = dec_variants()
    extra = sorted({t for _, tk in VAR for t in tk if not t.startswith(("ll", "fc", "ls", "lb", "fb"))})
    keep = {n: m.patch_on(n) for n in extra}  # the base runs with these off; restored after
    for M in (1, 4, 8):
        tot = {v: 0.0 for v, _ in VAR}
        for name, kind, w, cnt in DEC:
            best = {v: 1e9 for v, _ in VAR}
            for _ in range(a.rounds):
                for v, tk in VAR:
                    dec_setup(tk, extra)
                    best[v] = min(best[v], dec_call(kind, w, M))
            kb = M * (sum(w) if kind == "ag" else w * (4 if kind == "f32" else 2)) / 1024
            for v, _ in VAR:
                tot[v] += cnt * best[v]
            say(f"[dec] M={M} {name:18s} {kb:6.1f} KiB · b2b µs " + " · ".join(f"{v} {best[v]:.1f}" for v, _ in VAR))
            for v, tk in (VAR[0], VAR[-1]) if len(VAR) > 1 else VAR[:1]:
                dec_setup(tk, extra)
                pr = dec_call(kind, w, M, True)
                say(f"[dec]      phases {v}: start>ring {pr[1] / 1e3:.1f} ring>data {pr[2] / 1e3:.1f} data>end "
                    f"{pr[3] / 1e3:.1f} gap {pr[4] / 1e3:.1f} · posts/call {pr[5] / max(pr[0], 1):.1f} × {pr[6] / 1e3:.2f} µs")
        say(f"[dec] M={M} step total (calls × b2b µs): " + " · ".join(f"{v} {tot[v] / 1e3:.2f} ms" for v, _ in VAR))
    for n in extra:
        m.set_patch(n, keep[n])
    tune_base()


if "bw" in PARTS:
    # large all-reduces: GB/s = bytes per rank / time; base tuning, variants, the transport alone, NCCL
    rp = 5
    sizes = [(8 << 20, True), (50 << 20, True), (134 << 20, True), (50 << 20, False)]
    variants = [("base", (1024, 2, 4, 1, 0))] + [(v, t) for v, t in (
        ("chunk 512K", (512, 2, 4, 1, 0)), ("chunk 2M", (2048, 2, 4, 1, 0)), ("chunk 4M", (4096, 2, 4, 1, 0)),
        ("copy 4", (1024, 4, 4, 1, 0)), ("copy 8", (1024, 8, 4, 1, 0)), ("add 8", (1024, 2, 8, 1, 0)),
        ("add 16", (1024, 2, 16, 1, 0)), ("ahead 2", (1024, 2, 4, 2, 0)), ("ahead 4", (1024, 2, 4, 4, 0)),
        ("ahead 2 · 4/8 blk", (1024, 4, 8, 2, 0)), ("transport only", (1024, 2, 4, 1, 1)))
        if t != (1024, 2, 4, 1, 0)]
    if a.variants:
        variants = [(n, tuple(int(x) for x in n.split("/"))) for n in a.variants.split(",")]
    for b, f32 in sizes:
        out = []
        for name, t in variants:
            m.tune(*t)
            ms = m.time_big(b, f32, rp)
            out.append(f"{name} {b / ms / 1e6:.1f}")
        m.tune(1024, 2, 4, 1, 0)
        m.set_patch("rdma_ar", False)
        ms = m.time_big(b, f32, 3)
        m.set_patch("rdma_ar", True)
        out.append(f"NCCL {b / ms / 1e6:.1f}")
        say(f"[bw] {b >> 20} MB {'fp32' if f32 else 'bf16'} GB/s: " + " · ".join(out))

if "overlap" in PARTS:
    # prefill: the half-chunk VHA z all-reduce (2048 rows × 16 × 512 fp32 = 67 MB) and o_proj (2048 × 4096 bf16)
    # alone, a bf16 GEMM loop alone, and both at once (the all-reduce on the comm stream)
    A = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    Bm = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    C = torch.empty(4096, 4096, device=dev, dtype=torch.bfloat16)

    def ev():
        return torch.cuda.Event(enable_timing=True)

    def gemms(k):
        for _ in range(k):
            torch.matmul(A, Bm, out=C)

    for name, n, dt in (("z fp32 67 MB", 2048 * 16 * 512, torch.float32), ("o bf16 17 MB", 2048 * 4096, torch.bfloat16)):
        z = torch.zeros(n, device=dev, dtype=dt)
        for _ in range(2):
            m.ar(z)
        gemms(3)
        m.barrier()
        torch.cuda.synchronize()
        ts = {}
        for mode in ("ar", "gemm", "both"):
            m.barrier()
            torch.cuda.synchronize()
            e0, e1 = ev(), ev()
            e0.record()
            if mode == "ar":
                m.ar(z)
            elif mode == "gemm":
                gemms(4)
            else:
                tk = m.ar_async(z)
                gemms(4)
                m.join(tk)
            e1.record()
            torch.cuda.synchronize()
            ts[mode] = e0.elapsed_time(e1)
        say(f"[overlap] {name}: all-reduce {ts['ar']:.2f} ms · 4 GEMMs {ts['gemm']:.2f} ms · together {ts['both']:.2f} ms "
            f"(serial {ts['ar'] + ts['gemm']:.2f}; hidden {100 * (ts['ar'] + ts['gemm'] - ts['both']) / ts['ar']:.0f}% of the all-reduce)")

m.barrier()
m.close()
say(f"[comm] done · {'OK' if not fails else f'{fails} failures'}")
sys.exit(1 if fails else 0)
