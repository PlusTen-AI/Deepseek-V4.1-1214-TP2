#!/usr/bin/env python3
"""test_fitq_stripe.py — P1432 fitq_stripe (kernels/fitq/fitq_stripe.cuh: rot_n + gemm_st, one CTA a 128-column block
over the whole k, a cp.async ring a warp) on one GPU, at Mistral 5 Flash's TP2 GDP input group (fq5 5632 → 2560 / 7680 /
3840 / 1280, one fitq_linear_n: 120 column blocks; the default call 720 split CTAs), random words (valid tiles):
  bits   every M 1 … 32: each form's outputs == the default call's (fitq_stripe off: fk_k ≤ 16 rows, rot_n + gemm_n2 +
         fin_n above) — bitwise
  info   each form's kernel at M 4 / 12 / 16 / 24 (and 8 / 32): registers, spill bytes, shared memory, CTAs an SM alone
         (occupancy API), and how many fit on an SM beside one routed-expert CTA (k_gemm_dec_fq: --expert regs × 256
         threads, bytes of shared memory) by this GPU's per-SM limits
  time   µs a call solo (cudaEvent loop, weights cold: copies cycled past L2) at M 4 / 12 / 16 / 24, each form
         (--ref also times the default call; its record: c4fix unit-u1 256.1 / 273.2 / 267.5 / 314.5)
  node, dev container:  python3 engine/tests/test_fitq_stripe.py [--forms 0,1] [--time-forms …] [--time-m 4,12,16,24]
                        [--no-time] [--ref]
  forms (fitq_test_st): 0 the rule's (the CTA's bulk-copy ring: 4 stages × 4 k rows ≤ 16 rows, 3 above); FITQ_TEST_KO
  builds: 1 a ring a warp (4 × 4 k tiles of 16-byte cp.async) + the CTA's k rows into L2 16 ahead"""
import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

FQ5 = (0x8A, 40, 114.5)  # code, words a tile, unit (test_fitqd.py CODES)
K, NS = 5632, (2560, 7680, 3840, 1280)


def rand_lin(N, gen):
    st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, FQ5[1]), dtype=torch.int32, generator=gen).cuda()
    sr = (torch.rand(N, generator=gen) * 0.02 + 0.005).cuda()
    si = (torch.randint(0, 2, (K,), generator=gen) * 2 - 1).half().cuda()
    so = (torch.randint(0, 2, (N,), generator=gen) * 2 - 1).half().cuda()
    return st, sr, si, so


def fits(lim, regs, smem, expert):
    """CTAs of 256 threads (regs, smem bytes a CTA) on one SM beside `expert` (regs, smem) CTAs — registers by the
    warp's 256-register unit, shared memory plus the per-block reserve"""
    R, S, rsv, thr, blk = lim[:5]
    def ra(r):
        return 8 * math.ceil(r * 32 / 256) * 256
    er, es = expert
    n = 0
    while (n + 1) * ra(regs) + ra(er) <= R and (n + 1) * (smem + rsv) + (es + rsv) <= S and (n + 2) * 256 <= thr \
            and n + 2 <= blk:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", default="0,1", help="forms the bits and info cover")
    ap.add_argument("--time-m", default="4,12,16,24", help="rows timed")
    ap.add_argument("--time-forms", default="", help="forms timed (default: --forms)")
    ap.add_argument("--no-time", action="store_true")
    ap.add_argument("--ref", action="store_true", help="time the default call too (on record: c4fix unit-u1)")
    ap.add_argument("--expert", default="118,18048", help="the routed-expert CTA beside it: regs, shared bytes")
    a = ap.parse_args()
    forms = [int(f) for f in a.forms.split(",")]
    tforms = [int(f) for f in a.time_forms.split(",")] if a.time_forms else forms
    expert = tuple(int(v) for v in a.expert.split(","))
    X = ext.load("fitqd", ["tests/bind/fitqd_k.cu"])
    X.init()
    X.set_model(True, False)
    X.set_dk(True)
    lim = X.dev_limits()
    print(f"GPU per SM: {lim[0]} registers, {lim[1]} B shared ({lim[2]} reserved a block), {lim[3]} threads, "
          f"{lim[4]} blocks; {lim[5]} SMs", flush=True)
    for fm in forms:
        X.test_st(fm)
        for M in (4, 8, 12, 16, 24, 32):
            r, loc, dyn, occ, sta = X.st_info(FQ5[0], M)
            print(f"info form {fm} M {M:2d}: {r} regs, {loc} B spill, {dyn} + {sta} B shared, {occ} CTAs an SM alone, "
                  f"{fits(lim, r, dyn + sta, expert)} beside one expert CTA ({expert[0]} regs, {expert[1]} B)",
                  flush=True)
    X.test_st(0)
    gen = torch.Generator().manual_seed(7)
    L = [rand_lin(N, gen) for N in NS]
    st, sr, si, so = ([l[i] for l in L] for i in range(4))
    xs = (torch.randn(32, K, generator=gen) * 2).bfloat16().cuda()
    bad = []
    for M in range(1, 33):
        x = [xs[:M]] * 4
        X.stripe(0)
        ref = [y.cpu() for y in X.linear_n(st, sr, si, so, FQ5[0], FQ5[2], 128, x, 0, False, None)]
        if len(ref) != 4:
            bad.append(f"M {M}: not taken")
            continue
        for fm in forms:
            X.test_st(fm)
            X.stripe(1)
            ys = X.linear_n(st, sr, si, so, FQ5[0], FQ5[2], 128, x, 0, False, None)
            X.stripe(0)
            if len(ys) != 4:
                bad.append(f"M {M} form {fm}: not taken")
                continue
            for j in range(4):
                if not torch.equal(ys[j].cpu(), ref[j]):
                    bad.append(f"M {M} form {fm} member {j}")
    X.test_st(0)
    print(f"bits: M 1 … 32 × forms {forms}: " + ("every output == the default call's (bitwise)" if not bad else
                                              f"DIFFERENT {bad[:12]}"), flush=True)
    if not a.no_time and not bad:
        gb = sum(K * N * FQ5[1] * 4 / 256 + N * 4 for N in NS)
        G = max(2, math.ceil(96e6 / gb))
        C = [rand_lin(N, gen) for _ in range(G) for N in NS]
        args = ([l[0] for l in C], [l[1] for l in C], [l[2] for l in C], [l[3] for l in C], 4, FQ5[0], FQ5[2], 128)
        fl = gb / 237e9 * 1e6
        for M in (int(v) for v in a.time_m.split(",")):
            x = torch.randn(M, K, device="cuda").bfloat16()
            r = []
            if a.ref:
                X.stripe(0)
                r.append(("default", X.bench_n(*args, x, True, 0, max(40, 4 * G)) * 1e3))
            for fm in tforms:
                X.test_st(fm)
                X.stripe(1)
                r.append((f"form {fm}", X.bench_n(*args, x, True, 0, max(40, 4 * G)) * 1e3))
                X.stripe(0)
            X.test_st(0)
            print(f"time M {M:2d}: " + " · ".join(f"{n} {v:6.1f} µs" for n, v in r) +
                  f"  (floor {fl:.1f} µs at 237 GB/s)", flush=True)
    print("PASS" if not bad else "FAIL")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
