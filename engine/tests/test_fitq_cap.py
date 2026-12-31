#!/usr/bin/env python3
"""test_fitq_cap.py — fitq_cta_cap (kernels/fitq: fk_k / gemm_n / gemm_n2 in the grid-stride form at most cap CTAs) on
one GPU, at Mistral 5 Flash's TP2 GDP input group (fq5 5632 → 2560 / 7680 / 3840 / 1280, one fitq_linear_n, 720 split
CTAs), random words (valid tiles):
  bits   every M 1 … 64: each cap's outputs == the uncapped call's (bitwise; ≤ 16 rows fk_k, 17 … 32 the three-kernel
         form's gemm_n2, 33 … 64 gemm_n2 with FitqModel::dk64 — --dk64; without it fitq_linear_n takes ≤ 32 rows)
  time   µs a call solo (cudaEvent loop, weights cold: copies cycled past L2) at M 4 / 12 / 16 / 24, each cap
  node, dev container:  python3 engine/tests/test_fitq_cap.py [--caps 24,48,96] [--no-time]"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="24,48,96")
    ap.add_argument("--no-time", action="store_true")
    ap.add_argument("--dk64", action="store_true", help="FitqModel::dk64 on (fitq_linear_n to 64 rows)")
    a = ap.parse_args()
    caps = [int(c) for c in a.caps.split(",")]
    X = ext.load("fitqd", ["tests/bind/fitqd_k.cu"])
    X.init()
    X.set_model(True, False)
    X.set_dk(True)
    X.set_dk64(a.dk64)
    top = 64 if a.dk64 else 32
    gen = torch.Generator().manual_seed(7)
    L = [rand_lin(N, gen) for N in NS]
    st, sr, si, so = ([l[i] for l in L] for i in range(4))
    xs = (torch.randn(64, K, generator=gen) * 2).bfloat16().cuda()
    bad = []
    for M in range(1, top + 1):
        x = [xs[:M]] * 4
        X.cta_cap(0)
        ref = [y.cpu() for y in X.linear_n(st, sr, si, so, FQ5[0], FQ5[2], 128, x, 0)]
        if len(ref) != 4:
            bad.append(f"M {M}: not taken")
            continue
        for c in caps:
            X.cta_cap(c)
            ys = X.linear_n(st, sr, si, so, FQ5[0], FQ5[2], 128, x, 0)
            X.cta_cap(0)
            for j in range(4):
                if not torch.equal(ys[j].cpu(), ref[j]):
                    bad.append(f"M {M} cap {c} member {j}")
    print(f"bits: M 1 … {top} × caps {caps}: " + ("every output == the uncapped call's (bitwise)" if not bad else
                                              f"DIFFERENT {bad[:12]}"), flush=True)
    if not a.no_time:
        gb = sum(K * N * FQ5[1] * 4 / 256 + N * 4 for N in NS)
        G = max(2, math.ceil(96e6 / gb))
        C = [rand_lin(N, gen) for _ in range(G) for N in NS]
        args = ([l[0] for l in C], [l[1] for l in C], [l[2] for l in C], [l[3] for l in C], 4, FQ5[0], FQ5[2], 128)
        fl = gb / 237e9 * 1e6
        for M in (4, 12, 16, 24):
            x = torch.randn(M, K, device="cuda").bfloat16()
            r = []
            for c in [0] + caps:
                X.cta_cap(c)
                r.append((c, X.bench_n(*args, x, True, 0, max(40, 4 * G)) * 1e3))
            X.cta_cap(0)
            print(f"time M {M:2d}: " + " · ".join(f"cap {c or 'none'} {v:6.1f} µs" for c, v in r) +
                  f"  (floor {fl:.1f} µs at 237 GB/s)", flush=True)
    print("PASS" if not bad else "FAIL")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
