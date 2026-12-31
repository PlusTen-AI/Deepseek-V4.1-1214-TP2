#!/usr/bin/env python3
"""test_fitq_kcut.py — FitqLin::kcut (kernels/fitq, fitq_dense.h): a K cut's y = bf16(fl(bf16(y_lo)) + fl(bf16(y_hi)))
against its definition, one GPU, synthetic linears (test_fitqd.py's rand_lin: random words are valid tiles). The
reference is the definition itself: the two K parts as linears of their own (an input split: streams rows [0, cut/16)
| [cut/16, K/16), σ_in [0, cut) | [cut, K), x[:, :cut] | x[:, cut:]) — each the library's plain call (test_fitqd.py's
checks: every kernel the same bits) rounded to bf16, the official row-parallel partials — then their fp32 sum rounded
to bf16 in torch. Shape: Mistral 5 Flash's DSA wo (fq5, K 8192 → 2816 a rank under P4860 / 5632, cut 4096 = heads
0–15 | 16–31), the engine's switches (dk, dws, wseq, whd; prompt chunks A8 under pf8n + the decode cache, pf8m / pf8s,
grp9, pf_res 1, dc_rows 1024; a8_xr off).
  bits   y(kcut) == the reference at every form: decode kinds A16 M 1 … 64 (fk_k, gemm_n / gemm_n2 + fin_n, dec_k + fin_k)
         and past them (M 65, 200: the two parts' calls), no workspace, a forced kernel; fitq_linear_n of P4860's two
         output halves (M 4 / 16 / 32); A8 (P4863's decode kinds M 16, prompt chunks M 40: dec_k + fin_k; M 2048 / 8192:
         gemm8r_k's cut form; pf8n off: the parts' calls; P1444's one chain: gemm8r_k F 6) and the pair as one
         fitq_linear_n prompt chunk; the uncut call's elements that differ (counted, the old form)
  --time µs a call, weights cold (copies cycled past the L2): decode M 1 / 16 (the c=1 / c=4 verify shapes), the P4860
         half (the served call), cut off vs on (the prompt chunk's cost: the engine's step_prof)
  python3 engine/tests/test_fitq_kcut.py [--time]   (dev container, one GPU)"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
from test_fitqd import CODES, rand_lin  # noqa: E402

K, CUT = 8192, 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--pair-only", action="store_true", help="only the A8 prompt pair (one fitq_linear_n, gemm8r_k)")
    a = ap.parse_args()
    X = ext.load("fitqd", ["tests/bind/fitqd_k.cu"])
    X.init()
    X.set_model(True, False)
    X.set_a8_xr(False)
    X.set_lin_a8d(False)  # (dsa.wo is no P1440 linear)
    X.set_dk(True), X.set_dws(True), X.set_wseq(True), X.set_whd(True)
    X.set_pf8n(True), X.set_pf8(True, True), X.set_pf_grp(True, False, 1), X.set_dc_rows(1024, 1024)
    X.dcache(480 << 20)
    torch.manual_seed(5)
    cv, W, c, unit, wide = CODES["fq5"]
    bad = []
    lins = {N: rand_lin("fq5", K, N)[:4] for N in (2816, 5632)}
    pair = [rand_lin("fq5", K, 2816)[:4] for _ in range(2)]
    pair[1] = pair[1][:2] + (pair[0][2],) + pair[1][3:]  # (one σ_in: P4860's two output halves of one wo)

    def parts(L):
        st, sr, si, so = L
        return (st[:CUT // 16].contiguous(), sr, si[:CUT].contiguous(), so), (st[CUT // 16:].contiguous(), sr,
                                                                                si[CUT:].contiguous(), so)

    def call(L, x, kind, cut, ws=True):
        X.set_lin_kcut(cut)
        y = X.linear(*L, cv, unit, 128, x, 1, None, kind, ws, 0)
        X.set_lin_kcut(0)
        return y

    def ref(L, x, kind, ws=True):
        lo, hi = parts(L)
        return (call(lo, x[:, :CUT], kind, 0, ws).float() + call(hi, x[:, CUT:], kind, 0, ws).float()).bfloat16()

    def check(name, y, r, old):
        same = torch.equal(y, r)
        nd = int((old != r).sum())
        if not same:
            bad.append(f"{name}: y(kcut) != reference ({int((y != r).sum())} of {r.numel()})")
        print(f"{name:34s} cut == ref {'yes' if same else 'NO'} · uncut differs {nd:9d} / {r.numel():9d} "
              f"({nd / r.numel():.4%})", flush=True)

    def single(name, N, M, kind, ws=True, force=0):
        L = lins[N]
        x = (torch.randn(M, K, device="cuda") * 2).bfloat16()
        X.force(force)
        y = call(L, x, kind, CUT, ws)
        X.force(0)
        check(name, y, ref(L, x, kind, ws), call(L, x, kind, 0, ws))

    def paired(name, M, kind):
        x = (torch.randn(M, K, device="cuda") * 2).bfloat16()
        args = ([p[0] for p in pair], [p[1] for p in pair], [p[2] for p in pair], [p[3] for p in pair], cv, unit, 128)
        X.set_lin_kcut(CUT)
        ys = X.linear_n(*args, [x, x], kind)
        X.set_lin_kcut(0)
        if not ys:
            print(f"{name:34s} fitq_linear_n not taken (the members' own calls)", flush=True)
            return
        for i, p in enumerate(pair):
            check(f"{name} member {i}", ys[i], ref(p, x, kind), call(p, x, kind, 0))

    if a.pair_only:
        X.set_model(True, True)
        paired("A8 prompt pair M 2048", 2048, 1)
        paired("A8 prompt pair M 8192", 8192, 1)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    # decode kinds, A16 (Flash's: verify / draft / decode)
    for M in (1, 4, 16, 32, 40, 64, 65, 200):
        single(f"A16 dec 2816 M {M}", 2816, M, 0)
    single("A16 dec 5632 M 4", 5632, 4, 0)
    single("A16 dec 5632 M 16", 5632, 16, 0)
    single("A16 dec 2816 M 16 no ws", 2816, 16, 0, ws=False)
    single("A16 dec 2816 M 16 force 1", 2816, 16, 0, force=1)
    single("A16 prompt 2816 M 200 (a16)", 2816, 200, 1)
    for M in (4, 16, 32, 40):
        paired(f"A16 dec pair M {M}", M, 0)
    # A8: P4863's decode kinds and the prompt chunks (Flash: a8_prefill)
    X.set_model(True, True)
    single("A8 dec 2816 M 16", 2816, 16, 0)
    single("A8 prompt 2816 M 40", 2816, 40, 1)
    for M in (2048, 8192):
        single(f"A8 prompt 2816 M {M}", 2816, M, 1)
    single("A8 prompt 5632 M 2048", 5632, 2048, 1)
    paired("A8 prompt pair M 2048", 2048, 1)
    paired("A8 prompt pair M 8192", 8192, 1)
    X.set_pf8n(False)
    single("A8 prompt 2816 M 2048 pf8n off", 2816, 2048, 1)
    X.set_pf8n(True)
    X.set_ch1(True, True)
    single("A8 prompt 2816 M 2048 ch1+q256", 2816, 2048, 1)
    X.set_ch1(False, False)
    X.set_model(True, False)

    if a.time:
        copies = 8  # (8 × 14.4 MB: past the L2)
        cl = [rand_lin("fq5", K, 2816)[:4] for _ in range(copies)]
        for M in (1, 16):
            x = (torch.randn(M, K, device="cuda") * 2).bfloat16()
            t = {}
            for cut in (0, CUT):
                X.set_lin_kcut(cut)
                t[("one", cut)] = X.bench_n([l[0] for l in cl], [l[1] for l in cl], [l[2] for l in cl],
                                            [l[3] for l in cl], 1, cv, unit, 128, x, False, 0, 400) * 1e3
                X.set_lin_kcut(0)
            print(f"time dec M {M:2d}: dsa.wo half (P4860) off {t[('one', 0)]:7.2f} → on {t[('one', CUT)]:7.2f} µs",
                  flush=True)
    print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
