#!/usr/bin/env python3
"""test_fitqd_dec.py — the FITQ 2.0 dense library's A16 decode / verify calls at Muse Glimmer 1.5's TP2 rank shapes
(synthetic linears: random words are valid tiles), one GPU, no reference decoder (kernel against kernel):
  bits   the rule with FitqModel::dk + dk64 on (P1401 + P1404) and dk's three-kernel form forced (force 6, dk64) == the
         decode kernel (dk off:
         dec_k with a workspace, and its serial order, force 16) at the c4 verify widths past 32 rows (M 33 … 64), fp32
         and bf16 out; fitq_linear_n (q ‖ k ‖ v ‖ gate) == the members' decode-kernel calls
  --time ms a call, weights cold (copies cycled past the L2, as a step reads each matrix once), against the bytes floor
         (237 GB/s): dk's rule (dk64 on) at M 1 / 16 / 32 / 36 / 48 / 64 and dk64 off (the decode kernel) at M 36 / 64
  --dkf  P1406 fitq_dkf + P1407 fitq_dk128 (the finish in the GEMM; 65 … 128 rows): bits == the decode kernel (force 1) at
         M 1 … 128 (fp32 / bf16 / acc out; the rule and force 17; fitq_linear_n), then (with --time) their rule's cold µs at
         M 1 … 128
  --ws   P1411 fitq_dws (the warp-specialized turned form, force 31): bits == the decode kernel (force 1) at M 1 … 64
         (fp32 / bf16 / acc out, a 2-slot ring, fitq_linear_n), then cold µs at M 1 … 64, its knockouts (no MMA / the
         stream alone) at M 8 / 32, and the bytes read as plain sequential streams (probe_seq) — against the bytes floor
  --wide P1420 fitq_dkw (Glimmer's TP1 gate / up 6656 → 19968, fq4 / fq4p5, and a 32768-wide fq5 call): bits, with
         every Glimmer flag on + P1420 (force 0, and force 32 at ≤ 40 rows: gemm_wc in column pieces), == the decode
         kernel (force 1, dk off) at M 1 … 64 (fp32 / bf16 / acc out); P1411's rule at the TP2 CASES (--p1411's bits:
         gemm_wc's piece fields at their defaults); then (with --time) cold µs a call at M 1 … 64, P1420 off (the
         rule before: the decode kernel, the prompt GEMM past 16 rows) against on
  --wseq P1421 fitq_wseq (gemm_wc launches back to back after one rot_n): bits — gate ‖ up pairs (TP2 9984, TP1 19968
         wide, fq4 / fq4p5, fp32 and bf16 out) through fitq_linear_n and down's single calls, at pieces of ≤ 96 / 48 /
         32 blocks (and force 34), == the members' decode-kernel calls (force 1, dk off) at M 1 … 40; then (with
         --time) cold µs: the pair as today's two calls against P1421 at each piece size, down against its rule
  --wt64 P1425 fitq_wt64 (gemm_wt to 64 rows) + P1426 fitq_wcq (groups of 33 … 40 rows by gemm_wc): bits — gate /
         down at TP2 widths, M 49 … 64 (force 0 and 33), and q ‖ k ‖ v ‖ gate (fitq_linear_n) at M 33 … 40, fp32 / bf16 /
         acc out == the decode kernel; then (with --time) cold µs off / on
  --whd  P1430 fitq_whd (the fq6 head, rot_out 1, by gemm_wc pieces at ≤ 40 rows): bits at TP2 / TP1 head widths, M 1 …
         40, fp32 out == the decode kernel; then (with --time) cold µs off (the rule: the decode kernel / the prompt GEMM)
         / on
  --flat item A's table (one run): every Glimmer TP2 and Flash TP2 dense shape (and both heads) — bits of the Glimmer
         flag set == the decode kernel at M 1 … 64, then cold µs and ×floor by M for Flash's flags today (dk) and the
         Glimmer set (P1401 … P1430); results/runs/2026-12-29-mg15-spd/u9-flat.log
  --m5f  Mistral 5 Flash's TP2 trunk shapes (M5F_CASES, Flash's flag set: dk on, dk64 / dk128 / dcs / dsw off): P1406 /
         P1411 / both on (force 0) == the decode kernel (force 1, dk off) at M 1 … 32 (fp32 / bf16 / acc out,
         fitq_linear_n), then (with --time) cold µs a call of dk alone / +dkf / +dws / both at M 4 / 16 (Flash's c1 / c4
         verify widths: MTP 3 drafts)
  node, dev container:  python3 engine/tests/test_fitqd_dec.py [--time] [--dkf] [--ws] [--m5f]"""
import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
from test_fitqd import CODES, rand_lin  # noqa: E402

# Muse Glimmer 1.5 TP2 rank slices (hidden 6656, q / gate 4096 → 2048 a rank, kv 256 → 128, FFN 19968 → 9984): the
# pack's codes (attn q / k / v / gate fq5p5 (47 layers) | fq5; o fq6 (37) | fq5p5; gate / up fq4 (36) | fq4p5; down
# fq4p5)
CASES = [("attn.qkvg", "fq5p5", 6656, (2048, 128, 128, 2048)), ("attn.o", "fq6", 2048, (6656,)),
         ("attn.o", "fq5p5", 2048, (6656,)), ("ffn.gate", "fq4", 6656, (9984,)), ("ffn.gate", "fq4p5", 6656, (9984,)),
         ("ffn.down", "fq4p5", 9984, (6656,))]
# Mistral 5 Flash TP2 rank 0 trunk slices (Mia FITQ2 3.5: fq5 trunk, fq6 indexer wq_b; the head > 16384 outputs is not
# dk's): test_fitqd.py bench_dk's cases without the head
M5F_CASES = [("gdp.in", "fq5", 5632, (2560, 7680, 3840, 1280)), ("gdp.wo", "fq5", 1280, (5632,)),
             ("dsa.qkv", "fq5", 5632, (8192, 256, 256)), ("dsa.wo", "fq5", 8192, (5632,)),
             ("dsa.iq", "fq6", 5632, (1024,)), ("sh.w1", "fq5", 5632, (3584,)), ("sh.w2", "fq5", 3584, (5632,)),
             ("dense.w1", "fq5", 5632, (11264,)), ("dense.w2", "fq5", 11264, (5632,)),
             ("moe.down", "fq5", 5632, (1536,)), ("moe.up", "fq5", 1536, (5632,))]
M5F_M = (1, 4, 5, 8, 12, 13, 16, 17, 20, 24, 28, 32)
M5F_SETS = (("dk", False, False), ("+dkf", True, False), ("+dws", False, True), ("+dkf+dws", True, True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--cfg", default="", help="ms of dk's forms and configs (same bits) at these cases' shapes (comma "
                    "list of CASES names), M 1 / 4 / 9 / 16 / 24 / 32, weights cold")
    ap.add_argument("--no-bits", action="store_true", help="timing only")
    ap.add_argument("--dkf", action="store_true", help="P1406 / P1407 bits (and --time: their µs) only")
    ap.add_argument("--cs", action="store_true", help="with --dkf: P1408 fitq_dcs (the column-serial form) on too — "
                    "the engine's set (bits force 0 / 25; --time its rule)")
    ap.add_argument("--sw", action="store_true", help="P1409's weight ring (test_cfg lv 1 / 2): bits == the decode "
                    "kernel at M 1 … 128, then cold µs against P1406's rule at M 1 … 64")
    ap.add_argument("--nfcfg", action="store_true", help="P1406's configs (same bits): row tiles a CTA (mtb 2) and CTAs "
                    "an SM at 1 row tile (mb 2 / 3) against its rule, P1408 too, cold µs at M 8 … 128")
    ap.add_argument("--ws", action="store_true", help="P1411 bits, cold µs, knockouts, sequential-stream probe")
    ap.add_argument("--ws-force", type=int, default=32, help="with --ws: the kernel forced (32 P1411 gemm_wc)")
    ap.add_argument("--no-seq", action="store_true", help="with --ws: no sequential-stream probe")
    ap.add_argument("--p1411", action="store_true", help="P1411's bits only: the engine's rule (force 0, every Glimmer "
                    "flag on: P1401 … P1409 + P1411 — gemm_wc and gemm_wt where it takes them) == the decode kernel at "
                    "M 1 … 64")
    ap.add_argument("--wcko", action="store_true", help="gemm_wc (force 32): its stream's knockouts (2 the stream with "
                    "the consumers' hand-off and the A copies, 3 no A copies, 4 no consumers, 5 neither) at M 8 / 32, "
                    "then its cold µs at M 1 … 56 — every case, cold")
    ap.add_argument("--flat", action="store_true", help="item A's bits + µs table (Glimmer + Flash shapes)")
    ap.add_argument("--whd", action="store_true", help="P1430 fitq_whd bits (and --time: its cold µs)")
    ap.add_argument("--a8d", action="store_true", help="P1440 gemm8d at Flash's small TP2 shapes: bits == the decode "
                    "kernel's A8 (force 1) by piece size, then (with --time) cold µs: A16 today / A8 today (quant_k + "
                    "dec_k) / gemm8d by piece size, against the floor")
    ap.add_argument("--wt64", action="store_true", help="P1425 / P1426 bits (and --time: their cold µs)")
    ap.add_argument("--wseq", action="store_true", help="P1421 fitq_wseq bits (and --time: its cold µs)")
    ap.add_argument("--wide", action="store_true", help="P1420 fitq_dkw bits (and --time: its cold µs)")
    ap.add_argument("--g3", action="store_true", help="G3 (01-01): gemm_wt pieces of TP1's wide gate / up (test_wt 1) and gemm_wt's totals in shared memory from NJ 6 (test_wt vs 6): bits == the decode kernel at every M 33 … 64, then (--time) cold µs against today's forms")
    ap.add_argument("--m5f", action="store_true", help="Mistral 5 Flash's shapes and flags: P1406 / P1411 bits (and "
                    "--time: cold µs at M 4 / 16)")
    ap.add_argument("--pat", action="store_true", help="the stream's read patterns (probe_pat: pieces of k rows, 16-byte "
                    "loads or bulk copies) and gemm_wc's stream alone at L2-prefetch depths, gate / down fq4p5, cold")
    a = ap.parse_args()
    X = ext.load("fitqd", ["tests/bind/fitqd_k.cu"])
    X.init()
    X.set_model(True, False)
    X.set_dk64(True)  # (only read with dk on)
    torch.manual_seed(11)
    if a.m5f:
        X.set_dk64(False)
        bad = [] if a.no_bits else m5f_bits(X)
        if a.time and not bad:
            m5f_time(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.nfcfg:
        dkf_cfg(X)
        sys.exit(0)
    if a.whd:
        bad = [] if a.no_bits else whd_bits(X)
        if a.time and not bad:
            whd_time(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.a8d:
        bad = [] if a.no_bits else a8d_bits(X)
        if a.time and not bad:
            a8d_time(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.flat:
        bad = [] if a.no_bits else flat_bits(X)
        if a.time and not bad:
            flat_time(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.wt64:
        bad = [] if a.no_bits else wt64_bits(X)
        if a.time and not bad:
            wt64_time(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.wseq:
        bad = [] if a.no_bits else wseq_bits(X)
        if a.time and not bad:
            wseq_time(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.g3:
        bad = [] if a.no_bits else g3_bits(X)
        if a.time and not bad:
            g3_time(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.wide:
        bad = [] if a.no_bits else wide_bits(X)
        if not a.no_bits:
            bad += ws_bits(X, 0)
            print("bits P1411 (the rule, TP2 cases): " + ("= the decode kernel" if not any(
                not b.startswith("wide ") for b in bad) else "DIFFERS"), flush=True)
        if a.time and not bad:
            wide_time(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.pat:
        pat_time(X)
        sys.exit(0)
    if a.p1411:
        bad = ws_bits(X, 0)
        print("bits P1411 (the rule): " + ("= the decode kernel" if not bad else "DIFFERS"), flush=True)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.wcko:
        bad = [] if a.no_bits else ws_bits(X, 32)
        print("bits wc (force 32): " + ("= the decode kernel" if not bad else "DIFFERS"), flush=True)
        if not bad:
            wcko_time(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.ws:
        bad = [] if a.no_bits else ws_bits(X, a.ws_force)
        print(f"bits ws (force {a.ws_force}): " + ("= the decode kernel" if not bad else "DIFFERS"), flush=True)
        if not bad:
            ws_time(X, a.ws_force, not a.no_seq)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad[:40]))
        sys.exit(1 if bad else 0)
    if a.sw:
        bad = sw_test(X)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    if a.dkf:
        bad = [] if a.no_bits else dkf_bits(X, a.cs)
        if a.time:
            dkf_time(X, a.cs)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    bad = []
    for name, code, K, Ns in ([] if a.no_bits else CASES):
        cv, W, c, unit, wide = CODES[code]
        L = [rand_lin(code, K, N) for N in Ns]
        x = (torch.randn(64, K) * 2).bfloat16().cuda()
        for M in (33, 36, 40, 48, 52, 64):
            for l in L:
                args = (l[0], l[1], l[2], l[3], cv, unit, 128)
                for mode in (0, 1):
                    X.set_dk(False)
                    X.force(0)
                    ref = X.linear(*args, x[:M], mode, None, 0, True, 0).cpu()
                    X.force(16)
                    if not torch.equal(X.linear(*args, x[:M], mode, None, 0, True, 0).cpu(), ref):
                        bad.append(f"{name} {code} M {M} mode {mode}: dec_k serial ≠ dec_k")
                    for force, dk, pf in ((0, True, 0), (6, False, 0), (0, True, 1)):  # (pf 1: 1 CTA an SM)
                        X.set_dk(dk)
                        X.force(force)
                        X.test_dk(pf, -1)
                        if not torch.equal(X.linear(*args, x[:M], mode, None, 0, True, 0).cpu(), ref):
                            bad.append(f"{name} {code} {K}→{l[0].shape[1] * 16} M {M} mode {mode} force {force} dk {dk}"
                                       f" pf {pf}")
                    X.test_dk(0, -1)
            if len(L) > 1:
                X.set_dk(False)
                X.force(0)
                own = [X.linear(l[0], l[1], l[2], l[3], cv, unit, 128, x[:M], 1, None, 0, True, 0).cpu() for l in L]
                X.set_dk(True)
                ys = X.linear_n([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], cv, unit,
                                128, [x[:M]] * len(L), 0)
                if not ys:
                    bad.append(f"{name} M {M}: fitq_linear_n not taken")
                elif not all(torch.equal(y.cpu(), o) for y, o in zip(ys, own)):
                    bad.append(f"{name} M {M}: fitq_linear_n ≠ the members' calls")
        X.set_dk(False)
        X.force(0)
        print(f"bits {name:9s} {code} {K}→{'/'.join(map(str, Ns))}: M 33 … 64 "
              f"{'= the decode kernel' if not any(name in b for b in bad) else 'DIFFERS'}", flush=True)
        del L
    if a.time:
        bench(X)
    if a.cfg:
        bench_cfg(X, a.cfg)
    print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1 if bad else 0)


def bench(X):
    for name, code, K, Ns in CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        r = []
        for M, dk, pf in ((1, True, 0), (16, True, 0), (32, True, 0), (36, False, 0), (36, True, 0), (36, True, 1),
                          (48, True, 0), (48, True, 1), (64, False, 0), (64, True, 0), (64, True, 1)):
            x = torch.randn(M, K, device="cuda").bfloat16()
            X.set_dk(True)
            X.set_dk64(dk)
            X.test_dk(pf, -1)
            X.force(0)
            v = X.bench_n(*args, x, n > 1 and (dk or M <= 32), 0, max(40, 2 * G))
            r.append(f"M {M:2d} {('dk' + (' mb1' if pf else '')) if dk else 'dec_k'} {v * 1e3:6.1f} µs ({v / fl:.2f}×)")
        X.test_dk(0, -1)
        X.set_dk(False)
        X.set_dk64(True)
        print(f"time {name:9s} {code} {K}→{'/'.join(map(str, Ns))} (G {G}): " + " · ".join(r) +
              f"  floor {fl * 1e3:6.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()


def m5f_flags(X, dk, dkf, dws):
    """Flash's FitqModel: dk (P1401), dkf (P1406, no dk128), dws (P1411); dk64 / dcs / dsw off"""
    X.set_dk(dk)
    X.set_dk64(False)
    X.set_dkf(dkf, False)
    X.set_dcs(False)
    X.set_dsw(False)
    X.set_dws(dws)


def m5f_bits(X):
    """each M5F_SETS (force 0) == the decode kernel (force 1, dk off) — every member, fp32 / bf16 / acc out;
    fitq_linear_n == the members' decode-kernel calls"""
    bad = []
    for name, code, K, Ns in M5F_CASES:
        cv, W, c, unit, wide = CODES[code]
        L = [rand_lin(code, K, N) for N in Ns]
        x = (torch.randn(32, K) * 2).bfloat16().cuda()
        for M in M5F_M:
            y0 = [torch.randn(M, l[0].shape[1] * 16, device="cuda") for l in L]
            refs = []
            for l, z0 in zip(L, y0):
                args = (l[0], l[1], l[2], l[3], cv, unit, 128)
                for mode in (0, 1, 2):
                    m5f_flags(X, False, False, False)
                    X.force(1)
                    ref = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                    if mode == 1:
                        refs.append(ref)
                    X.force(0)
                    for sn, dkf, dws in M5F_SETS:
                        m5f_flags(X, True, dkf, dws)
                        y = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                        if not torch.equal(y, ref):
                            bad.append(f"{name} {code} {K}→{l[0].shape[1] * 16} M {M} mode {mode} {sn}")
            if len(L) > 1:
                X.force(0)
                for sn, dkf, dws in M5F_SETS:
                    m5f_flags(X, True, dkf, dws)
                    ys = X.linear_n([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], cv,
                                    unit, 128, [x[:M]] * len(L), 0)
                    if not ys:
                        bad.append(f"{name} M {M} {sn}: fitq_linear_n not taken")
                    elif not all(torch.equal(y.cpu(), o) for y, o in zip(ys, refs)):
                        bad.append(f"{name} M {M} {sn}: fitq_linear_n ≠ the members' decode-kernel calls")
        X.force(0)
        m5f_flags(X, False, False, False)
        print(f"bits m5f {name:9s} {code} {K}→{'/'.join(map(str, Ns))}: M {M5F_M[0]} … {M5F_M[-1]} "
              f"{'= the decode kernel' if not any(b.startswith(name + ' ') for b in bad) else 'DIFFERS'}", flush=True)
        del L
    return bad


def m5f_time(X):
    """cold µs a call (G copies ≥ 1 GB cycled) of each M5F_SETS at M 4 / 16 against the bytes floor (237 GB/s)"""
    for name, code, K, Ns in M5F_CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        X.force(0)
        r = []
        for M in (4, 16):
            x = torch.randn(M, K, device="cuda").bfloat16()
            t = []
            for sn, dkf, dws in M5F_SETS:
                m5f_flags(X, True, dkf, dws)
                t.append(f"{X.bench_n(*args, x, n > 1, 0, max(40, 2 * G)) * 1e3:6.1f}")
            r.append(f"M {M:2d} " + " / ".join(t))
        m5f_flags(X, False, False, False)
        print(f"time m5f {name:9s} {code} {K}→{'/'.join(map(str, Ns))} (G {G}; µs dk / +dkf / +dws / +dkf+dws): " +
              " · ".join(r) + f"  floor {fl * 1e3:6.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()


DKF_M = (1, 5, 16, 17, 24, 32, 33, 48, 64, 65, 72, 96, 100, 128)


def dkf_flags(X, on, cs):
    """P1401 + P1404 + P1406 + P1407 (on), with cs P1408 + P1409 too (the engine's set) — off: dk off (the decode
    kernel)"""
    X.set_dk(on)
    X.set_dk64(True)
    X.set_dkf(on, on)
    X.set_dcs(on and cs)
    X.set_dsw(on and cs)


def dkf_bits(X, cs=False):
    """P1406 + P1407 (force 0 with the flags, and force 17) == the decode kernel (force 1: dec_k with a workspace at
    ≤ 64 rows, its serial order above) — every member, fp32 / bf16 / acc out; fitq_linear_n == the members' calls"""
    bad = []
    for name, code, K, Ns in CASES:
        cv, W, c, unit, wide = CODES[code]
        L = [rand_lin(code, K, N) for N in Ns]
        x = (torch.randn(128, K) * 2).bfloat16().cuda()
        for M in DKF_M:
            y0 = [torch.randn(M, l[0].shape[1] * 16, device="cuda") for l in L]
            refs = []
            for l, z0 in zip(L, y0):
                args = (l[0], l[1], l[2], l[3], cv, unit, 128)
                for mode in (0, 1, 2):
                    dkf_flags(X, False, cs)
                    X.force(1)
                    ref = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                    if mode == 1:
                        refs.append(ref)
                    dkf_flags(X, True, cs)
                    for force, ring in ((0, 0), (25 if cs else 17, 0)) + (() if cs else ((17, 2),)):
                        X.force(force)
                        X.test_ring(ring)
                        y = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                        X.test_ring(0)
                        if not torch.equal(y, ref):
                            bad.append(f"{name} {code} {K}→{l[0].shape[1] * 16} M {M} mode {mode} force {force} "
                                       f"ring {ring}")
            if len(L) > 1:
                for force in (0, 25 if cs else 17):
                    X.force(force)
                    ys = X.linear_n([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], cv,
                                    unit, 128, [x[:M]] * len(L), 0)
                    if not ys:
                        bad.append(f"{name} M {M} force {force}: fitq_linear_n not taken")
                    elif not all(torch.equal(y.cpu(), o) for y, o in zip(ys, refs)):
                        bad.append(f"{name} M {M} force {force}: fitq_linear_n ≠ the members' decode-kernel calls")
        X.force(0)
        dkf_flags(X, False, cs)
        print(f"bits {'cs ' if cs else ''}{name:9s} {code} {K}→{'/'.join(map(str, Ns))}: M {DKF_M[0]} … {DKF_M[-1]} "
              f"{'= the decode kernel' if not any(b.startswith(name + ' ') for b in bad) else 'DIFFERS'}", flush=True)
        del L
    return bad


def dkf_time(X, cs=False):
    """P1406 + P1407's rule (dk, dk64, dkf, dk128 on) cold µs a call at M 1 … 128 against the bytes floor (237 GB/s) —
    the rule without them: 2026-12-28-mg15-fitqdec unit-r2.log (M 1 / 16 / 32 / 36 / 48 / 64)"""
    for name, code, K, Ns in CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        dkf_flags(X, True, cs)
        X.force(0)
        r = []
        for M in (1, 8, 16, 24, 32, 40, 48, 64, 72, 96, 128):
            x = torch.randn(M, K, device="cuda").bfloat16()
            v = X.bench_n(*args, x, n > 1, 0, max(40, 2 * G))
            r.append(f"M {M:3d} {v * 1e3:6.1f} µs ({v / fl:.2f}×)")
        dkf_flags(X, False, cs)
        print(f"time {'cs' if cs else 'dkf'} {name:9s} {code} {K}→{'/'.join(map(str, Ns))} (G {G}): " + " · ".join(r) +
              f"  floor {fl * 1e3:6.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()


def sw_test(X):
    """P1409 (force 17 with test_cfg lv 1 / 2): bits == the decode kernel, then cold µs against the rule (lv 0)"""
    bad = []
    for name, code, K, Ns in CASES:
        cv, W, c, unit, wide = CODES[code]
        L = [rand_lin(code, K, N) for N in Ns]
        x = (torch.randn(128, K) * 2).bfloat16().cuda()
        for M in (1, 5, 16, 24, 33, 48, 64, 80, 128):
            for l in L:
                args = (l[0], l[1], l[2], l[3], cv, unit, 128)
                dkf_flags(X, False, False)
                X.force(1)
                ref = X.linear(*args, x[:M], 1, None, 0, True, 0).cpu()
                dkf_flags(X, True, False)
                X.force(17)
                for lv in (1, 2):
                    X.test_cfg(0, 0, lv)
                    if not torch.equal(X.linear(*args, x[:M], 1, None, 0, True, 0).cpu(), ref):
                        bad.append(f"sw {name} {code} M {M} lv {lv}")
                X.test_cfg(0, 0, 0)
        X.force(0)
        dkf_flags(X, False, False)
        del L
    print("bits sw: " + ("= the decode kernel" if not bad else "DIFFERS"), flush=True)
    for name, code, K, Ns in CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        dkf_flags(X, True, False)
        X.force(17)
        r = []
        for M in (1, 8, 24, 32, 48, 64):
            x = torch.randn(M, K, device="cuda").bfloat16()
            t = []
            for lv in (0, 1, 2):
                X.test_cfg(0, 0, lv)
                t.append(f"{X.bench_n(*args, x, n > 1, 0, max(40, 2 * G)) * 1e3:5.1f}")
            r.append(f"M {M} " + "/".join(t))
        X.test_cfg(0, 0, 0)
        X.force(0)
        dkf_flags(X, False, False)
        print(f"sw {name:9s} {code} (rule / lv1 / lv2 µs): " + " · ".join(r) + f"  floor {fl * 1e3:5.1f}", flush=True)
        del L
        torch.cuda.empty_cache()
    return bad


WS_M = (1, 4, 5, 8, 9, 12, 16, 17, 20, 24, 28, 32, 33, 40, 48, 56, 64)


def ws_bits(X, force=32):
    """P1411 (force 32 / 33, dk on; force 0: the engine's flags, P1411 on) == the decode kernel (force 1, dk off) —
    every member, fp32 / bf16 / acc out; fitq_linear_n == the members' decode-kernel calls"""
    def on():
        if force == 0:
            dkf_flags(X, True, True)
            X.set_dws(True)
        else:
            X.set_dk(True)
        X.force(force)
    bad = []
    for name, code, K, Ns in CASES:
        cv, W, c, unit, wide = CODES[code]
        L = [rand_lin(code, K, N) for N in Ns]
        x = (torch.randn(64, K) * 2).bfloat16().cuda()
        for M in WS_M:
            y0 = [torch.randn(M, l[0].shape[1] * 16, device="cuda") for l in L]
            refs = []
            for l, z0 in zip(L, y0):
                args = (l[0], l[1], l[2], l[3], cv, unit, 128)
                for mode in (0, 1, 2):
                    dkf_flags(X, False, False)
                    X.force(1)
                    ref = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                    if mode == 1:
                        refs.append(ref)
                    on()
                    for ring in ((0, 2) if mode == 1 and force == 31 else (0,)):
                        X.test_ring(ring)
                        y = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                        X.test_ring(0)
                        if not torch.equal(y, ref):
                            bad.append(f"{name} {code} {K}→{l[0].shape[1] * 16} M {M} mode {mode} ring {ring} "
                                       f"max|Δ| {(y.float() - ref.float()).abs().max().item():.3g}")
            if len(L) > 1:
                on()
                ys = X.linear_n([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], cv, unit,
                                128, [x[:M]] * len(L), 0)
                if not ys:
                    bad.append(f"{name} M {M}: fitq_linear_n not taken")
                elif not all(torch.equal(y.cpu(), o) for y, o in zip(ys, refs)):
                    bad.append(f"{name} M {M}: fitq_linear_n ≠ the members' decode-kernel calls")
        X.force(0)
        dkf_flags(X, False, False)
        X.set_dws(False)
        print(f"bits ws{force} {name:9s} {code} {K}→{'/'.join(map(str, Ns))}: M 1 … 64 "
              f"{'= the decode kernel' if not any(b.startswith(name + ' ') for b in bad) else 'DIFFERS'}", flush=True)
        del L
    return bad


# P1420: Glimmer TP1's gate / up (the pack: fq4 36 layers, fq4p5 16) and a 32768-wide call (3 pieces at 48 SMs)
WIDE_CASES = [("ffn.gate1", "fq4", 6656, 19968), ("ffn.gate1", "fq4p5", 6656, 19968), ("wide32k", "fq5", 4096, 32768)]
WIDE_M = (1, 4, 8, 13, 16, 17, 24, 32, 40, 41, 48, 56, 64)


def glim_flags(X, on, dkw):
    """Glimmer's FitqModel (P1401 … P1409, P1411 — on) with P1420 (dkw); off: dk off (the decode kernel)"""
    dkf_flags(X, on, True)
    X.set_dws(on)
    X.set_dkw(on and dkw)


def wide_bits(X):
    """P1420 on (force 0; force 32 at ≤ 40 rows) == the decode kernel (force 1, dk off) — fp32 / bf16 / acc out"""
    bad = []
    for name, code, K, N in WIDE_CASES:
        cv, W, c, unit, wide = CODES[code]
        l = rand_lin(code, K, N)
        args = (l[0], l[1], l[2], l[3], cv, unit, 128)
        x = (torch.randn(64, K) * 2).bfloat16().cuda()
        for M in WIDE_M:
            z0 = torch.randn(M, N, device="cuda")
            for mode in (0, 1, 2):
                glim_flags(X, False, False)
                X.force(1)
                ref = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                glim_flags(X, True, True)
                for force in ((0, 32) if M <= 40 else (0,)):
                    X.force(force)
                    y = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                    if not torch.equal(y, ref):
                        bad.append(f"wide {name} {code} {K}→{N} M {M} mode {mode} force {force} "
                                   f"max|Δ| {(y.float() - ref.float()).abs().max().item():.3g}")
        X.force(0)
        glim_flags(X, False, False)
        print(f"bits wide {name:9s} {code} {K}→{N}: M {WIDE_M[0]} … {WIDE_M[-1]} "
              f"{'= the decode kernel' if not any(f' {name} {code} ' in b for b in bad) else 'DIFFERS'}", flush=True)
        del l
    return bad


def wide_time(X):
    """cold µs a call (G copies ≥ 1 GB cycled), Glimmer's flags, P1420 off / on, against the bytes floor (237 GB/s)"""
    for name, code, K, N in WIDE_CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = K * N * W * 4 / 256 + N * 4
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G)]
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], 1, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        X.force(0)
        r = []
        for M in (1, 8, 13, 16, 20, 24, 28, 32, 40, 48, 64):
            x = torch.randn(M, K, device="cuda").bfloat16()
            t = []
            for dkw in (False, True):
                glim_flags(X, True, dkw)
                t.append(X.bench_n(*args, x, False, 0, max(40, 2 * G)))
            r.append(f"M {M:2d} {t[0] * 1e3:6.1f} → {t[1] * 1e3:6.1f} ({t[0] / fl:.2f} → {t[1] / fl:.2f}×)")
        glim_flags(X, False, False)
        print(f"time wide {name:9s} {code} {K}→{N} (G {G}; µs P1420 off → on): " + " · ".join(r) +
              f"  floor {fl * 1e3:6.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()


# P1421: (name, code, K, N, members) — gate ‖ up pairs at TP2 / TP1 widths, down singles
WSEQ_CASES = [("gu2", "fq4", 6656, 9984, 2), ("gu2", "fq4p5", 6656, 9984, 2), ("gu1", "fq4", 6656, 19968, 2),
              ("gu1", "fq4p5", 6656, 19968, 2), ("down2", "fq4p5", 9984, 6656, 1), ("down1", "fq4p5", 19968, 6656, 1)]
WSEQ_M = (1, 5, 8, 16, 17, 24, 33, 40)


def wseq_flags(X, on, pb=0):
    glim_flags(X, on, True)
    X.set_wseq(on)
    X.test_wcs(pb)


def wseq_bits(X):
    """P1421 (pieces ≤ 96 / 48 / 32 blocks; force 34) == the members' decode-kernel calls — fp32 / bf16 out"""
    bad = []
    for name, code, K, N, n in WSEQ_CASES:
        cv, W, c, unit, wide = CODES[code]
        L = [rand_lin(code, K, N) for _ in range(n)]
        x = (torch.randn(64, K) * 2).bfloat16().cuda()
        for M in WSEQ_M:
            for f32 in (True, False):
                wseq_flags(X, False)
                X.force(1)
                refs = [X.linear(l[0], l[1], l[2], l[3], cv, unit, 128, x[:M], 0 if f32 else 1, None, 0, True, 0).cpu()
                        for l in L]
                for force, pb in ((0, 0), (0, 48), (0, 32), (34, 0)):
                    wseq_flags(X, True, pb)
                    X.force(force)
                    if n > 1:
                        ys = X.linear_n([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], cv,
                                        unit, 128, [x[:M]] * n, 0, f32, None)
                        if not ys:
                            bad.append(f"wseq {name} {code} M {M} f32 {f32} force {force} pb {pb}: not taken")
                            continue
                    else:
                        l = L[0]
                        ys = [X.linear(l[0], l[1], l[2], l[3], cv, unit, 128, x[:M], 0 if f32 else 1, None, 0, True, 0)]
                    if not all(torch.equal(y.cpu(), o) for y, o in zip(ys, refs)):
                        bad.append(f"wseq {name} {code} M {M} f32 {f32} force {force} pb {pb}: ≠ the decode kernel")
                    if n == 2 and f32 and force == 0:  # P1422: the SwiGLU in the up's epilogue == swiglu(g, u)
                        X.set_gluw(True)
                        r = X.glu_dec([l[0] for l in L], [l[1] for l in L], [l[2] for l in L],
                                      [l[3] for l in L], cv, unit, 128, x[:M])
                        X.set_gluw(False)
                        want = X.swiglu_ref(refs[0].cuda(), refs[1].cuda(), 0)[0].cpu()
                        if not r:
                            bad.append(f"wseq {name} {code} M {M} pb {pb}: glu_dec not taken")
                        elif not torch.equal(r[1].cpu(), refs[0]) or not torch.equal(r[0].cpu(), want):
                            bad.append(f"wseq {name} {code} M {M} pb {pb}: glu_dec ≠ swiglu(the decode kernel's g, u)")
        X.force(0)
        wseq_flags(X, False)
        print(f"bits wseq {name:6s} {code} {K}→{N}×{n}: M {WSEQ_M[0]} … {WSEQ_M[-1]} "
              f"{'= the decode kernel' if not any(f' {name} {code} ' in b for b in bad) else 'DIFFERS'}", flush=True)
        del L
    return bad


WT64_CASES = [("gate2", "fq4", 6656, (9984,), (49, 56, 57, 60, 61, 64)), ("gate2", "fq4p5", 6656, (9984,), (57, 60, 64)),
              ("down2", "fq4p5", 9984, (6656,), (49, 57, 60, 64)),
              ("qkvg2", "fq5p5", 6656, (2048, 128, 128, 2048), (32, 33, 36, 40))]


# G3: (name, code, K, N) at the c4 widths — TP1's wide gate / up (pieces), the gemm_wt calls of both worlds (VS from 6)
G3_CASES = [("gate1", "fq4", 6656, 19968), ("gate1", "fq4p5", 6656, 19968), ("gate2", "fq4", 6656, 9984),
            ("gate2", "fq4p5", 6656, 9984), ("down2", "fq4p5", 9984, 6656), ("down1", "fq4p5", 19968, 6656)]
G3_ARMS = (("now", 0, 0), ("wtp", 1, 0))  # (01-01: + VS from NJ 6 / 7 measured, no gain — removed)


def g3_flags(X, pieces, vs):
    wt64_flags(X, True)
    X.test_wt(pieces, vs)


def g3_bits(X):
    """every G3 arm (force 0, Glimmer's flags + P1425) == the decode kernel (force 1, dk off) at M 33 … 64, fp32 / bf16 /
    acc out; the arms' forms asked of each call (the engine's rule)"""
    bad = []
    for name, code, K, N in G3_CASES:
        cv, W, c, unit, wide = CODES[code]
        l = rand_lin(code, K, N)
        args = (l[0], l[1], l[2], l[3], cv, unit, 128)
        x = (torch.randn(64, K) * 2).bfloat16().cuda()
        for M in range(33, 65):
            z0 = torch.randn(M, N, device="cuda")
            for mode in (0, 1, 2):
                glim_flags(X, False, False)
                X.force(1)
                ref = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                for arm, pc, vs in G3_ARMS[1:]:
                    g3_flags(X, pc, vs)
                    X.force(0)
                    y = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                    if not torch.equal(y, ref):
                        bad.append(f"g3 {name} {code} M {M} mode {mode} {arm}")
        X.force(0), X.test_wt(0, 0)
        glim_flags(X, False, False)
        print(f"bits g3 {name:6s} {code} {K}→{N}: M 33 … 64, arms {'/'.join(a[0] for a in G3_ARMS[1:])} "
              f"{'= the decode kernel' if not any(f' {name} {code} ' in b for b in bad) else 'DIFFERS'}", flush=True)
        del l
    return bad


def g3_time(X):
    """cold µs a call (G copies ≥ 1 GB cycled), Glimmer's flags + P1425, each arm, against the bytes floor (237 GB/s)"""
    for name, code, K, N in G3_CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = K * N * W * 4 / 256 + N * 4
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G)]
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], 1, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        X.force(0)
        r = []
        for M in (33, 36, 40, 41, 44, 48, 52, 56, 57, 60, 64):
            x = torch.randn(M, K, device="cuda").bfloat16()
            t = []
            for arm, pc, vs in G3_ARMS:
                g3_flags(X, pc, vs)
                t.append(X.bench_n(*args, x, False, 0, max(40, 2 * G)))
            r.append(f"M {M:2d} " + " / ".join(f"{v * 1e3:.1f}" for v in t) + " (" +
                     " / ".join(f"{v / fl:.2f}" for v in t) + "×)")
        X.test_wt(0, 0)
        glim_flags(X, False, False)
        print(f"time g3 {name:6s} {code} {K}→{N} (G {G}; µs {' / '.join(a[0] for a in G3_ARMS)}): " + " · ".join(r) +
              f"  floor {fl * 1e3:6.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()


HD_CASES = [("head2", 6656, 101024), ("head1", 6656, 202048)]
HD_M = (1, 5, 8, 16, 17, 24, 33, 40)


def whd_flags(X, on):
    glim_flags(X, True, True)
    X.set_wseq(True)
    X.set_whd(on)


def whd_bits(X):
    bad = []
    cv, W, c, unit, wide = CODES["fq6"]
    for name, K, N in HD_CASES:
        l = rand_lin("fq6", K, N, 1)
        args = (l[0], l[1], l[2], l[3], cv, unit, 1)
        x = (torch.randn(40, K) * 2).bfloat16().cuda()
        for M in HD_M:
            glim_flags(X, False, False)
            X.force(1)
            ref = X.linear(*args, x[:M], 0, None, 0, True, 0).cpu()
            for force in (0, 34):
                whd_flags(X, True)
                X.force(force)
                if not torch.equal(X.linear(*args, x[:M], 0, None, 0, True, 0).cpu(), ref):
                    bad.append(f"whd {name} M {M} force {force}")
        X.force(0)
        whd_flags(X, False)
        print(f"bits whd {name} fq6 {K}→{N}: M {HD_M[0]} … {HD_M[-1]} "
              f"{'= the decode kernel' if not any(f' {name} ' in b for b in bad) else 'DIFFERS'}", flush=True)
        del l
        torch.cuda.empty_cache()
    return bad


def whd_time(X):
    cv, W, c, unit, wide = CODES["fq6"]
    for name, K, N in HD_CASES:
        gb = K * N * W * 4 / 256 + N * 4
        G = max(3, math.ceil(1.5e9 / gb))
        L = [rand_lin("fq6", K, N, 1) for _ in range(G)]
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], 1, cv, unit, 1)
        fl = gb / 237e9 * 1e3
        X.force(0)
        r = []
        for M in (1, 8, 16, 17, 24, 32, 40):
            x = torch.randn(M, K, device="cuda").bfloat16()
            t = []
            for on in (False, True):
                whd_flags(X, on)
                t.append(X.bench_n(*args, x, False, 0, max(12, 2 * G)))
            r.append(f"M {M:2d} {t[0] * 1e3:7.1f} → {t[1] * 1e3:7.1f} ({t[0] / fl:.2f} → {t[1] / fl:.2f}×)")
        whd_flags(X, False)
        print(f"time whd {name} fq6 {K}→{N} (G {G}; µs off → on): " + " · ".join(r) + f"  floor {fl * 1e3:7.1f} µs",
              flush=True)
        del L
        torch.cuda.empty_cache()


# item A (name, code, K, members' N, rot_out, Ms) — Glimmer TP2 rank shapes, Flash TP2 rank 0 (M5F_CASES) and both heads
FLAT_G_M = (1, 4, 8, 16, 24, 32, 40, 48, 56, 64)
FLAT_F_M = (1, 2, 4, 8, 16, 22, 32)
FLAT_CASES = ([("g." + n, c, K, Ns, 128, FLAT_G_M) for n, c, K, Ns in CASES] +
              [("g.gu", "fq4", 6656, (9984, 9984), 128, FLAT_G_M), ("g.head", "fq6", 6656, (101024,), 1, FLAT_G_M)] +
              [("f." + n, c, K, Ns, 128, FLAT_F_M) for n, c, K, Ns in M5F_CASES] +
              [("f.head", "fq6", 5632, (131072,), 1, FLAT_F_M)])


def flat_flags(X, arm):
    """'flash': Flash's FitqModel today (dk alone); 'glim': Glimmer's (P1401 … P1430)"""
    if arm == "flash":
        m5f_flags(X, True, False, False)
        X.set_dkw(False), X.set_wseq(False), X.set_gluw(False), X.set_wt64(False, False), X.set_whd(False)
        return
    glim_flags(X, True, True)
    X.set_wseq(True), X.set_gluw(True), X.set_wt64(True, True), X.set_whd(True)


def flat_bits(X):
    """the Glimmer set (force 0) == the decode kernel (force 1, dk off), bf16 out, every member"""
    bad = []
    for name, code, K, Ns, ro, ms in FLAT_CASES:
        cv, W, c, unit, wide = CODES[code]
        L = [rand_lin(code, K, N, ro) for N in Ns]
        x = (torch.randn(64, K) * 2).bfloat16().cuda()
        for M in ms:
            glim_flags(X, False, False)
            X.force(1)
            refs = [X.linear(l[0], l[1], l[2], l[3], cv, unit, ro, x[:M], 1, None, 0, True, 0).cpu() for l in L]
            flat_flags(X, "glim")
            X.force(0)
            if len(L) > 1:
                ys = X.linear_n([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], cv, unit,
                                ro, [x[:M]] * len(L), 0, False, None)
                if not ys:  # (not taken: each member alone)
                    ys = [X.linear(l[0], l[1], l[2], l[3], cv, unit, ro, x[:M], 1, None, 0, True, 0) for l in L]
            else:
                ys = [X.linear(L[0][0], L[0][1], L[0][2], L[0][3], cv, unit, ro, x[:M], 1, None, 0, True, 0)]
            if not all(torch.equal(y.cpu(), o) for y, o in zip(ys, refs)):
                bad.append(f"flat {name} {code} M {M}")
        X.force(0)
        flat_flags(X, "flash")
        glim_flags(X, False, False)
        print(f"bits flat {name:10s} {code} {K}→{'/'.join(map(str, Ns))}: M {ms[0]} … {ms[-1]} "
              f"{'= the decode kernel' if not any(f' {name} ' in b for b in bad) else 'DIFFERS'}", flush=True)
        del L
        torch.cuda.empty_cache()
    return bad


def flat_time(X):
    """cold µs a call (set) and ×floor (237 GB/s) by M: arms flash / glim (Flash shapes both, Glimmer's glim)"""
    for name, code, K, Ns, ro, ms in FLAT_CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(3, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N, ro) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, ro)
        fl = gb / 237e9 * 1e3
        arms = ("flash", "glim") if name.startswith("f.") else ("glim",)
        X.force(0)
        r = []
        for M in ms:
            x = torch.randn(M, K, device="cuda").bfloat16()
            t = []
            for arm in arms:
                flat_flags(X, arm)
                t.append(X.bench_n(*args, x, n > 1, 0, max(12, 2 * G)))
            r.append(f"M {M:2d} " + " / ".join(f"{v * 1e3:.1f}" for v in t) + " (" +
                     " / ".join(f"{v / fl:.2f}" for v in t) + "×)")
        flat_flags(X, "flash")
        glim_flags(X, False, False)
        print(f"time flat {name:10s} {code} {K}→{'/'.join(map(str, Ns))} (G {G}; µs {' / '.join(arms)}): " +
              " · ".join(r) + f"  floor {fl * 1e3:.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()


# P1440's shapes (Flash TP2 rank: the small split grids a8d takes) — name, code, K, N
A8D_CASES = [("gdp.wo", "fq5", 1280, 5632), ("moe.up", "fq5", 1536, 5632), ("moe.uph", "fq5", 1536, 2816),
             ("moe.down", "fq5", 5632, 1536), ("moe.dh", "fq5", 5632, 768), ("dsa.iq", "fq6", 5632, 1024),
             ("sh.w1", "fq5", 5632, 3584), ("sh.w2", "fq5", 3584, 5632)]
A8D_M = (1, 4, 8, 16, 28)


def a8d_bits(X):
    """gemm8d (force 40) at every piece size == the decode kernel's A8 (force 1) at M 1 … 64, bf16 out, xh and xr"""
    bad = []
    for name, code, K, N in A8D_CASES:
        cv, W, c, unit, wide = CODES[code]
        L = rand_lin(code, K, N)
        x = (torch.randn(64, K) * 2).bfloat16().cuda()
        for xr in (False, True):
            X.set_a8_xr(xr)
            X.set_model(True, True)
            for M in (1, 4, 7, 16, 28, 40, 64):
                X.force(1)
                ref = X.linear(L[0], L[1], L[2], L[3], cv, unit, 128, x[:M], 1, None, 0, True, 0).cpu()
                for ct, pfa, pre in ((8, 0, 0), (4, 0, 0), (2, 0, 0), (8, 16, 1), (4, 16, 1), (4, 0, 1), (8, 16, 0)):
                    X.test_a8d(ct), X.test_a8d_cfg(pfa, pre)
                    X.force(40)
                    y = X.linear(L[0], L[1], L[2], L[3], cv, unit, 128, x[:M], 1, None, 0, True, 0).cpu()
                    if not torch.equal(y, ref):
                        bad.append(f"a8d {name} xr {int(xr)} M {M} ct {ct} pfa {pfa} pre {pre}")
        X.test_a8d(0), X.test_a8d_cfg(-1, -1), X.force(0), X.set_model(True, False), X.set_a8_xr(False)
        print(f"bits a8d {name:8s} {code} {K}→{N}: M 1 … 64, ct 8 / 4 / 2, xh / xr "
              f"{'= the decode kernel A8' if not any(f' {name} ' in b for b in bad) else 'DIFFERS'}", flush=True)
        del L
        torch.cuda.empty_cache()
    return bad


def a8d_time(X):
    """cold µs a call by M: a16 (Flash's flags today: dk, dws, wseq, whd) · a8 (today's A8: quant_k + dec_k + fin_k) ·
    gemm8d at pieces of 8 / 4 / 2 column tiles and its rule — and ×floor (237 GB/s)"""
    for name, code, K, N in A8D_CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = K * N * W * 4 / 256 + N * 4
        warm = os.environ.get("A8D_WARM", "0") == "1"  # (one copy: the weights L2-resident, as after the engine's P350)
        G = 1 if warm else max(3, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G)]
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], 1, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        # (u1 measured a16 / a8 / d8 / d4 / d2 / rule: logs/unit-u1.log — the new arms only: rolling L2 prefetch 16
        # tiles (p), the operand pre-pass (q)); warm: a16 against the p / pq forms
        arms = ("a16", "d8p", "d4p", "d8pq", "d4pq") if warm else ("d8p", "d4p", "d8q", "d4q", "d8pq", "d4pq")
        r = []
        for M in A8D_M:
            x = torch.randn(M, K, device="cuda").bfloat16()
            t = []
            for arm in arms:
                m5f_flags(X, True, False, True)
                X.set_wseq(True), X.set_whd(True)
                X.set_model(True, arm != "a16")
                X.test_a8d(0 if arm == "a16" else int(arm[1]))
                X.test_a8d_cfg(16 if "p" in arm else 0, 1 if "q" in arm else 0)
                X.force(0 if arm == "a16" else 40)
                t.append(X.bench_n(*args, x, False, 0, 200 if warm else max(12, 2 * G)))
            r.append(f"M {M:2d} " + " / ".join(f"{v * 1e3:.1f}" for v in t) + " (" +
                     " / ".join(f"{v / fl:.2f}" for v in t) + "×)")
        X.test_a8d(0), X.test_a8d_cfg(-1, -1), X.force(0), X.set_model(True, False)
        print(f"time a8d{' warm' if warm else ''} {name:8s} {code} {K}→{N} (G {G}; µs {' / '.join(arms)}): " + " · ".join(r) +
              f"  floor {fl * 1e3:.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()
    # P1441: the shared expert's pair (sh.w1 5632 → 3584, relu2c, sh.w2 3584 → 5632) — three launches A16 (today) / three
    # A8 (a8d) / two (a8p)
    if os.environ.get("A8D_PAIR", "1") == "0":
        return
    cv, W, c, unit, wide = CODES["fq5"]
    gb = 2 * (5632 * 3584 * W * 4 / 256) + 3584 * 4 + 5632 * 4
    G = max(3, math.ceil(1.0e9 / gb))
    P1 = [rand_lin("fq5", 5632, 3584) for _ in range(G)]
    P2 = [rand_lin("fq5", 3584, 5632) for _ in range(G)]
    pa = ([l[0] for l in P1], [l[1] for l in P1], [l[2] for l in P1], [l[3] for l in P1],
          [l[0] for l in P2], [l[1] for l in P2], [l[2] for l in P2], [l[3] for l in P2], cv, unit)
    fl = gb / 237e9 * 1e3
    r = []
    for M in A8D_M:
        x = torch.randn(M, 5632, device="cuda").bfloat16()
        t = []
        for arm in ("a16", "a8d", "a8p"):
            m5f_flags(X, True, False, True)
            X.set_wseq(True), X.set_whd(True), X.set_model(True, False)
            X.set_a8d(arm != "a16"), X.set_a8p(arm == "a8p"), X.force(0)
            t.append(X.bench_a8pair(*pa, x, 16.0, arm == "a8p", max(12, 2 * G)))
        r.append(f"M {M:2d} " + " / ".join(f"{v * 1e3:.1f}" for v in t) + " (" + " / ".join(f"{v / fl:.2f}" for v in t) + "×)")
    X.set_a8d(False), X.set_a8p(False)
    print(f"time a8p sh.w1+relu2c+sh.w2 (G {G}; µs a16 / a8d / a8p): " + " · ".join(r) + f"  floor {fl * 1e3:.1f} µs",
          flush=True)


def wt64_flags(X, on):
    glim_flags(X, True, True)
    X.set_wseq(True)
    X.set_gluw(True)
    X.set_wt64(on, on)


def wt64_bits(X):
    """P1425 / P1426 on (force 0; force 33 for the singles) == the decode kernel (force 1, dk off)"""
    bad = []
    for name, code, K, Ns, ms in WT64_CASES:
        cv, W, c, unit, wide = CODES[code]
        L = [rand_lin(code, K, N) for N in Ns]
        x = (torch.randn(64, K) * 2).bfloat16().cuda()
        for M in ms:
            refs = []
            for l in L:
                args = (l[0], l[1], l[2], l[3], cv, unit, 128)
                z0 = torch.randn(M, l[0].shape[1] * 16, device="cuda")
                for mode in (0, 1, 2):
                    glim_flags(X, False, False)
                    X.force(1)
                    ref = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                    if mode == 1:
                        refs.append(ref)
                    if len(L) > 1:
                        continue
                    for force in (0, 33):
                        wt64_flags(X, True)
                        X.force(force)
                        y = X.linear(*args, x[:M], mode, z0 if mode == 2 else None, 0, True, 0).cpu()
                        if not torch.equal(y, ref):
                            bad.append(f"wt64 {name} {code} M {M} mode {mode} force {force}")
            if len(L) > 1:
                wt64_flags(X, True)
                X.force(0)
                ys = X.linear_n([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], cv, unit,
                                128, [x[:M]] * len(L), 0, False, None)
                if not ys or not all(torch.equal(y.cpu(), o) for y, o in zip(ys, refs)):
                    bad.append(f"wt64 {name} {code} M {M}: fitq_linear_n " + ("not taken" if not ys else "≠"))
        X.force(0)
        glim_flags(X, False, False)
        print(f"bits wt64 {name:6s} {code} {K}→{'/'.join(map(str, Ns))}: M {ms[0]} … {ms[-1]} "
              f"{'= the decode kernel' if not any(f' {name} {code} ' in b for b in bad) else 'DIFFERS'}", flush=True)
        del L
    return bad


def wt64_time(X):
    """cold µs a call (set), Glimmer's flags + P1420 … P1422: P1425 / P1426 off / on"""
    for name, code, K, Ns, ms in WT64_CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        X.force(0)
        r = []
        for M in ((32, 33, 36, 40) if n > 1 else (49, 56, 57, 60, 64)):
            x = torch.randn(M, K, device="cuda").bfloat16()
            t = []
            for on in (False, True):
                wt64_flags(X, on)
                t.append(X.bench_n(*args, x, n > 1, 0, max(40, 2 * G)))
            r.append(f"M {M:2d} {t[0] * 1e3:6.1f} → {t[1] * 1e3:6.1f} ({t[0] / fl:.2f} → {t[1] / fl:.2f}×)")
        glim_flags(X, False, False)
        print(f"time wt64 {name:6s} {code} {K}→{'/'.join(map(str, Ns))} (G {G}; µs off → on): " + " · ".join(r) +
              f"  floor {fl * 1e3:6.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()


def wseq_time(X):
    """cold µs a call set (G copies ≥ 1 GB cycled), Glimmer's flags + P1420: today's calls (P1421 off: a pair as two
    fitq_linear calls) against P1421 at pieces of ≤ 96 / 48 / 32 blocks"""
    for name, code, K, N, n in WSEQ_CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = n * (K * N * W * 4 / 256 + N * 4)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G * n)]
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        X.force(0)
        r = []
        for M in (1, 8, 16, 24, 32, 40):
            x = torch.randn(M, K, device="cuda").bfloat16()
            t = []
            for on, pb in ((False, 0), (True, 0), (True, 48), (True, 32)):
                wseq_flags(X, on, pb)
                t.append(X.bench_n(*args, x, on and n > 1, 0, max(40, 2 * G)))
            if n == 2:  # (today's SwiGLU launch on the pair's fp32 halves, alone: what P1422 takes away)
                gg = torch.randn(M, N, device="cuda")
                t.append(X.swiglu_ref(gg, gg, 200)[1].item())
            r.append(f"M {M:2d} " + " / ".join(f"{v * 1e3:6.1f}" for v in t) + f" ({t[0] / fl:.2f} → "
                     f"{min(t[1:4]) / fl:.2f}×)")
        wseq_flags(X, False)
        print(f"time wseq {name:6s} {code} {K}→{N}×{n} (G {G}; µs today / P1421 pb 96 / 48 / 32[ / swiglu]): " + " · ".join(r) +
              f"  floor {fl * 1e3:6.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()


def ws_time(X, force=32, seq=True):
    """P1411's cold µs a call (force 31) at M 1 … 64 against the bytes floor (237 GB/s); knockouts at M 8 / 32 (no MMA,
    the stream alone); the call's bytes as plain sequential streams (probe_seq). The rule's µs without P1411:
    2026-12-28-mg15-fitq-c4 node/logs/u7.log (cs) / u9.log"""
    for name, code, K, Ns in CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        X.set_dk(True)
        X.force(force)
        r = []
        for M in (1, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64):
            x = torch.randn(M, K, device="cuda").bfloat16()
            v = X.bench_n(*args, x, n > 1, 0, max(40, 2 * G))
            r.append(f"M {M:2d} {v * 1e3:6.1f} ({v / fl:.2f}×)")
        ko = []
        for M in (8, 32):
            x = torch.randn(M, K, device="cuda").bfloat16()
            for k in (1, 2):
                X.test_ws(k, 0)
                ko.append(f"M {M} ko{k} {X.bench_n(*args, x, n > 1, 0, max(40, 2 * G)) * 1e3:6.1f}")
            X.test_ws(0, 0)
        sq = X.probe_seq([l[0] for l in L], max(40, 2 * G)) * n if seq else 0.0
        X.force(0)
        dkf_flags(X, False, False)
        print(f"time ws{force} {name:9s} {code} {K}→{'/'.join(map(str, Ns))} (G {G}): " + " · ".join(r) +
              f"  floor {fl * 1e3:6.1f} µs", flush=True)
        print(f"  ko ws{force} {name:9s} {code}: " + " · ".join(ko) +
              (f" · seq-stream {sq * 1e3:6.1f} µs ({sq / fl:.2f}×)" if seq else ""), flush=True)
        del L
        torch.cuda.empty_cache()


def wcko_time(X):
    """P1411 gemm_wc (force 32): the stream alone at M 8 / 32 (knockout 5: no consumers, no A copies; 2: the consumers
    only wait and leave) on the FFN shapes, then the kernel's cold µs at M 1 … 56 on every case. Its earlier forms:
    2026-12-28-mg15-fitq-ws u1 (split CTAs), u3 / u5 / u6 (13-tile runs, a cross-CTA finish)"""
    for name, code, K, Ns in CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        it = max(40, 2 * G)
        X.set_dk(True)
        X.force(32)
        ko = []
        if name.startswith("ffn."):
            for M in (8, 32):
                x = torch.randn(M, K, device="cuda").bfloat16()
                for k in (5, 2):
                    X.test_ws(k, 0)
                    ko.append(f"M {M} ko{k} {X.bench_n(*args, x, n > 1, 0, it) * 1e3:6.1f}")
            X.test_ws(0, 0)
        r = []
        for M in (1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40):
            x = torch.randn(M, K, device="cuda").bfloat16()
            v = X.bench_n(*args, x, n > 1, 0, it)
            r.append(f"M {M:2d} {v * 1e3:6.1f} ({v / fl:.2f}×)")
        X.force(0)
        X.set_dk(False)
        if ko:
            print(f"  ko wc {name:9s} {code}: " + " · ".join(ko) + " µs", flush=True)
        print(f"time wc {name:9s} {code} {K}→{'/'.join(map(str, Ns))} (G {G}): " + " · ".join(r) +
              f"  floor {fl * 1e3:6.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()


def pat_time(X):
    """cold µs of a linear's bytes read in pieces of its k rows (probe_pat: piece bytes pb × k rows a CTA kpc; ldg 8
    warps of 16-byte loads, tma one thread's bulk copies into a ring) against the floor; gemm_wc's stream alone (force
    32, knockout 2) at M 8 with the L2 prefetch pfa k rows past its ring. The bytes as sequential runs (probe_seq):
    2026-12-28-mg15-fitq-ws u1 (gate fq4p5 159.0, down 163.7 µs)"""
    for name, code, K, Ns in CASES:
        if name not in ("ffn.gate", "ffn.down") or code != "fq4p5":
            continue
        cv, W, c, unit, wide = CODES[code]
        N = Ns[0]
        gb = K * N * W * 4 / 256 + N * 4
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G)]
        fl = gb / 237e9 * 1e3
        KT, kb = K // 16, (N // 16) * W * 4
        it = max(40, 2 * G)
        r = []
        for tma, cfgs in ((0, ((1152, 64), (1152, KT), (2304, 64), (2304, KT), (4608, 64), (4608, KT), (9216, 64),
                                (9216, 16), (kb, 8), (kb, 2))),
                          (1, ((1152, 64), (1152, KT), (2304, 64), (2304, KT), (4608, 64), (4608, KT), (9216, 64),
                               (9216, 16)))):
            for pb, kpc in cfgs:
                v = X.probe_pat([l[0] for l in L], pb, kpc, tma, it)
                r.append(f"{'tma' if tma else 'ldg'} {pb if pb != kb else 'row'}/{kpc if kpc != KT else 'K'} "
                         f"{v * 1e3:6.1f} ({v / fl:.2f}×)")
        print(f"pat {name:9s} {code} {K}→{N} (G {G}, k row {kb} B): " + " · ".join(r) + f"  floor {fl * 1e3:6.1f} µs",
              flush=True)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], 1, cv, unit, 128)
        X.set_dk(True)
        X.force(32)
        x = torch.randn(8, K, device="cuda").bfloat16()
        q = []
        for pfa in (0, 16, 48):
            X.test_ws(2, pfa)
            q.append(f"pfa {pfa} {X.bench_n(*args, x, False, 0, it) * 1e3:6.1f}")
        X.test_ws(0, 0)
        X.force(0)
        X.set_dk(False)
        print(f"  wc ko2 {name:9s} {code} M 8: " + " · ".join(q) + " µs", flush=True)
        del L
        torch.cuda.empty_cache()


def dkf_cfg(X):
    """P1406's rule against its forced configs and P1408 (force 25) — all the same bits (dkf_bits / ring) — cold"""
    for name, code, K, Ns in CASES:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        dkf_flags(X, True, False)
        X.set_dcs(False)
        for M in (8, 24, 32, 40, 48, 64, 96, 128):
            x = torch.randn(M, K, device="cuda").bfloat16()
            mt = (M + 15) // 16
            var = [("rule", 17, 0, 0)]
            if mt == 1:
                var += [("mb2", 17, 0, 2), ("mb3", 17, 0, 3)]
            if mt > 2:
                var += [("mtb2", 17, 2, 0)]
            var += [("cs", 25, 0, 0)]
            r = []
            for nm, force, mtb, mb in var:
                X.force(force)
                X.test_cfg(mtb, mb, 0)
                r.append(f"{nm} {X.bench_n(*args, x, n > 1, 0, max(40, 2 * G)) * 1e3:5.1f}")
            X.test_cfg(0, 0, 0)
            X.force(0)
            print(f"nfcfg {name:9s} {code} M {M:3d}: " + " · ".join(r) + f" µs  floor {fl * 1e3:5.1f}", flush=True)
        dkf_flags(X, False, False)
        del L
        torch.cuda.empty_cache()


def bench_cfg(X, names):
    """dk's forms (fused force 15 / three-kernel force 6) × the stream's depth (PF tiles a warp ahead, L2 prefetch k rows
    ahead) — every one the same bits (test_fitqd.py dk) — against the rule (force 0), weights cold"""
    want = names.split(",")
    for name, code, K, Ns in CASES:
        if name not in want:
            continue
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(8, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        X.set_dk(True)
        for M in (1, 4, 9, 16, 24, 32):
            x = torch.randn(M, K, device="cuda").bfloat16()
            r = []
            var = [("rule", 0, 0, -1)]
            if M <= 16:
                var += [(f"fk pf{pf} pfa{pfa}", 15, pf, pfa) for pf in (8, 16) for pfa in (16, 32)]
            var += [(f"3k pf{pf} pfa{pfa}", 6, pf, pfa) for pf in ((8, 16) if M <= 16 else (8,)) for pfa in (16, 32)]
            for nm, force, pf, pfa in var:
                X.force(force)
                X.test_dk(pf, pfa)
                r.append(f"{nm} {X.bench_n(*args, x, n > 1, 0, max(40, 2 * G)) * 1e3:5.1f}")
            X.force(0)
            X.test_dk(0, -1)
            print(f"cfg {name:9s} {code} {K}→{'/'.join(map(str, Ns))} M {M:2d}: " + " · ".join(r) +
                  f" µs  floor {fl * 1e3:5.1f}", flush=True)
        X.set_dk(False)
        del L
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
