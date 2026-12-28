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
