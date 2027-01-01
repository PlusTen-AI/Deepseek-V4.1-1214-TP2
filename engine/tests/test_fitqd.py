#!/usr/bin/env python3
"""test_fitqd.py — the FITQ 2.0 dense library (kernels/fitq, fitq_dense.h) on one GPU, synthetic linears (random words
are valid tiles; random s_row, signs; the pack's units), against an independent decoder (fitq2.py decode_q):
  q − c     fitq_reconstruct == decode_q − c (bit), every code
  A16       the decode kernel (M 1 / 4 / 16 / 40, with and without a workspace) and the GEMM (forced at those M, and at
            M 200): every row bit-equal across kernels, M and workspace; bf16 / acc / ldy forms = the fp32 result's;
            vs an fp64 reference of the dequantized matrix on the kernels' xh: max |Δ| / max |ref| (reported)
  A8        quant8 (a, s, S) == a numpy reference (FORMAT.md §4) on the fp32 x_rot, made here in rot128's order
            (fp16 of it == the kernels' xh, bit) under FitqModel::a8_xr, and on xh itself without it (the default); y == a numpy emulation of the A8 contract (fitq_dense.h; exact int
            sums, fp32 fma chains with one rounding) — decode and GEMM kernels (bit)
  dk        FitqModel::dk's kernels (P1401: rot_n → gemm_n → fin_n; forced, both GEMM configs, no L2 prefetch, every
            output mode) at M 1 / 4 / 16 == the decode kernel's rows (bit); fitq_linear_n's members == their own calls
  --time    ms a call (cudaEvent loop) of the decode (M 4, 16) and prefill (M 4096) kernels at Flash's shapes, A16 and
            A8, against the floors (decode: bytes / 237 GB/s; prefill: FLOPs / 103 TFLOPS f16, 206 int8)
  --dk-time the decode kernel vs dk's at Flash's TP2 trunk shapes (rank slices; the GDP input and DSA q | k | v as their
            groups: separate calls vs one fitq_linear_n), M 1 / 4 / 16, weights cold (copies cycled past L2)
  --glim    P1410 (FitqModel::pf8n) at Muse Glimmer's TP2 A8 prompt member sets, M 2048 / 4096 / 8192: y off == on
            (bits) and ms a call off / on vs the int8 floor (only this section)
  --glu     P1412 (fitq_glu_n) at Muse Glimmer's TP2 gate ‖ up: the fused SwiGLU == the glue's SwiGLU of the fp32
            halves (bits), ms fused vs fp32 pair + SwiGLU; the decode cache's cost at M 2048 (only this section)
  --m5f-pf  P1410 (FitqModel::pf8n) at Mistral 5 Flash's TP2 A8 prompt calls (a8_xr off, Flash's form; the GDP input and
            DSA q ‖ k ‖ v groups as one fitq_linear_n each, the single linears the cache takes), M 2048 / 8192: y off ==
            on (bits) and ms a call off / on (cache warm) vs the int8 floor (only this section)
  --relu2c  P1413 (fitq_linear_relu2c) at Mistral 5 Flash's TP2 shared / dense w1: the fused clamped ReLU² == Flash's
            glue relu2c pass (copied) over the bf16 call's output (bits), ms fused vs GEMM + pass (only this section)
  --codes   only these codes' linears (comma list; the fq5 fitq_linear_n plumbing skipped unless fq5 is named)
  --time-codes  with --time: ms at Muse Glimmer's TP2 gate / up shape (6656 → 9984) for these codes instead of Flash's
            shapes (any --codes)
  q of a code fitq2.py lacks (fq2p5, fq3, fq4, fq4p5, fq5p5): tests/fitq_cpu.cpp (fitq_codec.h on the host compiler;
  matched to FITQ v2.0.2's reader on the Mac: test_fitq_cpu.py --fitq)
  node, dev container:  python3 engine/tests/test_fitqd.py --fitq2 <dir with fitq2.py> [--codes …] [--time]"""
import argparse
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

CODES = {"fq3p5": (0x87, 28, 21.0, 0.14546477794647217, False), "fq5": (0x8A, 40, 114.5, 0.033017490059137344, True),
         "fq6": (0x8C, 48, 120.0, 0.0354977548122406, True),
         # FORMAT.md v2.0's default units (the kernels take the record's)
         "fq2p5": (0x85, 20, 22.5, 0.13025465607643127, False), "fq3": (0x86, 24, 19.0, 0.14904826879501343, False),
         "fq4": (0x88, 32, 28.5, 0.12019883841276169, False), "fq4p5": (0x89, 36, 28.5, 0.12347698956727982, False),
         "fq5p5": (0x8B, 44, 97.5, 0.03854004666209221, True)}
_CPU = []  # the host decode harness (tests/fitq_cpu.cpp), built at the first code fitq2.py lacks


def decode_kn(F2, st, code):
    """q [K, N] int64 (row k, column n) of streams st [K/16, N/16, W] (CPU int32): fitq2.py's decode_q, or for a code it
    lacks the host build of fitq_codec.h (test_fitq_cpu.py)"""
    KT, NT, W = st.shape
    if code in F2.CODES:
        q = F2.decode_q(st.to(torch.int64).reshape(-1, W) & 0xFFFFFFFF, code)                  # [tiles, 256]
        return q.reshape(KT, NT, 16, 16).permute(0, 3, 1, 2).reshape(16 * KT, 16 * NT).numpy().astype(np.int64)
    import test_fitq_cpu as FC
    if not _CPU:
        _CPU.append(FC.build())
    return FC.codec_q(_CPU[0], code, st.numpy().view(np.uint32))
KHAD = np.float32(0.088388347648)


def fma32(a, b, c):
    """fl32(a·b + c), one rounding (a, b, c float32 arrays): a·b exact in float64, the sum's error by TwoSum; the float64
    sum rounds to float32 as the exact value unless it sits exactly on a float32 midpoint with a nonzero error"""
    a, b, c = np.broadcast_arrays(*(np.asarray(v, np.float32) for v in (a, b, c)))
    p = a.astype(np.float64) * b.astype(np.float64)
    c64 = c.astype(np.float64)
    s = p + c64
    bb = s - p
    e = (p - (s - bb)) + (c64 - bb)
    r = s.astype(np.float32)
    nb = np.nextafter(r, np.where(s > r.astype(np.float64), np.float32(np.inf), np.float32(-np.inf)))
    mid = (r.astype(np.float64) != s) & ((r.astype(np.float64) + nb.astype(np.float64)) * 0.5 == s) & (e != 0)
    if mid.any():
        s = s.copy()
        s[mid] = np.nextafter(s[mid], np.where(e[mid] > 0, np.inf, -np.inf))
    return s.astype(np.float32)


def fwht_f32(z):
    """H128 along the last axis, float32 per op, butterflies stride 1, 2, … 64 (lo + hi | lo − hi)"""
    m, n = z.shape
    y = z.reshape(m, n // 128, 128).astype(np.float32).copy()
    h = 1
    while h < 128:
        y = y.reshape(m, n // 128, 128 // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :].copy(), y[:, :, :, 1, :].copy()
        y[:, :, :, 0, :], y[:, :, :, 1, :] = (a + c).astype(np.float32), (a - c).astype(np.float32)
        h *= 2
    return y.reshape(m, n)


class Lin:
    def __init__(self, F2, code, K, N, rot_out, gen):
        self.code, self.K, self.N, self.rot_out = code, K, N, rot_out
        self.cv, W, self.c, self.unit, self.wide = CODES[code]
        self.st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, generator=gen).cuda()
        self.sr = (torch.rand(N, generator=gen) * 0.02 + 0.005).float().cuda()
        self.si = (torch.randint(0, 2, (K,), generator=gen) * 2 - 1).half().cuda()
        self.so = (torch.randint(0, 2, (N,), generator=gen) * 2 - 1).half().cuda() if rot_out > 1 else \
            torch.empty(0, dtype=torch.half, device="cuda")
        self.q = decode_kn(F2, self.st.cpu(), code)                                            # [k, n] (tile row = n)

    def args(self):
        return (self.st, self.sr, self.si, self.so, self.cv, self.unit, self.rot_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq2", required=True)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--dk-time", action="store_true")
    ap.add_argument("--dk-only", action="store_true", help="the dk checks and --dk-time only (skip the A8 / GEMM checks)")
    ap.add_argument("--dk-copies", type=int, default=0, help="--dk-time: this many copies of each case's matrices "
                    "(default: ≥ 96 MB) — the engine's spread of weights over many allocations (40 layers)")
    ap.add_argument("--pf-time", action="store_true", help="prompt-chunk ms only (A8 GEMM at Flash's shapes, the GDP "
                    "input's four as one call vs four)")
    ap.add_argument("--codes", default="", help="only these codes (comma list)")
    ap.add_argument("--m5f-pf", action="store_true", help="P1410 at Mistral 5 Flash's shapes only (bits off == on, ms)")
    ap.add_argument("--m5f-q256", action="store_true", help="P1444 (one chain, 256 × 128 tiles) at Mistral 5 Flash's "
                    "prompt shapes only (bits gemm8q_k == gemm8r_k, small-M rows, ms)")
    ap.add_argument("--m5f-pfc", action="store_true", help="P1442 / P1427 / P1443 at Mistral 5 Flash's prompt shapes "
                    "only (bits vs the first arm, ms; quant_k alone)")
    ap.add_argument("--glim", action="store_true", help="P1410 at Muse Glimmer's shapes only (bits off == on, ms)")
    ap.add_argument("--time-codes", default="", help="--time at Glimmer's 6656 → 9984 for these codes (comma list)")
    ap.add_argument("--glu", action="store_true", help="P1412 at Muse Glimmer's gate ‖ up only (bits, ms) + the decode "
                    "cache's cost")
    ap.add_argument("--relu2c", action="store_true", help="P1413 at Mistral 5 Flash's shared / dense w1 only (bits, ms)")
    ap.add_argument("--a8d", action="store_true", help="P1440 gemm8d only: == the A8 contract (host int8 GEMM, exact) "
                    "at M 1 … 64, every piece size, xr / xh, fp32 / bf16 / acc out, and the a8d rule (decode kind)")
    ap.add_argument("--r8", default="", help="gemm8r_k's forms at Muse Glimmer's A8 prompt sets (only this section): "
                    "'diag' — run 1's knockouts and phase cycles; 'all' — the forms V 0 … 3 (bits vs V 0, ms)")
    a = ap.parse_args()
    sys.path.insert(0, a.fitq2)
    import fitq2 as F2
    X = ext.load("fitqd", ["tests/bind/fitqd_k.cu"])
    X.init()
    X.set_a8_xr(True)  # (the A8 form of the sections below: FORMAT.md §4's x_rot, as Muse Glimmer sets it)
    X.dcache(160 << 20)  # the A8 prompt decode cache (force 11 below: through it at any M; the GEMM ≥ 1024 rows)
    gen = torch.Generator().manual_seed(7)
    bad = []
    if a.glu:
        glu_test(X, bad)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    if a.relu2c:
        relu2c_test(X, bad)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    if a.a8d:
        a8d_test(X, F2, gen, bad)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    if a.m5f_q256:
        X.test_r8(3, 0)  # (P1427's V 3: Flash's form)
        m5f_q256(X, bad)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    if a.m5f_pfc:
        m5f_pfc(X, bad)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    if a.m5f_pf:
        m5f_pf(X, bad)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    if a.glim:
        glim(X, bad)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    if a.r8:
        r8_test(X, bad, a.r8)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    shapes = [("fq3p5", 1536, 256, 128), ("fq3p5", 3072, 128, 128), ("fq5", 5632, 384, 128), ("fq6", 5632, 128, 128),
              ("fq6", 5632, 256, 1), ("fq5", 1280, 256, 128), ("fq5", 3584, 128, 128),
              # the codes of Muse Glimmer's FITQ pack (TP2 rank shapes: hidden 6656, FFN 9984 a rank; K1024 splits with a
              # short last one at 6656), the head form once
              ("fq2p5", 1536, 256, 1), ("fq3", 2048, 256, 128), ("fq4", 6656, 256, 128), ("fq4p5", 6656, 128, 128),
              ("fq5p5", 9984, 128, 128), ("fq5p5", 2048, 384, 128),
              # in past 16384 (the former cap; Muse Glimmer TP1's down_proj 19968: 20 K1024 splits, the last short)
              ("fq4", 19968, 256, 128),
              # heads (rot_out 1) whose out is a multiple of 16, not of 128 (a short last column block: 1 / 4 of 8 tiles;
              # Muse Glimmer's vocabulary 202048 unpadded)
              ("fq6", 1536, 400, 1), ("fq5p5", 3072, 448, 1)]
    codes = [c for c in a.codes.split(",") if c]
    tcodes = [c for c in a.time_codes.split(",") if c]
    for c in codes + tcodes:
        if c not in CODES:
            ap.error(f"--codes {c}: one of {', '.join(CODES)}")
    if codes:
        shapes = [sh for sh in shapes if sh[0] in codes]
    Ms = [1, 4, 16, 40]
    for code, K, N, ro in shapes:
        L = Lin(F2, code, K, N, ro, gen)
        # the decode cache keys a linear by its streams' address: a freed case's address can come back for this one
        # (merged tree 12-24: fq6 5632→128 / fq5 1280→256 read the earlier case's fragments under force 11) — drop it
        X.dcache_clear()
        tag = f"{code} {K}→{N} rot {ro}"
        qc = X.reconstruct(*L.args()).float().cpu().numpy()
        if not np.array_equal(qc, (L.q - L.c).astype(np.float32)):
            bad.append(f"{tag}: q − c differs at {int((qc != L.q - L.c).sum())}")
        x = (torch.randn(200, K, generator=gen) * 2).bfloat16().cuda()
        xh = X.rotate(*L.args(), x).float().cpu().numpy().astype(np.float64)
        f = (L.sr.cpu().numpy() * np.float32(L.unit)).astype(np.float32)
        so = L.so.float().cpu().numpy() if ro > 1 else None
        # ---- A16
        X.set_model(True, False)
        ref = (xh @ (L.q - L.c).astype(np.float64)) * f.astype(np.float64)
        if ro > 1:
            ref = (ref.reshape(200, N // 128, 128) @ (np.array(
                [[(-1) ** bin(i & j).count("1") for j in range(128)] for i in range(128)], np.float64) / math.sqrt(128))
                   ).reshape(200, N) * so
        X.force(2)
        base = X.linear(*L.args(), x, 0, None, 1, True, 0).cpu()
        X.force(0)
        err = float((base.double().numpy() - ref).__abs__().max() / np.abs(ref).max())
        diff = []
        for M in Ms:
            for force, ws, kind in ((0, True, 0), (1, False, 0), (2, True, 1)):
                X.force(force)
                y = X.linear(*L.args(), x[:M], 0, None, kind, ws, 0).cpu()
                if not torch.equal(y, base[:M]):
                    diff.append(f"M {M} kernel {force} ws {ws}")
        # dk (P1401): forced, the rule's config / PF 16 / PF 8 without L2 prefetch, and the switch on (force 0)
        ddiff = []
        for M in (1, 4, 16, 20, 32):
            for pf, pfa, force, dk in ((0, -1, 6, False), (16, 4, 6, False), (8, 0, 6, False), (0, -1, 15, False),
                                       (16, 4, 15, False), (8, 0, 15, False), (8, 8, 15, False), (0, -1, 16, False),
                                       (0, -1, 0, True)):
                X.test_dk(pf, pfa)
                X.set_dk(dk)
                X.force(force)
                for kind in (0, 1):
                    y = X.linear(*L.args(), x[:M], 0, None, kind, True, 0).cpu()
                    if not torch.equal(y, base[:M]):
                        ddiff.append(f"M {M} pf {pf} pfa {pfa} force {force} kind {kind}")
        X.test_dk(0, -1)
        X.set_dk(False)
        X.force(6)
        if not torch.equal(X.linear(*L.args(), x[:16], 1, None, 0, True, 0).cpu(), base[:16].bfloat16()):
            ddiff.append("bf16 out")
        y0d = torch.randn(16, N, generator=gen).cuda()
        if not torch.equal(X.linear(*L.args(), x[:16], 2, y0d, 0, True, 0).cpu(), y0d.cpu() + base[:16]):
            ddiff.append("acc out")
        if not torch.equal(X.linear(*L.args(), x[:16], 0, None, 0, True, 2 * N).cpu()[:, :N], base[:16]):
            ddiff.append("ldy")
        xf = x[:16].float().contiguous()
        X.force(1)
        yf = X.linear(*L.args(), xf, 0, None, 0, True, 0).cpu()
        X.force(6)
        if not torch.equal(X.linear(*L.args(), xf, 0, None, 0, True, 0).cpu(), yf):
            ddiff.append("fp32 x")
        y0d = torch.randn(32, N, generator=gen).cuda()
        xf = x[:32].float().contiguous()
        X.force(1)
        yf = X.linear(*L.args(), xf, 0, None, 0, True, 0).cpu()
        for M, force in ((1, 15), (4, 15), (16, 15), (20, 6), (32, 6)):
            X.force(force)
            if not torch.equal(X.linear(*L.args(), x[:M], 1, None, 0, True, 0).cpu(), base[:M].bfloat16()):
                ddiff.append(f"force {force} bf16 out M {M}")
            if not torch.equal(X.linear(*L.args(), x[:M], 2, y0d[:M], 0, True, 0).cpu(), y0d[:M].cpu() + base[:M]):
                ddiff.append(f"force {force} acc out M {M}")
            if not torch.equal(X.linear(*L.args(), x[:M], 0, None, 0, True, 2 * N).cpu()[:, :N], base[:M]):
                ddiff.append(f"force {force} ldy M {M}")
            if not torch.equal(X.linear(*L.args(), xf[:M], 0, None, 0, True, 0).cpu(), yf[:M]):
                ddiff.append(f"force {force} fp32 x M {M}")
        X.force(0)
        if ddiff:
            bad.append(f"{tag} dk: {', '.join(ddiff)}")
        print(f"{tag:26s} dk rows {'= the decode kernel (M 1 / 4 / 16 / 20 / 32, configs, modes)' if not ddiff else 'DIFFER'}")
        if a.dk_only:
            continue
        y16 = X.linear(*L.args(), x[:16], 1, None, 0, True, 0).cpu()
        if not torch.equal(y16, base[:16].bfloat16()):
            diff.append("bf16 out")
        y0 = torch.randn(16, N, generator=gen).cuda()
        ya = X.linear(*L.args(), x[:16], 2, y0, 0, True, 0).cpu()
        if not torch.equal(ya, (y0.cpu() + base[:16])):
            diff.append("acc out")
        yl = X.linear(*L.args(), x[:16], 0, None, 0, True, 2 * N).cpu()
        if not torch.equal(yl[:, :N], base[:16]):
            diff.append("ldy")
        if diff:
            bad.append(f"{tag} A16: {', '.join(diff)}")
        print(f"{tag:26s} q−c {'=' if np.array_equal(qc, (L.q - L.c).astype(np.float32)) else '≠'}  A16 rows "
              f"{'= across kernels / M / ws / modes' if not diff else 'DIFFER'}  max|Δ|/max|ref| {err:.2e}")
        # ---- A8  — FitqModel::a8_xr on (FORMAT.md §4's fp32 x_rot) and off (xh, the default)
        for xform in ("xr", "xh"):
            X.set_model(True, True)
            X.set_a8_xr(xform == "xr")
            a8, s8, S8 = (t.cpu().numpy() for t in X.quant8(*L.args(), x))
            # the fp32 x_rot (rot128f): x · σ_in, fwht128's butterflies, · kHad — each fp32-rounded; fp16 of it = xh
            xr = (fwht_f32((x.float().cpu().numpy() * L.si.float().cpu().numpy()[None, :]).astype(np.float32)) *
                  KHAD).astype(np.float32)
            if not np.array_equal(xr.astype(np.float16).astype(np.float64), xh):
                bad.append(f"{tag}: host x_rot's fp16 ≠ the kernels' xh at {int((xr.astype(np.float16) != xh).sum())}")
            xa = xr if xform == "xr" else xr.astype(np.float16).astype(np.float32)  # (xh: the default form)
            xb = xa.reshape(200, K // 128, 128)
            amax = np.maximum(np.abs(xb).max(-1), np.float32(1e-8)).astype(np.float32)
            inv = (np.float32(127.0) / amax).astype(np.float32)
            ar = np.rint((xb * inv[..., None]).astype(np.float32)).astype(np.int64)
            sr_ = (amax / np.float32(127.0)).astype(np.float32)
            sa = ar.sum(-1)
            ch = np.zeros((200, 32), np.float32)
            for kb in range(K // 128):
                ch[:, kb % 32] = fma32(sr_[:, kb], sa[:, kb].astype(np.float32), ch[:, kb % 32])
            for i in range(5):
                ch = (ch + ch[:, np.arange(32) ^ (1 << i)]).astype(np.float32)
            Sr = ch[:, 0]
            e8 = [n for n, ok in (("a", np.array_equal(a8.astype(np.int64), ar.reshape(200, K))),
                                  ("s", np.array_equal(s8, sr_)), ("S", np.array_equal(S8, Sr))) if not ok]
            q8 = L.q - 128 if L.wide else L.q
            c8 = np.float32(L.c - 128 if L.wide else L.c)
            acc = np.einsum("mbk,bkn->mbn", ar.astype(np.float64), q8.reshape(K // 128, 128, N).astype(np.float64))
            acc32 = acc.astype(np.float32)
            tot = np.zeros((200, N), np.float32)
            for sp in range((K + 1023) // 1024):
                t = np.zeros((200, N), np.float32)
                for kb in range(8 * sp, min(8 * sp + 8, K // 128)):
                    t = fma32(acc32[:, kb, :], sr_[:, kb:kb + 1], t)
                tot = (tot + t).astype(np.float32)
            v = fma32(-c8, Sr[:, None], tot)
            z = (v * f[None, :]).astype(np.float32)
            if ro > 1:
                z = ((fwht_f32(z) * KHAD).astype(np.float32) * so[None, :]).astype(np.float32)
            d8 = []
            for M, force in ((200, 0), (16, 0), (4, 0), (16, 2), (200, 1), (200, 7), (200, 11), (16, 11)):
                X.force(force)
                y = X.linear(*L.args(), x[:M], 0, None, 0, True, 0).cpu().numpy()
                if not np.array_equal(y, z[:M]):
                    d8.append(f"M {M} kernel {force} ({int((y != z[:M]).sum())} differ, max {np.abs(y - z[:M]).max():.3g})")
            X.force(0)
            if e8 or d8:
                bad.append(f"{tag} A8 {xform}: operand {e8} y {d8}")
            print(f"{tag:26s} A8 {xform} operand {'=' if not e8 else e8}  y {'= the contract (dec + GEMM)' if not d8 else d8}")
        X.set_a8_xr(True)
    if codes and "fq5" not in codes:  # (the fitq_linear_n plumbing below is fq5's)
        if a.time:
            bench(X, F2, gen, tcodes)
        print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    # ---- prompt chunks of members on one x and one σ_in (fitq_linear_n, kind 1: the operand made once) == each
    # member's own call, A16 and A8 (fq5 5632 → 384 / 256 / 128, M 200)
    ms_ = [Lin(F2, "fq5", 5632, n, 128, gen) for n in (384, 256, 128)]
    X.dcache_clear()  # (new linears: as in the loop above)
    for m in ms_[1:]:
        m.si = ms_[0].si
    x = (torch.randn(200, 5632, generator=gen) * 2).bfloat16().cuda()
    dn = []
    for a8, f, f32 in ((False, 0, False), (True, 0, False), (True, 11, False), (False, 0, True), (True, 0, True),
                       (True, 11, True)):  # (f32: fp32 members through FitqCall::yf)
        X.set_model(True, a8)
        X.force(f)
        ys = X.linear_n([m.st for m in ms_], [m.sr for m in ms_], [m.si for m in ms_], [m.so for m in ms_],
                        ms_[0].cv, ms_[0].unit, 128, [x] * len(ms_), 1, f32)
        tag_ = f"{'A8' if a8 else 'A16'}{' cache' if f else ''}{' fp32' if f32 else ''}"
        if not ys:
            dn.append(f"{tag_} not taken")
            continue
        X.force(0)
        for i, m in enumerate(ms_):
            own = X.linear(*m.args(), x, 0 if f32 else 1, None, 1, True, 0).cpu()
            if not torch.equal(ys[i].cpu(), own):
                dn.append(f"{tag_} member {i}")
    # a given A8 operand (FitqOp8: packed rows [a | s | S] in a wider row, as a boundary kernel writes it into its own
    # row buffer) == quant_k's: each member == its own A8 call, cached and not
    X.set_model(True, True)
    a8_, s8_, S8_ = (t.cpu() for t in X.quant8(*ms_[0].args(), x))
    nkb_ = 5632 // 128
    rb = 2 * 5632  # (a bf16 row's bytes: the operand inside x's own row)
    opb = torch.zeros(200, rb, dtype=torch.uint8)
    opb[:, :5632] = a8_.view(torch.uint8)
    opb[:, 5632:5632 + 4 * nkb_] = s8_.contiguous().view(torch.uint8).reshape(200, 4 * nkb_)
    opb[:, 5632 + 4 * nkb_:5632 + 4 * nkb_ + 4] = S8_.contiguous().view(torch.uint8).reshape(200, 4)
    opb = opb.cuda()
    for f in (0, 11):
        for f32 in (False, True):
            X.force(f)
            ys = X.linear_n([m.st for m in ms_], [m.sr for m in ms_], [m.si for m in ms_], [m.so for m in ms_],
                            ms_[0].cv, ms_[0].unit, 128, [x] * len(ms_), 1, f32, opb)
            X.force(0)
            if not ys:
                dn.append(f"given operand{' cache' if f else ''} not taken")
                continue
            for i, m in enumerate(ms_):
                own = X.linear(*m.args(), x, 0 if f32 else 1, None, 1, True, 0).cpu()
                if not torch.equal(ys[i].cpu(), own):
                    dn.append(f"given operand{' cache' if f else ''}{' fp32' if f32 else ''} member {i}")
    X.set_model(True, False)
    if dn:
        bad.append(f"linear_n prompt chunk: {dn}")
    print(f"linear_n prompt chunk (3 members, one x / σ_in) {'= the members own calls, A16, A8, A8 cache, bf16 / fp32 out, a given A8 operand' if not dn else dn}")
    X.set_model(True, False)
    # fitq_linear_n: members of one code on their own x (the GDP input's form) == each member's own call
    X.set_dk(True)
    mem = [Lin(F2, "fq5", 5632, n_, 128, gen) for n_ in (384, 128, 256, 512)]
    xs = [(torch.randn(32, 5632, generator=gen) * 2).bfloat16().cuda() for _ in mem]
    ndiff = []
    for M, n, pf, force in ((1, 4, 0, 6), (16, 4, 0, 6), (20, 4, 0, 6), (32, 3, 0, 6), (1, 4, 0, 0), (4, 4, 0, 0),
                            (16, 4, 0, 0), (24, 4, 0, 0), (1, 3, 16, 15), (4, 3, 0, 15), (16, 4, 0, 15)):
        X.test_dk(pf, -1)
        X.force(force)
        if True:
            ys = X.linear_n([m.st for m in mem[:n]], [m.sr for m in mem[:n]], [m.si for m in mem[:n]],
                            [m.so for m in mem[:n]], 0x8A, mem[0].unit, 128, [v[:M] for v in xs[:n]], 0)
            if len(ys) != n:
                ndiff.append(f"M {M} n {n} pf {pf} force {force}: not taken")
                continue
            X.force(1)
            for j in range(n):
                ref = X.linear(*mem[j].args(), xs[j][:M], 1, None, 0, True, 0).cpu()
                if not torch.equal(ys[j].cpu(), ref):
                    ndiff.append(f"M {M} n {n} pf {pf} force {force} member {j}")
    X.test_dk(0, -1)
    X.force(0)
    X.set_dk(False)
    if X.linear_n([mem[0].st], [mem[0].sr], [mem[0].si], [mem[0].so], 0x8A, mem[0].unit, 128, [xs[0][:4]], 0):
        ndiff.append("taken with dk off")
    if ndiff:
        bad.append(f"fitq_linear_n: {', '.join(ndiff)}")
    print(f"fitq_linear_n (fq5 5632→384/128/256/512, n 4 / 3, M 1 … 32, three-kernel / fused): members "
          f"{'= their own calls' if not ndiff else ndiff}")
    del mem
    if a.dk_copies:
        bench_spread(X, a.dk_copies)
    elif a.dk_time:
        bench_dk(X)
    if a.pf_time:
        bench_pf(X, gen)
    if a.time:
        bench(X, F2, gen, tcodes)
    print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1 if bad else 0)


def rand_lin(code, K, N, ro=128):
    cv, W, c, unit, wide = CODES[code]
    st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
    sr = torch.rand(N, device="cuda") * 0.02 + 0.005
    si = (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
    so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half() if ro > 1 else torch.empty(0, dtype=torch.half,
                                                                                            device="cuda")
    return st, sr, si, so, K * N * W * 4 / 256 + N * 4


def a8_contract(L, x, xform):
    """the A8 contract's y [M, N] fp32 (fitq_dense.h: block-128 operand of x_rot (xr) or xh, exact int8 block sums, fma
    chains a K1024 split, the splits' sum, − c8 · S, the epilogue) on the host — main()'s A8 section's arithmetic"""
    M, K, N = x.shape[0], L.K, L.N
    xr = (fwht_f32((x.float().cpu().numpy() * L.si.float().cpu().numpy()[None, :]).astype(np.float32)) *
          KHAD).astype(np.float32)
    xa = xr if xform == "xr" else xr.astype(np.float16).astype(np.float32)
    xb = xa.reshape(M, K // 128, 128)
    amax = np.maximum(np.abs(xb).max(-1), np.float32(1e-8)).astype(np.float32)
    inv = (np.float32(127.0) / amax).astype(np.float32)
    ar = np.rint((xb * inv[..., None]).astype(np.float32)).astype(np.int64)
    sr_ = (amax / np.float32(127.0)).astype(np.float32)
    sa = ar.sum(-1)
    ch = np.zeros((M, 32), np.float32)
    for kb in range(K // 128):
        ch[:, kb % 32] = fma32(sr_[:, kb], sa[:, kb].astype(np.float32), ch[:, kb % 32])
    for i in range(5):
        ch = (ch + ch[:, np.arange(32) ^ (1 << i)]).astype(np.float32)
    Sr = ch[:, 0]
    q8 = L.q - 128 if L.wide else L.q
    c8 = np.float32(L.c - 128 if L.wide else L.c)
    acc = np.einsum("mbk,bkn->mbn", ar.astype(np.float64), q8.reshape(K // 128, 128, N).astype(np.float64))
    acc32 = acc.astype(np.float32)  # (exact: |acc| < 2^24)
    tot = np.zeros((M, N), np.float32)
    for sp in range((K + 1023) // 1024):
        t = np.zeros((M, N), np.float32)
        for kb in range(8 * sp, min(8 * sp + 8, K // 128)):
            t = fma32(acc32[:, kb, :], sr_[:, kb:kb + 1], t)
        tot = (tot + t).astype(np.float32)
    v = fma32(-c8, Sr[:, None], tot)
    z = (v * (L.sr.cpu().numpy() * np.float32(L.unit)).astype(np.float32)[None, :]).astype(np.float32)
    if L.rot_out > 1:
        z = ((fwht_f32(z) * KHAD).astype(np.float32) * L.so.float().cpu().numpy()[None, :]).astype(np.float32)
    return z


def a8d_test(X, F2, gen, bad):
    """P1440 gemm8d (force 40, pieces of 8 / 4 / 2 column tiles and the rule) == the A8 contract (exact host int8 GEMM)
    at M 1 … 64, the operand from x_rot (a8_xr) and from xh; bf16 / acc / ldy out == the fp32 call's; FitqModel::a8d's
    rule (A8 off, a decode-kind call of a small linear) == the same contract"""
    shapes = [("fq5", 1280, 512, 128), ("fq5", 1536, 384, 128), ("fq5", 5632, 256, 128), ("fq6", 5632, 384, 128),
              ("fq3p5", 1536, 256, 128), ("fq5", 768, 256, 128), ("fq5p5", 2048, 384, 128), ("fq4", 3072, 256, 128)]
    Ms = (1, 2, 3, 8, 9, 16, 17, 28, 32, 33, 48, 64)
    for code, K, N, ro in shapes:
        L = Lin(F2, code, K, N, ro, gen)
        x = (torch.randn(64, K, generator=gen) * 2).bfloat16().cuda()
        tag = f"{code} {K}→{N}"
        for xform in ("xr", "xh"):
            X.set_a8_xr(xform == "xr")
            z = a8_contract(L, x, xform)
            d8 = []
            X.set_model(True, True)
            for M in Ms:
                for ct, pfa, pre in ((0, -1, -1), (8, -1, -1), (4, -1, -1), (2, -1, -1), (8, 16, 1), (4, 16, 0),
                                     (2, 0, 1)):
                    X.test_a8d(ct), X.test_a8d_cfg(pfa, pre)
                    X.force(40)
                    y = X.linear(*L.args(), x[:M], 0, None, 0, True, 0).cpu().numpy()
                    if not np.array_equal(y, z[:M]):
                        d8.append(f"M {M} ct {ct} pfa {pfa} pre {pre} ({int((y != z[:M]).sum())} differ, "
                                  f"max {np.abs(y - z[:M]).max():.3g})")
            X.test_a8d(0), X.test_a8d_cfg(-1, -1)
            for M in (4, 17, 64):  # the other outputs: == the fp32 call's values
                X.force(40)
                zt = torch.from_numpy(z[:M])
                if not torch.equal(X.linear(*L.args(), x[:M], 1, None, 0, True, 0).cpu(), zt.bfloat16()):
                    d8.append(f"M {M} bf16 out")
                y0 = torch.randn(M, N, generator=gen).cuda()
                if not torch.equal(X.linear(*L.args(), x[:M], 2, y0, 0, True, 0).cpu(), y0.cpu() + zt):
                    d8.append(f"M {M} acc out")
                if not torch.equal(X.linear(*L.args(), x[:M], 0, None, 0, True, 2 * N).cpu()[:, :N], zt):
                    d8.append(f"M {M} ldy")
            # the rule: A8 off, P1440 on — a decode-kind call of this (small) linear is A8 by gemm8d
            X.set_model(True, False)
            X.set_a8d(True)
            X.force(0)
            for M in (1, 4, 16, 28):
                y = X.linear(*L.args(), x[:M], 0, None, 0, True, 0).cpu().numpy()
                if not np.array_equal(y, z[:M]):
                    d8.append(f"rule M {M}")
            X.set_a8d(False)
            if d8:
                bad.append(f"{tag} gemm8d {xform}: {d8[:6]}")
            print(f"{tag:22s} gemm8d {xform}: {'= the A8 contract (M 1 … 64, pieces 8 / 4 / 2 / rule, modes, a8d rule)' if not d8 else d8[:6]}",
                  flush=True)
        X.set_a8_xr(True)
        X.force(0)
    # P1440 members: fitq_linear_n of two marked linears on one x / σ_in (the latent up's halves) == each its own A8
    # call; and a marked linear with an unmarked one (each its own call: the A8 one A8, the other A16)
    L1, L2 = Lin(F2, "fq5", 1536, 384, 128, gen), Lin(F2, "fq5", 1536, 256, 128, gen)
    L2.si = L1.si
    x = (torch.randn(64, 1536, generator=gen) * 2).bfloat16().cuda()
    dm = []
    for M in (1, 4, 9, 17, 28, 33, 64):
        X.set_model(True, True), X.set_a8d(False), X.force(40)
        refs = [X.linear(*L.args(), x[:M], 1, None, 0, True, 0).cpu() for L in (L1, L2)]
        X.set_model(True, False), X.set_a8d(True), X.set_dk(True), X.force(0)
        ys = X.linear_n([L1.st, L2.st], [L1.sr, L2.sr], [L1.si, L2.si], [L1.so, L2.so], L1.cv, L1.unit, 128,
                        [x[:M], x[:M]], 0, False, None)
        if len(ys) != 2 or not all(torch.equal(y.cpu(), r) for y, r in zip(ys, refs)):
            dm.append(f"M {M}" + (" not taken" if len(ys) != 2 else ""))
    X.set_a8d(False), X.set_dk(False), X.force(0)
    if dm:
        bad.append(f"a8d members: {dm}")
    print(f"fq5 1536→384 ‖ 256 a8d members: {'= each A8 call (M 1 … 64)' if not dm else dm}", flush=True)
    # P1441: the pair w1 → relu2c → w2 through the operand rows == w1's bf16 call (gemm8d), the relu2c pass (Flash's glue
    # kernel), w2's call — every M, xr / xh
    for K, H, N in ((1536, 512, 384), (5632, 384, 640)):
        L1, L2 = Lin(F2, "fq5", K, H, 128, gen), Lin(F2, "fq5", H, N, 128, gen)
        x = (torch.randn(64, K, generator=gen) * 2).bfloat16().cuda()
        dp = []
        for xform in ("xr", "xh"):
            X.set_a8_xr(xform == "xr")
            for M in (1, 4, 9, 17, 28, 33, 64):
                X.set_model(True, True), X.set_a8d(False), X.set_a8p(False), X.force(40)
                h = X.linear(*L1.args(), x[:M], 1, None, 0, True, 0)
                h2 = X.relu2c_ref(h.contiguous(), 16.0, 0)[0]
                ref = X.linear(*L2.args(), h2, 1, None, 0, True, 0).cpu()
                X.set_model(True, False), X.set_a8d(True), X.set_a8p(True), X.force(0)
                y = X.a8pair(L1.st, L1.sr, L1.si, L1.so, L2.st, L2.sr, L2.si, L2.so, L1.cv, L1.unit, x[:M], 16.0)
                if y.numel() == 0 or not torch.equal(y.cpu(), ref):
                    dp.append(f"{xform} M {M}" + (" not taken" if y.numel() == 0 else ""))
        X.set_a8d(False), X.set_a8p(False), X.set_a8_xr(True), X.force(0)
        if dp:
            bad.append(f"a8p {K}→{H}→{N}: {dp}")
        print(f"fq5 {K}→{H}→{N} a8p pair: {'= gemm8d w1 bf16 + relu2c + gemm8d w2 (M 1 … 64, xr / xh)' if not dp else dp}",
              flush=True)


def bench_spread(X, copies):
    """P1401's rule with the weights truly cold (cycled over `copies` copies — the engine's 40 layers; a few copies leave
    the L2 serving part of the stream) at Flash's GDP input group / shared w1 / dsa.wo / moe.down, M 1 and 16: the
    stream's depth — PF tiles a warp ahead × the L2 prefetch distance (k rows) — each config twice, interleaved"""
    cases = [("gdp.in", "fq5", 5632, (2560, 7680, 3840, 1280)), ("dsa.qkv", "fq5", 5632, (8192, 256, 256)),
             ("sh.w1", "fq5", 5632, (3584,)), ("sh.w2", "fq5", 3584, (5632,)), ("dsa.wo", "fq5", 8192, (5632,)),
             ("dense.w1", "fq5", 5632, (11264,)), ("gdp.wo", "fq5", 1280, (5632,)), ("moe.down", "fq5", 5632, (1536,)),
             ("moe.up", "fq5", 1536, (5632,)), ("dsa.iq", "fq6", 5632, (1024,))]
    X.set_model(True, False)
    X.set_dk(True)
    X.force(0)
    cfgs = ((8, 16), (16, 16), (8, 32), (16, 32))
    for name, code, K, Ns in cases:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = max(copies, math.ceil(1.0e9 / gb))
        L = [rand_lin(code, K, N) for _ in range(G) for N in Ns]
        n = len(Ns)
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], n, cv, unit, 128)
        fl = gb / 237e9 * 1e3
        for M in (1, 16):
            x = torch.randn(M, K, device="cuda").bfloat16()
            r = {}
            for rep in range(2):
                for pf, pfa in cfgs:
                    X.test_dk(pf, pfa)
                    r.setdefault((pf, pfa), []).append(X.bench_n(*args, x, n > 1, 0, max(40, 2 * G)))
            X.test_dk(0, -1)
            print(f"spread {name:8s} M {M:2d} (G {G}): " + " · ".join(
                f"pf {pf} pfa {pfa} {min(v) * 1e3:6.1f}/{max(v) * 1e3:6.1f} µs ({min(v) / fl:.2f}×)"
                for (pf, pfa), v in r.items()) + f"  floor {fl * 1e3:6.1f} µs", flush=True)
        del L
        torch.cuda.empty_cache()
    X.set_dk(False)


def bench_dk(X):
    """the decode kernel (force 1) vs dk (force 6 / fitq_linear_n) at Flash's TP2 trunk shapes (rank 0), weights cold:
    G copies of the call's matrices (≥ 96 MB together) cycled, one copy an iteration"""
    cases = [("gdp.in", "fq5", 5632, (2560, 7680, 3840, 1280)), ("gdp.wo", "fq5", 1280, (5632,)),
             ("dsa.qkv", "fq5", 5632, (8192, 256, 256)), ("dsa.wo", "fq5", 8192, (5632,)),
             ("dsa.iq", "fq6", 5632, (1024,)), ("sh.w1", "fq5", 5632, (3584,)), ("sh.w2", "fq5", 3584, (5632,)),
             ("dense.w1", "fq5", 5632, (11264,)), ("dense.w2", "fq5", 11264, (5632,)),
             ("moe.down", "fq5", 5632, (1536,)), ("moe.up", "fq5", 1536, (5632,)), ("head", "fq6", 5632, (131072,))]
    X.set_model(True, False)
    X.set_dk(False)
    for name, code, K, Ns in cases:
        cv, W, c, unit, wide = CODES[code]
        gb = sum(K * N * W * 4 / 256 + N * 4 for N in Ns)
        G = copies or max(2, math.ceil(96e6 / gb))
        ro = 1 if name == "head" else 128
        L = [rand_lin(code, K, N, ro) for _ in range(G) for N in Ns]
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], len(Ns), cv, unit, ro)
        fl = gb / 237e9 * 1e3
        for M in (16, 20, 32):
            x = torch.randn(M, K, device="cuda").bfloat16()
            it = max(20, 4 * G)
            r = []
            var = (("dec_k", 1, False, 0, -1), ("rule", 0, True, 0, -1))
            if name == "head" and M > 16:
                var = var + (("serial", 16, False, 0, -1), ("gemm", 2, False, 0, -1))
            for nm, force, dk, pf, pfa in var:
                X.force(force)
                X.set_dk(dk)
                X.test_dk(pf, pfa)
                r.append((nm, X.bench_n(*args, x, False, 0, it)))
            X.set_dk(False)
            X.test_dk(0, -1)
            if len(Ns) > 1:
                X.set_dk(True)
                X.force(0)
                r.append(("rule n", X.bench_n(*args, x, True, 0, it)))
                X.set_dk(False)
            X.force(0)
            print(f"dk-time {name:9s} {code} {K}→{'/'.join(map(str, Ns)):17s} M {M:2d}: " +
                  " · ".join(f"{nm} {v * 1e3:6.1f} µs ({v / fl:.2f}×)" for nm, v in r) + f"  floor {fl * 1e3:6.1f} µs",
                  flush=True)
        del L
        torch.cuda.empty_cache()


def m5f_pf(X, bad):
    """P1410 fitq_pf8n at Mistral 5 Flash's TP2 A8 prompt-chunk calls (rank 0 slices, Mia FITQ2 3.5's codes; the A8
    operand from xh — a8_xr off, Flash's form): the GDP input (fq5 5632 → 2560 / 7680 / 3840 / 1280) and DSA q ‖ k ‖ v
    (fq5 5632 → 8192 / 256 / 256) as one fitq_linear_n each (bf16 out, the operand made inside), the single linears of
    K ≥ 3072 (the cache's: dsa.wo, dsa.iq fq6, sh.w1 / w2, dense w1 / w2, moe.down) at M 2048 (a lane) / 8192 — y off
    (gemm8c_k a member) == on (gemm8r_k), bit for bit; ms a call with the cache warm vs the int8 floor 2·M·K·N / 206 TOPS"""
    X.set_model(True, True)
    X.set_a8_xr(False)
    X.dcache(480 << 20)

    def mk(code, K, N, si=None):
        cv, W, c, unit, wide = CODES[code]
        st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
        sr = torch.rand(N, device="cuda") * 0.02 + 0.005
        si = si if si is not None else (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
        so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half()
        return st, sr, si, so, cv, unit

    sig = lambda: (torch.randint(0, 2, (5632,), device="cuda") * 2 - 1).half()  # noqa: E731
    groups = [("gdp.in", [mk("fq5", 5632, n, s_) for s_ in [sig()] for n in (2560, 7680, 3840, 1280)]),
              ("dsa.qkv", [mk("fq5", 5632, n, s_) for s_ in [sig()] for n in (8192, 256, 256)])]
    singles = [("dsa.wo", mk("fq5", 8192, 5632), 8192), ("dsa.iq", mk("fq6", 5632, 1024), 5632),
               ("sh.w1", mk("fq5", 5632, 3584), 5632), ("sh.w2", mk("fq5", 3584, 5632), 3584),
               ("dense.w1", mk("fq5", 5632, 11264), 5632), ("dense.w2", mk("fq5", 11264, 5632), 11264),
               ("moe.down", mk("fq5", 5632, 1536), 5632)]
    for M in (2048, 8192):
        cases = []
        for name, L in groups:
            x = (torch.randn(M, 5632, device="cuda") * 2).bfloat16()
            args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], L[0][4], L[0][5], 128)
            N = sum(l[0].shape[1] * 16 for l in L)
            cases.append((name, 5632, N, lambda args=args, x=x, n=len(L): X.linear_n(*args, [x] * n, 1, False),
                          lambda it, args=args, x=x, n=len(L): X.bench_n(*args[:4], n, *args[4:], x, True, 1, it)))
        for name, L, K in singles:
            x = (torch.randn(M, K, device="cuda") * 2).bfloat16()
            cases.append((name, K, L[0].shape[1] * 16, lambda L=L, x=x: [X.linear(*L, 128, x, 1, None, 1, True, 0)],
                          lambda it, L=L, x=x: X.bench(*L, 128, x, 1, 1, it)))
        for name, K, N, run, tm in cases:
            it = max(3, int(40 * 2048 / M))
            ys, ts = [], []
            for on in (False, True):
                X.set_pf8n(on)
                X.dcache_clear()
                ys.append([t.cpu() for t in run()])
                ts.append(tm(it))
            X.set_pf8n(False)
            same = len(ys[0]) == len(ys[1]) and all(torch.equal(p, q) for p, q in zip(ys[0], ys[1]))
            if not same:
                bad.append(f"P1410 m5f {name} M {M}: y off != on")
            fl = 2 * M * K * N / 206e12 * 1e3
            print(f"m5f-pf {name:9s} {K:5d}→{N:5d} M {M:4d}: off {ts[0]:7.4f} → on {ts[1]:7.4f} ms ({ts[0] / fl:.2f}× → "
                  f"{ts[1] / fl:.2f}×)  floor {fl:7.4f}  y {'== (bits)' if same else 'DIFFERS'}", flush=True)
    X.set_model(True, False)
    torch.cuda.empty_cache()


def m5f_pfc(X, bad):
    """m5f-pfC (12-30) at Mistral 5 Flash's TP2 A8 prompt calls (a8_xr off; P1410 pf8n, P4798 pf_res 1, P4981 grp9 —
    the engine's form): bits of every arm == the case's first arm, ms a call with the decode cache warm vs the int8 floor.
      P1442  FitqModel::dc_min_rows / dc_min_in 1024 (the cache at the SP halves and short K: gemm8r_k instead of
             gemm8w_k) — gdp.wo (fq5 1280 → 5632, M 2048 / 2080), the latent up's halves (1536 → 2816 × 2), moe.down's
             (5632 → 768 × 2) and dsa.wo's (8192 → 2816 × 2) at M 1024 / 1040 (a lane's SP half); then with P1427 (V 3)
      P1427  V 0 vs V 3 where it was not measured: sh.w1 relu2c (5632 → 3584), sh.w2 (3584 → 5632) at M 2048, and the
             GDP input / sh.w2 at M 2080 (grp9's dead warps under V 3's part barriers)
      P1443  FitqModel::g16 (row-block groups of 16) with V 3: the GDP input, sh.w2, dense w2 (K 11264) at M 2048 / 2080
      quant_k  the A8 operand alone (M 2048, K 5632) vs its bytes at 237 GB/s"""
    X.set_model(True, True)
    X.set_a8_xr(False)
    X.set_pf8n(True)
    X.set_pf_grp(True, False, 1)
    X.dcache(480 << 20)

    def mk(code, K, N, si=None):
        cv, W, c, unit, wide = CODES[code]
        st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
        sr = torch.rand(N, device="cuda") * 0.02 + 0.005
        si = si if si is not None else (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
        so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half()
        return st, sr, si, so, cv, unit

    sig = lambda K: (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()  # noqa: E731

    def group(K, Ns):
        s_ = sig(K)
        return [mk("fq5", K, n, s_) for n in Ns]

    def case_n(name, L, x):  # a fitq_linear_n group on one x (bf16 out)
        a_ = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], L[0][4], L[0][5], 128)
        K, N = int(x.shape[1]), sum(l[0].shape[1] * 16 for l in L)
        return (name, K, N, lambda: X.linear_n(*a_, [x] * len(L), 1, False),
                lambda it: X.bench_n(*a_[:4], len(L), *a_[4:], x, True, 1, it))

    def case_1(name, L, x):
        K, N = int(x.shape[1]), L[0].shape[1] * 16
        return (name, K, N, lambda: [X.linear(*L, 128, x, 1, None, 1, True, 0)],
                lambda it: X.bench(*L, 128, x, 1, 1, it))

    def case_r(name, L, x):  # P1413's fused relu2c (sh.w1)
        K, N = int(x.shape[1]), L[0].shape[1] * 16
        return (name, K, N, lambda: X.relu2c(*L, 128, x, 16.0, 0), lambda it: X.relu2c(*L, 128, x, 16.0, it)[1].item())

    def arms(tag, cs, M, aa):  # aa: (name, setter) — each case's y == its first arm's
        for name, K, N, run, tm in cs:
            it = max(3, int(40 * 2048 / M))
            fl = 2 * M * K * N / 206e12 * 1e3
            ref, line = None, []
            for an, setf in aa:
                setf()
                X.dcache_clear()
                y = [t.cpu() for t in run()]
                ms = tm(it)
                ok = len(y) > 0 and (ref is None or (len(y) == len(ref) and all(torch.equal(p, q) for p, q in zip(ref, y))))
                if ref is None:
                    ref = y
                if not ok:
                    bad.append(f"m5f-pfc {tag} {name} M {M} {an}: y {'not taken' if not y else '!= ' + aa[0][0]}")
                line.append(f"{an} {ms:.4f} ({ms / fl:.2f}×){'' if ok else ' DIFFERS'}")
            print(f"pfc {tag} {name:9s} {K:5d}→{N:5d} M {M}: floor {fl:.4f} · " + " · ".join(line), flush=True)
            X.dcache_clear()

    def dc(rows, v, g16=False):
        def f():
            X.set_dc_rows(rows, rows)
            X.test_r8(v, 0)
            X.set_pf_grp(True, g16, 1)
        return f

    # ---- P1442's ring: a cache of 60 MiB through calls past it (eviction from the start, a pair whose span would
    # overwrite its own hit) — each y == the same call on a cleared cache
    X.set_dc_rows(1024, 1024)
    X.dcache(60 << 20)
    M = 1024
    wo = group(8192, (2816, 2816))
    dn = group(5632, (768, 768))
    s1, s2 = mk("fq5", 5632, 3584), mk("fq5", 3584, 5632)
    xo = (torch.randn(M, 8192, device="cuda") * 2).bfloat16()
    xd = (torch.randn(M, 5632, device="cuda") * 2).bfloat16()
    xh = (torch.randn(M, 3584, device="cuda") * 2).bfloat16()
    c_wo1 = case_1("wo[0]", wo[0], xo)
    c_wo = case_n("wo pair", wo, xo)
    seq = [case_n("down pair", dn, xd), case_1("s1", s1, xd), case_1("s2", s2, xh), c_wo, case_1("s1", s1, xd), c_wo,
           c_wo1, case_1("s1", s1, xd), c_wo, case_n("down pair", dn, xd), case_1("s2", s2, xh), case_1("s1", s1, xd),
           c_wo1, c_wo, case_n("down pair", dn, xd), case_1("s2", s2, xh)]
    refs = {}
    for name, _, _, run, _ in seq:
        if name not in refs:
            X.dcache_clear()
            refs[name] = [t.cpu() for t in run()]
    X.dcache_clear()
    nring = 0
    for name, _, _, run, _ in seq:
        y = [t.cpu() for t in run()]
        if not (len(y) == len(refs[name]) and all(torch.equal(p, q) for p, q in zip(refs[name], y))):
            bad.append(f"m5f-pfc ring: {name} (call {nring}) != the cleared cache's")
        nring += 1
    print(f"pfc ring 60 MiB: {nring} calls, y {'== (bits)' if not any('ring' in b for b in bad) else 'DIFFERS'}",
          flush=True)
    del wo, dn, s1, s2, xo, xd, xh, seq, refs
    X.dcache(480 << 20)
    torch.cuda.empty_cache()
    # ---- P1442 (+ P1427): the short-K and SP-half calls
    gwo = [mk("fq5", 1280, 5632)]
    up = group(1536, (2816, 2816))
    down = group(5632, (768, 768))
    wo = group(8192, (2816, 2816))
    a1442 = [("today", dc(0, 0)), ("P1442", dc(1024, 0)), ("P1442+V3", dc(1024, 3))]
    for M in (2048, 2080):
        x = (torch.randn(M, 1280, device="cuda") * 2).bfloat16()
        arms("P1442", [case_1("gdp.wo", gwo[0], x)], M, a1442)
    for M in (1024, 1040):
        xu = (torch.randn(M, 1536, device="cuda") * 2).bfloat16()
        xd = (torch.randn(M, 5632, device="cuda") * 2).bfloat16()
        xo = (torch.randn(M, 8192, device="cuda") * 2).bfloat16()
        arms("P1442", [case_n("moe.up", up, xu), case_n("moe.down", down, xd), case_n("dsa.wo", wo, xo)], M, a1442)
        del xu, xd, xo
    del gwo, up, down, wo
    torch.cuda.empty_cache()
    # ---- P1427 where not on record, and with grp9's dead warps (M 2080)
    w1, w2 = mk("fq5", 5632, 3584), mk("fq5", 3584, 5632)
    gdp = group(5632, (2560, 7680, 3840, 1280))
    a1427 = [("V0", dc(0, 0)), ("V3", dc(0, 3))]
    x = (torch.randn(2048, 5632, device="cuda") * 4).bfloat16()
    xh = (torch.randn(2048, 3584, device="cuda") * 2).bfloat16()
    arms("P1427", [case_r("sh.w1 r2c", w1, x), case_1("sh.w2", w2, xh)], 2048, a1427)
    x = (torch.randn(2080, 5632, device="cuda") * 2).bfloat16()
    xh = (torch.randn(2080, 3584, device="cuda") * 2).bfloat16()
    arms("P1427", [case_n("gdp.in", gdp, x), case_1("sh.w2", w2, xh)], 2080, a1427)
    # ---- P1443 (with V 3): row-block groups of 16
    dw2 = mk("fq5", 11264, 5632)
    a1443 = [("G8", dc(1024, 3)), ("G16", dc(1024, 3, True))]
    for M in (2048, 2080):
        x = (torch.randn(M, 5632, device="cuda") * 2).bfloat16()
        xh = (torch.randn(M, 3584, device="cuda") * 2).bfloat16()
        xw = (torch.randn(M, 11264, device="cuda") * 2).bfloat16()
        arms("P1443", [case_n("gdp.in", gdp, x), case_1("sh.w2", w2, xh), case_1("dense.w2", dw2, xw)], M, a1443)
        del x, xh, xw
    # ---- quant_k alone: the A8 operand of a lane's GDP input (bf16 2048 × 5632 → int8 + scales)
    x = (torch.randn(2048, 5632, device="cuda") * 2).bfloat16()
    L = gdp[0]
    for _ in range(3):
        X.quant8(*L, 128, x)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(20):
        X.quant8(*L, 128, x)
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / 20
    by = 2048 * 5632 * 3 + 2048 * 44 * 4
    print(f"pfc quant_k 5632 M 2048: {ms:.4f} ms · bytes {by / 1e6:.1f} MB → {by / ms / 1e6:.0f} GB/s (DRAM floor "
          f"{by / 237e9 * 1e3:.4f} ms)", flush=True)
    del x, gdp, w1, w2, dw2
    X.dcache_clear()
    X.test_r8(-1, 0)
    X.set_dc_rows(0, 0)
    X.set_pf_grp(False, False, 0)
    X.set_pf8n(False)
    X.set_a8_xr(True)
    X.set_model(True, False)
    torch.cuda.empty_cache()


def m5f_q256(X, bad):
    """P1444 fitq_q256 at Mistral 5 Flash's TP2 A8 prompt calls (a8_xr off; P1410 pf8n, P4798 pf_res 1, P4981 grp9,
    P1442 dc rows 1024, P1427 V 3 — the engine's form): ch1 (one fp32 chain over the K128 blocks) by gemm8r_k vs by
    gemm8q_k (256 × 128 tiles) — y bitwise equal; the rows of M 40 (dec_k serial) and M 200 (gemm8w_k) calls == the
    same rows of the big call (a row's bits independent of M); ms a call (cache warm) for the split chain (today), ch1
    gemm8r_k, ch1 gemm8q_k vs the int8 floor; max |Δ| / max |y| of ch1 vs the splits (information)"""
    X.set_model(True, True)
    X.set_a8_xr(False)
    X.set_pf8n(True)
    X.set_pf_grp(True, False, 1)
    X.set_dc_rows(1024, 1024)
    X.dcache(480 << 20)

    def mk(code, K, N, si=None):
        cv, W, c, unit, wide = CODES[code]
        st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
        sr = torch.rand(N, device="cuda") * 0.02 + 0.005
        si = si if si is not None else (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
        so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half()
        return st, sr, si, so, cv, unit

    def group(K, Ns, code="fq5"):
        s_ = (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
        return [mk(code, K, n, s_) for n in Ns]

    def runner(kind, L, x):  # → (run, timed) on rows x
        if kind == "n":
            a_ = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], L[0][4], L[0][5], 128)
            return (lambda: X.linear_n(*a_, [x] * len(L), 1, False),
                    lambda it: X.bench_n(*a_[:4], len(L), *a_[4:], x, True, 1, it))
        if kind == "r":
            return (lambda: X.relu2c(*L[0], 128, x, 16.0, 0), lambda it: X.relu2c(*L[0], 128, x, 16.0, it)[1].item())
        return (lambda: [X.linear(*L[0], 128, x, 1, None, 1, True, 0)], lambda it: X.bench(*L[0], 128, x, 1, 1, it))

    def small(kind, L, x):  # the call at M ≤ 64 / ≤ 1023 (relu2c's fused form needs the cache: the bf16 call + glue pass)
        if kind == "r":
            h = X.linear(*L[0], 128, x, 1, None, 1, True, 0)
            return [X.relu2c_ref(h, 16.0, 0)[0]]
        return [X.linear(*l, 128, x, 1, None, 1, True, 0) for l in L]  # (members one by one: any M)

    def arm(ch1, q):
        X.set_ch1(ch1, q == 1)
        X.test_q8(q)

    cases = [  # name, kind (n: fitq_linear_n group, 1: single, r: P1413 relu2c), linear(s), K, M list, invariance check
        ("gdp.in", "n", group(5632, (2560, 7680, 3840, 1280)), 5632, (2048, 2080), True),
        ("dsa.qkv", "n", group(5632, (8192, 256, 256)), 5632, (2048, 1024), False),
        ("dsa.iq", "1", [mk("fq6", 5632, 1024)], 5632, (2048, 1024), False),
        ("dsa.wo", "n", group(8192, (2816, 2816)), 8192, (2048,), False),
        ("gdp.wo", "1", [mk("fq5", 1280, 5632)], 1280, (2048,), True),
        ("sh.w1 r2c", "r", [mk("fq5", 5632, 3584)], 5632, (2048,), True),
        ("sh.w2", "1", [mk("fq5", 3584, 5632)], 3584, (2048,), True),
        ("dense.w1 r2c", "r", [mk("fq5", 5632, 11264)], 5632, (2048,), False),
        ("dense.w2", "1", [mk("fq5", 11264, 5632)], 11264, (2048,), False),
        ("moe.up", "n", group(1536, (2816, 2816)), 1536, (1024,), False),
        ("moe.down", "n", group(5632, (768, 768)), 5632, (1024, 1040), True),
    ]
    tot = {"split": 0.0, "ch1 r8": 0.0, "ch1 q256": 0.0}
    for name, kind, L, K, Ms, inv in cases:
        N = sum(l[0].shape[1] * 16 for l in L)
        for M in Ms:
            x = (torch.randn(M, K, device="cuda") * (4 if kind == "r" else 2)).bfloat16()
            run, tm = runner(kind, L, x)
            it = max(3, int(40 * 2048 / M))
            fl = 2 * M * K * N / 206e12 * 1e3
            ys, line = {}, []
            for an, ch1, q in (("split", False, 0), ("ch1 r8", True, 0), ("ch1 q256", True, 1)):
                arm(ch1, q)
                X.dcache_clear()
                ys[an] = [t.cpu() for t in run()]
                ms = tm(it)
                tot[an] += ms if M in (2048, 1024) and (M == 2048 or name.startswith("moe")) else 0.0
                line.append(f"{an} {ms:.4f} ({ms / fl:.2f}×)")
            same = len(ys["ch1 r8"]) > 0 and all(torch.equal(p, q) for p, q in zip(ys["ch1 r8"], ys["ch1 q256"]))
            if not same:
                bad.append(f"q256 {name} M {M}: gemm8q_k y != gemm8r_k's (ch1)")
            d = max(float((p.float() - q.float()).abs().max()) / max(float(p.float().abs().max()), 1e-30)
                    for p, q in zip(ys["split"], ys["ch1 r8"]))
            iv = ""
            if inv and M == Ms[0]:  # the rows of small calls (ch1, the rule) == the big call's
                arm(True, -1)
                X.set_ch1(True, True)
                X.dcache_clear()
                ok = True
                for m in (40, 200):
                    ysm = [t.cpu() for t in small(kind, L, x[:m].contiguous())]
                    ok = ok and len(ysm) == len(ys["ch1 q256"]) and all(torch.equal(p[:m], q) for p, q in
                                                                          zip(ys["ch1 q256"], ysm))
                if not ok:
                    bad.append(f"q256 {name}: rows of M 40 / 200 != the M {M} call's (ch1)")
                iv = f" · rows of M 40 / 200 {'== (bits)' if ok else 'DIFFER'}"
            print(f"q256 {name:12s} {K:5d}→{N:5d} M {M}: floor {fl:.4f} · " + " · ".join(line) +
                  f" · y q256 {'== r8' if same else 'DIFFERS'} · ch1 vs split max|Δ|/max|y| {d:.2e}{iv}", flush=True)
            del x, ys
            X.dcache_clear()
    print("q256 sum (M 2048, moe.* at 1024; a lane each): " + " · ".join(f"{k} {v:.3f} ms" for k, v in tot.items()),
          flush=True)
    # gemm8q_k's knockouts (timing only): 1 no MMA (copies + barriers), 2 no copies past the first block
    for name, kind, L, K, Ms, inv in cases[:1] + [c_ for c_ in cases if c_[0] == "sh.w2"]:
        N = sum(l[0].shape[1] * 16 for l in L)
        x = (torch.randn(2048, K, device="cuda") * 2).bfloat16()
        run, tm = runner(kind, L, x)
        line = []
        for an, q in (("q256", 1), ("ko1 no-MMA", 11), ("ko2 no-copy", 21)):
            X.set_ch1(True, True)
            X.test_q8(q)
            X.dcache_clear()
            run()
            line.append(f"{an} {tm(20):.4f}")
        print(f"q256 ko {name:9s} M 2048: " + " · ".join(line), flush=True)
        del x
    X.test_q8(-1)
    X.set_ch1(False, False)
    X.set_dc_rows(0, 0)
    X.set_pf_grp(False, False, 0)
    X.test_r8(-1, 0)
    X.set_pf8n(False)
    X.set_a8_xr(True)
    X.set_model(True, False)
    X.dcache_clear()
    torch.cuda.empty_cache()


def glim(X, bad):
    """P1410 fitq_pf8n at Muse Glimmer's TP2 A8 prompt-chunk calls (rank slices, the pack's codes): q ‖ k ‖ v ‖ gate
    (fq5p5 6656 → 2048 / 128 / 128 / 2048, a given packed operand as after a boundary, bf16) and gate ‖ up (fq4 6656 →
    9984 × 2, a given operand, fp32) as one fitq_linear_n each, down (fq4p5 9984 → 6656, fitq_linear: its quant_k
    inside, bf16) and o (fq6 2048 → 6656, the same; under the switch through the decode cache) at M 2048 / 4096 / 8192
    — y off (a gemm8c_k launch a member; o gemm8w_k) == on (gemm8r_k), bit for bit; ms a call (cache warm; o on cold
    too) vs the int8 floor 2·M·K·N / 206 TOPS"""
    X.set_model(True, True)
    X.dcache(480 << 20)

    def mk(code, K, N, si=None):
        cv, W, c, unit, wide = CODES[code]
        st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
        sr = torch.rand(N, device="cuda") * 0.02 + 0.005
        si = si if si is not None else (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
        so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half()
        return st, sr, si, so, cv, unit

    def packed(L, x):  # the boundary's operand form: rows [a | s | S] inside a bf16 row's bytes
        M, K = x.shape
        a8_, s8_, S8_ = X.quant8(L[0], L[1], L[2], L[3], L[4], L[5], 128, x)
        nkb = K // 128
        opb = torch.zeros(M, 2 * K, dtype=torch.uint8, device="cuda")
        opb[:, :K] = a8_.view(torch.uint8)
        opb[:, K:K + 4 * nkb] = s8_.contiguous().view(torch.uint8).reshape(M, 4 * nkb)
        opb[:, K + 4 * nkb:K + 4 * nkb + 4] = S8_.contiguous().view(torch.uint8).reshape(M, 4)
        return opb

    sig = lambda: (torch.randint(0, 2, (6656,), device="cuda") * 2 - 1).half()  # noqa: E731
    si_a, si_f = sig(), sig()
    qkvg = [mk("fq5p5", 6656, n, si_a) for n in (2048, 128, 128, 2048)]
    gu = [mk("fq4", 6656, 9984, si_f) for _ in range(2)]
    down, o = mk("fq4p5", 9984, 6656), mk("fq6", 2048, 6656)
    for M in (2048, 4096, 8192):
        x6 = (torch.randn(M, 6656, device="cuda") * 2).bfloat16()
        cases = []
        for name, L, f32 in (("q|k|v|gate", qkvg, False), ("gate|up", gu, True)):
            op = packed(L[0], x6)
            args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], L[0][4], L[0][5], 128)
            N = sum(l[0].shape[1] * 16 for l in L)
            cases.append((name, 6656, N, ((False, 0), (True, 0)),
                          lambda args=args, op=op, f32=f32: X.linear_n(*args, [x6] * len(args[0]), 1, f32, op),
                          lambda it, args=args, op=op, f32=f32: X.bench_op(*args, x6, f32, op, it), None))
        for name, L, K, arms in (("down", down, 9984, ((False, 0), (True, 0))), ("o", o, 2048, ((False, 0), (True, 0)))):
            x = (torch.randn(M, K, device="cuda") * 2).bfloat16()
            cases.append((name, K, 6656, arms, lambda L=L, x=x: [X.linear(*L, 128, x, 1, None, 1, True, 0)],
                          lambda it, L=L, x=x: X.bench(*L, 128, x, 1, 1, it),
                          (lambda it, L=L, x=x: X.bench_cold(*L, 128, x, 1, 1, it)) if name == "o" else None))
        for name, K, N, arms, run, tm, cold in cases:
            it = max(3, int(40 * 2048 / M))
            ys, ts = [], []
            for on, f in arms:
                X.set_pf8n(on)
                X.force(f)
                X.dcache_clear()
                ys.append([t.cpu() for t in run()])
                ts.append(tm(it))
            tc = cold(max(3, it // 4)) if cold else None  # (the last arm's switches: o on, through the cache)
            X.force(0)
            X.set_pf8n(False)
            same = [len(ys[0]) == len(y) and all(torch.equal(p, q) for p, q in zip(ys[0], y)) for y in ys[1:]]
            if not all(same):
                bad.append(f"P1410 {name} M {M}: y off != on {same}")
            fl = 2 * M * K * N / 206e12 * 1e3
            more = f" · on cold {tc:7.4f} (4-lane mean {(tc + 3 * ts[1]) / 4 / fl:.2f}×)" if tc else ""
            print(f"glim {name:10s} {K:5d}→{N:5d} M {M:4d}: off {ts[0]:7.4f} → on {ts[1]:7.4f} ms ({ts[0] / fl:.2f}× → "
                  f"{ts[1] / fl:.2f}×){more}  floor {fl:7.4f}  y {'== (bits)' if all(same) else 'DIFFERS ' + str(same)}",
                  flush=True)
        del x6
        torch.cuda.empty_cache()
    X.set_model(True, False)


def r8_test(X, bad, mode):
    """gemm8r_k (P1410 / P1412, the decode cache warm) in its forms — V bits 1 (the sums from 1.5 · 2^23) and 2 (the
    stage released in parts), P1427 both — each y == the base form's (V 0, today's path; bit for bit),
    ms a call vs the int8 floor 2·M·K·N / 206 TOPS. Muse Glimmer's A8 prompt sets at TP2 rank widths and TP1 widths:
    q ‖ k ‖ v ‖ gate (fq5p5, bf16, a given operand), gate ‖ up with the SwiGLU (fq4, fitq_glu_n, a given operand), gate ‖
    up fp32 halves (fitq_linear_n yf), down (fq4p5, its quant_k inside), o (fq6, the same); force 11 at M 200 (rows past
    M, through the cache at any M): the GLU, down, and a rot_out 1 linear with a short last block (bf16 / fp32 out);
    Mistral 5 Flash's (a8_xr off): the GDP input group, DSA q ‖ k ‖ v, dense w1 with P1413's relu2c, dense w2 (fp32 acc
    out is not a prompt form). mode 'diag': run 1's knockouts (TP2 M 2048, TP1 M 8192 only); 'all': the forms."""
    X.set_model(True, True)
    X.set_pf8n(True)
    X.dcache(640 << 20)

    def mk(code, K, N, si=None, ro=128):
        cv, W, c, unit, wide = CODES[code]
        st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
        sr = torch.rand(N, device="cuda") * 0.02 + 0.005
        si = si if si is not None else (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
        so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half() if ro > 1 else torch.empty(0, dtype=torch.half,
                                                                                                    device="cuda")
        return st, sr, si, so, cv, unit

    def packed(L, x):  # the boundary's operand form (glim's)
        M, K = x.shape
        a8_, s8_, S8_ = X.quant8(L[0], L[1], L[2], L[3], L[4], L[5], 128, x)
        nkb = K // 128
        opb = torch.zeros(M, 2 * K, dtype=torch.uint8, device="cuda")
        opb[:, :K] = a8_.view(torch.uint8)
        opb[:, K:K + 4 * nkb] = s8_.contiguous().view(torch.uint8).reshape(M, 4 * nkb)
        opb[:, K + 4 * nkb:K + 4 * nkb + 4] = S8_.contiguous().view(torch.uint8).reshape(M, 4)
        return opb

    if mode == "diag":
        arms = [("base", 0, 0), ("P1427", 1, 0), ("ko1-noMMA", 0, 1), ("ko2-nocopy", 0, 2), ("ko4-noepi", 0, 4)]
        if os.environ.get("R8_EPI"):  # (G4 study 01-01: the epilogue's parts — 16 no stores, 32 no H128, 48 neither)
            arms = [("base", 0, 0), ("ko4-noepi", 0, 4), ("ko16-nostore", 0, 16), ("ko32-nofwht", 0, 32), ("ko48", 0, 48)]
        sets = ((2, (2048,)), (1, (8192,)))
    else:
        arms = [("V0", 0, 0), ("V1", 1, 0), ("V2", 2, 0), ("V3", 3, 0)]
        sets = ((2, (2048, 4096, 8192)), (1, (2048, 4096, 8192)))

    def run_arms(name, K, N, M, run, tm, tag, profv=(0, 3)):
        it = max(3, int(40 * 2048 / M)) if tm else 0
        fl = 2 * M * K * N / 206e12 * 1e3
        ref, line = None, []
        for an, v, ko in arms:
            X.test_r8(v, ko)
            y = [t.cpu() for t in run()]
            ms = tm(it) if tm else float("nan")
            if ko == 0:
                if ref is None:
                    ref = y
                elif not (len(y) == len(ref) and len(y) > 0 and all(torch.equal(p, q) for p, q in zip(ref, y))):
                    bad.append(f"r8 {tag} {name} M {M} {an}: y != V0")
                    an += " DIFFERS"
            line.append(f"{an} {ms:.4f} ({ms / fl:.2f}×)" if tm else an + " ==" * ("DIFFERS" not in an))
        prof = []
        if tm:
            for v in profv:
                X.test_r8(v, 8)
                X.r8prof()
                tm(it)
                c = X.r8prof()
                prof.append(f"V{v}: cons full-wait {c[0] / max(c[1], 1):.1%} of loop, epi/handover {c[2] / max(c[1] + c[2], 1):.1%};"
                            f" prod empty-wait {c[4] / max(c[5], 1):.1%}")
        X.test_r8(-1, 0)
        print(f"r8 {tag} {name:10s} {K:5d}→{N:5d} M {M}: floor {fl:.4f} · " + " · ".join(line), flush=True)
        if prof:
            print(f"r8 {tag} {name:10s} phases " + " | ".join(prof), flush=True)

    for world, Ms in sets:
        H, F, Q = 6656, 19968 // world, 4096 // world
        sig = lambda: (torch.randint(0, 2, (H,), device="cuda") * 2 - 1).half()  # noqa: E731
        si_a, si_f = sig(), sig()
        qkvg = [mk("fq5p5", H, n, si_a) for n in (Q, 256 // world, 256 // world, Q)]
        gu = [mk("fq4", H, F, si_f) for _ in range(2)]
        down, o = mk("fq4p5", F, H), mk("fq6", Q, H)
        for M in Ms:
            x6 = (torch.randn(M, H, device="cuda") * 2).bfloat16()
            cases = []
            L = qkvg
            aq = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], L[0][4], L[0][5], 128)
            opq = packed(L[0], x6)
            cases.append(("q|k|v|gate", H, sum(l[0].shape[1] * 16 for l in L),
                          lambda: X.linear_n(*aq, [x6] * 4, 1, False, opq),
                          lambda it: X.bench_op(*aq, x6, False, opq, it)))
            L = gu
            ag = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], L[0][4], L[0][5], 128)
            opg = packed(L[0], x6)
            cases.append(("gate|up", H, 2 * F, lambda: X.glu(*ag, x6, opg, 0),
                          lambda it: X.glu(*ag, x6, opg, it)[1].item()))
            if mode != "diag" and M == 2048:
                cases.append(("gu fp32", H, 2 * F, lambda: X.linear_n(*ag, [x6, x6], 1, True, opg), None))
            for name, L, K in (("down", down, F), ("o", o, Q)):
                x = (torch.randn(M, K, device="cuda") * 2).bfloat16()
                cases.append((name, K, H, lambda L=L, x=x: [X.linear(*L, 128, x, 1, None, 1, True, 0)],
                              lambda it, L=L, x=x: X.bench(*L, 128, x, 1, 1, it)))
            X.dcache_clear()
            for name, K, N, run, tm in cases:
                run_arms(name, K, N, M, run, tm, f"TP{world}")
            del cases, x6, opq, opg
            X.dcache_clear()
            torch.cuda.empty_cache()
        if mode != "diag" and world == 2:  # force 11 at M 200: rows past M, any M through the cache
            X.force(11)
            M = 200
            x6 = (torch.randn(M, H, device="cuda") * 2).bfloat16()
            opg = packed(gu[0], x6)
            ag = ([l[0] for l in gu], [l[1] for l in gu], [l[2] for l in gu], [l[3] for l in gu], gu[0][4], gu[0][5], 128)
            h1 = mk("fq6", 2048, 1040, ro=1)
            x2 = (torch.randn(M, 2048, device="cuda") * 2).bfloat16()
            xd = (torch.randn(M, F, device="cuda") * 2).bfloat16()
            for name, run in (("glu f11", lambda: X.glu(*ag, x6, opg, 0)),
                              ("down f11", lambda: [X.linear(*down, 128, xd, 1, None, 1, True, 0)]),
                              ("ro1 bf16", lambda: [X.linear(*h1, 1, x2, 1, None, 1, True, 0)]),
                              ("ro1 fp32", lambda: [X.linear(*h1, 1, x2, 0, None, 1, True, 0)])):
                X.dcache_clear()
                run_arms(name, 0, 0, M, run, None, "f11")
            X.force(0)
            del x6, opg, x2, xd, h1
        del qkvg, gu, down, o
        X.dcache_clear()
        torch.cuda.empty_cache()
    if mode != "diag":  # Mistral 5 Flash's prompt calls (its form: a8_xr off)
        X.set_a8_xr(False)
        sig = (torch.randint(0, 2, (5632,), device="cuda") * 2 - 1).half()
        gdp = [mk("fq5", 5632, n, sig) for n in (2560, 7680, 3840, 1280)]
        qkv = [mk("fq5", 5632, n, sig) for n in (8192, 256, 256)]
        w1, w2 = mk("fq5", 5632, 11264), mk("fq5", 11264, 5632)
        for M in (2048, 8192):
            x = (torch.randn(M, 5632, device="cuda") * 2).bfloat16()
            xw = (torch.randn(M, 11264, device="cuda") * 2).bfloat16()
            x4 = (torch.randn(M, 5632, device="cuda") * 4).bfloat16()
            cases = []
            for name, L in (("gdp.in", gdp), ("dsa.qkv", qkv)):
                a_ = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], L[0][4], L[0][5], 128)
                cases.append((name, 5632, sum(l[0].shape[1] * 16 for l in L),
                              lambda a_=a_, n=len(L): X.linear_n(*a_, [x] * n, 1, False),
                              lambda it, a_=a_, n=len(L): X.bench_n(*a_[:4], n, *a_[4:], x, True, 1, it)))
            cases.append(("w1 relu2c", 5632, 11264, lambda: X.relu2c(*w1, 128, x4, 16.0, 0),
                          lambda it: X.relu2c(*w1, 128, x4, 16.0, it)[1].item()))
            cases.append(("dense.w2", 11264, 5632, lambda: [X.linear(*w2, 128, xw, 1, None, 1, True, 0)],
                          lambda it: X.bench(*w2, 128, xw, 1, 1, it)))
            X.dcache_clear()
            for name, K, N, run, tm in cases:
                run_arms(name, K, N, M, run, tm, "m5f", profv=())
            del cases, x, xw, x4
            X.dcache_clear()
            torch.cuda.empty_cache()
        X.set_a8_xr(True)
    X.set_pf8(False, False)
    X.set_pf8n(False)
    X.set_model(True, False)


def relu2c_test(X, bad):
    """P1413 fitq_linear_relu2c at Mistral 5 Flash's TP2 A8 prompt calls (a8_xr off, P1410 on): shared w1 (fq5 5632 →
    3584) and dense w1 (fq5 5632 → 11264) at M 2048 (a lane) / 8192 — y == the bf16 fitq_linear call then the reference
    relu2c (Flash's glue k_relu2c, copied; c 16) over its output, bit for bit, incl. values past the clamp (x · 4); ms a
    call of the fused GEMM vs the GEMM + that pass (cache warm)"""
    X.set_model(True, True)
    X.set_a8_xr(False)
    X.set_pf8n(True)
    X.dcache(480 << 20)
    for name, N in (("sh.w1", 3584), ("dense.w1", 11264)):
        cv, W, c, unit, wide = CODES["fq5"]
        st = torch.randint(-2**31, 2**31 - 1, (5632 // 16, N // 16, W), dtype=torch.int32, device="cuda")
        sr = torch.rand(N, device="cuda") * 0.02 + 0.005
        si = (torch.randint(0, 2, (5632,), device="cuda") * 2 - 1).half()
        so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half()
        L = (st, sr, si, so, cv, unit)
        for M in (2048, 8192):
            x = (torch.randn(M, 5632, device="cuda") * 4).bfloat16()
            X.dcache_clear()
            h = X.linear(*L, 128, x, 1, None, 1, True, 0)
            yref = X.relu2c_ref(h, 16.0, 0)[0]
            X.dcache_clear()
            yf = X.relu2c(*L, 128, x, 16.0, 0)
            same = len(yf) == 1 and torch.equal(yf[0], yref)
            if not same:
                bad.append(f"P1413 {name} M {M}: y {'not taken' if not yf else 'DIFFERS'}")
            it = max(3, int(40 * 2048 / M))
            tg = X.bench(*L, 128, x, 1, 1, it)
            tr = X.relu2c_ref(h, 16.0, it)[1].item()
            tf = X.relu2c(*L, 128, x, 16.0, it)[1].item() if yf else float("nan")
            fl = 2 * M * 5632 * N / 206e12 * 1e3
            clamp = float((h.float().abs() * (1 / 16) > 1).float().mean())
            print(f"relu2c {name:8s} 5632→{N:5d} M {M:4d}: y {'== (bits)' if same else 'DIFFERS'} · GEMM {tg:7.4f} + pass "
                  f"{tr:7.4f} = {tg + tr:7.4f} ({(tg + tr) / fl:.2f}×) → fused {tf:7.4f} ms ({tf / fl:.2f}×)  floor "
                  f"{fl:7.4f} · |h| > c: {100 * clamp:.1f} %", flush=True)
            del x, h, yref, yf
        del L, st
        torch.cuda.empty_cache()
    X.set_pf8n(False)
    X.set_model(True, False)


def glu_test(X, bad):
    """P1412 fitq_glu_n at Muse Glimmer's TP2 gate ‖ up (6656 → 9984 × 2, a given packed A8 operand as after the
    boundary): fq4 at M 2048 / 8192, fq4p5 at M 2048 — the fp32 halves of fitq_linear_n P1410 on == off (gemm8r_k<false>
    == gemm8c_k: the member path's bits after the template), y == the reference SwiGLU (Glimmer's glue swiglu_f32,
    copied) of those halves (bit); fq4: ms a call of the fused pair vs the fp32 pair + that SwiGLU kernel (cache warm).
    Then the decode cache's cost at the lane's M 2048: gate (fq4 6656 → 9984) and down (fq4p5 9984 → 6656) bf16 calls
    warm vs cold (decoded every call)"""
    X.set_model(True, True)
    X.dcache(480 << 20)

    def mk(code, K, N, si=None):
        cv, W, c, unit, wide = CODES[code]
        st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
        sr = torch.rand(N, device="cuda") * 0.02 + 0.005
        si = si if si is not None else (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
        so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half()
        return st, sr, si, so, cv, unit

    def packed(L, x):  # the boundary's operand form (glim's)
        M, K = x.shape
        a8_, s8_, S8_ = X.quant8(L[0], L[1], L[2], L[3], L[4], L[5], 128, x)
        nkb = K // 128
        opb = torch.zeros(M, 2 * K, dtype=torch.uint8, device="cuda")
        opb[:, :K] = a8_.view(torch.uint8)
        opb[:, K:K + 4 * nkb] = s8_.contiguous().view(torch.uint8).reshape(M, 4 * nkb)
        opb[:, K + 4 * nkb:K + 4 * nkb + 4] = S8_.contiguous().view(torch.uint8).reshape(M, 4)
        return opb

    for code, Ms in (("fq4", (2048, 8192)), ("fq4p5", (2048,))):
        si = (torch.randint(0, 2, (6656,), device="cuda") * 2 - 1).half()
        L = [mk(code, 6656, 9984, si) for _ in range(2)]
        args = ([l[0] for l in L], [l[1] for l in L], [l[2] for l in L], [l[3] for l in L], L[0][4], L[0][5], 128)
        for M in Ms:
            x6 = (torch.randn(M, 6656, device="cuda") * 2).bfloat16()
            op = packed(L[0], x6)
            halves = []
            for on in (False, True):
                X.set_pf8n(on)
                X.dcache_clear()
                halves.append(X.linear_n(*args, [x6, x6], 1, True, op))
            g, u = halves[1]
            if not (len(halves[0]) == 2 and all(torch.equal(p, q) for p, q in zip(halves[0], halves[1]))):
                bad.append(f"P1410 {code} gate|up M {M}: fp32 halves off != on")
            yref = X.swiglu_ref(g, u, 0)[0]
            X.dcache_clear()
            yg = X.glu(*args, x6, op, 0)
            same = len(yg) == 1 and torch.equal(yg[0], yref)
            if not same:
                bad.append(f"P1412 {code} M {M}: y {'not taken' if not yg else 'DIFFERS'}")
            line = f"glu {code} gate|up 6656→2×9984 M {M:4d}: y {'== (bits)' if same else 'DIFFERS'}"
            if code == "fq4":
                it = max(3, int(40 * 2048 / M))
                tg = X.bench_op(*args, x6, True, op, it)
                ts = X.swiglu_ref(g, u, it)[1].item()
                tf = X.glu(*args, x6, op, it)[1].item()
                fl = 2 * M * 6656 * 19968 / 206e12 * 1e3
                line += (f" · fp32 pair {tg:7.4f} + swiglu {ts:7.4f} = {tg + ts:7.4f} ({(tg + ts) / fl:.2f}×) → fused "
                         f"{tf:7.4f} ms ({tf / fl:.2f}×)  floor {fl:7.4f}")
            print(line, flush=True)
            del x6, op, g, u, yref, yg, halves
        del L
        torch.cuda.empty_cache()
    for name, code, K, N in (("gate", "fq4", 6656, 9984), ("down", "fq4p5", 9984, 6656)):
        L = mk(code, K, N)
        x = (torch.randn(2048, K, device="cuda") * 2).bfloat16()
        X.dcache_clear()
        w = X.bench(*L, 128, x, 1, 1, 40)
        c = X.bench_cold(*L, 128, x, 1, 1, 20)
        print(f"dcache {name} {code} {K}→{N} M 2048: warm {w:7.4f} · cold {c:7.4f} ms → decode {c - w:7.4f} ms "
              f"({(c - w) / (K * N / 1e6) * 1e3:.2f} µs / M weights)", flush=True)
    X.set_pf8n(False)
    X.set_model(True, False)


def bench(X, F2, gen, codes=()):
    """ms a call, once each, at Flash's TP2 shapes (rank's slices) vs floors — or, codes named, at Muse Glimmer's TP2
    gate / up rank shape (6656 → 9984) for each"""
    cases = [("fq5", 5632, 7680, 128), ("fq5", 7680, 5632, 128), ("fq6", 5632, 131072, 1), ("fq3p5", 1536, 3584, 128)]
    if codes:
        cases = [(c, 6656, 9984, 128) for c in codes]
    for code, K, N, ro in cases:
        L = Lin.__new__(Lin)
        L.code, L.K, L.N, L.rot_out = code, K, N, ro
        L.cv, W, L.c, L.unit, L.wide = CODES[code]
        L.st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
        L.sr = torch.rand(N, device="cuda") * 0.02 + 0.005
        L.si = (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
        L.so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half() if ro > 1 else torch.empty(0, dtype=torch.half,
                                                                                                    device="cuda")
        wb = K * N * W * 4 / 256 + N * 4
        for a8 in (False, True):
            X.set_model(True, a8)
            for M in (4, 16, 4096):
                if M == 4096 and N > 16384:
                    continue
                x = torch.randn(M, K, device="cuda").bfloat16()
                ms = X.bench(*L.args(), x, 1, 0 if M <= 64 else 1, 20 if M <= 64 else 5)
                fl = wb / 237e9 * 1e3 if M <= 64 else 2 * M * K * N / (206e12 if a8 else 103e12) * 1e3
                print(f"time {code} {K}→{N} {'A8 ' if a8 else 'A16'} M {M:4d}: {ms:8.4f} ms  floor {fl:8.4f} ms  "
                      f"({ms / fl:.2f}×)")
        del L
        torch.cuda.empty_cache()


def bench_pf(X, gen):
    """prompt-chunk ms (fitqp): the A8 prefill GEMM at Flash's shapes and the prefill lanes' row counts (P260: 4 lanes
    of 2048 rows, the SP ops 1024 a rank); the GDP input's four (one σ_in) at M 2048 / 8192 as one fitq_linear_n —
    weights from DRAM (groups past L2 in turn)"""
    def mk(code, K, N, ro, si=None):
        cv, W, c, unit, wide = CODES[code]
        st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
        sr = torch.rand(N, device="cuda") * 0.02 + 0.005
        si = si if si is not None else (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).half()
        so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half() if ro > 1 else torch.empty(0, dtype=torch.half,
                                                                                                    device="cuda")
        return st, sr, si, so, cv, unit, ro
    X.set_model(True, True)
    for name, code, K, N, M in (("wk", "fq5", 5632, 7680, 4096), ("gdp.wo lane", "fq5", 1280, 5632, 2048),
                                ("sh.w1 lane", "fq5", 5632, 3584, 2048), ("moe.down SP", "fq5", 5632, 1536, 1024),
                                ("dsa.iq lane", "fq6", 5632, 1024, 2048)):
        L = mk(code, K, N, 128)
        x = torch.randn(M, K, device="cuda").bfloat16()
        warm = X.bench(*L, x, 1, 1, 10)  # (M ≥ 1024: the cache — decoded at the warm-up calls, then read)
        X.dcache(0)
        nocache = X.bench(*L, x, 1, 1, 10)  # (round 1's gemm8w_k)
        X.dcache(160 << 20)
        cold = X.bench_cold(*L, x, 1, 1, 5)  # (the cache dropped before each call: decode + GEMM)
        fl = 2 * M * K * N / 206e12 * 1e3
        print(f"time A8 {name} {code} {K}→{N} M {M}: cache hit {warm:7.4f} · cold {cold:7.4f} · no cache {nocache:7.4f} ms  "
              f"floor {fl:7.4f}  ({warm / fl:.2f}× · 4-lane mean {(cold + 3 * warm) / 4 / fl:.2f}× ← {nocache / fl:.2f}×)")
        del L
    G = 2
    grp = []
    for _ in range(G):
        si = (torch.randint(0, 2, (5632,), device="cuda") * 2 - 1).half()
        grp += [mk("fq5", 5632, n, 128, si) for n in (2560, 7680, 3840, 1280)]
    for M in (2048, 8192):
        x = torch.randn(M, 5632, device="cuda").bfloat16()
        fl = 2 * M * 5632 * 15360 / 206e12 * 1e3
        args = ([g[0] for g in grp], [g[1] for g in grp], [g[2] for g in grp], [g[3] for g in grp], 4, grp[0][4],
                grp[0][5], 128, x, True, 1)
        X.dcache(200 << 20)  # (both groups' fragments fit: 2 × 86.5 MB)
        warm = X.bench_n(*args, 4 * G)  # (each group's four decoded once at the warm-up, then read)
        X.dcache(0)
        nocache = X.bench_n(*args, 2 * G)
        X.dcache(160 << 20)
        print(f"time A8 GDP input 5632→15360 M {M}: cache hit {warm:8.3f} · no cache {nocache:8.3f} ms  floor {fl:8.3f} "
              f"ms  ({warm / fl:.2f}× ← {nocache / fl:.2f}×)")
    X.set_model(True, False)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
