#!/usr/bin/env python3
"""test_fitqd.py — the FITQ 2.0 dense library (kernels/fitq, fitq_dense.h) on one GPU, synthetic linears (random words
are valid tiles; random s_row, signs; the pack's units), against an independent decoder (fitq2.py decode_q):
  q − c     fitq_reconstruct == decode_q − c (bit), every code
  A16       the decode kernel (M 1 / 4 / 16 / 40, with and without a workspace) and the GEMM (forced at those M, and at
            M 200): every row bit-equal across kernels, M and workspace; bf16 / acc / ldy forms = the fp32 result's;
            vs an fp64 reference of the dequantized matrix on the kernels' xh: max |Δ| / max |ref| (reported)
  A8        quant8 (a, s, S) == a numpy reference on the kernels' xh (bit); y == a numpy emulation of the A8 contract
            (fitq_dense.h; exact int sums, fp32 fma chains with one rounding) — decode and GEMM kernels (bit)
  dk        FitqModel::dk's kernels (P1401: rot_n → gemm_n → fin_n; forced, both GEMM configs, no L2 prefetch, every
            output mode) at M 1 / 4 / 16 == the decode kernel's rows (bit); fitq_linear_n's members == their own calls
  --time    ms a call (cudaEvent loop) of the decode (M 4, 16) and prefill (M 4096) kernels at Flash's shapes, A16 and
            A8, against the floors (decode: bytes / 237 GB/s; prefill: FLOPs / 103 TFLOPS f16, 206 int8)
  --dk-time the decode kernel vs dk's at Flash's TP2 trunk shapes (rank slices; the GDP input and DSA q | k | v as their
            groups: separate calls vs one fitq_linear_n), M 1 / 4 / 16, weights cold (copies cycled past L2)
  node, dev container:  python3 engine/tests/test_fitqd.py --fitq2 <dir with fitq2.py> [--time]"""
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
         "fq6": (0x8C, 48, 120.0, 0.0354977548122406, True)}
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
        q = F2.decode_q(self.st.cpu().to(torch.int64).reshape(-1, W) & 0xFFFFFFFF, code)       # [tiles, 256]
        q = q.reshape(K // 16, N // 16, 16, 16).permute(0, 3, 1, 2).reshape(K, N)               # [k, n] (tile row = n)
        self.q = q.numpy().astype(np.int64)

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
    a = ap.parse_args()
    sys.path.insert(0, a.fitq2)
    import fitq2 as F2
    X = ext.load("fitqd", ["tests/bind/fitqd_k.cu"])
    X.init()
    X.dcache(160 << 20)  # the A8 prompt decode cache (force 11 below: through it at any M; the GEMM ≥ 1024 rows)
    gen = torch.Generator().manual_seed(7)
    bad = []
    shapes = [("fq3p5", 1536, 256, 128), ("fq3p5", 3072, 128, 128), ("fq5", 5632, 384, 128), ("fq6", 5632, 128, 128),
              ("fq6", 5632, 256, 1), ("fq5", 1280, 256, 128), ("fq5", 3584, 128, 128)]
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
        # ---- A8
        X.set_model(True, True)
        a8, s8, S8 = (t.cpu().numpy() for t in X.quant8(*L.args(), x))
        xb = xh.astype(np.float32).reshape(200, K // 128, 128)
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
            bad.append(f"{tag} A8: operand {e8} y {d8}")
        print(f"{tag:26s} A8 operand {'=' if not e8 else e8}  y {'= the contract (dec + GEMM)' if not d8 else d8}")
    # ---- prompt chunks of members on one x and one σ_in (fitq_linear_n, kind 1: the operand made once) == each
    # member's own call, A16 and A8 (fq5 5632 → 384 / 256 / 128, M 200)
    ms_ = [Lin(F2, "fq5", 5632, n, 128, gen) for n in (384, 256, 128)]
    X.dcache_clear()  # (new linears: as in the loop above)
    for m in ms_[1:]:
        m.si = ms_[0].si
    x = (torch.randn(200, 5632, generator=gen) * 2).bfloat16().cuda()
    dn = []
    for a8, f in ((False, 0), (True, 0), (True, 11)):
        X.set_model(True, a8)
        X.force(f)
        ys = X.linear_n([m.st for m in ms_], [m.sr for m in ms_], [m.si for m in ms_], [m.so for m in ms_],
                        ms_[0].cv, ms_[0].unit, 128, [x] * len(ms_), 1)
        if not ys:
            dn.append(f"{'A8' if a8 else 'A16'} not taken")
            continue
        X.force(0)
        for i, m in enumerate(ms_):
            own = X.linear(*m.args(), x, 1, None, 1, True, 0).cpu()
            if not torch.equal(ys[i].cpu(), own):
                dn.append(f"{'A8' if a8 else 'A16'}{' cache' if f else ''} member {i}")
    if dn:
        bad.append(f"linear_n prompt chunk: {dn}")
    print(f"linear_n prompt chunk (3 members, one x / σ_in) {'= the members own calls, A16, A8, A8 cache' if not dn else dn}")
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
        bench(X, F2, gen)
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


def bench(X, F2, gen):
    """ms a call, once each, at Flash's TP2 shapes (rank's slices) vs floors"""
    cases = [("fq5", 5632, 7680, 128), ("fq5", 7680, 5632, 128), ("fq6", 5632, 131072, 1), ("fq3p5", 1536, 3584, 128)]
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
