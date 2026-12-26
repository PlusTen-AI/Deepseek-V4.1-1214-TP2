#!/usr/bin/env python3
"""test_int4lib.py — the INT4 g128 W4A8 library (kernels/expert/fmt_int4_a8.cuh: routed experts at Hy4.1-flash's TP2 rank
shape — latent 1536, intermediate 768 a rank; kernels/gemm/gemm_i4.cuh: the dense form) and the UE8M0 load re-rounding
(kernels/gemm/gemm_e8rq.h), in any engine's tree (tests/bind/int4lib*.{cpp,cu}; no checkpoint: random codes). The
reference is the official arithmetic (fmt_int4_a8.cuh head: vLLM c5b74da + Humming 0.1.21.post1) written in torch; its
one hardware primitive, rcp.approx.ftz (the fast-math 1 / s of the activation scale), comes from the binding.
  python3 engine/tests/test_int4lib.py [--build] [--no-time] [--cases q,x,r,d,e,t]
  q  activation quantizer == torch, bitwise (e4m3 bytes and the fp32 scale): bf16 rows (K 1536: gate/up input) and fp32
     rows (K 768: the down input) with planted rows — zero, bf16-tiny, amax 448 · 2^3 exactly, 448, ±1e30, fp32
     subnormals
  x  experts on exact data (activation codes {0, ±0.5 … ±4}, every INT4 code, scales of 3 significant bits: every sum
     exact in fp32, so the bits are the official chain's whatever the order): decode (32 rows × top 16 of 64 experts:
     up to 15 rows an expert, several n8 tiles) and prefill (600 rows: partial and full 64-row tiles) == torch, bitwise
     — gate/up (bf16 gate ‖ up) and down; then random data (the quantizer's own rows, realistic scales): decode ==
     prefill and == the row-major reference chain (k_ref: the operands built from the stored codes, no packing),
     bitwise, and |y − ref| ≤ ulp_bf16 + 2^-15 · Σ|x·w| (ref: fp32 of the dequantized operands, TF32 off)
  d  dense form (n 512 × k 3072, n 256 × k 128): exact data == torch, bitwise, every epilogue (bf16, fp32, fp32 add), dec
     at M 1 / 5 / 32 / 128 and prefill at M 200 / 1000; random data dec M 128 == prefill M 128, bitwise
  e  UE8M0 re-rounding (host) == vLLM's requant_weight_ue8m0_inplace in torch (dequant_block_fp8 + per_block_cast_to_fp8,
     fp8_utils.py:1629 / deep_gemm.py:1162, eager), bitwise (e4m3 bytes and scales): 300 × 512 (a partial block row),
     random bf16 block scales with planted ones (a power of two, one bf16 step above one, tiny: the 1e-4 clamp, a zero
     block)
  t  ms (--no-time: none), 512 experts (934 MB a rank, cold): decode 32 rows (c4 × (1 + 7 drafts)) × top 16, gate/up and
     down, beside the byte floor (the used experts' bytes ÷ 237.6 GB/s); prefill 8192 rows × top 16, gate/up and down,
     beside the FLOP floor (÷ 206 TFLOPS, GB10's measured FP8 mma.sync peak)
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
ap.add_argument("--cases", default="q,x,d,e,t")
a = ap.parse_args()
L = ext.load("int4lib", ["tests/bind/int4lib_k.cu"], log="/tmp/build-int4lib.log")
if a.build:
    print("[i4] built")
    sys.exit(0)
CASES = set(a.cases.split(","))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
H, I, EB, UB, DB = (L.shape(i) for i in range(5))
G_UP, G_DN = H // 128, I // 128
E4 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(dev)  # e4m3 byte → value
BAD = []


def ok(name, cond, detail=""):
    print(f"[i4] {name}: {'ok' if cond else 'FAIL'}{' · ' + detail if detail else ''}", flush=True)
    if not cond:
        BAD.append(name)


def bits16(t):
    return t.contiguous().view(torch.int16)


def bits32(t):
    return t.contiguous().view(torch.int32)


def unpack(c):  # codes uint8 [..., N, K/2] (low nibble = even k, offset binary) → q int16 [..., N, K]
    lo = (c & 15).to(torch.int16) - 8
    hi = (c >> 4).to(torch.int16) - 8
    return torch.stack([lo, hi], -1).reshape(*c.shape[:-1], c.shape[-1] * 2)


def bf(s16):
    return s16.view(torch.bfloat16).float()


def e4bytes(v):
    return v.to(torch.float8_e4m3fn).view(torch.uint8)


g = torch.Generator(device=dev).manual_seed(20261225)


def rint(lo, hi, shape):
    return torch.randint(lo, hi, shape, generator=g, device=dev)


def rand(*shape):
    return torch.rand(*shape, generator=g, device=dev)


def randn(*shape):
    return torch.randn(*shape, generator=g, device=dev)


def exact_scales(shape):  # m · 2^e, m in {1, 1.25, 1.5, 1.75}, e in −10 … −8 (3 significant bits) as bf16 bits
    m = 1 + 0.25 * rint(0, 4, shape).float()
    return bits16((m * torch.exp2(rint(-10, -7, shape).float())).to(torch.bfloat16))


EXACT_A = torch.tensor([0, 0.5, -0.5, 1, -1, 1.5, -1.5, 2, -2, 3, -3, 4, -4], device=dev)


def exact_rows(R, K):  # e4m3 bytes of values in EXACT_A, token scales arbitrary fp32
    return e4bytes(EXACT_A[rint(0, len(EXACT_A), (R, K))]), (rand(R) * 0.05 + 1e-3).float()


def real_scales(shape):  # checkpoint-like bf16 scales (any mantissa)
    return bits16((randn(*shape).abs() * 2e-3 + 1e-4).to(torch.bfloat16))


def plan(ids):  # ids int [rows, top] → the grouped plan (pairs by expert) and its 64-pair tiles
    rows, top = ids.shape
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    ex, cnt = torch.unique_consecutive(flat[order], return_counts=True)
    off = torch.cumsum(cnt, 0) - cnt
    ts, tp = [], []
    for s, (o, c) in enumerate(zip(off.tolist(), cnt.tolist())):
        for p0 in range(o, o + c, 64):
            ts.append(s)
            tp.append(p0)
    i32 = lambda x: torch.as_tensor(x, device=dev, dtype=torch.int32)  # noqa: E731
    return dict(e=i32(ex), off=i32(off), cnt=i32(cnt), prow=i32(order // top), ts=i32(ts), tp=i32(tp), P=rows * top)


def route(rows, top, E):
    return torch.argsort(rand(rows, E), dim=1)[:, :top]


def run_dec(gu, W, pl, xq, xs, y):
    L.dec(gu, W, pl["e"], pl["off"], pl["cnt"], pl["prow"], xq, xs, y)


def run_pf(gu, W, pl, xq, xs, y):
    L.pf(gu, W, pl["e"], pl["off"], pl["cnt"], pl["prow"], pl["ts"], pl["tp"], xq, xs, y)


class Experts:
    def __init__(self, E, exact):
        sc = exact_scales if exact else real_scales
        self.gw, self.uw = rint(0, 256, (E, I, H // 2)).to(torch.uint8), rint(0, 256, (E, I, H // 2)).to(torch.uint8)
        self.dw = rint(0, 256, (E, H, I // 2)).to(torch.uint8)
        self.gs, self.us, self.ds = sc((E, I, G_UP)), sc((E, I, G_UP)), sc((E, H, G_DN))
        self.W = L.pack_experts(self.gw, self.gs, self.uw, self.us, self.dw, self.ds)

    def mat(self, e, gu):  # the matrix of expert e as stored: codes [N, K/2], scales [N, G] (gate/up: gate ‖ up rows)
        if gu:
            return torch.cat([self.gw[e], self.uw[e]]), torch.cat([self.gs[e], self.us[e]])
        return self.dw[e], self.ds[e]


def ref_moe(X, gu, pl, xq, xs, fp64=False):  # torch: per pair p the official chain (exact data: any order)
    P = pl["P"]
    N, K = (2 * I, H) if gu else (H, I)
    y = torch.empty(P, N, device=dev, dtype=torch.float64 if fp64 else torch.bfloat16)
    mag = torch.empty(P, N, device=dev, dtype=torch.float64) if fp64 else None
    xf = E4[xq.long()]
    for s, (e, o, c) in enumerate(zip(pl["e"].tolist(), pl["off"].tolist(), pl["cnt"].tolist())):
        rows = pl["prow"][o:o + c].long() if gu else torch.arange(o, o + c, device=dev)
        w, sw = X.mat(e, gu)
        wq, sw = unpack(w).float(), bf(sw)
        xr, sa = xf[rows], xs[rows]
        if fp64:  # (fp32 without TF32: its error ~2^-24 · Σ|x·w| · √K, far below the bound's 2^-15 · Σ|x·w|)
            wd = (wq.view(N, K // 128, 128) * sw[:, :, None]).view(N, K)
            y[o:o + c] = ((xr @ wd.T) * sa[:, None]).double()
            mag[o:o + c] = ((xr.abs() @ wd.abs().T) * sa[:, None]).double()
        else:
            st = torch.einsum("pgk,ngk->png", xr.view(c, K // 128, 128), wq.view(N, K // 128, 128))
            acc = (st * sw[None]).sum(-1)
            y[o:o + c] = (acc * sa[:, None]).to(torch.bfloat16)
    return (y, mag) if fp64 else y


# ---- q: the activation quantizer -------------------------------------------------------------------------------------
INV448 = torch.tensor(1 / 448, dtype=torch.float32, device=dev)
assert bits32(INV448).item() == 0x3B124925


def ref_act(x):
    xf = x.float()
    s = torch.clamp_min(xf.abs().amax(1) * INV448, 1e-30)
    m = L.rcp_approx(s.contiguous())
    return e4bytes(xf * m[:, None]), s


if "q" in CASES:
    for dt, K in ((torch.bfloat16, H), (torch.float32, I)):
        x = randn(64, K) * torch.exp2(rint(-12, 12, (64, 1)).float())
        x[0] = 0
        x[1] = randn(K) * 1e-38
        x[2, :] = randn(K) * 100
        x[2, 7] = 448 * 8
        x[3, :] = randn(K).clamp(-1, 1) * 400
        x[3, 9] = -448
        x[4, ::3] = 1e30
        x[4, 1::3] = -1e30
        if dt == torch.float32:
            x[5] = randn(K) * 1e-40  # fp32 subnormals
        x = x.to(dt).contiguous()
        q, s = L.act(x)
        rq, rs = ref_act(x)
        nq = int((q != rq).sum())
        ns = int((bits32(s) != bits32(rs)).sum())
        ok(f"q act {str(dt)[6:]} K {K}", nq == 0 and ns == 0, f"{nq} code bytes / {ns} scales differ of {q.numel()} / 64")

# ---- x: the experts --------------------------------------------------------------------------------------------------
if "x" in CASES:
    X = Experts(64, exact=True)
    for name, rows in (("decode", 32), ("prefill", 600)):
        pl = plan(route(rows, 16, 64))
        P = pl["P"]
        xq, xs = exact_rows(rows, H)
        hq, hs = exact_rows(P, I)
        for gu, (aq, as_) in ((True, (xq, xs)), (False, (hq, hs))):
            y = torch.full((P, 2 * I if gu else H), float("nan"), device=dev, dtype=torch.bfloat16)
            (run_dec if name == "decode" else run_pf)(gu, X.W, pl, aq, as_, y)
            r = ref_moe(X, gu, pl, aq, as_)
            nd = int((bits16(y) != bits16(r)).sum())
            ok(f"x exact {name} {'gate/up' if gu else 'down'} (P {P}, {len(pl['e'])} experts, max {int(pl['cnt'].max())} "
               f"rows)", nd == 0, f"{nd} of {y.numel()} differ")
    del X
    X = Experts(64, exact=False)
    rows = 300
    pl = plan(route(rows, 16, 64))
    P = pl["P"]
    xq, xs = L.act(randn(rows, H).to(torch.bfloat16))
    hq, hs = L.act((randn(P, I) * 0.3).to(torch.bfloat16))
    for gu, (aq, as_) in ((True, (xq, xs)), (False, (hq, hs))):
        tag = "gate/up" if gu else "down"
        N = 2 * I if gu else H
        yd = torch.full((P, N), float("nan"), device=dev, dtype=torch.bfloat16)
        yp = yd.clone()
        run_dec(gu, X.W, pl, aq, as_, yd)
        run_pf(gu, X.W, pl, aq, as_, yp)
        nd = int((bits16(yd) != bits16(yp)).sum())
        ok(f"x random {tag} decode == prefill (P {P})", nd == 0, f"{nd} of {yd.numel()} differ")
        nr, nt = 0, 0
        for s in range(0, len(pl["e"]), 9):  # every 9th expert through the row-major chain
            e, o, c = int(pl["e"][s]), int(pl["off"][s]), int(pl["cnt"][s])
            w, sw = X.mat(e, gu)
            rws = pl["prow"][o:o + c].long() if gu else torch.arange(o, o + c, device=dev)
            yr = L.ref(aq[rws].contiguous(), as_[rws].contiguous(), w.contiguous(), sw.contiguous()).to(torch.bfloat16)
            nr += int((bits16(yr) != bits16(yd[o:o + c])).sum())
            nt += yr.numel()
        ok(f"x random {tag} decode == row-major chain", nr == 0, f"{nr} of {nt} differ")
        r64, mag = ref_moe(X, gu, pl, aq, as_, fp64=True)
        ulp = torch.exp2(torch.floor(torch.log2(r64.abs().clamp_min(1e-30))) - 7)
        ratio = float(((yd.double() - r64).abs() / (ulp + mag * 2.0 ** -15)).max())
        ok(f"x random {tag} vs fp32 reference", ratio <= 1, f"max |y − ref| / (ulp_bf16 + 2^-15 Σ|x·w|) = {ratio:.3f}")
    del X

# ---- d: the dense form -----------------------------------------------------------------------------------------------
if "d" in CASES:
    for n, k in ((512, 3072), (256, 128)):
        w = rint(0, 256, (n, k // 2)).to(torch.uint8)
        sw = exact_scales((n, k // 128))
        h = L.dense_make(w, sw)
        wq, swf = unpack(w).float(), bf(sw)
        for kind, Ms in ((0, (1, 5, 32, 128)), (1, (200, 1000))):
            for M in Ms:
                xq, xs = exact_rows(M, k)
                st = torch.einsum("pgk,ngk->png", E4[xq.long()].view(M, k // 128, 128), wq.view(n, k // 128, 128))
                v = ((st * swf[None]).sum(-1)) * xs[:, None]  # fp32: acc exact, one rounding
                bad = []
                for epi in (0, 1, 2):
                    if epi == 0:
                        y = torch.full((M, n), float("nan"), device=dev, dtype=torch.bfloat16)
                        r = v.to(torch.bfloat16)
                    elif epi == 1:
                        y = torch.full((M, n), float("nan"), device=dev)
                        r = v
                    else:
                        y0 = randn(M, n)
                        y = y0.clone()
                        r = y0 + v
                    L.dense_gemm(kind, h, xq, xs, M, y, epi)
                    nd = int(((bits16(y) != bits16(r)) if epi == 0 else (bits32(y) != bits32(r))).sum())
                    if nd:
                        bad.append(f"epi {epi}: {nd}")
                ok(f"d exact {n}×{k} {'dec' if kind == 0 else 'prefill'} M {M}", not bad, "; ".join(bad))
        wr = rint(0, 256, (n, k // 2)).to(torch.uint8)
        hr = L.dense_make(wr, real_scales((n, k // 128)))
        xq, xs = L.act(randn(128, k).to(torch.bfloat16))
        yd = torch.empty(128, n, device=dev)
        yp = torch.empty(128, n, device=dev)
        L.dense_gemm(0, hr, xq, xs, 128, yd, 1)
        L.dense_gemm(1, hr, xq, xs, 128, yp, 1)
        nd = int((bits32(yd) != bits32(yp)).sum())
        ok(f"d random {n}×{k} dec M 128 == prefill M 128", nd == 0, f"{nd} differ")
        L.dense_free(h)
        L.dense_free(hr)

# ---- e: the UE8M0 load re-rounding -----------------------------------------------------------------------------------
if "e" in CASES:
    def dequant_block_fp8(weight, scale_inv, block_size, out_dtype=torch.float32):  # vLLM fp8_utils.py:1629-1645
        n, k = weight.shape[-2:]
        bn, bk = block_size
        scale = scale_inv.to(torch.float32)
        scale = scale.repeat_interleave(bn, dim=-2)[..., :n, :]
        scale = scale.repeat_interleave(bk, dim=-1)[..., :k]
        return (weight.to(torch.float32) * scale).to(out_dtype)

    def per_block_cast_to_fp8(x, block_size, use_ue8m0=False):  # vllm/utils/deep_gemm.py:1162-1181 (eager)
        def _align(x, y):
            return (x + y - 1) // y * y

        def _ceil_to_ue8m0(x):
            return torch.pow(2.0, torch.ceil(torch.log2(x.abs())))

        m, n = x.shape
        block_m, block_n = block_size
        x_padded = torch.zeros((_align(m, block_m), _align(n, block_n)), dtype=x.dtype, device=x.device)
        x_padded[:m, :n] = x
        x_view = x_padded.view(-1, block_m, x_padded.size(1) // block_n, block_n)
        x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        sf = x_amax / fp8_max
        sf = _ceil_to_ue8m0(sf) if use_ue8m0 else sf
        x_scaled = (x_view * (1.0 / sf)).to(torch.float8_e4m3fn)
        return x_scaled.view_as(x_padded)[:m, :n].contiguous(), sf.view(x_view.size(0), x_view.size(2))

    n, k = 300, 512
    w = rint(0, 254, (n, k)).to(torch.uint8)
    w[(w & 0x7F) == 0x7F] = 0x7E  # no NaN codes
    w[128:256, 256:384] = 0  # a zero block: amax clamps to 1e-4
    s = (randn(3, 4).abs() * 0.01 + 1e-5).to(torch.bfloat16)
    s[0, 0] = 2.0 ** -7  # a power of two
    s[0, 1] = 2.0 ** -7 * (1 + 2.0 ** -7)  # one bf16 step above
    s[2, 3] = 1e-9  # the clamp
    wq = w.view(torch.float8_e4m3fn)
    rq, rs = per_block_cast_to_fp8(dequant_block_fp8(wq, s, [128, 128]), [128, 128], use_ue8m0=True)
    q, so = L.e8rq(w.cpu(), s.float().cpu())
    nq = int((q.to(dev) != rq.view(torch.uint8)).sum())
    ns = int((bits32(so.to(dev)) != bits32(rs.float())).sum())
    ok("e UE8M0 re-rounding == vLLM requant_weight_ue8m0_inplace", nq == 0 and ns == 0,
       f"{nq} of {q.numel()} bytes, {ns} of {so.numel()} scales differ")

# ---- t: ms -----------------------------------------------------------------------------------------------------------
if "t" in CASES and not a.no_time:
    X = Experts(512, exact=False)
    del X.gw, X.uw, X.dw  # (the packed copy only)
    torch.cuda.empty_cache()

    def ms(fn, iters):
        fn()
        torch.cuda.synchronize()
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0.record()
        for _ in range(iters):
            fn()
        t1.record()
        torch.cuda.synchronize()
        return t0.elapsed_time(t1) / iters

    BW, FP8 = 237.6e9, 206e12
    pl = plan(route(32, 16, 512))
    P, ns = pl["P"], len(pl["e"])
    xq, xs = L.act(randn(32, H).to(torch.bfloat16))
    hq, hs = L.act((randn(P, I) * 0.3).to(torch.bfloat16))
    ygu = torch.empty(P, 2 * I, device=dev, dtype=torch.bfloat16)
    ydn = torch.empty(P, H, device=dev, dtype=torch.bfloat16)
    tu = ms(lambda: run_dec(True, X.W, pl, xq, xs, ygu), 50)
    td = ms(lambda: run_dec(False, X.W, pl, hq, hs, ydn), 50)
    fu, fd = ns * UB / BW * 1e3, ns * DB / BW * 1e3
    print(f"[i4] t decode 32 rows × top 16 ({ns} experts used): gate/up {tu:.3f} ms (byte floor {fu:.3f}, ×{tu / fu:.2f}) · "
          f"down {td:.3f} ms (floor {fd:.3f}, ×{td / fd:.2f}) · both {tu + td:.3f} ms (×{(tu + td) / (fu + fd):.2f})",
          flush=True)
    pl = plan(route(8192, 16, 512))
    P, ns = pl["P"], len(pl["e"])
    xq, xs = L.act(randn(8192, H).to(torch.bfloat16))
    hq, hs = L.act((randn(P, I) * 0.3).to(torch.bfloat16))
    ygu = torch.empty(P, 2 * I, device=dev, dtype=torch.bfloat16)
    ydn = torch.empty(P, H, device=dev, dtype=torch.bfloat16)
    tu = ms(lambda: run_pf(True, X.W, pl, xq, xs, ygu), 10)
    td = ms(lambda: run_pf(False, X.W, pl, hq, hs, ydn), 10)
    cu_, cd_ = 2 * P * 2 * I * H / FP8 * 1e3, 2 * P * H * I / FP8 * 1e3
    bu = (ns * UB + 8192 * (H + 4) + P * 2 * I * 2) / BW * 1e3
    bd = (ns * DB + P * (I + 4) + P * H * 2) / BW * 1e3
    print(f"[i4] t prefill 8192 rows × top 16 ({len(pl['ts'])} tiles): gate/up {tu:.3f} ms (FLOP floor {cu_:.3f}, "
          f"×{tu / cu_:.2f}; bytes {bu:.3f}) · down {td:.3f} ms (FLOP floor {cd_:.3f}, ×{td / cd_:.2f}; bytes {bd:.3f}) · "
          f"both {tu + td:.3f} ms (×{(tu + td) / (cu_ + cd_):.2f} of the FLOP floor)", flush=True)

print(f"[i4] {'FAIL: ' + ', '.join(BAD) if BAD else 'all ok'}")
sys.exit(1 if BAD else 0)
