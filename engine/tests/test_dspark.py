#!/usr/bin/env python3
"""test_dspark.py — kernels/dspark (dspark.h) on one GPU, synthetic rows (no checkpoint): the drafter's own kernels
against torch forms of dspark.h's formulas (the same formulas tools/ref/dspark_ref.py checked against the official
model.py on the CPU), plus their determinism / batch invariance and one timing pass.
  1. rms / rms_f32 vs RMSNorm (model.py: fp32 x · rsqrt(mean x² + 1e-20), × w, bf16) — ≤ 1 bf16 ulp, counted
  2. kv rows at position 0 (RoPE = identity): FP8 values == the torch form bitwise; at other positions ≤ 1 ulp (sincosf
     vs torch's cos / sin); q RoPE the same; ring rows (kv_ring) dequantized == kv_block's rows bitwise
  3. attention (32 heads × 512, window 128 by ring slot + the block's 5, sink, the output's RoPE undone) vs a torch
     form in dspark.h's op order (expected bitwise; any difference inside what another expf could make: P_k on a bf16
     rounding edge, re / l rescaling) and vs a float64 softmax attention (rel 1e-2); a row
     alone == in a 40-row call == repeated (bitwise); window n < 128 (early anchors) included
  4. Markov bias / confidence vs float64 (rel 1e-5); swiglu vs the formula (≤ 1 ulp); the chain's put
  5. µs (graphs of 20, best of 9): attention M 5 / 20 / 40, Markov step B 1 / 4 (64,640 rows), ring rows K 6 / 128
  6. P3311 dsp_mk_alt / P3312 dsp_mk_draw: z of a reversed Markov step == the base's bitwise; markov_draw's z and part
     rec == dsp_markov + the common gumbel_part_rows bitwise (B 1 / 4 / 16, greedy and sampled rows, both directions,
     rank 1's ids, a part of 1000 rows); --mk: the timing pass is the 5-step chain after a cold 64 MiB read (the head's
     read before it), B 1 / 4: base · P3311 · P3312 · both · markov alone (µs, the flush taken off)
  tools/agent.sh k6 python3 engine/tests/test_dspark.py --build
  tools/agent.sh k6 --gpu python3 engine/tests/test_dspark.py [--no-time]"""
import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--log", default="/tmp/build-dspark.log")
ap.add_argument("--mk", action="store_true", help="P3311 / P3312: the timing pass only the Markov chain (5 steps after a "
                "cold read), B 1 / 4: base · P3311 · P3312 · both · markov alone")
ap.add_argument("--h2-chain", action="store_true", help="with --h2: the timing pass the 5-step chain only")
ap.add_argument("--h2", action="store_true", help="P3350 dsp_head2 / P3351 dsp_mk8: their checks (section 7) and the "
                "timing pass only the draft head M 5 / 20 and the 5-step chain B 1 / 4: base vs P3351 vs P3350 vs both")
ap.add_argument("--blk", action="store_true", help="P3115 dsp_attn_blk: the timing pass only attention M 5 / 20, base vs "
                "the patch (the checks as always, + the patch's output == the base's bitwise)")
a = ap.parse_args()
m = ext.load("dspark", ["src/kernels/dspark/dspark.cu", "src/kernels/dspark/dsp_head2.cu", "src/kernels/exl3/exl3.cu",
                        "src/model/patches.cc", "src/kernels/sample/sample.cu", "src/kernels/sample/penalty.cu",
                        "src/kernels/sample/p809_greedy_conf.cu"], log=a.log)
if a.build:
    print("[dspark] built")
    sys.exit(0)

dev = "cuda"
BF, F32, F64 = torch.bfloat16, torch.float32, torch.float64
HD, RD, WIN, BLK, HR, RING, VR, MR = 512, 64, 128, 5, 32, 192, 64640, 256
g = torch.Generator(device=dev).manual_seed(1214)
m.init()
INV = m.inv32()
fails = []


def ok(c, what):
    print(f"[dspark] {'ok  ' if c else 'FAIL'} {what}", flush=True)
    if not c:
        fails.append(what)


def ulps(x, y):
    """bf16 values apart (sign-magnitude order), max and count of non-zero"""
    a_, b_ = x.contiguous().view(torch.int16).int(), y.contiguous().view(torch.int16).int()
    a_ = torch.where(a_ < 0, -(a_ & 0x7FFF), a_)
    b_ = torch.where(b_ < 0, -(b_ & 0x7FFF), b_)
    d = (a_ - b_).abs()
    return int(d.max()), int((d > 0).sum())


def rnd(*s, sc=1.0):
    return (torch.randn(*s, generator=g, device=dev) * sc).to(BF)


def rows_t(rows):
    return torch.tensor(rows, dtype=torch.int32, device=dev)


def rope_ref(x, pos):
    y = x.float().clone()
    a_, b_ = y[..., -RD::2], y[..., -RD + 1::2]
    th = pos.to(F32).view(-1, *([1] * (x.dim() - 1))) * INV
    c, s = torch.cos(th), torch.sin(th)
    y[..., -RD::2], y[..., -RD + 1::2] = (a_ * c - b_ * s).to(BF).float(), (a_ * s + b_ * c).to(BF).float()
    return y.to(BF)


def fp8_ref(x):
    xf = x.float().unflatten(-1, (-1, 32))
    am = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4) * torch.tensor(1.0 / 448.0, dtype=F32, device=dev)
    bits = am.view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    s = torch.ldexp(torch.ones_like(am), e.float())
    q = (xf / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * s).flatten(-2).to(BF)


# ---- 1. rms -------------------------------------------------------------------------------------------------------
for n in (5120, 1280, 512):
    x = rnd(24, n, sc=3.0)
    w = rnd(n, sc=0.2) + 1
    y = torch.empty_like(x)
    m.rms(x, w, y)
    xf = x.float()
    ref = (w.float() * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-20))).to(BF)
    mu, nd = ulps(y, ref)
    xf32 = torch.randn(24, n, generator=g, device=dev) * 3
    y2 = torch.empty_like(x)
    m.rms(xf32, w, y2)
    y3 = torch.empty_like(x)
    m.rms(xf32.to(BF), w, y3)
    ok(mu <= 1 and torch.equal(y2, y3), f"rms n {n}: ≤ {mu} ulp ({nd} of {y.numel()} differ) · fp32 input == its bf16 rounding")

# main_proj's input range (dspark.h dsp_main_in): k = max(0, ceil(log2(max|x| / 65504))) a row (the conversion's
# quant.py main_x_of, in torch), xs = x / 2^k bitwise, rows in range copied bit for bit; rms_f32 with rs == the rule's
# main_norm(y · 2^k) on bf16 y
x = rnd(8, 15360, sc=300.0)
x[1, 777] = 208896.0                                     # the 12-17 conversion's largest
x[2, 15000] = -65536.0                                   # the first bf16 past 65504
x[3, 5] = 65280.0                                        # the last bf16 in range
x[4, 9000] = 3.0e7
x[5].zero_()
xs, rs = torch.empty_like(x), torch.empty(8, device=dev)
m.main_in(x, xs, rs)
k = torch.ceil(torch.log2(x.abs().amax(-1, keepdim=True).float() / 65504.0)).clamp_min(0)
sref = torch.exp2(k).to(BF)
ok(torch.equal(rs, sref.float().view(-1)) and torch.equal(xs, x / sref) and torch.isfinite(xs.to(torch.float16)).all()
   and torch.equal(xs[k.view(-1) == 0], x[k.view(-1) == 0]),
   f"main_proj range: 2^k {rs.tolist()} == the rule, xs == x / 2^k bitwise, fp16-finite, in-range rows bit-equal")
yf = torch.randn(8, 5120, generator=g, device=dev) * 3
w5 = rnd(5120, sc=0.2) + 1
y1, y2 = torch.empty(8, 5120, dtype=BF, device=dev), torch.empty(8, 5120, dtype=BF, device=dev)
m.rms_rs(yf, w5, y1, rs)
m.rms((yf.to(BF) * rs.to(BF)[:, None]).float(), w5, y2)
y0 = torch.empty(8, 5120, dtype=BF, device=dev)
m.rms(yf, w5, y0)
ok(torch.equal(y1, y2) and torch.equal(y1[k.view(-1) == 0], y0[k.view(-1) == 0]),
   "rms_f32 with 2^k == rms of bf16(y) · 2^k bitwise; rows of k 0 == plain rms_f32")

# ---- 2. kv / q rows, ring -----------------------------------------------------------------------------------------
M = 40
kv = rnd(M, HD, sc=2.0)
pos0 = [[0, 0, 0, 0]] * M
out = torch.empty_like(kv)
m.kv_block(kv, rows_t(pos0), INV, out)
ok(torch.equal(out, fp8_ref(kv)), "kv rows at position 0: FP8 (E4M3 + UE8M0 / 32) == the torch form bitwise")
pos = [[0, 1000 + 7 * i, 1000, 0] for i in range(M)]
m.kv_block(kv, rows_t(pos), INV, out)
ref = fp8_ref(rope_ref(kv, torch.tensor([p[1] for p in pos], device=dev)))
mu, nd = ulps(out, ref)
ok(nd <= M * HD // 100, f"kv rows at positions 1000 …: {nd} of {out.numel()} differ from the torch form (RoPE sincosf "
   f"vs torch cos / sin, then FP8: ≤ {mu} ulp)")
q = rnd(M, HR, HD, sc=2.0)
q2 = q.clone()
m.q_rope(q2, rows_t(pos), INV)
mu, nd = ulps(q2, rope_ref(q, torch.tensor([p[1] for p in pos], device=dev)))
ok(mu <= 1 and torch.equal(q2[..., :HD - RD], q[..., :HD - RD]), f"q RoPE: ≤ {mu} ulp ({nd} differ), the other dims kept")
rg = torch.zeros(2, RING, 528, dtype=torch.uint8, device=dev)
ppos = torch.tensor([p[1] for p in pos], dtype=torch.int32, device=dev)
slot = torch.ones(M, dtype=torch.int32, device=dev)
m.kv_ring(kv, ppos, slot, INV, rg)
rows = rg[1, (ppos % RING).long()]
deq = rows[:, :HD].contiguous().view(torch.float8_e4m3fn).float().view(M, 16, 32) * \
    torch.ldexp(torch.ones(M, 16, 1, device=dev), rows[:, HD:].float().view(M, 16, 1) - 127)
ok(torch.equal(deq.view(M, HD).to(BF), out) and int(rg[0].abs().sum()) == 0,
   "ring rows (kv_ring) dequantized == kv_block's rows bitwise, other slots untouched")


# ---- 3. attention -------------------------------------------------------------------------------------------------
# The reference follows dspark.h's attn order op for op (fp32, each op rounded; fmaf as a float64 a·b + c rounded once
# more — a·b is exact in float64). A torch form in another fp32 order (matmuls) is no bitwise reference here: its score
# noise (~1e-7 of the terms) flips some bf16(P_k) roundings and shows as many bf16 ulps where the output cancels to
# ~1e-3 … 1e-7 of its terms Σ_k bf16(P_k)·|v_kd| / l (gpu1 k6-2.log: 7 ulps; a CPU emulation of the kernel over 30
# seeds: up to a sign change, kernel and that form equally far from the exact value) — so the reference is the order.
def fma32(a, b, c):
    return (a.double() * b.double() + c.double()).float()


def warp_tree(v):
    """the xor tree 16 … 1 over the last dim (32 lanes): lane 0's sum (fadd commutes, every lane pair adds alike)"""
    for o_ in (16, 8, 4, 2, 1):
        v = v + v[..., torch.arange(32, device=v.device) ^ o_]
    return v[..., 0]


def attn_order(qf, Kt, sink):
    """one row: q [32][512], keys [K][512] (fp32 of bf16 values), sink [32] → acc / l [32][512] fp32 (before bf16); the
    term scale S = Σ_k fp32(bf16(P_k)) · |v_kd| / l; the same over the edge keys only, Se (P_k within 2 fp32 ulps of a
    bf16 rounding midpoint: the ones another expf could round the other way); the edge count per head"""
    H, K, dv = qf.shape[0], Kt.shape[0], qf.device
    qt, kt = qf.view(H, 1, 128, 4), Kt.view(1, K, 128, 4)
    s = qt[..., 0] * kt[..., 0]                                   # thread t: dims 4t … 4t + 3, fmaf from the first product
    for j in range(1, 4):
        s = fma32(qt[..., j], kt[..., j], s)
    pw = warp_tree(s.view(H, K, 4, 32))                           # the 4 warps' sums
    sc = (((pw[..., 0] + pw[..., 1]) + pw[..., 2]) + pw[..., 3]) * torch.tensor(512 ** -0.5, dtype=F32, device=dv)
    mr = torch.full((H,), -1e30, dtype=F32, device=dv)
    l_ = torch.zeros(H, dtype=F32, device=dv)
    acc = torch.zeros(H, HD, dtype=F32, device=dv)
    sab = torch.zeros(H, HD, dtype=F32, device=dv)
    sed = torch.zeros(H, HD, dtype=F32, device=dv)
    edge = torch.zeros(H, dtype=torch.int64, device=dv)
    for c0 in range(0, K, 64):
        nk = min(64, K - c0)
        mn = torch.maximum(mr, sc[:, c0:c0 + nk].amax(1))
        re = torch.exp(mr - mn)
        p = torch.zeros(H, 128, dtype=F32, device=dv)
        p[:, :nk] = torch.exp(sc[:, c0:c0 + nk] - mn[:, None])
        ws = warp_tree(p.view(H, 4, 32))
        l_ = l_ * re + (((ws[:, 0] + ws[:, 1]) + ws[:, 2]) + ws[:, 3])
        acc, sab, sed = acc * re[:, None], sab * re[:, None], sed * re[:, None]
        pv = p[:, :nk]
        pb = pv.to(BF).float()
        lo = pv.view(torch.int32) & ~0xFFFF                       # bf16 midpoint: halfway from the truncation to the next
        mid, ulp32 = (lo | 0x8000).view(F32), (lo | 1).view(F32) - lo.view(F32)
        on = ((pv - mid).abs() <= 2 * ulp32).float()
        edge += on.sum(1).long()
        for j in range(nk):
            acc = fma32(pb[:, j:j + 1], Kt[c0 + j][None, :], acc)
            w_ = pb[:, j:j + 1] * Kt[c0 + j].abs()[None, :]
            sab, sed = sab + w_, sed + on[:, j:j + 1] * w_
        mr = mn
    l_ = l_ + torch.exp(sink - mr)
    return acc / l_[:, None], sab / l_[:, None], sed / l_[:, None], edge


def ulp_bf(x):
    """one bf16 ulp at |x| (from the fp32 exponent bits; normal range)"""
    e = (x.float().abs().clamp_min(2.0 ** -126).view(torch.int32) >> 23) & 0xFF
    return torch.ldexp(torch.ones_like(e, dtype=F32), (e - 134).float())


def attn_ref(qr, kb, rows, rgb, sink, f64=False):
    """keys = ring slots 0 … n − 1 then the block; dspark.h's order (attn_order) — or a float64 softmax attention.
    Returns the bf16 output [M][32][512] (RoPE undone); for the order form also the bf16 output before the RoPE, S, Se
    [M][32][512] and the edge counts [M][32] (attn_order)"""
    out = torch.empty(len(rows), HR, HD, dtype=BF, device=dev)
    pre = torch.empty(len(rows), HR, HD, dtype=BF, device=dev)
    S_ = torch.zeros(len(rows), HR, HD, dtype=F32, device=dev)
    Se = torch.zeros(len(rows), HR, HD, dtype=F32, device=dev)
    ed = torch.zeros(len(rows), HR, dtype=torch.int64, device=dev)
    for i, (sl, p, an, b0) in enumerate(rows):
        n = min(WIN, an)
        r0 = an - n
        keys = []
        for s in range(n):
            pp = r0 + ((s - r0) % WIN)
            rw = rgb[sl, pp % RING]
            v = rw[:HD].contiguous().view(torch.float8_e4m3fn).float().view(16, 32) * \
                torch.ldexp(torch.ones(16, 1, device=dev), rw[HD:].float().view(16, 1) - 127)
            keys.append(v.view(HD))
        keys += [kb[b0 + j].float() for j in range(BLK)]
        Kt = torch.stack(keys).to(BF).float()
        if f64:
            s64 = torch.cat([(qr[i].double() @ Kt.double().t()) * HD ** -0.5, sink.double().view(-1, 1)], 1)
            pr = torch.softmax(s64, 1)[:, :-1]
            o = pr @ Kt.double()
        else:
            o, S_[i], Se[i], ed[i] = attn_order(qr[i].float(), Kt, sink)
        ob = o.to(BF)
        pre[i] = ob
        out[i] = rope_back(ob, p)
    return out, pre, S_, Se, ed


def rope_back(x, p):
    y = x.float().clone()
    a_, b_ = y[..., -RD::2], y[..., -RD + 1::2]
    th = torch.tensor(float(p), device=dev) * INV
    c, s = torch.cos(th), torch.sin(th)
    y[..., -RD::2], y[..., -RD + 1::2] = (a_ * c + b_ * s).to(BF).float(), (b_ * c - a_ * s).to(BF).float()
    return y.to(BF)


B = 8
anchors = [300, 129, 128, 127, 40, 5, 1, 1000]
rg = torch.zeros(B, RING, 528, dtype=torch.uint8, device=dev)
for b, an in enumerate(anchors):  # the window rows of each sequence
    lo = max(0, an - WIN)
    pp = torch.arange(lo, an, dtype=torch.int32, device=dev)
    m.kv_ring(rnd(len(pp), HD, sc=2.0), pp, torch.full((len(pp),), b, dtype=torch.int32, device=dev), INV, rg)
rows = [[b, an + j, an, b * BLK] for b, an in enumerate(anchors) for j in range(BLK)]
Mb = len(rows)
qa = rnd(Mb, HR, HD, sc=1.5)
m.q_rope(qa, rows_t(rows), INV)
kb = torch.empty(Mb, HD, dtype=BF, device=dev)
m.kv_block(rnd(Mb, HD, sc=2.0), rows_t(rows), INV, kb)
sink = torch.randn(HR, generator=g, device=dev)
o = torch.empty(Mb, HR, HD, dtype=BF, device=dev)
m.attn(qa, kb, rows_t(rows), rg, sink, INV, o)
ra, pa, Sa, Sea, eda = attn_ref(qa, kb, rows, rg, sink)
mu, nd = ulps(o, ra)
mn, nn = ulps(o[..., :-RD], ra[..., :-RD])   # where the ulps are: the plain dims / the dims the RoPE is undone on
mr, nr = ulps(o[..., -RD:], ra[..., -RD:])
# What another expf (the kernel's vs torch's) could still change, the bound: |Δ| ≤ ulp(ref) + 2^-22 · S (re / l
# rescaling: a few fp32 ulps of the terms) + 2^-7 · Se (a bf16 step of each P_k on a rounding edge); the RoPE dims add
# both inputs' bounds and their own bf16 ulp. Expected: 0 differ (the reference is the kernel's order). The old
# matmul-order form fails this bound (CPU emulation, 30 seeds: 716 values outside), another expf passes it (56 differ,
# ≤ 2 ulps, all inside).
pb_ = 2.0 ** -22 * Sa + 2.0 ** -7 * Sea
bnd = ulp_bf(torch.maximum(ra.float().abs(), o.float().abs())) + torch.cat(
    [pb_[..., :-RD], (pb_[..., -RD:] + ulp_bf(pa[..., -RD:])).unflatten(-1, (-1, 2)).sum(-1, keepdim=True)
     .expand(*pb_.shape[:-1], RD // 2, 2).flatten(-2)], -1)
dd = (o.float() - ra.float()).abs()
nover = int((dd > bnd).sum())
print(f"[dspark] attention vs dspark.h's order: plain dims ≤ {mn} ulp ({nn} differ) · RoPE dims ≤ {mr} ({nr} differ) · "
      f"outside the expf bound {nover}; P_k on a bf16 edge {int(eda.sum())} of "
      f"{sum(HR * (min(WIN, r[2]) + BLK) for r in rows)}")
if nd:  # what differs: size against the terms (S = Σ bf16(P)·|v| / l), the head's edge P (expf could flip them)
    for fi in dd.flatten().topk(min(8, nd)).indices.tolist():
        i_, h_, d_ = fi // (HR * HD), (fi // HD) % HR, fi % HD
        sv = Sa[i_, h_, d_].item()
        print(f"[dspark]   row {i_} (anchor {rows[i_][2]}) head {h_} dim {d_}: kernel {o[i_, h_, d_].item():+.6e} ref "
              f"{ra[i_, h_, d_].item():+.6e} |Δ| {dd[i_, h_, d_].item():.3e} bound {bnd[i_, h_, d_].item():.3e} · S {sv:.3e} "
              f"|ref|/S {abs(ra[i_, h_, d_].item()) / max(sv, 1e-30):.1e} · edge P in the head {int(eda[i_, h_])} "
              f"(Se {Sea[i_, h_, d_].item():.2e})")
r64 = attn_ref(qa, kb, rows, rg, sink, f64=True)[0]
rel = ((o.float() - r64.float()).norm() / r64.float().norm()).item()
ok(nover == 0 and rel < 1e-2, f"attention ({Mb} rows, anchors {anchors}): ≤ {mu} ulp vs dspark.h's order ({nd} of "
   f"{o.numel()} differ, {nover} outside the expf bound), rel {rel:.1e} vs a float64 softmax")
o1 = torch.empty_like(o)
m.attn(qa, kb, rows_t(rows), rg, sink, INV, o1)
alone = []
for i in range(Mb):  # a row alone: its block rows still the call's kb rows (b0 in the 40-row layout)
    oi = torch.empty(1, HR, HD, dtype=BF, device=dev)
    m.attn(qa[i:i + 1].contiguous(), kb, rows_t([rows[i]]), rg, sink, INV, oi)
    alone.append(oi)
ok(torch.equal(o, o1) and torch.equal(o, torch.cat(alone)), "attention: repeated == alone == in a 40-row call (bitwise)")
m.patch("dsp_attn_blk", True)  # P3115: a CTA a (block, head) — the 40-row call (8 blocks) vs the base's, bitwise
m.patch("dsp_attn_stage", False)
o2 = torch.empty_like(o)
m.attn(qa, kb, rows_t(rows), rg, sink, INV, o2)
m.patch("dsp_attn_stage", True)  # P3354: each 64-key block staged first
o3 = torch.empty_like(o)
m.attn(qa, kb, rows_t(rows), rg, sink, INV, o3)
m.patch("dsp_attn_blk", False)
ok(torch.equal(o, o2), "P3115 dsp_attn_blk: the 40-row call (8 blocks, anchors incl. n < 128) == the base kernel (bitwise)")
ok(torch.equal(o, o3), "P3354 dsp_attn_stage: the 40-row call == the base kernel (bitwise)")

# ---- 4. Markov / confidence / swiglu / put ------------------------------------------------------------------------
E = rnd(129280, MR, sc=0.5)
W = rnd(VR, MR, sc=0.1)
for Bq in (1, 4, 16):
    z = torch.randn(Bq, 5 * VR, generator=g, device=dev)
    z0 = z.clone()
    prev = torch.randint(0, 129280, (Bq * 5,), generator=g, device=dev, dtype=torch.int32)
    m.markov(z, 5 * VR, Bq, prev[2:], 5, E, W)   # step 2: prev[b · 5 + 2], rows' first Vp columns
    want = z0.double().clone()
    want[:, :VR] += E[prev[2::5].long()].double() @ W.double().t()
    rel = ((z.double() - want).abs().max() / want.abs().max()).item()
    ok(rel < 1e-5 and torch.equal(z[:, VR:], z0[:, VR:]), f"Markov bias B {Bq}: rel {rel:.1e} vs float64, other columns kept")
ol = rnd(Mb, 5120)
pv = torch.randint(0, 129280, (Mb,), generator=g, device=dev, dtype=torch.int32)
cw = torch.randn(5120 + MR, generator=g, device=dev) * 0.02
c = torch.empty(Mb, device=dev)
m.conf(ol, pv, E, cw, c)
want = (torch.cat([ol.double(), E[pv.long()].double()], 1) * cw.double()).sum(1)
ok(((c.double() - want).abs() / want.abs().clamp_min(1e-3)).max().item() < 1e-4, "confidence vs float64")
gg, uu = rnd(Mb, 1152, sc=4.0), rnd(Mb, 1152, sc=4.0)
act = torch.empty_like(gg)
m.swiglu(gg, uu, act)
gf, uf = gg.float().clamp(max=10), uu.float().clamp(-10, 10)
mu, nd = ulps(act, (gf / (1 + torch.exp(-gf)) * uf).to(BF))
ok(mu <= 1, f"swiglu: ≤ {mu} ulp ({nd} differ)")
tok = torch.tensor([11, 22, 33], dtype=torch.int32, device=dev)
dr = torch.zeros(15, dtype=torch.int32, device=dev)
pr = torch.zeros(15, dtype=torch.int32, device=dev)
m.put(tok, 1, dr, pr)
ok(dr.view(3, 5)[:, 1].tolist() == [11, 22, 33] and pr.view(3, 5)[:, 2].tolist() == [11, 22, 33], "chain put")

# ---- 6. P3311 / P3312: the Markov chain step --------------------------------------------------------------------------
def u64(xs):
    return torch.tensor([x - (1 << 64) if x >= 1 << 63 else x for x in xs], dtype=torch.int64, device=dev)


for Vp in (VR, 1000):
    Wv = W if Vp == VR else rnd(Vp, MR, sc=0.1)
    for Bq in (1, 4, 16):
        z0 = torch.randn(Bq, 5 * Vp, generator=g, device=dev) * 3
        prev = torch.randint(0, 129280, (Bq * 5,), generator=g, device=dev, dtype=torch.int32)
        temps = [(0.0, 1.0, 0.6, 1.3)[b % 4] for b in range(Bq)]  # greedy rows too
        temp = torch.tensor(temps, dtype=F32, device=dev)
        seed = u64([(0x9E3779B97F4A7C15 * (b + 7)) % (1 << 64) for b in range(Bq)])
        ctr = u64([1000 + 3 * b for b in range(Bq)])
        za = z0.clone()
        m.markov(za, 5 * Vp, Bq, prev[3:], 5, E, Wv)
        zr = z0.clone()
        m.markov(zr, 5 * Vp, Bq, prev[3:], 5, E, Wv, True)
        ok(torch.equal(za, zr), f"P3311 Vp {Vp} B {Bq}: a reversed Markov step == the base (bitwise)")
        gws = m.gp_ws(Bq)
        mws = m.mk_ws(Bq, Vp)
        for off in (0, Vp):
            ra = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
            m.gpart(za, 5 * Vp, Bq, Vp, off, temp, seed, ctr, ra, gws)
            for rev in (False, True):
                zd = z0.clone()
                rd = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
                m.markov_draw(zd, 5 * Vp, Bq, prev[3:], 5, E, Wv, rev, off, temp, seed, ctr, rd, mws)
                ok(torch.equal(zd, za) and torch.equal(rd, ra),
                   f"P3312 Vp {Vp} B {Bq} off {off} rev {rev}: z and the part rec == markov + gumbel_part_rows (bitwise; "
                   f"draws {rd[:, 1].tolist()[:4]} argmax {rd[:, 3].tolist()[:4]})")

# ---- 7. P3351 dsp_mk8 / P3350 dsp_head2 ------------------------------------------------------------------------------
# P3351: the int8 rows == the rule bitwise (s = fl(max|W| / 127), q = rn(fl(W / s))); markov_draw8's z and rec ==
# gumbel_part_rows on that z (bitwise); its bias vs float64 of the int8 rows (rel 1e-5) and vs the bf16 rows (size only).
# P3350 on a synthetic 6-bit EXL3 head slice (5120 × 64,640, svh ±0.03: logits ~ N(0, 2²)): the turned basis
# reproduces exl3_linear (xh @ T, rel 1e-4); the copy decoded in torch (2-bit and 2 + 4-bit error vs T: sizes); the scan
# == a torch form of its integer dots and fp32 steps bitwise at M 5 / 13 / 20 / 30 / 40 (KS 1 / 1 / 2 / 2 / 4 — a row's
# value the same at every M: batch invariant); the chain (step + refine, 8 sequences × 5 steps × 4 seeds, greedy and
# sampled rows, int8 and bf16 Markov rows): z' − scan vs float64 Markov (rel 1e-5), draws vs the full head's draw
# (exl3_linear + bf16 Markov + gumbel_part_rows: agreement counted, ≥ 0.9 asked as a sanity bound), repeated == bitwise.
if a.h2:
    # P3352: markov_draw with the lane's E values in registers == the shared-memory base (z and rec bitwise)
    for Bq in (1, 3, 4, 8, 16):
        prev = torch.randint(0, 129280, (Bq * 5,), generator=g, device=dev, dtype=torch.int32)
        temp = torch.tensor([(0.0, 1.0, 0.6, 1.3)[b % 4] for b in range(Bq)], dtype=F32, device=dev)
        seed = u64([(0x9E3779B97F4A7C15 * (b + 5)) % (1 << 64) for b in range(Bq)])
        ctr = u64([3000 + 5 * b for b in range(Bq)])
        z0 = torch.randn(Bq, 5 * VR, generator=g, device=dev) * 3
        rr, zz = [], []
        for on in (False, True):
            m.patch("dsp_mk_reg", on)
            zd = z0.clone()
            rd = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
            m.markov_draw(zd, 5 * VR, Bq, prev[2:], 5, E, W, bool(Bq & 1), VR, temp, seed, ctr, rd, m.mk_ws(Bq, VR))
            rr.append(rd), zz.append(zd)
        m.patch("dsp_mk_reg", False)
        ok(torch.equal(zz[0], zz[1]) and torch.equal(rr[0], rr[1]),
           f"P3352 dsp_mk_reg B {Bq}: z and the part rec == the base (bitwise)")
    W8, w8s = m.mk8_build(W)
    wf = W.float()
    # the rule with IEEE divisions (tensor / tensor: torch's tensor / python-float divides by a reciprocal — u2 / u3's
    # 2398 values apart came from that reference, not the kernel)
    s_ref = wf.abs().amax(1) / torch.full((VR,), 127.0, device=dev)
    s_ref = torch.maximum(s_ref, torch.tensor(1.17549435e-38, device=dev))
    q_ref = torch.round(wf / s_ref[:, None].expand_as(wf)).clamp(-127, 127).to(torch.int8)
    nq = int((W8 != q_ref).sum())
    ok(torch.equal(w8s, s_ref) and nq == 0,
       f"P3351 mk8_build: scales and int8 rows == the rule (bitwise; {nq} of {W8.numel()} values apart)")
    W8d = W8.double() * w8s.double()[:, None]
    for Bq in (1, 4, 8):
        prev = torch.randint(0, 129280, (Bq * 5,), generator=g, device=dev, dtype=torch.int32)
        temps = [(0.0, 1.0, 0.6, 1.3)[b % 4] for b in range(Bq)]
        temp = torch.tensor(temps, dtype=F32, device=dev)
        seed = u64([(0x9E3779B97F4A7C15 * (b + 3)) % (1 << 64) for b in range(Bq)])
        ctr = u64([2000 + 7 * b for b in range(Bq)])
        z0 = torch.randn(Bq, 5 * VR, generator=g, device=dev) * 3
        mws = m.mk_ws(Bq, VR)
        for off in (0, VR):
            zd = z0.clone()
            rd = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
            m.markov_draw8(zd, 5 * VR, Bq, prev[1:], 5, E, W8, w8s, off, temp, seed, ctr, rd, mws, off == 0)
            ra = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
            m.gpart(zd, 5 * VR, Bq, VR, off, temp, seed, ctr, ra, m.gp_ws(Bq))
            mk64 = E[prev[1::5].long()].double() @ W8d.t()
            mkbf = E[prev[1::5].long()].double() @ W.double().t()
            got = zd[:, :VR].double() - z0[:, :VR].double()
            rel = ((got - mk64).abs().max() / mk64.abs().max()).item()
            relbf = ((mk64 - mkbf).norm() / mkbf.norm()).item()
            ok(torch.equal(rd, ra) and rel < 1e-5 and torch.equal(zd[:, VR:], z0[:, VR:]),
               f"P3351 markov_draw8 B {Bq} off {off}: rec == gumbel_part_rows on its z (bitwise), bias rel {rel:.1e} vs "
               f"float64 of the int8 rows (int8 vs bf16 rows: rel rms {relbf:.1e})")

    VT, BITS = VR, 6
    tr = torch.randint(-32768, 32768, (320, VT // 16, 16 * BITS), generator=g, device=dev, dtype=torch.int32).to(torch.int16)
    suh = (torch.randint(0, 2, (5120,), generator=g, device=dev) * 2 - 1).to(torch.float16)
    svh = ((torch.randint(0, 2, (VT,), generator=g, device=dev) * 2 - 1) * 0.03).to(torch.float16)
    H2 = m.h2_build(tr, suh, svh)
    code, rest, fine, t8, s8 = H2
    torch.cuda.synchronize()
    wp = torch.empty(5120, VT, dtype=torch.float16, device=dev)
    m.reconstruct(tr, suh, svh, wp)
    Hm = torch.ones(1, 1, device=dev)
    while Hm.shape[0] < 128:
        Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    Tref = ((wp.float().view(5120, VT // 128, 128) @ Hm).view(5120, VT) * 0.088388347648 * svh.float()).t().contiguous()
    del wp
    XM = 40
    xr = rnd(XM, 5120)
    yb = torch.empty(XM, VT, device=dev)
    m.head_lin(tr, suh, svh, xr, yb, m.exl3_ws(tr, suh, svh, XM))
    xh = torch.empty(XM, 5120, dtype=torch.float16, device=dev)
    m.rotate(tr, suh, svh, xr, xh)
    yT = xh.float() @ Tref.t()
    relT = ((yT - yb).abs().max() / yb.abs().max()).item()
    # the copy in torch: codes C [V][5120] (k = 256 ch + 64 j + 16 q + 4 l4 + b), sc [V][80], rest R, sf
    cb_ = code.view(VT // 16, 20, 1152)
    cw = cb_[:, :, :1024].contiguous().view(torch.int32).long() & 0xFFFFFFFF          # [T][20][16 w · 4 l4 · 4 j]
    cw = cw.view(VT // 16, 20, 16, 4, 4).permute(0, 2, 1, 4, 3).reshape(VT, 20, 4, 1, 4, 1)  # [v][ch][j][q][l4][b]
    sh_ = torch.arange(4, device=dev)
    Cq = (cw >> (8 * sh_.view(1, 1, 1, 1, 1, 4) + 2 * sh_.view(1, 1, 1, 4, 1, 1))) & 3
    Cq = Cq.reshape(VT, 5120).float()
    sc_ = cb_[:, :, 1024:].contiguous().view(torch.float16).view(VT // 16, 20, 16, 4).permute(0, 2, 1, 3).reshape(VT, 80)
    rw = rest.view(VT, 20, 4, 4).permute(0, 1, 3, 2).reshape(VT, 20, 4, 1, 4, 1)       # [v][ch][j][q][l4][b]
    Rq = (rw >> (4 * (4 * sh_.view(1, 1, 1, 4, 1, 1) + sh_.view(1, 1, 1, 1, 1, 4)))) & 15
    Rq = Rq.reshape(VT, 5120).float()
    D2 = ((Cq - 1.5).view(VT, 80, 64) * sc_.float()[:, :, None]).view(VT, 5120)
    D6 = D2 + ((Rq - 7.5).view(VT, 80, 64) * fine.float()[:, :, None]).view(VT, 5120)
    D8 = (t8.float().view(VT, 80, 64) * s8.float()[:, :, None]).view(VT, 5120)
    e2 = ((D2 - Tref).norm() / Tref.norm()).item()
    e6 = ((D6 - Tref).norm() / Tref.norm()).item()
    e8 = ((D8 - Tref).norm() / Tref.norm()).item()
    y2 = xh.float() @ D2.t()
    y6 = xh.float() @ D6.t()
    y8 = xh.float() @ D8.t()
    ly2 = ((y2 - yb).norm() / yb.norm()).item()
    ly6 = ((y6 - yb).norm() / yb.norm()).item()
    ly8 = ((y8 - yb).norm() / yb.norm()).item()
    ok(relT < 1e-4 and e6 < 0.05 and e8 < 0.01, f"P3350 copy: xh @ T == exl3_linear (rel {relT:.1e}); weights rel rms "
       f"2-bit {e2:.3f} · 2 + 4-bit {e6:.4f} · int8 (P3353) {e8:.4f}; logits rel rms 2-bit {ly2:.3f} · 2 + 4-bit "
       f"{ly6:.4f} · int8 {ly8:.4f} (logit std {yb.std().item():.2f})")
    del Tref, D2, y2, yT, D8, y8
    # the scan's torch form (40 rows; a row's chain is M's whatever M is)
    xf = xh.float().view(XM, 80, 64)
    st = xf.abs().amax(-1).clamp_min(1e-12) * torch.tensor(1.0 / 127.0, dtype=F32, device=dev)
    inv = torch.tensor(1.0, device=dev) / st
    zq = torch.round(xf * inv[:, :, None]).clamp(-127, 127)
    soff = (zq.sum(-1) * -1.5) * st
    Cg = Cq.view(VT, 80, 64)  # (integer dots of ≤ 64 terms ≤ 381: exact in fp32 without TF32)
    sch = sc_.float()
    acc = torch.zeros(XM, VT, device=dev)
    qv = []
    for gi in range(80):
        dot = zq[:, gi, :] @ Cg[:, gi, :].t()
        t_ = dot * st[:, gi:gi + 1]
        t_ = t_ + soff[:, gi:gi + 1]
        acc = acc + sch[None, :, gi] * t_
        if gi % 20 == 19:
            qv.append(acc)
            acc = torch.zeros(XM, VT, device=dev)
    want = (qv[0] + qv[1]) + (qv[2] + qv[3])
    del Cg
    scans = {}
    for Mq in (5, 13, 20, 30, 40):
        xq, xs = m.h2_quant(xh[:Mq].contiguous(), Mq)
        KS = m.h2_parts(Mq)
        out = torch.zeros(KS, Mq, VT, device=dev)
        m.h2_scan(H2, xq, xs, Mq, out)
        cmb = out[0] if KS == 1 else (out[0] + out[1] if KS == 2 else (out[0] + out[1]) + (out[2] + out[3]))
        nd = int((cmb != want[:Mq]).sum())
        scans[Mq] = out
        ok(nd == 0, f"P3350 scan M {Mq} (KS {KS}): == the torch form bitwise ({nd} of {cmb.numel()} differ; vs exl3 "
           f"logits rel rms {((cmb - yb[:Mq]).norm() / yb[:Mq].norm()).item():.3f})")
    # the chain: 8 sequences (rows 5 b + i), step + refine vs the full head's draw
    Bq = 8
    parts = scans[40]
    agree = {(q8, r8): [0, 0, 0, 0] for q8 in (True, False) for r8 in (True, False)}  # sampled / n / greedy / n
    hws = m.h2_ws(Bq, VT)
    det = True
    for sd_ in range(4):
        prev = torch.randint(0, 129280, (Bq * 5,), generator=g, device=dev, dtype=torch.int32)
        temps = [(0.0, 1.0, 1.0, 0.6)[(b + sd_) % 4] for b in range(Bq)]
        temp = torch.tensor(temps, dtype=F32, device=dev)
        seed = u64([(0x9E3779B97F4A7C15 * (b + 11 + 31 * sd_)) % (1 << 64) for b in range(Bq)])
        ctr = u64([5000 + 100 * sd_ + j for j in range(5 * Bq)])
        for q8, r8 in ((True, False), (False, False), (True, True), (False, True)):
            Wq, Ws = (W8, w8s) if q8 else (torch.empty(0, dtype=torch.int8, device=dev), torch.empty(0, device=dev))
            Wd = W8d if q8 else W.double()
            z = torch.zeros(XM, VT, device=dev)
            for i in range(5):
                ci = ctr[i * Bq:(i + 1) * Bq].contiguous()
                rec = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
                m.h2_step(parts, i, z, Bq, prev, E, W, Wq, Ws, bool(i & 1), 0, temp, seed, ci, hws, i < 4)
                m.h2_refine(H2, xh, i, Bq, prev, E, W, Wq, Ws, 0, temp, seed, ci, hws, rec, r8, i < 4)
                rows_i = torch.arange(Bq, device=dev) * 5 + i
                cmb = parts[0] if parts.shape[0] == 1 else (parts[0] + parts[1]) + (parts[2] + parts[3])
                mk64 = E[prev[rows_i].long()].double() @ Wd.t()
                got = z[rows_i].double() - cmb[rows_i].double()
                rel = ((got - mk64).abs().max() / mk64.abs().max()).item()
                if rel > 1e-5:
                    ok(False, f"P3350 step z' − scan vs float64 Markov rel {rel:.1e} (q8 {q8}, step {i})")
                # the full head's draw: exl3 logits + bf16 Markov, gumbel_part_rows
                zf_ = yb.clone()
                m.markov(zf_[i:], 5 * VT, Bq, prev[i:], 5, E, W)
                rf = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
                m.gpart(zf_[i:], 5 * VT, Bq, VT, 0, temp, seed, ci, rf, m.gp_ws(Bq))
                rec2 = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
                m.h2_refine(H2, xh, i, Bq, prev, E, W, Wq, Ws, 0, temp, seed, ci, hws, rec2, r8, i < 4)
                det = det and torch.equal(rec, rec2)
                for b in range(Bq):
                    A = agree[(q8, r8)]
                    if temps[b] > 0:
                        A[0] += int(rec[b, 1] == rf[b, 1]); A[1] += 1
                    else:
                        A[2] += int(rec[b, 3] == rf[b, 3]); A[3] += 1
    for (q8, r8), A in agree.items():
        ok(A[0] >= 0.9 * A[1] and A[2] >= 0.9 * A[3],
           f"P3350 chain ({'int8' if q8 else 'bf16'} Markov rows, refined from {'int8 rows (P3353)' if r8 else '2 + 4 bits'}"
           f"): draws == the full head's sampled {A[0]}/{A[1]} · greedy {A[2]}/{A[3]}")
    ok(det, "P3350 refine: repeated == bitwise")

# ---- 5. µs --------------------------------------------------------------------------------------------------------
if not a.no_time and a.h2:
    W2 = rnd(131072, MR, sc=0.1)  # 64 MiB: the cold read before (the drafter's FFN / the head)
    zf = torch.zeros(131072, device=dev)
    pv = torch.randint(0, 129280, (40,), generator=g, device=dev, dtype=torch.int32)
    res = []
    for Mq in (() if a.h2_chain else (5, 20)):
        xq, xs = m.h2_quant(xh[:Mq].contiguous(), Mq)
        KS = m.h2_parts(Mq)
        out = torch.zeros(KS, Mq, VT, device=dev)
        yy = torch.empty(Mq, VT, device=dev)
        wsx = m.exl3_ws(tr, suh, svh, Mq)
        xhm = torch.empty(Mq, 5120, dtype=torch.float16, device=dev)
        t = [m.t_head(md, tr, suh, svh, xr[:Mq].contiguous(), yy, wsx, H2, xhm, xq, xs, out, zf, W2, pv, E)
             for md in (-1, 0, 1)]
        res.append(f"head M {Mq}: base {t[1] - t[0]:.1f} → P3350 {t[2] - t[0]:.1f}")
    for Bq in (1, 4):
        Mq = 5 * Bq
        xq, xs = m.h2_quant(xh[:Mq].contiguous(), Mq)
        KS = m.h2_parts(Mq)
        out = torch.zeros(KS, Mq, VT, device=dev)
        m.h2_scan(H2, xq, xs, Mq, out)
        z = torch.randn(Mq, VT, generator=g, device=dev)
        prev = torch.randint(0, 129280, (Mq,), generator=g, device=dev, dtype=torch.int32)
        temp = torch.ones(Bq, dtype=F32, device=dev)
        seed = u64([12345 + b for b in range(Bq)])
        ctr = u64(list(range(5 * Bq)))
        rec = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
        t = {md: m.t_chain2(md, out, z, Bq, prev, E, W, W8, w8s, temp, seed, ctr, rec, m.mk_ws(Bq, VR), m.h2_ws(Bq, VT),
                            H2, xh[:Mq].contiguous(), zf, W2) for md in (-1, 0, 4, 1, 2, 3, 5)}
        f = t[-1]
        res.append(f"chain B {Bq}: base {t[0] - f:.1f} · P3352 {t[4] - f:.1f} · P3351 {t[1] - f:.1f} · P3350 (bf16 rows) "
                   f"{t[2] - f:.1f} · P3350 + P3351 {t[3] - f:.1f} · + P3353 {t[5] - f:.1f}")
    for Mt in (() if a.h2_chain else (5, 20)):  # the stage attention at 8K (window 128): P3115 → P3354
        rr = [[(i // BLK) % B, 1000 + i % BLK, 1000, (i // BLK) * BLK] for i in range(Mt)]
        for b in range(B):
            pp = torch.arange(1000 - WIN, 1000, dtype=torch.int32, device=dev)
            m.kv_ring(rnd(WIN, HD), pp, torch.full((WIN,), b, dtype=torch.int32, device=dev), INV, rg)
        us = []
        m.patch("dsp_attn_blk", True)
        for on in (False, True):
            m.patch("dsp_attn_stage", on)
            us.append(m.t_attn(qa[:Mt].contiguous(), kb, rows_t(rr), rg, sink, INV, o[:Mt].contiguous()))
        m.patch("dsp_attn_blk", False)
        res.append(f"attn M {Mt}: P3115 {us[0]:.1f} → P3354 {us[1]:.1f}")
    print("[dspark] µs (after a cold 64 MiB read, the flush taken off): " + " | ".join(res) +
          f" (head floors at 237 GB/s: 6-bit {5120 * VT * 6 / 8 / 237e9 * 1e6:.0f} · scan "
          f"{(VT // 16) * 23040 / 237e9 * 1e6:.0f})")
elif not a.no_time and a.mk:
    W2 = rnd(131072, MR, sc=0.1)  # 64 MiB: the cold read before the chain
    zf = torch.zeros(131072, device=dev)
    res = []
    for Bq in (1, 4):
        z = torch.randn(Bq, 5 * VR, generator=g, device=dev)
        prev = torch.randint(0, 129280, (Bq * 5,), generator=g, device=dev, dtype=torch.int32)
        temp = torch.ones(Bq, dtype=F32, device=dev)
        seed = u64([12345 + b for b in range(Bq)])
        ctr = u64(list(range(5 * Bq)))
        rec = torch.zeros(Bq, 4, dtype=torch.int32, device=dev)
        t = {md: m.t_chain(md, z, Bq, prev, E, W, temp, seed, ctr, rec, m.gp_ws(Bq), m.mk_ws(Bq, VR), zf, W2)
             for md in (-1, 0, 1, 2, 3, 4, 5)}
        f = t[-1]
        res.append(f"B {Bq}: base {t[0] - f:.1f} · P3311 {t[1] - f:.1f} · P3312 {t[2] - f:.1f} · both {t[3] - f:.1f} · "
                   f"markov alone {t[4] - f:.1f} (P3311 {t[5] - f:.1f}) · flush {f:.1f}")
    print("[dspark] µs a 5-step chain after a cold 64 MiB read: " + " | ".join(res) +
          f" (floor: 5 × {VR * MR * 2 / 237e9 * 1e6:.0f} µs at 237 GB/s)")
elif not a.no_time and a.blk:
    res = []
    for Mt in (5, 20):
        rr = [[(i // BLK) % B, 1000 + i % BLK, 1000, (i // BLK) * BLK] for i in range(Mt)]
        for b in range(B):
            pp = torch.arange(1000 - WIN, 1000, dtype=torch.int32, device=dev)
            m.kv_ring(rnd(WIN, HD), pp, torch.full((WIN,), b, dtype=torch.int32, device=dev), INV, rg)
        us = []
        for on in (False, True):
            m.patch("dsp_attn_blk", on)
            us.append(m.t_attn(qa[:Mt].contiguous(), kb, rows_t(rr), rg, sink, INV, o[:Mt].contiguous()))
        m.patch("dsp_attn_blk", False)
        res.append(f"attn M {Mt} {us[0]:.1f} → {us[1]:.1f}")
    print("[dspark] µs base → P3115: " + " · ".join(res))
elif not a.no_time:
    res = []
    for Mt in (5, 20, 40):
        rr = [[(i // BLK) % B, 1000 + i % BLK, 1000, (i // BLK) * BLK] for i in range(Mt)]
        for b in range(B):
            pp = torch.arange(1000 - WIN, 1000, dtype=torch.int32, device=dev)
            m.kv_ring(rnd(WIN, HD), pp, torch.full((WIN,), b, dtype=torch.int32, device=dev), INV, rg)
        res.append(f"attn M {Mt} {m.t_attn(qa[:Mt].contiguous(), kb, rows_t(rr), rg, sink, INV, o[:Mt].contiguous()):.1f}")
    for Bq in (1, 4):
        z = torch.randn(Bq, 5 * VR, generator=g, device=dev)
        res.append(f"Markov B {Bq} {m.t_markov(z, 5 * VR, Bq, pv, 5, E, W):.1f}")
    for K in (6, 128):
        res.append(f"ring K {K} {m.t_kv_ring(rnd(K, HD), torch.arange(K, dtype=torch.int32, device=dev), torch.zeros(K, dtype=torch.int32, device=dev), INV, rg):.1f}")
    print("[dspark] µs: " + " · ".join(res) + f" (Markov floor: {VR * MR * 2 / 237e9 * 1e6:.0f} µs at 237 GB/s)")

print(f"[dspark] {'all passed' if not fails else 'FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
