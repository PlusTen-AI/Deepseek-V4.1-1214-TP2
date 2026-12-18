#!/usr/bin/env python3
"""test_wres.py — the wide-residual library (src/kernels/wres, wres.h; built for the test by tests/bind/wreslib_k.cu at
Mistral 5 Nano's shape: hidden 3072, three streams) against the fork's arithmetic written in torch (Mistral's vLLM fork
@16916ca8, mistral_large5/nvidia/wide_residual.py:58-237: _fused_wide_read_rms_norm_kernel + _rms_norm_store), on
random rows, in any engine's tree (no checkpoint).
  python3 engine/tests/test_wres.py
  1. the factors: the write / retention factors (Triton's tl.sigmoid: ex2.approx + div.full) within 8 fp32 ulp of torch's
     sigmoid (the instructions themselves are not in torch: the kernel's values feed the reference below), the read
     factors (div_rn(1, 1 + expf)) == torch's 1 / (1 + exp(−x)), bitwise
  2. the boundaries a Nano block has, at T 4 / 16 (decode, verify) and 1024 (a prefill chunk) — init + read (the
     embedding rows, the first GDP read), write + read quantized only (an FFN read: dense / shared w1), write of routed +
     shared + two reads (a mixer read and the shortcut read), write + read stored and quantized (a DSA read), write +
     the readout: streams, normed rows, MXFP8 bytes and scales == the reference, bitwise (the Σx² in the kernel's order,
     wres.h; the rsqrt is libdevice rsqrtf as the fork's tldevice.rsqrt — torch.rsqrt differs from it in the last bit on
     a few rows); rows of T 4 == the same rows of T 1024 (batch-invariant)"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

torch.manual_seed(0)
m = ext.load("wreslib", ["tests/bind/wreslib_k.cu"])
H, NS = m.hidden(), 3
NW = H // 256
MF = 0.1
E4 = torch.float8_e4m3fn
INV448 = torch.tensor(1.0 / 448.0, dtype=torch.float32, device="cuda")
fails = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def bfr(x):
    return x.bfloat16().float()


def fma(a, b, c):  # fp32 fma: the exact product in fp64, one sum, rounded to fp32 (see wres.h on the rare double rounding)
    return (a.double() * b.double() + c.double()).float()


def ulps(a, b):
    ia, ib = a.view(torch.int32).long(), b.view(torch.int32).long()
    return (ia - ib).abs().max().item()


def read_ref(x, f, w, eps=1e-5):
    """x fp32 [T, NS, H] (bf16 values), f fp32 [NS] (bf16 read factors), w bf16 [H] → y bf16 [T, H] (wres.h order)"""
    T = x.shape[0]
    mix = torch.zeros(T, H, device="cuda")
    for s in range(NS):
        mix = fma(f[s].expand(T, H), x[:, s], mix)
    a = bfr(mix)
    p = (a * a).view(T, NW, 32, 8)
    loc = p[..., 0]
    for j in range(1, 8):
        loc = loc + p[..., j]
    while loc.shape[-1] > 1:  # the xor butterfly 16, 8, 4, 2, 1
        h = loc.shape[-1] // 2
        loc = loc[..., :h] + loc[..., h:]
    red = loc[..., 0]
    t = red[:, 0]
    for i in range(1, NW):
        t = t + red[:, i]
    # div_rn by H: a tensor divisor (torch divides by a python scalar as a multiply by its reciprocal)
    v = t / torch.full_like(t, float(H))
    rs = m.rsqrt_dev((v + torch.tensor(eps, dtype=torch.float32)).contiguous())  # libdevice rsqrtf
    return ((a * rs[:, None]) * w.float()).bfloat16()


def bc_quant(y):
    """the fork's MXFP8 rule (wide_residual.py:88-96): y bf16 [T, H] → (q uint8 [T, H], e uint8 [T, H/32])"""
    T = y.shape[0]
    g = y.float().view(T, H // 32, 32)
    b = (g.abs().amax(-1) * INV448).view(torch.int32)
    ex, mn = (b >> 23) & 0xFF, b & 0x7FFFFF
    e = torch.clamp(ex + ((mn != 0) & ((ex != 0) | (mn > 0x400000))).int(), max=254)
    inv = torch.where(e == 0, 0, (254 - e) << 23).int().view(torch.float32)
    return (g * inv[..., None]).clamp(-448, 448).to(E4).view(torch.uint8).view(T, H), e.to(torch.uint8)


def logits(scale):
    return (torch.randn(NS, device="cuda") * scale).bfloat16().float()


# ---- 1. factors --------------------------------------------------------------------------------------------------------
print("1. factors")
L = torch.tensor([0.0, -7.25, 9.5], device="cuda")
Ls = torch.cat([L, (torch.randn(297, device="cuda") * 4).bfloat16().float()])
wmax = rmax = 0
rbits = True
for i in range(0, Ls.numel(), NS):
    l_ = Ls[i:i + NS].contiguous()
    fct = m.factors(l_, MF)
    wmax = max(wmax, ulps(fct[0], (2 * torch.sigmoid(l_))))
    rmax = max(rmax, ulps(fct[1], (1 - MF * torch.sigmoid(-l_))))
    rbits = rbits and torch.equal(fct[2], 1.0 / (1.0 + torch.exp(-l_))) and torch.equal(fct[3], bfr(fct[2]))
check(wmax <= 8 and rmax <= 8, f"write / retention factors within 8 ulp of torch's sigmoid (max {wmax} / {rmax} ulp)")
check(rbits, "read factors == torch 1 / (1 + exp(-x)), bitwise")
vv = torch.rand(1 << 20, device="cuda") * 4 + 0.01
print(f"  (info) torch.rsqrt vs libdevice rsqrtf on 2^20 values in (0.01, 4): "
      f"{int((torch.rsqrt(vv) != m.rsqrt_dev(vv)).sum())} differ")


# ---- 2. boundaries -----------------------------------------------------------------------------------------------------
def streams(T):
    sc = torch.tensor([1.0, 8.0, 0.125], device="cuda")
    S = torch.randn(T, NS, H, device="cuda") * sc[None, :, None]
    S[:, :, 7] *= 40  # an outlier column
    return S.bfloat16().view(T, NS * H)


def norm_w():
    w = 1 + 0.2 * torch.randn(H, device="cuda")
    w[5 * 32:6 * 32] = 1e-37  # a block whose normed values sit below 448 · 2^-127 (ActMxBc e 0: zeros)
    return w.bfloat16()


def write_ref(S, om, ka, u, u2):
    """S bf16 [T, NS·H] → the written streams fp32 [T, NS, H] (bf16 values)"""
    T = S.shape[0]
    fw = m.factors(om.contiguous(), MF)[0]
    fr = m.factors(ka.contiguous(), MF)[1]
    uu = u.float() if u2 is None else u.float() + u2.float()
    x = S.float().view(T, NS, H)
    return torch.stack([bfr(fma(uu, fw[s].expand(T, H), x[:, s] * fr[s])) for s in range(NS)], 1)


def diag(name, T, i, got, y, X, f, w):
    """where a normed row differs: elements, bf16 ulps, how many in the tiny block, and against variants of the reference"""
    d = got.view(torch.int16).int() - y.view(torch.int16).int()
    bad = d != 0
    tiny = torch.zeros_like(bad)
    tiny[:, 160:192] = True
    print(f"    {name} T {T} read {i}: {int(bad.sum())} of {bad.numel()} differ (max {int(d.abs().max())} bf16 ulp; "
          f"{int((bad & tiny).sum())} in the tiny-weight block; rows {int(bad.any(1).sum())}); e.g. "
          + ", ".join(f"[{r},{c}] {got[r, c].item():.6g} vs {y[r, c].item():.6g}" for r, c in bad.nonzero().tolist()[:4]))
    T_ = X.shape[0]
    mix = torch.zeros(T_, H, device="cuda")
    for s_ in range(NS):
        mix = fma(f[s_].expand(T_, H), X[:, s_], mix)
    a = bfr(mix)
    t = (a.double() ** 2).sum(1)  # the exact-order-free sum, to see whether the order is the cause
    v = (t / H).float()
    for lab, rs in (("torch.rsqrt", torch.rsqrt(v + 1e-5)), ("1/sqrt", 1 / torch.sqrt(v + 1e-5)),
                    ("fp64 rsqrt", (1 / torch.sqrt(v.double() + 1e-5)).float())):
        yv = ((a * rs[:, None]) * w.float()).bfloat16()
        print(f"      vs reference with fp64 Σ and {lab}: {int((got.view(torch.int16) != yv.view(torch.int16)).sum())} differ")


CASES = [  # (name, init, write, u2, reads: [(store y, quant)])
    ("init + read (embedding rows, first GDP read)", True, False, False, [(1, 0)]),
    ("write + read quantized only (FFN read: dense / shared w1)", False, True, False, [(0, 1)]),
    ("write routed + shared + two reads (mixer read, shortcut read)", False, True, True, [(1, 0), (1, 0)]),
    ("write + read stored and quantized (DSA read)", False, True, False, [(1, 1)]),
    ("write + readout (lm_head input)", False, True, False, [(1, 0)]),
]
print("2. boundaries (T 4 / 16 / 1024)")
for name, init, write, two, rds in CASES:
    ok, inv = True, True
    keep = {}
    for T in (1024, 4, 16):
        torch.cuda.manual_seed(1)  # the same inputs at every T (rows 0 … T−1)
        S0 = streams(1024)[:T].contiguous()
        x0 = (torch.randn(1024, H, device="cuda") * 0.5).bfloat16()[:T].contiguous()
        u = (torch.randn(1024, H, device="cuda") * 2).bfloat16()[:T].contiguous()
        u2 = (torch.randn(1024, H, device="cuda") * 2).bfloat16()[:T].contiguous()
        om, ka = logits(2), logits(3) + 6
        rho = [logits(2) for _ in rds]
        ws = [norm_w() for _ in rds]
        S = S0.clone()
        out = m.step(S, init=x0 if init else None, omega=om if write else None, kappa=ka if write else None,
                     max_forget=MF, u=u if write else None, u2=u2 if (write and two) else None, rho=rho, w=ws,
                     store_y=[r[0] for r in rds], quant=[r[1] for r in rds])
        if init:
            X = x0.float()[:, None, :].expand(T, NS, H)
        elif write:
            X = write_ref(S0, om, ka, u, u2 if two else None)
        else:
            X = S0.float().view(T, NS, H)
        ok = ok and torch.equal(S.view(T, NS, H).float(), X)
        for i, (sy, qz) in enumerate(rds):
            f = m.factors(rho[i].contiguous(), MF)[3]
            y = read_ref(X, f, ws[i])
            if sy:
                same = torch.equal(out[3 * i].view(torch.int16), y.view(torch.int16))
                if not same:
                    diag(name, T, i, out[3 * i], y, X, f, ws[i])
                ok = ok and same
            if qz:
                q, e = bc_quant(y)
                ok = ok and torch.equal(out[3 * i + 1], q) and torch.equal(out[3 * i + 2], e)
        if T == 1024:
            keep = [S] + out
        else:
            inv = inv and all(torch.equal(a_[:T].view(torch.uint8) if a_.numel() else a_, b_.view(torch.uint8)
                                          if b_.numel() else b_) for a_, b_ in zip(keep, [S] + out))
    check(ok, f"{name}: streams, normed rows, MXFP8 bytes / scales == reference (bitwise)")
    check(inv, f"{name}: rows of T 4 / 16 == the same rows of T 1024")

print("all passed" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails))
sys.exit(1 if fails else 0)
