#!/usr/bin/env python3
"""test_gemmlib.py — the format GEMM library (src/kernels/gemm, gemm.h; built for the test by tests/bind/gemmlib_inst.cu
with every format) on random weights, in any engine's tree (no checkpoint).
  python3 engine/tests/test_gemmlib.py [--fmt fp8b,a8,e8] [--no-time] [--only name,…]
Formats: fp8b (FP8 block, fp32 scales), a8 (MXFP8 W8A8), e8 (FP8 block, power-of-two scales: kGemmFp8e8). Per shape:
  1. vs torch (fp32, TF32 off) of the dequantized operands — the call's own quantized activation (gemm_act_quant's
     bytes; the dec kind at M ≤ 8 quantizes in the CTA, the same bytes by contract): |y − ref| ≤ ulp_bf16(ref) + 2^-20 ·
     Σ|x·w| at M 1 (decode), 100 (mid), 1024 (prefill)
  2. dec kind: rows alone (M 1) == the same rows of M 16 / M 100 calls; prefill kind: M 1024 == rows [0, 300) +
     [300, 1024) as two calls; dec == prefill where the format's rule is one for both kinds (e8) or the split is 1 —
     all bitwise
  3. kEpiGluQ == gemm_act_quant(kEpiGlu's rows), bitwise: dec M 6 / 100 (the quantization in the kernel and after it),
     prefill M 1024 (fp8b, a8; e8 runs gate_up without the glu epilogue)
  4. ms per call (--no-time: none) at decode M 1, mid M 64 (weights cold), prefill M 4096
--mx (Mistral 5 Nano, gemm_model().mx_bc + relu2_c 16; with --fmt "" these cases alone), against the fork's arithmetic in
torch (Mistral's vLLM fork @16916ca8):
  a. gemm_mx8_from_bf16 (the load of a BF16 + qscale weight, model.py:152-181) == torch's (w / s).clamp(±448) →
     float8_e4m3fn, bitwise: every finite bf16 at four scales + random rows
  b. gemm_act_quant under ActMxBc == the fork's rule in torch (wide_residual.py:85-112), bitwise, on random rows with
     planted blocks (tiny, zero, subnormal, amax 448·2^j); the blocks where ActMx's bytes differ are printed
  c. the Nano MXFP8 linears at their TP2 rank shapes (DSA q+k+v / o, indexer q_b, dense / shared w1 w2, mtp_linear;
     weights through (a)) at dec M 4 / 16 and prefill M 1024: vs torch of the dequantized operands (the bound of 1);
     kEpiRelu2 == torch's clamped ReLU² of the same call's kEpiBf16 rows, bitwise; dec M 4 from bf16 (the CTA's own
     quantization) == the same call on gemm_act_quant's bytes, bitwise"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fmt", default="fp8b,a8,e8")
ap.add_argument("--only", default="", help="comma list of shape names")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--mx", action="store_true", help="the Mistral 5 Nano cases (a–c above)")
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
FB, A8, E8 = 2, 3, 4
FMTS = {"fp8b": FB, "a8": A8, "e8": E8}
DEC, PF = 0, 1
BF16, F32, ADD, GLU, GLUQ = 0, 1, 2, 3, 4
E4 = torch.float8_e4m3fn

m = ext.load("gemmlib", ["tests/bind/gemmlib_inst.cu", "src/core/weights.cc"])
m.set_model(10.0, True, True, True, True)

# (name, weights of one call as [rows a part …], k, epilogue)
SHAPES = [
    ("q_a+kv_a", [[1536, 512]], 4096, BF16),
    ("o", [[4096]], 8192, BF16),
    ("q_b", [[8192]], 1536, F32),
    ("q+k+v", [[1024], [1024], [1024]], 2048, BF16),
    ("gate_up", [[4096]], 4096, GLUQ),
]


def exp2i(e):
    return torch.exp2(e.float() - 127)


def make_w(fmt, parts, k, glu):
    """random weights quantized the format's way → (handle, glu-less twin handle or None, dequantized fp32 [n, k])"""
    n = sum(parts)
    w = torch.randn(n, k, device="cuda") * 0.02
    if fmt == A8:
        g = w.view(n, k // 32, 32)
        sb = (torch.ceil(torch.log2(g.abs().amax(-1).clamp(min=2.0 ** -100) / 448)) + 127).clamp(0, 254)
        q = (g / exp2i(sb)[..., None]).clamp(-448, 448).to(E4)
        wd = (q.float() * exp2i(sb)[..., None]).view(n, k)
        qb, sc = q.view(n, k).view(torch.uint8).cpu(), [sb.to(torch.uint8).cpu()]
    else:
        qs, sc, wds = [], [], []
        r0 = 0
        for p in parts:
            g = w[r0:r0 + p].view(p // 128, 128, k // 128, 128)
            amax = g.abs().amax((1, 3)).clamp(min=2.0 ** -100)
            s = amax / 448 if fmt == FB else torch.exp2(torch.ceil(torch.log2(amax / 448)))
            q = (g / s[:, None, :, None]).clamp(-448, 448).to(E4)
            wds.append((q.float() * s[:, None, :, None]).view(p, k))
            qs.append(q.view(p, k))
            sc.append(s.float().cpu())
            r0 += p
        qb, wd = torch.cat(qs).view(torch.uint8).cpu(), torch.cat(wds)
    h = m.make(fmt, qb, sc, parts, glu, 0)
    hp = m.make(fmt, qb, sc, parts, 0, 0) if glu else None
    return h, hp, wd


def x_dq(fmt, q, qs):
    xd = q.view(E4).float()
    if fmt == FB:
        return xd * qs.repeat_interleave(128, 1)
    if fmt == A8:
        return xd * exp2i(qs).repeat_interleave(32, 1)
    return xd * exp2i(qs & 0xFF).repeat_interleave(128, 1)


def err(y, ref, A, f32):
    """max |y − ref| / (ulp_bf16(ref) + 2^-20 · Σ|x·w|) (fp32 outputs: / 2^-20 · Σ|x·w|) — pass ≤ 1"""
    tol = A * 2.0 ** -20
    if not f32:
        tol = tol + 2.0 ** (torch.floor(torch.log2(ref.abs().clamp(min=2.0 ** -126))) - 7)
    return ((y.float() - ref).abs() / tol).max().item()


def eq(u, v):
    return all(torch.equal(p.view(torch.uint8) if p.dtype != torch.uint8 else p,
                           r.view(torch.uint8) if r.dtype != torch.uint8 else r) for p, r in zip(u, v))


fails = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


only = set(a.only.split(",")) - {""}
for fname in [f for f in a.fmt.split(",") if f]:
    fmt = FMTS[fname]
    for name, wparts, k, epi in SHAPES:
        if only and name not in only:
            continue
        if fmt == E8 and epi in (GLU, GLUQ):  # (e8b: no SwiGLU epilogue — its gated ops are GemmPro / kEpiActQ)
            epi = BF16
        glu = 1 if epi in (GLU, GLUQ) else 0
        Ws = [make_w(fmt, p, k, glu) for p in wparts]
        hs, hp = [w[0] for w in Ws], [w[1] for w in Ws]
        epis = [epi] * len(hs)
        plain = [BF16 if epi in (GLU, GLUQ) else epi] * len(hs)
        hplain = hp if glu else hs
        print(f"{fname} {name}: k {k}, split {[m.info(h)[4] for h in hs]}")
        x = (torch.randn(4096, k, device="cuda")).bfloat16()
        # 1. vs torch
        worst = 0.0
        for kind, M in ((DEC, 1), (DEC, 100), (PF, 1024)):
            q, qs = m.act_quant(x[:M].contiguous(), fmt)
            xd = x_dq(fmt, q, qs)
            ys = m.run(kind, hplain, plain, x[:M].contiguous(), M)
            for y, (_, _, wd) in zip(ys, Ws):
                worst = max(worst, err(y, xd @ wd.T, xd.abs() @ wd.abs().T, epi == F32))
        check(worst <= 1, f"vs torch at M 1 / 100 / 1024: {worst:.3f} of the bound")
        # 2. bits
        y1 = m.run(DEC, hplain, plain, x[:1].contiguous(), 1)
        y16 = m.run(DEC, hplain, plain, x[:16].contiguous(), 16)
        y100 = m.run(DEC, hplain, plain, x[:100].contiguous(), 100)
        check(eq([u[:1] for u in y100], y1) and eq([u[:16] for u in y100], y16), "dec: rows alone == M 16 == M 100")
        yp = m.run(PF, hplain, plain, x[:1024].contiguous(), 1024)
        ya = m.run(PF, hplain, plain, x[:300].contiguous(), 300)
        yb = m.run(PF, hplain, plain, x[300:1024].contiguous(), 724)
        check(eq(yp, [torch.cat([u, v]) for u, v in zip(ya, yb)]), "prefill: M 1024 == [0, 300) + [300, 1024)")
        if fmt == E8 or all(m.info(h)[4] == 1 for h in hs):
            check(eq([u[:100] for u in yp], y100), "dec M 100 == prefill rows [0, 100)")
        # 3. kEpiGluQ
        if epi == GLUQ:
            for kind, M, gq in ((DEC, 6, True), (DEC, 100, True), (DEC, 100, False), (PF, 1024, True)):
                m.set_model(10.0, gq, True, True, True)
                g = m.run(kind, hs, [GLU], x[:M].contiguous(), M)[0]
                qq = m.run(kind, hs, [GLUQ], x[:M].contiguous(), M)
                check(eq(qq, m.act_quant(g.contiguous(), fmt)), f"{'dec' if kind == DEC else 'prefill'} M {M}"
                      f"{'' if gq else ' (gluq_dec off)'}: kEpiGluQ == act_quant(kEpiGlu)")
            m.set_model(10.0, True, True, True, True)
        # 4. ms
        if not a.no_time:
            t = [f"{lab} {m.bench(kind, hs, epis, x[:M].contiguous(), M, it, cold):.4f}"
                 for lab, kind, M, it, cold in (("dec M 1", DEC, 1, 50, True), ("mid M 64", DEC, 64, 50, True),
                                                ("prefill M 4096", PF, 4096, 10, False))]
            print(f"  ms: {' · '.join(t)} ({m.path(DEC, hs[0], 1, epi)}; {m.path(PF, hs[0], 4096, epi)})")
        for h in hs + [p for p in hp if p is not None]:
            m.release(h)


# ---- --mx: Mistral 5 Nano -----------------------------------------------------------------------------------------------
INV448 = torch.tensor(1.0 / 448.0, dtype=torch.float32, device="cuda")


def bc_quant(x):
    """the fork's MXFP8 activation rule (wide_residual.py:88-96) in torch: x [M, k] → (q uint8, e uint8 [M, k/32])"""
    M, k = x.shape
    g = x.float().view(M, k // 32, 32)
    b = (g.abs().amax(-1) * INV448).view(torch.int32)
    ex, mn = (b >> 23) & 0xFF, b & 0x7FFFFF
    e = torch.clamp(ex + ((mn != 0) & ((ex != 0) | (mn > 0x400000))).int(), max=254)
    inv = torch.where(e == 0, 0, (254 - e) << 23).int().view(torch.float32)
    q = (g * inv[..., None]).clamp(-448, 448).to(E4).view(torch.uint8).view(M, k)
    return q, e.to(torch.uint8)


def mx_ref_w(w16, s):
    """model.py:178-180: (bf16 w / fp32 s) clamped → float8_e4m3fn (torch's RNE), the exponent bytes of s"""
    n, k = w16.shape
    wf = w16.view(torch.bfloat16).float().view(n, k // 32, 32)
    q = (wf / s[..., None]).clamp(-448, 448).to(E4).view(torch.uint8).view(n, k)
    return q, ((s.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)


def relu2_ref(h):  # mlp.py:32-35 on the bf16 GEMM rows
    hf = h.float()
    c = 16.0 * torch.tanh(hf * 0.0625)
    r = torch.where(torch.isnan(c), c, c.clamp(min=0))
    return (r * r).bfloat16()


if a.mx:
    m.set_mx(True, 16.0)
    print("mx a. gemm_mx8_from_bf16 (the official load of BF16 + qscale)")
    allb = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    fin = ((allb.int() & 0x7F80) != 0x7F80)  # finite bf16
    v = allb[fin]  # 65,280 values: 2,040 rows of 32
    ws, ss = [], []
    for e2 in (-8, -3, 0, 4):
        ws.append(v.view(-1, 32))
        ss.append(torch.full((v.numel() // 32, 1), 2.0 ** e2))
    w16 = torch.cat(ws)
    sc = torch.cat(ss)
    wr = (torch.randn(512, 3072) * 0.02).bfloat16().view(torch.int16)
    sr = torch.exp2(torch.ceil(torch.log2(wr.view(torch.bfloat16).float().view(512, 96, 32).abs().amax(-1) / 448)))
    sr = sr * torch.where(torch.rand(512, 96) < 0.3, 0.5, 1.0)  # a third of the blocks clamp (as stored scales may)
    ok = True
    for w_, s_ in ((w16, sc.expand(-1, 1).contiguous()), (wr, sr.contiguous())):
        q, e = m.mx8_from_bf16(w_.contiguous(), s_)
        rq, re_ = mx_ref_w(w_.contiguous(), s_)
        ok = ok and torch.equal(q, rq) and torch.equal(e, re_)
    check(ok, f"every finite bf16 × 4 scales ({w16.numel()} values) + random 512 × 3072: bitwise")

    print("mx b. ActMxBc activation quantization")
    xb = (torch.randn(64, 3072, device="cuda") * torch.logspace(-3, 2, 64, device="cuda")[:, None]).bfloat16()
    xb[1, 0:32] = 1e-37  # tiny block (amax ≤ 448·2^-127)
    xb[2, 32:64] = 0.0
    xb[3, 64:96] = torch.tensor(9.2e-41).bfloat16()  # bf16 subnormals
    for j, e2 in enumerate((-12, -9, -5, 0, 3)):  # amax = 448 · 2^e2 exactly
        xb[4 + j, 96:128] = (torch.rand(32, device="cuda") * 448 * 2.0 ** e2).bfloat16()
        xb[4 + j, 96] = 448 * 2.0 ** e2
    q, qs = m.act_quant(xb, A8)
    rq, rs = bc_quant(xb)
    check(torch.equal(q, rq) and torch.equal(qs, rs), "gemm_act_quant (mx_bc) == the fork's rule in torch, bitwise")
    m.set_mx(False, 16.0)
    q0, qs0 = m.act_quant(xb, A8)
    m.set_mx(True, 16.0)
    dq = (q0.view(64, 96, 32) != q.view(64, 96, 32)).any(-1) | (qs0 != qs)
    print(f"  ActMx ≠ ActMxBc in {int(dq.sum())} of {dq.numel()} blocks: " + ", ".join(
        f"row {r} block {c} (amax {xb[r, 32 * c:32 * c + 32].float().abs().max().item():.3g}: scale {qs0[r, c].item()} / "
        f"{qs[r, c].item()}, q[0] {q0[r, 32 * c].item():#04x} / {q[r, 32 * c].item():#04x})"
        for r, c in dq.nonzero().tolist()[:6]))

    print("mx c. Nano MXFP8 linears (TP2 rank shapes)")
    RELU2 = 9
    NANO = [  # (name, [rows a weight] of one call, k, epilogue)
        ("dsa q+k+v", [4096, 256, 256], 3072, BF16),
        ("dsa o", [3072], 4096, BF16),
        ("indexer q_b", [512], 3072, BF16),
        ("dense w1", [6144], 3072, RELU2),
        ("dense w2", [3072], 6144, BF16),
        ("shared w1", [2048], 3072, RELU2),
        ("shared w2", [3072], 2048, BF16),
        ("mtp_linear", [3072], 6144, BF16),
    ]
    for name, rows, k, epi in NANO:
        hs, wds = [], []
        for n in rows:
            w16 = (torch.randn(n, k) * 0.02).bfloat16().view(torch.int16)
            s = torch.exp2(torch.ceil(torch.log2(w16.view(torch.bfloat16).float().view(n, k // 32, 32).abs().amax(-1)
                                                 .clamp(min=2.0 ** -100) / 448)))
            q, e = m.mx8_from_bf16(w16, s.contiguous())
            hs.append(m.make(A8, q, [e], [n], 0, 0))
            wds.append((q.view(E4).float().view(n, k // 32, 32) * exp2i(e)[..., None]).view(n, k).cuda())
        x = torch.randn(1024, k, device="cuda").bfloat16()
        worst, relu_ok, whole_ok = 0.0, True, True
        for kind, M in ((DEC, 4), (DEC, 16), (PF, 1024)):
            xm = x[:M].contiguous()
            q, qs = m.act_quant(xm, A8)
            xd = x_dq(A8, q, qs)
            ys = m.run(kind, hs, [BF16] * len(hs), xm, M)
            for y, wd in zip(ys, wds):
                worst = max(worst, err(y, xd @ wd.T, xd.abs() @ wd.abs().T, False))
            if epi == RELU2:
                yr = m.run(kind, hs, [RELU2] * len(hs), xm, M)
                relu_ok = relu_ok and all(torch.equal(a_.view(torch.int16), relu2_ref(b_).view(torch.int16))
                                          for a_, b_ in zip(yr, ys))
            if kind == DEC and M == 4:
                yq = m.run(kind, hs, [BF16] * len(hs), xm, M, q, qs)
                whole_ok = eq(ys, yq)
        print(f"  {name}: k {k}, split {[m.info(h)[4] for h in hs]}, {m.path(DEC, hs[0], 4, epi)} · "
              f"{m.path(PF, hs[0], 1024, epi)}")
        check(worst <= 1, f"{name} vs torch at dec M 4 / 16, prefill M 1024: {worst:.3f} of the bound")
        check(whole_ok, f"{name} dec M 4: the CTA's quantization == gemm_act_quant's bytes (bitwise)")
        if epi == RELU2:
            check(relu_ok, f"{name} kEpiRelu2 == torch clamped ReLU² of kEpiBf16 (bitwise, dec M 4 / 16, prefill 1024)")
        for h in hs:
            m.release(h)
    m.set_mx(False, 0.0)

print("all passed" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails))
sys.exit(1 if fails else 0)
