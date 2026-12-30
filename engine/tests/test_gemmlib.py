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
     quantization) == the same call on gemm_act_quant's bytes, bitwise
--nv4 (kGemmNv4A4, NVFP4 W4A4 — Muse Glimmer 1.5's dense FFN: gate‖up glu 2·19968 / 2·9984 × 6656, down 6656 × 19968 /
9984 at TP1 / TP2; glu_limit +inf as Glimmer; with --fmt "" these cases alone):
  n1. gemm_act_quant_nv4 == upstream vLLM ref_nvfp4_quant in torch (GLM test_moe.py ref_quant), bitwise (e2m1 values and
      scale bytes) on random rows with planted blocks (zero, tiny: zero / subnormal scales, huge: the 448 clamp)
  n2. exact sums (weight scales 0.75 / 1 / 1.5 + zeros, activation codes |v| ≤ 2 at scale 1: every partial sum a
      multiple of 2^-4 below 2^19, exact in any order and under the MMA's round-toward-zero step) — bitwise torch's
      formula: kEpiBf16 (α), kEpiF32, kEpiAdd, kEpiGlu (α0 ≠ α1, glu_limit +inf and 10), kEpiGluQ (== ref_quant of the
      reference h with the next weight's gs) at dec M 1 / 4 / 16 / 64 and prefill M 200; dec == prefill (split 1)
  n3. random weights (realistic scale bytes incl. subnormal / zero), the call's own NVFP4 activation: |y − ref| ≤
      ulp_bf16(ref) + 2^-17 · Σ|x·w| (2^-17, not 2^-20: GB10's mxf4nvf4 step value is the exact product sum rounded
      toward zero — glm53-s1 mxfp4/api.md — a biased error per k64 step; one wrong code or scale moves an output by
      about Σ|x·w| / k, ≥ 2^-15 of it at these k) at dec M 1 / 4 / 16 / 64 and prefill M 1024; rows alone == M 64;
      prefill M 1024 == [0, 300) + [300, 1024); dec M 64 == prefill rows [0, 64); kEpiGluQ == act_quant_nv4(kEpiGlu)
      with the next weight's gs
  n4. --nv4-model: the checkpoint's layers through gemm_upload (a table of their FFN tensors, world 1 and 2, every
      rank): α / gs / rgs == SGLang's factors from the stored scalars (exact); gate, up, down each vs torch of the
      stored codes and scales (n3's bound); glu == SwiGLU of the separate gate / up calls and kEpiGluQ ==
      act_quant_nv4 of it (bitwise, where gate / up share their scalars); TP2 gate‖up rows == the TP1 call's (bitwise)
  n6. --nv4-dump (with --nv4-model): Glimmer's reference dumps (tools/ref/mg15_ref.py, --tp 1 --ffn a4: the official
      W4A4 arithmetic in torch), detail layers 0 / 3 / 48 / 51 at world 1, each op fed the dump's own input (W4A4 codes
      flip on any input change: no chained comparison): act_quant_nv4(m) == mq / ms and act_quant_nv4(u) == uq / us
      (values and scale bytes; code bytes printed); gate‖up on mq / ms and down on uq / us vs torch of those codes and the
      stored weights (n3's bound); down dec == prefill rows; the share of elements bitwise the dump's gu / u / uq / us / z
      printed (its sums are torch's order)
  n5. ms (pre-quantized activations, as the FFN feeds them): dec M 1 / 4 / 16 / 64 (weights cold) and prefill M 8192
      at the TP1 / TP2 shapes, with the floor of the same call (bytes ÷ 237.6 GB/s, FLOPs ÷ 412.6 TFLOPS)
  n7. the dec kind above 64 rows (token tiles of 32, launches of ≤ 128 rows — verify steps of 5+ sequences): row 127
      alone == M 97 == M 128 == M 200 == prefill rows, bitwise; M 128 vs torch (n3's bound); kEpiGluQ at M 128 / 200 ==
      act_quant_nv4(kEpiGlu) == prefill's; ms at dec M 128 / 256 (cold) vs the floor (a launch reads the weights once)
  n8. prefill forms (test_nv4_pf forces one): every form (0 = k_pf, 1 = P2920 k_pf2 128 × 128 2 CTAs an SM, 4 = P2921 k_pf4 256 × 128 warp-specialized,
      5 = form 4 + P2922 gluq through shared memory)
      bitwise k_pf at prefill M 8192 / 1000 / 129 on every epilogue (glu, gluq, the plain twin's bf16 / f32 / add; down
      bf16 / f32 / add) at n2's shapes and an odd one (832 rows, k 768: partial tiles, an odd count of scale groups); ms
      at prefill M 8192 on n5's shapes with the floor (FLOPs ÷ 412.6 TFLOPS and ÷ the measured 4X rate); the knockouts
      timed (form + 10 · KO, KO bits 1 no MMA, 2 no staging, 4 no epilogue: 44 timed here) and form 4 with kEpiGlu
  n9. P2923 nv4_dec_pf (test_nv4_dec forces a path: −1 the dec kernel's 128-row passes, 1 / 4 / 5 a prefill form, −2
      the rule with the switch on): dec kind at M 16 … 256 (partial token tiles) on every epilogue == the dec kernel's
      64-row passes, bitwise, for forms 1 / 4 / 5 and the rule — the four FFN shapes (glu weights also as their plain
      twin), an odd split-1 shape (832 × 768) and the same shape at its own split 3 (the route keeps the dec kernel);
      the rule's paths named (glu past 128 rows form 5; plain 33 … 64 / 97 … 128 form 4, past 128 form 1);
      ms of every path at dec M 16 / 32 / 48 / 64 / 96 / 128 / 192 / 256 (cold, gate rms 3) vs the floor (the weights
      once)
  n10. the muse-inference hooks (GemmLin::os_div / glu_f32, Muse Glimmer — default off, so n1 … n9 are the base's
      bits): gemm_act_quant_nv4 with os_div == Meta muse-inference's quantizer (executorch backends/cuda nvfp4_tensor.py
      _activation_reference: os = fl(gs / bs), +0 codes where bs = 0) on n1's planted rows, the zero-scale blocks' code
      bytes 0; n2's exact gate‖up with glu_f32: kEpiGlu == bf16(fl(fl(g / fl(1 + exp(−g))) · u)) on the fp32 halves
      g = fl(acc · α0), u = fl(acc · α1) (nvfp4_gated_gemm.py _silu_mul) and kEpiGluQ (qnext os_div) == the muse
      quantizer of that h — dec M 1 / 4 / 16 / 64 (the dec kernel and P2923's forms 1 / 4 / 5 at M 64) and prefill M 200
      in every prefill form (0 / 1 / 4 / 5), bitwise
--nv4-cases: a comma list of n1 … n10 (default all)
--mx8pf (mxfp8_a8 prefill form 6: gemm_model().pf_mx4, P2941, gemm_pfmx4.cuh — Muse Glimmer 1.5's vision
tower: qkv 4608 × 1536, proj 1536 × 1536, fc2 1536 × 8960 with a bias row; with --fmt "" these cases alone):
  p1. form 6 (k_pfmx4) == form 5 (k_pfmx, the rule's form before it), bitwise
      (test_pf_cfg forces a form), on a pre-quantized activation: the plain weight's bf16 / f32 / add (e [M, n]) / add with
      lde 0 (a bias row: the tower's) / relu2, a glu weight's glu / gluq — at prefill M 16384 (qkv, proj) / 4096 (fc2,
      glu) / 1000 / 129, an odd shape (832 × 640: a partial 256-row tile, 5 scale groups; glu without gluq) at M 1000 /
      200 / 129, three weights in one call (1024 each, k 2048) at M 1000 / 129; the rule's path with the switch (qkv's
      and fc2's weights at M 16384 / 4096 / 1024: form 6 at k ≥ 4096 only)
  p2. ms (pre-quantized activation, kEpiAdd with a bias row as the tower calls them; warm weights) of forms 5 / 6 at
      the tower's shapes — qkv / proj M 16384 (the 128 × 128-patch image) and 1024 (32 × 32), fc2 M 4096 (an MLP pass)
      and 1024 — beside the floor (FLOPs ÷ 206 TFLOPS, the MXFP8 MMA rate measured on GB10); --mx8pf-ko: at M 16384 /
      4096 also form 6's knockouts 16 (no MMA), 26 (no staging), 46 (no epilogue)
  p3. ms at Mistral 5 Nano's prefill calls (its TP2 / TP1 rank shapes, lanes of 2048 rows, TP2 dsa.wo SP 1024; ActMxBc,
      relu2 c 16; cold weights) of forms 5 / 6 / 6 without the epilogue / 7 / 17 (P1065 k_pfmxw) on the input the engine
      gives (pre-quantized or bf16: the call's own quantization, timed beside on form 5) — with the floor (÷ 206 TFLOPS)
  p4. forms 7 / 17 (P1065 k_pfmxw: one tile a CTA / persistent) == form 5 (k_pfmx), bitwise, on a pre-quantized
      activation (ActMxBc, relu2 c 16): bf16 / relu2 / add / add with lde 0 at Nano shapes (dsa.qkv M 2048 / 1000 / 129,
      sh.w2 M 2048 / 777, dense.w2 M 2048, dsa.iq M 2048 / 129), an odd shape (832 × 640: a partial 256-row tile) at
      M 1000 / 200 / 129, three weights in one call (1024 each, k 2048) at M 1000 / 129; the rule's path with P1065
--mx8pf-cases: a comma list of p1 … p4 (default p1, p2)"""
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
ap.add_argument("--nv4", action="store_true", help="the kGemmNv4A4 cases (n1–n5 below; with --fmt '' these alone)")
ap.add_argument("--nv4-model", default="", help="--nv4: the NVFP4 checkpoint folder (Muse Glimmer 1.5): real FFN layers")
ap.add_argument("--nv4-layers", default="0,51", help="--nv4-model: the layers (n4)")
ap.add_argument("--nv4-dump", default="", help="--nv4-model: s1's reference dump folder (n6), e.g. /work/ref/s1")
ap.add_argument("--nv4-dump-names", default="short,doc_long", help="--nv4-dump: the prompts")
ap.add_argument("--nv4-cases", default="n1,n2,n3,n4,n5,n6,n7,n8,n9,n10", help="--nv4: the cases to run")
ap.add_argument("--mx8pf", action="store_true", help="the mxfp8_a8 prefill form cases (p1–p2 below; with --fmt '' these alone)")
ap.add_argument("--mx8pf-cases", default="p1,p2", help="--mx8pf: the cases to run (p1 … p4)")
ap.add_argument("--mx8pf-ko", action="store_true", help="--mx8pf p2: form 6's knockouts too")
ap.add_argument("--e8ws", action="store_true", help="P1030 e8_ws cases (w1–w2 below; with --fmt '' these alone)")
ap.add_argument("--e8ws-cases", default="w1,w2", help="--e8ws: the cases to run")
ap.add_argument("--e8ws-shapes", default="", help="--e8ws w2: the shapes timed (default all), e.g. o.swa,o.dsa")
ap.add_argument("--e8ws-forms", default="", help="--e8ws w2: the forms timed (default all), e.g. ws per")
ap.add_argument("--nv4-g-rms", type=float, default=0.0,
                help="n8: only the gate‖up timing, with α scaled so the gate values' rms is this (0: n8 as described)")
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
FB, A8, E8 = 2, 3, 4
FMTS = {"fp8b": FB, "a8": A8, "e8": E8}
DEC, PF = 0, 1
BF16, F32, ADD, GLU, GLUQ = 0, 1, 2, 3, 4
E4 = torch.float8_e4m3fn

m = ext.load("gemmlib", ["tests/bind/gemmlib_inst.cu", "src/core/weights.cc"], log="/tmp/build-gemmlib.log")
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

# ---- --nv4: kGemmNv4A4 (Muse Glimmer 1.5's dense FFN) -------------------------------------------------------------------
if a.nv4:
    import json
    import struct
    NV4 = 6
    E4N = torch.float8_e4m3fn
    FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32,
                       device="cuda")
    INF = float("inf")
    m.set_model(INF, True, True, True, True)
    gen = torch.Generator(device="cuda").manual_seed(19)

    def f32(v):  # a Python float holding an fp32 value exactly
        return float(torch.tensor(v, dtype=torch.float32))

    def vals(codes):  # e2m1 codes [R, C/2] (lower k in the low nibble) → values fp32 [R, C]
        return torch.stack([FP4[(codes & 15).long()], FP4[(codes >> 4).long()]], -1).reshape(codes.shape[0], -1)

    def deq(codes, sc):  # GLM test_moe.py deq_w: e2m1 · e4m3, exact
        return vals(codes) * sc.view(E4N).float().repeat_interleave(16, dim=1)

    def ref_quant(x, gs, div=False):
        """GLM test_moe.py ref_quant = upstream vLLM ref_nvfp4_quant on fp32 rows: e2m1 values [R, C] and the e4m3
        block scale bytes [R, C/16]; gs = 1 / input_scale (fp32). div: Meta muse-inference's multiplier fl(gs / bs)
        (nvfp4_tensor.py _activation_reference) instead of 1 / (bs · (1 / gs))"""
        R, C = x.shape
        xb = x.float().reshape(R, C // 16, 16)
        gs = torch.tensor(gs, dtype=torch.float32, device=x.device)
        vmax = xb.abs().amax(-1, keepdim=True)
        sc = gs * (vmax * (1.0 / 6.0))
        sc = torch.clamp(sc, max=448, min=-448).to(E4N)
        scf = sc.float()
        rgs = 1.0 / gs
        os_ = torch.where(scf == 0, torch.zeros_like(scf),
                          gs / torch.where(scf == 0, torch.ones_like(scf), scf) if div else 1.0 / (scf * rgs))
        y = torch.clamp(xb * os_, -6.0, 6.0).reshape(R, C)
        aa = y.abs()
        q = torch.zeros_like(aa)
        for lo, hi, v, incl in ((0.25, 0.75, 0.5, (False, False)), (0.75, 1.25, 1.0, (True, True)),
                                (1.25, 1.75, 1.5, (False, False)), (1.75, 2.5, 2.0, (True, True)),
                                (2.5, 3.5, 3.0, (False, False)), (3.5, 5.0, 4.0, (True, True))):
            msk = ((aa >= lo) if incl[0] else (aa > lo)) & ((aa <= hi) if incl[1] else (aa < hi))
            q = torch.where(msk, torch.full_like(aa, v), q)
        q = torch.where(aa > 5.0, torch.full_like(aa, 6.0), q) * torch.sign(y)
        return q, sc.reshape(R, C // 16).view(torch.uint8)

    def qeq(q, qs, rq, rs):  # the call's (codes, scale bytes) == the reference's (values, scale bytes)
        return bool((vals(q) == rq).all()) and torch.equal(qs, rs)

    def bfv(t):
        return t.to(torch.bfloat16).float()

    def glu_ref(g, u, lim):  # GLM moe.cu swiglu on bf16 values: bf16(silu(min(g, L)) · clamp(u, ±L)), one rounding
        g, u = torch.clamp(g, max=lim), torch.clamp(u, -lim, lim)
        return bfv(g / (1 + torch.exp(-g)) * u)

    def err4(y, ref, A, f32_):  # n3's bound: ulp_bf16(ref) + 2^-17 · Σ|x·w| (fp32 outputs: the second term)
        tol = A * 2.0 ** -17
        if not f32_:
            tol = tol + 2.0 ** (torch.floor(torch.log2(ref.abs().clamp(min=2.0 ** -126))) - 7)
        return ((y.float() - ref).abs() / tol).max().item()

    def w_exact(n, k):  # scales 0.75 / 1 / 1.5 (+ 0.3 % zeros), any codes
        c = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=gen)
        s = torch.tensor([0x34, 0x38, 0x3C], dtype=torch.uint8, device="cuda")[
            torch.randint(0, 3, (n, k // 16), device="cuda", generator=gen)]
        s = torch.where(torch.rand(s.shape, device="cuda", generator=gen) < 0.003, torch.zeros_like(s), s)
        return c, s

    def x_exact(M, k):  # codes |v| ≤ 2 (0–4, 8–12), scale bytes 1.0
        lut = torch.tensor([0, 1, 2, 3, 4, 8, 9, 10, 11, 12], dtype=torch.uint8, device="cuda")
        c = lut[torch.randint(0, 10, (M, k), device="cuda", generator=gen)]
        return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous(), torch.full((M, k // 16), 0x38, dtype=torch.uint8,
                                                                         device="cuda")

    def w_rand(n, k):  # scale bytes 0.25 … 4 with 0.2 % zero and 0.2 % subnormal (codes 1–7), any codes
        c = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=gen)
        s = torch.randint(0x28, 0x49, (n, k // 16), dtype=torch.uint8, device="cuda", generator=gen)
        u = torch.rand(s.shape, device="cuda", generator=gen)
        s = torch.where(u < 0.002, torch.zeros_like(s), s)
        sub = torch.randint(1, 8, s.shape, dtype=torch.uint8, device="cuda", generator=gen)
        return c, torch.where((u >= 0.002) & (u < 0.004), sub, s)

    def mk(c, s, a0, a1, gs, glu):
        return m.make_nv4(c.cpu(), s.cpu(), a0, a1, gs, glu, 0)

    NC = set(a.nv4_cases.split(","))
    IS = 0.02
    # (name, glu rows n or plain rows, k) — Glimmer's FFN per rank: TP2 gate‖up / down, TP1 down (the longest K)
    if "n1" in NC:
        print("nv4 n1. activation quantization (gemm_act_quant_nv4) vs vLLM ref_nvfp4_quant")
        hq = mk(*w_exact(64, 6656), 1.0, 1.0, f32(1 / 0.02), 0)
        xq = (torch.randn(256, 6656, device="cuda", generator=gen) * torch.logspace(-2, 1.5, 256, device="cuda")[:, None])
        xq[0, 0:16] = 0.0
        xq[1, 16:32] = 1e-6   # gs·amax/6 below the smallest subnormal: scale 0
        xq[2, 32:48] = 1e-3   # subnormal e4m3 scale (gs·amax/6 below 2^-6)
        xq[3, 48:64] = 4.0e2  # gs·amax/6 > 448: clamped
        xq[4, 64:80] = -3.0
        xq = xq.bfloat16()
        q, qs = m.act_quant_nv4(xq, hq)
        rq, rs = ref_quant(xq.float(), f32(1 / 0.02))
        check(qeq(q, qs, rq, rs), "gemm_act_quant_nv4 == ref_nvfp4_quant (values and scale bytes), 256 × 6656 rows")
        m.release(hq)

    SH = [("tp2 gate_up", 19968, 6656, True), ("tp2 down", 6656, 9984, False), ("tp1 down", 6656, 19968, False)]
    if "n2" in NC:
        print("nv4 n2. exact sums: bitwise the formula")
        A0, A1, GSD = f32(0.0123), f32(0.0171), f32(1 / 0.02)
        for name, n, k, glu in SH:
            c, s = w_exact(n, k)
            wd = deq(c, s)
            hg = mk(c, s, A0, A1, f32(1 / 0.02), 1 if glu else 0)
            hl = mk(c, s, A0, A0, f32(1 / 0.02), 0) if glu else hg  # the plain twin (rows [gate ‖ up], α0)
            hn = mk(*w_exact(64, n // 2 if glu else n), 1.0, 1.0, GSD, 0) if glu else None  # the next weight (gs)
            q, qs = x_exact(200, k)
            acc = deq(q, qs) @ wd.T  # exact
            e = (torch.randn(200, n, device="cuda", generator=gen)).bfloat16()
            xdum = torch.zeros(200, k, device="cuda").bfloat16()
            ok = {"bf16": True, "f32": True, "add": True, "glu": True, "glu10": True, "gluq": True, "dec=pf": True}
            for kind, M in ((DEC, 1), (DEC, 4), (DEC, 16), (DEC, 64), (PF, 200)):
                qm, sm, xm, em = q[:M].contiguous(), qs[:M].contiguous(), xdum[:M].contiguous(), e[:M].contiguous()
                am = acc[:M]
                yb = m.run_nv4(kind, hl, BF16, xm, M, qm, sm)[0]
                ok["bf16"] &= torch.equal(yb.float(), bfv(am * A0))
                ok["f32"] &= torch.equal(m.run_nv4(kind, hl, F32, xm, M, qm, sm)[0], am * A0)
                ok["add"] &= torch.equal(m.run_nv4(kind, hl, ADD, xm, M, qm, sm, em)[0].float(), bfv(bfv(am * A0) + em.float()))
                if glu:
                    d = n // 2
                    gr, ur = bfv(am[:, :d] * A0), bfv(am[:, d:] * A1)
                    href = glu_ref(gr, ur, INF)
                    ok["glu"] &= torch.equal(m.run_nv4(kind, hg, GLU, xm, M, qm, sm)[0].float(), href)
                    m.set_model(10.0, True, True, True, True)
                    ok["glu10"] &= torch.equal(m.run_nv4(kind, hg, GLU, xm, M, qm, sm)[0].float(), glu_ref(gr, ur, 10.0))
                    m.set_model(INF, True, True, True, True)
                    gq, gs_ = m.run_nv4(kind, hg, GLUQ, xm, M, qm, sm, qnext=hn)
                    ok["gluq"] &= qeq(gq, gs_, *ref_quant(href, GSD))
                if kind == DEC and M == 64:
                    y64 = yb
            ok["dec=pf"] = torch.equal(m.run_nv4(PF, hl, BF16, xdum, 200, q, qs)[0][:64], y64)
            for kk, v in ok.items():
                if glu or kk in ("bf16", "f32", "add", "dec=pf"):
                    check(v, f"{name} exact: {kk} bitwise (dec M 1 / 4 / 16 / 64, prefill M 200)")
            print(f"  {name}: {m.path(DEC, hg, 64, BF16)} · {m.path(PF, hg, 200, BF16)}")
            for h in {hg, hl} | ({hn} if hn is not None else set()):
                m.release(h)

    if "n3" in NC:
        print("nv4 n3. random weights vs torch (bound), bits")
        for name, n, k, glu in SH:
            c, s = w_rand(n, k)
            wd = deq(c, s)
            al = f32(0.004)
            hg = mk(c, s, al, al, f32(1 / IS), 1 if glu else 0)
            hl = mk(c, s, al, al, f32(1 / IS), 0) if glu else hg
            hn = mk(*w_rand(64, n // 2), 1.0, 1.0, f32(1 / 0.05), 0) if glu else None
            x = torch.randn(1024, k, device="cuda", generator=gen).bfloat16()
            q, qs = m.act_quant_nv4(x, hl)
            xd = deq(q, qs)
            xdum = torch.zeros(1024, k, device="cuda").bfloat16()

            def run(kind, h, epi, r0, r1, qn=-1):  # rows [r0, r1) of the pre-quantized activation
                return m.run_nv4(kind, h, epi, xdum[r0:r1].contiguous(), r1 - r0, q[r0:r1].contiguous(),
                                 qs[r0:r1].contiguous(), qnext=qn)
            worst = 0.0
            for kind, M in ((DEC, 1), (DEC, 4), (DEC, 16), (DEC, 64), (PF, 1024)):
                y = run(kind, hl, BF16, 0, M)[0]
                worst = max(worst, err4(y, (xd[:M] @ wd.T) * al, (xd[:M].abs() @ wd.abs().T) * al, False))
            check(worst <= 1, f"{name} vs torch at dec M 1 / 4 / 16 / 64, prefill M 1024: {worst:.3f} of the bound")
            y1, y64, yp = run(DEC, hl, BF16, 0, 1)[0], run(DEC, hl, BF16, 0, 64)[0], run(PF, hl, BF16, 0, 1024)[0]
            ya, yb_ = run(PF, hl, BF16, 0, 300)[0], run(PF, hl, BF16, 300, 1024)[0]
            check(torch.equal(y64[:1], y1) and torch.equal(yp, torch.cat([ya, yb_])) and torch.equal(yp[:64], y64),
                  f"{name}: rows alone == M 64; prefill 1024 == 300 + 724; dec M 64 == prefill rows [0, 64)")
            if k <= 16384:  # (the test's GemmWs: k ≤ 16384) a bf16 activation: the call's quantization == act_quant_nv4's
                okx = all(torch.equal(m.run_nv4(kind, hl, BF16, x[:M].contiguous(), M)[0], r)
                          for kind, M, r in ((DEC, 4, run(DEC, hl, BF16, 0, 4)[0]), (PF, 1024, yp)))
                check(okx, f"{name}: bf16 activation (quantized by the call) == the pre-quantized call (dec M 4, prefill 1024)")
            if glu:
                okq = True
                for kind, M in ((DEC, 6), (DEC, 64), (PF, 1024)):
                    g = run(kind, hg, GLU, 0, M)[0]
                    qq = run(kind, hg, GLUQ, 0, M, hn)
                    okq &= all(torch.equal(u_, v_) for u_, v_ in zip(qq, m.act_quant_nv4(g.contiguous(), hn)))
                check(okq, f"{name}: kEpiGluQ == act_quant_nv4(kEpiGlu) with the next weight's gs (dec M 6 / 64, prefill 1024)")
            for h in {hg, hl} | ({hn} if hn is not None else set()):
                m.release(h)

    if "n10" in NC:
        print("nv4 n10. the muse hooks: os_div (os = gs / bs) and glu_f32 (SwiGLU on the fp32 halves)")
        hq = mk(*w_exact(64, 6656), 1.0, 1.0, f32(1 / 0.02), 0)
        m.nv4_muse(hq, True, False)
        xq = (torch.randn(256, 6656, device="cuda", generator=gen) * torch.logspace(-2, 1.5, 256, device="cuda")[:, None])
        xq[0, 0:16], xq[1, 16:32], xq[2, 32:48], xq[3, 48:64], xq[4, 64:80] = 0.0, -1e-6, 1e-3, 4.0e2, -3.0
        xq = xq.bfloat16()
        q, qs = m.act_quant_nv4(xq, hq)
        rq, rs = ref_quant(xq.float(), f32(1 / 0.02), True)
        z0 = (qs == 0).repeat_interleave(8, dim=1)  # the code bytes of the zero-scale blocks
        check(qeq(q, qs, rq, rs) and bool((q[z0] == 0).all()),
              f"os_div: gemm_act_quant_nv4 == muse's quantizer (values, scale bytes), +0 codes in {int(z0.sum())} bytes of "
              "zero-scale blocks, 256 × 6656 rows")
        m.release(hq)
        A0, A1, GSD = f32(0.0123), f32(0.0171), f32(1 / 0.02)
        name, n, k = "tp2 gate_up", 19968, 6656
        c, s = w_exact(n, k)
        hg = mk(c, s, A0, A1, f32(1 / 0.02), 1)
        m.nv4_muse(hg, True, True)
        hn = mk(*w_exact(64, n // 2), 1.0, 1.0, GSD, 0)
        m.nv4_muse(hn, True, False)
        q, qs = x_exact(200, k)
        acc = deq(q, qs) @ deq(c, s).T  # exact
        d = n // 2
        gf, uf = acc[:, :d] * A0, acc[:, d:] * A1  # fl(acc · α): the fp32 halves, not rounded
        href = bfv(gf / (1 + torch.exp(-gf)) * uf)
        hq_ref = ref_quant(href, GSD, True)
        xdum = torch.zeros(200, k, device="cuda").bfloat16()
        ok = {"glu": True, "gluq": True}
        arms = [(DEC, M, -1, -1) for M in (1, 4, 16, 64)] + [(DEC, 64, -2, f) for f in (1, 4, 5)] + \
               [(PF, 200, f, -2) for f in (0, 1, 4, 5)]
        for kind, M, fpf, fdec in arms:
            m.test_nv4_pf(fpf)
            m.test_nv4_dec(fdec if kind == DEC else -2)
            qm, sm, xm = q[:M].contiguous(), qs[:M].contiguous(), xdum[:M].contiguous()
            ok["glu"] &= torch.equal(m.run_nv4(kind, hg, GLU, xm, M, qm, sm)[0].float(), href[:M])
            gq, gs_ = m.run_nv4(kind, hg, GLUQ, xm, M, qm, sm, qnext=hn)
            ok["gluq"] &= qeq(gq, gs_, hq_ref[0][:M], hq_ref[1][:M]) and bool((gq[(gs_ == 0).repeat_interleave(8, 1)] == 0).all())
        m.test_nv4_pf(-1)
        m.test_nv4_dec(-2)
        for kk, v in ok.items():
            check(v, f"{name} exact, glu_f32 + qnext os_div: {kk} bitwise the muse formula (dec M 1 / 4 / 16 / 64, P2923 "
                  "forms 1 / 4 / 5 at M 64, prefill M 200 in forms 0 / 1 / 4 / 5)")
        for h in (hg, hn):
            m.release(h)

    if a.nv4_model:
        md_ = a.nv4_model
        wmap = json.load(open(os.path.join(md_, "model.safetensors.index.json")))["weight_map"]
        hdrs = {}

        def tinfo(nm):  # (file, absolute offset, nbytes, dtype, shape) from the shard's header
            f = wmap[nm]
            if f not in hdrs:
                with open(os.path.join(md_, f), "rb") as fh:
                    hn_ = struct.unpack("<Q", fh.read(8))[0]
                    hdrs[f] = (json.loads(fh.read(hn_)), 8 + hn_)
            h, base = hdrs[f]
            t = h[nm]
            return f, base + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0], t["dtype"], t["shape"]

        def tread(nm):  # the whole tensor's bytes (uint8, cpu)
            f, off, nb, _, _ = tinfo(nm)
            with open(os.path.join(md_, f), "rb") as fh:
                fh.seek(off)
                return torch.frombuffer(bytearray(fh.read(nb)), dtype=torch.uint8)

        def fscalar(nm):
            return struct.unpack("<f", bytes(tread(nm).tolist()))[0]

        P = "model.language_model.layers.{}.mlp.{}.{}"

        def ffn_table(layers):  # a tensor table of these layers' FFN tensors (gate / up d0, down d1, scalars rep)
            path = f"/tmp/nv4-ffn-table-{os.getpid()}-{len(layers)}.tsv"
            with open(path, "w") as fo:
                fo.write("name\tfile\toffset\tnbytes\tdtype\tshape\ttp\tblock\tpart\n")
                for L in layers:
                    for p in ("gate_proj", "up_proj", "down_proj"):
                        for suf in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                            nm = P.format(L, p, suf)
                            f, off, nb, dt, shp = tinfo(nm)
                            tp = "rep" if suf in ("weight_scale_2", "input_scale") else ("d1" if p == "down_proj" else "d0")
                            fo.write(f"{nm}\t{f}\t{off}\t{nb}\t{dt}\t{'x'.join(map(str, shp)) or '-'}\t{tp}\tmlp\t{p}\n")
            return path

        def full_w(L, p):  # (codes, scales) of a whole matrix, on the GPU
            nm = P.format(L, p, "weight")
            return (tread(nm).view(*tinfo(nm)[4]).cuda(),
                    tread(P.format(L, p, "weight_scale")).view(*tinfo(P.format(L, p, "weight_scale"))[4]).cuda())

    if a.nv4_model and a.nv4_layers and "n4" in NC:
        print(f"nv4 n4. checkpoint layers {a.nv4_layers} through gemm_upload ({a.nv4_model})")
        layers = [int(v) for v in a.nv4_layers.split(",") if v]
        table = ffn_table(layers)
        x = torch.randn(256, 6656, device="cuda", generator=gen).bfloat16()
        xdum = torch.zeros(256, 9984 * 2, device="cuda").bfloat16()
        for L in layers:
            nm = {p: P.format(L, p, "weight") for p in ("gate_proj", "up_proj", "down_proj")}
            sc = {p: (fscalar(P.format(L, p, "input_scale")), fscalar(P.format(L, p, "weight_scale_2")))
                  for p in nm}
            full = {p: full_w(L, p) for p in nm}
            same = sc["gate_proj"] == sc["up_proj"]
            print(f"  layer {L}: input_scale / weight_scale_2 gate {sc['gate_proj']}, up {sc['up_proj']}, down "
                  f"{sc['down_proj']}")
            gu_rows = {}
            for world in (1, 2):
                for rank in range(world):
                    hgu = m.upload_nv4(md_, table, rank, world, [nm["gate_proj"], nm["up_proj"]], 1)
                    hs_ = {p: m.upload_nv4(md_, table, rank, world, [nm[p]], 0) for p in nm}
                    # factors: SGLang's (fp32): is = max, ws2 = max, α = is · ws2, gs = 1 / is, rgs = 1 / gs
                    okf = True
                    for h, ps_ in ((hgu, ("gate_proj", "up_proj")),) + tuple((hs_[p], (p,)) for p in nm):
                        is_ = torch.tensor([sc[p][0] for p in ps_], dtype=torch.float32).max()
                        w2 = torch.tensor([sc[p][1] for p in ps_], dtype=torch.float32).max()
                        al, gs_ = float(is_ * w2), float(1.0 / is_)
                        rgs = float(1.0 / torch.tensor(gs_, dtype=torch.float32))
                        okf &= m.nv4_info(h) == [al, al, gs_, rgs]
                    check(okf, f"layer {L} world {world} rank {rank}: α / gs / rgs == SGLang's factors (exact)")
                    worst, ys = 0.0, {}
                    for p in nm:
                        c, s = full[p]
                        if p == "down_proj":  # d1: this rank's K columns
                            kb = c.shape[1] // world
                            c, s = c[:, rank * kb:(rank + 1) * kb], s[:, rank * kb // 8:(rank + 1) * kb // 8]
                        else:  # d0: this rank's rows
                            nr = c.shape[0] // world
                            c, s = c[rank * nr:(rank + 1) * nr], s[rank * nr:(rank + 1) * nr]
                        wd = deq(c.contiguous(), s.contiguous())
                        k = wd.shape[1]
                        xin = x if p != "down_proj" else torch.randn(256, k, device="cuda", generator=gen).bfloat16()
                        q, qs = m.act_quant_nv4(xin, hs_[p])
                        xd = deq(q, qs)
                        al = m.nv4_info(hs_[p])[0]
                        y = m.run_nv4(PF, hs_[p], BF16, xdum[:, :k].contiguous(), 256, q, qs)[0]
                        yd = m.run_nv4(DEC, hs_[p], BF16, xdum[:64, :k].contiguous(), 64, q[:64].contiguous(),
                                       qs[:64].contiguous())[0]
                        worst = max(worst, err4(y, (xd @ wd.T) * al, (xd.abs() @ wd.abs().T) * al, False))
                        check(torch.equal(yd, y[:64]), f"layer {L} world {world} rank {rank} {p}: dec M 64 == prefill rows")
                        ys[p] = y
                    check(worst <= 1, f"layer {L} world {world} rank {rank}: gate, up, down vs torch {worst:.3f} of the bound")
                    q, qs = m.act_quant_nv4(x, hgu)
                    g = m.run_nv4(PF, hgu, GLU, xdum[:, :6656].contiguous(), 256, q, qs)[0]
                    gu_rows[(world, rank)] = g
                    if same:
                        check(torch.equal(g.float(), glu_ref(ys["gate_proj"].float(), ys["up_proj"].float(), INF)),
                              f"layer {L} world {world} rank {rank}: glu == SwiGLU of the gate / up calls (bitwise)")
                    qq = m.run_nv4(PF, hgu, GLUQ, xdum[:, :6656].contiguous(), 256, q, qs, qnext=hs_["down_proj"])
                    check(all(torch.equal(u_, v_) for u_, v_ in zip(qq, m.act_quant_nv4(g.contiguous(), hs_["down_proj"]))),
                          f"layer {L} world {world} rank {rank}: kEpiGluQ == act_quant_nv4(kEpiGlu) (down's gs)")
                    for h in [hgu] + list(hs_.values()):
                        m.release(h)
            check(torch.equal(torch.cat([gu_rows[(2, 0)], gu_rows[(2, 1)]], 1), gu_rows[(1, 0)]),
                  f"layer {L}: TP2 gate‖up glu rows (rank 0 ‖ rank 1) == the TP1 call's (bitwise)")
        os.remove(table)

    if a.nv4_model and a.nv4_dump and "n6" in NC:
        print(f"nv4 n6. s1's reference dumps ({a.nv4_dump}: tools/ref/mg15_ref.py, W4A4 official arithmetic, --tp 1), "
              "detail layers 0 / 3 / 48 / 51 at world 1 — each op fed the dump's own input")

        def st_read(path, names):  # tensors of a safetensors file (cuda)
            DT = {"BF16": torch.bfloat16, "U8": torch.uint8, "F32": torch.float32}
            out = {}
            with open(path, "rb") as fh:
                hn_ = struct.unpack("<Q", fh.read(8))[0]
                hj = json.loads(fh.read(hn_))
                for nm in names:
                    t = hj[nm]
                    fh.seek(8 + hn_ + t["data_offsets"][0])
                    b = torch.frombuffer(bytearray(fh.read(t["data_offsets"][1] - t["data_offsets"][0])), dtype=torch.uint8)
                    out[nm] = b.view(DT[t["dtype"]]).view(*t["shape"]).cuda()
            return out

        def frac(u_, v_):  # share of equal elements (bit patterns)
            u_ = u_.contiguous().view(torch.uint8) if u_.dtype != torch.uint8 else u_
            v_ = v_.contiguous().view(torch.uint8) if v_.dtype != torch.uint8 else v_
            return f"{100.0 * (u_ == v_).float().mean().item():.2f} %"

        DLY = (0, 3, 48, 51)
        table6 = ffn_table(DLY)
        names6 = [n_ for n_ in a.nv4_dump_names.split(",") if n_]
        for L in DLY:
            hgu = m.upload_nv4(md_, table6, 0, 1, [P.format(L, "gate_proj", "weight"), P.format(L, "up_proj", "weight")], 1)
            hd = m.upload_nv4(md_, table6, 0, 1, [P.format(L, "down_proj", "weight")], 0)
            agu, _, ggu, _ = m.nv4_info(hgu)
            ad = m.nv4_info(hd)[0]
            (cg, sg), (cu, su), (cd, sd) = full_w(L, "gate_proj"), full_w(L, "up_proj"), full_w(L, "down_proj")
            cgu, sgu = torch.cat([cg, cu]), torch.cat([sg, su])
            hpl = mk(cgu, sgu, agu, agu, ggu, 0)  # gate ‖ up rows plain, the merged factors (the dump's gu)
            wgu, wd = deq(cgu, sgu), deq(cd, sd)
            for nm6 in names6:
                d = st_read(os.path.join(a.nv4_dump, f"{nm6}.safetensors"),
                            [f"L{L}.{k_}" for k_ in ("m", "mq", "ms", "gu", "u", "uq", "us", "z")])
                mm, mq, ms_, gu_, u_, uq, us, z_ = (d[f"L{L}.{k_}"] for k_ in ("m", "mq", "ms", "gu", "u", "uq", "us", "z"))
                Pn = mm.shape[0]
                xdum = torch.zeros(Pn, 19968, device="cuda").bfloat16()
                q, qs = m.act_quant_nv4(mm.contiguous(), hgu)
                check(qeq(q, qs, vals(mq), ms_), f"layer {L} {nm6} ({Pn} rows): act_quant_nv4(m) == the dump's mq / ms "
                      f"(values, scale bytes; code bytes too: {torch.equal(q, mq)})")
                q2, qs2 = m.act_quant_nv4(u_.contiguous(), hd)
                check(qeq(q2, qs2, vals(uq), us), f"layer {L} {nm6}: act_quant_nv4(u) == the dump's uq / us (values, "
                      f"scale bytes; code bytes too: {torch.equal(q2, uq)})")
                ygu = m.run_nv4(PF, hpl, BF16, xdum[:, :6656].contiguous(), Pn, mq, ms_)[0]
                xd = deq(mq, ms_)
                e1 = err4(ygu, (xd @ wgu.T) * agu, (xd.abs() @ wgu.abs().T) * agu, False)
                g = m.run_nv4(PF, hgu, GLU, xdum[:, :6656].contiguous(), Pn, mq, ms_)[0]
                gq = m.run_nv4(PF, hgu, GLUQ, xdum[:, :6656].contiguous(), Pn, mq, ms_, qnext=hd)
                yz = m.run_nv4(PF, hd, BF16, xdum.contiguous(), Pn, uq, us)[0]
                xd2 = deq(uq, us)
                e2 = err4(yz, (xd2 @ wd.T) * ad, (xd2.abs() @ wd.abs().T) * ad, False)
                r = min(Pn, 64)
                yzd = m.run_nv4(DEC, hd, BF16, xdum[:r].contiguous(), r, uq[:r].contiguous(), us[:r].contiguous())[0]
                check(e1 <= 1 and e2 <= 1 and torch.equal(yzd, yz[:r]),
                      f"layer {L} {nm6}: gate‖up on mq / ms {e1:.3f}, down on uq / us {e2:.3f} of n3's bound "
                      f"(vs torch of the dump's codes and the stored weights); down dec M {r} == prefill rows")
                print(f"    bitwise the dump: gu {frac(ygu, gu_)} · u (glu on its mq / ms) {frac(g, u_)} · uq "
                      f"{frac(gq[0], uq)} / us {frac(gq[1], us)} (kEpiGluQ) · z (down on its uq / us) {frac(yz, z_)}")
            for h in (hgu, hd, hpl):
                m.release(h)
        os.remove(table6)

    if "n7" in NC:
        print("nv4 n7. dec kind above 64 rows (32-row token tiles, launches of ≤ 128 rows): bits, bound, ms")
        RD7, MMA7 = 237.6e9, 412.6e12
        for name, n, k, glu in [("tp1 gate_up", 39936, 6656, True)] + SH:
            c, s = w_rand(n, k)
            al = f32(0.004)
            hg = mk(c, s, al, al, f32(1 / IS), 1 if glu else 0)
            hl = mk(c, s, al, al, f32(1 / IS), 0) if glu else hg
            hn = mk(*w_rand(64, n // 2), 1.0, 1.0, f32(1 / 0.05), 0) if glu else None
            x = torch.randn(512, k, device="cuda", generator=gen).bfloat16()
            q, qs = m.act_quant_nv4(x, hl)
            xdum = torch.zeros(512, k, device="cuda").bfloat16()

            def run7(kind, h, epi, r0, r1, qn=-1):
                return m.run_nv4(kind, h, epi, xdum[r0:r1].contiguous(), r1 - r0, q[r0:r1].contiguous(),
                                 qs[r0:r1].contiguous(), qnext=qn)
            if name != "tp1 gate_up":  # (the correctness cases on n2 / n3's shapes; tp1 gate_up: ms only)
                wd = deq(c, s)
                xd = deq(q, qs)
                y128, y200, yp = run7(DEC, hl, BF16, 0, 128)[0], run7(DEC, hl, BF16, 0, 200)[0], run7(PF, hl, BF16, 0, 512)[0]
                y1, y97 = run7(DEC, hl, BF16, 127, 128)[0], run7(DEC, hl, BF16, 0, 97)[0]
                ok = (torch.equal(y128[127:128], y1) and torch.equal(y128[:97], y97) and torch.equal(y200[:128], y128)
                      and torch.equal(yp[:200], y200))
                e = err4(y128, (xd[:128] @ wd.T) * al, (xd[:128].abs() @ wd.abs().T) * al, False)
                check(ok and e <= 1, f"{name}: dec M 128 vs torch {e:.3f} of the bound; row 127 alone == M 97 rows == "
                      f"M 128 == M 200 (128 + 72) == prefill rows [0, 200) (bitwise)")
                if glu:
                    okq = True
                    for M in (128, 200):
                        g = run7(DEC, hg, GLU, 0, M)[0]
                        qq = run7(DEC, hg, GLUQ, 0, M, hn)
                        qp = run7(PF, hg, GLUQ, 0, M, hn)
                        okq &= all(torch.equal(u_, v_) for u_, v_ in zip(qq, m.act_quant_nv4(g.contiguous(), hn)))
                        okq &= all(torch.equal(u_, v_) for u_, v_ in zip(qq, qp))
                    check(okq, f"{name}: dec M 128 / 200 kEpiGluQ == act_quant_nv4(kEpiGlu) == prefill kEpiGluQ (bitwise)")
            if not a.no_time:
                wbytes = n * k * 9 // 16
                row = []
                for M in (128, 256):
                    ms = m.bench_nv4(DEC, hg, GLUQ if glu else BF16, xdum[:M].contiguous(), M, 30, True, q[:M].contiguous(),
                                     qs[:M].contiguous(), hn if glu else -1)
                    passes = (M + 127) // 128
                    ob = M * (n // 4 + n // 32) if glu else M * n * 2
                    fb = (passes * wbytes + M * k * 9 // 16 + ob) / RD7 * 1e3  # (a launch of ≤ 128 rows reads W once)
                    ff = 2.0 * M * n * k / MMA7 * 1e3
                    fl = max(fb, ff)
                    row.append(f"dec M {M} {ms:.4f} ms (floor {fl:.4f} {'bytes' if fb >= ff else 'FLOPs'}, ×{ms / fl:.2f})")
                print(f"  {name} ms: " + " · ".join(row) + f" ({m.path(DEC, hg, 128, BF16)})")
            for h in {hg, hl} | ({hn} if hn is not None else set()):
                m.release(h)

    if "n8" in NC:
        print("nv4 n8. prefill forms (P2920 nv4_pf2, test_nv4_pf): MMA rate, bits == k_pf, ms vs the floor, knockouts")
        MMA8 = 412.6e12
        # the 4X rate on registers (m.mma_peak(4, 20000)): 411.2 TFLOPS, measured twice on C 12-19 (results/runs/
        # 2026-12-19-engine19/glim-u1-node/eng.log; 2X the same) — not re-measured
        p4 = 411.2
        FORMS8 = (1, 4, 5)
        for name, n, k, glu in ([] if a.nv4_g_rms else SH + [("odd glu 832 x 768", 832, 768, True),
                                                            ("odd 832 x 768", 832, 768, False)]):
            c, s = w_rand(n, k)
            al = f32(0.004)
            hg = mk(c, s, al, f32(0.005), f32(1 / IS), 1 if glu else 0)
            hl = mk(c, s, al, al, f32(1 / IS), 0) if glu else hg
            hn = mk(*w_rand(64, 512), 1.0, 1.0, f32(1 / 0.05), 0) if glu else -1  # (gluq reads its gs alone)
            Ms = (8192, 1000, 129) if n > 1000 else (1000, 200, 129)
            x = torch.randn(Ms[0], k, device="cuda", generator=gen).bfloat16()
            q, qs = m.act_quant_nv4(x, hl)
            del x
            e = torch.randn(Ms[0], n, device="cuda", generator=gen).bfloat16()
            xdum = torch.zeros(Ms[0], 16, device="cuda").bfloat16()
            epis = ([(hg, GLU), (hg, GLUQ)] if glu else []) + [(hl, BF16), (hl, F32), (hl, ADD)]
            bad = {f: [] for f in FORMS8}
            for M in Ms:
                for h, epi in epis:
                    def run8(f):
                        m.test_nv4_pf(f)
                        return m.run_nv4(PF, h, epi, xdum[:M].contiguous(), M, q[:M].contiguous(), qs[:M].contiguous(),
                                         e[:M].contiguous() if epi == ADD else None, hn if epi == GLUQ else -1)
                    ref = run8(0)
                    for f in FORMS8:
                        out = run8(f)
                        if not all(torch.equal(u_, v_) for u_, v_ in zip(out, ref)):
                            bad[f].append(f"M {M} epi {epi}")
                        del out
                    del ref
            m.test_nv4_pf(-1)
            for f in FORMS8:
                check(not bad[f], f"{name}: form {f} == k_pf bitwise (prefill M {' / '.join(map(str, Ms))}, "
                      f"{'glu, gluq, ' if glu else ''}bf16, f32, add){' — differs: ' + ', '.join(bad[f]) if bad[f] else ''}")
            for h in {hg, hl}:
                m.release(h)
            if glu:
                m.release(hn)
            del q, qs, e
        if not a.no_time:
            for name, n, k, glu in (("tp1 gate_up", 39936, 6656, True), ("tp1 down", 6656, 19968, False),
                                    ("tp2 gate_up", 19968, 6656, True), ("tp2 down", 6656, 9984, False)):
                if a.nv4_g_rms and not glu:
                    continue
                c, s = w_rand(n, k)
                al8 = 0.004
                h = mk(c, s, al8, al8, f32(1 / IS), 1 if glu else 0)
                hn = mk(*w_rand(64, n // 2), 1.0, 1.0, f32(1 / 0.05), 0) if glu else -1
                epi = GLUQ if glu else BF16
                q, qs = m.act_quant_nv4(torch.randn(8192, k, device="cuda", generator=gen).bfloat16(), h)
                xdum = torch.zeros(8192, 16, device="cuda").bfloat16()
                if glu:  # the gate values' rms at this α (the glu's cost depends on them: expf / division special paths)
                    hp = mk(c, s, al8, al8, f32(1 / IS), 0)
                    m.test_nv4_pf(0)
                    gv = m.run_nv4(PF, hp, BF16, xdum[:1024].contiguous(), 1024, q[:1024].contiguous(),
                                   qs[:1024].contiguous())[0][:, :n // 2].float()
                    m.release(hp)
                    grms = gv.pow(2).mean().sqrt().item()
                    print(f"  {name}: gate values at α {al8}: rms {grms:.1f}, |g| > 88 (expf(−g) overflows) "
                          f"{(gv < -88).float().mean().item() * 100:.1f} %")
                    if a.nv4_g_rms:
                        al8 = f32(al8 * a.nv4_g_rms / grms)
                        m.release(h)
                        h = mk(c, s, al8, al8, f32(1 / IS), 1)
                        print(f"  {name}: α {al8:.3g} → gate rms {a.nv4_g_rms}")
                ff = 2.0 * 8192 * n * k / MMA8 * 1e3
                fm = 2.0 * 8192 * n * k / (p4 * 1e12) * 1e3 if p4 > 0 else 0.0
                row = []
                for f in (0, 1, 4, 5, 44) + ((-4,) if glu else ()):  # (−4: form 4 with kEpiGlu — bf16 h, no quantization)
                    if a.nv4_g_rms and f == 44:
                        continue  # (no epilogue: the gate values do not matter — measured with run 3's α)
                    m.test_nv4_pf(abs(f))
                    ms = m.bench_nv4(PF, h, GLU if f < 0 else epi, xdum, 8192, 5, False, q, qs, -1 if f < 0 else hn)
                    tag = {44: "4 no epilogue", -4: "4 kEpiGlu (no quantization)"}.get(f, str(f))
                    row.append(f"form {tag} {ms:.3f} ms (×{ms / ff:.2f}" + (f" · ×{ms / fm:.2f} of 4X" if fm else "") + ")")
                m.test_nv4_pf(-1)
                print(f"  {name} [{n} × {k}{', glu → NVFP4' if glu else ''}]{f' (gate rms {a.nv4_g_rms})' if a.nv4_g_rms else ''} prefill M 8192 (floor {ff:.3f} ms at 412.6 "
                      f"TFLOPS{f', {fm:.3f} at the 4X rate' if fm else ''}): " + " · ".join(row))
                m.release(h)
                if glu:
                    m.release(hn)

    if "n9" in NC:
        print("nv4 n9. P2923 nv4_dec_pf (test_nv4_dec: −2 the rule, −1 the dec kernel, ≥ 0 a prefill form): dec-kind "
              "calls as one prefill launch — bits == the dec kernel's 64-row passes; ms of every path vs the floor")
        # bits: every path a rule may take (forms 1 / 4 / 5) and the rule itself, dec kind at M 16 … 256 (partial token
        # tiles 33 / 97 / 129 / 144 / 200), every epilogue, == the dec kernel on rows [0, 64), [64, 128), … — the four FFN
        # shapes (glu weights also read as their plain twin), an odd split-1 shape (832 rows, k 768: partial weight
        # tiles, an odd count of scale groups) and the same shape at its own split 3 (the route must keep the dec kernel)
        MS9 = (16, 33, 64, 97, 128, 129, 144, 192, 200, 256)
        PATHS9 = (1, 4, 5, -2)
        m.set_nv4_dec_pf(True)
        for name, n, k, glu, split in (("tp1 gate_up", 39936, 6656, True, 0), ("tp1 down", 6656, 19968, False, 0),
                                       ("tp2 gate_up", 19968, 6656, True, 0), ("tp2 down", 6656, 9984, False, 0),
                                       ("odd glu 832 x 768 split 1", 832, 768, True, 1),
                                       ("odd 832 x 768 split 1", 832, 768, False, 1), ("odd 832 x 768", 832, 768, False, 0)):
            c, s = w_rand(n, k)
            al = f32(0.004)
            hg = m.make_nv4(c.cpu(), s.cpu(), al, f32(0.005), f32(1 / IS), 1 if glu else 0, split)
            hl = m.make_nv4(c.cpu(), s.cpu(), al, al, f32(1 / IS), 0, split) if glu else hg
            hn = mk(*w_rand(64, 512), 1.0, 1.0, f32(1 / 0.05), 0) if glu else -1  # (gluq reads its gs alone)
            x = torch.randn(256, k, device="cuda", generator=gen).bfloat16()
            q, qs = m.act_quant_nv4(x, hl)
            del x
            e = torch.randn(256, n, device="cuda", generator=gen).bfloat16()
            xdum = torch.zeros(256, 16, device="cuda").bfloat16()
            epis = ([(hg, GLU), (hg, GLUQ)] if glu else []) + [(hl, BF16), (hl, F32), (hl, ADD)]

            def run9(h, epi, r0, r1):
                return m.run_nv4(DEC, h, epi, xdum[r0:r1].contiguous(), r1 - r0, q[r0:r1].contiguous(),
                                 qs[r0:r1].contiguous(), e[r0:r1].contiguous() if epi == ADD else None,
                                 hn if epi == GLUQ else -1)
            bad = []
            for h, epi in epis:
                m.test_nv4_dec(-1)
                parts = [run9(h, epi, r0, min(r0 + 64, 256)) for r0 in range(0, 256, 64)]
                ref = [torch.cat([p_[i] for p_ in parts]) for i in range(len(parts[0]))]
                del parts
                for p9 in PATHS9:
                    m.test_nv4_dec(p9)
                    for M in MS9:
                        out = run9(h, epi, 0, M)
                        if not all(torch.equal(u_, v_[:M]) for u_, v_ in zip(out, ref)):
                            bad.append(f"path {p9} M {M} epi {epi}")
                        del out
                del ref
            m.test_nv4_dec(-2)
            # the rule's paths (gemm_impl.cuh nv4_dec_route): glu past 128 rows form 5; plain 33 … 64 and 97 … 128 form 4,
            # 65 … 96 the dec kernel, past 128 form 1; a K split never (None: the dec kernel)
            sp9 = m.info(hg)[4]
            want = (({128: None, 129: 5} if glu else {32: None, 33: 4, 64: 4, 65: None, 96: None, 97: 4, 128: 4, 129: 1})
                    if sp9 == 1 else {32: None, 129: None})
            got = {M_: m.path(DEC, hg, M_, GLUQ if glu else BF16) for M_ in want}
            okp = all((f"as prefill form {f_} " in got[M_]) if f_ is not None else ("dec MT" in got[M_])
                      for M_, f_ in want.items())
            check(not bad and okp, f"{name} (split {sp9}): forms 1 / 4 / 5 and the rule == the dec kernel's 64-row "
                  f"passes bitwise (dec M {' / '.join(map(str, MS9))}, {'glu, gluq, ' if glu else ''}bf16, f32, add); "
                  f"rule " + " · ".join(f"M {M_} → {p_}" for M_, p_ in got.items()) +
                  (" — differs: " + ", ".join(bad[:8]) if bad else ""))
            for h in {hg, hl}:
                m.release(h)
            if glu:
                m.release(hn)
            del q, qs, e
        if not a.no_time:
            # ms: dec kind (cold weights, pre-quantized activations as the FFN feeds them), gate values at rms 3 (α scaled
            # as n8's --nv4-g-rms: the glu's expf cost depends on them; u1 run 4's realistic range), every path at the
            # verify widths; floor = max(bytes ÷ 237.6 GB/s, FLOPs ÷ 412.6 TFLOPS), the weights counted once
            RD9, MMA9 = 237.6e9, 412.6e12
            MT9 = (16, 32, 48, 64, 96, 128, 192, 256)
            for name, n, k, glu in (("tp1 gate_up", 39936, 6656, True), ("tp1 down", 6656, 19968, False),
                                    ("tp2 gate_up", 19968, 6656, True), ("tp2 down", 6656, 9984, False)):
                c, s = w_rand(n, k)
                al9 = 0.004
                hq = mk(c[:64], s[:64], 1.0, 1.0, f32(1 / IS), 0)  # (the activation's gs 1 / IS, as every handle here)
                q, qs = m.act_quant_nv4(torch.randn(256, k, device="cuda", generator=gen).bfloat16(), hq)
                m.release(hq)
                xdum = torch.zeros(256, 16, device="cuda").bfloat16()
                if glu:
                    hp = mk(c, s, al9, al9, f32(1 / IS), 0)
                    m.test_nv4_dec(-1)
                    gv = m.run_nv4(DEC, hp, BF16, xdum, 256, q, qs)[0][:, :n // 2].float()
                    m.release(hp)
                    al9 = f32(al9 * 3.0 / gv.pow(2).mean().sqrt().item())
                h = mk(c, s, al9, al9, f32(1 / IS), 1 if glu else 0)
                hn = mk(*w_rand(64, 512), 1.0, 1.0, f32(1 / 0.05), 0) if glu else -1
                epi = GLUQ if glu else BF16
                wbytes = n * k * 9 // 16
                paths = (-1, 1, 4) + ((5,) if glu else ()) + (-2,)
                for M in MT9:
                    ob = M * (n // 4 + n // 32) if glu else M * n * 2
                    fb = (wbytes + M * k * 9 // 16 + ob) / RD9 * 1e3
                    ff = 2.0 * M * n * k / MMA9 * 1e3
                    fl = max(fb, ff)
                    res = {}
                    for p9 in paths:
                        m.test_nv4_dec(p9)
                        res[p9] = m.bench_nv4(DEC, h, epi, xdum[:M].contiguous(), M, 30, True, q[:M].contiguous(),
                                              qs[:M].contiguous(), hn)
                    m.test_nv4_dec(-2)
                    best = min((p_ for p_ in paths if p_ != -2), key=lambda p_: res[p_])
                    tag = {-1: "dec", -2: "rule", 1: "f1", 4: "f4", 5: "f5"}
                    print(f"  {name} M {M} (floor {fl:.4f} {'bytes' if fb >= ff else 'FLOPs'}): " +
                          " · ".join(f"{tag[p_]} {res[p_]:.4f} (×{res[p_] / fl:.2f})" for p_ in paths) +
                          f" · best {tag[best]} · rule = {m.path(DEC, h, M, epi)}")
                m.release(h)
                if glu:
                    m.release(hn)
                del q, qs
        m.test_nv4_dec(-2)
        m.set_nv4_dec_pf(False)

    if not a.no_time and "n5" in NC:
        print("nv4 n5. ms (pre-quantized activations) and the floor (bytes ÷ 237.6 GB/s, FLOPs ÷ 412.6 TFLOPS)")
        RD, MMA = 237.6e9, 412.6e12
        for name, n, k, glu in (("tp1 gate_up", 39936, 6656, True), ("tp1 down", 6656, 19968, False),
                                ("tp2 gate_up", 19968, 6656, True), ("tp2 down", 6656, 9984, False)):
            c, s = w_rand(n, k)
            h = mk(c, s, 0.004, 0.004, f32(1 / IS), 1 if glu else 0)
            hn = mk(*w_rand(64, n // 2), 1.0, 1.0, f32(1 / 0.05), 0) if glu else -1
            epi = GLUQ if glu else BF16
            q, qs = m.act_quant_nv4(torch.randn(8192, k, device="cuda", generator=gen).bfloat16(), h)
            xdum = torch.zeros(8192, 16, device="cuda").bfloat16()
            wbytes = n * k * 9 // 16
            row = []
            for kind, M, it, cold in ((DEC, 1, 50, True), (DEC, 4, 50, True), (DEC, 16, 50, True), (DEC, 64, 50, True),
                                      (PF, 8192, 5, False)):
                ms = m.bench_nv4(kind, h, epi, xdum[:M].contiguous(), M, it, cold, q[:M].contiguous(),
                                 qs[:M].contiguous(), hn)
                ob = M * (n // 4 + n // 32) if glu else M * n * 2
                fb = (wbytes + M * k * 9 // 16 + ob) / RD * 1e3
                ff = 2.0 * M * n * k / MMA * 1e3
                fl = max(fb, ff)
                row.append(f"{'dec' if kind == DEC else 'prefill'} M {M} {ms:.4f} ms (floor {fl:.4f} "
                           f"{'bytes' if fb >= ff else 'FLOPs'}, ×{ms / fl:.2f})")
            print(f"  {name} [{n} × {k}{', glu → NVFP4' if glu else ''}]: " + " · ".join(row))
            print(f"    {m.path(DEC, h, 64, epi)} · {m.path(PF, h, 8192, epi)}")
            m.release(h)
            if glu:
                m.release(hn)

# ---- --mx8pf: mxfp8_a8 prefill forms (P2941 / P2942) ---------------------------------------------------------------------
if a.mx8pf:
    RELU2 = 9
    PC = set(a.mx8pf_cases.split(","))
    g8 = torch.Generator(device="cuda").manual_seed(41)
    m.set_model(10.0, True, True, True, True)
    m.set_mx(False, 16.0)  # ActMx activations (kEpiGluQ built for them), kEpiRelu2's c
    xdum = torch.zeros(16, 16, device="cuda").bfloat16()  # (the activation is given quantized: x unused)

    def act8(M, k):
        return m.act_quant(torch.randn(M, k, device="cuda", generator=g8).bfloat16(), A8)

    def mxw_ok():  # P1065's kernels without a stack frame or local memory (cuobjdump on this module), else not launched
        import subprocess
        try:
            r = subprocess.run(["cuobjdump", "-res-usage", m.__file__], capture_output=True, text=True, timeout=120).stdout
        except Exception as ex:  # noqa: BLE001
            print(f"  (cuobjdump: {ex})")
            return False
        ls = r.splitlines()
        res = [ls[i + 1].strip() for i, x in enumerate(ls[:-1]) if "k_pfmxw" in x]
        bad = [x for x in res if " STACK:0 " not in f" {x} " or " LOCAL:0 " not in f" {x} "]
        print("  k_pfmxw resources: " + " | ".join(x.split(" CONSTANT")[0] for x in res))
        return bool(res) and not bad

    MXW = ("p3" in PC or "p4" in PC) and mxw_ok()
    if "p3" in PC or "p4" in PC:
        check(MXW, "k_pfmxw (P1065) built without spills (STACK 0, LOCAL 0) — else forms 7 / 17 are not run")

    if "p1" in PC:
        print("mx8pf p1. form 6 (P2941 k_pfmx4) == form 5 (k_pfmx), bitwise")
        FORMS = (6,)
        hq, hf = make_w(A8, [4608], 1536, 0)[0], make_w(A8, [1536], 8960, 0)[0]
        got, want = [], []
        for on in (False, True):
            m.set_pf_mx4(on)
            for h_, nm, Mx, w_ in ((hq, "qkv", 16384, (5, 5)), (hq, "qkv", 1024, (5, 5)), (hf, "fc2", 4096, (5, 6)),
                                   (hf, "fc2", 1024, (5, 6))):
                got.append(f"{nm} M {Mx}: {m.path(PF, h_, Mx, ADD)}")
                want.append(f"prefill cfg {w_[int(on)]} ")
        m.set_pf_mx4(False)
        check(all(g_.split(": ")[1].startswith(w_) for g_, w_ in zip(got, want)),
              "the rule (off · P2941): " + " · ".join(got))
        m.release(hq), m.release(hf)
        CASES = [  # (name, [rows a weight], k, glu, prefill Ms)
            ("vis qkv 4608 x 1536", [4608], 1536, 0, (16384, 1000, 129)),
            ("vis proj 1536 x 1536", [1536], 1536, 0, (16384, 1000, 129)),
            ("vis fc2 1536 x 8960", [1536], 8960, 0, (4096, 1000, 129)),
            ("glu 2048 x 1536", [2048], 1536, 1, (4096, 1000, 129)),
            ("odd 832 x 640", [832], 640, 0, (1000, 200, 129)),
            ("odd glu 832 x 640", [832], 640, 1, (1000, 200, 129)),
            ("3 weights 1024 x 2048", [1024, 1024, 1024], 2048, 0, (1000, 129)),
        ]
        for name, rows, k, glu, Ms in CASES:
            Ws = [make_w(A8, [n], k, glu) for n in rows]
            hs = [w[0] for w in Ws]
            hp = [w[1] for w in Ws] if glu else hs
            n0 = rows[0]
            q, qs = act8(Ms[0], k)
            e = torch.randn(Ms[0], n0, device="cuda", generator=g8).bfloat16()
            epis = []
            if glu:
                epis += [("glu", hs, GLU, None, -1)] + ([("gluq", hs, GLUQ, None, -1)] if (n0 // 2) % 128 == 0 else [])
            epis += [("bf16", hp, BF16, None, -1), ("f32", hp, F32, None, -1), ("add", hp, ADD, e, -1),
                     ("add bias", hp, ADD, e, 0), ("relu2", hp, RELU2, None, -1)]
            bad = {f: [] for f in FORMS}
            for M in Ms:
                for lab, hh, epi, ee, lde in epis:
                    def run_f(f):
                        m.test_pf_cfg(f)
                        return m.run(PF, hh, [epi] * len(hh), xdum, M, q[:M].contiguous(), qs[:M].contiguous(),
                                     ee[:M].contiguous() if ee is not None else None, lde)
                    ref = run_f(5)
                    for f in FORMS:
                        out = run_f(f)
                        if not eq(out, ref):
                            bad[f].append(f"M {M} {lab}")
                        del out
                    del ref
            m.test_pf_cfg(-1)
            for f in FORMS:
                check(not bad[f], f"{name}: form {f} == form 5 bitwise (prefill M {' / '.join(map(str, Ms))}; "
                      f"{', '.join(x[0] for x in epis)})" + (" — differs: " + ", ".join(bad[f]) if bad[f] else ""))
            for h in set(hs + hp):
                m.release(h)
            del q, qs, e

    if "p2" in PC and not a.no_time:
        print("mx8pf p2. ms of forms 5 / 6 at the tower's shapes (pre-quantized activation, bias row; warm weights)")
        PEAK8 = 206e12
        for name, n, k, Ms in (("qkv", 4608, 1536, (16384, 1024)), ("proj", 1536, 1536, (16384, 1024)),
                               ("fc2", 1536, 8960, (4096, 1024))):
            h = make_w(A8, [n], k, 0)[0]
            q, qs = act8(Ms[0], k)
            bias = torch.randn(1, n, device="cuda", generator=g8).bfloat16()
            for M in Ms:
                fl = 2.0 * M * n * k / PEAK8 * 1e3
                row = []
                for f in (5, 6) + ((16, 26, 46) if a.mx8pf_ko and M == Ms[0] else ()):
                    m.test_pf_cfg(f)
                    ms = m.bench(PF, [h], [ADD], xdum, M, 20 if M >= 4096 else 100, False, q[:M].contiguous(),
                                 qs[:M].contiguous(), bias, 0)
                    tag = {16: "6 no MMA", 26: "6 no staging", 46: "6 no epilogue"}.get(f, str(f))
                    row.append(f"form {tag} {ms:.4f} ms (×{ms / fl:.2f})")
                m.test_pf_cfg(-1)
                print(f"  {name} [{n} × {k}] prefill M {M} (floor {fl:.4f} ms at 206 TFLOPS): " + " · ".join(row))
            m.release(h)
            del q, qs

    if "p3" in PC and not a.no_time:
        print("mx8pf p3. ms at Mistral 5 Nano's prefill calls (lanes of 2048 rows, TP2 dsa.wo SP 1024; ActMxBc, relu2 c 16; "
              "cold weights): forms 5 / 6 / 6 no epilogue on the call's input as the engine gives it (q: pre-quantized; "
              "bf16: the call quantizes first — its ms beside, form 5)")
        PEAK8 = 206e12
        m.set_mx(True, 16.0)
        NPF = [  # (name, n, k, epi, M, bf16 input)
            ("tp2 dsa.qkv", 4608, 3072, BF16, 2048, False), ("tp2 dsa.wo", 3072, 4096, BF16, 1024, True),
            ("tp2 dsa.iq", 512, 3072, BF16, 2048, True), ("tp2 dense.w1", 6144, 3072, RELU2, 2048, False),
            ("tp2 dense.w2", 3072, 6144, BF16, 2048, True), ("tp2 sh.w1", 2048, 3072, RELU2, 2048, False),
            ("tp2 sh.w2", 3072, 2048, BF16, 2048, True), ("tp1 dsa.wo", 3072, 4096, BF16, 2048, True),
            ("tp1 dense.w1", 12288, 3072, RELU2, 2048, False), ("tp1 dense.w2", 3072, 12288, BF16, 2048, True),
            ("tp1 sh.w1", 4096, 3072, RELU2, 2048, False), ("tp1 sh.w2", 3072, 4096, BF16, 2048, True)]
        for name, n, k, epi, M, b16 in NPF:
            h = make_w(A8, [n], k, 0)[0]
            xb = torch.randn(M, k, device="cuda", generator=g8).bfloat16()
            q, qs = m.act_quant(xb, A8)
            fl = 2.0 * M * n * k / PEAK8 * 1e3
            row = []
            for f in (5, 6, 46) + ((7, 17) if MXW else ()):
                m.test_pf_cfg(f)
                ms = m.bench(PF, [h], [epi], xdum, M, 50, True, q, qs, None, -1)
                tag = {46: "6 no epi"}.get(f, str(f))
                row.append(f"{tag} {ms:.4f} (×{ms / fl:.2f}, {2.0 * M * n * k / ms / 1e9:.0f} TF)")
            if epi == RELU2 and MXW:  # P1065's kEpiRelu2Q: the next GEMM's MXFP8 input written here (no act quant there)
                m.set_pf_mxw(True)
                for f in (7, 17):
                    m.test_pf_cfg(f)
                    ms = m.bench(PF, [h], [10], xdum, M, 50, True, q, qs, None, -1)
                    row.append(f"{f} relu2q {ms:.4f}")
                m.set_pf_mxw(False)
            if b16:
                m.test_pf_cfg(5)
                ms = m.bench(PF, [h], [epi], xb, M, 50, True, None, None, None, -1)
                row.append(f"bf16 in, form 5 {ms:.4f}")
            m.test_pf_cfg(-1)
            print(f"  {name} [{n} × {k}] M {M} (floor {fl:.4f} ms): " + " · ".join(row))
            m.release(h)
            del xb, q, qs

    if "p4" in PC and MXW:
        print("mx8pf p4. forms 7 / 17 (P1065 k_pfmxw: one tile a CTA / persistent) == form 5 (k_pfmx), bitwise "
              "(ActMxBc, relu2 c 16, pre-quantized activation)")
        m.set_mx(True, 16.0)
        hq, hg = make_w(A8, [4608], 3072, 0)[0], make_w(A8, [2048], 3072, 1)[0]
        m.set_pf_mxw(True)
        on_ = [m.path(PF, hq, 2048, BF16), m.path(PF, hq, 2048, RELU2), m.path(PF, hq, 2048, ADD),
               m.path(PF, hq, 512, BF16), m.path(PF, hg, 2048, GLU), m.path(PF, hq, 2048, F32)]
        m.set_pf_mxw(False)
        off_ = m.path(PF, hq, 2048, BF16)
        check(all(x.startswith("prefill cfg 7 ") for x in on_[:3]) and not any(x.startswith("prefill cfg 7 ")
                                                                                for x in on_[3:])
              and off_.startswith("prefill cfg 5 "), "the rule (P1065 on: bf16 / relu2 / add M 2048 → 7; M 512, glu, "
              "f32 not; off → 5): " + " · ".join(on_) + " · off " + off_)
        m.release(hq), m.release(hg)
        CASES = [  # (name, [rows a weight], k, prefill Ms)
            ("nano dsa.qkv 4608 x 3072", [4608], 3072, (2048, 1000, 129)),
            ("nano sh.w2 3072 x 2048", [3072], 2048, (2048, 777)),
            ("nano dense.w2 3072 x 6144", [3072], 6144, (2048,)),
            ("nano dsa.iq 512 x 3072", [512], 3072, (2048, 129)),
            ("odd 832 x 640", [832], 640, (1000, 200, 129)),
            ("3 weights 1024 x 2048", [1024, 1024, 1024], 2048, (1000, 129)),
        ]
        for name, rows, k, Ms in CASES:
            hs = [make_w(A8, [n], k, 0)[0] for n in rows]
            n0 = rows[0]
            q, qs = act8(Ms[0], k)
            e = torch.randn(Ms[0], n0, device="cuda", generator=g8).bfloat16()
            epis = [("bf16", BF16, None, -1), ("relu2", RELU2, None, -1), ("add", ADD, e, -1), ("add bias", ADD, e, 0)]
            bad = {7: [], 17: []}
            for M in Ms:
                for lab, epi, ee, lde in epis:
                    def run_f(f):
                        m.test_pf_cfg(f)
                        return m.run(PF, hs, [epi] * len(hs), xdum, M, q[:M].contiguous(), qs[:M].contiguous(),
                                     ee[:M].contiguous() if ee is not None else None, lde)
                    ref = run_f(5)
                    for f in (7, 17):
                        out = run_f(f)
                        if not eq(out, ref):
                            bad[f].append(f"M {M} {lab}")
                        del out
                    del ref
            m.test_pf_cfg(-1)
            for f in (7, 17):
                check(not bad[f], f"{name}: form {f} == form 5 bitwise (prefill M {' / '.join(map(str, Ms))}; "
                      f"{', '.join(x[0] for x in epis)})" + (" — differs: " + ", ".join(bad[f]) if bad[f] else ""))
            if all(n % 32 == 0 for n in rows):  # kEpiRelu2Q (P1065's own) == act_quant(form 5's relu2 rows), bitwise
                badq = {7: [], 17: []}
                m.set_pf_mxw(True)
                for M in Ms:
                    m.test_pf_cfg(5)
                    ys = m.run(PF, hs, [RELU2] * len(hs), xdum, M, q[:M].contiguous(), qs[:M].contiguous(), None, -1)
                    refq = [m.act_quant(y, A8) for y in ys]
                    for f in (7, 17):
                        m.test_pf_cfg(f)
                        outs = m.run(PF, hs, [10] * len(hs), xdum, M, q[:M].contiguous(), qs[:M].contiguous(), None, -1)
                        for (rq, rs), o_, n in zip(refq, outs, rows):
                            if not (torch.equal(o_[:, :n], rq) and torch.equal(o_[:, n:n + n // 32], rs)):
                                badq[f].append(f"M {M}")
                        del outs
                    del ys, refq
                m.set_pf_mxw(False)
                m.test_pf_cfg(-1)
                for f in (7, 17):
                    check(not badq[f], f"{name}: form {f} kEpiRelu2Q == gemm_act_quant(form 5 relu2) bitwise (M "
                          f"{' / '.join(map(str, Ms))})" + (" — differs: " + ", ".join(badq[f]) if badq[f] else ""))
            for h in hs:
                m.release(h)
            del q, qs, e
    m.set_mx(False, 0.0)

if a.e8ws:
    # P1030 e8_ws (gemm_e8_ws2.cuh): the e8b prefill GEMM on warp-specialized 256 × 128 tiles at Hy4.1's attention gate /
    # o_proj rank shapes (FP8 block, the upload's split rule: gate.swa split 1, the others 2) and an odd shape (1008 rows:
    # a partial 256-row tile, 15 of 16 m16 tiles; k 4096 → split 8: seven running-sum folds)
    #   w1. every output == the rule's kernel (P1007 tile / P1010 seq / …), bitwise: M 300 / 2048 / 8192 (P1030 forced
    #       where its round rule refuses the shape); the path the rule names with the switch on
    #   w2. ms (pre-quantized activation, cold weights, as test_fp8lin's probe): the rule's kernel, P1030, raster groups
    #       16 / all, and the knockouts (1 no MMA, 2 no copies, 4 no store) at M 2048 / 8192
    PC = set(a.e8ws_cases.split(","))
    ge = torch.Generator().manual_seed(1030)
    xdum = torch.zeros(16, 16, device="cuda").bfloat16()

    def e8w(n, k):  # random e4m3 codes (no NaN), power-of-two block scales — any bit pattern (test_fp8lin's e8_weight)
        w = torch.randint(0, 256, (n, k), generator=ge, dtype=torch.uint8)
        w[(w & 0x7F) == 0x7F] = 0x38
        sc = torch.pow(2.0, torch.randint(-10, -5, ((n + 127) // 128, k // 128), generator=ge).float()).contiguous()
        return m.make(E8, w, [sc], [n], 0, 0)

    def ws_set(on, ko=0, gm=0, all_=0):
        m.set_e8("ws", on), m.set_e8_ws(ko, gm, all_)

    WS = [("gate.swa", 8192, 3072), ("gate.dsa", 4096, 3072), ("o.swa", 3072, 8192), ("o.dsa", 3072, 4096)]
    if "w1" in PC:
        print("e8ws w1. P1030 == the rule's kernel, bitwise")
        for name, n, k, Ms in [(nm, n_, k_, (300, 2048, 8192)) for nm, n_, k_ in WS] + [("odd", 1008, 4096, (300, 1000))]:
            h = e8w(n, k)
            S = m.info(h)[4]
            bad = []
            for M in Ms:
                x = torch.randn(M, k, device="cuda").bfloat16()
                q, qs = m.act_quant(x, E8)
                ws_set(False)
                p0 = m.path(PF, h, M, BF16)
                ref = m.run(PF, [h], [BF16], xdum, M, q, qs, None, -1)
                ws_set(True, 0, 0, 1)  # (every shape: the round rule's refusals too)
                p1 = m.path(PF, h, M, BF16)
                out = m.run(PF, [h], [BF16], xdum, M, q, qs, None, -1)
                if p1 != "P1030" or not eq(out, ref):
                    bad.append(f"M {M} ({p1}{'' if eq(out, ref) else ' differs'})")
                del out
                del ref, q, qs, x
            ws_set(False)
            check(not bad, f"{name} {n} x {k} split {S}: P1030 == {p0} bitwise (M {' / '.join(map(str, Ms))})" +
                  (" — " + ", ".join(bad) if bad else ""))
            m.release(h)

    if "w2" in PC and not a.no_time:
        print("e8ws w2. ms (pre-quantized activation, cold weights): the rule's kernel vs P1030 forms; floor = FLOPs / 206 T")
        TS = set(a.e8ws_shapes.split(",")) - {""}
        TF = set(a.e8ws_forms.split(",")) - {""}
        for name, n, k in WS:
            if TS and name not in TS:
                continue
            h = e8w(n, k)
            S = m.info(h)[4]
            for M in (2048, 8192):
                x = torch.randn(M, k, device="cuda").bfloat16()
                q, qs = m.act_quant(x, E8)
                it = 20 if M == 8192 else 50
                fl = 2.0 * M * n * k / 206e12 * 1e3
                forms = [("rule", False, 0, 0), ("ws", True, 0, 0)]
                if name == "gate.swa":
                    forms += [("ws gm 16", True, 0, 16), ("ws gm all", True, 0, 64)]
                if name in ("gate.swa", "o.swa"):
                    forms += [("ko1 no MMA", True, 1, 0), ("ko2 no copies", True, 2, 0), ("ko4 no store", True, 4, 0)]
                row = []
                for lab, on, ko, gm in forms:
                    if TF and lab not in TF:
                        continue
                    ws_set(on, ko, gm)
                    tag = m.path(PF, h, M, BF16) if lab in ("rule", "ws") else ""
                    t_ = min(m.bench(PF, [h], [BF16], xdum, M, it, True, q, qs, None, -1) for _ in range(2))
                    row.append(f"{lab}{' ' + tag if tag else ''} {t_:.4f} (x{t_ / fl:.2f})")
                ws_set(False)
                print(f"  {name} [{n} x {k}] split {S} M {M} (floor {fl:.4f} ms): " + " | ".join(row), flush=True)
                del q, qs, x
            m.release(h)
    ws_set(False)

print("all passed" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails))
sys.exit(1 if fails else 0)
