"""nvfp4_ref.py — the drafters' 4-bit weights in Python (torch), as the engine's linear library makes them: kernels/linear
lin_make_nvfp4 (fp32 arithmetic, its rounding thresholds, a subnormal scale raised to 2^-6, a zero group's scale 1 and
codes 0). One copy for every engine's drafter tool (12-12 rule: drafters are 4-bit), e.g. a model's tools/draft_q4.py:
  from nvfp4_ref import E2M1, global_scale, nvfp4, dequant
global_scale(ws) → g; nvfp4(w, g) → (codes u8 [n, k/2], scales e4m3 [n, k/16]) — the device bytes; dequant(codes,
scales, g) → the fp32 weights a reference uses. A change of lin_make_nvfp4's rule is made here and nowhere else.
Meta muse-inference's 16-bit decode (kernels/linear forms 1 / 2, lin_nvfp4_muse): muse_gs(ws2) → (amax, gs) as its
checkpoint converter makes the target's global scale; muse_dequant(codes, scales, scale, div) → the bf16 weights its
W4A16 kernels multiply (div: c = e4m3 / scale, the target's gs; else c = e4m3 · scale, the drafter's ws2)."""
import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def global_scale(ws):
    """lin_make_nvfp4: g = amax / (448·6) in fp32 (1 for an all-zero matrix)"""
    amax = max(float(w.float().abs().max()) for w in ws)
    a = torch.tensor(amax, dtype=torch.float32)
    return a / torch.tensor(448.0 * 6.0, dtype=torch.float32) if amax > 0 else torch.tensor(1.0, dtype=torch.float32)


def nvfp4(w, g):
    """bf16 [n, k] → (codes u8 [n, k/2], scales e4m3 [n, k/16]) as lin_make_nvfp4 (fp32 arithmetic, its thresholds)"""
    n, k = w.shape
    g = g.to(w.device)
    x = w.float().view(n, k // 16, 16)
    a = x.abs().amax(-1)                                                       # [n, k/16]
    s = (a / (6.0 * g)).clamp(max=448.0).to(torch.float8_e4m3fn)             # satfinite RNE
    sf = s.float()
    sub = (sf > 0) & (sf < 2.0 ** -6)                                         # subnormal: raised to 2^-6
    nsub = int(sub.sum())
    if nsub:
        sf = torch.where(sub, torch.full_like(sf, 2.0 ** -6), sf)
        s = sf.to(torch.float8_e4m3fn)
    zero = sf == 0
    one = torch.ones_like(sf).to(torch.float8_e4m3fn)
    s = torch.where(zero, one.view(torch.uint8), s.view(torch.uint8)).view(torch.float8_e4m3fn)  # zero group: scale 1
    v = x / (sf * g).unsqueeze(-1)
    av = v.abs()
    m = torch.zeros_like(av, dtype=torch.uint8)
    for th, gt, code in ((0.25, True, 1), (0.75, False, 2), (1.25, True, 3), (1.75, False, 4), (2.5, True, 5),
                         (3.5, False, 6), (5.0, True, 7)):
        m = torch.where((av > th) if gt else (av >= th), code, m).to(torch.uint8)
    m = m | ((v < 0).to(torch.uint8) << 3)
    m = torch.where(zero.unsqueeze(-1), 0, m).to(torch.uint8).view(n, k)
    codes = (m[:, 0::2] | (m[:, 1::2] << 4)).contiguous()
    nvfp4.subnormal = getattr(nvfp4, "subnormal", 0) + nsub
    return codes, s.contiguous()


def dequant(codes, scales, g):
    """(codes, scales, g) → fp32 [n, k]: e2m1 · e4m3 · g (the reference's weights)"""
    n = codes.shape[0]
    lo, hi = (codes & 15).long(), (codes >> 4).long()
    c = torch.stack([lo, hi], -1).view(n, -1)
    v = E2M1.to(codes.device)[c & 7] * torch.where(c >= 8, -1.0, 1.0)
    return (v.view(n, -1, 16) * scales.float().unsqueeze(-1)).view(n, -1) * g


def muse_gs(ws2):
    """the target's global scale from a group's stored weight_scale_2 (muse-inference convert_hf_checkpoint.py:375-485:
    amax = bf16(fl(ws2 · 2688)), gs = fl(fl(1 / fl32(amax)) · 2688)) → (amax fp32, gs fp32) as Python floats"""
    w = torch.tensor(float(ws2), dtype=torch.float32)
    amax = (w * torch.tensor(2688.0, dtype=torch.float32)).bfloat16().float()
    gs = (torch.tensor(1.0, dtype=torch.float32) / amax) * torch.tensor(2688.0, dtype=torch.float32)
    return float(amax), float(gs)


def muse_dequant(codes, scales, scale, div):
    """(codes u8 [n, k/2], scales e4m3-as-u8 [n, k/16], scale) → bf16 [n, k]: w = bf16(fl(e2m1 · c)) with c = fl(e4m3 /
    scale) (div: muse's IEEE quotient by the global scale — nvfp4_quantized_gemm.py:336-385 _block_factor DIV_PTS) or
    c = fl(e4m3 · scale) (the drafter's per_tensor_scale multiply); fp32 arithmetic, one rounding each, then RN to bf16
    (kernels/linear sc_fp4_mu + dq_fp4_mu: the same bits for every non-negative scale byte; a −0 byte (0x80, not in
    modelopt checkpoints) gives +0 there, muse's Markstein quotient, where this gives −0 — a zero weight's sign)"""
    n = codes.shape[0]
    lo, hi = (codes & 15).long(), (codes >> 4).long()
    q = torch.stack([lo, hi], -1).view(n, -1)
    e2m1 = E2M1.to(codes.device)[q & 7] * torch.where(q >= 8, -1.0, 1.0)            # fp32, exact
    s = scales.view(torch.float8_e4m3fn).float()                                     # fp32, exact
    sc = torch.tensor(float(scale), dtype=torch.float32, device=codes.device)
    c = s / sc if div else s * sc                                                    # [n, k/16], one rounding
    return (e2m1.view(n, -1, 16) * c.unsqueeze(-1)).view(n, -1).bfloat16()
