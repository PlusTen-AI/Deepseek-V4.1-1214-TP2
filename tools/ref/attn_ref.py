#!/usr/bin/env python3
"""attn_ref.py — the reference of DeepSeek-V4.1-Flash-1214's attention side (K3) and indexer (K4), block by block, in
plain torch (CPU or CUDA): the official ops of HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa inference/model.py /
kernel.py written out (lines in each docstring), plus the rules the engine fixes where the official code leaves them
open (docs/model.md "Our fixed rules": indexer score sums in fp32 in the kernel's tree, ties → the lower entry /
block). The GPU test (engine/tests/test_attn.py) runs these on CUDA against the kernels; `python3 tools/ref/attn_ref.py`
runs the self-checks on the CPU (no weights):

  formats      encode → bytes → decode = the official in-place quantize-dequantize (kernel.py act_quant 41-124,
               fp4_quant_kernel 127-204), bit for bit, edge values included
  compressor   token-by-token steps (chunks of any size, odd / even starts, verify rows rejected and redone) through the
               open-group records = the official one-call prefill (model.py Compressor 458-485), bit for bit
  indexer      our selection = the official top-k on distinct scores; U ≤ 512 = every entry; the two-level selection
               (candidate blocks, then only their entries) = the official masked top-k (model.py 562-611)
  replay       bounded replay (layers 21 … 39 on the last 128 + (19 − k)·127 rows) = the full run on those rows, on a
               toy stack with the same dependence structure (window only after layer 20, layer 20's caches fixed)
  score tree   the kernel's fp32 head-sum tree vs an fp64 sum (the order, documented)
"""
import argparse
import math
import sys

import torch

BF16, F32, F64 = torch.bfloat16, torch.float32, torch.float64
E4M3, E8M0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
D, ROPE, WIN, IDX_D, IDX_H, TOP = 512, 64, 128, 128, 32, 512
CAND_BLOCKS, CAND_BLOCK = 2048, 8


# ================================================================================================ formats (kernel.py)
def _f32(v, like):
    return torch.tensor(v, dtype=F32, device=like.device)


def pow2_ceil(v):
    """kernel.py fast_round_scale: 2^ceil(log2(v)) by the exponent bits (v fp32 > 0 normal)"""
    b = v.contiguous().view(torch.int32)
    e = ((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0).to(torch.int32)
    return torch.ldexp(torch.ones_like(v), e.to(F32))


def e2m1_rne(v):
    """fp32 (clamped to ±6) → (nearest e2m1 value, ties to the even code; its 4-bit code, bit 3 the sign)"""
    a = v.abs()
    c = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int() + (a > 2.5).int() +
         (a >= 3.5).int() + (a > 5.0).int())
    vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=F32, device=v.device)
    sign = torch.signbit(v)
    return torch.where(sign, -vals[c], vals[c]), c | (sign.int() << 3)


def act_quant_inplace(x, block=32):
    """kernel.py act_quant(x, 32, 'ue8m0', e8m0, inplace=True): values (bf16) and (codes e4m3 bytes, scale bytes)"""
    xf = x.float().unflatten(-1, (-1, block))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = pow2_ceil(amax * _f32(1.0 / 448.0, x))
    q = (xf / s).clamp(-448.0, 448.0).to(E4M3)
    vals = (q.float() * s).flatten(-2).to(BF16)
    sb = (torch.log2(s).round() + 127).to(torch.uint8).squeeze(-1)
    return vals, q.view(torch.uint8).flatten(-2), sb


def fp4_quant_inplace(x, block, e4m3_scale):
    """kernel.py fp4_act_quant(x, block, True, scale): values (bf16), codes [.., n] (0 … 15), scale bytes — e4m3 scales
    (compressed KV, block 16): s = e4m3(max(amax, 6·2^-9) / 6) by IEEE division (the tilelang kernel's); e8m0 (indexer,
    block 32): s = 2^ceil(log2(max(amax, 6·2^-126) · fl(1/6))); q = e2m1(clamp(x / s, ±6)) (IEEE division)"""
    xf = x.float().unflatten(-1, (-1, block))
    amax = xf.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        amax = amax.clamp_min(6 * 2.0 ** -9)
        s8 = (amax / torch.full_like(amax, 6.0)).to(E4M3)
        s = s8.float()
        sb = s8.view(torch.uint8).squeeze(-1)
    else:
        amax = amax.clamp_min(6 * 2.0 ** -126)
        s = pow2_ceil(amax * _f32(1.0 / 6.0, x))
        sb = (torch.log2(s).round() + 127).to(torch.uint8).squeeze(-1)
    qv, code = e2m1_rne((xf / s).clamp(-6.0, 6.0))
    vals = (qv * s).flatten(-2).to(BF16)
    return vals, code.flatten(-2), sb


def pack_nibbles(code):
    """[.., n] codes → [.., n/2] bytes, the even value in the low nibble"""
    c = code.to(torch.uint8).unflatten(-1, (-1, 2))
    return c[..., 0] | (c[..., 1] << 4)


def unpack_nibbles(b):
    return torch.stack([b & 15, b >> 4], -1).flatten(-2)


def e2m1_val(code):
    vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=F32, device=code.device)
    v = vals[(code & 7).long()]
    return torch.where((code & 8) != 0, -v, v)


def fp8x32_row(x):
    """[.., 512] bf16 → Fp8x32 rows [.., 528] uint8 ([512 e4m3][16 UE8M0]) and the kept values"""
    vals, q, sb = act_quant_inplace(x, 32)
    return torch.cat([q, sb], -1), vals


def fp8x32_decode(row):
    q, sb = row[..., :512], row[..., 512:528]
    s = torch.ldexp(torch.ones_like(sb, dtype=F32), sb.to(F32) - 127)
    return (q.view(E4M3).float().unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(BF16)


def fp4x16_row(x):
    """[.., 512] bf16 → Fp4x16 rows [.., 288] ([256 e2m1 pairs][32 e4m3]) and the kept values"""
    vals, code, sb = fp4_quant_inplace(x, 16, True)
    return torch.cat([pack_nibbles(code), sb], -1), vals


def fp4x16_decode(row):
    v = e2m1_val(unpack_nibbles(row[..., :256]))
    s = row[..., 256:288].view(E4M3).float()
    return (v.unflatten(-1, (-1, 16)) * s.unsqueeze(-1)).flatten(-2).to(BF16)


def fp4x32_row(x):
    """[.., 128] bf16 → Fp4x32 rows [.., 68] ([64 e2m1 pairs][4 UE8M0]) and the kept values"""
    vals, code, sb = fp4_quant_inplace(x, 32, False)
    return torch.cat([pack_nibbles(code), sb], -1), vals


def fp4x32_decode(row, d=128):
    v = e2m1_val(unpack_nibbles(row[..., :d // 2]))
    sb = row[..., d // 2:d // 2 + d // 32]
    s = torch.ldexp(torch.ones_like(sb, dtype=F32), sb.to(F32) - 127)
    return (v.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(BF16)


# ================================================================================================ RoPE, norms (model.py)
def freqs_cis(seqlen, yarn, device="cpu"):
    """model.py precompute_freqs_cis 369-389 (dim 64; yarn: θ 160,000, original 65,536, factor 16, β 32 / 1; else θ 10,000)"""
    dim, base = ROPE, (160000.0 if yarn else 10000.0)
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=F32, device=device) / dim))
    if yarn:
        orig, factor, bf, bs = 65536, 16, 32, 1

        def corrected_dim(rot):
            return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(bf)), 0)
        high = min(math.ceil(corrected_dim(bs)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=F32, device=device) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen, device=device), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def rope(x, fc, inverse=False):
    """model.py apply_rotary_emb 392-406 on the last 64 dims of x [.., s, (h,) d] (bf16, returned new), fc [s, 32]"""
    y = x.clone()
    t = y[..., -ROPE:]
    xc = torch.view_as_complex(t.float().unflatten(-1, (-1, 2)).contiguous())
    f = fc.conj() if inverse else fc
    if xc.ndim == 3:  # [b, s, 32]
        f = f.view(1, xc.size(1), xc.size(-1))
    else:             # [b, s, h, 32]
        f = f.view(1, xc.size(1), 1, xc.size(-1))
    t.copy_(torch.view_as_real(xc * f).flatten(-2))
    return y


def rmsnorm(x, w, eps=1e-20):
    """model.py RMSNorm 288-293"""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (w * xf).to(x.dtype)


# ================================================================================================ window KV
def window_rows(kv_raw, normw, fc):
    """model.py _window_kv 705-708: kv_norm(wkv(x)) → RoPE → act_quant(32, ue8m0) in place. kv_raw [1, s, 512] bf16
    (wkv's output), fc the positions' freqs → (rows [s, 528], values [s, 512])"""
    kv = rmsnorm(kv_raw, normw) if normw is not None else kv_raw
    kv = rope(kv, fc)
    return fp8x32_row(kv[0])


# ================================================================================================ compressor
def pool2(kv0, s0, kv1, s1):
    """model.py 475 / 482 for a group of two: (kv * score.softmax(dim)).sum(dim) — softmax of two as torch's kernel
    computes it (m = max, e = exp(s − m), p = e / (e0 + e1)), the products, their sum; then bf16 (485)"""
    m = torch.maximum(s0, s1)
    e0, e1 = torch.exp(s0 - m), torch.exp(s1 - m)
    sm = e0 + e1
    return (kv0 * (e0 / sm) + kv1 * (e1 / sm)).to(BF16)


def lin_rows(x, w):
    """a bf16 linear one row at a time (x [n, k] bf16, w [o, k] bf16 → [n, o] bf16, fp32 sums): the reference's own
    batch dependence kept out of the step checks (a GEMM's order may change with its M)"""
    return torch.stack([torch.nn.functional.linear(x[i:i + 1], w)[0] for i in range(x.size(0))])


def compress_prefill(kvs, kv1, ratio, normw, wk, knorm, fc_all):
    """model.py Compressor.forward (start_pos 0) 458-475 + Indexer 537-547 + _compress_kv 752-762 over a whole sequence
    in one call: kvs [s, 1024] fp32 (kv ‖ score, ratio 2) or kv1 [s, 512] bf16 (ratio 1) → (comp rows [n, 288], index
    key rows [n, 68]), n = s // ratio; fc_all: the YaRN freqs of positions 0 … s − 1"""
    if ratio == 1:
        lat = rmsnorm(kv1, normw)
    else:
        s = kvs.size(0)
        cut = s - s % ratio
        kv, sc = kvs[:cut, :D].unflatten(0, (-1, 2)), kvs[:cut, D:].unflatten(0, (-1, 2))
        lat = rmsnorm(pool2(kv[:, 0], sc[:, 0], kv[:, 1], sc[:, 1]), normw)
    n = lat.size(0)
    fc = fc_all[: n * ratio: ratio]
    k = rmsnorm(lin_rows(lat, wk), knorm)  # bf16 linear (wk [128, 512])
    k = rope(k.unsqueeze(0), fc)[0]
    krows, _ = fp4x32_row(k)
    lat = rope(lat.unsqueeze(0), fc)[0]
    crows, _ = fp4x16_row(lat)
    return crows, krows


class CompressorSteps:
    """the engine's compressor (csa.h csa_compress) step by step: rows of any step (chunk or verify rows) in position
    order; a row at odd pos (ratio 2) closes its group with pos − 1 from its own step or from the open-group record of
    pos − 1 ((pos − 1) / 2 mod R); every even row within 2R of its step's end writes its record. Entries land at their
    index (a rejected row's entry is rewritten when its position is redone)."""

    def __init__(self, ratio, normw, wk, knorm, fc_all, n_max, R=64):
        self.ratio, self.normw, self.wk, self.knorm, self.fc_all, self.R = ratio, normw, wk, knorm, fc_all, R
        self.comp = torch.zeros(n_max, 288, dtype=torch.uint8, device=wk.device)
        self.keys = torch.zeros(n_max, 68, dtype=torch.uint8, device=wk.device)
        self.rec = torch.zeros(R, 1024, dtype=F32, device=wk.device)

    def step(self, p0, kvs=None, kv1=None):
        n = (kvs if kvs is not None else kv1).size(0)
        for i in range(n):
            p = p0 + i
            if self.ratio == 2:
                if p % 2 == 0:
                    continue
                prev = kvs[i - 1] if p - 1 >= p0 else self.rec[((p - 1) // 2) % self.R]
                lat = rmsnorm(pool2(prev[:D], prev[D:], kvs[i, :D], kvs[i, D:]), self.normw)
                j = (p - 1) // 2
            else:
                lat = rmsnorm(kv1[i], self.normw)
                j = p
            fc = self.fc_all[j * self.ratio: j * self.ratio + 1]
            k = rmsnorm(lin_rows(lat.unsqueeze(0), self.wk), self.knorm)
            k = rope(k.unsqueeze(0), fc)[0]
            self.keys[j] = fp4x32_row(k)[0][0]
            lt = rope(lat.view(1, 1, D), fc)[0]
            self.comp[j] = fp4x16_row(lt)[0][0]
        if self.ratio == 2:
            pend = p0 + n - 1
            for i in range(n):
                p = p0 + i
                if p % 2 == 0 and p > pend - 2 * self.R:
                    self.rec[(p // 2) % self.R] = kvs[i]


# ================================================================================================ indexer
def idx_q(qi, wp, fc):
    """model.py Indexer 551-556: q = wq_b(qr) [s, 32, 128] bf16 → RoPE (dims 64 …) → fp4_act_quant(32) in place;
    weights = weights_proj(x) · (128^-0.5 · 32^-0.5) (bf16) → (q rows [s, 32, 68], q values, w fp32 [s, 32])"""
    q = rope(qi.unsqueeze(0), fc)[0]
    qrows, qv = fp4x32_row(q)
    w = (wp * (IDX_D ** -0.5 * IDX_H ** -0.5)).float()
    return qrows, qv, w


def scores_official(qv, w, kv):
    """model.py 557-558 as written (bf16 einsum, bf16 relu · w, bf16 head sum): qv [s, 32, 128], kv [t, 128] bf16"""
    sc = torch.einsum("shd,td->sht", qv, kv)
    return (sc.relu_() * w.to(BF16).unsqueeze(-1)).sum(dim=1)


def scores_tree(qv, w, kv):
    """the engine's score (indexer.h), model.py 556-558's dtypes: the dot q_h · k_t rounded to bf16 (the bf16 einsum;
    the fp32 sum itself exact for e2m1 × e2m1 of this size — computed in fp64), relu, × w_h rounded to bf16 (bf16 ×
    bf16), the heads summed in fp32 — per 16-head half s_g = p_g + p_{g+8}, ((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7)), then
    half 0 + half 1 — and the sum rounded to bf16 (torch's bf16 .sum: fp32 accumulation, one rounding). → [s, t] fp32
    holding bf16 values"""
    bf = torch.bfloat16
    d = torch.einsum("shd,td->sht", qv.double(), kv.double()).float().to(bf).float()
    p = (torch.relu(d) * w.unsqueeze(-1)).to(bf).float()  # [s, 32, t] bf16 products
    halves = []
    for h0 in (0, 16):
        s = [p[:, h0 + g] + p[:, h0 + g + 8] for g in range(8)]
        halves.append(((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])))
    return (halves[0] + halves[1]).to(bf).float()


def topk_rule(score, U, k=TOP):
    """our selection of one row: the top min(k, U) of entries 0 … U − 1 by (score, then the lower entry), ascending;
    U ≤ k: every entry"""
    if U <= k:
        return list(range(U))
    sc = score[:U].double().tolist()
    order = sorted(range(U), key=lambda e: (-sc[e], e))
    return sorted(order[:k])


def blocks_rule(score, U, kb=CAND_BLOCKS, blk=CAND_BLOCK):
    """layer 20's candidate blocks of one row: block maxima over entries < U, the newest block pinned, the top kb by
    (max, then the lower block) → sorted block indices (≤ kb blocks: all)"""
    nb = (U + blk - 1) // blk
    if nb <= kb:
        return list(range(nb))
    sc = score[:U].double()
    pad = torch.full((nb * blk - U,), -math.inf, dtype=F64, device=sc.device)
    bm = torch.cat([sc, pad]).view(nb, blk).amax(-1).tolist()
    bm[nb - 1] = math.inf
    order = sorted(range(nb), key=lambda b: (-bm[b], b))
    return sorted(order[:kb])


def cand_select_rule(score_fn, U, blocks, k=TOP, blk=CAND_BLOCK):
    """layers 24 … 36: score only the blocks' entries < U (compact order), top k by (score, lower entry)"""
    ents = [b * blk + e for b in blocks for e in range(blk) if b * blk + e < U]
    if U <= k:
        return list(range(U))
    sc = score_fn(ents).double().tolist()
    order = sorted(range(len(ents)), key=lambda i: (-sc[i], ents[i]))
    return sorted(ents[i] for i in order[:k])


def official_select(index_score, compress_lens, k=TOP):
    """model.py 579-581 for one decode row: topk(min(k, end//ratio)) then sorted, −1 past compress_lens"""
    topk = min(k, index_score.size(-1))
    idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    return [int(i) for i in idxs.tolist() if i < compress_lens]


def official_candidates(logits, compress_lens, topk_blocks=CAND_BLOCKS, block_size=CAND_BLOCK):
    """model.py select_candidate_blocks 584-611 (verbatim)"""
    width = logits.size(-1)
    scores = torch.nn.functional.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


# ================================================================================================ attention
def attention_ref(q, keys, sink, scale=D ** -0.5):
    """kernel.py sparse_attn's math in fp64: q [h, 512] bf16, keys [n, 512] bf16 (window + compressed values), sink [h]
    → o [h, 512] fp64 (before the bf16 cast and the inverse RoPE)"""
    s = (q.double() @ keys.double().T) * scale
    m = torch.maximum(s.amax(-1), sink.double())
    e = torch.exp(s - m[:, None])
    den = e.sum(-1) + torch.exp(sink.double() - m)
    return (e @ keys.double()) / den[:, None]


# ================================================================================================ bounded replay
def replay_rows(k):
    """rows layer 20 + k runs at the end of a prompt (k = 0 … 19): 128 + (19 − k)·127 (docs/model.md "Bounded replay")"""
    return WIN + (19 - k) * (WIN - 1)


# ================================================================================================ self-checks (CPU)
def _rand_bf16(*shape, scale=1.0, gen=None):
    return (torch.randn(*shape, generator=gen) * scale).to(BF16)


def check_formats(gen):
    x = _rand_bf16(64, 512, scale=3.0, gen=gen)
    x[0] = 0
    x[1, :32] = 1e-6
    x[2, :16] = -1e-30
    x[3] = _rand_bf16(512, scale=1e4, gen=gen)
    x[4, ::2] = 448.0
    x[5, 5] = -0.0
    bad = 0
    rows, vals = fp8x32_row(x)
    bad += int((fp8x32_decode(rows).view(torch.int16) != vals.view(torch.int16)).sum())
    rows, vals = fp4x16_row(x)
    bad += int((fp4x16_decode(rows).view(torch.int16) != vals.view(torch.int16)).sum())
    k = x[:, :128]
    rows, vals = fp4x32_row(k)
    bad += int((fp4x32_decode(rows).view(torch.int16) != vals.view(torch.int16)).sum())
    # the in-place values as the official stand-in computes them (tools/ref/shim/kernel.py t_act_quant /
    # t_fp4_act_quant, with the e4m3 scale by IEEE division as the tilelang kernel)
    xf = x.float().unflatten(-1, (-1, 32))
    s = pow2_ceil(xf.abs().amax(-1, keepdim=True).clamp_min(1e-4) * _f32(1 / 448, x))
    ref = ((xf / s).clamp(-448, 448).to(E4M3).float() * s).flatten(-2).to(BF16)
    bad += int((ref.view(torch.int16) != fp8x32_decode(fp8x32_row(x)[0]).view(torch.int16)).sum())
    return bad


def check_compressor(gen, ratio, n=301):
    dev = "cpu"
    normw = _rand_bf16(D, scale=0.5, gen=gen) + 1
    wk = _rand_bf16(IDX_D, D, scale=D ** -0.5, gen=gen)
    knorm = _rand_bf16(IDX_D, scale=0.5, gen=gen) + 1
    fc = freqs_cis(n + 2, True, dev)
    kvs = torch.randn(n, 2 * D, generator=gen) * 2
    kv1 = _rand_bf16(n, D, scale=2, gen=gen)
    c_ref, k_ref = compress_prefill(kvs, kv1, ratio, normw, wk, knorm, fc)
    nent = n // ratio
    bad = 0
    # one call; chunks of 64 from an even start; decode-like steps of 1 … 6 rows with rejected rows redone
    plans = [[(0, n)], [(p, min(64, n - p)) for p in range(0, n, 64)]]
    g = torch.Generator().manual_seed(7)
    steps, p = [], 0
    while p < n:
        m = int(torch.randint(1, 7, (1,), generator=g))
        m = min(m, n - p)
        steps.append((p, m))
        if m > 2 and int(torch.randint(0, 2, (1,), generator=g)):  # a verify: keep 1 … m − 1 rows, redo the rest
            keep = int(torch.randint(1, m, (1,), generator=g))
            p += keep
        else:
            p += m
    plans.append(steps)
    for plan in plans:
        cs = CompressorSteps(ratio, normw, wk, knorm, fc, nent + 1)
        for si, (p0, m) in enumerate(plan):
            a, b = kvs[p0:p0 + m].clone(), kv1[p0:p0 + m].clone()
            nxt = plan[si + 1][0] if si + 1 < len(plan) else n
            keep = nxt - p0  # rows past it are a verify's rejected drafts: other inputs, redone by the next step
            if keep < m:
                a[keep:] = torch.randn(m - keep, 2 * D, generator=g) * 2
                b[keep:] = _rand_bf16(m - keep, D, scale=2, gen=g)
            cs.step(p0, a if ratio == 2 else None, b if ratio == 1 else None)
        bad += int((cs.comp[:nent] != c_ref).sum()) + int((cs.keys[:nent] != k_ref).sum())
    return bad


def check_indexer(gen):
    bad = 0
    # distinct scores: our rule = the official top-k (decode rows of a few lengths)
    for U in (300, 512, 513, 2000, 9000):
        sc = torch.randn(U, generator=gen)
        ours = topk_rule(sc, U)
        off = official_select(sc, U)
        bad += int(ours != off)
    # ties: lower entries first
    sc = torch.zeros(1000)
    bad += int(topk_rule(sc, 1000) != list(range(512)))
    # two levels at U > 16,384: candidate blocks (ours = official on distinct block maxima), then the second level's
    # selection = the official masked top-k
    U = 20011
    s20 = torch.randn(U, generator=gen)
    s24 = torch.randn(U, generator=gen)
    blocks = blocks_rule(s20, U)
    keep = official_candidates(s20.unsqueeze(0), U)[0]
    off_blocks = sorted({e // CAND_BLOCK for e in torch.nonzero(keep).flatten().tolist()})
    bad += int(blocks != off_blocks)
    ours = cand_select_rule(lambda ents: s24[torch.tensor(ents)], U, blocks)
    off = official_select(s24.masked_fill(~keep, -math.inf), U)
    bad += int(ours != off)
    # ≤ 2048 blocks: every block, and the second level = the plain top-k
    U = 9000
    s = torch.randn(U, generator=gen)
    b = blocks_rule(s, U)
    bad += int(b != list(range((U + 7) // 8)))
    bad += int(cand_select_rule(lambda ents: s[torch.tensor(ents)], U, b) != topk_rule(s, U))
    return bad


def check_score_tree(gen):
    s, t = 4, 257
    qv = fp4x32_row(_rand_bf16(s, IDX_H, IDX_D, gen=gen))[1]
    kv = fp4x32_row(_rand_bf16(t, IDX_D, gen=gen))[1]
    w = (_rand_bf16(s, IDX_H, gen=gen) * IDX_D ** -0.5 * IDX_H ** -0.5).float()
    tree = scores_tree(qv, w, kv).double()
    exact = (torch.relu(torch.einsum("shd,td->sht", qv.double(), kv.double())) * w.double().unsqueeze(-1)).sum(1)
    big = exact.abs().amax(-1, keepdim=True)  # error against the row's largest score (sums cancel: w has both signs)
    rel = ((tree - exact).abs() / big).max().item()
    official = scores_official(qv, w, kv).double()
    rel_off = ((official - exact).abs() / big).max().item()
    return rel, rel_off


def check_replay(gen, L=8, n=1400, dim=16):
    """toy stack: layers 0 … L−1 each h ← h + f(window-127 mix of h) + g(fixed caches); the 'layer 20' is layer 0 here
    (its caches from all rows); layers 1 … L−1 depend on the window only. Running layer k on the last
    128 + (L−1−k)·127 rows gives the last row of every layer, and the last 128 rows' window keys of every layer, bit for
    bit."""
    Wk = [torch.randn(dim, dim, generator=gen, dtype=F64) / dim for _ in range(L)]
    Wv = [torch.randn(dim, dim, generator=gen, dtype=F64) / dim for _ in range(L)]
    cache = torch.randn(64, dim, generator=gen, dtype=F64)  # layer 0's compressed entries (fixed for the toy)
    h0 = torch.randn(n, dim, generator=gen, dtype=F64)

    def layer(i, h, start_pos):
        """the rows h (positions start_pos …) of layer i: window attention over max(start, p − 127) … p of this call
        plus the cache's attention; returns (h_out, window keys)"""
        k = h @ Wk[i]
        out = torch.empty_like(h)
        for r in range(h.size(0)):
            lo = max(0, r - (WIN - 1))
            kk = torch.cat([k[lo:r + 1], cache])
            a = torch.softmax(kk @ h[r], 0)
            out[r] = h[r] + torch.tanh(a @ (kk @ Wv[i]))
        return out, k

    full_h, full_k = [], []
    h = h0
    for i in range(L):
        h, k = layer(i, h, 0)
        full_h.append(h), full_k.append(k)
    h = h0
    bad = 0
    for i in range(L):
        rows = WIN + (L - 1 - i) * (WIN - 1)
        hin = h[-rows:] if i > 0 else h0  # layer 0 ('20') reads every row for its caches; its output: the last rows
        out, k = layer(i, hin, n - hin.size(0))
        last = out[-(WIN + (L - 2 - i) * (WIN - 1)):] if i < L - 1 else out[-1:]
        bad += int((last != full_h[i][-last.size(0):]).sum())
        bad += int((k[-WIN:] != full_k[i][-WIN:]).sum())
        h = out
    return bad


def selftest():
    gen = torch.Generator().manual_seed(1214)
    res = {}
    res["formats"] = check_formats(gen)
    res["compressor r2"] = check_compressor(gen, 2)
    res["compressor r1"] = check_compressor(gen, 1)
    res["indexer"] = check_indexer(gen)
    res["replay"] = check_replay(gen)
    rel, rel_off = check_score_tree(gen)
    ok = all(v == 0 for v in res.values())
    for k, v in res.items():
        print(f"[attn_ref] {k:14s} {'same' if v == 0 else f'DIFF {v}'}")
    print(f"[attn_ref] score tree     |fp32 tree − fp64| / row max {rel:.2e} (the official bf16 form: {rel_off:.2e})")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.parse_args()
    sys.exit(selftest())
