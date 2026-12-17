# Copied from the 2.8 pack's KL tool (shim/kernel.py, sha256 74238bbfc604); its rounding code is Pico's ref/torchref/kernel.py (MIT, Andy Shu).
"""kernel.py shim for DeepSeek-V4.1-Flash-1214 inference/model.py (imported as `kernel` ahead of the official one).

model.py does `from kernel import act_quant, fp4_act_quant, fp4_gemm, fp8_gemm, hc_split_sinkhorn, sparse_attn`. This
module answers that import. Per op it runs DeepSeek's own tilelang kernel (inference/kernel.py, loaded under another
module name) when KL_KERNELS=auto and the kernel imports and runs on this GPU, and a pure-torch stand-in otherwise:

  op                  official (auto)          stand-in (same rounding and scale rules; what differs)
  act_quant           yes                      bit-equal: fp32 amax, 2^ceil(log2(amax/448)) by the exponent bits, RNE e4m3
  fp4_act_quant       yes                      bit-equal: same, RNE e2m1 (ties to even mantissa), e8m0/32 or e4m3/16 scales
  fp8_gemm            yes                      exact dequant of both operands to bf16 (e4m3 x 2^k fits bf16), one bf16 GEMM
                                               with fp32 accumulation, bf16 out: the fp32 summation order differs
  fp4_gemm            yes                      same (e2m1 x 2^k fits bf16)
  sparse_attn         only <= 16 heads (*)     online softmax over 64-key blocks in index order, running max from -1e30,
                                               fp32 scores/sums, P cast to bf16 for P.V, sink in the denominator: the
                                               fp32 summation order of the two products differs
  hc_split_sinkhorn   yes                      same fp32 formulas in the same order
  (*) the tilelang sparse_attn needs 141,312 B of shared memory at 64 heads; GB10 gives ~100 KB (Pico ref record).

KL_KERNELS=torch forces every stand-in. The stand-ins' rounding code is Pico's ref/torchref/kernel.py
(PlusTen-AI/DeepSeek-V4.1-1214-Tp4, MIT; on GB10 bit-equal to the tilelang act_quant / fp4_act_quant, 99.99 % for the
GEMMs, 99.74 % for sparse_attn at 16 heads); the GEMMs and sparse_attn are rewritten here
(bf16 exact-dequant GEMM, vectorised blocks). USED records which implementation each op ran with.
"""
import importlib.util
import os

import torch

MODE = os.environ.get("KL_KERNELS", "auto")
OFFICIAL_PATH = os.environ.get("KL_OFFICIAL_KERNEL", "")       # path of the official inference/kernel.py
USED = {}                                                       # op -> "official" | "torch"
DISABLED = {}                                                   # op -> why the official kernel is not used
_OFF = None
_OFF_ERR = None


def official():
    """the official kernel module, or None (import failed / KL_KERNELS=torch)"""
    global _OFF, _OFF_ERR
    if MODE == "torch" or not OFFICIAL_PATH:
        return None
    if _OFF is None and _OFF_ERR is None:
        try:
            spec = importlib.util.spec_from_file_location("dsv41_official_kernel", OFFICIAL_PATH)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            _OFF = m
        except Exception as e:  # tilelang missing or not built for this GPU
            _OFF_ERR = f"{type(e).__name__}: {e}"
    return _OFF


def official_error():
    return _OFF_ERR


def _mark(op, how):
    USED.setdefault(op, how)


def _use(op, *tensors):
    return official() is not None and op not in DISABLED and all(t.is_cuda for t in tensors)


def validate(device="cuda"):
    """run each official op once on small inputs; an op that fails to compile or run on this GPU is disabled (its
    stand-in runs instead, for the whole run). Returns DISABLED."""
    off = official()
    if off is None:
        return {"all": official_error() or "KL_KERNELS=torch"}
    E8 = torch.float8_e8m0fnu
    x = torch.randn(64, 1024, device=device, dtype=torch.float32).to(torch.bfloat16)
    w8 = (torch.randn(256, 1024, device=device, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
    s8 = torch.full((8, 32), 2.0 ** -6, device=device, dtype=torch.float32).to(E8)
    w4 = torch.randint(0, 256, (256, 512), device=device, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s4 = torch.full((256, 32), 2.0 ** -6, device=device, dtype=torch.float32).to(E8)
    tests = {
        "act_quant": lambda: (off.act_quant(x.clone(), 32, "ue8m0", E8, True), off.act_quant(x, 32, "ue8m0", E8)),
        "fp4_act_quant": lambda: (off.fp4_act_quant(x.clone(), 32, True),
                                  off.fp4_act_quant(x[:, :512].clone(), 16, True, torch.float8_e4m3fn)),
        "fp8_gemm": lambda: off.fp8_gemm(*off.act_quant(x, 32, "ue8m0", E8), w8, s8, E8, 32),
        "fp4_gemm": lambda: off.fp4_gemm(*off.act_quant(x, 32, "ue8m0", E8), w4, s4, E8, 32),
        "hc_split_sinkhorn": lambda: off.hc_split_sinkhorn(torch.randn(1, 8, 24, device=device, dtype=torch.float32),
                                                           torch.rand(3, device=device, dtype=torch.float32),
                                                           torch.randn(24, device=device, dtype=torch.float32)),
        "sparse_attn": lambda: off.sparse_attn(torch.randn(1, 4, 16, 512, device=device, dtype=torch.float32).to(torch.bfloat16),
                                               torch.randn(1, 64, 512, device=device, dtype=torch.float32).to(torch.bfloat16),
                                               torch.zeros(16, device=device, dtype=torch.float32),
                                               torch.randint(0, 64, (1, 4, 64), device=device, dtype=torch.int32), 512 ** -0.5),
    }
    for op, fn in tests.items():
        try:
            fn()
            torch.cuda.synchronize()
        except Exception as e:
            DISABLED[op] = f"{type(e).__name__}: {str(e)[:200]}"
    return DISABLED


# ----------------------------------------------------------------------------------------------- rounding helpers

def fast_round_scale(amax, max_inv):
    """2**ceil(log2(amax * max_inv)) via the exponent bits, like the tilelang kernel (fp32)"""
    v = amax.float() * torch.tensor(max_inv, dtype=torch.float32, device=amax.device)
    bits = v.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & ((1 << 23) - 1)
    e = exp - 127 + (man != 0).to(torch.int32)
    return torch.ldexp(torch.ones_like(v), e.float())


def fp8_rt(x):
    """fp32 -> e4m3fn -> fp32, round to nearest even (inputs already clamped to +-448)"""
    return x.to(torch.float8_e4m3fn).float()


def fp4_rne(x):
    """fp32 (clamped to +-6) -> nearest e2m1 value, ties to the even mantissa"""
    a = x.abs()
    r = torch.zeros_like(a)
    r = torch.where(a > 0.25, torch.full_like(a, 0.5), r)
    r = torch.where(a >= 0.75, torch.full_like(a, 1.0), r)
    r = torch.where(a > 1.25, torch.full_like(a, 1.5), r)
    r = torch.where(a >= 1.75, torch.full_like(a, 2.0), r)
    r = torch.where(a > 2.5, torch.full_like(a, 3.0), r)
    r = torch.where(a >= 3.5, torch.full_like(a, 4.0), r)
    r = torch.where(a > 5.0, torch.full_like(a, 6.0), r)
    return torch.copysign(r, x)


FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


# ----------------------------------------------------------------------------------------------- stand-ins

def t_act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    N = x.size(-1)
    xf = x.float().unflatten(-1, (N // block_size, block_size))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    if scale_fmt is not None:
        s = fast_round_scale(amax, 1.0 / 448.0)
    else:
        s = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32, device=x.device)
    q = (xf / s).clamp(-448.0, 448.0)
    if inplace:
        x.copy_((fp8_rt(q) * s).flatten(-2).to(x.dtype))
        return x
    y = q.flatten(-2).to(torch.float8_e4m3fn)
    return y, s.squeeze(-1).to(scale_dtype)


def t_fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace, "only the in-place form is used by model.py"
    N = x.size(-1)
    xf = x.float().unflatten(-1, (N // block_size, block_size))
    amax = xf.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp_min(6 * (2 ** -9))
        s = fp8_rt(amax / 6.0)
    else:
        amax = amax.clamp_min(6 * (2 ** -126))
        s = fast_round_scale(amax, 1.0 / 6.0)
    q = fp4_rne((xf / s).clamp(-6.0, 6.0))
    x.copy_((q * s).flatten(-2).to(x.dtype))
    return x


def deq_act(a, a_s, block):
    """fp8 activation x its per-block scale -> bf16, exactly (e4m3 x 2^k is a bf16 value)"""
    K = a.size(-1)
    v = a.float().unflatten(-1, (K // block, block)) * a_s.float().unsqueeze(-1)
    return v.flatten(-2).to(torch.bfloat16)


def deq_fp8_w(w, s, block=32):
    out, inn = w.shape
    sc = s.float().repeat_interleave(block, 0)[:out].repeat_interleave(block, 1)[:, :inn]
    return (w.float() * sc).to(torch.bfloat16)


def deq_fp4_w(w, s, block=32):
    raw = w.view(torch.uint8)
    lo, hi = (raw & 0x0F).long(), (raw >> 4).long()
    tab = torch.tensor(FP4_VALUES, dtype=torch.float32, device=w.device)
    vals = torch.stack([tab[lo], tab[hi]], dim=-1).flatten(-2)
    return (vals * s.float().repeat_interleave(block, 1)).to(torch.bfloat16)


CHECK_FINITE = os.environ.get("KL_CHECK_DEQUANT", "1") != "0"


def _finite(v, what):
    """e4m3 / e2m1 x 2^k is a bf16 value unless it leaves bf16's range: check the weights once (they are cached)"""
    if CHECK_FINITE and not torch.isfinite(v).all():
        raise FloatingPointError(f"{what}: dequantized operand not finite in bf16")


def mm_bf16(a, w):
    """a [M, K] bf16 @ w [N, K]^T bf16 -> bf16, fp32 accumulation (reduced-precision reductions are off)"""
    return a @ w.t()


def t_fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    w = getattr(b, "_deq", None)
    if w is None:
        w = deq_fp8_w(b, b_s, block_size)
        _finite(w, "fp8 weight")
    K = a.size(-1)
    x = deq_act(a.reshape(-1, K), a_s.reshape(-1, K // block_size), block_size)
    y = mm_bf16(x, w)
    return y.view(*a.shape[:-1], -1).to(torch.get_default_dtype())


def t_fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    w = getattr(b, "_deq", None)
    if w is None:
        w = deq_fp4_w(b, b_s)
        _finite(w, "fp4 weight")
    K = a.size(-1)
    x = deq_act(a.reshape(-1, K), a_s.reshape(-1, K // act_block_size), act_block_size)
    y = mm_bf16(x, w)
    return y.view(*a.shape[:-1], -1).to(torch.get_default_dtype())


def _f32mm(x, y):
    """fp32 product of bf16 operands (exact products, fp32 sums): mm with fp32 out on CUDA, else upcast"""
    if x.is_cuda:
        try:
            return torch.bmm(x, y, out_dtype=torch.float32)
        except (TypeError, RuntimeError, NotImplementedError):
            pass
    return torch.bmm(x.float(), y.float())


SA_CHUNK_BYTES = int(os.environ.get("KL_SA_CHUNK_MB", "2048")) << 20
EXACT_P = os.environ.get("DSV41_REF_EXACT_P") == "1"  # diagnostics: P·V with P in fp32 (not the kernel's bf16)


def t_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, block=64):
    """q [b, m, h, d] bf16, kv [b, n, d] bf16, idxs [b, m, k] int32 (-1 = none) -> [b, m, h, d] bf16.
    The tilelang kernel per query: keys in index order, 64 at a time; scores fp32 (x scale); running max from -1e30
    (max of the previous max and the block's); P = exp(s - running max) fp32, summed in fp32; acc_o rescaled by
    exp(prev - new) and P (cast to bf16) . V added; at the end exp(sink - max) joins the denominator. An all-invalid
    row gives zeros. Here the blocks of a query chunk are scored at once; the rescale chain runs block by block."""
    b, m, h, d = q.shape
    k = topk_idxs.size(-1)
    out = torch.empty_like(q)
    if k == 0:
        return out.zero_()
    nb = (k + block - 1) // block
    kp = nb * block
    per_q = kp * d * 6 + h * kp * 4 * 3 + h * nb * d * 4 + h * d * 8
    chunk = max(1, min(m, SA_CHUNK_BYTES // per_q))
    sink = attn_sink.float().view(1, h)
    for bi in range(b):
        for s0 in range(0, m, chunk):
            s1 = min(m, s0 + chunk)
            c = s1 - s0
            idx = topk_idxs[bi, s0:s1].long()
            if kp > k:
                idx = torch.cat([idx, idx.new_full((c, kp - k), -1)], 1)
            valid = idx >= 0
            kvg = kv[bi][idx.clamp_min(0)]                                   # [c, kp, d] bf16
            kvg = torch.where(valid.unsqueeze(-1), kvg, torch.zeros_like(kvg))
            sc = _f32mm(q[bi, s0:s1], kvg.transpose(1, 2)) * softmax_scale  # [c, h, kp] fp32
            sc = sc.masked_fill(~valid.unsqueeze(1), float("-inf")).view(c, h, nb, block)
            bmax = sc.amax(-1)                                               # [c, h, nb]
            run = torch.cat([torch.full((c, h, 1), -1e30, dtype=torch.float32, device=q.device), bmax], -1).cummax(-1).values
            p = torch.exp(sc - run[..., 1:].unsqueeze(-1))                    # [c, h, nb, block] fp32
            psum = p.sum(-1)
            resc = torch.exp(run[..., :-1] - run[..., 1:])
            pv = torch.empty(c, h, nb, d, dtype=torch.float32, device=q.device)
            kvb = kvg.view(c, nb, block, d)
            for t in range(nb):                                              # [c, h, block] x [c, block, d]
                if EXACT_P:  # diagnostics (the reference's own noise floor): P kept fp32 in P·V
                    pv[:, :, t] = torch.bmm(p[:, :, t], kvb[:, t].float())
                else:
                    pv[:, :, t] = _f32mm(p[:, :, t].to(torch.bfloat16), kvb[:, t])
            acc = torch.zeros(c, h, d, dtype=torch.float32, device=q.device)
            se = torch.zeros(c, h, dtype=torch.float32, device=q.device)
            for t in range(nb):
                se = se * resc[..., t] + psum[..., t]
                acc = acc * resc[..., t].unsqueeze(-1) + pv[:, :, t]
            se = se + torch.exp(sink - run[..., -1])
            out[bi, s0:s1] = (acc / se.unsqueeze(-1)).to(q.dtype)
            del kvg, sc, p, pv, acc
    return out


def t_hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


# ----------------------------------------------------------------------------------------------- dispatch

def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    off = official()
    if _use("act_quant", x):
        _mark("act_quant", "official")
        return off.act_quant(x, block_size, scale_fmt, scale_dtype, inplace)
    _mark("act_quant", "torch")
    return t_act_quant(x, block_size, scale_fmt, scale_dtype, inplace)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    off = official()
    if _use("fp4_act_quant", x):
        _mark("fp4_act_quant", "official")
        return off.fp4_act_quant(x, block_size, inplace, scale_dtype)
    _mark("fp4_act_quant", "torch")
    return t_fp4_act_quant(x, block_size, inplace, scale_dtype)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    off = official()
    if _use("fp8_gemm", a):
        _mark("fp8_gemm", "official")
        return off.fp8_gemm(a, a_s, b, b_s, scale_dtype, block_size)
    _mark("fp8_gemm", "torch")
    return t_fp8_gemm(a, a_s, b, b_s, scale_dtype, block_size)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    off = official()
    if _use("fp4_gemm", a):
        _mark("fp4_gemm", "official")
        return off.fp4_gemm(a, a_s, b, b_s, scale_dtype, act_block_size)
    _mark("fp4_gemm", "torch")
    return t_fp4_gemm(a, a_s, b, b_s, scale_dtype, act_block_size)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    off = official()
    if _use("sparse_attn", q) and q.size(2) <= 16:
        _mark("sparse_attn", "official")
        return off.sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)
    _mark("sparse_attn", "torch")
    return t_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    off = official()
    if _use("hc_split_sinkhorn", mixes):
        _mark("hc_split_sinkhorn", "official")
        return off.hc_split_sinkhorn(mixes.contiguous(), hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)
    _mark("hc_split_sinkhorn", "torch")
    return t_hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)
