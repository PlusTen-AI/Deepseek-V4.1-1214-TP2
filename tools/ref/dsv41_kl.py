# Copied from the 2.8 pack's KL tool (evalkl_dsv41.py, sha256 9d9fb157d4d1) as the
# reference forward's library (tools/ref/dsv41_ref.py): model.py's dataflow, the pack's EXL3 decode, the Engram rows.
#!/usr/bin/env python
"""evalkl_dsv41.py — KL(1214 original || Mia v3 EXL3 2.9 bpw) the Ergo evalkl3 way, on one GB10.

Both models run through the SAME code: DeepSeek's own inference/model.py of the 1214 checkpoint (@1589ebaa, read from
the mounted checkpoint, sha-checked), one layer at a time, two streams carried side by side (orig, pack). A stream is
what model.py carries between blocks: h [T, hc 4, 5120] bf16 and pre_mix [T, 4] fp32 (kept as is: bf16 is the
official stream dtype, so nothing is lost). Per layer:
  - Engram layers (1, 14): the table rows are read once per row from the original shards 47 / 48 (both models use
    them) and fed to two Engram modules: the original's (wkv FP8 + activation quant) and the pack's (its natives).
  - the original Block is built from the original shards (FP8 / FP4 as stored, wo_a dequantized to bf16 as
    convert.py does) and runs the orig stream; then the pack's matrices are decoded into the same Block
    (exllamav3 v1.7.1 LinearEXL3.get_weight_tensor = Mia's quantizer version, fp16, half-bit 2.5 included) and its
    natives replace the original's where they differ (logged), and the pack stream runs.
  - attention runs a row at a time (start_pos 0, the whole row: teacher-forced prefill); what the source layers hand
    down (compressed KV and index keys of 2/8/14/20, top-k of the index layers, layer 20's candidate blocks) is kept
    per row and stream and put back before each row; the feed-forward half runs on token groups (per token).
Pack numerics (Mia's runtime, exllamav3 1.7.1 deepseek_v4.py / LinearEXL3): EXL3 linears take fp16 activations and
fp16 decoded weights with fp32 accumulation; here the bf16 activation of model.py's flow is cast to fp16 (exact in
range), the weight stays fp16 (not rounded to bf16), the product is fp32 and leaves in model.py's dtype; no
activation quantization (EXL3 is A16, so model.py's act_quant before wo_a is skipped for the pack's wo_a). Runtime-
only choices of exllamav3 are not reproduced (INT8 prefill path, fp32 residual outputs, its own attention kernels):
the measurement is the pack's weights under the official dataflow.
Head: each model's own final norm and head (orig BF16 -> fp32 as model.py; pack 6-bit EXL3 -> fp16), features bf16,
logits fp32, log_softmax over all 129,280 ids, per position KL(orig || pack), top-1 agreement, NLL. No TF32.

  python evalkl_dsv41.py --data /kl/data_a.pt [--layers 0 39] [--resume] [--head] [--pilot N] [--ref /kl/ref.pt]
         [--orig-only] [--kernels auto|torch] [--save-every 1] [--group 65536]
Paths: /orig (1214 checkpoint, ro), /mia (Mia v3 pack, ro), /kl (work: data, out/, state/).
"""
import argparse
import gc
import hashlib
import json
import math
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
BF16, F16, F32 = torch.bfloat16, torch.float16, torch.float32
# the 1214 checkpoint's inference/ (HF @1589ebaa; model.py differs from the first V4.1 release: act_quant before wo_a)
CODE_SHA = {"model.py": "e5decd76fe70", "kernel.py": "1236c3507019", "engram.py": "11f35ecbead8"}
PARTS = ("trellis", "suh", "svh", "mul1")
ST_DTYPES = {"BF16": BF16, "F16": F16, "F32": F32, "I8": torch.int8, "U8": torch.uint8, "I16": torch.int16,
             "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool,
             "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu}
M = K = None                    # model.py and the kernel shim, set by setup()
DEV = "cuda"
STATS = {"fp16_nonfinite": 0}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def drop_pages(fd, off=0, n=0):
    """POSIX_FADV_DONTNEED (Linux; on GB10 the page cache competes with CUDA memory); a no-op where missing"""
    f = getattr(os, "posix_fadvise", None)
    if f is not None:
        f(fd, off, n, os.POSIX_FADV_DONTNEED)


def pread_into(fd, mv, off):
    if hasattr(os, "preadv"):
        return os.preadv(fd, [mv], off)
    b = os.pread(fd, len(mv), off)
    mv[:len(b)] = b
    return len(b)


fdatasync = getattr(os, "fdatasync", os.fsync)


# ================================================================================================== setup

def setup(orig, kernels, dev="cuda"):
    """import model.py from the checkpoint's inference/ with our kernel shim ahead of it, then patch it"""
    global M, K, DEV
    DEV = dev
    for fn, sha in CODE_SHA.items():
        got = hashlib.sha256(open(f"{orig}/inference/{fn}", "rb").read()).hexdigest()
        assert got.startswith(sha), f"{orig}/inference/{fn}: sha256 {got[:12]}, want {sha} (1214 @1589ebaa)"
    os.environ["KL_KERNELS"] = kernels
    os.environ["KL_OFFICIAL_KERNEL"] = f"{orig}/inference/kernel.py"
    sys.path.insert(0, os.path.join(HERE, "shim"))
    sys.path.insert(1, f"{orig}/inference")
    import kernel as k_
    assert os.path.dirname(os.path.abspath(k_.__file__)) == os.path.join(HERE, "shim"), k_.__file__
    import model as m_
    M, K = m_, k_
    patch_model()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_grad_enabled(False)
    torch.set_default_dtype(BF16)
    if dev != "cpu":
        torch.set_default_device(dev)        # model.py makes some index tensors without a device (as Pico's ref_run)
    M.world_size, M.rank, M.default_dtype = 1, 0, torch.float8_e4m3fn


def make_args(orig, max_len):
    cfg = json.load(open(f"{orig}/inference/config.json"))
    args = M.ModelArgs(**cfg)
    args.max_batch_size = 1
    args.max_seq_len = ((max_len + 255) // 256) * 256 + 256
    return args


# ================================================================================================== patches

def mm_f32(a16, w16):
    """a [M, K] fp16 @ w [N, K]^T fp16 -> fp32: exact products, fp32 sums (cuBLAS with fp32 out, else fp32 GEMM)"""
    if a16.is_cuda:
        try:
            return torch.mm(a16, w16.t(), out_dtype=F32)
        except (TypeError, RuntimeError, NotImplementedError):
            pass
    return a16.float() @ w16.float().t()


def mm16(x, w16):
    """an EXL3 (or fp16 native) linear of the pack: fp16 input (model.py's bf16 cast, exact in range), fp16 weight,
    fp32 accumulation, output in model.py's dtype"""
    out = x.dtype if x.dtype in (BF16, F32) else torch.get_default_dtype()
    x16 = x.reshape(-1, x.size(-1)).to(F16)
    if not torch.isfinite(x16).all():
        STATS["fp16_nonfinite"] += 1
    y = mm_f32(x16, w16)
    return y.view(*x.shape[:-1], -1).to(out)


class PackW:
    """a lazily decoded EXL3 weight: get() -> [out, in] fp16 (decoded on use; cached within a byte budget)"""
    cache = {}
    cache_bytes = 0
    budget = 0

    def __init__(self, src, key, k, n):
        self.src, self.key, self.k, self.n = src, key, k, n
        self.dtype = F16

    def get(self):
        w = PackW.cache.get(self.key)
        if w is None:
            w = self.src.decode(self.key, self.k, self.n).t().contiguous()
            if PackW.cache_bytes + w.numel() * 2 <= PackW.budget:
                PackW.cache[self.key] = w
                PackW.cache_bytes += w.numel() * 2
        return w

    @classmethod
    def clear(cls):
        cls.cache, cls.cache_bytes = {}, 0


def patch_model():
    orig_linear = M.linear
    M._official = {"linear": M.linear, "attn": M.Attention.forward, "indexer": M.Indexer.forward,
                   "engram_table": M.ParallelEngramEmbedding}               # kept for the CPU tests

    def linear(x, weight, bias=None):
        if isinstance(weight, PackW):
            weight = weight.get()
        if weight.dtype == F16:
            assert bias is None
            return mm16(x, weight)
        return orig_linear(x, weight, bias)

    M.linear = linear
    M.Attention.forward = attn_forward
    M.Indexer.forward = indexer_forward
    M.ParallelEngramEmbedding = NoEngramTable


class NoEngramTable(torch.nn.Module):
    """stands in for ParallelEngramEmbedding while an Engram is built (the real one would allocate 98 GB)"""

    def __init__(self, num_embeddings, dim):
        super().__init__()


class RowEmbed(torch.nn.Module):
    """Engram.embed for one row: returns the rows looked up once for both streams (TableRows.lookup)"""

    def __init__(self):
        super().__init__()
        self.cur = None

    def forward(self, indices):
        assert self.cur is not None and self.cur.shape[:-1] == indices.shape, (indices.shape,)
        return self.cur


def attn_forward(self, x, start_pos):
    """1214 model.py Attention.forward, verbatim but for wo_a: the original's (bf16 from FP8) runs as model.py does
    (act_quant of o, then the grouped einsum); the pack's EXL3 wo_a (self._pack_wo_a, [groups, rank, in] fp16) is a
    weight-only linear: no activation quantization, fp16 operands, fp32 sums"""
    bsz, seqlen, _ = x.size()
    freqs_cis = self.freqs_cis[start_pos: start_pos + seqlen]
    rd = self.rope_head_dim

    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
    M.apply_rotary_emb(q[..., -rd:], freqs_cis)

    kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)
    if self.compress_ratio:
        compress_kv, compress_idxs = self._compress_kv(x, qr, start_pos, kv.size(1))
        kv = torch.cat([kv, compress_kv], dim=1)
        topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)

    o = M.sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
    M.apply_rotary_emb(o[..., -rd:], freqs_cis, True)

    o = o.view(bsz, seqlen, self.n_local_groups, -1)
    pw = getattr(self, "_pack_wo_a", None)
    if pw is None:
        M.act_quant(o, M.fp8_block_size, M.scale_fmt, M.scale_dtype, True)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
    else:
        g = self.n_local_groups
        o16 = o.to(F16)
        if not torch.isfinite(o16).all():
            STATS["fp16_nonfinite"] += 1
        o = torch.stack([mm_f32(o16[:, :, j].reshape(-1, o16.size(-1)), pw[j]).view(bsz, seqlen, -1)
                         for j in range(g)], 2).to(o.dtype)
    x = self.wo_b(o.flatten(2))
    return x


INDEX_CHUNK_ELEMS = 1 << 28


def indexer_forward(self, x, qr, latent, start_pos, offset):
    """1214 model.py Indexer.forward with the score einsum run per query chunk (same ops, same dtypes): one
    [s, 32, t] bf16 tensor is 57 GB at 30K tokens"""
    assert self.freqs_cis is not None
    bsz, seqlen, _ = x.size()
    ratio, rd, end_pos = self.compress_ratio, self.rope_head_dim, start_pos + seqlen

    if self.owns_k and latent is not None:
        freqs = (self.freqs_cis[: seqlen - seqlen % ratio: ratio] if start_pos == 0
                 else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0))
        k = self.k_norm(self.wk(latent))
        M.apply_rotary_emb(k[..., -rd:], freqs)
        M.fp4_act_quant(k, M.fp4_block_size, True)
        self.k_cache[:bsz, start_pos // ratio: start_pos // ratio + k.size(1)] = k
    if self.owns_k:
        M.shared_attn.index_k = self.k_cache

    q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))
    M.apply_rotary_emb(q[..., -rd:], self.freqs_cis[start_pos:end_pos])
    M.fp4_act_quant(q, M.fp4_block_size, True)

    index_k = M.shared_attn.index_k[:bsz, : end_pos // ratio]
    weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)
    t = index_k.size(1)
    index_score = torch.empty(bsz, seqlen, t, dtype=q.dtype, device=q.device)
    step = max(1, INDEX_CHUNK_ELEMS // max(1, self.n_local_heads * t))
    for s0 in range(0, seqlen, step):
        s1 = min(seqlen, s0 + step)
        part = torch.einsum("bshd,btd->bsht", q[:, s0:s1], index_k)
        index_score[:, s0:s1] = (part.relu_() * weights[:, s0:s1].unsqueeze(-1)).sum(dim=2)
        del part
    assert M.world_size == 1

    if start_pos == 0:
        compress_lens = (torch.arange(1, seqlen + 1, device=x.device) // ratio).unsqueeze(-1)
        index_score.masked_fill_(torch.arange(seqlen // ratio, device=x.device) >= compress_lens, -torch.inf)
    else:
        compress_lens = end_pos // ratio

    if self.is_candidate_source:
        M.shared_attn.candidates = M.select_candidate_blocks(
            index_score, compress_lens, self.candidate_topk_blocks, self.candidate_block_size)
    elif self.uses_candidates:
        index_score = index_score.masked_fill(~M.shared_attn.candidates, -torch.inf)

    topk = min(self.index_topk, end_pos // ratio)
    idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    return torch.where(idxs < compress_lens, idxs + offset, -1).int()


# ================================================================================================== readers

class Ckpt:
    """safetensors tensors by name with plain preads (torch's copy out of the mmap runs ~140 MB/s on GB10); pages
    dropped after each read (on GB10 the page cache competes with CUDA memory). Pico ref_run.py's CkptIndex."""

    def __init__(self, root):
        self.root = root
        self.map = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
        self.shards = {}
        self.lock = threading.Lock()
        self.read_bytes = 0

    def _shard(self, f):
        with self.lock:
            if f not in self.shards:
                fd = os.open(os.path.join(self.root, f), os.O_RDONLY)
                n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                self.shards[f] = (fd, 8 + n, json.loads(os.pread(fd, n, 8)))
            return self.shards[f]

    def has(self, name):
        return name in self.map

    def meta(self, name):
        _, _, hdr = self._shard(self.map[name])
        e = hdr[name]
        return e["dtype"], tuple(e["shape"])

    def read_cpu(self, name):
        fd, base, hdr = self._shard(self.map[name])
        e = hdr[name]
        a, b = e["data_offsets"]
        buf = bytearray(b - a)
        mv, got = memoryview(buf), 0
        while got < len(buf):
            k = pread_into(fd, mv[got:], base + a + got)
            if k <= 0:
                raise IOError(f"short read of {name}")
            got += k
        drop_pages(fd, base + a, b - a)
        with self.lock:
            self.read_bytes += len(buf)
        t = torch.frombuffer(buf, dtype=torch.uint8) if buf else torch.empty(0, dtype=torch.uint8, device="cpu")
        return t.view(ST_DTYPES[e["dtype"]]).reshape(e["shape"])

    def get(self, name):
        return self.read_cpu(name).to(DEV)

    def raw_span(self, name):
        _, base, hdr = self._shard(self.map[name])
        e = hdr[name]
        return os.path.join(self.root, self.map[name]), base + e["data_offsets"][0], e["shape"]

    def keys(self, prefix):
        return [k for k in self.map if k.startswith(prefix)]


READERS = ThreadPoolExecutor(8)


class Exl3Source:
    """Mia's pack: EXL3 tensors (key.trellis / .suh / .svh / .mul1) decoded with exllamav3 v1.7.1's LinearEXL3
    (get_weight_tensor: reconstruct, Hadamard 128 both sides with suh / svh; (in, out) fp16), as Ergo's Q.recon.
    The raw parts of a layer are read once (prefetch) and kept on the GPU until the layer is done."""

    def __init__(self, root):
        self.ck = Ckpt(root)
        from exllamav3.modules.quant.exl3 import LinearEXL3
        import exllamav3
        self.version = exllamav3.__version__ if hasattr(exllamav3, "__version__") else "?"
        self.LinearEXL3 = LinearEXL3
        self.raw = {}
        self.bits = {}

    def is_exl3(self, key):
        return self.ck.has(f"{key}.trellis")

    def prefetch(self, keys):
        names = [f"{k}.{p}" for k in keys for p in PARTS]
        for nm, t in zip(names, READERS.map(self.ck.read_cpu, names)):
            self.raw[nm] = t.to(DEV)

    def parts(self, key):
        out = {}
        for p in PARTS:
            nm = f"{key}.{p}"
            out[p] = self.raw[nm] if nm in self.raw else self.ck.get(nm)
        return out

    def decode(self, key, k, n):
        ot = self.parts(key)
        tr = ot["trellis"]
        assert tuple(ot["suh"].shape) == (k,) and tuple(ot["svh"].shape) == (n,), (key, k, n)
        assert tuple(tr.shape[:2]) == (k // 16, n // 16), (key, k, n, tuple(tr.shape))
        assert ot["mul1"].numel() == 1
        self.bits[key] = tr.shape[-1] / 16
        assert torch.backends.cuda.matmul.allow_tf32 is False       # get_weight_tensor's Hadamards are fp32 matmuls
        lin = self.LinearEXL3(None, k, n, suh=ot["suh"], svh=ot["svh"], trellis=tr, mul1=ot["mul1"], mcg=None,
                              out_dtype=torch.half)
        w = lin.get_weight_tensor()
        assert w.dtype == F16 and tuple(w.shape) == (k, n), (key, w.dtype, tuple(w.shape))
        return w

    def drop(self):
        self.raw = {}


# ================================================================================================== build / install

def load_block(blk, ck, i):
    """the original's tensors into a Block built without its Engram: every layer-i checkpoint tensor but the
    Engram's is used exactly once (checked); FP8 / FP4 stay as stored, wo_a is dequantized to bf16 (convert.py)"""
    p = f"layers.{i}."
    used = set()
    params = list(blk.named_parameters())
    loaded = []
    for c0 in range(0, len(params), 64):                 # 64 tensors at a time on 8 threads (disk queue depth)
        chunk = params[c0:c0 + 64]
        loaded += [(name, prm, t) for (name, prm), t in zip(chunk, READERS.map(lambda q: ck.read_cpu(p + q[0]), chunk))]
        _load_params(loaded, ck, p, used)
        loaded = []
    for m in blk.modules():
        if isinstance(m, M.Linear) and m.scale is not None:
            m.weight.scale = m.scale
    left = [k for k in ck.keys(p) if k not in used and ".engram." not in k]
    assert not left, f"layer {i}: checkpoint tensors not used: {left[:5]} ({len(left)})"
    return len(used)


def _load_params(loaded, ck, p, used):
    for name, prm, t in loaded:
        full = p + name
        used.add(full)
        t = t.to(DEV)
        if name.endswith("wo_a.weight"):
            sc = ck.get(full.replace("weight", "scale"))
            used.add(full.replace("weight", "scale"))
            t = (t.unflatten(0, (-1, 32)).unflatten(-1, (-1, 32)).float() * sc[:, None, :, None].float()
                 ).flatten(2, 3).flatten(0, 1).bfloat16()
        if prm.dtype == torch.float4_e2m1fn_x2:
            assert t.dtype == torch.int8 and tuple(t.shape) == tuple(prm.shape), (full, t.dtype, t.shape, prm.shape)
            prm.data = t.view(torch.float4_e2m1fn_x2)
        elif prm.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            assert t.dtype == prm.dtype and tuple(t.shape) == tuple(prm.shape), (full, t.dtype, t.shape, prm.shape)
            prm.data = t
        else:
            assert tuple(t.shape) == tuple(prm.shape), (full, t.shape, prm.shape)
            x = t.to(prm.dtype)
            if not t.is_meta:
                assert torch.equal(x.to(t.dtype), t), f"{full}: {t.dtype} -> {prm.dtype} not exact"
            prm.data.copy_(x)


def cache_deq(blk, budget):
    """stand-in GEMMs: keep the bf16 dequantized weights for the whole layer (attention and shared expert always,
    routed experts within the byte budget; they go with the original's tensors at install_pack)"""
    if K.official() is not None:
        return 0
    used = 0
    for m in blk.modules():
        if isinstance(m, M.Linear) and m.weight.dtype == torch.float8_e4m3fn:
            m.weight._deq = K.deq_fp8_w(m.weight, m.scale, M.fp8_block_size)
            used += m.weight._deq.numel() * 2
    for m in blk.modules():
        if isinstance(m, M.Linear) and m.weight.dtype == torch.float4_e2m1fn_x2:
            n = m.out_features * m.in_features * 2
            if used + n > budget:
                break
            m.weight._deq = K.deq_fp4_w(m.weight, m.scale)
            used += n
    return used


def set_f16(lin, w16):
    """make a model.py Linear compute with an fp16 [out, in] weight (mm16 in the patched linear())"""
    shape = (w16.n, w16.k) if isinstance(w16, PackW) else tuple(w16.shape)
    assert shape == (lin.out_features, lin.in_features), (shape, lin.out_features, lin.in_features)
    if "weight" in lin._parameters:
        del lin._parameters["weight"]
    if "scale" in lin._parameters and lin._parameters["scale"] is not None:
        del lin._parameters["scale"]
        lin.scale = None
    if isinstance(w16, PackW):
        object.__setattr__(lin, "weight", w16)
    else:
        lin.weight = torch.nn.Parameter(w16, requires_grad=False)


def exl3_lin(src, key, lin):
    w = src.decode(key, lin.in_features, lin.out_features)
    set_f16(lin, w.t().contiguous())


def modpath(root, path):
    m = root
    parts = path.split(".")
    for q in parts[:-1]:
        m = m[int(q)] if q.isdigit() else getattr(m, q)
    return m, parts[-1]


def install_native(root, path, t, differ, key):
    """a native of the pack into model.py's module, compared with the original's (as real values):
      - same bytes: nothing to do;
      - a Linear the original keeps quantized (FP8, so model.py quantizes its activation) and the pack keeps in fp16:
        the pack's form is weight-only, so that Linear takes the fp16 path (mm16) even if the values are equal;
      - otherwise, values equal (only the dtype differs): model.py's slot is kept;
      - values differ: the pack's value, in model.py's slot when it fits exactly (fp16 -> an fp32 param; the Gate
        weight, which model.py uses as .float()), else the fp16 path for a Linear weight."""
    m, attr = modpath(root, path)
    cur = getattr(m, attr)
    t = t.to(DEV)
    if cur.shape != t.shape:
        raise ValueError(f"{key}: shape {tuple(t.shape)} vs model {tuple(cur.shape)}")
    quantized = cur.dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2)
    if t.is_meta:                                        # wiring test (no data): decide as if the values differed
        nd, tf = -1, None
    else:
        if cur.dtype == t.dtype and torch.equal(cur.data.view(torch.uint8), t.view(torch.uint8)):
            return
        ref = K.deq_fp8_w(cur, m.scale, M.fp8_block_size).float() if (quantized and attr == "weight") else cur.float()
        tf = t.float()
        nd = int((tf != ref).sum())
    lin_w = isinstance(m, M.Linear) and attr == "weight"
    rec = {"key": key, "pack": str(t.dtype).replace("torch.", ""), "orig": str(cur.dtype).replace("torch.", ""),
           "values_differ": nd, "max_abs": float((tf - ref).abs().max()) if nd > 0 else 0.0}
    if lin_w and quantized:
        assert t.dtype == F16, (key, t.dtype)
        set_f16(m, t)
        rec["used"] = "pack fp16, weight-only (no activation quantization)"
    elif nd == 0:
        rec["used"] = "original (same values)"
    elif cur.dtype == F32 or (isinstance(m, M.Gate) and attr == "weight"):
        cur.data = t.float()
        rec["used"] = "pack values in fp32"
    elif lin_w and t.dtype == F16:
        set_f16(m, t)
        rec["used"] = "pack fp16 (fp16 path)"
    else:
        x = t.to(cur.dtype)
        if tf is not None:
            assert torch.equal(x.float(), tf), f"{key}: pack {t.dtype} does not fit model.py's {cur.dtype} exactly"
        cur.data = x
        rec["used"] = f"pack values in {cur.dtype}"
    differ.append(rec)


def install_pack(blk, src, i):
    """the pack's layer i into the Block that just ran the original: EXL3 matrices decoded (experts lazily), natives
    compared and the pack's used where they differ. Returns (natives differing, EXL3 bits by kind)."""
    p = f"layers.{i}."
    a = blk.attn
    keys = [k[: -len(".trellis")] for k in src.ck.keys(p) if k.endswith(".trellis")]
    src.prefetch(keys)
    for nm in ("wq_a", "wq_b", "wkv", "wo_b"):
        exl3_lin(src, f"{p}attn.{nm}", getattr(a, nm))
    g, r = a.n_local_groups, a.o_lora_rank
    din = a.wo_a.in_features
    a._pack_wo_a = torch.stack([src.decode(f"{p}attn.wo_a.slice.{j}", din, r).t().contiguous() for j in range(g)], 0)
    del a.wo_a._parameters["weight"]                     # the bf16 original is not used any more
    if a.indexer is not None:
        exl3_lin(src, f"{p}attn.indexer.wq_b", a.indexer.wq_b)
    f = blk.ffn
    for nm in ("w1", "w2", "w3"):
        exl3_lin(src, f"{p}ffn.shared_experts.{nm}", getattr(f.shared_experts, nm))
    ebits = {}
    for e, ex in enumerate(f.experts):
        for nm in ("w1", "w2", "w3"):
            lin = getattr(ex, nm)
            key = f"{p}ffn.experts.{e}.{nm}"
            assert src.is_exl3(key), key
            ebits.setdefault(f"ffn.experts.{nm}", set()).add(src.ck.meta(f"{key}.trellis")[1][-1] / 16)
            set_f16(lin, PackW(src, key, lin.in_features, lin.out_features))
    exl3 = set(keys)
    differ = []
    for key in src.ck.keys(p):
        if key.endswith(tuple("." + s for s in PARTS)) and key.rsplit(".", 1)[0] in exl3:
            continue
        if ".engram." in key:
            continue
        path = key[len(p):]
        t = src.ck.read_cpu(key)
        if path.endswith("compressor.ape"):            # exllamav3's zero position bias (V4.1 has none): must be 0
            if not t.is_meta and bool(t.ne(0).any()):
                differ.append({"key": key, "note": "compressor.ape not zero"})
            continue
        install_native(blk, path, t, differ, key)
    bits = dict(ebits)
    for k_, b in src.bits.items():
        if k_.startswith(p):
            kind = k_[len(p):]
            kind = kind.split(".slice.")[0]
            bits.setdefault(kind, set()).add(b)
    return differ, {k_: sorted(v) for k_, v in bits.items()}


def build_engram(args, layout, ck, i):
    with torch.device(DEV):
        e = M.Engram(args, i, layout)
    p = f"layers.{i}.engram."
    for name, prm in e.named_parameters():
        t = ck.get(p + name)
        if prm.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            assert t.dtype == prm.dtype and t.shape == prm.shape, (name, t.dtype, t.shape)
            prm.data = t
        else:
            x = t.to(prm.dtype)
            if not t.is_meta:
                assert torch.equal(x.to(t.dtype), t)
            prm.data.copy_(x)
    e.wkv.weight.scale = e.wkv.scale
    e.embed = RowEmbed()
    return e


def engram_pack(e, src, i):
    differ = []
    p = f"layers.{i}.engram."
    for key in src.ck.keys(p):
        path = key[len(p):]
        if path.startswith("embed."):
            continue
        install_native(e, path, src.ck.read_cpu(key), differ, key)
    return differ


class TableRows:
    """the Engram table of one layer straight from the original shard (memmap rows), dequantized as
    ParallelEngramEmbedding.forward does at world_size 1: e4m3 row x its e8m0 scales per 32 -> bf16"""

    def __init__(self, ck, i):
        pw, ow, sw = ck.raw_span(f"layers.{i}.engram.embed.weight")
        ps, os_, ss = ck.raw_span(f"layers.{i}.engram.embed.scale")
        self.w = np.memmap(pw, dtype=np.uint8, mode="r", offset=ow, shape=tuple(sw))
        self.s = np.memmap(ps, dtype=np.uint8, mode="r", offset=os_, shape=tuple(ss))
        self.paths = {pw, ps}
        self.rows = sw[0]

    def lookup(self, idx):
        """idx [n, 24] int -> [1, n, 24, 256] bf16"""
        i = idx.reshape(-1).cpu().numpy().astype(np.int64)
        assert i.min() >= 0 and i.max() < self.rows
        w = torch.from_numpy(np.ascontiguousarray(self.w[i])).to(DEV).view(torch.float8_e4m3fn)
        s = torch.from_numpy(np.ascontiguousarray(self.s[i])).to(DEV).view(torch.float8_e8m0fnu)
        v = w.float().unflatten(-1, (-1, 32)) * s.float().unsqueeze(-1)
        return v.flatten(-2).to(BF16).view(1, *idx.shape, -1)

    def drop_pages(self):
        for path in self.paths:
            fd = os.open(path, os.O_RDONLY)
            drop_pages(fd)
            os.close(fd)


# ================================================================================================== data

class Data:
    def __init__(self, path, pilot=None):
        d = torch.load(path)
        self.path, self.raw = path, d
        rows = list(d["rows"])
        keep = list(range(len(rows)))
        if pilot:
            keep = keep[:2]
        self.rows = [rows[r][:pilot] if pilot else rows[r] for r in keep]
        cut = lambda m: [m[r][: (pilot - 1)] if pilot else m[r] for r in keep]  # noqa: E731
        self.names = [d["names"][r] for r in keep]
        self.kinds = [d["kinds"][r] for r in keep]
        self.masks = {k: cut(d["masks"][k]) for k in d["masks"]}
        self.hashes = [d["hashes"][r][:pilot] if pilot else d["hashes"][r] for r in keep]
        self.n_prompt = [d.get("n_prompt", [0] * len(rows))[r] for r in keep]
        self.lens = [r.numel() for r in self.rows]
        self.offs = [0]
        for n in self.lens:
            self.offs.append(self.offs[-1] + n)
        self.T = self.offs[-1]
        self.ids = torch.cat(self.rows)
        h = hashlib.sha256(self.ids.numpy().astype("<i8").tobytes())
        h.update(json.dumps([pilot, os.path.basename(path)]).encode())
        self.sha = h.hexdigest()


# ================================================================================================== layer run

def save_shared(attn, n, st):
    sa = M.shared_attn
    if attn.compress_ratio:
        ratio = attn.compress_ratio
        if attn.is_kv_source:
            st["compress_kv"] = sa.compress_kv[:1, : n // ratio].clone()
        if attn.indexer is not None and attn.indexer.owns_k:
            st["index_k"] = sa.index_k[:1, : n // ratio].clone()
        if attn.is_index_source:
            st["topk"] = sa.topk_idxs.clone()
            if attn.indexer is not None and attn.indexer.is_candidate_source and n // ratio > 0:
                bs = attn.indexer.candidate_block_size
                st["cand"] = sa.candidates[..., ::bs].clone()
                st["cand_width"] = sa.candidates.size(-1)
                st["cand_bs"] = bs


def load_shared(attn, st):
    sa = M.shared_attn
    sa.compress_kv = st.get("compress_kv")
    sa.index_k = st.get("index_k")
    sa.topk_idxs = st.get("topk")
    if "cand" in st:
        sa.candidates = st["cand"].repeat_interleave(st["cand_bs"], dim=-1)[..., : st["cand_width"]]
    else:
        sa.candidates = None


def run_attention(blk, S, P, D, shared):
    for r in range(len(D.rows)):
        o, n = D.offs[r], D.lens[r]
        load_shared(blk.attn, shared[r])
        x = S[o:o + n].unsqueeze(0)
        residual = x
        attn_pre, attn_post, attn_comb = blk.hc_mixes(x, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)
        h = blk.hc_pre(x, P[o:o + n].unsqueeze(0))
        h = blk.attn_norm(h)
        h = blk.attn(h, 0)
        h = blk.hc_post(h, residual, attn_post, attn_comb)
        S[o:o + n] = h[0]
        P[o:o + n] = attn_pre[0]
        save_shared(blk.attn, n, shared[r])
        del x, residual, h, attn_pre, attn_post, attn_comb


def run_ffn(blk, S, P, group):
    T = S.size(0)
    for g0 in range(0, T, group):
        g1 = min(T, g0 + group)
        x = S[g0:g1].unsqueeze(0)
        residual = x
        ffn_pre, ffn_post, ffn_comb = blk.hc_mixes(x, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)
        h = blk.hc_pre(x, P[g0:g1].unsqueeze(0))
        h = blk.ffn_norm(h)
        h = blk.ffn(h, None)
        h = blk.hc_post(h, residual, ffn_post, ffn_comb)
        S[g0:g1] = h[0]
        P[g0:g1] = ffn_pre[0]
        del x, residual, h, ffn_pre, ffn_post, ffn_comb


def run_engram(engs, table, S, P, D, li_hash):
    for r in range(len(D.rows)):
        o, n = D.offs[r], D.lens[r]
        hid = D.hashes[r][:, li_hash, :].to(DEV)
        emb = table.lookup(hid)
        for name, e in engs.items():
            e.embed.cur = emb
            S[name][o:o + n] = e(S[name][o:o + n].unsqueeze(0), hid.unsqueeze(0), None)[0]
            e.embed.cur = None
        del emb
    table.drop_pages()


def tok_err(q, r, chunk=16384):
    out = []
    for i in range(0, q.shape[0], chunk):
        x, y = q[i:i + chunk].flatten(1).double(), r[i:i + chunk].flatten(1).double()
        out.append(((x - y).square().sum(-1) / y.square().sum(-1).clamp_min(1e-300)).sqrt().float())
    return torch.cat(out) if out else torch.zeros(0, device="cpu")


# ================================================================================================== state (resume)

def _write(fd, t):
    mv = memoryview(t.contiguous().cpu().view(torch.uint8).numpy()).cast("B")
    n = 0
    while len(mv):
        k = os.write(fd, mv[: 1 << 30])
        mv = mv[k:]
        n += k
    return n


def save_state(dirpath, S, P, shared, D, nxt, names):
    """state after layer nxt-1: streams raw (bf16 h, fp32 pre_mix), the per-row shared attention state, meta.json
    last (the commit mark). Pages dropped as they are written (GB10)."""
    tmp = dirpath + ".tmp"
    os.makedirs(tmp, exist_ok=True)
    for name in names:
        for what, t in (("h", S[name]), ("p", P[name])):
            fn = f"{tmp}/{name}.{what}"
            fd = os.open(fn, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                for a in range(0, t.size(0), 65536):
                    _write(fd, t[a:a + 65536])
                    fdatasync(fd)
                    drop_pages(fd)
            finally:
                os.close(fd)
        torch.save([{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in st.items()} for st in shared[name]],
                   f"{tmp}/{name}.shared.pt")
    meta = {"sha": D.sha, "T": D.T, "names": list(names), "next": nxt, "time": time.strftime("%F %T"),
            "h_shape": list(S[names[0]].shape), "p_shape": list(P[names[0]].shape)}
    json.dump(meta, open(f"{tmp}/meta.json", "w"))
    if os.path.exists(dirpath):
        import shutil
        shutil.rmtree(dirpath)
    os.replace(tmp, dirpath)


def _read(path, shape, dtype):
    t = torch.empty(shape, dtype=dtype, device="cpu")
    mv = memoryview(t.view(torch.uint8).numpy()).cast("B")
    fd = os.open(path, os.O_RDONLY)
    try:
        assert os.fstat(fd).st_size == len(mv), (path, os.fstat(fd).st_size, len(mv))
        got = 0
        while got < len(mv):
            k = pread_into(fd, mv[got:got + (1 << 30)], got)
            if k <= 0:
                raise IOError(f"{path}: short read")
            got += k
        drop_pages(fd)
    finally:
        os.close(fd)
    return t


def load_state(dirpath, D, names):
    meta = json.load(open(f"{dirpath}/meta.json"))
    assert meta["sha"] == D.sha and meta["T"] == D.T and meta["names"] == list(names), \
        f"{dirpath}: state of another data set / stream set ({meta['sha'][:12]} {meta['names']} vs {D.sha[:12]} {list(names)})"
    S, P, shared = {}, {}, {}
    for name in names:
        S[name] = _read(f"{dirpath}/{name}.h", tuple(meta["h_shape"]), BF16).to(DEV)
        P[name] = _read(f"{dirpath}/{name}.p", tuple(meta["p_shape"]), F32).to(DEV)
        shared[name] = [{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in st.items()}
                        for st in torch.load(f"{dirpath}/{name}.shared.pt")]
    return S, P, shared, meta["next"]


def latest_state(root, D, names):
    best = None
    if os.path.isdir(root):
        for fn in os.listdir(root):
            mp = os.path.join(root, fn, "meta.json")
            if fn.startswith("L") and not fn.endswith(".tmp") and os.path.exists(mp):
                m = json.load(open(mp))
                if m["sha"] == D.sha and m["names"] == list(names) and (best is None or m["next"] > best[1]):
                    best = (os.path.join(root, fn), m["next"])
    return best


# ================================================================================================== head

def stats(kl, ag, nr, nq):
    n = kl.numel()
    if n == 0:
        return None
    srt = kl.double().sort().values
    return {"tokens": n, "kl_mean": srt.mean().item(), "kl_median": kl.double().median().item(),
            "kl_p99": srt[int(math.floor(0.99 * (n - 1)))].item(), "worst1": srt[n - math.ceil(n / 100):].mean().item(),
            "top1_agree": ag.double().mean().item(), "disagreements": int((ag == 0).sum()),
            "ppl_orig": nr.double().mean().exp().item(), "ppl_pack": nq.double().mean().exp().item()}


def final_features(S, P, norm, a, b):
    """model.py Transformer.forward's end: hc_pre with the last pre_mix, then the final RMSNorm (bf16 out)"""
    x = M.Block.hc_pre(None, S[a:b].unsqueeze(0), P[a:b].unsqueeze(0))
    return norm(x)[0]


def head_weights(orig, mia, names, src):
    ck = Ckpt(orig)
    nws = {"orig": ck.get("norm.weight")}
    W = {"orig": ck.get("head.weight").float()}                          # model.py: bf16 kept as fp32
    info = {}
    if "pack" in names:
        nwp = src.ck.get("norm.weight")
        info["pack_norm_identical"] = bool(torch.equal(nwp.view(torch.uint8), nws["orig"].view(torch.uint8))) \
            if nwp.dtype == nws["orig"].dtype else False
        nws["pack"] = nwp
        W["pack"] = src.decode("head", W["orig"].shape[1], W["orig"].shape[0]).t().contiguous()  # [V, H] fp16
        info["pack_head_bits"] = src.bits.get("head")
    return nws, W, info


def logits_of(name, x, W):
    if name == "orig":
        return F.linear(x.float(), W)
    return mm_f32(x.to(F16), W)


def pos_stats(lp, t):
    """per position of a [n, V] log_softmax and the next tokens t [n, 1]: NLL of the token, entropy of the
    distribution, its max probability, the argmax, and whether the argmax is the token (fp32)"""
    p = lp.exp()
    return {"nll": -lp.gather(1, t).squeeze(1), "ent": -(p * lp).sum(-1), "pmax": p.max(-1).values,
            "argmax": lp.argmax(-1), "hit": (lp.argmax(-1) == t.squeeze(1)).float()}, p


# calibration of a stream on text sampled from the model itself (the API answers: DeepSeek, T 1.0, top_p 1.0), decided
# before the main run. For x ~ p: E[-log p(x)] = H(p) and P(x = argmax p) = max p, position by position. On the
# model-written tokens the original stream must give |mean(NLL - H)| <= max(CAL_NLL_H, CAL_SE x SE) and
# |top-1 hit - mean max p| <= max(CAL_HIT, CAL_SE x SE), SE clustered by row. A broken reference predicts the
# sampled text worse than it claims: NLL >> H (tenths of a nat and up) and hit << mean max p.
CAL_NLL_H = 0.02     # nats: the size of the KL being measured; the server's own numerics (FP8 kernels, other effort
CAL_HIT = 0.015      #       line, re-tokenized text) may shift either by less than that
CAL_SE = 3.0
CAL_SET = "assistant turn (all it wrote, markers included)"


def cluster_mean_se(xs):
    """mean of the concatenated per-row tensors and its row-clustered standard error"""
    n = sum(x.numel() for x in xs)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = sum(float(x.double().sum()) for x in xs) / n
    se = math.sqrt(sum(float((x.double() - m).sum()) ** 2 for x in xs)) / n
    return m, se, n


def calib(arr, sel, who):
    """NLL vs entropy and top-1 hit vs mean max p of stream `who` over the selection [(row, mask)]"""
    pick = lambda k: [arr[f"{k}_{who}"][r][m] for r, m in sel]  # noqa: E731
    nll, ent, hit, pm = pick("nll"), pick("ent"), pick("hit"), pick("pmax")
    d, sd, n = cluster_mean_se([a - b for a, b in zip(nll, ent)])
    h, sh, _ = cluster_mean_se([a - b for a, b in zip(hit, pm)])
    return {"tokens": n, "nll": cluster_mean_se(nll)[0], "ent": cluster_mean_se(ent)[0], "nll_minus_ent": d,
            "nll_minus_ent_se": sd, "hit": cluster_mean_se(hit)[0], "maxp": cluster_mean_se(pm)[0],
            "hit_minus_maxp": h, "hit_minus_maxp_se": sh}


def calib_pass(c):
    if not c or not c["tokens"]:
        return None
    return bool(abs(c["nll_minus_ent"]) <= max(CAL_NLL_H, CAL_SE * c["nll_minus_ent_se"])
                and abs(c["hit_minus_maxp"]) <= max(CAL_HIT, CAL_SE * c["hit_minus_maxp_se"]))


def score(S, P, D, args, orig, mia, src, names, out, ref=False):
    eps = args.norm_eps
    nws, W, info = head_weights(orig, mia, names, src)
    log(f"head: {json.dumps(info)}")
    norms = {}
    for name, nw in nws.items():
        norms[name] = M.RMSNorm(nw.numel(), eps).to(DEV)
        norms[name].weight.data.copy_(nw)
    pk = [n for n in names if n != "orig"]
    arr = {k: [] for k in ("nll_orig", "ent_orig", "pmax_orig", "hit_orig", "top5_orig", "argmax_orig")
           + tuple(f"{m}_{p}" for p in pk for m in ("kl", "agree", "nll", "ent", "pmax", "hit"))}
    ids = D.ids.to(DEV)
    t0 = time.time()
    for r in range(len(D.rows)):
        o, n = D.offs[r], D.lens[r]
        row = {k: [] for k in arr}
        for i in range(0, n - 1, 512):
            j = min(i + 512, n - 1)
            t = ids[o + i + 1:o + j + 1, None]
            lr = F.log_softmax(logits_of("orig", final_features(S["orig"], P["orig"], norms["orig"], o + i, o + j),
                                         W["orig"]), -1)
            so, pr = pos_stats(lr, t)
            for k in ("nll", "ent", "pmax", "hit"):
                row[f"{k}_orig"].append(so[k])
            row["top5_orig"].append(lr.topk(5, -1).indices.int())
            am = so["argmax"]
            row["argmax_orig"].append(am.int())
            for p in pk:
                lq = F.log_softmax(logits_of(p, final_features(S[p], P[p], norms[p], o + i, o + j), W[p]), -1)
                row[f"kl_{p}"].append((pr * (lr - lq)).sum(-1))
                sq, _ = pos_stats(lq, t)
                row[f"agree_{p}"].append((am == sq["argmax"]).float())
                for k in ("nll", "ent", "pmax", "hit"):
                    row[f"{k}_{p}"].append(sq[k])
                del lq, sq
            if ref:
                row.setdefault("lp_top5_orig", []).append(lr.topk(5, -1).values)
            del lr, pr
        for k, v in row.items():
            arr.setdefault(k, []).append(torch.cat(v).cpu() if v else torch.zeros(0))
        if r % 10 == 0:
            log(f"head: row {r}/{len(D.rows)} {time.time() - t0:.0f}s")
    res = {"info": info}
    if ref:
        return ref_check(arr, D, out)

    def put(name, sel, cal=False):
        if not sel:
            return
        res[name] = {}
        for p in pk:
            cat = lambda k: torch.cat([arr[k][r][m] for r, m in sel])  # noqa: E731
            res[name][p] = stats(cat(f"kl_{p}"), cat(f"agree_{p}"), cat("nll_orig"), cat(f"nll_{p}"))
        if cal:
            res[name]["calibration"] = {w: calib(arr, sel, w) for w in ["orig"] + pk}

    R = range(len(D.rows))
    put("answer (model-written, markers excluded)", [(r, D.masks["answer"][r]) for r in R], cal=True)
    put("thinking (markers excluded)", [(r, D.masks["thinking"][r]) for r in R], cal=True)
    put(CAL_SET, [(r, D.masks["written"][r]) for r in R], cal=True)
    c = res.get(CAL_SET, {}).get("calibration", {}).get("orig")
    res["calibration_check"] = {"set": CAL_SET, "pass": calib_pass(c), "rule": {"nll_minus_ent": CAL_NLL_H,
                                "hit_minus_maxp": CAL_HIT, "se_mult": CAL_SE}, "orig": c}
    if c:
        log(f"calibration (orig stream, {c['tokens']} written tokens): NLL {c['nll']:.4f} - H {c['ent']:.4f} = "
            f"{c['nll_minus_ent']:+.4f} (SE {c['nll_minus_ent_se']:.4f}), top-1 hit {100 * c['hit']:.2f} % vs mean max p "
            f"{100 * c['maxp']:.2f} % ({100 * c['hit_minus_maxp']:+.2f} pt, SE {100 * c['hit_minus_maxp_se']:.2f}) -> "
            f"{'PASS' if res['calibration_check']['pass'] else 'FAIL'}")
    put("all positions", [(r, torch.ones(D.lens[r] - 1, dtype=torch.bool, device="cpu")) for r in R])
    for k in dict.fromkeys(D.kinds):
        put(f"answer {k}", [(r, D.masks["answer"][r]) for r in R if D.kinds[r] == k])
    for k in dict.fromkeys(D.kinds):
        put(f"assistant turn {k}", [(r, D.masks["written"][r]) for r in R if D.kinds[r] == k])
    torch.save({"arrays": arr, "names": D.names, "kinds": D.kinds, "masks": D.masks, "lens": D.lens, "sha": D.sha},
               f"{out}.pt")
    json.dump(res, open(f"{out}.json", "w"), indent=1)
    for name, v in res.items():
        if name in ("info", "calibration_check"):
            continue
        for p in pk:
            x = v[p]
            if x:
                log(f"{name:>48} | {x['tokens']:7d} tok  KL mean {x['kl_mean']:.6f}  median {x['kl_median']:.3e}  "
                    f"p99 {x['kl_p99']:.4f}  worst1% {x['worst1']:.4f}  top-1 {100 * x['top1_agree']:.2f}%  "
                    f"PPL {x['ppl_orig']:.4f}/{x['ppl_pack']:.4f}")
    return res


# reference check of the original stream against Pico's greedy tokens (decided before the run):
REF_AGREE = 0.85     # argmax == Pico's greedy token at >= 85 % of the completion positions
REF_TOP5 = True      # and Pico's token inside the original stream's top-5 at every completion position
REF_GAP = 2.0        # with log p(top) - log p(Pico's token) <= 2 nats


def ref_check(arr, D, out):
    rows, agree, n, worst, miss5 = [], 0, 0, 0.0, 0
    for r in range(len(D.rows)):
        ids = D.rows[r]
        npmt = D.n_prompt[r]
        pos = list(range(max(0, npmt - 1), D.lens[r] - 1))
        am = arr["argmax_orig"][r]
        t5 = arr["top5_orig"][r]
        nll = arr["nll_orig"][r]
        lp5 = arr["lp_top5_orig"][r]
        mm = []
        for p in pos:
            tok = int(ids[p + 1])
            ok = int(am[p]) == tok
            agree += ok
            n += 1
            in5 = tok in t5[p].tolist()
            gap = float(lp5[p][0] + nll[p])
            worst = max(worst, gap)
            miss5 += not in5
            if not ok:
                mm.append({"pos": p, "pico": tok, "orig_top5": t5[p].tolist(), "gap_nats": round(gap, 3)})
        rows.append({"name": D.names[r], "positions": len(pos), "mismatches": mm})
    frac = agree / max(1, n)
    ok = frac >= REF_AGREE and (miss5 == 0 or not REF_TOP5) and worst <= REF_GAP
    res = {"agree": agree, "positions": n, "agree_frac": frac, "outside_top5": miss5, "worst_gap_nats": worst,
           "criterion": {"agree_frac": REF_AGREE, "top5_everywhere": REF_TOP5, "gap_nats": REF_GAP},
           "pass": ok, "rows": rows}
    json.dump(res, open(f"{out}.json", "w"), indent=1)
    log(f"ref check: argmax == Pico greedy {agree}/{n} ({100 * frac:.1f} %), outside top-5 {miss5}, worst gap "
        f"{worst:.2f} nats -> {'PASS' if ok else 'FAIL'} (criterion >= {100 * REF_AGREE:.0f} %, top-5, <= {REF_GAP})")
    return res


# ================================================================================================== pilot checks

def kernel_check(log_to):
    """official tilelang vs the stand-ins on random data at this model's shapes (Pico's check_kernels); ops whose
    official kernel did not run here (K.DISABLED) are listed as such"""
    off = K.official()
    if off is None:
        log_to["kernels"] = {"official": None, "error": K.official_error()}
        log(f"kernel check: official kernel.py not available ({K.official_error()}): every op is a stand-in")
        return
    torch.manual_seed(0)
    E8 = torch.float8_e8m0fnu
    out = {}

    def rep(op, name, mine, theirs):
        if op in K.DISABLED:
            out[name] = {"official": "disabled: " + K.DISABLED[op]}
            log(f"kernel check {name:32s} official disabled ({K.DISABLED[op][:80]})")
            return
        a, b = mine().float(), theirs().float()
        d = (a - b).abs()
        out[name] = {"bit_equal": (a == b).float().mean().item(), "max_abs": d.max().item(),
                     "rel_l2": (d.norm() / b.norm().clamp_min(1e-30)).item()}
        v = out[name]
        log(f"kernel check {name:32s} bit-equal {100 * v['bit_equal']:7.3f}%  max|d| {v['max_abs']:.3e}  rel-l2 {v['rel_l2']:.3e}")

    def inplace(f, t, *args):
        y = t.clone()
        f(y, *args)
        return y
    x = (torch.randn(256, 5120, device=DEV, dtype=F32) * 3).to(BF16)
    rep("act_quant", "act_quant in place ue8m0/32", lambda: inplace(K.t_act_quant, x, 32, "ue8m0", E8, True),
        lambda: inplace(off.act_quant, x, 32, "ue8m0", E8, True))
    q = torch.randn(256, 32, 128, device=DEV, dtype=F32).to(BF16)
    rep("fp4_act_quant", "fp4_act_quant e8m0/32", lambda: inplace(K.t_fp4_act_quant, q, 32, True),
        lambda: inplace(off.fp4_act_quant, q, 32, True))
    lat = (torch.randn(256, 512, device=DEV, dtype=F32) * 0.5).to(BF16)
    rep("fp4_act_quant", "fp4_act_quant e4m3/16", lambda: inplace(K.t_fp4_act_quant, lat, 16, True, torch.float8_e4m3fn),
        lambda: inplace(off.fp4_act_quant, lat, 16, True, torch.float8_e4m3fn))
    w = (torch.randn(1280, 5120, device=DEV, dtype=F32) * 0.5).to(torch.float8_e4m3fn)
    ws = (2.0 ** torch.randint(-9, -3, (40, 160), device=DEV).float()).to(E8)
    xa, xs = K.t_act_quant(x, 32, "ue8m0", E8)
    rep("fp8_gemm", "fp8_gemm", lambda: K.t_fp8_gemm(xa, xs, w, ws, E8, 32), lambda: off.fp8_gemm(xa, xs, w, ws, E8, 32))
    wq = torch.randint(0, 256, (2304, 2560), device=DEV, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    wqs = (2.0 ** torch.randint(-9, -3, (2304, 160), device=DEV).float()).to(E8)
    rep("fp4_gemm", "fp4_gemm", lambda: K.t_fp4_gemm(xa, xs, wq, wqs, E8, 32), lambda: off.fp4_gemm(xa, xs, wq, wqs, E8, 32))
    qq = (torch.randn(1, 96, 16, 512, device=DEV, dtype=F32) * 0.5).to(BF16)
    kv = (torch.randn(1, 900, 512, device=DEV, dtype=F32) * 0.5).to(BF16)
    sink = torch.randn(16, device=DEV, dtype=F32)
    idx = torch.randint(0, 900, (1, 96, 640), device=DEV, dtype=torch.int32)
    idx[:, :, -50:] = -1
    idx[:, 0, :] = -1
    rep("sparse_attn", "sparse_attn 16 heads", lambda: K.t_sparse_attn(qq, kv, sink, idx, 512 ** -0.5),
        lambda: off.sparse_attn(qq, kv, sink, idx, 512 ** -0.5))
    mixes = torch.randn(1, 256, 24, device=DEV, dtype=F32)
    sc, base = torch.rand(3, device=DEV, dtype=F32), torch.randn(24, device=DEV, dtype=F32)
    for j, nm in enumerate(("pre", "post", "comb")):
        rep("hc_split_sinkhorn", f"hc_split_sinkhorn {nm}", lambda: K.t_hc_split_sinkhorn(mixes, sc, base)[j],
            lambda: off.hc_split_sinkhorn(mixes, sc, base)[j])
    log_to["kernels"] = {"official": True, "disabled": dict(K.DISABLED), "checks": out}


def decode_check(orig, src, log_to):
    """each EXL3 kind decoded vs the original weight (relative error must look like its bitrate, not like a wrong
    layout), and LinearEXL3's own GEMM (fp16 path) vs x @ decoded weight"""
    ck = Ckpt(orig)
    picks = [("layers.0.attn.wq_a", "fp8"), ("layers.0.attn.wo_b", "fp8"), ("layers.0.ffn.shared_experts.w2", "fp8"),
             ("layers.2.attn.indexer.wq_b", "fp8"), ("layers.0.ffn.experts.0.w1", "fp4"),
             ("layers.0.ffn.experts.0.w2", "fp4"), ("layers.18.ffn.experts.0.w3", "fp4"),
             ("layers.25.ffn.experts.7.w2", "fp4"), ("head", "bf16")]
    picks += [("layers.0.attn.wo_a.slice.0", "wo_a:0"), ("layers.0.attn.wo_a.slice.7", "wo_a:7")]
    res = {}
    for key, kind in picks:
        if kind.startswith("wo_a:"):                 # slice j = group j = rows j*1024 .. of the (8192, 4096) original
            j = int(kind[5:])
            wo = K.deq_fp8_w(ck.get("layers.0.attn.wo_a.weight"), ck.get("layers.0.attn.wo_a.scale"), 32).float()
            wo = wo[j * 1024:(j + 1) * 1024]
            w = None
        elif kind == "fp8":
            w = ck.get(f"{key}.weight")
            wo = K.deq_fp8_w(w, ck.get(f"{key}.scale"), 32).float()
        elif kind == "fp4":
            w = ck.get(f"{key}.weight")
            wo = K.deq_fp4_w(w.view(torch.float4_e2m1fn_x2), ck.get(f"{key}.scale")).float()
        else:
            w = ck.get(f"{key}.weight")
            wo = w.float()
        out_f, in_f = wo.shape
        wd = src.decode(key, in_f, out_f).t().float()
        rel = ((wd - wo).norm() / wo.norm()).item()
        x = (torch.randn(256, in_f, device=DEV, dtype=F32)).half()
        ot = src.parts(key)
        lin = src.LinearEXL3(None, in_f, out_f, suh=ot["suh"], svh=ot["svh"], trellis=ot["trellis"], mul1=ot["mul1"],
                             out_dtype=torch.float)
        y_rt = lin.forward(x, {"reconstruct": True}).float()
        y_dec = mm_f32(x, wd.half())
        rel_rt = ((y_rt - y_dec).norm() / y_dec.norm()).item()
        res[key] = {"bits": src.bits.get(key), "rel_err_vs_orig": rel, "runtime_gemm_vs_decoded": rel_rt}
        log(f"decode check {key:36s} {src.bits.get(key)} bit  |Wpack - Worig|/|Worig| {rel:.4f}  "
            f"LinearEXL3 GEMM vs x@W {rel_rt:.2e}")
        del w, wo, wd
    bad = [k for k, v in res.items() if not (v["rel_err_vs_orig"] < 0.35 and v["runtime_gemm_vs_decoded"] < 1e-2)]
    log_to["decode"] = {"tensors": res, "bad": bad}
    log(f"decode check: {'all plausible' if not bad else 'IMPLAUSIBLE: ' + ', '.join(bad)}")
    return not bad


# ================================================================================================== route-only (sim, 12-16)
# --route-only: the original stream alone (no pack stream), the main run's orig flow op for op (run_attention_rec /
# run_ffn_rec are run_attention / run_ffn plus records; the MoE is MoE.forward's body in its order). Per layer, under
# out/route/:
#   L??.pt         routing: top-k indices per position (int16), per expert the routed positions f, the routing-weight
#                  sum w and the routed output power P = sum ||w * expert(x)||^2 (fp64), over all positions and over the
#                  decode positions (mask "written": the positions whose next token the model wrote)
#   probe          (--probe-pack) Mia's layer on the same input, one part at a time, nothing of it entering the stream:
#                  attention (EXL3 5/6-bit + natives), shared expert, routed experts (the original routing), router (the
#                  pack's F16 gate: positions whose top-k set changes, the original experts). Injection per position =
#                  sum_hc post^2 * ||delta||^2 (what hc_post adds to the stream), relative to the layer's output ||h||^2
#   curves-L??.json (--curve-layers) a few experts quantized by exllamav3 1.7.1's quantize_exl3 at --curve-k (Mia's recipe:
#                  mul1, out scales auto, -mae 0.01 affinity-weighted Hessians on all positions) with the Hessians of the
#                  even rows; errors on the odd rows' routed positions: relative routed output power of up (w1 + w3),
#                  down (w2) and both, weight relative error; the same for Mia's decoded expert
ROUTE_AFF_EPS = 0.01                 # Mia's card: -mae 0.01
ROUTE_PICK_FIXED = {0: [0], 18: [0], 25: [7]}   # the pilot's decode-check experts (Mia's weight error on record)


def route_masks(D):
    """per position: decode position (masks['written'], its next token written by the model), row index"""
    dec = torch.zeros(D.T, dtype=torch.bool)
    row = torch.empty(D.T, dtype=torch.int32)
    for r in range(len(D.rows)):
        o, n = D.offs[r], D.lens[r]
        m = D.masks["written"][r].bool()
        assert m.numel() == n - 1, (r, m.numel(), n)
        dec[o:o + n - 1] = m
        row[o:o + n] = r
    return dec, row


def run_attention_rec(blk, S, P, D, shared, rec):
    """run_attention plus, per position, the attention input (after attn_norm), its output and attn_post"""
    for r in range(len(D.rows)):
        o, n = D.offs[r], D.lens[r]
        load_shared(blk.attn, shared[r])
        x = S[o:o + n].unsqueeze(0)
        residual = x
        attn_pre, attn_post, attn_comb = blk.hc_mixes(x, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)
        h = blk.hc_pre(x, P[o:o + n].unsqueeze(0))
        h = blk.attn_norm(h)
        rec["a_in"][o:o + n] = h[0]
        h = blk.attn(h, 0)
        rec["a_out"][o:o + n] = h[0]
        rec["a_post"][o:o + n] = attn_post[0]
        h = blk.hc_post(h, residual, attn_post, attn_comb)
        S[o:o + n] = h[0]
        P[o:o + n] = attn_pre[0]
        save_shared(blk.attn, n, shared[r])
        del x, residual, h, attn_pre, attn_post, attn_comb


def gate_with(gate, x, weight, bias):
    """Gate.forward of model.py with another weight / bias (the pack's router, as fp32 values)"""
    old_w, old_b = gate.weight.data, gate.bias.data
    gate.weight.data, gate.bias.data = weight, bias
    try:
        return gate(x, None)
    finally:
        gate.weight.data, gate.bias.data = old_w, old_b


def moe_rec(moe, x, gate_p=None):
    """MoE.forward's body on x [n, dim] (same ops, same order). Returns y (fp32, before .type_as) and the record:
    indices, weights, routed sum (fp32), shared output, routed output power per (position, slot) (fp64); with gate_p
    = (weight, bias) of another router: the positions whose top-k set it changes and the routed sum there with these
    experts under that router (fp32)"""
    weights, indices = moe.gate(x, None)
    y = torch.zeros_like(x, dtype=torch.float32)
    counts = torch.bincount(indices.flatten(), minlength=moe.n_routed_experts).tolist()
    pwr = torch.zeros(indices.shape, dtype=torch.float64, device=x.device)
    for i in range(moe.experts_start_idx, moe.experts_end_idx):
        if counts[i] == 0:
            continue
        expert = moe.experts[i]
        idx, top = torch.where(indices == i)
        out = expert(x[idx], weights[idx, top, None])
        y[idx] += out
        pwr[idx, top] = out.double().square().sum(-1)
    routed = y.clone()
    ys = moe.shared_experts(x)
    y += ys
    rec = {"indices": indices, "weights": weights, "routed": routed, "shared": ys, "pwr": pwr}
    if gate_p is not None:
        wp, ip = gate_with(moe.gate, x, *gate_p)
        flip = (indices.sort(-1).values != ip.sort(-1).values).any(-1)
        sub = flip.nonzero().flatten()
        yp = torch.zeros(sub.numel(), x.size(-1), dtype=torch.float32, device=x.device)
        if sub.numel():
            xs, ips, wps = x[sub], ip[sub], wp[sub]
            for i in ips.unique().tolist():
                j, top = torch.where(ips == i)
                yp[j] += moe.experts[i](xs[j], wps[j, top, None])
        rec["flip"], rec["flip_routed"] = sub, yp
    return y, rec


def run_ffn_rec(blk, S, P, group, rec, gate_p=None):
    """run_ffn plus, per position, the MoE input (after ffn_norm), ffn_post, routing, routed sum, shared output and
    routed output power; with gate_p the router injection (numerator) of the changed positions"""
    T = S.size(0)
    for g0 in range(0, T, group):
        g1 = min(T, g0 + group)
        x = S[g0:g1].unsqueeze(0)
        residual = x
        ffn_pre, ffn_post, ffn_comb = blk.hc_mixes(x, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)
        h = blk.hc_pre(x, P[g0:g1].unsqueeze(0))
        h = blk.ffn_norm(h)
        rec["f_in"][g0:g1] = h[0]
        shape = h.size()
        y, r = moe_rec(blk.ffn, h.view(-1, shape[-1]), gate_p)
        h = y.type_as(h).view(shape)
        rec["f_post"][g0:g1] = ffn_post[0]
        rec["idx"][g0:g1] = r["indices"].to(torch.int16)
        rec["wts"][g0:g1] = r["weights"]
        rec["pwr"][g0:g1] = r["pwr"]
        rec["y_r"][g0:g1] = r["routed"]
        rec["y_s"][g0:g1] = r["shared"]
        if gate_p is not None:
            sub = r["flip"]
            if sub.numel():
                d = (r["flip_routed"] - r["routed"][sub]).square().sum(-1)
                rec["num"]["router"][g0 + sub] = d * ffn_post[0, sub].square().sum(-1)
        h = blk.hc_post(h, residual, ffn_post, ffn_comb)
        S[g0:g1] = h[0]
        P[g0:g1] = ffn_pre[0]
        del x, residual, h, y, r, ffn_pre, ffn_post, ffn_comb


def probe_attention(blk, D, shared, rec):
    """the block's attention (now the pack's) on the recorded inputs, row by row with the orig shared state (put
    back per row, never saved): injection numerator per position"""
    num = rec["num"]["attn"]
    for r in range(len(D.rows)):
        o, n = D.offs[r], D.lens[r]
        load_shared(blk.attn, shared[r])
        out = blk.attn(rec["a_in"][o:o + n].unsqueeze(0).clone(), 0)[0]
        num[o:o + n] = (out.float() - rec["a_out"][o:o + n].float()).square().sum(-1) * \
            rec["a_post"][o:o + n].square().sum(-1)
        del out


def probe_ffn(blk, group, rec):
    """the block's shared expert and routed experts (now the pack's) on the recorded MoE inputs, the routed ones under
    the original routing: injection numerators per position"""
    T = rec["f_in"].size(0)
    moe = blk.ffn
    for g0 in range(0, T, group):
        g1 = min(T, g0 + group)
        x = rec["f_in"][g0:g1]
        s2 = rec["f_post"][g0:g1].square().sum(-1)
        ys = moe.shared_experts(x)
        rec["num"]["shared"][g0:g1] = (ys.float() - rec["y_s"][g0:g1].float()).square().sum(-1) * s2
        idx, w = rec["idx"][g0:g1].long(), rec["wts"][g0:g1]
        y = torch.zeros(g1 - g0, x.size(-1), dtype=torch.float32, device=x.device)
        for i in idx.unique().tolist():
            j, top = torch.where(idx == i)
            y[j] += moe.experts[i](x[j], w[j, top, None])
        rec["num"]["experts"][g0:g1] = (y - rec["y_r"][g0:g1]).square().sum(-1) * s2
        del x, ys, y


def stream_sq(S, chunk=32768):
    """||h||^2 per position over the hc copies (fp32)"""
    out = torch.empty(S.size(0), dtype=torch.float32, device=S.device)
    for a in range(0, S.size(0), chunk):
        out[a:a + chunk] = S[a:a + chunk].float().square().sum((1, 2))
    return out


def inj_stats(num, den, sel, row):
    """injection of one kind over the positions sel: ratio of sums, per-position relative (mean, quantiles), sums by
    row (for row-clustered errors)"""
    n_, d_ = num[sel].double(), den[sel].double()
    rel = n_ / d_.clamp_min(1e-30)
    q = torch.quantile(rel.float().cpu(), torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9, 0.99], dtype=torch.float32,
                                                       device="cpu")).tolist() if rel.numel() else []
    rows = row[sel].long()
    nr = int(row.max()) + 1
    by_n = torch.zeros(nr, dtype=torch.float64, device=num.device).index_add_(0, rows, n_)
    by_d = torch.zeros(nr, dtype=torch.float64, device=num.device).index_add_(0, rows, d_)
    return {"positions": int(sel.sum()), "ratio_of_sums": float(n_.sum() / d_.sum().clamp_min(1e-30)),
            "rel_mean": float(rel.mean()) if rel.numel() else None, "rel_q10_25_50_75_90_99": q,
            "row_num": by_n.cpu().tolist(), "row_den": by_d.cpu().tolist()}


def routing_summary(rec, dec, E_, den):
    """per expert f / routing-weight sum / routed output power over all and the decode positions, the top-k per
    position (int16), and the log line's routing figures"""
    idx = rec["idx"].long()
    rt = {}
    for nm, sel in (("all", None), ("dec", dec)):
        ii = idx if sel is None else idx[sel]
        ww = rec["wts"] if sel is None else rec["wts"][sel]
        pp = rec["pwr"] if sel is None else rec["pwr"][sel]
        rt[f"f_{nm}"] = torch.bincount(ii.flatten(), minlength=E_).cpu()
        rt[f"w_{nm}"] = torch.zeros(E_, dtype=torch.float64, device=idx.device).index_add_(0, ii.flatten(), ww.flatten().double()).cpu()
        rt[f"P_{nm}"] = torch.zeros(E_, dtype=torch.float64, device=idx.device).index_add_(0, ii.flatten(), pp.flatten()).cpu()
    rt["idx"] = rec["idx"].cpu()
    rt["h_sq_median"] = float(den.median())
    fa = rt["f_all"].double()
    summ = {"experts_used": int((fa > 0).sum()), "top8_share": float(fa.sort(descending=True).values[:8].sum() / fa.sum()),
            "P_top8_share": float(rt["P_all"].sort(descending=True).values[:8].sum() / rt["P_all"].sum())}
    return rt, summ


def probe_summary(rec, den, dec, row):
    tot = sum(rec["num"].values())
    pr = {}
    for nm, sel in (("dec", dec), ("all", torch.ones_like(dec))):
        pr[nm] = {k_: inj_stats(v, den, sel, row) for k_, v in rec["num"].items()}
        pr[nm]["total"] = inj_stats(tot, den, sel, row)
        rel = (tot[sel] / den[sel].clamp_min(1e-30)).sqrt()
        pr[nm]["total_sqrt_median"], pr[nm]["total_sqrt_mean"] = float(rel.median()), float(rel.mean())
    pr["router_changed_positions"] = {"all": int((rec["num"]["router"] > 0).sum()),
                                      "dec": int((rec["num"]["router"][dec] > 0).sum())}
    return pr


def route_text(line, secs):
    pd = line.get("probe", {}).get("dec", {})
    return (f"layer {line['layer']:2d} {secs:5.0f}s {line.get('seconds')} | routing {line['routing']}"
            + (" | inj dec " + " ".join(f"{k_} {pd[k_]['ratio_of_sums']:.2e}" for k_ in ("attn", "shared", "experts", "router", "total"))
               + f" sqrt-median {pd['total_sqrt_median']:.4f} | router changed {line['probe']['router_changed_positions']}"
               if pd else "") + f" | peak {line.get('peak_gib')} GiB")


def act_ffn(x, w1, w3, lim):
    """Expert.forward's activation in fp32: silu(clamp(x w1^T)) * clamp(x w3^T)"""
    g = x @ w1.t()
    u = x @ w3.t()
    if lim > 0:
        u = u.clamp(-lim, lim)
        g = g.clamp(max=lim)
    return F.silu(g) * u


def gram(X, w=None, chunk=16384):
    """sum_t w_t x_t x_t^T (fp32; X bf16/fp32 [n, k])"""
    k = X.size(1)
    H = torch.zeros(k, k, dtype=torch.float32, device=X.device)
    for a in range(0, X.size(0), chunk):
        x = X[a:a + chunk].float()
        H += (x * w[a:a + chunk, None]).t() @ x if w is not None else x.t() @ x
    return H


def exl3_quantizer(W, H, key, K, seed):
    """exllamav3 1.7.1 quantize_exl3 as convert.py calls it for Mia's recipe (mul1, out scales auto); W [out, in] fp32
    -> (W_q [out, in] fp32 in the original basis, proxy error)"""
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    K = int(K) if float(K).is_integer() else float(K)          # the extension takes an int K; 2.5 etc. go the frac way
    Hd = {"H": H.clone(), "count": 1, "finalized": False, "n": H.size(0), "first_key": key, "device": W.device,
          "packed": False, "num_total": 0}
    qa = {"K": K, "seed": seed, "devices": [W.device.index or 0], "device_ratios": None, "apply_out_scales": None,
          "mul1": True, "key": key, "debug_dir": "/tmp/exl3-debug"}
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)          # convert.py's defaults: fp32, CPU (refit_scales makes fp32 sums
    try:                                            # with torch.zeros(n) — bf16 under our default dtype)
        with torch.device("cpu"):
            wq, perr, _ = quantize_exl3(W.t().contiguous(), Hd, qa, return_weight_q=True)
    finally:
        torch.set_default_dtype(old)
    return wq.t().float().contiguous(), (None if perr is None else float(perr))


def expert_errors(Xt, g, W, Wq, lim):
    """relative routed output power of up (w1, w3 replaced), down (w2) and both, on positions Xt with weights g"""
    a = act_ffn(Xt, W["w1"], W["w3"], lim)
    ga = g[:, None] * a
    y = ga @ W["w2"].t()
    den = y.double().square().sum().clamp_min(1e-300)
    aq = act_ffn(Xt, Wq["w1"], Wq["w3"], lim)
    gaq = g[:, None] * aq
    return {"up": float(((gaq - ga) @ W["w2"].t()).double().square().sum() / den),
            "down": float((ga @ (Wq["w2"] - W["w2"]).t()).double().square().sum() / den),
            "both": float((gaq @ Wq["w2"].t() - y).double().square().sum() / den),
            "werr": {nm: float((Wq[nm] - W[nm]).norm() / W[nm].norm()) for nm in ("w1", "w2", "w3")}}


def curve_layer(blk, li, rec, row, ks, deadline, quantizer=exl3_quantizer, mia=None, picks=None, eps=ROUTE_AFF_EPS):
    """a few experts of layer li quantized at every K of ks (Hessians on even rows, errors on odd rows); mia(e) ->
    {w1, w2, w3} [out, in] fp32 of the pack's decoded expert (or None)"""
    moe = blk.ffn
    E_ = moe.n_routed_experts
    idx, wts, X = rec["idx"].long(), rec["wts"], rec["f_in"]
    f = torch.bincount(idx.flatten(), minlength=E_)
    if picks is None:
        order = f.argsort(descending=True).tolist()
        picks = []
        for e in ROUTE_PICK_FIXED.get(li, []) + [order[0], order[E_ // 2]]:
            if e not in picks:
                picks.append(e)
    tr = (row % 2 == 0)
    te = ~tr
    Xtr = X[tr]
    H_all = gram(Xtr)
    res = {"layer": li, "eps": eps, "ks": ks, "f_all": f.tolist(), "train_positions": int(tr.sum()),
           "test_positions": int(te.sum()), "experts": []}
    for e in picks:
        if time.time() > deadline:
            res["stopped"] = f"time budget: experts after {res['experts'][-1]['expert'] if res['experts'] else None} skipped"
            break
        t0 = time.time()
        try:
            ex = moe.experts[e]
            lim = ex.swiglu_limit
            W = {nm: K.deq_fp4_w(getattr(ex, nm).weight, getattr(ex, nm).scale).float() for nm in ("w1", "w2", "w3")}
            p = (wts * (idx == e)).sum(-1).float()
            p_tr = p[tr]
            mean_p = p_tr.mean().clamp_min(1e-30)
            rt = p_tr > 0
            H_up = eps * H_all + gram(Xtr[rt], p_tr[rt]) / mean_p
            H_dn = torch.zeros(W["w2"].size(1), W["w2"].size(1), dtype=torch.float32, device=X.device)
            for a in range(0, Xtr.size(0), 16384):
                xa = Xtr[a:a + 16384].float()
                aa = act_ffn(xa, W["w1"], W["w3"], lim)
                pa = p_tr[a:a + 16384]
                H_dn += (aa * (eps + pa / mean_p)[:, None]).t() @ aa
                del xa, aa
            sel = te & (p > 0)
            Xt, g = X[sel].float(), p[sel]
            ent = {"expert": e, "f": int(f[e]), "f_train": int(rt.sum()), "f_test": int(sel.sum()), "K": {}}
            for kk in ks:
                Wq, perr = {}, {}
                for j, nm in enumerate(("w1", "w3", "w2")):
                    H = H_dn if nm == "w2" else H_up
                    Wq[nm], perr[nm] = quantizer(W[nm], H, f"layers.{li}.ffn.experts.{e}.{nm}", kk,
                                                 100000 * li + 100 * e + 10 * j + int(2 * kk))
                er = expert_errors(Xt, g, W, Wq, lim)
                er["proxy_err"] = perr
                ent["K"][f"{kk:g}"] = er
                del Wq
            if mia is not None:
                Wm, bits = mia(e)
                er = expert_errors(Xt, g, W, Wm, lim)
                er["bits"] = bits
                ent["mia"] = er
            ent["seconds"] = round(time.time() - t0, 1)
            res["experts"].append(ent)
            log(f"curve L{li} e{e}: f {ent['f']} test {ent['f_test']} | " + " ".join(
                f"K{k_} up {v['up']:.2e} dn {v['down']:.2e} w1 {v['werr']['w1']:.3f}" for k_, v in ent["K"].items())
                + (f" | mia {ent['mia']['bits']} up {ent['mia']['up']:.2e} dn {ent['mia']['down']:.2e} w1 "
                   f"{ent['mia']['werr']['w1']:.3f}" if "mia" in ent else "") + f" | {ent['seconds']} s")
        except Exception as ex_:                              # a failed sample is logged, the pass goes on
            import traceback
            res["experts"].append({"expert": e, "error": repr(ex_), "trace": traceback.format_exc()[-2000:]})
            log(f"curve L{li} e{e}: FAILED {ex_!r}")
    return res


def route_main(a, args, D, ck, src, layout):
    out = f"{a.out}/route"
    os.makedirs(out, exist_ok=True)
    names = ("orig",)
    dec, row = route_masks(D)
    dec, row = dec.to(DEV), row.to(DEV)
    curve_layers = {int(x) for x in a.curve_layers.split(",") if x.strip()}
    ks = [float(x) for x in a.curve_k.split(",")]
    first, last = a.layers if a.layers else (0, args.n_layers - 1)
    state_root = a.state + "-route"
    S = P = shared = None
    nxt = first
    if a.resume:
        st = latest_state(state_root, D, names)
        if st:
            S, P, shared, nxt = load_state(st[0], D, names)
            S, P, shared = S["orig"], P["orig"], shared["orig"]
            first = nxt
            log(f"resumed from {st[0]} (next layer {nxt})")
    if S is None:
        assert first == 0, "no saved state: start at layer 0"
        emb = ck.get("embed.weight")
        S = emb[D.ids.to(DEV)].unsqueeze(1).repeat(1, args.hc_mult, 1).contiguous()
        P = torch.zeros(D.T, args.hc_mult, dtype=F32, device=DEV)
        P[:, 0] = 1.0
        shared = [{} for _ in D.rows]
        del emb
    T, dim, hc, topk = D.T, args.dim, args.hc_mult, args.n_activated_experts
    rec = {"a_in": torch.empty(T, dim, dtype=BF16, device=DEV), "a_out": torch.empty(T, dim, dtype=BF16, device=DEV),
           "a_post": torch.empty(T, hc, dtype=F32, device=DEV), "f_in": torch.empty(T, dim, dtype=BF16, device=DEV),
           "f_post": torch.empty(T, hc, dtype=F32, device=DEV), "idx": torch.empty(T, topk, dtype=torch.int16, device=DEV),
           "wts": torch.empty(T, topk, dtype=F32, device=DEV), "pwr": torch.empty(T, topk, dtype=torch.float64, device=DEV),
           "y_r": torch.empty(T, dim, dtype=F32, device=DEV), "y_s": torch.empty(T, dim, dtype=BF16, device=DEV),
           "num": {k_: torch.zeros(T, dtype=F32, device=DEV) for k_ in ("attn", "shared", "experts", "router")}}
    json.dump({"T": T, "rows": len(D.rows), "sha": D.sha, "decode_positions": int(dec.sum()), "topk": topk,
               "row_of_position": "row index per position: rows in data order", "lens": D.lens,
               "kinds": D.kinds, "names": D.names}, open(f"{out}/meta.json", "w"))
    torch.save({"dec": dec.cpu(), "row": row.cpu()}, f"{out}/masks.pt")
    hist_path = f"{out}/hist-route.json"
    hist = json.load(open(hist_path)) if (a.resume and os.path.exists(hist_path)) else []
    hist = [h for h in hist if h.get("layer", -1) < first]
    t_run = time.time()
    for li in range(first, last + 1):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        line, tm = {"layer": li}, {}
        if li in layout.layer_ids:
            engs = {"orig": build_engram(args, layout, ck, li)}
            table = TableRows(ck, li)
            run_engram(engs, table, {"orig": S}, {"orig": P}, D, layout.layer_ids.index(li))
            del engs, table
            tm["engram"] = round(time.time() - t0, 1)
        t1 = time.time()
        with torch.device(DEV):
            blk = M.Block(li, args, None)
        line["orig_tensors"] = load_block(blk, ck, li)
        cache_deq(blk, PackW.budget)
        gate_p = None
        if a.probe_pack:
            gate_p = (src.ck.get(f"layers.{li}.ffn.gate.weight").float(), src.ck.get(f"layers.{li}.ffn.gate.bias").float())
        for v in rec["num"].values():
            v.zero_()
        tm["load"] = round(time.time() - t1, 1)
        t2 = time.time()
        run_attention_rec(blk, S, P, D, shared, rec)
        run_ffn_rec(blk, S, P, a.group, rec, gate_p)
        torch.cuda.synchronize()
        tm["orig"] = round(time.time() - t2, 1)
        den = stream_sq(S)
        rt, line["routing"] = routing_summary(rec, dec, blk.ffn.n_routed_experts, den)
        torch.save(rt, f"{out}/L{li:02d}.pt")
        if li in curve_layers:
            t3 = time.time()
            def mia_dec(e, li=li):
                Wm, bits = {}, None
                for nm, (k_, n_) in (("w1", (dim, args.moe_inter_dim)), ("w3", (dim, args.moe_inter_dim)),
                                     ("w2", (args.moe_inter_dim, dim))):
                    key = f"layers.{li}.ffn.experts.{e}.{nm}"
                    Wm[nm] = src.decode(key, k_, n_).t().float().contiguous()
                    bits = src.bits.get(key)
                return Wm, bits
            cr = curve_layer(blk, li, rec, row, ks, time.time() + a.curve_minutes * 60,
                             mia=mia_dec if src is not None else None)
            json.dump(cr, open(f"{out}/curves-L{li:02d}.json", "w"), indent=1)
            if src is not None:
                src.bits = {}
            tm["curves"] = round(time.time() - t3, 1)
        if a.probe_pack:
            t4 = time.time()
            differ, bits = install_pack(blk, src, li)
            line["natives_differ"] = [d_["key"].split(".", 2)[-1] for d_ in differ if d_.get("values_differ") or "weight-only" in d_.get("used", "")]
            line["bits"] = bits
            probe_attention(blk, D, shared, rec)
            probe_ffn(blk, a.group, rec)
            torch.cuda.synchronize()
            tm["probe"] = round(time.time() - t4, 1)
            line["probe"] = probe_summary(rec, den, dec, row)
            src.drop()
            src.bits = {}
            PackW.clear()
        del blk
        gc.collect()
        torch.cuda.empty_cache()
        line["kernels"] = dict(K.USED)
        line["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        nxt = li + 1
        if a.save_every and nxt % a.save_every == 0 and li != last:
            t5 = time.time()
            path = f"{state_root}/L{nxt:02d}"
            save_state(path, {"orig": S}, {"orig": P}, {"orig": shared}, D, nxt, names)
            for fn in os.listdir(state_root):
                if fn.startswith("L") and os.path.join(state_root, fn) != path:
                    import shutil
                    shutil.rmtree(os.path.join(state_root, fn), ignore_errors=True)
            tm["save"] = round(time.time() - t5, 1)
        line["seconds"] = tm
        hist.append(line)
        json.dump(hist, open(hist_path, "w"), indent=1)
        log(route_text(line, time.time() - t0) + f" | ETA {(time.time() - t_run) / (li - first + 1) * (last - li) / 60:.0f} min")
    log(f"route: done, kernels {dict(K.USED)}, fp16 non-finite inputs {STATS['fp16_nonfinite']}")


# ================================================================================================== head curve (sim, 12-16)
# --head-curve: the head alone at other widths. The orig stream after the last layer comes from the main run's newest
# state (read only); final features = model.py's end (hc_pre with the last pre_mix, final RMSNorm, bf16). KL(orig
# head || head_K) per position, logits as score() makes them (orig: bf16 head as fp32, fp32 logits; EXL3: fp16 x fp16
# -> fp32). head_K = exllamav3 1.7.1 quantize_exl3 (mul1, out scales auto) with the Hessian of the positions that are
# not scored; scored = the answer positions (the headline set). Also Mia's 6-bit head on the same positions.

def head_kl(x, W_ref, W_q16, chunk=2048):
    """per position KL(ref || q) and top-1 agreement; x [n, dim] bf16, W_ref [V, dim] fp32, W_q16 [V, dim] fp16"""
    kl = torch.empty(x.size(0), dtype=F32, device=x.device)
    ag = torch.empty(x.size(0), dtype=F32, device=x.device)
    for a in range(0, x.size(0), chunk):
        xs = x[a:a + chunk]
        lr = F.log_softmax(F.linear(xs.float(), W_ref), -1)
        lq = F.log_softmax(mm_f32(xs.to(F16), W_q16), -1)
        kl[a:a + chunk] = (lr.exp() * (lr - lq)).sum(-1)
        ag[a:a + chunk] = (lr.argmax(-1) == lq.argmax(-1)).float()
        del lr, lq
    return kl, ag


def head_curve_core(xc, xe, W, ks, deadline, quantizer=None, mia16=None):
    """xc: calibration features [n, dim], xe: scored features, W: head [V, dim] fp32"""
    quantizer = quantizer or exl3_quantizer
    H = gram(xc)
    res = {"cal_positions": xc.size(0), "eval_positions": xe.size(0), "K": {}}
    if mia16 is not None:
        kl, ag = head_kl(xe, W, mia16)
        res["mia"] = {"kl_mean": float(kl.double().mean()), "top1": float(ag.double().mean()),
                      "werr": float((mia16.float() - W).norm() / W.norm())}
        log(f"head curve: Mia head KL {res['mia']['kl_mean']:.3e} top-1 {100 * res['mia']['top1']:.2f}% werr {res['mia']['werr']:.4f}")
    for k in ks:
        if time.time() > deadline:
            res["stopped"] = f"time budget: K {k} and after skipped"
            log(f"head curve: {res['stopped']}")
            break
        t0 = time.time()
        try:
            Wq, perr = quantizer(W, H, "head", k, 7000 + int(2 * k))
            Wq16 = Wq.half()
            werr = float((Wq - W).norm() / W.norm())
            del Wq
            kl, ag = head_kl(xe, W, Wq16)
            res["K"][f"{k:g}"] = {"kl_mean": float(kl.double().mean()), "top1": float(ag.double().mean()), "werr": werr,
                                  "proxy_err": perr, "seconds": round(time.time() - t0, 1)}
            del Wq16
            log(f"head curve: K {k:g} KL {res['K'][f'{k:g}']['kl_mean']:.3e} top-1 {100 * res['K'][f'{k:g}']['top1']:.2f}% "
                f"werr {werr:.4f} | {time.time() - t0:.0f} s")
        except Exception as ex_:
            import traceback
            res["K"][f"{k:g}"] = {"error": repr(ex_), "trace": traceback.format_exc()[-2000:]}
            log(f"head curve: K {k:g} FAILED {ex_!r}")
    return res


def head_main(a, args, D, ck, src, quantizer=None):
    st = latest_state(a.state, D, ("orig", "pack"))
    assert st is not None and st[1] == args.n_layers, f"no final state of this data set under {a.state}: {st}"
    meta = json.load(open(f"{st[0]}/meta.json"))
    S = _read(f"{st[0]}/orig.h", tuple(meta["h_shape"]), BF16)              # CPU, read only
    Pm = _read(f"{st[0]}/orig.p", tuple(meta["p_shape"]), F32)
    ans = torch.zeros(D.T, dtype=torch.bool)
    for r in range(len(D.rows)):
        o, n = D.offs[r], D.lens[r]
        m = D.masks["answer"][r].bool()
        assert m.numel() == n - 1
        ans[o:o + n - 1] = m
    norm = M.RMSNorm(args.dim, args.norm_eps).to(DEV)
    norm.weight.data.copy_(ck.get("norm.weight"))
    X = torch.empty(D.T, args.dim, dtype=BF16, device=DEV)
    for c0 in range(0, D.T, 16384):
        c1 = min(D.T, c0 + 16384)
        X[c0:c1] = final_features(S[c0:c1].to(DEV), Pm[c0:c1].to(DEV), norm, 0, c1 - c0)
    del S, Pm
    ans = ans.to(DEV)
    xe, xc = X[ans], X[~ans]
    del X
    W = ck.get("head.weight").float()
    mia16 = src.decode("head", W.shape[1], W.shape[0]).t().contiguous() if src is not None else None
    log(f"head curve: state {st[0]} (next {st[1]}), scored (answer) positions {xe.size(0)}, calibration positions {xc.size(0)}, "
        f"K {a.head_k}")
    ks = [float(x) for x in a.head_k.split(",")]
    res = head_curve_core(xc, xe, W, ks, time.time() + a.head_minutes * 60, quantizer=quantizer, mia16=mia16)
    res["state"] = st[0]
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(f"{a.out}/head-curve.json", "w"), indent=1)
    return res


# ================================================================================================== main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kl/data_a.pt")
    ap.add_argument("--orig", default="/orig")
    ap.add_argument("--mia", default="/mia")
    ap.add_argument("--out", default="/kl/out")
    ap.add_argument("--state", default="/kl/state")
    ap.add_argument("--layers", type=int, nargs=2, default=None, help="first and last layer to run (default all)")
    ap.add_argument("--resume", action="store_true", help="start from the latest saved state of this data set")
    ap.add_argument("--head", action="store_true", help="score after the last layer")
    ap.add_argument("--pilot", type=int, default=None, help="2 rows cut to N tokens; kernel + decode checks")
    ap.add_argument("--ref", default=None, help="reference rows (prompt + Pico greedy tokens): orig stream only")
    ap.add_argument("--orig-only", action="store_true")
    ap.add_argument("--kernels", choices=("auto", "torch"), default="auto")
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--group", type=int, default=16384,
                    help="tokens per feed-forward group (hc_post makes a [group, 4, 4, 5120] fp32 tensor: 5.4 GB)")
    ap.add_argument("--expert-cache-gb", type=float, default=28.0,
                    help="dequantized / decoded experts kept per layer (all 384 x 3 in bf16 / fp16 = 27.2 GB)")
    ap.add_argument("--route-only", action="store_true",
                    help="the original stream alone: routing records per layer (out/route/), no pack stream, no head")
    ap.add_argument("--probe-pack", action="store_true", help="with --route-only: Mia's layer parts on the same input")
    ap.add_argument("--curve-layers", default="", help="with --route-only: layers whose sampled experts get quantized")
    ap.add_argument("--curve-k", default="2,2.5,3,3.5,4", help="with --curve-layers: the bit widths")
    ap.add_argument("--curve-minutes", type=float, default=8.0, help="with --curve-layers: time budget a layer")
    ap.add_argument("--head-curve", action="store_true",
                    help="the head alone at --head-k widths on the main run's final orig stream (state read only)")
    ap.add_argument("--head-k", default="6,5,7,4,8", help="with --head-curve: widths, in this order")
    ap.add_argument("--head-minutes", type=float, default=40.0, help="with --head-curve: time budget")
    a = ap.parse_args()
    setup(a.orig, a.kernels)
    PackW.budget = int(a.expert_cache_gb * (1 << 30))
    os.makedirs(a.out, exist_ok=True)
    if a.head_curve:
        D = Data(a.data, a.pilot)
        args = make_args(a.orig, max(D.lens))
        head_main(a, args, D, Ckpt(a.orig), None)       # 12-16: Mia's pack deleted -> original weights + our quantizer only
        log("head curve: done")
        return
    if a.route_only:
        D = Data(a.data, a.pilot)
        args = make_args(a.orig, max(D.lens))
        layout = M.EngramLayout.from_args(args)
        disabled = K.validate(DEV)
        log(f"route: {len(D.rows)} rows, {D.T} tokens (max {max(D.lens)}), sha {D.sha[:16]}, probe-pack {a.probe_pack}, "
            f"curve layers [{a.curve_layers}] K [{a.curve_k}], official ops "
            f"{'none' if 'all' in disabled else 'all but ' + str(sorted(disabled)) if disabled else 'all'}")
        src = Exl3Source(a.mia) if (a.probe_pack or a.curve_layers) else None
        route_main(a, args, D, Ckpt(a.orig), src, layout)
        return
    names = ("orig",) if (a.orig_only or a.ref) else ("orig", "pack")
    data_path = a.ref or a.data
    D = Data(data_path, a.pilot)
    tag = "ref" if a.ref else ("pilot" if a.pilot else "main")
    args = make_args(a.orig, max(D.lens))
    layout = M.EngramLayout.from_args(args)
    disabled = K.validate(DEV)
    log(f"{tag}: {len(D.rows)} rows, {D.T} tokens (max {max(D.lens)}), sha {D.sha[:16]}, streams {names}, kernels "
        f"{a.kernels}: official ops {'none' if 'all' in disabled else 'all but ' + str(sorted(disabled)) if disabled else 'all'}"
        + (f" ({disabled})" if disabled else "") + "; sparse_attn at 64 heads always the stand-in")
    ck = Ckpt(a.orig)
    src = Exl3Source(a.mia) if "pack" in names or a.pilot else None
    checks = {}
    if a.pilot:
        kernel_check(checks)
        decode_check(a.orig, src, checks)
    first, last = a.layers if a.layers else (0, args.n_layers - 1)
    S = P = shared = None
    nxt = first
    state_root = a.state + ("-pilot" if a.pilot else "") + ("-ref" if a.ref else "")
    if a.resume:
        st = latest_state(state_root, D, names)
        if st:
            S, P, shared, nxt = load_state(st[0], D, names)
            log(f"resumed from {st[0]} (next layer {nxt})")
            first = nxt
    if S is None:
        assert first == 0, "no saved state: start at layer 0"
        emb = ck.get("embed.weight")
        ids = D.ids.to(DEV)
        h0 = emb[ids]
        S, P, shared = {}, {}, {}
        for name in names:
            h = h0
            if name == "pack":
                ep = src.ck.get("embed.weight")
                same = ep.dtype == emb.dtype and ep.shape == emb.shape and torch.equal(ep.view(torch.uint8), emb.view(torch.uint8))
                log(f"embedding: pack {ep.dtype} {tuple(ep.shape)} {'identical to' if same else 'DIFFERS from'} the original")
                checks["embedding_identical"] = same
                if not same:
                    h = ep[ids]
                del ep
            S[name] = h.unsqueeze(1).repeat(1, args.hc_mult, 1).contiguous()
            P[name] = torch.zeros(D.T, args.hc_mult, dtype=F32, device=DEV)
            P[name][:, 0] = 1.0
            shared[name] = [{} for _ in D.rows]
        del emb, ids, h0
    hist_path = f"{a.out}/hist-{tag}.json"
    hist = json.load(open(hist_path)) if (a.resume and os.path.exists(hist_path)) else []
    hist = [h for h in hist if h.get("layer", -1) < first]
    t_run = time.time()
    for li in range(first, last + 1):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        line = {"layer": li}
        tm = {}
        if li in layout.layer_ids:                                   # Engram before the block
            engs = {"orig": build_engram(args, layout, ck, li)}
            if "pack" in names:
                engs["pack"] = build_engram(args, layout, ck, li)
                line["engram_natives_differ"] = engram_pack(engs["pack"], src, li)
            table = TableRows(ck, li)
            run_engram(engs, table, S, P, D, layout.layer_ids.index(li))
            del engs, table
            tm["engram"] = round(time.time() - t0, 1)
        t1 = time.time()
        with torch.device(DEV):
            blk = M.Block(li, args, None)
        line["orig_tensors"] = load_block(blk, ck, li)
        cache_deq(blk, PackW.budget)
        tm["load"] = round(time.time() - t1, 1)
        t2 = time.time()
        run_attention(blk, S["orig"], P["orig"], D, shared["orig"])
        run_ffn(blk, S["orig"], P["orig"], a.group)
        torch.cuda.synchronize()
        tm["orig"] = round(time.time() - t2, 1)
        if "pack" in names:
            t3 = time.time()
            differ, bits = install_pack(blk, src, li)
            tm["install"] = round(time.time() - t3, 1)
            t4 = time.time()
            run_attention(blk, S["pack"], P["pack"], D, shared["pack"])
            run_ffn(blk, S["pack"], P["pack"], a.group)
            torch.cuda.synchronize()
            tm["pack"] = round(time.time() - t4, 1)
            e = tok_err(S["pack"], S["orig"])
            line.update(err_median=e.median().item(), err_mean=e.mean().item(), natives_differ=differ, bits=bits,
                        fp16_nonfinite=STATS["fp16_nonfinite"])
            src.drop()
            src.bits = {}
            PackW.clear()
            del e
        del blk
        gc.collect()
        torch.cuda.empty_cache()
        line["kernels"] = dict(K.USED)
        line["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        nxt = li + 1
        if a.save_every and (nxt % a.save_every == 0 or li == last):
            t5 = time.time()
            path = f"{state_root}/L{nxt:02d}"
            save_state(path, S, P, shared, D, nxt, names)
            for fn in os.listdir(state_root):                          # keep only the newest state
                if fn.startswith("L") and os.path.join(state_root, fn) != path:
                    import shutil
                    shutil.rmtree(os.path.join(state_root, fn), ignore_errors=True)
            tm["save"] = round(time.time() - t5, 1)
            if a.pilot and li == last:                                 # round trip of the state file
                S2, P2, sh2, n2 = load_state(path, D, names)
                ok = n2 == nxt and all(torch.equal(S[n].view(torch.uint8), S2[n].view(torch.uint8)) and torch.equal(P[n], P2[n])
                                       for n in names) and all(
                    set(x) == set(y) and all(torch.equal(x[k], y[k]) if torch.is_tensor(x[k]) else x[k] == y[k] for k in x)
                    for n in names for x, y in zip(shared[n], sh2[n]))
                checks["state_round_trip"] = ok
                log(f"pilot: state round trip {'identical' if ok else 'DIFFERS'}")
                del S2, P2, sh2
        line["seconds"] = tm
        hist.append(line)
        json.dump(hist, open(hist_path, "w"), indent=1)
        nd = line.get("natives_differ")
        log(f"layer {li:2d} {time.time() - t0:5.0f}s {tm}" + (f" | stream err median {line['err_median']:.4f} mean "
            f"{line['err_mean']:.4f}" if "err_median" in line else "") + (f" | bits {line['bits']}" if "bits" in line else "")
            + (f" | natives differ {[d['key'].split('.', 2)[-1] for d in nd if d.get('values_differ') or 'weight-only' in d.get('used', '')]}"
               if nd else "")
            + f" | peak {line['peak_gib']} GiB | ETA {(time.time() - t_run) / (li - first + 1) * (last - li) / 60:.0f} min")
    if checks:
        json.dump(checks, open(f"{a.out}/checks-{tag}.json", "w"), indent=1)
    if a.head or a.ref:
        assert nxt == args.n_layers or a.pilot, f"head after layer {nxt - 1}"
        score(S, P, D, args, a.orig, a.mia, src, names, f"{a.out}/result-{tag}", ref=bool(a.ref))
    log(f"{tag}: done, kernels {dict(K.USED)}, fp16 non-finite inputs {STATS['fp16_nonfinite']}")


if __name__ == "__main__":
    main()
