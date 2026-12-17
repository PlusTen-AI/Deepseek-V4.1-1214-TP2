#!/usr/bin/env python3
"""dsv41_vision_ref.py — the DeepSeek-V4.1-Flash-1214 image path as references for the engine's vision tower
(engine/src/model/vision.{h,cc}, kernels/vision/tower.h) and server/media.py.

Three forms of the same forward:
  official   the model maker's own modules, run from their source (HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa
             inference/vision.py ViT + Aligner, image_processor.py load_image, model.py merge_image_embeddings's span
             layout), with forward hooks for the stage taps; bf16 as served (torch default dtype bf16, the RMSNorm
             weights fp32) or fp32 (weights upcast: the "truth" the engine's and the served form's errors are set
             against). Its SDPA is the reference's call as written (3D views: PyTorch's MATH backend), or attn="fused":
             the same call on 4D views under PyTorch's fused kernels (flash, else memory-efficient) — a diagnostic
             only (the bar is the call as written). run() is the whole forward; local() runs every stage on given taps of the stage
             before it (the engine's own rows: kernel correctness with no divergence carried in).
  emu        the engine's arithmetic in torch: tower.h's ops written with the kernels' own index formulas (pixel table +
             patch gather, the bias columns, rope pairs by index, swiglu, the 3 × 3 unfold by index, the span rows),
             bf16 rounding where the kernels round (or none: fp32 mode). Its fp32 mode against the official fp32 shows
             the layouts are the reference's (differences = sum order only).
  media      server/media.py (the plan, the padded pixels, the span expansion) against image_processor.py.

  python3 tools/ref/dsv41_vision_ref.py cpu [--ref <dir>]     the Mac / CPU check (no weights: random small ones):
      1. media: plan_image_grid over a size sweep + extremes (= the reference's, P ≤ 9,216 patches, R ≤ 1,024 rows);
         padded pixels → patches bitwise = load_image's on synthetic pictures (RGB, RGBA, palette, tall, wide, tiny);
         expand_prompt = prepare_vl_inputs (ids, token types).
      2. layout: emu vs official (2 blocks, real widths, random weights, a 7 × 10 patch grid: the aligner's padding on
         both sides) — fp32: max rel ≤ 1e-5 at every tap; bf16: the GPU gate's two rules (stage_gate, end_gate) with
         the emu as the engine.
<ref> = the checkpoint's reference code (inference/, encoding/): --ref or $DSV41_REF."""
import argparse
import contextlib
import io
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")
COMMON_SERVER = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))), "common", "server")
REF_DEFAULT = os.environ.get("DSV41_REF")  # the checkpoint folder holding inference/ and encoding/
BF = torch.bfloat16
TAPS_SHORT = ["embed", "block0", "block1", "norm", "aligner", "span"]
# pass: the engine's rms error against the fp32 truth ≤ this × the served bf16 form's — per stage on the same input
# (stage_gate), and at the end output against the official forward as written (end_gate)
BF16_MARGIN = 1.25
VISION_KEYS = ("vision.", "aligner.", "image_start", "image_newline", "image_end")


def use_ref(ref):
    """the reference's inference/ and encoding/ on sys.path (its own modules: vision, image_processor, encoding)"""
    for d in (os.path.join(ref, "encoding"), os.path.join(ref, "inference")):
        if d not in sys.path:
            sys.path.insert(0, d)
    for d in (COMMON_SERVER, SERVER):  # (the tree: the model's server/ over common/server; an export: one server/)
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)


def args_of(ref, layers=None):
    """inference/config.json → the ModelArgs fields the vision code reads"""
    import json
    with open(os.path.join(ref, "inference", "config.json")) as f:
        c = json.load(f)
    if layers is not None:
        c["vision_n_layers"] = layers
    c.setdefault("vision_max_wh_ratio", None)
    a = SimpleNamespace(**c)
    a.vision_enabled = a.vision_n_layers > 0
    return a


# ---------------------------------------------------------------------------------------------------------- official
def load_vision_state(path):
    """vision.*, aligner.*, image_* tensors from a checkpoint folder (its index) or one .safetensors file"""
    import json
    from safetensors import safe_open
    if os.path.isdir(path):
        idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        files = {}
        for k, f in idx.items():
            if k.startswith(VISION_KEYS):
                files.setdefault(f, []).append(k)
        todo = [(os.path.join(path, f), ks) for f, ks in sorted(files.items())]
    else:
        todo = [(path, None)]
    sd = {}
    for f, ks in todo:
        with safe_open(f, framework="pt", device="cpu") as h:
            for k in ks or [k for k in h.keys() if k.startswith(VISION_KEYS)]:
                sd[k] = h.get_tensor(k)
    if not any(k.startswith("vision.") for k in sd):
        raise SystemExit(f"{path}: no vision.* tensors")
    return sd


class Official:
    """The reference's ViT + Aligner (+ the span delimiters) with stage taps. dtype bf16: as served (default dtype
    bf16 when built, so the linears are bf16; RMSNorm weights fp32); fp32: every parameter upcast."""

    def __init__(self, args, sd, device="cpu", dtype=BF):
        import vision
        prev = torch.get_default_dtype()
        torch.set_default_dtype(BF)
        try:
            with torch.device(device):
                self.vit, self.aligner = vision.ViT(args), vision.Aligner(args)
        finally:
            torch.set_default_dtype(prev)
        self.vit.load_state_dict({k[7:]: v for k, v in sd.items() if k.startswith("vision.")}, strict=True)
        self.aligner.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("aligner.")}, strict=True)
        if dtype == torch.float32:
            self.vit.float(), self.aligner.float()
        self.vit.eval(), self.aligner.eval()
        self.delim = {k: sd[k].to(device, dtype) for k in ("image_start", "image_newline", "image_end")}
        self.device, self.dtype = device, dtype

    @contextlib.contextmanager
    def _on(self, attn):
        """the default device (the reference makes its rope tables there: generate.py's cuda) and the SDPA form"""
        import vision
        assert attn in ("math", "fused"), attn
        vision.get_vision_cos_sin.cache_clear()
        prev, prev_f = torch.get_default_device(), vision.F
        torch.set_default_device(self.device)
        if attn == "fused":
            vision.F = _FusedF()
        try:
            yield vision
        finally:
            vision.F = prev_f
            torch.set_default_device(prev)
            vision.get_vision_cos_sin.cache_clear()

    def merge(self, a, n_h, n_w):
        """model.py merge_image_embeddings's span: the aligner rows between the stored delimiters"""
        from image_processor import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START, image_token_types
        r = self.aligner.downsample_ratio
        types = image_token_types(math.ceil(n_h / r), math.ceil(n_w / r)).to(a.device)
        span = torch.zeros(types.numel(), a.shape[1], dtype=a.dtype, device=a.device)
        span[types == IMAGE_START] = self.delim["image_start"].to(a.dtype)
        span[types == IMAGE_END] = self.delim["image_end"].to(a.dtype)
        span[types == IMAGE_NEW_LINE] = self.delim["image_newline"].to(a.dtype)
        span[types == IMAGE] = a
        return span

    @torch.inference_mode()
    def run(self, patches, n_h, n_w, attn="math"):
        """patches bf16 [P, 3, 14, 14] (load_image) → taps {embed, block<i>, norm, aligner, span}"""
        taps, hs = {}, []
        hs.append(self.vit.patch_embed.register_forward_hook(lambda m, i, o: taps.__setitem__("embed", o.clone())))
        for b, blk in enumerate(self.vit.blocks):
            hs.append(blk.register_forward_hook(lambda m, i, o, b=b: taps.__setitem__(f"block{b}", o.clone())))
        hs.append(self.vit.norm.register_forward_hook(lambda m, i, o: taps.__setitem__("norm", o.clone())))
        try:
            with self._on(attn):
                x = patches.to(self.device, self.dtype)
                a = self.aligner(self.vit(x, n_h, n_w), n_h, n_w)
        finally:
            for h in hs:
                h.remove()
        taps["aligner"] = a
        taps["span"] = self.merge(a, n_h, n_w)
        return taps

    @torch.inference_mode()
    def local(self, patches, taps, n_h, n_w):
        """every stage on the given taps of the stage before it (the engine's own rows, upcast exactly for fp32):
        embed from the patches, block<i> from block<i-1> (block0 from embed), norm from the last block, aligner from
        norm, span from aligner (the placement only) → {stage: this form's output}"""
        y = lambda k: taps[k].to(self.device, self.dtype)  # noqa: E731
        out = {}
        with self._on("math") as vision:
            out["embed"] = self.vit.patch_embed(patches.to(self.device, self.dtype))
            cos, sin = vision.get_vision_cos_sin(n_h, n_w, self.vit.rope_dim, self.vit.rope_theta)
            for b, blk in enumerate(self.vit.blocks):
                out[f"block{b}"] = blk(y(f"block{b - 1}" if b else "embed"), cos, sin)
            out["norm"] = self.vit.norm(y(f"block{len(self.vit.blocks) - 1}"))
            out["aligner"] = self.aligner(y("norm"), n_h, n_w)
        out["span"] = self.merge(y("aligner"), n_h, n_w)
        return out


def _sdpa_fused(q, k, v, *a, **kw):
    """the reference's SDPA call (q, k, v [heads, n, 64]) on 4D views [1, heads, n, 64] under PyTorch's fused kernels:
    flash first, else memory-efficient (the 3D call as written goes to MATH). The kernel that ran: FUSED_USED."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    key, err = (q.device.type, q.dtype), None
    for name, b in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
        if FUSED_USED.get(key, name) != name:  # (once one ran for this device and dtype, only that one)
            continue
        try:
            with sdpa_kernel(b):
                o = F.scaled_dot_product_attention(q[None], k[None], v[None], *a, **kw)[0]
        except RuntimeError as x:
            err = x
            continue
        FUSED_USED[key] = name
        return o
    raise RuntimeError(f"no fused SDPA kernel for {q.dtype} on {q.device}: {str(err).splitlines()[0] if err else '-'}")


FUSED_USED = {}


class _FusedF:
    """torch.nn.functional for vision.py with the SDPA call on the fused kernels (Official._on("fused"))"""
    scaled_dot_product_attention = staticmethod(_sdpa_fused)

    def __getattr__(self, n):
        return getattr(F, n)


def math_sdp_note():
    """PyTorch's switch for reduced-precision sums in the MATH SDPA kernel (the call as written), if it has one"""
    f = getattr(torch.backends.cuda, "fp16_bf16_reduction_math_sdp_allowed", None)
    return f"torch {torch.__version__} · math sdp fp16/bf16 reduction allowed {f() if f else 'n/a'}"


# ------------------------------------------------------------------------------------------------------------ gates
def stage_gate(eng, loc16, loc32, names):
    """kernel correctness, stage by stage, nothing carried in: every stage's input is the engine's own previous tap
    (Official.local). Pass: the engine's rms error against the fp32 op ≤ BF16_MARGIN × the served bf16 op's, both on
    that input; span: bitwise the official placement of the engine's aligner rows and the stored delimiters.
    → [(stage, engine err, served err, bitwise share vs served, ok)] (errors None for span)"""
    rows = []
    for k in names:
        e16 = eng[k].to(BF).cpu()
        same = (e16.view(torch.int16) == loc16[k].to(BF).cpu().view(torch.int16))
        if k == "span":
            rows.append((k, None, None, float(same.float().mean()), bool(same.all())))
            continue
        er, sr = rel(eng[k], loc32[k])[1], rel(loc16[k], loc32[k])[1]
        rows.append((k, er, sr, float(same.float().mean()), er <= BF16_MARGIN * sr))
    return rows


def end_gate(eng, truth, served):
    """the divergence carried to the end output (the span rows the language model takes): the engine's rms error
    against the fp32 forward ≤ BF16_MARGIN × the official bf16 forward's as written (its 3D SDPA call) — the one bar;
    other served forms (the fused SDPA) are diagnostics, never the bar → (engine err, served err, bar, ok)"""
    er, sr = rel(eng, truth)[1], rel(served, truth)[1]
    bar = BF16_MARGIN * sr
    return er, sr, bar, er <= bar


# --------------------------------------------------------------------------------------------------------------- emu
def pixel_table():
    """tower.h pixel_table: bf16((v / 255 − 0.5) / 0.5), fp32 ops each rounded"""
    v = np.arange(256, dtype=np.float32)
    x = (v / np.float32(255)).astype(np.float32)
    x = ((x - np.float32(0.5)) / np.float32(0.5)).astype(np.float32)
    return torch.from_numpy(x).to(BF)


def emu_pixels(img):
    """uint8 [H][W][3] → bf16 [P][640] (tower.h pixels: (c, py, px) features, bias column 588)"""
    img = torch.from_numpy(np.array(img, dtype=np.uint8))
    H, W, _ = img.shape
    nh, nw = H // 14, W // 14
    t = pixel_table()[img.long()]  # [H][W][3] bf16
    p = t.view(nh, 14, nw, 14, 3).permute(0, 2, 4, 1, 3).reshape(nh * nw, 588)
    x = torch.zeros(nh * nw, 640, dtype=BF)
    x[:, :588] = p
    x[:, 588] = 1.0
    return x


class Emu:
    """The engine's forward (vision.cc encode) in torch with the kernels' formulas; fp32=True: no bf16 rounding"""

    def __init__(self, args, sd, fp32=False):
        self.fp32 = fp32
        self.dt = torch.float32 if fp32 else BF
        self.L = args.vision_n_layers
        g = lambda k: sd[k].float()  # noqa: E731
        self.sd = sd

        def ext(w, b, kp):  # the bias column: [n][kp], bias at column k
            n, k = w.shape
            out = torch.zeros(n, kp)
            out[:, :k], out[:, k] = w.float(), b.float()
            return out
        self.patch = ext(sd["vision.patch_embed.proj.weight"], sd["vision.patch_embed.proj.bias"], 640)
        self.blocks = []
        for i in range(self.L):
            p = f"vision.blocks.{i}."
            self.blocks.append(dict(
                qkv=ext(g(p + "attn.wqkv.weight"), g(p + "attn.wqkv.bias"), 1088),
                o=ext(g(p + "attn.wo.weight"), g(p + "attn.wo.bias"), 1088),
                w1=g(p + "mlp.w1.weight"), w2=g(p + "mlp.w2.weight"),
                n1=g(p + "norm1.weight"), n2=g(p + "norm2.weight")))
        self.norm = g("vision.norm.weight")
        self.aw1 = ext(g("aligner.w1.weight"), g("aligner.w1.bias"), 9280)
        self.aw2 = ext(g("aligner.w2.weight"), g("aligner.w2.bias"), 5184)
        self.delim = {k: sd[k].float() for k in ("image_start", "image_newline", "image_end")}
        j = torch.arange(16, dtype=torch.float32)
        self.inv = 1.0 / torch.pow(torch.tensor(10000.0), j * 2 / 32)  # (the GPU's powf on the engine: 1 ulp aside)

    def r(self, x):  # a kernel's output rounding
        return x if self.fp32 else x.to(BF).float()

    def lin(self, x, w):
        return self.r(x.float() @ w.t())

    def rms(self, r, w, ld):
        y = w * (r * torch.rsqrt((r * r).sum(-1, keepdim=True) / 1024 + 1e-6))
        y = self.r(y)
        if ld > 1024:
            y = torch.cat([y, torch.zeros(y.shape[0], ld - 1024)], 1)
            y[:, 1024] = 1.0
        return y

    def rope(self, qkv, nh, nw):
        P = qkv.shape[0]
        ph = (torch.arange(P) // nw).float()
        pw = (torch.arange(P) % nw).float()
        f = torch.cat([ph[:, None] * self.inv, pw[:, None] * self.inv], 1)  # [P][32]: pair i's angle
        c, s = f.cos()[:, None, :], f.sin()[:, None, :]
        out = qkv.clone()
        for part in (0, 1):
            x = qkv[:, part * 1024:(part + 1) * 1024].view(P, 16, 64)
            e, o = x[..., :32], x[..., 32:]
            y = torch.cat([e * c - o * s, o * c + e * s], -1)
            out[:, part * 1024:(part + 1) * 1024] = self.r(y.reshape(P, 1024))
        return out

    def attn(self, qkv):
        P = qkv.shape[0]
        q, k, v = (qkv[:, i * 1024:(i + 1) * 1024].view(P, 16, 64).transpose(0, 1) for i in range(3))
        a = torch.softmax((q @ k.transpose(1, 2)) / 8.0, -1)
        o = self.r((a @ v).transpose(0, 1).reshape(P, 1024))
        return torch.cat([o, torch.zeros(P, 64)], 1).index_fill_(1, torch.tensor([1024]), 1.0)

    def unfold(self, n, nh, nw):
        nlh, nlw = -(-nh // 3), -(-nw // 3)
        L = nlh * nlw
        u = torch.zeros(L, 9280)
        q = torch.arange(9216)
        c, k = q // 9, q % 9
        for l in range(L):
            bh, bw = divmod(l, nlw)
            y, x = 3 * bh + k // 3, 3 * bw + k % 3
            ok = (y < nh) & (x < nw)
            u[l, q[ok]] = n[(y[ok] * nw + x[ok]), c[ok]]
        u[:, 9216] = 1.0
        return u

    @torch.inference_mode()
    def run(self, img):
        """img uint8 [H][W][3] (media.padded_image) → the taps vision.cc writes"""
        H, W, _ = np.asarray(img).shape
        nh, nw = H // 14, W // 14
        taps = {}
        x = emu_pixels(img).float()
        R = self.lin(x, self.patch)
        taps["embed"] = R
        N = self.rms(R, self.blocks[0]["n1"], 1088)
        for i, b in enumerate(self.blocks):
            q = self.rope(self.lin(N, b["qkv"]), nh, nw)
            R = self.r(R + self.lin(self.attn(q), b["o"]))
            N = self.rms(R, b["n2"], 1024)
            gu = self.lin(N, b["w1"])
            g, u = gu[:, :2816], gu[:, 2816:]
            h = self.r(self.r(g / (1 + torch.exp(-g))) * u)
            R = self.r(R + self.lin(h, b["w2"]))
            taps[f"block{i}"] = R
            N = self.rms(R, self.blocks[i + 1]["n1"], 1088) if i + 1 < self.L else self.rms(R, self.norm, 1024)
        taps["norm"] = N
        y1 = self.lin(self.unfold(N, nh, nw), self.aw1)
        gl = self.r((y1 * 0.5) * (1 + torch.erf(y1 * 0.70710678118654752440)))
        a = self.lin(torch.cat([gl, torch.zeros(gl.shape[0], 64)], 1).index_fill_(1, torch.tensor([5120]), 1.0), self.aw2)
        taps["aligner"] = a
        nlh, nlw = -(-nh // 3), -(-nw // 3)
        rows = [self.delim["image_start"]]
        for i in range(nlh):
            rows += [a[i * nlw + j] for j in range(nlw)] + [self.delim["image_newline"]]
        rows.append(self.delim["image_end"])
        taps["span"] = torch.stack(rows)
        return taps


# ----------------------------------------------------------------------------------------------------------- compare
def rel(a, b):
    """max |a − b| / max |b| and the relative RMS (fp32)"""
    a, b = a.float().cpu(), b.float().cpu()
    d = (a - b).abs()
    return float(d.max() / b.abs().max().clamp_min(1e-30)), float(d.pow(2).mean().sqrt() / b.pow(2).mean().sqrt())


def synthetic(w, h, mode="RGB", seed=0):
    """a deterministic picture: gradients, a few shapes and text (PNG bytes)"""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    arr = np.stack([(x * 255 // max(w - 1, 1)), (y * 255 // max(h - 1, 1)), ((x + y) * 7) % 256], -1).astype(np.uint8)
    im = Image.fromarray(arr, "RGB")
    d = ImageDraw.Draw(im)
    for _ in range(6):
        x0, y0 = int(rng.integers(0, max(w - 1, 1))), int(rng.integers(0, max(h - 1, 1)))
        d.rectangle([x0, y0, x0 + w // 5, y0 + h // 7], fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
    d.text((w // 10, h // 2), "DSV4.1 vision 4719", fill=(255, 255, 255))
    if mode == "RGBA":
        im = im.convert("RGBA")
        a = np.asarray(im).copy()
        a[..., 3] = (x * 255 // max(w - 1, 1)).astype(np.uint8)
        im = Image.fromarray(a, "RGBA")
    elif mode == "P":
        im = im.convert("P")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def random_state(args, seed=0):
    """random bf16 weights of the real widths (vision_n_layers of args), the checkpoint's names"""
    g = torch.Generator().manual_seed(seed)
    D, I, O = args.vision_dim, args.vision_inter_dim, args.dim
    r = lambda *s, sc=0.02: (torch.randn(*s, generator=g) * sc).to(BF)  # noqa: E731
    sd = {"vision.patch_embed.proj.weight": r(D, 588, sc=0.05), "vision.patch_embed.proj.bias": r(D),
          "vision.norm.weight": (1 + r(D, sc=0.1).float()).to(BF),
          "aligner.w1.weight": r(O, 9 * D, sc=0.01), "aligner.w1.bias": r(O),
          "aligner.w2.weight": r(O, O, sc=0.02), "aligner.w2.bias": r(O),
          "image_start": r(O, sc=1.0), "image_newline": r(O, sc=1.0), "image_end": r(O, sc=1.0)}
    for i in range(args.vision_n_layers):
        p = f"vision.blocks.{i}."
        sd.update({p + "attn.wqkv.weight": r(3 * D, D, sc=0.05), p + "attn.wqkv.bias": r(3 * D, sc=0.1),
                   p + "attn.wo.weight": r(D, D), p + "attn.wo.bias": r(D),
                   p + "mlp.w1.weight": r(2 * I, D, sc=0.05), p + "mlp.w2.weight": r(D, I),
                   p + "norm1.weight": (1 + r(D, sc=0.1).float()).to(BF),
                   p + "norm2.weight": (1 + r(D, sc=0.1).float()).to(BF)})
    return sd


def cpu_check(ref):
    use_ref(ref)
    import image_processor as ip
    import media
    ok = True
    args = args_of(ref)
    cfg = media.Cfg.load(os.path.join(ref, "inference"))
    assert (cfg.patch_size, cfg.downsample_ratio, cfg.max_n_token, cfg.min_pixels, cfg.max_wh_ratio) == (
        args.vision_patch_size, args.vision_downsample_ratio, args.vision_max_n_token, args.vision_min_pixels,
        args.vision_max_wh_ratio), cfg
    cfg_hf = media.Cfg.load(ref)  # the HF config.json's vision_config gives the same settings
    ok &= cfg_hf == cfg
    print(f"[cpu] config: {cfg} · HF vision_config {'same' if cfg_hf == cfg else 'DIFFERS ' + str(cfg_hf)}")

    # 1a. the plan over sizes
    sizes = [(w, h) for w in range(1, 6200, 41) for h in range(1, 6200, 43)]
    sizes += [(1, 1), (1, 20000), (20000, 1), (14, 14), (544, 544), (543, 545), (3, 9000), (9000, 3), (40000, 39)]
    sizes += [(w, 39) for w in range(30000, 40000, 997)] + [(39, h) for h in range(30000, 40000, 997)]
    bad, maxp, maxr, argp = 0, 0, 0, None
    for w, h in sizes:
        a = ip.plan_image_grid(w, h, args)
        b = media.plan_image_grid(w, h, cfg)
        if a != b:
            bad += 1
            continue
        nlh, nlw, bh, bw = a
        P = (bh // 14) * (bw // 14)
        R = media.num_image_tokens(nlh, nlw)
        if (math.ceil(bh // 14 / 3), math.ceil(bw // 14 / 3)) != (nlh, nlw):
            bad += 1
        if P > maxp:
            maxp, argp = P, (w, h, bh, bw)
        maxr = max(maxr, R)
    ok &= bad == 0 and maxp <= 9216 and maxr <= 1024
    print(f"[cpu] plan: {len(sizes)} sizes · {bad} differ from image_processor.plan_image_grid · largest grid {maxp} "
          f"patches ({argp[0]}x{argp[1]} → {argp[3]}x{argp[2]} px) · most span rows {maxr} · "
          f"{'OK' if bad == 0 and maxp <= 9216 and maxr <= 1024 else 'FAIL'}")

    # 1b. the padded pixels → patches, bitwise = load_image
    pics = [("800x600", synthetic(800, 600)), ("600x800 RGBA", synthetic(600, 800, "RGBA", 1)),
            ("333x222 P", synthetic(333, 222, "P", 2)), ("1920x1080", synthetic(1920, 1080, seed=3)),
            ("4000x90", synthetic(4000, 90, seed=4)), ("60x3000", synthetic(60, 3000, seed=5)),
            ("20x20", synthetic(20, 20, seed=6)), ("2880x2880", synthetic(2880, 2880, seed=7))]
    for name, data in pics:
        patches, nvh, nvw, nlh, nlw = ip.load_image({"data": data}, args)
        it = media.image(data, cfg)
        mine = emu_pixels(it.img)[:, :588]
        same = (it.grid == (nvh, nvw, nlh, nlw) and torch.equal(mine.view(torch.int16),
                                                                patches.reshape(patches.shape[0], -1).view(torch.int16))
                and it.types() == ip.image_token_types(nlh, nlw).tolist())
        ok &= same
        print(f"[cpu] pixels {name}: grid {nvh}x{nvw} patches → {nlh}x{nlw} ({it.tokens} span rows) · patches "
              f"{'bitwise' if same else 'DIFFER'}")

    # 1c. the prompt expansion = prepare_vl_inputs
    class Tok:
        unk_token_id = 0

        def convert_tokens_to_ids(self, t):
            return None

        def encode(self, ids):
            return list(ids)
    datas = [pics[0][1], pics[2][1], pics[4][1]]
    ids = [5, 6, 129264, 7, 129264, 129264, 8]
    t0, ty0, ims = ip.prepare_vl_inputs(ids, [{"data": d} for d in datas], Tok(), args)
    items = [media.image(d, cfg) for d in datas]
    t1, spans = media.expand_prompt(ids, items)
    ty1 = [media.TEXT] * len(t1)
    for sp in spans:
        ty1[sp.row:sp.row + sp.n] = items[sp.item].types()
    same = t0 == t1 and ty0 == ty1 and [s.row for s in spans] == [im.start for im in ims]
    ok &= same
    print(f"[cpu] expand: {len(t1)} ids, spans at {[s.row for s in spans]} · = prepare_vl_inputs "
          f"{'yes' if same else 'NO'}")

    # 2. the engine's layout (emu) vs the reference's modules: 2 blocks, random weights, a 7 × 10 grid
    torch.manual_seed(0)
    a2 = args_of(ref, layers=2)
    sd = random_state(a2)
    img = (torch.rand(7 * 14, 10 * 14, 3) * 255).to(torch.uint8).numpy()
    patches = emu_pixels(img)[:, :588].reshape(-1, 3, 14, 14)
    o32, o16 = Official(a2, sd, "cpu", torch.float32), Official(a2, sd, "cpu", BF)
    off32, off16 = o32.run(patches, 7, 10), o16.run(patches, 7, 10)
    emu32, emu16 = Emu(a2, sd, fp32=True).run(img), Emu(a2, sd).run(img)
    good32, p32 = True, []
    for k in TAPS_SHORT:
        mx, rr = rel(emu32[k], off32[k])
        good32 &= mx <= 1e-5
        p32.append(f"{k} {mx:.1e}")
    ok &= good32
    print("[cpu] layout fp32 (emu vs official, max rel): " + " · ".join(p32) + f" · {'OK' if good32 else 'FAIL'} (≤ 1e-5)")
    # the GPU gate's two rules with the emu as the engine
    rows = stage_gate(emu16, o16.local(patches, emu16, 7, 10), o32.local(patches, emu16, 7, 10), TAPS_SHORT)
    good16 = all(r[4] for r in rows)
    fused = ""
    try:
        sp = o16.run(patches, 7, 10, attn="fused")["span"]
        fused = f" · diagnostic: official fused ({FUSED_USED[('cpu', BF)]}) {rel(sp, off32['span'])[1]:.1e}"
    except RuntimeError as x:
        fused = f" · diagnostic: fused SDPA {x}"
    er, sr, bar, good_end = end_gate(emu16["span"], off32["span"], off16["span"])
    ok &= good16 and good_end
    print("[cpu] bf16 stage kernels (emu / official bf16 on the emu's own input, rms rel vs fp32): " +
          " · ".join(f"{k} {e:.1e}/{s:.1e}" if e is not None else f"{k} bitwise {b * 100:.0f} %" for k, e, s, b, _ in rows) +
          f" · {'OK' if good16 else 'FAIL'} (≤ {BF16_MARGIN}×; span bitwise)")
    print(f"[cpu] bf16 end (span) rms rel vs fp32: emu {er:.1e} · official as written {sr:.1e} · "
          f"{'OK' if good_end else 'FAIL'} (≤ {bar:.1e}){fused}")
    print(f"[cpu] {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cpu"])
    ap.add_argument("--ref", default=REF_DEFAULT, required=REF_DEFAULT is None,
                    help="the checkpoint folder with inference/ and encoding/ (or $DSV41_REF)")
    a = ap.parse_args()
    sys.exit(0 if cpu_check(a.ref) else 1)
