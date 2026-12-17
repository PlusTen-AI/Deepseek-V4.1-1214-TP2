# SPDX-License-Identifier: Apache-2.0
# Portions: Copyright (c) 2023 DeepSeek (MIT) — the image preprocessing below is a port of the model maker's
# inference/image_processor.py (HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa); see NOTICE.
"""Image input (OpenAI `image_url` / `image` parts) → the vision tower's padded pixels, and the expansion of the
prompt's image placeholders. A port of the model maker's processor, image_processor.py @1589ebaa:

- plan (plan_image_grid, safe_resize, solve_resize_ratio, llm_grid): from the picture's width × height only — below
  vision_min_pixels (544²) scaled up (int(), aspect kept), sizes rounded up to the 14-px patch, then shrunk (aspect
  kept) until the span fits vision_max_n_token (1024) rows; n_vit = size / 14, n_llm = ⌈n_vit / 3⌉ (the aligner's 3 × 3
  cells).
- pixels (load_image): PIL opens the bytes, .convert("RGB") (the first frame, no EXIF transpose, alpha dropped), then
  ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127)) — scaled to fit (PIL's default resampling), centred on
  grey; a max_wh_ratio checkpoint (None in 1214) resizes very wide pictures instead. Held as uint8 [best_h][best_w][3]:
  the engine makes load_image's bf16((v / 255 − 0.5) / 0.5) patches from these bytes (kernels/vision/tower.h pixels),
  the same values.
- prompt (prepare_vl_inputs, image_token_types): the encoder writes one <｜deepseek_image｜> (image_token_id 129264)
  for each image part (encoding.py); each becomes the image's span, R = n_llm_h · (n_llm_w + 1) + 2 rows, all carrying
  129264: [IMAGE_START] + ([IMAGE] × n_llm_w + [IMAGE_NEW_LINE]) × n_llm_h + [IMAGE_END]. Every span row takes the
  tower's row (vision_encode's output: the aligner rows and the learned delimiters, model.py merge_image_embeddings) —
  the engine's given rows are exactly model.py's image_mask (token_types ≥ 0): bias_vl routing, dead to Engram.

Limits: an image is at most 1024 span rows by construction (the processor shrinks it); the request's cap is
server.max_media_tokens (server/model.py MAX_MEDIA_TOKENS), refused (HTTP 400) from the pictures' headers before any is
decoded. Media: data: URLs and http(s) URLs of public addresses (the common server/mediaurl.py: server.fetch_urls). The
server calls `Media.items` in its media threads (app.py), off the event loop; `feed` runs on the scheduler thread before
each prefill chunk."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import struct
from dataclasses import dataclass

import mediaurl  # (the common server's: server.fetch_urls and its guards)

IMAGE_TOKEN_ID = 129264     # <｜deepseek_image｜>: the placeholder and every span row's id (config image_token_id)
IMAGE_BYTES = 64 << 20      # an encoded picture at most
FETCH_TIMEOUT = 30.0        # seconds, connect to last byte (image_processor.load_image_bytes: urlopen timeout 30)
WORKERS = 4                 # pictures of one request decoded at once
TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = -1, 0, 1, 2, 3  # image_processor.py token types


class MediaError(ValueError):
    """Media the server refuses: HTTP 400."""


@dataclass(frozen=True)
class Cfg:
    """The checkpoint's vision settings (config.json vision_config; inference/config.json's vision_* names)."""
    patch_size: int = 14
    downsample_ratio: int = 3
    max_n_token: int = 1024
    min_pixels: int = 544 * 544
    max_wh_ratio: int | None = None

    @classmethod
    def load(cls, model_dir):
        p = os.path.join(model_dir, "config.json") if model_dir else ""
        if not p or not os.path.exists(p):
            return cls()
        with open(p, encoding="utf-8") as f:
            c = json.load(f)
        vc = c.get("vision_config")
        if vc:  # the HF config
            return cls(vc.get("patch_size", 14), vc.get("downsample_ratio", 3), vc.get("max_image_tokens", 1024),
                       vc.get("min_pixels", 544 * 544), vc.get("max_wh_ratio"))
        return cls(c.get("vision_patch_size", 14), c.get("vision_downsample_ratio", 3),  # inference/config.json
                   c.get("vision_max_n_token", 1024), c.get("vision_min_pixels", 544 * 544),
                   c.get("vision_max_wh_ratio"))


# ------------------------------------------------------------------------------- plan (image_processor.py:35-112)
def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height, best_width, patch_size, downsample_ratio):
    return (math.ceil((best_height // patch_size) / downsample_ratio),
            math.ceil((best_width // patch_size) / downsample_ratio))


def solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:  # very tall: collapse to a single column
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # very wide: collapse to a single row
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch_size) * patch_size, math.floor(width * beta / patch_size) * patch_size


def safe_resize(height, width, best_height, best_width, patch_size, downsample_ratio, max_n_token):
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:  # (the reference asserts it)
            raise MediaError(f"image {width}x{height}: no size fits {max_n_token} image tokens")
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, cfg: Cfg):
    """(n_llm_h, n_llm_w, best_height, best_width) of a width × height picture (a pure function of its arguments)"""
    p = cfg.patch_size
    if cfg.max_wh_ratio is not None and width > height * cfg.max_wh_ratio:
        width = height * cfg.max_wh_ratio
    if 0 < width * height < cfg.min_pixels:
        ratio = (cfg.min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    return safe_resize(height, width, best_height, best_width, p, cfg.downsample_ratio, cfg.max_n_token)


def image_token_types(n_llm_h: int, n_llm_w: int) -> list:
    return [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]


# ------------------------------------------------------------------------------ pixels (image_processor.py:115-129)
def header_size(data: bytes) -> tuple:
    """(width, height) from the header (PIL opens it without decoding)."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as pil:
            return pil.size
    except Exception as e:  # PIL raises many kinds (UnidentifiedImageError, OSError, DecompressionBombError, ...)
        raise MediaError(f"image decoding: {e}") from None


def padded_image(data: bytes, cfg: Cfg):
    """Encoded bytes → (uint8 numpy [best_h][best_w][3], (n_vit_h, n_vit_w, n_llm_h, n_llm_w)): load_image before its
    float conversion."""
    import numpy as np
    from PIL import Image, ImageOps
    try:
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
    except Exception as e:
        raise MediaError(f"image decoding: {e}") from None
    p = cfg.patch_size
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, cfg)
    if cfg.max_wh_ratio is not None and image.width >= cfg.max_wh_ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    arr = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    if arr.shape != (best_height, best_width, 3):
        raise MediaError(f"image: padded to {arr.shape}, expected ({best_height}, {best_width}, 3)")
    return arr, (best_height // p, best_width // p, n_llm_h, n_llm_w)


# --------------------------------------------------------------------------------------------------------- fetch
def fetch(url: str, cap: int = IMAGE_BYTES, timeout: float = FETCH_TIMEOUT) -> bytes:
    """data: (base64 or percent-encoded) or http(s) — the common fetch (server/mediaurl.py: server.fetch_urls, public
    addresses only, redirects checked, a deadline from connect to last byte) with this size cap."""
    return mediaurl.get(url, cap, timeout, "image", "dsv41-plus", MediaError)


# ----------------------------------------------------------------------------------------------------------- API
@dataclass
class Item:
    """One image part, preprocessed."""
    img: object             # uint8 [n_vit_h·14][n_vit_w·14][3] numpy; None once its rows are fed (the frame's rule)
    grid: tuple             # (n_vit_h, n_vit_w, n_llm_h, n_llm_w)
    digest: str             # sha256 over the padded picture's size and bytes (they fix the tower's rows)

    @property
    def tokens(self) -> int:
        return num_image_tokens(self.grid[2], self.grid[3])

    def types(self) -> list:
        return image_token_types(self.grid[2], self.grid[3])

    def pixels(self):
        """vision_encode's uint8 [H][W][3] cpu tensor"""
        import torch
        if self.img is None:
            raise RuntimeError("media: a picture's pixels were let go before all its rows were fed")
        return torch.from_numpy(self.img)


@dataclass
class Span:
    """A picture's run of rows in the expanded prompt (its whole span: delimiters and image rows)."""
    item: int               # item index
    group: int              # always 0 (stills)
    row: int                # first prompt position of the run
    n: int                  # n_llm_h · (n_llm_w + 1) + 2


def _url(part) -> str:
    """The URL of an image part: {"image_url": {"url"}} / {"image_url": "…"} / {"image": …} / {"url": …} /
    {"source": {"data"}} (encoding.py _extract_image's shapes)"""
    t = part.get("type")
    src = part.get(t) or part.get("image_url") or part.get("url")
    if src is None and isinstance(part.get("source"), dict):
        s = part["source"]
        if s.get("data") is not None:
            return f"data:{s.get('media_type', 'image/png')};base64,{s['data']}"
        src = s.get("url")
    url = src.get("url") if isinstance(src, dict) else src
    if not isinstance(url, str) or not url:
        raise MediaError(f"a {t} part needs a url")
    return url


def image(data: bytes, cfg: Cfg) -> Item:
    """Encoded bytes → Item."""
    arr, grid = padded_image(data, cfg)
    h = hashlib.sha256(b"dsv41-image")
    h.update(struct.pack("<2q", *arr.shape[:2]))
    h.update(memoryview(arr).cast("B"))
    return Item(arr, grid, h.hexdigest())


def expand_prompt(ids, items):
    """Rendered ids (one IMAGE_TOKEN_ID a picture, in order) → (expanded ids, spans): each placeholder becomes its
    picture's span of IMAGE_TOKEN_ID rows (prepare_vl_inputs)."""
    out, spans, k = [], [], 0
    for tok in ids:
        if tok != IMAGE_TOKEN_ID:
            out.append(tok)
            continue
        if k >= len(items):
            raise MediaError("the prompt has more <｜deepseek_image｜> placeholders than image parts")
        n = items[k].tokens
        spans.append(Span(k, 0, len(out), n))
        out.extend([IMAGE_TOKEN_ID] * n)
        k += 1
    if k != len(items):
        raise MediaError(f"found {k} image placeholders but got {len(items)} images")
    return out, spans


class Media:
    def __init__(self, model_dir: str, workers: int = WORKERS):
        self.cfg = Cfg.load(model_dir)
        if self.cfg.patch_size != 14 or self.cfg.downsample_ratio != 3:
            raise MediaError(f"vision_config: patch {self.cfg.patch_size}, downsample {self.cfg.downsample_ratio} "
                             "(this engine's tower: 14, 3)")
        self.workers = workers

    def _map(self, fn, xs):
        if len(xs) <= 1:
            return [fn(x) for x in xs]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(self.workers, len(xs))) as ex:
            return list(ex.map(fn, xs))

    def tokens(self, width: int, height: int) -> int:
        n_llm_h, n_llm_w, _, _ = plan_image_grid(width, height, self.cfg)
        return num_image_tokens(n_llm_h, n_llm_w)

    def items(self, parts, max_tokens=0) -> list:
        """Image parts in authored order → one Item each: all fetched, their headers read against the request's cap
        (max_tokens: server.max_media_tokens, 0 = none — chat.media_items) before any is decoded."""
        datas = self._map(fetch, [_url(p) for p in parts])
        n = sum(self.tokens(*header_size(d)) for d in datas)
        if max_tokens and n > max_tokens:
            raise MediaError(f"the request's {len(datas)} images are {n} image tokens in all; this server takes at most "
                             f"{max_tokens} a request (server.max_media_tokens)")
        return self._map(lambda d: image(d, self.cfg), datas)

    def expand(self, ids, items, encode=None):
        return expand_prompt(ids, items)


# ---- the engine side: a request's pictures through the prefill chunks ----------------------------------------------
class Plan:
    """A request's preprocessed pictures and where their span rows sit in the expanded prompt (expand()'s spans)."""

    def __init__(self, items, spans):
        self.items, self.spans = items, spans


_HELD = [None]  # digest of the picture whose span rows the engine holds (its one output buffer, all requests)


def feed(eng, plan, c0, c1):
    """Before the prefill step of prompt rows [c0, c1): each picture the chunk needs is encoded once — vision_encode
    through the link (every rank gets the pixels in the call and runs the replicated tower: out = bf16 [R, 5120] on
    every rank, the same bits) —, its rows go to the staging rows in prompt order (vision_stage, every rank) and the step
    takes them in place of the token embeddings (set_input_embeds, every rank: these rows are model.py's image_mask —
    bias_vl routing, no Engram). The scheduler lets go of a picture's pixels after the chunk with its last row
    (scheduler._media_fed); its digest and grid stay (prefix reuse: scheduler._media_rows).
    Engine binding (engine/tests/bind/engine.cpp): vision_encode(uint8 [H, W, 3] cpu tensor), vision_stage(r0, n, d0),
    set_input_embeds(rows)."""
    rows = []
    for sp in plan.spans:
        lo, hi = max(c0, sp.row), min(c1, sp.row + sp.n)
        if lo >= hi:
            continue
        it = plan.items[sp.item]
        if _HELD[0] != it.digest:  # a picture running across a chunk boundary (or sent twice) is encoded once
            _HELD[0] = None
            eng.vision_encode(it.pixels())
            _HELD[0] = it.digest
        eng.vision_stage(lo - sp.row, hi - lo, len(rows))
        rows += range(lo - c0, hi - c0)
    if rows:
        eng.set_input_embeds(rows)
