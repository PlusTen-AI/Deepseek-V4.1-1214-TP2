#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for DeepSeek-V4.1-Flash-1214 on the per-expert 2.8 EXL3 pack
(the pack's tensor layout) + the Engram of the original shards 47 / 48. Stdlib only.

  python3 tools/tensor_table.py <pack dir> <out.tsv> [--world 2] [--engram <dir with shards 47 / 48>] [--moe ep|tp]
  python3 tools/tensor_table.py --synth <orig headers.json> <orig config.json> <plan.json> <out.tsv> [--world 2]
         (before the pack exists: the pack's tensors from the original checkpoint's headers and the plan's widths, as
          finish.py writes them — names, dtypes, shapes, rules exact; files / offsets those finish.py would use, the
          offsets relative to an unknown header: the column says -1)
  either: [--engram-layout <out.json>]   the Engram's bucket layout (primes, offsets) and each rank's row ranges

The pack's files: model.safetensors.index.json's weight_map, as HF loaders read it — each tensor from the file the index
names only (a sidecar shard the index re-points some keys to replaces them; their old copies stay unread); no index:
every *.safetensors of the folder, a name in two files an error.

Writes one row per tensor, sorted by (file, offset):
  name file offset nbytes dtype shape layer block part tp lin
  layer   decoder layer 0 … 39, mtp0 … mtp2 (the DSpark stages), -1 = model-global
  block   embed head norm attn attn_small idx cmp router hc shared expert engram engram_table draft draft_head vision
  tp      TP = W placement, read by engine/src/core/weights.cc (rules in weights.h): rep · own:k · d<k> · skip
  lin     the EXL3 linear's split (its trellis / suh / svh / mul1 rows): out | in | rep | own; '-' for plain tensors

EXL3 linear <key> (exllamav3 v1.7.1, mul1 codebook; "every matrix is (in, out)"): trellis int16 [in/16, out/16, 16·K]
(K = bits: 2.5 / 3.5 = 40 / 56 words a 256-weight tile), suh fp16 [in], svh fp16 [out], mul1 int32 []. The 128-point
Hadamard on input and output is block-diagonal and a tile decodes alone, so a cut at 128-feature boundaries is the same
linear's part, bit for bit:
  out  output features in W parts: trellis d1 + svh d0 (suh, mul1 rep)
  in   input features in W parts:  trellis d0 + suh d0 (svh, mul1 rep) → a partial, summed by the all-reduce

TP = 2 plan (docs/model.md "TP2"; engine/src/model/consts.h shares):
- Attention: wq_b by heads (out: 32 heads × 512 a rank), attn_sink d0, wo_a's 8 group slices own:g//4 (groups [4r, +4)
  = this rank's heads), wo_b by input (in: 4096 a rank) → fp32 all-reduce. wq_a, q_norm, wkv, kv_norm replicated
  (q_norm needs the whole 1280; the latent KV is one shared row — MQA).
- Compressor (wkv, wgate, norm), indexer (wq_b EXL3 6 bits, wk, k_norm, weights_proj): replicated — every rank scores
  all 32 index heads, so no all-reduce of [rows, positions] scores (model.py's ColumnParallel indexer would need one).
  Caches (window KV, compressed KV, index keys) replicated too.
- Routed experts (MOE_SPLIT below; --moe overrides it — the engine reads the split back from the table: kernels/moe
  MoeCfg::split, the same kernels either way):
    ep: rank r holds experts [r·E/W, (r + 1)·E/W) whole (own:r — the official MoE on world 2)
    tp (default): every rank half of EVERY expert's intermediate (Inkling's TP2): w1 / w3 out (1152
       columns), w2 in (1152 rows)
  The shared expert is always the tp split; routed + shared partials summed in fp32 and one all-reduce. Router
  gate.weight / bias / bias_vl replicated (every rank routes every token). The choice: K1 on B with the real 1214
  routes: rank 0 EP 504 · TP 531 µs at c1 M6, EP 1788 · TP 1727 µs
  at c4 M24; with the measured EP imbalance (busy / mean 1.16 c1, 1.08 c4) EP is ~605 / ~1830 µs [estimate] → TP
  12 % (c1) and 6 % (c4) faster in decode; prefill EP ~3 % faster [estimate]. Decode first → tp. The drafter stages
  follow the same rule (one table rule).
- mHC (hc_*), every norm, embed (whole, 1.3 GB — no embedding collective), image_start / end / newline: replicated.
- Head: EXL3 out by vocabulary (64,640 columns a rank) → all-gather of the logits.
- DSpark stages: as the decoder layers (their experts 128, the same half split); mtp.0.main_proj, main_norm, the Markov
  embed, mtp.2.norm, the confidence proj replicated; markov_head.head [129280, 256] d0 (vocabulary half, as the head).
- Vision tower and aligner: replicated (a rank-0-only copy would free memory only on rank 1, which the replicated KV
  pool cannot use, and costs a broadcast of the features).
- Engram (layers 1, 14; original shards 47 / 48, not in the pack): every row `skip` for the common loader — the Engram
  store reads them itself (K5: the tables on NVMe, O_DIRECT; wkv / q_weight / k_weight to the GPU, replicated). The
  tables' rows split by head (heads [4r, +4) of every n-gram size: three row ranges a rank and layer, --engram-layout).
"""
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

WORLD = 2  # ranks (--world)
MOE_SPLIT = "tp"  # routed experts' placement (--moe): "ep" whole experts by rank, "tp" every expert's intermediate half

COLS = "name file offset nbytes dtype shape layer block part tp lin".split()
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8, "U8": 1, "I8": 1,
       "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}
FORMAT_PARTS = ("trellis", "suh", "svh", "mul1")
ENGRAM_FILES = ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors")
CFG = {}  # text_config (+ quantization_config.widths as "W")

# the pack's EXL3 linears: key pattern (after layers.L. / mtp.J.) → (in, out, kind) — kind picks the width
ATTN_LIN = {"attn.wq_a": ("H", "QL", "attn"), "attn.wq_b": ("QL", "Q", "attn"), "attn.wkv": ("H", "D", "attn"),
            "attn.wo_b": ("OL", "H", "attn"), "ffn.shared_experts.w1": ("H", "I", "shared"),
            "ffn.shared_experts.w3": ("H", "I", "shared"), "ffn.shared_experts.w2": ("I", "H", "shared"),
            "attn.indexer.wq_b": ("QL", "IQ", "idx")}


def dims():
    c = CFG
    return dict(H=c["hidden_size"], QL=c["q_lora_rank"], Q=c["num_attention_heads"] * c["head_dim"], D=c["head_dim"],
                OL=c["o_groups"] * c["o_lora_rank"], OG=c["num_attention_heads"] * c["head_dim"] // c["o_groups"],
                OR=c["o_lora_rank"], I=c["moe_intermediate_size"], IQ=c["index_n_heads"] * c["index_head_dim"],
                V=c["vocab_size"], L=c["num_hidden_layers"], NM=c["num_nextn_predict_layers"],
                E=c["n_routed_experts"], DE=c["dspark_n_routed_experts"], G=c["o_groups"],
                NT=len(c["dspark_target_layer_ids"]))


# ---- classification -------------------------------------------------------------------------------------------------
def classify(name, draft=False):
    """→ (layer, block, part, rule): rule out | in | rep | own:k for an EXL3 linear's parts, 'tp:<rule>' for a plain
    tensor. Unknown names fail."""
    if name == "embed.weight":
        return "-1", "embed", name, "tp:rep"
    if name == "norm.weight":
        return "-1", "norm", name, "tp:rep"
    if re.fullmatch(r"head\.(trellis|suh|svh|mul1)", name):
        return "-1", "head", name, "out"
    if name.startswith(("vision.", "aligner.")) or name in ("image_start", "image_end", "image_newline"):
        return "-1", "vision", name, "tp:rep"
    m = re.fullmatch(r"(layers|mtp)\.(\d+)\.(.+)", name)
    if not m:
        raise SystemExit(f"unclassified tensor {name}")
    mtp, L, p = m.group(1) == "mtp", m.group(2), m.group(3)
    layer = f"mtp{L}" if mtp else L
    if p.startswith("engram."):
        if mtp:
            raise SystemExit(f"unclassified tensor {name}")
        return layer, "engram_table" if p.startswith("engram.embed.") else "engram", p, "tp:skip"
    if mtp:
        if p in ("main_norm.weight", "norm.weight", "markov_head.embed.weight", "confidence_head.proj.weight"):
            return layer, "draft_head", p, "tp:rep"
        if p == "markov_head.head.weight":
            return layer, "draft_head", p, "tp:d0"
        if re.fullmatch(r"main_proj\.(trellis|suh|svh|mul1)", p):
            return layer, "draft_head", p, "rep"
        blk = classify(f"layers.0.{p}", draft=True)
        return layer, "draft", p, blk[3]
    if re.fullmatch(r"(attn_norm|ffn_norm)\.weight|attn\.(q_norm|kv_norm)\.weight", p):
        return layer, "norm", p, "tp:rep"
    if re.fullmatch(r"hc_(attn|ffn)_(fn|base|scale)", p):
        return layer, "hc", p, "tp:rep"
    if p == "attn.attn_sink":
        return layer, "attn", p, "tp:d0"
    m = re.fullmatch(r"attn\.(wq_a|wq_b|wkv|wo_b)\.(trellis|suh|svh|mul1)", p)
    if m:
        return layer, "attn_small" if m.group(1) in ("wq_a", "wkv") else "attn", p, \
            {"wq_a": "rep", "wkv": "rep", "wq_b": "out", "wo_b": "in"}[m.group(1)]
    m = re.fullmatch(r"attn\.wo_a\.slice\.(\d+)\.(trellis|suh|svh|mul1)", p)
    if m:
        g = int(m.group(1))
        return layer, "attn", p, f"own:{g * WORLD // dims()['G']}"
    if re.fullmatch(r"attn\.compressor\.(wkv|wgate|norm)\.weight", p):
        return layer, "cmp", p, "tp:rep"
    if re.fullmatch(r"attn\.indexer\.(wk|k_norm|weights_proj)\.weight", p):
        return layer, "idx", p, "tp:rep"
    if re.fullmatch(r"attn\.indexer\.wq_b\.(trellis|suh|svh|mul1)", p):
        return layer, "idx", p, "rep"
    if p in ("ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl"):
        return layer, "router", p, "tp:rep"
    m = re.fullmatch(r"ffn\.shared_experts\.(w1|w2|w3)\.(trellis|suh|svh|mul1)", p)
    if m:
        return layer, "shared", p, "in" if m.group(1) == "w2" else "out"
    m = re.fullmatch(r"ffn\.experts\.(\d+)\.(w1|w2|w3)\.(trellis|suh|svh|mul1)", p)
    if m:
        if MOE_SPLIT == "ep":  # whole experts by rank (main 384, a drafter stage 128: classify("layers.0.…") from mtp)
            E = dims()["DE"] if draft else dims()["E"]
            return layer, "expert", p, f"own:{int(m.group(1)) * WORLD // E}"
        return layer, "expert", p, "in" if m.group(2) == "w2" else "out"
    raise SystemExit(f"unclassified tensor {name}")


def format_tp(name, lin, shapes):
    """tp of one EXL3 part for the linear's split, with the 128-feature check of every split part"""
    key, part = name.rsplit(".", 1)
    if lin.startswith("own:"):
        return lin
    if lin == "rep" or part == "mul1":
        return "rep"
    n_in, n_out = shapes[key + ".suh"][0], shapes[key + ".svh"][0]
    n = n_out if lin == "out" else n_in
    if n % (128 * WORLD):
        raise SystemExit(f"{key}: {lin} split of {n} is not {WORLD} multiples of 128")
    if lin == "out":
        return {"trellis": "d1", "svh": "d0", "suh": "rep"}[part]
    return {"trellis": "d0", "suh": "d0", "svh": "rep"}[part]


# ---- expected shapes (config.json; the pack's widths) ---------------------------------------------------------------
def lin_key(name):
    """an EXL3 part's linear (in, out, bits) or None"""
    key, _, part = name.rpartition(".")
    if part not in FORMAT_PARTS:
        return None
    d, W = dims(), CFG["W"]
    if key == "head":
        return d["H"], d["V"], W["head"]
    m = re.fullmatch(r"(layers|mtp)\.(\d+)\.(.+)", key)
    if not m:
        return None
    mtp, L, p = m.group(1) == "mtp", int(m.group(2)), m.group(3)
    lay = None if mtp else W["layers"][L]
    if mtp and p == "main_proj":
        return d["NT"] * d["H"], d["H"], W["mtp"]
    if p in ATTN_LIN:
        a, b, kind = ATTN_LIN[p]
        bits = W["mtp"] if mtp else W["indexer_wq_b"] if kind == "idx" else lay[kind]
        return d[a], d[b], bits
    if re.fullmatch(r"attn\.wo_a\.slice\.\d+", p):
        return d["OG"], d["OR"], W["mtp"] if mtp else lay["attn"]
    m = re.fullmatch(r"ffn\.experts\.(\d+)\.(w1|w2|w3)", p)
    if m:
        e, w = int(m.group(1)), m.group(2)
        if mtp:
            bits = W["mtp"]
        else:
            x = lay["down" if w == "w2" else "up"]
            bits = x[e] if isinstance(x, list) else x
        return (d["I"], d["H"], bits) if w == "w2" else (d["H"], d["I"], bits)
    return None


def expect(name, orig):
    """(dims, dtypes) the pack must hold for a tensor: an EXL3 part from config / widths, a native as the original
    checkpoint stores it (orig: name → (dtype, dims)); None = not a tensor of this model"""
    lk = lin_key(name)
    if lk is not None:
        n_in, n_out, bits = lk
        part = name.rsplit(".", 1)[1]
        return {"trellis": ([n_in // 16, n_out // 16, round(16 * bits)], ("I16",)), "suh": ([n_in], ("F16",)),
                "svh": ([n_out], ("F16",)), "mul1": ([], ("I32",))}[part]
    if name in orig:
        dt, d = orig[name]
        return list(d), (dt,)
    return None


# ---- the pack (finish.py's layout) from the original checkpoint and the plan ----------------------------------------
def pack_files(name):
    m = re.fullmatch(r"(layers|mtp)\.(\d+)\..+", name)
    if m:
        if ".engram." in name:
            return None
        return f"model-L{int(m.group(2)):02d}.safetensors" if m.group(1) == "layers" else f"model-mtp{m.group(2)}.safetensors"
    if name.startswith(("embed.", "norm.", "head.")):
        return "model-top.safetensors"
    return "model-vision.safetensors"


def quantized(name):
    """an original tensor's encoded linear key (dsq.quantized_keys + the head) or None"""
    key, _, part = name.rpartition(".")
    if part not in ("weight", "scale"):
        return None
    if key == "head":
        return key
    m = re.fullmatch(r"(layers|mtp)\.\d+\.(.+)", key)
    if not m:
        return None
    p = m.group(2)
    if p in ATTN_LIN or p == "attn.wo_a" or p == "main_proj" or re.fullmatch(r"ffn\.experts\.\d+\.w[123]", p):
        return key
    return None


def synth(headers, orig_cfg, plan):
    """rows of the pack finish.py writes from these original headers and plan, + the Engram rows of shards 47 / 48"""
    h = json.load(open(headers))
    c = json.load(open(orig_cfg))
    CFG.update(c["text_config"])
    P = json.load(open(plan))
    CFG["W"] = {"layers": [{k: L[k] for k in ("attn", "shared", "up", "down")} for L in P["layers"]],
                "indexer_wq_b": P["fixed"]["indexer_wq_b"], "head": P["fixed"]["head"], "mtp": P["fixed"]["mtp"]}
    orig = {}
    for f, hd in h.items():
        for k, v in hd.items():
            if k != "__metadata__":
                orig[k] = (v["dtype"], v["shape"], f, v["data_offsets"])
    rows, keys = [], set()
    for k, (dt, d, f, off) in orig.items():
        if ".engram." in k:
            if f not in ENGRAM_FILES:
                raise SystemExit(f"{k}: Engram outside shards 47 / 48 ({f})")
            rows.append(dict(name=k, file=f, offset=-1, nbytes=off[1] - off[0], dtype=dt, dims=d))
            continue
        q = quantized(k)
        if q is None:
            rows.append(dict(name=k, file=pack_files(k), offset=-1, nbytes=off[1] - off[0], dtype=dt, dims=d))
        else:
            keys.add(q)
    G = dims()["G"]
    for q in sorted(keys):
        subs = [f"{q}.slice.{g}" for g in range(G)] if q.endswith("attn.wo_a") else [q]
        for s in subs:
            for part in FORMAT_PARTS:
                n = f"{s}.{part}"
                d, dt = expect(n, {})
                rows.append(dict(name=n, file=pack_files(q if q != "head" else "head.x"), offset=-1,
                                 nbytes=ISZ[dt[0]] * math.prod(d), dtype=dt[0], dims=d))
    for r in rows:
        r["shape"] = "x".join(map(str, r["dims"])) or "-"
    return rows, {k: (v[0], v[1]) for k, v in orig.items()}


# ---- the pack on disk -----------------------------------------------------------------------------------------------
def headers(folder, only=None):
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        f = os.path.basename(path)
        if only is not None and f not in only:
            continue
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            out.append((f, json.loads(fh.read(n)), 8 + n))
    return out


def pack_rows(pack):
    """the pack's tensors → (rows, note). With model.safetensors.index.json (HF): each tensor from the file its weight_map
    names and from no other — a sidecar shard the index points some keys to replaces them there, their old copies in
    the layer files stay unread; a *.safetensors of the folder the index never names is not read; a header tensor the
    index does not list, or an index entry no header holds, fails. Without an index: every *.safetensors of the folder,
    a name in two files fails (nothing to choose by)."""
    ip = os.path.join(pack, "model.safetensors.index.json")
    wm = json.load(open(ip))["weight_map"] if os.path.exists(ip) else None
    if wm is None:
        hs = headers(pack)
    else:
        hs = []
        for f in sorted(set(wm.values())):
            with open(os.path.join(pack, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hs.append((f, json.loads(fh.read(n)), 8 + n))
    rows, seen, over = [], {}, defaultdict(int)
    for f, hdr, base in hs:
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if wm is not None:
                if k not in wm:
                    raise SystemExit(f"{f}: {k} is not in model.safetensors.index.json")
                if wm[k] != f:
                    over[wm[k]] += 1  # the index reads it from another file
                    continue
            elif k in seen:
                raise SystemExit(f"{k} in both {seen[k]} and {f} (no model.safetensors.index.json to choose by)")
            seen[k] = f
            a, b = v["data_offsets"]
            rows.append(dict(name=k, file=f, offset=base + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"]))
    if wm is None:
        return rows, "no index: every *.safetensors"
    miss = [k for k in wm if k not in seen]
    if miss:
        raise SystemExit(f"{len(miss)} index entries not in their shard, e.g. {miss[0]} ({wm[miss[0]]})")
    named = set(wm.values())
    unread = sorted(os.path.basename(p) for p in glob.glob(os.path.join(pack, "*.safetensors"))
                    if os.path.basename(p) not in named)
    note = "index"
    if over:
        note += " · " + ", ".join(f"{n} tensors from {f}" for f, n in sorted(over.items())) + " (their other copies unread)"
    if unread:
        note += f" · {len(unread)} file(s) not in the index unread ({unread[0]}…)"
    return rows, note


def real(pack, engram):
    c = json.load(open(os.path.join(pack, "config.json")))
    CFG.update(c["text_config"])
    CFG["W"] = c["quantization_config"]["widths"]
    CFG["vision"] = c.get("vision_config")
    rows, note = pack_rows(pack)
    if engram:
        eh = headers(engram, ENGRAM_FILES)
        if len(eh) != 2:
            raise SystemExit(f"{engram}: not both of {ENGRAM_FILES}")
        for f, hdr, base in eh:
            for k, v in hdr.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    rows.append(dict(name=k, file=f, offset=base + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"]))
    for r in rows:
        r["shape"] = "x".join(map(str, r["dims"])) or "-"
    dup = defaultdict(list)
    for r in rows:
        dup[r["name"]].append(r["file"])
    two = [(k, v) for k, v in dup.items() if len(v) > 1]
    if two:  # (the engine's table keeps one row a name: weights.cc)
        raise SystemExit(f"{len(two)} tensors twice, e.g. {two[0][0]} in {' and '.join(two[0][1])}")
    return rows, note


def native_shapes():
    """the natives' (dtype, dims) from config.json (a real pack has no original headers beside it)"""
    d, c = dims(), CFG
    H, V, E, DE, I = d["H"], d["V"], d["E"], d["DE"], d["I"]
    o = {"embed.weight": ("BF16", [V, H]), "norm.weight": ("BF16", [H])}
    mix = (2 + c["hc_mult"]) * c["hc_mult"]
    ratios = c["compress_ratios"]

    def block(pre, nexp, li):
        o[pre + "attn_norm.weight"] = ("BF16", [H])
        o[pre + "ffn_norm.weight"] = ("BF16", [H])
        o[pre + "attn.q_norm.weight"] = ("BF16", [d["QL"]])
        o[pre + "attn.kv_norm.weight"] = ("BF16", [d["D"]])
        o[pre + "attn.attn_sink"] = ("F32", [c["num_attention_heads"]])
        for s in ("attn", "ffn"):
            o[f"{pre}hc_{s}_fn"] = ("F32", [mix, c["hc_mult"] * H])
            o[f"{pre}hc_{s}_base"] = ("F32", [mix])
            o[f"{pre}hc_{s}_scale"] = ("F32", [3])
        o[pre + "ffn.gate.weight"] = ("BF16", [nexp, H])
        o[pre + "ffn.gate.bias"] = ("F32", [nexp])
        o[pre + "ffn.gate.bias_vl"] = ("F32", [nexp])
        if li is not None and li in c["kv_source_layer_ids"]:
            o[pre + "attn.compressor.wkv.weight"] = ("BF16", [d["D"], H])
            o[pre + "attn.compressor.norm.weight"] = ("BF16", [d["D"]])
            if ratios[li] > 1:
                o[pre + "attn.compressor.wgate.weight"] = ("BF16", [d["D"], H])
            o[pre + "attn.indexer.wk.weight"] = ("BF16", [c["index_head_dim"], d["D"]])
            o[pre + "attn.indexer.k_norm.weight"] = ("BF16", [c["index_head_dim"]])
        if li is not None and li in c["index_source_layer_ids"]:
            o[pre + "attn.indexer.weights_proj.weight"] = ("BF16", [c["index_n_heads"], H])
    for li in range(d["L"]):
        block(f"layers.{li}.", E, li)
    for j in range(d["NM"]):
        block(f"mtp.{j}.", DE, None)
    o["mtp.0.main_norm.weight"] = ("BF16", [H])
    last = f"mtp.{d['NM'] - 1}."
    o[last + "norm.weight"] = ("BF16", [H])
    o[last + "markov_head.embed.weight"] = ("BF16", [V, c["dspark_markov_rank"]])
    o[last + "markov_head.head.weight"] = ("BF16", [V, c["dspark_markov_rank"]])
    o[last + "confidence_head.proj.weight"] = ("BF16", [1, H + c["dspark_markov_rank"]])
    for li, rows_ in zip(c["engram_layer_ids"], c["engram_num_embeddings"]):
        pre, hd = f"layers.{li}.engram.", c["engram_head_dim"]
        cols = (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"] * hd
        o[pre + "embed.weight"] = ("F8_E4M3", [rows_, hd])
        o[pre + "embed.scale"] = ("F8_E8M0", [rows_, hd // 32])
        o[pre + "wkv.weight"] = ("F8_E4M3", [(c["hc_mult"] + 1) * H, cols])
        o[pre + "wkv.scale"] = ("F8_E8M0", [(c["hc_mult"] + 1) * H // 32, cols // 32])
        o[pre + "q_weight"] = ("BF16", [c["hc_mult"], H])
        o[pre + "k_weight"] = ("BF16", [c["hc_mult"], H])
    v = c.get("vision")
    if v:  # the vision tower and aligner as stored (vision.py; bf16): the original checkpoint's headers
        VH, VI, ps, ds = v["hidden_size"], v["intermediate_size"], v["patch_size"], v["downsample_ratio"]
        o["vision.patch_embed.proj.weight"] = ("BF16", [VH, 3 * ps * ps])
        o["vision.patch_embed.proj.bias"] = ("BF16", [VH])
        o["vision.norm.weight"] = ("BF16", [VH])
        for b in range(v["num_hidden_layers"]):
            pre = f"vision.blocks.{b}."
            o[pre + "attn.wqkv.weight"] = ("BF16", [3 * VH, VH])
            o[pre + "attn.wqkv.bias"] = ("BF16", [3 * VH])
            o[pre + "attn.wo.weight"] = ("BF16", [VH, VH])
            o[pre + "attn.wo.bias"] = ("BF16", [VH])
            o[pre + "mlp.w1.weight"] = ("BF16", [2 * VI, VH])
            o[pre + "mlp.w2.weight"] = ("BF16", [VH, VI])
            o[pre + "norm1.weight"] = ("BF16", [VH])
            o[pre + "norm2.weight"] = ("BF16", [VH])
        o["aligner.w1.weight"] = ("BF16", [H, VH * ds * ds])
        o["aligner.w1.bias"] = ("BF16", [H])
        o["aligner.w2.weight"] = ("BF16", [H, H])
        o["aligner.w2.bias"] = ("BF16", [H])
        for k in ("image_start", "image_end", "image_newline"):
            o[k] = ("BF16", [H])
    return o


# ---- rules, checks ----------------------------------------------------------------------------------------------------
def place(rows):
    shapes = {r["name"]: r["dims"] for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=part)
        is_part = r["name"].rsplit(".", 1)[-1] in FORMAT_PARTS
        if rule.startswith("tp:"):
            if is_part:
                raise SystemExit(f"{r['name']}: an EXL3 part with a plain rule")
            r["tp"], r["lin"] = rule[3:], "-"
        elif is_part:
            r["tp"], r["lin"] = format_tp(r["name"], rule, shapes), rule.split(":")[0]
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor")


def local_bytes(r, rk):
    tp, d = r["tp"], r["dims"]
    if tp == "skip":
        return 0
    if tp == "rep":
        return r["nbytes"]
    if tp.startswith("own:"):
        return r["nbytes"] if int(tp[4:]) == rk else 0
    m = re.fullmatch(r"d(\d)", tp)
    if m:
        k = int(m.group(1))
        if k >= len(d) or d[k] % WORLD:
            raise SystemExit(f"{r['name']}: {tp} of {d}")
        return r["nbytes"] // WORLD
    raise SystemExit(f"{r['name']}: rule {tp}")


def check(rows, orig):
    """every tensor one rule; shape and dtype the model's (config.json, the widths, the original natives); the parts of
    a linear agree; every layer complete (its experts all there). → per-rank bytes by block"""
    d = dims()
    G = defaultdict(lambda: [0] * WORLD)
    lin = defaultdict(set)
    have = defaultdict(set)
    experts = defaultdict(set)
    for r in rows:
        want = expect(r["name"], orig)
        if want is None:
            raise SystemExit(f"{r['name']}: not a tensor of this model")
        if r["dtype"] not in want[1] or list(r["dims"]) != want[0]:
            raise SystemExit(f"{r['name']}: {r['dtype']} {r['dims']}, expected {'/'.join(want[1])} {want[0]}")
        if r["nbytes"] != ISZ[r["dtype"]] * math.prod(r["dims"]):
            raise SystemExit(f"{r['name']}: nbytes ≠ shape × dtype")
        if r["lin"] != "-":
            lin[r["name"].rsplit(".", 1)[0]].add(r["lin"])
        have[r["layer"]].add(r["part"].rsplit(".", 1)[0] if r["lin"] != "-" else r["part"])
        m = re.search(r"ffn\.experts\.(\d+)\.(w[123])\.trellis$", r["name"])
        if m:
            experts[(r["layer"], m.group(2))].add(int(m.group(1)))
        for rk in range(WORLD):
            G[r["block"]][rk] += local_bytes(r, rk)
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: the parts of one linear disagree {s}")
    for li in range(d["L"]):
        for w in ("w1", "w2", "w3"):
            if experts[(str(li), w)] != set(range(d["E"])):
                raise SystemExit(f"layer {li}: {w} of {len(experts[(str(li), w)])} experts, not {d['E']}")
    for j in range(d["NM"]):
        for w in ("w1", "w2", "w3"):
            if experts[(f"mtp{j}", w)] != set(range(d["DE"])):
                raise SystemExit(f"mtp {j}: {w} of {len(experts[(f'mtp{j}', w)])} experts, not {d['DE']}")
    # natives the model needs (config.json) all present
    names = {r["name"] for r in rows}
    eng = any(".engram." in k for k in names)  # without --engram (the server's table): the Engram stays out — the
    # engine reads its tables / wkv / q / k from the shards themselves (cfg.extra, DSV41_ENGRAM_L1 / _L14)
    miss = [k for k in native_shapes() if k not in names and (eng or ".engram." not in k)]
    if miss:
        raise SystemExit(f"{len(miss)} tensors of the model missing, e.g. {miss[:3]}")
    return G


# ---- the Engram's bucket layout (engram.py EngramLayout: primes in order, never reused) ------------------------------
def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):  # deterministic below 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def engram_layout():
    """engram.py EngramLayout.from_args + NgramHashState's offsets; each rank's rows by head: heads [h0, h1) of every
    n-gram size → (start, end) row ranges (three a layer)"""
    c = CFG
    ng, nh = c["engram_max_ngram_size"], c["engram_n_heads"]
    seen, layers = set(), []
    for li, rows_ in zip(c["engram_layer_ids"], c["engram_num_embeddings"]):
        per = []
        for _ in range(ng - 1):
            sizes, cur = [], c["engram_vocab_size"] - 1
            for _ in range(nh):
                cur += 1
                while not is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per.append(sizes)
        flat = [p for s in per for p in s]
        offs = [sum(flat[:i]) for i in range(len(flat))]
        if sum(flat) != rows_:
            raise SystemExit(f"Engram layer {li}: primes sum {sum(flat)} ≠ engram_num_embeddings {rows_}")
        hr = nh // WORLD
        ranks = []
        for rk in range(WORLD):
            rg = []
            for n in range(ng - 1):
                a = offs[n * nh + rk * hr]
                b = offs[n * nh + (rk + 1) * hr] if (rk + 1) * hr < nh else (offs[(n + 1) * nh] if n + 2 < ng else rows_)
                rg.append([a, b])
            ranks.append({"heads": [rk * hr, (rk + 1) * hr], "rows": rg, "n_rows": sum(b - a for a, b in rg)})
        layers.append({"layer": li, "rows": rows_, "primes": per, "offsets": offs, "ranks": ranks})
    return {"what": "Engram bucket layout (inference/engram.py EngramLayout / NgramHashState offsets): hash column "
                    "c = (n - 2) * n_heads + head for n-gram size n = 2 … max; id = hash % primes[n-2][head] + "
                    "offsets[c]; each rank's rows = heads [h0, h1) of every n-gram size",
            "world": WORLD, "n_heads": nh, "max_ngram_size": ng, "layers": layers}


def main():
    global WORLD
    args = sys.argv[1:]

    def opt(k, n=1):
        if k not in args:
            return None
        i = args.index(k)
        v = args[i + 1:i + 1 + n]
        del args[i:i + 1 + n]
        return v if n > 1 else v[0]
    WORLD = int(opt("--world") or WORLD)
    global MOE_SPLIT
    MOE_SPLIT = opt("--moe") or MOE_SPLIT
    if MOE_SPLIT not in ("ep", "tp"):
        raise SystemExit(f"--moe {MOE_SPLIT}: ep or tp")
    lay_out = opt("--engram-layout")
    engram = opt("--engram")
    sy = "--synth" in args
    if sy:
        args.remove("--synth")
        headers_, ocfg, plan, out = args
        rows, o = synth(headers_, ocfg, plan)
        orig = {k: v for k, v in o.items()}
        what = f"synthetic pack ({os.path.basename(plan)}; offsets -1)"
    else:
        pack, out = args
        rows, note = real(pack, engram)
        orig = native_shapes()
        what = f"pack ({note})" + (" + Engram shards" if engram else " (no Engram: --engram)")
    if CFG["num_attention_heads"] % WORLD or CFG["n_routed_experts"] % WORLD or CFG["o_groups"] % WORLD:
        raise SystemExit(f"world {WORLD}: heads / experts / groups do not split")
    place(rows)
    G = check(rows, orig)
    rows.sort(key=lambda r: (r["file"], r["offset"], r["name"]))
    with open(out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c_]) for c_ in COLS) + "\n")
    tot = [sum(v[k] for v in G.values()) for k in range(WORLD)]
    eng = sum(r["nbytes"] for r in rows if r["block"].startswith("engram"))
    print(f"[table] TP{WORLD} {what} · experts {MOE_SPLIT} · {len(rows)} tensors → {out} · per rank "
          f"{' / '.join(f'{t / 2**30:.2f}' for t in tot)} GiB (+ Engram {eng / 2**30:.1f} GiB skip: NVMe store): " +
          " · ".join(f"{k} " + ("/".join(f"{x / 2**30:.3f}" for x in v) if len(set(v)) > 1 else f"{v[0] / 2**30:.3f}")
                     for k, v in sorted(G.items(), key=lambda x: -x[1][0]) if any(v)))
    if lay_out:
        lay = engram_layout()
        json.dump(lay, open(lay_out, "w"), indent=1)
        print(f"[table] Engram layout → {lay_out}: " + " · ".join(
            f"layer {L['layer']} rank rows " + "/".join(f"{x['n_rows']:,}" for x in L['ranks']) for L in lay["layers"]))


if __name__ == "__main__":
    main()
