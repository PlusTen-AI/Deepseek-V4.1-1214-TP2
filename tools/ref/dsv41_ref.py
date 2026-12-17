#!/usr/bin/env python3
"""dsv41_ref.py — reference forward of DeepSeek-V4.1-Flash-1214 on the 2.8 EXL3 pack: the answer key of the
correctness gate (engine/tests/gate.py). One GB10, a layer at a time.

Numerics: DeepSeek's own inference/model.py @1589ebaa (sha-checked, imported from <code>/inference) runs every block,
through dsv41_kl.py (the 2.8 pack's KL tool, vendored): the pack's EXL3 matrices decoded by exllamav3 v1.7.1
(LinearEXL3.get_weight_tensor, fp16 (in, out)) and applied weight-only — fp16 activation, fp16 weight, fp32 sums, out in
model.py's dtype (mm16); wo_a as its 8 group slices, no FP8 round trip of o (the pack's wo_a is A16; docs/model.md);
the natives as stored; the Engram tables' rows from the original shards 47 / 48 (dequantised as model.py); the kernel
shim (shim/kernel.py) runs DeepSeek's tilelang kernels where they run on sm_121 and bit-equal / documented stand-ins
elsewhere (sparse_attn at 64 heads: the stand-in). A prompt is one model.py prefill (start_pos 0, the whole row): the
official step; the engine's chunked prefill and decode rows have the same per-token meaning (docs/model.md).

  python3 tools/ref/dsv41_ref.py --pack /pack --orig /orig --prompts /work/ref/prompts.json --out /work/ref
      [--names code,reason,tools,long] [--sel 64] [--drafter] [--extend <json {name: [ids]}>] [--kernels auto|torch]
      [--expert-cache-gb 28] [--group 16384]
  --pack   the pack folder (model-L*.safetensors, model-mtp*, model-top, inference/ — model.py is read from here)
  --orig   a folder with the original index and shards 47 / 48 (the Engram tables, wkv, q / k weights)
  --extend each named prompt continued by these ids (e.g. the engine's 32 decode tokens, gate step B): the dump
           <name>-ext.safetensors holds the logits at every continued position (teacher forced: a decode step's logits
           are the prefill's at that position — model.py's per-token meaning)
Dump <out>/<name>.safetensors (sel = up to --sel positions: spread over the prompt + its last 32):
  prompt_ids int64 [n] · sel int64 [k]
  L<i>.engram (layers 1, 14: the stream after the Engram) · L<i>.attn · L<i>.ffn: the stream [k, 4, 5120] bf16 after
    that sublayer's hc_post · L<i>.pre_attn / L<i>.pre_ffn [k, 4] fp32 (the mixes they hand on)
  L<i>.win [128, 512] bf16 (the last named prompt only — model.py keeps one ring a layer): the layer's window ring
    after the prompt (slot = position mod 128; FP8 values dequantised)
  L<i>.cmp [n // r, 512] bf16 · L<i>.idxk [n // r, 128] bf16 (kv sources 2, 8, 14, 20: compressed KV / index keys as
    model.py stores them, FP4 values dequantised) · L<i>.topk [k, 512] int32 at sel (index sources, model.py's −1 kept)
  hidden [k, 5120] bf16 (final norm out) · logits [k, 129280] fp32 (the pack's 6-bit head, fp16 operands, fp32 sums)
  with --drafter: main_hidden [128, 15360] bf16 (the last 128 rows; main_proj under the range rule, main_proj_ranged)
    · draft.ids [6] (y_n, then the 5 drafts at
    temperature 0) · draft.logits [5, 129280] fp32 (Markov bias added) · draft.conf [5] fp32 — one DSpark round after
    the prompt (rings seeded by the prompt pass, then the round at p = n − 1 with y_n = the target's argmax at n − 1)
"""
import argparse
import json
import os
import sys
import time
import types

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dsv41_kl as L  # noqa: E402  (the KL tool: setup, Ckpt, Exl3Source, PackW, mm_f32, Engram rows, runners)

BF16, F16, F32 = torch.bfloat16, torch.float16, torch.float32


class Tok:
    """what engram.py's build_compressed_token_map reads of a Hugging Face tokenizer, from tokenizer.json alone"""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.backend_tokenizer = Tokenizer.from_file(path)

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def load_pack_block(blk, src, prefix):
    """the pack's tensors under prefix into a model.py Block / DSparkBlock: EXL3 linears weight-only (experts lazily),
    wo_a as its group slices, every native as stored (exact in model.py's dtype). Returns the natives read."""
    M = L.M
    keys = [k[: -len(".trellis")] for k in src.ck.keys(prefix) if k.endswith(".trellis")]
    src.prefetch([k for k in keys if ".experts." not in k])
    for name, mod in blk.named_modules():
        if not isinstance(mod, M.Linear):
            continue
        key = prefix + name
        if name.endswith("attn.wo_a"):
            a = blk.attn
            g, r = a.n_local_groups, a.o_lora_rank
            a._pack_wo_a = torch.stack([src.decode(f"{key}.slice.{j}", mod.in_features, r).t().contiguous()
                                        for j in range(g)], 0)
            del mod._parameters["weight"]
        elif src.is_exl3(key):
            if ".experts." in name:
                L.set_f16(mod, L.PackW(src, key, mod.in_features, mod.out_features))
            else:
                L.exl3_lin(src, key, mod)
    exl3 = set(keys) | {k.split(".slice.")[0] for k in keys}
    n = 0
    for key in src.ck.keys(prefix):
        base = key.rsplit(".", 1)[0]
        if key.rsplit(".", 1)[-1] in L.PARTS and (base in exl3 or base.split(".slice.")[0] in exl3):
            continue
        m, attr = L.modpath(blk, key[len(prefix):])
        cur, t = getattr(m, attr), src.ck.get(key)
        assert tuple(cur.shape) == tuple(t.shape), (key, tuple(cur.shape), tuple(t.shape))
        x = t.to(cur.dtype)
        assert torch.equal(x.to(t.dtype), t), f"{key}: {t.dtype} → {cur.dtype} not exact"
        cur.data = x
        n += 1
    for mod in blk.modules():  # quantized params left unset must not be used: every FP8 / FP4 linear is EXL3 here
        if isinstance(mod, M.Linear) and "weight" in mod._parameters and \
                mod.weight.dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2):
            raise SystemExit(f"{prefix}: a quantized linear with no EXL3 in the pack")
    return n


def main_proj_ranged(lin):
    """the pack's main_proj under the range rule the conversion (quant.py main_x_of) and the engine (dspark.h
    dsp_main_in) use: its EXL3 form takes fp16 activations and the main hidden (the raw stream mean of layers 37-39)
    reaches ~2.1e5 > 65504, so a row goes in divided by 2^k, k = max(0, ceil(log2(max|x| / 65504))), and its output is
    multiplied back (exact in bf16; rows in range untouched, bit for bit). model.py's own main_proj (FP8 act_quant) has
    no range limit: this keeps its values."""
    f = lin.forward

    def fwd(x):
        k = torch.ceil(torch.log2(x.abs().amax(-1, keepdim=True).float() / 65504.0)).clamp_min(0)
        s = torch.exp2(k).to(x.dtype)
        return f(x / s) * s
    lin.forward = fwd
    return lin


def dspark_attn_forward(self, x, start_pos, main_x):
    """model.py DSparkAttention.forward, verbatim but for wo_a: the pack's EXL3 slices weight-only (as attn_forward)"""
    M = L.M
    assert self.compress_ratio == 0
    bsz, seqlen, _ = main_x.size()
    win, rd = self.window_size, self.rope_head_dim
    main_freqs_cis = self.freqs_cis[start_pos: start_pos + seqlen]
    main_kv = self.kv_norm(self.wkv(main_x))
    M.apply_rotary_emb(main_kv[..., -rd:], main_freqs_cis)
    M.act_quant(main_kv, M.fp8_block_size, M.scale_fmt, M.scale_dtype, True)
    if start_pos == 0:
        if seqlen <= win:
            self.window_kv_cache[:bsz, :seqlen] = main_kv
        else:
            cutoff = seqlen % win
            self.window_kv_cache[:bsz, cutoff:win], self.window_kv_cache[:bsz, :cutoff] = main_kv[:, -win:].split(
                [win - cutoff, cutoff], dim=1)
        return x
    bsz, block_size, _ = x.size()
    freqs_cis = self.freqs_cis[start_pos + seqlen: start_pos + seqlen + block_size]
    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
    M.apply_rotary_emb(q[..., -rd:], freqs_cis)
    kv = self.kv_norm(self.wkv(x))
    M.apply_rotary_emb(kv[..., -rd:], freqs_cis)
    M.act_quant(kv, M.fp8_block_size, M.scale_fmt, M.scale_dtype, True)
    topk_idxs = M.get_dspark_topk_idxs(win, bsz, block_size, start_pos)
    self.window_kv_cache[:bsz, start_pos % win] = main_kv.squeeze(1)
    kv = torch.cat([self.window_kv_cache[:bsz], kv], dim=1)
    o = M.sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
    M.apply_rotary_emb(o[..., -rd:], freqs_cis, True)
    o = o.view(bsz, block_size, self.n_local_groups, -1).to(F16)
    pw = self._pack_wo_a
    o = torch.stack([L.mm_f32(o[:, :, j].reshape(-1, o.size(-1)), pw[j]).view(bsz, block_size, -1)
                     for j in range(self.n_local_groups)], 2).to(x.dtype)
    return self.wo_b(o.flatten(2))


class PackHead(torch.nn.Module):
    """the pack's 6-bit head as the engine computes it: fp16 operands, fp32 sums, fp32 logits (model.py ParallelHead's
    shape: the last row unless full_logits)"""

    def __init__(self, w16):
        super().__init__()
        self.w16 = w16

    def forward(self, x, full_logits=False):
        if not full_logits:
            x = x[:, -1]
        y = L.mm_f32(x.reshape(-1, x.size(-1)).to(F16), self.w16)
        return y.view(*x.shape[:-1], -1)


def pick(n, k):
    """up to k positions: spread over [0, n) and the last 32"""
    last = list(range(max(0, n - 32), n))
    spread = [round(i * (n - 1) / max(1, k - len(last) - 1)) for i in range(max(0, k - len(last)))] if n > 32 else []
    return sorted(set(spread + last))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="/pack")
    ap.add_argument("--orig", default="/orig")
    ap.add_argument("--prompts", default="/work/ref/prompts.json")
    ap.add_argument("--out", default="/work/ref")
    ap.add_argument("--names", default="code,reason,tools,long")
    ap.add_argument("--sel", type=int, default=64)
    ap.add_argument("--drafter", action="store_true")
    ap.add_argument("--extend", default="")
    ap.add_argument("--kernels", choices=("auto", "torch"), default="auto")
    ap.add_argument("--expert-cache-gb", type=float, default=28.0)
    ap.add_argument("--group", type=int, default=16384)
    a = ap.parse_args()
    t_start = time.time()
    L.setup(a.pack, a.kernels)
    M, DEV = L.M, L.DEV
    M.DSparkAttention.forward = dspark_attn_forward
    L.PackW.budget = int(a.expert_cache_gb * (1 << 30))
    os.makedirs(a.out, exist_ok=True)
    P0 = json.load(open(a.prompts))
    names = a.names.split(",")
    ext = json.load(open(a.extend)) if a.extend else {}
    rows = [list(P0[n]) + list(ext.get(n, [])) for n in names]
    n_prompt = [len(P0[n]) for n in names]
    lens = [len(r) for r in rows]
    offs = [0]
    for n in lens:
        offs.append(offs[-1] + n)
    T = offs[-1]
    sels = [sorted(set(pick(n_prompt[i], a.sel) + list(range(n_prompt[i] - 1, lens[i] - 1)))) for i in range(len(rows))]
    args = L.make_args(a.pack, max(lens))
    args.temperature = 0.0                                  # the drafter's samples: argmax
    layout = M.EngramLayout.from_args(args)
    disabled = L.K.validate(DEV)
    L.log(f"ref: {', '.join(f'{n} {k}' for n, k in zip(names, lens))} tokens · official ops "
          f"{'none' if 'all' in disabled else 'all but ' + str(sorted(disabled)) if disabled else 'all'}")
    # Engram hash ids per row: engram.py NgramHashState over the row from position 0 (text only: no image spans here)
    from engram import NgramHashState
    hasher = NgramHashState(args, layout, Tok(os.path.join(a.pack, "tokenizer.json")))
    hashes = [hasher(torch.tensor(r, device=DEV)[None], 0, None)[0].to(torch.int32).cpu() for r in rows]
    D = types.SimpleNamespace(rows=rows, lens=lens, offs=offs, T=T, hashes=hashes)
    src = L.Exl3Source(a.pack)
    ck = L.Ckpt(a.orig)
    ids = torch.tensor(sum(rows, []), device=DEV)
    S = src.ck.get("embed.weight")[ids].unsqueeze(1).repeat(1, args.hc_mult, 1).contiguous()
    Pm = torch.zeros(T, args.hc_mult, dtype=F32, device=DEV)
    Pm[:, 0] = 1.0
    shared = [{} for _ in rows]
    dumps = [dict(prompt_ids=torch.tensor(rows[i]), sel=torch.tensor(sels[i])) for i in range(len(rows))]
    gsel = torch.tensor(sum([[offs[i] + s for s in sels[i]] for i in range(len(rows))], []), device=DEV)

    def put(tag, x, per_row=None):
        for i in range(len(rows)):
            if per_row is not None:
                dumps[i][tag] = per_row[i].contiguous().cpu()
            else:
                k0 = sum(len(s) for s in sels[:i])
                dumps[i][tag] = x[k0:k0 + len(sels[i])].contiguous().cpu()
    main_hidden = []
    for li in range(args.n_layers):
        t0 = time.time()
        if li in layout.layer_ids:
            e = L.build_engram(args, layout, ck, li)
            table = L.TableRows(ck, li)
            L.run_engram({"pack": e}, table, {"pack": S}, {"pack": Pm}, D, layout.layer_ids.index(li))
            del e, table
            put(f"L{li}.engram", S[gsel])
        if li in args.dspark_target_layer_ids and a.drafter:
            main_hidden.append(S.mean(dim=1))                               # S [T, hc, 5120]: model.py h.mean(dim=2) of [B, T, hc, D]
        with torch.device(DEV):
            blk = M.Block(li, args, None)
        nat = load_pack_block(blk, src, f"layers.{li}.")
        L.run_attention(blk, S, Pm, D, shared)
        put(f"L{li}.attn", S[gsel])
        put(f"L{li}.pre_attn", Pm[gsel])
        attn = blk.attn
        # model.py keeps one window ring a layer (batch 1): after the rows ran in order it holds the LAST row's —
        # the long prompt's, listed last (slot = position mod 128)
        dumps[-1][f"L{li}.win"] = attn.window_kv_cache[0].cpu()
        L.run_ffn(blk, S, Pm, a.group)
        put(f"L{li}.ffn", S[gsel])
        put(f"L{li}.pre_ffn", Pm[gsel])
        if attn.is_kv_source or attn.is_index_source:
            r = attn.compress_ratio
            for i in range(len(rows)):
                st = shared[i]
                if attn.is_kv_source and "compress_kv" in st:
                    dumps[i][f"L{li}.cmp"] = st["compress_kv"][0].cpu()
                if "index_k" in st and attn.is_kv_source:
                    dumps[i][f"L{li}.idxk"] = st["index_k"][0].cpu()
                if attn.is_index_source and "topk" in st:
                    dumps[i][f"L{li}.topk"] = st["topk"][0][torch.tensor(sels[i], device=st["topk"].device)].cpu()
            del r
        del blk
        src.drop()
        L.PackW.clear()
        torch.cuda.empty_cache()
        L.log(f"layer {li}: {nat} natives · {time.time() - t0:.0f} s")
    nw = src.ck.get("norm.weight")
    norm = M.RMSNorm(args.dim, args.norm_eps).to(DEV)
    norm.weight.data = nw.to(norm.weight.dtype)
    W16 = src.decode("head", args.dim, args.vocab_size).t().contiguous()
    head = PackHead(W16)
    hid = L.final_features(S, Pm, norm, 0, T)
    put("hidden", hid[gsel])
    put("logits", head(hid[gsel][None], full_logits=True)[0])
    if a.drafter:
        mh = torch.cat(main_hidden, dim=-1)                                 # [T, 15360]
        for i in range(len(rows)):
            o, n = offs[i], lens[i]
            stages = []
            for j in range(args.n_mtp_layers):
                with torch.device(DEV):
                    b = M.DSparkBlock(args.n_layers + j, args)
                load_pack_block(b, src, f"mtp.{j}.")
                stages.append(b)
            main_proj_ranged(stages[0].main_proj)                           # the range rule (as the engine)
            emb = M.ParallelEmbedding(args.vocab_size, args.dim).to(DEV)
            emb.weight.data = src.ck.get("embed.weight").to(emb.weight.dtype)
            for b in stages:
                b.embed, b.head = emb, head
            yn = int(head(hid[o + n - 1][None, None], full_logits=True)[0, 0].argmax())
            x, main_x = stages[0].forward_embed(mh[o:o + n][None], torch.tensor([yn], device=DEV))
            pm = M.make_identity_pre_mix(x, args.hc_mult)
            for b in stages:                                                 # the prompt pass: rings only
                b(x, 0, pm, main_x)
            x, main_x = stages[0].forward_embed(mh[o + n - 1: o + n][None], torch.tensor([yn], device=DEV))
            pm = M.make_identity_pre_mix(x, args.hc_mult)
            for b in stages:
                x, pm = b(x, n - 1, pm, main_x)
            out_ids, lg, conf = stages[-1].forward_head(x, pm, torch.tensor([yn], device=DEV))
            dumps[i]["main_hidden"] = mh[o + max(0, n - 128): o + n].cpu()
            dumps[i]["draft.ids"], dumps[i]["draft.logits"], dumps[i]["draft.conf"] = \
                out_ids[0].cpu(), lg[0].float().cpu(), conf[0].float().cpu()
            del stages, emb
            src.drop()
            L.PackW.clear()
    from safetensors.torch import save_file
    for i, nme in enumerate(names):
        fn = os.path.join(a.out, f"{nme}{'-ext' if nme in ext else ''}.safetensors")
        save_file({k: v.contiguous() for k, v in dumps[i].items()}, fn,
                  metadata={"what": "dsv41_ref.py", "pack": os.path.abspath(a.pack), "kernels": a.kernels,
                            "n_prompt": str(n_prompt[i]), "fp16_nonfinite": str(L.STATS["fp16_nonfinite"])})
        L.log(f"{nme}: {len(dumps[i])} tensors → {fn}")
    L.log(f"done · {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
