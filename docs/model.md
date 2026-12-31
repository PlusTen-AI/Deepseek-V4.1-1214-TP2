# DeepSeek-V4.1-Flash-1214 — what one forward pass computes

The math the engine implements: the target model, the DSpark drafter, the vision tower, the chat protocol. The weights
we run are an EXL3 pack of the original checkpoint (format only; "Weights" below); everything else is the model
maker's behaviour, read from DeepSeek's own reference code.

## Sources

| what | where | commit |
|---|---|---|
| checkpoint (card, config, tokenizer, template, index, `inference/`, `encoding/`) | HF `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `1589ebaa` |
| **numerics: DeepSeek's reference** `inference/model.py` (1312 lines), `kernel.py` (TileLang kernels: activation quantization, sparse attention, Sinkhorn), `engram.py`, `vision.py`, `image_processor.py`, `generate.py` | same folder | `1589ebaa` |
| chat protocol: `encoding/encoding.py` (the card: "in case of any discrepancy, the `encoding` implementation is authoritative"), `encoding/test_encoding.py` (47 tests), `chat_template.jinja` (reference only) | same folder | `1589ebaa` |
| weights we run | the per-expert 2.8 EXL3 pack `Plus-Ten/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` (exllamav3, mul1) + the original shards 47 / 48 (Engram) | `b25bfb59` |

`m:` = `inference/model.py`, `k:` = `inference/kernel.py`, `e:` = `inference/engram.py`, `v:` = `inference/vision.py`,
`enc:` = `encoding/encoding.py`. The card names no serving engine's code as the reference (no vLLM / SGLang model file
shipped with this checkpoint); `inference/` is DeepSeek's own forward, so it is the numerics reference here. Where it
leaves a choice open (ties, accept rule, multi-row steps) our fixed rules are at the end.

## Shapes (config.json `text_config`)

| | |
|---|---|
| hidden | 5120; residual stream **4 copies (mHC), bf16** `[rows, 4, 5120]` (m:1261, 968) |
| layers | 40 + 3 DSpark stages (`mtp.0 … 2`) |
| attention | 64 heads × 512 (448 nope + 64 rope), **one shared latent KV row** (MQA); q low-rank 5120 → 1280 → 64 × 512; out grouped low-rank: 8 groups × (4096 → 1024) then 8192 → 5120 |
| window | 128 (every layer) |
| compression | ratio 0 at 0, 1 (window only); **2/1** at 2 … 19; **1** at 20 … 39 (config `compress_ratios`); compressed KV made only at the kv sources **2, 8, 14, 20**, the layers after each read its cache |
| indexer | at **2, 8, 14, 20, 24, 28, 32, 36** (index sources), 32 heads × 128, top 512; layer 20 also picks candidate blocks (2048 × 8) for 24 … 36; index keys made only at the kv sources |
| MoE | every layer: 384 routed, top 6, SwiGLU 5120 → 2304 → 5120, + 1 shared expert (same shape); `sqrtsoftplus`, `noaux_tc` bias, renormalised, × 1.5; SwiGLU limit 10 |
| Engram | before layers **1 and 14**: 2- … 4-grams × 8 heads (24 hash columns) × 256 from tables of 384,006,168 / 384,016,682 rows, FP8 |
| mHC | 4 copies, 24 mixes (pre 4, post 4, comb 4 × 4), Sinkhorn 20 iterations |
| vocab | 129,280; bos 0, eos 1, pad 2; image token 129264 |
| RoPE | last 64 dims, **adjacent pairs** (complex view, m:392-406); YaRN factor 16 over 65,536 at θ **160,000** on layers with a compress ratio (2 … 39); plain θ 10,000 (no YaRN) on 0, 1 and the drafter (m:681-697) |
| norms | RMSNorm, eps **1e-20** (`rms_norm_eps`), computed in fp32, weight × normalised, cast back (m:281-293) |
| drafter | DSpark: 3 stages (window-only attention, MoE 128 top 3), block 5, noise token 128799, targets 37 · 38 · 39, Markov head rank 256, confidence head |
| vision | ViT 32 × 1024 (16 heads), patch 14, 2D RoPE, SwiGLU 2816; aligner 3 × 3 unfold → 9216 → 5120 → 5120 |

## Weights we run (the pack's label = the format)

| tensors | stored as | op |
|---|---|---|
| routed experts w1 / w3 / w2 (every layer: one width an expert, `config.json quantization_config.widths`: up 2.5 / 3 / 3.5 / 4, down 3 / 3.5 / 4) | EXL3 mul1 | A16 (fp16 activations through the Hadamard rotation) |
| attention wq_a, wq_b, wkv, wo_a (8 group slices), wo_b; shared expert w1 / w3 / w2 | EXL3 4 (attention 19, 34: 5; shared 39: 5) | A16 |
| indexer wq_b (8 layers), head | EXL3 6 | A16 |
| drafter: every stage's linears, its experts, main_proj | EXL3 4 | A16 |
| router `gate.weight` [384, 5120] bf16, `gate.bias` / `bias_vl` fp32; compressor wkv / wgate / norm; indexer wk / k_norm / weights_proj; norms; embed; mHC (fp32); attn_sink (fp32); Markov embed / head, confidence proj; vision | as stored (the original's bytes) | as model.py: router and ratio-2 compressor in **fp32** (weights promoted, m:446-448, 813), ratio-1 compressor / wk / weights_proj bf16, Markov head and confidence fp32 (m:1008, 1096) |
| Engram wkv [25600, 6144] | FP8 E4M3 + UE8M0 32 × 32 (as stored) | **W8A8**: the input on the E4M3 grid in 1 × 32 groups (k:40-124 `act_quant`: amax ≥ 1e-4, scale 2^⌈log2(amax / 448)⌉ (UE8M0), x / s clamped ±448 → E4M3) |
| Engram tables | FP8 E4M3 [rows, 256] + UE8M0 [rows, 8] (as stored, NVMe) | rows dequantised on lookup: e4m3 · 2^s per 32 → bf16 (m:317-321) |

The original checkpoint's FP8 / FP4 linears quantise their input (W8A8 / W4A8, m:181-207); those are the original
format's activations. **Prompt chunks can run at that activation precision (model.py linear 181–198) — off by default**:
the pack's weights are EXL3, so this path also rounds the decoded weights to e4m3 once more (a rounding the original
does not have, rel rms ~3.7 % a linear) — below the original; an option (`prefill_8bit = "fp8"`). Then every EXL3 linear
of the table above (attention, shared, indexer wq_b) and the routed experts take their activation as act_quant does —
per row and 32-block along K (m:27 `fp8_block_size = 32`) a UE8M0 scale 2^⌈log2(fl(max(amax, 1e-4) · fl(1/448)))⌉ and
e4m3(x / s) — on the vector the pack's weights are stored against (after the EXL3 input rotation H128(x · suh)), the
decoded weights as e4m3 of their fp16 value (round to nearest even), the block-scale FP8 MMA (the 32-block's UE8M0 byte
as the activation's scale) with fp32 sums over k (serve.model.toml `prefill_8bit`, the common key's name, default
"off"). Decode, verify and the drafter stay A16 (bandwidth-bound: no gain). What stays from model.py regardless of the
weight format, as model behaviour or the official cache format: the window KV on the FP8 grid, the compressed KV and the
index keys / queries on the FP4 grid (below). The FP8 round trip of `o` before wo_a (m:786-787, a W8A8 activation of the
original wo_a) is **off by default** — the pack's wo_a is EXL3 A16, and the pack's KL was measured without it.

## One forward (rows in position order; the official prefill is one call at start_pos 0, decode one row a step)

### Embedding and the stream
`h = embed[ids]` (bf16); image spans: IMAGE slots ← aligner rows, START / END / NEW_LINE ← learned vectors (m:1231-1242).
`h` → 4 copies `[rows, 4, 5120]`; `pre_mix = one-hot(copy 0)` (m:1162-1166).

### Engram (before layers 1 and 14; e:129-184, m:296-365)
1. Token ids → compressed ids (`build_compressed_token_map`: NFKC · NFD · strip accents · lowercase · whitespace runs → " ",
   a lone space kept; 99,092 ids; a partial-UTF-8 token keyed by its raw form). Image-span positions are DEAD (−1).
2. For shift 0 … 3: the token at pos − shift, or the pad's compressed id when pos < shift or a DEAD lies at or after it
   within the n-gram (blocked is cumulative over shifts).
3. Per Engram layer ℓ: multipliers `m[ℓ][s] = 2·u + 1`, u from `numpy.random.default_rng(10007 · layer_id).integers(0,
   (int64_max // 99092) // 2, size=4)`. rolling = t0·m0; for n = 2 … 4: rolling ^= t_{n−1}·m_{n−1} (int64);
   column (n − 2)·8 + head: `rolling % prime[ℓ][n−2][head] + offset[ℓ][col]`. Primes: from 15,999,999 upward, the next
   prime not yet used, in order (layer, n-gram size, head); offsets = running sums (`tools/tensor_table.py
   --engram-layout` reproduces them; their sums equal `engram_num_embeddings`).
4. Rows → bf16 `[rows, 24, 256]` → flatten 6144 → wkv (W8A8 above) → key `[4, 5120]` ‖ value `[5120]`.
5. Per copy c: `w = q_weight[c] · k_weight[c]` (fp32), `rstd = rsqrt(mean(h_c²) + eps) · rsqrt(mean(key_c²) + eps)`,
   `dot = Σ_d h_c · w · key_c · rstd / √5120`, `gate = σ(sign(dot) · √max(|dot|, 1e-6))`; image positions gate 0.
   `h_c ← bf16(h_c + gate · value)` (fp32 inside).

### Block (m:970-996) — the pre mix lags one sublayer
```
attn_pre, attn_post, attn_comb = hc_mixes(h, hc_attn_*)          # from the stream before attention
x = attn_norm(hc_pre(h, pre_mix))                                  # pre_mix: the previous block's ffn_pre
h = hc_post(attention(x), h, attn_post, attn_comb)
ffn_pre, ffn_post, ffn_comb = hc_mixes(h, hc_ffn_*)               # from the stream before the FFN
x = ffn_norm(hc_pre(h, attn_pre))                                  # attn_pre: this block's, from before attention
h = hc_post(moe(x), h, ffn_post, ffn_comb)
return h, ffn_pre                                                  # ffn_pre collapses the next block's attention input
```
- `hc_mixes` (m:950-957, k:407-474): `x = h.flatten(4·5120)` fp32, `mixes = (x @ fn^T) · rsqrt(mean(x²) + 1e-20)` (24);
  `pre = σ(m[0:4]·scale0 + base[0:4]) + 1e-6`, `post = 2σ(m[4:8]·scale1 + base[4:8])`,
  `comb[j][k] = m[8 + 4j + k]·scale2 + base[…]` → softmax over k + 1e-6 → ÷ (column sum + 1e-6) → 19 × (÷ (row sum + 1e-6),
  ÷ (column sum + 1e-6)).
- `hc_pre(h, p) = bf16(Σ_c p_c · h_c)` (fp32 sum). `hc_post(y, h, post, comb)_k = bf16(post_k · y + Σ_j comb[j][k] · h_j)`.
- After layer 39: `h = hc_pre(h, last ffn_pre)` → norm → head (fp32 logits) (m:1271-1272).

### Attention (m:614-791)
- `qr = q_norm(wq_a(x))` (1280, bf16); `q = wq_b(qr)` → 64 × 512, RoPE on the tail at the row's position.
- Window KV: `kv = kv_norm(wkv(x))` (512), RoPE tail, **FP8 in place**: 1 × 32 UE8M0 groups over the whole 512 (scale
  2^⌈log2(amax/448)⌉, amax ≥ 1e-4), stored as the dequantised values → ring of 128 (cache row: 512 e4m3 ‖ 16 ue8m0).
  A row sees window positions (t − 128, t] (m:409-426).
- Compressor (kv sources 2, 8, 14, 20; m:429-485): ratio 1: `latent = norm(wkv(x))` (bf16 linear) for every row.
  Ratio 2: `x.float()`, `kv = wkv(x)`, `score = wgate(x)` (fp32 weights); each group of 2 consecutive rows j·2, j·2 + 1:
  `latent_j = Σ_i kv_i · softmax_i(score)` **per channel** (softmax over the 2 rows, each of the 512 dims separately) →
  bf16 → norm. A group exists once its last row is in; the open half waits in the state (decode, chunk ends).
  The latent stands for its group's **first** position: RoPE at position j·ratio.
- Index keys (kv sources, before the cache write; m:537-547): `k = k_norm(wk(latent))` (128), RoPE tail at j·ratio, **FP4
  in place** (1 × 32 UE8M0: amax ≥ 6·2⁻¹²⁶, scale 2^⌈log2(amax/6)⌉, e2m1 round-to-nearest, ±6). Stored 64 B e2m1 ‖ 4 ue8m0.
- Compressed KV (m:752-762): latent RoPE tail at j·ratio, **FP4 in place with E4M3 scales over 16** (amax ≥ 6·2⁻⁹,
  scale = e4m3(amax / 6)). Stored 256 B e2m1 ‖ 32 e4m3.
- Indexer (index sources; m:527-581): `q_idx = wq_b_idx(qr)` → 32 × 128, RoPE tail, FP4 in place (as the keys);
  `w = weights_proj(x) · 128^-½ · 32^-½` (32); `score[s, t] = Σ_h relu(q_idx[s,h] · k[t]) · w[s,h]`; positions not yet
  visible (t ≥ (pos + 1) // ratio) → −inf. Layer 20: candidate blocks first (below); 24 … 36: positions outside layer
  20's candidates → −inf. `topk = min(512, end // ratio)` by score, sorted into position order; an unreachable pick → −1.
  The layers between index sources reuse the latest source's picks (2 → 3 … 7, 8 → 9 … 13, 14 → 15 … 19, 20 → 21 … 23,
  24 → 25 … 27, …, 36 → 37 … 39).
- Candidate blocks (layer 20, m:584-611): block score = max over 8 positions; the block holding the newest visible
  position pinned (+inf); top 2048 blocks; −inf blocks dropped.
- Sparse attention (k:311-403): keys = the window rows ‖ the picked compressed rows (a layer reads its kv owner's cache);
  `s = q · k / √512` (fp32), online softmax over the picks, **sink**: the denominator gets `exp(attn_sink[h] − max)`, no
  value (m:640, k:382-385); a row with no valid pick gives 0. Output bf16; **RoPE tail rotated back** (inverse, m:782).
- Output: `o` per group of 8 heads (4096) → wo_a slice g → 1024 each → concat 8192 → wo_b → 5120 (RowParallel: fp32
  all-reduce then bf16, m:271-278).

### MoE (m:794-906)
- Router: `s = x.float() @ W.float()^T`, `σ = sqrt(softplus(s))` (fp32); the 6 experts with the largest `σ + bias`
  (image-span rows: `bias_vl`); weights = their σ (unbiased) ÷ (Σ + 1e-20) × 1.5.
- Expert e: `g = w1(x)`, `u = w3(x)` (fp32); `u = clamp(u, ±10)`, `g = min(g, 10)`; `a = silu(g) · u · weight_e` — **the
  routing weight multiplies before w2**; `y_e = w2(bf16(a))`. Shared: the same without a weight.
- `y = Σ_e y_e` in fp32 in expert-id order (m:895-902), all-reduce (fp32), `+ shared`, → bf16.

### Positions, caches, steps
- Caches a sequence: window ring per layer (128 rows × 528 B), compressed KV of 2 / 8 / 14 (one row per 2 tokens) and
  20 (one per token) × 288 B, index keys of the same four × 68 B → **890 B a token**, plus the ratio-2 compressors'
  open-group records (an even position's fp32 kv ‖ score [2 × 512] at record (q / 2) mod 64 — verify rows keep their own;
  none open at an even position).
- Official steps: one prefill call at position 0, then one row a decode step (`generate.py`). The engine runs prompt
  chunks and multi-row verify steps with the same per-token meaning: row t sees exactly what a one-row decode at t would
  see (window (t − 128, t], compressed groups complete by t, picks from those). Row-wise everything else.

## Bounded replay — layers 20 … 39 on the prompt's tail only (exact) [analysis; the gate checks it]

What a layer L ≥ 21 reads from other positions is only (a) its own window KV rows (t − 128, t], made from **its own
input** at those rows, and (b) layer 20's compressed KV / index keys and the picks of 20 / 24 / 28 / 32 / 36, which are
row-wise functions of that row and layer 20's cache. Nothing in 21 … 39 writes a cache another layer reads (the kv
sources are 2, 8, 14, 20; 21 … 39 own only their window ring), and mHC, the MoE, the router and every norm are row-wise.
So for a prompt of N rows, define I_L = rows whose input to layer L is needed and O_L = rows whose output is needed:
- O_39 = {N − 1} (the logits) — and the decode state needs I_39 ⊇ [N − 128, N) (layer 39's ring).
- I_L = O_L widened back by 127 (the window) ∪ [N − 128, N) (layer L's own ring); O_{L−1} = I_L.
- ⇒ O_{39−m} = 128 + (m − 1)·127 rows for m ≥ 1: layer 38 128, 37 255, …, layer 20's attention / MoE 2,414 rows; layer
  20's **input** for every row (its compressor and index keys over the whole prompt), layers 0 … 19 for every row.
- The drafter's prompt pass reads layers 37 · 38 · 39's inputs at the last 128 rows (its rings, m:1046-1054) — inside I.
Layer-rows of attention + MoE in 20 … 39: 24,150 instead of 20·N. Exact as long as every kernel's row result does not
depend on which other rows share the call (batch-invariant — the engine's rule). A prompt-end checkpoint or any
mid-prompt checkpoint p needs the same triangle ending at p (its rings); a chunk boundary inside the triangle runs those
rows of 20 … 39 in the chunk that holds them. With the server's optional `fill_more` call (on by default): a chunk
whose end state only the next chunk reads (no checkpoint there) and whose next chunk reads ≥ 2,541 rows leaves its
triangle out —
that next chunk's layer 20 + k starts at its end − 128 − (19 − k) · 127 ≥ its own start with every row's window floored
there, so it reads no ring row of 20 … 39 below it; its rows, rings and logits are the bits of the triangle-per-chunk read.

## DSpark drafter (m:1022-1159, 1277-1285; three stages under `mtp.*`)
- `main_hidden` = concat over targets 37, 38, 39 of `mean_c h_c` at **the block's input** (after any Engram; bf16).
  `main_x = main_norm(main_proj(main_hidden))` (15360 → 5120).
  **main_proj's input range (ours):** the main hidden is the raw stream before any norm and reaches ~2.1e5
  (29 of 32,768 calibration positions past 65,504); the official main_proj is FP8 with a scale every 128 values (no
  range limit), but the pack's EXL3 main_proj takes fp16 activations (inf → NaN through the drafter). So a row goes in
  divided by 2^k, `k = max(0, ceil(log2(max|x| / 65504)))` (one k over the whole 15,360 row; for bf16 x exactly
  `max(0, e − 15)`, e the row max's exponent), and main_proj's output is multiplied by 2^k before main_norm — exact
  (a power of two, a linear map): the official values; rows in range are untouched, bit for bit. The conversion
  (`quant.py main_x_of`), the reference (`dsv41_ref.py main_proj_ranged`) and the engine (`dspark.h dsp_main_in` +
  `dsp_rms_f32`'s row scale) run this one rule. (Clamping to ±65,504 instead would not give the official values.)
- Prompt pass (start_pos 0): each stage only fills its window ring with `kv_norm(wkv(main_x))` (RoPE at the row, FP8) of
  the last 128 rows.
- A round after the target's row at position p (its main_hidden; the token it sampled, y_{p+1}): block ids
  `[y_{p+1}, noise × 4]` at positions p + 1 … p + 5 → embed → 4 copies; each stage is a Block whose attention writes the
  main row of p at ring slot p mod 128 and lets each of the 5 block rows see the ring's min(128, p + 1) rows **and all 5
  block rows** (not causal inside the block); MoE 128 top 3, no VL bias; mHC as the target. Last stage: `x = hc_pre(h)`,
  logits = head(norm(x)) (the target's head); block row i predicts position p + 2 + i.
- Markov head, sequential in the block: for i = 0 … 4: `logits_i += markov.head(markov.embed(out_i))` (fp32), `out_{i+1}
  = sample(logits_i, T)` (out_0 = y_{p+1}) → **5 drafts** y_{p+2} … y_{p+6}. Confidence `c_i = proj([x_i ‖ markov_embed_i])` (fp32, 5376 → 1).
- The accept rule and the use of the confidence are out of scope of the release (m:129-130) — ours below.

## Vision (v:1-119, image_processor.py)
Resize / pad (gray 127) to multiples of 14 within 1024 LLM tokens (min 295,936 px), pixels → (x/255 − 0.5)/0.5 bf16;
patches 14 × 14 × 3 → linear (+bias) 588 → 1024; 32 blocks: `x += wo(attn(norm1 x))` (RMSNorm eps 1e-6, full
bidirectional SDPA over the image, 16 heads × 64, 2D RoPE on halves: h positions then w, θ 10,000, rotate-half form),
`x += w2(silu(g) · u)` (w1 → 2 × 2816, no bias); final norm. Aligner: pad to multiples of 3, 3 × 3 unfold → 9216 →
`w2(gelu(w1 x))` (bias, exact gelu) → 5120. Span: `[START] ([IMAGE] × w + [NEW_LINE]) × h [END]`, every position id 129264;
the whole span is an image position for the router (`bias_vl`) and the Engram (DEAD, gate 0).

## TP2 (tools/tensor_table.py --world 2; engine/src/model/consts.h)
- Heads 32 / 32 (wq_b columns, attn_sink, wo_a groups 4 / 4) → wo_b input half → fp32 all-reduce of the fp32 partials
  (model.py at its MP 8 rounds each rank's partial to bf16 first; that form at our world 2 failed the reference gate).
- Replicated: wq_a / q_norm / wkv / kv_norm (one latent row), compressor, indexer (all 32 heads on each rank: no
  all-reduce of the scores), router, mHC, norms, embed, Engram wkv / q / k, every cache (window, compressed, index keys).
- Experts and the shared expert: half of every intermediate (1152) a rank → routed + shared partials summed in fp32, one
  all-reduce (model.py: expert-parallel routed sum with each expert's w2 output rounded to bf16, all-reduce, then + the
  replicated shared expert's bf16 output — ours keeps the fp32 partials of the intermediate halves: the same terms
  without those roundings).
- Head: vocabulary halves → all-gather of the fp32 logits. Engram tables by head (heads 0–3 / 4–7 of every n-gram size).
- Collectives a layer: attention out, MoE out (+ the two Engram layers, the head's gather). Each a fixed rank order.

## Our fixed rules (the reference leaves these open)
- top-k ties (indexer 512, candidate blocks 2048, router 6): the lower index first.
- Indexer scores in model.py's dtypes (m:556-558): bf16 dot, relu, bf16 · w, the heads summed in fp32 and rounded to bf16 once (torch's bf16 sum); our fixed rule is only the order of that fp32 sum and the ties (score, then the lower entry).
- Accept: a draft is kept when the target's sample at that row equals it; sampling noise `f(seed, position, id)` (Gumbel),
  the same for drafter and target (one rule at every temperature; T 0 is argmax).
- Draft length: the confidence head and the round-cost table, no fixed count.
- Chunked prefill and multi-row verify: per-token meaning as above.

## Notes
- Decode index keys of 2 / 8 / 14: in this model.py an index-key owner sets `shared_attn.index_k` to **its own** cache on
  every call (m:548-549), whether or not its group completed this step; layers 24 … 36 read layer 20's. The engine
  follows this file (DeepSeek's serving behaviour), not a reading where 2 / 8 / 14 score against layer 20's previous
  key at even decode positions.
- `generation_config.json` is not in the repo: defaults from the card (T 1.0, top_p 1.0, context 1M, max_tokens ≥ 256K).
- Weight quirks of 1214 that are not engine bugs (the model card): very short prompts without thinking, repeated
  plain-colour images, dependent tool calls in one turn.

## Chat protocol (encoding/encoding.py, ported in server/dsv41_proto)
- `<｜begin▁of▁sentence｜>` + per message: system `<｜System｜>`, user `<｜User｜>`, mid-conversation system
  `<｜System｜>` (opens a turn like a user), `<｜latest_reminder｜>`, tool results merged into the next user message as
  `<tool_result>…</tool_result>` blocks (sorted by call order); after the last turn-opening message `<｜Assistant｜>` +
  `<think>` (thinking) or `</think>` (chat). Thinking prompt prefix (index 0 only): `Reasoning Effort: N (range 1-100, …)`.
- Assistant: `{reasoning}</think>{content}\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="…">\n<｜DSML｜ parameter name="k"
  string="true|false">v</｜DSML｜ parameter>…</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>`; earlier turns'
  reasoning dropped unless tools are present. Control tokens only where the encoder puts them (`_Prompt` spans); in an
  assistant's text the 8 grounding markers are tokens too; any other control spelling in client text is plain text.
- Efforts (served): minimal 25, low 50, medium 62, high 75 (default), xhigh 88, max 100.
