// consts.h — DeepSeek-V4.1-Flash-1214's part of core/common.h (included at its end, namespace PLUS_NS = dsv41):
// config.json's numbers, the TP2 shares, the cache row formats, read by every kernel family and the step assembly.
// Math: docs/model.md (official inference/ of HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa: model.py, kernel.py,
// engram.py, vision.py). Placement: tools/tensor_table.py --world 2.
//
// Weight formats on this rank (the per-expert 2.8 EXL3 pack, exllamav3 v1.7.1 mul1 codebook — A16: fp16 activations
// through the Hadamard rotation; no activation quantization in front of an EXL3 linear):
//   EXL3   routed experts w1 / w3 (2.5 / 3 / 3.5 / 4 bits, one width an expert: config.json quantization_config.widths)
//          and w2 (3 / 3.5 / 4): this rank's half of every expert's intermediate (w1 / w3 output columns [1152r, +1152),
//          w2 input rows [1152r, +1152) → a partial sum) — kernels/moe (K1); the shared expert the same split, 4 bits
//          (39: 5); attention wq_a 5120→1280 and wkv 5120→512 whole, wq_b 1280→32768 its 32 heads, wo_a as 8 group
//          slices [4096 in → 1024 out] (groups [4r, 4r + 4)), wo_b 8192→5120 its input half (→ partial), 4 bits (19, 34: 5);
//          indexer wq_b 1280→4096 whole (6 bits; the indexer is replicated); head 5120→129280 its vocabulary half
//          (6 bits); the drafter's three stages 4 bits (main_proj 15360→5120 whole) — kernels/exl3 (common dense library)
//   BF16   (as stored) the router gate.weight [384, 5120] (product in fp32, model.py Gate), compressor wkv / wgate
//          [512, 5120] (ratio 2: weights and product fp32; ratio 1: bf16), indexer wk [128, 512] and weights_proj
//          [32, 5120], embed [129280, 5120], norms (applied in fp32), engram q_weight / k_weight [4, 5120], markov
//          embed / head [129280, 256] (head product fp32), confidence proj [1, 5376] (fp32), the vision tower
//   F32    attn_sink [64] (this rank's 32), gate bias / bias_vl [384], hc_*_fn [24, 20480] / base [24] / scale [3]
//   FP8    Engram wkv E4M3 [25600, 6144] + UE8M0 32×32 block scales (W8A8: the input on the E4M3 grid, 1×32 UE8M0
//          groups, amax ≥ 1e-4, scale 2^ceil(log2(amax / 448)) — kernel.py act_quant round_scale); the Engram tables
//          E4M3 [rows, 256] + UE8M0 [rows, 8] on NVMe (original shards 47 / 48, not in the pack — K5)
//   KV     window rows FP8 E4M3 + UE8M0 / 32 (528 B), compressed rows FP4 e2m1 + E4M3 / 16 (288 B), index keys FP4
//          e2m1 + UE8M0 / 32 (68 B) — the official cache formats (model.py act_quant / fp4_act_quant in place);
//          replicated on both ranks (no position split)
#pragma once
#include <cstdint>

namespace PLUS_NS {

// ---- model constants (config.json text_config; checked against the config at load) ---------------------------------
constexpr int kHidden = 5120, kLayers = 40, kVocab = 129280, kVocabHalf = kVocab / 2;  // 64,640
constexpr int kBos = 0, kEos = 1, kPad = 2;
constexpr int kImageTok = 129264;   // <｜deepseek_image｜>: every position of an image span (token types tell them apart)
constexpr float kEps = 1e-20f;      // rms_norm_eps: every RMSNorm of the text model, hc_mixes' rsqrt, the Engram gate
// ---- attention (64 heads × 512 = 448 nope + 64 rope, one shared latent KV row — MQA) --------------------------------
constexpr int kHeads = 64, kHeadDim = 512, kRope = 64, kNope = kHeadDim - kRope;
constexpr int kQLora = 1280, kOGroups = 8, kOLora = 1024;
constexpr int kOGroupIn = kHeads * kHeadDim / kOGroups;  // 4096: one wo_a group's input (8 heads)
constexpr int kWindow = 128;                             // sliding window: a query sees positions (t − 128, t]
// RoPE on the last kRope dims as adjacent pairs (model.py apply_rotary_emb: view_as_complex of pairs), the output's tail
// rotated back (inverse) after the attention. Layers with a compress ratio use YaRN at θ 160,000; ratio 0 (0, 1, the
// drafter) plain θ 10,000 without YaRN (model.py Attention.__init__)
constexpr float kRopeTheta = 10000.f, kCmpRopeTheta = 160000.f, kRopeFactor = 16.f;
constexpr int kRopeOrig = 65536, kBetaFast = 32, kBetaSlow = 1;
// compress_ratios: 0 at 0, 1 (window only); 2 at 2 … 19; 1 at 20 … 39; 0 for the three drafter stages
inline constexpr int cmp_ratio(int i) { return i < 2 ? 0 : i < 20 ? 2 : i < kLayers ? 1 : 0; }
// kv_source_layers: the layers that compress their own KV (and own the index keys); the rest read the latest source's
// cache (2 → 3 … 7, 8 → 9 … 13, 14 → 15 … 19, 20 → 21 … 39)
inline constexpr bool is_kv_source(int i) { return i == 2 || i == 8 || i == 14 || i == 20; }
inline constexpr int kv_owner(int i) { return i < 2 ? -1 : i < 8 ? 2 : i < 14 ? 8 : i < 20 ? 14 : i < kLayers ? 20 : -1; }
// index_source_layers: the layers that run an indexer; the others reuse the latest one's top-k (layers 2 … 39)
inline constexpr bool is_index_source(int i) {
  return i == 2 || i == 8 || i == 14 || i == 20 || i == 24 || i == 28 || i == 32 || i == 36;
}
inline constexpr int index_owner(int i) { return i < 2 || i >= kLayers ? -1 : i < 8 ? 2 : i < 14 ? 8 : i < 20 ? 14 : (i < 24 ? 20 : i - i % 4); }
// two-level top-k: layer 20 picks candidate blocks (2048 blocks of 8 compressed positions, its newest block pinned);
// the index sources after it (24, 28, 32, 36) score only inside them (model.py select_candidate_blocks)
constexpr int kCandSource = 20, kCandBlocks = 2048, kCandBlock = 8;
inline constexpr bool uses_candidates(int i) { return is_index_source(i) && i > kCandSource; }
// ---- indexer (index heads 32 × 128, top 512 compressed positions; keys from the kv source's latent) ----------------
constexpr int kIdxHeads = 32, kIdxDim = 128, kIdxTop = 512;
// ---- mHC (4 residual copies, 24 mixes: pre 4 · post 4 · comb 4 × 4, Sinkhorn 20) -----------------------------------
constexpr int kHc = 4, kHcDim = kHc * kHidden, kHcMix = (2 + kHc) * kHc, kSinkhorn = 20;
constexpr float kHcEps = 1e-6f;  // hc_eps: pre's + eps, the Sinkhorn normalisations (hc_mixes' rsqrt takes kEps)
// ---- MoE (384 routed top-6, sqrtsoftplus, bias picks only, weights renormalised × 1.5; one shared expert) ----------
constexpr int kExperts = 384, kTopK = 6, kExpInter = 2304, kSharedInter = 2304;
constexpr float kRouteScale = 1.5f, kSwigluLimit = 10.f;  // up clamped to ±10, gate to ≤ 10 (routed and shared)
// ---- Engram (layers 1 and 14, before the block: 2- … 4-grams × 8 heads = 24 hash columns × 256 → wkv → key ‖ value) -
constexpr int kEngramLayers = 2, kEngramNgram = 4, kEngramHeads = 8, kEngramHeadDim = 256;
constexpr int kEngramCols = (kEngramNgram - 1) * kEngramHeads;       // 24 (column c = (n − 2) · 8 + head, n = 2 … 4)
constexpr int kEngramIn = kEngramCols * kEngramHeadDim;               // 6144: wkv's input
constexpr int kEngramOut = (kHc + 1) * kHidden;                       // 25600: key (4 × 5120) ‖ value (5120)
constexpr int64_t kEngramRows[kEngramLayers] = {384006168, 384016682};
constexpr int kEngramVocab = 16000000, kEngramCompVocab = 99092;      // first prime > vocab − 1 …; compressed token map
inline constexpr int engram_index(int i) { return i == 1 ? 0 : i == 14 ? 1 : -1; }
// ---- DSpark drafter (3 stages under mtp.*, window-only attention, MoE 128 top-3, Markov head rank 256) ------------
constexpr int kDrStages = 3, kDrBlock = 5, kDrExperts = 128, kDrTopK = 3, kMarkovRank = 256;
constexpr int kDrNoise = 128799;                        // dspark_noise_token_id (<｜System｜>): block rows 1 … 4
constexpr int kDrTargets[3] = {37, 38, 39};             // main_hidden: these layers' block input, mean over the copies
constexpr int kDrafts = kDrBlock;                       // drafts a round (output_ids[1 … 5]); verify kDrafts + 1 rows
// ---- vision (32-layer ViT 1024 × 16 heads, patch 14, 3 × 3 aligner) -------------------------------------------------
constexpr int kVitLayers = 32, kVitDim = 1024, kVitHeads = 16, kVitInter = 2816, kPatch = 14, kDown = 3;
constexpr int kMaxImageTokens = 1024;

// ---- TP2 shares (rank r of kWorld; tools/tensor_table.py --world 2) -------------------------------------------------
constexpr int kWorld = 2;
constexpr int kHeadsR = kHeads / kWorld;                // 32 q heads [32r, +32): wq_b columns, attn_sink
constexpr int kQR = kHeadsR * kHeadDim;                 // 16,384
constexpr int kOGroupsR = kOGroups / kWorld;            // 4 wo_a groups [4r, +4) (their 32 heads are this rank's)
constexpr int kOLoraR = kOGroupsR * kOLora;             // 4,096: wo_b's input half → partial sum, fp32 all-reduce
constexpr int kExpInterR = kExpInter / kWorld;          // 1,152 = 9 Hadamard blocks: every routed expert's half
constexpr int kSharedInterR = kSharedInter / kWorld;    // 1,152: the shared expert's half (summed with the routed)
constexpr int kVocabR = kVocabHalf;                     // head columns [64640r, +64640) → all-gather of the logits
// replicated on both ranks: wq_a, wkv, q / kv norms, compressor, indexer (all 32 heads: no all-reduce of the scores),
// router, mHC, embed (whole), Engram wkv / q / k weights, the drafter's main_proj / markov embed / confidence

// ---- caches (replicated; every row addressed by absolute position, nothing rolled back: commit only moves history) --
constexpr int kWinRowBytes = 528;   // window KV: 512 e4m3 ‖ 16 ue8m0 (one scale per 32, over the RoPE'd row)
constexpr int kCmpRowBytes = 288;   // compressed KV: 256 B e2m1 (512 values, low nibble first) ‖ 32 e4m3 (one per 16)
constexpr int kIdxRowBytes = 68;    // index key: 64 B e2m1 (128 values) ‖ 4 ue8m0 (one per 32)
constexpr int kSpecRows = 64;       // rows of one sequence a decode-kind step at most (server/model.py VERIFY_ROWS)
constexpr int kWinRing = kWindow + kSpecRows;  // window ring rows a layer a slot (row = pos mod kWinRing)
// growing caches a token (per node, replicated): compressed rows 3 × ½ (2, 8, 14) + 1 (20) · 288, index keys
// 3 × ½ + 1 · 68 → 720 + 170 = 890 B
constexpr int kTokenBytes = (3 * kCmpRowBytes) / 2 + kCmpRowBytes + (3 * kIdxRowBytes) / 2 + kIdxRowBytes;
static_assert(kTokenBytes == 890, "cache bytes a token");
// the ratio-2 compressors' open groups (2, 8, 14), a record per group start: the even position q's kv ‖ score fp32
// (2 × 512) at record (q / 2) mod 64 — a verify step's rows each keep their own, so a rejected row's rollback still finds
// its pair's first half (K3 kernels/attn/csa.h kCsaStateFloats; 256 KiB a slot a layer). No open group at an even
// position (server/model.py CKPT_ALIGN 2: every prompt cut and checkpoint lands on one)
constexpr int kCmpStateFloats = 64 * 2 * kHeadDim;

}  // namespace PLUS_NS
