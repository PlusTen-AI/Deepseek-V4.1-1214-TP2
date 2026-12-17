// tower.h — DeepSeek-V4.1-Flash-1214's vision-tower ops (model/vision.cc runs them; the attention is the common
// kernels/vision/vit.h vit::attn, the linears the common kernels/linear bf16 Lins). Behaviour = the model maker's
// reference, HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa inference/vision.py (ViT, Aligner) and
// inference/image_processor.py (load_image), with model.py Transformer.merge_image_embeddings for the span: the same
// float operations at the same rounding points (torch's bf16 module code: every op's result rounded to bf16, the
// fp32 work inside an op as written there, no FMA contraction where torch has none); the order of a row sum (RMSNorm
// statistics) and of a GEMM chain is ours (fixed). Every op is row-wise or per element: a row's bits never depend on
// the other rows of the call (deterministic, batch-invariant).
//
// Rows. One image a call: its n_vit_h × n_vit_w patches (14 × 14 px) row-major = P tower rows (patch p at row
// ph = p / n_vit_w, column pw = p % n_vit_w); the aligner's 3 × 3 cells over that grid (zero padded at the right /
// bottom to multiples of 3) row-major = L = n_llm_h × n_llm_w aligner rows (n_llm = ⌈n_vit / 3⌉); the image's prompt
// span = R = n_llm_h · (n_llm_w + 1) + 2 rows: [IMAGE_START] + ([IMAGE] × n_llm_w + [IMAGE_NEW_LINE]) × n_llm_h +
// [IMAGE_END] (image_processor.py image_token_types).
//
// Ops (per value, fp32 unless said; bf16(·) = round to nearest even):
//   pixels   x[p][c·196 + py·14 + px] = table[img[(ph·14 + py)·W + pw·14 + px][c]], table[v] = bf16((v / 255 − 0.5) /
//            0.5) (load_image: float32 / 255, then (x − 0.5) / 0.5, then .to(bfloat16)); column 588 = 1.0 (the patch
//            embedding's bias column), 589 … 639 = 0
//   linear   y = bf16(Σ_k x[k] · w[k] (+ bias · 1.0 as one more input column: kNormLd / kPatchLd / kAlignLd / kOutLd
//            rows)) — the common bf16 Lin chain (nn.Linear with its bias: one rounding at the end)
//   rms      r = bf16(r + a) when a is given (the residual add, block forward), then
//            y = bf16(w · (r · rsqrt(Σ(r · r) / 1024 + 1e-6)))   (vision.py RMSNorm: x.square().mean(), rsqrt, two
//            products; w = the stored bf16 weight in fp32); y rows of ld 1088 carry the bias column (1.0 at 1024)
//   rope     on q (columns 0 … 1023) and k (1024 … 2047) of a qkv row, per head (64 dims): pair i < 32 = dims (i, i + 32)
//            turns by f_i = fp32(ph) · inv[i] for i < 16, fp32(pw) · inv[i − 16] else; inv[j] = 1 / powf(10000, 2j / 32)
//            (get_vision_cos_sin on the GPU, fp32); (e, o) → (e·cos − o·sin, o·cos + e·sin) (products and sums each
//            rounded: apply_rotary), one bf16 rounding
//   attn     vit::attn: per image, 16 heads × 64, o = softmax(q kᵀ / 8) v, bidirectional (F.scaled_dot_product_attention)
//   swiglu   g = gate (columns 0 … 2815 of w1's output), u = up (2816 … 5631): h = bf16(bf16(g / (1 + expf(−g))) · u)
//            (F.silu on bf16, then the bf16 product)
//   unfold   u[l][c·9 + ki·3 + kj] = n[(3·bh + ki)·n_vit_w + 3·bw + kj][c] (0 past the grid), l = bh · n_llm_w + bw
//            (F.pad + F.unfold(3, stride 3)); column 9216 = 1.0 (w1's bias column), 9217 … 9279 = 0
//   gelu     y = bf16((x · 0.5) · (1 + erff(x · fp32(√½))))   (F.gelu exact, bf16 in / out); column 5120 = 1.0 (w2's
//            bias column), 5121 … 5183 = 0
//   span     out[0] = image_start, out[1 + i·(n_llm_w + 1) + j] = aligner row i·n_llm_w + j, out[1 + i·(n_llm_w + 1) +
//            n_llm_w] = image_newline, out[R − 1] = image_end (merge_image_embeddings; the learned vectors as stored)
#pragma once
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {
namespace vis {

constexpr int kPatch = 14, kPatchFeat = 3 * kPatch * kPatch, kPatchLd = 640;  // 588 features + bias column, to 64
constexpr int kDim = 1024, kHeads = 16, kHeadDim = 64, kDepth = 32, kInter = 2816, kGateUp = 2 * kInter;
constexpr int kQkv = 3 * kDim;               // q ‖ k ‖ v, head-major 64 each
constexpr int kNormLd = kDim + 64;           // rows that feed a biased linear (wqkv, wo): the bias column at 1024
constexpr int kDown = 3;                     // the aligner's cell side (vision_downsample_ratio)
constexpr int kAlignIn = kDim * kDown * kDown, kAlignLd = kAlignIn + 64;  // 9216 + bias column
constexpr int kOut = 5120, kOutLd = kOut + 64;                            // the LLM's hidden size (args.dim)
constexpr int kMaxPatches = 9216;  // tower rows a call: the processor's largest grid is 9,189 (1024 span rows)
constexpr int kMaxSpan = 1024;     // span rows an image (vision_max_n_token)
constexpr float kEps = 1e-6f;      // vision.py RMSNorm's eps
constexpr float kRopeTheta = 10000.f;

// the pixel table (host): table[v] = bf16 bits of ((float(v) / 255) − 0.5) / 0.5 — exact IEEE fp32 ops, then RNE
void pixel_table(uint16_t (&table)[256]);
// inv [16] fp32 (device): 1 / powf(10000, 2j / 32), computed on the GPU as the reference does (get_vision_cos_sin)
void rope_freqs(float* inv, cudaStream_t s);

// img uint8 [n_vit_h·14][n_vit_w·14][3] (device), table bf16 [256] (device) → x [P][kPatchLd]
void pixels(const uint8_t* img, int nvh, int nvw, const bf16* table, bf16* x, cudaStream_t s);
// r [P][1024] residual (in / out; a [P][1024] added first when given), w [1024] → y [P][ld] (ld 1088: the bias column
// written, ld 1024: none)
void rms(bf16* r, const bf16* a, const bf16* w, bf16* y, int ld, int P, cudaStream_t s);
// qkv [P][3072] in place: q and k of every head rotated; nvw = the grid's columns
void rope(bf16* qkv, int P, int nvw, const float* inv, cudaStream_t s);
// x [rows][ld]: column col = 1.0, col + 1 … ld − 1 = 0 (the attention output's bias column for wo: vit::attn writes
// columns < 1024 only)
void bias_col(bf16* x, int rows, int ld, int col, cudaStream_t s);
// gu [M][5632] → h [M][2816]
void swiglu(const bf16* gu, bf16* h, int M, cudaStream_t s);
// n [P][1024] (the final norm's rows, P = nvh · nvw) → u [L][kAlignLd]
void unfold(const bf16* n, int nvh, int nvw, bf16* u, cudaStream_t s);
// x [M][5120] → y [M][kOutLd]
void gelu(const bf16* x, bf16* y, int M, cudaStream_t s);
// a [L][5120] (the aligner's rows), start / newline / end [5120] → out [R][5120]
void span(const bf16* a, int nlh, int nlw, const bf16* start, const bf16* newline, const bf16* end, bf16* out,
          cudaStream_t s);

// ---- the engine hook (model.cc: the prompt rows whose input embedding is given) ------------------------------------
// e [M][H] bf16: e[rows[i]] = zero ? 0 : src[i] for i < n (rows device int [n], src [n][H]). H a multiple of 8.
// zero: the rank that adds nothing to a summed embedding (x + 0 = x through a bf16 all-reduce).
void put_rows(bf16* e, int H, const int* rows, int n, const bf16* src, bool zero, cudaStream_t s);

}  // namespace vis
}  // namespace PLUS_NS
