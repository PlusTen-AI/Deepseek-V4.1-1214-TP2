// vit.h — vision-tower blocks shared by the engines (the ViT encoders of multimodal checkpoints), library code with the
// shapes as arguments. First member: the bidirectional per-sequence attention of GLM-5.3-Flash's tower (its
// kernels/vision k_attn, moved here unchanged in arithmetic; GLM-5.3-Flash calls this one now), also
// Inkling-2-Small's (16 heads × 64, TP2: 8 a rank), DeepSeek-V4.1-Flash's (16 × 64) and Mistral 5 Nano's Pixtral
// tower (16 heads × 128: AttnShape::head_dim 128, the same kernel with the head dimension as a template constant).
//
//   attn   per sequence (one image / one video temporal group: rows [start, start + len) of the call), per head h:
//          o = softmax(q kᵀ / √d) v over the sequence's own rows, no mask, d = head_dim (64 or 128) — S fp32 (one
//          m16n8k16 bf16 MMA chain over the d dims), the online softmax fp32 in exp2 (scale d^-½ · log2 e,
//          ex2.approx), P rounded to bf16 for the PV MMA and its fp32 sums for the denominator (FlashAttention-2's
//          form), o = bf16(acc / l). Keys in 64-row tiles in ascending order: a row's bits depend only on its
//          sequence's rows (never on the other sequences of the call or the tiling of the queries).
//          head_dim 64: the kernel as it was before head_dim existed, bit for bit (same loads, MMAs and float
//          operations in the same order; only its shared memory moved from static to dynamic).
//          head_dim 128: the same tile loop with 16 chunks of 16 B a row (the swizzle on the chunk's low 3 bits), 8
//          k-steps for S, 16 output n-tiles; scale fp32(fp32(128^-½) · log2 e) (FlashAttention's softmax_scale_log2);
//          80 KiB of shared memory a CTA (one CTA an SM).
//
// Day-1 checklist (docs/ladder.md): Family: vision attention  Format: bf16  Regimes: prefill only (a tower runs between
// steps, one call a layer); one CTA per (64 query rows, head), 4 warps × 16 rows, K / V double-buffered by cp.async.
// No PDL / graph (an encode is a few hundred launches on one stream).
#pragma once
#include "core/common.h"

namespace PLUS_NS {
namespace vit {

constexpr int kHeadDim = 64;  // the attention's default head dimension (q, k, v, o); AttnShape::head_dim picks 64 or 128
constexpr int kQTile = 64;    // query rows a tile (attn_tiles)

// A qkv row holds q of every head of the call, then k, then v (head h's head_dim values at h · head_dim from each
// part's column); an output row o holds head h at h · head_dim.  GLM (one GPU, 16 heads): {16, 3072, 1024, 2048, 1024};
// Inkling-2-Small TP2 (8 heads a rank): {8, 1536, 512, 1024, 512};  Mistral 5 Nano (16 × 128): {16, 6144, 2048, 4096,
// 2048, false, false, 128}.
struct AttnShape {
  int heads = 16;
  long ld_qkv = 3072;           // elements a qkv row
  long off_k = 1024, off_v = 2048;  // columns of head 0's k / v (q at 0)
  long ld_o = 1024;             // elements an output row
  // P901 vit_p32 (default off; the model turns it on): P carried as a bf16 pair (hi + the remainder) through two PV
  // MMAs — P to ~16 bits instead of bf16's 8, near PyTorch's math SDPA (fp32 P · fp32 V, the official towers' 3D
  // scaled_dot_product_attention); off: the form above, bit for bit
  bool p32 = false;
  // P902 vit_p16 (default off; wins over p32): P in fp16 (11 bits) and V converted bf16 → fp16 in registers (exact for
  // |v| < 65,520 above fp16's subnormal range), one PV MMA — P901's precision class at the base's MMA count
  bool p16 = false;
  int head_dim = kHeadDim;  // 64 (the default: every caller before 128 existed) or 128
};

// Host: one tile a 64-query-row piece of each sequence: int4 {sequence start row, sequence rows, q0, 0} into tiles
// (4 ints × cap); returns the count (fails above cap). seq_rows: the call's sequences in row order.
int attn_tiles(const int* seq_rows, int nseq, int* tiles, int cap);
// qkv [rows][ld_qkv] bf16, o [rows][ld_o] bf16 (device), tiles: device copy of attn_tiles' ints.
void attn(const AttnShape& sh, const bf16* qkv, bf16* o, const int* tiles, int ntiles, cudaStream_t s);

}  // namespace vit
}  // namespace PLUS_NS
