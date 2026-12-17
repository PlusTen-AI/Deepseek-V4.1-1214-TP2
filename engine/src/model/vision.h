// vision.h — DeepSeek-V4.1-Flash-1214's vision tower + aligner on this rank. TP2: the tower is replicated (every rank
// holds all its weights and runs every image itself — no collective inside; the same kernels on the same pixels give
// the same bits on every rank), bf16 as the checkpoint stores it (0.971 GB, tools/tensor_table.py: vision.*,
// aligner.*, image_start / image_newline / image_end `rep`).
// Behaviour = HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa inference/vision.py (ViT, Aligner) + model.py
// Transformer.encode_image / merge_image_embeddings (kernels/vision/tower.h has each op's float operations):
//
//   x      = pixels (the server's uint8 image [n_vit_h·14][n_vit_w·14][3], server/media.py = image_processor.load_image
//            before its normalization) → bf16((v / 255 − 0.5) / 0.5), patches (c, py, px) = 588 features
//   r      = bf16(patch_embed(x) + b)                                   [P][1024], P = n_vit_h · n_vit_w
//   32 ×   n = RMSNorm(r; norm1, 1e-6)
//          q ‖ k ‖ v = bf16(n · Wqkvᵀ + b);  q, k = rope2d(q, k)        16 heads × 64; pair (i, i + 32): rows i < 16,
//                                                                       columns i ≥ 16 (theta 10000)
//          r = bf16(r + bf16(attention(q, k, v) · Woᵀ + bo))            per image, bidirectional, scale 1/8 (vit::attn)
//          n = RMSNorm(r; norm2);  r = bf16(r + W2 · swiglu(W1 · n))    gate ‖ up = w1's halves (2816 each), no bias
//   n      = RMSNorm(r; vision.norm)
//   a      = bf16(W2a · gelu(bf16(W1a · unfold3x3(n) + b1)) + b2)      [L][5120]: the 3 × 3 cells row-major (zero pad)
//   span   = [image_start] + ([a row] × n_llm_w + [image_newline]) × n_llm_h + [image_end]   [R][5120]
// out() [R][5120] = the input embeddings of the image's R prompt rows (all carry id 129264 — image_token_id), in order.
// The text path's other image rules (model.py; model.cc applies them to the given rows): every span row routes with
// ffn.gate.bias_vl in place of ffn.gate.bias (all 40 layers' Gate, selection only), and is dead to Engram (gate 0 at
// layers 1 and 14; its position is DEAD in the n-gram history, so no n-gram reaches into a span).
//
// Memory: weights (bf16, 0.97 GB; the biased linears hold the bias as one more input column) and buffers of its own
// (out [1024][5120], the staging rows [stage_rows][5120], the pixel buffer); the call's activations (≤ 9,216 tower
// rows, ~0.2 GB) in the engine's prefill activations (the donors: free between steps), what does not fit there in
// buffers of its own.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "kernels/vision/tower.h"
#include "kernels/vision/vit.h"

namespace PLUS_NS {

class Vision {
 public:
  static constexpr int kMaxPatches = vis::kMaxPatches;  // tower rows an image (the processor's largest grid: 9,189)
  static constexpr int kMaxSpan = vis::kMaxSpan;        // span rows an image (vision_max_n_token)
  static constexpr int kMlpRows = 4096;                 // rows a pass of the tower MLP (its gate ‖ up buffer)
  struct Init {
    const Weights* w = nullptr;
    cudaStream_t s = nullptr;
    int stage_rows = 0;                              // staging rows (a prefill step's rows)
    std::vector<std::pair<void*, size_t>> donors;    // device memory free between steps (the engine's activations)
  };
  static bool present(const Weights& w);  // the table places vision.* on this rank (else no tower)
  explicit Vision(const Init& in);
  ~Vision();
  Vision(const Vision&) = delete;
  Vision& operator=(const Vision&) = delete;
  size_t weight_bytes() const { return wbytes_; }
  size_t own_bytes() const { return wbytes_ + obytes_; }  // weights + buffers of its own (device)

  // every rank (mirrored, the pixels in the call): one image, host uint8 [H][W][3] (H = n_vit_h · 14, W = n_vit_w · 14:
  // server/media.py Item.pixels) → out() [R][5120], R = n_llm_h · (n_llm_w + 1) + 2. Throws std::invalid_argument for a
  // size it does not take (not a multiple of 14, more than kMaxPatches patches or kMaxSpan span rows). Synchronizes the
  // stream before it returns (the caller's pixels are not kept).
  void encode(const uint8_t* rgb, int H, int W);
  const bf16* out() const { return out_; }
  int out_rows() const { return out_n_; }
  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n) (the next prompt step's given rows: model.h set_input_embeds)
  void stage(int r0, int n, int d0);
  const bf16* staging() const { return stage_; }
  int stage_rows() const { return stage_rows_; }

  // tests: copies of the last encode's stages (device bf16): "embed" (patch_embed out) [P][1024], "block<i>" (the
  // residual after block i, 0 … 31) [P][1024], "norm" (vision.norm out) [P][1024], "aligner" [L][5120], "span" [R][5120]
  void set_taps(bool on) { taps_on_ = on; }
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> taps() const;

 private:
  struct Block {
    Lin qkv, o, w1, w2;  // qkv / o with the bias column (K 1088)
    const bf16 *n1 = nullptr, *n2 = nullptr;
  };
  cudaStream_t s_ = nullptr;
  int stage_rows_ = 0;
  size_t wbytes_ = 0, obytes_ = 0;
  std::vector<void*> allocs_;
  std::vector<Lin> lins_;
  Lin patch_, aw1_, aw2_;  // patch embedding (K 640), aligner w1 (K 9280), w2 (K 5184), with their bias columns
  std::vector<Block> B_;
  const bf16 *norm_ = nullptr, *start_ = nullptr, *newline_ = nullptr, *end_ = nullptr;
  bf16* table_ = nullptr;  // the pixel table [256]
  float* inv_ = nullptr;   // the rope frequencies [16]
  // the call's buffers (donors or own)
  bf16 *R_ = nullptr, *A_ = nullptr, *N_ = nullptr, *Q3_ = nullptr, *O_ = nullptr, *G_ = nullptr, *H_ = nullptr;
  // persistent: the pixels, the attention tiles, the output, the staging rows
  uint8_t* pix_ = nullptr;
  int* tiles_ = nullptr;
  bf16 *out_ = nullptr, *stage_ = nullptr;
  int out_n_ = 0;
  bool taps_on_ = false;
  struct Tap {
    bf16* d = nullptr;
    size_t cap = 0;
    std::vector<long> shape;
  };
  std::vector<std::pair<std::string, Tap>> taps_v_;

  void* own(size_t bytes);
  const bf16* vec(const Weights& W, const std::string& name, size_t elems);  // a replicated bf16 tensor → device
  Lin lin_bias(const Weights& W, const std::string& m, int n, int k, int kp);  // <m>.weight [n][k] + <m>.bias [n] → K kp
  Lin plain(const Weights& W, const std::string& name, int n, int k);
  void lin(const Lin& L, const bf16* x, bf16* y, int M);  // row passes of ≤ linear.h kMaxRows
  void tap(const std::string& name, const bf16* src, long rows, long cols);
};

}  // namespace PLUS_NS
