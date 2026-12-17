// engram.h — the device half of Engram (layers 1 and 14; official inference/model.py Engram + ParallelEngramEmbedding,
// docs/model.md "Engram"). Host half (hash, NVMe row store): engram_host.h. Per Engram layer and step of n rows:
//
//   rows   [W][n][24 / W][264]  the store's segments after the all-gather (engram_host.h "Split"; W 1: the store's own)
//   pack   rows → q e4m3 [n][6144] + qs ue8m0 [n][192]: the wkv activation, bitwise the official
//          embed-dequant → bf16 → act_quant(32, ue8m0) (pack_math.h); a dead row: q 0, qs 127
//   wkv    kv = q · wkvᵀ, FP8 W8A8 as stored (e4m3 [25600, 6144], ue8m0 per 32 × 32 → the common format GEMM's MXFP8
//          W8A8: the block scale repeated over its 32 rows, the k32 blocks chained into one fp32 accumulator; split 1,
//          so the decode and prefill kinds give the same bits), bf16 out. The output rows are permuted at upload
//          (rank r's half = rows [12800 r, 12800 (r + 1)): key copy c's and the value's dims [2560 r, 2560 (r + 1)),
//          5 × 2560 rows a half) so that
//            · prefill: the full weight on every rank, kv [n][2][5][2560] (wkv_prefill)
//            · decode: each rank its half (wkv_decode: half the weight bytes), kv_r [n][5][2560], then an all-gather of
//              the two halves → [2][n][5][2560] — both layouts read by gate through KvView, the same bits
//   gate   h [n][4][5120] bf16 (the hc stream, in place): per token and copy c over the 5120 dims
//            rstd = rsqrt(mean(h²) + eps) · rsqrt(mean(k_c²) + eps), dot = Σ (h · w_c) · k_c · rstd · 5120^−½
//            (w = q_weight · k_weight, fp32), g = σ(sign(dot) · sqrt(max(|dot|, 1e−6))), h = bf16(h + g · v)
//          a dead row (live 0: an image position) unchanged. Rounding points: products rounded (no FMA), sums per
//          thread over its 8 dims, the warp's butterfly (lane 0), then the 20 warps in order; rsqrt correctly rounded
//          (__frsqrt_rn), mean = sum · fl(1/5120), σ(x) = 1 / (1 + expf(−x)). One CTA a token: batch-invariant.
//   wait   the store's done flag (host-mapped) ≥ the step's sequence number (device), before the rows' copy: a
//          one-thread kernel (graph-capturable; the number comes with the step's inputs)
#pragma once
#include "core/common.h"
#include "kernels/engram/engram_host.h"
#include "kernels/gemm/gemm.h"

namespace PLUS_NS {
namespace engram {

constexpr int kDim = 5120;                 // dim
constexpr int kHc = 4;                     // hc_mult
constexpr int kKvN = kDim * (kHc + 1);     // 25600 wkv rows: key copies 0 … 3 ‖ value
constexpr int kK = kCols * kHeadDim;       // 6144 wkv columns
constexpr int kKB = kK / 32;               // 192 k32 blocks
constexpr int kHalfN = kKvN / 2;           // 12800 rows a rank's half
constexpr int kHalfD = kDim / 2;           // 2560 dims a half
constexpr float kNormEps = 1e-20f;         // config norm_eps

// ---- pack ----
// rows: device [W][n][24 / W][264]; live: device [n] or null; q [n][6144] e4m3, qs [n][192] ue8m0
void pack(const uint8_t* rows, int world, int n, const uint8_t* live, uint8_t* q, uint8_t* qs, cudaStream_t s);

// ---- wkv ----
struct Wkv {
  GemmLin full;     // all 25600 rows, permuted (prefill); empty when made with full = false
  GemmLin half[2];  // rank r's 12800 rows: views into full (never freed on their own), or rank's own upload
  float* wqk = nullptr;  // device fp32 [4][5120] = q_weight · k_weight
  bool own_halves = false;
};
// w: host e4m3 [25600][6144], s: host ue8m0 [800][192] (layers.{1,14}.engram.wkv.weight / .scale as stored);
// qw, kw: host bf16 bits [4][5120] (q_weight, k_weight). full: upload the whole weight (prefill + both halves as
// views; 157 MB a layer); else rank `rank`'s half alone (78.6 MB; prefill then takes the decode form).
Wkv wkv_make(const uint8_t* w, const uint8_t* s, const uint16_t* qw, const uint16_t* kw, bool full, int rank);
void wkv_free(Wkv& w);
// prefill kind: kv [n][25600] bf16 in the permuted order ([n][2][5][2560])
void wkv_prefill(const Wkv& w, const uint8_t* q, const uint8_t* qs, int n, bf16* kv, GemmWs& ws, cudaStream_t s);
// decode kind (verify / draft rows, ≤ 128 a launch): this rank's half kvh [n][12800] ([n][5][2560])
void wkv_decode(const Wkv& w, int rank, const uint8_t* q, const uint8_t* qs, int n, bf16* kvh, GemmWs& ws,
                cudaStream_t s);

// ---- gate ----
struct KvView {
  const bf16* p = nullptr;
  long row = 0;   // elements between tokens
  long half = 0;  // elements between the two halves
};
inline KvView kv_full(const bf16* kv) { return {kv, kKvN, kHalfN}; }                     // wkv_prefill's
inline KvView kv_gathered(const bf16* kv, int n) { return {kv, kHalfN, long(n) * kHalfN}; }  // [2][n][12800]
// h: [n][4][5120] bf16 at row stride ldh (elements; 0 = 20480), in place
void gate(bf16* h, long ldh, KvView kv, const float* wqk, const uint8_t* live, int n, cudaStream_t s);

// ---- wait ----
// done: host-mapped (cudaHostAlloc) uint64 the store sets to a request's seq; want: device uint64
void wait(const uint64_t* done, const uint64_t* want, cudaStream_t s);

}  // namespace engram
}  // namespace PLUS_NS
