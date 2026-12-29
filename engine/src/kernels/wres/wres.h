// wres.h — the wide-residual library (contract): Mistral 5's residual as NS bf16 streams S = [x_0 … x_{NS−1}], each
// [T, H], with static sigmoid read / write / retention scalars a sublayer (not an input-dependent mix: kernels/mhc is
// the dynamic kind). One kernel a boundary: an optional write of the sublayer's output into the streams, then up to two
// reads of the new streams, each RMSNorm'd and stored bf16 and / or quantized as the next linear's MXFP8 activation
// (ActMxBc, kernels/gemm/gemm_act.cuh) — Mistral's fused write + read + norm + quant (vLLM fork @16916ca8,
// mistral_large5/nvidia/wide_residual.py:58-237, 503-577: _fused_wide_read_rms_norm_kernel), bit for bit but the order
// of the Σx² sum (ours below; the fork's is Triton's tl.sum tree). Header-only: a model's kernels/wres/wres.cu defines
// PLUS_WRES_H (H, a multiple of 256) and PLUS_WRES_NS before including wres_impl.cuh.
//
// Arithmetic of a row (fp32 unless said; σ_t = Triton's tl.sigmoid: 1 / (1 + ex2.approx(−x · fl(log2 e))) with
// div.full.f32 — the fork's write and retention factors; σ_r = div_rn(1, 1 + expf(−x)) — its read factors):
//   write (ω, κ logits fp32 [NS], max_forget mf as fp32):  u = fl(u1) [+ fl(u2)];  w_s = σ_t(ω_s) · 2;
//          ret_s = fma(σ_t(−κ_s), −mf, 1);  x_s' = bf16(fma(u, w_s, fl(x_s · ret_s)))  (in place)
//   init (instead of a write): x_s = the given row, every s (the embedding row, model.py:798)
//   read (ρ fp32 [NS], RMSNorm weight w bf16 [H], ε):  f_s = bf16(σ_r(ρ_s));  m = fma(f_{NS−1}, x_{NS−1}, … fma(f_0,
//          x_0, 0));  a = bf16(m);  v = div_rn(Σ a², H);  y = bf16(fl(a · rsqrtf(v + ε)) · w)  (no contraction)
//   quant (y as the next MXFP8 linear's activation): per 32 columns ActMxBc → e4m3 q + ue8m0 byte (gemm's layout)
//   Σ a² order: thread t holds columns 8t … 8t+7 (fl(a²) each, summed left to right), a warp's 32 sums by the xor
//   butterfly 16, 8, 4, 2, 1 (= the pairwise tree), the warp sums in warp order left to right. Fixed: one CTA a row,
//   no dependence on T or the other rows (batch-invariant, deterministic).
#pragma once
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {

struct ArRowsDesc;  // core/transport.h (kernels/comm/rdma_ar_dev.cuh)

struct WresWrite {
  const float* omega = nullptr;  // write logits fp32 [NS] (device; the checkpoint's bf16 widened)
  const float* kappa = nullptr;  // retention logits fp32 [NS]
  float max_forget = 0.1f;       // residual.wide_residual.retention.max_forget
  const bf16* u = nullptr;       // the sublayer's output bf16 [T, ldu] (after its all-reduce)
  int ldu = 0;
  const bf16* u2 = nullptr;  // a second output added in fp32 first (MoE: routed + shared), or null
  int ldu2 = 0;
};
struct WresRead {
  const float* rho = nullptr;  // read logits fp32 [NS]
  const bf16* w = nullptr;     // RMSNorm weight bf16 [H]
  float eps = 1e-5f;
  bf16* y = nullptr;  // normed rows bf16 [T, ldy], or null
  int ldy = 0;
  uint8_t* q = nullptr;   // MXFP8 rows e4m3 [T, ldq], or null
  uint8_t* qs = nullptr;  // their ue8m0 scales [T, ldq / 32] (gemm's mxfp8_a8 activation: GemmAct q / qs / ldq)
  int ldq = 0;
};

// S bf16 [T, lds] (lds ≥ NS·H; stream s of a row at s·H): init (x bf16 [T, ldx]: every stream = x) or a write (wr),
// then nr ≤ 2 reads of the streams as they are after it. Row strides multiples of 8 elements (ldq of 32 bytes),
// pointers 16-byte aligned. Programmatic launch (griddepcontrol.wait after the weights and factors).
void wres_step(bf16* S, int lds, int T, const bf16* init, int ldx, const WresWrite* wr, const WresRead* r, int nr,
               cudaStream_t s);
// tests: the factors a kernel uses for logits l [NS] (device fp32): out fp32 [4][NS] = w_s, ret_s (with max_forget),
// σ_r(l_s), f_s = bf16(σ_r(l_s))
void wres_factors(const float* l, float max_forget, float* out, cudaStream_t s);
// The step whose update is an all-reduce's result, in the transport's kernel (core/comm.h Comm::ar_rows → d: the
// pair's fused path, one CTA a row): the update rows (d's buffer, ld elements a row, H ≤ ld ≤ 2H) all-reduced in place
// (all_reduce_bf16's sums) and the step of wres_step(S, lds, T, nullptr, 0, wr, r, nr) with wr's update = the summed
// rows' first H columns (two 1: + their next H, the second output — wr->u / u2 are not read) — the same bits as the
// all-reduce followed by wres_step; two 2: ld 2H, the call's wire rows [the first H | this rank's half of the second
// (H / 2 at H + rank · H / 2)] (Comm::ar_rows wl = 1.5 H) — the first H summed, the second gathered by halves: the bytes
// the all-reduce of rows whose second part holds −0.0 in the peer's half gives (and that row's step). Launched as a
// programmatic dependent when d says so (P077)
void wres_ar_step(const ArRowsDesc& d, int two, bf16* S, int lds, const WresWrite* wr, const WresRead* r, int nr,
                  cudaStream_t s);
int wres_hidden();
int wres_streams();

}  // namespace PLUS_NS
