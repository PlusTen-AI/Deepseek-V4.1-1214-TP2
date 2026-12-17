// csa_dev.cuh — device helpers of DeepSeek-V4.1's attention and indexer kernels (csa.cu, indexer.cu): the RoPE
// frequencies and rotation, RMSNorm of a warp's row, the ratio-2 pooling — each the official op's arithmetic (model.py
// lines below) in a fixed order. Reductions (RMSNorm's sum of squares) are ours: lane-sequential, then the warp
// butterfly xor 16, 8, 4, 2, 1 (the reference's own reduction order differs in the last bits — the gate's business).
#pragma once
#include <cuda_bf16.h>

#include "core/common.h"
#include "kernels/latent/dev.cuh"

namespace PLUS_NS {

// model.py precompute_freqs_cis 376-386, on the GPU as torch computes it there: e = fl(2i · fl(1/64)) (exact),
// f = 1 / powf(base, e) (IEEE); YaRN: ramp = clamp((i − low) · inv_span, 0, 1), smooth = 1 − ramp,
// f = (f · fl(1/16)) · (1 − smooth) + f · smooth (separate roundings: one torch op each)
__device__ __forceinline__ float rope_freq(int i, float base, bool yarn, float low, float inv_span) {
  const float e = __fmul_rn(float(2 * i), 1.0f / 64.0f);
  float f = __fdiv_rn(1.0f, powf(base, e));
  if (yarn) {
    const float ramp = fminf(fmaxf(__fmul_rn(__fsub_rn(float(i), low), inv_span), 0.f), 1.f);
    const float smooth = __fsub_rn(1.f, ramp);
    f = __fadd_rn(__fmul_rn(__fmul_rn(f, 1.0f / 16.0f), __fsub_rn(1.f, smooth)), __fmul_rn(f, smooth));
  }
  return f;
}
// apply_rotary_emb's complex64 product (a + bi)(c + si) as torch's compiled op contracts it: re = fma(a, c, −(b·s)),
// im = fma(b, c, a·s) (Pico ds41f engine/attn/attn_common.cuh rope_pair, MIT — bit-exact against model.py on GB10);
// the inverse rotation passes −s (freqs_cis.conj())
__device__ __forceinline__ void rope2(float& x0, float& x1, float c, float s) {
  const float re = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
  const float im = __fmaf_rn(x1, c, __fmul_rn(x0, s));
  x0 = re, x1 = im;
}
// 8 pairs (16 values, bf16 values in v) of a rope tail with the row's table cs[p0 …], rounded to bf16 (y.copy_)
__device__ __forceinline__ void rope16(float (&v)[16], int p0, const float2* cs, bool inverse) {
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const float2 c = cs[p0 + k];
    rope2(v[2 * k], v[2 * k + 1], c.x, inverse ? -c.y : c.y);
    v[2 * k] = latent::rbf(v[2 * k]), v[2 * k + 1] = latent::rbf(v[2 * k + 1]);
  }
}

__device__ __forceinline__ void load16(const bf16* p, float (&v)[16]) {
  const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 8; i++) v[2 * i] = latent::bf_lo(w[i]), v[2 * i + 1] = latent::bf_hi(w[i]);
}

// RMSNorm (model.py 288-293) of a 512-row held by one warp (lane: 16 values), weight w16 (the lane's 16): sum of squares
// lane-sequential then the butterfly; r = rsqrtf(sum · (1/512) + 1e-20); v = bf16(w · (v · r))
__device__ __forceinline__ void rms16_warp(float (&v)[16], const bf16* w16, int lane) {
  (void)lane;
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) sq = __fadd_rn(sq, __fmul_rn(v[i], v[i]));
  sq = latent::warp_sum(sq);
  const float r = rsqrtf(__fadd_rn(__fmul_rn(sq, 1.f / 512.f), kEps));
  float w[16];
  load16(w16, w);
#pragma unroll
  for (int i = 0; i < 16; i++) v[i] = latent::rbf(__fmul_rn(w[i], __fmul_rn(v[i], r)));
}

// the ratio-2 pooling of one dim (model.py 475 / 482): softmax over the group's two scores (fp32: e = expf(s − max),
// p = e / (e0 + e1)), Σ kv · p, then bf16 (kv.to(dtype), 485)
__device__ __forceinline__ float pool2(float kv0, float s0, float kv1, float s1) {
  const float m = fmaxf(s0, s1);
  const float e0 = expf(__fsub_rn(s0, m)), e1 = expf(__fsub_rn(s1, m));
  const float sum = __fadd_rn(e0, e1);
  return latent::rbf(__fadd_rn(__fmul_rn(kv0, __fdiv_rn(e0, sum)), __fmul_rn(kv1, __fdiv_rn(e1, sum))));
}

}  // namespace PLUS_NS
