// dsp_mk.cuh — the Markov head's row forms for the DSpark chain kernels (dspark.cu k_markov_draw, dsp_head2.cu k_step /
// k_refine): a row v's bias Σ_r e_r · w_r as one lane chain over its 8 values (r = 8 lane + k: fp32 product, fmaf from
// k = 1) and the xor tree 16 … 1 (fp32 adds), × the row's scale for the int8 rows (P3351, one rounding). The lane's 8
// values of E[prev] are its own (k_markov_draw's e[b][8 lane + k]): held in registers (P3352) instead of read from
// shared memory at a stride of 8 words (an 8-way bank conflict a read) — the same values, the same chain.
// P3351's int8 rows are read with an L2 policy: evict_last on the chain's steps before its last (the 16.5 MB stay in
// L2 for the next step), evict_first on the last (they go first after it).
#pragma once
#include <cstdint>
#include <type_traits>

#include "core/common.h"
#include "kernels/dspark/dspark.h"

namespace PLUS_NS {
namespace dspmk {

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ uint64_t policy(int keep) {
  uint64_t p;
  if (keep) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
template <bool W8>
struct Row {
  using T = typename std::conditional<W8, uint2, uint4>::type;
  static __device__ __forceinline__ T load(const void* W, int v, int lane, uint64_t pol) {
    if constexpr (W8) {
      const int8_t* p = static_cast<const int8_t*>(W) + size_t(v) * kDspMarkov + 8 * lane;
      uint2 r;
      asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;" : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
      return r;
    } else {
      return *reinterpret_cast<const uint4*>(static_cast<const bf16*>(W) + size_t(v) * kDspMarkov + 8 * lane);
    }
  }
  static __device__ __forceinline__ void unpack(const T& raw, float (&wf)[8]) {
    if constexpr (W8) {
      const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
      for (int k = 0; k < 8; k++) wf[k] = float(q[k]);
    } else {
      const bf16* wv = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
      for (int k = 0; k < 8; k++) wf[k] = __bfloat162float(wv[k]);
    }
  }
  // the chain on the lane's 8 e values (e[k] = E[prev][8 lane + k])
  static __device__ __forceinline__ float bias(const float (&wf)[8], const float* e, float rs) {
    float s = __fmul_rn(e[0], wf[0]);
#pragma unroll
    for (int k = 1; k < 8; k++) s = __fmaf_rn(e[k], wf[k], s);
    s = wsum(s);
    if constexpr (W8) s = __fmul_rn(s, rs);
    return s;
  }
};

}  // namespace dspmk
}  // namespace PLUS_NS
