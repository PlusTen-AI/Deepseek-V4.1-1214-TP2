// delta_stamp.cuh — test-only cycle stamps for delta_pfw.cuh (compiled only with -DPLUS_DELTA_STAMP: test_delta
// --stamp). The default build never includes this file. Per CTA, lane 0 of the recurrence warp 0 and of producer
// warps 0 and 15 add up clock deltas of their stages over the call; launch_pfw copies them out and prints a summary when
// the environment variable <XX>_DSTAMP is set (its value = the mode: 0 normal, 1 producers prepare chunks 0–1 only
// (the recurrence alone: later chunks reuse stale rows — numbers only, the outputs are not the kernel's), 2 the
// recurrence skips prod_token (the producers alone)).
// Token stamps wait on a value (a predicated clock read on a NaN test of it): the stage ends when that value exists.
#pragma once
#include <cstdlib>

#include "core/names.h"

namespace PLUS_NS {
namespace delta {

constexpr int kDstCta = 256, kDstSlots = 32;
// slots: recurrence 0 total, 1 chunk wait (stage full), 2 tokens, 3 loads, 4 dots, 5 row_sum8, 6 δ, 7 S update,
//        8 o store + loop; producer warp 0 at 16, warp 15 at 24: 0 total, 1 raw rows wait, 2 stage free wait, 3 conv +
//        e^g / β, 4 l2norm, 5 Gram, 6 copies issue
__device__ unsigned g_dst[kDstCta][kDstSlots];
__device__ int g_dst_mode;

__device__ __forceinline__ unsigned dst_clk() {
  unsigned t;
  asm volatile("mov.u32 %0, %%clock;\n" : "=r"(t)::"memory");
  return t;
}
__device__ __forceinline__ unsigned dst_clk_dep(float x) {  // the clock once x exists
  unsigned t;
  asm volatile(
      "{\n .reg .pred p;\n setp.nan.f32 p, %1, %1;\n @!p mov.u32 %0, %%clock;\n @p mov.u32 %0, 0;\n}\n"
      : "=r"(t)
      : "f"(x)
      : "memory");
  return t;
}

// prod_math (delta.cuh) value for value, with stamps into acc[3 … 7] (acc[3]: from t_prev to the operands' arrival)
template <class P, int RM, int R>
__device__ __forceinline__ void prod_token_st(float4 (&S)[RM][4], const float* q, const float* k, const float4 (&ee)[4],
                                              const float* sc, const float* v, int rb, int p, float (&o)[RM],
                                              unsigned& t_prev, unsigned (&acc)[kDstSlots]) {
  using K = Shape<P>;
  constexpr int U = K::U;
  float4 kk[U][4], qq[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    qq[j] = reinterpret_cast<const float4*>(q)[p + 8 * j];
#pragma unroll
    for (int u = 0; u < U; u++) kk[u][j] = reinterpret_cast<const float4*>(k + u * kD)[p + 8 * j];
  }
  float vv[U][RM];
#pragma unroll
  for (int m = 0; m < RM; m++)
#pragma unroll
    for (int u = 0; u < U; u++) vv[u][m] = v[u * R + rb + 4 * m];
  unsigned t = dst_clk_dep(kk[U - 1][3].w + qq[3].w + ee[3].w + sc[K::NSC - 1] + vv[U - 1][RM - 1]);
  acc[3] += t - t_prev, t_prev = t;
  float a[U][RM], aq[RM], pre[U + 1][RM];
#pragma unroll
  for (int m = 0; m < RM; m++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      S[m][j].x = __fmul_rn(S[m][j].x, ee[j].x), S[m][j].y = __fmul_rn(S[m][j].y, ee[j].y);
      S[m][j].z = __fmul_rn(S[m][j].z, ee[j].z), S[m][j].w = __fmul_rn(S[m][j].w, ee[j].w);
    }
#pragma unroll
    for (int u = 0; u < U; u++)
      pre[u][m] = (dot4(S[m][0], kk[u][0]) + dot4(S[m][1], kk[u][1])) + (dot4(S[m][2], kk[u][2]) + dot4(S[m][3], kk[u][3]));
    pre[U][m] = (dot4(S[m][0], qq[0]) + dot4(S[m][1], qq[1])) + (dot4(S[m][2], qq[2]) + dot4(S[m][3], qq[3]));
  }
  t = dst_clk_dep(pre[U - 1][RM - 1] + pre[U][RM - 1]);
  acc[4] += t - t_prev, t_prev = t;
#pragma unroll
  for (int m = 0; m < RM; m++) {
#pragma unroll
    for (int u = 0; u < U; u++) a[u][m] = row_sum8(pre[u][m]);
    aq[m] = row_sum8(pre[U][m]);
  }
  t = dst_clk_dep(a[U - 1][RM - 1] + aq[RM - 1]);
  acc[5] += t - t_prev, t_prev = t;
  float d[RM][U];
#pragma unroll
  for (int m = 0; m < RM; m++) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      float c = a[u][m];
#pragma unroll
      for (int w = 0; w < u; w++) c = fmaf(d[m][w], sc[K::gi(w, u)], c);
      d[m][u] = (vv[u][m] - c) * sc[u];
    }
    float oo = aq[m];
#pragma unroll
    for (int u = 0; u < U; u++) oo = fmaf(d[m][u], sc[K::qi(u)], oo);
    o[m] = oo;
  }
  t = dst_clk_dep(d[RM - 1][U - 1]);
  acc[6] += t - t_prev, t_prev = t;
#pragma unroll
  for (int m = 0; m < RM; m++)
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        S[m][j].x = fmaf(d[m][u], kk[u][j].x, S[m][j].x), S[m][j].y = fmaf(d[m][u], kk[u][j].y, S[m][j].y);
        S[m][j].z = fmaf(d[m][u], kk[u][j].z, S[m][j].z), S[m][j].w = fmaf(d[m][u], kk[u][j].w, S[m][j].w);
      }
  t = dst_clk_dep(S[RM - 1][3].w + S[0][0].x);
  acc[7] += t - t_prev, t_prev = t;
}

// host: before a launch (returns the mode, −1: not stamping)
inline int dst_begin() {
  const char* e = std::getenv(PLUS_ENV("DSTAMP"));
  const int mode = e ? std::atoi(e) : 0;
  CUDA_CHECK(cudaMemcpyToSymbol(g_dst_mode, &mode, sizeof(int)));
  if (!e) return -1;
  static unsigned zero[kDstCta][kDstSlots];
  CUDA_CHECK(cudaMemcpyToSymbol(g_dst, zero, sizeof(zero)));
  return mode;
}
inline void dst_end(int mode, int ctas, int nc, int heads, int T, int tc) {
  if (mode < 0) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  static unsigned h[kDstCta][kDstSlots];
  CUDA_CHECK(cudaMemcpyFromSymbol(h, g_dst, sizeof(h)));
  double s[kDstSlots] = {};
  unsigned mx = 0;
  for (int c = 0; c < ctas; c++) {
    for (int i = 0; i < kDstSlots; i++) s[i] += h[c][i];
    mx = h[c][0] > mx ? h[c][0] : mx;
  }
  for (double& x : s) x /= ctas;
  const int nch = (T + tc - 1) / tc;
  std::printf("[dstamp] mode %d · %d heads NC %d (%d CTAs) · %d rows: recurrence total %.0f clk (max CTA %u) = %.1f clk "
              "a token · chunk wait %.0f (%.1f %%) · tokens %.0f\n",
              mode, heads, nc, ctas, T, s[0], mx, s[0] / T, s[1], 100.0 * s[1] / s[0], s[2]);
  std::printf("[dstamp]   a token (clk): loads %.1f · dots %.1f · row_sum8 %.1f · delta %.1f · S update %.1f · o store + "
              "loop %.1f (sum %.1f)\n",
              s[3] / T, s[4] / T, s[5] / T, s[6] / T, s[7] / T, s[8] / T, (s[3] + s[4] + s[5] + s[6] + s[7] + s[8]) / T);
  for (int w = 0; w < 2; w++) {
    const double* q = s + 16 + 8 * w;
    std::printf("[dstamp]   producer warp %d a chunk (clk): total %.0f · raw wait %.0f · stage-free wait %.0f · conv %.0f · "
                "l2norm %.0f · Gram %.0f · copies %.0f\n",
                w ? 15 : 0, q[0] / nch, q[1] / nch, q[2] / nch, q[3] / nch, q[4] / nch, q[5] / nch, q[6] / nch);
  }
  std::fflush(stdout);
}

}  // namespace delta
}  // namespace PLUS_NS
