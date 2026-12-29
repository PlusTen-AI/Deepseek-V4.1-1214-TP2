// dspark.cu — the DSpark drafter's own kernels (contract and numerics: dspark.h).
#include "kernels/dspark/dspark.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "core/log.h"
#include "kernels/dspark/dsp_mk.cuh"   // P3351 / P3352: the Markov rows' forms
#include "kernels/sample/gumbel.cuh"  // P3312: the P811 noise, score and order (inline for a drafter's own kernels)
#include "model/patches.h"

namespace PLUS_NS {
namespace {

constexpr int kRmsT = 256;
constexpr int kAttnT = 128;            // a CTA: one (row, head), thread t dims 4t … 4t + 3
constexpr int kKb = 64;                // keys a softmax block
constexpr int kAttnSmem = kKb * kDspHd * 2;  // the block's keys as bf16 (64 KiB)

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// (a, b) rotated by θ = fl(p · inv) (inverse: by −θ), as model.py apply_rotary_emb on bf16 values, rounded to bf16
__device__ __forceinline__ void rope2(float& a, float& b, int p, float inv, bool back) {
  float sn, cs;
  sincosf(__fmul_rn(float(p), inv), &sn, &cs);
  float x, y;
  if (!back) {
    x = __fsub_rn(__fmul_rn(a, cs), __fmul_rn(b, sn));
    y = __fadd_rn(__fmul_rn(a, sn), __fmul_rn(b, cs));
  } else {
    x = __fadd_rn(__fmul_rn(a, cs), __fmul_rn(b, sn));
    y = __fsub_rn(__fmul_rn(b, cs), __fmul_rn(a, sn));
  }
  a = bfr(x), b = bfr(y);
}

// the UE8M0 exponent of a block's amax (kernel.py round_scale: 2^ceil(log2(amax / 448)) by the bits of fl(amax · 1/448))
__device__ __forceinline__ int fp8_exp(float amax) {
  const float v = __fmul_rn(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
  const uint32_t b = __float_as_uint(v);
  return int((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0);
}
__device__ __forceinline__ uint8_t fp8_q(float x, int e) {
  const float q = fminf(fmaxf(__fdiv_rn(x, ldexpf(1.f, e)), -448.f), 448.f);
  return __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float fp8_v(uint8_t q, int e) {
  __nv_fp8_e4m3 f;
  f.__x = q;
  return ldexpf(float(f), e);
}

// ---- rms ----------------------------------------------------------------------------------------------------------
template <bool F32>
__global__ void __launch_bounds__(kRmsT) k_rms(const void* x, long ldx, int n, const bf16* w, bf16* y, long ldy,
                                               const float* rs) {
  const int m = blockIdx.x;
  __shared__ float red[kRmsT / 32];
  const float sc = rs ? rs[m] : 1.f;  // a power of two: bfr(x) · sc exact
  float s = 0.f;
  for (int k = threadIdx.x; k < n; k += kRmsT) {
    const float v = F32 ? __fmul_rn(bfr(static_cast<const float*>(x)[m * ldx + k]), sc)
                        : __bfloat162float(static_cast<const bf16*>(x)[m * ldx + k]);
    s = __fmaf_rn(v, v, s);
  }
  s = warp_sum(s);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  float t = red[0];
  for (int i = 1; i < kRmsT / 32; i++) t = __fadd_rn(t, red[i]);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(t, float(n)), kEps));
  for (int k = threadIdx.x; k < n; k += kRmsT) {
    const float v = F32 ? __fmul_rn(bfr(static_cast<const float*>(x)[m * ldx + k]), sc)
                        : __bfloat162float(static_cast<const bf16*>(x)[m * ldx + k]);
    y[m * ldy + k] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(w[k]), __fmul_rn(v, r)));
  }
}

// main_proj's input range: a CTA a row; the row's largest |x| by its bf16 bits (sign cleared: integer order = value
// order), k = max(0, e − 15) (e its exponent: bf16 m < 2^(e+1) ≤ 65536 · 2^k ⟺ m / 2^k ≤ 65280, the bf16 values ≤ 65504)
__global__ void __launch_bounds__(kRmsT) k_main_in(const bf16* x, long ldx, int n, bf16* xs, long ldxs, float* rs) {
  const int m = blockIdx.x;
  const uint16_t* xr = reinterpret_cast<const uint16_t*>(x + m * ldx);
  __shared__ unsigned red[kRmsT / 32];
  __shared__ float inv;
  unsigned mx = 0;
  for (int k = threadIdx.x; k < n; k += kRmsT) mx = max(mx, unsigned(xr[k] & 0x7fffu));
  mx = __reduce_max_sync(0xffffffffu, mx);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned t = red[0];
    for (int i = 1; i < kRmsT / 32; i++) t = max(t, red[i]);
    const int k = max(0, int(t >> 7) - 127 - 15);
    inv = __int_as_float((127 - k) << 23);  // 2^-k (k ≤ 113: inf / NaN rows give 113)
    rs[m] = __int_as_float((127 + k) << 23);
  }
  __syncthreads();
  const float iv = inv;
  for (int k = threadIdx.x; k < n; k += kRmsT)
    xs[m * ldxs + k] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(x[m * ldx + k]), iv));
}

__global__ void k_embed(const int* ids, const bf16* table, int n, bf16* out) {
  const int m = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(table + size_t(ids[m]) * n);
  uint4* dst = reinterpret_cast<uint4*>(out + size_t(m) * n);
  for (int i = threadIdx.x; i < n / 8; i += blockDim.x) dst[i] = src[i];
}

// ---- RoPE / FP8 rows ----------------------------------------------------------------------------------------------
// q: grid M, 32 × 32 threads (head h = t / 32, pair i = t % 32)
__global__ void __launch_bounds__(1024) k_q_rope(bf16* q, const DspRow* rows, const float* inv) {
  const int m = blockIdx.x, h = threadIdx.x >> 5, i = threadIdx.x & 31;
  bf16* p = q + (size_t(m) * kDspHeadsR + h) * kDspHd + (kDspHd - kDspRope) + 2 * i;
  float a = __bfloat162float(p[0]), b = __bfloat162float(p[1]);
  rope2(a, b, rows[m].pos, inv[i], false);
  p[0] = __float2bfloat16_rn(a), p[1] = __float2bfloat16_rn(b);
}

// one 512-row, 128 threads × 4 dims: RoPE of the last 64 at p, the FP8 quantisation → its bytes / exponents
__device__ __forceinline__ void kv_row(const bf16* src, int p, const float* inv, uint8_t q[4], int& e) {
  const int t = threadIdx.x, d = 4 * t;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = __bfloat162float(src[d + j]);
  if (d >= kDspHd - kDspRope) {
    const int i = (d - (kDspHd - kDspRope)) / 2;
    rope2(v[0], v[1], p, inv[i], false);
    rope2(v[2], v[3], p, inv[i + 1], false);
  }
  float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int o = 1; o < 8; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));  // the 8 threads of a 32-block
  e = fp8_exp(a);
#pragma unroll
  for (int j = 0; j < 4; j++) q[j] = fp8_q(v[j], e);
}

__global__ void __launch_bounds__(128) k_kv_block(const bf16* kv, const DspRow* rows, const float* inv, bf16* out) {
  const int m = blockIdx.x;
  uint8_t q[4];
  int e;
  kv_row(kv + size_t(m) * kDspHd, rows[m].pos, inv, q, e);
#pragma unroll
  for (int j = 0; j < 4; j++) out[size_t(m) * kDspHd + 4 * threadIdx.x + j] = __float2bfloat16_rn(fp8_v(q[j], e));
}

__global__ void __launch_bounds__(128) k_kv_ring(const bf16* kv, long ldkv, const int* pos, const int* slot,
                                                 const float* inv, RingView ring) {
  const int k = blockIdx.x;
  uint8_t q[4];
  int e;
  kv_row(kv + size_t(k) * ldkv, pos[k], inv, q, e);
  uint8_t* row = ring.at(slot[k], pos[k]);
  *reinterpret_cast<uint32_t*>(row + 4 * threadIdx.x) =
      uint32_t(q[0]) | uint32_t(q[1]) << 8 | uint32_t(q[2]) << 16 | uint32_t(q[3]) << 24;
  if ((threadIdx.x & 7) == 0) row[kDspHd + threadIdx.x / 8] = uint8_t(e + 127);
}

// ---- attention ----------------------------------------------------------------------------------------------------
__device__ __forceinline__ float block_max(float v, float* red) {
  v = warp_max(v);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = red[0];
  for (int i = 1; i < kAttnT / 32; i++) r = fmaxf(r, red[i]);
  return r;
}
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = red[0];
  for (int i = 1; i < kAttnT / 32; i++) r = __fadd_rn(r, red[i]);
  return r;
}

__global__ void __launch_bounds__(kAttnT) k_attn(const bf16* q, const bf16* kblk, const DspRow* rows, RingView ring,
                                                 const float* sink, const float* inv, bf16* o) {
  extern __shared__ __align__(16) uint8_t smem[];
  bf16* kb = reinterpret_cast<bf16*>(smem);  // [64][512]
  __shared__ float part[kAttnT / 32][kKb];
  __shared__ float pk[kKb];
  __shared__ float red[kAttnT / 32];
  const int h = blockIdx.x, m = blockIdx.y, t = threadIdx.x, w = t >> 5, d = 4 * t;
  const DspRow r = rows[m];
  const int n = min(kDspWin, r.anchor), r0 = r.anchor - n, K = n + kDspBlock;
  const float scale = 0.044194173824159216f;  // 512^-0.5
  float qv[4];
  const bf16* qp = q + (size_t(m) * kDspHeadsR + h) * kDspHd + d;
#pragma unroll
  for (int j = 0; j < 4; j++) qv[j] = __bfloat162float(qp[j]);
  float mr = -1e30f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int c0 = 0; c0 < K; c0 += kKb) {
    const int nk = min(kKb, K - c0);
    for (int j = 0; j < nk; j++) {
      const int kk = c0 + j;
      float v[4];
      if (kk < n) {  // ring slot kk: the window position ≡ kk (mod 128)
        const int p = r0 + (((kk - r0) % kDspWin) + kDspWin) % kDspWin;
        const uint8_t* row = ring.at(r.slot, p);
        const uint32_t qb = *reinterpret_cast<const uint32_t*>(row + d);
        const int e = int(row[kDspHd + d / 32]) - 127;
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = fp8_v(uint8_t(qb >> (8 * i)), e);
      } else {
        const bf16* src = kblk + size_t(r.b0 + kk - n) * kDspHd + d;
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = __bfloat162float(src[i]);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) kb[j * kDspHd + d + i] = __float2bfloat16_rn(v[i]);
      float s = __fmul_rn(qv[0], v[0]);
#pragma unroll
      for (int i = 1; i < 4; i++) s = __fmaf_rn(qv[i], v[i], s);
      s = warp_sum(s);
      if ((t & 31) == 0) part[w][j] = s;
    }
    __syncthreads();
    float sc = -INFINITY;
    if (t < nk) sc = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(part[0][t], part[1][t]), part[2][t]), part[3][t]), scale);
    const float bm = block_max(sc, red);
    const float mn = fmaxf(mr, bm);
    const float re = expf(__fsub_rn(mr, mn));
    const float p = t < nk ? expf(__fsub_rn(sc, mn)) : 0.f;
    if (t < kKb) pk[t] = p;
    const float ps = block_sum(p, red);  // (its barriers also publish pk)
    l = __fadd_rn(__fmul_rn(l, re), ps);
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i] = __fmul_rn(acc[i], re);
    for (int j = 0; j < nk; j++) {
      const float pb = bfr(pk[j]);
#pragma unroll
      for (int i = 0; i < 4; i++) acc[i] = __fmaf_rn(pb, __bfloat162float(kb[j * kDspHd + d + i]), acc[i]);
    }
    mr = mn;
    __syncthreads();  // (kb, part, pk reused by the next block)
  }
  l = __fadd_rn(l, expf(__fsub_rn(sink[h], mr)));
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; i++) y[i] = bfr(__fdiv_rn(acc[i], l));
  if (d >= kDspHd - kDspRope) {
    const int i = (d - (kDspHd - kDspRope)) / 2;
    rope2(y[0], y[1], r.pos, inv[i], true);
    rope2(y[2], y[3], r.pos, inv[i + 1], true);
  }
  bf16* op = o + (size_t(m) * kDspHeadsR + h) * kDspHd + d;
#pragma unroll
  for (int i = 0; i < 4; i++) op[i] = __float2bfloat16_rn(y[i]);
}

// P3115 dsp_attn_blk: a CTA a (block, head) — the block's 5 rows share their keys (the window by ring slot, then the
// block's 5 rows: dspark.h), so each key is read, dequantized and staged once for the 5 rows instead of once a row. Every
// row runs k_attn's chain as it is: thread t's dims 4t … 4t + 3 by fmaf from 0, the xor tree, the 4 warps' sums in
// order, the same 64-key blocks, block max / sum trees and bf16 P, the same fold and output — the base's bits. The 5 rows'
// reductions share their barriers (each row its own red entries).
__global__ void __launch_bounds__(kAttnT) k_attn_blk(const bf16* q, const bf16* kblk, const DspRow* rows, RingView ring,
                                                     const float* sink, const float* inv, bf16* o) {
  constexpr int NR = kDspBlock, NW = kAttnT / 32;
  extern __shared__ __align__(16) uint8_t smem[];
  bf16* kb = reinterpret_cast<bf16*>(smem);  // [64][512]
  __shared__ float part[NR][NW][kKb];
  __shared__ float pk[NR][kKb];
  __shared__ float redm[NR][NW], reds[NR][NW];
  const int h = blockIdx.x, m0 = blockIdx.y * NR, t = threadIdx.x, w = t >> 5, d = 4 * t;
  const DspRow r = rows[m0];  // the block's rows share slot, anchor and b0 (call rows 5 b … 5 b + 4)
  const int n = min(kDspWin, r.anchor), r0 = r.anchor - n, K = n + kDspBlock;
  const float scale = 0.044194173824159216f;  // 512^-0.5
  float qv[NR][4], mr[NR], l[NR], acc[NR][4];
#pragma unroll
  for (int k = 0; k < NR; k++) {
    const bf16* qp = q + (size_t(m0 + k) * kDspHeadsR + h) * kDspHd + d;
#pragma unroll
    for (int j = 0; j < 4; j++) qv[k][j] = __bfloat162float(qp[j]), acc[k][j] = 0.f;
    mr[k] = -1e30f, l[k] = 0.f;
  }
  for (int c0 = 0; c0 < K; c0 += kKb) {
    const int nk = min(kKb, K - c0);
    for (int j = 0; j < nk; j++) {
      const int kk = c0 + j;
      float v[4];
      if (kk < n) {  // ring slot kk: the window position ≡ kk (mod 128)
        const int p = r0 + (((kk - r0) % kDspWin) + kDspWin) % kDspWin;
        const uint8_t* row = ring.at(r.slot, p);
        const uint32_t qb = *reinterpret_cast<const uint32_t*>(row + d);
        const int e = int(row[kDspHd + d / 32]) - 127;
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = fp8_v(uint8_t(qb >> (8 * i)), e);
      } else {
        const bf16* src = kblk + size_t(r.b0 + kk - n) * kDspHd + d;
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = __bfloat162float(src[i]);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) kb[j * kDspHd + d + i] = __float2bfloat16_rn(v[i]);
      float s[NR];
#pragma unroll
      for (int k = 0; k < NR; k++) {
        s[k] = __fmul_rn(qv[k][0], v[0]);
#pragma unroll
        for (int i = 1; i < 4; i++) s[k] = __fmaf_rn(qv[k][i], v[i], s[k]);
      }
#pragma unroll
      for (int k = 0; k < NR; k++) s[k] = warp_sum(s[k]);
      if ((t & 31) == 0) {
#pragma unroll
        for (int k = 0; k < NR; k++) part[k][w][j] = s[k];
      }
    }
    __syncthreads();
    float sc[NR], mx[NR];
#pragma unroll
    for (int k = 0; k < NR; k++) {
      sc[k] = -INFINITY;
      if (t < nk)
        sc[k] = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(part[k][0][t], part[k][1][t]), part[k][2][t]), part[k][3][t]), scale);
      mx[k] = warp_max(sc[k]);
    }
    if ((t & 31) == 0) {
#pragma unroll
      for (int k = 0; k < NR; k++) redm[k][w] = mx[k];
    }
    __syncthreads();
    float re[NR], p[NR], mn[NR];
#pragma unroll
    for (int k = 0; k < NR; k++) {
      float bm = redm[k][0];
      for (int i = 1; i < NW; i++) bm = fmaxf(bm, redm[k][i]);
      mn[k] = fmaxf(mr[k], bm);
      re[k] = expf(__fsub_rn(mr[k], mn[k]));
      p[k] = t < nk ? expf(__fsub_rn(sc[k], mn[k])) : 0.f;
      if (t < kKb) pk[k][t] = p[k];
      p[k] = warp_sum(p[k]);
    }
    if ((t & 31) == 0) {
#pragma unroll
      for (int k = 0; k < NR; k++) reds[k][w] = p[k];
    }
    __syncthreads();  // (also publishes pk)
#pragma unroll
    for (int k = 0; k < NR; k++) {
      float ps = reds[k][0];
      for (int i = 1; i < NW; i++) ps = __fadd_rn(ps, reds[k][i]);
      l[k] = __fadd_rn(__fmul_rn(l[k], re[k]), ps);
#pragma unroll
      for (int i = 0; i < 4; i++) acc[k][i] = __fmul_rn(acc[k][i], re[k]);
    }
    for (int j = 0; j < nk; j++) {
      float kv[4];
#pragma unroll
      for (int i = 0; i < 4; i++) kv[i] = __bfloat162float(kb[j * kDspHd + d + i]);
#pragma unroll
      for (int k = 0; k < NR; k++) {
        const float pb = bfr(pk[k][j]);
#pragma unroll
        for (int i = 0; i < 4; i++) acc[k][i] = __fmaf_rn(pb, kv[i], acc[k][i]);
      }
    }
#pragma unroll
    for (int k = 0; k < NR; k++) mr[k] = mn[k];
    __syncthreads();  // (kb, part, pk, redm, reds reused by the next block)
  }
#pragma unroll
  for (int k = 0; k < NR; k++) {
    const float lk = __fadd_rn(l[k], expf(__fsub_rn(sink[h], mr[k])));
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; i++) y[i] = bfr(__fdiv_rn(acc[k][i], lk));
    if (d >= kDspHd - kDspRope) {
      const int i = (d - (kDspHd - kDspRope)) / 2, pos = rows[m0 + k].pos;
      rope2(y[0], y[1], pos, inv[i], true);
      rope2(y[2], y[3], pos, inv[i + 1], true);
    }
    bf16* op = o + (size_t(m0 + k) * kDspHeadsR + h) * kDspHd + d;
#pragma unroll
    for (int i = 0; i < 4; i++) op[i] = __float2bfloat16_rn(y[i]);
  }
}

// P3354 dsp_attn_stage: k_attn_blk with each 64-key block staged first — the 4 warps load a key's row a warp (lane l:
// dims 16 l … 16 l + 15, 4 keys' loads in flight a lane), dequantize (the window rows' fp8 · 2^e, exact in bf16; the
// block's rows as stored) into kb, one barrier — then the 5 rows' dot chains read kb (the same values k_attn_blk's
// chains read from registers: fp8 · 2^e is exact in bf16), 8 keys at a time (their 40 xor trees side by side): every
// other step k_attn_blk's — the same bits. The keys were one global round trip each, in turn (~0.5 µs a key).
__global__ void __launch_bounds__(kAttnT) k_attn_stage(const bf16* q, const bf16* kblk, const DspRow* rows, RingView ring,
                                                       const float* sink, const float* inv, bf16* o) {
  constexpr int NR = kDspBlock, NW = kAttnT / 32, KG = 8;
  extern __shared__ __align__(16) uint8_t smem[];
  bf16* kb = reinterpret_cast<bf16*>(smem);  // [64][512]
  __shared__ float part[NR][NW][kKb];
  __shared__ float pk[NR][kKb];
  __shared__ float redm[NR][NW], reds[NR][NW];
  const int h = blockIdx.x, m0 = blockIdx.y * NR, t = threadIdx.x, w = t >> 5, lane = t & 31, d = 4 * t;
  const DspRow r = rows[m0];
  const int n = min(kDspWin, r.anchor), r0 = r.anchor - n, K = n + kDspBlock;
  const float scale = 0.044194173824159216f;  // 512^-0.5
  float qv[NR][4], mr[NR], l[NR], acc[NR][4];
#pragma unroll
  for (int k = 0; k < NR; k++) {
    const bf16* qp = q + (size_t(m0 + k) * kDspHeadsR + h) * kDspHd + d;
#pragma unroll
    for (int j = 0; j < 4; j++) qv[k][j] = __bfloat162float(qp[j]), acc[k][j] = 0.f;
    mr[k] = -1e30f, l[k] = 0.f;
  }
  for (int c0 = 0; c0 < K; c0 += kKb) {
    const int nk = min(kKb, K - c0);
    // stage: warp w keys j = w, w + 4, …, 4 a lane in flight
    for (int j0 = w; j0 < nk; j0 += 4 * NW) {
      uint4 raw[4][2];
      int ex[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int j = j0 + u * NW, kk = c0 + j;
        ex[u] = 0;
        if (j >= nk) continue;
        if (kk < n) {
          const int p = r0 + (((kk - r0) % kDspWin) + kDspWin) % kDspWin;
          const uint8_t* row = ring.at(r.slot, p);
          raw[u][0] = *reinterpret_cast<const uint4*>(row + 16 * lane);
          ex[u] = int(row[kDspHd + lane / 2]) - 127;
        } else {
          const bf16* src = kblk + size_t(r.b0 + kk - n) * kDspHd + 16 * lane;
          raw[u][0] = reinterpret_cast<const uint4*>(src)[0], raw[u][1] = reinterpret_cast<const uint4*>(src)[1];
        }
      }
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int j = j0 + u * NW, kk = c0 + j;
        if (j >= nk) continue;
        uint4* dst = reinterpret_cast<uint4*>(kb + j * kDspHd + 16 * lane);
        if (kk < n) {
          const uint8_t* qb = reinterpret_cast<const uint8_t*>(&raw[u][0]);
          uint4 o2[2];
          bf16* ob = reinterpret_cast<bf16*>(o2);
#pragma unroll
          for (int i = 0; i < 16; i++) ob[i] = __float2bfloat16_rn(fp8_v(qb[i], ex[u]));
          dst[0] = o2[0], dst[1] = o2[1];
        } else {
          dst[0] = raw[u][0], dst[1] = raw[u][1];
        }
      }
    }
    __syncthreads();
    for (int j0 = 0; j0 < nk; j0 += KG) {
      float sv[KG][NR];
#pragma unroll
      for (int u = 0; u < KG; u++) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (j0 + u < nk) {
          const uint2 kr = *reinterpret_cast<const uint2*>(kb + (j0 + u) * kDspHd + d);
          const bf16* kv = reinterpret_cast<const bf16*>(&kr);
#pragma unroll
          for (int i = 0; i < 4; i++) v[i] = __bfloat162float(kv[i]);
        }
#pragma unroll
        for (int k = 0; k < NR; k++) {
          float sx = __fmul_rn(qv[k][0], v[0]);
#pragma unroll
          for (int i = 1; i < 4; i++) sx = __fmaf_rn(qv[k][i], v[i], sx);
          sv[u][k] = sx;
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int u = 0; u < KG; u++)
#pragma unroll
          for (int k = 0; k < NR; k++) sv[u][k] = __fadd_rn(sv[u][k], __shfl_xor_sync(0xffffffffu, sv[u][k], o));
      if (lane == 0) {
#pragma unroll
        for (int u = 0; u < KG; u++)
          if (j0 + u < nk) {
#pragma unroll
            for (int k = 0; k < NR; k++) part[k][w][j0 + u] = sv[u][k];
          }
      }
    }
    __syncthreads();
    float sc[NR], mx[NR];
#pragma unroll
    for (int k = 0; k < NR; k++) {
      sc[k] = -INFINITY;
      if (t < nk)
        sc[k] = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(part[k][0][t], part[k][1][t]), part[k][2][t]), part[k][3][t]), scale);
      mx[k] = warp_max(sc[k]);
    }
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < NR; k++) redm[k][w] = mx[k];
    }
    __syncthreads();
    float re[NR], p[NR], mn[NR];
#pragma unroll
    for (int k = 0; k < NR; k++) {
      float bm = redm[k][0];
      for (int i = 1; i < NW; i++) bm = fmaxf(bm, redm[k][i]);
      mn[k] = fmaxf(mr[k], bm);
      re[k] = expf(__fsub_rn(mr[k], mn[k]));
      p[k] = t < nk ? expf(__fsub_rn(sc[k], mn[k])) : 0.f;
      if (t < kKb) pk[k][t] = p[k];
      p[k] = warp_sum(p[k]);
    }
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < NR; k++) reds[k][w] = p[k];
    }
    __syncthreads();  // (also publishes pk)
#pragma unroll
    for (int k = 0; k < NR; k++) {
      float ps = reds[k][0];
      for (int i = 1; i < NW; i++) ps = __fadd_rn(ps, reds[k][i]);
      l[k] = __fadd_rn(__fmul_rn(l[k], re[k]), ps);
#pragma unroll
      for (int i = 0; i < 4; i++) acc[k][i] = __fmul_rn(acc[k][i], re[k]);
    }
    for (int j = 0; j < nk; j++) {
      float kv[4];
#pragma unroll
      for (int i = 0; i < 4; i++) kv[i] = __bfloat162float(kb[j * kDspHd + d + i]);
#pragma unroll
      for (int k = 0; k < NR; k++) {
        const float pb = bfr(pk[k][j]);
#pragma unroll
        for (int i = 0; i < 4; i++) acc[k][i] = __fmaf_rn(pb, kv[i], acc[k][i]);
      }
    }
#pragma unroll
    for (int k = 0; k < NR; k++) mr[k] = mn[k];
    __syncthreads();
  }
#pragma unroll
  for (int k = 0; k < NR; k++) {
    const float lk = __fadd_rn(l[k], expf(__fsub_rn(sink[h], mr[k])));
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; i++) y[i] = bfr(__fdiv_rn(acc[k][i], lk));
    if (d >= kDspHd - kDspRope) {
      const int i = (d - (kDspHd - kDspRope)) / 2, pos = rows[m0 + k].pos;
      rope2(y[0], y[1], pos, inv[i], true);
      rope2(y[2], y[3], pos, inv[i + 1], true);
    }
    bf16* op = o + (size_t(m0 + k) * kDspHeadsR + h) * kDspHd + d;
#pragma unroll
    for (int i = 0; i < 4; i++) op[i] = __float2bfloat16_rn(y[i]);
  }
}

// ---- FFN glue -----------------------------------------------------------------------------------------------------
__global__ void k_swiglu(const bf16* g, const bf16* u, size_t n, bf16* act) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gv = fminf(__bfloat162float(g[i]), 10.f);
  const float uv = fminf(fmaxf(__bfloat162float(u[i]), -10.f), 10.f);
  const float si = __fdiv_rn(gv, __fadd_rn(1.f, expf(-gv)));
  act[i] = __float2bfloat16_rn(__fmul_rn(si, uv));
}
__global__ void k_bf16(const float* x, size_t n, bf16* y) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2bfloat16_rn(x[i]);
}

// ---- Markov / confidence ------------------------------------------------------------------------------------------
constexpr int kMkB = 16;   // sequences a chain step at most (kDspMaxSeq)
constexpr int kMkT = 256;  // 8 warps, a warp a vocabulary row at a time
// rev (P3311 dsp_mk_alt): the rows from the last down — the same row v by a warp's same chain, another warp order
__global__ void __launch_bounds__(kMkT) k_markov(float* z, long ldz, int B, const int* prev, int ps, const bf16* E,
                                                 const bf16* W, int Vp, int rev) {
  __shared__ float e[kMkB][kDspMarkov];
  for (int i = threadIdx.x; i < B * kDspMarkov; i += kMkT)
    e[i / kDspMarkov][i % kDspMarkov] = __bfloat162float(E[size_t(prev[(i / kDspMarkov) * ps]) * kDspMarkov + i % kDspMarkov]);
  __syncthreads();
  const int lane = threadIdx.x & 31, wg = (blockIdx.x * kMkT + threadIdx.x) >> 5, nw = (gridDim.x * kMkT) >> 5;
  for (int i = wg; i < Vp; i += nw) {
    const int v = rev ? Vp - 1 - i : i;
    const uint4 raw = *reinterpret_cast<const uint4*>(W + size_t(v) * kDspMarkov + 8 * lane);
    const bf16* wv = reinterpret_cast<const bf16*>(&raw);
    float wf[8];
#pragma unroll
    for (int j = 0; j < 8; j++) wf[j] = __bfloat162float(wv[j]);
    for (int b = 0; b < B; b++) {
      float s = __fmul_rn(e[b][8 * lane], wf[0]);
#pragma unroll
      for (int j = 1; j < 8; j++) s = __fmaf_rn(e[b][8 * lane + j], wf[j], s);
      s = warp_sum(s);
      if (lane == 0) z[b * ldz + v] = __fadd_rn(z[b * ldz + v], s);
    }
  }
}

// P3312 dsp_mk_draw: k_markov and gumbel_part_rows (common sample.cu p811 k_gpart + k_gcomb, untruncated) in one pass.
// A warp takes groups of 32 rows (i = 32 g … 32 g + 31, v as k_markov's: rev from the last down); each row's bias by
// k_markov's chain (the same lane sums, the same xor tree: every lane holds the sum), lane j keeps row j's; then lane j
// adds it to z (k_markov's fadd), writes z and scans row j as k_gpart's threads do — the argmax and, for a sampled row,
// the score gumbel::score(z, c, gumbel::noise(seed, ctr, id)), c = fl(log2(e) / T) (sample.cu temp_scale), id = off + v
// — kept by p811's fold (gumbel::above: a total order, so any split of the rows gives the same maximum). The CTA's best
// → ws[b · C + cta]; k_mk_fold folds the C → rec[b] = gumbel_part_rows' rec, bit for bit. Only the work a warp does
// changes: the Philox / log noise runs on every SM under the rows' loads instead of on C = 4 CTAs a row after them.
constexpr int kMkG = 32;   // rows a warp group (one a lane)
constexpr int kMkGW = 2;   // groups a warp (the grid: ⌈⌈Vp / 32⌉ / (8 · 2)⌉ CTAs)
__device__ __forceinline__ void mk_fold(GumbelRec& a, const GumbelRec& b) {  // p811 fold
  if (b.gid >= 0 && (a.gid < 0 || gumbel::above(b.gs, b.gid, a.gs, a.gid))) a.gs = b.gs, a.gid = b.gid;
  if (b.aid >= 0 && (a.aid < 0 || gumbel::above(b.ax, b.aid, a.ax, a.aid))) a.ax = b.ax, a.aid = b.aid;
}
// MODE (dsp_mk.cuh): 0 the base (bf16 rows, E[prev] read from shared memory), 1 P3352 dsp_mk_reg (the lane's 8 E values
// in registers: the same chain, the same bits), 2 P3351 dsp_mk8 (int8 rows with a scale a row, registers, the rows read
// with the L2 policy of keep: evict_last / evict_first) — the rest k_markov_draw's
template <int NB, int MODE = 0>
__global__ void __launch_bounds__(kMkT) k_markov_draw(float* z, long ldz, int B, const int* prev, int ps, const bf16* E,
                                                      const void* W, int Vp, int rev, int off, const float* temp,
                                                      const uint64_t* seed, const uint64_t* ctr, GumbelRec* ws,
                                                      const float* w8s = nullptr, int keep = 1) {
  constexpr bool W8 = MODE == 2, REG = MODE >= 1;
  using Row = dspmk::Row<W8>;
  __shared__ float e[NB][kDspMarkov];
  __shared__ float sc[NB];
  __shared__ bool smp[NB];
  __shared__ uint64_t sd[NB], ct[NB];
  __shared__ GumbelRec wr[kMkT / 32][NB];
  for (int i = threadIdx.x; i < B * kDspMarkov; i += kMkT)
    e[i / kDspMarkov][i % kDspMarkov] = __bfloat162float(E[size_t(prev[(i / kDspMarkov) * ps]) * kDspMarkov + i % kDspMarkov]);
  if (threadIdx.x < B) {
    const float t = temp[threadIdx.x];
    smp[threadIdx.x] = t > 0.f;  // (k_gpart's rule: else greedy — the argmax only)
    sc[threadIdx.x] = t > 0.f ? __fdiv_rn(1.44269504088896341f, t) : 0.f;  // sample.cu temp_scale
    sd[threadIdx.x] = seed[threadIdx.x], ct[threadIdx.x] = ctr[threadIdx.x];
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wg = blockIdx.x * (kMkT / 32) + w, nw = gridDim.x * (kMkT / 32);
  const int ng = (Vp + kMkG - 1) / kMkG;
  float er[REG ? NB : 1][8];
  if constexpr (REG) {
#pragma unroll
    for (int b = 0; b < NB; b++)
#pragma unroll
      for (int k = 0; k < 8; k++) er[b][k] = e[b][8 * lane + k];
  }
  const uint64_t pol = W8 ? dspmk::policy(keep) : 0;
  GumbelRec best[NB];
#pragma unroll
  for (int b = 0; b < NB; b++) best[b] = GumbelRec{-INFINITY, -1, -INFINITY, -1};
  for (int g = wg; g < ng; g += nw) {
    const int i0 = g * kMkG, nj = min(kMkG, Vp - i0);
    float mine[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) mine[b] = 0.f;
    if constexpr (W8) {  // P3351: 4-row chunks, the next chunk's loads ahead of this chunk's sums (8 rows in flight)
      constexpr int CK = 4;
      uint2 cur[CK], nx[CK];
      float cs[CK], ns[CK];
#pragma unroll
      for (int u = 0; u < CK; u++)
        if (u < nj) {
          const int v = rev ? Vp - 1 - (i0 + u) : i0 + u;
          cur[u] = Row::load(W, v, lane, pol), cs[u] = w8s[v];
        }
      for (int j0 = 0; j0 < nj; j0 += CK) {
#pragma unroll
        for (int u = 0; u < CK; u++)
          if (j0 + CK + u < nj) {
            const int v = rev ? Vp - 1 - (i0 + j0 + CK + u) : i0 + j0 + CK + u;
            nx[u] = Row::load(W, v, lane, pol), ns[u] = w8s[v];
          }
#pragma unroll
        for (int u = 0; u < CK; u++)
          if (j0 + u < nj) {
            float wf[8];
            Row::unpack(cur[u], wf);
#pragma unroll
            for (int b = 0; b < NB; b++)
              if (b < B) {
                const float s = Row::bias(wf, er[b], cs[u]);
                if (lane == j0 + u) mine[b] = s;
              }
          }
#pragma unroll
        for (int u = 0; u < CK; u++) cur[u] = nx[u], cs[u] = ns[u];
      }
    } else {
    typename Row::T nxt = Row::load(W, rev ? Vp - 1 - i0 : i0, lane, pol);
    for (int j = 0; j < nj; j++) {
      const typename Row::T raw = nxt;
      if (j + 1 < nj) nxt = Row::load(W, rev ? Vp - 1 - (i0 + j + 1) : i0 + j + 1, lane, pol);  // the next row ahead
      float wf[8];
      Row::unpack(raw, wf);
#pragma unroll
      for (int b = 0; b < NB; b++) {
        if (b < B) {
          float s;
          if constexpr (REG) {
            s = Row::bias(wf, er[b], 1.f);
          } else {
            s = __fmul_rn(e[b][8 * lane], wf[0]);
#pragma unroll
            for (int k = 1; k < 8; k++) s = __fmaf_rn(e[b][8 * lane + k], wf[k], s);
            s = warp_sum(s);
          }
          if (lane == j) mine[b] = s;
        }
      }
    }
    }
    if (lane < nj) {
      const int v = rev ? Vp - 1 - (i0 + lane) : i0 + lane, id = off + v;
#pragma unroll
      for (int b = 0; b < NB; b++) {
        if (b < B) {
          float* zp = z + b * ldz + v;
          const float x = __fadd_rn(*zp, mine[b]);
          *zp = x;
          GumbelRec& r = best[b];
          if (r.aid < 0 || gumbel::above(x, id, r.ax, r.aid)) r.ax = x, r.aid = id;
          if (smp[b]) {
            const float s = gumbel::score(x, sc[b], gumbel::noise(sd[b], ct[b], id));
            if (r.gid < 0 || gumbel::above(s, id, r.gs, r.gid)) r.gs = s, r.gid = id;
          }
        }
      }
    }
  }
#pragma unroll
  for (int b = 0; b < NB; b++) {
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      GumbelRec x;
      x.gs = __shfl_xor_sync(0xffffffffu, best[b].gs, o), x.gid = __shfl_xor_sync(0xffffffffu, best[b].gid, o);
      x.ax = __shfl_xor_sync(0xffffffffu, best[b].ax, o), x.aid = __shfl_xor_sync(0xffffffffu, best[b].aid, o);
      mk_fold(best[b], x);
    }
    if (lane == 0) wr[w][b] = best[b];
  }
  __syncthreads();
  if (threadIdx.x < B) {
    GumbelRec a = wr[0][threadIdx.x];
    for (int k = 1; k < kMkT / 32; k++) mk_fold(a, wr[k][threadIdx.x]);
    ws[size_t(threadIdx.x) * gridDim.x + blockIdx.x] = a;
  }
}
// rows b < B: ws[b · C … b · C + C) folded → rec[b]
__global__ void k_mk_fold(const GumbelRec* ws, int C, int B, GumbelRec* rec) {
  const int b = threadIdx.x;
  if (b >= B) return;
  GumbelRec a = ws[size_t(b) * C];
  for (int k = 1; k < C; k++) mk_fold(a, ws[size_t(b) * C + k]);
  rec[b] = a;
}
// P3351: a row's int8 form — s = fl(max |W| / 127) (≥ the smallest normal), q = rn(fl(W / s)) in ±127; a warp a row
__global__ void k_mk8_build(const bf16* W, int Vp, int8_t* W8, float* sc) {
  const int lane = threadIdx.x & 31, v = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (v >= Vp) return;
  float x[8], m = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) x[k] = __bfloat162float(W[size_t(v) * kDspMarkov + 8 * lane + k]), m = fmaxf(m, fabsf(x[k]));
  m = warp_max(m);
  const float s = fmaxf(__fdiv_rn(m, 127.f), 1.17549435e-38f);
  uint2 o;
  int8_t* q = reinterpret_cast<int8_t*>(&o);
#pragma unroll
  for (int k = 0; k < 8; k++) q[k] = int8_t(max(-127, min(127, __float2int_rn(__fdiv_rn(x[k], s)))));
  *reinterpret_cast<uint2*>(W8 + size_t(v) * kDspMarkov + 8 * lane) = o;
  if (lane == 0) sc[v] = s;
}

// P3351 / P3352 at 2 … 4 sequences (≥ 80 registers: 2 CTAs an SM): 3 groups a warp, the grid in one wave on 48 SMs
// (85 CTAs, not 127 in two waves) — the grid splits rows only: the same z and recs (a total order)
int mk_parts3(int Vp) { return std::max(1, ((Vp + kMkG - 1) / kMkG + (kMkT / 32) * 3 - 1) / ((kMkT / 32) * 3)); }
int mk_parts(int Vp) { return std::max(1, ((Vp + kMkG - 1) / kMkG + (kMkT / 32) * kMkGW - 1) / ((kMkT / 32) * kMkGW)); }

__global__ void __launch_bounds__(256) k_conf(const bf16* ol, const int* prev, const bf16* E, const float* w, float* c) {
  const int m = blockIdx.x;
  __shared__ float red[8];
  float s = 0.f;
  for (int k = threadIdx.x; k < kHidden + kDspMarkov; k += 256) {
    const float x = k < kHidden ? __bfloat162float(ol[size_t(m) * kHidden + k])
                                : __bfloat162float(E[size_t(prev[m]) * kDspMarkov + (k - kHidden)]);
    s = __fmaf_rn(w[k], x, s);
  }
  s = warp_sum(s);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = red[0];
    for (int i = 1; i < 8; i++) t = __fadd_rn(t, red[i]);
    c[m] = t;
  }
}

__global__ void k_put(const int* tok, int B, int i, int* drafts, int* prevs) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  drafts[b * kDspBlock + i] = tok[b];
  if (i + 1 < kDspBlock) prevs[b * kDspBlock + i + 1] = tok[b];
}

void ok(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) qlog::fail("dspark", "%s: %s", what, cudaGetErrorString(e));
}

}  // namespace

void dsp_rope_inv(float* inv32) {  // model.py precompute_freqs_cis without YaRN: 1 / base^(2i / dim) (fp32 pow, ÷)
  for (int i = 0; i < kDspRope / 2; i++) inv32[i] = 1.0f / std::pow(10000.0f, float(2 * i) / float(kDspRope));
}

void dsp_init() {
  CUDA_CHECK(cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem));
  CUDA_CHECK(cudaFuncSetAttribute(k_attn_blk, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem));
  CUDA_CHECK(cudaFuncSetAttribute(k_attn_stage, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem));
}

void dsp_rms(const bf16* x, long ldx, int M, int n, const bf16* w, bf16* y, long ldy, cudaStream_t s) {
  if (M <= 0) return;
  k_rms<false><<<M, kRmsT, 0, s>>>(x, ldx, n, w, y, ldy, nullptr);
  ok("rms");
}
void dsp_rms_f32(const float* x, long ldx, int M, int n, const bf16* w, bf16* y, long ldy, cudaStream_t s,
                 const float* rs) {
  if (M <= 0) return;
  k_rms<true><<<M, kRmsT, 0, s>>>(x, ldx, n, w, y, ldy, rs);
  ok("rms_f32");
}
void dsp_main_in(const bf16* x, long ldx, int M, int n, bf16* xs, long ldxs, float* rs, cudaStream_t s) {
  if (M <= 0) return;
  k_main_in<<<M, kRmsT, 0, s>>>(x, ldx, n, xs, ldxs, rs);
  ok("main_in");
}
void dsp_embed(const int* ids, int M, const bf16* table, int n, bf16* out, cudaStream_t s) {
  if (M <= 0) return;
  k_embed<<<M, 128, 0, s>>>(ids, table, n, out);
  ok("embed");
}
void dsp_q_rope(bf16* q, int M, const DspRow* rows, const float* inv, cudaStream_t s) {
  if (M <= 0) return;
  k_q_rope<<<M, kDspHeadsR * 32, 0, s>>>(q, rows, inv);
  ok("q_rope");
}
void dsp_kv_block(const bf16* kv, int M, const DspRow* rows, const float* inv, bf16* out, cudaStream_t s) {
  if (M <= 0) return;
  k_kv_block<<<M, 128, 0, s>>>(kv, rows, inv, out);
  ok("kv_block");
}
void dsp_kv_ring(const bf16* kv, long ldkv, int K, const int* pos, const int* slot, const float* inv, RingView ring,
                 cudaStream_t s) {
  if (K <= 0) return;
  if (ring.row != kDspRow || ring.rows != kDspRingRows) qlog::fail("dspark", "ring rows %d × %d B", ring.rows, ring.row);
  k_kv_ring<<<K, 128, 0, s>>>(kv, ldkv, pos, slot, inv, ring);
  ok("kv_ring");
}
void dsp_attn(const bf16* q, const bf16* kblk, const DspRow* rows, int M, RingView ring, const float* sink,
              const float* inv, bf16* o, cudaStream_t s) {
  if (M <= 0) return;
  if (M % kDspBlock == 0 && patch::on(patch::dsp_attn_blk) && patch::on(patch::dsp_attn_stage))  // P3354: same bits
    k_attn_stage<<<dim3(kDspHeadsR, M / kDspBlock), kAttnT, kAttnSmem, s>>>(q, kblk, rows, ring, sink, inv, o);
  else if (M % kDspBlock == 0 && patch::on(patch::dsp_attn_blk))  // P3115: a CTA a (block, head) — the base's bits
    k_attn_blk<<<dim3(kDspHeadsR, M / kDspBlock), kAttnT, kAttnSmem, s>>>(q, kblk, rows, ring, sink, inv, o);
  else
    k_attn<<<dim3(kDspHeadsR, M), kAttnT, kAttnSmem, s>>>(q, kblk, rows, ring, sink, inv, o);
  ok("attn");
}
void dsp_swiglu(const bf16* g, const bf16* u, int M, int n, bf16* act, cudaStream_t s) {
  const size_t N = size_t(M) * n;
  if (!N) return;
  k_swiglu<<<unsigned((N + 255) / 256), 256, 0, s>>>(g, u, N, act);
  ok("swiglu");
}
void dsp_to_bf16(const float* x, size_t n, bf16* y, cudaStream_t s) {
  if (!n) return;
  k_bf16<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, n, y);
  ok("to_bf16");
}
void dsp_markov(float* z, long ldz, int B, const int* prev, int ps, const bf16* E, const bf16* W, int Vp, cudaStream_t s,
                bool rev) {
  if (B <= 0) return;
  if (B > kMkB) qlog::fail("dspark", "markov: %d sequences > %d", B, kMkB);
  k_markov<<<96, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W, Vp, int(rev));
  ok("markov");
}
size_t dsp_markov_draw_ws(int B, int Vp) { return size_t(std::max(B, 1)) * mk_parts(Vp) * sizeof(GumbelRec); }
void dsp_markov_draw(float* z, long ldz, int B, const int* prev, int ps, const bf16* E, const bf16* W, int Vp, bool rev,
                     int off, const float* temp, const uint64_t* seed, const uint64_t* ctr, GumbelRec* rec, void* ws,
                     cudaStream_t s) {
  if (B <= 0) return;
  if (B > kMkB) qlog::fail("dspark", "markov_draw: %d sequences > %d", B, kMkB);
  GumbelRec* w = static_cast<GumbelRec*>(ws);
  const bool reg = patch::on(patch::dsp_mk_reg);  // P3352 (B ≤ 8: NB 16 keeps shared memory)
  const int C = reg && B > 1 && B <= 4 ? mk_parts3(Vp) : mk_parts(Vp);
  if (B == 1 && reg)
    k_markov_draw<1, 1><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W, Vp, int(rev), off, temp, seed, ctr, w);
  else if (B == 1)
    k_markov_draw<1><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W, Vp, int(rev), off, temp, seed, ctr, w);
  else if (B <= 4 && reg)
    k_markov_draw<4, 1><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W, Vp, int(rev), off, temp, seed, ctr, w);
  else if (B <= 4)
    k_markov_draw<4><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W, Vp, int(rev), off, temp, seed, ctr, w);
  else if (B <= 8 && reg)
    k_markov_draw<8, 1><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W, Vp, int(rev), off, temp, seed, ctr, w);
  else if (B <= 8)
    k_markov_draw<8><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W, Vp, int(rev), off, temp, seed, ctr, w);
  else
    k_markov_draw<16><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W, Vp, int(rev), off, temp, seed, ctr, w);
  ok("markov_draw");
  k_mk_fold<<<1, 32, 0, s>>>(w, C, B, rec);
  ok("markov_draw fold");
}
void dsp_mk8_build(const bf16* W, int Vp, int8_t* W8, float* ws, cudaStream_t s) {
  if (Vp <= 0) return;
  k_mk8_build<<<(Vp + 7) / 8, 256, 0, s>>>(W, Vp, W8, ws);
  ok("mk8_build");
}
void dsp_markov_draw8(float* z, long ldz, int B, const int* prev, int ps, const bf16* E, const int8_t* W8,
                      const float* w8s, int Vp, int off, const float* temp, const uint64_t* seed, const uint64_t* ctr,
                      GumbelRec* rec, void* ws_rec, cudaStream_t s, bool keep) {
  if (B <= 0) return;
  if (B > kH2MaxB) qlog::fail("dspark", "markov_draw8: %d sequences > %d", B, kH2MaxB);
  const int C = B > 1 && B <= 4 ? mk_parts3(Vp) : mk_parts(Vp);
  GumbelRec* w = static_cast<GumbelRec*>(ws_rec);
  if (B == 1)
    k_markov_draw<1, 2><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W8, Vp, 0, off, temp, seed, ctr, w, w8s, int(keep));
  else if (B <= 4)
    k_markov_draw<4, 2><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W8, Vp, 0, off, temp, seed, ctr, w, w8s, int(keep));
  else
    k_markov_draw<8, 2><<<C, kMkT, 0, s>>>(z, ldz, B, prev, ps, E, W8, Vp, 0, off, temp, seed, ctr, w, w8s, int(keep));
  ok("markov_draw8");
  k_mk_fold<<<1, 32, 0, s>>>(w, C, B, rec);
  ok("markov_draw8 fold");
}
void dsp_conf(const bf16* ol, int M, const int* prev, const bf16* E, const float* w, float* conf, cudaStream_t s) {
  if (M <= 0) return;
  k_conf<<<M, 256, 0, s>>>(ol, prev, E, w, conf);
  ok("conf");
}
void dsp_put(const int* tok, int B, int i, int* drafts, int* prevs, cudaStream_t s) {
  if (B <= 0) return;
  k_put<<<1, 32, 0, s>>>(tok, B, i, drafts, prevs);
  ok("put");
}

}  // namespace PLUS_NS
