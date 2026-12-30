// moe.cu — DeepSeek-V4.1-Flash-1214 routed MoE on this rank (contract: moe.h): router, top-K, the plan over this rank's
// experts, the up (both operand rotations, gate | up, the SwiGLU, the down's operand rotation), the down, the combine
// in expert-id order.
//
// Kernel structure after Ergo's EXL3 MoE (models/ergo kernels/moe: 16-row decode items with operands from L2, 64-row
// prefill items staged by cp.async, smem fixed-order epilogues, the counting-sort plan, the router with its weights in
// registers and the rows staged once a CTA, per-expert widths through a CTA-uniform switch) and Inkling-2-Small's
// gate | up pairing, on the common format library (kernels/expert/fmt_exl3.cuh: mul1 decode, Grp group loads,
// Hadamard rotation) and moe_common (route.cuh topk_strided, plan.cuh, sync.cuh PDL).
//
// Flow (P = K·T pairs, pair p = K·t + k; members = this rank's pairs grouped by local expert, m = a member index):
//   route    logit halves lp [T][2][E] (dec: one launch reading the router once for all T rows; prefill: a tiled kernel
//            — the same per-(row, expert, half) chain; P4754 moe_route_tc: the prompt kind's on the tensor cores in a
//            prefill rule, p4754_route_tc.cuh), then top-K + weights + local ids (dec: inside the one-block plan;
//            prefill: a warp a row, then moe_common's two-launch plan — the same members, an integer function)
//   rot      xh row m − m0 = [fp16(H128(y[t] · suh1[le]) · 2^-3.5) | the same with suh3]   (CTA = a member; dec: all
//            members, m0 = 0; prefill: a range of ≤ xh_rows members, the range's up runs before the next range's rot)
//   up       CTA = (item, 128 of the ni columns): warps 0–3 the w1 tiles (gate operand), warps 4–7 the w3 tiles of the
//            same columns (up operand), each warp a Grp pair of adjacent column tiles; 320 k tiles in one chain.
//            Epilogue (per member row): g, u, clamp, silu · u · w, bf16, the down's rotation → xd[m] (fp16, by member)
//   down     CTA = (item, 256 of the 5120 columns), warp = a Grp pair; ni/16 k tiles. Epilogue: d = bf16 → dq[p] (by pair)
//   combine  CTA = (row, 1024 columns): the row's pairs on this rank sorted by expert id, acc = 0 + d … (fp32), + add
// Mixed widths: every kernel family is a __global__ preamble (the item, the expert's table entry, PDL) + a body
// templated on K2 (with_k2: CTA-uniform). Launches are programmatic dependents (PDL): each waits (griddepcontrol.wait)
// before it reads its predecessor's output; up / down read their item and request their first weight groups before
// the wait (the plan finished at least two launches back). Launch order and loads only: no value depends on them.
// The official precision (moe.h; prompt chunks, q8 = kMoeQ8Fp8U): k_rot8 / k_q8 (q8_pf.cuh) in place of rot / up / down.
#include "kernels/moe/moe.h"

#include <cuda.h>  // P4975: CUtensorMap (encoded through the runtime's driver entry point)

#include <algorithm>
#include <type_traits>
#include <utility>

#include "core/log.h"
#include "kernels/expert/fmt_exl3.cuh"
#include "kernels/latent/dev.cuh"  // P4975: mbarriers, the proxy fence
#include "kernels/moe_common/plan.cuh"
#include "kernels/moe_common/route.cuh"
#include "kernels/moe_common/sync.cuh"
#include "model/patches.h"

namespace PLUS_NS {

namespace {

using exl3::fwht128;
using exl3::kHad;
using exl3::load4;
using moe_common::pdl_trigger;
using moe_common::pdl_wait;
template <int K2>
using G = exl3::Grp<K2, exl3::kMul1>;

constexpr int H = kMoeH;
constexpr int kHalf = H / 2;      // router halves (2560)
constexpr int kRI = kHalf / 256;  // 10 router steps of 8 values a lane (one half)
constexpr int kRowsDec = 16, kRowsPf = 64;
constexpr int kPlanPC = 64;       // chunks of the two-launch plan
constexpr int kAS = 72;           // prefill operand stage row stride (64 fp16 + 8: conflict-free ldmatrix, 16-B rows)
constexpr int kEyS = 260;         // epilogue row stride (floats)
constexpr int kXhRange = 4096;    // prefill: members a rot + up range (xh rows)
static_assert(kHalf % 256 == 0 && H % 256 == 0 && kMoeI % 128 == 0 && (kMoeI / 2) % 128 == 0, "shapes");

// the mixed kernels' width switch (moe_load checked 5 … 8; CTA-uniform, no divergence)
template <class F>
__device__ __forceinline__ void with_k2(int k2, F&& f) {
  if (k2 == 5) f(std::integral_constant<int, 5>{});
  else if (k2 == 6) f(std::integral_constant<int, 6>{});
  else if (k2 == 7) f(std::integral_constant<int, 7>{});
  else f(std::integral_constant<int, 8>{});
}

__device__ __forceinline__ uint32_t ld32(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }
// P4942 moe_ef: the decode kernels' weight stream with an L2 evict_first policy (the same words: loads only)
__device__ __forceinline__ uint64_t pol_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
template <int K2, bool EF>
__device__ __forceinline__ uint4 wload(const uint32_t* g, int lane, uint64_t pol) {
  if constexpr (EF) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(g + 4 * G<K2>::hold(lane)), "l"(pol));
    return v;
  } else {
    (void)pol;
    return G<K2>::load(g, lane);
  }
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint2 pack_h4(const float (&v)[4]) {  // fp16(v · 2^-3.5), 4 values
  const half2 a = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
  const half2 b = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) { exl3::mma(d, a, b); }
__device__ __forceinline__ float lane_tree(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
__device__ __forceinline__ void cvt8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]));
    f[2 * q] = v.x, f[2 * q + 1] = v.y;
  }
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], const half* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(s));
}
__device__ __forceinline__ void cp16(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void st4(float* p, const float (&v)[4]) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}

// rotated input block of one row: fp16(H128(y · suh) · 2^-3.5), the lane's 4 values
__device__ __forceinline__ uint2 rot4(const bf16* x, const half* suh, int lane) {
  float v[4], s[4];
  load4(x + 4 * lane, v);
  load4(suh + 4 * lane, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
  return pack_h4(v);
}

// up epilogue of one member row's 128 columns (lane: columns 4·lane + j of the block): g = bf16(H128(acc_g) · 2^-3.5 ·
// svh1), u = bf16(H128(acc_u) · 2^-3.5 · svh3), the clamps, a = bf16(w · (silu(g) · u)), xd = fp16(H128(a · suh2) ·
// 2^-3.5) (moe.h). sv1 / sv3 / su2: the expert's vectors at the block's first column.
__device__ __forceinline__ void up_finish(float (&g)[4], float (&u)[4], int lane, const half* sv1, const half* sv3,
                                          const half* su2, float w, half* xd) {
  fwht128(g, lane);
  fwht128(u, lane);
  float s1[4], s3[4], s2[4], o[4];
  load4(sv1 + 4 * lane, s1);
  load4(sv3 + 4 * lane, s3);
  load4(su2 + 4 * lane, s2);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float gv = bf16r(__fmul_rn(__fmul_rn(g[j], kHad), s1[j]));
    float uv = bf16r(__fmul_rn(__fmul_rn(u[j], kHad), s3[j]));
    uv = fminf(fmaxf(uv, -kMoeSwiglu), kMoeSwiglu);
    gv = fminf(gv, kMoeSwiglu);
    const float sg = __fdiv_rn(gv, __fadd_rn(1.f, expf(-gv)));  // F.silu: x / (1 + exp(−x))
    const float av = bf16r(__fmul_rn(w, __fmul_rn(sg, uv)));    // (weights * (silu(g) * up)).to(bf16)
    o[j] = __fmul_rn(av, s2[j]);
  }
  fwht128(o, lane);
  *reinterpret_cast<uint2*>(xd + 4 * lane) = pack_h4(o);
}
// down epilogue of one row's 128 columns: d = bf16(H128(acc) · 2^-3.5 · svh2) → dq
__device__ __forceinline__ void dn_finish(float (&v)[4], int lane, const half* svd, bf16* dq) {
  fwht128(v, lane);
  float sv[4];
  load4(svd + 4 * lane, sv);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), sv[j]);
  const __nv_bfloat162 a0 = __floats2bfloat162_rn(v[0], v[1]), a1 = __floats2bfloat162_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(dq + 4 * lane) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1));
}

// ---- router ---------------------------------------------------------------------------------------------------------
// dec: CTA = WPC experts × one half (blockIdx = 2 g + h, warp w = expert WPC g + w), the router half-row in registers
// (requested before the PDL wait); the rows' half staged once a CTA in passes of CH rows, two pass buffers. WPC only
// groups the warps: each (row, expert, half) is the same chain.
template <int CH>
constexpr int router_smem() { return 2 * CH * kHalf * 2; }  // CH 2: 20 KB
template <int CH, int WPC>
__global__ void __launch_bounds__(WPC * 32, 16 / WPC) k_router_dec(const bf16* __restrict__ y,
                                                                   const bf16* __restrict__ wr, int T, int E,
                                                                   float* __restrict__ lp) {
  constexpr int NT = WPC * 32;
  extern __shared__ __align__(16) uint16_t sx[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x & 1, e = (blockIdx.x >> 1) * WPC + warp;
  const uint4* w = reinterpret_cast<const uint4*>(wr + size_t(e) * H + h * kHalf) + lane;
  uint4 wv[kRI];
#pragma unroll
  for (int i = 0; i < kRI; ++i) wv[i] = moe_common::ld_stream(w + 32 * i);
  pdl_wait();
  pdl_trigger();
  constexpr int kBuf = CH * kHalf, kSeg = kHalf / 8;  // halves a pass buffer, 16-B pieces a row half
  const int np = (T + CH - 1) / CH;
  auto load = [&](int p) {
    if (p < np) {
      const int t0 = p * CH, n = min(CH, T - t0) * kSeg;
      uint16_t* b = sx + (p & 1) * kBuf;
      for (int q = threadIdx.x; q < n; q += NT) {
        const int r = q / kSeg, c = q - r * kSeg;
        cp16(b + r * kHalf + c * 8, y + size_t(t0 + r) * H + h * kHalf + c * 8, true);
      }
    }
    cp_commit();  // possibly empty: one group a pass on every thread
  };
  load(0);
  load(1);
  for (int p = 0; p < np; ++p) {
    cp_wait<1>();
    __syncthreads();
    const int t0 = p * CH, nr = min(CH, T - t0);
    const uint16_t* xr[CH];
#pragma unroll
    for (int r = 0; r < CH; ++r) xr[r] = sx + (p & 1) * kBuf + min(r, nr - 1) * kHalf + 8 * lane;
    float acc[CH] = {};
#pragma unroll
    for (int i = 0; i < kRI; ++i) {
      float wf[8];
      cvt8(wv[i], wf);
#pragma unroll
      for (int r = 0; r < CH; ++r) {
        float xf[8];
        cvt8(*reinterpret_cast<const uint4*>(xr[r] + i * 256), xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
      }
    }
    __syncthreads();  // buffer p & 1 read by every warp
    load(p + 2);
#pragma unroll
    for (int r = 0; r < CH; ++r)
      if (r < nr) {
        const float v = lane_tree(acc[r]);
        if (lane == 0) lp[(size_t(t0 + r) * 2 + h) * E + e] = v;
      }
  }
}

// P4925 moe_router2 (decode kind): CTA = 16 experts × one half (blockIdx = 2 g + h), warp w = experts 16 g + 2 w and
// 16 g + 2 w + 1 — both router half-rows in registers (requested before the PDL wait), so each staged x value read from
// shared memory and widened once serves two experts' chains; the rows' half staged once a CTA (one CTA an SM: E / 8
// CTAs) in passes of CH rows, two pass buffers. Each (row, expert, half) is k_router_dec's chain (lane c: k = 2560 h +
// 256 i + 8 c + j, i then j ascending, fmaf(x, w, acc) from 0) and xor tree: the same logits. (k_router_dec: four CTAs
// an SM staged the same half each and every warp read and widened every x value for one expert.)
template <int CH>
__global__ void __launch_bounds__(256, 1) k_router2(const bf16* __restrict__ y, const bf16* __restrict__ wr, int T,
                                                    int E, float* __restrict__ lp) {
  __shared__ __align__(16) uint16_t sx[2 * CH * kHalf];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x & 1, e = (blockIdx.x >> 1) * 16 + 2 * warp;
  const uint4* w0 = reinterpret_cast<const uint4*>(wr + size_t(e) * H + h * kHalf) + lane;
  const uint4* w1 = reinterpret_cast<const uint4*>(wr + size_t(e + 1) * H + h * kHalf) + lane;
  uint4 wa[kRI], wb[kRI];
#pragma unroll
  for (int i = 0; i < kRI; ++i) wa[i] = moe_common::ld_stream(w0 + 32 * i), wb[i] = moe_common::ld_stream(w1 + 32 * i);
  pdl_wait();
  pdl_trigger();
  constexpr int kBuf = CH * kHalf, kSeg = kHalf / 8;
  const int np = (T + CH - 1) / CH;
  auto load = [&](int p) {
    if (p < np) {
      const int t0 = p * CH, n = min(CH, T - t0) * kSeg;
      uint16_t* b = sx + (p & 1) * kBuf;
      for (int q = threadIdx.x; q < n; q += 256) {
        const int r = q / kSeg, c = q - r * kSeg;
        cp16(b + r * kHalf + c * 8, y + size_t(t0 + r) * H + h * kHalf + c * 8, true);
      }
    }
    cp_commit();  // possibly empty: one group a pass on every thread
  };
  load(0);
  load(1);
  for (int p = 0; p < np; ++p) {
    cp_wait<1>();
    __syncthreads();
    const int t0 = p * CH, nr = min(CH, T - t0);
    float a0[CH] = {}, a1[CH] = {};
#pragma unroll
    for (int i = 0; i < kRI; ++i) {
      float fa[8], fb[8];
      cvt8(wa[i], fa);
      cvt8(wb[i], fb);
#pragma unroll
      for (int r = 0; r < CH; ++r) {
        float xf[8];
        cvt8(*reinterpret_cast<const uint4*>(sx + (p & 1) * kBuf + min(r, nr - 1) * kHalf + i * 256 + 8 * lane), xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) a0[r] = fmaf(xf[j], fa[j], a0[r]), a1[r] = fmaf(xf[j], fb[j], a1[r]);
      }
    }
    __syncthreads();  // buffer p & 1 read by every warp
    load(p + 2);
#pragma unroll
    for (int r = 0; r < CH; ++r)
      if (r < nr) {
        const float v0 = lane_tree(a0[r]), v1 = lane_tree(a1[r]);
        if (lane == 0) lp[(size_t(t0 + r) * 2 + h) * E + e] = v0, lp[(size_t(t0 + r) * 2 + h) * E + e + 1] = v1;
      }
  }
}

// prefill: CTA = 16 rows × 32 experts × one half (blockIdx.z), warp = 8 rows × 8 experts (lane = k slice), 256-wide k
// steps in smem — the same per-(row, expert, half) chain as k_router_dec
constexpr int kRS = 256;
__global__ void __launch_bounds__(256, 1) k_router_pf(const bf16* __restrict__ x, const bf16* __restrict__ wr, int T,
                                                      int E, float* __restrict__ lp) {
  __shared__ __align__(16) uint16_t sx[2][16 * kRS], sw[2][32 * kRS];
  pdl_wait();
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = blockIdx.y * 16, e0 = blockIdx.x * 32, h = blockIdx.z, k0 = h * kHalf;
  const int wt = (warp >> 2) * 8, we = (warp & 3) * 8;
  auto stage = [&](int i, int b) {  // x 16 × 512 B, w 32 × 512 B: 48 × 32 16-B pieces, 6 a thread
#pragma unroll
    for (int q = 0; q < 6; ++q) {
      const int s = q * 256 + threadIdx.x, row = s >> 5, seg = s & 31;
      if (row < 16)
        cp16(&sx[b][row * kRS + seg * 8], x + size_t(min(t0 + row, T - 1)) * H + k0 + i * 256 + seg * 8, true);
      else
        cp16(&sw[b][(row - 16) * kRS + seg * 8], wr + size_t(e0 + row - 16) * H + k0 + i * 256 + seg * 8, true);
    }
    cp_commit();
  };
  float acc[8][8] = {};
  stage(0, 0);
  for (int i = 0; i < kRI; ++i) {
    if (i + 1 < kRI) {
      stage(i + 1, (i + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const int b = i & 1;
    float xf[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) cvt8(*reinterpret_cast<const uint4*>(&sx[b][(wt + r) * kRS + 8 * lane]), xf[r]);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float wf[8];
      cvt8(*reinterpret_cast<const uint4*>(&sw[b][(we + q) * kRS + 8 * lane]), wf);
#pragma unroll
      for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][q] = fmaf(xf[r][j], wf[j], acc[r][q]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float v = lane_tree(acc[r][q]);
      if (lane == 0 && t0 + wt + r < T) lp[(size_t(t0 + wt + r) * 2 + h) * E + e0 + we + q] = v;
    }
}

// P4976 moe_router_pf3: k_router_pf's tiles and chains (CTA = 16 rows × 32 experts × one half, warp = 8 rows × 8
// experts, lane c = the k slice 2560 h + 256 i + 8 c + j) with kRS3 256-k steps in flight (dynamic shared memory, one
// block barrier a step) and the warp's 64 lane trees as one butterfly: at each xor level (16, 8, 4, 2, 1) a lane keeps
// half its values and adds the partner's same values (own + other) — every sum the plain xor tree's pair, lane L ends
// with 2 of the 64 (row, expert) sums: the same logits
constexpr int kRS3 = 4;
constexpr int kRSmem3 = kRS3 * 48 * kRS * 2;  // 96 KB
__global__ void __launch_bounds__(256, 1) k_router_pf3(const bf16* __restrict__ x, const bf16* __restrict__ wr, int T,
                                                       int E, float* __restrict__ lp) {
  extern __shared__ __align__(16) uint16_t s3[];  // [kRS3][48][kRS]: rows 0–15 x, 16–47 w
  pdl_wait();
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = blockIdx.y * 16, e0 = blockIdx.x * 32, h = blockIdx.z, k0 = h * kHalf;
  const int wt = (warp >> 2) * 8, we = (warp & 3) * 8;
  auto stage = [&](int i, int b) {  // k_router_pf's pieces, 6 a thread
    uint16_t* d = s3 + size_t(b) * 48 * kRS;
#pragma unroll
    for (int q = 0; q < 6; ++q) {
      const int s = q * 256 + threadIdx.x, row = s >> 5, seg = s & 31;
      if (row < 16)
        cp16(d + row * kRS + seg * 8, x + size_t(min(t0 + row, T - 1)) * H + k0 + i * 256 + seg * 8, true);
      else
        cp16(d + row * kRS + seg * 8, wr + size_t(e0 + row - 16) * H + k0 + i * 256 + seg * 8, true);
    }
  };
#pragma unroll
  for (int p = 0; p < kRS3 - 1; ++p) {
    if (p < kRI) stage(p, p);
    cp_commit();
  }
  float acc[8][8] = {};
  for (int i = 0; i < kRI; ++i) {
    cp_wait<kRS3 - 2>();
    __syncthreads();  // step i landed; every warp's step i − 1 reads are past (its buffer is refilled next)
    if (i + kRS3 - 1 < kRI) stage(i + kRS3 - 1, (i + kRS3 - 1) % kRS3);
    cp_commit();
    const uint16_t* sx = s3 + size_t(i % kRS3) * 48 * kRS;
    const uint16_t* sw = sx + 16 * kRS;
    float xf[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) cvt8(*reinterpret_cast<const uint4*>(&sx[(wt + r) * kRS + 8 * lane]), xf[r]);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float wf[8];
      cvt8(*reinterpret_cast<const uint4*>(&sw[(we + q) * kRS + 8 * lane]), wf);
#pragma unroll
      for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][q] = fmaf(xf[r][j], wf[j], acc[r][q]);
    }
  }
  float v[64];
#pragma unroll
  for (int z = 0; z < 64; ++z) v[z] = acc[z >> 3][z & 7];
  int base = 0;
#pragma unroll
  for (int m = 16, n = 32; m > 0; m >>= 1, n >>= 1) {  // n: the values kept at this level
    const bool up = (lane & m) != 0;
#pragma unroll
    for (int z = 0; z < n; ++z) {
      const float snd = up ? v[z] : v[z + n], keep = up ? v[z + n] : v[z];
      v[z] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, snd, m));
    }
    if (up) base += n;
  }
#pragma unroll
  for (int z = 0; z < 2; ++z) {
    const int idx = base + z, r = idx >> 3, q = idx & 7;
    if (t0 + wt + r < T) lp[(size_t(t0 + wt + r) * 2 + h) * E + e0 + we + q] = v[z];
  }
}

// the routing policy's inputs (moe.h router)
struct RouteArgs {
  const float* bias;
  const float* bias_vl;  // null: no image rows
  const uint8_t* img;    // null: all text
  int e0, ne;            // this rank's experts
};
__device__ __forceinline__ const float* row_bias(const RouteArgs& ra, int t) {
  return (ra.img && ra.bias_vl && ra.img[t]) ? ra.bias_vl : ra.bias;
}
__device__ __forceinline__ int local_id(const RouteArgs& ra, int e) {
  return e >= ra.e0 && e < ra.e0 + ra.ne ? e - ra.e0 : -1;
}
// one row's top-K and weights (moe.h), the whole warp; lane k < K: id, w of slot k
template <int NJ, int K>
__device__ __forceinline__ void route_row(const float* __restrict__ lrow, const float* __restrict__ b, int lane,
                                          int& id, float& wk) {
  constexpr int E = 32 * NJ;
  float c[NJ], s[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int e = 32 * j + lane;
    const float l = __fadd_rn(lrow[e], lrow[E + e]);
    const float sp = l > kMoeSoftplusTh ? l : log1pf(expf(l));  // F.softplus (beta 1, threshold 20)
    s[j] = __fsqrt_rn(sp);
    c[j] = __fadd_rn(s[j], b[e]);
  }
  float sv, sum;
  moe_common::topk_strided<NJ, K>(c, s, lane, id, sv, sum);
  wk = __fmul_rn(__fdiv_rn(sv, __fadd_rn(sum, kMoeNormEps)), kMoeRouteScale);
}

// ---- plan -----------------------------------------------------------------------------------------------------------
// dec (P = K·T ≤ 1024): one block of 1024 threads, thread = pair. Top-K of every row (warp a row; skipped with ids_in:
// the given ids' local ids only), then this rank's pairs counted per (warp, local expert) by match_any, the bases by
// column and block scans, placed in pair order (members: local experts ascending, pairs ascending inside).
template <int NJ, int K, int NE, int R>
__global__ void __launch_bounds__(1024) k_plan_dec(const float* __restrict__ lp, const RouteArgs ra,
                                                   const int* __restrict__ ids_in, int T, int* __restrict__ ids,
                                                   float* __restrict__ wts, int* __restrict__ lid,
                                                   int4* __restrict__ items, int* __restrict__ info,
                                                   int* __restrict__ members) {
  static_assert(NE % 32 == 0 && NE <= 1024 && K * kMoeDecMax <= 1024, "a thread per expert / pair");
  constexpr int E = 32 * NJ;
  __shared__ int sid[1024];
  __shared__ __align__(4) uint16_t wc[32][NE];  // per (warp, local expert) count, then base (≤ 1024)
  __shared__ int eb[NE];
  __shared__ int wsum[NE / 32][3];
  pdl_wait();
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, P = T * K;
  if (ids_in) {
    int l = -1;
    if (tid < P) {
      l = local_id(ra, ids_in[tid]);
      lid[tid] = l;
    }
    sid[tid] = l;
  } else {
    for (int t = warp; t < T; t += 32) {
      int id;
      float wk;
      route_row<NJ, K>(lp + size_t(t) * 2 * E, row_bias(ra, t), lane, id, wk);
      if (lane < K) {
        const int p = t * K + lane, l = local_id(ra, id);
        ids[p] = id, wts[p] = wk, lid[p] = l, sid[p] = l;
      }
    }
    if (tid >= P) sid[tid] = -1;
  }
  for (int i = tid; i < 32 * NE / 2; i += 1024) reinterpret_cast<uint32_t*>(&wc[0][0])[i] = 0u;
  __syncthreads();
  const int e = sid[tid];
  const unsigned mask = __match_any_sync(0xffffffffu, e);
  const int rk = __popc(mask & ((1u << lane) - 1u));
  if (e >= 0 && rk == 0) wc[warp][e] = uint16_t(__popc(mask));
  __syncthreads();
  int c = 0, nt = 0, ic = 0, in = 0, iu = 0;
  if (tid < NE) {  // local expert tid: warp bases (column scan), then the block scan of (count, items, used)
    for (int w = 0; w < 32; ++w) {
      const int x = wc[w][tid];
      wc[w][tid] = uint16_t(c);
      c += x;
    }
    nt = (c + R - 1) / R;
    ic = c, in = nt, iu = c > 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int x = __shfl_up_sync(0xffffffffu, ic, o), y = __shfl_up_sync(0xffffffffu, in, o),
                z = __shfl_up_sync(0xffffffffu, iu, o);
      if (lane >= o) ic += x, in += y, iu += z;
    }
    if (lane == 31) wsum[warp][0] = ic, wsum[warp][1] = in, wsum[warp][2] = iu;
  }
  __syncthreads();
  if (tid < NE) {
    int bc = 0, bn = 0, bu = 0;
    for (int w = 0; w < warp; ++w) bc += wsum[w][0], bn += wsum[w][1], bu += wsum[w][2];
    const int off = bc + ic - c, it0 = bn + in - nt;
    eb[tid] = off;
    for (int j = 0; j < nt; ++j) items[it0 + j] = make_int4(tid, off + j * R, min(R, c - j * R), 0);
    if (tid == NE - 1) info[0] = bn + in, info[1] = bu + iu, info[2] = bc + ic, info[3] = 0;
  }
  __syncthreads();
  if (e >= 0) members[eb[e] + wc[warp][e] + rk] = tid;
}

// prefill: a warp a row → ids, w, local ids
template <int NJ, int K>
__global__ void __launch_bounds__(256) k_topk_pf(const float* __restrict__ lp, const RouteArgs ra, int T,
                                                 int* __restrict__ ids, float* __restrict__ wts,
                                                 int* __restrict__ lid) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= T) return;
  int id;
  float wk;
  route_row<NJ, K>(lp + size_t(t) * 2 * (32 * NJ), row_bias(ra, t), lane, id, wk);
  if (lane < K) {
    const int p = t * K + lane;
    ids[p] = id, wts[p] = wk, lid[p] = local_id(ra, id);
  }
}
// given ids → local ids (moe_plan_ids, prefill kind)
__global__ void __launch_bounds__(256) k_lid(const int* __restrict__ ids, int P, const RouteArgs ra,
                                             int* __restrict__ lid) {
  pdl_wait();
  pdl_trigger();
  const int p = blockIdx.x * 256 + threadIdx.x;
  if (p < P) lid[p] = local_id(ra, ids[p]);
}

template <int R>
struct PlanOut {  // moe_common plan_place's output: items of ≤ R members
  int4* items;
  int* info;
  int* members;
  __device__ __forceinline__ void expert(int e, int c, int oc, int nt, int on, int) const {
    for (int j = 0; j < nt; ++j) items[on + j] = make_int4(e, oc + j * R, min(R, c - j * R), 0);
  }
  __device__ __forceinline__ void total(int placed, int nt, int na) const {
    info[0] = nt, info[1] = na, info[2] = placed, info[3] = 0;
  }
  __device__ __forceinline__ void pair(int m, int p) const { members[m] = p; }
};

// ---- experts --------------------------------------------------------------------------------------------------------
struct ExpArgs {
  MoeW W;
  int K;              // slots a row
  const int4* items;
  const int* info;
  const int* members;
  const int* lid;     // [P] local expert of each pair
  const float* wts;   // [P] routing weights
  half* xh;           // [xh_rows][2][5120] the up operands of a member range
  half* xd;           // [P][ni] the down operand by member
  bf16* dq;           // [P][5120] the expert outputs by pair
  float* raw_up;      // tests: [P][2][ni] by member (null: off)
  float* raw_dn;      // tests: [P][5120] by member
};

// xh row m − m0 = rotations of member m's row with its expert's suh1 | suh3 (CTA = a member, warp = 10 of the 80
// 128-blocks)
__global__ void __launch_bounds__(256) k_rot(const bf16* __restrict__ y, const ExpArgs a, int m0, int m1) {
  pdl_wait();
  pdl_trigger();
  const int m = m0 + blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (m >= m1 || m >= a.info[2]) return;
  const int p = a.members[m], t = p / a.K, le = a.lid[p];
  const bf16* yr = y + size_t(t) * H;
  half* o = a.xh + size_t(m - m0) * 2 * H;
  for (int b = warp; b < 2 * (H / 128); b += 8) {
    const int mat = b >= H / 128, blk = b - mat * (H / 128);
    const half* su = (mat ? a.W.suh3 : a.W.suh1) + size_t(le) * H + blk * 128;
    *reinterpret_cast<uint2*>(o + mat * H + blk * 128 + 4 * lane) = rot4(yr + blk * 128, su, lane);
  }
}
// P4902 moe_rot_ld: k_rot with a warp's 10 blocks' loads (y, suh) all issued first, then rot4's arithmetic on each —
// one load latency a warp instead of ten (the stores to xh could alias the loads, so the base loop reloads after each)
__global__ void __launch_bounds__(256) k_rot_ld(const bf16* __restrict__ y, const ExpArgs a, int m0, int m1) {
  pdl_wait();
  pdl_trigger();
  const int m = m0 + blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (m >= m1 || m >= a.info[2]) return;
  const int p = a.members[m], t = p / a.K, le = a.lid[p];
  const bf16* yr = y + size_t(t) * H;
  half* o = a.xh + size_t(m - m0) * 2 * H;
  constexpr int NB = 2 * (H / 128) / 8;  // 10 blocks a warp: b = warp + 8 i
  float v[NB][4], s[NB][4];
#pragma unroll
  for (int i = 0; i < NB; ++i) {
    const int b = warp + 8 * i, mat = b >= H / 128, blk = b - mat * (H / 128);
    load4(yr + blk * 128 + 4 * lane, v[i]);
    load4((mat ? a.W.suh3 : a.W.suh1) + size_t(le) * H + blk * 128 + 4 * lane, s[i]);
  }
#pragma unroll
  for (int i = 0; i < NB; ++i) {
    const int b = warp + 8 * i, mat = b >= H / 128, blk = b - mat * (H / 128);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[i][j] = __fmul_rn(v[i][j], s[i][j]);
    fwht128(v[i], lane);
    *reinterpret_cast<uint2*>(o + mat * H + blk * 128 + 4 * lane) = pack_h4(v[i]);
  }
}
// P4970 moe_pf_tok (prompt kind): the member of each local pair, inv[members[m]] = m (another rank's pairs: never read)
__global__ void __launch_bounds__(256) k_inv(const ExpArgs a, int* __restrict__ inv) {
  pdl_wait();
  pdl_trigger();
  const int m = blockIdx.x * 256 + threadIdx.x;
  if (m < a.info[2]) inv[a.members[m]] = m;
}
// P4970: the xh rows of the members in [m0, m1) by row — CTA = a row t: y[t] read once (warp w its blocks w + 8 i),
// then for each of its pairs in the range the rotations with that expert's suh1 | suh3 — rot4's arithmetic on the same
// values: k_rot's xh rows (xh row m − m0, block layout as k_rot's). (P4977 moe_rot_tok2, retired 12-30: the next
// (pair, matrix)'s suh loads issued ahead — same bits, experts −0.13 ms: inside noise, pfm2-r2-u5)
__global__ void __launch_bounds__(256) k_rot_tok(const bf16* __restrict__ y, const ExpArgs a,
                                                 const int* __restrict__ inv, int m0, int m1) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  constexpr int NB = (H / 128) / 8;  // 5 of the row's 40 blocks a warp: blk = warp + 8 i
  int mm[8], ll[8], n = 0;           // the row's pairs in the range (≤ K = 6), slot order
  for (int k = 0; k < a.K; ++k) {
    const int p = t * a.K + k, le = a.lid[p];
    if (le < 0) continue;
    const int m = inv[p];
    if (m < m0 || m >= m1) continue;
    mm[n] = m, ll[n] = le, ++n;
  }
  if (n == 0) return;
  const bf16* yr = y + size_t(t) * H;
  float v[NB][4];
#pragma unroll
  for (int i = 0; i < NB; ++i) load4(yr + (warp + 8 * i) * 128 + 4 * lane, v[i]);
  for (int q = 0; q < n; ++q) {
    half* o = a.xh + size_t(mm[q] - m0) * 2 * H;
#pragma unroll
    for (int mat = 0; mat < 2; ++mat) {
      const half* su = (mat ? a.W.suh3 : a.W.suh1) + size_t(ll[q]) * H;
      float s[NB][4];
#pragma unroll
      for (int i = 0; i < NB; ++i) load4(su + (warp + 8 * i) * 128 + 4 * lane, s[i]);
#pragma unroll
      for (int i = 0; i < NB; ++i) {
        float w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = __fmul_rn(v[i][j], s[i][j]);
        fwht128(w, lane);
        *reinterpret_cast<uint2*>(o + mat * H + (warp + 8 * i) * 128 + 4 * lane) = pack_h4(w);
      }
    }
  }
}

// ---- decode kernels (16-row items, A fragments straight from L2) ---------------------------------------------------
struct DecSm {
  int rm[16], rp[16];
  size_t ra[16];
  float ey[16][kEyS];
};
// the chain of one warp over NG groups (D a batch: weights and operands of the next batch in flight under this one):
// acc[tile n][n8 half h] += A (rows g, g + 8 at x0 / x1, k = (group · KT + kk) · 16) × the group's tile (kk, n)
// KO (tests only, moe_test_ko): 0 the base; 1 no MMA (the fragments folded into acc by integer xor), 2 no decode (the
// group's raw words as the B fragments) — knockouts for the stage split, never served
template <int K2, int NG, int KO = 0, bool EF = false>
__device__ __forceinline__ void chain_dec(const uint32_t* wg, size_t kStride, const half* x0, const half* x1,
                                          bool v0, bool v1, int lane, float (&acc)[2][2][4], uint4 (&wn)[8 / G<K2>::KT],
                                          uint64_t pol = 0) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, D = 8 / KT;
  static_assert(NG % D == 0, "groups");
  uint32_t an[D][KT][4];
  auto loadx = [&](int kg0) {
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const int k = ((kg0 + d) * KT + kk) * 16;
        an[d][kk][0] = v0 ? ld32(x0 + k) : 0u;
        an[d][kk][1] = v1 ? ld32(x1 + k) : 0u;
        an[d][kk][2] = v0 ? ld32(x0 + k + 8) : 0u;
        an[d][kk][3] = v1 ? ld32(x1 + k + 8) : 0u;
      }
  };
  loadx(0);
  for (int kg0 = 0; kg0 < NG; kg0 += D) {
    uint4 wc[D];
    uint32_t ac[D][KT][4];
#pragma unroll
    for (int d = 0; d < D; ++d) {
      wc[d] = wn[d];
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int q = 0; q < 4; ++q) ac[d][kk][q] = an[d][kk][q];
    }
    if (kg0 + D < NG) {
#pragma unroll
      for (int d = 0; d < D; ++d) wn[d] = wload<K2, EF>(wg + size_t(kg0 + D + d) * kStride, lane, pol);
      loadx(kg0 + D);
    }
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          uint32_t b0[2], b1[2];
          if constexpr (KO == 2) {
            b0[0] = wc[d].x ^ uint32_t(2 * kk + n), b0[1] = wc[d].y, b1[0] = wc[d].z, b1[1] = wc[d].w;
          } else {
            GG::dec(wc[d], kk, n, lane, b0, b1);
          }
          if constexpr (KO == 1) {
            uint32_t* p0 = reinterpret_cast<uint32_t*>(acc[n][0]);
            uint32_t* p1 = reinterpret_cast<uint32_t*>(acc[n][1]);
            p0[0] ^= b0[0] ^ ac[d][kk][0], p0[1] ^= b0[1] ^ ac[d][kk][1], p0[2] ^= ac[d][kk][2];
            p1[0] ^= b1[0] ^ ac[d][kk][3], p1[1] ^= b1[1];
          } else {
            mma(acc[n][0], ac[d][kk], b0);
            mma(acc[n][1], ac[d][kk], b1);
          }
        }
  }
}
// ≤ 8 rows (an item of ≤ 8 members; rows g = lane / 4 at x0, valid v0): the transposed product D' = W'ᵀ · Xᵀ — the
// decoded tile as the MMA's A (m16 = the tile's 16 columns, its registers {b0[0], b1[0], b0[1], b1[1]}: the same
// fragments as B), the rows' operands as B (n8 = rows 0 … 7: {x[k 2t], x[k 2t + 8]} of row g, the base's a0 / a2), one
// m16n8k16 a tile instead of two. Element (column c, row r) = Σ_k W'[k][c] · X[r][k] + acc, k ascending from 0 in the
// same chain: the base's element (r, c). acc[n][0 … 3] = (column g, row 2t | 2t + 1), (column g + 8, row 2t | 2t + 1)
template <int K2, int NG, bool EF = false>
__device__ __forceinline__ void chain_dec_t8(const uint32_t* wg, size_t kStride, const half* x0, bool v0, int lane,
                                             float (&acc)[2][4], uint4 (&wn)[8 / G<K2>::KT], uint64_t pol = 0) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, D = 8 / KT;
  static_assert(NG % D == 0, "groups");
  uint32_t an[D][KT][2];
  auto loadx = [&](int kg0) {
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const int k = ((kg0 + d) * KT + kk) * 16;
        an[d][kk][0] = v0 ? ld32(x0 + k) : 0u;
        an[d][kk][1] = v0 ? ld32(x0 + k + 8) : 0u;
      }
  };
  loadx(0);
  for (int kg0 = 0; kg0 < NG; kg0 += D) {
    uint4 wc[D];
    uint32_t ac[D][KT][2];
#pragma unroll
    for (int d = 0; d < D; ++d) {
      wc[d] = wn[d];
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) ac[d][kk][0] = an[d][kk][0], ac[d][kk][1] = an[d][kk][1];
    }
    if (kg0 + D < NG) {
#pragma unroll
      for (int d = 0; d < D; ++d) wn[d] = wload<K2, EF>(wg + size_t(kg0 + D + d) * kStride, lane, pol);
      loadx(kg0 + D);
    }
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          uint32_t b0[2], b1[2];
          GG::dec(wc[d], kk, n, lane, b0, b1);
          const uint32_t wa[4] = {b0[0], b1[0], b0[1], b1[1]};
          exl3::mma(acc[n], wa, ac[d][kk]);
        }
  }
}

// up: CTA = (item, 128-column block b of ni); warp w: matrix w / 4 (w1 | w3), column tiles 8 b + 2 (w % 4) + {0, 1}
// a warp's sums of column tiles c0 + 16 n (n = 0, 1) into the epilogue rows: the base chain's acc[n][h] (rows g, g + 8)
// or, with t8 (≤ 8 rows), chain_dec_t8's acc[n] (columns g, g + 8 of rows 2t, 2t + 1)
__device__ __forceinline__ void ey_put(DecSm& sm, int c0, int g, int t, const float (&acc)[2][2][4]) {
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = c0 + n * 16 + h * 8 + 2 * t;
      sm.ey[g][c] = acc[n][h][0], sm.ey[g][c + 1] = acc[n][h][1];
      sm.ey[g + 8][c] = acc[n][h][2], sm.ey[g + 8][c + 1] = acc[n][h][3];
    }
}
__device__ __forceinline__ void ey_put_t8(DecSm& sm, int c0, int g, int t, const float (&acc)[2][4]) {
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int c = c0 + n * 16 + g;
    sm.ey[2 * t][c] = acc[n][0], sm.ey[2 * t + 1][c] = acc[n][1];
    sm.ey[2 * t][c + 8] = acc[n][2], sm.ey[2 * t + 1][c + 8] = acc[n][3];
  }
}
// KO: 0 the base, 1 / 2 chain_dec's knockouts (tests only), 4 the transposed chain (chain_dec_t8) on every item (P4900
// moe_t8: the caller's items have ≤ 8 members); EF: P4942's evict_first weight loads
template <int K2, int NI, int KO = 0, bool EF = false>
__device__ __forceinline__ void up_dec(const ExpArgs& a, const int4 it, const uint32_t* wgu, DecSm& sm) {
  using GG = G<K2>;
  constexpr int NG = H / 16 / GG::KT, NP = NI / 32;
  constexpr size_t kQ = moe_q_words(NI, K2), kStride = size_t(NP) * GG::kGW;
  const int le = it.x, b = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mat = warp >> 2, j = warp & 3;
  const uint32_t* wg = wgu + size_t(mat) * kQ + size_t(4 * b + j) * GG::kGW;
  const uint64_t pol = EF ? pol_first() : 0;
  uint4 wn[8 / GG::KT];
#pragma unroll
  for (int d = 0; d < 8 / GG::KT; ++d) wn[d] = wload<K2, EF>(wg + size_t(d) * kStride, lane, pol);
  if (threadIdx.x < 16) {
    const int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    sm.ra[threadIdx.x] = m >= 0 ? size_t(m) * 2 * H : 0;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int c0 = mat * 128 + 2 * j * 16;
  if constexpr (KO == 4) {
    float acc[2][4] = {};
    chain_dec_t8<K2, NG, EF>(wg, kStride, a.xh + sm.ra[g] + mat * H + 2 * t, sm.rm[g] >= 0, lane, acc, wn, pol);
    ey_put_t8(sm, c0, g, t, acc);
  } else {
    float acc[2][2][4] = {};
    chain_dec<K2, NG, KO, EF>(wg, kStride, a.xh + sm.ra[g] + mat * H + 2 * t, a.xh + sm.ra[g + 8] + mat * H + 2 * t,
                              sm.rm[g] >= 0, sm.rm[g + 8] >= 0, lane, acc, wn, pol);
    ey_put(sm, c0, g, t, acc);
  }
  __syncthreads();
  for (int r = warp; r < 16; r += 8) {
    const int m = sm.rm[r];
    if (m < 0) continue;
    float vg[4], vu[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) vg[q] = sm.ey[r][4 * lane + q], vu[q] = sm.ey[r][128 + 4 * lane + q];
    const int col = b * 128;
    if (a.raw_up) {
      st4(a.raw_up + (size_t(m) * 2 + 0) * NI + col + 4 * lane, vg);
      st4(a.raw_up + (size_t(m) * 2 + 1) * NI + col + 4 * lane, vu);
    }
    up_finish(vg, vu, lane, a.W.svh1 + size_t(le) * NI + col, a.W.svh3 + size_t(le) * NI + col,
              a.W.suh2 + size_t(le) * NI + col, a.wts[sm.rp[r]], a.xd + size_t(m) * NI + col);
  }
}
// down: CTA = (item, 256-column block nb of 5120); warp w = column tiles 16 nb + 2 w + {0, 1}
template <int K2, int NI, int KO = 0, bool EF = false>
__device__ __forceinline__ void dn_dec(const ExpArgs& a, const int4 it, const uint32_t* wd, DecSm& sm) {
  using GG = G<K2>;
  constexpr int NG = NI / 16 / GG::KT, NP = H / 32;
  constexpr size_t kStride = size_t(NP) * GG::kGW;
  const int le = it.x, nb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint32_t* wg = wd + size_t(nb * 8 + warp) * GG::kGW;
  const uint64_t pol = EF ? pol_first() : 0;
  uint4 wn[8 / GG::KT];
#pragma unroll
  for (int d = 0; d < 8 / GG::KT; ++d) wn[d] = wload<K2, EF>(wg + size_t(d) * kStride, lane, pol);
  if (threadIdx.x < 16) {
    const int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    sm.ra[threadIdx.x] = m >= 0 ? size_t(m) * NI : 0;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int c0 = 2 * warp * 16;
  if constexpr (KO == 4) {
    float acc[2][4] = {};
    chain_dec_t8<K2, NG, EF>(wg, kStride, a.xd + sm.ra[g] + 2 * t, sm.rm[g] >= 0, lane, acc, wn, pol);
    ey_put_t8(sm, c0, g, t, acc);
  } else {
    float acc[2][2][4] = {};
    chain_dec<K2, NG, KO, EF>(wg, kStride, a.xd + sm.ra[g] + 2 * t, a.xd + sm.ra[g + 8] + 2 * t, sm.rm[g] >= 0,
                              sm.rm[g + 8] >= 0, lane, acc, wn, pol);
    ey_put(sm, c0, g, t, acc);
  }
  __syncthreads();
  for (int r = warp; r < 16; r += 8) {
    const int m = sm.rm[r];
    if (m < 0) continue;
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      float v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] = sm.ey[r][bb * 128 + 4 * lane + q];
      const int col = nb * 256 + bb * 128;
      if (a.raw_dn) st4(a.raw_dn + size_t(m) * H + col + 4 * lane, v);
      dn_finish(v, lane, a.W.svh2 + size_t(le) * H + col, a.dq + size_t(sm.rp[r]) * H + col);
    }
  }
}
// the item is the plan's (finished before the previous launch passed its wait): it and the weights before the wait
// KO as up_dec's (P4900's form KO 4: 127 registers, two CTAs an SM)
template <int NI, int KO = 0, bool EF = false>
__global__ void __launch_bounds__(256) k_up_dec(const ExpArgs a) {
  __shared__ DecSm sm;
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  const uint2 x = a.W.eu[it.x];
  with_k2(int(x.y), [&](auto k) { up_dec<decltype(k)::value, NI, KO, EF>(a, it, a.W.gu + x.x, sm); });
}
template <int NI, int KO = 0, bool EF = false>
__global__ void __launch_bounds__(256) k_dn_dec(const ExpArgs a) {
  __shared__ DecSm sm;
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  const uint2 x = a.W.ed[it.x];
  with_k2(int(x.y), [&](auto k) { dn_dec<decltype(k)::value, NI, KO, EF>(a, it, a.W.d + x.x, sm); });
}
// the decode kernels of a KO form: the base 0, P4900's 4, the tests' knockouts 1 / 2 (moe_test_ko); ef: P4942 (the
// served forms 0 / 4)
template <int NI>
using DecK = void (*)(const ExpArgs);
template <int NI, bool UP>
DecK<NI> dec_kernel(int ko, bool ef) {
#define PLUS_DK(KO_, EF_) (UP ? DecK<NI>(k_up_dec<NI, KO_, EF_>) : DecK<NI>(k_dn_dec<NI, KO_, EF_>))
  switch (ko) {
    case 1: return PLUS_DK(1, false);
    case 2: return PLUS_DK(2, false);
    case 4: return ef ? PLUS_DK(4, true) : PLUS_DK(4, false);
    default: return ef ? PLUS_DK(0, true) : PLUS_DK(0, false);
  }
#undef PLUS_DK
}

// ---- prefill kernels (64-row items, A staged in shared memory by cp.async in 64-k chunks, double-buffered) ---------
struct PfSm {
  int rm[64], rp[64];
  size_t ra[64];
};
constexpr int kSmemUpPf = 2 * 2 * 64 * kAS * 2;  // A [2 buf][2 mat][64][72] fp16 = 36,864 B ≥ ey [32][260] fp32
constexpr int kSmemDnPf = 32 * kEyS * 4;         // ey [32][260] fp32 = 33,280 B ≥ A [2 buf][64][72] fp16
static_assert(kSmemUpPf >= 32 * kEyS * 4 && kSmemDnPf >= 2 * 64 * kAS * 2 && kSmemUpPf <= kSmemDefault, "smem");
// the chain of one warp over NC 64-k chunks of the staged rows (A = the chunk's [64][kAS] tile of the warp's operand):
// acc[m16][tile n][half h]; the staging is the caller's (stage(c, buf) issues chunk c's cp.async into buffer buf).
// KO (tests only, PLUS_MOE_KO builds: timing knockouts, outputs meaningless; 0 = the kernel): 1 no MMA (the operands
// xor-folded into the accumulators instead), 2 no decode (the group words as the B fragments), 64 no weight reloads,
// 128 no block barriers in the loop (racy operands)
template <int K2, int NC, int KO = 0, class Stage>
__device__ __forceinline__ void chain_pf(const uint32_t* wg, size_t kStride, const half* As, int abuf, int nm, int lane,
                                         Stage&& stage, float (&acc)[4][2][2][4], uint4 (&wn)[4 / G<K2>::KT]) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, GPC = 4 / KT;  // groups a 64-k chunk
  stage(0, 0);
  for (int c = 0; c < NC; ++c) {
    if (c + 1 < NC) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    if constexpr ((KO & 128) == 0) __syncthreads();
    uint4 wc[GPC];
#pragma unroll
    for (int q = 0; q < GPC; ++q) wc[q] = wn[q];
    if (c + 1 < NC && !(KO & 64))
#pragma unroll
      for (int q = 0; q < GPC; ++q) wn[q] = GG::load(wg + size_t((c + 1) * GPC + q) * kStride, lane);
    const half* A = As + size_t(c & 1) * abuf;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t bq[2][2][2];
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        if constexpr ((KO & 2) != 0) {
          const uint4 w = wc[i / KT];
          bq[n][0][0] = w.x ^ uint32_t(i), bq[n][0][1] = w.y ^ uint32_t(n), bq[n][1][0] = w.z, bq[n][1][1] = w.w;
        } else {
          GG::dec(wc[i / KT], i % KT, n, lane, bq[n][0], bq[n][1]);
        }
      }
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nm) break;
        uint32_t af[4];
        ldsm4(af, A + (m * 16 + (lane & 15)) * kAS + i * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          if constexpr ((KO & 1) != 0) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              float* d = acc[m][n][h];
              d[0] = __uint_as_float(__float_as_uint(d[0]) ^ af[0] ^ af[1]);
              d[1] = __uint_as_float(__float_as_uint(d[1]) ^ af[2] ^ af[3]);
              d[2] = __uint_as_float(__float_as_uint(d[2]) ^ bq[n][h][0] ^ bq[n][h][1]);
            }
          } else {
            mma(acc[m][n][0], af, bq[n][0]);
            mma(acc[m][n][1], af, bq[n][1]);
          }
        }
      }
    }
    if constexpr ((KO & 128) == 0) __syncthreads();
  }
}
// tests only (KO 8, no epilogue): keep the sums alive without storing them (a.K is never negative)
__device__ __forceinline__ void ko_sink(const ExpArgs& a, const float (&acc)[4][2][2][4]) {
  float s = 0.f;
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int q = 0; q < 4; ++q) s += acc[m][n][h][q];
  if (a.K < 0) a.dq[threadIdx.x] = __float2bfloat16_rn(s);
}
// up: CTA = (128-column block b, item); members outside [mr.x, mr.y) are not computed (the range's xh rows: m − mr.x).
// KO (tests only, chain_pf's bits and): 4 no operand copies, 8 no epilogue, 16 operand rows from L2 (every CTA the
// range's first 64 rows), 32 weights from L2 (every CTA local expert 0's words), 256 the operand chunk read as one
// contiguous 16 KB slab an item (an item's slab of 1.3 MB, items 64 apart: DRAM as before)
template <int K2, int NI, int KO = 0>
__device__ __forceinline__ void up_pf(const ExpArgs& a, const int2 mr, const int4 it, const uint32_t* wgu,
                                      unsigned char* smem, PfSm& sm) {
  using GG = G<K2>;
  constexpr int NP = NI / 32;
  constexpr size_t kQ = moe_q_words(NI, K2), kStride = size_t(NP) * GG::kGW;
  half* As = reinterpret_cast<half*>(smem);
  float* ey = reinterpret_cast<float*>(smem);
  const int le = it.x, b = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const int mat = warp >> 2, j = warp & 3;
  if constexpr ((KO & 32) != 0) wgu = a.W.gu;
  const uint32_t* wg = wgu + size_t(mat) * kQ + size_t(4 * b + j) * GG::kGW;
  uint4 wn[4 / GG::KT];
#pragma unroll
  for (int q = 0; q < 4 / GG::KT; ++q) wn[q] = GG::load(wg + size_t(q) * kStride, lane);
  if (threadIdx.x < 64) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if (m < mr.x || m >= mr.y) m = -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    sm.ra[threadIdx.x] = m >= 0 ? size_t((KO & 16) ? int(threadIdx.x) : m - mr.x) * 2 * H : 0;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int nm = (it.z + 15) >> 4;
  float acc[4][2][2][4] = {};
  auto stage = [&](int c, int buf) {  // 2 mats × 64 rows × 128 B: 4 × 16 B a thread
    if constexpr ((KO & 4) == 0) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int s = q * 256 + threadIdx.x, mt = s >> 9, r = (s >> 3) & 63, seg = s & 7;
        if constexpr ((KO & 256) != 0)
          cp16(As + ((buf * 2 + mt) * 64 + r) * kAS + seg * 8,
               a.xh + size_t(blockIdx.y % 64) * (80 * 8192) + (size_t(c) * 128 + mt * 64 + r) * 64 + seg * 8, true);
        else
          cp16(As + ((buf * 2 + mt) * 64 + r) * kAS + seg * 8, a.xh + sm.ra[r] + mt * H + c * 64 + seg * 8,
               sm.rm[r] >= 0);
      }
    }
    cp_commit();
  };
  chain_pf<K2, H / 64, KO>(wg, kStride, As + mat * 64 * kAS, 2 * 64 * kAS, nm, lane, stage, acc, wn);
  if constexpr ((KO & 8) != 0) {
    ko_sink(a, acc);
    return;
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = mat * 128 + (2 * j + n) * 16 + h * 8 + 2 * t, r = mm * 16 + g, m4 = 2 * hf + mm;
          ey[r * kEyS + c] = acc[m4][n][h][0], ey[r * kEyS + c + 1] = acc[m4][n][h][1];
          ey[(r + 8) * kEyS + c] = acc[m4][n][h][2], ey[(r + 8) * kEyS + c + 1] = acc[m4][n][h][3];
        }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, row = hf * 32 + r, m = sm.rm[row];
      if (m < 0) continue;
      float vg[4], vu[4];
#pragma unroll
      for (int z = 0; z < 4; ++z) vg[z] = ey[r * kEyS + 4 * lane + z], vu[z] = ey[r * kEyS + 128 + 4 * lane + z];
      const int col = b * 128;
      if (a.raw_up) {
        st4(a.raw_up + (size_t(m) * 2 + 0) * NI + col + 4 * lane, vg);
        st4(a.raw_up + (size_t(m) * 2 + 1) * NI + col + 4 * lane, vu);
      }
      up_finish(vg, vu, lane, a.W.svh1 + size_t(le) * NI + col, a.W.svh3 + size_t(le) * NI + col,
                a.W.suh2 + size_t(le) * NI + col, a.wts[sm.rp[row]], a.xd + size_t(m) * NI + col);
    }
  }
}
// down: CTA = (256-column block nb, item). KO: as up_pf's (16: the first 64 member rows of xd, 32: local expert 0)
template <int K2, int NI, int KO = 0>
__device__ __forceinline__ void dn_pf(const ExpArgs& a, const int4 it, const uint32_t* wd, unsigned char* smem,
                                      PfSm& sm) {
  using GG = G<K2>;
  constexpr int NP = H / 32;
  constexpr size_t kStride = size_t(NP) * GG::kGW;
  half* As = reinterpret_cast<half*>(smem);
  float* ey = reinterpret_cast<float*>(smem);
  const int le = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  if constexpr ((KO & 32) != 0) wd = a.W.d;
  const uint32_t* wg = wd + size_t(nb * 8 + warp) * GG::kGW;
  uint4 wn[4 / GG::KT];
#pragma unroll
  for (int q = 0; q < 4 / GG::KT; ++q) wn[q] = GG::load(wg + size_t(q) * kStride, lane);
  if (threadIdx.x < 64) {
    const int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    sm.ra[threadIdx.x] = m >= 0 ? size_t((KO & 16) ? int(threadIdx.x) : m) * NI : 0;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int nm = (it.z + 15) >> 4;
  float acc[4][2][2][4] = {};
  auto stage = [&](int c, int buf) {  // 64 rows × 128 B: 2 × 16 B a thread
    if constexpr ((KO & 4) == 0) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int s = q * 256 + threadIdx.x, r = s >> 3, seg = s & 7;
        if constexpr ((KO & 256) != 0)
          cp16(As + (buf * 64 + r) * kAS + seg * 8,
               a.xd + size_t(blockIdx.y % 512) * (18 * 4096) + (size_t(c) * 64 + r) * 64 + seg * 8, true);
        else
          cp16(As + (buf * 64 + r) * kAS + seg * 8, a.xd + sm.ra[r] + c * 64 + seg * 8, sm.rm[r] >= 0);
      }
    }
    cp_commit();
  };
  chain_pf<K2, NI / 64, KO>(wg, kStride, As, 64 * kAS, nm, lane, stage, acc, wn);
  if constexpr ((KO & 8) != 0) {
    ko_sink(a, acc);
    return;
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = (2 * warp + n) * 16 + h * 8 + 2 * t, r = mm * 16 + g, m4 = 2 * hf + mm;
          ey[r * kEyS + c] = acc[m4][n][h][0], ey[r * kEyS + c + 1] = acc[m4][n][h][1];
          ey[(r + 8) * kEyS + c] = acc[m4][n][h][2], ey[(r + 8) * kEyS + c + 1] = acc[m4][n][h][3];
        }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, row = hf * 32 + r, m = sm.rm[row];
      if (m < 0) continue;
#pragma unroll
      for (int bb = 0; bb < 2; ++bb) {
        float v[4];
#pragma unroll
        for (int z = 0; z < 4; ++z) v[z] = ey[r * kEyS + bb * 128 + 4 * lane + z];
        const int col = nb * 256 + bb * 128;
        if (a.raw_dn) st4(a.raw_dn + size_t(m) * H + col + 4 * lane, v);
        dn_finish(v, lane, a.W.svh2 + size_t(le) * H + col, a.dq + size_t(sm.rp[row]) * H + col);
      }
    }
  }
}
template <int NI, int KO = 0>
__global__ void __launch_bounds__(256, 2) k_up_pf(const ExpArgs a, const int2 mr) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ PfSm sm;
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  const uint2 x = a.W.eu[it.x];
  with_k2(int(x.y), [&](auto k) { up_pf<decltype(k)::value, NI, KO>(a, mr, it, a.W.gu + x.x, smem, sm); });
}
template <int NI, int KO = 0>
__global__ void __launch_bounds__(256, 2) k_dn_pf(const ExpArgs a) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ PfSm sm;
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  const uint2 x = a.W.ed[it.x];
  with_k2(int(x.y), [&](auto k) { dn_pf<decltype(k)::value, NI, KO>(a, it, a.W.d + x.x, smem, sm); });
}

// the official precision's prompt-chunk kernels k_rot8 / k_q8 (moe.h; a fragment of this namespace: the helpers and
// ExpArgs above)
#include "kernels/moe/q8_pf.cuh"
static_assert(int(exl3::kQ8Fp8U) == kMoeQ8Fp8U, "moe.h kMoeQ8Fp8U");

// P2711 moe_dec_q: the decode-kind experts as one persistent queue launch (a fragment of this namespace)
#include "kernels/moe/p2711_moe_dec_q.cuh"

// P4754 moe_route_tc: the prompt kind's router logits on the tensor cores (a fragment of this namespace)
#include "kernels/moe/p4754_route_tc.cuh"

// P4975 moe_pf_tma (+ P4974 moe_pf_l2w): the prompt-kind up / down on tensor-TMA mbarrier rings (a fragment of this
// namespace)
#include "kernels/moe/p4975_pf_tma.cuh"

// ---- combine: CTA = (row, 1024 columns), thread = 4 columns. The row's pairs on this rank sorted by expert id (≤ 6,
// insertion sort), acc = 0 then acc + d in that order (fp32), + add; fp32 or bf16 out
__global__ void __launch_bounds__(256) k_comb(const bf16* __restrict__ dq, const int* __restrict__ ids, int K, int e0,
                                              int ne, const void* __restrict__ add, int add_f32, long lda,
                                              void* __restrict__ out, int out_f32, long ldo) {
  __shared__ int sp[8], sn;
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, tid = threadIdx.x;
  if (tid == 0) {
    int n = 0, pe[8];
    for (int k = 0; k < K; ++k) {
      const int e = ids[t * K + k];
      if (e < e0 || e >= e0 + ne) continue;
      int i = n++;
      for (; i > 0 && pe[i - 1] > e; --i) pe[i] = pe[i - 1], sp[i] = sp[i - 1];
      pe[i] = e, sp[i] = t * K + k;
    }
    sn = n;
  }
  __syncthreads();
  const int c = blockIdx.y * 1024 + 4 * tid;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < sn; ++i) {
    float d[4];
    load4(dq + size_t(sp[i]) * H + c, d);
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[q] = __fadd_rn(acc[q], d[q]);
  }
  if (add) {
    float v[4];
    if (add_f32) load4(static_cast<const float*>(add) + size_t(t) * lda + c, v);
    else load4(static_cast<const bf16*>(add) + size_t(t) * lda + c, v);
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[q] = __fadd_rn(acc[q], v[q]);
  }
  if (out_f32) {
    st4(static_cast<float*>(out) + size_t(t) * ldo + c, acc);
  } else {
    const __nv_bfloat162 a0 = __floats2bfloat162_rn(acc[0], acc[1]), a1 = __floats2bfloat162_rn(acc[2], acc[3]);
    *reinterpret_cast<uint2*>(static_cast<bf16*>(out) + size_t(t) * ldo + c) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1));
  }
}

// ---- pack, W', plain read -------------------------------------------------------------------------------------------
// one matrix's stored tiles (uint32 view of the int16 trellis [Kt][Nt][kW]) → Grp groups [Kt/KT kg][Nt/2 np][kGW]
template <int K2>
__global__ void __launch_bounds__(256) k_pack(int Kt, int Nt, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, kW = GG::TL::kW;
  const int NP = Nt / 2;
  const size_t n = size_t(Kt) * Nt * kW;
  for (size_t q = size_t(blockIdx.x) * 256 + threadIdx.x; q < n; q += size_t(gridDim.x) * 256) {
    const int i = int(q % kW), m = int((q / kW) % 2), kk = int((q / (2 * kW)) % KT);
    const size_t gi = q / (size_t(2) * kW * KT);
    const int kg = int(gi / NP), np = int(gi % NP);
    dst[gi * GG::kGW + GG::pos(kk, m, i)] = src[(size_t(kg * KT + kk) * Nt + 2 * np + m) * kW + i];
  }
}
// W' of one packed matrix: warp = one group, tile (kk, m) → k tile kg·KT + kk, column tile 2 np + m; out [16 Kt][16 Nt]
template <int K2>
__global__ void __launch_bounds__(256) k_wprime(const uint32_t* __restrict__ buf, int Kt, int Nt, half* __restrict__ out) {
  using GG = G<K2>;
  const int NP = Nt / 2, ngrp = (Kt / GG::KT) * NP;
  const int gi = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (gi >= ngrp) return;
  const uint4 v = GG::load(buf + size_t(gi) * GG::kGW, lane);
  const int kg = gi / NP, j = gi % NP, ld = 16 * Nt;
  const int r = 2 * (lane & 3), c = lane >> 2;
#pragma unroll
  for (int kk = 0; kk < GG::KT; ++kk)
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      uint32_t b0[2], b1[2];
      GG::dec(v, kk, m, lane, b0, b1);
      half* o = out + size_t(kg * GG::KT + kk) * 16 * ld + (2 * j + m) * 16;
      const uint32_t q4[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const half2 hh = *reinterpret_cast<const half2*>(&q4[q]);
        const int rr = r + (q & 1) * 8, cc = c + (q >> 1) * 8;
        o[size_t(rr) * ld + cc] = __low2half(hh);
        o[size_t(rr + 1) * ld + cc] = __high2half(hh);
      }
    }
}
// tests (moe_read_pattern): the decode kernels' weight loads alone — k_up_dec's / k_dn_dec's grid, warps and group
// addresses, 8 groups in flight a warp, the words folded into a sink (no decode, no MMA, no operands, no epilogue)
template <int NI, bool UP>
__global__ void __launch_bounds__(256) k_pat(const ExpArgs a, uint32_t* __restrict__ sink) {
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint2 x = UP ? a.W.eu[it.x] : a.W.ed[it.x];
  uint32_t acc = 0;
  with_k2(int(x.y), [&](auto k) {
    using GG = G<decltype(k)::value>;
    constexpr int NG = (UP ? H : NI) / 16 / GG::KT, NP = (UP ? NI : H) / 32;
    constexpr size_t kStride = size_t(NP) * GG::kGW;
    const uint32_t* wg = UP ? a.W.gu + x.x + size_t(warp >> 2) * moe_q_words(NI, decltype(k)::value) +
                                  size_t(4 * blockIdx.y + (warp & 3)) * GG::kGW
                            : a.W.d + x.x + size_t(blockIdx.y * 8 + warp) * GG::kGW;
#pragma unroll 8
    for (int kg = 0; kg < NG; ++kg) {
      const uint4 v = GG::load(wg + size_t(kg) * kStride, lane);
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  });
  if (acc == 0x9e3779b9u) sink[0] = acc;  // keeps the loads
}

// plain read of local experts' gu + d words: blockIdx.y = expert j (its widths from the tables)
__global__ void __launch_bounds__(256) k_read(const MoeW W, int ni, const int* __restrict__ le,
                                              uint32_t* __restrict__ sink) {
  const int e = le[blockIdx.y];
  const uint2 u = W.eu[e], d = W.ed[e];
  const size_t qu = 2 * moe_q_words(ni, int(u.y)) / 4, per = qu + moe_q_words(ni, int(d.y)) / 4;
  const uint4* pu = reinterpret_cast<const uint4*>(W.gu + u.x);
  const uint4* pd = reinterpret_cast<const uint4*>(W.d + d.x);
  uint32_t acc = 0;
  for (size_t q = size_t(blockIdx.x) * 256 + threadIdx.x; q < per; q += size_t(gridDim.x) * 256) {
    const uint4 v = moe_common::ld_stream(q < qu ? pu + q : pd + (q - qu));
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;  // keeps the loads
}
// the plan's used local experts: items lie in local expert order, an expert's first item counts it (moe_count_used)
__global__ void __launch_bounds__(256) k_count(const MoeW W, int ni, const int4* __restrict__ items,
                                               const int* __restrict__ info, unsigned long long* __restrict__ acc) {
  unsigned long long c = 0, b = 0;
  const int n = info[0];
  for (int i = threadIdx.x; i < n; i += 256) {
    const int e = items[i].x;
    if (i > 0 && items[i - 1].x == e) continue;
    const uint2 u = W.eu[e], d = W.ed[e];
    c += 1;
    b += (2 * moe_q_words(ni, int(u.y)) + moe_q_words(ni, int(d.y))) * 4 + size_t(3 * H + 3 * ni) * 2;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o), b += __shfl_xor_sync(0xffffffffu, b, o);
  if ((threadIdx.x & 31) == 0 && c) atomicAdd(&acc[0], c), atomicAdd(&acc[1], b);
}

// ---- host helpers ----------------------------------------------------------------------------------------------------
template <class... P, class... A>
void launch(void (*k)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A&&... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{g, b, smem, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}

// the compile-time shapes of a MoeCfg: NJ = E / 32, K, NE = local experts
template <int NJ_, int K_, int NE_>
struct Shape {
  static constexpr int NJ = NJ_, K = K_, NE = NE_;
};
template <class F>
void with_shape(const MoeCfg& c, F&& f) {
  if (c.E == kMoeEMain) {
    if (c.split == kMoeEP) f(Shape<12, 6, 192>{});
    else f(Shape<12, 6, 384>{});
  } else {
    if (c.split == kMoeEP) f(Shape<4, 3, 64>{});
    else f(Shape<4, 3, 128>{});
  }
}
template <class F>
void with_ni(int ni, F&& f) {
  if (ni == kMoeI) f(std::integral_constant<int, kMoeI>{});
  else f(std::integral_constant<int, kMoeI / 2>{});
}

float* g_raw_up = nullptr;
float* g_raw_dn = nullptr;
int g_stages = 14;  // moe_test_stages (tests only): the A16 launches a call issues (moe.h; prompt and decode kinds)
int g_ko = 0;     // moe_test_ko (tests only): the decode kernels' form (dec_kernel; 0: the patches decide)
int g_qmin = -1;  // moe_test_ko (tests only): P2711's first row count (−1: p2711::kTMin)
int g_rmask = 3;  // moe_test_route (tests only): the decode route's launches (1 router, 2 plan)
int g_r2min = -1; // moe_test_route (tests only): P4925's first row count (−1: kR2Min)
constexpr int kR2Min = 12;  // P4925: main-layer decode routes of ≥ 12 rows (test_moe --router2: T 6 +1.1, 8 −0.1, 12 −2.9 µs)
constexpr int kPfL2 = 4;   // P4974: L2 prefetch distance of the weight groups (64-k chunks)
constexpr int kPfBig = 1024;  // P4970 / P4975: prompt-kind calls from 1,024 rows (pfm2-r2-u3: TMA at 128 / 509 / 1144 rows
                              // +0.08 / ± 0 / −0.27 ms; P4970 at 128 / 509 +0.06 / +0.05, pfm2-u1)
constexpr int kQT8Min = 4;  // P4904: main-layer P2711 from 4 rows (test_moe --dec: M 4 / 6 faster than P4900's base path)
// P4944: main-layer calls of ≤ 4 rows (moe2-r2-u4 vs u1, experts + combine µs on real routing: M 1 / 2 / 3 / 4 174.2 /
// 269.4 / 340.8 / 396.2 → 171.8 / 264.1 / 335.2 / 391.8; M 6 488.3 → 487.5, M 12 / 24 and the drafter's T 20 slower)
constexpr int kQCombMax = 4;
int g_ko_up = 0, g_ko_dn = 0;  // moe_test_ko_pf (tests only, PLUS_MOE_KO builds): the base up / down's knockouts (chain_pf)
half* g_xh_ext = nullptr;  // moe_test_xh (tests only): P4970's up operand buffer instead of the dq region
long g_xh_ext_rows = 0;
#ifdef PLUS_MOE_KO
// the knockout forms test_moe --ko times (TP: NI 1152): 1 MMA, 2 decode, 4 copies, 8 epilogue, 16 operand rows from L2,
// 32 weights from L2, 64 weight reloads; 48 = everything from L2, 78 = only the MMA chain (+ ldmatrix), 11 = only loads
// 128 no barriers, 256 contiguous operand slabs; loads-only (11) + 4 / 64 / 128 / 256 / 16 / 32: its parts
#define PLUS_KO_LIST(X) X(1) X(2) X(4) X(8) X(16) X(32) X(48) X(78) X(11) X(15) X(75) X(139) X(267) X(27) X(43) X(128) X(256)
template <int NI>
void ko_up(int ko, dim3 g, cudaStream_t s, const ExpArgs& a, int2 mr) {
#define PLUS_KO_UP(v) \
  if (ko == v) return launch(k_up_pf<NI, v>, g, dim3(256), size_t(kSmemUpPf), s, a, mr);
  PLUS_KO_LIST(PLUS_KO_UP)
#undef PLUS_KO_UP
  qlog::fail("moe", "knockout %d not built", ko);
}
template <int NI>
void ko_dn(int ko, dim3 g, cudaStream_t s, const ExpArgs& a) {
#define PLUS_KO_DN(v) \
  if (ko == v) return launch(k_dn_pf<NI, v>, g, dim3(256), size_t(kSmemDnPf), s, a);
  PLUS_KO_LIST(PLUS_KO_DN)
#undef PLUS_KO_DN
  qlog::fail("moe", "knockout %d not built", ko);
}
#endif
using Q8U = exl3::Q8FU;  // the official precision's form (moe.h)

void pack_dev_k(int k2, int Kt, int Nt, const int16_t* src, uint32_t* d, cudaStream_t s) {
  auto k = k2 == 5 ? k_pack<5> : k2 == 6 ? k_pack<6> : k2 == 7 ? k_pack<7> : k_pack<8>;
  k<<<1024, 256, 0, s>>>(Kt, Nt, reinterpret_cast<const uint32_t*>(src), d);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

struct MoeScratch {
  MoeCfg c;
  int max_rows = 0, xh_rows = 0;
  float* lp = nullptr;     // [T][2][E]
  int* ids = nullptr;      // [P] (moe_route's when the caller passes none)
  float* wts = nullptr;    // [P]
  int* lid = nullptr;      // [P]
  int* members = nullptr;  // [P]
  int* hist = nullptr;     // [64][ne]
  int4* items = nullptr;   // [P + ne]
  int* info = nullptr;     // [4]
  half* xh = nullptr;      // [xh_rows][2][5120]
  half* xd = nullptr;      // [P][ni]
  bf16* dq = nullptr;      // [P][5120]
  int pq = 0, q_items = 0; // P2711: decode pairs K · min(max_rows, 128), their items bound
  float* qs = nullptr;     // P2711: up sums [2][pq][ni] then down sums [pq][5120] fp32
  uint32_t* qc = nullptr;  // P2711: counters (0 between calls)
  int* inv = nullptr;      // P4970: [P] the member of each local pair
};

namespace {
void cfg_check(const MoeCfg& c) {
  if (!moe_cfg_ok(c.E, c.K) || (c.split != kMoeEP && c.split != kMoeTP) || c.rank < 0 || c.rank >= kMoeWorld)
    qlog::fail("moe", "config E %d K %d split %d rank %d (384 / 6 or 128 / 3, EP or TP, rank 0 / 1)", c.E, c.K, c.split,
               c.rank);
}
// xh rows: at least a decode-kind call's pairs (≤ K × 128: its up reads xh by member in one launch); a prefill call's
// up runs in member ranges of ≤ kXhRange
int xh_rows(const MoeCfg& c, int max_rows) {
  return std::max(c.K * std::min(max_rows, kMoeDecMax), std::min(c.K * max_rows, kXhRange));
}
int max_items(const MoeCfg& c, int T, bool dec);
// P2711's workspace (reserved with the scratch, by rows only): fp32 sums of the queue's pairs (≤ 48 rows) and the counters
constexpr int kQRows = 48;  // = p2711::kTMax (the fragment comes later in this file: checked there)
int q_pairs(const MoeCfg& c, int max_rows) { return c.K * std::min(max_rows, kQRows); }
size_t q_sum_floats(const MoeCfg& c, int pq) { return size_t(pq) * (2 * c.ni() + H); }
}  // namespace

size_t moe_scratch_bytes(const MoeCfg& c, int max_rows) {
  cfg_check(c);
  const size_t T = size_t(max_rows), P = T * c.K;
  return T * 2 * c.E * 4 + P * 4 * 4 + size_t(kPlanPC) * c.ne() * 4 + (P + c.ne()) * sizeof(int4) + 16 +
         size_t(xh_rows(c, max_rows)) * 2 * H * 2 + P * c.ni() * 2 + P * H * 2 +
         q_sum_floats(c, q_pairs(c, max_rows)) * 4 +
         p2711::ctr_words(max_items(c, std::min(max_rows, kQRows), true), c.ni() / 128, q_pairs(c, max_rows)) * 4 +
         P * 4;  // P4970 inv
}

MoeScratch* moe_scratch(const MoeCfg& c, int max_rows) {
  cfg_check(c);
  auto* s = new MoeScratch;
  s->c = c;
  s->max_rows = max_rows;
  s->xh_rows = xh_rows(c, max_rows);
  const size_t T = size_t(max_rows), P = T * c.K;
  CUDA_CHECK(cudaMalloc(&s->lp, T * 2 * c.E * 4));
  CUDA_CHECK(cudaMalloc(&s->ids, P * 4));
  CUDA_CHECK(cudaMalloc(&s->wts, P * 4));
  CUDA_CHECK(cudaMalloc(&s->lid, P * 4));
  CUDA_CHECK(cudaMalloc(&s->members, P * 4));
  CUDA_CHECK(cudaMalloc(&s->hist, size_t(kPlanPC) * c.ne() * 4));
  CUDA_CHECK(cudaMalloc(&s->items, (P + c.ne()) * sizeof(int4)));
  CUDA_CHECK(cudaMalloc(&s->info, 16));
  CUDA_CHECK(cudaMalloc(&s->xh, size_t(s->xh_rows) * 2 * H * 2));
  CUDA_CHECK(cudaMalloc(&s->xd, P * c.ni() * 2));
  CUDA_CHECK(cudaMalloc(&s->dq, P * H * 2));
  s->pq = q_pairs(c, max_rows);
  s->q_items = max_items(c, std::min(max_rows, kQRows), true);
  const size_t nw = p2711::ctr_words(s->q_items, c.ni() / 128, s->pq);
  CUDA_CHECK(cudaMalloc(&s->qs, q_sum_floats(c, s->pq) * 4));
  CUDA_CHECK(cudaMalloc(&s->qc, nw * 4));
  CUDA_CHECK(cudaMemset(s->qc, 0, nw * 4));  // P2711's counters are 0 between calls
  CUDA_CHECK(cudaMalloc(&s->inv, P * 4));
  static bool attr = false;  // P4754's router: 96 KiB of stages (the opt-in, once)
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_router_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, kRtSmem));
    CUDA_CHECK(cudaFuncSetAttribute(k_router_pf3, cudaFuncAttributeMaxDynamicSharedMemorySize, kRSmem3));  // P4976
    attr = true;
  }
  return s;
}

void moe_scratch_free(MoeScratch* s) {
  if (!s) return;
  cudaFree(s->lp), cudaFree(s->ids), cudaFree(s->wts), cudaFree(s->lid), cudaFree(s->members), cudaFree(s->hist);
  cudaFree(s->items), cudaFree(s->info), cudaFree(s->xh), cudaFree(s->xd), cudaFree(s->dq), cudaFree(s->qs);
  cudaFree(s->qc), cudaFree(s->inv);
  delete s;
}

const float* moe_logits(const MoeScratch* sc) { return sc->lp; }
const int* moe_info(const MoeScratch* sc) { return sc->info; }
const int4* moe_items(const MoeScratch* sc) { return sc->items; }
const int* moe_members(const MoeScratch* sc) { return sc->members; }
const int* moe_lid(const MoeScratch* sc) { return sc->lid; }
const half* moe_xd(const MoeScratch* sc) { return sc->xd; }
const bf16* moe_dq(const MoeScratch* sc) { return sc->dq; }
void moe_scratch_poison(MoeScratch* sc, cudaStream_t s) {
  const size_t P = size_t(sc->max_rows) * sc->c.K;
  CUDA_CHECK(cudaMemsetAsync(sc->xh, 0xff, size_t(sc->xh_rows) * 2 * H * 2, s));
  CUDA_CHECK(cudaMemsetAsync(sc->xd, 0xff, P * sc->c.ni() * 2, s));
  CUDA_CHECK(cudaMemsetAsync(sc->dq, 0xff, P * H * 2, s));
}
void moe_test_raw(float* raw_up, float* raw_dn) { g_raw_up = raw_up, g_raw_dn = raw_dn; }
void moe_test_stages(int mask) { g_stages = mask; }
void moe_test_ko(int ko, int qmin) { g_ko = ko, g_qmin = qmin; }
void moe_test_route(int mask, int r2min) { g_rmask = mask, g_r2min = r2min; }
void moe_test_ko_pf(int up, int dn) { g_ko_up = up, g_ko_dn = dn; }
void moe_test_xh(void* buf, long rows) { g_xh_ext = static_cast<half*>(buf), g_xh_ext_rows = buf ? rows : 0; }
const void* moe_xh(const MoeScratch* sc) { return sc->xh; }

void moe_pack(int ni, int k2u, int k2d, const int16_t* w1, const int16_t* w3, const int16_t* w2, uint32_t* gu,
              uint32_t* d, cudaStream_t s) {
  if ((ni != kMoeI && ni != kMoeI / 2) || !moe_k2_any(k2u) || !moe_k2_any(k2d))
    qlog::fail("moe", "pack: ni %d, K %d/2, %d/2 (ni 2304 / 1152, K 2.5 … 4)", ni, k2u, k2d);
  pack_dev_k(k2u, H / 16, ni / 16, w1, gu, s);
  pack_dev_k(k2u, H / 16, ni / 16, w3, gu + moe_q_words(ni, k2u), s);
  pack_dev_k(k2d, ni / 16, H / 16, w2, d, s);
}

void moe_wprime(const uint32_t* packed, int ni, int k2, bool down, half* out, cudaStream_t s) {
  if ((ni != kMoeI && ni != kMoeI / 2) || !moe_k2_any(k2)) qlog::fail("moe", "wprime: ni %d, K %d/2", ni, k2);
  const int Kt = down ? ni / 16 : H / 16, Nt = down ? H / 16 : ni / 16;
  const int ngrp = (Kt / G<6>::KT) * (Nt / 2);  // KT = 2 at every K2 5 … 8
  auto k = k2 == 5 ? k_wprime<5> : k2 == 6 ? k_wprime<6> : k2 == 7 ? k_wprime<7> : k_wprime<8>;
  k<<<cdiv(ngrp, 8), 256, 0, s>>>(packed, Kt, Nt, out);
  CUDA_CHECK(cudaGetLastError());
}

void moe_read_experts(const MoeW& W, const int* le, int n, cudaStream_t s) {
  static uint32_t* sink = nullptr;
  if (!sink) CUDA_CHECK(cudaMalloc(&sink, 16));
  k_read<<<dim3(8, n), 256, 0, s>>>(W, W.c.ni(), le, sink);
  CUDA_CHECK(cudaGetLastError());
}

void moe_read_pattern(const MoeW& W, const MoeScratch* sc, int T, bool up, cudaStream_t s) {
  static uint32_t* sink = nullptr;
  if (!sink) CUDA_CHECK(cudaMalloc(&sink, 16));
  ExpArgs a{};
  a.W = W, a.K = W.c.K, a.items = sc->items, a.info = sc->info;
  const int items = max_items(W.c, T, true);
  with_ni(W.c.ni(), [&](auto nic) {
    constexpr int NI = decltype(nic)::value;
    if (up) k_pat<NI, true><<<dim3(items, NI / 128), 256, 0, s>>>(a, sink);
    else k_pat<NI, false><<<dim3(items, H / 256), 256, 0, s>>>(a, sink);
  });
  CUDA_CHECK(cudaGetLastError());
}

void moe_count_used(const MoeW& W, const MoeScratch* sc, unsigned long long* acc, cudaStream_t s) {
  k_count<<<1, 256, 0, s>>>(W, W.c.ni(), sc->items, sc->info, acc);
  CUDA_CHECK(cudaGetLastError());
}

namespace {
static_assert(G<5>::KT == 2 && G<6>::KT == 2 && G<7>::KT == 2 && G<8>::KT == 2, "KT 2 at K 2.5 … 4 (chunks, D)");
static_assert(moe_q_words(kMoeI, 6) == size_t(kMoeH / 16) * (kMoeI / 16) * G<6>::TL::kW &&
              moe_q_words(kMoeI, 5) == size_t(kMoeH / 16) * (kMoeI / 16) * G<5>::TL::kW &&
              moe_q_words(kMoeI, 7) == size_t(kMoeH / 16) * (kMoeI / 16) * G<7>::TL::kW &&
              moe_q_words(kMoeI, 8) == size_t(kMoeH / 16) * (kMoeI / 16) * G<8>::TL::kW, "moe.h sizes");

void check(const MoeW& W, const MoeScratch* sc, int T, bool dec) {
  if (T > sc->max_rows) qlog::fail("moe", "%d rows > scratch %d", T, sc->max_rows);
  if (dec && T > kMoeDecMax) qlog::fail("moe", "decode kind: %d rows > %d", T, kMoeDecMax);
  if (W.c.E != sc->c.E || W.c.K != sc->c.K || W.c.split != sc->c.split || W.c.rank != sc->c.rank)
    qlog::fail("moe", "scratch for another MoE shape (E %d K %d split %d rank %d)", sc->c.E, sc->c.K, sc->c.split,
               sc->c.rank);
  if (!W.eu || !W.ed || !W.gu || !W.d) qlog::fail("moe", "layer not loaded (width tables / packed words)");
}
RouteArgs route_args(const MoeW& W, const uint8_t* img) {
  return RouteArgs{W.bias, W.bias_vl, img, W.c.e0(), W.c.ne()};
}
// top-K (ids_in null) and the plan
void plan(const MoeW& W, MoeScratch* sc, const int* ids_in, const uint8_t* img, int T, bool dec, int* ids, float* wts,
          cudaStream_t s) {
  const int P = T * W.c.K;
  const RouteArgs ra = route_args(W, img);
  with_shape(W.c, [&](auto sh) {
    using S = decltype(sh);
    if (dec) {
      launch(k_plan_dec<S::NJ, S::K, S::NE, kRowsDec>, dim3(1), dim3(1024), 0, s, (const float*)sc->lp, ra, ids_in, T,
             ids, wts, sc->lid, sc->items, sc->info, sc->members);
      return;
    }
    if (ids_in) launch(k_lid, dim3(cdiv(P, 256)), dim3(256), 0, s, ids_in, P, ra, sc->lid);
    else launch(k_topk_pf<S::NJ, S::K>, dim3(cdiv(T, 8)), dim3(256), 0, s, (const float*)sc->lp, ra, T, ids, wts, sc->lid);
    // moe_common's plan kernels have no PDL wait: plain launches (they start after the top-K, the next kernel after them)
    moe_common::plan_count<S::NE, kPlanPC, true><<<kPlanPC, 256, 0, s>>>(sc->lid, P, sc->hist);
    moe_common::plan_place<S::NE, kRowsPf, kPlanPC, true><<<kPlanPC, S::NE, 0, s>>>(
        sc->lid, P, sc->hist, PlanOut<kRowsPf>{sc->items, sc->info, sc->members});
    CUDA_CHECK(cudaGetLastError());
  });
}
int max_items(const MoeCfg& c, int T, bool dec) {  // ≥ Σ_e ⌈count_e / R⌉ (launch grids; CTAs past info[0] return)
  const int P = T * c.K, R = dec ? kRowsDec : kRowsPf;
  return std::min(P, P / R + std::min(P, c.ne()));
}
}  // namespace

void moe_route(const MoeW& W, MoeScratch* sc, const bf16* y, const uint8_t* img, int T, bool dec, int* ids,
               float* wts, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  if (!ids) ids = sc->ids;
  if (!wts) wts = sc->wts;
  const int E = W.c.E;
  if (dec && !(g_rmask & 1)) {  // (tests: the plan alone)
  } else if (dec && E == kMoeEMain && T >= (g_r2min >= 0 ? g_r2min : kR2Min) && patch::on(patch::moe_router2)) {  // P4925
    launch(k_router2<4>, dim3(2 * E / 16), dim3(256), 0, s, y, W.router, T, E, sc->lp);
  } else if (dec) {
    constexpr int wpc = 4;
    const int ctas = 2 * E / wpc;
    if (T == 1)
      launch(k_router_dec<1, wpc>, dim3(ctas), dim3(wpc * 32), size_t(router_smem<1>()), s, y, W.router, T, E, sc->lp);
    else
      launch(k_router_dec<2, wpc>, dim3(ctas), dim3(wpc * 32), size_t(router_smem<2>()), s, y, W.router, T, E, sc->lp);
  } else if (patch::on(patch::moe_route_tc)) {  // P4754: the prefill rule
    launch(k_router_tc, dim3(E / kRtN * 2, cdiv(T, kRtM)), dim3(kRtT), size_t(kRtSmem), s, y, W.router, T, E, sc->lp);
  } else if (patch::on(patch::moe_router_pf3)) {  // P4976: k_router_pf's chains, 4 steps in flight, one butterfly
    launch(k_router_pf3, dim3(E / 32, cdiv(T, 16), 2), dim3(256), size_t(kRSmem3), s, y, W.router, T, E, sc->lp);
  } else {
    launch(k_router_pf, dim3(E / 32, cdiv(T, 16), 2), dim3(256), 0, s, y, W.router, T, E, sc->lp);
  }
  if (!dec || (g_rmask & 2)) plan(W, sc, nullptr, img, T, dec, ids, wts, s);
}

void moe_plan_ids(const MoeW& W, MoeScratch* sc, const int* ids, const float* wts, int T, bool dec, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  (void)wts;  // the experts read the caller's weights (moe_experts' wts)
  plan(W, sc, ids, nullptr, T, dec, nullptr, nullptr, s);
}

namespace {
// P4942 / P4943 on the main layers only (moe2-r2-u1, the drafter EP r0 T 5 / 20 route + experts + combine: evict_first
// 316.4 → 323.3 / 1644.5 → 1646.6 µs; the main layers' experts faster at every width)
bool ef_on(const MoeW& W) { return W.c.E == kMoeEMain && patch::on(patch::moe_ef); }
int q_min(const MoeW& W) {  // P2711's first row count
  return g_qmin >= 0                                         ? g_qmin  // (tests)
         : W.c.E == kMoeEMain && patch::on(patch::moe_q_all) ? 1       // P4943
         : W.c.E == kMoeEMain && patch::on(patch::moe_q_t8) ? kQT8Min  // P4904
                                                             : p2711::kTMin;
}
bool q_takes(const MoeW& W, int T, bool dec) {  // a decode-kind call P2711's queue runs
  return dec && T >= q_min(W) && T <= p2711::kTMax && patch::on(patch::moe_dec_q);
}
// cb: P4944's combine inside the queue (null: none)
void experts_impl(const MoeW& W, MoeScratch* sc, const bf16* y, const float* wts, int T, bool dec, cudaStream_t s,
                  int q8, const p2711::Comb* cb) {
  ExpArgs a{};
  a.W = W, a.K = W.c.K, a.items = sc->items, a.info = sc->info, a.members = sc->members, a.lid = sc->lid;
  a.wts = wts ? wts : sc->wts, a.xh = sc->xh, a.xd = sc->xd, a.dq = sc->dq, a.raw_up = g_raw_up, a.raw_dn = g_raw_dn;
  const int P = T * W.c.K, items = max_items(W.c, T, dec);
  with_ni(W.c.ni(), [&](auto nic) {
    constexpr int NI = decltype(nic)::value;
    static_assert(p2711::kTMax == kQRows, "P2711 rows");
    if (q_takes(W, T, dec)) {  // P2711: one persistent queue launch
      p2711::Args A{a, y, sc->qs, sc->qs + size_t(2) * sc->pq * NI,
                    p2711::ctr_at(sc->qc, sc->q_items, NI / 128, sc->pq), sc->pq, T, cb ? *cb : p2711::Comb{}};
      const int f = (patch::on(patch::moe_q_t8) ? 1 : 0) | (patch::on(patch::moe_q_rot) ? 2 : 0) |  // P4904, P4941
                    (ef_on(W) ? 4 : 0) | (cb ? 8 : 0);                                           // P4942, P4944
      launch(p2711::k_dq_form<NI>(f), dim3(p2711::sms() * p2711::kMinB), dim3(p2711::kThreads), 0, s, A);
      return;
    }
    if (dec) {  // g_stages / g_ko: tests only (the base: all three; the form the patches')
      const int sg = g_stages;
      const int ko = g_ko ? g_ko : (T <= 8 && patch::on(patch::moe_t8)) ? 4 : 0;  // P4900 (T ≤ 8: items ≤ 8 members)
      if (ko == 4 && T > 8) qlog::fail("moe", "the transposed form at %d rows (≤ 8)", T);
      const bool ef = ef_on(W);  // P4942 (main layers)
      if (sg & 2) launch(patch::on(patch::moe_rot_ld) ? k_rot_ld : k_rot, dim3(P), dim3(256), 0, s, y, a, 0, P);  // P4902
      if (sg & 4) launch(dec_kernel<NI, true>(ko, ef), dim3(items, NI / 128), dim3(256), 0, s, a);
      if (sg & 8) launch(dec_kernel<NI, false>(ko, ef), dim3(items, H / 256), dim3(256), 0, s, a);
      return;
    }
    if (q8 >= 0) {  // the official precision (moe.h): xh8 / xd8 in the same scratch (kRX8 ≤ 4·5120, ni + 128 ≤ 2·ni)
      if (q8 != kMoeQ8Fp8U) qlog::fail("moe", "q8 form %d (only %d: the official precision)", q8, kMoeQ8Fp8U);
      if (long(P) * q8_rd(NI) >= (1L << 31)) qlog::fail("moe", "q8: %d members × %d B", P, q8_rd(NI));
      const int n = cdiv(P, sc->xh_rows);
      for (int j = 0; j < n; ++j) {
        const int s0 = int(long(P) * j / n), s1 = int(long(P) * (j + 1) / n);
        launch(k_rot8<Q8U>, dim3(s1 - s0), dim3(256), 0, s, y, a, s0, s1);
        launch(k_q8<Q8U, true, NI>, dim3(NI / Q8Shape<true>::NC, items), dim3(256), size_t(Q8Shape<true>::kSmem), s, a,
               make_int2(s0, s1));
      }
      launch(k_q8<Q8U, false, NI>, dim3(H / Q8Shape<false>::NC, items), dim3(256), size_t(Q8Shape<false>::kSmem), s, a,
             make_int2(0, 0));
      return;
    }
    // the up in member ranges that fit xh (an integer partition: every member's chain is the same in any range); a
    // range's rot waits on the previous range's up before it writes xh. Column block fastest: an item's CTAs run
    // together, so its operand rows come from DRAM once (then L2). g_stages: tests only (stage ms).
    // P4970 moe_pf_tok: the ranges' xh in the dq region (P_max / 2 members: dq is written by the down only, after the
    // last range's up; tests: moe_test_xh's buffer), each range rotated by row (k_rot_tok: y read once a row a range)
    // P4975 moe_pf_tma: the up / down on tensor-TMA mbarrier rings (p4975_pf_tma.cuh: the maps encoded here, host
    // only — passed by value); P4974 moe_pf_l2w: the weights asked of L2 four chunks ahead
    const int sg = g_stages;
    // P4970 / P4975 from kPfBig rows (below: the base forms — test_moe --pf-t: TMA +0.08 ms at 128 rows, ± 0 at 509)
    const bool big = T >= kPfBig;
    const bool tok = big && patch::on(patch::moe_pf_tok), tma = big && patch::on(patch::moe_pf_tma);
    const int l2d = tma && patch::on(patch::moe_pf_l2w) ? kPfL2 : 0;  // P4974
    ExpArgs ax = a;  // the up's (xh: the range buffer)
    long cap = sc->xh_rows;
    if (tok) {
      ax.xh = g_xh_ext ? g_xh_ext : reinterpret_cast<half*>(sc->dq);
      cap = g_xh_ext ? g_xh_ext_rows : long(sc->max_rows) * W.c.K / 2;
      if (sg & 2) launch(k_inv, dim3(cdiv(P, 256)), dim3(256), 0, s, a, sc->inv);
    }
    const int n = int((long(P) + cap - 1) / cap);
    CUtensorMap tmu{}, tmd{};
    if (tma) tmu = tma_map(ax.xh, cap, 2 * H, 2 * H), tmd = tma_map(sc->xd, long(sc->max_rows) * W.c.K, NI, NI);
    for (int j = 0; j < n; ++j) {
      const int s0 = int(long(P) * j / n), s1 = int(long(P) * (j + 1) / n);
      if (sg & 2) {
        if (tok)  // P4970
          launch(k_rot_tok, dim3(T), dim3(256), 0, s, y, ax, (const int*)sc->inv, s0, s1);
        else launch(k_rot, dim3(s1 - s0), dim3(256), 0, s, y, a, s0, s1);
      }
      if (sg & 4) {
#ifdef PLUS_MOE_KO
        if (NI == kMoeI / 2 && g_ko_up) {
          ko_up<NI>(g_ko_up, dim3(NI / 128, items), s, ax, make_int2(s0, s1));
          continue;
        }
#endif
        if (tma)  // P4975
          launch(k_up_tma<NI>, dim3(NI / 128, items), dim3(256), size_t(kSmemUpPf), s, ax, tmu, make_int2(s0, s1), l2d);
        else
          launch(k_up_pf<NI>, dim3(NI / 128, items), dim3(256), size_t(kSmemUpPf), s, ax, make_int2(s0, s1));
      }
    }
    if (sg & 8) {
#ifdef PLUS_MOE_KO
      if (NI == kMoeI / 2 && g_ko_dn) {
        ko_dn<NI>(g_ko_dn, dim3(H / 256, items), s, a);
        return;
      }
#endif
      if (tma)  // P4975
        launch(k_dn_tma<NI>, dim3(H / 256, items), dim3(256), size_t(kSmemDnPf), s, a, tmd, l2d);
      else
        launch(k_dn_pf<NI>, dim3(H / 256, items), dim3(256), size_t(kSmemDnPf), s, a);
    }
  });
}
}  // namespace

void moe_experts(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, const float* wts, int T, bool dec,
                 cudaStream_t s, int q8) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  (void)ids;  // the plan holds the pairs; the combine reads ids
  experts_impl(W, sc, y, wts, T, dec, s, q8, nullptr);
}

bool moe_comb_folds(const MoeW& W, int T, bool dec) {  // (the fold form is built with P4904's transposed chain)
  return T > 0 && T <= kQCombMax && W.c.E == kMoeEMain && g_stages == 14 && q_takes(W, T, dec) &&
         patch::on(patch::moe_q_comb) && patch::on(patch::moe_q_t8);
}

void moe_experts_comb(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, const float* wts, int T, bool dec,
                      const void* add, bool add_f32, long lda, void* out, bool out_f32, long ldo, cudaStream_t s,
                      int q8) {
  if (T <= 0) return;
  if (!moe_comb_folds(W, T, dec)) {
    moe_experts(W, sc, y, ids, wts, T, dec, s, q8);
    moe_combine(W, sc, ids, T, add, add_f32, lda, out, out_f32, ldo, s);
    return;
  }
  check(W, sc, T, dec);
  if (ldo < H || ldo % 4 || (add && (lda < H || lda % 4))) qlog::fail("moe", "combine: ldo %ld, lda %ld", ldo, lda);
  const p2711::Comb cb{ids ? ids : sc->ids, add,      out, lda, ldo, int(add_f32), int(out_f32), int(W.c.split == kMoeEP),
                       W.c.e0(),          W.c.ne()};
  experts_impl(W, sc, y, wts, T, dec, s, q8, &cb);
}

void moe_combine(const MoeW& W, MoeScratch* sc, const int* ids, int T, const void* add, bool add_f32, long lda,
                 void* out, bool out_f32, long ldo, cudaStream_t s, int t0) {
  if (T <= 0) return;
  if (t0 < 0 || t0 + T > sc->max_rows) qlog::fail("moe", "combine: rows %d + %d > scratch %d", t0, T, sc->max_rows);
  if (ldo < H || ldo % 4 || (add && (lda < H || lda % 4))) qlog::fail("moe", "combine: ldo %ld, lda %ld", ldo, lda);
  if (!ids) ids = sc->ids + size_t(t0) * W.c.K;
  launch(k_comb, dim3(T, H / 1024), dim3(256), 0, s, (const bf16*)sc->dq + size_t(t0) * W.c.K * H, ids, W.c.K,
         W.c.e0(), W.c.ne(), add, int(add_f32), lda, out, int(out_f32), ldo);
}

void moe_forward(const MoeW& W, MoeScratch* sc, const bf16* y, const uint8_t* img, int T, bool dec, const void* add,
                 bool add_f32, long lda, void* out, bool out_f32, long ldo, cudaStream_t s, int q8) {
  moe_route(W, sc, y, img, T, dec, nullptr, nullptr, s);
  moe_experts_comb(W, sc, y, nullptr, nullptr, T, dec, add, add_f32, lda, out, out_f32, ldo, s, q8);  // (P4944)
}

}  // namespace PLUS_NS
