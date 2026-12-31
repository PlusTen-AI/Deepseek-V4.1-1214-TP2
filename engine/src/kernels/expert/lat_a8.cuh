// lat_a8.cuh — expert GEMM library (kernels/expert/expert.h), the latent-MoE W4A8 regime for non-gated experts: routed
// experts E(z) = w2 · act(w1 · z) on MXFP8 latent rows, MXFP4 weights (e2m1 codes + one e8m0 scale a row a 32-k group,
// the checkpoint's bytes) × MXFP8 activations (e4m3 + one ue8m0 a 32-k group), tensor cores
//   mma.sync m16n8k32 kind::mxf8f6f4.block_scale scale_vec::1X  e2m1 × e4m3, ue8m0 scales, fp32 accumulate
// — ERNIE's latent-MoE kernel form (models/ernie-5.5-flash kernels/moe/moe.cu k_up / k_down / k_combine: swap-AB, the
// weights the M side in 16-row tiles, a lane reads one 8-byte word of packed codes a k32 block and expands it to the
// byte-per-code operand, the row's e8m0 byte as the instruction's A scale) for a non-gated activation (one w1, no gate /
// up pair) under an activation policy Act, the routing plan from moe_common/plan.cuh. MODEL: Mistral 5 Nano (512
// experts, top 10, latent 768, expert hidden 4096 → 2048 a rank at TP2, clamped ReLU² limit 16).
// Shapes: Shape<E, K, L, I> = E experts, K slots a row, L latent (w1's K, w2's N), I expert hidden on this rank (w1's N,
// w2's K; TP cuts it at a multiple of 64: whole 32-groups of h, so a rank's quantization of h is the unsplit one).
// Arithmetic (every output a fixed chain, whatever M, the tile or the other rows — deterministic, batch-invariant):
//   z quantization   act_rows: per 32 latent values amax → sf = fi_ue8m0(amax) (FlashInfer mxfp8_quantize: the bits of
//                    amax · fl(1/448), ceil from the bits), q = e4m3_rn_sat(z · 2^(127 − sf))
//   up               u[p][n] = one fp32 chain of the k32 blocks of L in ascending k from 0 (C = the running sum) — the
//                    instruction's sum of a block's 32 products and C, as kernels/expert fmt_mxfp4_a8 ActE32
//   act + h quant    h = Act::f(u) (fp32), per 32 hidden values (one group, never split by TP) sf = fi_ue8m0(max h),
//                    q = e4m3_rn_sat(h · 2^(127 − sf)) — FlashInfer's FC1 epilogue (moe_swap_ab_kernel.py
//                    _quantization_params: the same rule as the z quantization)
//   down             y[p][n] = the same chain over I (h e4m3 · its ue8m0)
//   combine          out[row][n] = fma chain over the row's K slots in slot order from 0 of w[row][k] · y[pair][n]
//                    (fp32; the bf16 form rounds that sum once). No atomics (the official CuTe finalize adds with them).
// Weights a rank, per expert (pack, from the checkpoint's row-major bytes of this rank's slice):
//   up   [I/16 tiles t][L/32 kb][32 lanes] uint2 — CTA c of a slot owns hidden rows [64c, 64c + 64): warp w tile 4c + w
//   down [L/16 tiles T][I/32 kb][32 lanes] uint2 — CTA d owns latent rows [64d, 64d + 64): warp w tile 4d + w
//   scales [tile][kb][16 B]: row i of the tile at byte i (a lane passes row g + 8·(lane & 1))
//   a lane's word for rows g, g + 8 of a tile at k32 block kb: {A[g][4t…4t+3] | A[g+8][4t…] << 16, A[g][16+4t…] |
//   A[g+8][16+4t…] << 16} (4 codes each, lower k in the lower nibble — the checkpoint's packing)
// Scratch (Scratch, the caller's device memory): the plan (cnt / off / act [E], nact, hist [64][E], prow / pidx [P]),
// h as MXFP8 (hq [P][I], hs [P][I/32]), y fp32 [P][L]; P = rows · K. The latent rows' MXFP8 (zq [rows][L], zs
// [rows][kLs]) are the caller's (act_rows writes them).
// Compact scales (CS; ERNIE P1200's 2-bit form, chosen at upload per matrix — Experts::upc instead of ups, dnc instead of
// dns): a tile's scales as [16 B: base(r) = row r's smallest scale over the tile's K][kb][4 B: scale(r, kb) − base(r) at
// bits 2r, 2r + 1] (a matrix of the layer with a row spanning more than 3 values keeps the byte form); every kernel
// expands base + offset to the same e8m0 byte for the same MMA — same bits.
// Prefill tiles (pf::, M > 64 — a model patch picks run_pf; MODEL: Mistral 5 Nano P2980): ERNIE P2701's tile (256 weight
// rows × 64 pairs a CTA, 8 warps = 4 row quarters × 2 pair halves, weights + activations through a 3-stage cp.async
// pipeline of 2 k32 steps, 2 CTAs an SM) on both GEMMs and this file's layouts, the outputs staged in shared memory and
// stored in 16-B pieces; the base's plan (+ the tile list), y and k_combine — every MMA chain, h quantization and
// combine the base's: same bits.
// Prefill down + combine (pf::run_dn — a model patch picks it; MODEL: Mistral 5 Nano P2981): ERNIE P2704's form — the
// down tile's y applied to the row chains in its epilogue (moe_common chain16: a warp's 16 staged pairs, lock-free
// ordered chains a (row, 64-column segment), running sums in L2 with evict_last, a pair whose turn has not come parked
// in the base's y buffer) instead of y written whole and k_combine reading it back — the same MMA chains (tile_mma),
// every row's sum k_combine's fma chain over the slots in slot order from 0, rounded once: same bits.
// Per-neuron w2 (KL — chosen at upload, Experts::dk; MODEL: Mistral 5 Nano P2728): w2's codes as [L/128 blocks d][I
// neurons k][64 B], byte 32·(T >> 2) + 4g + (T & 3) of unit (d, k) = row 128d + 16T + g (low nibble) | row 128d + 16T + g
// + 8 (high nibble) at column k (T < 8 the block's 16-row tiles) — one 64-B unit a (128 latent rows, neuron): GB10's DRAM
// reads 64 B at a time (a 32-B unit read costs its neighbour's too: sector probe, 12-25); the same bytes as dn
// (kDnWords · 8), the same 256-row block offsets, the scales dns / dnc unchanged. The decode up (k_up MK) also writes each used expert's live mask (lm: bit k
// set when h byte k of some pair of the expert is not ±0); the decode down (k_down_k) reads only the live neurons'
// units (cp.async into a stage) and builds the base's A operands from them — a dead neuron's weight bytes are not read
// and whatever its operand bytes hold (finite e2m1 codes) meet h = 0 in every pair column: products ±0, the same MMA
// chain, the same output bits. The prefill tiles read the KL layout (tile_mma KL) with the base's chains.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>

#include "core/common.h"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/moe_common/chain.cuh"
#include "kernels/moe_common/plan.cuh"

namespace PLUS_NS::expert::lata8 {

template <int E_, int K_, int L_, int I_>
struct Shape {
  static constexpr int E = E_, K = K_, L = L_, I = I_;
  static_assert(E % 32 == 0 && E <= 1024 && K <= 32, "plan.cuh: a thread an expert");
  static_assert(L % 64 == 0 && I % 64 == 0, "64-row CTAs on both GEMMs");
  static constexpr int kUpKB = L / 32, kDnKB = I / 32;           // k32 blocks of w1 / w2
  static constexpr int kUpCta = I / 64, kDnCta = L / 64;         // CTAs a slot
  static constexpr size_t kUpWords = size_t(I / 16) * kUpKB * 32;  // uint2 an expert
  static constexpr size_t kDnWords = size_t(L / 16) * kDnKB * 32;
  static constexpr size_t kUpScales = size_t(I / 16) * kUpKB * 16;  // bytes an expert
  static constexpr size_t kDnScales = size_t(L / 16) * kDnKB * 16;
  static constexpr int kLs = (L / 32 + 15) / 16 * 16;  // zs row stride (bytes, 16-B aligned rows)
  static constexpr int kIs = (I / 32 + 15) / 16 * 16;  // hs row stride
  // k elements a stage of the activation rows (shared memory, double-buffered)
  static constexpr int kUpStage = L % 512 == 0 ? 512 : L % 384 == 0 ? 384 : 256;
  static constexpr int kDnStage = I % 512 == 0 ? 512 : I % 384 == 0 ? 384 : 256;
  static_assert(L % kUpStage == 0 && I % kDnStage == 0, "stages");
  // compact scales (CS): bytes a tile (16 B bases + a 4-B offset word a k32 block), an expert
  static constexpr int kUpCT = 16 + 4 * kUpKB, kDnCT = 16 + 4 * kDnKB;
  static constexpr size_t kUpCs = size_t(I / 16) * kUpCT, kDnCs = size_t(L / 16) * kDnCT;
};

// ---- the official y form (an output-type tag; MODEL: Mistral 5 Nano P4873 moe_y_bf16) ---------------------------------
// run / run_k / pf::run / pf::run_dn / fu::run with OutT = Ybf<T> (T bf16 or float: the output's own type, the same
// bytes — a caller casts its T* out) take FlashInfer 0.7.6.post1's y and deterministic finalize: each pair's y rounded to
// bf16 once (GEMM2's out_dtype bf16, unweighted: fused_moe.py _intermediate_c_dtype) where the combine reads it, the row
// sum slot 0 an fp32 multiply w_0 · y_0, then fma in slot order (blackwell/moe_finalize.py moe_unpermute) — instead of
// the fp32 y and the fma chain from +0. The GEMMs and y's storage (fp32) unchanged: the rounding at the read gives the
// bits of a bf16 y. Every other OutT: the base's form, its code unchanged.
template <class T>
struct Ybf {
  T v;
};
template <class O>
struct IsYbf : std::false_type {};
template <class T>
struct IsYbf<Ybf<T>> : std::true_type {};
__device__ __forceinline__ float ybf_r(float y) { return __bfloat162float(__float2bfloat16_rn(y)); }

// ---- the MXFP8 rule (FlashInfer quantization_cute_dsl_utils.py float_to_ue8m0_fast / ue8m0_to_inv_scale_fast) --------
// sf = the biased exponent of v = amax · fl(1/448), + 1 when v's mantissa is not 0 (a subnormal v with mantissa ≤
// 0x400000: + 0), at most 254; v ≤ 0 → 0. For bf16 amax this is ceil(log2(amax / 448)) exactly (IEEE division gives the
// same bytes on every bf16 value: checked over all of them, 12-18) — gemm_act.cuh act_scale_e8 / ActMx agree there.
__device__ __forceinline__ uint32_t fi_ue8m0(float amax) {
  const float v = __fmul_rn(amax, 1.0f / 448.0f);
  const uint32_t b = __float_as_uint(v), e = (b >> 23) & 255u, m = b & 0x7FFFFFu;
  uint32_t r = e + ((m != 0u && !(e == 0u && m <= 0x400000u)) ? 1u : 0u);
  r = r > 254u ? 254u : r;
  return v <= 0.f ? 0u : r;
}
// 2^(127 − sf) from the bits (0 for sf 0; sf 254 → 0 as FlashInfer's max(254 − sf, 0) exponent field)
__device__ __forceinline__ float fi_inv(uint32_t sf) {
  const int x = 254 - int(sf);
  return sf == 0u ? 0.f : __uint_as_float(uint32_t(x > 0 ? x : 0) << 23);
}
// e4m3 of x · inv, round to nearest even, saturating at ±448 (cvt.rn.satfinite)
__device__ __forceinline__ uint32_t fi_q(float x, float inv) {
  const float q = fminf(fmaxf(__fmul_rn(x, inv), -448.0f), 448.0f);
  return (uint32_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}

// ---- activation policies ------------------------------------------------------------------------------------------
// CRelu2Fi<L16>: FlashInfer's non-gated ClampedRelu2 (moe_swap_ab_kernel.py _activate_pair, alpha 1): u · (1 / L),
// tanh(a) = 2 · rcp.approx(1 + exp(−2a)) − 1 (kernel_utils.py tanh_f32 / sigmoid_f32, fastmath exp = ex2.approx.ftz of
// x · log2 e), · L, max(·, 0), squared — all fp32, no bf16 rounding before the h quantization. LIM the limit (16 for
// Mistral 5 Nano: squared_relu_tanh_clamp_scale); 1 / LIM and · LIM are exact for a power of two.
__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rcp_approx_ftz(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
template <int LIM>
struct CRelu2Fi {
  static_assert(LIM > 0 && (LIM & (LIM - 1)) == 0, "a power-of-two limit (exact 1 / LIM)");
  __device__ static float f(float u) {
    const float a = __fmul_rn(u, 1.0f / float(LIM));
    const float e = ex2_approx_ftz(__fmul_rn(-(2.0f * a), 1.4426950408889634f));
    const float t = __fsub_rn(2.0f * rcp_approx_ftz(__fadd_rn(1.0f, e)), 1.0f);  // 2s exact: one rounding
    const float r = fmaxf(t * float(LIM), 0.f);                                     // · LIM exact
    return __fmul_rn(r, r);
  }
};

// ---- weights --------------------------------------------------------------------------------------------------------
template <class S>
struct Experts {  // device, this rank's E experts in the layouts above
  uint2* up = nullptr;
  uint8_t* ups = nullptr;
  uint2* dn = nullptr;
  uint8_t* dns = nullptr;
  uint8_t* upc = nullptr;  // CS: [E][kUpCs] w1's compact scales (set: the kernels read these, ups unused)
  uint8_t* dnc = nullptr;  // [E][kDnCs] w2's (set: dns unused)
  bool dk = false;         // KL: dn holds w2 in the per-neuron layout (pack_dn_k)
};
// CS: nt tiles of byte scales [tile][KB][16] (pack_expert's ups / dns) → [tile][16 B bases | KB × 4 B offset words];
// returns the rows whose scales span more than 3 values (not representable: the caller keeps the byte form)
inline int cs_pack(const uint8_t* s, int KB, int nt, uint8_t* d) {
  int wide = 0;
  for (int t = 0; t < nt; t++) {
    const uint8_t* st = s + size_t(t) * KB * 16;
    uint8_t* dt = d + size_t(t) * (16 + 4 * KB);
    for (int r = 0; r < 16; r++) {
      int lo = 255, hi = 0;
      for (int kb = 0; kb < KB; kb++) lo = std::min(lo, int(st[kb * 16 + r])), hi = std::max(hi, int(st[kb * 16 + r]));
      dt[r] = uint8_t(lo);
      wide += hi - lo > 3;
    }
    for (int kb = 0; kb < KB; kb++) {
      uint32_t w = 0;
      for (int r = 0; r < 16; r++) w |= (uint32_t(st[kb * 16 + r] - dt[r]) & 3u) << (2 * r);
      std::memcpy(dt + 16 + 4 * kb, &w, 4);
    }
  }
  return wide;
}
// CS: the e8m0 byte of row r from its k32 block's offset word w and the row's base
__device__ __forceinline__ uint32_t cs_d(uint32_t w, int r, uint32_t base) { return ((w >> (2 * r)) & 3u) + base; }
namespace detail {
inline uint16_t nib4(const uint8_t* w, int K, int r, int k0) {  // codes k0 … k0 + 3 of row r of [rows, K/2]
  const uint8_t* p = w + size_t(r) * (K / 2) + k0 / 2;
  return uint16_t(p[0] | (p[1] << 8));
}
inline void put_tile(uint2* dst, uint8_t* sdst, const uint8_t* w, const uint8_t* s, int K, int row0, int kb) {
  for (int lane = 0; lane < 32; lane++) {
    const int g = lane >> 2, t = lane & 3, k = kb * 32;
    dst[lane].x = uint32_t(nib4(w, K, row0 + g, k + 4 * t)) | uint32_t(nib4(w, K, row0 + g + 8, k + 4 * t)) << 16;
    dst[lane].y =
        uint32_t(nib4(w, K, row0 + g, k + 16 + 4 * t)) | uint32_t(nib4(w, K, row0 + g + 8, k + 16 + 4 * t)) << 16;
  }
  for (int i = 0; i < 16; i++) sdst[i] = s[size_t(row0 + i) * (K / 32) + kb];
}
}  // namespace detail
// One expert's host layouts from this rank's checkpoint bytes: w1 [I][L/2] codes + s1 [I][L/32] e8m0, w2 [L][I/2] +
// s2 [L][I/32] (row-major) → up [kUpWords], ups [kUpScales], dn [kDnWords], dns [kDnScales] (host buffers).
template <class S>
void pack_expert(const uint8_t* w1, const uint8_t* s1, const uint8_t* w2, const uint8_t* s2, uint2* up, uint8_t* ups,
                 uint2* dn, uint8_t* dns) {
  for (int t = 0; t < S::I / 16; t++)
    for (int kb = 0; kb < S::kUpKB; kb++) {
      const size_t i = size_t(t) * S::kUpKB + kb;
      detail::put_tile(up + i * 32, ups + i * 16, w1, s1, S::L, 16 * t, kb);
    }
  for (int T = 0; T < S::L / 16; T++)
    for (int kb = 0; kb < S::kDnKB; kb++) {
      const size_t i = size_t(T) * S::kDnKB + kb;
      detail::put_tile(dn + i * 32, dns + i * 16, w2, s2, S::I, 16 * T, kb);
    }
}
// KL: w2 [L][I/2] codes (row-major, this rank's slice) → the per-neuron layout [L/128][I][64] (kDnWords · 8 bytes)
template <class S>
void pack_dn_k(const uint8_t* w2, uint8_t* dk) {
  static_assert(S::L % 128 == 0, "128-row blocks");
  auto code = [&](int r, int k) { return (w2[size_t(r) * (S::I / 2) + k / 2] >> (4 * (k & 1))) & 15; };
  for (int d = 0; d < S::L / 128; d++)
    for (int k = 0; k < S::I; k++) {
      uint8_t* u = dk + (size_t(d) * S::I + k) * 64;
      for (int T = 0; T < 8; T++)
        for (int g = 0; g < 8; g++) {
          const int r = 128 * d + 16 * T + g;
          u[32 * (T >> 2) + 4 * g + (T & 3)] = uint8_t(code(r, k) | code(r + 8, k) << 4);
        }
    }
}

// ---- scratch ----------------------------------------------------------------------------------------------------------
template <class S>
struct Scratch {  // device; sized for max_rows by bytes()
  int *cnt, *off, *act, *nact, *hist, *prow, *pidx;
  uint8_t *hq, *hs;
  float* y;
  int max_rows;
  static constexpr int kPC = 64;  // plan chunks above kPC1 pairs (P ≤ 64 · 65535)
  static constexpr int kPC1 = 4096;  // P up to this: one plan chunk
  static size_t bytes(int max_rows) {
    const size_t P = size_t(max_rows) * S::K;
    const size_t b = 4 * (3 * size_t(S::E) + 1 + size_t(kPC) * S::E + 2 * P) + 64 + P * (S::I + S::kIs) + 64 +
                     4 * P * S::L + 64;
    return (b + 255) / 256 * 256;  // a multiple of 256: what follows it in one allocation stays aligned
  }
  // carve from one allocation of bytes(max_rows) (16-B aligned base)
  void carve(void* base, int rows) {
    max_rows = rows;
    const size_t P = size_t(rows) * S::K;
    auto* p = static_cast<uint8_t*>(base);
    auto take = [&](size_t n) {
      uint8_t* r = p;
      p += (n + 15) / 16 * 16;
      return r;
    };
    cnt = reinterpret_cast<int*>(take(4 * size_t(S::E)));
    off = reinterpret_cast<int*>(take(4 * size_t(S::E)));
    act = reinterpret_cast<int*>(take(4 * size_t(S::E)));
    nact = reinterpret_cast<int*>(take(4));
    hist = reinterpret_cast<int*>(take(4 * size_t(kPC) * S::E));
    prow = reinterpret_cast<int*>(take(4 * P));
    pidx = reinterpret_cast<int*>(take(4 * P));
    hq = take(P * S::I);
    hs = take(P * S::kIs);
    y = reinterpret_cast<float*>(take(4 * P * S::L));
  }
};
// KL: the used experts' live masks [E][I/32] (the decode up k_up_lm writes a used expert's words, k_down_k reads them;
// any row count — the owner allocates bytes())
template <class S>
struct KScratch {
  uint32_t* lm;
  static size_t bytes() { return (4 * size_t(S::E) * (S::I / 32) + 255) / 256 * 256; }
  void carve(void* base) { lm = static_cast<uint32_t*>(base); }
};

// ---- kernels ----------------------------------------------------------------------------------------------------------
// latent rows bf16 [M][ldx] (first L) → zq [M][L] e4m3, zs [M][kLs] ue8m0 (first L/32). A warp a row: lane l holds 8
// values of group 8i + l/4 (4 lanes a group), amax over the 4 lanes (max is exact: any order).
template <class S>
__global__ void __launch_bounds__(128) k_act_rows(const bf16* __restrict__ x, int ldx, int M, uint8_t* zq, uint8_t* zs) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  for (int c0 = 0; c0 < S::L; c0 += 256) {
    const int c = c0 + 8 * lane;
    const bool live = c < S::L;  // a tail (L % 256 ≠ 0) idles whole 4-lane groups (L % 32 = 0)
    uint4 v = live ? *reinterpret_cast<const uint4*>(x + size_t(row) * ldx + c) : make_uint4(0, 0, 0, 0);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float f[8];
#pragma unroll
    for (int i = 0; i < 4; i++) f[2 * i] = gk::bf16_lo(w[i]), f[2 * i + 1] = gk::bf16_hi(w[i]);
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, fabsf(f[i]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const uint32_t sf = fi_ue8m0(m);
    const float inv = fi_inv(sf);
    uint32_t q0 = 0, q1 = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) q0 |= fi_q(f[i], inv) << (8 * i), q1 |= fi_q(f[4 + i], inv) << (8 * i);
    if (live) {
      *reinterpret_cast<uint2*>(zq + size_t(row) * S::L + c) = make_uint2(q0, q1);
      if ((lane & 3) == 0) zs[size_t(row) * S::kLs + c / 32] = uint8_t(sf);
    }
  }
}

// the routing plan's output (moe_common/plan.cuh Out): an expert's count, first pair and place among the used ones;
// a pair's row (prow) and a (row, slot)'s pair (pidx)
template <class S>
struct PlanOut {
  int *cnt, *off, *act, *nact, *prow, *pidx;
  __device__ void expert(int e, int c, int o, int, int, int a) const {
    cnt[e] = c, off[e] = o;
    if (c > 0) act[a] = e;
  }
  __device__ void total(int, int, int used) const { *nact = used; }
  __device__ void pair(int p, int i) const { prow[p] = i / S::K, pidx[i] = p; }
};

// up: grid (kUpCta, expert slots), 128 threads; MT pairs a tile. The rows of an expert's pairs gathered from zq / zs;
// h of the CTA's 64 hidden rows → hq / hs (two 32-groups a pair). CS: WS = the compact scales (Experts::upc).
template <class S, class Act, int MT, bool CS = false>
__global__ void __launch_bounds__(128) k_up(const uint2* __restrict__ W, const uint8_t* __restrict__ WS,
                                            const uint8_t* __restrict__ zq, const uint8_t* __restrict__ zs,
                                            const int* __restrict__ cnt, const int* __restrict__ off,
                                            const int* __restrict__ act, const int* __restrict__ nact,
                                            const int* __restrict__ prow, uint8_t* hq, uint8_t* hs) {
  if (blockIdx.y >= *nact) return;
  constexpr int SK = S::kUpStage, NB = SK / 32, RB = SK + 16, nst = S::L / SK;
  const int e = act[blockIdx.y], c = blockIdx.x;
  const int p0 = off[e], np = cnt[e];
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sx = smem;                                                    // [2][MT][RB]
  uint8_t* ssc = smem + 2 * MT * RB;                                     // [MT][kLs]
  float* hu = reinterpret_cast<float*>(smem + 2 * MT * RB + MT * S::kLs);  // [64][MT]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tile = 4 * c + warp, rho = g + 8 * (lane & 1);
  const uint2* wt = W + size_t(e) * S::kUpWords + size_t(tile) * S::kUpKB * 32 + lane;
  const uint8_t* wst;
  uint32_t bse = 0;
  if constexpr (CS) {
    const uint8_t* tp = WS + size_t(e) * S::kUpCs + size_t(tile) * S::kUpCT;
    bse = __ldg(tp + rho), wst = tp + 16;
  } else {
    wst = WS + size_t(e) * S::kUpScales + size_t(tile) * S::kUpKB * 16 + rho;
  }
  for (int q0 = 0; q0 < np; q0 += MT) {
    auto load = [&](int st, int buf) {
      uint8_t* d = sx + buf * MT * RB;
      for (int i = threadIdx.x; i < MT * (SK / 16); i += 128) {
        const int r = i / (SK / 16), ch = i % (SK / 16);
        const bool ok = q0 + r < np;
        const int row = ok ? prow[p0 + q0 + r] : 0;
        gk::cp16(d + r * RB + ch * 16, zq + size_t(row) * S::L + st * SK + ch * 16, ok);
      }
      if (st == 0)
        for (int i = threadIdx.x; i < MT * (S::kLs / 16); i += 128) {
          const int r = i / (S::kLs / 16), ch = i % (S::kLs / 16);
          const bool ok = q0 + r < np;
          const int row = ok ? prow[p0 + q0 + r] : 0;
          gk::cp16(ssc + r * S::kLs + ch * 16, zs + size_t(row) * S::kLs + ch * 16, ok);
        }
      gk::cp_commit();
    };
    float acc[MT / 8][4];
#pragma unroll
    for (int i = 0; i < MT / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    load(0, 0);
    for (int st = 0; st < nst; st++) {
      const int buf = st & 1;
      uint2 wf[NB];
      uint32_t sf[NB];
#pragma unroll
      for (int kb = 0; kb < NB; kb++) {
        wf[kb] = __ldg(wt + size_t(st * NB + kb) * 32);
        if constexpr (CS)  // the k32 block's offset word (expanded at the MMA: the load stays in flight)
          sf[kb] = __ldg(reinterpret_cast<const uint32_t*>(wst) + st * NB + kb);
        else
          sf[kb] = __ldg(wst + size_t(st * NB + kb) * 16);
      }
      if (st + 1 < nst) {
        load(st + 1, buf ^ 1);
        gk::cp_wait<1>();
      } else {
        gk::cp_wait<0>();
      }
      __syncthreads();
      const uint8_t* bx = sx + buf * MT * RB;
#pragma unroll
      for (int kb = 0; kb < NB; kb++) {
        const uint32_t a0 = gk::e2m1x4_expand(wf[kb].x & 0xFFFF), a1 = gk::e2m1x4_expand(wf[kb].x >> 16);
        const uint32_t a2 = gk::e2m1x4_expand(wf[kb].y & 0xFFFF), a3 = gk::e2m1x4_expand(wf[kb].y >> 16);
        const uint32_t sa = CS ? cs_d(sf[kb], rho, bse) : sf[kb];
#pragma unroll
        for (int nt = 0; nt < MT / 8; nt++) {
          const uint8_t* p = bx + (nt * 8 + g) * RB + kb * 32 + 4 * t;
          gk::mma_e2m1_e4m3(acc[nt], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(p),
                            *reinterpret_cast<const uint32_t*>(p + 16), sa,
                            ssc[(nt * 8 + g) * S::kLs + st * NB + kb]);
        }
      }
      __syncthreads();
    }
    // u of hidden rows 16·warp + g (+ 8) → shared [64][MT]
    const int ra = 16 * warp + g;
#pragma unroll
    for (int nt = 0; nt < MT / 8; nt++) {
      const int tk = nt * 8 + 2 * t;
      hu[ra * MT + tk] = acc[nt][0], hu[ra * MT + tk + 1] = acc[nt][1];
      hu[(ra + 8) * MT + tk] = acc[nt][2], hu[(ra + 8) * MT + tk + 1] = acc[nt][3];
    }
    __syncthreads();
    // h = act(u), MXFP8 per (pair, 32-group): a warp an item, lane = the row within the group
    for (int it = warp; it < 2 * MT; it += 4) {
      const int r = it >> 1, gi = it & 1;
      if (q0 + r >= np) continue;
      const float h = Act::f(hu[(32 * gi + lane) * MT + r]);
      const uint32_t sfh = fi_ue8m0(gk::warp_max(fabsf(h)));
      const size_t p = size_t(p0 + q0 + r);
      hq[p * S::I + 64 * c + 32 * gi + lane] = uint8_t(fi_q(h, fi_inv(sfh)));
      if (lane == 0) hs[p * S::kIs + 2 * c + gi] = uint8_t(sfh);
    }
    __syncthreads();
  }
}

// KL up: k_up and the expert's live mask of the CTA's 64 neurons → lm (words 2c, 2c + 1: bit k set when h byte k of some
// pair of the expert is not ±0 — an OR over all its pairs, each warp's 32-group by ballots, the CTA's by a shared word)
template <class S, class Act, int MT, bool CS = false>
__global__ void __launch_bounds__(128) k_up_lm(const uint2* __restrict__ W, const uint8_t* __restrict__ WS,
                                            const uint8_t* __restrict__ zq, const uint8_t* __restrict__ zs,
                                            const int* __restrict__ cnt, const int* __restrict__ off,
                                            const int* __restrict__ act, const int* __restrict__ nact,
                                            const int* __restrict__ prow, uint8_t* hq, uint8_t* hs, uint32_t* lm) {
  if (blockIdx.y >= *nact) return;
  constexpr int SK = S::kUpStage, NB = SK / 32, RB = SK + 16, nst = S::L / SK;
  const int e = act[blockIdx.y], c = blockIdx.x;
  const int p0 = off[e], np = cnt[e];
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sx = smem;                                                    // [2][MT][RB]
  uint8_t* ssc = smem + 2 * MT * RB;                                     // [MT][kLs]
  float* hu = reinterpret_cast<float*>(smem + 2 * MT * RB + MT * S::kLs);  // [64][MT]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tile = 4 * c + warp, rho = g + 8 * (lane & 1);
  const uint2* wt = W + size_t(e) * S::kUpWords + size_t(tile) * S::kUpKB * 32 + lane;
  const uint8_t* wst;
  uint32_t bse = 0;
  if constexpr (CS) {
    const uint8_t* tp = WS + size_t(e) * S::kUpCs + size_t(tile) * S::kUpCT;
    bse = __ldg(tp + rho), wst = tp + 16;
  } else {
    wst = WS + size_t(e) * S::kUpScales + size_t(tile) * S::kUpKB * 16 + rho;
  }
  uint32_t lv = 0;  // this warp's 32-group (gi = warp & 1, every item it takes) live on some pair
  for (int q0 = 0; q0 < np; q0 += MT) {
    auto load = [&](int st, int buf) {
      uint8_t* d = sx + buf * MT * RB;
      for (int i = threadIdx.x; i < MT * (SK / 16); i += 128) {
        const int r = i / (SK / 16), ch = i % (SK / 16);
        const bool ok = q0 + r < np;
        const int row = ok ? prow[p0 + q0 + r] : 0;
        gk::cp16(d + r * RB + ch * 16, zq + size_t(row) * S::L + st * SK + ch * 16, ok);
      }
      if (st == 0)
        for (int i = threadIdx.x; i < MT * (S::kLs / 16); i += 128) {
          const int r = i / (S::kLs / 16), ch = i % (S::kLs / 16);
          const bool ok = q0 + r < np;
          const int row = ok ? prow[p0 + q0 + r] : 0;
          gk::cp16(ssc + r * S::kLs + ch * 16, zs + size_t(row) * S::kLs + ch * 16, ok);
        }
      gk::cp_commit();
    };
    float acc[MT / 8][4];
#pragma unroll
    for (int i = 0; i < MT / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    load(0, 0);
    for (int st = 0; st < nst; st++) {
      const int buf = st & 1;
      uint2 wf[NB];
      uint32_t sf[NB];
#pragma unroll
      for (int kb = 0; kb < NB; kb++) {
        wf[kb] = __ldg(wt + size_t(st * NB + kb) * 32);
        if constexpr (CS)  // the k32 block's offset word (expanded at the MMA: the load stays in flight)
          sf[kb] = __ldg(reinterpret_cast<const uint32_t*>(wst) + st * NB + kb);
        else
          sf[kb] = __ldg(wst + size_t(st * NB + kb) * 16);
      }
      if (st + 1 < nst) {
        load(st + 1, buf ^ 1);
        gk::cp_wait<1>();
      } else {
        gk::cp_wait<0>();
      }
      __syncthreads();
      const uint8_t* bx = sx + buf * MT * RB;
#pragma unroll
      for (int kb = 0; kb < NB; kb++) {
        const uint32_t a0 = gk::e2m1x4_expand(wf[kb].x & 0xFFFF), a1 = gk::e2m1x4_expand(wf[kb].x >> 16);
        const uint32_t a2 = gk::e2m1x4_expand(wf[kb].y & 0xFFFF), a3 = gk::e2m1x4_expand(wf[kb].y >> 16);
        const uint32_t sa = CS ? cs_d(sf[kb], rho, bse) : sf[kb];
#pragma unroll
        for (int nt = 0; nt < MT / 8; nt++) {
          const uint8_t* p = bx + (nt * 8 + g) * RB + kb * 32 + 4 * t;
          gk::mma_e2m1_e4m3(acc[nt], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(p),
                            *reinterpret_cast<const uint32_t*>(p + 16), sa,
                            ssc[(nt * 8 + g) * S::kLs + st * NB + kb]);
        }
      }
      __syncthreads();
    }
    // u of hidden rows 16·warp + g (+ 8) → shared [64][MT]
    const int ra = 16 * warp + g;
#pragma unroll
    for (int nt = 0; nt < MT / 8; nt++) {
      const int tk = nt * 8 + 2 * t;
      hu[ra * MT + tk] = acc[nt][0], hu[ra * MT + tk + 1] = acc[nt][1];
      hu[(ra + 8) * MT + tk] = acc[nt][2], hu[(ra + 8) * MT + tk + 1] = acc[nt][3];
    }
    __syncthreads();
    // h = act(u), MXFP8 per (pair, 32-group): a warp an item, lane = the row within the group
    for (int it = warp; it < 2 * MT; it += 4) {
      const int r = it >> 1, gi = it & 1;
      if (q0 + r >= np) continue;
      const float h = Act::f(hu[(32 * gi + lane) * MT + r]);
      const uint32_t sfh = fi_ue8m0(gk::warp_max(fabsf(h)));
      const size_t p = size_t(p0 + q0 + r);
      const uint32_t qb = fi_q(h, fi_inv(sfh));
      hq[p * S::I + 64 * c + 32 * gi + lane] = uint8_t(qb);
      lv |= __ballot_sync(0xffffffffu, (qb & 0x7Fu) != 0u);
      if (lane == 0) hs[p * S::kIs + 2 * c + gi] = uint8_t(sfh);
    }
    __syncthreads();
  }
  __shared__ uint32_t slv[4];
  if (lane == 0) slv[warp] = lv;
  __syncthreads();
  if (threadIdx.x < 2) lm[size_t(e) * (S::I / 32) + 2 * c + threadIdx.x] = slv[threadIdx.x] | slv[threadIdx.x + 2];
}

// down: grid (kDnCta, expert slots), 128 threads → y [pair][L] fp32. CS: WS = Experts::dnc.
template <class S, int MT, bool CS = false>
__global__ void __launch_bounds__(128) k_down(const uint2* __restrict__ W, const uint8_t* __restrict__ WS,
                                              const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
                                              const int* __restrict__ cnt, const int* __restrict__ off,
                                              const int* __restrict__ act, const int* __restrict__ nact, float* y) {
  if (blockIdx.y >= *nact) return;
  constexpr int SK = S::kDnStage, NB = SK / 32, RB = SK + 16, nst = S::I / SK;
  const int e = act[blockIdx.y];
  const int p0 = off[e], np = cnt[e];
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sx = smem;                 // [2][MT][RB]
  uint8_t* ssc = smem + 2 * MT * RB;  // [MT][kIs]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int T = blockIdx.x * 4 + warp, rho = g + 8 * (lane & 1);
  const uint2* wt = W + size_t(e) * S::kDnWords + size_t(T) * S::kDnKB * 32 + lane;
  const uint8_t* wst;
  uint32_t bse = 0;
  if constexpr (CS) {
    const uint8_t* tp = WS + size_t(e) * S::kDnCs + size_t(T) * S::kDnCT;
    bse = __ldg(tp + rho), wst = tp + 16;
  } else {
    wst = WS + size_t(e) * S::kDnScales + size_t(T) * S::kDnKB * 16 + rho;
  }
  for (int q0 = 0; q0 < np; q0 += MT) {
    auto load = [&](int st, int buf) {
      uint8_t* d = sx + buf * MT * RB;
      for (int i = threadIdx.x; i < MT * (SK / 16); i += 128) {
        const int r = i / (SK / 16), ch = i % (SK / 16);
        const bool ok = q0 + r < np;
        const size_t p = ok ? size_t(p0 + q0 + r) : 0;
        gk::cp16(d + r * RB + ch * 16, hq + p * S::I + st * SK + ch * 16, ok);
      }
      if (st == 0)
        for (int i = threadIdx.x; i < MT * (S::kIs / 16); i += 128) {
          const int r = i / (S::kIs / 16), ch = i % (S::kIs / 16);
          const bool ok = q0 + r < np;
          const size_t p = ok ? size_t(p0 + q0 + r) : 0;
          gk::cp16(ssc + r * S::kIs + ch * 16, hs + p * S::kIs + ch * 16, ok);
        }
      gk::cp_commit();
    };
    float acc[MT / 8][4];
#pragma unroll
    for (int i = 0; i < MT / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    load(0, 0);
    for (int st = 0; st < nst; st++) {
      const int buf = st & 1;
      uint2 wf[NB];
      uint32_t sf[NB];
#pragma unroll
      for (int kb = 0; kb < NB; kb++) {
        wf[kb] = __ldg(wt + size_t(st * NB + kb) * 32);
        if constexpr (CS)
          sf[kb] = __ldg(reinterpret_cast<const uint32_t*>(wst) + st * NB + kb);
        else
          sf[kb] = __ldg(wst + size_t(st * NB + kb) * 16);
      }
      if (st + 1 < nst) {
        load(st + 1, buf ^ 1);
        gk::cp_wait<1>();
      } else {
        gk::cp_wait<0>();
      }
      __syncthreads();
      const uint8_t* bx = sx + buf * MT * RB;
#pragma unroll
      for (int kb = 0; kb < NB; kb++) {
        const uint32_t a0 = gk::e2m1x4_expand(wf[kb].x & 0xFFFF), a1 = gk::e2m1x4_expand(wf[kb].x >> 16);
        const uint32_t a2 = gk::e2m1x4_expand(wf[kb].y & 0xFFFF), a3 = gk::e2m1x4_expand(wf[kb].y >> 16);
        const uint32_t sa = CS ? cs_d(sf[kb], rho, bse) : sf[kb];
#pragma unroll
        for (int nt = 0; nt < MT / 8; nt++) {
          const uint8_t* p = bx + (nt * 8 + g) * RB + kb * 32 + 4 * t;
          gk::mma_e2m1_e4m3(acc[nt], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(p),
                            *reinterpret_cast<const uint32_t*>(p + 16), sa,
                            ssc[(nt * 8 + g) * S::kIs + st * NB + kb]);
        }
      }
      __syncthreads();
    }
    const int ra = 16 * T + g;
#pragma unroll
    for (int nt = 0; nt < MT / 8; nt++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int q = q0 + nt * 8 + 2 * t + (i & 1), r = i < 2 ? ra : ra + 8;
        if (q < np) y[size_t(p0 + q) * S::L + r] = acc[nt][i];
      }
  }
}

// ---- KL helpers and the decode down on the per-neuron layout -------------------------------------------------------
// byte b of unit u (64 B) in a stage of units: slot u with bit 0 flipped by bit 2, 16-B piece b >> 4 with bit 1 flipped by
// bit 3 of u — the lanes t = 0 … 3 of one j read units 4t + j (and 16 + 4t + j) at 32 distinct banks: a warp's 8 words
// of a unit (32h + 4g, g < 8) in four different (bank half, piece pair) places
__device__ __forceinline__ int kuoff(int u, int b) {
  return (u ^ ((u >> 2) & 1)) * 64 + (((b >> 4) ^ (((u >> 3) & 1) << 1)) << 4) + (b & 15);
}
// x[w] = {v0 byte w, v1 byte w, v2 byte w, v3 byte w}
__device__ __forceinline__ void tr4(const uint32_t (&v)[4], uint32_t (&x)[4]) {
  const uint32_t a = __byte_perm(v[0], v[1], 0x5140), b = __byte_perm(v[0], v[1], 0x7362);
  const uint32_t c = __byte_perm(v[2], v[3], 0x5140), d = __byte_perm(v[2], v[3], 0x7362);
  x[0] = __byte_perm(a, c, 0x5410), x[1] = __byte_perm(a, c, 0x7632);
  x[2] = __byte_perm(b, d, 0x5410), x[3] = __byte_perm(b, d, 0x7632);
}
// a word of 4 KL bytes (neurons k … k + 3 of one row pair) → the byte-per-code operand of row g (low nibbles: klo) /
// row g + 8 (high nibbles: khi) — e2m1x4_expand's bytes (code at bits 2–5)
__device__ __forceinline__ uint32_t klo(uint32_t x) { return (x << 2) & 0x3C3C3C3Cu; }
__device__ __forceinline__ uint32_t khi(uint32_t x) { return (x >> 2) & 0x3C3C3C3Cu; }
constexpr int kKS = 128, kKN = 4;  // KL decode down: neurons a stage, stages in the ring

// KL down: grid (L/128, expert slots), 128 threads (warp w: tiles 2w, 2w + 1 of the CTA's block — global tiles T0 =
// 8·blockIdx.x + 2w, T0 + 1) → y as k_down. A stage = 128 neurons in one cp.async group: the live ones' units of the
// block (the expert's live mask in shared memory; 4 lanes a unit's 16-B pieces, a warp's copies whole units), the 8
// tiles' scales of the stage (byte form: 64 B a tile; CS: 16 B of offset words a tile, the row bases read once) and the
// pairs' h as k_down; kKN stages in a ring. A warp's operands from bytes 32·(w >> 1) + 4g + 2·(w & 1) (+ 1) of units
// 32·kb + 4t + j (j < 4) and + 16 — k_down's operands, scales and MMA chain for each of its two tiles.
template <class S, int MT, bool CS = false>
__global__ void __launch_bounds__(128) k_down_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ WS,
                                                const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
                                                const int* __restrict__ cnt, const int* __restrict__ off,
                                                const int* __restrict__ act, const int* __restrict__ nact,
                                                const uint32_t* __restrict__ lm, float* y) {
  if (blockIdx.y >= *nact) return;
  constexpr int SK = kKS, KN = kKN, NB = SK / 32, RB = SK + 16, nst = S::I / SK, MW = S::I / 32;
  constexpr int SSB = CS ? 8 * NB * 4 : 8 * NB * 16;  // a stage's scale bytes (8 tiles)
  static_assert(S::I % SK == 0 && SK == 128 && nst <= 32 && S::L % 128 == 0, "whole stages, a unit a thread");
  const int e = act[blockIdx.y];
  const int p0 = off[e], np = cnt[e];
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* swt = smem;                // [KN][SK][64] weight units
  uint8_t* sx = smem + KN * SK * 64;  // [KN][MT][RB]
  uint8_t* ssc = sx + KN * MT * RB;   // [MT][kIs]
  uint8_t* ssw = ssc + MT * S::kIs;   // [KN][SSB] the tiles' scales of a stage
  uint32_t* slm = reinterpret_cast<uint32_t*>(ssw + KN * SSB);  // [MW] the expert's live mask
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int T0 = blockIdx.x * 8 + 2 * warp, rho = g + 8 * (lane & 1);
  const uint8_t* wk = W + (size_t(e) * (S::L / 128) + blockIdx.x) * S::I * 64;  // the CTA's 128 rows: [I][64]
  // the CTA's 8 tiles' scales: byte form [8][KB][16] contiguous; CS [8][kDnCT] (16 B bases + 4 B a k32 block)
  const uint8_t* wsb = CS ? WS + size_t(e) * S::kDnCs + size_t(8 * blockIdx.x) * S::kDnCT
                          : WS + size_t(e) * S::kDnScales + size_t(8 * blockIdx.x) * S::kDnKB * 16;
  const uint32_t bse0 = CS ? __ldg(wsb + size_t(2 * warp) * S::kDnCT + rho) : 0u;
  const uint32_t bse1 = CS ? __ldg(wsb + size_t(2 * warp + 1) * S::kDnCT + rho) : 0u;
  for (int i = tid; i < MW; i += 128) slm[i] = __ldg(lm + size_t(e) * MW + i);
  __syncthreads();
  const int boff = 32 * (warp >> 1) + 4 * g + 2 * (warp & 1);  // the warp's two bytes in a unit
  for (int q0 = 0; q0 < np; q0 += MT) {
    auto load = [&](int st, int buf) {
      uint8_t* d = sx + buf * MT * RB;
      for (int i = tid; i < MT * (SK / 16); i += 128) {
        const int r = i / (SK / 16), ch = i % (SK / 16);
        const bool ok = q0 + r < np;
        const size_t p = ok ? size_t(p0 + q0 + r) : 0;
        gk::cp16(d + r * RB + ch * 16, hq + p * S::I + st * SK + ch * 16, ok);
      }
      if (st == 0)
        for (int i = tid; i < MT * (S::kIs / 16); i += 128) {
          const int r = i / (S::kIs / 16), ch = i % (S::kIs / 16);
          const bool ok = q0 + r < np;
          const size_t p = ok ? size_t(p0 + q0 + r) : 0;
          gk::cp16(ssc + r * S::kIs + ch * 16, hs + p * S::kIs + ch * 16, ok);
        }
      if (tid < SSB / 16) {  // tile tid / PT, piece tid % PT
        constexpr int PT = SSB / 128;
        const int w = tid / PT, pc = tid % PT;
        const uint8_t* src = CS ? wsb + size_t(w) * S::kDnCT + 16 + st * NB * 4 + pc * 16
                                : wsb + (size_t(w) * S::kDnKB + st * NB) * 16 + pc * 16;
        gk::cp16(ssw + buf * SSB + w * (SSB / 8) + pc * 16, src, true);
      }
      {  // round r: units 32r + tid / 4, piece tid % 4 — a warp's copies whole units (coalesced)
        const uint8_t* src = wk + size_t(st * SK) * 64;
        uint8_t* dw = swt + buf * SK * 64;
        const int c = tid & 3;
#pragma unroll
        for (int r = 0; r < SK / 32; r++) {
          const int u = 32 * r + (tid >> 2);
          if (slm[st * (SK / 32) + r] >> (tid >> 2) & 1u) gk::cp16(dw + kuoff(u, 16 * c), src + size_t(u) * 64 + 16 * c, true);
        }
      }
      gk::cp_commit();
    };
    float acc[2][MT / 8][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
      for (int i = 0; i < MT / 8; i++) acc[a][i][0] = acc[a][i][1] = acc[a][i][2] = acc[a][i][3] = 0.f;
#pragma unroll
    for (int st = 0; st < KN - 1; st++) {
      if (st < nst) load(st, st);
      else gk::cp_commit();
    }
    for (int st = 0; st < nst; st++) {
      const int buf = st % KN;
      gk::cp_wait<KN - 2>();
      __syncthreads();
      if (st + KN - 1 < nst) load(st + KN - 1, (st + KN - 1) % KN);
      else gk::cp_commit();
      const uint8_t* bx = sx + buf * MT * RB;
      const uint8_t* bw = swt + buf * SK * 64;
      const uint8_t* bs = ssw + buf * SSB + 2 * warp * (SSB / 8);
#pragma unroll
      for (int kb = 0; kb < NB; kb++) {
        const int u0 = kb * 32 + 4 * t;
        uint32_t v[8];
#pragma unroll
        for (int j = 0; j < 4; j++)
          v[j] = *reinterpret_cast<const uint16_t*>(bw + kuoff(u0 + j, boff)),
          v[4 + j] = *reinterpret_cast<const uint16_t*>(bw + kuoff(u0 + 16 + j, boff));
        const uint32_t p01 = __byte_perm(v[0], v[1], 0x5140), p23 = __byte_perm(v[2], v[3], 0x5140);
        const uint32_t q01 = __byte_perm(v[4], v[5], 0x5140), q23 = __byte_perm(v[6], v[7], 0x5140);
        const uint32_t xa = __byte_perm(p01, p23, 0x5410), xb = __byte_perm(p01, p23, 0x7632);
        const uint32_t za = __byte_perm(q01, q23, 0x5410), zb = __byte_perm(q01, q23, 0x7632);
        uint32_t sa0, sa1;
        if constexpr (CS) {
          sa0 = cs_d(*reinterpret_cast<const uint32_t*>(bs + 4 * kb), rho, bse0);
          sa1 = cs_d(*reinterpret_cast<const uint32_t*>(bs + SSB / 8 + 4 * kb), rho, bse1);
        } else {
          sa0 = bs[16 * kb + rho], sa1 = bs[SSB / 8 + 16 * kb + rho];
        }
#pragma unroll
        for (int nt = 0; nt < MT / 8; nt++) {
          const uint8_t* p = bx + (nt * 8 + g) * RB + kb * 32 + 4 * t;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p), b1 = *reinterpret_cast<const uint32_t*>(p + 16);
          const uint32_t sb = ssc[(nt * 8 + g) * S::kIs + st * NB + kb];
          gk::mma_e2m1_e4m3(acc[0][nt], klo(xa), khi(xa), klo(za), khi(za), b0, b1, sa0, sb);
          gk::mma_e2m1_e4m3(acc[1][nt], klo(xb), khi(xb), klo(zb), khi(zb), b0, b1, sa1, sb);
        }
      }
    }
    gk::cp_wait<0>();
    __syncthreads();  // (the next pair tile's first loads reuse the ring)
#pragma unroll
    for (int a = 0; a < 2; a++) {
      const int ra = 16 * (T0 + a) + g;
#pragma unroll
      for (int nt = 0; nt < MT / 8; nt++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int q = q0 + nt * 8 + 2 * t + (i & 1), r = i < 2 ? ra : ra + 8;
          if (q < np) y[size_t(p0 + q) * S::L + r] = acc[a][nt][i];
        }
    }
  }
}

// out[row][n] = fma chain of w[row][k] · y[pidx[row·K + k]][n] over k = 0 … K − 1 from 0 (fp32; bf16: rounded once)
__device__ __forceinline__ void put_out(float* p, float v) { *p = v; }
__device__ __forceinline__ void put_out(bf16* p, float v) { *p = __float2bfloat16_rn(v); }
template <class T>
__device__ __forceinline__ void put_out(Ybf<T>* p, float v) { put_out(reinterpret_cast<T*>(p), v); }
// (Ybf: y_k = bf16(y_k) read, slot 0 __fmul_rn, then __fmaf_rn — the official finalize)
template <class S, class OutT>
__global__ void __launch_bounds__(256) k_combine(const float* __restrict__ y, const int* __restrict__ pidx,
                                                 const float* __restrict__ w, OutT* out, int ld) {
  const int row = blockIdx.x;
  int p[S::K];
  float wv[S::K];
#pragma unroll
  for (int k = 0; k < S::K; k++) p[k] = pidx[row * S::K + k], wv[k] = w[row * S::K + k];
  for (int c = threadIdx.x; c < S::L; c += blockDim.x) {
    float a = 0.f;
    if constexpr (IsYbf<OutT>::value) {
      a = __fmul_rn(wv[0], ybf_r(y[size_t(p[0]) * S::L + c]));
#pragma unroll
      for (int k = 1; k < S::K; k++) a = __fmaf_rn(wv[k], ybf_r(y[size_t(p[k]) * S::L + c]), a);
    } else {
#pragma unroll
      for (int k = 0; k < S::K; k++) a = __fmaf_rn(wv[k], y[size_t(p[k]) * S::L + c], a);
    }
    put_out(out + size_t(row) * ld + c, a);
  }
}

// ---- host --------------------------------------------------------------------------------------------------------------
template <class S>
void act_rows(const bf16* x, int ldx, int M, uint8_t* zq, uint8_t* zs, cudaStream_t s) {
  if (M <= 0) return;
  k_act_rows<S><<<cdiv(M, 4), 128, 0, s>>>(x, ldx, M, zq, zs);
}
template <class S>
void plan(const Scratch<S>& sc, const int* ids, int M, cudaStream_t s) {
  const int P = M * S::K;
  const PlanOut<S> o{sc.cnt, sc.off, sc.act, sc.nact, sc.prow, sc.pidx};
  if (P <= Scratch<S>::kPC1) {
    moe_common::plan_count<S::E, 1, false><<<1, 256, 0, s>>>(ids, P, sc.hist);
    moe_common::plan_place<S::E, 64, 1, false><<<1, S::E, 0, s>>>(ids, P, sc.hist, o);
  } else {
    constexpr int PC = Scratch<S>::kPC;
    moe_common::plan_count<S::E, PC, false><<<PC, 256, 0, s>>>(ids, P, sc.hist);
    moe_common::plan_place<S::E, 64, PC, false><<<PC, S::E, 0, s>>>(ids, P, sc.hist, o);
  }
}
template <class S, class Act, int MT, bool CSU = false, bool CSD = false>
void gemms(const Experts<S>& E, const Scratch<S>& sc, const uint8_t* zq, const uint8_t* zs, int slots, cudaStream_t s) {
  constexpr int RU = S::kUpStage + 16, RD = S::kDnStage + 16;
  constexpr size_t sm_up = 2 * MT * RU + MT * S::kLs + 64 * MT * 4, sm_dn = 2 * MT * RD + MT * S::kIs;
  static_assert(sm_up <= size_t(kSmemBlock) && sm_dn <= size_t(kSmemBlock), "GB10 shared memory");
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k_up<S, Act, MT, CSU>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm_up));
    cudaFuncSetAttribute(k_down<S, MT, CSD>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm_dn));
    attr = true;
  }
  k_up<S, Act, MT, CSU><<<dim3(S::kUpCta, slots), 128, sm_up, s>>>(E.up, CSU ? E.upc : E.ups, zq, zs, sc.cnt, sc.off,
                                                                    sc.act, sc.nact, sc.prow, sc.hq, sc.hs);
  k_down<S, MT, CSD><<<dim3(S::kDnCta, slots), 128, sm_dn, s>>>(E.dn, CSD ? E.dnc : E.dns, sc.hq, sc.hs, sc.cnt,
                                                                sc.off, sc.act, sc.nact, sc.y);
}
// the scale forms the experts hold (CSU: w1 compact, CSD: w2 compact) → gemms
template <class S, class Act, int MT>
void gemms_cs(const Experts<S>& E, const Scratch<S>& sc, const uint8_t* zq, const uint8_t* zs, int slots,
              cudaStream_t s) {
  if (E.upc) {
    if (E.dnc) gemms<S, Act, MT, true, true>(E, sc, zq, zs, slots, s);
    else gemms<S, Act, MT, true, false>(E, sc, zq, zs, slots, s);
  } else {
    if (E.dnc) gemms<S, Act, MT, false, true>(E, sc, zq, zs, slots, s);
    else gemms<S, Act, MT>(E, sc, zq, zs, slots, s);
  }
}
// KL: the decode up with the live masks (k_up_lm) and the decode down on the per-neuron w2 (k_down_k)
template <class S, class Act, int MT, bool CSU, bool CSD>
void gemms_k(const Experts<S>& E, const Scratch<S>& sc, uint32_t* lm, const uint8_t* zq, const uint8_t* zs, int slots,
             cudaStream_t s) {
  constexpr int RU = S::kUpStage + 16;
  constexpr size_t sm_up = 2 * MT * RU + MT * S::kLs + 64 * MT * 4;
  constexpr size_t sm_dk = kKN * kKS * 64 + kKN * MT * (kKS + 16) + MT * S::kIs + kKN * 8 * (kKS / 32) * (CSD ? 4 : 16) +
                           4 * (S::I / 32);
  static_assert(sm_up <= size_t(kSmemBlock) && sm_dk <= size_t(kSmemBlock), "GB10 shared memory");
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k_up_lm<S, Act, MT, CSU>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm_up));
    cudaFuncSetAttribute(k_down_k<S, MT, CSD>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm_dk));
    attr = true;
  }
  k_up_lm<S, Act, MT, CSU><<<dim3(S::kUpCta, slots), 128, sm_up, s>>>(E.up, CSU ? E.upc : E.ups, zq, zs, sc.cnt, sc.off,
                                                                      sc.act, sc.nact, sc.prow, sc.hq, sc.hs, lm);
  k_down_k<S, MT, CSD><<<dim3(S::L / 128, slots), 128, sm_dk, s>>>(reinterpret_cast<const uint8_t*>(E.dn),
                                                                   CSD ? E.dnc : E.dns, sc.hq, sc.hs, sc.cnt, sc.off,
                                                                   sc.act, sc.nact, lm, sc.y);
}
template <class S, class Act, int MT>
void gemms_cs_k(const Experts<S>& E, const Scratch<S>& sc, uint32_t* lm, const uint8_t* zq, const uint8_t* zs, int slots,
                cudaStream_t s) {
  if (E.upc) {
    if (E.dnc) gemms_k<S, Act, MT, true, true>(E, sc, lm, zq, zs, slots, s);
    else gemms_k<S, Act, MT, true, false>(E, sc, lm, zq, zs, slots, s);
  } else {
    if (E.dnc) gemms_k<S, Act, MT, false, true>(E, sc, lm, zq, zs, slots, s);
    else gemms_k<S, Act, MT, false, false>(E, sc, lm, zq, zs, slots, s);
  }
}
// The routed experts of M rows (M ≤ sc.max_rows): zq / zs from act_rows, ids / w [M][K] (slot order) → out [M][ld]
// (first L; fp32 or bf16). Pairs a tile by M (the tile changes no output: every output is its own chain). The scale
// forms are the ones the experts hold (E.upc / E.dnc set: the compact ones).
template <class S, class Act, class OutT>
void run(const Experts<S>& E, const Scratch<S>& sc, const uint8_t* zq, const uint8_t* zs, const int* ids,
         const float* w, int M, OutT* out, int ld, cudaStream_t s) {
  if (M <= 0) return;
  plan<S>(sc, ids, M, s);
  const int slots = std::min(S::E, M * S::K);
  if (M <= 4) gemms_cs<S, Act, 8>(E, sc, zq, zs, slots, s);
  else if (M <= 64) gemms_cs<S, Act, 16>(E, sc, zq, zs, slots, s);
  else gemms_cs<S, Act, 64>(E, sc, zq, zs, slots, s);
  k_combine<S, OutT><<<M, 256, 0, s>>>(sc.y, sc.pidx, w, out, ld);
}
// run's contract (the same outputs, bit for bit) for experts whose w2 is per neuron (E.dk): the KL decode up / down
template <class S, class Act, class OutT>
void run_k(const Experts<S>& E, const Scratch<S>& sc, const KScratch<S>& ks, const uint8_t* zq, const uint8_t* zs,
           const int* ids, const float* w, int M, OutT* out, int ld, cudaStream_t s) {
  if (M <= 0) return;
  plan<S>(sc, ids, M, s);
  const int slots = std::min(S::E, M * S::K);
  if (M <= 4) gemms_cs_k<S, Act, 8>(E, sc, ks.lm, zq, zs, slots, s);
  else if (M <= 64) gemms_cs_k<S, Act, 16>(E, sc, ks.lm, zq, zs, slots, s);
  else gemms_cs_k<S, Act, 64>(E, sc, ks.lm, zq, zs, slots, s);
  k_combine<S, OutT><<<M, 256, 0, s>>>(sc.y, sc.pidx, w, out, ld);
}

// ---- prefill tiles (M > 64): see the head comment ----------------------------------------------------------------------
namespace pf {
constexpr int kKC = 2, kST = 3, kNP = 64;  // k32 steps a stage, stages, pairs a tile
constexpr int kXS = kKC * 32 + 16;         // activation row stride in a stage (bank-conflict free B fragments)
constexpr int kWB = 16 * kKC * 256;        // weight code bytes a stage (16 tiles)
constexpr int kWSB = 16 * kKC * 16;        // weight scale bytes a stage (byte form; CS: the first 128 — 16 tiles × 2 words)
constexpr int kXB = kNP * kXS;             // activation bytes a stage
constexpr int kStageB = kWB + kWSB + kXB;  // 13,824
constexpr int kYS = 68;                    // down: staged y row stride (floats), 16 pairs a warp at a time
constexpr int kHS = 256 + 16;              // up: staged h row stride (bytes)
// shared bytes: the stages, the tile's activation scales [kNP][SROW + 16], CS: the 16 tiles' row bases (16 × 16 B)
template <int SROW, bool CS>
constexpr int smem_bytes() { return kST * kStageB + kNP * (SROW + 16) + (CS ? 256 : 0); }
static_assert(8 * 16 * kYS * 4 <= kST * kStageB && kNP * (kHS + 8) <= kST * kStageB, "epilogue staging in the stages");
static_assert(2 * smem_bytes<64, true>() <= 102400, "two CTAs an SM");
struct XRow {  // a tile row's activation bytes and its scale row
  const uint8_t* x;
  const uint8_t* s;
};
__device__ __forceinline__ void cp8(void* smem, const void* gmem) {  // 8 B (CS offset words)
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem));
}

template <class S>
struct Scratch {  // device: the tile list of a call (expert, first pair), ≤ ⌈P / kNP⌉ + E tiles
  int2* tiles;
  int* ntiles;
  static size_t bound(int max_rows) {
    const size_t P = size_t(max_rows) * S::K;
    return (P + kNP - 1) / kNP + std::min<size_t>(P, S::E);
  }
  static size_t bytes(int max_rows) { return (bound(max_rows) * sizeof(int2) + 16 + 255) / 256 * 256; }
  void carve(void* base, int rows) {
    tiles = static_cast<int2*>(base);
    ntiles = reinterpret_cast<int*>(static_cast<uint8_t*>(base) + bound(rows) * sizeof(int2));
  }
};
// the base plan's records + the tile list
template <class S>
struct PlanOutT {
  int *cnt, *off, *act, *nact, *prow, *pidx;
  int2* tiles;
  int* ntiles;
  __device__ void expert(int e, int c, int o, int nt, int on, int a) const {
    cnt[e] = c, off[e] = o;
    if (c > 0) act[a] = e;
    for (int j = 0; j < nt; j++) tiles[on + j] = make_int2(e, j * kNP);
  }
  __device__ void total(int, int nt, int used) const { *nact = used, *ntiles = nt; }
  __device__ void pair(int p, int i) const { prow[p] = i / S::K, pidx[i] = p; }
};
template <class S>
void plan(const lata8::Scratch<S>& sc, const Scratch<S>& ps, const int* ids, int M, cudaStream_t s) {
  const int P = M * S::K;
  const PlanOutT<S> o{sc.cnt, sc.off, sc.act, sc.nact, sc.prow, sc.pidx, ps.tiles, ps.ntiles};
  if (P <= lata8::Scratch<S>::kPC1) {
    moe_common::plan_count<S::E, 1, false><<<1, 256, 0, s>>>(ids, P, sc.hist);
    moe_common::plan_place<S::E, kNP, 1, false><<<1, S::E, 0, s>>>(ids, P, sc.hist, o);
  } else {
    constexpr int PC = lata8::Scratch<S>::kPC;
    moe_common::plan_count<S::E, PC, false><<<PC, 256, 0, s>>>(ids, P, sc.hist);
    moe_common::plan_place<S::E, kNP, PC, false><<<PC, S::E, 0, s>>>(ids, P, sc.hist, o);
  }
}

// One tile's MMA chains: 256 weight rows (tiles 16·by … + 15 of the expert, K = KB k32 blocks) × ≤ 64 activation rows
// (xrow(q): row q's bytes — a gathered latent row or a pair's h — and its scale row), into acc of warp (rq, ph): weight
// tiles 4rq … 4rq + 3 × pairs 32ph … 32ph + 31. Per (16-row tile, pair) the base's operands into the same MMA, k32
// blocks ascending into one fp32 accumulator from 0. smem: smem_bytes<SROW, CS>() bytes; on return every stage
// read is done and the stages are free (cp_wait<0> + barrier). KL (w2 per-neuron, down only): a stage's weights = the
// 2 blocks' 64 units [2][64][64] (place kuoff), warp rq's operands from block rq >> 1's units (the word at 32·(rq & 1) +
// 4g: its 4 tiles).
template <int KB, int SROW, int TB, bool CS, class XF, bool KL = false>
__device__ __forceinline__ void tile_mma(uint8_t* smem, const uint8_t* __restrict__ wbase,
                                         const uint8_t* __restrict__ wsbase, XF xrow, int nq, float (&acc)[4][4][4]) {
  static_assert(KB % kKC == 0 && SROW % 16 == 0, "stages, scale rows");
  constexpr int NS = KB / kKC, SS = SROW + 16, CT = TB;  // CS: bytes a tile's scales (bases + words)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rq = warp >> 1, ph = warp & 1, rho = g + 8 * (lane & 1);
  uint8_t* sxs = smem + kST * kStageB;  // [kNP][SS] activation scales of the tile
  uint8_t* sbase = sxs + kNP * SS;      // CS: [16][16] the tiles' row bases
  const int my_q = tid >> 2, my_c = tid & 3;
  const bool my_ok = my_q < nq;
  const uint8_t* my_x = xrow(my_ok ? my_q : 0).x;
  auto load = [&](int st, int buf) {
    uint8_t* sw = smem + buf * kStageB;
    const int kb0 = st * kKC;
    if constexpr (KL) {
      static_assert(kKC * 32 * 2 * 64 == kWB, "KL: 2 blocks × the stage's units");
#pragma unroll
      for (int i = tid; i < kWB / 16; i += 256) {  // block i / 256, unit (i / 4) % 64, piece i % 4
        const int dl = i >> 8, u = (i >> 2) & 63, c = i & 3;
        gk::cp16(sw + dl * 4096 + kuoff(u, 16 * c), wbase + (size_t(dl) * KB * 32 + kb0 * 32 + u) * 64 + c * 16, true);
      }
    } else {
#pragma unroll
      for (int i = tid; i < kWB / 16; i += 256) {  // tile i / (KC·16): KC·256 contiguous bytes
        const int tl = i / (kKC * 16), pc = i % (kKC * 16);
        gk::cp16(sw + i * 16, wbase + (size_t(tl) * KB + kb0) * 256 + pc * 16, true);
      }
    }
    if constexpr (CS) {  // tile tid's offset words of blocks kb0, kb0 + 1
      if (tid < 16) cp8(sw + kWB + tid * 8, wsbase + size_t(tid) * CT + 16 + kb0 * 4);
    } else if (tid < kWSB / 16) {
      const int tl = tid / kKC, pc = tid % kKC;
      gk::cp16(sw + kWB + tid * 16, wsbase + (size_t(tl) * KB + kb0 + pc) * 16, true);
    }
    gk::cp16(sw + kWB + kWSB + my_q * kXS + my_c * 16, my_x + kb0 * 32 + my_c * 16, my_ok);
  };
  // the activation scales of the tile's rows and (CS) the tiles' row bases, with stage 0
  for (int i = tid; i < kNP * (SROW / 16); i += 256) {
    const int q = i / (SROW / 16), c16 = i % (SROW / 16);
    const bool ok = q < nq;
    gk::cp16(sxs + q * SS + c16 * 16, xrow(ok ? q : 0).s + c16 * 16, ok);
  }
  if constexpr (CS)
    if (tid < 16) gk::cp16(sbase + tid * 16, wsbase + size_t(tid) * CT, true);
#pragma unroll
  for (int st = 0; st < kST - 1; st++) {
    load(st, st);
    gk::cp_commit();
  }
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int b = 0; b < 4; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  const int ntv = min(4, max(0, (nq - 32 * ph + 7) / 8));  // valid n8 tiles of this warp (warp-uniform)
  uint32_t bse[4] = {0, 0, 0, 0};                         // CS: the row bases of this warp's 4 tiles
#pragma unroll 1
  for (int st = 0; st < NS; st++) {
    gk::cp_wait<kST - 2>();
    __syncthreads();
    if constexpr (CS) {
      if (st == 0) {
#pragma unroll
        for (int mt = 0; mt < 4; mt++) bse[mt] = sbase[(4 * rq + mt) * 16 + rho];
      }
    }
    if (st + kST - 1 < NS) load(st + kST - 1, (st + kST - 1) % kST);
    gk::cp_commit();
    const uint8_t* sw = smem + (st % kST) * kStageB;
    const uint8_t* sx = sw + kWB + kWSB;
#pragma unroll
    for (int kbl = 0; kbl < kKC; kbl++) {
      const int kb = st * kKC + kbl;
      uint32_t A[4][4], sa[4];
      if constexpr (KL) {  // warp rq: block rq >> 1, its tiles 4·(rq & 1) … + 3 at bytes 32·(rq & 1) + 4g … + 3
        const uint8_t* bw = sw + (rq >> 1) * 4096;
        const int u0 = kbl * 32 + 4 * t, bo = 32 * (rq & 1) + 4 * g;
        uint32_t V[4], U[4], X[4], Z[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
          V[j] = *reinterpret_cast<const uint32_t*>(bw + kuoff(u0 + j, bo)),
          U[j] = *reinterpret_cast<const uint32_t*>(bw + kuoff(u0 + 16 + j, bo));
        tr4(V, X), tr4(U, Z);
#pragma unroll
        for (int mt = 0; mt < 4; mt++) A[mt][0] = klo(X[mt]), A[mt][1] = khi(X[mt]), A[mt][2] = klo(Z[mt]), A[mt][3] = khi(Z[mt]);
      }
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        const int tl = 4 * rq + mt;
        if constexpr (!KL) {
          const uint2 w = *reinterpret_cast<const uint2*>(sw + ((tl * kKC + kbl) * 32 + lane) * 8);
          A[mt][0] = gk::e2m1x4_expand(w.x & 0xFFFF), A[mt][1] = gk::e2m1x4_expand(w.x >> 16);
          A[mt][2] = gk::e2m1x4_expand(w.y & 0xFFFF), A[mt][3] = gk::e2m1x4_expand(w.y >> 16);
        }
        if constexpr (CS)
          sa[mt] = cs_d(*reinterpret_cast<const uint32_t*>(sw + kWB + tl * 8 + kbl * 4), rho, bse[mt]);
        else
          sa[mt] = sw[kWB + (tl * kKC + kbl) * 16 + rho];
      }
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        if (nt < ntv) {
          const int q = 32 * ph + 8 * nt + g;
          const uint8_t* p = sx + q * kXS + kbl * 32 + 4 * t;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p), b1 = *reinterpret_cast<const uint32_t*>(p + 16);
          const uint32_t sb = sxs[q * SS + kb];
#pragma unroll
          for (int mt = 0; mt < 4; mt++)
            gk::mma_e2m1_e4m3(acc[mt][nt], A[mt][0], A[mt][1], A[mt][2], A[mt][3], b0, b1, sa[mt], sb);
        }
      }
    }
  }
  gk::cp_wait<0>();
  __syncthreads();
}

// up: grid (I / 256, tile bound), 256 threads, 2 CTAs an SM. CTA (by, tile): hidden rows [256·by, +256) of the tile's
// expert × its ≤ 64 pairs (latent rows gathered by prow) → h MXFP8: a warp's 4 weight tiles are two 32-groups (tiles
// 0–1, 2–3), each group's amax over its 32 rows of a pair in registers (rows g, g + 8 of two tiles, then the 8 lanes of
// that pair column) — the base's group, its max order-free; staged [pair][256 B] and stored in 16-B pieces.
template <class S, class Act, bool CS>
__global__ void __launch_bounds__(256, 2) k_up(const uint2* __restrict__ W, const uint8_t* __restrict__ WS,
                                               const uint8_t* __restrict__ zq, const uint8_t* __restrict__ zs,
                                               const int* __restrict__ cnt, const int* __restrict__ off,
                                               const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                               const int* __restrict__ prow, uint8_t* hq, uint8_t* hs) {
  if (blockIdx.y >= *ntiles) return;
  static_assert(S::I % 256 == 0 && S::kIs % 8 == 0, "256-row blocks; 8 h scales a block");
  extern __shared__ __align__(16) uint8_t smem[];
  const int2 tile = tiles[blockIdx.y];
  const int e = tile.x, q0 = tile.y, by = blockIdx.x;
  const int p0 = off[e], nq = min(kNP, cnt[e] - q0);
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(W + size_t(e) * S::kUpWords + size_t(16 * by) * S::kUpKB * 32);
  const uint8_t* wsbase = CS ? WS + size_t(e) * S::kUpCs + size_t(16 * by) * S::kUpCT
                             : WS + size_t(e) * S::kUpScales + size_t(16 * by) * S::kUpKB * 16;
  const int* pr = prow + p0 + q0;
  auto xrow = [&](int q) {
    const size_t r = size_t(pr[q]);
    return XRow{zq + r * S::L, zs + r * S::kLs};
  };
  float acc[4][4][4];
  tile_mma<S::kUpKB, S::kLs, S::kUpCT, CS>(smem, wbase, wsbase, xrow, nq, acc);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rq = warp >> 1, ph = warp & 1;
  const int ntv = min(4, max(0, (nq - 32 * ph + 7) / 8));
  uint8_t* shq = smem;               // [kNP][kHS]
  uint8_t* shs = smem + kNP * kHS;   // [kNP][8]
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    if (nt < ntv) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int q = 32 * ph + 8 * nt + 2 * t + i;
#pragma unroll
        for (int gr = 0; gr < 2; gr++) {  // the warp's group gr: tiles 2gr (rows g, g + 8), 2gr + 1 (16 + g, 24 + g)
          float h[4];
          h[0] = Act::f(acc[2 * gr][nt][i]);
          h[1] = Act::f(acc[2 * gr][nt][2 + i]);
          h[2] = Act::f(acc[2 * gr + 1][nt][i]);
          h[3] = Act::f(acc[2 * gr + 1][nt][2 + i]);
          float mx = fmaxf(fmaxf(fabsf(h[0]), fabsf(h[1])), fmaxf(fabsf(h[2]), fabsf(h[3])));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
          const uint32_t sf = fi_ue8m0(mx);
          const float inv = fi_inv(sf);
          uint8_t* d = shq + q * kHS + 64 * rq + 32 * gr;
          d[g] = uint8_t(fi_q(h[0], inv)), d[8 + g] = uint8_t(fi_q(h[1], inv));
          d[16 + g] = uint8_t(fi_q(h[2], inv)), d[24 + g] = uint8_t(fi_q(h[3], inv));
          if (g == 0) shs[q * 8 + 2 * rq + gr] = uint8_t(sf);
        }
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < kNP * 16; i += 256) {
    const int q = i >> 4, c = i & 15;
    if (q < nq)
      *reinterpret_cast<uint4*>(hq + size_t(p0 + q0 + q) * S::I + 256 * by + 16 * c) =
          *reinterpret_cast<const uint4*>(shq + q * kHS + 16 * c);
  }
  if (tid < nq)
    *reinterpret_cast<uint2*>(hs + size_t(p0 + q0 + tid) * S::kIs + 8 * by) = *reinterpret_cast<const uint2*>(shs + tid * 8);
}

// down: grid (L / 256, tile bound), 256 threads, 2 CTAs an SM. CTA (by, tile): latent rows [256·by, +256) × the tile's
// pairs (h rows p0 + q0 …) → y fp32, staged a warp's 16 pairs × 64 rows at a time and stored in 16-B pieces.
template <class S, bool CS, bool KL = false>
__global__ void __launch_bounds__(256, 2) k_down(const uint2* __restrict__ W, const uint8_t* __restrict__ WS,
                                                 const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
                                                 const int* __restrict__ cnt, const int* __restrict__ off,
                                                 const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                 float* y) {
  if (blockIdx.y >= *ntiles) return;
  static_assert(S::L % 256 == 0, "256-row blocks");
  extern __shared__ __align__(16) uint8_t smem[];
  const int2 tile = tiles[blockIdx.y];
  const int e = tile.x, q0 = tile.y, by = blockIdx.x;
  const int p0 = off[e], nq = min(kNP, cnt[e] - q0);
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(W + size_t(e) * S::kDnWords + size_t(16 * by) * S::kDnKB * 32);
  const uint8_t* wsbase = CS ? WS + size_t(e) * S::kDnCs + size_t(16 * by) * S::kDnCT
                             : WS + size_t(e) * S::kDnScales + size_t(16 * by) * S::kDnKB * 16;
  const size_t pb = size_t(p0 + q0);
  auto xrow = [&](int q) {
    return XRow{hq + (pb + q) * S::I, hs + (pb + q) * S::kIs};
  };
  float acc[4][4][4];
  tile_mma<S::kDnKB, S::kIs, S::kDnCT, CS, decltype(xrow), KL>(smem, wbase, wsbase, xrow, nq, acc);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
  const int rq = warp >> 1, ph = warp & 1, half = lane >> 4, c4 = lane & 15;
  float* ysw = reinterpret_cast<float*>(smem) + warp * 16 * kYS;
  const int col = 256 * by + 64 * rq;
#pragma unroll 1
  for (int hh = 0; hh < 2; hh++) {
    if (32 * ph + 16 * hh >= nq) break;  // warp-uniform
    __syncwarp();
#pragma unroll
    for (int n2 = 0; n2 < 2; n2++)
#pragma unroll
      for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int i = 0; i < 4; i++)  // (static acc indices: a dynamic one would put acc in local memory)
          ysw[(8 * n2 + 2 * tq + (i & 1)) * kYS + 16 * mt + g + (i < 2 ? 0 : 8)] = hh ? acc[mt][2 + n2][i] : acc[mt][n2][i];
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int jj = 2 * i + half, q = 32 * ph + 16 * hh + jj;
      if (q < nq)
        *reinterpret_cast<float4*>(y + (pb + q) * S::L + col + 4 * c4) =
            *reinterpret_cast<const float4*>(ysw + jj * kYS + 4 * c4);
    }
  }
}

// ---- down + combine (run_dn: see the head comment) ----------------------------------------------------------------------
template <class S>
struct DnScratch {  // device: pair → row·K + slot (pfl [P]), the rows' running sums (run [rows][L] fp32), the chain
                    // states (cst [rows][L/64]: 0 between calls — each chain's last application resets its word; the
                    // owner zeroes them once after allocating: cst_bytes from cst)
  int* pfl;
  float* run;
  uint32_t* cst;
  static size_t pfl_bytes(int r) { return (size_t(r) * S::K * 4 + 255) / 256 * 256; }
  static size_t run_bytes(int r) { return (size_t(r) * S::L * 4 + 255) / 256 * 256; }
  static size_t cst_bytes(int r) { return (size_t(r) * (S::L / 64) * 4 + 255) / 256 * 256; }
  static size_t bytes(int r) { return pfl_bytes(r) + run_bytes(r) + cst_bytes(r); }
  void carve(void* base, int rows) {
    auto* p = static_cast<uint8_t*>(base);
    pfl = reinterpret_cast<int*>(p);
    run = reinterpret_cast<float*>(p + pfl_bytes(rows));
    cst = reinterpret_cast<uint32_t*>(p + pfl_bytes(rows) + run_bytes(rows));
  }
};
// the base plan's records + the tile list + pair → row·K + slot
template <class S>
struct PlanOutD {
  int *cnt, *off, *act, *nact, *prow, *pidx, *pfl;
  int2* tiles;
  int* ntiles;
  __device__ void expert(int e, int c, int o, int nt, int on, int a) const {
    cnt[e] = c, off[e] = o;
    if (c > 0) act[a] = e;
    for (int j = 0; j < nt; j++) tiles[on + j] = make_int2(e, j * kNP);
  }
  __device__ void total(int, int nt, int used) const { *nact = used, *ntiles = nt; }
  __device__ void pair(int p, int i) const { prow[p] = i / S::K, pidx[i] = p, pfl[p] = i; }
};
template <class S>
void plan_d(const lata8::Scratch<S>& sc, const Scratch<S>& ps, const DnScratch<S>& ds, const int* ids, int M,
            cudaStream_t s) {
  const int P = M * S::K;
  const PlanOutD<S> o{sc.cnt, sc.off, sc.act, sc.nact, sc.prow, sc.pidx, ds.pfl, ps.tiles, ps.ntiles};
  if (P <= lata8::Scratch<S>::kPC1) {
    moe_common::plan_count<S::E, 1, false><<<1, 256, 0, s>>>(ids, P, sc.hist);
    moe_common::plan_place<S::E, kNP, 1, false><<<1, S::E, 0, s>>>(ids, P, sc.hist, o);
  } else {
    constexpr int PC = lata8::Scratch<S>::kPC;
    moe_common::plan_count<S::E, PC, false><<<PC, 256, 0, s>>>(ids, P, sc.hist);
    moe_common::plan_place<S::E, kNP, PC, false><<<PC, S::E, 0, s>>>(ids, P, sc.hist, o);
  }
}
__device__ __forceinline__ void put4(float* o, float4 a) { *reinterpret_cast<float4*>(o) = a; }
__device__ __forceinline__ void put4(bf16* o, float4 a) {
  *reinterpret_cast<uint2*>(o) = make_uint2(gk::pack_bf16x2(a.x, a.y), gk::pack_bf16x2(a.z, a.w));
}
template <class T>
__device__ __forceinline__ void put4(Ybf<T>* o, float4 a) { put4(reinterpret_cast<T*>(o), a); }
// chain16's policy (ERNIE P2704's): park fp32 = the base's y buffer, a row's slots = its routing slots (pidx → pair,
// w), out = the fp32 sum (bf16: rounded once, as put_out), no fence beyond the warp barriers
template <class S, class OutT>
struct DnChain {
  static constexpr bool kYB = IsYbf<OutT>::value;  // (chain16: y read as bf16, slot 0 multiplied — the official form)
  float* park;
  const int* pidx;
  const float* wts;
  OutT* out;
  int ld;
  __device__ __forceinline__ void park_put(int p, int c, float4 v) const {
    moe_common::stcg4(park + size_t(p) * S::L + c, v);
  }
  __device__ __forceinline__ float4 park_get(int p, int c) const { return moe_common::ldcg4(park + size_t(p) * S::L + c); }
  __device__ __forceinline__ void next(int row, int k, int& p, float& w) const {
    p = pidx[row * S::K + k], w = wts[row * S::K + k];
  }
  __device__ __forceinline__ void put(int row, int c, float4 y) const { put4(out + size_t(row) * ld + c, y); }
};
// down + combine: grid tiles × L/256 latent blocks (1-D), 256 threads, 2 CTAs an SM; CTA t → pass t / (tiles·BPP),
// inside it tile-major (the plan's tile order), BPP blocks of a tile adjacent (BPP = L/256: one pass, k_down's order).
// The tile as k_down (tile_mma), then a warp's 16 pairs × 64 rows staged at a time and applied to their rows' chains.
template <class S, int BPP, class OutT, bool CS, bool KL = false>
__global__ void __launch_bounds__(256, 2) k_down_cb(const uint2* __restrict__ W, const uint8_t* __restrict__ WS,
                                                    const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
                                                    const int* __restrict__ cnt, const int* __restrict__ off,
                                                    const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                    const int* __restrict__ pfl, const int* __restrict__ pidx,
                                                    const float* __restrict__ wts, float* run, float* park,
                                                    uint32_t* cst, OutT* out, int ld) {
  static_assert(S::L % 256 == 0 && (S::L / 256) % BPP == 0, "256-row blocks, whole passes");
  constexpr int NBY = S::L / 256, NSEG = S::L / 64;
  const int ntl = *ntiles, t = blockIdx.x;
  if (t >= ntl * NBY) return;
  extern __shared__ __align__(16) uint8_t smem[];
  const int per = ntl * BPP, pass = t / per, rr = t - pass * per;
  const int2 tile = tiles[rr / BPP];
  const int e = tile.x, q0 = tile.y, by = pass * BPP + rr % BPP;
  const int p0 = off[e], nq = min(kNP, cnt[e] - q0);
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(W + size_t(e) * S::kDnWords + size_t(16 * by) * S::kDnKB * 32);
  const uint8_t* wsbase = CS ? WS + size_t(e) * S::kDnCs + size_t(16 * by) * S::kDnCT
                             : WS + size_t(e) * S::kDnScales + size_t(16 * by) * S::kDnKB * 16;
  const size_t pb = size_t(p0 + q0);
  auto xrow = [&](int q) {
    return XRow{hq + (pb + q) * S::I, hs + (pb + q) * S::kIs};
  };
  float acc[4][4][4];
  tile_mma<S::kDnKB, S::kIs, S::kDnCT, CS, decltype(xrow), KL>(smem, wbase, wsbase, xrow, nq, acc);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
  const int rq = warp >> 1, ph = warp & 1;
  float* ysw = reinterpret_cast<float*>(smem) + warp * 16 * kYS;
  const int col = 256 * by + 64 * rq;
  const uint64_t pl = moe_common::pol_last();
#pragma unroll 1
  for (int hh = 0; hh < 2; hh++) {
    if (32 * ph + 16 * hh >= nq) break;  // warp-uniform
    __syncwarp();
#pragma unroll
    for (int n2 = 0; n2 < 2; n2++)
#pragma unroll
      for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int i = 0; i < 4; i++)  // (static acc indices: a dynamic one would put acc in local memory)
          ysw[(8 * n2 + 2 * tq + (i & 1)) * kYS + 16 * mt + g + (i < 2 ? 0 : 8)] = hh ? acc[mt][2 + n2][i] : acc[mt][n2][i];
    __syncwarp();
    // lane j < 16: pair j's chain (row, slot, weight, state)
    const int qj = 32 * ph + 16 * hh + lane;
    const bool valid = lane < 16 && qj < nq;
    int pj = 0, rowj = 0, kj = 0;
    float wj = 0.f;
    uint32_t* spj = cst;
    uint32_t sj = 0;
    if (valid) {
      pj = int(pb) + qj;
      const int fl = pfl[pj];
      rowj = fl / S::K, kj = fl - rowj * S::K, wj = wts[fl];
      spj = cst + size_t(rowj) * NSEG + 4 * by + rq;
      sj = moe_common::ld_acquire(spj);
    }
    moe_common::chain16<S::K, S::L, kYS, false>(DnChain<S, OutT>{park, pidx, wts, out, ld}, ysw, col, lane, valid, pj,
                                                rowj, kj, wj, spj, sj, run, pl);
  }
}

template <class S, class Act, bool CS>
void up(const Experts<S>& E, const lata8::Scratch<S>& sc, const Scratch<S>& ps, const uint8_t* zq, const uint8_t* zs,
        int bound, cudaStream_t s) {
  constexpr int sm = smem_bytes<S::kLs, CS>();
  static_assert(sm <= kSmemBlock, "GB10 shared memory");
  static bool attr = [] {
    cudaFuncSetAttribute(k_up<S, Act, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    return true;
  }();
  (void)attr;
  k_up<S, Act, CS><<<dim3(S::I / 256, bound), 256, sm, s>>>(E.up, CS ? E.upc : E.ups, zq, zs, sc.cnt, sc.off, ps.tiles,
                                                             ps.ntiles, sc.prow, sc.hq, sc.hs);
}
template <class S, bool CS, bool KL = false>
void down(const Experts<S>& E, const lata8::Scratch<S>& sc, const Scratch<S>& ps, int bound, cudaStream_t s) {
  constexpr int sm = smem_bytes<S::kIs, CS>();
  static_assert(sm <= kSmemBlock, "GB10 shared memory");
  static bool attr = [] {
    cudaFuncSetAttribute(k_down<S, CS, KL>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    return true;
  }();
  (void)attr;
  k_down<S, CS, KL><<<dim3(S::L / 256, bound), 256, sm, s>>>(E.dn, CS ? E.dnc : E.dns, sc.hq, sc.hs, sc.cnt, sc.off,
                                                             ps.tiles, ps.ntiles, sc.y);
}
// run's contract (the same outputs, bit for bit) on the prefill tiles: plan + tiles, up, down, the base's k_combine
template <class S, class Act, class OutT>
void run(const Experts<S>& E, const lata8::Scratch<S>& sc, const Scratch<S>& ps, const uint8_t* zq, const uint8_t* zs,
         const int* ids, const float* w, int M, OutT* out, int ld, cudaStream_t s) {
  if (M <= 0) return;
  plan<S>(sc, ps, ids, M, s);
  const int bound = int(Scratch<S>::bound(M));
  if (E.upc) up<S, Act, true>(E, sc, ps, zq, zs, bound, s);
  else up<S, Act, false>(E, sc, ps, zq, zs, bound, s);
  if (E.dk) {
    if (E.dnc) down<S, true, true>(E, sc, ps, bound, s);
    else down<S, false, true>(E, sc, ps, bound, s);
  } else {
    if (E.dnc) down<S, true>(E, sc, ps, bound, s);
    else down<S, false>(E, sc, ps, bound, s);
  }
  k_combine<S, OutT><<<M, 256, 0, s>>>(sc.y, sc.pidx, w, out, ld);
}
template <class S, int BPP, class OutT, bool CS, bool KL = false>
void down_cb(const Experts<S>& E, const lata8::Scratch<S>& sc, const Scratch<S>& ps, const DnScratch<S>& ds,
             const float* w, int bound, OutT* out, int ld, cudaStream_t s) {
  constexpr int sm = smem_bytes<S::kIs, CS>();
  static_assert(sm <= kSmemBlock, "GB10 shared memory");
  static bool attr = [] {
    cudaFuncSetAttribute(k_down_cb<S, BPP, OutT, CS, KL>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    return true;
  }();
  (void)attr;
  k_down_cb<S, BPP, OutT, CS, KL><<<bound * (S::L / 256), 256, sm, s>>>(E.dn, CS ? E.dnc : E.dns, sc.hq, sc.hs, sc.cnt,
                                                                    sc.off, ps.tiles, ps.ntiles, ds.pfl, sc.pidx, w,
                                                                    ds.run, sc.y, ds.cst, out, ld);
}
// run's contract (the same outputs, bit for bit) with the combine in the down tiles: plan + tiles + pair slots, up, down
// + combine (BPP latent blocks a pass; L/256: one pass). sc.y is the park buffer (not y after the call).
template <class S, class Act, class OutT, int BPP = S::L / 256>
void run_dn(const Experts<S>& E, const lata8::Scratch<S>& sc, const Scratch<S>& ps, const DnScratch<S>& ds,
            const uint8_t* zq, const uint8_t* zs, const int* ids, const float* w, int M, OutT* out, int ld,
            cudaStream_t s) {
  if (M <= 0) return;
  plan_d<S>(sc, ps, ds, ids, M, s);
  const int bound = int(Scratch<S>::bound(M));
  if (E.upc) up<S, Act, true>(E, sc, ps, zq, zs, bound, s);
  else up<S, Act, false>(E, sc, ps, zq, zs, bound, s);
  if (E.dk) {
    if (E.dnc) down_cb<S, BPP, OutT, true, true>(E, sc, ps, ds, w, bound, out, ld, s);
    else down_cb<S, BPP, OutT, false, true>(E, sc, ps, ds, w, bound, out, ld, s);
  } else {
    if (E.dnc) down_cb<S, BPP, OutT, true>(E, sc, ps, ds, w, bound, out, ld, s);
    else down_cb<S, BPP, OutT, false>(E, sc, ps, ds, w, bound, out, ld, s);
  }
}
}  // namespace pf

// ---- references (tests) ----------------------------------------------------------------------------------------------
// h of fp32 rows u [R][I] under Act → hq [R][I], hs [R][I/32] (unpadded): the up kernel's epilogue arithmetic on its
// own (a warp a 32-group)
template <class Act>
__global__ void k_ref_act_q(const float* __restrict__ u, int R, int I, uint8_t* hq, uint8_t* hs) {
  const int gidx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (gidx >= R * (I / 32)) return;
  const float h = Act::f(u[size_t(gidx) * 32 + lane]);
  const uint32_t sf = fi_ue8m0(gk::warp_max(fabsf(h)));
  hq[size_t(gidx) * 32 + lane] = uint8_t(fi_q(h, fi_inv(sf)));
  if (lane == 0) hs[gidx] = uint8_t(sf);
}
// Act::f elementwise (tests: the activation against an accurate one)
template <class Act>
__global__ void k_ref_act(const float* __restrict__ u, size_t n, float* h) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) h[i] = Act::f(u[i]);
}

}  // namespace PLUS_NS::expert::lata8
