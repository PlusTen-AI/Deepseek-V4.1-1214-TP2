// dev.cuh — device helpers of the GQA attention library (kernels/gqa): ex2, packed loads, the transposed ldmatrix, the
// e4m3 ↔ bf16 conversions of an FP8 KV row, the Hadamard-rotated INT4 KV format (store, read-back, the rotation of
// a warp's vector / of an MMA accumulator) and the NVFP4 KV format (store, exact read-back; Muse Glimmer's global
// layers). Ergo and Inkling-2-Small's attention (models/*/kernels/attn) and the core skeleton (core.cuh) use them; none
// rounds anything beyond what its name says. Moved here from the two engines' attn.cu (12-14 C1), the code unchanged.
//
// INT4 KV (a head vector of 128 dims; Inkling's full layers, attn.h "INT4"): H = the 128-point Sylvester Hadamard / √128,
// applied as the butterfly stages of index bits 0 … 6 in that order ((a, b) → (a + b, a − b), fp32, each rounded), then
// × fp32(128^-½). y = H·x; groups of 32 along the 128: scale = fp16_rn(amax ⊘ 7), code = clamp(rint(y ⊘ scale), −7, 7)
// (0 when scale = 0), nibble = code + 8 (byte b of a head's 64 B: dims 2b low, 2b + 1 high); read back as
// bf16_rn(code · scale) (the fp32 product is exact).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "core/common.h"
#include "kernels/gemm/gemm_prim.cuh"

namespace PLUS_NS {
namespace gqa {

constexpr float kC1 = float(0.08838834764831845 * 1.4426950408889634);  // fp32(128^-½ · log2 e): the score scale
constexpr float kL2E = 1.4426950408889634f;                              // log2 e (a bias in the log2 domain)

__device__ __forceinline__ float ex2a(float x) {  // ex2.approx.ftz
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void l2pf(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void ld4(const bf16* p, float v[4]) {  // four bf16 (8 B) → fp32
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  v[0] = gk::bf16_lo(u.x), v[1] = gk::bf16_hi(u.x), v[2] = gk::bf16_lo(u.y), v[3] = gk::bf16_hi(u.y);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(s));
}
// four e4m3 (bytes 0…3) → bf16 pairs (exact)
__device__ __forceinline__ uint2 fp8x4_bf16(uint32_t w) {
  uint32_t h0, h1;
  asm("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
      : "=r"(h0), "=r"(h1)
      : "r"(w));
  const float2 a = __half22float2(*reinterpret_cast<__half2*>(&h0));
  const float2 b = __half22float2(*reinterpret_cast<__half2*>(&h1));
  return make_uint2(gk::pack_bf16x2(a.x, a.y), gk::pack_bf16x2(b.x, b.y));
}
// four fp32 → e4m3 RNE saturating, byte i = value i
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

// ---- INT4 KV (above) ------------------------------------------------------------------------------------------------
constexpr int kI4Codes = 64;  // bytes of a head vector's codes (128 nibbles); a row: K codes [KvH] ‖ V codes [KvH] ‖ the
                              // scales [KvH][K 4 ‖ V 4 fp16] (16 B a KV head) at 2·KvH·kI4Codes
constexpr float kHs = 0.08838834764831845f;  // fp32(128^-½)
__device__ __forceinline__ void bfly(float& a, float& b) {
  const float x = __fadd_rn(a, b), y = __fsub_rn(a, b);
  a = x, b = y;
}
// a warp's 128-vector, lane holding dims 4·lane + i: index bits 0, 1 in the lane, bits 2 … 6 across lanes (xor 1 … 16)
__device__ __forceinline__ void had_lane(float y[4], int lane) {
  bfly(y[0], y[1]), bfly(y[2], y[3]);
  bfly(y[0], y[2]), bfly(y[1], y[3]);
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p = __shfl_xor_sync(0xffffffffu, y[i], m);
      y[i] = (lane & m) ? __fsub_rn(p, y[i]) : __fadd_rn(y[i], p);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(y[i], kHs);
}
// the MMA accumulator rows of a warp (O[dt][2·hr + e] = dim 8·dt + 2·t4 + e of row hr): bit 0 = e, bits 1, 2 = t4
// (xor 1, 2 within the quad), bits 3 … 6 = dt; every lane must call it (the quad shuffles)
__device__ __forceinline__ void had_frag(float O[16][4], int t4) {
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) bfly(O[dt][0], O[dt][1]), bfly(O[dt][2], O[dt][3]);
#pragma unroll
  for (int m = 1; m <= 2; m <<= 1) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float p = __shfl_xor_sync(0xffffffffu, O[dt][j], m);
        O[dt][j] = (t4 & m) ? __fsub_rn(p, O[dt][j]) : __fadd_rn(O[dt][j], p);
      }
    }
  }
#pragma unroll
  for (int hb = 1; hb < 16; hb <<= 1) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      if (dt & hb) continue;
#pragma unroll
      for (int j = 0; j < 4; ++j) bfly(O[dt][j], O[dt + hb][j]);
    }
  }
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) O[dt][j] = __fmul_rn(O[dt][j], kHs);
  }
}
// a warp's head vector y (lane: dims 4·lane + i, fp32) → H·y as INT4: the lane's 4 nibbles (dims 4·lane …, 16 bits) and
// its group's fp16 scale (group = lane / 8)
__device__ __forceinline__ uint32_t kv4_pack(float y[4], int lane, __half& sh) {
  had_lane(y, lane);
  float am = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  sh = __float2half_rn(__fdiv_rn(am, 7.f));
  const float sc = __half2float(sh);
  uint32_t nib = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float c = sc > 0.f ? fminf(fmaxf(rintf(__fdiv_rn(y[i], sc)), -7.f), 7.f) : 0.f;
    nib |= uint32_t(int(c) + 8) << (4 * i);
  }
  return nib;
}
// 8 nibbles (dims 8·i … of a group, low nibble first) × the group's scale → 8 bf16 (bf16_rn of the exact fp32 product)
__device__ __forceinline__ uint4 kv4_word(uint32_t w, float sc) {
  float f[8];
#pragma unroll
  for (int n = 0; n < 8; ++n)
    f[n] = __fmul_rn(__uint_as_float(0x4B000000u | ((w >> (4 * n)) & 15u)) - 8388616.f, sc);  // (2^23 + u) − (2^23 + 8)
  return make_uint4(gk::pack_bf16x2(f[0], f[1]), gk::pack_bf16x2(f[2], f[3]), gk::pack_bf16x2(f[4], f[5]),
                    gk::pack_bf16x2(f[6], f[7]));
}
// one 32-dim group (16 B of codes, its scale) → the four 16-B chunks 4·grp … of a bf16 row (the tiles' swizzle)
__device__ __forceinline__ void kv4_group(const uint4 c, float sc, uint8_t* row, int grp, int key) {
  const uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) *reinterpret_cast<uint4*>(row + (((4 * grp + i) ^ (key & 7)) << 4)) = kv4_word(w[i], sc);
}

// ---- NVFP4 KV (kFmtNvfp4) -------------------------------------------------------------------------------------------
// muse-inference's NVFP4 KV cache (ExecuTorch backends/cuda/triton/kernels/nvfp4_kv.py @3c0b0e2a: 1-60 the format,
// 320-345 _quantize_row_store, 172-230 the exact read-back; nvfp4_quantized_gemm.py:197-232 _nvfp4_block_scale at the
// unit global scale): a head vector of 128 in 8 blocks of 16, per block
//   s = e4m3_rn(min(max(fl(amax · fp32(1/6)), 0), 448)),  r = s > 0 ? fl(1 ⊘ s) : 0 (IEEE),
//   code = e2m1_rn(fl(x · r)) (cvt.rn.satfinite: ±6 saturating, the sign from the sign bit — a negative that rounds to
//   zero is code 8, −0), +0 codes where s = 0;
// read back as e2m1 · e4m3 (≤ 6 significant bits, magnitudes 2^-10 … 2688: exact in f16 and in bf16 — muse's
// cvt.rn.f16x2.e2m1x2 · mul.rn.f16x2, then bf16).
// A row: INT4's record geometry — K codes [KvH][64] ‖ V codes [KvH][64] ‖ the scales [KvH][K 8 ‖ V 8] (16 B a KV head)
// at 2·KvH·kI4Codes; byte b of a head's codes = dims 2b (low nibble), 2b + 1 (high) in the row's dim order. Blocks: V
// (and K when KH is false) dims 16b … 16b + 15; KH (the policy's kNv4KHalves): K rows held in NEOX halves whose model
// forms the blocks in the interleaved order (its dims 2i, 2i + 1 = dims i, 64 + i here) — block b = dims 8b … 8b + 7
// and 64 + 8b … 64 + 8b + 7 (Muse Glimmer: muse-inference interleaves every layer's q / k rows at conversion,
// examples/models/muse-glimmer/loaders/convert_hf_checkpoint.py:69, 296-298, 519-525, and quantizes K in that order).
// A 16-B code group grp (dims 32·grp … 32·grp + 31: chunks 4·grp + i, i < 4) reads one 4-byte scale word of the KV
// head's 16-B scale piece: nv4_sword its byte offset, nv4_sbyte chunk i's byte in it.
constexpr float kNv4Sixth = 1.0f / 6.0f;  // fp32(1/6) (muse's _SIXTH 0.1666666716337204)
template <bool KH>
__host__ __device__ __forceinline__ int nv4_sword(int isv, int grp) {
  return isv ? 8 + 4 * (grp >> 1) : KH ? 4 * (grp & 1) : 4 * (grp >> 1);
}
template <bool KH>
__host__ __device__ __forceinline__ int nv4_sbyte(int isv, int grp, int i) {
  return KH && !isv ? i : 2 * (grp & 1) + (i >> 1);
}
// a warp's head vector (lane: dims 4·lane + i, i < 4, the bf16 values in fp32) → this lane's 16 bits of codes (byte 0:
// dims 4·lane, + 1; byte 1: + 2, + 3) and its block's scale byte (KH: block (lane & 15) >> 1 — lanes l, l ^ 1, l ^ 16,
// l ^ 17; else block lane >> 2 — lanes l … l ^ 3); every lane must call it (the block max's shuffles)
template <bool KH>
__device__ __forceinline__ uint32_t nv4_pack(const float x[4], int lane, uint32_t& sbyte) {
  float am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, KH ? 16 : 2));
  const float raw = fminf(fmaxf(__fmul_rn(am, kNv4Sixth), 0.f), 448.f);
  const uint32_t b = __nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8_e4m3 f;
  f.__x = uint8_t(b);
  const float s = float(f);
  const float r = s > 0.f ? __fdiv_rn(1.f, s) : 0.f;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = s > 0.f ? __fmul_rn(x[i], r) : 0.f;  // (+0 codes where s = 0)
  uint16_t c01, c23;
  asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }" : "=h"(c01) : "f"(v[0]), "f"(v[1]));
  asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }" : "=h"(c23) : "f"(v[2]), "f"(v[3]));
  sbyte = b;
  return (uint32_t(c01) & 0xFFu) | (uint32_t(c23) & 0xFFu) << 8;
}
// one code byte (two e2m1, the low nibble first) × an f16 scale held twice → bf16x2 (exact)
__device__ __forceinline__ uint32_t nv4_bf2(uint32_t byte, uint32_t sd) {
  uint32_t h;
  asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(h) : "r"(byte & 0xFFu));
  asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h) : "r"(sd));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  return gk::pack_bf16x2(f.x, f.y);
}
// one code group (16 B: dims 32·grp …) of a K (isv 0) or V (1) head and its scale word → the four 16-B chunks 4·grp …
// of a bf16 row (the tiles' swizzle)
template <bool KH>
__device__ __forceinline__ void nv4_group(const uint4 c, uint32_t sw, uint8_t* row, int isv, int grp, int key) {
  uint32_t h01, h23;  // the word's scales as f16 pairs (bytes 0, 1 | 2, 3)
  asm("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
      : "=r"(h01), "=r"(h23)
      : "r"(sw));
  const uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int sb = nv4_sbyte<KH>(isv, grp, i);
    const uint32_t sd = __byte_perm(sb < 2 ? h01 : h23, 0, (sb & 1) ? 0x3232 : 0x1010);  // that scale's f16 twice
    *reinterpret_cast<uint4*>(row + (((4 * grp + i) ^ (key & 7)) << 4)) =
        make_uint4(nv4_bf2(w[i], sd), nv4_bf2(w[i] >> 8, sd), nv4_bf2(w[i] >> 16, sd), nv4_bf2(w[i] >> 24, sd));
  }
}

}  // namespace gqa
}  // namespace PLUS_NS
