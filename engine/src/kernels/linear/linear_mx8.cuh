// linear_mx8.cuh — the arithmetic of lin_forward_mx8 (linear.h; the GEMM in linear_mx8.cu): Meta muse-inference's
// nvfp4_mxfp8 (ExecuTorch @3c0b0e2a backends/cuda/triton/kernels/nvfp4_mxfp8.py, act_dtype "mxfp8": the SM120 route of
// the attention projections under --nvfp4-attn-act mxfp8_prefill) on an NVFP4 Lin in form 2 (lin_nvfp4_muse div),
// per (16-row tile, k32 block) of the weights and per (row, k32 block) of the activation. The GEMM and its test hooks
// (tests/bind/linmx8_k.cu) call these same functions, so the tests check the GEMM's own bytes. Header only; nothing
// here depends on M or on another row.
//
// Weights (nvfp4_mxfp8.py:191-229 _block_factors / _nvfp4_to_mxfp8, :394 the native cast; torch reference
// backends/cuda/nvfp4_tensor.py:195-224 nvfp4_to_mxfp8_weight_reference), per row and 32-k group (two 16-blocks b):
//   c_b = fl(e4m3_b / gs) (IEEE quotient: nvfp4_quantized_gemm.py:336 _block_factor),
//   e = ceil_log2(fl(fl(max|c_b| · 6) / 448)) in [−126, 127] (0 / subnormal → −126: nvfp4_mxfp8.py:87 _ceil_log2),
//   w8 = e4m3_rn_satfinite(fl(fl(bf16(fl(e2m1 · c_b)) · 2^(1−e)) · 0.5)), its ue8m0 byte e + 127.
// The same bits in our form: every e2m1 value is 2^j · m (m 1 or 1.5, j −1 … 2), and for gs in [2^-100, 2^100] every
// value above is a normal fp32 (c_b = 0 or ≥ 2^-109; c_b · 2^-e = 0 or in [2^-13, 75]), so the power-of-two factors
// are exact and commute with each rounding: w8 = e4m3(2^j · y_m), y_1 = bf16(c_b · 2^-e),
// y_1.5 = bf16(fl(1.5 · c_b · 2^-e)). So a 16-block's 8 magnitudes (codes 0 … 7: 0, y1/2, y1, y15, 2y1, 2y15, 4y1,
// 4y15) are converted once into an 8-byte table and its 16 codes pick from it by byte permutes, the e2m1 sign bit
// becoming the e4m3 sign (flipped by a negative scale byte, as fl(e2m1 · c) would be). c_b and 2^-e come from two
// 128-entry tables of the CTA (lut): c is monotone in the scale byte's magnitude, so max|c_b| is c of the larger
// magnitude byte. lin_forward_mx8 refuses gs outside the range (a checkpoint's gs = 2688 / amax is far inside it).
// Activations (nvfp4_mxfp8.py:117-122 _mxfp8_quantize — RCEIL; torch reference nvfp4_tensor.py:181-192), per row and
// 32-k group: amax = max|x| (NaN counts 0), e = ceil_log2(fl(amax / 448)) clamped as above, the element
// e4m3_rn_satfinite(fl(fl(x · 2^(1−e)) · 0.5)) = e4m3_rn_satfinite(fl(x · 2^-e)) (x bf16: x · 2^(1−e) is exact unless
// it is below 2^-126, where both forms give ±0; e = 127 only for an infinite amax: 2^-127 is then a subnormal factor —
// the build flushes no denormals), its ue8m0 byte e + 127.
//
// Operand order (gemm_prim.cuh's m16n8k32 layout, mma_mx): slots 4t … 4t+3 of lane (g, t) hold k 8t + 6, 4, 2, 0 and
// slots 16 + 4t … 16 + 4t + 3 hold k 8t + 7, 5, 3, 1 of the k32 block — the nibble order of the Lin's word (linear.cu
// nvfp4_upload: lane (g, t) of a (16-row tile, k32 block) holds rows g and g + 8 at k 8t … 8t+7, nibbles [k6 k4 k2 k0
// k7 k5 k3 k1] from the low end), so a lane's 8-byte NVFP4 word becomes its own 16-byte A fragment a0 a1 a2 a3 = row g
// low nibbles | row g+8 low | row g high | row g+8 high, and an activation row is written in that order (word t of a
// 32-byte row = k 8t + 6, 4, 2, 0, 7, 5, 3, 1), so a B fragment is one 8-byte load. One scale a k32 block on both
// sides: a block's products and scales are the same whatever the slot.
#pragma once
#include <cstdint>

#include "core/common.h"

// cvt.rn.satfinite.e4m3x2.f32 (d = 16 bits: a in the high byte, b in the low byte); a host build of this header
// (checks) defines its own
#ifndef PLUS_MX8_CVT2
#define PLUS_MX8_CVT2(d, a, b) asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(a), "f"(b))
#endif

namespace PLUS_NS {
namespace mx8 {

// e4m3_rn_satfinite of four fp32 values, byte i = v_i
__device__ __forceinline__ uint32_t e4m3x4(float v0, float v1, float v2, float v3) {
  unsigned short lo, hi;
  PLUS_MX8_CVT2(lo, v1, v0);
  PLUS_MX8_CVT2(hi, v3, v2);
  return uint32_t(lo) | uint32_t(hi) << 16;
}
// ceil(log2(r)) for r ≥ 0, clamped to [−126, 127]; r 0 or subnormal → −126; +inf → 127 (nvfp4_mxfp8.py:87 _ceil_log2)
__device__ __forceinline__ int ceil_log2(float r) {
  const uint32_t b = __float_as_uint(r);
  const int ex = int(b >> 23) & 255;
  const int e = ex == 0 ? -126 : ex - 127 + int((b & 0x7FFFFFu) != 0u);
  return e < -126 ? -126 : e > 127 ? 127 : e;
}
// 2^-e, exact: e ≤ 126 a normal fp32, e = 127 the subnormal 2^-127
__device__ __forceinline__ float pow2neg(int e) {
  return __uint_as_float(e <= 126 ? uint32_t(127 - e) << 23 : 0x00400000u);
}

// The CTA's tables from the global scale gs: ct[b] = c = fl(e4m3(b) / gs) of scale magnitude byte b < 128; qt[b] = 2^-e
// of a 32-k group whose larger magnitude byte is b (e = ceil_log2(fl(fl(c · 6) / 448))). Threads tid, tid + nth, …
__device__ __forceinline__ void lut(float gs, float* ct, float* qt, int tid, int nth) {
  for (int b = tid; b < 128; b += nth) {
    const float c = __fdiv_rn(e4m3_to_float(uint8_t(b)), gs);
    ct[b] = c;
    qt[b] = pow2neg(ceil_log2(__fdiv_rn(__fmul_rn(c, 6.f), 448.f)));
  }
}

// A row's 16-block: the e4m3 bytes of its codes' magnitudes 0 … 7 (t0 bytes 0 … 3, t1 bytes 4 … 7), the sign bytes'
// permute source (byte 0 for a positive code, byte 1 for a negative one) and the group's ue8m0 byte
struct Row {
  uint32_t t0, t1, sg, eb;
};
// own: the row's scale byte of this 16-block; oth: of the other 16-block of the 32-k group
__device__ __forceinline__ Row row(uint32_t own, uint32_t oth, const float* ct, const float* qt) {
  const uint32_t mo = own & 0x7Fu, mx = oth & 0x7Fu;
  const float q = qt[mo > mx ? mo : mx];
  const float c1 = __fmul_rn(ct[mo], q);  // c · 2^-e (exact)
  const __nv_bfloat162 b = __floats2bfloat162_rn(c1, __fmul_rn(1.5f, c1));
  const uint32_t u = *reinterpret_cast<const uint32_t*>(&b);
  const float y1 = __uint_as_float(u << 16), y15 = __uint_as_float(u & 0xFFFF0000u);  // bf16(c1), bf16(fl(1.5 · c1))
  Row r;
  r.t0 = e4m3x4(0.f, __fmul_rn(0.5f, y1), y1, y15);
  r.t1 = e4m3x4(__fmul_rn(2.f, y1), __fmul_rn(2.f, y15), __fmul_rn(4.f, y1), __fmul_rn(4.f, y15));
  r.sg = own & 0x80u ? 0x00000080u : 0x00008000u;
  r.eb = 254u - (__float_as_uint(q) >> 23);  // e + 127 (q = 2^-e; e = 127: the subnormal, exponent bits 0)
  return r;
}
// A word of 8 codes (nibble i = code i) → its e4m3 bytes: lo = codes 0 … 3, hi = codes 4 … 7 (byte i ↔ nibble i).
// Selectors keep bit 3 of each nibble clear (no sign-replicate mode); a permute reads the selector's low 16 bits.
__device__ __forceinline__ void word(uint32_t w, const Row& r, uint32_t& lo, uint32_t& hi) {
  const uint32_t m = w & 0x77777777u, s = (w >> 3) & 0x11111111u;
  lo = __byte_perm(r.t0, r.t1, m & 0xFFFFu) | __byte_perm(r.sg, 0u, s & 0xFFFFu);
  hi = __byte_perm(r.t0, r.t1, m >> 16) | __byte_perm(r.sg, 0u, s >> 16);
}

// Weight item it (0 … 15) of a (16-row tile, k32 block) in the Lin's layout: rows g = it >> 1 and g + 8, 16-block
// j = it & 1 — the words of lanes 4g + 2j and 4g + 2j + 1 (16 bytes at 16 · it). w: the tile's 256 code bytes, s: its
// 32 scale bytes (16-block j at 16 j: byte 2g row g, 2g + 1 row g + 8), a: its 512-byte A-fragment block (lane L's
// a0 a1 a2 a3 at 16 L), sa: its 16 ue8m0 bytes (row r at r; item j = 0 writes row g, j = 1 row g + 8).
__device__ __forceinline__ void wcvt(const uint8_t* w, const uint8_t* s, uint8_t* a, uint8_t* sa, int it,
                                     const float* ct, const float* qt) {
  const int g = it >> 1, j = it & 1;
  const uint4 q = *reinterpret_cast<const uint4*>(w + 16 * it);  // x, y: lane 4g+2j rows g, g+8; z, w: lane 4g+2j+1
  const uint32_t so = *reinterpret_cast<const uint16_t*>(s + 16 * j + 2 * g);
  const uint32_t sx = *reinterpret_cast<const uint16_t*>(s + 16 * (j ^ 1) + 2 * g);
  const Row r0 = row(so & 0xFFu, sx & 0xFFu, ct, qt), r1 = row(so >> 8, sx >> 8, ct, qt);
  uint4 f0, f1;
  word(q.x, r0, f0.x, f0.z);
  word(q.y, r1, f0.y, f0.w);
  word(q.z, r0, f1.x, f1.z);
  word(q.w, r1, f1.y, f1.w);
  *reinterpret_cast<uint4*>(a + 32 * it) = f0;
  *reinterpret_cast<uint4*>(a + 32 * it + 16) = f1;
  sa[g + 8 * j] = uint8_t(j ? r1.eb : r0.eb);
}

// Activation item i of a k32 block of rows: row r = i >> 1, words h = i & 1 and h + 2 (k 8h … 8h+7, 8h+16 … 8h+23).
// x: the block's rows as staged (64 B a row of 32 bf16, 16-B chunk c at (c ^ (r & 2)) · 16); q: e4m3 rows of 32 B (word
// c at (c ^ ((r >> 1) & 2)) · 8); sb: ue8m0 a row. xload: the item's 16 values and their amax; xput: with the row's
// amax (both items'), the item's words (and, item h = 0, the row's scale byte).
__device__ __forceinline__ float xload(const uint8_t* x, int i, float (&v)[16]) {
  const int r = i >> 1, h = i & 1, sx = r & 2;
  const uint4 u0 = *reinterpret_cast<const uint4*>(x + r * 64 + ((h ^ sx) << 4));
  const uint4 u1 = *reinterpret_cast<const uint4*>(x + r * 64 + (((h + 2) ^ sx) << 4));
  const uint32_t uw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  float am = 0.f;
#pragma unroll
  for (int p = 0; p < 8; p++) {
    v[2 * p] = __uint_as_float(uw[p] << 16), v[2 * p + 1] = __uint_as_float(uw[p] & 0xFFFF0000u);
    am = fmaxf(am, fmaxf(fabsf(v[2 * p]), fabsf(v[2 * p + 1])));  // (fmaxf drops a NaN operand: NaN counts 0)
  }
  return am;
}
__device__ __forceinline__ void xput(const float (&v)[16], float amax, uint8_t* q, uint8_t* sb, int i) {
  const int r = i >> 1, h = i & 1, sq = (r >> 1) & 2;
  const int e = ceil_log2(__fdiv_rn(amax, 448.f));
  const float m = pow2neg(e);
  uint2 o[2];
#pragma unroll
  for (int c = 0; c < 2; c++) {
    const float* p = v + 8 * c;
    o[c].x = e4m3x4(__fmul_rn(p[6], m), __fmul_rn(p[4], m), __fmul_rn(p[2], m), __fmul_rn(p[0], m));
    o[c].y = e4m3x4(__fmul_rn(p[7], m), __fmul_rn(p[5], m), __fmul_rn(p[3], m), __fmul_rn(p[1], m));
  }
  *reinterpret_cast<uint2*>(q + r * 32 + ((h ^ sq) << 3)) = o[0];
  *reinterpret_cast<uint2*>(q + r * 32 + (((h + 2) ^ sq) << 3)) = o[1];
  if (h == 0) sb[r] = uint8_t(e + 127);
}
// both: items 2r and 2r + 1 on adjacent lanes of one warp (every lane calls it)
__device__ __forceinline__ void xcvt(const uint8_t* x, uint8_t* q, uint8_t* sb, int i) {
  float v[16];
  float am = xload(x, i, v);
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  xput(v, am, q, sb, i);
}

}  // namespace mx8
}  // namespace PLUS_NS
