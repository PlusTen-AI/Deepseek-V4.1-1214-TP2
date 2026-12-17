// pack_math.h — the arithmetic of engram_pack (engram.h) as host + device functions, so the kernel and the host
// checks (tests/engram/packcheck) run the same code. One k32 block of a looked-up row → the wkv activation's block,
// bitwise the official path (inference/model.py ParallelEngramEmbedding.forward, then linear() → kernel.py act_quant
// with fp8_block_size 32, scale_fmt "ue8m0"):
//   x_i = bf16(e4m3(w_i) · 2^(s − 127))                    (values.float() · scales.float() → .to(bfloat16))
//   amax = max(max_i |x_i|, 1e-4); t = amax · fl32(1/448)   (act_quant_kernel: T.max(amax, 1e-4), amax · fp8_max_inv)
//   e = the UE8M0 byte of 2^ceil(log2 t)                    (fast_round_scale: biased exponent + (mantissa ≠ 0))
//   q_i = e4m3_rn(clamp(x_i / 2^(e − 127), ±448))
// (x / 2^(e−127) is an exact power-of-two division; when the table's own block max sits in (224, 448] it returns the
// table bytes unchanged.)
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>

#ifdef __CUDACC__
#define EG_HD __host__ __device__ __forceinline__
#else
#define EG_HD inline
#endif

namespace PLUS_NS {
namespace engram {

EG_HD uint32_t f2u(float x) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(x);
#else
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
#endif
}
EG_HD float u2f(uint32_t u) {
#ifdef __CUDA_ARCH__
  return __uint_as_float(u);
#else
  float x;
  std::memcpy(&x, &u, 4);
  return x;
#endif
}

// e4m3 (fn: no inf, 0x7f / 0xff NaN) → float, exact
EG_HD float e4m3f(uint8_t b) {
  const uint32_t s = uint32_t(b >> 7) << 31, e = (b >> 3) & 15u, m = b & 7u;
  if (e == 15 && m == 7) return u2f(s | 0x7fc00000u);
  if (e == 0) return u2f(s | f2u(float(m) * 0.001953125f));  // m · 2^−9
  return u2f(s | ((e + 120u) << 23) | (m << 20));             // (1 + m/8) · 2^(e − 7)
}
// ue8m0 → 2^(s − 127) (s 0: 2^−127, a subnormal; 255: NaN)
EG_HD float e8m0f(uint8_t s) {
  if (s == 255) return u2f(0x7fc00000u);
  return u2f(s == 0 ? 0x00400000u : uint32_t(s) << 23);
}
// float → bf16 (round to nearest even) → float
EG_HD float bf16r(float x) {
  uint32_t u = f2u(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return u2f(u | 0x00400000u);  // NaN stays NaN
  u += 0x7fffu + ((u >> 16) & 1u);
  return u2f(u & 0xffff0000u);
}
// float → e4m3 byte, round to nearest even, saturating at ±448 (cvt.rn.satfinite.e4m3x2.f32's rule; NaN → 0x7f)
EG_HD uint8_t f2e4m3(float x) {
#ifdef __CUDA_ARCH__
  return uint8_t(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
#else
  const uint32_t u = f2u(x), sg = (u >> 24) & 0x80u, a = u & 0x7fffffffu;
  if (a > 0x7f800000u) return uint8_t(0x7f);
  const float av = u2f(a);
  if (av >= 464.f) return uint8_t(sg | 0x7e);  // ≥ the midpoint above 448 rounds to 448 (satfinite)
  const int E = int(a >> 23) - 127;
  if (E < -6) {  // subnormal e4m3: m · 2^−9, m = rne(a · 2^9) ∈ 0 … 8 (8 = the smallest normal, 0x08)
    const float m = std::nearbyint(av * 512.f);
    return uint8_t(sg | uint32_t(m));
  }
  uint32_t r = (a >> 20) & 7u;
  const uint32_t rem = a & 0xfffffu;
  if (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) r++;
  int e = E + 7;
  if (r == 8) r = 0, e++;
  uint32_t code = (uint32_t(e) << 3) | r;
  if (code > 0x7eu) code = 0x7eu;
  return uint8_t(sg | code);
#endif
}

// One k32 block: w32 the table row's 32 e4m3 bytes, s its ue8m0 scale → q32 the activation's bytes; returns its UE8M0
// scale byte.
EG_HD uint8_t pack_block(const uint8_t* w32, uint8_t s, uint8_t* q32) {
  const float sc = e8m0f(s);
  float x[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    x[i] = bf16r(e4m3f(w32[i]) * sc);
    amax = fmaxf(amax, fabsf(x[i]));
  }
  amax = fmaxf(amax, 1e-4f);
  const uint32_t t = f2u(amax * (1.0f / 448.0f));
  const uint32_t e = ((t >> 23) & 0xffu) + ((t & 0x7fffffu) != 0u);
  const float div = u2f(e << 23);  // 2^(e − 127); e ≥ 105 here (t ≥ 2.2e−7)
#pragma unroll
  for (int i = 0; i < 32; i++) q32[i] = f2e4m3(fminf(fmaxf(x[i] / div, -448.f), 448.f));
  return uint8_t(e);
}

}  // namespace engram
}  // namespace PLUS_NS
