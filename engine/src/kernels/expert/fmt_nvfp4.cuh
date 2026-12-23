// fmt_nvfp4.cuh — expert GEMM library, format policy NVFP4 W4A16 (e2m1 · e4m3 per 16 k · fp32 global): the weights
// dequantized exactly to bf16 for mma.m16n8k16, the global scale on the fp32 sum. Header-only (expert.h).
//
// A fragment word: the 8 e2m1 codes of a lane (r = lane / 4, q = lane % 4) at one 16-k step, nibbles from the low end
// [a6, a4, a2, a0, a7, a5, a3, a1] with a0,a1 = (row r, k 2q, 2q+1), a2,a3 = (r+8, 2q…), a4,a5 = (r, 2q+8…),
// a6,a7 = (r+8, 2q+8…) — so a shift + mask puts code (s, e1 e0, m) in a bf16's sign / low exponent / top mantissa bits
// = e2m1 · 2^-126 exactly (pack_word, dq_fp4). Times a bf16 scale broadcast s · 2^c: A = e2m1 · s · 2^(c − 126), ≤ 6
// significant bits, exact. Two scale forms:
//   sc_fp4   e4m3 bytes shifted into a bf16 exponent: s · 2^118 (normal scales only: a subnormal byte 0000 0mmm reads
//            as 2^-7 · (1 + m/8) instead of m · 2^-9; zero scales replaced at load — the group's codes zeroed, the
//            product is zero either way), A = e2m1 · s · 2^-8 (Qwen experts — their stored scales, unchanged here)
//   sc_fp4_cvt  the same broadcasts by cvt.rn.bf16x2.e4m3x2 (exact for every byte: subnormal and zero too) × 2^118
//            (exact): sc_fp4's bits for every normal scale; kernels/linear's NVFP4 copies (drafter / draft lm_head)
//   dq_pair  cvt.rn.bf16x2.e4m3x2 (exact, subnormal and zero scales included) × 2^119 (exact), A = e2m1 · s · 2^-7; the
//            fp32 sum then carries 2^-7, so the global scale is applied as acc · (g · kLift) (b12x native_nvfp4_scales)
//   sc_fp4_mu + dq_fp4_mu  Meta muse-inference's 16-bit decode (kernels/linear forms 1 / 2): A = bf16(fl(e2m1 · c)) with
//            the global scale inside c (fp32 per block), the sums not scaled — rounded operands, not the exact ones
//
// Pair layout (Pairs<H, I>, packed at load by k_pack): a "pair" = two 16-row tiles T0, T1 one warp computes together
//   gate/up pair i (I/16 an expert): T0 = gate rows 16i … 16i+15, T1 = up rows 16i … (h = SwiGLU of the pair in registers)
//   down pair j (H/32 an expert):    T0 = output rows 32j …, T1 = 32j + 16 …
// over K in super-chunks of 8 k-steps (128 k), 2304 B each, a pair's super-chunks contiguous:
//   [g = 0 … 3][lane 0 … 31] uint4 = {T0 word ks 2g, T1 word ks 2g, T0 word ks 2g+1, T1 word ks 2g+1}   2048 B
//   [r = 0 … 7][32 B]: byte 8g + 4h + 2t + i = e4m3 scale of tile Tt, row r + 8i, k-step 2g + h        256 B
// Requests: a warp's weight load = 512 B (16 B a lane); the scale block is in lane order (lane 4r + g's 8 B = row r,
// chunk g): one 256-B request, the other chunks' words by shuffle. Expert block: gate/up pairs, then down pairs.
#pragma once
#include <cstring>

#include "core/common.h"
#include "kernels/expert/expert.h"

namespace PLUS_NS::expert::nvfp4 {

constexpr int kSuperK = 8;      // k-steps (16 k) a super-chunk
constexpr int kSuperB = 2304;   // bytes a super-chunk (pair)
constexpr float kLift = 128.f;  // 2^(126 - 119): dq_pair's global scale factor companion

template <int H, int I>  // expert hidden (gate/up K, down N) and intermediate (gate/up rows, down K) on this rank
struct Pairs {
  static constexpr int kH = H, kI = I, kSuperB = nvfp4::kSuperB;
  static constexpr int kUpSC = H / 16 / kSuperK;  // super-chunks a gate/up pair
  static constexpr int kDnSC = I / 16 / kSuperK;  // a down pair
  static constexpr int kUpPairs = I / 16;
  static constexpr int kDnPairs = H / 32;
  static constexpr int kUpPairB = kUpSC * kSuperB;
  static constexpr int kDnPairB = kDnSC * kSuperB;
  static constexpr size_t kUpBytes = size_t(kUpPairs) * kUpPairB;
  static constexpr size_t kDnBytes = size_t(kDnPairs) * kDnPairB;
  static constexpr size_t kExpertBytes = kUpBytes + kDnBytes;
  static_assert(H % 128 == 0 && I % 128 == 0 && kUpSC % 2 == 0 && kDnSC % 2 == 0, "two super-chunks in flight");
};

// ---- device: dequant ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {  // bf16x2 multiply, subnormals kept
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// e4m3 scales of rows r / r+8 (low 16 bits) → bf16x2 broadcasts of s·2^118 (normal scales)
__device__ __forceinline__ void sc_fp4(uint32_t two, uint32_t& lo, uint32_t& hi) {
  const uint32_t bits = (__byte_perm(two, 0, 0x4140) << 4) + 0x77007700u;
  lo = __byte_perm(bits, 0, 0x1010);
  hi = __byte_perm(bits, 0, 0x3232);
}
// the same broadcasts for every e4m3 byte (subnormal: m · 2^-9 · 2^118 = m · 2^109, a normal bf16; zero: 0): cvt is
// exact and × 2^118 (0x7A80) is exact, so a normal scale gives sc_fp4's bits
__device__ __forceinline__ void sc_fp4_cvt(uint32_t two, uint32_t& lo, uint32_t& hi) {
  uint32_t b;
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %1; cvt.rn.bf16x2.e4m3x2 %0, l; }" : "=r"(b) : "r"(two));
  b = hmul2(b, 0x7A807A80u);
  lo = __byte_perm(b, 0, 0x1010);
  hi = __byte_perm(b, 0, 0x3232);
}
// a lane's word (8 e2m1 codes) and its rows' scale broadcasts → A fragment (bf16x2 × 4) = e2m1 · 2^-126 × scale
__device__ __forceinline__ void dq_fp4(uint32_t q, uint32_t lo, uint32_t hi, uint32_t a[4]) {
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t w = q << (4 * j);
    a[j] = hmul2((w & 0x80008000u) | ((w & 0x70007000u) >> 6), (j & 1) ? hi : lo);
  }
}
// ---- device: Meta muse-inference's 16-bit decode (kernels/linear NVFP4 forms 1 / 2, lin_nvfp4_muse) ---------------------
// muse's W4A16 weights (executorch backends/cuda/triton/kernels nvfp4_quantized_gemm.py:336-385 _block_factor /
// _decode_pair, nvfp4_small_m_gemm.py:20-45, 360-382 _decode_permute_scaled): w = bf16(fl(e2m1 · c)), c the fp32 factor of
// the 16-block (sc_fp4_mu), the sums not scaled afterwards. muse's own small-M form, used here: per block B1 = bf16(c) and
// B15 = bf16(fl(1.5 · c)); a code is a signed power of two P (0, 0.5, 1, 1, 2, 2, 4, 4 for magnitudes 0 … 7) times B15
// (codes 1.5, 3, 6) or B1 (the rest) — 0, B1 / 2, B1, B15, 2·B1, 2·B15, 4·B1, 4·B15: exact products while they stay
// in BF16's normal range (lin_nvfp4_muse's scale range keeps them there), each the once-rounded e2m1 · c
// (fl(3c) = 2·fl(1.5c), fl(c / 2) = c / 2 exactly).
// prmt in sign mode (selector nibbles with bit 3 set): byte i = the msb of the selected byte, replicated
template <uint32_t SEL>
__device__ __forceinline__ uint32_t prmt_sign(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "n"(SEL));
  return d;
}
__device__ __forceinline__ uint32_t e4m3x2_bf16x2(uint32_t two) {  // low 16 bits: 2 e4m3 bytes → bf16x2, exact
  uint32_t b;
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %1; cvt.rn.bf16x2.e4m3x2 %0, l; }" : "=r"(b) : "r"(two));
  return b;
}
__device__ __forceinline__ uint32_t pk_bf16x2(float lo, float hi) {  // RN, subnormals kept
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
// a block's fp32 factor from its e4m3 value s: c = fl(s · mr) (mg = 0: form 1, mr = the multiplier) or the IEEE
// quotient s / mg (form 2: mr = RN(1 / mg)) by Markstein's correction of q = fl(s · mr) — muse's _block_factor DIV_PTS
// (equal to the quotient for every e4m3 s and every divisor whose quotients and residuals stay normal: lin_nvfp4_muse's
// range; checked exhaustively over the significands)
__device__ __forceinline__ float mu_factor(float s, float mr, float mg) {
  const float q = __fmul_rn(s, mr);
  return mg != 0.f ? __fmaf_rn(__fmaf_rn(-q, mg, s), mr, q) : q;
}
// e4m3 scales of rows r / r+8 (low 16 bits, as sc_fp4) → bf16x2 broadcasts of B1 (b1lo row r, b1hi row r+8) and B15
__device__ __forceinline__ void sc_fp4_mu(uint32_t two, float mr, float mg, uint32_t& b1lo, uint32_t& b1hi, uint32_t& b15lo,
                                          uint32_t& b15hi) {
  const uint32_t b = e4m3x2_bf16x2(two);
  const float c0 = mu_factor(__uint_as_float(b << 16), mr, mg), c1 = mu_factor(__uint_as_float(b & 0xffff0000u), mr, mg);
  const float d0 = __fmul_rn(c0, 1.5f), d1 = __fmul_rn(c1, 1.5f);
  b1lo = pk_bf16x2(c0, c0), b1hi = pk_bf16x2(c1, c1), b15lo = pk_bf16x2(d0, d0), b15hi = pk_bf16x2(d1, d1);
}
// a lane's word (8 e2m1 codes, nibbles from the low end [k6,k4,k2,k0,k7,k5,k3,k1], all of one row and 16-block) and its
// row's broadcasts s1 (B1) / s15 (B15) → dq_fp4's words 2H, 2H + 1: H = 0 (k0,k1), (k2,k3); H = 1 (k4,k5), (k6,k7).
// The magnitudes of the half's 4 nibble pairs index byte tables (prmt): P's high and low bytes and the B15 mask; the
// sign bits are copied into the high bytes (prmt sign mode); the bytes are interleaved into the two words.
template <int H>
__device__ __forceinline__ void dq_fp4_mu2(uint32_t q, uint32_t s1, uint32_t s15, uint32_t& w0, uint32_t& w1) {
  // nibbles (low end first) H 0: [k2 k0 k3 k1] (q's bytes 1, 3), H 1: [k6 k4 k7 k5] (bytes 0, 2), sign bits cleared
  const uint32_t x = __byte_perm(q & 0x77777777u, 0u, H ? 0x0020 : 0x0031);
  const uint32_t sg = prmt_sign<H ? 0xEAC8u : 0xFBD9u>(q << 4, q);  // the same nibbles' signs: 0x00 / 0xFF a byte
  const uint32_t hb = __byte_perm(0x3F3F3F00u, 0x40404040u, x) | (sg & 0x80808080u);  // bf16 0, .5, 1, 1, 2, 2, 4, 4: high
  const uint32_t lb = __byte_perm(0x80800000u, 0x80800000u, x);                       // … and low bytes
  const uint32_t mk = __byte_perm(0xFF000000u, 0xFF00FF00u, x);                       // 0xFF: magnitudes 3, 5, 7
  const uint32_t m0 = __byte_perm(mk, 0u, 0x3311), m1 = __byte_perm(mk, 0u, 0x2200);  // per bf16 half
  w0 = hmul2(__byte_perm(lb, hb, 0x7351), (s15 & m0) | (s1 & ~m0));  // nibbles 1, 3 of x: (k0, k1) / (k4, k5)
  w1 = hmul2(__byte_perm(lb, hb, 0x6240), (s15 & m1) | (s1 & ~m1));  // nibbles 0, 2: (k2, k3) / (k6, k7)
}
// all four words (dq_fp4's a[0 … 3])
__device__ __forceinline__ void dq_fp4_mu(uint32_t q, uint32_t s1, uint32_t s15, uint32_t a[4]) {
  dq_fp4_mu2<0>(q, s1, s15, a[0], a[1]);
  dq_fp4_mu2<1>(q, s1, s15, a[2], a[3]);
}

// both tiles of a pair at k-step 2g + h (one cvt pair, shared by the two tiles): A = e2m1 · s · 2^-7 exactly
__device__ __forceinline__ void dq_pair(const uint4& w, uint32_t sw, int h, uint32_t a0[4], uint32_t a1[4]) {
  uint32_t b;
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %1; cvt.rn.bf16x2.e4m3x2 %0, l; }" : "=r"(b) : "r"(sw));
  uint32_t c;
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %1; cvt.rn.bf16x2.e4m3x2 %0, u; }" : "=r"(c) : "r"(sw));
  b = hmul2(b, 0x7B007B00u);
  c = hmul2(c, 0x7B007B00u);
  dq_fp4(h ? w.z : w.x, __byte_perm(b, 0, 0x1010), __byte_perm(b, 0, 0x3232), a0);
  dq_fp4(h ? w.w : w.y, __byte_perm(c, 0, 0x1010), __byte_perm(c, 0, 0x3232), a1);
}

// ---- pack -----------------------------------------------------------------------------------------------------------
// A fragment word of lane (r, q) for a 16-row tile at k-step ks: p0 / p1 = the e2m1 bytes of rows r / r+8
__host__ __device__ __forceinline__ uint32_t pack_word(const uint8_t* p0, const uint8_t* p1, int ks, int q) {
  const uint32_t b0 = p0[8 * ks + q], b4 = p0[8 * ks + q + 4], c0 = p1[8 * ks + q], c4 = p1[8 * ks + q + 4];
  // nibbles from the low end: a6 a4 a2 a0 a7 a5 a3 a1 (a0 = lo(b0), a1 = hi(b0), a2 = lo(c0), a3 = hi(c0),
  // a4 = lo(b4), a5 = hi(b4), a6 = lo(c4), a7 = hi(c4))
  return (c4 & 15) | (b4 & 15) << 4 | (c0 & 15) << 8 | (b0 & 15) << 12 | (c4 >> 4) << 16 | (b4 >> 4) << 20 |
         (c0 >> 4) << 24 | (b0 >> 4) << 28;
}

struct PackSrc {  // one expert + its destination block
  ExpertSrc s;
  uint8_t* dst;
};
// checkpoint layout → the pair layout of P; grid: one thread per 16-B output piece of the expert block (weights: uint4
// of (pair, super-chunk, g, lane); scales: two uint4 of (pair, super-chunk, r) = 16 B halves)
template <class P>
__global__ void k_pack(PackSrc a) {
  constexpr int kUpW = P::kUpPairs * P::kUpSC * 4 * 32, kDnW = P::kDnPairs * P::kDnSC * 4 * 32;
  constexpr int kUpS = P::kUpPairs * P::kUpSC * 8 * 2, kDnS = P::kDnPairs * P::kDnSC * 8 * 2;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= kUpW + kDnW + kUpS + kDnS) return;
  const ExpertSrc& s = a.s;
  auto rows = [&](bool up, int pair, int t, int rr, const uint8_t*& w, const uint8_t*& sc) {
    if (up) {
      const int row = 16 * pair + rr;
      w = t ? s.up + size_t(row) * s.ld_up : s.gate + size_t(row) * s.ld_gate;
      sc = t ? s.up_s + size_t(row) * s.ld_up_s : s.gate_s + size_t(row) * s.ld_gate_s;
    } else {
      const int row = 32 * pair + 16 * t + rr;
      w = s.down + size_t(row) * s.ld_down;
      sc = s.down_s + size_t(row) * s.ld_down_s;
    }
  };
  if (id < kUpW + kDnW) {
    const bool up = id < kUpW;
    const int x = up ? id : id - kUpW, lane = x & 31, g = (x >> 5) & 3, rest = x >> 7;
    const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc, r = lane >> 2, q = lane & 3;
    uint32_t v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int t = i & 1, h = i >> 1, ks = kSuperK * sc + 2 * g + h;
      const uint8_t *p0, *p1, *dummy;
      rows(up, pair, t, r, p0, dummy);
      rows(up, pair, t, r + 8, p1, dummy);
      v[i] = pack_word(p0, p1, ks, q);
    }
    uint8_t* d = a.dst + (up ? 0 : P::kUpBytes) + size_t(pair) * (up ? P::kUpPairB : P::kDnPairB) +
                 size_t(sc) * kSuperB + (g * 32 + lane) * 16;
    *reinterpret_cast<uint4*>(d) = make_uint4(v[0], v[1], v[2], v[3]);
  } else {
    const int y = id - kUpW - kDnW;
    const bool up = y < kUpS;
    const int x = up ? y : y - kUpS, half = x & 1, r = (x >> 1) & 7, rest = x >> 4;
    const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc;
    uint8_t b[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int byte = 16 * half + j, g = byte >> 3, h = (byte >> 2) & 1, t = (byte >> 1) & 1, i = byte & 1;
      const uint8_t *w, *scp;
      rows(up, pair, t, r + 8 * i, w, scp);
      b[j] = scp[kSuperK * sc + 2 * g + h];
    }
    uint8_t* d = a.dst + (up ? 0 : P::kUpBytes) + size_t(pair) * (up ? P::kUpPairB : P::kDnPairB) +
                 size_t(sc) * kSuperB + 2048 + 32 * r + 16 * half;
    uint4 o;
    memcpy(&o, b, 16);
    *reinterpret_cast<uint4*>(d) = o;
  }
}
template <class P>
inline int pack_threads() {
  return P::kUpPairs * P::kUpSC * (4 * 32 + 16) + P::kDnPairs * P::kDnSC * (4 * 32 + 16);
}

}  // namespace PLUS_NS::expert::nvfp4
