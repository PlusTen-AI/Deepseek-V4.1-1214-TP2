// fitq_codec.h — FITQ 2.0 tile decode, host and device (no CUDA header: the CPU test, tests/fitq_cpu.cpp, compiles it
// alone): the code constants, the step decode (window → hash → nibble sums + fine bits → 4 q bytes) and which steps and
// words a lane of an MMA fragment takes. The device side (shuffles, fp16 values, MMA, rotations, expert groups) is
// fmt_fitq.cuh.
//
// Derived from FITQ (https://github.com/Morrowmake/fitq, Copyright 2026 Morrowmake, Apache License 2.0): the trellis
// decode of FORMAT.md v2.0 §2–§3 / reader2 fitq_codec.py (v2.0.2; fq3p5 / fq5 / fq6 first read from Mia-AiLab's pack
// before 2.0 was published — the same values). "This product
// includes or is derived from FITQ trellis codebooks, quantization methods, or encoder/decoder software developed by
// Morrowmake (https://github.com/Morrowmake/fitq)." (FITQ NOTICE)
//
// A tile = 16 outputs × 16 inputs, W uint32 = coarse ring (WC = 2·kS words, 64 steps × kS bits, MSB first, tail-biting)
// then planar fine words (8·F). Step t (0 … 63) = output t / 4, inputs 4·(t % 4) … + 3 (value v = byte v of r):
//   x  = the L-bit window ending at bit (t + 1)·kS of the ring;  p = t % 4
//   c  = bytewise nibble sums of A = x·K0[p] (lo + hi), + B = x·K1[p] lo (NIB ≥ 3), + B hi (NIB 4) — no carries
//        (NIB 2 / 3 / 4 = 2.0's Q2 / Q3 / Q4)
//   r  = SC·c + DL·f (f = the step's fine field of each value, F bits; F 0: none; bytes stay < 256), q = byte v of r
//   value = (q − centre) · unit · s_row[output]
// Codes (L, kS = kS_c, F, NIB, SC, DL, centre, W) — FORMAT.md v2.0 §2's table: fq2 (32, 8, 0, 3, 1, 0, 22.5, 16),
// fq2p5 (32, 10, 0, 3, 1, 0, 22.5, 20),
// fq3 (32, 8, 1, 2, 1, 8, 19.0, 24), fq3p5 (24, 6, 2, 2, 1, 4, 21.0, 28), fq4 (32, 8, 2, 3, 1, 4, 28.5, 32),
// fq4p5 (32, 10, 2, 3, 1, 4, 28.5, 36), fq5 (32, 8, 3, 3, 4, 7, 114.5, 40), fq5p5 (24, 6, 4, 3, 3, 4, 97.5, 44),
// fq6 (32, 8, 4, 4, 3, 4, 120.0, 48). Code value = 0x80 | 2·bits (kernels/fitq/fitq_dense.h FitqCode).
// Fine words (planar, byte v = value v): F 1: step t in bit t % 8 of word t / 8; F 2: bits 2(t % 4) of t / 4; F 3: 8
// steps in 3 words (fine below); F 4: bits 4(t % 2) of t / 2.
//
// Lanes (mma.m16n8k16 B fragment of a tile, weights k × n = input × output: lane (g = lane / 4, t4 = lane % 4) holds
// column g's k rows 2t4, 2t4 + 1 | 2t4 + 8, 2t4 + 9 — n8 block 0 — and column g + 8's — block 1): lane decodes step
// a16_step(lane) = 4g + (t4 >> 1) + 2·(t4 & 1) (output g, inputs 4·π … + 3, π = (t4 >> 1) + 2(t4 & 1)) and that + 32
// (output g + 8); the partner lane (lane ^ 1) holds the other half of its k rows: even lanes keep their bytes 0, 1 and
// take the partner's 0, 1; odd lanes take the partner's 2, 3 and keep their 2, 3 (a16_merge) — one shuffle a block.
// mma.m16n8k32 s8 (A8, weights as B, natural k: lane holds k 4t4 … + 3 of column g in register 0 and 16 + 4t4 … in 1):
// lane decodes step lane of the k32 step's two tiles (output g) and lane + 32 (output g + 8), no exchange.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define FQ_HD __host__ __device__ __forceinline__
#else
#define FQ_HD inline
#endif

namespace PLUS_NS {
namespace fitq {

template <int CODE>
struct Code;
template <>
struct Code<0x84> {  // fq2 (Q3, no fine bits; fq4's coarse ring alone)
  static constexpr int L = 32, kS = 8, F = 0, NIB = 3, SC = 1, DL = 0, W = 16, WC = 16;
  static constexpr float C = 22.5f;
  static constexpr bool kWide = false;  // A8: q ≤ 45
};
template <>
struct Code<0x85> {  // fq2p5 (Q3, no fine bits)
  static constexpr int L = 32, kS = 10, F = 0, NIB = 3, SC = 1, DL = 0, W = 20, WC = 20;
  static constexpr float C = 22.5f;
  static constexpr bool kWide = false;  // A8: q ≤ 45
};
template <>
struct Code<0x86> {  // fq3 (Q2 + 1 fine bit)
  static constexpr int L = 32, kS = 8, F = 1, NIB = 2, SC = 1, DL = 8, W = 24, WC = 16;
  static constexpr float C = 19.0f;
  static constexpr bool kWide = false;  // A8: q ≤ 38
};
template <>
struct Code<0x88> {  // fq4 (= t4; Q3 + 2)
  static constexpr int L = 32, kS = 8, F = 2, NIB = 3, SC = 1, DL = 4, W = 32, WC = 16;
  static constexpr float C = 28.5f;
  static constexpr bool kWide = false;  // A8: q ≤ 57
};
template <>
struct Code<0x89> {  // fq4p5 (Q3 + 2)
  static constexpr int L = 32, kS = 10, F = 2, NIB = 3, SC = 1, DL = 4, W = 36, WC = 20;
  static constexpr float C = 28.5f;
  static constexpr bool kWide = false;  // A8: q ≤ 57
};
template <>
struct Code<0x8B> {  // fq5p5 (Q3 + 4)
  static constexpr int L = 24, kS = 6, F = 4, NIB = 3, SC = 3, DL = 4, W = 44, WC = 12;
  static constexpr float C = 97.5f;
  static constexpr bool kWide = true;  // A8: q ≤ 195: q ^ 0x80 = q − 128, centre − 128
};
template <>
struct Code<0x87> {  // fq3p5 (= 1.0's t3p5)
  static constexpr int L = 24, kS = 6, F = 2, NIB = 2, SC = 1, DL = 4, W = 28, WC = 12;
  static constexpr float C = 21.0f;
  static constexpr bool kWide = false;  // A8: q ≤ 42 is an s8 as it is
};
template <>
struct Code<0x8A> {  // fq5 (= t5)
  static constexpr int L = 32, kS = 8, F = 3, NIB = 3, SC = 4, DL = 7, W = 40, WC = 16;
  static constexpr float C = 114.5f;
  static constexpr bool kWide = true;  // A8: q ^ 0x80 = q − 128, centre − 128
};
template <>
struct Code<0x8C> {  // fq6 (Q4 form)
  static constexpr int L = 32, kS = 8, F = 4, NIB = 4, SC = 3, DL = 4, W = 48, WC = 16;
  static constexpr float C = 120.0f;
  static constexpr bool kWide = true;
};
template <int CODE>
constexpr bool code_ok() {
  return CODE == 0x84 || CODE == 0x85 || CODE == 0x86 || CODE == 0x87 || CODE == 0x88 || CODE == 0x89 || CODE == 0x8A || CODE == 0x8B ||
         CODE == 0x8C;
}
template <int CODE>
constexpr int fine_words() {  // fine words a step reads: F 3 straddles two, F 0 has none
  return Code<CODE>::F == 0 ? 0 : Code<CODE>::F == 3 ? 2 : 1;
}

FQ_HD uint32_t k0(int p) { return p == 0 ? 0xA4B0A0D3u : p == 1 ? 0x56A38BFBu : p == 2 ? 0x67BC822Du : 0xED744423u; }
FQ_HD uint32_t k1(int p) { return p == 0 ? 0xCA260199u : p == 1 ? 0xE0A3BAE7u : p == 2 ? 0x30541CA5u : 0x6764AA37u; }

// top 32 bits of (hi:lo) << s, s 0 … 31 (funnel shift)
FQ_HD uint32_t fsl(uint32_t lo, uint32_t hi, int s) {
#if defined(__CUDA_ARCH__)
  return __funnelshift_l(lo, hi, s);
#else
  return s ? (hi << s) | (lo >> (32 - s)) : hi;
#endif
}
FQ_HD uint32_t bperm(uint32_t x, uint32_t y, uint32_t s) {  // __byte_perm
#if defined(__CUDA_ARCH__)
  return __byte_perm(x, y, s);
#else
  const uint64_t v = uint64_t(x) | uint64_t(y) << 32;
  uint32_t r = 0;
  for (int i = 0; i < 4; ++i) r |= uint32_t((v >> (8 * ((s >> (4 * i)) & 7))) & 0xffu) << (8 * i);
  return r;
#endif
}

// step t's window: first bit s0 = ((t + 1)·kS − L) mod (64·kS) → coarse word j = s0 / 32, offset s0 % 32
template <int CODE>
FQ_HD void step_pos(int t, int& j, int& off) {
  using C = Code<CODE>;
  const int s0 = ((t + 1) * C::kS - C::L + 64 * C::kS) % (64 * C::kS);
  j = s0 >> 5, off = s0 & 31;
}
// the window from its two coarse words (hi = word j, lo = word j + 1 of the ring)
template <int CODE>
FQ_HD uint32_t window(uint32_t hi, uint32_t lo, int off) {
  return fsl(lo, hi, off) >> (32 - Code<CODE>::L);
}
// step t's fine words (indices into the tile: WC + …): fw0 always, fw1 only for F 3 (steps t % 8 ≥ 6); F 0: word 0
// (any word of the tile: its fields are not read)
template <int CODE>
FQ_HD void fine_pos(int t, int& i0, int& i1) {
  using C = Code<CODE>;
  if constexpr (C::F == 0) {
    i0 = i1 = 0;
  } else if constexpr (C::F == 1) {
    i0 = i1 = C::WC + (t >> 3);
  } else if constexpr (C::F == 2) {
    i0 = i1 = C::WC + (t >> 2);
  } else if constexpr (C::F == 4) {
    i0 = i1 = C::WC + (t >> 1);
  } else {
    const int s = t & 7, u = s == 7 ? 1 : s == 6 ? 0 : s >> 1;
    i0 = C::WC + 3 * (t >> 3) + u, i1 = i0 + (s >= 6 ? 1 : 0);
  }
}
// step t's fine fields (byte v = value v's f bits) from its fine words
template <int CODE>
FQ_HD uint32_t fine(int t, uint32_t u0, uint32_t u1) {
  using C = Code<CODE>;
  if constexpr (C::F == 0) {
    return 0u;
  } else if constexpr (C::F == 1) {
    return (u0 >> (t & 7)) & 0x01010101u;
  } else if constexpr (C::F == 2) {
    return (u0 >> (2 * (t & 3))) & 0x03030303u;
  } else if constexpr (C::F == 4) {
    return (u0 >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  } else {
    const int s = t & 7;
    if (s == 6) return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    if (s == 7) return ((u0 >> 7) & 0x01010101u) | ((u1 >> 5) & 0x06060606u);
    return (u0 >> (3 * (s & 1))) & 0x07070707u;
  }
}
// r (4 q bytes) of a step of phase p from its window x and fine fields f
template <int CODE>
FQ_HD uint32_t step_q(uint32_t x, uint32_t f, int p) {
  using C = Code<CODE>;
  const uint32_t a = x * k0(p);
  uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  if constexpr (C::NIB >= 3) {
    const uint32_t b = x * k1(p);
    c += b & 0x0F0F0F0Fu;
    if constexpr (C::NIB == 4) c += (b >> 4) & 0x0F0F0F0Fu;
  }
  return uint32_t(C::SC) * c + uint32_t(C::DL) * f;
}
// step_q with the phase's multipliers given (a lane's are constants: k0(p), k1(p) made once)
template <int CODE>
FQ_HD uint32_t step_qk(uint32_t x, uint32_t f, uint32_t m0, uint32_t m1) {
  using C = Code<CODE>;
  const uint32_t a = x * m0;
  uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  if constexpr (C::NIB >= 3) {
    const uint32_t b = x * m1;
    c += b & 0x0F0F0F0Fu;
    if constexpr (C::NIB == 4) c += (b >> 4) & 0x0F0F0F0Fu;
  }
  return uint32_t(C::SC) * c + uint32_t(C::DL) * f;
}
// step t of a whole tile in memory (host tests, reconstruct): its 4 q bytes
template <int CODE>
FQ_HD uint32_t tile_step(const uint32_t* tile, int t) {
  using C = Code<CODE>;
  int j, off, i0, i1;
  step_pos<CODE>(t, j, off);
  fine_pos<CODE>(t, i0, i1);
  const uint32_t x = window<CODE>(tile[j], tile[(j + 1) % C::WC], off);
  return step_q<CODE>(x, fine<CODE>(t, tile[i0], tile[i1]), t & 3);
}

// ---- lanes ---------------------------------------------------------------------------------------------------------
// A16: the lane's first step (its second = + 32)
FQ_HD int a16_step(int lane) { return 4 * (lane >> 2) + ((lane & 3) >> 1) + 2 * (lane & 1); }
// The words a lane's two steps st, st + 32 read (st + 32: the same offset, coarse words + kS, fine words + 4F; the
// same bit positions in them — F 1 / 2 / 3 / 4 repeat every 8 / 4 / 8 / 2 steps):
// cw[0 … 3] = coarse j, j + 1, j + kS, j + kS + 1 (mod WC); fw[0 … 3] = fine i0, i1 of st, then of st + 32
template <int CODE>
FQ_HD void lane_words(int st, int (&cw)[4], int (&fw)[4], int& off) {
  using C = Code<CODE>;
  int j;
  step_pos<CODE>(st, j, off);
  cw[0] = j, cw[1] = (j + 1) % C::WC, cw[2] = (j + C::kS) % C::WC, cw[3] = (j + C::kS + 1) % C::WC;
  fine_pos<CODE>(st, fw[0], fw[1]);
  fine_pos<CODE>(st + 32, fw[2], fw[3]);
}
// q of the two steps from the words lane_words named (c: the 4 coarse words, f: the 4 fine words)
template <int CODE>
FQ_HD void lane_q(int st, int off, const uint32_t (&c)[4], const uint32_t (&f)[4], uint32_t& q0, uint32_t& q1) {
  const int p = st & 3;
  q0 = step_q<CODE>(window<CODE>(c[0], c[1], off), fine<CODE>(st, f[0], f[1]), p);
  q1 = step_q<CODE>(window<CODE>(c[2], c[3], off), fine<CODE>(st + 32, f[2], f[3]), p);
}
// A16: the lane's q bytes of k rows 2t4, 2t4 + 1, 2t4 + 8, 2t4 + 9 of its column from its own step's q and its
// partner's (lane ^ 1)
FQ_HD uint32_t a16_merge(int lane, uint32_t own, uint32_t partner) {
  return (lane & 1) ? bperm(own, partner, 0x3276u) : bperm(own, partner, 0x5410u);
}

}  // namespace fitq
}  // namespace PLUS_NS
