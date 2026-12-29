// fmt_fitq.cuh — format policy FITQ 2.0 (codes fq2 / fq2p5 / fq3 / fq3p5 / fq4 / fq4p5 / fq5 / fq5p5 / fq6;
// kernels/expert/fitq_codec.h for the decode itself):
// a warp's coalesced tile load, the lanes' words by shuffle, the exact fp16 values q − c as mma.m16n8k16 B fragments
// in the standard k order (A16), the q bytes as mma.m16n8k32 s8 B registers (A8), the output transform
// (z = v · fl(s_row · unit), then H128 · 2^-3.5 · σ_out, or nothing for rot_out 1), and the expert group FGrp (the
// EXL3 Grp<7> interface and packing, so the expert kernels' chains take it as they take Grp). The activations' rotation
// is fmt_exl3.cuh's rot128 with σ_in as fp16 ±1 (the same xh bits). Header-only; dense kernels: kernels/fitq.
//
// Tile loads (one warp, one tile; every word of a tile in exactly one lane slot, so each word a lane needs is one
// shuffle): W ≤ 32 (fq2 16, fq2p5 20, fq3 24, fq3p5 28, fq4 32 words): r[0] = word lane % W (lanes W … 31 load words 0 …
// again: same sectors); W > 32 (fq4p5 36, fq5 40, fq5p5 44, fq6 48): r[0] = coarse word lane % WC (WC 20 / 16 / 12 /
// 16; lanes WC … 31 again), r[1] = fine word lane % (8F) (fq4p5 16, fq5 24: lanes 8F … 31 again). A lane reads 4
// coarse words and 2 (F 1 / 2 / 4), 4 (F 3) or no (F 0) fine words of its two steps (fitq_codec.h lane_words: the same
// places for every tile, computed once a kernel — FLane).
// A16 values: q − c in fp16 exactly: h = fp16(1024 + q) by byte permute (0x6400 | q), h − (1024 + ⌊c⌋) (exact
// integers), and − 0.5 for the half-integer centres (fq2 / fq2p5 22.5, fq4 / fq4p5 28.5, fq5 114.5, fq5p5 97.5; |q − c| ≤
// 120: exact).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

#include "core/common.h"
#include "kernels/expert/fitq_codec.h"
#include "kernels/expert/fmt_exl3.cuh"

namespace PLUS_NS::fitq {

using exl3::fwht128;
using exl3::kHad;
using exl3::ldw;
using exl3::load4;

// the load slot of a lane over n words (each word in exactly one lane, lanes ≥ n repeat): lane % n (the forms the codes
// of fq3p5 / fq5 / fq6 had: n ≥ 32 lane, a power of two lane & (n − 1), 16 < n < 32 lane − n past n)
template <int N>
__device__ __forceinline__ int slot(int lane) {
  if constexpr (N >= 32) return lane;
  else if constexpr ((N & (N - 1)) == 0) return lane & (N - 1);
  else if constexpr (2 * N >= 32) return lane < N ? lane : lane - N;
  else return lane % N;
}

// the lane's constants of one code and first step st (hoisted out of the tile loops)
template <int CODE>
struct FLane {
  using C = Code<CODE>;
  int cw[4], fw[4], off, p;
  uint32_t m0, m1;
  uint32_t k0v, k1v;  // the phase's multipliers K0[p], K1[p]
  uint32_t msel;      // A16: a16_merge's byte selector of this lane (even 0x5410, odd 0x3276)
  int sh0, sh1;  // fine fields: f = ((u0 >> sh0) & m0) | ((u1 >> sh1) & m1)  (F 3: a step's fields may straddle two words)
  __device__ __forceinline__ FLane(int st) {
    lane_words<CODE>(st, cw, fw, off);
    p = st & 3;
    k0v = k0(p), k1v = k1(p);
    msel = (threadIdx.x & 1) ? 0x3276u : 0x5410u;
    if constexpr (C::F == 0) {
      sh0 = 0, m0 = 0u, sh1 = 0, m1 = 0u;
    } else if constexpr (C::F == 1) {
      sh0 = st & 7, m0 = 0x01010101u, sh1 = 0, m1 = 0u;
    } else if constexpr (C::F == 2) {
      sh0 = 2 * (st & 3), m0 = 0x03030303u, sh1 = 0, m1 = 0u;
    } else if constexpr (C::F == 4) {
      sh0 = 4 * (st & 1), m0 = 0x0F0F0F0Fu, sh1 = 0, m1 = 0u;
    } else {
      const int s = st & 7;
      if (s == 6) sh0 = 6, m0 = 0x03030303u, sh1 = 4, m1 = 0x04040404u;
      else if (s == 7) sh0 = 7, m0 = 0x01010101u, sh1 = 5, m1 = 0x06060606u;
      else sh0 = 3 * (s & 1), m0 = 0x07070707u, sh1 = 0, m1 = 0u;
    }
  }
};

template <int CODE>
struct FTile {
  using C = Code<CODE>;
  static_assert(code_ok<CODE>(), "FITQ code: fq2 / fq2p5 / fq3 / fq3p5 / fq4 / fq4p5 / fq5 / fq5p5 / fq6");
  static constexpr int kW = C::W, VW = C::W <= 32 ? 1 : 2;
  __device__ static __forceinline__ void load(const uint32_t* t, int lane, uint32_t (&r)[VW]) {
    if constexpr (VW == 1) {
      r[0] = ldw(t + slot<kW>(lane));
    } else {
      r[0] = ldw(t + slot<C::WC>(lane));
      r[1] = ldw(t + C::WC + slot<8 * C::F>(lane));
    }
  }
  __device__ static __forceinline__ uint32_t coarse(const uint32_t (&r)[VW], int i) { return __shfl_sync(~0u, r[0], i); }
  __device__ static __forceinline__ uint32_t finew(const uint32_t (&r)[VW], int i) {  // i: tile word index (≥ WC)
    if constexpr (VW == 1) return __shfl_sync(~0u, r[0], i);
    else return __shfl_sync(~0u, r[VW - 1], i - C::WC);
  }
  // q bytes of the lane's two steps (L built for its first step st)
  __device__ static __forceinline__ void q2(const uint32_t (&r)[VW], const FLane<CODE>& L, uint32_t& q0, uint32_t& q1) {
    const uint32_t c0 = coarse(r, L.cw[0]), c1 = coarse(r, L.cw[1]), c2 = coarse(r, L.cw[2]), c3 = coarse(r, L.cw[3]);
    uint32_t f0 = 0u, f1 = 0u;  // (F 0: no fine words)
    if constexpr (C::F == 3) {
      const uint32_t u0 = finew(r, L.fw[0]), u2 = finew(r, L.fw[2]);
      const uint32_t u1 = finew(r, L.fw[1]), u3 = finew(r, L.fw[3]);
      f0 = ((u0 >> L.sh0) & L.m0) | ((u1 >> L.sh1) & L.m1);
      f1 = ((u2 >> L.sh0) & L.m0) | ((u3 >> L.sh1) & L.m1);
    } else if constexpr (C::F != 0) {
      const uint32_t u0 = finew(r, L.fw[0]), u2 = finew(r, L.fw[2]);
      f0 = (u0 >> L.sh0) & L.m0;
      f1 = (u2 >> L.sh0) & L.m0;
    }
    q0 = step_qk<CODE>(window<CODE>(c0, c1, L.off), f0, L.k0v, L.k1v);
    q1 = step_qk<CODE>(window<CODE>(c2, c3, L.off), f1, L.k0v, L.k1v);
  }
  // 4 q bytes → two half2 q − c (bytes 0, 1 | 2, 3)
  __device__ static __forceinline__ void qh(uint32_t q, uint32_t (&h)[2]) {
    constexpr float CI = 1024.0f + float(int(C::C));
    const half2 ci = __float2half2_rn(CI);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t u = __byte_perm(q, 0x64646464u, i ? 0x4342u : 0x4140u);
      half2 v = __hsub2(*reinterpret_cast<const half2*>(&u), ci);
      if constexpr (C::C != float(int(C::C))) v = __hsub2(v, __float2half2_rn(0.5f));
      h[i] = *reinterpret_cast<const uint32_t*>(&v);
    }
  }
  // A16: the tile's two B fragments (b0 = columns 0–7, b1 = 8–15; k rows 2t4, 2t4 + 1 | 2t4 + 8, 2t4 + 9), L built for
  // a16_step(lane)
  __device__ static __forceinline__ void frag16(const uint32_t (&r)[VW], const FLane<CODE>& L, int lane,
                                                uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t q0, q1;
    q2(r, L, q0, q1);
    const uint32_t p0 = __shfl_xor_sync(~0u, q0, 1), p1 = __shfl_xor_sync(~0u, q1, 1);
    qh(__byte_perm(q0, p0, L.msel), b0);  // = a16_merge(lane, …): the lane's selector made once
    qh(__byte_perm(q1, p1, L.msel), b1);
  }
  // shared-memory form (a warp's tiles staged in shared memory: tw = the tile's first word): the words by LDS instead of
  // shuffles, the same decode (same values). store: the lane's load slots → tw (each word once)
  __device__ static __forceinline__ void store(const uint32_t (&r)[VW], int lane, uint32_t* tw) {
    if constexpr (VW == 1) {  // (lanes past kW hold words 0 … : they write the same word again — no branch)
      tw[slot<kW>(lane)] = r[0];
    } else {
      tw[slot<C::WC>(lane)] = r[0];
      tw[C::WC + slot<8 * C::F>(lane)] = r[1];
    }
  }
  __device__ static __forceinline__ void q2s(const uint32_t* tw, const FLane<CODE>& L, uint32_t& q0, uint32_t& q1) {
    const uint32_t c0 = tw[L.cw[0]], c1 = tw[L.cw[1]], c2 = tw[L.cw[2]], c3 = tw[L.cw[3]];
    uint32_t f0 = 0u, f1 = 0u;  // (F 0: no fine words)
    if constexpr (C::F == 3) {
      const uint32_t u0 = tw[L.fw[0]], u2 = tw[L.fw[2]];
      const uint32_t u1 = tw[L.fw[1]], u3 = tw[L.fw[3]];
      f0 = ((u0 >> L.sh0) & L.m0) | ((u1 >> L.sh1) & L.m1);
      f1 = ((u2 >> L.sh0) & L.m0) | ((u3 >> L.sh1) & L.m1);
    } else if constexpr (C::F != 0) {
      const uint32_t u0 = tw[L.fw[0]], u2 = tw[L.fw[2]];
      f0 = (u0 >> L.sh0) & L.m0;
      f1 = (u2 >> L.sh0) & L.m0;
    }
    q0 = step_qk<CODE>(window<CODE>(c0, c1, L.off), f0, L.k0v, L.k1v);
    q1 = step_qk<CODE>(window<CODE>(c2, c3, L.off), f1, L.k0v, L.k1v);
  }
  __device__ static __forceinline__ void frag16s(const uint32_t* tw, const FLane<CODE>& L, int lane, uint32_t (&b0)[2],
                                                 uint32_t (&b1)[2]) {
    uint32_t q0, q1;
    q2s(tw, L, q0, q1);
    const uint32_t p0 = __shfl_xor_sync(~0u, q0, 1), p1 = __shfl_xor_sync(~0u, q1, 1);
    qh(__byte_perm(q0, p0, L.msel), b0);  // = a16_merge(lane, …): the lane's selector made once
    qh(__byte_perm(q1, p1, L.msel), b1);
  }
  // A8: the tile's s8 bytes of output g (c0: k 4t4 … + 3) and g + 8 (c1), L built for step lane
  __device__ static __forceinline__ void frag8(const uint32_t (&r)[VW], const FLane<CODE>& L, uint32_t& c0, uint32_t& c1) {
    q2(r, L, c0, c1);
    if constexpr (C::kWide) c0 ^= 0x80808080u, c1 ^= 0x80808080u;
  }
  // frag8 from the tile's words in shared memory (tw = its first word): the same values
  __device__ static __forceinline__ void frag8s(const uint32_t* tw, const FLane<CODE>& L, uint32_t& c0, uint32_t& c1) {
    q2s(tw, L, c0, c1);
    if constexpr (C::kWide) c0 ^= 0x80808080u, c1 ^= 0x80808080u;
  }
};

// A8: the centre in the s8 weights' terms (wide codes c − 128)
template <int CODE>
constexpr float c8() {
  return Code<CODE>::kWide ? Code<CODE>::C - 128.0f : Code<CODE>::C;
}

// ---- output transform ----------------------------------------------------------------------------------------------
enum Out : int { kF32 = 0, kBF16 = 1, kAcc = 2 };
template <int OUT>
__device__ __forceinline__ void store4(const float (&v)[4], void* y, size_t at) {
  if constexpr (OUT == kF32) {
    *reinterpret_cast<float4*>(static_cast<float*>(y) + at) = make_float4(v[0], v[1], v[2], v[3]);
  } else if constexpr (OUT == kAcc) {
    float4* p = reinterpret_cast<float4*>(static_cast<float*>(y) + at);
    float4 o = *p;
    o.x = __fadd_rn(o.x, v[0]), o.y = __fadd_rn(o.y, v[1]), o.z = __fadd_rn(o.z, v[2]), o.w = __fadd_rn(o.w, v[3]);
    *p = o;
  } else {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(static_cast<bf16*>(y) + at) = u;
  }
}
// one row's 128 columns (4 a lane, columns col … col + 3): z = v · fl(s_row · unit); ROT: H128(z) · 2^-3.5 · σ_out
template <int OUT, bool ROT>
__device__ __forceinline__ void finish_store(float (&v)[4], int lane, const float* s_row, float unit, const half* sout,
                                             int col, void* y, size_t at) {
  const float4 s = *reinterpret_cast<const float4*>(s_row + col);
  v[0] = __fmul_rn(v[0], __fmul_rn(s.x, unit)), v[1] = __fmul_rn(v[1], __fmul_rn(s.y, unit));
  v[2] = __fmul_rn(v[2], __fmul_rn(s.z, unit)), v[3] = __fmul_rn(v[3], __fmul_rn(s.w, unit));
  if constexpr (ROT) {
    fwht128(v, lane);
    float so[4];
    load4(sout + col, so);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), so[j]);
  }
  store4<OUT>(v, y, at);
}

// ---- A8 activations: one row's 128-block (lane: k 4·lane … + 3) ---------------------------------------------------
// the fp32 x_rot of FORMAT.md §4: rot128's products, butterflies and kHad multiply without its fp16 rounding
// (fp16(v[j]) = rot128's xh bits)
template <class XT>
__device__ __forceinline__ void rot128f(const XT* xrow, const half* sin, int k0, int lane, float (&v)[4]) {
  float s[4];
  load4(xrow + k0 + 4 * lane, v);
  load4(sin + k0 + 4 * lane, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kHad);
}
// FORMAT.md §4 on x (the dense library: rot128f's x_rot): amax = max(max |x|, 1e-8), inv = fl(127 / amax),
// a = rne(fl(x · inv)) (|·| ≤ 127: the spec's clamp is a no-op), s = fl(amax / 127); returns the 4 bytes (natural
// order), s and Σa of the block (the warp's; every lane)
__device__ __forceinline__ uint32_t quant8(const float (&x)[4], float& s, int& sa) {
  float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
  for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
  const float amax = fmaxf(m, 1e-8f), inv = __fdiv_rn(127.0f, amax);
  s = __fdiv_rn(amax, 127.0f);
  int a[4], t = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) a[j] = __float2int_rn(__fmul_rn(x[j], inv)), t += a[j];
#pragma unroll
  for (int d = 16; d; d >>= 1) t += __shfl_xor_sync(~0u, t, d);
  sa = t;
  return __byte_perm(__byte_perm(a[0], a[1], 0x0040), __byte_perm(a[2], a[3], 0x0040), 0x5410);
}

// ---- expert groups (FGrp<CODE>: the interface of exl3::Grp<K2>, so the expert chains take either) ------------------
// fq3p5 = 28 words a tile, Grp<7>'s packing: a group = KT 2 k tiles × 2 tiles, word i of tile (kk, m) at 4 i + 2 kk + m;
// lane L's 16-byte load = word hold(L) of the 4 tiles (lanes 28 … 31 load lanes 0 … 3's words again) — the FTile<0x87>
// slot layout, so dec = frag16 on the component. Values: q − c (the expert's f and signs: the kernel's epilogue).
// fq3 (FITQ2 packs with fq3 experts) = 24 words a tile, the same packing (96 words a group; lanes 24 … 31 load lanes 0 … 7's
// words again) — the FTile<0x86> slots (slot<24>). hold(L) = slot<kW>(L): for fq3p5 the expression it had (lane < 28 ?
// lane : lane − 28), so FGrp<0x87> compiles to the same instructions.
template <int CODE>
struct FGrp {
  static_assert(CODE == 0x87 || CODE == 0x86, "FITQ expert groups: fq3p5 (28 words a tile) / fq3 (24): one word a lane");
  struct TL {
    static constexpr int kW = Code<CODE>::W;
  };
  static constexpr int KT = 2;
  static constexpr int kGW = KT * 2 * TL::kW;  // 112 words (fq3p5), 96 (fq3)
  __host__ __device__ static constexpr int pos(int kk, int m, int i) { return 4 * i + 2 * kk + m; }
  __device__ static __forceinline__ int hold(int lane) { return slot<TL::kW>(lane); }
  __device__ static __forceinline__ uint4 load(const uint32_t* g, int lane) { return exl3::ldw4(g + 4 * hold(lane)); }
  // the lane's decode constants, made once a kernel (Lane(lane)) and handed to dec instead of the lane number
  struct Lane {
    int lane;
    FLane<CODE> L;
    __device__ __forceinline__ explicit Lane(int l) : lane(l), L(a16_step(l)) {}
  };
  __device__ static __forceinline__ void dec(const uint4& v, int kk, int m, const Lane& ln, uint32_t (&b0)[2],
                                             uint32_t (&b1)[2]) {
    const int c = 2 * kk + m;
    const uint32_t r[1] = {c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w};
    FTile<CODE>::frag16(r, ln.L, ln.lane, b0, b1);
  }
  __device__ static __forceinline__ void dec(const uint4& v, int kk, int m, int lane, uint32_t (&b0)[2],
                                             uint32_t (&b1)[2]) {
    dec(v, kk, m, Lane(lane), b0, b1);
  }
};

}  // namespace PLUS_NS::fitq
