// gemm_i4.cuh — the format GEMM library's INT4 g128 W4A8 dense form (gemm.h lists it; its own entry, not gemm_upload /
// gemm()): y[M, n] = x[M, k] · Wᵀ for a compressed-tensors `pack-quantized` INT4 linear (symmetric, group 128, bf16
// scales) with FP8 activations per token — the arithmetic of kernels/expert/fmt_int4_a8.cuh (its head comment: the
// official Humming W4A8 path, file:line) on a plain matrix. MODEL: Hy4.1-flash's drafter (DFly2.1's logit correction
// and the drafter linears in 4 bits).
// Layout: the expert file's pair / super-chunk grid with a dense matrix's pairs = rows 32j … 32j + 31 (tile T = rows
// 32j + 16T …: the down layout), n % 32 == 0, k % 128 == 0 (k 128 — the logit correction's rank — is one super-chunk).
// Kinds (the caller's flag, as gemm.h's): dec (M ≤ 128: a warp a pair, the chain once an n8 token tile) and prefill
// (256 × 64 tiles, pf::tile_mma) — one chain per output, so dec == prefill bitwise, rows alone == batched.
// dec2 (gemm_dec2; a caller's switch — Hy4.1 P3210 dfly_i4dec): dec's chain per output on a small-M schedule — each
// super-chunk read and converted once for up to 4 n8 token tiles (dec: once a tile, the weights again from L2 / DRAM),
// D super-chunks in flight a warp, and (S > 1) a pair's 128-k groups split over S warps that compute their groups'
// stages ahead in registers and pass the running sum on in k order through shared memory, so every fma of the chain
// is dec's, in dec's order: dec2 == dec bitwise, whatever S, D or M; above 16 rows (the rule) dec3: a pair's groups
// round-robin over 2 / 4 warps, each computing its group's stage for all tiles, the running sum passed on in k order
// (one barrier a group) — the same chain. Two matrices can share a launch (their pairs one grid): on one activation
// (one k), or — gemm_dec2's x2 — each on its own activation rows and k; either kernel can be a programmatic dependent
// (Dec2::pdl: weights requested before griddepcontrol.wait).
// bf16 epilogue only.
// Epilogues: bf16(acc · s_tok) | fp32 acc · s_tok | y += acc · s_tok (fp32; one add).
// Header only, namespace PLUS_NS::gk::i4; the activation: act() (the official per-token rule, fmt_int4_a8.cuh act_tok).
#pragma once
#include <algorithm>
#include <type_traits>

#include "core/log.h"
#include "kernels/expert/fmt_int4_a8.cuh"

namespace PLUS_NS::gk::i4 {

namespace x4 = expert::int4a8;
using x4::ActRows;

enum Epi : int { kBf16 = 0, kF32 = 1, kAddF32 = 2 };

struct Lin {
  int n = 0, k = 0, npairs = 0, nsc = 0;
  uint8_t* w = nullptr;  // npairs · nsc · 2112 bytes
};

template <int EPI>
__device__ __forceinline__ void put(void* y, size_t i, float v) {
  if constexpr (EPI == kBf16) static_cast<bf16*>(y)[i] = __float2bfloat16_rn(v);
  else if constexpr (EPI == kF32) static_cast<float*>(y)[i] = v;
  else static_cast<float*>(y)[i] = __fadd_rn(static_cast<float*>(y)[i], v);
}

// dec: grid ⌈npairs / 4⌉, 128 threads; warp w: pair 4·blockIdx.x + w, every n8 tile of the M rows
template <int EPI>
__global__ void __launch_bounds__(128) k_dec(const uint8_t* __restrict__ W, int npairs, int nsc, ActRows x, int M,
                                             void* __restrict__ y, int ldy) {
  const int lane = threadIdx.x & 31, pair = blockIdx.x * 4 + (threadIdx.x >> 5), g = lane >> 2, t = lane & 3;
  if (pair >= npairs) return;
  const uint8_t* Wp = W + size_t(pair) * nsc * x4::kSuperB;
  for (int n0 = 0; n0 < M; n0 += 8) {
    const int r = n0 + g;
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    x4::pair_chain(Wp, nsc, r < M ? x.q + size_t(r) * x.ld : nullptr, lane, acc);
#pragma unroll
    for (int c = 0; c < 2; c++) {
      const int rr = n0 + 2 * t + c;
      if (rr >= M) continue;
      const float s = x.s[rr];
#pragma unroll
      for (int T = 0; T < 2; T++) {
        put<EPI>(y, size_t(rr) * ldy + 32 * pair + 16 * T + g, x4::out_f32(acc[T][c], s));
        put<EPI>(y, size_t(rr) * ldy + 32 * pair + 16 * T + g + 8, x4::out_f32(acc[T][2 + c], s));
      }
    }
  }
}

// prefill: grid (⌈npairs / 8⌉, ⌈M / 64⌉), 256 threads, pf::kSmem bytes (+ the fp32 output stage: 64 × 1040 B fits)
template <int EPI>
__global__ void __launch_bounds__(256, 1) k_pf(const uint8_t* __restrict__ W, int npairs, int nsc, ActRows x, int M,
                                               void* __restrict__ y, int ldy) {
  namespace pf = x4::pf;
  extern __shared__ __align__(16) uint8_t smem[];
  const uint8_t** rows = reinterpret_cast<const uint8_t**>(smem + pf::kST * pf::kStageB);
  float* ss = reinterpret_cast<float*>(smem + pf::kST * pf::kStageB + pf::kTok * 8);
  const int r0 = blockIdx.y * pf::kTok, nr = min(pf::kTok, M - r0), q0 = blockIdx.x * pf::kPairs;
  const int npv = min(pf::kPairs, npairs - q0);
  for (int r = threadIdx.x; r < pf::kTok; r += 256) {
    rows[r] = r < nr ? x.q + size_t(r0 + r) * x.ld : nullptr;
    ss[r] = r < nr ? x.s[r0 + r] : 0.f;
  }
  __syncthreads();
  const size_t pairB = size_t(nsc) * x4::kSuperB;
  float acc[4][4][4];
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int n = 0; n < 4; n++) acc[a][n][0] = acc[a][n][1] = acc[a][n][2] = acc[a][n][3] = 0.f;
  pf::tile_mma(smem, W + size_t(q0) * pairB, pairB, npv, rows, nsc, acc);
  // the outputs staged as fp32 [64][256 + 4] (local feature 32q + 16T + r), then stored a row's valid features
  constexpr int kYF = pf::kRows + 4;
  float* Y = reinterpret_cast<float*>(smem);
  {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, rq = warp & 3, th = warp >> 2, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int a = 0; a < 4; a++) {
      const int f = 32 * (2 * rq + (a >> 1)) + 16 * (a & 1) + g;
#pragma unroll
      for (int n = 0; n < 4; n++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
          const int tok = 32 * th + 8 * n + 2 * t + c;
          Y[tok * kYF + f] = x4::out_f32(acc[a][n][c], ss[tok]);
          Y[tok * kYF + f + 8] = x4::out_f32(acc[a][n][2 + c], ss[tok]);
        }
    }
  }
  __syncthreads();
  const int nf = 32 * npv;
  for (int c = threadIdx.x; c < nr * nf; c += 256) {
    const int r = c / nf, f = c % nf;
    put<EPI>(y, size_t(r0 + r) * ldy + 32 * q0 + f, Y[r * kYF + f]);
  }
}

// ---- dec2: k_dec's chain, a small-M schedule ------------------------------------------------------------------------
namespace d2 {
// a super-chunk's 8 A operands (k32 block j, tile T), converted once for all the call's token tiles
struct AOps {
  x4::AFrag a[4][2];
};
__device__ __forceinline__ void a_ops(const x4::Sc& c, AOps& o) {
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int T = 0; T < 2; T++) o.a[j][T] = x4::a_frag(c.w[2 * (j >> 1) + T], j & 1);
}
// one n8 token tile's stage of a super-chunk (k_dec's sc_mma before its promote): per weight tile T the 4 k32 MMAs in
// ascending k from 0 on the tile's B operands (x4::ldb: the lane's token row, nullptr = zeros)
__device__ __forceinline__ void stage(const AOps& o, const x4::BRow& b, float (&st)[2][4]) {
#pragma unroll
  for (int T = 0; T < 2; T++) st[T][0] = st[T][1] = st[T][2] = st[T][3] = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int T = 0; T < 2; T++) x4::mma(st[T], o.a[j][T], b.b[j][0], b.b[j][1]);
}
// a super-chunk in flight: its weights and — PB (≤ 2 token tiles) — its B operands with them (k_dec's form; more tiles
// load theirs at use, under the other tiles' MMAs)
template <int NT, bool PB>
struct Fl {
  x4::Sc c;
  x4::BRow b[PB ? NT : 1];
};
template <int NT, bool PB>
__device__ __forceinline__ void fl_load_b(Fl<NT, PB>& f, int sc, const uint8_t* const (&rows)[NT], int lane) {
  if constexpr (PB) {
#pragma unroll
    for (int n = 0; n < NT; n++) x4::ldb(f.b[n], rows[n], sc, lane & 3);
  }
}
template <int NT, bool PB>
__device__ __forceinline__ void fl_load(Fl<NT, PB>& f, const uint8_t* Wp, int sc, const uint8_t* const (&rows)[NT],
                                        int lane) {
  x4::sc_load(f.c, Wp + size_t(sc) * x4::kSuperB, lane);
  fl_load_b(f, sc, rows, lane);
}
// the tile's B operands of super-chunk sc: from the flight (PB) or loaded now
template <int NT, bool PB>
__device__ __forceinline__ const x4::BRow& fl_b(const Fl<NT, PB>& f, x4::BRow& tmp, int n, const uint8_t* row, int sc,
                                                int t) {
  if constexpr (PB) {
    return f.b[n];
  } else {
    x4::ldb(tmp, row, sc, t);
    return tmp;
  }
}
// PDL: launch_dependents at entry (a dependent behind may become resident and request its weights), wait before the
// first read of what the predecessors write (the activation rows, their scales) — the weights are requested before it
template <bool PDL>
__device__ __forceinline__ void pdl_go() {
  if constexpr (PDL) asm volatile("griddepcontrol.launch_dependents;\n" :::);
}
template <bool PDL>
__device__ __forceinline__ void pdl_wait() {
  if constexpr (PDL) asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
__device__ __forceinline__ void join(float (&acc)[2][4], const float (&st)[2][4], uint2 s) {  // k_dec's promote pair
  x4::promote(acc[0], st[0], gk::bf16_lo(s.x), gk::bf16_hi(s.x));
  x4::promote(acc[1], st[1], gk::bf16_lo(s.y), gk::bf16_hi(s.y));
}
}  // namespace d2

// grid (⌈npairs / PP⌉, ⌈M / 8·NT⌉), 32·S·PP threads (PP = 4 / S pairs a CTA, 1 for S ≥ 4); warp = (pair pp, split z).
// Pairs [0, np1) are W's (out y, ldy), [np1, npairs) W2's (out y2, ldy2, pair − np1); both nsc super-chunks a pair.
// S > 1: split z holds the stages of groups [z·nsc/S, (z + 1)·nsc/S) (≤ SG of them) and its scales, then the splits in
// turn continue the chain from the previous one's running sum (shared memory) — the last one stores.
template <int NT, int S, int SG, int D, bool PDL = false>  // PDL: a programmatic dependent (d2::pdl_*)
__global__ void __launch_bounds__(S >= 4 ? 32 * S : 128) k_dec2(const uint8_t* __restrict__ W, int npairs, int nsc0,
                                                                ActRows x0, int M, bf16* __restrict__ y, int ldy,
                                                                const uint8_t* __restrict__ W2, int np1, bf16* y2,
                                                                int ldy2, ActRows x2, int nsc2) {
  constexpr int PP = S >= 4 ? 1 : 4 / S;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int z = warp % S, pp = warp / S, pair = blockIdx.x * PP + pp;
  const bool live = pair < npairs;
  const bool sec = pair >= np1;
  const int pm = sec ? pair - np1 : pair, nsc = sec ? nsc2 : nsc0;  // (the second matrix: its own rows and k)
  const ActRows& x = sec ? x2 : x0;
  const uint8_t* Wp = (sec ? W2 : W) + size_t(pm) * nsc * x4::kSuperB;
  const int r0 = blockIdx.y * 8 * NT;
  const uint8_t* rows[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) rows[n] = r0 + 8 * n + g < M ? x.q + size_t(r0 + 8 * n + g) * x.ld : nullptr;
  float acc[NT][2][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int T = 0; T < 2; T++) acc[n][T][0] = acc[n][T][1] = acc[n][T][2] = acc[n][T][3] = 0.f;
  constexpr bool PB = NT <= 2;
  d2::pdl_go<PDL>();
  if constexpr (S == 1) {
    if (!live) {
      d2::pdl_wait<PDL>();
      return;
    }
    d2::Fl<NT, PB> f[D];
#pragma unroll
    for (int d = 0; d < D; d++)
      if (d < nsc) x4::sc_load(f[d].c, Wp + size_t(d) * x4::kSuperB, lane);
    d2::pdl_wait<PDL>();
#pragma unroll
    for (int d = 0; d < D; d++)
      if (d < nsc) d2::fl_load_b(f[d], d, rows, lane);
#pragma unroll 1
    for (int s0 = 0; s0 < nsc; s0 += D) {
#pragma unroll
      for (int d = 0; d < D; d++) {
        const int sc = s0 + d;
        if (sc < nsc) {
          d2::AOps o;
          d2::a_ops(f[d].c, o);
          const uint2 sg = f[d].c.s;
          if (sc + D < nsc) x4::sc_load(f[d].c, Wp + size_t(sc + D) * x4::kSuperB, lane);
          float st[NT][2][4];
          x4::BRow tmp;
#pragma unroll
          for (int n = 0; n < NT; n++) d2::stage(o, d2::fl_b(f[d], tmp, n, rows[n], sc, t), st[n]);
          if (sc + D < nsc) d2::fl_load_b(f[d], sc + D, rows, lane);
#pragma unroll
          for (int n = 0; n < NT; n++) d2::join(acc[n], st[n], sg);
        }
      }
    }
  } else {
    __shared__ float xs[PP][NT * 8][32];
    const int g0 = z * nsc / S, gw = (z + 1) * nsc / S - g0;
    float st[SG][NT][2][4];
    uint2 sg[SG];
    if (!live) d2::pdl_wait<PDL>();
    if (live) {
      d2::Fl<NT, PB> f[D];
#pragma unroll
      for (int d = 0; d < D; d++)
        if (d < gw) x4::sc_load(f[d].c, Wp + size_t(g0 + d) * x4::kSuperB, lane);
      d2::pdl_wait<PDL>();
#pragma unroll
      for (int d = 0; d < D; d++)
        if (d < gw) d2::fl_load_b(f[d], g0 + d, rows, lane);
#pragma unroll
      for (int i = 0; i < SG; i++) {
        if (i < gw) {
          d2::AOps o;
          d2::a_ops(f[i % D].c, o);
          sg[i] = f[i % D].c.s;
          if (i + D < gw) x4::sc_load(f[i % D].c, Wp + size_t(g0 + i + D) * x4::kSuperB, lane);
          x4::BRow tmp;
#pragma unroll
          for (int n = 0; n < NT; n++) d2::stage(o, d2::fl_b(f[i % D], tmp, n, rows[n], g0 + i, t), st[i][n]);
          if (i + D < gw) d2::fl_load_b(f[i % D], g0 + i + D, rows, lane);
        }
      }
    }
#pragma unroll 1
    for (int zz = 0; zz < S; zz++) {
      if (z == zz && live) {
        if (zz) {
#pragma unroll
          for (int n = 0; n < NT; n++)
#pragma unroll
            for (int v = 0; v < 8; v++) acc[n][v >> 2][v & 3] = xs[pp][8 * n + v][lane];
        }
#pragma unroll
        for (int i = 0; i < SG; i++)
          if (i < gw) {
#pragma unroll
            for (int n = 0; n < NT; n++) d2::join(acc[n], st[i][n], sg[i]);
          }
        if (zz + 1 < S) {
#pragma unroll
          for (int n = 0; n < NT; n++)
#pragma unroll
            for (int v = 0; v < 8; v++) xs[pp][8 * n + v][lane] = acc[n][v >> 2][v & 3];
        }
      }
      if (zz + 1 < S) __syncthreads();
    }
    if (z != S - 1 || !live) return;
  }
  bf16* yo = sec ? y2 : y;
  const int ld = sec ? ldy2 : ldy;
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int c = 0; c < 2; c++) {
      const int rr = r0 + 8 * n + 2 * t + c;
      if (rr >= M) continue;
      const float s = x.s[rr];
#pragma unroll
      for (int T = 0; T < 2; T++) {
        yo[size_t(rr) * ld + 32 * pm + 16 * T + g] = __float2bfloat16_rn(x4::out_f32(acc[n][T][c], s));
        yo[size_t(rr) * ld + 32 * pm + 16 * T + g + 8] = __float2bfloat16_rn(x4::out_f32(acc[n][T][2 + c], s));
      }
    }
}

// dec3 (gemm_dec2's split for more rows, Dec2::S < 0): one pair a CTA, S warps, the pair's groups round-robin — warp z
// takes groups z, z + S, … (round r: g = rS + z). Each round every warp computes its group's stage for all NT token
// tiles (weights / B operands D rounds ahead), then the round's S stages join the running sum in g order: the owner of
// g reads the sum from shared memory, does k_dec's promote, writes it back, one barrier a group — k_dec's chain in k
// order with one stage a warp held (any NT). The owner of the last group stores.
template <int NT, int S, int D, bool PDL = false>
__global__ void __launch_bounds__(32 * S) k_dec3(const uint8_t* __restrict__ W, int npairs, int nsc0, ActRows x0,
                                                 int M, bf16* __restrict__ y, int ldy, const uint8_t* __restrict__ W2,
                                                 int np1, bf16* y2, int ldy2, ActRows x2, int nsc2) {
  __shared__ float xs[NT * 8][32];
  const int z = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, pair = blockIdx.x;
  const bool sec = pair >= np1;
  const int pm = sec ? pair - np1 : pair, nsc = sec ? nsc2 : nsc0;
  const ActRows& x = sec ? x2 : x0;
  const uint8_t* Wp = (sec ? W2 : W) + size_t(pm) * nsc * x4::kSuperB;
  const int r0 = blockIdx.y * 8 * NT;
  const uint8_t* rows[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) rows[n] = r0 + 8 * n + g < M ? x.q + size_t(r0 + 8 * n + g) * x.ld : nullptr;
  constexpr bool PB = NT <= 2;
  const int R = (nsc + S - 1) / S;
  d2::pdl_go<PDL>();
  d2::Fl<NT, PB> f[D];
#pragma unroll
  for (int d = 0; d < D; d++)
    if (d * S + z < nsc) x4::sc_load(f[d].c, Wp + size_t(d * S + z) * x4::kSuperB, lane);
  d2::pdl_wait<PDL>();
#pragma unroll
  for (int d = 0; d < D; d++)
    if (d * S + z < nsc) d2::fl_load_b(f[d], d * S + z, rows, lane);
  float acc[NT][2][4];
#pragma unroll 1
  for (int r0d = 0; r0d < R; r0d += D) {
#pragma unroll
    for (int d = 0; d < D; d++) {
      const int r = r0d + d;
      if (r >= R) break;
      const int gz = r * S + z;
      float st[NT][2][4];
      uint2 sg = make_uint2(0u, 0u);
      if (gz < nsc) {
        d2::AOps o;
        d2::a_ops(f[d].c, o);
        sg = f[d].c.s;
        const int gn = gz + D * S;
        if (gn < nsc) x4::sc_load(f[d].c, Wp + size_t(gn) * x4::kSuperB, lane);
        x4::BRow tmp;
#pragma unroll
        for (int n = 0; n < NT; n++) d2::stage(o, d2::fl_b(f[d], tmp, n, rows[n], gz, t), st[n]);
        if (gn < nsc) d2::fl_load_b(f[d], gn, rows, lane);
      }
      const int ge = min(nsc, (r + 1) * S);  // the round's groups r·S … ge − 1, in order
      for (int gg = r * S; gg < ge; gg++) {
        if (gg == gz) {
          if (gg == 0) {
#pragma unroll
            for (int n = 0; n < NT; n++)
#pragma unroll
              for (int T = 0; T < 2; T++) acc[n][T][0] = acc[n][T][1] = acc[n][T][2] = acc[n][T][3] = 0.f;
          } else {
#pragma unroll
            for (int n = 0; n < NT; n++)
#pragma unroll
              for (int v = 0; v < 8; v++) acc[n][v >> 2][v & 3] = xs[8 * n + v][lane];
          }
#pragma unroll
          for (int n = 0; n < NT; n++) d2::join(acc[n], st[n], sg);
          if (gg + 1 < nsc) {
#pragma unroll
            for (int n = 0; n < NT; n++)
#pragma unroll
              for (int v = 0; v < 8; v++) xs[8 * n + v][lane] = acc[n][v >> 2][v & 3];
          }
        }
        if (gg + 1 < nsc) __syncthreads();
      }
    }
  }
  if (z != (nsc - 1) % S) return;
  bf16* yo = sec ? y2 : y;
  const int ld = sec ? ldy2 : ldy;
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int c = 0; c < 2; c++) {
      const int rr = r0 + 8 * n + 2 * t + c;
      if (rr >= M) continue;
      const float s = x.s[rr];
#pragma unroll
      for (int T = 0; T < 2; T++) {
        yo[size_t(rr) * ld + 32 * pm + 16 * T + g] = __float2bfloat16_rn(x4::out_f32(acc[n][T][c], s));
        yo[size_t(rr) * ld + 32 * pm + 16 * T + g + 8] = __float2bfloat16_rn(x4::out_f32(acc[n][T][2 + c], s));
      }
    }
}

// ---- host ---------------------------------------------------------------------------------------------------------------
// A linear from its device checkpoint bytes on this rank (codes [n][k/2], scales bf16 [n][k/128]; x4::Src strides) →
// the packed copy (device; the source may be freed after the stream reaches it)
inline Lin make(const x4::Src& m, int n, int k, cudaStream_t s) {
  if (n <= 0 || k <= 0 || n % 32 || k % 128) qlog::fail("gemm_i4", "shape %d×%d (n %% 32, k %% 128)", n, k);
  Lin L;
  L.n = n, L.k = k, L.npairs = n / 32, L.nsc = k / 128;
  CUDA_CHECK(cudaMalloc(&L.w, size_t(L.npairs) * L.nsc * x4::kSuperB));
  x4::PackJob j;
  j.a = m, j.npairs = L.npairs, j.nsc = L.nsc, j.gu = false, j.dst = L.w;
  x4::pack(j, s);
  return L;
}
inline void free(Lin& L) {
  if (L.w) cudaFree(L.w);
  L = Lin{};
}
// x bf16 [M][ldx] (first L.k) → q [M][ldq], s [M]: the official per-token rule
inline void act(const bf16* x, int ldx, int M, int k, uint8_t* q, int ldq, float* s, cudaStream_t st) {
  x4::act_tok(x, ldx, M, k, q, ldq, s, st);
}
// one call: kind 0 = dec (M ≤ 128), 1 = prefill; y [M][ldy] (bf16 for kBf16, else fp32)
inline void gemm(int kind, const Lin& L, const ActRows& x, int M, void* y, int ldy, int epi, cudaStream_t s) {
  if (M <= 0) return;
  if (kind == 0) {
    if (M > 128) qlog::fail("gemm_i4", "dec kind with %d rows (≤ 128)", M);
    const dim3 grid((L.npairs + 3) / 4);
    if (epi == kBf16) k_dec<kBf16><<<grid, 128, 0, s>>>(L.w, L.npairs, L.nsc, x, M, y, ldy);
    else if (epi == kF32) k_dec<kF32><<<grid, 128, 0, s>>>(L.w, L.npairs, L.nsc, x, M, y, ldy);
    else k_dec<kAddF32><<<grid, 128, 0, s>>>(L.w, L.npairs, L.nsc, x, M, y, ldy);
  } else {
    const dim3 grid((L.npairs + 7) / 8, (M + 63) / 64);
    auto go = [&](auto kern) {
      CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, x4::pf::kSmem));
      kern<<<grid, 256, x4::pf::kSmem, s>>>(L.w, L.npairs, L.nsc, x, M, y, ldy);
    };
    if (epi == kBf16) go(k_pf<kBf16>);
    else if (epi == kF32) go(k_pf<kF32>);
    else go(k_pf<kAddF32>);
  }
}

// dec2 (bf16 out, M ≤ 128): y = x · Lᵀ and, L2 non-null (same k), y2 = x · L2ᵀ in the same launch. Schedule (any
// choice gives k_dec's bits): NT n8 token tiles a CTA (1 … 4; ⌈M / 8·NT⌉ CTAs along y read the same weights, the later
// ones from L2), S warps a pair (1 / 2 / 4 / 8; S > 1 needs ⌈nsc / S⌉ · NT ≤ 12 stages a lane, NT ≤ 2), D super-chunks
// in flight a warp (2 / 4); S < 0: dec3 with −S warps a pair. 0: the rule (dec2_rule; measured 12-26 at Hy4.1's drafter
// shapes, one GPU, L2-cold calls): ≤ 16 rows on < 1024 pairs: S 4 (8 where 4's stages do not fit), D 4 — 4–8× the
// warps of a narrow matrix; ≤ 16 rows on a wide matrix: S 1, D 2 at one tile; more rows: dec3, 2 warps a pair from 256
// pairs, else 4, D 2 (at 28 rows S 1 / NT 4 was compute-latency-bound — one warp a pair walking every super-chunk ×
// 4 tiles: with the weight stream knocked out still 1.6–1.8× the byte floor; dec3 −25–32 %; K splits holding stages at
// NT 1 / 2 and narrower S 1 CTAs were slower).
struct Dec2 {
  int S = 0, D = 0, NT = 0;
  bool pdl = false;  // a programmatic dependent launch (Hy4.1 P3212)
};
// a launch with the programmatic stream serialization attribute (pdl) or a plain one
template <typename... P, typename... A>
inline void dec2_launch(bool pdl, void (*k)(P...), dim3 grid, dim3 block, cudaStream_t s, A... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{grid, block, 0, s, at, pdl ? 1u : 0u};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<P>(args)...));
}
inline Dec2 dec2_rule(int npairs, int nsc, int M, Dec2 c) {
  const int nt = std::min(4, (M + 7) / 8);
  if (!c.S && M > 16) c.S = npairs >= 256 ? -2 : -4;  // dec3 (its D 2, NT ⌈M / 8⌉)
  if (c.S < 0) return c;
  if (!c.S) c.S = npairs >= 1024 || nsc < 4 ? 1 : (nsc + 3) / 4 * nt <= 12 ? 4 : 8;
  if (!c.NT) c.NT = nt;
  if (!c.D) c.D = c.S == 1 && c.NT == 1 ? 2 : 4;
  return c;
}
template <int NT, int S, int SG, int D>
inline void dec2_go(const Lin& L, const Lin* L2, const ActRows& x, int M, bf16* y, int ldy, bf16* y2, int ldy2,
                    cudaStream_t s, bool pdl, const ActRows* x2) {
  constexpr int PP = S >= 4 ? 1 : 4 / S;
  const int np = L.npairs + (L2 ? L2->npairs : 0);
  const dim3 grid((np + PP - 1) / PP, (M + 8 * NT - 1) / (8 * NT));
  if (pdl)
    dec2_launch(true, k_dec2<NT, S, SG, D, true>, grid, dim3(32 * S * PP), s, L.w, np, L.nsc, x, M, y, ldy,
                L2 ? L2->w : nullptr, L.npairs, y2, ldy2, x2 ? *x2 : x, L2 ? L2->nsc : L.nsc);
  else
    k_dec2<NT, S, SG, D><<<grid, 32 * S * PP, 0, s>>>(L.w, np, L.nsc, x, M, y, ldy, L2 ? L2->w : nullptr, L.npairs,
                                                      y2, ldy2, x2 ? *x2 : x, L2 ? L2->nsc : L.nsc);
}
template <int NT, int S, int D>
inline void dec2_sg(int gw, const Lin& L, const Lin* L2, const ActRows& x, int M, bf16* y, int ldy, bf16* y2, int ldy2,
                    cudaStream_t s, bool pdl, const ActRows* x2) {
  if constexpr (S == 1) {
    dec2_go<NT, 1, 1, D>(L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);
  } else {
    if (gw <= 3) dec2_go<NT, S, 3, D>(L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);
    else if constexpr (NT == 1) {
      if (gw <= 6) dec2_go<NT, S, 6, D>(L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);
      else dec2_go<NT, S, 12, D>(L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);
    } else {
      dec2_go<NT, S, 6, D>(L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);  // (gw · NT ≤ 12: gw ≤ 6)
    }
  }
}
template <int NT, int D>
inline void dec2_s(int S, int gw, const Lin& L, const Lin* L2, const ActRows& x, int M, bf16* y, int ldy, bf16* y2,
                   int ldy2, cudaStream_t s, bool pdl, const ActRows* x2) {
  if constexpr (NT > 2) {
    dec2_sg<NT, 1, D>(gw, L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);
  } else {
    if (S == 1) dec2_sg<NT, 1, D>(gw, L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);
    else if (S == 2) dec2_sg<NT, 2, D>(gw, L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);
    else if (S == 4) dec2_sg<NT, 4, D>(gw, L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);
    else dec2_sg<NT, 8, D>(gw, L, L2, x, M, y, ldy, y2, ldy2, s, pdl, x2);
  }
}
template <int NT, int D>
inline void dec3_s(int S, const Lin& L, const Lin* L2, const ActRows& x, int M, bf16* y, int ldy, bf16* y2, int ldy2,
                   cudaStream_t s, bool pdl, const ActRows* x2) {
  const int np = L.npairs + (L2 ? L2->npairs : 0);
  const dim3 grid(np, (M + 8 * NT - 1) / (8 * NT));
  auto go = [&](auto kern, auto kpdl, int w) {
    if (pdl)
      dec2_launch(true, kpdl, grid, dim3(32 * w), s, L.w, np, L.nsc, x, M, y, ldy, L2 ? L2->w : nullptr, L.npairs, y2,
                  ldy2, x2 ? *x2 : x, L2 ? L2->nsc : L.nsc);
    else
      kern<<<grid, 32 * w, 0, s>>>(L.w, np, L.nsc, x, M, y, ldy, L2 ? L2->w : nullptr, L.npairs, y2, ldy2,
                                   x2 ? *x2 : x, L2 ? L2->nsc : L.nsc);
  };
  if (S == 2) go(k_dec3<NT, 2, D>, k_dec3<NT, 2, D, true>, 2);
  else if (S == 4) go(k_dec3<NT, 4, D>, k_dec3<NT, 4, D, true>, 4);
  else go(k_dec3<NT, 8, D>, k_dec3<NT, 8, D, true>, 8);
}
// x2 (with L2): the second matrix's own activation rows (any k) — null: x (then L2's k must be L's)
inline void gemm_dec2(const Lin& L, const Lin* L2, const ActRows& x, int M, bf16* y, int ldy, bf16* y2, int ldy2,
                      cudaStream_t s, Dec2 c = {}, const ActRows* x2 = nullptr) {
  if (M <= 0) return;
  if (M > 128) qlog::fail("gemm_i4", "dec2 with %d rows (≤ 128)", M);
  if (L2 && !x2 && L2->k != L.k) qlog::fail("gemm_i4", "dec2 pair: k %d and %d on one activation", L.k, L2->k);
  const int nmax = std::max(L.nsc, L2 ? L2->nsc : 0);
  c = dec2_rule(L.npairs + (L2 ? L2->npairs : 0), nmax, M, c);
  if (c.S < 0) {  // dec3: −S warps a pair, the groups round-robin
    const int S3 = -c.S, NT = c.NT ? c.NT : std::min(4, (M + 7) / 8), D = c.D ? c.D : 2;
    if ((S3 != 2 && S3 != 4 && S3 != 8) || (D != 2 && D != 4) || NT < 1 || NT > 4)
      qlog::fail("gemm_i4", "dec3 schedule S %d, D %d, NT %d", S3, D, NT);
    auto go3 = [&](auto nt) {
      constexpr int T = decltype(nt)::value;
      if (D == 2) dec3_s<T, 2>(S3, L, L2, x, M, y, ldy, y2, ldy2, s, c.pdl, x2);
      else dec3_s<T, 4>(S3, L, L2, x, M, y, ldy, y2, ldy2, s, c.pdl, x2);
    };
    if (NT == 1) go3(std::integral_constant<int, 1>{});
    else if (NT == 2) go3(std::integral_constant<int, 2>{});
    else if (NT == 3) go3(std::integral_constant<int, 3>{});
    else go3(std::integral_constant<int, 4>{});
    return;
  }
  const int gw = (nmax + c.S - 1) / c.S;
  if ((c.S != 1 && c.S != 2 && c.S != 4 && c.S != 8) || (c.D != 2 && c.D != 4) || c.NT < 1 || c.NT > 4 ||
      (c.S > 1 && (c.NT > 2 || gw * c.NT > 12)))
    qlog::fail("gemm_i4", "dec2 schedule S %d, D %d, NT %d (%d groups a warp)", c.S, c.D, c.NT, gw);
  auto go = [&](auto nt) {
    constexpr int T = decltype(nt)::value;
    if (c.D == 2) dec2_s<T, 2>(c.S, gw, L, L2, x, M, y, ldy, y2, ldy2, s, c.pdl, x2);
    else dec2_s<T, 4>(c.S, gw, L, L2, x, M, y, ldy, y2, ldy2, s, c.pdl, x2);
  };
  if (c.NT == 1) go(std::integral_constant<int, 1>{});
  else if (c.NT == 2) go(std::integral_constant<int, 2>{});
  else if (c.NT == 3) go(std::integral_constant<int, 3>{});
  else go(std::integral_constant<int, 4>{});
}

}  // namespace PLUS_NS::gk::i4
