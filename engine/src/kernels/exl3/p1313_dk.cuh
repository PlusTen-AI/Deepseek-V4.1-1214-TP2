// p1313_dk.cuh — P1313 exl3_dk (included by exl3_impl.cuh after p1312_tk.cuh): dec-kind calls of 1 … 64 rows (verify /
// draft steps) of the split shapes (S > 1) with ≤ 16384 outputs, given a workspace, where its table (P1313's, or P1319
// exl3_dk2's) takes them — instead of the fused kernel (≤ 16 rows: P1301 / P1302 / P1307) and P1309's mid kernels;
// P1320 exl3_dkn: several such calls of one bits as one launch of each kernel (run_n, exl3_linear_n); P1324 exl3_dkt:
// its calls of 17 … 24 rows with the MMA turned over (gemm_cta_t: 3 MMAs a tile and k step instead of 4).
// The decode stream there is short of requests in flight: a few register tiles a warp (≤ 5 KB a CTA), nothing while a
// CTA rotates its rows, and each CTA rotates the whole group range of every row again (cost ∝ rows × column blocks);
// past 8 rows the fused kernel loses P1307's two-tile loads, past 16 the mid kernels read the weights with one-tile
// loads in 1.1 waves. Here:
//   1. rot_kernel: xh of the M rows (rows past M up to the 16-row tile: zeros) once, into ws as A fragments
//      [k tile][row tile][32 lanes] uint4 (P1309's layout; rot128's arithmetic, every unit's loads first) — a
//      programmatic dependent that lets the GEMM launch at once;
//   2. gemm_kernel: CTA = column block nb (4 warps × 2 column tiles, P1307's two-tile v4 load staged in shared
//      memory, lane_load + lane_frag) × group s, all row tiles of the call (≤ 4): the weight stream starts before
//      griddepcontrol.wait — PF tile pairs a warp in registers plus the block's next `pfa` k rows (8 tiles,
//      contiguous) as L2 bulk prefetches, one row more each k step (DRAM no longer waits on the CTA's registers or on
//      the rotation); the A fragments from ws (L1, PA steps ahead); per (row tile, 8 columns) one fp32 MMA chain over
//      the group's k16 tiles ascending from +0 (the same mma.m16n8k16 on the same A and B registers as every dec
//      path); the group's partial rows to ws;
//   3. P1301's finish_kernel (P1303 form): v = G0, v += G1, … in order, the output transform.
// Same chain, same order: same bits as every dec path (exl3_dense.h); a row's bits never depend on M or the other rows.
// Measured no faster (test_exl3d.py --dk, 12-07): the CTA rotating its own rows instead of 1; the groups summed by the
// column block's last CTA (an atomic count) instead of 3; L2 prefetch 0 / 8 / 16 k rows ahead instead of 4.
#pragma once

namespace PLUS_NS {
namespace {
namespace dk {

constexpr int kMaxRows = 64, kWarps = 4, NTH = 32 * kWarps;  // CTA: 4 warps of 2 column tiles (a 128-column block)
constexpr int RW = 8, RU = 4;                                // rot_kernel: warps a CTA, units a warp (loads first)
int g_pfa = 4;  // L2 prefetch: k rows ahead of the register stream (tests: exl3_test_dk)
int g_rot = 0;  // 0 the table (rows, config), 1 any call ≤ 64 rows · Cfg, 2 any call · Cfg LITE at one row tile (tests)

__device__ __forceinline__ void l2pf(const uint32_t* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}

// rot128 (fmt_exl3.cuh) in two halves, its loads first: the same products, butterflies and roundings
template <class XT>
__device__ __forceinline__ void rot_ld(const XT* xrow, const half* suh, int k0, int lane, float (&v)[4], float (&s)[4]) {
  load4(xrow + k0 + 4 * lane, v);
  load4(suh + k0 + 4 * lane, s);
}
__device__ __forceinline__ void rot_do(float (&v)[4], const float (&s)[4], int lane, uint32_t (&h)[2]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
  const half2 a = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
  const half2 b = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
  h[0] = *reinterpret_cast<const uint32_t*>(&a);
  h[1] = *reinterpret_cast<const uint32_t*>(&b);
}

struct RArgs {
  const void* x;
  const half* suh;
  uint32_t* xf;  // [in/16][mt][32 lanes] uint4
  int ldx, in, M, mt;
};

// unit u = (row, 128-block): warp w0 + j · (all warps), j < RU, every unit's loads before any butterfly; the A
// fragment slot of (row, k) as the fused kernel's: lane (r & 7)·4 + (k & 7)/2, register (r ≥ 8) + 2 (k & 15 ≥ 8)
template <class XT, bool PDL>
__global__ void __launch_bounds__(32 * RW) rot_kernel(RArgs a) {
  if constexpr (PDL) pdl_launch(), pdl_wait();  // the GEMM may launch (its weight stream) while this one waits
  const int lane = threadIdx.x & 31, nbk = a.in / 128, n = a.mt * 16 * nbk;
  const int w0 = int(blockIdx.x) * RW + (threadIdx.x >> 5), nw = int(gridDim.x) * RW;
  float v[RU][4], s[RU][4];
#pragma unroll
  for (int j = 0; j < RU; ++j) {
    const int u = w0 + j * nw, r = u / nbk;
#pragma unroll
    for (int e = 0; e < 4; ++e) v[j][e] = 0.f, s[j][e] = 0.f;
    if (u < n && r < a.M) rot_ld(static_cast<const XT*>(a.x) + size_t(r) * a.ldx, a.suh, u % nbk * 128, lane, v[j], s[j]);
  }
#pragma unroll
  for (int j = 0; j < RU; ++j) {
    const int u = w0 + j * nw, r = u / nbk;
    if (u >= n) break;  // warp-uniform
    uint32_t h[2] = {0u, 0u};
    if (r < a.M) rot_do(v[j], s[j], lane, h);
    const int k = u % nbk * 128 + 4 * lane, kk = k & 15, rr = r & 15;
    const int ln = (rr & 7) * 4 + ((kk & 7) >> 1), reg = (rr >> 3) + 2 * (kk >> 3);
    uint32_t* f = a.xf + (size_t(k >> 4) * a.mt + (r >> 4)) * 128;
    f[ln * 4 + reg] = h[0];        // k, k+1
    f[(ln + 1) * 4 + reg] = h[1];  // k+2, k+3
  }
}

struct GArgs {
  const uint32_t* t;  // trellis words
  const uint4* xf;    // [in/16][mt][32] A fragments (rot_kernel)
  float* z;           // the groups' partials [S][M][out]
  int M, mt, out, S, T, pfa;
  long long ks;       // words between k tiles
};

// LITE (one row tile): fewer registers for more CTAs an SM — grids of more than 4 CTAs an SM in one wave
template <int MT, bool LITE>
struct Cfg {
  static constexpr int PF = LITE ? 4 : MT <= 2 ? 8 : 4;  // tile pairs a warp in registers
  static constexpr int PA = LITE ? 2 : MT == 1 ? 4 : 2;  // k steps of A fragments ahead
  static constexpr int MB = LITE ? 6 : MT <= 3 ? 4 : 3;  // CTAs an SM (registers)
};

// CTA bx = nb · S + s of the call; MT = the call's row tiles
template <int K, int MT, bool LITE>
__device__ __forceinline__ void gemm_cta(const GArgs& a, int bx) {
  constexpr int TW = 8 * K, LW = lane_words<K>(), PF = Cfg<MT, LITE>::PF, PA = Cfg<MT, LITE>::PA;
  constexpr uint32_t RB = 8 * TW * 4;  // bytes of a block's k row: 8 tiles
  static_assert(PF % PA == 0, "A ring aligned with the unrolled k steps");
  __shared__ __align__(16) uint32_t stg[kWarps][2 * TW];
  const int S = a.S, T = a.T, s = bx % S, nb = bx / S;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const size_t ks = size_t(a.ks);
  const uint32_t* rp = a.t + size_t(s * T) * ks + size_t(nb) * 8 * TW;  // the block's k row s·T
  const uint32_t* tp = rp + size_t(2 * warp) * TW;                       // this warp's two tiles

  // the weight stream first (it does not depend on x): PF pairs in registers, then k rows [PF, PF + pfa) into L2
  uint4 buf[PF];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) w2::load2<K>(tp + d * ks, lane, buf[d]);
  if (threadIdx.x == 0)
    for (int i = PF; i < min(T, PF + a.pfa); ++i) l2pf(rp + i * ks, RB);
  pdl_wait();

  const uint4* xa = a.xf + size_t(s) * T * a.mt * 32 + lane;
  uint4 ab[PA][MT];
#pragma unroll
  for (int p = 0; p < PA; ++p)
#pragma unroll
    for (int r = 0; r < MT; ++r)
      if (p < T) ab[p][r] = xa[(size_t(p) * a.mt + r) * 32];
  float acc[MT][4][4];
#pragma unroll
  for (int r = 0; r < MT; ++r)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][n][e] = 0.f;

  uint32_t* st = stg[warp];
#pragma unroll 1
  for (int i0 = 0; i0 < T; i0 += PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int i = i0 + d;
      if (i < T) {
        if (4 * K >= 32 || lane < 4 * K) reinterpret_cast<uint4*>(st)[lane] = buf[d];
        __syncwarp();
        if (i + PF < T) w2::load2<K>(tp + (i + PF) * ks, lane, buf[d]);
        if (threadIdx.x == 0 && a.pfa && i + PF + a.pfa < T) l2pf(rp + (i + PF + a.pfa) * ks, RB);
        uint32_t w0[LW], w1[LW], b[4][2];
        lane_load<K>(st, lane, w0);
        lane_load<K>(st + TW, lane, w1);
        __syncwarp();  // the staging row is free again
        lane_frag<K>(w0, lane, b[0], b[1]);  // tile 2w: columns 0–7, 8–15
        lane_frag<K>(w1, lane, b[2], b[3]);  // tile 2w + 1
        const int q = d % PA;  // i % PA (PF % PA == 0): static after unrolling
#pragma unroll
        for (int r = 0; r < MT; ++r) {
          const uint32_t af[4] = {ab[q][r].x, ab[q][r].y, ab[q][r].z, ab[q][r].w};
#pragma unroll
          for (int n = 0; n < 4; ++n) mma(acc[r][n], af, b[n]);
        }
        if (i + PA < T)
#pragma unroll
          for (int r = 0; r < MT; ++r) ab[q][r] = xa[(size_t(i + PA) * a.mt + r) * 32];
      }
    }
  }
  pdl_launch();  // the finish kernel (a programmatic dependent) may launch; it reads z after this grid completes
  const int col = nb * 128 + warp * 32 + 2 * t4;
#pragma unroll
  for (int r = 0; r < MT; ++r) {  // this group's partial rows (< M), straight from the fragments
    const int m = r * 16 + g;
    float* Z = a.z + (size_t(s) * a.M + m) * a.out + col;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      if (m < a.M) *reinterpret_cast<float2*>(Z + 8 * n) = make_float2(acc[r][n][0], acc[r][n][1]);
      if (m + 8 < a.M) *reinterpret_cast<float2*>(Z + 8 * size_t(a.out) + 8 * n) = make_float2(acc[r][n][2], acc[r][n][3]);
    }
  }
}
template <int K, int MT, bool LITE>
__global__ void __launch_bounds__(NTH, Cfg<MT, LITE>::MB) gemm_kernel(GArgs a) {
  gemm_cta<K, MT, LITE>(a, int(blockIdx.x));
}

// P1324 exl3_dkt (17 … 24 rows): gemm_cta's CTA (column block nb × group s, warp w its tiles 2w and 2w + 1, the same
// weight stream, staging and decode) with the MMA turned over: a tile is the A operand (m16 = its 16 columns:
// lane_frag's B fragments b0 (columns 0–7) and b1 (8–15) are the tile's A fragment of Wᵀ, registers {b0[0], b1[0],
// b0[1], b1[1]}), 8 rows the B operand (n8: rows 0–7 of a row tile = its A fragment's registers {x, z}, rows 8–15
// {y, w}) — NT = ⌈M / 8⌉ = 3 MMAs a tile and k step instead of gemm_cta's 2 · ⌈M / 16⌉ = 4 (the second row tile's
// MMAs ran with 1 … 8 real rows of 16). Each output gets the same 16 products of the same k16 step added to the same
// fp32 accumulator, step by step ascending from +0: the same chain (mma's sum over k does not depend on the operand
// side; test_exl3d.py --dsv41: bitwise == every other dec path). D (16 columns × 8 rows): lane (g, t4) holds column g
// (d0, d1; +8 in d2, d3) of rows 2t4, 2t4 + 1. Configs L: 0 Cfg's standard one (PF 8, ≤ 128 registers: 4 CTAs an SM),
// 1 / 2 LITE (PF 4; ≤ 102 / 80 registers: 5 / 6 CTAs an SM)
template <int NT, int L>
struct CfgT {
  static constexpr int PF = L ? 4 : 8;
  static constexpr int PA = NT == 1 && !L ? 4 : 2;
  static constexpr int MB = L == 0 ? 4 : L == 1 ? 5 : 6;
};
template <int K, int NT, int L>
__device__ __forceinline__ void gemm_cta_t(const GArgs& a, int bx) {
  constexpr int MT = (NT + 1) / 2, TW = 8 * K, LW = lane_words<K>(), PF = CfgT<NT, L>::PF, PA = CfgT<NT, L>::PA;
  constexpr uint32_t RB = 8 * TW * 4;
  static_assert(PF % PA == 0, "A ring aligned with the unrolled k steps");
  __shared__ __align__(16) uint32_t stg[kWarps][2 * TW];
  const int S = a.S, T = a.T, s = bx % S, nb = bx / S;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const size_t ks = size_t(a.ks);
  const uint32_t* rp = a.t + size_t(s * T) * ks + size_t(nb) * 8 * TW;
  const uint32_t* tp = rp + size_t(2 * warp) * TW;

  uint4 buf[PF];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) w2::load2<K>(tp + d * ks, lane, buf[d]);
  if (threadIdx.x == 0)
    for (int i = PF; i < min(T, PF + a.pfa); ++i) l2pf(rp + i * ks, RB);
  pdl_wait();

  const uint4* xa = a.xf + size_t(s) * T * a.mt * 32 + lane;
  uint4 ab[PA][MT];
#pragma unroll
  for (int p = 0; p < PA; ++p)
#pragma unroll
    for (int r = 0; r < MT; ++r)
      if (p < T) ab[p][r] = xa[(size_t(p) * a.mt + r) * 32];
  float acc[2][NT][4];
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[c][j][e] = 0.f;

  uint32_t* st = stg[warp];
#pragma unroll 1
  for (int i0 = 0; i0 < T; i0 += PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int i = i0 + d;
      if (i < T) {
        if (4 * K >= 32 || lane < 4 * K) reinterpret_cast<uint4*>(st)[lane] = buf[d];
        __syncwarp();
        if (i + PF < T) w2::load2<K>(tp + (i + PF) * ks, lane, buf[d]);
        if (threadIdx.x == 0 && a.pfa && i + PF + a.pfa < T) l2pf(rp + (i + PF + a.pfa) * ks, RB);
        uint32_t w0[LW], w1[LW], b[4][2];
        lane_load<K>(st, lane, w0);
        lane_load<K>(st + TW, lane, w1);
        __syncwarp();
        lane_frag<K>(w0, lane, b[0], b[1]);
        lane_frag<K>(w1, lane, b[2], b[3]);
        const uint32_t wa[2][4] = {{b[0][0], b[1][0], b[0][1], b[1][1]}, {b[2][0], b[3][0], b[2][1], b[3][1]}};
        const int q = d % PA;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 f = ab[q][j >> 1];
          const uint32_t xb[2] = {(j & 1) ? f.y : f.x, (j & 1) ? f.w : f.z};
          mma(acc[0][j], wa[0], xb);
          mma(acc[1][j], wa[1], xb);
        }
        if (i + PA < T)
#pragma unroll
          for (int r = 0; r < MT; ++r) ab[q][r] = xa[(size_t(i + PA) * a.mt + r) * 32];
      }
    }
  }
  pdl_launch();
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int col = nb * 128 + warp * 32 + 16 * c + g;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int m = 8 * j + 2 * t4;
      float* Z = a.z + (size_t(s) * a.M + m) * a.out + col;
      if (m < a.M) Z[0] = acc[c][j][0], Z[8] = acc[c][j][2];
      if (m + 1 < a.M) Z[a.out] = acc[c][j][1], Z[a.out + 8] = acc[c][j][3];
    }
  }
}
template <int K, int NT, int L>
__global__ void __launch_bounds__(NTH, CfgT<NT, L>::MB) gemm_kernel_t(GArgs a) {
  gemm_cta_t<K, NT, L>(a, int(blockIdx.x));
}

// P1320 exl3_dkn: up to kMaxN linears of one bits in one call (exl3_linear_n) — member i's CTAs are [c0[i], c0[i+1])
// of one grid, its rotation units [u0[i], u0[i+1]) of one rotation launch, its rows (z) of one finish launch (grid z
// = member); each member's chain, groups and sums are its own call's (gemm_cta, rot_ld / rot_do, the finish's order)
constexpr int kMaxN = 4;
struct GArgsN {
  GArgs g[kMaxN];
  int c0[kMaxN + 1];
  int n;
};
template <int K, int MT, bool LITE>
__global__ void __launch_bounds__(NTH, Cfg<MT, LITE>::MB) gemm_kernel_n(GArgsN a) {
  const int bx = int(blockIdx.x);
  GArgs g = a.g[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < a.n && bx >= a.c0[j]) g = a.g[j], base = a.c0[j];
  gemm_cta<K, MT, LITE>(g, bx - base);
}
// the member of grid CTA bx (its args) and the CTA's index in the member (P1324's form of run_n)
__device__ __forceinline__ int member_of(const GArgsN& a, int bx, GArgs& g) {
  g = a.g[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < a.n && bx >= a.c0[j]) g = a.g[j], base = a.c0[j];
  return bx - base;
}
template <int K, int NT, int L>
__global__ void __launch_bounds__(NTH, CfgT<NT, L>::MB) gemm_kernel_n_t(GArgsN a) {
  GArgs g;
  const int b = member_of(a, int(blockIdx.x), g);
  gemm_cta_t<K, NT, L>(g, b);
}
struct RArgsN {
  RArgs r[kMaxN];
  int u0[kMaxN + 1];
  int n, units;
};
// rot_kernel over the members' units (member by unit index), every unit's loads before any butterfly
template <class XT, bool PDL>
__global__ void __launch_bounds__(32 * RW) rot_kernel_n(RArgsN a) {
  if constexpr (PDL) pdl_launch(), pdl_wait();
  const int lane = threadIdx.x & 31;
  const int w0 = int(blockIdx.x) * RW + (threadIdx.x >> 5), nw = int(gridDim.x) * RW;
  float v[RU][4], s[RU][4];
#pragma unroll
  for (int j = 0; j < RU; ++j) {
    const int u = w0 + j * nw;
    RArgs r = a.r[0];
    int ul = u;
#pragma unroll
    for (int q = 1; q < kMaxN; ++q)
      if (q < a.n && u >= a.u0[q]) r = a.r[q], ul = u - a.u0[q];
    const int nbk = r.in / 128, row = ul / nbk;
#pragma unroll
    for (int e = 0; e < 4; ++e) v[j][e] = 0.f, s[j][e] = 0.f;
    if (u < a.units && row < r.M)
      rot_ld(static_cast<const XT*>(r.x) + size_t(row) * r.ldx, r.suh, ul % nbk * 128, lane, v[j], s[j]);
  }
#pragma unroll
  for (int j = 0; j < RU; ++j) {
    const int u = w0 + j * nw;
    if (u >= a.units) break;  // warp-uniform
    RArgs r = a.r[0];
    int ul = u;
#pragma unroll
    for (int q = 1; q < kMaxN; ++q)
      if (q < a.n && u >= a.u0[q]) r = a.r[q], ul = u - a.u0[q];
    const int nbk = r.in / 128, row = ul / nbk;
    uint32_t h[2] = {0u, 0u};
    if (row < r.M) rot_do(v[j], s[j], lane, h);
    const int k = ul % nbk * 128 + 4 * lane, kk = k & 15, rr = row & 15;
    const int ln = (rr & 7) * 4 + ((kk & 7) >> 1), reg = (rr >> 3) + 2 * (kk >> 3);
    uint32_t* f = r.xf + (size_t(k >> 4) * r.mt + (row >> 4)) * 128;
    f[ln * 4 + reg] = h[0];        // k, k+1
    f[(ln + 1) * 4 + reg] = h[1];  // k+2, k+3
  }
}
// P1301's finish_kernel (P1303 form when SN > 0: every member's S == SN) for member blockIdx.z, bf16 out
struct FinN {
  const float* z[kMaxN];
  const half* svh[kMaxN];
  bf16* y[kMaxN];
  int out[kMaxN], ldy[kMaxN], S[kMaxN];
  int M;
};
template <int SN>
__global__ void __launch_bounds__(128) finish_kernel_n(FinN f) {
  if constexpr (SN > 0) pdl_launch();
  pdl_wait();
  const int mb = int(blockIdx.z);
  const float* z = f.z[0];
  const half* svh = f.svh[0];
  bf16* y = f.y[0];
  int out = f.out[0], ldy = f.ldy[0], S = f.S[0];
#pragma unroll
  for (int q = 1; q < kMaxN; ++q)
    if (q == mb) z = f.z[q], svh = f.svh[q], y = f.y[q], out = f.out[q], ldy = f.ldy[q], S = f.S[q];
  const int row = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, col = blockIdx.x * 128 + 4 * lane;
  if (row >= f.M || int(blockIdx.x) * 128 >= out) return;
  const size_t at = size_t(row) * out + col, gs = size_t(f.M) * out;
  float v[4];
  if constexpr (SN > 0) {
    float4 p[SN];
#pragma unroll
    for (int q = 0; q < SN; ++q) p[q] = *reinterpret_cast<const float4*>(z + q * gs + at);
    v[0] = p[0].x, v[1] = p[0].y, v[2] = p[0].z, v[3] = p[0].w;
#pragma unroll
    for (int q = 1; q < SN; ++q)
      v[0] = __fadd_rn(v[0], p[q].x), v[1] = __fadd_rn(v[1], p[q].y), v[2] = __fadd_rn(v[2], p[q].z),
      v[3] = __fadd_rn(v[3], p[q].w);
  } else {
    float4 v4 = *reinterpret_cast<const float4*>(z + at);
    v[0] = v4.x, v[1] = v4.y, v[2] = v4.z, v[3] = v4.w;
    for (int q = 1; q < S; ++q) {
      const float4 p = *reinterpret_cast<const float4*>(z + q * gs + at);
      v[0] = __fadd_rn(v[0], p.x), v[1] = __fadd_rn(v[1], p.y), v[2] = __fadd_rn(v[2], p.z), v[3] = __fadd_rn(v[3], p.w);
    }
  }
  finish_store<kBF16>(v, lane, svh, col, y, size_t(row) * ldy + col);
}

// the shapes this path can take: S > 1, ≤ 16384 outputs, 1 … 64 rows (any group size: the A fragments are per k tile)
bool shape_ok(const Exl3Lin& w, int M) {
  return M >= 1 && M <= kMaxRows && w.out <= 16384 && exl3_split(w.in, w.out) > 1;
}
// P1313's table, where measured faster (test_exl3d.py --dk, Ergo's shapes; groups of whole 128-blocks, ≤ 8192
// outputs): outputs ≤ 4096 at 1 … 64 rows (wqkv, shared up / down); wider outputs of short inputs (in ≤ 4096: wo) at
// 9 … 16 rows and at ≤ 8 where P1307 does not take them (K 6) — above 16 rows P1309's 64-row tiles are as fast or
// faster there, and the dense 8192 → 8192 is no faster here
bool table13(const Exl3Lin& w, int M) {
  if (w.out > 8192 || (w.in / exl3_split(w.in, w.out)) % 128) return false;
  return w.out <= 4096 || (w.in <= 4096 && M <= 16 && !(M <= 8 && w2::take(w, M)));
}
// P1319 exl3_dk2's table (DeepSeek-V4.1's TP2 shapes, test_exl3d.py --dsv41): every call of the shapes at 1 … 64 rows
// — wq_b 1280 → 16384 (1.05–1.18× its bytes floor, P1301 / P1304's 1.36–1.94×) and wo_b 4096 → 5120 above 16 rows
// (1.15–1.21×, P1304's 64-row tiles 1.8–1.9×), the groups of 192 / 160 / 960 k (shared down 1152 → 5120, indexer wq_b,
// main_proj), and the small grids too (wkv 5120 → 512, 32 CTAs: alone the fused kernel is ~1 µs faster at ≤ 8 rows, but
// in the q chain this one is: the GEMM's weight stream starts under the rotation launch)
bool table19(const Exl3Lin&, int) { return true; }
// the calls taken (shape and M only; every path the same bits): P1319's table when on, else P1313's
bool takes(const Exl3Lin& w, int M) {
  if (!shape_ok(w, M)) return false;
  if (g_rot) return true;
  return exl3_model().dk2 ? table19(w, M) : table13(w, M);
}
// Cfg LITE at one row tile: grids of more CTAs than 4 an SM hold
bool lite_grid(int ctas, int M) {
  if (g_rot) return g_rot == 2 && M <= 16;
  return M <= 16 && ctas > 4 * pf::sms();
}
// ws: A fragments (P1309's xf size), then the partials
size_t ws_bytes(const Exl3Lin& w, int M) {
  M = std::min(M, kMaxRows);
  return mid::xf_bytes(w, M) + size_t(exl3_split(w.in, w.out)) * M * w.out * sizeof(float);
}
size_t ws_bytes_n(const Exl3Lin* const* w, int n, int M) {  // members one after another, 256-byte aligned
  size_t b = 0;
  for (int i = 0; i < n; ++i) b += (ws_bytes(*w[i], M) + 255) / 256 * 256;
  return b;
}

cudaLaunchConfig_t cfg(dim3 grid, int nth, cudaStream_t st, cudaLaunchAttribute* at, bool pdl) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid;
  c.blockDim = dim3(nth);
  c.stream = st;
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = at;
  c.numAttrs = pdl ? 1 : 0;
  return c;
}

// P1324 exl3_dkt: the turned-over MMA (gemm_cta_t) for calls of 17 … 24 rows; tests (exl3_test_dk16): form 1 the row-tile
// CTAs, 3 the turned-over MMA at every call of 17 … 24 rows (0 the switch); cfg ≥ 0 forces CfgT's L. Both the same bits
constexpr int kTnLo = 17, kTnHi = 24;
int g_form = 0, g_cfg = -1;
bool tn(int M) {
  return M >= kTnLo && M <= kTnHi && (g_form ? g_form == 3 : exl3_model().dkt);
}
// the config that holds the grid in the fewest waves (test_exl3d.py --dsv41 12-17, configs forced at 17 … 24 rows:
// ≤ 4 CTAs an SM the standard one (wq_a, wo_a, shared up: L1 / L2 no faster or slower), ≤ 5 L1 (shared down 240 CTAs:
// 17.5 µs, L0 22.1), ≤ 6 L2 (wq_b 256: 50.8, L0 52.5, L1 55.0), more L1 (wo_b 320: 49.4–51.1, L0 50.7–52.8, L2 54.3))
int cfg_t(int ctas) {
  if (g_cfg >= 0) return std::min(g_cfg, 2);
  const int n = pf::sms();
  return ctas <= 4 * n ? 0 : ctas <= 5 * n ? 1 : ctas <= 6 * n ? 2 : 1;
}

// the kernels for one call (GArgs) or the members of an exl3_linear_n call (GArgsN)
template <int K, int MT, bool LITE> auto kern_mt(const GArgs&) { return gemm_kernel<K, MT, LITE>; }
template <int K, int MT, bool LITE> auto kern_mt(const GArgsN&) { return gemm_kernel_n<K, MT, LITE>; }
template <int K, int L> auto kern_t(const GArgs&) { return gemm_kernel_t<K, 3, L>; }
template <int K, int L> auto kern_t(const GArgsN&) { return gemm_kernel_n_t<K, 3, L>; }
// the GEMM grid of a call or of the members (ctas = Σ NB · S)
template <int K, class GA>
void launch_gemm(const GA& g, int ctas, int M, cudaStream_t st, cudaLaunchAttribute* at, bool pdl) {
  const int mt = cdiv(M, 16);
  const cudaLaunchConfig_t c = cfg(dim3(ctas), NTH, st, at, pdl);
  if (tn(M)) {  // P1324
    const int L = cfg_t(ctas);
    if (L == 2) CUDA_CHECK(cudaLaunchKernelEx(&c, kern_t<K, 2>(g), g));
    else if (L == 1) CUDA_CHECK(cudaLaunchKernelEx(&c, kern_t<K, 1>(g), g));
    else CUDA_CHECK(cudaLaunchKernelEx(&c, kern_t<K, 0>(g), g));
  } else if (mt == 1 && lite_grid(ctas, M)) {
    CUDA_CHECK(cudaLaunchKernelEx(&c, kern_mt<K, 1, true>(g), g));
  } else if (mt == 1) {
    CUDA_CHECK(cudaLaunchKernelEx(&c, kern_mt<K, 1, false>(g), g));
  } else if (mt == 2) {
    CUDA_CHECK(cudaLaunchKernelEx(&c, kern_mt<K, 2, false>(g), g));
  } else if (mt == 3) {
    CUDA_CHECK(cudaLaunchKernelEx(&c, kern_mt<K, 3, false>(g), g));
  } else {
    CUDA_CHECK(cudaLaunchKernelEx(&c, kern_mt<K, 4, false>(g), g));
  }
}

template <int K, class XT, int OUT>
void run(const Exl3Lin& w, const XT* x, int M, int ldx, void* y, int ldy, cudaStream_t st, void* ws) {
  const int S = exl3_split(w.in, w.out), mt = cdiv(M, 16), NB = w.out / 128;
  long long ks, bs;
  strides(w, ks, bs);
  uint32_t* xf = static_cast<uint32_t*>(ws);
  float* z = reinterpret_cast<float*>(static_cast<char*>(ws) + mid::xf_bytes(w, M));
  const bool pdl = exl3_model().pdl;
  const RArgs r{x, w.suh, xf, ldx, w.in, M, mt};
  const int n = mt * 16 * (w.in / 128);
  cudaLaunchAttribute at[1], at2[1];
  const cudaLaunchConfig_t rc = cfg(dim3(cdiv(n, RW * RU)), 32 * RW, st, at, pdl);
  if (pdl) CUDA_CHECK(cudaLaunchKernelEx(&rc, rot_kernel<XT, true>, r));
  else CUDA_CHECK(cudaLaunchKernelEx(&rc, rot_kernel<XT, false>, r));
  const GArgs g{reinterpret_cast<const uint32_t*>(w.trellis), reinterpret_cast<const uint4*>(xf), z, M, mt, w.out, S,
                w.in / 16 / S, g_pfa, ks};
  launch_gemm<K>(g, NB * S, M, st, at2, pdl);
  const fr::A1 f{nullptr, nullptr, w.svh, nullptr, z, 0, M, 0, 0, 0, w.out, S, 0, 0, 0};  // P1301's finish (P1303)
  fr::finish<OUT>(f, y, ldy, st);
}

// P1320: the members of an exl3_linear_n call (dec kind, 1 … 64 rows, shape_ok, one bits K): one rotation launch, one
// GEMM grid, one finish launch; member i's A fragments and partials at its slice of ws (ws_bytes_n's layout)
template <int K>
void run_n(const Exl3Call* c, int n, int M, cudaStream_t st, void* ws) {
  const int mt = cdiv(M, 16);
  RArgsN r{};
  GArgsN g{};
  FinN f{};
  char* p = static_cast<char*>(ws);
  int units = 0, ctas = 0, nbmax = 0;
  bool same_s = true;
  for (int i = 0; i < n; ++i) {
    const Exl3Lin& w = *c[i].w;
    const int S = exl3_split(w.in, w.out), NB = w.out / 128;
    long long ks, bs;
    strides(w, ks, bs);
    uint32_t* xf = reinterpret_cast<uint32_t*>(p);
    float* z = reinterpret_cast<float*>(p + mid::xf_bytes(w, M));
    p += (ws_bytes(w, M) + 255) / 256 * 256;
    r.r[i] = RArgs{c[i].x, w.suh, xf, c[i].ldx, w.in, M, mt};
    r.u0[i] = units, units += mt * 16 * (w.in / 128);
    g.g[i] = GArgs{reinterpret_cast<const uint32_t*>(w.trellis), reinterpret_cast<const uint4*>(xf), z, M, mt, w.out, S,
                   w.in / 16 / S, g_pfa, ks};
    g.c0[i] = ctas, ctas += NB * S;
    f.z[i] = z, f.svh[i] = w.svh, f.y[i] = c[i].y, f.out[i] = w.out, f.ldy[i] = out_ld(w, c[i].ldy), f.S[i] = S;
    same_s = same_s && S == f.S[0], nbmax = std::max(nbmax, NB);
  }
  r.u0[n] = units, r.n = n, r.units = units;
  g.c0[n] = ctas, g.n = n;
  f.M = M;
  const bool pdl = exl3_model().pdl;
  cudaLaunchAttribute at[1], at2[1], at3[1];
  const cudaLaunchConfig_t rc = cfg(dim3(cdiv(units, RW * RU)), 32 * RW, st, at, pdl);
  if (pdl) CUDA_CHECK(cudaLaunchKernelEx(&rc, rot_kernel_n<bf16, true>, r));
  else CUDA_CHECK(cudaLaunchKernelEx(&rc, rot_kernel_n<bf16, false>, r));
  launch_gemm<K>(g, ctas, M, st, at2, pdl);
  // the finish: a programmatic dependent always (as finish_split)
  const cudaLaunchConfig_t fc = cfg(dim3(nbmax, cdiv(M, 4), n), 128, st, at3, true);
  const int sn = same_s ? f.S[0] : 0;  // P1303's unrolled form (as dk::run's finish)
  if (sn == 2) CUDA_CHECK(cudaLaunchKernelEx(&fc, finish_kernel_n<2>, f));
  else if (sn == 3) CUDA_CHECK(cudaLaunchKernelEx(&fc, finish_kernel_n<3>, f));
  else if (sn == 4) CUDA_CHECK(cudaLaunchKernelEx(&fc, finish_kernel_n<4>, f));
  else if (sn == 6) CUDA_CHECK(cudaLaunchKernelEx(&fc, finish_kernel_n<6>, f));
  else if (sn == 8) CUDA_CHECK(cudaLaunchKernelEx(&fc, finish_kernel_n<8>, f));
  else CUDA_CHECK(cudaLaunchKernelEx(&fc, finish_kernel_n<0>, f));
}

}  // namespace dk
}  // namespace
}  // namespace PLUS_NS
