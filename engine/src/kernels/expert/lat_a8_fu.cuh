// lat_a8_fu.cuh — expert GEMM library (kernels/expert/expert.h): lat_a8.cuh's prefill experts (M > 64) as ONE
// persistent kernel with h on chip (MODEL: Mistral 5 Nano P2913 moe_pf_fu — Shape L 768; additive: lat_a8.cuh's
// kernels and their instances are untouched).
// A CTA (one an SM, 8 warps, 89 KB of shared memory) takes the plan's next tile (an expert's ≤ 32 pairs; the tiles in
// expert-id order, a work counter) and, for each 256-row chunk of the expert hidden in ascending order:
//   up      the chunk's 16 w1 tiles × the tile's latent rows (z, zs gathered once a tile and resident in shared memory),
//           K = L in k32 blocks ascending from 0 into one fp32 accumulator — tile_mma's operands and chain
//   h       Act::f(u), the 32-group's ue8m0 = fi_ue8m0(max |h| of the group's 32 values: rows g, g + 8 of the warp's two
//           tiles, then the 8 lanes of the pair column — an exact max, order-free), q = fi_q → shared memory (8 groups)
//   down    the chunk's 8 k32 blocks of every one of the 48 w2 tiles into the tile's 768 × 32 fp32 accumulators
//           (registers): for a (latent row, pair) the k32 blocks of I ascending from 0 into one accumulator — the
//           base's down chain (tile_mma), chunk after chunk
// and after the last chunk the base's combine epilogue (moe_common chain16 with pf::DnChain: a warp's 16 pairs × one
// 64-column segment staged at a time; the rows' fma chains over the K slots in slot order from 0, rounded once). h never
// leaves the SM (pf::run_dn writes P · I h bytes + scales between its up and down kernels and reads them back: ~0.34 GB a
// call at 8,192 rows on a TP2 rank, ×2 at world 1), one launch instead of two, no up → down drain, and the down's weights
// are not read a second time per 64 pairs (a tile reads its expert's w1 and w2 once; the tiles of an expert are adjacent
// in the claim order, so the later ones read them from L2).
// Arithmetic: every MMA's operand words, scale bytes and accumulator chain are the base's — for the up the same w1 word
// / scale / z bytes of (tile, k32 block), for the down the same w2 word (tile layout or KL: the same unit bytes and tr4)
// / scale / h bytes of (tile, k32 block), the same h quantization of the same u values, the same chain16 — so part,
// whatever the tile size, the CTA or the timing, is bitwise pf::run_dn's (and pf::run's, run's, run_k's).
// Warp layout: up — warp w the chunk tiles 2w, 2w + 1 (one 32-group of h) × the tile's four n8 tiles; down — warp w
// latent rows 192·(w >> 1) … + 191 (tiles 12·(w >> 1) …: three KL half blocks / three 64-column segments) × pairs
// 16·(w & 1) … + 15 (two n8 tiles).
// Stages (a 4-deep cp.async ring of 13,056 B, one barrier a stage): a chunk = 8 up stages (3 k32 blocks of the 16 tiles:
// 12 KB codes + scales) then 8 down stages (1 k32 block of the 48 tiles: 12 KB codes — tile layout [tile][lane] or KL
// [6 blocks][32 units] at kuoff — + scales); the next tile's latent rows and first stage are fetched under the
// epilogue (the staging uses the ring past stage buffer 0).
#pragma once
#include "kernels/expert/lat_a8.cuh"
#include "kernels/latent/dev.cuh"

namespace PLUS_NS::expert::lata8::fu {

constexpr int kNP = 32;            // pairs a tile
constexpr int kHC = 256;           // expert hidden rows a chunk (8 h groups)
constexpr int kUKB = 3, kDKB = 1;  // k32 blocks an up / a down stage
constexpr int kST = 4;             // stages in the ring
constexpr int kWB = 12288;         // weight code bytes a stage (up: 16 tiles × 3 blocks × 256; down: 48 tiles × 256)
constexpr int kSB = kWB + 768;     // a stage: codes + scales (bytes: 48 × 16; CS: 48 offset words)
constexpr int kHR = kHC + 16;      // h row stride (shared; conflict-free B fragments)
constexpr int kHSR = 16;           // h scale row stride (8 used)
constexpr int kZSR = 48;           // z scale row stride (kLs used)
constexpr int kYS = pf::kYS;       // epilogue: staged row stride (floats)
constexpr int kYO = kST * kSB - 8 * 16 * kYS * 4;  // epilogue staging offset in the ring (past stage buffer 0)
static_assert(kYO >= kSB && kYO % 16 == 0, "the staging leaves stage buffer 0 free");

template <class S>
struct Lay {
  static_assert(S::L == 768, "MODEL: latent 768 (4 warp groups of 192 rows, 48 tiles, 6 KL blocks, 12 segments)");
  static_assert(S::I % kHC == 0 && S::kLs % 16 == 0 && S::kLs <= kZSR && S::K <= 15, "chunks, scale rows, chain16");
  static constexpr int kZR = S::L + 16;  // z row stride
  static constexpr int oZ = kST * kSB;
  static constexpr int oZS = oZ + kNP * kZR;
  static constexpr int oH = oZS + kNP * kZSR;
  static constexpr int oHS = oH + kNP * kHR;
  static constexpr int oUB = oHS + kNP * kHSR;  // CS: the chunk's 16 w1 tiles' row bases [16][16]
  static constexpr int oDB = oUB + 256;         // CS: the 48 w2 tiles' row bases [48][16]
  static constexpr int oIt = oDB + 768;         // the claimed tile
  static constexpr int bytes = oIt + 16;
  static_assert(bytes <= kSmemBlock, "GB10 shared memory");
  static constexpr int NC = S::I / kHC;           // chunks
  static constexpr int NU = S::L / (32 * kUKB);   // up stages a chunk
  static constexpr int ND = kHC / (32 * kDKB);    // down stages a chunk
  static constexpr int NPC = NU + ND, NS = NC * NPC;
  static_assert(S::L % (32 * kUKB) == 0, "whole up stages");
};

template <class S>
struct Scratch {  // device: the tile list of a call (expert, first pair) — ≤ ⌈P / kNP⌉ + E tiles — + [count, counter]
  int2* tiles;
  int* ntiles;  // [0] tiles, [1] the work counter (the plan sets 0)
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
// the base plan's records (pf::PlanOutD's: + pair → row·K + slot) + this tile list of kNP pairs + the counter reset
template <class S>
struct PlanOutF {
  int *cnt, *off, *act, *nact, *prow, *pidx, *pfl;
  int2* tiles;
  int* ntiles;
  __device__ void expert(int e, int c, int o, int nt, int on, int a) const {
    cnt[e] = c, off[e] = o;
    if (c > 0) act[a] = e;
    for (int j = 0; j < nt; j++) tiles[on + j] = make_int2(e, j * kNP);
  }
  __device__ void total(int, int nt, int used) const { *nact = used, ntiles[0] = nt, ntiles[1] = 0; }
  __device__ void pair(int p, int i) const { prow[p] = i / S::K, pidx[i] = p, pfl[p] = i; }
};
template <class S>
void plan(const lata8::Scratch<S>& sc, const Scratch<S>& fs, const pf::DnScratch<S>& ds, const int* ids, int M,
          cudaStream_t s) {
  const int P = M * S::K;
  const PlanOutF<S> o{sc.cnt, sc.off, sc.act, sc.nact, sc.prow, sc.pidx, ds.pfl, fs.tiles, fs.ntiles};
  if (P <= lata8::Scratch<S>::kPC1) {
    moe_common::plan_count<S::E, 1, false><<<1, 256, 0, s>>>(ids, P, sc.hist);
    moe_common::plan_place<S::E, kNP, 1, false><<<1, S::E, 0, s>>>(ids, P, sc.hist, o);
  } else {
    constexpr int PC = lata8::Scratch<S>::kPC;
    moe_common::plan_count<S::E, PC, false><<<PC, 256, 0, s>>>(ids, P, sc.hist);
    moe_common::plan_place<S::E, kNP, PC, false><<<PC, S::E, 0, s>>>(ids, P, sc.hist, o);
  }
}

// The kernel: grid = the SMs (one CTA each), 256 threads. CSU / CSD: w1 / w2 scales compact (Experts::upc / dnc); KL:
// w2 per neuron (Experts::dk). y's park buffer = the base's y (lata8::Scratch::y), running sums / chain states / pair
// slots = pf::DnScratch (states 0 between calls, as k_down_cb leaves them).
template <class S, class Act, class OutT, bool CSU, bool CSD, bool KL>
__global__ void __launch_bounds__(256, 1)
    k_fu(const uint2* __restrict__ Wu, const uint8_t* __restrict__ WSu, const uint2* __restrict__ Wd,
         const uint8_t* __restrict__ WSd, const uint8_t* __restrict__ zq, const uint8_t* __restrict__ zs,
         const int* __restrict__ cnt, const int* __restrict__ off, const int2* __restrict__ tiles, int* ntiles,
         const int* __restrict__ prow, const int* __restrict__ pfl, const int* __restrict__ pidx,
         const float* __restrict__ wts, float* run, float* park, uint32_t* cst, OutT* out, int ld) {
  using Y = Lay<S>;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* ring = smem;
  uint8_t* sz = smem + Y::oZ;    // [kNP][kZR] the tile's latent rows (e4m3)
  uint8_t* szs = smem + Y::oZS;  // [kNP][kZSR] their ue8m0
  uint8_t* sh = smem + Y::oH;    // [kNP][kHR] the chunk's h (e4m3)
  uint8_t* shs = smem + Y::oHS;  // [kNP][kHSR] its 8 groups' ue8m0
  uint8_t* sub = smem + Y::oUB;
  uint8_t* sdb = smem + Y::oDB;
  int* sit = reinterpret_cast<int*>(smem + Y::oIt);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rho = g + 8 * (lane & 1);
  const int rd = warp >> 1, ph = warp & 1;
  const int ntl = ntiles[0];
  const uint64_t pl = moe_common::pol_last();

  int e = 0, q0 = 0, p0 = 0, nq = 0;
  auto take = [&]() {  // the next tile (every thread: the same one)
    if (tid == 0) *sit = atomicAdd(ntiles + 1, 1);
    __syncthreads();
    const int it = *sit;
    if (it < ntl) {
      const int2 tl = tiles[it];
      e = tl.x, q0 = tl.y, p0 = off[e], nq = min(kNP, cnt[e] - q0);
    }
    return it < ntl;
  };
  // stage s of the tile into ring buffer buf (no commit)
  auto load = [&](int s, int buf) {
    uint8_t* sw = ring + buf * kSB;
    const int hc = s / Y::NPC, r = s - hc * Y::NPC;
    if (r < Y::NU) {  // up: w1 tiles 16hc … 16hc + 15, k32 blocks 3r … 3r + 2 ([tile][block][lane] words)
      const int kb0 = r * kUKB;
      const uint8_t* wb = reinterpret_cast<const uint8_t*>(Wu + size_t(e) * S::kUpWords) +
                          (size_t(16 * hc) * S::kUpKB + kb0) * 256;
#pragma unroll
      for (int i = tid; i < kWB / 16; i += 256) {  // tile i / 48: its 3 blocks' 768 contiguous bytes
        const int tl = i / (kUKB * 16), pc = i - tl * (kUKB * 16);
        gk::cp16(sw + i * 16, wb + size_t(tl) * S::kUpKB * 256 + pc * 16, true);
      }
      if constexpr (CSU) {
        const uint8_t* sb = WSu + size_t(e) * S::kUpCs + size_t(16 * hc) * S::kUpCT;
        if (tid < 16 * kUKB) {  // tile tid / 3's offset word of block kb0 + tid % 3
          const int tl = tid / kUKB, j = tid - tl * kUKB;
          gk::cp4(sw + kWB + tid * 4, sb + size_t(tl) * S::kUpCT + 16 + (kb0 + j) * 4, true);
        } else if (r == 0 && tid >= 64 && tid < 80) {  // the chunk's row bases (read at its first up stage)
          gk::cp16(sub + (tid - 64) * 16, sb + size_t(tid - 64) * S::kUpCT, true);
        }
      } else if (tid < 16 * kUKB) {
        const int tl = tid / kUKB, j = tid - tl * kUKB;
        gk::cp16(sw + kWB + tid * 16, WSu + size_t(e) * S::kUpScales + (size_t(16 * hc + tl) * S::kUpKB + kb0 + j) * 16,
                 true);
      }
    } else {  // down: all 48 w2 tiles, k32 block 8hc + r − NU
      const int kb = hc * (kHC / 32) + (r - Y::NU);
      if constexpr (KL) {  // block i / 128, unit (i / 4) % 32, piece i % 4 — the units of neurons 32kb … + 31
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(Wd) + (size_t(e) * (S::L / 128) * S::I + kb * 32) * 64;
#pragma unroll
        for (int i = tid; i < kWB / 16; i += 256) {
          const int d = i >> 7, u = (i >> 2) & 31, c = i & 3;
          gk::cp16(sw + d * 2048 + kuoff(u, 16 * c), wb + (size_t(d) * S::I + u) * 64 + c * 16, true);
        }
      } else {  // tile i / 16: its block's 256 bytes
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(Wd + size_t(e) * S::kDnWords) + size_t(kb) * 256;
#pragma unroll
        for (int i = tid; i < kWB / 16; i += 256) {
          const int T = i >> 4, pc = i & 15;
          gk::cp16(sw + i * 16, wb + size_t(T) * S::kDnKB * 256 + pc * 16, true);
        }
      }
      if (tid < 48) {
        if constexpr (CSD)
          gk::cp4(sw + kWB + tid * 4, WSd + size_t(e) * S::kDnCs + size_t(tid) * S::kDnCT + 16 + kb * 4, true);
        else
          gk::cp16(sw + kWB + tid * 16, WSd + size_t(e) * S::kDnScales + (size_t(tid) * S::kDnKB + kb) * 16, true);
      }
    }
  };
  // the tile's latent rows + scales (and the CS w2 row bases) with its stage 0 (one group)
  auto head = [&]() {
    const int* pr = prow + p0 + q0;
    for (int i = tid; i < kNP * (S::L / 16); i += 256) {
      const int q = i / (S::L / 16), c = i - q * (S::L / 16);
      const bool ok = q < nq;
      const int row = ok ? __ldg(pr + q) : 0;
      gk::cp16(sz + q * Y::kZR + c * 16, zq + size_t(row) * S::L + c * 16, ok);
    }
    if (tid < kNP * (S::kLs / 16)) {
      const int q = tid / (S::kLs / 16), c = tid - q * (S::kLs / 16);
      const bool ok = q < nq;
      const int row = ok ? __ldg(pr + q) : 0;
      gk::cp16(szs + q * kZSR + c * 16, zs + size_t(row) * S::kLs + c * 16, ok);
    }
    if constexpr (CSD) {
      if (tid >= 128 && tid < 176)
        gk::cp16(sdb + (tid - 128) * 16, WSd + size_t(e) * S::kDnCs + size_t(tid - 128) * S::kDnCT, true);
    }
    load(0, 0);
    gk::cp_commit();
  };

  if (!take()) return;
  head();
#pragma unroll
  for (int s = 1; s < kST - 1; s++) {
    load(s, s);
    gk::cp_commit();
  }
  for (;;) {
    float acc[12][2][4];  // down: tiles 12rd + m × the warp's two n8 tiles
#pragma unroll
    for (int m = 0; m < 12; m++)
#pragma unroll
      for (int n = 0; n < 2; n++) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;
    const int ntv = min(4, (nq + 7) / 8);                  // the tile's valid n8 tiles (up: a warp's all four)
    const int nvd = min(2, max(0, (nq - 16 * ph + 7) / 8));  // this warp's valid n8 tiles (down)
    int s = 0;
    auto step = [&]() {  // stage s ready (all warps past stage s − 1), stage s + 3 requested
      gk::cp_wait<kST - 2>();
      __syncthreads();
      if (s + kST - 1 < Y::NS) load(s + kST - 1, (s + kST - 1) % kST);
      gk::cp_commit();
      return ring + (s % kST) * kSB;
    };
#pragma unroll 1
    for (int hc = 0; hc < Y::NC; hc++) {
      float au[2][4][4];  // up: chunk tiles 2·warp + m × the four n8 tiles
#pragma unroll
      for (int m = 0; m < 2; m++)
#pragma unroll
        for (int n = 0; n < 4; n++) au[m][n][0] = au[m][n][1] = au[m][n][2] = au[m][n][3] = 0.f;
      uint32_t bu0 = 0, bu1 = 0;  // CS: the row bases of the warp's two chunk tiles
#pragma unroll 1
      for (int r = 0; r < Y::NU; r++, s++) {
        const uint8_t* sw = step();
        if constexpr (CSU) {
          if (r == 0) bu0 = sub[(2 * warp) * 16 + rho], bu1 = sub[(2 * warp + 1) * 16 + rho];
        }
#pragma unroll
        for (int kbl = 0; kbl < kUKB; kbl++) {
          const int kb = r * kUKB + kbl;
          uint32_t A[2][4], sa[2];
#pragma unroll
          for (int m = 0; m < 2; m++) {
            const int tl = 2 * warp + m;
            const uint2 w = *reinterpret_cast<const uint2*>(sw + ((tl * kUKB + kbl) * 32 + lane) * 8);
            A[m][0] = gk::e2m1x4_expand(w.x & 0xFFFF), A[m][1] = gk::e2m1x4_expand(w.x >> 16);
            A[m][2] = gk::e2m1x4_expand(w.y & 0xFFFF), A[m][3] = gk::e2m1x4_expand(w.y >> 16);
            if constexpr (CSU)
              sa[m] = cs_d(*reinterpret_cast<const uint32_t*>(sw + kWB + (tl * kUKB + kbl) * 4), rho, m ? bu1 : bu0);
            else
              sa[m] = sw[kWB + (tl * kUKB + kbl) * 16 + rho];
          }
#pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            if (nt < ntv) {
              const int q = 8 * nt + g;
              const uint8_t* p = sz + q * Y::kZR + kb * 32 + 4 * t;
              const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p), b1 = *reinterpret_cast<const uint32_t*>(p + 16);
              const uint32_t sb = szs[q * kZSR + kb];
#pragma unroll
              for (int m = 0; m < 2; m++)
                gk::mma_e2m1_e4m3(au[m][nt], A[m][0], A[m][1], A[m][2], A[m][3], b0, b1, sa[m], sb);
            }
          }
        }
      }
      // h of the chunk: the warp's 32-group `warp` of each pair (k_up's epilogue arithmetic) → sh / shs (the chunk's
      // previous readers, the last chunk's down stages, are behind the barriers of this chunk's up stages; its own
      // down stages read it after the next barrier)
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        if (nt < ntv) {
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const int q = 8 * nt + 2 * t + i;
            float h[4];
            h[0] = Act::f(au[0][nt][i]);
            h[1] = Act::f(au[0][nt][2 + i]);
            h[2] = Act::f(au[1][nt][i]);
            h[3] = Act::f(au[1][nt][2 + i]);
            float mx = fmaxf(fmaxf(fabsf(h[0]), fabsf(h[1])), fmaxf(fabsf(h[2]), fabsf(h[3])));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            const uint32_t sf = fi_ue8m0(mx);
            const float inv = fi_inv(sf);
            uint8_t* d = sh + q * kHR + 32 * warp;
            d[g] = uint8_t(fi_q(h[0], inv)), d[8 + g] = uint8_t(fi_q(h[1], inv));
            d[16 + g] = uint8_t(fi_q(h[2], inv)), d[24 + g] = uint8_t(fi_q(h[3], inv));
            if (g == 0) shs[q * kHSR + warp] = uint8_t(sf);
          }
        }
      }
#pragma unroll 1
      for (int j = 0; j < Y::ND; j++, s++) {
        const uint8_t* sw = step();
        uint32_t b[2][2], sbv[2];
#pragma unroll
        for (int n = 0; n < 2; n++) {
          const int q = 16 * ph + 8 * n + g;
          const uint8_t* p = sh + q * kHR + j * 32 + 4 * t;
          b[n][0] = *reinterpret_cast<const uint32_t*>(p), b[n][1] = *reinterpret_cast<const uint32_t*>(p + 16);
          sbv[n] = shs[q * kHSR + j];
        }
#pragma unroll
        for (int G = 0; G < 3; G++) {
          const int gg = 3 * rd + G;  // the latent's 64-row group: tiles 4gg … 4gg + 3 (KL: block gg >> 1, half gg & 1)
          uint32_t A[4][4], sa[4];
          if constexpr (KL) {
            const uint8_t* bw = sw + (gg >> 1) * 2048;
            const int u0 = 4 * t, bo = 32 * (gg & 1) + 4 * g;
            uint32_t V[4], U[4], X[4], Z[4];
#pragma unroll
            for (int jj = 0; jj < 4; jj++)
              V[jj] = *reinterpret_cast<const uint32_t*>(bw + kuoff(u0 + jj, bo)),
              U[jj] = *reinterpret_cast<const uint32_t*>(bw + kuoff(u0 + 16 + jj, bo));
            tr4(V, X), tr4(U, Z);
#pragma unroll
            for (int m = 0; m < 4; m++) A[m][0] = klo(X[m]), A[m][1] = khi(X[m]), A[m][2] = klo(Z[m]), A[m][3] = khi(Z[m]);
          } else {
#pragma unroll
            for (int m = 0; m < 4; m++) {
              const uint2 w = *reinterpret_cast<const uint2*>(sw + ((4 * gg + m) * 32 + lane) * 8);
              A[m][0] = gk::e2m1x4_expand(w.x & 0xFFFF), A[m][1] = gk::e2m1x4_expand(w.x >> 16);
              A[m][2] = gk::e2m1x4_expand(w.y & 0xFFFF), A[m][3] = gk::e2m1x4_expand(w.y >> 16);
            }
          }
#pragma unroll
          for (int m = 0; m < 4; m++) {
            const int T = 4 * gg + m;
            if constexpr (CSD)
              sa[m] = cs_d(*reinterpret_cast<const uint32_t*>(sw + kWB + T * 4), rho, sdb[T * 16 + rho]);
            else
              sa[m] = sw[kWB + T * 16 + rho];
          }
#pragma unroll
          for (int n = 0; n < 2; n++) {
            if (n < nvd) {
#pragma unroll
              for (int m = 0; m < 4; m++)
                gk::mma_e2m1_e4m3(acc[4 * G + m][n], A[m][0], A[m][1], A[m][2], A[m][3], b[n][0], b[n][1], sa[m], sbv[n]);
            }
          }
        }
      }
    }
    // the combine's per-pair numbers first (lane j < 16: pair 16ph + j's row, slot, weight, and the states of its 3
    // chains — read once here, before the tile's last barriers: chain16 takes a stale state word as k_down_cb's early
    // read — a chain cannot pass the pair's slot before the pair is applied —, the CAS / OR answer decides)
    const int pe = p0 + q0, nqe = nq;
    const int qj = 16 * ph + lane;
    const bool valid = lane < 16 && qj < nqe;
    int pj = 0, rowj = 0, kj = 0;
    float wj = 0.f;
    if (valid) {
      pj = pe + qj;
      const int fl = pfl[pj];
      rowj = fl / S::K, kj = fl - rowj * S::K, wj = wts[fl];
    }
    uint32_t* const sp0 = cst + size_t(rowj) * (S::L / 64) + 3 * rd;  // segment 3rd + sg's state at sp0 + sg
    uint32_t sj3[3] = {0u, 0u, 0u};
    gk::cp_wait<0>();
    __syncthreads();  // every stage read: the ring past buffer 0, z and the scales are free
    if (valid) {
#pragma unroll
      for (int sg = 0; sg < 3; sg++) sj3[sg] = moe_common::ld_acquire(sp0 + sg);
    }
    const bool more = take();  // (its barrier: every thread has the finished tile's numbers above)
    if (more) head();          // the next tile's rows and stage 0 under this epilogue
    // the combine: the warp's 3 segments (columns 192rd + 64sg …) × its 16 pairs, staged and applied (k_down_cb's)
    float* ysw = reinterpret_cast<float*>(ring + kYO) + warp * 16 * kYS;
#pragma unroll 1
    for (int sg = 0; sg < 3; sg++) {
      if (16 * ph >= nqe) break;  // warp-uniform
      __syncwarp();
#pragma unroll
      for (int n2 = 0; n2 < 2; n2++)
#pragma unroll
        for (int m = 0; m < 4; m++)
#pragma unroll
          for (int i = 0; i < 4; i++)  // (static acc indices: a dynamic one would put acc in local memory)
            ysw[(8 * n2 + 2 * t + (i & 1)) * kYS + 16 * m + g + (i < 2 ? 0 : 8)] =
                sg == 0 ? acc[m][n2][i] : sg == 1 ? acc[4 + m][n2][i] : acc[8 + m][n2][i];
      __syncwarp();
      const uint32_t sj = sg == 0 ? sj3[0] : sg == 1 ? sj3[1] : sj3[2];
      moe_common::chain16<S::K, S::L, kYS, false>(pf::DnChain<S, OutT>{park, pidx, wts, out, ld}, ysw, 192 * rd + 64 * sg,
                                                  lane, valid, pj, rowj, kj, wj, valid ? sp0 + sg : cst, sj, run, pl);
    }
    __syncthreads();  // the staging read: the ring is the next tile's
    if (!more) break;
#pragma unroll
    for (int s1 = 1; s1 < kST - 1; s1++) {
      load(s1, s1);
      gk::cp_commit();
    }
  }
}

// ---- P2914 moe_pf_fw: k_fu warp-specialized (HY4.1 P2730 / gemm_pfmx4.cuh k_pfmx4's form) ---------------------------
// The same tiles, stages, operands, MMA chains, h quantization and combine as k_fu — every output the same bits — with
// the copies and the compute decoupled: 8 consumer warps (k_fu's warp layout and code) + a producer warpgroup (384
// threads, 1 CTA an SM; setmaxnreg 240 / 24 — registers are held per SM sub-partition, so 9 warps would get 168 a
// thread, no more than 12). The producers (128 copy threads, k_fu's pieces: 6 a thread a stage) claim the tiles (work
// counter, expert-id order), post a tile record (one slot, named barrier 2: the consumers read it before the tile's
// first stage), issue the tile's latent rows / scales (+ CS w2 row bases, double-buffered by tile parity) and every
// stage into the 4-deep ring, each stage arriving on its full mbarrier (cp.async.mbarrier.arrive.noinc, 128 arrivals);
// the consumers wait full, compute, and each warp arrives on the stage's empty mbarrier — no CTA barrier a stage (k_fu:
// one a stage, 16 a chunk). A tile's stage s sits in buffer s % 4 at phase (s / 4) & 1 (NS a multiple of 8). Per chunk
// one consumer barrier (named barrier 1, 256 threads) between the h quantization and the chunk's down (h
// double-buffered by chunk parity: the chunk before's readers are behind the previous chunk's barrier); per tile one
// more before the combine's staging (the ring past buffer 0, as k_fu) — the tile's last 3 stages' empty arrivals wait
// for the combine, so buffers 1–3 are refilled only after it while the next tile's rows + stage 0 (buffer 0) come
// under it. The latent rows are re-filled once every consumer warp has passed the tile's last up stage (zfree).
// A8 rows: test_moe --ab --fu --ws (8 weight forms, 96 / 2,048 / 8,192 rows) and --ybf --ws (the official finalize,
// both ranks, batch invariance).
constexpr int kFwT = 384, kFwRC = 240, kFwRP = 24;  // 8 consumer warps + the producer warpgroup; setmaxnreg
static_assert(2 * kFwRC + kFwRP == 3 * 168, "the launch's 168 a thread (384 threads), re-split");
template <class S>
struct LayW {  // k_fu's regions, h / its scales / the CS w2 row bases doubled, + 2 tile records and the mbarriers
  using B = Lay<S>;
  static constexpr int kZR = B::kZR;
  static constexpr int oZ = kST * kSB;
  static constexpr int oZS = oZ + kNP * kZR;
  static constexpr int oH = oZS + kNP * kZSR;       // [2][kNP][kHR]
  static constexpr int oHS = oH + 2 * kNP * kHR;    // [2][kNP][kHSR]
  static constexpr int oUB = oHS + 2 * kNP * kHSR;  // CS: the chunk's 16 w1 tiles' row bases [16][16]
  static constexpr int oDB = oUB + 256;             // CS: the 48 w2 tiles' row bases [2][48][16]
  static constexpr int oRec = oDB + 2 * 768;        // the tile record int4 {more, first pair, pairs, tile parity}
  static constexpr int oTi = oRec + 16;             // the producers' claimed tile and its 32 pairs' rows
  static constexpr int oBar = oTi + 4 * (4 + kNP);  // full [4], empty [4], zfree
  static constexpr int bytes = oBar + (2 * kST + 1) * 8;
  static_assert(bytes + 1024 <= kSmemBlock && oBar % 8 == 0 && oZ % 16 == 0 && oH % 16 == 0, "GB10 shared memory");
  static_assert(B::NS % (2 * kST) == 0 && B::NC % 2 == 0,
                "a tile starts at ring buffer 0 in phase 0 (stage s: buffer s % 4, phase (s / 4) & 1); h by chunk parity");
};

template <class S, class Act, class OutT, bool CSU, bool CSD, bool KL>
__global__ void __launch_bounds__(kFwT, 1)
    k_fw(const uint2* __restrict__ Wu, const uint8_t* __restrict__ WSu, const uint2* __restrict__ Wd,
         const uint8_t* __restrict__ WSd, const uint8_t* __restrict__ zq, const uint8_t* __restrict__ zs,
         const int* __restrict__ cnt, const int* __restrict__ off, const int2* __restrict__ tiles, int* ntiles,
         const int* __restrict__ prow, const int* __restrict__ pfl, const int* __restrict__ pidx,
         const float* __restrict__ wts, float* run, float* park, uint32_t* cst, OutT* out, int ld) {
  using Y = Lay<S>;
  using W = LayW<S>;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* ring = smem;
  uint8_t* sz = smem + W::oZ;
  uint8_t* szs = smem + W::oZS;
  uint8_t* sub = smem + W::oUB;
  int4* rec = reinterpret_cast<int4*>(smem + W::oRec);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + W::oBar);
  uint64_t* empty = full + kST;
  uint64_t* zfree = empty + kST;
  // (warp / lane: read again in each role after its setmaxnreg — a value live across it is spilled)
  if (threadIdx.x == 0) {
    for (int i = 0; i < kST; i++) latent::mb_init(&full[i], 128), latent::mb_init(&empty[i], 8);
    latent::mb_init(zfree, 8);
    latent::mb_fence_init();
  }
  __syncthreads();

  if (threadIdx.x >= 256) {  // ================= the producer warpgroup (128 copy threads) =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kFwRP));
    const int pt = threadIdx.x - 256;
    int* ti = reinterpret_cast<int*>(smem + W::oTi);  // [0] the claimed tile, [1 … 32] its pairs' rows, [33] its expert
    const int ntl = ntiles[0];
    // stage s of the tile into ring buffer buf (k_fu's load, 128 threads; the expert read from ti each stage: no
    // per-tile bases held across the stage loop — 24 registers)
    auto load = [&](int s, int buf) {
      const int e = *reinterpret_cast<volatile int*>(ti + 1 + kNP);
      uint8_t* sw = ring + buf * kSB;
      const int hc = s / Y::NPC, r = s - hc * Y::NPC;
      if (r < Y::NU) {
        const int kb0 = r * kUKB;
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(Wu + size_t(e) * S::kUpWords) +
                            (size_t(16 * hc) * S::kUpKB + kb0) * 256;
#pragma unroll
        for (int n = 0; n < kWB / 16 / 128; n++) {
          const int i = pt + 128 * n, tl = i / (kUKB * 16), pc = i - tl * (kUKB * 16);
          gk::cp16(sw + i * 16, wb + size_t(tl) * S::kUpKB * 256 + pc * 16, true);
        }
        if constexpr (CSU) {
          const uint8_t* sb = WSu + size_t(e) * S::kUpCs + size_t(16 * hc) * S::kUpCT;
          if (pt < 16 * kUKB) {
            const int tl = pt / kUKB, j = pt - tl * kUKB;
            gk::cp4(sw + kWB + pt * 4, sb + size_t(tl) * S::kUpCT + 16 + (kb0 + j) * 4, true);
          } else if (r == 0 && pt >= 64 && pt < 80) {
            gk::cp16(sub + (pt - 64) * 16, sb + size_t(pt - 64) * S::kUpCT, true);
          }
        } else if (pt < 16 * kUKB) {
          const int tl = pt / kUKB, j = pt - tl * kUKB;
          gk::cp16(sw + kWB + pt * 16, WSu + size_t(e) * S::kUpScales + (size_t(16 * hc + tl) * S::kUpKB + kb0 + j) * 16,
                   true);
        }
      } else {
        const int kb = hc * (kHC / 32) + (r - Y::NU);
        if constexpr (KL) {  // thread pt: unit (pt >> 2) & 31, piece pt & 3 of each of the 6 blocks
          const uint8_t* wb = reinterpret_cast<const uint8_t*>(Wd) + (size_t(e) * (S::L / 128) * S::I + kb * 32) * 64;
          const int u = (pt >> 2) & 31, c = pt & 3;
#pragma unroll
          for (int d = 0; d < S::L / 128; d++)
            gk::cp16(sw + d * 2048 + kuoff(u, 16 * c), wb + (size_t(d) * S::I + u) * 64 + c * 16, true);
        } else {
          const uint8_t* wb = reinterpret_cast<const uint8_t*>(Wd + size_t(e) * S::kDnWords) + size_t(kb) * 256;
#pragma unroll
          for (int n = 0; n < kWB / 16 / 128; n++) {
            const int i = pt + 128 * n, T = i >> 4, pc = i & 15;
            gk::cp16(sw + i * 16, wb + size_t(T) * S::kDnKB * 256 + pc * 16, true);
          }
        }
        if (pt < 48) {
          if constexpr (CSD)
            gk::cp4(sw + kWB + pt * 4, WSd + size_t(e) * S::kDnCs + size_t(pt) * S::kDnCT + 16 + kb * 4, true);
          else
            gk::cp16(sw + kWB + pt * 16, WSd + size_t(e) * S::kDnScales + (size_t(pt) * S::kDnKB + kb) * 16, true);
        }
      }
    };
    for (int k = 0;; k++) {
      // tile k − 1's up stages read by every consumer warp: z, zs and the record are free (the record: one slot — the
      // consumers read tile k − 1's before its first stage, behind named barrier 2)
      if (k > 0) latent::mb_wait(zfree, (k - 1) & 1);
      if (pt == 0) ti[0] = atomicAdd(ntiles + 1, 1);
      latent::bar_sync(3, 128);  // (and every copy thread past the last tile's reads of ti)
      const int it = ti[0];
      const bool more = it < ntl;
      int e = 0, q0 = 0, p0 = 0, nq = 0;
      if (more) {
        const int2 tl = tiles[it];
        e = tl.x, q0 = tl.y, p0 = off[e], nq = min(kNP, cnt[e] - q0);
      }
      if (pt == 0) ti[1 + kNP] = e;
      if (pt == 0) *rec = make_int4(more ? 1 : 0, p0 + q0, nq, k & 1);
      if (pt < kNP) ti[1 + pt] = pt < nq ? __ldg(prow + p0 + q0 + pt) : 0;
      latent::bar_arrive(2, kFwT);  // (the consumers' bar_sync: 256 + these 128)
      latent::bar_sync(3, 128);     // the rows in ti; ti[0] read by every copy thread
      if (!more) break;
      // the tile's latent rows + scales (k_fu's head)
#pragma unroll 4
      for (int i = pt; i < kNP * (S::L / 16); i += 128) {
        const int q = i / (S::L / 16), c = i - q * (S::L / 16);
        gk::cp16(sz + q * Y::kZR + c * 16, zq + size_t(ti[1 + q]) * S::L + c * 16, q < nq);
      }
      if (pt < kNP * (S::kLs / 16)) {
        const int q = pt / (S::kLs / 16), c = pt - q * (S::kLs / 16);
        gk::cp16(szs + q * kZSR + c * 16, zs + size_t(ti[1 + q]) * S::kLs + c * 16, q < nq);
      }
      if constexpr (CSD) {
        if (pt >= 64 && pt < 112)
          gk::cp16(smem + W::oDB + (k & 1) * 768 + (pt - 64) * 16, WSd + size_t(e) * S::kDnCs + size_t(pt - 64) * S::kDnCT,
                   true);
      }
#pragma unroll 1
      for (int s = 0; s < Y::NS; s++) {  // (stage s of tile k: buffer s % 4; its previous use's release phase below)
        const int b = s & (kST - 1);
        if (k > 0 || s >= kST) latent::mb_wait(&empty[b], ((s / kST) & 1) ^ 1);
        load(s, b);
        latent::cp_arrive(&full[b]);
      }
    }
    gk::cp_wait<0>();
    return;
  }

  // ================= consumers (k_fu's code, the barriers replaced) =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kFwRC));
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3, rho = g + 8 * (lane & 1);
  const int rd = warp >> 1, ph = warp & 1;
  const uint64_t pl = moe_common::pol_last();
  for (;;) {
    latent::bar_sync(2, kFwT);  // the producers' record of the next tile
    const int4 rc = *rec;
    if (!rc.x) break;
    const int pe = rc.y, nq = rc.z;
    const uint8_t* sdb = smem + W::oDB + rc.w * 768;
    float acc[12][2][4];
#pragma unroll
    for (int m = 0; m < 12; m++)
#pragma unroll
      for (int n = 0; n < 2; n++) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;
    const int ntv = min(4, (nq + 7) / 8);
    const int nvd = min(2, max(0, (nq - 16 * ph + 7) / 8));
#pragma unroll 1
    for (int hc = 0; hc < Y::NC; hc++) {
      uint8_t* sh = smem + W::oH + (hc & 1) * (kNP * kHR);
      uint8_t* shs = smem + W::oHS + (hc & 1) * (kNP * kHSR);
      float au[2][4][4];
#pragma unroll
      for (int m = 0; m < 2; m++)
#pragma unroll
        for (int n = 0; n < 4; n++) au[m][n][0] = au[m][n][1] = au[m][n][2] = au[m][n][3] = 0.f;
      uint32_t bu0 = 0, bu1 = 0;
#pragma unroll 1
      for (int r = 0; r < Y::NU; r++) {
        const int st = hc * Y::NPC + r, b = st & (kST - 1);
        latent::mb_wait(&full[b], (st / kST) & 1);
        const uint8_t* sw = ring + b * kSB;
        if constexpr (CSU) {
          if (r == 0) bu0 = sub[(2 * warp) * 16 + rho], bu1 = sub[(2 * warp + 1) * 16 + rho];
        }
#pragma unroll
        for (int kbl = 0; kbl < kUKB; kbl++) {
          const int kb = r * kUKB + kbl;
          uint32_t A[2][4], sa[2];
#pragma unroll
          for (int m = 0; m < 2; m++) {
            const int tl = 2 * warp + m;
            const uint2 w = *reinterpret_cast<const uint2*>(sw + ((tl * kUKB + kbl) * 32 + lane) * 8);
            A[m][0] = gk::e2m1x4_expand(w.x & 0xFFFF), A[m][1] = gk::e2m1x4_expand(w.x >> 16);
            A[m][2] = gk::e2m1x4_expand(w.y & 0xFFFF), A[m][3] = gk::e2m1x4_expand(w.y >> 16);
            if constexpr (CSU)
              sa[m] = cs_d(*reinterpret_cast<const uint32_t*>(sw + kWB + (tl * kUKB + kbl) * 4), rho, m ? bu1 : bu0);
            else
              sa[m] = sw[kWB + (tl * kUKB + kbl) * 16 + rho];
          }
#pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            if (nt < ntv) {
              const int q = 8 * nt + g;
              const uint8_t* p = sz + q * Y::kZR + kb * 32 + 4 * t;
              const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p), b1 = *reinterpret_cast<const uint32_t*>(p + 16);
              const uint32_t sb = szs[q * kZSR + kb];
#pragma unroll
              for (int m = 0; m < 2; m++)
                gk::mma_e2m1_e4m3(au[m][nt], A[m][0], A[m][1], A[m][2], A[m][3], b0, b1, sa[m], sb);
            }
          }
        }
        __syncwarp();
        if (lane == 0) {
          latent::mb_arrive(&empty[b]);
          if (hc == Y::NC - 1 && r == Y::NU - 1) latent::mb_arrive(zfree);  // the tile's last z read
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        if (nt < ntv) {
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const int q = 8 * nt + 2 * t + i;
            float h[4];
            h[0] = Act::f(au[0][nt][i]);
            h[1] = Act::f(au[0][nt][2 + i]);
            h[2] = Act::f(au[1][nt][i]);
            h[3] = Act::f(au[1][nt][2 + i]);
            float mx = fmaxf(fmaxf(fabsf(h[0]), fabsf(h[1])), fmaxf(fabsf(h[2]), fabsf(h[3])));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            const uint32_t sf = fi_ue8m0(mx);
            const float inv = fi_inv(sf);
            uint8_t* d = sh + q * kHR + 32 * warp;
            d[g] = uint8_t(fi_q(h[0], inv)), d[8 + g] = uint8_t(fi_q(h[1], inv));
            d[16 + g] = uint8_t(fi_q(h[2], inv)), d[24 + g] = uint8_t(fi_q(h[3], inv));
            if (g == 0) shs[q * kHSR + warp] = uint8_t(sf);
          }
        }
      }
      latent::bar_sync(1, 256);  // the chunk's h (all 8 groups) written
#pragma unroll 1
      for (int j = 0; j < Y::ND; j++) {
        const int st = hc * Y::NPC + Y::NU + j, b = st & (kST - 1);
        latent::mb_wait(&full[b], (st / kST) & 1);
        const uint8_t* sw = ring + b * kSB;
        uint32_t bh[2][2], sbv[2];
#pragma unroll
        for (int n = 0; n < 2; n++) {
          const int q = 16 * ph + 8 * n + g;
          const uint8_t* p = sh + q * kHR + j * 32 + 4 * t;
          bh[n][0] = *reinterpret_cast<const uint32_t*>(p), bh[n][1] = *reinterpret_cast<const uint32_t*>(p + 16);
          sbv[n] = shs[q * kHSR + j];
        }
#pragma unroll
        for (int G = 0; G < 3; G++) {
          const int gg = 3 * rd + G;
          uint32_t A[4][4], sa[4];
          if constexpr (KL) {
            const uint8_t* bw = sw + (gg >> 1) * 2048;
            const int u0 = 4 * t, bo = 32 * (gg & 1) + 4 * g;
            uint32_t V[4], U[4], X[4], Z[4];
#pragma unroll
            for (int jj = 0; jj < 4; jj++)
              V[jj] = *reinterpret_cast<const uint32_t*>(bw + kuoff(u0 + jj, bo)),
              U[jj] = *reinterpret_cast<const uint32_t*>(bw + kuoff(u0 + 16 + jj, bo));
            tr4(V, X), tr4(U, Z);
#pragma unroll
            for (int m = 0; m < 4; m++) A[m][0] = klo(X[m]), A[m][1] = khi(X[m]), A[m][2] = klo(Z[m]), A[m][3] = khi(Z[m]);
          } else {
#pragma unroll
            for (int m = 0; m < 4; m++) {
              const uint2 w = *reinterpret_cast<const uint2*>(sw + ((4 * gg + m) * 32 + lane) * 8);
              A[m][0] = gk::e2m1x4_expand(w.x & 0xFFFF), A[m][1] = gk::e2m1x4_expand(w.x >> 16);
              A[m][2] = gk::e2m1x4_expand(w.y & 0xFFFF), A[m][3] = gk::e2m1x4_expand(w.y >> 16);
            }
          }
#pragma unroll
          for (int m = 0; m < 4; m++) {
            const int T = 4 * gg + m;
            if constexpr (CSD)
              sa[m] = cs_d(*reinterpret_cast<const uint32_t*>(sw + kWB + T * 4), rho, sdb[T * 16 + rho]);
            else
              sa[m] = sw[kWB + T * 16 + rho];
          }
#pragma unroll
          for (int n = 0; n < 2; n++) {
            if (n < nvd) {
#pragma unroll
              for (int m = 0; m < 4; m++)
                gk::mma_e2m1_e4m3(acc[4 * G + m][n], A[m][0], A[m][1], A[m][2], A[m][3], bh[n][0], bh[n][1], sa[m], sbv[n]);
            }
          }
        }
        __syncwarp();  // (the tile's last 3 stages: released after the combine's staging, below)
        if (lane == 0 && st < Y::NS - (kST - 1)) latent::mb_arrive(&empty[b]);
      }
    }
    // the combine (k_fu's): every warp past the tile's last stage (the staging is the ring past buffer 0), then the
    // per-pair numbers and chain states
    latent::bar_sync(1, 256);  // every warp's reads of the tile's last stages done
    const int qj = 16 * ph + lane;
    const bool valid = lane < 16 && qj < nq;
    int pj = 0, rowj = 0, kj = 0;
    float wj = 0.f;
    if (valid) {
      pj = pe + qj;
      const int fl = pfl[pj];
      rowj = fl / S::K, kj = fl - rowj * S::K, wj = wts[fl];
    }
    uint32_t* const sp0 = cst + size_t(rowj) * (S::L / 64) + 3 * rd;
    uint32_t sj3[3] = {0u, 0u, 0u};
    if (valid) {
#pragma unroll
      for (int sg = 0; sg < 3; sg++) sj3[sg] = moe_common::ld_acquire(sp0 + sg);
    }
    float* ysw = reinterpret_cast<float*>(ring + kYO) + warp * 16 * kYS;
#pragma unroll 1
    for (int sg = 0; sg < 3; sg++) {
      if (16 * ph >= nq) break;  // warp-uniform
      __syncwarp();
#pragma unroll
      for (int n2 = 0; n2 < 2; n2++)
#pragma unroll
        for (int m = 0; m < 4; m++)
#pragma unroll
          for (int i = 0; i < 4; i++)
            ysw[(8 * n2 + 2 * t + (i & 1)) * kYS + 16 * m + g + (i < 2 ? 0 : 8)] =
                sg == 0 ? acc[m][n2][i] : sg == 1 ? acc[4 + m][n2][i] : acc[8 + m][n2][i];
      __syncwarp();
      const uint32_t sj = sg == 0 ? sj3[0] : sg == 1 ? sj3[1] : sj3[2];
      moe_common::chain16<S::K, S::L, kYS, false>(pf::DnChain<S, OutT>{park, pidx, wts, out, ld}, ysw, 192 * rd + 64 * sg,
                                                  lane, valid, pj, rowj, kj, wj, valid ? sp0 + sg : cst, sj, run, pl);
    }
    __syncwarp();
    if (lane == 0) {
#pragma unroll
      for (int i = 1; i < kST; i++) latent::mb_arrive(&empty[i]);  // the staging read: buffers 1 … 3 the next tile's
    }
  }
}

template <class S, class Act, class OutT, bool CSU, bool CSD, bool KL>
void launch_w(const Experts<S>& E, const lata8::Scratch<S>& sc, const Scratch<S>& fs, const pf::DnScratch<S>& ds,
              const uint8_t* zq, const uint8_t* zs, const float* w, OutT* out, int ld, cudaStream_t s) {
  constexpr int sm = LayW<S>::bytes;
  static const int grid = [] {
    cudaFuncSetAttribute(k_fw<S, Act, OutT, CSU, CSD, KL>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    int dev = 0, nsm = 0, occ = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_fw<S, Act, OutT, CSU, CSD, KL>, kFwT, sm);
    return std::max(1, nsm) * std::max(1, occ);
  }();
  k_fw<S, Act, OutT, CSU, CSD, KL><<<grid, kFwT, sm, s>>>(E.up, CSU ? E.upc : E.ups, E.dn, CSD ? E.dnc : E.dns, zq, zs,
                                                        sc.cnt, sc.off, fs.tiles, fs.ntiles, sc.prow, ds.pfl, sc.pidx, w,
                                                        ds.run, sc.y, ds.cst, out, ld);
}

template <class S, class Act, class OutT, bool CSU, bool CSD, bool KL>
void launch(const Experts<S>& E, const lata8::Scratch<S>& sc, const Scratch<S>& fs, const pf::DnScratch<S>& ds,
            const uint8_t* zq, const uint8_t* zs, const float* w, OutT* out, int ld, cudaStream_t s) {
  constexpr int sm = Lay<S>::bytes;
  static const int grid = [] {  // the SMs × the CTAs one holds (1: the shared memory)
    cudaFuncSetAttribute(k_fu<S, Act, OutT, CSU, CSD, KL>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<S>::bytes);
    int dev = 0, nsm = 0, occ = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_fu<S, Act, OutT, CSU, CSD, KL>, 256, Lay<S>::bytes);
    return std::max(1, nsm) * std::max(1, occ);
  }();
  k_fu<S, Act, OutT, CSU, CSD, KL><<<grid, 256, sm, s>>>(E.up, CSU ? E.upc : E.ups, E.dn, CSD ? E.dnc : E.dns, zq, zs,
                                                       sc.cnt, sc.off, fs.tiles, fs.ntiles, sc.prow, ds.pfl, sc.pidx, w,
                                                       ds.run, sc.y, ds.cst, out, ld);
}
// pf::run_dn's contract (the same outputs, bit for bit; sc.y is the park buffer, sc.hq / hs not written): plan + tiles
// of kNP pairs + pair slots, then the fused kernel in the scale forms / w2 layout the experts hold — ws: its
// warp-specialized form (k_fw, P2914; the same bits)
template <class S, class Act, class OutT>
void run(const Experts<S>& E, const lata8::Scratch<S>& sc, const Scratch<S>& fs, const pf::DnScratch<S>& ds,
         const uint8_t* zq, const uint8_t* zs, const int* ids, const float* w, int M, OutT* out, int ld,
         cudaStream_t s, bool ws = false) {
  if (M <= 0) return;
  plan<S>(sc, fs, ds, ids, M, s);
  const bool cu = E.upc != nullptr, cd = E.dnc != nullptr;
#define PLUS_FU_L(CU, CD, KL_)                                                              \
  (ws ? launch_w<S, Act, OutT, CU, CD, KL_>(E, sc, fs, ds, zq, zs, w, out, ld, s)           \
      : launch<S, Act, OutT, CU, CD, KL_>(E, sc, fs, ds, zq, zs, w, out, ld, s))
  if (E.dk) {
    if (cu) cd ? PLUS_FU_L(true, true, true) : PLUS_FU_L(true, false, true);
    else cd ? PLUS_FU_L(false, true, true) : PLUS_FU_L(false, false, true);
  } else {
    if (cu) cd ? PLUS_FU_L(true, true, false) : PLUS_FU_L(true, false, false);
    else cd ? PLUS_FU_L(false, true, false) : PLUS_FU_L(false, false, false);
  }
#undef PLUS_FU_L
}

}  // namespace PLUS_NS::expert::lata8::fu
