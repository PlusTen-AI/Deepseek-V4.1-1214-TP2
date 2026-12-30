// indexer.cu — DeepSeek-V4.1-Flash-1214's indexer kernels (contract: indexer.h): the query prep, the e2m1 scores and
// the selections through the common idxsel library (entry lists: kRatio rules; layer 20's blocks and the candidate
// entries of 24 … 36: idxsel's two-level kernels k_blk0 / k_selc).
#include "kernels/attn/indexer.h"

#include <cooperative_groups.h>

#include <algorithm>

#include "core/log.h"
#include "kernels/attn/csa_dev.cuh"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/idxsel/idxsel.cuh"
#include "kernels/idxsel/csel2.cuh"  // (P4963: k_t0x)
#include "kernels/attn/p4963_idx_csel.cuh"
#include "kernels/latent/keyfmt.cuh"
#include "model/patches.h"

namespace PLUS_NS {
namespace {

namespace kf = latent::kf;
using idxsel::Cand;
using idxsel::Seq;

// the selection rules: entries of a ratio's index layers (top 512, every entry when U ≤ 512) and layer 20's blocks
template <int RATIO>
struct EntRule {
  static constexpr int kTop = kIdxTop, kPool = 1, kLd = kCsaListLd, kRatio = RATIO;
  static constexpr bool kOwnTail = false, kCountLast = false, kDense = true, kCount = true;
};
struct BlkRule {
  static constexpr int kTop = kCandBlocks, kList = kCandBlocks, kPool = 1, kLd = kCandBlocks;
  static constexpr bool kOwnTail = false, kCountLast = false, kDense = false, kCount = false;
};
constexpr int kBlk = kCandBlock;                 // 8 entries a block
constexpr int kCandEnt = kBlk * kCandBlocks;     // 16,384 candidate entries a row at most
constexpr int kQRow = kIdxHeads * kIdxRowBytes;  // 2,176 B of queries a row
int g_pfc_form = 0;  // P4964's score kernel (tests: 1 = k_score's grid; 0 = k_score_d)
constexpr int kSelMinU = 16384;  // P4915 idx_pf_sel: the least entries (highest row) of a pass that takes the sampled bound
static_assert(kIdxHeads == 32 && kIdxDim == 128 && kIdxRowBytes == 68, "32 index heads × 128, Fp4x32 rows");

// ---- queries: grid (M, 32 heads), one warp a head (lane: values 4l … 4l + 3) ------------------------------------------
__global__ void __launch_bounds__(32) k_q_prep(const bf16* __restrict__ qi, long ldqi, const bf16* __restrict__ wp,
                                              long ldwp, const CsaRow* __restrict__ rows, const float2* __restrict__ cs,
                                              uint8_t* q, float* w) {
  const int r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
  if (rows[r].slot < 0) return;
  const uint2 u = *reinterpret_cast<const uint2*>(qi + (size_t)r * ldqi + (size_t)h * kIdxDim + 4 * lane);
  float v[4] = {latent::bf_lo(u.x), latent::bf_hi(u.x), latent::bf_lo(u.y), latent::bf_hi(u.y)};
  if (lane >= 16) {  // dims 64 … 127: pairs 2(l − 16), 2(l − 16) + 1
    const float2* c = cs + (size_t)r * (kRope / 2) + 2 * (lane - 16);
    rope2(v[0], v[1], c[0].x, c[0].y);
    rope2(v[2], v[3], c[1].x, c[1].y);
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = latent::rbf(v[i]);
  }
  kf::fp4x32_store4(q + ((size_t)r * kIdxHeads + h) * kIdxRowBytes, lane, v);
  if (h == 0) w[(size_t)r * kIdxHeads + lane] = __fmul_rn(__bfloat162float(wp[(size_t)r * ldwp + lane]), 0.015625f);
}

// ---- scores ------------------------------------------------------------------------------------------------------------
// grid (cdiv(rows, kRG), chunks of kKC compact entries), 8 warps: warp w = row slot w / 2 of the CTA's kRG rows, heads
// 16·(w & 1) …; tiles of kKT entries. A row's compact entry i is entry i (plain) or entry 8·cand[j].g + e for i = 8j + e
// (candidate mode); a row of the CTA scores its i < n (its U, or its valid candidates; 0: a dense or padding row). Key
// tiles: one shared by the CTA's rows when they are one sequence (plain mode), else one a row slot — the same bytes
// either way, so a row's scores do not depend on its neighbours.
constexpr int kRG = 4, kKT = 64, kKC = 1024, kXS = kIdxDim + 16;
struct ScoreP {
  const uint8_t* q;
  const float* w;
  const uint8_t* keys;
  long long key_stride;
  const CsaRow* rows;
  int ratio;
  const Cand* cand;
  int ldc;
  float* L;
  int ldl;
  float* Lb;
  int ldb;
  int* nc;
  int r0, rows_n;
};
struct ScoreSm {
  uint8_t sq[kRG * kIdxHeads][kXS];  // the rows' queries, one e2m1 value a byte (bits 5:2)
  uint8_t sqs[kRG * kIdxHeads][4];
  uint8_t sk[kRG][kKT][kXS];         // key tiles
  uint8_t sks[kRG][kKT][4];
  float part[8][kKT];                // a warp's 16-head sums
  float sc[kRG][kKT];                // the tile's scores (block maxima)
  int n[kRG], slot[kRG];
};

template <bool CAND>
__global__ void __launch_bounds__(256) k_score(ScoreP p) {
  extern __shared__ __align__(16) uint8_t smraw[];
  ScoreSm& S = *reinterpret_cast<ScoreSm*>(smraw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rb = blockIdx.x * kRG, c0 = blockIdx.y * kKC;
  if (tid < kRG) {
    const int pr = rb + tid;
    int n = 0, sl = -1;
    if (pr < p.rows_n) {
      const int r = p.r0 + pr;
      const CsaRow rw = p.rows[r];
      if (rw.slot >= 0) {
        const int U = (rw.pos + 1) / p.ratio;
        sl = rw.slot;
        if (U > kIdxTop) {
          if constexpr (CAND) {
            const int ncb = idxsel::cand_count<kCandBlocks>(p.cand + (size_t)r * p.ldc);
            n = kBlk * (ncb - (U + kBlk - 1) / kBlk) + U;
          } else {
            n = U;
          }
        }
      }
      if (CAND && blockIdx.y == 0) p.nc[pr] = n;
    }
    S.n[tid] = n, S.slot[tid] = sl;
  }
  __syncthreads();
  int nmax = 0;
  bool same = !CAND;
#pragma unroll
  for (int i = 0; i < kRG; i++) {
    nmax = max(nmax, S.n[i]);
    if (S.n[i] > c0 && S.slot[i] != S.slot[0]) same = false;
  }
  if (c0 >= nmax) return;
  // the queries (rows with n = 0: not read)
  for (int i = tid; i < kRG * kIdxHeads * 17; i += 256) {
    const int hr = i / 17, wd = i - hr * 17, rs = hr / kIdxHeads;
    uint32_t x = 0;
    if (S.n[rs] > 0) x = *reinterpret_cast<const uint32_t*>(p.q + (size_t)(p.r0 + rb + rs) * kQRow +
                                                             (hr % kIdxHeads) * kIdxRowBytes + 4 * wd);
    if (wd < 16) *reinterpret_cast<uint2*>(&S.sq[hr][8 * wd]) = make_uint2(gk::e2m1x4_expand(x & 0xFFFFu), gk::e2m1x4_expand(x >> 16));
    else *reinterpret_cast<uint32_t*>(&S.sqs[hr][0]) = x;
  }
  const int rs = warp >> 1, h0 = 16 * (warp & 1);
  float w0 = 0.f, w1 = 0.f;
  if (S.n[rs] > 0) {
    const float* wr = p.w + (size_t)(p.r0 + rb + rs) * kIdxHeads;
    w0 = wr[h0 + g], w1 = wr[h0 + g + 8];
  }
  const int ntile = same ? 1 : kRG;
  const int cend = min(c0 + kKC, nmax);
  for (int ts = c0; ts < cend; ts += kKT) {
    __syncthreads();  // the previous tile's readers are done
    for (int i = tid; i < ntile * kKT * 17; i += 256) {
      const int tl = i / (kKT * 17), rem = i - tl * (kKT * 17), k = rem / 17, wd = rem - k * 17;
      const int src = same ? 0 : tl;  // the row slot whose keys the tile holds (shared: the CTA's one sequence)
      const int ci = ts + k;
      const int lim = same ? nmax : S.n[src];
      uint32_t x = 0;
      if (ci < lim) {
        int e = ci;
        if constexpr (CAND) e = kBlk * p.cand[(size_t)(p.r0 + rb + src) * p.ldc + ci / kBlk].g + ci % kBlk;
        const int sl = same ? S.slot[0] : S.slot[src];
        x = *reinterpret_cast<const uint32_t*>(p.keys + sl * p.key_stride + (size_t)e * kIdxRowBytes + 4 * wd);
      }
      if (wd < 16) *reinterpret_cast<uint2*>(&S.sk[tl][k][8 * wd]) = make_uint2(gk::e2m1x4_expand(x & 0xFFFFu), gk::e2m1x4_expand(x >> 16));
      else *reinterpret_cast<uint32_t*>(&S.sks[tl][k][0]) = x;
    }
    __syncthreads();
    if (S.n[rs] > ts) {  // warp-uniform: this warp's row has entries in the tile
      const int tl = same ? 0 : rs, hr = kIdxHeads * rs + h0;
      float acc[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&S.sq[hr + g][32 * kk + 4 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&S.sq[hr + g + 8][32 * kk + 4 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&S.sq[hr + g][32 * kk + 16 + 4 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&S.sq[hr + g + 8][32 * kk + 16 + 4 * t]);
        const uint32_t sfa = S.sqs[hr + g + 8 * (lane & 1)][kk];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&S.sk[tl][8 * nt + g][32 * kk + 4 * t]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&S.sk[tl][8 * nt + g][32 * kk + 16 + 4 * t]);
          gk::mma_e2m1_e2m1(acc[nt], a0, a1, a2, a3, b0, b1, sfa, S.sks[tl][8 * nt + g][kk]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {  // per key: model.py 557-558 — bf16(dot), relu, bf16(· w) of heads g and g + 8,
        // then Σ over g in fp32 (xor 4, 8, 16)
        auto pr = [](float d, float w) { return latent::rbf(__fmul_rn(fmaxf(latent::rbf(d), 0.f), w)); };
        float s0 = __fadd_rn(pr(acc[nt][0], w0), pr(acc[nt][2], w1));
        float s1 = __fadd_rn(pr(acc[nt][1], w0), pr(acc[nt][3], w1));
#pragma unroll
        for (int off = 4; off < 32; off <<= 1)
          s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, off)), s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, off));
        if (g == 0) S.part[warp][8 * nt + 2 * t] = s0, S.part[warp][8 * nt + 2 * t + 1] = s1;
      }
    }
    __syncthreads();
    {  // the row's score: heads 0 … 15 + heads 16 … 31
      const int r2 = tid >> 6, k = tid & 63, ci = ts + k;
      float sc = -INFINITY;
      if (ci < S.n[r2]) {
        sc = latent::rbf(__fadd_rn(S.part[2 * r2][k], S.part[2 * r2 + 1][k]));  // bf16 (model.py's bf16 sum)
        p.L[(size_t)(rb + r2) * p.ldl + ci] = sc;
      }
      S.sc[r2][k] = sc;
    }
    if (p.Lb) {  // block maxima (layer 20, plain mode: compact index = entry, tiles block-aligned)
      __syncthreads();
      if (tid < kRG * (kKT / kBlk)) {
        const int r2 = tid / (kKT / kBlk), b = tid % (kKT / kBlk), i0 = ts + kBlk * b;
        if (i0 < S.n[r2]) {
          float m = S.sc[r2][kBlk * b];
#pragma unroll
          for (int e = 1; e < kBlk; e++) m = fmaxf(m, S.sc[r2][kBlk * b + e]);  // (−inf past U)
          p.Lb[(size_t)(rb + r2) * p.ldb + i0 / kBlk] = m;
        }
      }
    }
  }
}

constexpr int kScoreSmem = int(sizeof(ScoreSm));
template <bool CAND>
void launch_score(const ScoreP& p, int chunks, cudaStream_t s) {
  static const bool init = [] {
    CUDA_CHECK(cudaFuncSetAttribute(k_score<CAND>, cudaFuncAttributeMaxDynamicSharedMemorySize, kScoreSmem));
    return true;
  }();
  (void)init;
  k_score<CAND><<<dim3(cdiv(p.rows_n, kRG), chunks), 256, kScoreSmem, s>>>(p);
  CUDA_CHECK(cudaGetLastError());
}

// P4613 idx_pf: the plain-mode scores of a prefill-kind pass in Pico's form (the same values)
#include "kernels/attn/p4613_idx_pf.cuh"

// P4615 idx_dec: a decode-kind pass's scores (k_score_d) and selection (k_dsel)
#include "kernels/attn/p4615_idx_dec.cuh"

// P4950 idx_fuse: a decode-kind pass as one cluster launch from the raw query inputs
#include "kernels/attn/p4950_idx_fused.cuh"

// ---- the call's plan ---------------------------------------------------------------------------------------------------
struct Plan {
  int U;          // entries of the highest row
  int ldl, nch;   // scores a row (compact entries), k_sel0 / k_selc chunks
  int ldb, nchb;  // block maxima a row, block chunks (layer 20)
  size_t fixed, per_row;
};
inline size_t al(size_t b) { return (b + 255) & ~size_t(255); }
Plan plan(int ratio, bool blocks, bool cand, int M, int max_pos) {
  Plan p{};
  p.U = (max_pos + 1) / ratio;
  const int ce = cand ? std::min(p.U, kCandEnt) : p.U;  // compact entries at most
  p.ldl = (ce + 3) & ~3;
  p.nch = std::max(1, cdiv(ce, idxsel::kC0));
  const int fan = idxsel::kFanW;  // kPool 1 rules: k_mergew
  if (blocks) {
    const int nb = cdiv(p.U, kBlk);
    p.ldb = (nb + 3) & ~3;
    p.nchb = std::max(1, cdiv(nb, kCandBlocks));
  }
  p.fixed = al(size_t(M) * kCsaListLd * sizeof(Cand));
  p.per_row = size_t(p.ldl) * 4 + size_t(p.nch + cdiv(p.nch, fan)) * kCsaListLd * sizeof(Cand) + 4;
  if (blocks) p.per_row += size_t(p.ldb) * 4 + size_t(p.nchb + cdiv(p.nchb, fan)) * kCandBlocks * sizeof(Cand);
  return p;
}

template <int RATIO>
void run(const IdxRun& a, int M, uint8_t* ws, size_t ws_bytes, cudaStream_t s) {
  using R = EntRule<RATIO>;
  // P4916 idx_cand_all: a prefill-kind candidate pass (layers 24 … 36) whose highest row has ≤ 16,384 entries — every
  // row's ≤ 2048 blocks are all layer 20's candidates, so its compact entries are its entries in order: the plain pass
  // (P4613's scores, the dense selection by the same unique key64, the global entry as g) gives the same lists
  const bool cand = a.cand != nullptr &&
                    !(a.prefill && (a.max_pos + 1) / RATIO <= kCandEnt && patch::on(patch::idx_cand_all));
  const bool blocks = a.blocks != nullptr;
  if (RATIO == 2 && (cand || blocks)) qlog::fail("indexer", "candidate blocks: ratio-1 layers only");
  const Plan pl = plan(RATIO, blocks, cand, M, a.max_pos);
  if (pl.U <= kIdxTop) {  // every row dense: every entry (no scores; layers 24 … read no blocks then either)
    idxsel::merge_final<R>(nullptr, 1, a.seqs, a.B, M, a.idx, a.cnt, false, s);
    return;
  }
  // P4950 idx_fuse: the raw query inputs given, a decode-kind call in P4615's bounds — one launch (p4950_idx_fused.cuh)
  if (a.qi && !a.prefill && M <= 64 && patch::on(patch::idx_dec) && patch::on(patch::idx_fuse)) {
    const int ce = cand ? std::min(pl.U, kCandEnt) : pl.U;
    if (ce <= kDselMax) {
      const p4950::FP fp{a.qi, a.ldqi, a.wp, a.ldwp, a.cs, a.keys, a.key_stride, a.rows, RATIO, a.cand, a.ldc,
                         a.blocks, a.idx, a.cnt, a.test_L, a.test_ldl};
      if (cand) p4950::launch<true>(fp, M, ce, s);
      else p4950::launch<false>(fp, M, ce, s);
      return;
    }
  }
  if (a.qi) idx_q_prep(a.qi, a.ldqi, a.wp, a.ldwp, a.rows, a.cs, M, a.q, s);  // (the caller left the queries to the pass)
  if (ws_bytes < pl.fixed + pl.per_row) qlog::fail("indexer", "workspace %zu B < one row (%zu B)", ws_bytes, pl.fixed + pl.per_row);
  const int P = int(std::min<size_t>(M, (ws_bytes - pl.fixed) / pl.per_row));
  Cand* cl = reinterpret_cast<Cand*>(ws);  // the rank lists [M][512]
  uint8_t* w = ws + pl.fixed;
  float* L = reinterpret_cast<float*>(w);
  Cand* la = reinterpret_cast<Cand*>(w + al(size_t(P) * pl.ldl * 4));
  Cand* lb = la + size_t(P) * pl.nch * kCsaListLd;
  uint8_t* wb = reinterpret_cast<uint8_t*>(lb + size_t(P) * cdiv(pl.nch, idxsel::kFanW) * kCsaListLd);
  float* Lb = nullptr;
  Cand *ba = nullptr, *bb = nullptr;
  int* nc = nullptr;
  if (blocks) {
    Lb = reinterpret_cast<float*>(wb);
    ba = reinterpret_cast<Cand*>(wb + al(size_t(P) * pl.ldb * 4));
    bb = ba + size_t(P) * pl.nchb * kCandBlocks;
    wb = reinterpret_cast<uint8_t*>(bb + size_t(P) * cdiv(pl.nchb, idxsel::kFanW) * kCandBlocks);
  }
  nc = reinterpret_cast<int*>(wb);
  // P4615 idx_dec: a decode-kind pass of ≤ 64 rows whose rows hold ≤ kDselMax compact entries — the scores by
  // k_score_d, the selection by k_dsel straight into the final lists (no k_sel0 / k_selc, merge tree or merge_final)
  const int ce = cand ? std::min(pl.U, kCandEnt) : pl.U;
  const bool dec = !a.prefill && M <= 64 && ce <= kDselMax && patch::on(patch::idx_dec);
  // P4964 idx_pf_cand: a prefill-kind candidate pass (layers 24 … 36 past 16K positions: P4916 takes the rest) by P4615's
  // kernels in passes — its scores (k_score_d: a row group's tiles a CTA, the blocks' g in shared memory once, the next
  // tile's keys ahead; g_pfc_form 1: k_score's grid) and k_dsel (a CTA a row: the radix over its ≤ 16,384 okeys, the
  // final list) — the same scores, the same lists (P4615's equivalence), instead of k_score + select_cand + the merge
  // tree + merge_final
  const bool pfc = cand && a.prefill && !blocks && ce <= kDselMax && patch::on(patch::idx_pf_cand);
  // P4915 idx_pf_sel: a prefill-kind plain pass (no blocks) of ≥ kSelMinU entries — the sampled bound (HY4.1 P2114 /
  // P2110 / P2113 through idxsel k_t0s / k_csels): the sample's okeys (every st-th 64-entry page), T0 = its 512th key
  // level's lower edge (≤ the row's 512th key64 over all entries), the other entries scored keeping only key64 ≥ T0,
  // the exact top 512 of those sorted by entry — the dense path's list (the top 512 by a unique key is one set). Room
  // for every entry a row (no count can overflow); passes of what the workspace holds
  if (!cand && !blocks && !dec && a.prefill && pl.U >= kSelMinU && patch::on(patch::idx_pf) && patch::on(patch::idx_pf_sel)) {
    const int st = idxsel::sample_stride(pl.U);
    const int ldk = (idxsel::sample_count(pl.U, st) + 3) & ~3, ld = (pl.U + 3) & ~3;  // (16-byte rows: k_csels' loads)
    const size_t per_row = size_t(ldk) * 4 + size_t(ld) * 8 + 20;  // (+ P4963's smx)
    if (ws_bytes >= pl.fixed + 4096 + per_row) {
      const int P2 = int(std::min<size_t>(M, (ws_bytes - pl.fixed - 4096) / per_row));
      Cand* cl2 = reinterpret_cast<Cand*>(ws);
      uint8_t* w2 = ws + pl.fixed;
      uint32_t* Lk = reinterpret_cast<uint32_t*>(w2);
      uint32_t* ck = reinterpret_cast<uint32_t*>(w2 + al(size_t(P2) * ldk * 4));
      int* cg = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(ck) + al(size_t(P2) * ld * 4));
      uint64_t* T0 = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(cg) + al(size_t(P2) * ld * 4));
      int* cn = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(T0) + al(size_t(P2) * 8));
      uint32_t* smx = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(cn) + al(size_t(P2) * 4));  // (P4963)
      const bool c512 = patch::on(patch::idx_pf_csel);  // P4963: k_t0x / k_csel512 (the same T0, candidates, lists)
      for (int r0 = 0; r0 < M; r0 += P2) {
        const int rows = std::min(P2, M - r0);
        ScoreP sp{a.q.q, a.q.w, a.keys, a.key_stride, a.rows, RATIO, nullptr, 0, nullptr, 0, nullptr, 0, nullptr, r0, rows};
        pf4613::SelP q;
        q.st = st, q.Lk = Lk, q.ldk = ldk, q.T0 = T0, q.cnt = cn, q.ck = ck, q.cg = cg, q.ld = ld;
        launch_score_pf<1>(sp, pl.U, s, q);
        if (c512) idxsel::k_t0x<R><<<rows, idxsel::kLvThreads, 0, s>>>(Lk, ldk, a.seqs, a.B, r0, 0, 1, st, T0, cn, ck, cg,
                                                                       ld, 1, smx);
        else idxsel::k_t0s<R><<<rows, idxsel::kLvThreads, 0, s>>>(Lk, ldk, a.seqs, a.B, r0, 0, 1, st, T0, cn, ck, cg, ld, 1);
        CUDA_CHECK(cudaGetLastError());
        launch_score_pf<3>(sp, pl.U, s, q);
        if (c512)
          idxsel::k_csel512<R><<<rows, idxsel::kLvThreads, 0, s>>>(ck, cg, ld, cn, T0, smx, a.seqs, a.B, r0, 0, 1,
                                                                   cl2 + (size_t)r0 * kCsaListLd);
        else
          idxsel::k_csels<R><<<rows, idxsel::kLvThreads, 0, s>>>(ck, cg, ld, cn, a.seqs, a.B, r0, 0, 1,
                                                                  cl2 + (size_t)r0 * kCsaListLd);
        CUDA_CHECK(cudaGetLastError());
      }
      idxsel::merge_final<R>(cl2, 1, a.seqs, a.B, M, a.idx, a.cnt, false, s);
      return;
    }
  }
  for (int r0 = 0; r0 < M; r0 += P) {
    const int rows = std::min(P, M - r0);
    ScoreP sp{a.q.q, a.q.w, a.keys, a.key_stride, a.rows, RATIO, a.cand, a.ldc, L, pl.ldl, Lb, pl.ldb, nc, r0, rows};
    if (pfc) {  // P4964
      if (g_pfc_form == 1) launch_score<true>(sp, cdiv(ce, kKC), s);
      else launch_score_d<true>(sp, ce, s);
      launch_dsel<RATIO, true>(L, pl.ldl, a.cand + (size_t)r0 * a.ldc, a.ldc, nc, a.seqs, a.B, r0, rows, a.idx, a.cnt, s);
      continue;
    }
    if (dec) {
      if (cand) launch_score_d<true>(sp, ce, s);
      else launch_score_d<false>(sp, ce, s);
      if (blocks)
        idxsel::select_blocks<R, BlkRule, kBlk>(Lb, pl.ldb, a.seqs, a.B, r0, rows, pl.nchb, ba, bb,
                                                a.blocks + (size_t)r0 * kCandBlocks, s);
      if (cand)
        launch_dsel<RATIO, true>(L, pl.ldl, a.cand + (size_t)r0 * a.ldc, a.ldc, nc, a.seqs, a.B, r0, rows, a.idx, a.cnt, s);
      else launch_dsel<RATIO, false>(L, pl.ldl, nullptr, 0, nullptr, a.seqs, a.B, r0, rows, a.idx, a.cnt, s);
      continue;
    }
    const int chunks = cdiv(cand ? std::min(pl.U, kCandEnt) : pl.U, kKC);
    if (cand) {
      launch_score<true>(sp, chunks, s);
      idxsel::select_cand<R, kBlk>(L, pl.ldl, a.cand + (size_t)r0 * a.ldc, a.ldc, nc, a.seqs, a.B, r0, rows, pl.nch, la,
                                   lb, cl + (size_t)r0 * kCsaListLd, false, s);
    } else {
      if (a.prefill && patch::on(patch::idx_pf)) launch_score_pf(sp, pl.U, s);
      else launch_score<false>(sp, chunks, s);
      idxsel::select_dense<R>(L, pl.ldl, a.seqs, a.B, r0, rows, 0, 1, pl.nch, la, lb, cl + (size_t)r0 * kCsaListLd,
                              false, s);
    }
    if (blocks)
      idxsel::select_blocks<R, BlkRule, kBlk>(Lb, pl.ldb, a.seqs, a.B, r0, rows, pl.nchb, ba, bb,
                                              a.blocks + (size_t)r0 * kCandBlocks, s);
  }
  if (!dec && !pfc) idxsel::merge_final<R>(cl, 1, a.seqs, a.B, M, a.idx, a.cnt, false, s);
}

}  // namespace

void idx_q_prep(const bf16* qi, long ldqi, const bf16* wp, long ldwp, const CsaRow* rows, const float2* cs, int M,
                IdxQ q, cudaStream_t s) {
  if (M <= 0) return;
  k_q_prep<<<dim3(M, kIdxHeads), 32, 0, s>>>(qi, ldqi, wp, ldwp, rows, cs, q.q, q.w);
  CUDA_CHECK(cudaGetLastError());
}

size_t idx_ws_bytes(int ratio, bool blocks, bool cand, int M, int max_pos, int pass_rows) {
  const Plan p = plan(ratio, blocks, cand, M, max_pos);
  return p.fixed + size_t(std::max(1, pass_rows)) * p.per_row + 4096;
}

void idx_test_pfc(int form) { g_pfc_form = form; }

void idx_run(const IdxRun& a, int M, void* ws, size_t ws_bytes, cudaStream_t s) {
  if (M <= 0) return;
  if (a.ratio == 2) run<2>(a, M, static_cast<uint8_t*>(ws), ws_bytes, s);
  else if (a.ratio == 1) run<1>(a, M, static_cast<uint8_t*>(ws), ws_bytes, s);
  else qlog::fail("indexer", "ratio %d", a.ratio);
}

void idx_scores(const IdxRun& a, int r0, int rows, float* L, int ldl, float* Lb, int ldb, int* nc, cudaStream_t s) {
  if (rows <= 0) return;
  const int U = (a.max_pos + 1) / a.ratio;
  ScoreP sp{a.q.q, a.q.w, a.keys, a.key_stride, a.rows, a.ratio, a.cand, a.ldc, L, ldl, Lb, ldb, nc, r0, rows};
  const int chunks = std::max(1, cdiv(a.cand ? std::min(U, kCandEnt) : U, kKC));
  const int ce = a.cand ? std::min(U, kCandEnt) : U;
  if (!a.prefill && rows <= 64 && ce <= kDselMax && patch::on(patch::idx_dec)) {  // (P4615's score kernel: the same scores)
    if (a.cand) launch_score_d<true>(sp, ce, s);
    else launch_score_d<false>(sp, ce, s);
  } else if (a.cand) launch_score<true>(sp, chunks, s);
  else if (a.prefill && patch::on(patch::idx_pf)) launch_score_pf(sp, U, s);
  else launch_score<false>(sp, chunks, s);
}

}  // namespace PLUS_NS
