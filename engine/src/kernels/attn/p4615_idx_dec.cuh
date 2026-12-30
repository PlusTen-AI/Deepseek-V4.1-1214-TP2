// p4615_idx_dec.cuh — P4615 idx_dec (included by indexer.cu after k_score): a decode-kind indexer pass (≤ 64 rows, ≤
// kDselMax compact entries a row) in two launches — its scores (k_score_d) and its selection straight into the final
// lists (k_dsel) — instead of k_score (+ k_sel0 / k_selc, the merge tree and merge_final).
//   k_score_d  k_score's values: the same query and key expansions, the same e2m1 MMA chain over the k-groups, bf16(dot)
//              → relu → bf16(· w), the head-sum tree and its bf16 sum, the block maxima of a tile, the candidate counts
//              (each line of the tile's compute below is k_score's). What changes is the schedule: a fixed grid of about
//              one CTA an SM — (row groups, G = max(1, SMs / row groups)) — CTA (b, y) taking the tiles y, y + G, y + 2G, …
//              of its rows' compact entries (k_score: a CTA a chunk of 1024 entries, its 16 tiles one after another, most
//              CTAs of a decode pass idle); the next tile's key words requested into registers before the current tile's
//              MMAs (k_score: after the previous tile's readers); in candidate mode the g of the CTA's tiles' blocks read
//              into shared memory once (k_score: a dependent load before each key word).
#pragma once

constexpr int kScoreNI = (kRG * kKT * 17 + 255) / 256;  // key words a thread a tile at most (17)

template <bool CAND>
__global__ void __launch_bounds__(256) k_score_d(ScoreP p, int tcap) {
  extern __shared__ __align__(16) uint8_t smraw[];
  ScoreSm& S = *reinterpret_cast<ScoreSm*>(smraw);
  int* const sbg = reinterpret_cast<int*>(smraw + sizeof(ScoreSm));  // CAND: [kRG][tcap · 8] the CTA's blocks' g
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rb = blockIdx.x * kRG, G = gridDim.y, y = blockIdx.y, c0 = y * kKT;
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
      if (CAND && y == 0) p.nc[pr] = n;
    }
    S.n[tid] = n, S.slot[tid] = sl;
  }
  __syncthreads();
  int nmax = 0;
  bool same = !CAND;
#pragma unroll
  for (int i = 0; i < kRG; i++) {
    nmax = max(nmax, S.n[i]);
    if (S.n[i] > c0 && S.slot[i] != S.slot[0]) same = false;  // (rows with entries in this CTA's tiles)
  }
  if (c0 >= nmax) return;
  const int nt = ((nmax + kKT - 1) / kKT - y + G - 1) / G;  // this CTA's tiles: y + k·G < ⌈nmax / kKT⌉
  const int gl = tcap * (kKT / kBlk);                       // CAND: a row's sbg entries
  if constexpr (CAND) {  // the g of the blocks of the CTA's tiles (tile k: slots 8k … 8k + 7)
    for (int i = tid; i < kRG * nt * (kKT / kBlk); i += 256) {
      const int rs = i / (nt * (kKT / kBlk)), j = i - rs * (nt * (kKT / kBlk));
      const int blk = (y + (j / (kKT / kBlk)) * G) * (kKT / kBlk) + j % (kKT / kBlk);
      if (blk * kBlk < S.n[rs]) sbg[rs * gl + j] = p.cand[(size_t)(p.r0 + rb + rs) * p.ldc + blk].g;
    }
  }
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
  const int ntile = same ? 1 : kRG, nw = ntile * kKT * 17;
  if constexpr (CAND) __syncthreads();  // sbg written
  uint32_t xk[kScoreNI];
  auto fetch = [&](int k) {  // tile k's key words (k_score's loads; 0 past a row's entries)
    const int ts = (y + k * G) * kKT;
#pragma unroll
    for (int j = 0; j < kScoreNI; j++) {
      const int i = tid + 256 * j;
      uint32_t x = 0;
      if (i < nw) {
        const int tl = i / (kKT * 17), rem = i - tl * (kKT * 17), kk = rem / 17, wd = rem - kk * 17;
        const int src = same ? 0 : tl;
        const int ci = ts + kk;
        const int lim = same ? nmax : S.n[src];
        if (ci < lim) {
          int e = ci;
          if constexpr (CAND) e = kBlk * sbg[src * gl + k * (kKT / kBlk) + kk / kBlk] + ci % kBlk;
          const int sl = same ? S.slot[0] : S.slot[src];
          x = *reinterpret_cast<const uint32_t*>(p.keys + sl * p.key_stride + (size_t)e * kIdxRowBytes + 4 * wd);
        }
      }
      xk[j] = x;
    }
  };
  fetch(0);
  for (int k = 0; k < nt; k++) {
    const int ts = (y + k * G) * kKT;
    __syncthreads();  // the previous tile's readers are done
#pragma unroll
    for (int j = 0; j < kScoreNI; j++) {  // k_score's tile stores
      const int i = tid + 256 * j;
      if (i < nw) {
        const int tl = i / (kKT * 17), rem = i - tl * (kKT * 17), kk = rem / 17, wd = rem - kk * 17;
        const uint32_t x = xk[j];
        if (wd < 16) *reinterpret_cast<uint2*>(&S.sk[tl][kk][8 * wd]) = make_uint2(gk::e2m1x4_expand(x & 0xFFFFu), gk::e2m1x4_expand(x >> 16));
        else *reinterpret_cast<uint32_t*>(&S.sks[tl][kk][0]) = x;
      }
    }
    if (k + 1 < nt) fetch(k + 1);  // in flight under this tile's MMAs
    __syncthreads();
    if (S.n[rs] > ts) {  // warp-uniform: this warp's row has entries in the tile
      const int tl = same ? 0 : rs, hr = kIdxHeads * rs + h0;
      float acc[8][4];
#pragma unroll
      for (int nt8 = 0; nt8 < 8; nt8++) acc[nt8][0] = acc[nt8][1] = acc[nt8][2] = acc[nt8][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&S.sq[hr + g][32 * kk + 4 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&S.sq[hr + g + 8][32 * kk + 4 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&S.sq[hr + g][32 * kk + 16 + 4 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&S.sq[hr + g + 8][32 * kk + 16 + 4 * t]);
        const uint32_t sfa = S.sqs[hr + g + 8 * (lane & 1)][kk];
#pragma unroll
        for (int nt8 = 0; nt8 < 8; nt8++) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&S.sk[tl][8 * nt8 + g][32 * kk + 4 * t]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&S.sk[tl][8 * nt8 + g][32 * kk + 16 + 4 * t]);
          gk::mma_e2m1_e2m1(acc[nt8], a0, a1, a2, a3, b0, b1, sfa, S.sks[tl][8 * nt8 + g][kk]);
        }
      }
#pragma unroll
      for (int nt8 = 0; nt8 < 8; nt8++) {  // model.py 557-558 (k_score's)
        auto pr = [](float d, float w) { return latent::rbf(__fmul_rn(fmaxf(latent::rbf(d), 0.f), w)); };
        float s0 = __fadd_rn(pr(acc[nt8][0], w0), pr(acc[nt8][2], w1));
        float s1 = __fadd_rn(pr(acc[nt8][1], w0), pr(acc[nt8][3], w1));
#pragma unroll
        for (int off = 4; off < 32; off <<= 1)
          s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, off)), s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, off));
        if (g == 0) S.part[warp][8 * nt8 + 2 * t] = s0, S.part[warp][8 * nt8 + 2 * t + 1] = s1;
      }
    }
    __syncthreads();
    {  // the row's score: heads 0 … 15 + heads 16 … 31
      const int r2 = tid >> 6, kq = tid & 63, ci = ts + kq;
      float sc = -INFINITY;
      if (ci < S.n[r2]) {
        sc = latent::rbf(__fadd_rn(S.part[2 * r2][kq], S.part[2 * r2 + 1][kq]));  // bf16 (model.py's bf16 sum)
        p.L[(size_t)(rb + r2) * p.ldl + ci] = sc;
      }
      S.sc[r2][kq] = sc;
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

template <bool CAND>
void launch_score_d(const ScoreP& p, int ce, cudaStream_t s) {
  static const int sms = [] {
    int dev = 0, n = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    return n;
  }();
  constexpr int kTilesMax = (kCandEnt + kKT - 1) / kKT;  // (ce ≤ kDselMax = kCandEnt)
  static const bool init = [] {
    CUDA_CHECK(cudaFuncSetAttribute(k_score_d<CAND>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(sizeof(ScoreSm)) + (CAND ? kRG * kTilesMax * (kKT / kBlk) * 4 : 0)));
    return true;
  }();
  (void)init;
  const int rgs = cdiv(p.rows_n, kRG), G = std::max(1, sms / rgs);
  const int tcap = cdiv(cdiv(ce, kKT), G);
  const size_t smem = sizeof(ScoreSm) + (CAND ? size_t(kRG) * tcap * (kKT / kBlk) * 4 : 0);
  k_score_d<CAND><<<dim3(rgs, G), 256, smem, s>>>(p, tcap);
  CUDA_CHECK(cudaGetLastError());
}

// ---- P4615 idx_dec: a decode-kind pass's selection in one launch ------------------------------------------------------
constexpr int kDselNT = 1024, kDselMax = 16384;

// ---- P4951 idx_dsel16 / P4950 idx_fuse: the selection over 16-bit keys ----------------------------------------------
// A decode pass's scores are bf16 values (k_score's rbf), so the high 16 bits of their okey order them exactly as the
// whole okey does (the low 16 bits follow from the high: 0 for a positive value, 0xFFFF for a negative one; ±0 is +0):
// the top K by key64 = (okey, ~entry) is the set of keys16 > T16 plus the first `need` keys16 == T16 in entry order,
// where T16 is found by two 8-bit radix passes over the keys16 (k_dsel's radix_kth walks okey's 32 bits and then the
// entry bits — up to 8 passes — to the same set). Compact order is entry order (plain: i; candidate mode: the blocks
// sorted by g), so the ties are taken by their compact index: the same lists, bit for bit.
//   bin_find: every thread of the block calls it; threads 0 … 255 hold h = the count of bin 255 − tid (the others 0):
//             out[0] = the bin b with Σ_{bins > b} < need ≤ Σ_{bins ≥ b}, out[1] = need − Σ_{bins > b}
//   blk_excl: the block's exclusive prefix of v (ws: NT / 32 ints), *tot the total
template <int NT>
__device__ __forceinline__ int blk_excl(int v, int* ws, int* tot) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += u;
  }
  if (lane == 31) ws[w] = x;
  __syncthreads();
  int base = 0, all = 0;
#pragma unroll
  for (int j = 0; j < NT / 32; j++) {
    const int y = ws[j];
    base += j < w ? y : 0, all += y;
  }
  __syncthreads();
  *tot = all;
  return base + x - v;
}
template <int NT>
__device__ __forceinline__ void bin_find(int h, int need, int* ws, int* out) {
  int tot;
  const int ex = blk_excl<NT>(threadIdx.x < 256 ? h : 0, ws, &tot);
  const int tid = threadIdx.x;
  if (tid < 256 && ex + h >= need && ex < need) out[0] = 255 - tid, out[1] = need - ex;
  __syncthreads();
}

// A CTA a row of the pass (1024 threads), writing the row's final list (idx, cnt) as idxsel's k_sel0 / k_selc + merge
// tree + merge_final do, from the same rule: a row with U ≤ 512 entries (and a padding row: U = 0) — every entry 0 … U − 1
// and count U (merge_final's dense_row); else its n compact scores (plain: n = U, entry i; candidate mode: n = nc, entry
// 8·cand[i / 8].g + i % 8 — the blocks sorted, so compact order is entry order) as okeys in shared memory, the threshold
// T of the top 512 by key64(okey, entry) from idxsel's radix_kth (P4951 D16: the 16-bit form above), and the selected
// entries in compact order (= ascending entry: the lists' order) → idx[0 … 512), count 512. Keys are unique, so the set
// is the one the chunked path takes. n ≤ kDselMax (shared memory); larger passes keep the base path.
template <int RATIO, bool CAND, bool D16>
__global__ void __launch_bounds__(kDselNT) k_dsel(const float* __restrict__ L, int ldl, const Cand* __restrict__ cand,
                                                  int ldc, const int* __restrict__ nc, const Seq* __restrict__ seqs, int B,
                                                  int r0, int* __restrict__ idx, int* __restrict__ cntout) {
  extern __shared__ __align__(16) uint32_t dsk[];
  __shared__ idxsel::RadixSh sh;
  __shared__ int wt[kDselNT / 32];
  __shared__ int sel[4];
  __shared__ int sbg[CAND ? kCandBlocks : 1];  // candidate mode: the row's blocks (their g)
  const int rp = blockIdx.x, r = r0 + rp, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int* orow = idx + (size_t)r * kCsaListLd;
  const int si = idxsel::find_seq(seqs, B, r);
  const int p = si < 0 ? -1 : seqs[si].pos0 + r - seqs[si].row0;
  const int U = p < 0 ? 0 : (p + 1) / RATIO;
  if (U <= kIdxTop) {  // dense_row
    for (int i = tid; i < kCsaListLd; i += kDselNT) orow[i] = i < U ? i : -1;
    if (tid == 0) cntout[r] = U;
    return;
  }
  const int n = CAND ? nc[rp] : U, K = min(kIdxTop, n);
  const float* Lr = L + (size_t)rp * ldl;
  for (int i = tid; i < n; i += kDselNT) dsk[i] = idxsel::okey(Lr[i]);
  if constexpr (CAND)
    for (int b = tid; b < (n + kBlk - 1) / kBlk; b += kDselNT) sbg[b] = cand[(size_t)rp * ldc + b].g;
  if constexpr (D16)
    if (tid < 256) sh.hist[tid] = 0;
  __syncthreads();
  auto gof = [&](int i) { return CAND ? kBlk * sbg[i / kBlk] + i % kBlk : i; };
  // compaction in compact order: thread t takes entries [t·E, t·E + E)
  const int E = (n + kDselNT - 1) / kDselNT, i0 = tid * E, i1 = min(n, i0 + E);
  if constexpr (D16) {
    for (int i = tid; i < n; i += kDselNT) atomicAdd(&sh.hist[dsk[i] >> 24], 1);
    __syncthreads();
    bin_find<kDselNT>(tid < 256 ? sh.hist[255 - tid] : 0, K, wt, sel);
    const uint32_t b1 = uint32_t(sel[0]);
    if (tid < 256) sh.hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += kDselNT)
      if ((dsk[i] >> 24) == b1) atomicAdd(&sh.hist[(dsk[i] >> 16) & 255], 1);
    __syncthreads();
    bin_find<kDselNT>(tid < 256 ? sh.hist[255 - tid] : 0, sel[1], wt, sel + 2);
    const uint32_t T16 = b1 << 8 | uint32_t(sel[2]);
    const int need = sel[3];
    int gt = 0, eq = 0;
    for (int i = i0; i < i1; i++) {
      const uint32_t k = dsk[i] >> 16;
      gt += k > T16, eq += k == T16;
    }
    int tot;
    const int pre = blk_excl<kDselNT>(gt << 16 | eq, wt, &tot);
    int gr = pre >> 16, er = pre & 0xFFFF;
    for (int i = i0; i < i1; i++) {
      const uint32_t k = dsk[i] >> 16;
      if (k > T16) {
        orow[gr + min(er, need)] = gof(i);
        gr++;
      } else if (k == T16) {
        if (er < need) orow[gr + er] = gof(i);
        er++;
      }
    }
  } else {
    auto kof = [&](int i) { return dsk[i]; };
    const uint64_t T = n > K ? idxsel::radix_kth(kof, n, gof, K, sh) : 0;
    int cn = 0;
    for (int i = i0; i < i1; i++) cn += idxsel::key64(dsk[i], gof(i)) >= T;
    int x = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += u;
    }
    if (lane == 31) wt[w] = x;
    __syncthreads();
    int pos = x - cn;
    for (int v = 0; v < w; v++) pos += wt[v];
    for (int i = i0; i < i1; i++) {
      const int g = gof(i);
      if (idxsel::key64(dsk[i], g) >= T) orow[pos++] = g;
    }
  }
  for (int i = K + tid; i < kCsaListLd; i += kDselNT) orow[i] = -1;  // (none: n > 512 on every scored row)
  if (tid == 0) cntout[r] = K;
}
template <int RATIO, bool CAND>
void launch_dsel(const float* L, int ldl, const Cand* cand, int ldc, const int* nc, const Seq* seqs, int B, int r0,
                 int rows, int* idx, int* cnt, cudaStream_t s) {
  const size_t smem = size_t(std::min(ldl, kDselMax)) * 4;
  static const bool init = [] {
    CUDA_CHECK(cudaFuncSetAttribute(k_dsel<RATIO, CAND, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDselMax * 4));
    CUDA_CHECK(cudaFuncSetAttribute(k_dsel<RATIO, CAND, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDselMax * 4));
    return true;
  }();
  (void)init;
  if (patch::on(patch::idx_dsel16))
    k_dsel<RATIO, CAND, true><<<rows, kDselNT, smem, s>>>(L, ldl, cand, ldc, nc, seqs, B, r0, idx, cnt);
  else
    k_dsel<RATIO, CAND, false><<<rows, kDselNT, smem, s>>>(L, ldl, cand, ldc, nc, seqs, B, r0, idx, cnt);
  CUDA_CHECK(cudaGetLastError());
}
static_assert(kCsaListLd == kIdxTop, "the final list holds the 512 selected entries");

