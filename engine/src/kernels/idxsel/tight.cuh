// tight.cuh — P2126 idx_tight for ≤ 8-head rules (Mistral 5 Flash's indexer: 8 heads, top 2048 single tokens): the
// sampled bound's prefill selection with a tight bound from a small pilot and an exact per-row fallback — HY4.1's P2126
// (its model folder, indexpool p2126_idx_tight.cuh) at this rule's shape. Header only: the model's indexer .cu includes it
// after score.cuh and csel2.cuh (file scope, once a module) and launches it when it turns P2126 on — nothing else
// includes it, so no engine's output changes until one does.
//
// The sampled bound (P2110 / P2113 / P2975) takes T0 = the sample's K-th key: the row's K-th over every entry is ≥ it
// for any data, so the candidates need no check — but the sample must be large (st 4: a quarter of the entries scored
// and their okeys written and read for T0) and the candidates are about K · st (8,192 a row at st 4). Here, a row (K =
// min(kTop, its local entries ul)):
//   pilot  okeys of every kTightSt-th local entry (k_score mode 3: the same chain a (row, entry) as every mode) — ul / 16
//          entries, not ul / 4
//   T0     k_t0p: the lower edge of the 11-bit-prefix level (P2113's levels, ≤ kT0Cap members) of the pilot's r-th key,
//          r = ⌈kTightE · kTop / kTightSt⌉ (256): about kTightE · K = 4,096 candidates expected; T0 = 0 when the pilot
//          has ≤ r keys (every entry a candidate); cnt 0; smx = the pilot's largest okey (k_csel2's bins)
//   cands  k_score mode 2 over every entry (no skip: the pilot's entries are scored again, 1/16 of the pass) — the room
//          is every entry (the plan's ldc = nmax), so nothing overflows
//   select k_csel2 unchanged: its exact top K when cnt ≥ K (then the row's K-th key is ≥ T0: its top K are all among the
//          candidates) — a row with cnt < K (T0 above the row's K-th) gets a list that k_rowfix8 then overwrites
//   fix    k_rowfix8: kFixGrid CTAs stride over the pass's rows; a row with cnt < K scores all its entries again (k_score's
//          ≤ 8-head fragments, MMA chain, w·relu terms, quad tree and (T + 0) · s: the same scores) and keeps its exact
//          top K by streaming (keys above the running K-th appended to a shared buffer; full → radix_kth, keep K), then
//          writes the list sorted by g with the unused tail (k_csel2's bytes). No row fails: every CTA leaves at once.
// The lists are the exact top K by the unique key64 in every case — the same set and order as every other path (the
// same bits); which rows take the fallback depends only on the scores.
#pragma once

namespace PLUS_NS {
namespace idxsel {
namespace {

constexpr int kTightSt = 16;    // the pilot's entry stride
constexpr int kTightE = 2;      // candidates expected ≈ kTightE · K
constexpr int kFixBuf = 4096;   // k_rowfix8's streaming buffer (entries: ≥ K + a chunk)
constexpr int kFixGrid = 96;    // k_rowfix8 CTAs (2 an SM)

template <class R>
constexpr int tight_rank() {
  return (kTightE * R::kTop + kTightSt - 1) / kTightSt;
}

// pilot okeys Lk [rows][ldl] (k_score mode 3, stride st) → T0 [rows] = lo << 32 (lo the lower edge of the rk-th key's
// level; 0 when the pilot has ≤ rk keys), cnt [rows] = 0, smx [rows] = the pilot's largest okey (0: none)
template <class R>
__global__ void __launch_bounds__(kLvThreads) k_t0p(const uint32_t* __restrict__ Lk, int ldl,
                                                    const Seq* __restrict__ seqs, int B, int r0, int rank, int nrank,
                                                    int st, int rk, uint64_t* __restrict__ T0, int* __restrict__ cnt,
                                                    uint32_t* __restrict__ smx) {
  constexpr int kNT = kLvThreads;
  __shared__ LvSh sh;
  __shared__ unsigned mx;
  const int tid = threadIdx.x, lane = tid & 31;
  const int ul = row_ul<R>(seqs, B, r0 + blockIdx.x, rank, nrank);
  const int n = (ul + st - 1) / st;
  const uint32_t* kr = Lk + (size_t)blockIdx.x * ldl;
  if (tid == 0) mx = 0;
  __syncthreads();
  uint32_t lo = 0;
  if (n > rk) {
    uint32_t P;
    int hb, need, dcnt;
    levels_mx(kr, n, rk, kT0Cap, sh, P, hb, need, dcnt, &mx);
    lo = hb == 32 ? P : P << (32 - hb);
  } else {
    uint32_t km = 0;
    for (int i = tid; i < n; i += kNT) km = max(km, kr[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) km = max(km, __shfl_xor_sync(kFull, km, o));
    if (lane == 0) atomicMax(&mx, km);
  }
  __syncthreads();
  if (tid == 0) T0[blockIdx.x] = uint64_t(lo) << 32, cnt[blockIdx.x] = 0, smx[blockIdx.x] = mx;
}

// the K entries sk / sg [0, K) (any order, distinct g) → o [0, K) sorted by g (each entry's place = the entries with a
// smaller g), then the list's unused tail
template <class R>
__device__ __forceinline__ void place_by_g(const uint32_t* sk, const int* sg, int K, Cand* o) {
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    const int gi = sg[i];
    int pos = 0, j = 0;
    for (; j + 4 <= K; j += 4) pos += (sg[j] < gi) + (sg[j + 1] < gi) + (sg[j + 2] < gi) + (sg[j + 3] < gi);
    for (; j < K; j++) pos += sg[j] < gi;
    o[pos] = Cand{sk[i], gi};
  }
  list_tail<R>(o, K);
}

// rows r0 … r0 + rows − 1 whose candidates did not reach K (cnt < K: T0 above the row's K-th key) → their exact top K
// sorted by g → out [rows][L] (the call's lists from row r0). A CTA a row at a time (rows bx ≡ blockIdx.x mod the grid):
// its entries 0 … ul − 1 in chunks of kCG (warp w: entries 32w … 32w + 31 of the chunk, 2 tiles of 16 as k_score's A
// fragments; the row's heads as B, zero past kH; k_score's MMA chain, w·relu terms, quad tree and (T + 0) · s: the same
// score of every entry), the keys above the running K-th appended to a shared buffer, kept to the top K when it fills.
template <class R>
__global__ void __launch_bounds__(256) k_rowfix8(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                 const Seq* __restrict__ seqs, int B, int r0, int rows, Keys c,
                                                 const int* __restrict__ cnt, Cand* __restrict__ out) {
  constexpr int kH = heads_of<R>(), L = list_len<R>();
  static_assert(kH >= 1 && kH <= 8, "one n8 tile of heads (k_score's ≤ 8-head branch)");
  static_assert(kFixBuf - kCG >= R::kTop && kFixBuf % 256 == 0, "the buffer holds K and a chunk");
  __shared__ uint32_t bk[kFixBuf];
  __shared__ int bg[kFixBuf];
  __shared__ RadixSh rsh;
  __shared__ int nb;
  __shared__ uint64_t th;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int odd = t4 & 1, hi = t4 >> 1;
  const unsigned lt = (1u << lane) - 1;
  for (int bx = blockIdx.x; bx < rows; bx += gridDim.x) {
    const int r = r0 + bx, si = find_seq(seqs, B, r);
    if (si < 0) continue;
    const Seq q = seqs[si];
    const int ul = row_local<R>(q.pos0 + r - q.row0, c.rank, c.nrank);
    const int K = min(R::kTop, ul);
    if (__ldg(cnt + bx) >= K) continue;  // (block-uniform) its candidates held its top K: k_csel2's list stands
    if (tid == 0) nb = 0, th = 0;
    __syncthreads();
    const uint8_t* base = c.keys + (size_t)q.slot * c.slot_blocks * kKeyBlock;
    uint4 x[2];  // k_score's ldx1 / ldw1
    x[0] = x[1] = make_uint4(0, 0, 0, 0);
    if (g < kH) {
      const uint4* qa = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kH + g) * kKeyDim + 32 * t4);
      x[0] = __ldg(qa), x[1] = __ldg(qa + 1);
    }
    const float* wr = wq + (size_t)r * kH;
    const float2 wv =
        make_float2(2 * t4 < kH ? __ldg(wr + 2 * t4) : 0.f, 2 * t4 + 1 < kH ? __ldg(wr + 2 * t4 + 1) : 0.f);
    const uint32_t b[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
    for (int c0 = 0; c0 < ul; c0 += kCG) {
      const int i0 = c0 + 32 * w;
      uint32_t ka[2][8], kb[2][8];
      float sown = 0.f;
      int gown = 0;
      const int iown = i0 + 16 * hi + g + 8 * odd;
#pragma unroll
      for (int u = 0; u < 2; u++) {  // k_score's key fragments (mode 2: the local index itself)
        const int la = i0 + 16 * u + g, lb = la + 8;
        uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, v3 = v0;
        float sa = 0.f, sb = 0.f;
        if (la < ul) {
          const uint8_t* pg = base + (size_t)(la >> 6) * kKeyBlock;
          const uint4* p = reinterpret_cast<const uint4*>(pg + (la & 63) * kKeyBytes + 32 * t4);
          v0 = __ldg(p), v1 = __ldg(p + 1);
          sa = reinterpret_cast<const float*>(pg + kBlkEnt * kKeyBytes)[la & 63];
        }
        if (lb < ul) {
          const uint8_t* pg = base + (size_t)(lb >> 6) * kKeyBlock;
          const uint4* p = reinterpret_cast<const uint4*>(pg + (lb & 63) * kKeyBytes + 32 * t4);
          v2 = __ldg(p), v3 = __ldg(p + 1);
          sb = reinterpret_cast<const float*>(pg + kBlkEnt * kKeyBytes)[lb & 63];
        }
        ka[u][0] = v0.x, ka[u][1] = v0.y, ka[u][2] = v0.z, ka[u][3] = v0.w;
        ka[u][4] = v1.x, ka[u][5] = v1.y, ka[u][6] = v1.z, ka[u][7] = v1.w;
        kb[u][0] = v2.x, kb[u][1] = v2.y, kb[u][2] = v2.z, kb[u][3] = v2.w;
        kb[u][4] = v3.x, kb[u][5] = v3.y, kb[u][6] = v3.z, kb[u][7] = v3.w;
        if (u == hi) {
          sown = odd ? sb : sa;
          gown = global<R>(odd ? lb : la, c.rank, c.nrank);
        }
      }
      float d[2][4];  // k_score's mma1
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int k = 0; k < 4; k++) d[u][k] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++)
#pragma unroll
        for (int u = 0; u < 2; u++)
          mma_e4m3(d[u], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b[2 * kk], b[2 * kk + 1]);
      float P[4];  // k_score's sum1
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int h = 0; h < 2; h++)
          P[2 * u + h] = __fadd_rn(__fmul_rn(wv.x, fmaxf(d[u][2 * h], 0.f)), __fmul_rn(wv.y, fmaxf(d[u][2 * h + 1], 0.f)));
      const float r0v = __shfl_xor_sync(kFull, odd ? P[0] : P[1], 1);
      const float r1v = __shfl_xor_sync(kFull, odd ? P[2] : P[3], 1);
      const float q0 = __fadd_rn(odd ? P[1] : P[0], r0v), q1 = __fadd_rn(odd ? P[3] : P[2], r1v);
      const float rv = __shfl_xor_sync(kFull, hi ? q0 : q1, 2);
      const float T = __fadd_rn(hi ? q1 : q0, rv);
      const float v = __fmul_rn(__fadd_rn(T, 0.f), sown);
      const uint32_t kv = okey(v);
      const bool keep = iown < ul && key64(kv, gown) > th;
      const unsigned bal = __ballot_sync(kFull, keep);
      int at = 0;
      if (lane == 0 && bal) at = atomicAdd(&nb, __popc(bal));
      at = __shfl_sync(kFull, at, 0);
      if (keep) bk[at + __popc(bal & lt)] = kv, bg[at + __popc(bal & lt)] = gown;
      __syncthreads();
      const int n = nb;
      const bool cmp = n > kFixBuf - kCG || (c0 + kCG >= ul && n > K);
      __syncthreads();  // (every thread has read nb before it changes)
      if (cmp) {        // full (or the last chunk): keep the top K
        auto kof = [&](int i) { return bk[i]; };
        auto gof = [&](int i) { return bg[i]; };
        const uint64_t Tk = radix_kth(kof, n, gof, K, rsh);
        uint32_t xk[kFixBuf / 256];
        int xg[kFixBuf / 256];
#pragma unroll
        for (int j = 0; j < kFixBuf / 256; j++) {
          const int i = tid + 256 * j;
          xk[j] = i < n ? bk[i] : 0u, xg[j] = i < n ? bg[i] : 0;
        }
        __syncthreads();
        if (tid == 0) nb = 0, th = Tk > 0 ? Tk - 1 : 0;  // keep key64 ≥ Tk: the filter is key64 > Tk − 1
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kFixBuf / 256; j++) {
          const int i = tid + 256 * j;
          const bool kp = i < n && key64(xk[j], xg[j]) >= Tk;
          const unsigned bb = __ballot_sync(kFull, kp);
          int a2 = 0;
          if (lane == 0 && bb) a2 = atomicAdd(&nb, __popc(bb));
          a2 = __shfl_sync(kFull, a2, 0);
          if (kp) bk[a2 + __popc(bb & lt)] = xk[j], bg[a2 + __popc(bb & lt)] = xg[j];
        }
        __syncthreads();
      }
    }
    // nb = K entries (the row's exact top K): placed by g
    place_by_g<R>(bk, bg, K, out + (size_t)bx * L);
    __syncthreads();
  }
}

}  // namespace
}  // namespace idxsel
}  // namespace PLUS_NS
