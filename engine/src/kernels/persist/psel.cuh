// psel.cuh — kernels/persist's selection worker (P814 pers_sel, persist.h): the indexer selection of a decode /
// verify step for an idxsel rule R in ONE launch over the pair — this rank's top K of its own pools from the fp32
// scores, the lists' exchange, the rank merge — in place of idxsel's dense path (k_sel0, the k_mergew tree past 8192
// local pools), the lists' all-gather and merge_final (k_merge / k_mergew<final>). A rows.cuh policy: one CTA a row
// (the transport's RowsCall), the wire row = this rank's list as merge_final reads it (list_len<R>() Cand: the used
// entries sorted by g, unused<R> after). Device code, header-only: a model's .cu includes it with idxsel.cuh.
//
// Bits: integer lists only. idxsel's rule key64 = okey(score) << 32 | ~g is unique, so a row's top K is one set
// whatever the kernel (idxsel.h) — this worker's list is k_sel0's (+ tree's) and its idx / cnt are merge_final's:
//   send  okeys of L[row][0 … ul) (ul = row_ul<R>: dense rows and padding rows score nothing) → T = the K-th largest
//         key64 (K = min(kTop, ul); ul ≤ K: every entry) by a radix walk on 8-bit digits from the top (warp-group
//         histograms in shared memory; the walk stops once the threshold digit's bin is taken whole — radix_kth's rule)
//         → the entries with key64 ≥ T in local order (g ascending: global<R> is increasing in the local index) by a
//         block scan → the list (smem and the wire row), unused<R> after
//   recv  the peer's list; a dense row (dense_row<R>: U ≤ kTop) every token 0 … p; else K = min(kTop, ca + cb), the
//         union's K-th key64 by the same walk, each selected entry's place = the selected of its own list before it +
//         the selected of the other list with a lower g (prefix + lower bound: merge_final's rule) → the final list
//         (single tokens, or kPool 4's int4 rows), final_tail<R> (tail tokens, −1, the count)
// Both ranks compute the same idx / cnt (the same two lists). Shapes: kNT threads, local pools a row ≤ kN (the model
// checks psel_fits before it issues the call; larger rows keep idxsel's paths), ranks 2.
#pragma once
#include <climits>

#include "kernels/idxsel/idxsel.cuh"
#include "kernels/persist/rows.cuh"

namespace PLUS_NS {
namespace persist {

struct PselArgs {
  const float* L = nullptr;  // fp32 scores [rows][ldl] at this rank's local index (the model's score kernel)
  int ldl = 0;
  const idxsel::Seq* seqs = nullptr;  // the call's sequences (rows 0 … M − 1 of the call)
  int B = 0, rank = 0;               // (two ranks)
  int* idx = nullptr;                // [M][R::kLd]
  int* cnt = nullptr;                // [M] (R::kCount)
};

namespace {

// the walk's shared state: 8 histograms of 256 bins (a group of NT / 256 warps each), the scan's warp sums, the pick
constexpr int kWalkH = 8;
struct WalkSh {
  int hist[kWalkH * 256];
  int ws[32];
  int bsel, need, hb;
};
// the K-th largest of n unique 64-bit keys key(i) (1 ≤ K < n): T with key ≥ T ⇔ among the K largest
template <int NT, class KF>
__device__ uint64_t walk_kth(KF key, int n, int K, WalkSh& sh) {
  static_assert(NT >= 256 && NT % 256 == 0, "walk: 256-bin scans");
  constexpr int GW = (NT / 32) / kWalkH > 0 ? (NT / 32) / kWalkH : 1;  // warps a histogram
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int* h = sh.hist + (w / GW) * 256;
  uint64_t pre = 0, msk = 0;
  int need = K;
  for (int shift = 56; shift >= 0; shift -= 8) {
    for (int i = tid; i < kWalkH * 256; i += NT) sh.hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += NT) {
      const uint64_t k = key(i);
      if ((k & msk) == pre) atomicAdd(&h[int(k >> shift) & 255], 1);
    }
    __syncthreads();
    int c = 0, v = 0;
    if (tid < 256) {  // bin 255 − tid (descending): its count, the inclusive count from the top
#pragma unroll
      for (int j = 0; j < kWalkH; j++) c += sh.hist[j * 256 + 255 - tid];
      v = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
      }
      if (lane == 31) sh.ws[w] = v;
    }
    __syncthreads();
    if (tid < 256) {
      int base = 0;
      for (int j = 0; j < w; j++) base += sh.ws[j];
      const int incl = base + v, excl = incl - c;
      if (incl >= need && excl < need) sh.bsel = 255 - tid, sh.need = need - excl, sh.hb = c;
    }
    __syncthreads();
    pre |= uint64_t(sh.bsel) << shift, msk |= uint64_t(255) << shift;
    need = sh.need;
    if (sh.hb == need) break;  // (every thread read the same pick: the next pass writes it after two barriers)
  }
  return pre;
}

}  // namespace

// the policy (rows.cuh): rule R, NT threads, ≤ N local pools a row
template <class R, int NT = 1024, int N = 16384>
struct PselPol {
  static constexpr int LL = idxsel::list_len<R>();
  static_assert(R::kPool == 1 || R::kPool == 4, "persist psel: single tokens or 4-token pools");
  static_assert(idxsel::ratio_of<R>() == 1, "persist psel: one position an entry");
  static_assert(N % 4 == 0 && size_t(N) * 4 >= size_t(LL) * 8 + size_t(2 * LL + 1) * 4,
                "persist psel: the key area holds the peer's list and the merge's prefix");
  static_assert(LL % 2 == 0 && LL <= NT * 4, "persist psel: the list in 16-byte pieces");
  using Args = PselArgs;
  static constexpr int kThreads = NT;
  // shared memory: keys u32 [N] (after the select: the peer's list Cand [LL] and the merge's prefix int [2LL + 1]) ·
  // own list Cand [LL] · the walk · the own count
  static constexpr size_t kKeys = size_t(N) * 4, kOwn = size_t(LL) * 8;
  static constexpr size_t kSmemMax = kKeys + kOwn + sizeof(WalkSh) + 16;
  static __host__ size_t smem(const Args&) { return kSmemMax; }
  // wire elements a row (bf16 slots): the list's bytes
  static constexpr int kWire = LL * 8 / 2;

  struct Sh {
    uint32_t* sk;
    idxsel::Cand* own;
    WalkSh* wk;
    int* misc;  // [0] the own list's count
  };
  static __device__ __forceinline__ Sh sh(uint8_t* sm) {
    Sh s;
    s.sk = reinterpret_cast<uint32_t*>(sm);
    s.own = reinterpret_cast<idxsel::Cand*>(sm + kKeys);
    s.wk = reinterpret_cast<WalkSh*>(sm + kKeys + kOwn);
    s.misc = reinterpret_cast<int*>(sm + kKeys + kOwn + sizeof(WalkSh));
    return s;
  }

  static __device__ __forceinline__ void send(const Args& a, int row, char* wire, uint8_t* sm) {
    const Sh s = sh(sm);
    const int tid = threadIdx.x, rank = a.rank;
    const int ul = idxsel::row_ul<R>(a.seqs, a.B, row, rank, 2);
    const float* Lr = a.L + size_t(row) * a.ldl;
    for (int i = tid; i < ul; i += NT) s.sk[i] = idxsel::okey(__ldcs(Lr + i));
    __syncthreads();
    const int K = min(R::kTop, ul);
    auto key = [&](int i) { return idxsel::key64(s.sk[i], idxsel::global<R>(i, rank, 2)); };
    const uint64_t T = ul > K ? walk_kth<NT>(key, ul, K, *s.wk) : 0;
    // the selected in local order: a contiguous run of entries a thread
    const int per = (ul + NT - 1) / NT, i0 = min(ul, tid * per), i1 = min(ul, i0 + per);
    int cn = 0;
    for (int i = i0; i < i1; i++) cn += key(i) >= T;
    int total;
    int pos = block_excl<NT>(cn, s.wk->ws, &total);
    for (int i = i0; i < i1; i++)
      if (key(i) >= T) s.own[pos++] = idxsel::Cand{s.sk[i], idxsel::global<R>(i, rank, 2)};
    for (int i = total + tid; i < LL; i += NT) s.own[i] = idxsel::unused<R>(i, total);
    if (tid == 0) s.misc[0] = total;
    __syncthreads();
    const uint4* o = reinterpret_cast<const uint4*>(s.own);
    uint4* d = reinterpret_cast<uint4*>(wire);
    for (int i = tid; i < LL / 2; i += NT) __stcs(d + i, o[i]);
  }

  static __device__ __forceinline__ void recv(const Args& a, int row, const char*, const char* peer, uint8_t* sm) {
    const Sh s = sh(sm);
    const int tid = threadIdx.x;
    idxsel::Cand* pl = reinterpret_cast<idxsel::Cand*>(s.sk);  // (the keys are free: the peer's list)
    int* pre = reinterpret_cast<int*>(s.sk + 2 * LL);           // [2·LL + 1] after it
    {
      const uint4* q = reinterpret_cast<const uint4*>(peer);
      uint4* d = reinterpret_cast<uint4*>(pl);
      for (int i = tid; i < LL / 2; i += NT) d[i] = __ldcs(q + i);  // (the NIC wrote it: no read-only path)
    }
    __syncthreads();
    const int p = idxsel::row_pos(a.seqs, a.B, row);
    if (idxsel::dense_row<R, NT>(p, row, a.idx, a.cnt)) return;
    const int ca = s.misc[0], cb = idxsel::list_count<R>(pl), tot = ca + cb, K = min(R::kTop, tot);
    const idxsel::Cand* own = s.own;
    auto ent = [&](int e) { return e < ca ? own[e] : pl[e - ca]; };
    auto key = [&](int e) {
      const idxsel::Cand c = ent(e);
      return idxsel::key64(c.key, c.g);
    };
    const uint64_t T = tot > K ? walk_kth<NT>(key, tot, K, *s.wk) : 0;
    // the selected's exclusive prefix over [own 0 … ca) [peer 0 … cb) (pre[tot] = all selected)
    const int per = (tot + NT - 1) / NT, e0 = min(tot, tid * per), e1 = min(tot, e0 + per);
    int cn = 0;
    for (int e = e0; e < e1; e++) cn += key(e) >= T;
    int total;
    int x = block_excl<NT>(cn, s.wk->ws, &total);
    for (int e = e0; e < e1; e++) {
      pre[e] = x;
      x += key(e) >= T;
    }
    if (tid == 0) pre[tot] = total;
    __syncthreads();
    const int sa = pre[ca];  // (the own list's selected)
    int* orow = a.idx + size_t(row) * R::kLd;
    for (int e = e0; e < e1; e++) {
      if (key(e) < T) continue;
      const bool mine = e < ca;
      const int g = ent(e).g;
      const idxsel::Cand* o = mine ? pl : own;  // the other list
      int lo = 0, hi = mine ? cb : ca;          // lower bound of g in it
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (o[mid].g < g) lo = mid + 1;
        else hi = mid;
      }
      const int at = mine ? pre[e] + (pre[ca + lo] - sa) : (pre[e] - sa) + pre[lo];
      if constexpr (R::kPool == 4) reinterpret_cast<int4*>(orow)[at] = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
      else orow[at] = g;
    }
    idxsel::final_tail<R, NT>(orow, K, p, row, a.cnt);
  }
};

// host: the worker fits a step whose largest position is max_pos (every row's local pools ≤ N)
template <class R, int N = 16384>
inline bool psel_fits(int max_pos, int rank) {
  return idxsel::row_local<R>(max_pos, rank, 2) <= N;
}

}  // namespace persist
}  // namespace PLUS_NS
