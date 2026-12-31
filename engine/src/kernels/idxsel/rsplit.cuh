// rsplit.cuh — a TP2 prompt row's whole token list from the two ranks' threshold picks (Mistral 5 Flash / Nano P4820
// dsa_rsplit: a prompt row's attention on one rank over every listed token). Rules with single-token pools, two ranks,
// kDense and kCount (DsaRule: top 2048 tokens, 256-token pages). Header only: a model's indexer .cu includes it after
// idxsel.cuh and instantiates with its rule R.
//
// The threshold agreement (P2971 idx_thr_pick) leaves each rank its own tokens of a row's global top K, ascending, and
// their count. The peer's share comes as a record (Rec: its count, then its tokens as uint16 local indices — positions
// below 2^17, kMaxPos; HI records (Flash P4872 dsa_rs_long): the header's second int is the count of entries whose local
// index is below 2^16 — the share ascends, so entry i's bit 16 is i ≥ that count: positions below 2^18, kMaxPosHi, in
// the same bytes); k_rs_merge puts the two shares together: row r's tokens ascending, −1 after, the count —
// merge_final's list (idx_merge) exactly: the same set (the agreement's: the union's top K by key64) in the same order
// (tokens ascending), and the dense rows (U ≤ K: every token 0 … p, dense_row's form). Exact integer work, no order
// left open.
#pragma once
#include "kernels/idxsel/idxsel.cuh"

namespace PLUS_NS {
namespace idxsel {
namespace rs {
namespace {  // (internal linkage, as idxsel.cuh)

constexpr int kMaxPos = 1 << 17;    // tokens of a record (a uint16 local index at two ranks)
constexpr int kMaxPosHi = 1 << 18;  // tokens of a HI record (the header's low-entry count gives bit 16)
constexpr int kRecHead = 16;        // a record: int count, int low count (HI), 8 bytes, then uint16 local index × kTop
template <class R>
constexpr int rec_bytes() {
  return kRecHead + 2 * R::kTop;
}

// the record writer of a pick kernel: entry i of this rank's share is token g (local index lg on this rank)
__device__ __forceinline__ void rec_put(uint8_t* rec, int i, int lg) {
  reinterpret_cast<uint16_t*>(rec + kRecHead)[i] = uint16_t(lg);
}
__device__ __forceinline__ void rec_count(uint8_t* rec, int n) { *reinterpret_cast<int*>(rec) = n; }
// HI records: the count of the share's entries with a local index below 2^16 (its first entries: the share ascends)
__device__ __forceinline__ void rec_low(uint8_t* rec, int n) { reinterpret_cast<int*>(rec)[1] = n; }

// CTA per row r = r0 + blockIdx.x of the call (rows of seqs' view): idx [rows][kLd] holds this rank's share (cnt[r]
// tokens ascending), peer + r · ldp the peer's record → idx row r = both shares ascending, −1 after; cnt[r] the sum.
// HI: the record's entries from its low count on carry bit 16 (rec_low)
template <class R, bool HI = false>
__global__ void __launch_bounds__(256) k_rs_merge(int* __restrict__ idx, int* __restrict__ cnt,
                                                  const uint8_t* __restrict__ peer, long ldp, const Seq* __restrict__ seqs,
                                                  int B, int r0, int rank) {
  static_assert(R::kPool == 1 && R::kDense && R::kCount && R::kLd >= R::kTop && ratio_of<R>() == 1,
                "rs: single-token pools, dense rows, counted lists");
  constexpr int K = R::kTop;
  __shared__ int sa[K], sb[K];
  __shared__ int na, nb, nl;
  const int row = r0 + blockIdx.x, tid = threadIdx.x;
  int* orow = idx + (size_t)row * R::kLd;
  const int p = row_pos(seqs, B, row);
  if (p < 0) {
    for (int i = tid; i < R::kLd; i += 256) orow[i] = -1;
    if (tid == 0) cnt[row] = 0;
    return;
  }
  if (dense_row<R, 256>(p, row, idx, cnt)) return;
  const uint8_t* rec = peer + (size_t)row * ldp;
  if (tid == 0) na = min(K, __ldg(cnt + row)), nb = min(K, *reinterpret_cast<const int*>(rec));
  if (HI && tid == 0) nl = reinterpret_cast<const int*>(rec)[1];
  __syncthreads();
  const int a = na, b = nb;
  const uint16_t* pb = reinterpret_cast<const uint16_t*>(rec + kRecHead);
  for (int i = tid; i < a; i += 256) sa[i] = orow[i];
  if constexpr (HI) {
    const int l = nl;
    for (int i = tid; i < b; i += 256) sb[i] = global<R>(int(pb[i]) | (i >= l ? 0x10000 : 0), 1 - rank, 2);
  } else {
    for (int i = tid; i < b; i += 256) sb[i] = global<R>(int(pb[i]), 1 - rank, 2);
  }
  __syncthreads();
  // each entry's place = its index + the other share's tokens below it (tokens are distinct across the ranks)
  auto below = [](const int* s, int n, int x) {
    int lo = 0, hi = n;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (s[m] < x) lo = m + 1;
      else hi = m;
    }
    return lo;
  };
  for (int i = tid; i < a; i += 256) orow[i + below(sb, b, sa[i])] = sa[i];
  for (int j = tid; j < b; j += 256) orow[j + below(sa, a, sb[j])] = sb[j];
  for (int i = a + b + tid; i < R::kLd; i += 256) orow[i] = -1;
  if (tid == 0) cnt[row] = a + b;
}

template <class R, bool HI = false>
void merge(int* idx, int* cnt, const uint8_t* peer, long ldp, const Seq* seqs, int B, int r0, int rows, int rank,
           cudaStream_t s) {
  if (rows <= 0) return;
  if (rank < 0 || rank > 1 || ldp % 4) qlog::fail("idxsel", "rs merge: rank %d, ld %ld", rank, ldp);
  k_rs_merge<R, HI><<<rows, 256, 0, s>>>(idx, cnt, peer, ldp, seqs, B, r0, rank);
}

}  // namespace
}  // namespace rs
}  // namespace idxsel
}  // namespace PLUS_NS
