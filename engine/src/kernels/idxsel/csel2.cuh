// csel2.cuh — P2975 idx_pf_csel2: the sampled bound's candidate selection (kernels/idxsel k_t0s / k_csels, P2113's
// form) with its first level binned against the row's own range. Header only: the model's indexer .cu includes it after
// idxsel.cuh (file scope, once a module) and launches k_t0x / k_csel2 with its rule R (lists of 2048) when it turns
// P2975 on — nothing else includes it, so no engine's output changes until it does. From Mistral 5 Flash's
// kernels/dsa/idxx.cuh (m5f dce7805), the kernels unchanged; R's top / pool / list and the plan's T0 / cnt arrays as
// k_t0s / k_csels take them, plus smx [rows] (uint32: the sample's largest okey a row).
//
//   k_t0x    k_t0s (the same T0 and appends: the same candidates) that also writes the sample's largest okey a row
//   k_csel2  the exact top K of the candidates, as k_csels: every candidate is ≥ lo = T0's okey, so the first histogram
//            bins (okey − lo) >> s (s the least shift that puts the sample's largest at bin ≤ 2046; bin 2047 takes every
//            key above it) — a monotone partition of the candidates' keys into 2048 contiguous ranges spread over the
//            keys actually present (k_csels' first level bins the top 11 bits: sign, exponent and 2 mantissa bits —
//            candidates within a few octaves share a few bins, and the threshold bin is refined by more passes over
//            every candidate, with shared-memory atomics on a few hot bins). The threshold bin's members (≤ kCselCap)
//            are ranked by the radix on key64 as k_csels' are; more members than that: k_csels' own path. The same set
//            (keys above the threshold bin, then its members' top `need` by key64), sorted by pool: k_csels' list.
#pragma once

namespace PLUS_NS {
namespace idxsel {
namespace {

// levels (idxsel.cuh, P2109's: the same counts, so the same T0) whose first pass also takes the keys' largest into *mx
// (shared)
__device__ void levels_mx(const uint32_t* __restrict__ kr, int n, int K, int cap, LvSh& sh, uint32_t& P, int& hb,
                          int& need, int& dcnt, unsigned* mx) {
  constexpr int kNT = kLvThreads;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  P = 0, hb = 0, need = K, dcnt = 0;
  for (;;) {
    const int wd = hb < 22 ? 11 : 10, sh_ = 32 - hb - wd, nb = 1 << wd;
    for (int i = tid; i < 2048; i += kNT) sh.hist[i] = 0;
    __syncthreads();
    const uint32_t Pc = P;
    const int hbc = hb;
    uint32_t km = 0;
    each_key(kr, n, [&](int, uint32_t k) {
      if (hbc == 0) km = max(km, k);
      if (hbc == 0 || (k >> (32 - hbc)) == Pc) atomicAdd(&sh.hist[(k >> sh_) & (nb - 1)], 1);
    });
    if (hbc == 0) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) km = max(km, __shfl_xor_sync(kFull, km, o));
      if (lane == 0) atomicMax(mx, km);
    }
    __syncthreads();
    int hv[4], s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int d = nb - 1 - 4 * tid - j;
      hv[j] = d >= 0 ? sh.hist[d] : 0;
      s += hv[j];
    }
    int x = s;
#pragma unroll
    for (int of = 1; of < 32; of <<= 1) {
      const int u = __shfl_up_sync(kFull, x, of);
      if (lane >= of) x += u;
    }
    if (lane == 31) sh.wsum[w] = x;
    __syncthreads();
    int above = x - s;
    for (int j = 0; j < w; j++) above += sh.wsum[j];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (above < need && above + hv[j] >= need) sh.dsel = nb - 1 - 4 * tid - j, sh.dneed = need - above, sh.dcnt = hv[j];
      above += hv[j];
    }
    __syncthreads();
    P = hb == 0 ? uint32_t(sh.dsel) : (P << wd) | uint32_t(sh.dsel);
    hb += wd, need = sh.dneed, dcnt = sh.dcnt;
    __syncthreads();
    if (dcnt <= cap || hb == 32) break;
  }
}

// the sample's keys → T0 and appends exactly as k_t0s, and smx [rows] = the sample's largest okey (0: no sample keys)
template <class R>
__global__ void __launch_bounds__(kLvThreads) k_t0x(const uint32_t* __restrict__ Lk, int ldl,
                                                    const Seq* __restrict__ seqs, int B, int r0, int rank, int nrank,
                                                    int st, uint64_t* __restrict__ T0, int* __restrict__ cnt,
                                                    uint32_t* __restrict__ ck, int* __restrict__ cg, long cand_ld,
                                                    int app, uint32_t* __restrict__ smx) {
  constexpr int kNT = kLvThreads;
  __shared__ LvSh sh;
  __shared__ int nap;
  __shared__ unsigned mx;
  const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int n = sample_count(row_ul<R>(seqs, B, r, rank, nrank), st);
  const uint32_t* kr = Lk + (size_t)blockIdx.x * ldl;
  if (tid == 0) mx = 0;
  __syncthreads();
  uint32_t lo = 0;  // T0 = lo << 32
  if (n > R::kTop) {
    uint32_t P;
    int hb, need, dcnt;
    levels_mx(kr, n, R::kTop, kT0Cap, sh, P, hb, need, dcnt, &mx);
    lo = hb == 32 ? P : P << (32 - hb);
  } else {  // (≤ kTop keys: no levels)
    uint32_t km = 0;
    for (int i = tid; i < n; i += kNT) km = max(km, kr[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) km = max(km, __shfl_xor_sync(kFull, km, o));
    if (lane == 0) atomicMax(&mx, km);
  }
  __syncthreads();
  if (tid == 0) T0[blockIdx.x] = uint64_t(lo) << 32, nap = 0, smx[blockIdx.x] = mx;
  if (!app) {
    if (tid == 0) cnt[blockIdx.x] = 0;
    return;
  }
  __syncthreads();
  uint32_t* ko = ck + (size_t)blockIdx.x * cand_ld;
  int* go = cg + (size_t)blockIdx.x * cand_ld;
  for (int b0 = 0; b0 < n; b0 += kNT) {
    const int i = b0 + tid;
    const uint32_t k = i < n ? kr[i] : 0u;
    const bool keep = i < n && k >= lo;
    const unsigned bal = __ballot_sync(kFull, keep);
    int at = 0;
    if (lane == 0 && bal) at = atomicAdd(&nap, __popc(bal));
    at = __shfl_sync(kFull, at, 0);
    if (keep) {
      const int o = at + __popc(bal & ((1u << lane) - 1));
      ko[o] = k, go[o] = global<R>(sample_lg(i, st), rank, nrank);
    }
  }
  __syncthreads();
  if (tid == 0) cnt[blockIdx.x] = nap;
}

// the block's slots for this thread's entry when p (warp-aggregated: one shared atomic a warp; every lane of the warp
// calls it)
__device__ __forceinline__ int agg_slot(bool p, int* ctr) {
  const int lane = threadIdx.x & 31;
  const unsigned b = __ballot_sync(kFull, p);
  int at = 0;
  if (lane == 0 && b) at = atomicAdd(ctr, __popc(b));
  at = __shfl_sync(kFull, at, 0);
  return at + __popc(b & ((1u << lane) - 1));
}
// x [64-bit, 8 a thread: element 8·t + r] sorted descending by 256 threads t (a bitonic network: j ≤ 4 in registers,
// 8 … 128 by shuffles, ≥ 256 through shared memory sm [2048] with an XOR swizzle; dsa.cu k_thr_fence's network)
__device__ __forceinline__ uint64_t shfl_x64i(uint64_t v, int m) {
  const uint32_t lo = __shfl_xor_sync(kFull, uint32_t(v), m);
  const uint32_t hi = __shfl_xor_sync(kFull, uint32_t(v >> 32), m);
  return (uint64_t(hi) << 32) | lo;
}
__device__ __forceinline__ void sort2048_desc(uint64_t (&v)[8], uint64_t* sm, int t) {
  const int sw = (t >> 1) & 7;
#pragma unroll
  for (int k = 2; k <= 2048; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (j >= 256) {
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
        for (int r = 0; r < 8; r++) sm[8 * t + (r ^ sw)] = v[r];
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        const int tp = t ^ (j >> 3);
#pragma unroll
        for (int r = 0; r < 8; r++) {
          const int i = 8 * t + r;
          const uint64_t o = sm[8 * tp + (r ^ sw)];
          const bool keepmax = ((i & j) == 0) == ((i & k) == 0);
          v[r] = keepmax ? (v[r] > o ? v[r] : o) : (v[r] < o ? v[r] : o);
        }
      } else if (j >= 8) {
#pragma unroll
        for (int r = 0; r < 8; r++) {
          const int i = 8 * t + r;
          const uint64_t o = shfl_x64i(v[r], j >> 3);
          const bool keepmax = ((i & j) == 0) == ((i & k) == 0);
          v[r] = keepmax ? (v[r] > o ? v[r] : o) : (v[r] < o ? v[r] : o);
        }
      } else {
#pragma unroll
        for (int r = 0; r < 8; r++) {
          if (r & j) continue;
          const int l = r | j, i = 8 * t + r;
          const bool desc = (i & k) == 0;
          if (desc ? v[r] < v[l] : v[r] > v[l]) {
            const uint64_t tmp = v[r];
            v[r] = v[l], v[l] = tmp;
          }
        }
      }
    }
  }
}

// candidates ck / cg [rows][ld] (cnt each, every okey ≥ T0's), smx → the top K = min(kTop, local pools) by key64,
// sorted by g (k_csels' list). The selection's appends warp-aggregated; the sort by g a register / shuffle network
// (k_csels: one shared atomic an entry, a shared-memory bitonic of 66 block-wide stages)
template <class R>
__global__ void __launch_bounds__(kLvThreads) k_csel2(const uint32_t* __restrict__ ck, const int* __restrict__ cg,
                                                      long ld, const int* __restrict__ cnt,
                                                      const uint64_t* __restrict__ T0, const uint32_t* __restrict__ smx,
                                                      const Seq* __restrict__ seqs, int B, int r0, int rank, int nrank,
                                                      Cand* __restrict__ out) {
  check_rule<R>();
  constexpr int kNT = kLvThreads, L = list_len<R>(), NB = 2048;
  static_assert(L == 2048 && NB == 4 * kNT, "lists of 2048 (the sort: 256 threads × 8); 4 bins a thread");
  __shared__ LvSh sh;
  __shared__ RadixSh rsh;
  __shared__ __align__(16) uint32_t sk[L];
  __shared__ int sg[L];
  __shared__ __align__(16) uint32_t mkg[2 * kCselCap];  // members' keys | pools; then the sort's exchange (16 KB)
  uint32_t* const mk = mkg;
  int* const mg = reinterpret_cast<int*>(mkg + kCselCap);
  __shared__ int nsel, nmem;
  const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int K = min(R::kTop, row_ul<R>(seqs, B, r, rank, nrank)), cn = cnt[blockIdx.x];
  const uint32_t* kr = ck + (size_t)blockIdx.x * ld;
  const int* gr = cg + (size_t)blockIdx.x * ld;
  if (tid == 0) nsel = 0, nmem = 0;
  __syncthreads();
  if (cn <= K) {  // every candidate
    for (int i = tid; i < cn; i += kNT) sk[i] = kr[i], sg[i] = gr[i];
    if (tid == 0) nsel = cn;
  } else {
    const uint32_t lo = uint32_t(__ldg(T0 + blockIdx.x) >> 32), hi = max(__ldg(smx + blockIdx.x), lo);
    int s = 0;
    while (((hi - lo) >> s) > uint32_t(NB - 2)) s++;
    auto bin = [&](uint32_t k) { return int(min(uint32_t(NB - 1), (k - lo) >> s)); };
    for (int i = tid; i < NB; i += kNT) sh.hist[i] = 0;
    __syncthreads();
    for (int i0 = 0; i0 < cn; i0 += 4 * kNT) {
      uint32_t k4[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int i = i0 + u * kNT + tid;
        k4[u] = i < cn ? __ldg(kr + i) : 0u;
      }
#pragma unroll
      for (int u = 0; u < 4; u++)
        if (i0 + u * kNT + tid < cn) atomicAdd(&sh.hist[bin(k4[u])], 1);
    }
    __syncthreads();
    int hv[4], sm = 0;  // thread t owns bins NB − 1 − 4t … NB − 4 − 4t (levels' scan)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      hv[j] = sh.hist[NB - 1 - 4 * tid - j];
      sm += hv[j];
    }
    int x = sm;
#pragma unroll
    for (int of = 1; of < 32; of <<= 1) {
      const int u = __shfl_up_sync(kFull, x, of);
      if (lane >= of) x += u;
    }
    if (lane == 31) sh.wsum[w] = x;
    __syncthreads();
    int above = x - sm;
    for (int j = 0; j < w; j++) above += sh.wsum[j];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (above < K && above + hv[j] >= K) sh.dsel = NB - 1 - 4 * tid - j, sh.dneed = K - above, sh.dcnt = hv[j];
      above += hv[j];
    }
    __syncthreads();
    const int d = sh.dsel, need = sh.dneed, dcnt = sh.dcnt;
    __syncthreads();
    if (dcnt <= kCselCap) {  // keys of the bins above d; d's members collected, ranked by key64
      for (int i0 = 0; i0 < cn; i0 += 4 * kNT) {
        uint32_t k4[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int i = i0 + u * kNT + tid;
          k4[u] = i < cn ? __ldg(kr + i) : 0u;
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int i = i0 + u * kNT + tid;
          const int b = i < cn ? bin(k4[u]) : -1;
          const bool up = b > d, mem = b == d;
          const int au = agg_slot(up, &nsel), am = agg_slot(mem, &nmem);
          if (up) sk[au] = k4[u], sg[au] = __ldg(gr + i);
          if (mem) mk[am] = k4[u], mg[am] = __ldg(gr + i);
        }
      }
      __syncthreads();
      auto kof = [&](int i) { return mk[i]; };
      auto gof = [&](int i) { return mg[i]; };
      const uint64_t T = dcnt > need ? radix_kth(kof, dcnt, gof, need, rsh) : 0;
      for (int i0 = 0; i0 < dcnt; i0 += kNT) {
        const int i = i0 + tid;
        const bool p = i < dcnt && key64(mk[i], mg[i]) >= T;
        const int at = agg_slot(p, &nsel);
        if (p) sk[at] = mk[i], sg[at] = mg[i];
      }
    } else {  // k_csels' path
      uint32_t P;
      int hb, need2, dcnt2;
      levels(kr, cn, K, kCselCap, sh, P, hb, need2, dcnt2);
      if (dcnt2 <= kCselCap) {
        const int shp = 32 - hb;
        each_key(kr, cn, [&](int i, uint32_t k) {
          const uint32_t pk = shp == 0 ? k : k >> shp;
          if (pk > P) {
            const int at = atomicAdd(&nsel, 1);
            sk[at] = k, sg[at] = __ldg(gr + i);
          } else if (pk == P) {
            const int at = atomicAdd(&nmem, 1);
            mk[at] = k, mg[at] = __ldg(gr + i);
          }
        });
        __syncthreads();
        auto kof = [&](int i) { return mk[i]; };
        auto gof = [&](int i) { return mg[i]; };
        const uint64_t T = dcnt2 > need2 ? radix_kth(kof, dcnt2, gof, need2, rsh) : 0;
        for (int i = tid; i < dcnt2; i += kNT)
          if (key64(mk[i], mg[i]) >= T) {
            const int at = atomicAdd(&nsel, 1);
            sk[at] = mk[i], sg[at] = mg[i];
          }
      } else {
        auto kof = [=](int i) { return kr[i]; };
        auto gof = [=](int i) { return gr[i]; };
        const uint64_t T = radix_kth(kof, cn, gof, K, rsh);
        for (int i = tid; i < cn; i += kNT) {
          const uint32_t k = kr[i];
          const int g = gr[i];
          if (key64(k, g) >= T) {
            const int at = atomicAdd(&nsel, 1);
            sk[at] = k, sg[at] = g;
          }
        }
      }
    }
  }
  __syncthreads();
  // the K selected (nsel = K) by g ascending: descending order of ~(g << 32 | okey) (unused entries g = INT_MAX last);
  // warps 0 … 7, element 8·t + r; the network's shared exchange reuses mkg (not read past here)
  if (w < 8) {
    const int n = nsel;
    uint64_t v[8];
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const int i = 8 * tid + q;
      v[q] = ~(i < n ? (uint64_t(uint32_t(sg[i])) << 32) | sk[i] : uint64_t(uint32_t(INT_MAX)) << 32);
    }
    sort2048_desc(v, reinterpret_cast<uint64_t*>(mkg), tid);
    Cand* o = out + (size_t)blockIdx.x * L;
#pragma unroll
    for (int q = 0; q < 8; q += 2) {
      const int i = 8 * tid + q;
      const uint64_t a = ~v[q], b = ~v[q + 1];
      const Cand ca = i < K ? Cand{uint32_t(a), int(a >> 32)} : unused<R>(i, K);
      const Cand cb = i + 1 < K ? Cand{uint32_t(b), int(b >> 32)} : unused<R>(i + 1, K);
      reinterpret_cast<uint4*>(o)[(i >> 1)] = make_uint4(ca.key, uint32_t(ca.g), cb.key, uint32_t(cb.g));
    }
  }
}


}  // namespace
}  // namespace idxsel
}  // namespace PLUS_NS
