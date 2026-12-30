// p4963_idx_csel.cuh — P4963 idx_pf_csel (included by indexer.cu after the common idxsel/csel2.cuh): P4915's sampled
// bound with the candidate selection of P2975 idx_pf_csel2 (common csel2.cuh k_t0x / k_csel2, from Mistral 5 Flash) for
// this model's lists of 512 — k_t0x unchanged (k_t0s' T0 and appends, plus the sample's largest okey a row), and
// k_csel512: k_csel2's selection line for line (the first histogram bins (okey − T0's okey) >> s over the row's own key
// range, s the least shift that puts the sample's largest at bin ≤ 2046; the threshold bin's members ranked by the radix
// on key64; more members than kCselCap: k_csels' levels) and its sort by g (descending ~(g ‖ okey): a bitonic network of
// 512 — 64 threads × 8, j ≤ 4 in registers, 8 … 128 by shuffles, 256 through shared memory) instead of k_csel2's 2048.
// The same set (keys above the threshold bin, then its members' top `need` by key64) sorted by g: k_csels' list.
#pragma once

namespace PLUS_NS {
namespace idxsel {
namespace {

// x [64-bit, 8 a thread: element 8·t + r] sorted descending by 64 threads t (two warps; barrier 1 over 64 threads)
__device__ __forceinline__ void sort512_desc(uint64_t (&v)[8], uint64_t* sm, int t) {
  const int sw = (t >> 1) & 7;
#pragma unroll
  for (int k = 2; k <= 512; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (j >= 256) {
        asm volatile("bar.sync 1, 64;\n" ::: "memory");
#pragma unroll
        for (int r = 0; r < 8; r++) sm[8 * t + (r ^ sw)] = v[r];
        asm volatile("bar.sync 1, 64;\n" ::: "memory");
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

template <class R>
__global__ void __launch_bounds__(kLvThreads) k_csel512(const uint32_t* __restrict__ ck, const int* __restrict__ cg,
                                                        long ld, const int* __restrict__ cnt,
                                                        const uint64_t* __restrict__ T0, const uint32_t* __restrict__ smx,
                                                        const Seq* __restrict__ seqs, int B, int r0, int rank, int nrank,
                                                        Cand* __restrict__ out) {
  check_rule<R>();
  constexpr int kNT = kLvThreads, L = list_len<R>(), NB = 2048;
  static_assert(L == 512 && NB == 4 * kNT, "lists of 512 (the sort: 64 threads × 8); 4 bins a thread");
  __shared__ LvSh sh;
  __shared__ RadixSh rsh;
  __shared__ __align__(16) uint32_t sk[L];
  __shared__ int sg[L];
  __shared__ __align__(16) uint32_t mkg[2 * kCselCap];  // members' keys | pools; then the sort's exchange (4 KB)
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
  // warps 0 … 1, element 8·t + r; the network's shared exchange reuses mkg (not read past here)
  if (w < 2) {
    const int n = nsel;
    uint64_t v[8];
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const int i = 8 * tid + q;
      v[q] = ~(i < n ? (uint64_t(uint32_t(sg[i])) << 32) | sk[i] : uint64_t(uint32_t(INT_MAX)) << 32);
    }
    sort512_desc(v, reinterpret_cast<uint64_t*>(mkg), tid);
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
