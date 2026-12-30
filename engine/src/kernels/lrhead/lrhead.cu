// lrhead.cu — lrhead.h (Mistral 5 Flash's kernels/mtp lr_topsel, m5f-dec P3241: the same kernel, common)
#include "core/log.h"
#include "kernels/lrhead/lrhead.h"

namespace PLUS_NS {
namespace {
// an fp32 value → a key whose unsigned order is the value's order (NaN: above +inf — never chosen over finite values
// in practice: the scores are finite)
__device__ __forceinline__ unsigned okey(float v) {
  const unsigned u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
constexpr int kTsT = 1024;
// one CTA a row: three radix passes (bits 31–21, 20–10, 9–0) find the K-th largest key T; then each thread takes a
// contiguous run of ids and the block's exclusive scans place every key > T and the first (K − count above) keys == T
// by ascending id
__global__ void __launch_bounds__(kTsT) k_topsel(const float* __restrict__ sc, int n, int K, int* __restrict__ idx,
                                                 float* __restrict__ lh) {
  const int b = blockIdx.x, t = threadIdx.x;
  const float* x = sc + size_t(b) * n;
  float* o = lh + size_t(b) * n;
  __shared__ unsigned hist[2048];
  __shared__ unsigned s_pre, s_need, s_scan[kTsT];
  const float ninf = __int_as_float(0xff800000);
  for (int i = t; i < n; i += kTsT) o[i] = ninf;
  unsigned pre = 0, need = K;  // the prefix of T's key found so far, the ranks still to place below it
  const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
  for (int p = 0; p < 3; p++) {
    const int sh = shifts[p], nb = 1 << widths[p];
    for (int i = t; i < nb; i += kTsT) hist[i] = 0;
    __syncthreads();
    const unsigned hm = p == 0 ? 0u : (0xffffffffu << (shifts[p - 1]));
    for (int i = t; i < n; i += kTsT) {
      const unsigned k = okey(x[i]);
      if ((k & hm) == pre) atomicAdd(&hist[(k >> sh) & (nb - 1)], 1u);
    }
    __syncthreads();
    if (t == 0) {  // from the top bin down: the bin holding the need-th largest
      unsigned c = 0;
      int bin = nb - 1;
      for (; bin > 0; bin--) {
        if (c + hist[bin] >= need) break;
        c += hist[bin];
      }
      s_pre = pre | (unsigned(bin) << sh), s_need = need - c;
    }
    __syncthreads();
    pre = s_pre, need = s_need;
    __syncthreads();
  }
  const unsigned T = pre;  // the K-th largest key; need = how many keys == T are taken
  const int per = (n + kTsT - 1) / kTsT, i0 = t * per, i1 = min(n, i0 + per);
  unsigned gt = 0, eq = 0;
  for (int i = i0; i < i1; i++) {
    const unsigned k = okey(x[i]);
    gt += k > T, eq += k == T;
  }
  // exclusive scans of gt and eq over the threads (ids ascending with t)
  auto scan = [&](unsigned v) {
    s_scan[t] = v;
    __syncthreads();
    for (int off = 1; off < kTsT; off <<= 1) {
      const unsigned a = t >= off ? s_scan[t - off] : 0u;
      __syncthreads();
      s_scan[t] += a;
      __syncthreads();
    }
    const unsigned r = s_scan[t] - v, tot = s_scan[kTsT - 1];
    __syncthreads();
    return make_uint2(r, tot);
  };
  const uint2 g = scan(gt), e = scan(eq);
  unsigned pg = g.x, pe = e.x;
  for (int i = i0; i < i1; i++) {
    const unsigned k = okey(x[i]);
    if (k > T) idx[size_t(b) * K + pg++] = i;
    else if (k == T) {
      if (pe < need) idx[size_t(b) * K + g.y + pe] = i;
      pe++;
    }
  }
}
// one CTA: the call's rows taken in order (one atomic for the call's count), then copied
__global__ void k_append(const bf16* __restrict__ g, int M, int n, int grp, int r0, bf16* __restrict__ ring, unsigned* cnt,
                         int cap) {
  __shared__ unsigned base;
  const int per = grp - r0, take = (M / grp) * per + max(0, M % grp - r0);
  if (threadIdx.x == 0) base = atomicAdd(cnt, unsigned(take));
  __syncthreads();
  for (int j = 0; j < take; j++) {
    if (int(base) + j >= cap) return;
    const int r = (j / per) * grp + r0 + j % per;
    const uint4* src = reinterpret_cast<const uint4*>(g + size_t(r) * n);
    uint4* dst = reinterpret_cast<uint4*>(ring + size_t(base + j) * n);
    for (int i = threadIdx.x; i < n / 8; i += blockDim.x) dst[i] = src[i];
  }
}
}  // namespace

void lr_rows_append(const bf16* g, int M, int n, int grp, int r0, bf16* ring, unsigned* cnt, int cap, cudaStream_t s) {
  if (M <= 0) return;
  if (n % 8 || grp < 1 || r0 < 0 || r0 >= grp) qlog::fail("lrhead", "lr_rows_append: n %d, grp %d, r0 %d", n, grp, r0);
  k_append<<<1, 256, 0, s>>>(g, M, n, grp, r0, ring, cnt, cap);
  CUDA_CHECK(cudaGetLastError());
}

void lr_topsel(const float* sc, int B, int n, int K, int* idx, float* lh, cudaStream_t s) {
  if (B <= 0) return;
  if (n <= 0 || n > (1 << 20) || K < 1 || K > 1024 || K > n) qlog::fail("lrhead", "lr_topsel: n %d, K %d", n, K);
  k_topsel<<<B, kTsT, 0, s>>>(sc, n, K, idx, lh);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
