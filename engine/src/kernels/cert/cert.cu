// cert.cu — P840 cert_head (contract and proof: cert.h).
#include "kernels/cert/cert.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>

#include "core/log.h"

namespace PLUS_NS {

namespace {

constexpr double kGamma = 1.0 / 2048.0;  // 2^-11: each kernel's fp32 rounding relative to Σ|x_k w_k| (cert.h)
constexpr int kT = 256;                  // threads a block (screen statistics, choice)
constexpr int kChunk = 8192;             // vocabulary rows a block (screen statistics, choice)

// order-preserving int of a float (signed compare): atomicMax over floats, NaN above +inf (caught apart)
__device__ __forceinline__ int okey(float f) {
  const int i = __float_as_int(f);
  return i >= 0 ? i : i ^ 0x7FFFFFFF;
}
__device__ __forceinline__ float ofloat(int k) { return __int_as_float(k >= 0 ? k : k ^ 0x7FFFFFFF); }

// one warp a vocabulary row: c_v = ‖W − Ŵ‖ + γ(‖W‖ + ‖Ŵ‖) in fp64, rounded up to fp32. w: bf16 [n][k] row-major; q8 /
// q8s: the INT8 copy's kernel layout (kernels/linear int8_copy.cuh: (tile T, k32 block kb) 512 B, lane (g, t) at lane·16
// = [row 16T+g, k 32kb+8t … +7 | row 16T+g+8, same k]; scales fp16, row 16T+g at half 2g, row 16T+g+8 at 2g+1)
__global__ void k_coef(const uint16_t* __restrict__ w, const uint8_t* __restrict__ q8, const __half* __restrict__ q8s,
                       int n, int k, float* __restrict__ c) {
  const int lane = threadIdx.x & 31;
  const int r = int(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (r >= n) return;
  const int KB = k / 32, T = r / 16, g = (r % 16) & 7, h = (r % 16) >> 3, t = lane >> 3, e = lane & 7;
  double sw = 0, sq = 0, sd = 0;
  for (int kb = 0; kb < KB; kb++) {
    const float wv = __uint_as_float(uint32_t(w[size_t(r) * k + size_t(kb) * 32 + lane]) << 16);
    const int8_t q = int8_t(q8[(size_t(T) * KB + kb) * 512 + (g * 4 + t) * 16 + h * 8 + e]);
    const double sc = double(__half2float(q8s[(size_t(T) * KB + kb) * 16 + 2 * g + h]));
    const double wh = double(q) * sc, wd = double(wv);
    sw += wd * wd, sq += wh * wh, sd += (wd - wh) * (wd - wh);
  }
  for (int o = 16; o; o >>= 1) {
    sw += __shfl_xor_sync(~0u, sw, o), sq += __shfl_xor_sync(~0u, sq, o), sd += __shfl_xor_sync(~0u, sd, o);
  }
  if (lane == 0) {
    const double v = (sqrt(sd) + kGamma * (sqrt(sw) + sqrt(sq))) * (1.0 + 0x1p-30);
    c[r] = __double2float_ru(v);
  }
}

// the call's state: per row max key −inf, the bitmap and the counters cleared
__global__ void k_reset(float* rm, int R, uint32_t* bm, int words, int* st) {
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < R) {
    reinterpret_cast<int*>(rm)[4 * i] = okey(-INFINITY);
    rm[4 * i + 1] = rm[4 * i + 2] = rm[4 * i + 3] = 0.f;
  }
  if (i < words) bm[i] = 0;
  if (i < 8) st[i] = 0;
}

// ‖x_r‖ in fp64 (every block the same value), rounded up
__device__ float xnorm(const bf16* x, int k, double* red) {
  double s = 0;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    const double v = double(__bfloat162float(x[i]));
    s += v * v;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  double t = 0;
  for (int i = 0; i < int(blockDim.x >> 5); i++) t += red[i];  // fixed order: every thread, every block the same
  __syncthreads();
  return __double2float_ru(sqrt(t) * (1.0 + 0x1p-40));
}

// per (chunk, row): max over the chunk of rd(ŷ − ru(‖x‖·c)) → atomicMax into rm[r].max; ‖x‖ into rm[r].hn; a non-finite
// screen value → st[6]
__global__ void __launch_bounds__(kT) k_stat(const bf16* __restrict__ x, int k, const float* __restrict__ y, int n,
                                             const float* __restrict__ c, float* rm, int* st) {
  __shared__ double red[kT / 32];
  __shared__ int mk[kT / 32];
  const int r = blockIdx.y;
  const float hn = xnorm(x + size_t(r) * k, k, red);
  const int v0 = int(blockIdx.x) * kChunk, v1 = min(n, v0 + kChunk);
  int best = okey(-INFINITY);
  bool bad = false;
  for (int v = v0 + threadIdx.x; v < v1; v += kT) {
    const float yv = y[size_t(r) * n + v];
    bad |= !isfinite(yv);
    best = max(best, okey(__fsub_rd(yv, __fmul_ru(hn, c[v]))));
  }
  for (int o = 16; o; o >>= 1) best = max(best, __shfl_xor_sync(~0u, best, o));
  if ((threadIdx.x & 31) == 0) mk[threadIdx.x >> 5] = best;
  if (__syncthreads_or(bad) && threadIdx.x == 0) atomicOr(st + 6, 1);
  if (threadIdx.x == 0) {
    for (int i = 1; i < kT / 32; i++) best = max(best, mk[i]);
    atomicMax(reinterpret_cast<int*>(rm) + 4 * r, max(best, mk[0]));
    if (blockIdx.x == 0) rm[4 * r + 1] = hn;
  }
}

// per (chunk, row): M = max over the parts, L = M − w − δ; v kept iff ru(ŷ + E) ≥ L (its tile's bit), else ŷ := −inf
__global__ void __launch_bounds__(kT) k_sel(const float* __restrict__ rmall, int W, const float* __restrict__ win,
                                            float* y, int n, const float* __restrict__ c, uint32_t* bm, int* st) {
  __shared__ int cnt;
  const int r = blockIdx.y;
  if (threadIdx.x == 0) cnt = 0;
  float M = -INFINITY;
  for (int i = 0; i < W; i++) M = fmaxf(M, ofloat(reinterpret_cast<const int*>(rmall)[4 * (r * W + i)]));
  const float hn = rmall[4 * (r * W) + 1], w = win[r];
  const bool ok = w >= 0.f && isfinite(w) && isfinite(M) && isfinite(hn);
  if (!ok) {
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(st + 1, 1), atomicMax(st + 4, w >= 0.f ? 2 : 1);
    return;
  }
  const float d = __fadd_ru(0x1p-10f, __fmul_ru(0x1p-12f, __fadd_ru(fabsf(M), w)));
  const float L = __fsub_rd(__fsub_rd(M, w), d);
  __syncthreads();
  const int v0 = int(blockIdx.x) * kChunk, v1 = min(n, v0 + kChunk);
  int kept = 0;
  for (int v = v0 + threadIdx.x; v < v1; v += kT) {
    float* p = y + size_t(r) * n + v;
    if (__fadd_ru(*p, __fmul_ru(hn, c[v])) >= L) {
      kept++;
      atomicOr(bm + (v >> 9), 1u << ((v >> 4) & 31));
    } else {
      *p = -INFINITY;
    }
  }
  for (int o = 16; o; o >>= 1) kept += __shfl_xor_sync(~0u, kept, o);
  if ((threadIdx.x & 31) == 0 && kept) atomicAdd(&cnt, kept);
  __syncthreads();
  if (threadIdx.x == 0 && cnt) atomicAdd(st + 2, cnt);
}

// one block: the bitmap's tiles in ascending order → tl, padded to a multiple of 4 by the last; the fallback decided
__global__ void __launch_bounds__(1024) k_compact(const uint32_t* bm, int words, int cap, int* tl, int* st,
                                                  unsigned long long* acc) {
  __shared__ int ws[32];
  const int i = threadIdx.x;
  const uint32_t b = i < words ? bm[i] : 0u;
  const int pc = __popc(b);
  int inc = pc;  // inclusive scan: warp, then the warps' sums
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(~0u, inc, o);
    if ((i & 31) >= o) inc += v;
  }
  if ((i & 31) == 31) ws[i >> 5] = inc;
  __syncthreads();
  if (i < 32) {
    int v = ws[i];
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(~0u, v, o);
      if (i >= o) v += u;
    }
    ws[i] = v;
  }
  __syncthreads();
  const int base = inc - pc + ((i >> 5) ? ws[(i >> 5) - 1] : 0), total = ws[31];
  // (no kept tile: a part of TP's vocabulary without a token that can matter — M came from another part, every v here
  // has ŷ_v + E_v < L: all −inf already, nothing to compute. At W 1 the maximising v of ŷ − E is always kept. Before
  // 2027-01-01 such a part fell back to its whole head, and its peer waited for it at the logits' gather: TP2 1-row
  // verifies took the full head's time on top of the screen — Nano b5, head.lm coll 2.52 ms)
  const bool fall = st[1] || st[6] || total > cap;
  if (!fall) {
    int o = base;
    for (uint32_t m = b; m; m &= m - 1) tl[o++] = i * 32 + (__ffs(m) - 1);
  }
  __syncthreads();
  if (i == 0) {
    const int padded = (total + 3) & ~3;
    if (fall) {
      st[0] = 0, st[1] = 1;
      st[4] = max(st[4], st[6] ? 2 : total > cap ? 3 : st[4] ? st[4] : 2);
    } else {
      for (int j = total; j < padded; j++) tl[j] = tl[total - 1];
      st[0] = padded;
    }
    st[3] = total;
    acc[0] += 1, acc[1] += fall ? 1 : 0, acc[2] += unsigned(st[2]), acc[3] += unsigned(total);
  }
}

}  // namespace

void cert_build(CertHead& h, const uint16_t* w, int n, int k, int cap, int rows) {
  if (n <= 0 || k <= 0 || k % 128 || cap < 4 || cap % 4 || rows < 1 || rows > kDecodeRows)
    qlog::fail("cert", "shape %d×%d, cap %d, rows %d", n, k, cap, rows);
  h.n = n, h.k = k, h.cap = cap, h.rows = rows;
  h.q8 = lin_make(WMat::BF16, n, k, reinterpret_cast<const uint8_t*>(w), nullptr, 0, kInt8Only);
  const int words = (n + 511) / 512;
  CUDA_CHECK(cudaMalloc(&h.c, size_t(n) * 4));
  CUDA_CHECK(cudaMalloc(&h.tl, size_t(cap) * 4));
  CUDA_CHECK(cudaMalloc(&h.st, 8 * 4));
  CUDA_CHECK(cudaMalloc(&h.bm, size_t(words + 1) * 4));
  CUDA_CHECK(cudaMalloc(&h.rm, size_t(rows) * 16));
  CUDA_CHECK(cudaMemset(h.st, 0, 32));
  CUDA_CHECK(cudaMalloc(&h.acc, 32));
  CUDA_CHECK(cudaMemset(h.acc, 0, 32));
  uint16_t* tmp = nullptr;
  CUDA_CHECK(cudaMalloc(&tmp, size_t(n) * k * 2));
  CUDA_CHECK(cudaMemcpy(tmp, w, size_t(n) * k * 2, cudaMemcpyHostToDevice));
  k_coef<<<(n + 7) / 8, 256>>>(tmp, h.q8.q8, reinterpret_cast<const __half*>(h.q8.q8s), n, k, h.c);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(tmp));
  h.bytes = size_t(h.q8.npad) * k + size_t(h.q8.npad / 16) * (k / 32) * 32 + size_t(n) * 4 + size_t(cap) * 4 +
            size_t(words + 1) * 4 + size_t(rows) * 16 + 32;
}

void cert_free(CertHead& h) {
  lin_free(h.q8);
  for (void* p : {static_cast<void*>(h.c), static_cast<void*>(h.tl), static_cast<void*>(h.st), static_cast<void*>(h.bm),
                  static_cast<void*>(h.rm), static_cast<void*>(h.acc)})
    if (p) cudaFree(p);
  h = CertHead{};
}

void cert_screen(const CertHead& h, const bf16* x, int R, float* y, cudaStream_t s) {
  if (R < 1 || R > h.rows) qlog::fail("cert", "%d rows (≤ %d)", R, h.rows);
  lin_forward_f32(h.q8, x, y, R, s, LinCopy::kInt8);
  const int words = (h.n + 511) / 512, m = std::max(words, std::max(R, 8));
  k_reset<<<(m + 255) / 256, 256, 0, s>>>(h.rm, R, h.bm, words, h.st);
  k_stat<<<dim3((h.n + kChunk - 1) / kChunk, R), kT, 0, s>>>(x, h.k, y, h.n, h.c, h.rm, h.st);
  CUDA_CHECK(cudaGetLastError());
}

void cert_pick(const CertHead& h, const float* rmall, int W, const float* win, int R, float* y, cudaStream_t s) {
  const int words = (h.n + 511) / 512;
  if (words > 1024) qlog::fail("cert", "%d vocabulary rows (≤ 524288 a part)", h.n);
  k_sel<<<dim3((h.n + kChunk - 1) / kChunk, R), kT, 0, s>>>(rmall, W, win, y, h.n, h.c, h.bm, h.st);
  k_compact<<<1, 1024, 0, s>>>(h.bm, words, h.cap, h.tl, h.st, h.acc);
  CUDA_CHECK(cudaGetLastError());
}

void cert_exact(const CertHead& h, const Lin& head, const bf16* x, int R, float* y, cudaStream_t s) {
  lin_forward_f32_tiles(head, x, y, R, h.tl, h.st, h.cap, s);
  lin_forward_f32_gated(head, x, y, R, h.st + 1, 1, s);
}

void cert_totals(const CertHead& h, unsigned long long* out4, cudaStream_t s) {
  CUDA_CHECK(cudaMemcpyAsync(out4, h.acc, 32, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
}

void cert_stats(const CertHead& h, int* out8, cudaStream_t s) {
  CUDA_CHECK(cudaMemcpyAsync(out8, h.st, 32, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
}

}  // namespace PLUS_NS
