// tower.cu — kernels/vision/tower.h (the math, the row maps and the rounding points there). Every op is row-wise or
// per element with a fixed order inside a row: a row's bits never depend on the other rows of the call. Day-1 checklist
// (docs/ladder.md): prefill only (one call a layer over the tower's rows, between steps, no graph); memory-bound
// elementwise / row kernels, one warp a 1024-wide row (8 values a lane-chunk, chunks lane + 32i).
#include <cmath>

#include "core/log.h"
#include "kernels/vision/tower.h"

namespace PLUS_NS {
namespace vis {
namespace {

__device__ __forceinline__ void unpack(const uint4& u, float (&f)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 t = __bfloat1622float2(h[k]);
    f[2 * k] = t.x, f[2 * k + 1] = t.y;
  }
}
__device__ __forceinline__ uint4 pack(const float (&f)[8]) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) h[k] = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
  return u;
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ uint4 ld16(const bf16* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ void st16(bf16* p, const uint4& v) { *reinterpret_cast<uint4*>(p) = v; }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// columns [c0, ld) of a row: 1.0 at c0, zeros after (c0, ld multiples of 8; one lane a chunk of 8)
__device__ __forceinline__ void bias_tail(bf16* row, int c0, int ld, int lane, int lanes) {
  for (int c = c0 + lane * 8; c < ld; c += lanes * 8) {
    float v[8] = {c == c0 ? 1.f : 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    st16(row + c, pack(v));
  }
}

// ---- pixels ------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(kPatchLd / 8) k_pixels(const uint8_t* __restrict__ img, int nvw,
                                                         const bf16* __restrict__ table, bf16* __restrict__ x) {
  const int p = blockIdx.x, j = threadIdx.x;  // patch row, feature chunk
  const int ph = p / nvw, pw = p % nvw, W = nvw * kPatch;
  float o[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const int f = j * 8 + e;
    if (f >= kPatchFeat) {
      o[e] = f == kPatchFeat ? 1.f : 0.f;  // the bias column, then zeros
      continue;
    }
    const int c = f / (kPatch * kPatch), py = f / kPatch % kPatch, px = f % kPatch;
    o[e] = __bfloat162float(table[img[(size_t(ph * kPatch + py) * W + pw * kPatch + px) * 3 + c]]);
  }
  st16(x + size_t(p) * kPatchLd + j * 8, pack(o));
}

__global__ void k_rope_freqs(float* inv) {
  const int j = threadIdx.x;
  if (j < 16) inv[j] = __fdiv_rn(1.f, powf(kRopeTheta, __fdiv_rn(float(2 * j), 32.f)));
}

// ---- rms ---------------------------------------------------------------------------------------------------------
constexpr int kCh = kDim / 8 / 32;  // 4 chunks of 8 a lane
static_assert(kDim == 1024, "one warp a row: 4 chunks of 8 a lane");
__global__ void __launch_bounds__(256) k_rms(bf16* __restrict__ r, const bf16* __restrict__ a, const bf16* __restrict__ w,
                                             bf16* __restrict__ y, int ld, int P) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= P) return;
  bf16* rr = r + size_t(row) * kDim;
  float x[kCh][8];
#pragma unroll
  for (int i = 0; i < kCh; i++) {
    const int off = (lane + 32 * i) * 8;
    unpack(ld16(rr + off), x[i]);
    if (a) {
      float t[8];
      unpack(ld16(a + size_t(row) * kDim + off), t);
#pragma unroll
      for (int e = 0; e < 8; e++) x[i][e] = bf16r(__fadd_rn(x[i][e], t[e]));
      st16(rr + off, pack(x[i]));
    }
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < kCh; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) s = __fadd_rn(s, __fmul_rn(x[i][e], x[i][e]));
  const float rs = rsqrtf(__fadd_rn(__fdiv_rn(warp_sum(s), float(kDim)), kEps));
  bf16* yr = y + size_t(row) * ld;
#pragma unroll
  for (int i = 0; i < kCh; i++) {
    const int off = (lane + 32 * i) * 8;
    float wv[8], o[8];
    unpack(ld16(w + off), wv);
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = __fmul_rn(wv[e], __fmul_rn(x[i][e], rs));
    st16(yr + off, pack(o));
  }
  if (ld > kDim) bias_tail(yr, kDim, ld, lane, 32);
}

// ---- rope --------------------------------------------------------------------------------------------------------
// a CTA a row: 1024 pairs (q, k × 16 heads × 32), 4 a thread
__global__ void __launch_bounds__(256) k_rope(bf16* qkv, int nvw, const float* __restrict__ inv_g) {
  __shared__ float inv[16];
  if (threadIdx.x < 16) inv[threadIdx.x] = inv_g[threadIdx.x];
  __syncthreads();
  const int p = blockIdx.x, ph = p / nvw, pw = p % nvw;
  bf16* row = qkv + size_t(p) * kQkv;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int t = threadIdx.x + 256 * k;  // pair: part (q / k) · head · i
    const int part = t >> 9, h = (t >> 5) & 15, i = t & 31;
    const float f = i < 16 ? __fmul_rn(float(ph), inv[i]) : __fmul_rn(float(pw), inv[i - 16]);
    const float c = cosf(f), sn = sinf(f);
    bf16* hp = row + part * kDim + h * kHeadDim;
    const float e = __bfloat162float(hp[i]), o = __bfloat162float(hp[i + 32]);
    hp[i] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(e, c), __fmul_rn(o, sn)));
    hp[i + 32] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(o, c), __fmul_rn(e, sn)));
  }
}

__global__ void k_bias_col(bf16* x, int rows, int ld, int col) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row < rows) bias_tail(x + size_t(row) * ld, col, ld, lane, 32);
}

// ---- swiglu ------------------------------------------------------------------------------------------------------
__global__ void k_swiglu(const bf16* __restrict__ gu, bf16* __restrict__ h, long n8) {
  const long i = blockIdx.x * long(blockDim.x) + threadIdx.x;  // chunk of 8 outputs
  if (i >= n8) return;
  constexpr int kc = kInter / 8;
  const long m = i / kc, j = (i % kc) * 8;
  float g[8], u[8], o[8];
  unpack(ld16(gu + m * kGateUp + j), g);
  unpack(ld16(gu + m * kGateUp + kInter + j), u);
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = __fmul_rn(bf16r(__fdiv_rn(g[e], __fadd_rn(1.f, expf(-g[e])))), u[e]);
  st16(h + m * kInter + j, pack(o));
}

// ---- unfold ------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_unfold(const bf16* __restrict__ n, int nvh, int nvw, int nlw,
                                                bf16* __restrict__ u) {
  const int l = blockIdx.x, bh = l / nlw, bw = l % nlw;
  bf16* ur = u + size_t(l) * kAlignLd;
  for (int q = threadIdx.x; q < kAlignIn; q += blockDim.x) {
    const int c = q / 9, k = q % 9, y = kDown * bh + k / 3, x = kDown * bw + k % 3;
    ur[q] = y < nvh && x < nvw ? n[(size_t(y) * nvw + x) * kDim + c] : __float2bfloat16_rn(0.f);
  }
  if (threadIdx.x < 32) bias_tail(ur, kAlignIn, kAlignLd, threadIdx.x, 32);
}

// ---- gelu --------------------------------------------------------------------------------------------------------
__global__ void k_gelu(const bf16* __restrict__ x, bf16* __restrict__ y, int M) {
  const long i = blockIdx.x * long(blockDim.x) + threadIdx.x;  // chunk of 8 of a padded row
  constexpr int kc = kOutLd / 8;
  if (i >= long(M) * kc) return;
  const long m = i / kc, j = (i % kc) * 8;
  float o[8];
  if (j < kOut) {
    float v[8];
    unpack(ld16(x + m * kOut + j), v);
    const float a = 0.70710678118654752440f;  // fp32(M_SQRT1_2), torch's kAlpha
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = __fmul_rn(__fmul_rn(v[e], 0.5f), __fadd_rn(1.f, erff(__fmul_rn(v[e], a))));
  } else {
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = j == kOut && e == 0 ? 1.f : 0.f;
  }
  st16(y + m * kOutLd + j, pack(o));
}

// ---- span --------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_span(const bf16* __restrict__ a, int nlh, int nlw, const bf16* __restrict__ st,
                                              const bf16* __restrict__ nl, const bf16* __restrict__ en,
                                              bf16* __restrict__ out) {
  const int r = blockIdx.x, R = nlh * (nlw + 1) + 2;
  const bf16* src;
  if (r == 0) {
    src = st;
  } else if (r == R - 1) {
    src = en;
  } else {
    const int i = (r - 1) / (nlw + 1), j = (r - 1) % (nlw + 1);
    src = j == nlw ? nl : a + (size_t(i) * nlw + j) * kOut;
  }
  for (int c = threadIdx.x * 8; c < kOut; c += blockDim.x * 8) st16(out + size_t(r) * kOut + c, ld16(src + c));
}

__global__ void __launch_bounds__(256) k_put_rows(bf16* e, int H, const int* __restrict__ rows, const bf16* src,
                                                  bool zero) {
  const int i = blockIdx.x;
  bf16* d = e + size_t(rows[i]) * H;
  for (int c = threadIdx.x * 8; c < H; c += blockDim.x * 8) st16(d + c, zero ? uint4{0, 0, 0, 0} : ld16(src + size_t(i) * H + c));
}

}  // namespace

void pixel_table(uint16_t (&table)[256]) {
  for (int v = 0; v < 256; v++) {
    volatile float x = float(v) / 255.f;  // (volatile: each op rounded on its own, as torch's)
    x = (x - 0.5f) / 0.5f;
    const bf16 b = __float2bfloat16_rn(x);
    table[v] = *reinterpret_cast<const uint16_t*>(&b);
  }
}

void rope_freqs(float* inv, cudaStream_t s) {
  k_rope_freqs<<<1, 32, 0, s>>>(inv);
  CUDA_CHECK(cudaGetLastError());
}

void pixels(const uint8_t* img, int nvh, int nvw, const bf16* table, bf16* x, cudaStream_t s) {
  if (nvh * nvw <= 0) return;
  k_pixels<<<unsigned(nvh * nvw), kPatchLd / 8, 0, s>>>(img, nvw, table, x);
  CUDA_CHECK(cudaGetLastError());
}

void rms(bf16* r, const bf16* a, const bf16* w, bf16* y, int ld, int P, cudaStream_t s) {
  if (P <= 0) return;
  if (ld != kDim && ld != kNormLd) qlog::fail("vision", "rms: ld %d", ld);
  k_rms<<<unsigned((P + 7) / 8), 256, 0, s>>>(r, a, w, y, ld, P);
  CUDA_CHECK(cudaGetLastError());
}

void rope(bf16* qkv, int P, int nvw, const float* inv, cudaStream_t s) {
  if (P <= 0) return;
  k_rope<<<unsigned(P), 256, 0, s>>>(qkv, nvw, inv);
  CUDA_CHECK(cudaGetLastError());
}

void bias_col(bf16* x, int rows, int ld, int col, cudaStream_t s) {
  if (rows <= 0) return;
  if (col % 8 || ld % 8 || col >= ld) qlog::fail("vision", "bias_col: col %d, ld %d", col, ld);
  k_bias_col<<<unsigned((rows + 7) / 8), 256, 0, s>>>(x, rows, ld, col);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu(const bf16* gu, bf16* h, int M, cudaStream_t s) {
  const long n8 = long(M) * kInter / 8;
  if (n8 <= 0) return;
  k_swiglu<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(gu, h, n8);
  CUDA_CHECK(cudaGetLastError());
}

void unfold(const bf16* n, int nvh, int nvw, bf16* u, cudaStream_t s) {
  const int nlh = (nvh + kDown - 1) / kDown, nlw = (nvw + kDown - 1) / kDown;
  if (nlh * nlw <= 0) return;
  k_unfold<<<unsigned(nlh * nlw), 256, 0, s>>>(n, nvh, nvw, nlw, u);
  CUDA_CHECK(cudaGetLastError());
}

void gelu(const bf16* x, bf16* y, int M, cudaStream_t s) {
  const long n8 = long(M) * kOutLd / 8;
  if (n8 <= 0) return;
  k_gelu<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(x, y, M);
  CUDA_CHECK(cudaGetLastError());
}

void span(const bf16* a, int nlh, int nlw, const bf16* start, const bf16* newline, const bf16* end, bf16* out,
          cudaStream_t s) {
  k_span<<<unsigned(nlh * (nlw + 1) + 2), 256, 0, s>>>(a, nlh, nlw, start, newline, end, out);
  CUDA_CHECK(cudaGetLastError());
}

void put_rows(bf16* e, int H, const int* rows, int n, const bf16* src, bool zero, cudaStream_t s) {
  if (n <= 0) return;
  if (H % 8) qlog::fail("vision", "put_rows: H %d", H);
  k_put_rows<<<unsigned(n), 256, 0, s>>>(e, H, rows, src, zero);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace vis
}  // namespace PLUS_NS
