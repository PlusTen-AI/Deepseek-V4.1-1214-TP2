// glue.cu — glue.h's kernels.
#include "kernels/glue/glue.h"

#include "core/log.h"

namespace PLUS_NS {
namespace glue {

namespace {
constexpr int kNT = 256;

__global__ void __launch_bounds__(kNT) k_rms(const bf16* __restrict__ x, long ldx, const bf16* __restrict__ w, int D,
                                             float eps, bf16* y, long ldy) {
  const int m = blockIdx.x, t = threadIdx.x;
  const bf16* xr = x + size_t(m) * ldx;
  float s = 0.f;
  for (int j = t; j < D; j += kNT) {
    const float v = __bfloat162float(xr[j]);
    s = fmaf(v, v, s);
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float red[kNT / 32];
  __shared__ float rs;
  if ((t & 31) == 0) red[t >> 5] = s;
  __syncthreads();
  if (t < 32) {
    float v = t < kNT / 32 ? red[t] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (t == 0) rs = __frsqrt_rn(__fadd_rn(__fdiv_rn(v, float(D)), eps));
  }
  __syncthreads();
  bf16* yr = y + size_t(m) * ldy;
  for (int j = t; j < D; j += kNT)
    yr[j] = __float2bfloat16(__fmul_rn(__bfloat162float(w[j]), __fmul_rn(__bfloat162float(xr[j]), rs)));
}

__global__ void k_swiglu(const bf16* __restrict__ g, const bf16* __restrict__ u, size_t n, bf16* a) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gv = __bfloat162float(g[i]), uv = __bfloat162float(u[i]);
  uv = fminf(fmaxf(uv, -10.f), 10.f);
  gv = fminf(gv, 10.f);
  const float sl = __fdiv_rn(gv, __fadd_rn(1.f, expf(-gv)));
  a[i] = __float2bfloat16(__fmul_rn(sl, uv));
}

__global__ void k_view(const CsaRow* __restrict__ rows, int a, int n, int lo, CsaRow* out, idxsel::Seq* seq) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) {
    const CsaRow r = rows[a];
    *seq = idxsel::Seq{r.slot, r.pos, 0, n};
  }
  if (i >= n) return;
  CsaRow r = rows[a + i];
  r.r0 -= a;
  if (lo >= 0 && r.wlo < lo) r.wlo = lo;
  out[i] = r;
}
}  // namespace

void rms_norm(const bf16* x, long ldx, const bf16* w, int M, int D, float eps, bf16* y, long ldy, cudaStream_t s) {
  if (M <= 0) return;
  if (D % 8) qlog::fail("glue", "rms_norm width %d", D);
  k_rms<<<M, kNT, 0, s>>>(x, ldx, w, D, eps, y, ldy);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_clamp(const bf16* g, const bf16* u, int M, int I, bf16* a, cudaStream_t s) {
  const size_t n = size_t(M) * I;
  if (!n) return;
  k_swiglu<<<unsigned((n + 255) / 256), 256, 0, s>>>(g, u, n, a);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void k_pos_slot(const CsaRow* __restrict__ rows, int n, int* pos, int* slot) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pos[i] = rows[i].pos, slot[i] = rows[i].slot;
}

void pos_slot(const CsaRow* rows, int n, int* pos, int* slot, cudaStream_t s) {
  if (n <= 0) return;
  k_pos_slot<<<(n + 255) / 256, 256, 0, s>>>(rows, n, pos, slot);
  CUDA_CHECK(cudaGetLastError());
}

void call_view(const CsaRow* rows, int a, int n, int lo, CsaRow* out, idxsel::Seq* seq, cudaStream_t s) {
  if (n <= 0) return;
  k_view<<<(n + 255) / 256, 256, 0, s>>>(rows, a, n, lo, out, seq);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace glue
}  // namespace PLUS_NS
