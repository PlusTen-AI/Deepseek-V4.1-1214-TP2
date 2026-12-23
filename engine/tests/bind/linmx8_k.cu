// linmx8_k.cu — test hooks of lin_forward_mx8 (tests/bind/linmx8.cpp): the weight conversion and the activation
// quantization through the GEMM's own device functions (kernels/linear/linear_mx8.cuh mx8::lut / wcvt / xcvt), the
// operand order undone into natural k order (byte i of a lane word ↔ k 8t + kOrd[i]).
#include "core/log.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_mx8.cuh"

namespace PLUS_NS {
namespace {
__device__ __constant__ int kOrd[8] = {6, 4, 2, 0, 7, 5, 3, 1};  // byte i of a word holds k 8t + kOrd[i]
__device__ __constant__ int kInv[8] = {3, 7, 2, 6, 1, 5, 0, 4};  // k 8t + i sits at byte kInv[i]

// one block of 16 threads a (16-row tile T, k32 block kb): the GEMM's convert step on the Lin's bytes
__global__ void k_wdbg(const uint8_t* w, const uint8_t* s, int KB, int n, float gs, uint8_t* w8, uint8_t* e8) {
  __shared__ float ct[128], qt[128];
  __shared__ __align__(16) uint8_t a[512];
  __shared__ uint8_t sa[16];
  const int T = blockIdx.x / KB, kb = blockIdx.x % KB, it = threadIdx.x;
  mx8::lut(gs, ct, qt, it, 16);
  __syncthreads();
  const size_t blk = (size_t)T * KB + kb;
  mx8::wcvt(w + blk * 256, s + blk * 32, a, sa, it, ct, qt);
  __syncthreads();
  const size_t K = (size_t)KB * 32;
  for (int i = it; i < 512; i += 16) {  // lane L = 4g + t, word p (a0 … a3): row g + 8 (p & 1), byte b: k 8t + kOrd[…]
    const int L = i >> 4, p = (i >> 2) & 3, b = i & 3;
    const int row = 16 * T + (L >> 2) + 8 * (p & 1), k = kb * 32 + 8 * (L & 3) + kOrd[4 * (p >> 1) + b];
    if (row < n) w8[row * K + k] = a[i];
  }
  if (16 * T + it < n) e8[(size_t)(16 * T + it) * KB + kb] = sa[it];
}

// one block of 128 threads a (64-row group, k32 block): rows staged as the GEMM stages them, its convert step
__global__ void k_xdbg(const bf16* x, int M, int K, uint8_t* q8, uint8_t* e8) {
  __shared__ __align__(16) uint8_t xs[64 * 64];
  __shared__ __align__(16) uint8_t qs[64 * 32];
  __shared__ uint8_t sb[64];
  const int KB = K / 32, m0 = blockIdx.x / KB * 64, kb = blockIdx.x % KB, tid = threadIdx.x;
  for (int p = tid; p < 256; p += 128) {
    const int r = p >> 2, c = p & 3, tok = m0 + r;
    const uint4 v =
        tok < M ? *reinterpret_cast<const uint4*>(x + (size_t)tok * K + kb * 32 + c * 8) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(xs + r * 64 + ((c ^ (r & 2)) << 4)) = v;
  }
  __syncthreads();
  mx8::xcvt(xs, qs, sb, tid);  // items 0 … 127: rows 0 … 63, two a row
  __syncthreads();
  for (int i = tid; i < 64 * 32; i += 128) {
    const int r = i >> 5, kk = i & 31, c = kk >> 3;
    if (m0 + r < M) q8[(size_t)(m0 + r) * K + kb * 32 + kk] = qs[r * 32 + ((c ^ ((r >> 1) & 2)) << 3) + kInv[kk & 7]];
  }
  if (tid < 64 && m0 + tid < M) e8[(size_t)(m0 + tid) * KB + kb] = sb[tid];
}
}  // namespace

void mx8_dbg_weights(const Lin& L, uint8_t* w8, uint8_t* e8, cudaStream_t s) {
  if (L.fmt != WMat::NVFP4 || !L.w || !L.s) qlog::fail("linear", "mx8_dbg_weights: an NVFP4 Lin");
  const int KB = L.k / 32;
  k_wdbg<<<L.npad / 16 * KB, 16, 0, s>>>(static_cast<const uint8_t*>(L.w), L.s, KB, L.n, L.mscale, w8, e8);
  CUDA_CHECK(cudaGetLastError());
}
void mx8_dbg_act(const bf16* x, int M, int k, uint8_t* q8, uint8_t* e8, cudaStream_t s) {
  if (M <= 0) return;
  k_xdbg<<<cdiv(M, 64) * (k / 32), 128, 0, s>>>(x, M, k, q8, e8);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
