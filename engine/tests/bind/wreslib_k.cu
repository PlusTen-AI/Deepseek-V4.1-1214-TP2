// wreslib_k.cu — the wide-residual library (src/kernels/wres, wres.h) built for its unit test (test_wres.py) at Mistral
// 5 Nano's shape (hidden 3072, three streams), in any engine's tree.
#define PLUS_WRES_H 3072
#define PLUS_WRES_NS 3
#include "kernels/wres/wres_impl.cuh"

// the reference's rsqrt: libdevice rsqrtf (the fork's tldevice.rsqrt), elementwise — torch.rsqrt is not that function
namespace {
__global__ void k_rsqrtf(const float* x, float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = rsqrtf(x[i]);
}
}  // namespace
namespace wrest {
void rsqrt_dev(const float* x, float* y, int n, cudaStream_t s) {
  if (n > 0) k_rsqrtf<<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
}
}  // namespace wrest
