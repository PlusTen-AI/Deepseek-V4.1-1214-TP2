// Binding for tests/test_lin_mx8.py: lin_forward_mx8 (kernels/linear/linear_mx8.cu) on NVFP4 Lins from host bytes, its
// weight conversion and activation quantization written out in natural k order (tests/bind/linmx8_k.cu: the GEMM's own
// device functions, linear_mx8.cuh), its tile forced, and ms per call.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/linear/linear.h"
#include "kernels/linear/linear_mx8.h"

namespace PLUS_NS {
void mx8_dbg_weights(const Lin& L, uint8_t* w8, uint8_t* e8, cudaStream_t s);           // linmx8_k.cu
void mx8_dbg_act(const bf16* x, int M, int k, uint8_t* q8, uint8_t* e8, cudaStream_t s);  // linmx8_k.cu
}  // namespace PLUS_NS

namespace {
using namespace PLUS_NS;
std::vector<Lin> g_lin;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// codes uint8 [n, k/2] (element 2j the low nibble of byte j) and e4m3 scales uint8 [n, k/16] (cpu, modelopt's stored
// form) → an NVFP4 Lin (lin_load_nvfp4, split from the shape) in muse's form 2 with global scale gs (the fields
// lin_nvfp4_muse sets for div: lin_forward_mx8 reads the uploaded bytes and mscale only)
int load(torch::Tensor codes, torch::Tensor scales, double gs) {
  TORCH_CHECK(codes.device().is_cpu() && codes.dtype() == torch::kUInt8 && codes.dim() == 2);
  TORCH_CHECK(scales.device().is_cpu() && scales.dtype() == torch::kUInt8 && scales.dim() == 2);
  codes = codes.contiguous(), scales = scales.contiguous();
  const int n = int(codes.size(0)), k = int(codes.size(1)) * 2;
  TORCH_CHECK(scales.size(0) == n && scales.size(1) * 16 == k);
  Lin L = lin_load_nvfp4(n, k, codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), 1.f, 0);
  L.nv_dec = 2, L.mscale = float(gs);
  g_lin.push_back(L);
  return int(g_lin.size()) - 1;
}
void free_lin(int h) { lin_free(g_lin.at(h)); }
void force(int c) { lin_mx8_force(c); }

// x bf16 [≥ M, k] (cuda, contiguous); every output byte 0xFF before the call
torch::Tensor run(int h, torch::Tensor x, int M) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  const Lin& L = g_lin.at(h);
  TORCH_CHECK(x.size(1) == L.k && x.size(0) >= M);
  auto y = torch::empty({M, L.n}, x.options());
  C10_CUDA_CHECK(cudaMemsetAsync(y.data_ptr(), 0xFF, y.numel() * 2, cur()));
  lin_forward_mx8(L, reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<bf16*>(y.data_ptr()), M, cur());
  return y;
}
// the converted weights: e4m3 bytes [n, k], ue8m0 bytes [n, k/32]
std::vector<torch::Tensor> weights(int h) {
  const Lin& L = g_lin.at(h);
  auto o = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  auto w8 = torch::empty({L.n, L.k}, o), e8 = torch::empty({L.n, L.k / 32}, o);
  mx8_dbg_weights(L, w8.data_ptr<uint8_t>(), e8.data_ptr<uint8_t>(), cur());
  return {w8, e8};
}
// the quantized activation: e4m3 bytes [M, k], ue8m0 bytes [M, k/32]
std::vector<torch::Tensor> act(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2 && x.size(1) % 32 == 0);
  const int M = int(x.size(0)), k = int(x.size(1));
  auto o = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  auto q8 = torch::empty({M, k}, o), e8 = torch::empty({M, k / 32}, o);
  mx8_dbg_act(reinterpret_cast<const bf16*>(x.data_ptr()), M, k, q8.data_ptr<uint8_t>(), e8.data_ptr<uint8_t>(), cur());
  return {q8, e8};
}
// ms per call: `iters` back-to-back calls between two events
double bench(int h, torch::Tensor x, int M, int iters) {
  const Lin& L = g_lin.at(h);
  auto st = cur();
  auto y = torch::empty({M, L.n}, x.options());
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  bf16* yp = reinterpret_cast<bf16*>(y.data_ptr());
  for (int i = 0; i < 3; i++) lin_forward_mx8(L, xp, yp, M, st);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) lin_forward_mx8(L, xp, yp, M, st);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("load", &load);
  m.def("free_lin", &free_lin);
  m.def("force", &force);
  m.def("run", &run);
  m.def("weights", &weights);
  m.def("act", &act);
  m.def("bench", &bench);
}
