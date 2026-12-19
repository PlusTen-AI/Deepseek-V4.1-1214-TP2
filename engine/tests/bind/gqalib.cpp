// Test binding for the GQA attention core of the block library (kernels/gqa/core.cuh; kernels: tests/bind/gqalib_k.cu
// + gqalib_{ergo,ink,glim}.cu), for engine/tests/lib_check.py (family gqa): one call of core_k (decode-kind + fold_k, or
// prefill-kind) under a policy shape on caller-owned tensors (empty tensor = null pointer); the caller poisons po / pml
// / y. Caches: pages = a pool [n, page_rows, rb] + a table [slots, np] (int64 device addresses); ring [slots, rows, rb].
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace gqat {
void gqa_run(int pol, int kind, int kf, int nw, bool pdl, bool rel, bool pre, int pv, int grid, const int* pos,
             const int* slot, const int* seq, int M, int B, const void* q, long ldq, const void* g, long ldg,
             const void* rc, long ldrc, const void* sk, long lds, const void* rel_t, const void* table, int pages,
             int page_rows, int rb, void* ring, long long ring_stride, const void* kvw, bool local, float* po,
             float* pml, void* y, long ldy, cudaStream_t s);
}  // namespace gqat

namespace {
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
bool has(const torch::Tensor& t) { return t.defined() && t.numel(); }
void* P(const torch::Tensor& t) { return has(t) ? t.data_ptr() : nullptr; }
long L(const torch::Tensor& t) { return has(t) ? long(t.stride(0)) : 0; }

void run(int pol, int kind, int kf, int nw, bool pdl, bool rel, bool pre, int pv, int grid, torch::Tensor pos,
         torch::Tensor slot, torch::Tensor seq, torch::Tensor q, torch::Tensor g, torch::Tensor rc, torch::Tensor sk,
         torch::Tensor rel_t, torch::Tensor table, int page_rows, int rb, torch::Tensor ring, torch::Tensor kvw,
         bool local, torch::Tensor po, torch::Tensor pml, torch::Tensor y) {
  TORCH_CHECK(pos.dtype() == torch::kInt32 && slot.dtype() == torch::kInt32 && seq.dtype() == torch::kInt32, "rows");
  TORCH_CHECK(!has(table) || (table.dtype() == torch::kInt64 && table.dim() == 2), "table");
  TORCH_CHECK(!has(ring) || ring.dim() == 3, "ring");
  gqat::gqa_run(pol, kind, kf, nw, pdl, rel, pre, pv, grid, pos.data_ptr<int>(), slot.data_ptr<int>(),
                seq.data_ptr<int>(), int(pos.numel()), int(seq.numel()) - 1, P(q), L(q), P(g), L(g), P(rc), L(rc),
                P(sk), L(sk), P(rel_t), P(table), has(table) ? int(table.size(1)) : 0, page_rows, rb, P(ring),
                has(ring) ? (long long)ring.stride(0) : 0, P(kvw), local, has(po) ? po.data_ptr<float>() : nullptr,
                has(pml) ? pml.data_ptr<float>() : nullptr, P(y), L(y), st());
}
int sms() {
  int d = 0, n = 0;
  C10_CUDA_CHECK(cudaGetDevice(&d));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
  return n;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run);
  m.def("sms", &sms);
}
