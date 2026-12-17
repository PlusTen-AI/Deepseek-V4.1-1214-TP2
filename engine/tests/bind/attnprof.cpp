// attnprof.cpp — diagnostic binding (test_attn.py decprof; not engine code): attnprof_k.cu's stamped copy of the decode
// attention kernel and its knock-outs on caller-owned tensors (the same arguments as attn.cpp "attn").
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/attn/csa.h"

namespace PLUS_NS {
int dec_prof_pieces(int M, bool comp);
void dec_prof(const CsaAttn& a, const CsaRow* rows, int M, int G, int var, float* ws, unsigned long long* hdr,
              uint32_t* stp, cudaStream_t s);
}  // namespace PLUS_NS

namespace {
using namespace PLUS_NS;
template <typename T>
T* P(const torch::Tensor& t) {
  return t.numel() ? reinterpret_cast<T*>(t.data_ptr()) : nullptr;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("kStW") = 1024;
  m.def("pieces", [](int M, bool comp) { return dec_prof_pieces(M, comp); });
  m.def("dec_prof", [](torch::Tensor q, torch::Tensor staged, torch::Tensor ring, torch::Tensor comp, torch::Tensor idx,
                       torch::Tensor cnt, torch::Tensor sink, torch::Tensor cs, torch::Tensor o, torch::Tensor rows,
                       torch::Tensor ws, int G, int var, torch::Tensor hdr, torch::Tensor stp) {
    TORCH_CHECK(rows.dtype() == torch::kInt32 && rows.dim() == 2 && rows.size(1) == 6, "rows: int32 [M, 6]");
    CsaAttn a;
    a.q = P<bf16>(q), a.ldq = q.stride(0), a.staged = P<uint8_t>(staged);
    a.ring.base = ring.data_ptr<uint8_t>(), a.ring.stride = ring.stride(0), a.ring.rows = int(ring.size(1));
    a.ring.row = int(ring.size(2));
    a.comp = P<uint8_t>(comp), a.comp_stride = comp.numel() ? comp.stride(0) : 0;
    a.idx = P<int>(idx), a.cnt = P<int>(cnt), a.ldi = idx.numel() ? int(idx.stride(0)) : kCsaListLd;
    a.sink = P<float>(sink), a.cs = P<float2>(cs), a.o = P<bf16>(o), a.ldo = o.stride(0);
    dec_prof(a, reinterpret_cast<const CsaRow*>(rows.data_ptr<int>()), int(rows.size(0)), G, var, P<float>(ws),
             reinterpret_cast<unsigned long long*>(P<int64_t>(hdr)), reinterpret_cast<uint32_t*>(P<int>(stp)),
             c10::cuda::getCurrentCUDAStream().stream());
  });
}
