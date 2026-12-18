// Test binding for the wide-residual library (src/kernels/wres, wres.h; kernels: tests/bind/wreslib_k.cu): one
// boundary (init or write, then ≤ 2 reads) on torch tensors, and the factors the kernel uses. Outputs poisoned 0xFF
// before the call; S is updated in place (the caller passes a copy).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/wres/wres.h"

namespace wrest {
void rsqrt_dev(const float* x, float* y, int n, cudaStream_t s);
}

namespace {
using namespace PLUS_NS;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
const bf16* bp(const c10::optional<torch::Tensor>& t) {
  return t.has_value() ? reinterpret_cast<const bf16*>(t->data_ptr()) : nullptr;
}
void chk(const torch::Tensor& t, at::ScalarType d) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == d, "tensor: cuda, contiguous, dtype");
}
torch::Tensor poison(torch::Tensor t) {
  C10_CUDA_CHECK(cudaMemsetAsync(t.data_ptr(), 0xFF, t.numel() * t.element_size(), cur()));
  return t;
}

// S bf16 [T, NS·H]; init bf16 [T, H] or write (omega, kappa fp32 [NS], u, u2 bf16 [T, H]); reads: per read (rho fp32
// [NS], w bf16 [H], store_y, quant). Returns per read [y bf16 [T, H] (or empty), q uint8 [T, H], qs uint8 [T, H/32]].
std::vector<torch::Tensor> step(torch::Tensor S, c10::optional<torch::Tensor> init, c10::optional<torch::Tensor> omega,
                                c10::optional<torch::Tensor> kappa, double max_forget, c10::optional<torch::Tensor> u,
                                c10::optional<torch::Tensor> u2, std::vector<torch::Tensor> rho,
                                std::vector<torch::Tensor> w, std::vector<int64_t> store_y, std::vector<int64_t> quant,
                                double eps) {
  chk(S, torch::kBFloat16);
  const int T = int(S.size(0)), H = wres_hidden();
  TORCH_CHECK(S.size(1) == H * wres_streams());
  WresWrite wr;
  if (omega.has_value()) {
    wr.omega = omega->data_ptr<float>(), wr.kappa = kappa->data_ptr<float>(), wr.max_forget = float(max_forget);
    wr.u = bp(u), wr.ldu = H, wr.u2 = bp(u2), wr.ldu2 = H;
  }
  std::vector<WresRead> rd(rho.size());
  std::vector<torch::Tensor> out;
  auto opt = S.options();
  for (size_t i = 0; i < rho.size(); i++) {
    WresRead& r = rd[i];
    r.rho = rho[i].data_ptr<float>(), r.w = reinterpret_cast<const bf16*>(w[i].data_ptr()), r.eps = float(eps);
    auto y = store_y[i] ? poison(torch::empty({T, H}, opt)) : torch::empty({0}, opt);
    auto q = quant[i] ? poison(torch::empty({T, H}, opt.dtype(torch::kUInt8))) : torch::empty({0}, opt.dtype(torch::kUInt8));
    auto qs = quant[i] ? poison(torch::empty({T, H / 32}, opt.dtype(torch::kUInt8))) : torch::empty({0}, opt.dtype(torch::kUInt8));
    if (store_y[i]) r.y = reinterpret_cast<bf16*>(y.data_ptr()), r.ldy = H;
    if (quant[i]) r.q = q.data_ptr<uint8_t>(), r.qs = qs.data_ptr<uint8_t>(), r.ldq = H;
    out.push_back(y), out.push_back(q), out.push_back(qs);
  }
  wres_step(reinterpret_cast<bf16*>(S.data_ptr()), int(S.size(1)), T, bp(init), H, omega.has_value() ? &wr : nullptr,
            rd.data(), int(rd.size()), cur());
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor rsqrt_dev(torch::Tensor x) {
  chk(x, torch::kFloat32);
  auto y = torch::empty_like(x);
  wrest::rsqrt_dev(x.data_ptr<float>(), y.data_ptr<float>(), int(x.numel()), cur());
  return y;
}

torch::Tensor factors(torch::Tensor l, double max_forget) {
  chk(l, torch::kFloat32);
  auto o = torch::empty({4, wres_streams()}, l.options());
  wres_factors(l.data_ptr<float>(), float(max_forget), o.data_ptr<float>(), cur());
  return o;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("step", &step, py::arg("S"), py::arg("init") = py::none(), py::arg("omega") = py::none(),
        py::arg("kappa") = py::none(), py::arg("max_forget") = 0.1, py::arg("u") = py::none(), py::arg("u2") = py::none(),
        py::arg("rho") = std::vector<torch::Tensor>(), py::arg("w") = std::vector<torch::Tensor>(),
        py::arg("store_y") = std::vector<int64_t>(), py::arg("quant") = std::vector<int64_t>(), py::arg("eps") = 1e-5);
  m.def("factors", &factors);
  m.def("rsqrt_dev", &rsqrt_dev);
  m.def("hidden", &wres_hidden);
}
