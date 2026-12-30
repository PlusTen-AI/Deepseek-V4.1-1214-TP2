// Test binding for P840 cert_head (engine/src/kernels/cert, kernels/linear lin_forward_f32_tiles / _gated):
// engine/tests/test_cert.py. A head Lin from bf16 rows (12-bit only, as an engine's decode head, or bf16), its CertHead,
// the full call and the certified one (screen → choice → exact), the counters.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <vector>

#include "core/log.h"
#include "kernels/cert/cert.h"
#include "kernels/linear/linear.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {
std::vector<Lin> g_lin;
std::vector<CertHead> g_cert;
cudaStream_t st() { return at::cuda::getCurrentCUDAStream(); }
void chk(const torch::Tensor& t, torch::ScalarType ty, bool cuda, const char* n) {
  TORCH_CHECK(t.is_contiguous() && t.scalar_type() == ty && t.is_cuda() == cuda, n, ": contiguous, type, device");
}

// w [n, k] bf16 cpu; mode: linear.h kPack12None (bf16) / kPack12Only (the 12-bit copy alone)
int64_t head(torch::Tensor w, int64_t mode) {
  chk(w, torch::kBFloat16, false, "w");
  g_lin.push_back(lin_make(WMat::BF16, int(w.size(0)), int(w.size(1)), static_cast<const uint8_t*>(w.data_ptr()), nullptr, 0,
                           int(mode)));
  return int64_t(g_lin.size()) - 1;
}
int64_t cert(torch::Tensor w, int64_t cap, int64_t rows) {
  chk(w, torch::kBFloat16, false, "w");
  CertHead h;
  cert_build(h, static_cast<const uint16_t*>(w.data_ptr()), int(w.size(0)), int(w.size(1)), int(cap), int(rows));
  g_cert.push_back(h);
  return int64_t(g_cert.size()) - 1;
}
torch::Tensor coef(int64_t c) {
  const CertHead& h = g_cert.at(size_t(c));
  auto o = torch::empty({h.n}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(o.data_ptr(), h.c, size_t(h.n) * 4, cudaMemcpyDeviceToDevice, st()));
  return o;
}
// x [R, k] bf16 cuda → y [R, n] fp32 (the full call)
torch::Tensor full(int64_t h, torch::Tensor x) {
  chk(x, torch::kBFloat16, true, "x");
  const Lin& L = g_lin.at(size_t(h));
  auto y = torch::empty({x.size(0), L.n}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  lin_forward_f32(L, reinterpret_cast<const bf16*>(x.data_ptr()), y.data_ptr<float>(), int(x.size(0)), st());
  return y;
}
// the screen only: y = the INT8 copy's logits, and h.rm ([R][4]: max(ŷ − E), ‖x‖)
std::vector<torch::Tensor> screen(int64_t c, torch::Tensor x) {
  chk(x, torch::kBFloat16, true, "x");
  const CertHead& H = g_cert.at(size_t(c));
  const int R = int(x.size(0));
  auto y = torch::empty({R, H.n}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  cert_screen(H, reinterpret_cast<const bf16*>(x.data_ptr()), R, y.data_ptr<float>(), st());
  auto rm = torch::empty({R, 4}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(rm.data_ptr(), H.rm, size_t(R) * 16, cudaMemcpyDeviceToDevice, st()));
  return {y, rm};
}
// the certified call (world 1): screen, choice with windows win [R] (cuda f32), exact → y, st (8 ints, cpu)
std::vector<torch::Tensor> certified(int64_t h, int64_t c, torch::Tensor x, torch::Tensor win, bool stats) {
  chk(x, torch::kBFloat16, true, "x"), chk(win, torch::kFloat32, true, "win");
  const Lin& L = g_lin.at(size_t(h));
  const CertHead& H = g_cert.at(size_t(c));
  const int R = int(x.size(0));
  auto y = torch::empty({R, L.n}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  cert_screen(H, xp, R, y.data_ptr<float>(), st());
  cert_pick(H, H.rm, 1, win.data_ptr<float>(), R, y.data_ptr<float>(), st());
  cert_exact(H, L, xp, R, y.data_ptr<float>(), st());
  auto s = torch::zeros({8}, torch::kInt32);
  if (stats) cert_stats(H, s.data_ptr<int>(), st());
  return {y, s};
}
// two parts (TP2's form on one GPU): parts p of [hp, cp] each over its vocabulary rows; their maxima exchanged as the
// engine's gather does ([R][2][4]) → the rows of both parts concatenated, st of each part
std::vector<torch::Tensor> certified2(std::vector<int64_t> hs, std::vector<int64_t> cs, torch::Tensor x, torch::Tensor win) {
  chk(x, torch::kBFloat16, true, "x"), chk(win, torch::kFloat32, true, "win");
  TORCH_CHECK(hs.size() == 2 && cs.size() == 2, "two parts");
  const int R = int(x.size(0));
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  std::vector<torch::Tensor> ys;
  auto rmall = torch::empty({R, 2, 4}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  for (int p = 0; p < 2; p++) {
    const CertHead& H = g_cert.at(size_t(cs[p]));
    ys.push_back(torch::empty({R, H.n}, torch::dtype(torch::kFloat32).device(torch::kCUDA)));
    cert_screen(H, xp, R, ys[p].data_ptr<float>(), st());
    CUDA_CHECK(cudaMemcpy2DAsync(rmall.data_ptr<float>() + 4 * p, 32, H.rm, 16, 16, R, cudaMemcpyDeviceToDevice, st()));
  }
  auto s = torch::empty({2, 8}, torch::kInt32);
  for (int p = 0; p < 2; p++) {
    const CertHead& H = g_cert.at(size_t(cs[p]));
    cert_pick(H, rmall.data_ptr<float>(), 2, win.data_ptr<float>(), R, ys[p].data_ptr<float>(), st());
    cert_exact(H, g_lin.at(size_t(hs[p])), xp, R, ys[p].data_ptr<float>(), st());
    cert_stats(H, s.data_ptr<int>() + 8 * p, st());
  }
  return {torch::cat({ys[0], ys[1]}, 1), s};
}
bool takes(int64_t h, int64_t M) { return lin_sel_takes(g_lin.at(size_t(h)), int(M)); }
void patch_set(const std::string& n, bool on) { patch::set(n, on); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("head", &head);
  m.def("cert", &cert);
  m.def("coef", &coef);
  m.def("full", &full);
  m.def("screen", &screen);
  m.def("certified", &certified, py::arg("h"), py::arg("c"), py::arg("x"), py::arg("win"), py::arg("stats") = true);
  m.def("certified2", &certified2);
  m.def("takes", &takes);
  m.def("patch_set", &patch_set);
}
