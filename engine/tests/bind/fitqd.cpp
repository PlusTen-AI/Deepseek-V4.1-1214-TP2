// Test binding for the FITQ 2.0 dense linear library (kernels/fitq/fitq_dense.h; kernels: tests/bind/fitqd_k.cu), for
// engine/tests/test_fitqd.py: the calls by output mode (fp32 / bf16 / acc, a row stride), xh, q − c, the A8 operand,
// the switches (pdl, a8), the kernel forced, and a timed loop of one call (cudaEvent ms a call).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/fitq/fitq_dense.h"

namespace PLUS_NS {
void fitqd_set_model(bool pdl, bool a8);
void fitqd_set_dk(bool on);
}
namespace {
namespace P = PLUS_NS;
using P::bf16;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
P::FitqLin lin(const torch::Tensor& st, const torch::Tensor& sr, const torch::Tensor& si, const torch::Tensor& so,
               int code, double unit, int rot_out) {
  TORCH_CHECK(st.is_cuda() && st.is_contiguous() && st.scalar_type() == torch::kInt32 && st.dim() == 3, "streams");
  TORCH_CHECK(sr.scalar_type() == torch::kFloat && si.scalar_type() == torch::kHalf, "s_row fp32, sin fp16");
  P::FitqLin w;
  w.in = int(st.size(0)) * 16, w.out = int(st.size(1)) * 16, w.code = code, w.rot_out = rot_out, w.unit = float(unit);
  TORCH_CHECK(int(st.size(2)) == P::fitq_words(code), "words a tile");
  TORCH_CHECK(sr.numel() == w.out && si.numel() == w.in, "s_row / sin sizes");
  w.streams = reinterpret_cast<const uint32_t*>(st.data_ptr());
  w.s_row = sr.data_ptr<float>();
  w.sin = reinterpret_cast<const half*>(si.data_ptr());
  if (rot_out > 1) {
    TORCH_CHECK(so.scalar_type() == torch::kHalf && so.numel() == w.out, "sout");
    w.sout = reinterpret_cast<const half*>(so.data_ptr());
  }
  return w;
}
// mode 0 fp32, 1 bf16, 2 acc (y0 = the initial fp32 values); ld 0 = out; ws false = no workspace
void call(const P::FitqLin& w, const torch::Tensor& x, int mode, torch::Tensor& y, int ld, int kind, void* ws) {
  const int M = int(x.size(0)), ldx = int(x.stride(0));
  auto s = cur();
  if (x.scalar_type() == torch::kBFloat16) {
    auto xp = reinterpret_cast<const bf16*>(x.data_ptr());
    if (mode == 0) P::fitq_linear(w, kind, xp, M, ldx, y.data_ptr<float>(), s, ws, ld);
    else if (mode == 1) P::fitq_linear(w, kind, xp, M, ldx, reinterpret_cast<bf16*>(y.data_ptr()), s, ws, ld);
    else P::fitq_linear_acc(w, kind, xp, M, ldx, y.data_ptr<float>(), s, ws, ld);
  } else {
    auto xp = x.data_ptr<float>();
    if (mode == 0) P::fitq_linear(w, kind, xp, M, ldx, y.data_ptr<float>(), s, ws, ld);
    else if (mode == 1) P::fitq_linear(w, kind, xp, M, ldx, reinterpret_cast<bf16*>(y.data_ptr()), s, ws, ld);
    else P::fitq_linear_acc(w, kind, xp, M, ldx, y.data_ptr<float>(), s, ws, ld);
  }
}
torch::Tensor linear(torch::Tensor st, torch::Tensor sr, torch::Tensor si, torch::Tensor so, int code, double unit,
                     int rot_out, torch::Tensor x, int mode, c10::optional<torch::Tensor> y0, int kind, bool use_ws,
                     int ld) {
  auto w = lin(st, sr, si, so, code, unit, rot_out);
  const int M = int(x.size(0)), L = ld ? ld : w.out;
  auto y = mode == 1 ? torch::zeros({M, L}, x.options().dtype(torch::kBFloat16))
                     : (y0 ? y0.value().clone() : torch::zeros({M, L}, x.options().dtype(torch::kFloat)));
  torch::Tensor ws;
  if (use_ws) ws = torch::empty({int64_t(P::fitq_ws_bytes(w, M)) + 256}, x.options().dtype(torch::kUInt8));
  call(w, x, mode, y, ld, kind, use_ws ? ws.data_ptr() : nullptr);
  return y;
}
double bench(torch::Tensor st, torch::Tensor sr, torch::Tensor si, torch::Tensor so, int code, double unit, int rot_out,
             torch::Tensor x, int mode, int kind, int iters) {
  auto w = lin(st, sr, si, so, code, unit, rot_out);
  const int M = int(x.size(0));
  auto y = torch::zeros({M, w.out}, x.options().dtype(mode == 1 ? torch::kBFloat16 : torch::kFloat));
  auto ws = torch::empty({int64_t(P::fitq_ws_bytes(w, M)) + 256}, x.options().dtype(torch::kUInt8));
  for (int i = 0; i < 3; ++i) call(w, x, mode, y, 0, kind, ws.data_ptr());
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, cur());
  for (int i = 0; i < iters; ++i) call(w, x, mode, y, 0, kind, ws.data_ptr());
  cudaEventRecord(b, cur());
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  return double(ms) / iters;
}
// fitq_linear_n over members (each: streams, s_row, sin, sout; one code / unit / rot_out), x [M, K_i] each, bf16 out
// [M, N_i] each; returns the outputs (empty list: not taken)
std::vector<torch::Tensor> linear_n(std::vector<torch::Tensor> st, std::vector<torch::Tensor> sr,
                                    std::vector<torch::Tensor> si, std::vector<torch::Tensor> so, int code, double unit,
                                    int rot_out, std::vector<torch::Tensor> x, int kind) {
  const int n = int(st.size()), M = int(x[0].size(0));
  std::vector<P::FitqLin> w(n);
  std::vector<const P::FitqLin*> wp(n);
  std::vector<torch::Tensor> y(n);
  P::FitqCall c[4];
  TORCH_CHECK(n >= 1 && n <= 4, "1 … 4 members");
  for (int i = 0; i < n; ++i) {
    w[i] = lin(st[i], sr[i], si[i], so[i], code, unit, rot_out), wp[i] = &w[i];
    y[i] = torch::zeros({M, w[i].out}, x[i].options().dtype(torch::kBFloat16));
  }
  for (int i = 0; i < n; ++i)
    c[i] = P::FitqCall{&w[i], reinterpret_cast<const bf16*>(x[i].data_ptr()), int(x[i].stride(0)),
                       reinterpret_cast<bf16*>(y[i].data_ptr()), 0};
  auto ws = torch::empty({int64_t(P::fitq_ws_bytes_n(wp.data(), n, M)) + 256}, x[0].options().dtype(torch::kUInt8));
  if (!P::fitq_linear_n(c, n, kind, M, cur(), ws.data_ptr())) return {};
  return y;
}
// ms an iteration of a timed loop over G groups of n members (st … so: G·n entries, group g = entries g·n … g·n + n − 1;
// one code / unit / rot_out): iteration i runs group i % G — as one fitq_linear_n call (use_n) or its members'
// fitq_linear calls in turn (bf16 out, each its own y) — so with G · group bytes ≫ L2 every call reads its weights
// from DRAM (as in the engine: a step reads each matrix once)
double bench_n(std::vector<torch::Tensor> st, std::vector<torch::Tensor> sr, std::vector<torch::Tensor> si,
               std::vector<torch::Tensor> so, int n, int code, double unit, int rot_out, torch::Tensor x, bool use_n,
               int kind, int iters) {
  const int E = int(st.size()), G = E / n, M = int(x.size(0));
  TORCH_CHECK(G * n == E && n >= 1 && n <= 4, "groups");
  std::vector<P::FitqLin> w(E);
  std::vector<torch::Tensor> y(E);
  size_t wsb = 0;
  for (int i = 0; i < E; ++i) {
    w[i] = lin(st[i], sr[i], si[i], so[i], code, unit, rot_out);
    TORCH_CHECK(w[i].in == int(x.size(1)), "x width");
    y[i] = torch::zeros({M, w[i].out}, x.options().dtype(torch::kBFloat16));
  }
  for (int g = 0; g < G; ++g) {
    std::vector<const P::FitqLin*> wp;
    for (int j = 0; j < n; ++j) wp.push_back(&w[g * n + j]);
    wsb = std::max(wsb, P::fitq_ws_bytes_n(wp.data(), n, M));
  }
  auto ws = torch::empty({int64_t(wsb) + 256}, x.options().dtype(torch::kUInt8));
  auto xp = reinterpret_cast<const bf16*>(x.data_ptr());
  const int ldx = int(x.stride(0));
  auto s = cur();
  auto one = [&](int g) {
    if (use_n) {
      P::FitqCall c[4];
      for (int j = 0; j < n; ++j)
        c[j] = P::FitqCall{&w[g * n + j], xp, ldx, reinterpret_cast<bf16*>(y[g * n + j].data_ptr()), 0};
      TORCH_CHECK(P::fitq_linear_n(c, n, kind, M, s, ws.data_ptr()), "fitq_linear_n not taken");
    } else {
      for (int j = 0; j < n; ++j)
        P::fitq_linear(w[g * n + j], kind, xp, M, ldx, reinterpret_cast<bf16*>(y[g * n + j].data_ptr()), s,
                       ws.data_ptr(), 0);
    }
  };
  for (int i = 0; i < 2 * G; ++i) one(i % G);
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, s);
  for (int i = 0; i < iters; ++i) one(i % G);
  cudaEventRecord(b, s);
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  return double(ms) / iters;
}
// bench with the A8 prompt decode cache dropped before every call (each call decodes its linear again: the cold cost)
double bench_cold(torch::Tensor st, torch::Tensor sr, torch::Tensor si, torch::Tensor so, int code, double unit,
                  int rot_out, torch::Tensor x, int mode, int kind, int iters) {
  auto w = lin(st, sr, si, so, code, unit, rot_out);
  const int M = int(x.size(0));
  auto y = torch::zeros({M, w.out}, x.options().dtype(mode == 1 ? torch::kBFloat16 : torch::kFloat));
  auto ws = torch::empty({int64_t(P::fitq_ws_bytes(w, M)) + 256}, x.options().dtype(torch::kUInt8));
  for (int i = 0; i < 2; ++i) P::fitq_dcache_clear(), call(w, x, mode, y, 0, kind, ws.data_ptr());
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, cur());
  for (int i = 0; i < iters; ++i) P::fitq_dcache_clear(), call(w, x, mode, y, 0, kind, ws.data_ptr());
  cudaEventRecord(b, cur());
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  return double(ms) / iters;
}
torch::Tensor rotate(torch::Tensor st, torch::Tensor sr, torch::Tensor si, torch::Tensor so, int code, double unit,
                     int rot_out, torch::Tensor x) {
  auto w = lin(st, sr, si, so, code, unit, rot_out);
  auto xh = torch::empty({x.size(0), w.in}, x.options().dtype(torch::kHalf));
  if (x.scalar_type() == torch::kBFloat16)
    P::fitq_rotate(w, reinterpret_cast<const bf16*>(x.data_ptr()), int(x.size(0)), int(x.stride(0)),
                   reinterpret_cast<half*>(xh.data_ptr()), cur());
  else
    P::fitq_rotate(w, x.data_ptr<float>(), int(x.size(0)), int(x.stride(0)), reinterpret_cast<half*>(xh.data_ptr()), cur());
  return xh;
}
torch::Tensor reconstruct(torch::Tensor st, torch::Tensor sr, torch::Tensor si, torch::Tensor so, int code, double unit,
                          int rot_out) {
  auto w = lin(st, sr, si, so, code, unit, rot_out);
  auto q = torch::empty({w.in, w.out}, st.options().dtype(torch::kHalf));
  P::fitq_reconstruct(w, reinterpret_cast<half*>(q.data_ptr()), cur());
  return q;
}
std::vector<torch::Tensor> quant8(torch::Tensor st, torch::Tensor sr, torch::Tensor si, torch::Tensor so, int code,
                                  double unit, int rot_out, torch::Tensor x) {
  auto w = lin(st, sr, si, so, code, unit, rot_out);
  const int M = int(x.size(0));
  auto a = torch::empty({M, w.in}, x.options().dtype(torch::kInt8));
  auto sc = torch::empty({M, w.in / 128}, x.options().dtype(torch::kFloat));
  auto S = torch::empty({M}, x.options().dtype(torch::kFloat));
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "bf16 x");
  P::fitq_quant8(w, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)), a.data_ptr<int8_t>(),
                 sc.data_ptr<float>(), S.data_ptr<float>(), cur());
  return {a, sc, S};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("linear", &linear);
  m.def("bench", &bench);
  m.def("bench_cold", &bench_cold);
  m.def("rotate", &rotate);
  m.def("reconstruct", &reconstruct);
  m.def("quant8", &quant8);
  m.def("set_model", [](bool pdl, bool a8) { PLUS_NS::fitqd_set_model(pdl, a8); });
  m.def("force", [](int k) { PLUS_NS::fitq_test_force(k); });
  m.def("set_dk", [](bool on) { PLUS_NS::fitqd_set_dk(on); });
  m.def("test_dk", [](int pf, int pfa) { PLUS_NS::fitq_test_dk(pf, pfa); });
  m.def("dcache", [](int64_t bytes) { PLUS_NS::fitq_dcache_init(size_t(bytes), cur()); });
  m.def("dcache_clear", [] { PLUS_NS::fitq_dcache_clear(); });
  m.def("linear_n", &linear_n);
  m.def("bench_n", &bench_n);
  m.def("init", [] { PLUS_NS::fitq_init(); });
}
