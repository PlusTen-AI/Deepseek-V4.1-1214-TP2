// Test binding for the FITQ 2.0 dense linear library (kernels/fitq/fitq_dense.h; kernels: tests/bind/fitqd_k.cu), for
// engine/tests/test_fitqd.py: the calls by output mode (fp32 / bf16 / acc, a row stride), xh, q − c, the A8 operand,
// the switches (pdl, a8), the kernel forced, and a timed loop of one call (cudaEvent ms a call).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/fitq/fitq_dense.h"

namespace PLUS_NS {
void fitqd_set_model(bool pdl, bool a8);
void fitqd_set_pf8n(bool on);
void fitqd_set_dk(bool on);
void fitqd_set_dk64(bool on);
void fitqd_set_dkf(bool on, bool dk128);
void fitqd_set_dcs(bool on);
void fitqd_set_dsw(bool on);
void fitqd_set_a8_xr(bool on);
void fitqd_set_dws(bool on);
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 5
void fitqd_set_dc_min_in(int k);
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 6
void fitqd_set_dkw(bool on);
void fitqd_set_wseq(bool on);
void fitqd_set_gluw(bool on);
void fitqd_set_wt64(bool on, bool wcq);
void fitqd_set_whd(bool on);
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 7
void fitqd_set_a8d(bool on);
void fitqd_set_a8p(bool on);
void fitqd_set_tune(bool on);
void fitqd_tune_force(int fam, int v);
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 8
void fitqd_set_pf8(bool m, bool s);
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 11
void fitqd_set_pf_grp(bool grp9, bool g16, int pf_res);
void fitqd_set_dc_rows(int rows, int min_in);
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 12
void fitqd_set_ch1(bool ch1, bool q256);
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 3
void fitqd_swiglu(const float* g, const float* u, size_t n, bf16* out, cudaStream_t s);
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 4
void fitqd_relu2c(const bf16* x, int M, int n, bf16* y, float c, cudaStream_t s);
#endif
double fitqd_probe_seq(const std::vector<const void*>& ptrs, const std::vector<long>& bytes, int iters, cudaStream_t s);
double fitqd_probe_pat(const std::vector<const void*>& ptrs, long kb, int KT, int pb, int kpc, int tma, int iters,
                       cudaStream_t s);
}
namespace {
namespace P = PLUS_NS;
using P::bf16;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
bool g_lin_a8d = true;  // (P1440: the test linears' FitqLin::a8d — every one marked)
int g_lin_kcut = 0;     // (FitqLin::kcut of the test linears made after set_lin_kcut — test_fitq_kcut.py)
P::FitqLin lin(const torch::Tensor& st, const torch::Tensor& sr, const torch::Tensor& si, const torch::Tensor& so,
               int code, double unit, int rot_out) {
  TORCH_CHECK(st.is_cuda() && st.is_contiguous() && st.scalar_type() == torch::kInt32 && st.dim() == 3, "streams");
  TORCH_CHECK(sr.scalar_type() == torch::kFloat && si.scalar_type() == torch::kHalf, "s_row fp32, sin fp16");
  P::FitqLin w;
  w.in = int(st.size(0)) * 16, w.out = int(st.size(1)) * 16, w.code = code, w.rot_out = rot_out, w.unit = float(unit);
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 7
  w.a8d = g_lin_a8d;
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 14
  w.kcut = g_lin_kcut;
#endif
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
// [M, N_i] each (f32: fp32 out through FitqCall::yf); returns the outputs (empty list: not taken)
std::vector<torch::Tensor> linear_n(std::vector<torch::Tensor> st, std::vector<torch::Tensor> sr,
                                    std::vector<torch::Tensor> si, std::vector<torch::Tensor> so, int code, double unit,
                                    int rot_out, std::vector<torch::Tensor> x, int kind, bool f32,
                                    c10::optional<torch::Tensor> op) {
  const int n = int(st.size()), M = int(x[0].size(0));
  std::vector<P::FitqLin> w(n);
  std::vector<const P::FitqLin*> wp(n);
  std::vector<torch::Tensor> y(n);
  P::FitqCall c[4];
  TORCH_CHECK(n >= 1 && n <= 4, "1 … 4 members");
#ifndef PLUS_FITQ_SWITCHES
  TORCH_CHECK(!f32 && !op, "fp32 out / a given A8 operand: a newer library");
#endif
  for (int i = 0; i < n; ++i) {
    w[i] = lin(st[i], sr[i], si[i], so[i], code, unit, rot_out), wp[i] = &w[i];
    y[i] = torch::zeros({M, w[i].out}, x[i].options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
  }
  for (int i = 0; i < n; ++i) {
    c[i] = P::FitqCall{&w[i], reinterpret_cast<const bf16*>(x[i].data_ptr()), int(x[i].stride(0)),
                       f32 ? nullptr : reinterpret_cast<bf16*>(y[i].data_ptr()), 0};
#ifdef PLUS_FITQ_SWITCHES
    if (f32) c[i].yf = reinterpret_cast<float*>(y[i].data_ptr());
#endif
  }
  auto ws = torch::empty({int64_t(P::fitq_ws_bytes_n(wp.data(), n, M)) + 256}, x[0].options().dtype(torch::kUInt8));
#ifdef PLUS_FITQ_SWITCHES
  P::FitqOp8 o8{};
  if (op) o8 = P::FitqOp8{op->data_ptr(), int(op->stride(0))};  // (uint8 [M][row bytes]: the packed A8 operand)
  if (!P::fitq_linear_n(c, n, kind, M, cur(), ws.data_ptr(), op ? &o8 : nullptr)) return {};
#else
  if (!P::fitq_linear_n(c, n, kind, M, cur(), ws.data_ptr())) return {};
#endif
  return y;
}
#ifdef PLUS_FITQ_SWITCHES  // (a library newer than common-1.6.41)
// ms a call of one fitq_linear_n prompt chunk (kind 1) on a given packed A8 operand op (the engine's q ‖ k ‖ v ‖ gate
// and gate ‖ up after a boundary): members of one code, bf16 or fp32 (f32) out — the decode cache warm after the
// first calls
double bench_op(std::vector<torch::Tensor> st, std::vector<torch::Tensor> sr, std::vector<torch::Tensor> si,
                std::vector<torch::Tensor> so, int code, double unit, int rot_out, torch::Tensor x, bool f32,
                torch::Tensor op, int iters) {
  const int n = int(st.size()), M = int(x.size(0));
  std::vector<P::FitqLin> w(n);
  std::vector<const P::FitqLin*> wp(n);
  std::vector<torch::Tensor> y(n);
  P::FitqCall c[4];
  TORCH_CHECK(n >= 2 && n <= 4, "2 … 4 members");
  for (int i = 0; i < n; ++i) {
    w[i] = lin(st[i], sr[i], si[i], so[i], code, unit, rot_out), wp[i] = &w[i];
    y[i] = torch::zeros({M, w[i].out}, x.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
    c[i] = P::FitqCall{&w[i], reinterpret_cast<const bf16*>(x.data_ptr()), int(x.stride(0)),
                       f32 ? nullptr : reinterpret_cast<bf16*>(y[i].data_ptr()), 0};
    if (f32) c[i].yf = reinterpret_cast<float*>(y[i].data_ptr());
  }
  auto ws = torch::empty({int64_t(P::fitq_ws_bytes_n(wp.data(), n, M)) + 256}, x.options().dtype(torch::kUInt8));
  const P::FitqOp8 o8{op.data_ptr(), int(op.stride(0))};
  auto s = cur();
  for (int i = 0; i < 3; ++i) TORCH_CHECK(P::fitq_linear_n(c, n, 1, M, s, ws.data_ptr(), &o8), "not taken");
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, s);
  for (int i = 0; i < iters; ++i) P::fitq_linear_n(c, n, 1, M, s, ws.data_ptr(), &o8);
  cudaEventRecord(b, s);
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  return double(ms) / iters;
}
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 3
// P1412 (test_fitqd.py --glu): fitq_glu_n on a gate ‖ up pair (st … so: 2 entries, one code / unit / rot_out) and a
// given packed A8 operand op — y bf16 [M, out] (empty: not taken); iters > 0: ms a call instead (the decode cache warm
// after the first calls), y returned from the last
std::vector<torch::Tensor> glu(std::vector<torch::Tensor> st, std::vector<torch::Tensor> sr,
                               std::vector<torch::Tensor> si, std::vector<torch::Tensor> so, int code, double unit,
                               int rot_out, torch::Tensor x, torch::Tensor op, int iters) {
  TORCH_CHECK(st.size() == 2, "a gate ‖ up pair");
  const int M = int(x.size(0));
  P::FitqLin w[2];
  P::FitqCall c[2];
  for (int i = 0; i < 2; ++i) {
    w[i] = lin(st[i], sr[i], si[i], so[i], code, unit, rot_out);
    c[i] = P::FitqCall{&w[i], reinterpret_cast<const bf16*>(x.data_ptr()), int(x.stride(0)), nullptr, 0};
  }
  auto y = torch::zeros({M, w[0].out}, x.options().dtype(torch::kBFloat16));
  auto ws = torch::empty({int64_t(P::fitq_ws_bytes_glu(w[0], M)) + 256}, x.options().dtype(torch::kUInt8));
  const P::FitqOp8 o8{op.data_ptr(), int(op.stride(0))};
  auto s = cur();
  auto yp = reinterpret_cast<bf16*>(y.data_ptr());
  if (!P::fitq_glu_n(c, 1, M, yp, 0, s, ws.data_ptr(), &o8)) return {};
  if (iters <= 0) return {y};
  for (int i = 0; i < 2; ++i) P::fitq_glu_n(c, 1, M, yp, 0, s, ws.data_ptr(), &o8);
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, s);
  for (int i = 0; i < iters; ++i) P::fitq_glu_n(c, 1, M, yp, 0, s, ws.data_ptr(), &o8);
  cudaEventRecord(b, s);
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  return {y, torch::full({1}, double(ms) / iters, x.options().dtype(torch::kFloat64))};
}
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 6
// P1422 (test_fitqd_dec.py --wseq): fitq_glu_n on decode kinds — a gate ‖ up pair, x bf16 [M, K] → {y bf16 [M, out],
// g fp32 [M, out]} (empty: not taken)
std::vector<torch::Tensor> glu_dec(std::vector<torch::Tensor> st, std::vector<torch::Tensor> sr,
                                   std::vector<torch::Tensor> si, std::vector<torch::Tensor> so, int code, double unit,
                                   int rot_out, torch::Tensor x) {
  TORCH_CHECK(st.size() == 2, "a gate ‖ up pair");
  const int M = int(x.size(0));
  P::FitqLin w[2];
  P::FitqCall c[2];
  for (int i = 0; i < 2; ++i) {
    w[i] = lin(st[i], sr[i], si[i], so[i], code, unit, rot_out);
    c[i] = P::FitqCall{&w[i], reinterpret_cast<const bf16*>(x.data_ptr()), int(x.stride(0)), nullptr, 0};
  }
  auto y = torch::zeros({M, w[0].out}, x.options().dtype(torch::kBFloat16));
  auto g = torch::zeros({M, w[0].out}, x.options().dtype(torch::kFloat32));
  c[0].yf = reinterpret_cast<float*>(g.data_ptr());
  const P::FitqLin* wp[2] = {&w[0], &w[1]};
  auto ws = torch::empty({int64_t(P::fitq_ws_bytes_n(wp, 2, M)) + 256}, x.options().dtype(torch::kUInt8));
  if (!P::fitq_glu_n(c, 0, M, reinterpret_cast<bf16*>(y.data_ptr()), 0, cur(), ws.data_ptr())) return {};
  return {y, g};
}
#endif
// the reference SwiGLU (fitqd_k.cu: Glimmer's glue swiglu_f32 as it is) on fp32 g, u → bf16; iters > 0: ms a call too
std::vector<torch::Tensor> swiglu_ref(torch::Tensor g, torch::Tensor u, int iters) {
  TORCH_CHECK(g.scalar_type() == torch::kFloat && u.scalar_type() == torch::kFloat && g.is_contiguous() &&
              u.is_contiguous() && g.numel() == u.numel(), "fp32 g, u");
  auto o = torch::empty(g.sizes(), g.options().dtype(torch::kBFloat16));
  auto s = cur();
  auto run = [&] {
    P::fitqd_swiglu(g.data_ptr<float>(), u.data_ptr<float>(), size_t(g.numel()), reinterpret_cast<bf16*>(o.data_ptr()), s);
  };
  run();
  if (iters <= 0) return {o};
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, s);
  for (int i = 0; i < iters; ++i) run();
  cudaEventRecord(b, s);
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  return {o, torch::full({1}, double(ms) / iters, g.options().dtype(torch::kFloat64))};
}
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 4
template <class F>
double timed_loop(F&& f, int iters) {
  auto s = cur();
  for (int i = 0; i < 2; ++i) f();
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, s);
  for (int i = 0; i < iters; ++i) f();
  cudaEventRecord(b, s);
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  return double(ms) / iters;
}
// P1413 (test_fitqd.py --relu2c): fitq_linear_relu2c on one linear (kind 1, the operand made inside) — y bf16 [M, out]
// (empty: not taken); iters > 0: + ms a call (the decode cache warm after the first calls)
std::vector<torch::Tensor> relu2c(torch::Tensor st, torch::Tensor sr, torch::Tensor si, torch::Tensor so, int code,
                                  double unit, int rot_out, torch::Tensor x, double c, int iters,
                                  c10::optional<torch::Tensor> op) {
  auto w = lin(st, sr, si, so, code, unit, rot_out);
  const int M = int(x.size(0));
  auto y = torch::zeros({M, w.out}, x.options().dtype(torch::kBFloat16));
  auto ws = torch::empty({int64_t(P::fitq_ws_bytes(w, M)) + 256}, x.options().dtype(torch::kUInt8));
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 13
  P::FitqOp8 o8{};
  if (op) o8 = P::FitqOp8{op->data_ptr(), int(op->stride(0))};  // (P1445: a given packed A8 operand)
  auto run = [&] {
    return P::fitq_linear_relu2c(w, 1, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)),
                                 reinterpret_cast<bf16*>(y.data_ptr()), float(c), cur(), ws.data_ptr(), 0,
                                 op ? &o8 : nullptr);
  };
#else
  TORCH_CHECK(!op, "a given operand: a newer library");
  auto run = [&] {
    return P::fitq_linear_relu2c(w, 1, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)),
                                 reinterpret_cast<bf16*>(y.data_ptr()), float(c), cur(), ws.data_ptr());
  };
#endif
  if (!run()) return {};
  if (iters <= 0) return {y};
  const double ms = timed_loop(run, iters);
  return {y, torch::full({1}, ms, x.options().dtype(torch::kFloat64))};
}
// the reference relu2c (fitqd_k.cu: Flash's glue k_relu2c as it is) on a bf16 [M, n] → a new tensor; iters > 0: + ms
std::vector<torch::Tensor> relu2c_ref(torch::Tensor h, double c, int iters) {
  TORCH_CHECK(h.scalar_type() == torch::kBFloat16 && h.is_contiguous() && h.size(1) % 8 == 0, "bf16 [M, n % 8]");
  auto o = torch::empty_like(h);
  auto run = [&] {
    P::fitqd_relu2c(reinterpret_cast<const bf16*>(h.data_ptr()), int(h.size(0)), int(h.size(1)),
                    reinterpret_cast<bf16*>(o.data_ptr()), float(c), cur());
  };
  run();
  if (iters <= 0) return {o};
  const double ms = timed_loop(run, iters);
  return {o, torch::full({1}, ms, h.options().dtype(torch::kFloat64))};
}
#endif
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

#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 7
// P1441: y [M, N2] bf16 of the pair w1 → relu2c(c) → w2 by fitq_linear_a8o / a8i (one code / unit); empty: not taken
torch::Tensor a8pair(torch::Tensor st1, torch::Tensor sr1, torch::Tensor si1, torch::Tensor so1, torch::Tensor st2,
                     torch::Tensor sr2, torch::Tensor si2, torch::Tensor so2, int code, double unit, torch::Tensor x,
                     double c) {
  auto w1 = lin(st1, sr1, si1, so1, code, unit, 128), w2 = lin(st2, sr2, si2, so2, code, unit, 128);
  const int M = int(x.size(0));
  if (!P::fitq_a8p_takes(w1, w2, 0, M)) return torch::Tensor();
  const int ld = int((P::fitq_a8op_row_bytes(w2) + 15) / 16 * 16);
  auto op = torch::empty({M, ld}, x.options().dtype(torch::kUInt8));
  auto y = torch::zeros({M, w2.out}, x.options().dtype(torch::kBFloat16));
  auto ws1 = torch::empty({int64_t(P::fitq_ws_bytes(w1, M)) + 256}, x.options().dtype(torch::kUInt8));
  auto ws2 = torch::empty({int64_t(P::fitq_ws_bytes(w2, M)) + 256}, x.options().dtype(torch::kUInt8));
  P::fitq_linear_a8o(w1, w2, 0, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)), float(c),
                     op.data_ptr(), ld, cur(), ws1.data_ptr());
  P::fitq_linear_a8i(w2, w1, 0, op.data_ptr(), ld, M, reinterpret_cast<bf16*>(y.data_ptr()), 0, cur(), ws2.data_ptr());
  return y;
}
// ms an iteration over G pairs (lists of w1 / w2 tensors), pair i % G: the fused pair (fused) or w1's bf16 call, the
// relu2c pass and w2's call (the engine's three launches)
double bench_a8pair(std::vector<torch::Tensor> st1, std::vector<torch::Tensor> sr1, std::vector<torch::Tensor> si1,
                    std::vector<torch::Tensor> so1, std::vector<torch::Tensor> st2, std::vector<torch::Tensor> sr2,
                    std::vector<torch::Tensor> si2, std::vector<torch::Tensor> so2, int code, double unit,
                    torch::Tensor x, double c, bool fused, int iters) {
  const int G = int(st1.size()), M = int(x.size(0));
  std::vector<P::FitqLin> w1(G), w2(G);
  for (int i = 0; i < G; ++i)
    w1[i] = lin(st1[i], sr1[i], si1[i], so1[i], code, unit, 128), w2[i] = lin(st2[i], sr2[i], si2[i], so2[i], code, unit, 128);
  const int H = w1[0].out, ld = int((P::fitq_a8op_row_bytes(w2[0]) + 15) / 16 * 16);
  auto h = torch::empty({M, std::max(H * 2, ld)}, x.options().dtype(torch::kUInt8));
  auto y = torch::zeros({M, w2[0].out}, x.options().dtype(torch::kBFloat16));
  auto ws1 = torch::empty({int64_t(P::fitq_ws_bytes(w1[0], M)) + 256}, x.options().dtype(torch::kUInt8));
  auto ws2 = torch::empty({int64_t(P::fitq_ws_bytes(w2[0], M)) + 256}, x.options().dtype(torch::kUInt8));
  auto s = cur();
  auto xp = reinterpret_cast<const bf16*>(x.data_ptr());
  auto hp = reinterpret_cast<bf16*>(h.data_ptr());
  auto one = [&](int g) {
    if (fused) {
      P::fitq_linear_a8o(w1[g], w2[g], 0, xp, M, int(x.stride(0)), float(c), h.data_ptr(), ld, s, ws1.data_ptr());
      P::fitq_linear_a8i(w2[g], w1[g], 0, h.data_ptr(), ld, M, reinterpret_cast<bf16*>(y.data_ptr()), 0, s, ws2.data_ptr());
    } else {
      P::fitq_linear(w1[g], 0, xp, M, int(x.stride(0)), hp, s, ws1.data_ptr(), H);
      P::fitqd_relu2c(hp, M, H, hp, float(c), s);
      P::fitq_linear(w2[g], 0, hp, M, H, reinterpret_cast<bf16*>(y.data_ptr()), s, ws2.data_ptr(), 0);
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
#endif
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
#ifdef PLUS_FITQ_SWITCHES  // (the calls of a library newer than common-1.6.41)
  m.def("set_pf8n", [](bool on) { PLUS_NS::fitqd_set_pf8n(on); });
  m.def("bench_op", &bench_op);
  m.def("set_dk64", [](bool on) { PLUS_NS::fitqd_set_dk64(on); });
  m.def("set_dkf", [](bool on, bool dk128) { PLUS_NS::fitqd_set_dkf(on, dk128); });
  m.def("set_dcs", [](bool on) { PLUS_NS::fitqd_set_dcs(on); });
  m.def("set_dsw", [](bool on) { PLUS_NS::fitqd_set_dsw(on); });
  m.def("set_a8_xr", [](bool on) { PLUS_NS::fitqd_set_a8_xr(on); });
  m.def("set_dws", [](bool on) { PLUS_NS::fitqd_set_dws(on); });
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 5
  m.def("set_dc_min_in", [](int k) { PLUS_NS::fitqd_set_dc_min_in(k); });
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 6
  m.def("set_dkw", [](bool on) { PLUS_NS::fitqd_set_dkw(on); });  // (P1420)
  m.def("set_wseq", [](bool on) { PLUS_NS::fitqd_set_wseq(on); });  // (P1421)
  m.def("set_gluw", [](bool on) { PLUS_NS::fitqd_set_gluw(on); });  // (P1422)
  m.def("set_wt64", [](bool on, bool wcq) { PLUS_NS::fitqd_set_wt64(on, wcq); });  // (P1425 / P1426)
  m.def("set_whd", [](bool on) { PLUS_NS::fitqd_set_whd(on); });  // (P1430)
  m.def("glu_dec", &glu_dec);
  m.def("test_wcs", [](int pb) { PLUS_NS::fitq_test_wcs(pb); });
#if PLUS_FITQ_SWITCHES >= 15
  m.def("test_wt", [](int pieces, int vs) { PLUS_NS::fitq_test_wt(pieces, vs); });  // (G3)
#endif
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 7
  m.def("set_a8p", [](bool on) { PLUS_NS::fitqd_set_a8p(on); });  // (P1441)
  m.def("set_lin_a8d", [](bool on) { g_lin_a8d = on; });  // (the linears made after it: FitqLin::a8d)
  m.def("set_lin_kcut", [](int k) { g_lin_kcut = k; });   // (the linears made after it: FitqLin::kcut; older: no-op)
  m.def("a8pair", &a8pair);
  m.def("bench_a8pair", &bench_a8pair);
  m.def("set_a8d", [](bool on) { PLUS_NS::fitqd_set_a8d(on); });  // (P1440)
  m.def("test_a8d", [](int ct) { PLUS_NS::fitq_test_a8d(ct); });
  m.def("test_a8d_cfg", [](int pfa, int pre) { PLUS_NS::fitq_test_a8d_cfg(pfa, pre); });
  m.def("a8d_rule", [](int in, int out, int M) { return PLUS_NS::fitq_test_a8d_rule(in, out, M); });
  m.def("set_tune", [](bool on) { PLUS_NS::fitqd_set_tune(on); });
  m.def("tune_force", [](int fam, int v) { PLUS_NS::fitqd_tune_force(fam, v); });
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 9
  m.def("cta_cap", [](int c) { return PLUS_NS::fitq_cta_cap(c); });  // (fitq_cta_cap)
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 10
  m.def("stripe", [](int on) { return PLUS_NS::fitq_stripe(on); });  // (P1432)
  m.def("test_st", [](int form) { PLUS_NS::fitq_test_st(form); });
  m.def("st_info", [](int code, int M) {  // (regs, local bytes, dynamic smem, CTAs an SM alone, static smem)
    int o[5] = {};
    PLUS_NS::fitq_test_st_info(code, M, o);
    return std::vector<int>(o, o + 5);
  });
  m.def("dev_limits", [] {  // (this GPU's per-SM limits: regs, shared memory, reserved a block, threads, blocks, SMs)
    int d = 0;
    cudaGetDevice(&d);
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, d);
    return std::vector<int>{p.regsPerMultiprocessor, int(p.sharedMemPerMultiprocessor),
                            int(p.reservedSharedMemPerBlock), p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor,
                            p.multiProcessorCount};
  });
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 8
  m.def("set_pf8", [](bool m, bool s) { PLUS_NS::fitqd_set_pf8(m, s); });  // (P1427)
  m.def("test_r8", [](int v, int ko) { PLUS_NS::fitq_test_r8(v, ko); });
  m.def("r8prof", [] {
    unsigned long long o[8];
    PLUS_NS::fitq_test_r8prof(o);
    std::vector<int64_t> r(o, o + 8);
    return r;
  });
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 11
  // (FitqModel::grp9 / P1443 g16 / pf_res, P1442 dc_min_rows + dc_min_in)
  m.def("set_pf_grp", [](bool grp9, bool g16, int pf_res) { PLUS_NS::fitqd_set_pf_grp(grp9, g16, pf_res); });
  m.def("set_dc_rows", [](int rows, int min_in) { PLUS_NS::fitqd_set_dc_rows(rows, min_in); });
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 12
  m.def("set_ch1", [](bool ch1, bool q256) { PLUS_NS::fitqd_set_ch1(ch1, q256); });  // (P1444)
  m.def("test_q8", [](int q) { PLUS_NS::fitq_test_q8(q); });
#endif
  m.def("test_ws", [](int ko, int pfa) { PLUS_NS::fitq_test_ws(ko, pfa); });
  m.def("probe_seq", [](std::vector<torch::Tensor> st, int iters) {
    std::vector<const void*> p;
    std::vector<long> b;
    for (auto& t : st) p.push_back(t.data_ptr()), b.push_back(long(t.numel()) * t.element_size());
    return PLUS_NS::fitqd_probe_seq(p, b, iters, cur());
  });
  m.def("probe_pat", [](std::vector<torch::Tensor> st, int pb, int kpc, int tma, int iters) {
    std::vector<const void*> p;
    for (auto& t : st) p.push_back(t.data_ptr());
    const long kb = long(st[0].size(1)) * st[0].size(2) * 4;
    return PLUS_NS::fitqd_probe_pat(p, kb, int(st[0].size(0)), pb, kpc, tma, iters, cur());
  });
#endif
  m.def("test_dk", [](int pf, int pfa) { PLUS_NS::fitq_test_dk(pf, pfa); });
#ifdef PLUS_FITQ_SWITCHES
  m.def("test_ring", [](int n) { PLUS_NS::fitq_test_ring(n); });
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 3
  m.def("glu", &glu);
  m.def("swiglu_ref", &swiglu_ref);
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 4
  m.def("relu2c", &relu2c, py::arg("st"), py::arg("sr"), py::arg("si"), py::arg("so"), py::arg("code"), py::arg("unit"),
        py::arg("rot_out"), py::arg("x"), py::arg("c"), py::arg("iters"), py::arg("op") = py::none());
  m.def("relu2c_ref", &relu2c_ref);
#endif
#ifdef PLUS_FITQ_SWITCHES
  m.def("test_cfg", [](int mtb, int mb, int lv) { PLUS_NS::fitq_test_cfg(mtb, mb, lv); });
#endif
  m.def("dcache", [](int64_t bytes) { PLUS_NS::fitq_dcache_init(size_t(bytes), cur()); });
  m.def("dcache_clear", [] { PLUS_NS::fitq_dcache_clear(); });
  m.def("linear_n", &linear_n, py::arg("st"), py::arg("sr"), py::arg("si"), py::arg("so"), py::arg("code"),
        py::arg("unit"), py::arg("rot_out"), py::arg("x"), py::arg("kind"), py::arg("f32") = false,
        py::arg("op") = py::none());
  m.def("bench_n", &bench_n);
  m.def("init", [] { PLUS_NS::fitq_init(); });
}
