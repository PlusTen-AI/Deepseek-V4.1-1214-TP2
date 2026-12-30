// Test binding for the format GEMM library (src/kernels/gemm, gemm.h; built by tests/bind/gemmlib_inst.cu): make from
// host bytes, the activation quantization, a call (dec / prefill kind, ≤ 3 weights on one activation, any epilogue),
// the path a call takes, the model switches, a P900 pick forced (tools/tune.py), and ms per call (CUDA events around
// back-to-back calls; cold: rotating over weight copies that exceed L2 several times).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

#include "core/tune.h"
#include "kernels/gemm/gemm.h"

namespace PLUS_NS {
extern GemmModel g_test_model;
#ifdef PLUS_GEMM_API_NV4PF2
double gemm_test_mma_peak(int mode, int iters);  // gemmlib_inst.cu: the mxf4nvf4 MMA rate on registers (TFLOPS)
#endif
#ifdef PLUS_GEMM_API_E8WS
void gemm_test_e8ws_gm(int gm, int all);  // gemmlib_inst.cu: P1030's raster group (0: the rule), shapes its rule refuses
#endif
}

namespace {
using namespace PLUS_NS;
std::vector<GemmLin> g_lin;
GemmWs g_ws;

GemmWs& ws() {
  if (!g_ws.q) g_ws = gemm_ws_alloc(8192, 16384, 8192, size_t(256) << 20);  // (e8b split partials)
  return g_ws;
}
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// w uint8 [n, k] (cpu, e4m3 bytes); s: mxfp8_a8 one uint8 [n, k/32], fp8b / e8b one fp32 [cdiv(part,128), k/128] a part
int make(int fmt, torch::Tensor w, std::vector<torch::Tensor> s, std::vector<int64_t> parts, int glu, int split) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kUInt8 && w.dim() == 2);
  w = w.contiguous();
  std::vector<const void*> sp;
  for (auto& t : s) {
    TORCH_CHECK(t.device().is_cpu());
    t = t.contiguous();
    sp.push_back(t.data_ptr());
  }
  std::vector<int> pp(parts.begin(), parts.end());
  g_lin.push_back(gemm_make(fmt, int(w.size(0)), int(w.size(1)), w.data_ptr<uint8_t>(), sp, pp, glu, split));
  return int(g_lin.size()) - 1;
}
void release(int h) { gemm_free(g_lin.at(h)); }
std::vector<int64_t> info(int h) {
  const auto& L = g_lin.at(h);
  return {L.fmt, L.n, L.k, L.npad, L.split, L.glu};
}
std::string path(int kind, int h, int M, int epi) { return gemm_path(kind, g_lin.at(h), M, epi); }
// e8b schedule switches by name (P1022 e8_rast, P1024 e8_ilv, P1027 e8_mid16): the model's choice of the library's
// same-bit forms
void set_e8(const std::string& name, bool on) {
  GemmModel& m = g_test_model;
  if (name == "rast") m.e8_rast = on;
  else if (name == "ilv") m.e8_ilv = on;
#ifdef PLUS_GEMM_API_E8MID16
  else if (name == "mid16") m.e8_mid16 = on;
#endif
#ifdef PLUS_GEMM_API_E8WS
  else if (name == "ws") m.e8_ws = on;  // P1030
#endif
  else TORCH_CHECK(false, "set_e8: rast | ilv | mid16 | ws");
}
#ifdef PLUS_GEMM_API_E8WS
// P1030's timing knockouts (1 no MMA, 2 no copies, 4 no store; 0 none) and raster group (0: the rule) — tests only
void set_e8_ws(int ko, int gm, int all) { g_test_model.e8_ws_ko = ko, gemm_test_e8ws_gm(gm, all); }
#endif
void set_model(double glu_limit, bool gluq_dec, bool pf_mx2, bool pf_fb, bool pf_fb2) {
  GemmModel& m = g_test_model;
  m.glu_limit = float(glu_limit), m.gluq_dec = gluq_dec, m.pf_mx2 = pf_mx2, m.pf_fb = pf_fb, m.pf_fb2 = pf_fb2;
}

#ifdef PLUS_GEMM_API_PFMX4  // (a base library without it: lib_check builds this binding there too)
// P2941: the mxfp8_a8 prefill rule's switch (the form itself: test_pf_cfg 6)
void set_pf_mx4(bool on) { g_test_model.pf_mx4 = on; }
#endif
#ifdef PLUS_GEMM_API_PFMXW
// P1065: the mxfp8_a8 prefill rule's switch (the forms themselves: test_pf_cfg 7 / 17)
void set_pf_mxw(bool on) { g_test_model.pf_mxw = on; }
#endif

#ifdef PLUS_GEMM_API_MXBC  // (a base library without it: lib_check builds this binding there too)
// Mistral 5: mxfp8_a8 activations by ActMxBc, kEpiRelu2's clamp (0: off)
void set_mx(bool mx_bc, double relu2_c) { g_test_model.mx_bc = mx_bc, g_test_model.relu2_c = float(relu2_c); }
// gemm_mx8_from_bf16 (host): w int16 [n, k] (bf16 bits, cpu), qs fp32 [n, k/32] (cpu) → (q uint8 [n, k], e uint8 [n, k/32])
std::vector<torch::Tensor> mx8_from_bf16(torch::Tensor w, torch::Tensor qs) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kInt16 && w.dim() == 2 && qs.dtype() == torch::kFloat32);
  w = w.contiguous(), qs = qs.contiguous();
  const int n = int(w.size(0)), k = int(w.size(1));
  auto q = torch::empty({n, k}, torch::kUInt8), e = torch::empty({n, k / 32}, torch::kUInt8);
  gemm_mx8_from_bf16(reinterpret_cast<const uint16_t*>(w.data_ptr()), qs.data_ptr<float>(), n, k, q.data_ptr<uint8_t>(),
                     e.data_ptr<uint8_t>());
  return {q, e};
}
#endif

// (q uint8 [M, k], qs: fp8b fp32 [M, k/128], mxfp8_a8 uint8 [M, k/32], e8b uint8 [M, k/128])
std::vector<torch::Tensor> act_quant(torch::Tensor x, int fmt) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2);
  x = x.contiguous();
  const int M = int(x.size(0)), k = int(x.size(1));
  auto q = torch::empty({M, k}, x.options().dtype(torch::kUInt8));
  auto qs = fmt == kGemmFp8b     ? torch::empty({M, k / 128}, x.options().dtype(torch::kFloat32))
            : fmt == kGemmFp8e8 ? torch::empty({M, k / 128}, x.options().dtype(torch::kUInt8))
                                : torch::empty({M, k / 32}, x.options().dtype(torch::kUInt8));
  gemm_act_quant(fmt, reinterpret_cast<const bf16*>(x.data_ptr()), k, M, k, q.data_ptr<uint8_t>(), k, qs.data_ptr(),
                 cur());
  return {q, qs};
}

struct Call {
  std::vector<GemmOut> outs;
  std::vector<torch::Tensor> keep;  // outputs: y per weight; kEpiGluQ: q, qs
  GemmAct a;
};
// outputs per weight: kEpiF32 fp32 [M, n]; kEpiBf16 / kEpiAdd bf16 [M, n]; kEpiGlu bf16 [M, n/2]; kEpiGluQ q, qs (as
// act_quant's); kEpiRelu2Q uint8 [M, ld] rows [q n | qs n / 32 | pad]; q / qs given: the activation already quantized
// (rows q.size(1) bytes apart)
Call build(const std::vector<int64_t>& hs, const std::vector<int64_t>& epis, torch::Tensor x,
           c10::optional<torch::Tensor> q, c10::optional<torch::Tensor> qs, c10::optional<torch::Tensor> e, int M,
           const std::vector<GemmLin>* lins = nullptr, int lde = -1) {
  Call c;
  auto opt = x.options();
  for (size_t i = 0; i < hs.size(); i++) {
    const GemmLin& L = lins ? (*lins)[i] : g_lin.at(hs[i]);
    GemmOut o;
    o.L = &L, o.epi = int(epis[i]);
#ifdef PLUS_GEMM_API_PFMXW
    if (o.epi == kEpiRelu2Q) {  // (P1065) a row [q n bytes | qs n / 32] in one buffer, rows 16-B aligned
      const int ld = (L.n + L.n / 32 + 15) / 16 * 16;
      auto tb = torch::empty({M, ld}, opt.dtype(torch::kUInt8));
      o.q = tb.data_ptr<uint8_t>(), o.qs = o.q + L.n, o.ldq = ld;
      c.keep.push_back(tb);
      c.outs.push_back(o);
      continue;
    }
#endif
    if (o.epi == kEpiGluQ) {
      const int d = L.n / 2;
      auto tq = torch::empty({M, d}, opt.dtype(torch::kUInt8));
      auto ts = L.fmt == kGemmFp8b ? torch::empty({M, d / 128}, opt.dtype(torch::kFloat32))
                                   : torch::empty({M, d / 32}, opt.dtype(torch::kUInt8));
      o.q = tq.data_ptr<uint8_t>(), o.qs = ts.data_ptr(), o.ldq = d;
      c.keep.push_back(tq), c.keep.push_back(ts);
    } else {
      const int64_t w = o.epi == kEpiGlu ? L.n / 2 : L.n;
      auto ty = torch::empty({M, w}, opt.dtype(o.epi == kEpiF32 ? torch::kFloat32 : torch::kBFloat16));
      o.y = ty.data_ptr(), o.ldy = int(w);
      c.keep.push_back(ty);
      if (o.epi == kEpiAdd) {
        TORCH_CHECK(e.has_value());
        o.e = reinterpret_cast<const bf16*>(e->data_ptr()), o.lde = lde >= 0 ? lde : int(e->size(1));
      }
    }
    c.outs.push_back(o);
  }
  c.a.x = reinterpret_cast<const bf16*>(x.data_ptr()), c.a.ldx = int(x.size(1));
  if (q.has_value()) c.a.q = q->data_ptr<uint8_t>(), c.a.qs = qs->data_ptr(), c.a.ldq = int(q->size(1));
  return c;
}

// every output byte 0xFF before the call (a row or tile the call misses shows)
// lde: kEpiAdd's row stride of e (−1: e.size(1); 0: e's first row added to every row — a bias)
std::vector<torch::Tensor> run(int kind, std::vector<int64_t> hs, std::vector<int64_t> epis, torch::Tensor x, int M,
                               c10::optional<torch::Tensor> q, c10::optional<torch::Tensor> qs,
                               c10::optional<torch::Tensor> e, int lde) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  Call c = build(hs, epis, x, q, qs, e, M, nullptr, lde);
  for (auto& t : c.keep) C10_CUDA_CHECK(cudaMemsetAsync(t.data_ptr(), 0xFF, t.numel() * t.element_size(), cur()));
  gemm(kind, c.outs.data(), int(c.outs.size()), c.a, M, ws(), cur(), false);
  return c.keep;
}

// ms per call: `iters` back-to-back calls between two events (each waits at griddepcontrol.wait, the next one's weights
// stream under its tail); cold: weight copies rotated (≥ 256 MB); q / qs: an already quantized activation (as run());
// e / lde: kEpiAdd's operand (as run())
double bench(int kind, std::vector<int64_t> hs, std::vector<int64_t> epis, torch::Tensor x, int M, int iters, bool cold,
             c10::optional<torch::Tensor> q, c10::optional<torch::Tensor> qs, c10::optional<torch::Tensor> e, int lde) {
  auto st = cur();
  size_t bytes = 0;
  for (auto h : hs) bytes += size_t(g_lin.at(h).npad) * g_lin.at(h).k;
  const int nc = cold ? int(std::min<size_t>(64, std::max<size_t>(1, (256u << 20) / bytes + 1))) : 1;
  std::vector<std::vector<GemmLin>> cp(nc);
  for (int c = 0; c < nc; c++)
    for (auto h : hs) {
      GemmLin L = g_lin.at(h);
      if (c > 0) {
        const GemmLin& o = g_lin.at(h);
        const size_t wb = size_t(o.npad / 16) * (o.k / 32) * 512;
        const size_t sb = o.fmt == kGemmMxfp8A8 ? size_t(o.npad / 16) * (o.k / 32) * 16
                                                : size_t(o.npad / 16) * (o.k / 128) * (o.fmt == kGemmFp8e8 ? 1 : 4);
        C10_CUDA_CHECK(cudaMalloc(&L.w, wb));
        C10_CUDA_CHECK(cudaMalloc(&L.s, sb));
        C10_CUDA_CHECK(cudaMemcpy(L.w, o.w, wb, cudaMemcpyDeviceToDevice));
        C10_CUDA_CHECK(cudaMemcpy(L.s, o.s, sb, cudaMemcpyDeviceToDevice));
      }
      cp[c].push_back(L);
    }
  std::vector<Call> calls;
  for (int c = 0; c < nc; c++) calls.push_back(build(hs, epis, x, q, qs, e, M, &cp[c], lde));
  auto one = [&](int i) {
    Call& c = calls[i % nc];
    gemm(kind, c.outs.data(), int(c.outs.size()), c.a, M, ws(), st);
  };
  for (int i = 0; i < std::max(nc, 3); i++) one(i);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) one(i + 1);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  for (int c = 1; c < nc; c++)
    for (auto& L : cp[c]) cudaFree(L.w), cudaFree(L.s);
  return ms / iters;
}

#ifdef PLUS_GEMM_API_NV4  // (a base library without kGemmNv4A4: lib_check builds this binding there too)
// nv4: codes uint8 [n, k/2], ue4m3 scales uint8 [n, k/16] (cpu) → handle; α (gate, up), gs (rgs = fp32(1 / gs))
int make_nv4(torch::Tensor w, torch::Tensor s, double a0, double a1, double gs, int glu, int split) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kUInt8 && w.dim() == 2 && s.device().is_cpu() &&
              s.dtype() == torch::kUInt8 && s.dim() == 2 && s.size(0) == w.size(0) && s.size(1) * 8 == w.size(1));
  w = w.contiguous(), s = s.contiguous();
  const int n = int(w.size(0)), k = int(w.size(1)) * 2;
  GemmLin L = gemm_make(kGemmNv4A4, n, k, w.data_ptr<uint8_t>(), {s.data_ptr()}, {n}, glu, split);
  L.alpha[0] = float(a0), L.alpha[1] = float(a1), L.gs = float(gs), L.rgs = 1.0f / L.gs;
  g_lin.push_back(L);
  return int(g_lin.size()) - 1;
}
// nv4: this rank's `names` through gemm_upload (checkpoint folder, tensor table, rank of world) → handle
int upload_nv4(std::string dir, std::string table, int rank, int world, std::vector<std::string> names, int glu) {
  Weights W(dir, table, rank, world);
  g_lin.push_back(gemm_upload(W, names, glu));
  return int(g_lin.size()) - 1;
}
std::vector<double> nv4_info(int h) {
  const auto& L = g_lin.at(h);
  return {L.alpha[0], L.alpha[1], L.gs, L.rgs};
}
#ifdef PLUS_GEMM_API_NV4MUSE
// nv4: handle h's muse-inference hooks (GemmLin::os_div: the quantizer's os = gs / bs; glu_f32: SwiGLU on the fp32 halves)
void nv4_muse(int h, bool os_div, bool glu_f32) {
  auto& L = g_lin.at(h);
  L.os_div = os_div ? 1 : 0, L.glu_f32 = glu_f32 ? 1 : 0;
}
#endif
// nv4: x bf16 [M, k] (cuda) → (codes uint8 [M, k/2], scales uint8 [M, k/16]) with handle h's gs
std::vector<torch::Tensor> act_quant_nv4(torch::Tensor x, int h) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2);
  x = x.contiguous();
  const auto& L = g_lin.at(h);
  const int M = int(x.size(0)), k = int(x.size(1));
  TORCH_CHECK(k == L.k, "k");
  auto q = torch::empty({M, k / 2}, x.options().dtype(torch::kUInt8));
  auto qs = torch::empty({M, k / 16}, x.options().dtype(torch::kUInt8));
  gemm_act_quant_nv4(L, reinterpret_cast<const bf16*>(x.data_ptr()), k, M, q.data_ptr<uint8_t>(), k / 2,
                     qs.data_ptr<uint8_t>(), 0, cur());
  return {q, qs};
}
struct Nv4Call {
  GemmOut o;
  std::vector<torch::Tensor> keep;
  GemmAct a;
};
// one weight: kEpiBf16 / F32 / Add → y [M, n]; kEpiGlu → y [M, n/2]; kEpiGluQ → (q uint8 [M, n/4], qs uint8 [M, n/32])
// quantized for weight qnext; q / qs given: the activation already quantized (codes q.size(1) bytes a row)
Nv4Call nv4_build(int h, int epi, torch::Tensor x, c10::optional<torch::Tensor> q, c10::optional<torch::Tensor> qs,
                  c10::optional<torch::Tensor> e, int M, int qnext, const GemmLin* lin = nullptr) {
  Nv4Call c;
  const GemmLin& L = lin ? *lin : g_lin.at(h);
  auto opt = x.options();
  c.o.L = &L, c.o.epi = epi;
  if (epi == kEpiGluQ) {
    auto tq = torch::empty({M, L.n / 4}, opt.dtype(torch::kUInt8));
    auto ts = torch::empty({M, L.n / 32}, opt.dtype(torch::kUInt8));
    c.o.q = tq.data_ptr<uint8_t>(), c.o.qs = ts.data_ptr(), c.o.ldq = L.n / 4, c.o.qnext = &g_lin.at(qnext);
    c.keep = {tq, ts};
  } else {
    const int64_t w = epi == kEpiGlu ? L.n / 2 : L.n;
    auto ty = torch::empty({M, w}, opt.dtype(epi == kEpiF32 ? torch::kFloat32 : torch::kBFloat16));
    c.o.y = ty.data_ptr(), c.o.ldy = int(w);
    c.keep = {ty};
    if (epi == kEpiAdd) {
      TORCH_CHECK(e.has_value());
      c.o.e = reinterpret_cast<const bf16*>(e->data_ptr()), c.o.lde = int(e->size(1));
    }
  }
  c.a.x = reinterpret_cast<const bf16*>(x.data_ptr()), c.a.ldx = int(x.size(1));
  if (q.has_value()) c.a.q = q->data_ptr<uint8_t>(), c.a.qs = qs->data_ptr(), c.a.ldq = int(q->size(1));
  return c;
}
// every output byte 0xFF before the call
std::vector<torch::Tensor> run_nv4(int kind, int h, int epi, torch::Tensor x, int M, c10::optional<torch::Tensor> q,
                                   c10::optional<torch::Tensor> qs, c10::optional<torch::Tensor> e, int qnext) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  Nv4Call c = nv4_build(h, epi, x, q, qs, e, M, qnext);
  for (auto& t : c.keep) C10_CUDA_CHECK(cudaMemsetAsync(t.data_ptr(), 0xFF, t.numel() * t.element_size(), cur()));
  gemm(kind, c.o, c.a, M, ws(), cur(), false);
  return c.keep;
}
// ms per call as bench(): back-to-back calls between two events; cold: weight copies rotated (≥ 256 MB)
double bench_nv4(int kind, int h, int epi, torch::Tensor x, int M, int iters, bool cold, c10::optional<torch::Tensor> q,
                 c10::optional<torch::Tensor> qs, int qnext) {
  auto st = cur();
  const GemmLin& o = g_lin.at(h);
  const size_t wb = size_t(o.npad / 16) * (o.k / 64) * 512, sb = size_t(o.npad / 16) * (o.k / 64) * 64;
  const int nc = cold ? int(std::min<size_t>(64, std::max<size_t>(1, (256u << 20) / (wb + sb) + 1))) : 1;
  std::vector<GemmLin> cp(nc, o);
  for (int c = 1; c < nc; c++) {
    C10_CUDA_CHECK(cudaMalloc(&cp[c].w, wb));
    C10_CUDA_CHECK(cudaMalloc(&cp[c].s, sb));
    C10_CUDA_CHECK(cudaMemcpy(cp[c].w, o.w, wb, cudaMemcpyDeviceToDevice));
    C10_CUDA_CHECK(cudaMemcpy(cp[c].s, o.s, sb, cudaMemcpyDeviceToDevice));
  }
  std::vector<Nv4Call> calls;
  for (int c = 0; c < nc; c++) calls.push_back(nv4_build(h, epi, x, q, qs, c10::nullopt, M, qnext, &cp[c]));
  auto one = [&](int i) {
    Nv4Call& c = calls[i % nc];
    gemm(kind, c.o, c.a, M, ws(), st);
  };
  for (int i = 0; i < std::max(nc, 3); i++) one(i);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) one(i + 1);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  for (int c = 1; c < nc; c++) cudaFree(cp[c].w), cudaFree(cp[c].s);
  return ms / iters;
}
#endif
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make);
  m.def("release", &release);
  m.def("info", &info);
  m.def("path", &path);
  m.def("set_model", &set_model);
  m.def("set_e8", &set_e8);
#ifdef PLUS_GEMM_API_E8WS
  m.def("set_e8_ws", &set_e8_ws);
#endif
  m.def("act_quant", &act_quant);
  m.def("run", &run, py::arg("kind"), py::arg("hs"), py::arg("epis"), py::arg("x"), py::arg("M"),
        py::arg("q") = py::none(), py::arg("qs") = py::none(), py::arg("e") = py::none(), py::arg("lde") = -1);
  m.def("bench", &bench, py::arg("kind"), py::arg("hs"), py::arg("epis"), py::arg("x"), py::arg("M"), py::arg("iters"),
        py::arg("cold"), py::arg("q") = py::none(), py::arg("qs") = py::none(), py::arg("e") = py::none(),
        py::arg("lde") = -1);
  m.def("test_pf_cfg", &gemm_test_pf_cfg);
#ifdef PLUS_GEMM_API_PFMX4
  m.def("set_pf_mx4", &set_pf_mx4);
#ifdef PLUS_GEMM_API_PFMXW
  m.def("set_pf_mxw", &set_pf_mxw);
#endif
#endif
#ifdef PLUS_GEMM_API_MXBC
  m.def("set_mx", &set_mx);
  m.def("mx8_from_bf16", &mx8_from_bf16);
#endif
  m.def("tune_force", [](int fam, int v) { tune::g_force[fam] = v; });  // tools/tune.py (P900)
#ifdef PLUS_GEMM_API_NV4
  m.def("make_nv4", &make_nv4);
  m.def("upload_nv4", &upload_nv4);
  m.def("nv4_info", &nv4_info);
#ifdef PLUS_GEMM_API_NV4MUSE
  m.def("nv4_muse", &nv4_muse);
#endif
  m.def("act_quant_nv4", &act_quant_nv4);
  m.def("run_nv4", &run_nv4, py::arg("kind"), py::arg("h"), py::arg("epi"), py::arg("x"), py::arg("M"),
        py::arg("q") = py::none(), py::arg("qs") = py::none(), py::arg("e") = py::none(), py::arg("qnext") = -1);
  m.def("bench_nv4", &bench_nv4, py::arg("kind"), py::arg("h"), py::arg("epi"), py::arg("x"), py::arg("M"),
        py::arg("iters"), py::arg("cold"), py::arg("q") = py::none(), py::arg("qs") = py::none(), py::arg("qnext") = -1);
#endif
#ifdef PLUS_GEMM_API_NV4PF2
  m.def("test_nv4_pf", &gemm_test_nv4_pf);  // a prefill form for every nv4 call (−1: the rule); returns the previous
  m.def("set_nv4_pf2", [](bool on) { g_test_model.nv4_pf2 = on; });  // P2920's switch (the rule's input)
  m.def("mma_peak", &gemm_test_mma_peak);
#endif
#ifdef PLUS_GEMM_API_NV4DEC
  m.def("test_nv4_dec", &gemm_test_nv4_dec);  // every nv4 dec-kind call's path (−2 the rule, −1 the dec kernel, ≥ 0 a form)
  m.def("set_nv4_dec_pf", [](bool on) { g_test_model.nv4_dec_pf = on; });  // P2923's switch (the rule's input)
#endif
}
