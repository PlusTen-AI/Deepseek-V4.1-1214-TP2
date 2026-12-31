// Binding for tools/tune.py (P900): the linear library (kernels/linear) from host bytes, a call as a model makes it —
// one Lin, a P114 pair (two, fp32 out), P671 / P670 parts (more, bf16 out) — with a family's pick forced
// (core/tune.h g_force), and ms per call (CUDA events around back-to-back calls rotating over weight copies). The format
// GEMM library is tune.py's through tests/bind/gemmlib.cpp.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "core/tune.h"
#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "model/patches.h"

namespace {
using namespace PLUS_NS;
std::vector<Lin> g_lin;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// w uint8 [n, row bytes] (cpu: bf16 or e4m3), s uint8 [n, k/32] (MXFP8) or empty; split 0: the shape's
int make(int fmt, torch::Tensor w, torch::Tensor s, int k, int split, int pack12) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kUInt8 && w.dim() == 2);
  w = w.contiguous(), s = s.contiguous();
  g_lin.push_back(lin_make(fmt, int(w.size(0)), k, w.data_ptr<uint8_t>(), s.numel() ? s.data_ptr<uint8_t>() : nullptr,
                           split, pack12));
  return int(g_lin.size()) - 1;
}
// w bf16 [n, k] (cpu) → its NVFP4 copy (lin_make_nvfp4)
int make_nvfp4(torch::Tensor w) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kBFloat16 && w.dim() == 2);
  w = w.contiguous();
  g_lin.push_back(lin_make_nvfp4(int(w.size(0)), int(w.size(1)), reinterpret_cast<const bf16*>(w.data_ptr())));
  return int(g_lin.size()) - 1;
}
#ifdef PLUS_LIN_NVFP4_ALL_M  // a linear whose NVFP4 Lins take every M (tests/test_lin_nvfp4.py)
// codes uint8 [n, k/2] and scales uint8 (e4m3) [n, k/16] (cpu, modelopt's stored form), g the global scale; split as
// lin_load_nvfp4's (1 = as before, 0 = from the shape)
int load_nvfp4(torch::Tensor codes, torch::Tensor scales, double g, int split) {
  TORCH_CHECK(codes.device().is_cpu() && codes.dtype() == torch::kUInt8 && codes.dim() == 2);
  TORCH_CHECK(scales.device().is_cpu() && scales.dtype() == torch::kUInt8 && scales.dim() == 2);
  codes = codes.contiguous(), scales = scales.contiguous();
  const int n = int(codes.size(0)), k = int(codes.size(1)) * 2;
  TORCH_CHECK(scales.size(0) == n && scales.size(1) * 16 == k);
  g_lin.push_back(lin_load_nvfp4(n, k, codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), float(g), split));
  return int(g_lin.size()) - 1;
}
// lin_upload of `names` (fused along N) from a checkpoint folder through a tensor table, as rank `rank` of `world`
int upload(const std::string& dir, const std::string& table, int rank, int world, std::vector<std::string> names) {
  Weights W(dir, table, rank, world);
  g_lin.push_back(lin_upload(W, names));
  return int(g_lin.size()) - 1;
}
#endif
#ifdef PLUS_LIN_MID  // P2924 lin_mid: its launch shapes for (Lin, M) and a forced one (tests/test_lin_nvfp4.py --mid)
std::vector<std::vector<int>> mid_cands(int h, int M, bool f32) { return lin_mid_cands(g_lin.at(h), M, f32); }
void mid_force(int c) { lin_mid_force(c); }
#endif
#ifdef PLUS_LIN_NV_MUSE  // NVFP4 forms 1 / 2 (tests/test_lin_nvfp4.py --muse): div → form 2 (c = e4m3 / scale)
void nv_muse(int h, double scale, bool div) { lin_nvfp4_muse(g_lin.at(h), float(scale), div); }
#endif
void free_lin(int h) { lin_free(g_lin.at(h)); }
void patch_set(const std::string& name, bool on) { patch::set(name, on); }
void p004_tile(int t) { lin_p004_tile(t); }
void p098_tile(int t) { lin_p098_tile(t); }  // tests: P098's tile forced (−1 = pick, 0 = Row, 1 = Small)
#ifdef PLUS_LIN_API_P781
void p781_test(int ko, int gm) { lin_p781_test(ko, gm); }
void p781_force(bool on) { lin_p781_force(on); }  // tests: P781's knockouts / persistence / raster
#endif
std::vector<int64_t> info(int h) {
  const Lin& L = g_lin.at(h);
  return {L.n, L.k, L.split, L.npad, L.w ? 1 : 0, L.pk ? 1 : 0};
}
void force(int fam, int v) { tune::g_force[fam] = v; }

void call(const std::vector<int64_t>& hs, const bf16* x, const std::vector<void*>& ys, int M, bool f32, cudaStream_t s) {
  const int n = int(hs.size());
  if (n == 1) {
    if (f32) lin_forward_f32(g_lin.at(hs[0]), x, static_cast<float*>(ys[0]), M, s);
    else lin_forward(g_lin.at(hs[0]), x, static_cast<bf16*>(ys[0]), M, s);
    return;
  }
#if __has_include("kernels/linear/p114_lin_pair.cuh")  // a linear with P114 / P671 (a tree whose linear.h has them)
  TORCH_CHECK(n <= 4);
  if (f32 && n == 2) {
    lin_forward_f32_pair(g_lin.at(hs[0]), g_lin.at(hs[1]), x, static_cast<float*>(ys[0]), static_cast<float*>(ys[1]), M, s);
    return;
  }
  TORCH_CHECK(!f32, "parts: bf16 outputs");
  const Lin* Ls[4];
  const bf16* xs[4];
  bf16* yb[4];
  for (int i = 0; i < n; i++) Ls[i] = &g_lin.at(hs[i]), xs[i] = x, yb[i] = static_cast<bf16*>(ys[i]);
  lin_forward_parts(Ls, xs, yb, n, M, s);
#else
  TORCH_CHECK(false, "this linear has one-Lin calls only");
#endif
}
std::vector<torch::Tensor> outs(const std::vector<int64_t>& hs, const torch::Tensor& x, int M, bool f32) {
  std::vector<torch::Tensor> y;
  for (auto h : hs) y.push_back(torch::empty({M, g_lin.at(h).n}, x.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16)));
  return y;
}
std::vector<void*> ptrs(std::vector<torch::Tensor>& y) {
  std::vector<void*> p;
  for (auto& t : y) p.push_back(t.data_ptr());
  return p;
}

// x bf16 [≥ M, k] (cuda); every output byte 0xFF before the call
std::vector<torch::Tensor> run(std::vector<int64_t> hs, torch::Tensor x, int M, bool f32) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  auto y = outs(hs, x, M, f32);
  for (auto& t : y) C10_CUDA_CHECK(cudaMemsetAsync(t.data_ptr(), 0xFF, t.numel() * t.element_size(), cur()));
  call(hs, reinterpret_cast<const bf16*>(x.data_ptr()), ptrs(y), M, f32, cur());
  return y;
}

// the INT8 copy at any M (lin_forward_q8 / _f32; a tree whose linear has it)
torch::Tensor run_q8(int64_t h, torch::Tensor x, int M, bool f32) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  auto y = outs({h}, x, M, f32)[0];
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
#if __has_include("kernels/linear/int8_copy.cuh")
  if (f32) lin_forward_q8_f32(g_lin.at(h), xp, y.data_ptr<float>(), M, cur());
  else lin_forward_q8(g_lin.at(h), xp, static_cast<bf16*>(y.data_ptr()), M, cur());
#else
  TORCH_CHECK(false, "this linear has no INT8 copy");
#endif
  return y;
}

// tests: the INT8 copy's prefill tile forced (lin_q8_tile: -1 = automatic; a tree whose linear has it)
void q8_tile(int t) {
#if __has_include("kernels/linear/int8_prefill.cuh")
  lin_q8_tile(t);
#else
  (void)t;
  TORCH_CHECK(false, "this linear has no INT8 prefill tiles");
#endif
}

// ms per call: `iters` back-to-back calls between two events, call i on weight copy group i % groups (cold weights
// when the groups exceed L2)
double bench(std::vector<std::vector<int64_t>> groups, torch::Tensor x, int M, bool f32, int iters) {
  auto st = cur();
  auto y = outs(groups.at(0), x, M, f32);
  const auto yp = ptrs(y);
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  const int ng = int(groups.size());
  for (int i = 0; i < std::max(ng, 3); i++) call(groups[i % ng], xp, yp, M, f32, st);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) call(groups[(i + 1) % ng], xp, yp, M, f32, st);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
#ifdef PLUS_LIN_ADD  // P776 lin12_add (tests/test_lin12lib.py): y = bf16(fp32(add) + x · Wᵀ) through lin_forward_add
bool add_takes(int64_t h, int M) { return lin_add_takes(g_lin.at(h), M); }
// add bf16 [≥ M, n] (cuda); every output byte 0xFF before the call
torch::Tensor run_add(int64_t h, torch::Tensor x, torch::Tensor add, int M) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  TORCH_CHECK(add.is_cuda() && add.dtype() == torch::kBFloat16 && add.is_contiguous() && add.size(1) == g_lin.at(h).n);
  auto y = outs({h}, x, M, false)[0];
  C10_CUDA_CHECK(cudaMemsetAsync(y.data_ptr(), 0xFF, y.numel() * y.element_size(), cur()));
  lin_forward_add(g_lin.at(h), reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<const bf16*>(add.data_ptr()),
                  static_cast<bf16*>(y.data_ptr()), M, cur());
  return y;
}
// ms per lin_forward_add call (bench's form: back-to-back calls between two events, weight copy i % copies)
double bench_add(std::vector<int64_t> hs, torch::Tensor x, torch::Tensor add, int M, int iters) {
  auto st = cur();
  auto y = outs({hs.at(0)}, x, M, false)[0];
  const bf16 *xp = reinterpret_cast<const bf16*>(x.data_ptr()), *ap = reinterpret_cast<const bf16*>(add.data_ptr());
  bf16* yp = static_cast<bf16*>(y.data_ptr());
  const int ng = int(hs.size());
  for (int i = 0; i < std::max(ng, 3); i++) lin_forward_add(g_lin.at(hs[i % ng]), xp, ap, yp, M, st);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) lin_forward_add(g_lin.at(hs[(i + 1) % ng]), xp, ap, yp, M, st);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
#endif
#ifdef PLUS_LIN_BIAS  // lin_forward_bias (tests/test_lin12lib.py): bias bf16 [n] or empty (none)
torch::Tensor run_bias(int64_t h, torch::Tensor x, torch::Tensor bias, int M) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  auto y = outs({h}, x, M, false)[0];
  C10_CUDA_CHECK(cudaMemsetAsync(y.data_ptr(), 0xFF, y.numel() * y.element_size(), cur()));
  lin_forward_bias(g_lin.at(h), reinterpret_cast<const bf16*>(x.data_ptr()),
                   bias.numel() ? reinterpret_cast<const bf16*>(bias.data_ptr()) : nullptr,
                   static_cast<bf16*>(y.data_ptr()), M, cur());
  return y;
}
double bench_bias(int64_t h, torch::Tensor x, torch::Tensor bias, int M, int iters) {
  auto st = cur();
  auto y = outs({h}, x, M, false)[0];
  const bf16 *xp = reinterpret_cast<const bf16*>(x.data_ptr()), *bp = reinterpret_cast<const bf16*>(bias.data_ptr());
  bf16* yp = static_cast<bf16*>(y.data_ptr());
  for (int i = 0; i < 3; i++) lin_forward_bias(g_lin.at(h), xp, bp, yp, M, st);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) lin_forward_bias(g_lin.at(h), xp, bp, yp, M, st);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
#endif
#ifdef PLUS_LIN_GLU  // P778 lin12_glu (tests/test_lin12lib.py): silu_mul(x · Gᵀ, x · Uᵀ) through lin_forward_glu
bool glu_takes(int64_t g, int64_t u, int M) { return lin_glu_takes(g_lin.at(g), g_lin.at(u), M); }
torch::Tensor run_glu(int64_t g, int64_t u, torch::Tensor x, int M) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  auto y = outs({g}, x, M, false)[0];
  C10_CUDA_CHECK(cudaMemsetAsync(y.data_ptr(), 0xFF, y.numel() * y.element_size(), cur()));
  lin_forward_glu(g_lin.at(g), g_lin.at(u), reinterpret_cast<const bf16*>(x.data_ptr()), static_cast<bf16*>(y.data_ptr()),
                  M, cur());
  return y;
}
// ms per lin_forward_glu call (bench's form)
double bench_glu(int64_t g, int64_t u, torch::Tensor x, int M, int iters) {
  auto st = cur();
  auto y = outs({g}, x, M, false)[0];
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  bf16* yp = static_cast<bf16*>(y.data_ptr());
  for (int i = 0; i < 3; i++) lin_forward_glu(g_lin.at(g), g_lin.at(u), xp, yp, M, st);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) lin_forward_glu(g_lin.at(g), g_lin.at(u), xp, yp, M, st);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
#endif
#ifdef PLUS_LIN_SIDE  // lin_forward_side (Mistral 5 Nano test_lin12.py --side): bf16 out; every output byte 0xFF first
torch::Tensor run_side(int64_t h, torch::Tensor x, int M) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  auto y = outs({h}, x, M, false)[0];
  C10_CUDA_CHECK(cudaMemsetAsync(y.data_ptr(), 0xFF, y.numel() * y.element_size(), cur()));
  lin_forward_side(g_lin.at(h), reinterpret_cast<const bf16*>(x.data_ptr()), static_cast<bf16*>(y.data_ptr()), M, cur());
  return y;
}
// ms per lin_forward_side call (bench's form: copy i % copies)
double bench_side(std::vector<int64_t> hs, torch::Tensor x, int M, int iters) {
  auto st = cur();
  auto y = outs({hs.at(0)}, x, M, false)[0];
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  bf16* yp = static_cast<bf16*>(y.data_ptr());
  const int ng = int(hs.size());
  for (int i = 0; i < std::max(ng, 3); i++) lin_forward_side(g_lin.at(hs[i % ng]), xp, yp, M, st);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) lin_forward_side(g_lin.at(hs[(i + 1) % ng]), xp, yp, M, st);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
#endif
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make);
  m.def("make_nvfp4", &make_nvfp4);
#ifdef PLUS_LIN_NVFP4_ALL_M
  m.def("load_nvfp4", &load_nvfp4);
  m.def("upload", &upload);
#endif
#ifdef PLUS_LIN_MID
  m.def("mid_cands", &mid_cands);
  m.def("mid_force", &mid_force);
#endif
#ifdef PLUS_LIN_NV_MUSE
  m.def("nv_muse", &nv_muse);
#endif
  m.def("free_lin", &free_lin);
  m.def("patch_set", &patch_set);
  m.def("p004_tile", &p004_tile);
  m.def("p098_tile", &p098_tile);
#ifdef PLUS_LIN_API_P781
  m.def("p781_test", &p781_test);
  m.def("p781_force", &p781_force);
#endif
  m.def("info", &info);
  m.def("force", &force);
  m.def("run", &run);
  m.def("run_q8", &run_q8);
  m.def("q8_tile", &q8_tile);
  m.def("bench", &bench);
#ifdef PLUS_LIN_SIDE
  m.def("run_side", &run_side);
  m.def("bench_side", &bench_side);
#endif
#ifdef PLUS_LIN_ADD
  m.def("add_takes", &add_takes);
  m.def("run_add", &run_add);
  m.def("bench_add", &bench_add);
#endif
#ifdef PLUS_LIN_BIAS
  m.def("run_bias", &run_bias);
  m.def("bench_bias", &bench_bias);
#endif
#ifdef PLUS_LIN_GLU
  m.def("glu_takes", &glu_takes);
  m.def("run_glu", &run_glu);
  m.def("bench_glu", &bench_glu);
#endif
}
