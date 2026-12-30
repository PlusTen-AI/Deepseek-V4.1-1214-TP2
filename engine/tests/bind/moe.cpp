// Test binding for kernels/moe (moe.h): layers in slots (e.g. EP rank 0 / 1, TP rank 0 / 1, the drafter's), each with
// its scratch, on one GPU — pack, route, plan, experts, combine, the test views — and the CPU reference
// (tests/cpu/moe_ref.h, ref_*) on CPU tensors (tests/test_moe.py only).
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")  // the reference rounds every product / sum where written (moe_ref.h)
#endif
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <tuple>
#include <vector>

#include "../cpu/moe_ref.h"
#include "core/log.h"
#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace ns = PLUS_NS;

namespace {
constexpr int kSlots = 8;
ns::MoeW g_w[kSlots];
ns::MoeScratch* g_s[kSlots] = {};
std::vector<torch::Tensor> g_keep[kSlots];
torch::Tensor g_raw[2];

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
const T* P(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
template <class T>
T* M(torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
void chk(const torch::Tensor& t) { TORCH_CHECK(t.is_contiguous() && t.is_cuda(), "tensor layout (CUDA, contiguous)"); }
void cpu(const torch::Tensor& t) { TORCH_CHECK(t.is_contiguous() && !t.is_cuda(), "tensor layout (CPU, contiguous)"); }
int sl(int s) {
  TORCH_CHECK(s >= 0 && s < kSlots, "slot");
  return s;
}
torch::TensorOptions opt(torch::ScalarType t) { return torch::TensorOptions().device(torch::kCUDA).dtype(t); }
torch::TensorOptions copt(torch::ScalarType t) { return torch::TensorOptions().dtype(t); }

// one expert's stored slices (int16 CUDA: w1 / w3 [320, ni/16, 8·k2u], w2 [ni/16, 320, 8·k2d]) → (gu, d) int32
std::vector<torch::Tensor> pack(int ni, torch::Tensor w1, torch::Tensor w3, torch::Tensor w2) {
  chk(w1), chk(w3), chk(w2);
  TORCH_CHECK(w1.dtype() == torch::kInt16 && w3.sizes() == w1.sizes() && w2.dtype() == torch::kInt16, "int16 slices");
  TORCH_CHECK(w1.dim() == 3 && w1.size(0) == ns::kMoeH / 16 && w1.size(1) == ni / 16 && w2.size(0) == ni / 16 &&
                  w2.size(1) == ns::kMoeH / 16 && w1.size(2) % 8 == 0 && w2.size(2) % 8 == 0, "slice shapes");
  const int k2u = int(w1.size(2) / 8), k2d = int(w2.size(2) / 8);
  TORCH_CHECK(ns::moe_k2_any(k2u) && ns::moe_k2_any(k2d), "widths");
  auto gu = torch::empty({int64_t(2 * ns::moe_q_words(ni, k2u))}, opt(torch::kInt32));
  auto d = torch::empty({int64_t(ns::moe_q_words(ni, k2d))}, opt(torch::kInt32));
  ns::moe_pack(ni, k2u, k2d, P<int16_t>(w1), P<int16_t>(w3), P<int16_t>(w2), M<uint32_t>(gu), M<uint32_t>(d), cur());
  return {gu, d};
}

// a layer in slot s: router bf16 [E, 5120], bias / bias_vl fp32 [E] (bias_vl empty: none), gu / d int32 (the local
// experts back to back), eu / ed int32 [ne, 2] (word offset, k2), suh1 / suh3 / svh2 fp16 [ne, 5120], svh1 / svh3 /
// suh2 fp16 [ne, ni]
void set_layer(int s, int E, int K, int split, int rank, torch::Tensor router, torch::Tensor bias, torch::Tensor bias_vl,
               torch::Tensor gu, torch::Tensor d, torch::Tensor eu, torch::Tensor ed, torch::Tensor suh1,
               torch::Tensor suh3, torch::Tensor svh1, torch::Tensor svh3, torch::Tensor suh2, torch::Tensor svh2) {
  sl(s);
  ns::MoeCfg c;
  c.E = E, c.K = K, c.split = split, c.rank = rank;
  TORCH_CHECK(ns::moe_cfg_ok(E, K), "E / K");
  g_keep[s] = {router, bias, bias_vl, gu, d, eu, ed, suh1, suh3, svh1, svh3, suh2, svh2};
  for (auto& t : g_keep[s])
    if (t.numel()) chk(t);
  TORCH_CHECK(eu.size(0) == c.ne() && ed.size(0) == c.ne() && svh1.size(1) == c.ni() && suh1.size(1) == ns::kMoeH,
              "local expert tables / vectors");
  ns::MoeW& W = g_w[s];
  W = ns::MoeW{};
  W.c = c;
  W.router = P<ns::bf16>(router), W.bias = P<float>(bias), W.bias_vl = bias_vl.numel() ? P<float>(bias_vl) : nullptr;
  W.gu = P<uint32_t>(gu), W.d = P<uint32_t>(d), W.eu = P<uint2>(eu), W.ed = P<uint2>(ed);
  W.suh1 = P<half>(suh1), W.suh3 = P<half>(suh3), W.svh1 = P<half>(svh1), W.svh3 = P<half>(svh3);
  W.suh2 = P<half>(suh2), W.svh2 = P<half>(svh2);
}
void scratch(int s, int max_rows) {
  sl(s);
  if (g_s[s]) ns::moe_scratch_free(g_s[s]);
  g_s[s] = ns::moe_scratch(g_w[s].c, max_rows);
}
size_t scratch_bytes(int s, int max_rows) { return ns::moe_scratch_bytes(g_w[sl(s)].c, max_rows); }

const uint8_t* img_ptr(const torch::Tensor& img) {
  if (!img.numel()) return nullptr;
  chk(img);
  TORCH_CHECK(img.dtype() == torch::kUInt8, "img uint8");
  return P<uint8_t>(img);
}
// y bf16 [T, 5120] → ids int32 [T, K], wts fp32 [T, K] (written into the given tensors: graph capture)
void route_into(int s, torch::Tensor y, torch::Tensor img, bool dec, torch::Tensor ids, torch::Tensor wts) {
  sl(s), chk(y), chk(ids), chk(wts);
  ns::moe_route(g_w[s], g_s[s], P<ns::bf16>(y), img_ptr(img), int(y.size(0)), dec, M<int>(ids), M<float>(wts), cur());
}
void plan_ids(int s, torch::Tensor ids, torch::Tensor wts, bool dec) {
  sl(s), chk(ids), chk(wts);
  ns::moe_plan_ids(g_w[s], g_s[s], P<int>(ids), P<float>(wts), int(ids.size(0)), dec, cur());
}
void experts(int s, torch::Tensor y, torch::Tensor ids, torch::Tensor wts, bool dec) {
  sl(s), chk(y), chk(ids), chk(wts);
  ns::moe_experts(g_w[s], g_s[s], P<ns::bf16>(y), P<int>(ids), P<float>(wts), int(y.size(0)), dec, cur());
}
// the official precision's prompt-chunk experts (moe.h q8 = kMoeQ8Fp8U)
void experts8(int s, torch::Tensor y, torch::Tensor ids, torch::Tensor wts) {
  sl(s), chk(y), chk(ids), chk(wts);
  ns::moe_experts(g_w[s], g_s[s], P<ns::bf16>(y), P<int>(ids), P<float>(wts), int(y.size(0)), false, cur(),
                  ns::kMoeQ8Fp8U);
}
// the scratch's xh / xd as bytes (the first n bytes: xh8 rows of kRX8, xd8 rows of ni + 128 under q8)
torch::Tensor scratch_bytes_view(const void* p, int64_t n) {
  auto o = torch::empty({n}, opt(torch::kUInt8));
  CUDA_CHECK(cudaMemcpyAsync(o.data_ptr(), p, n, cudaMemcpyDeviceToDevice, cur()));
  return o;
}
// out [T, 5120] fp32 / bf16 (its dtype says), add: empty or [T, 5120] fp32 / bf16
void combine_into(int s, torch::Tensor ids, torch::Tensor add, torch::Tensor out) {
  sl(s), chk(ids), chk(out);
  const bool of = out.dtype() == torch::kFloat32, af = add.numel() && add.dtype() == torch::kFloat32;
  if (add.numel()) chk(add);
  ns::moe_combine(g_w[s], g_s[s], P<int>(ids), int(ids.size(0)), add.numel() ? add.data_ptr() : nullptr, af,
                  ns::kMoeH, out.data_ptr(), of, ns::kMoeH, cur());
}
// P4944: experts + combine as one call (moe_experts_comb: the fold when it applies) — out / add as combine_into's
void experts_comb_into(int s, torch::Tensor y, torch::Tensor ids, torch::Tensor wts, bool dec, torch::Tensor add,
                       torch::Tensor out) {
  sl(s), chk(y), chk(ids), chk(wts), chk(out);
  const bool of = out.dtype() == torch::kFloat32, af = add.numel() && add.dtype() == torch::kFloat32;
  if (add.numel()) chk(add);
  ns::moe_experts_comb(g_w[s], g_s[s], P<ns::bf16>(y), P<int>(ids), P<float>(wts), int(y.size(0)), dec,
                       add.numel() ? add.data_ptr() : nullptr, af, ns::kMoeH, out.data_ptr(), of, ns::kMoeH, cur());
}
bool comb_folds(int s, int T, bool dec) { return ns::moe_comb_folds(g_w[sl(s)], T, dec); }
void forward_into(int s, torch::Tensor y, torch::Tensor img, bool dec, torch::Tensor out) {
  sl(s), chk(y), chk(out);
  ns::moe_forward(g_w[s], g_s[s], P<ns::bf16>(y), img_ptr(img), int(y.size(0)), dec, nullptr, false, ns::kMoeH,
                  out.data_ptr(), out.dtype() == torch::kFloat32, ns::kMoeH, cur());
}

// views (copies) of the last call
torch::Tensor logits(int s, int T) {
  sl(s);
  auto o = torch::empty({T, 2, g_w[s].c.E}, opt(torch::kFloat32));
  CUDA_CHECK(cudaMemcpyAsync(o.data_ptr(), ns::moe_logits(g_s[s]), o.numel() * 4, cudaMemcpyDeviceToDevice, cur()));
  return o;
}
std::vector<int> info(int s) {
  sl(s);
  int v[4];
  CUDA_CHECK(cudaStreamSynchronize(cur()));
  CUDA_CHECK(cudaMemcpy(v, ns::moe_info(g_s[s]), 16, cudaMemcpyDeviceToHost));
  return {v[0], v[1], v[2], v[3]};
}
torch::Tensor ints(const int* p, int64_t n) {
  auto o = torch::empty({n}, opt(torch::kInt32));
  CUDA_CHECK(cudaMemcpyAsync(o.data_ptr(), p, n * 4, cudaMemcpyDeviceToDevice, cur()));
  return o;
}
torch::Tensor members(int s, int n) { return ints(ns::moe_members(g_s[sl(s)]), n); }
torch::Tensor lid(int s, int P_) { return ints(ns::moe_lid(g_s[sl(s)]), P_); }
torch::Tensor items(int s, int n) { return ints(reinterpret_cast<const int*>(ns::moe_items(g_s[sl(s)])), 4 * int64_t(n)).view({n, 4}); }
torch::Tensor xd(int s, int n) {
  sl(s);
  auto o = torch::empty({n, g_w[s].c.ni()}, opt(torch::kFloat16));
  CUDA_CHECK(cudaMemcpyAsync(o.data_ptr(), ns::moe_xd(g_s[s]), o.numel() * 2, cudaMemcpyDeviceToDevice, cur()));
  return o;
}
torch::Tensor dq(int s, int P_) {
  sl(s);
  auto o = torch::empty({P_, ns::kMoeH}, opt(torch::kBFloat16));
  CUDA_CHECK(cudaMemcpyAsync(o.data_ptr(), ns::moe_dq(g_s[s]), o.numel() * 2, cudaMemcpyDeviceToDevice, cur()));
  return o;
}
// one packed matrix → W' fp16 (w1 / w3 [5120, ni], w2 [ni, 5120])
torch::Tensor wprime(torch::Tensor packed, int ni, int k2, bool down) {
  chk(packed);
  auto o = down ? torch::empty({ni, ns::kMoeH}, opt(torch::kFloat16)) : torch::empty({ns::kMoeH, ni}, opt(torch::kFloat16));
  ns::moe_wprime(P<uint32_t>(packed), ni, k2, down, M<half>(o), cur());
  return o;
}
void poison(int s) { ns::moe_scratch_poison(g_s[sl(s)], cur()); }
// raw probe: up [P, 2, ni], dn [P, 5120] fp32 (empty tensors: off)
void raw(torch::Tensor up, torch::Tensor dn) {
  g_raw[0] = up, g_raw[1] = dn;
  ns::moe_test_raw(up.numel() ? M<float>(g_raw[0]) : nullptr, dn.numel() ? M<float>(g_raw[1]) : nullptr);
}
void read_experts(int s, torch::Tensor le) {
  sl(s), chk(le);
  ns::moe_read_experts(g_w[s], P<int>(le), int(le.numel()), cur());
}

// ---- CPU reference (moe_ref.h) ------------------------------------------------------------------------------------
torch::Tensor ref_wprime(torch::Tensor tr) {  // int16 [Kt, Nt, 8 k2] → fp32 [16 Kt, 16 Nt]
  cpu(tr);
  const int Kt = int(tr.size(0)), Nt = int(tr.size(1)), k2 = int(tr.size(2) / 8);
  auto o = torch::empty({16 * Kt, 16 * Nt}, copt(torch::kFloat32));
  moeref::wprime(P<int16_t>(tr), Kt, Nt, k2, M<float>(o));
  return o;
}
torch::Tensor ref_logits(torch::Tensor y, torch::Tensor w) {  // bf16 [T, H], bf16 [E, H] → fp32 [T, 2, E]
  cpu(y), cpu(w);
  const int T = int(y.size(0)), E = int(w.size(0)), Hd = int(y.size(1));
  auto o = torch::empty({T, 2, E}, copt(torch::kFloat32));
  moeref::router_logits(P<uint16_t>(y), P<uint16_t>(w), T, E, Hd, M<float>(o));
  return o;
}
std::vector<torch::Tensor> ref_route(torch::Tensor lp, torch::Tensor bias, torch::Tensor bias_vl, torch::Tensor img,
                                     int K) {
  cpu(lp), cpu(bias);
  const int T = int(lp.size(0)), E = int(lp.size(2));
  auto ids = torch::empty({T, K}, copt(torch::kInt32));
  auto w = torch::empty({T, K}, copt(torch::kFloat32));
  moeref::route(P<float>(lp), P<float>(bias), bias_vl.numel() ? P<float>(bias_vl) : nullptr,
                img.numel() ? P<uint8_t>(img) : nullptr, T, E, K, M<int>(ids), M<float>(w));
  return {ids, w};
}
torch::Tensor ref_rotate(torch::Tensor x, torch::Tensor suh) {  // fp32 [M, n] (bf16 values), fp32 [M, n] → fp32
  cpu(x), cpu(suh);
  const int Mr = int(x.size(0)), n = int(x.size(1));
  auto o = torch::empty({Mr, n}, copt(torch::kFloat32));
  for (int i = 0; i < Mr; ++i) moeref::rotate128(P<float>(x) + size_t(i) * n, P<float>(suh) + size_t(i) * n, n, M<float>(o) + size_t(i) * n);
  return o;
}
// raw [M, 2, ni] fp32, sv1 / sv3 / su2 [M, ni] fp32, w [M] → xd [M, ni] fp32 (fp16 values)
torch::Tensor ref_up_epi(torch::Tensor raw_, torch::Tensor sv1, torch::Tensor sv3, torch::Tensor su2, torch::Tensor w) {
  cpu(raw_), cpu(sv1), cpu(sv3), cpu(su2), cpu(w);
  const int Mr = int(raw_.size(0)), ni = int(raw_.size(2));
  auto o = torch::empty({Mr, ni}, copt(torch::kFloat32));
  for (int i = 0; i < Mr; ++i)
    for (int b = 0; b < ni; b += 128) {
      const float* r = P<float>(raw_) + size_t(i) * 2 * ni;
      moeref::up_epilogue(r + b, r + ni + b, P<float>(sv1) + size_t(i) * ni + b, P<float>(sv3) + size_t(i) * ni + b,
                          P<float>(su2) + size_t(i) * ni + b, P<float>(w)[i], M<float>(o) + size_t(i) * ni + b);
    }
  return o;
}
// raw [M, 5120] fp32, sv2 [M, 5120] fp32 → d [M, 5120] fp32 (bf16 values)
torch::Tensor ref_dn_epi(torch::Tensor raw_, torch::Tensor sv2) {
  cpu(raw_), cpu(sv2);
  const int Mr = int(raw_.size(0)), n = int(raw_.size(1));
  auto o = torch::empty({Mr, n}, copt(torch::kFloat32));
  for (int i = 0; i < Mr; ++i)
    for (int b = 0; b < n; b += 128)
      moeref::dn_epilogue(P<float>(raw_) + size_t(i) * n + b, P<float>(sv2) + size_t(i) * n + b, M<float>(o) + size_t(i) * n + b);
  return o;
}
// dq [T·K, 5120] fp32 (by pair), ids [T, K] int32, add empty / [T, 5120] fp32 → [T, 5120] fp32
torch::Tensor ref_combine(torch::Tensor dq_, torch::Tensor ids, int e0, int ne, torch::Tensor add) {
  cpu(dq_), cpu(ids);
  const int T = int(ids.size(0)), K = int(ids.size(1)), n = int(dq_.size(1));
  auto o = torch::empty({T, n}, copt(torch::kFloat32));
  for (int t = 0; t < T; ++t) {
    const float* dp[16];
    for (int k = 0; k < K; ++k) dp[k] = P<float>(dq_) + (size_t(t) * K + k) * n;
    moeref::combine(P<int>(ids) + size_t(t) * K, K, e0, ne, dp, add.numel() ? P<float>(add) + size_t(t) * n : nullptr,
                    n, M<float>(o) + size_t(t) * n);
  }
  return o;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack", &pack);
  m.def("set_layer", &set_layer);
  m.def("scratch", &scratch);
  m.def("scratch_bytes", &scratch_bytes);
  m.def("route_into", &route_into);
  m.def("plan_ids", &plan_ids);
  m.def("experts", &experts);
  m.def("combine_into", &combine_into);
  m.def("experts_comb_into", &experts_comb_into);
  m.def("comb_folds", &comb_folds);
  m.def("forward_into", &forward_into);
  m.def("logits", &logits);
  m.def("info", &info);
  m.def("members", &members);
  m.def("lid", &lid);
  m.def("items", &items);
  m.def("xd", &xd);
  m.def("dq", &dq);
  m.def("wprime", &wprime);
  m.def("poison", &poison);
  m.def("raw", &raw);
  m.def("read_experts", &read_experts);
  m.def("ref_wprime", &ref_wprime);
  m.def("ref_logits", &ref_logits);
  m.def("ref_route", &ref_route);
  m.def("ref_rotate", &ref_rotate);
  m.def("ref_up_epi", &ref_up_epi);
  m.def("ref_dn_epi", &ref_dn_epi);
  m.def("ref_combine", &ref_combine);
  m.def("experts8", &experts8);
  m.def("xh_bytes", [](int s, int64_t n) { return scratch_bytes_view(ns::moe_xh(g_s[sl(s)]), n); });
  m.def("xd_bytes", [](int s, int64_t n) { return scratch_bytes_view(ns::moe_xd(g_s[sl(s)]), n); });
  m.def("patch", [](const std::string& name, bool on) { ns::patch::set(name, on); });
  m.def("stages", [](int mask) { ns::moe_test_stages(mask); });
  m.def("ko", [](int ko, int qmin) { ns::moe_test_ko(ko, qmin); });
  m.def("route_mask", [](int mask, int r2min) { ns::moe_test_route(mask, r2min); });
  m.def("read_pattern", [](int s, int T, bool up) { ns::moe_read_pattern(g_w[sl(s)], g_s[s], T, up, cur()); });
  m.def("ko_pf", [](int up, int dn) { ns::moe_test_ko_pf(up, dn); });
  m.def("xh_ext", [](torch::Tensor t, int64_t rows) {  // P4970 tests: an empty tensor = the dq region again
    if (t.numel()) chk(t);
    ns::moe_test_xh(t.numel() ? t.data_ptr() : nullptr, long(rows));
  });
  m.def("q_words", [](int ni, int k2) { return ns::moe_q_words(ni, k2); });
}
