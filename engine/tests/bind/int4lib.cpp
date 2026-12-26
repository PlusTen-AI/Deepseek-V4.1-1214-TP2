// Binding for tests/test_int4lib.py: the INT4 g128 W4A8 library (kernels/expert/fmt_int4_a8.cuh experts at Hy4.1-flash's
// TP2 rank shape, kernels/gemm/gemm_i4.cuh dense form) and the UE8M0 load re-rounding (kernels/gemm/gemm_e8rq.h) —
// the calls in tests/bind/int4lib_k.cu on torch tensors (cuda, contiguous; the host re-rounding on cpu tensors).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "core/common.h"

namespace PLUS_NS {
int i4t_shape(int what);
void i4t_pack_experts(int E, const uint8_t* gw, const uint16_t* gs, const uint8_t* uw, const uint16_t* us,
                      const uint8_t* dw, const uint16_t* ds, uint8_t* dst, cudaStream_t s);
void i4t_act(const void* x, bool f32, int ldx, int M, int K, uint8_t* q, int ldq, float* sc, cudaStream_t s);
void i4t_rcp(const float* x, float* y, int n, cudaStream_t s);
void i4t_dec(bool gu, const uint8_t* experts, const int* e, const int* off, const int* cnt, const int* prow, int nslots,
             const uint8_t* xq, const float* xs, int ldx, bf16* y, int ldy, cudaStream_t s);
void i4t_pf(bool gu, const uint8_t* experts, const int* e, const int* off, const int* cnt, const int* prow,
            const int* tslot, const int* tp0, int ntiles, const uint8_t* xq, const float* xs, int ldx, bf16* y, int ldy,
            cudaStream_t s);
void i4t_ref(const uint8_t* aq, const float* as, int R, const uint8_t* w, const uint16_t* sc, int N, int K, float* y,
             cudaStream_t s);
int i4t_dense_make(const uint8_t* w, const uint16_t* sc, int n, int k, cudaStream_t s);
void i4t_dense_free(int h);
void i4t_dense_gemm(int kind, int h, const uint8_t* xq, const float* xs, int ldx, int M, void* y, int ldy, int epi,
                    cudaStream_t s);
void i4t_e8rq(const uint8_t* w, const float* sc, int n, int k, uint8_t* q, float* so);
}  // namespace PLUS_NS

namespace {
using namespace PLUS_NS;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
void cu(const torch::Tensor& t, torch::ScalarType d) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == d, "a contiguous cuda tensor of the right dtype");
}
template <class T>
const T* P(const torch::Tensor& t) {
  return reinterpret_cast<const T*>(t.data_ptr());
}
int shape(int what) { return i4t_shape(what); }
// gate / up codes uint8 [E, I, H/2], scales int16 (bf16 bits) [E, I, H/128]; down [E, H, I/2], [E, H, I/128]
torch::Tensor pack_experts(torch::Tensor gw, torch::Tensor gs, torch::Tensor uw, torch::Tensor us, torch::Tensor dw,
                           torch::Tensor ds) {
  for (auto* t : {&gw, &uw, &dw}) cu(*t, torch::kUInt8);
  for (auto* t : {&gs, &us, &ds}) cu(*t, torch::kInt16);
  const int E = int(gw.size(0));
  TORCH_CHECK(gw.size(1) == i4t_shape(1) && gw.size(2) * 2 == i4t_shape(0) && dw.size(1) == i4t_shape(0) &&
              dw.size(2) * 2 == i4t_shape(1));
  auto out = torch::empty({E, (int64_t)i4t_shape(2)}, gw.options());
  i4t_pack_experts(E, P<uint8_t>(gw), P<uint16_t>(gs), P<uint8_t>(uw), P<uint16_t>(us), P<uint8_t>(dw), P<uint16_t>(ds),
                   out.data_ptr<uint8_t>(), cur());
  return out;
}
// x bf16 or fp32 [M, K] → (q uint8 [M, K], s fp32 [M])
std::vector<torch::Tensor> act(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2);
  const bool f32 = x.scalar_type() == torch::kFloat32;
  TORCH_CHECK(f32 || x.scalar_type() == torch::kBFloat16);
  const int M = int(x.size(0)), K = int(x.size(1));
  auto q = torch::empty({M, K}, x.options().dtype(torch::kUInt8));
  auto s = torch::empty({M}, x.options().dtype(torch::kFloat32));
  i4t_act(x.data_ptr(), f32, K, M, K, q.data_ptr<uint8_t>(), K, s.data_ptr<float>(), cur());
  return {q, s};
}
torch::Tensor rcp_approx(torch::Tensor x) {
  cu(x, torch::kFloat32);
  auto y = torch::empty_like(x);
  i4t_rcp(P<float>(x), y.data_ptr<float>(), int(x.numel()), cur());
  return y;
}
// the expert calls: plan int32 tensors e / off / cnt [slots], prow [P]; x e4m3 rows uint8 [*, K] + scales fp32; y bf16
// [P, ncol] (written in place)
void dec(bool gu, torch::Tensor experts, torch::Tensor e, torch::Tensor off, torch::Tensor cnt, torch::Tensor prow,
         torch::Tensor xq, torch::Tensor xs, torch::Tensor y) {
  for (auto* t : {&e, &off, &cnt, &prow}) cu(*t, torch::kInt32);
  cu(experts, torch::kUInt8), cu(xq, torch::kUInt8), cu(xs, torch::kFloat32), cu(y, torch::kBFloat16);
  i4t_dec(gu, P<uint8_t>(experts), P<int>(e), P<int>(off), P<int>(cnt), P<int>(prow), int(e.numel()), P<uint8_t>(xq),
          P<float>(xs), int(xq.size(1)), reinterpret_cast<bf16*>(y.data_ptr()), int(y.size(1)), cur());
}
void pf(bool gu, torch::Tensor experts, torch::Tensor e, torch::Tensor off, torch::Tensor cnt, torch::Tensor prow,
        torch::Tensor tslot, torch::Tensor tp0, torch::Tensor xq, torch::Tensor xs, torch::Tensor y) {
  for (auto* t : {&e, &off, &cnt, &prow, &tslot, &tp0}) cu(*t, torch::kInt32);
  cu(experts, torch::kUInt8), cu(xq, torch::kUInt8), cu(xs, torch::kFloat32), cu(y, torch::kBFloat16);
  i4t_pf(gu, P<uint8_t>(experts), P<int>(e), P<int>(off), P<int>(cnt), P<int>(prow), P<int>(tslot), P<int>(tp0),
         int(tslot.numel()), P<uint8_t>(xq), P<float>(xs), int(xq.size(1)), reinterpret_cast<bf16*>(y.data_ptr()),
         int(y.size(1)), cur());
}
// the arithmetic alone: rows aq uint8 [R, K] + as fp32 [R]; codes w uint8 [N, K/2], scales int16 [N, K/128] → fp32 [R, N]
torch::Tensor ref(torch::Tensor aq, torch::Tensor as, torch::Tensor w, torch::Tensor s) {
  cu(aq, torch::kUInt8), cu(as, torch::kFloat32), cu(w, torch::kUInt8), cu(s, torch::kInt16);
  const int R = int(aq.size(0)), K = int(aq.size(1)), N = int(w.size(0));
  TORCH_CHECK(w.size(1) * 2 == K && s.size(1) * 128 == K && N % 16 == 0);
  auto y = torch::empty({R, N}, aq.options().dtype(torch::kFloat32));
  i4t_ref(P<uint8_t>(aq), P<float>(as), R, P<uint8_t>(w), P<uint16_t>(s), N, K, y.data_ptr<float>(), cur());
  return y;
}
int dense_make(torch::Tensor w, torch::Tensor s) {
  cu(w, torch::kUInt8), cu(s, torch::kInt16);
  const int n = int(w.size(0)), k = int(w.size(1)) * 2;
  return i4t_dense_make(P<uint8_t>(w), P<uint16_t>(s), n, k, cur());
}
void dense_free(int h) { i4t_dense_free(h); }
// y [M, n] bf16 (epi 0) or fp32 (epi 1 store, 2 add), written in place
void dense_gemm(int kind, int h, torch::Tensor xq, torch::Tensor xs, int M, torch::Tensor y, int epi) {
  cu(xq, torch::kUInt8), cu(xs, torch::kFloat32);
  cu(y, epi == 0 ? torch::kBFloat16 : torch::kFloat32);
  i4t_dense_gemm(kind, h, P<uint8_t>(xq), P<float>(xs), int(xq.size(1)), M, y.data_ptr(), int(y.size(1)), epi, cur());
}
// host: w uint8 [n, k] e4m3, s fp32 [cdiv(n,128), k/128] (cpu) → (q, sf)
std::vector<torch::Tensor> e8rq(torch::Tensor w, torch::Tensor s) {
  TORCH_CHECK(w.device().is_cpu() && s.device().is_cpu() && w.scalar_type() == torch::kUInt8 &&
              s.scalar_type() == torch::kFloat32);
  w = w.contiguous(), s = s.contiguous();
  const int n = int(w.size(0)), k = int(w.size(1));
  auto q = torch::empty_like(w);
  auto so = torch::empty_like(s);
  i4t_e8rq(w.data_ptr<uint8_t>(), s.data_ptr<float>(), n, k, q.data_ptr<uint8_t>(), so.data_ptr<float>());
  return {q, so};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("shape", &shape);
  m.def("pack_experts", &pack_experts);
  m.def("act", &act);
  m.def("rcp_approx", &rcp_approx);
  m.def("dec", &dec);
  m.def("pf", &pf);
  m.def("ref", &ref);
  m.def("dense_make", &dense_make);
  m.def("dense_free", &dense_free);
  m.def("dense_gemm", &dense_gemm);
  m.def("e8rq", &e8rq);
}
