// Test binding (vision_test: model/vision.cc would clash with a vision.o) for the vision tower (engine/src/model/
// vision.{h,cc}, kernels/vision): the tower on this GPU from a table of the vision tensors, an encode (padded pixels →
// the span rows), the stage taps, ms per encode (CUDA events).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <memory>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "model/vision.h"

namespace {
using namespace PLUS_NS;
std::unique_ptr<Weights> g_w;
std::unique_ptr<Vision> g_v;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

double init(const std::string& model_dir, const std::string& table, int stage_rows) {
  g_v.reset(), g_w.reset();
  g_w = std::make_unique<Weights>(model_dir, table, 0);
  TORCH_CHECK(Vision::present(*g_w), "the table places no vision.* on rank 0");
  Vision::Init in;
  in.w = g_w.get(), in.s = cur(), in.stage_rows = stage_rows;
  g_v = std::make_unique<Vision>(in);
  return double(g_v->own_bytes()) / double(1 << 30);
}
void release() { g_v.reset(), g_w.reset(); }

void check_img(const torch::Tensor& img) {
  TORCH_CHECK(img.device().is_cpu() && img.dtype() == torch::kUInt8 && img.dim() == 3 && img.size(2) == 3 &&
                  img.is_contiguous(),
              "pixels: uint8 [H, W, 3] contiguous on the cpu");
}

// the span rows [R, 5120] bf16 (a device copy)
torch::Tensor encode(torch::Tensor img, bool taps) {
  check_img(img);
  g_v->set_taps(taps);
  g_v->encode(img.data_ptr<uint8_t>(), int(img.size(0)), int(img.size(1)));
  auto out = torch::empty({g_v->out_rows(), vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), g_v->out(), out.numel() * 2, cudaMemcpyDeviceToDevice));
  return out;
}

std::vector<std::tuple<std::string, torch::Tensor>> taps() {
  std::vector<std::tuple<std::string, torch::Tensor>> v;
  for (auto& [n, p] : g_v->taps()) {
    auto t = torch::empty({p.second[0], p.second[1]}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(t.data_ptr(), p.first, t.numel() * 2, cudaMemcpyDeviceToDevice));
    v.push_back({n, t});
  }
  return v;
}

// staging: out rows [r0, r0 + n) → staging rows [d0, d0 + n), then the first m staging rows (a device copy)
torch::Tensor stage(int r0, int n, int d0, int m) {
  g_v->stage(r0, n, d0);
  auto t = torch::empty({m, vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(t.data_ptr(), g_v->staging(), t.numel() * 2, cudaMemcpyDeviceToDevice, cur()));
  CUDA_CHECK(cudaStreamSynchronize(cur()));
  return t;
}

// e [M, H] bf16 (device, in place): e[rows[i]] = zero ? 0 : src[i] (vis::put_rows, the engine hook)
void put_rows(torch::Tensor e, torch::Tensor rows, torch::Tensor src, bool zero) {
  TORCH_CHECK(e.is_cuda() && rows.is_cuda() && src.is_cuda() && rows.dtype() == torch::kInt32);
  vis::put_rows(reinterpret_cast<bf16*>(e.data_ptr()), int(e.size(1)), rows.data_ptr<int>(), int(rows.size(0)),
                reinterpret_cast<const bf16*>(src.data_ptr()), zero, cur());
  CUDA_CHECK(cudaStreamSynchronize(cur()));
}

// ms per encode: `reps` back-to-back calls timed with events (each call: the pixel upload, the tower, its sync)
double time_encode(torch::Tensor img, int reps) {
  check_img(img);
  g_v->set_taps(false);
  const int H = int(img.size(0)), W = int(img.size(1));
  g_v->encode(img.data_ptr<uint8_t>(), H, W);  // warm
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventRecord(a, cur()));
  for (int i = 0; i < reps; i++) g_v->encode(img.data_ptr<uint8_t>(), H, W);
  CUDA_CHECK(cudaEventRecord(b, cur()));
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a), cudaEventDestroy(b);
  return ms / reps;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("close", &release);
  m.def("encode", &encode);
  m.def("taps", &taps);
  m.def("stage", &stage);
  m.def("put_rows", &put_rows);
  m.def("time_encode", &time_encode);
}
