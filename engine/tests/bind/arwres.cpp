// Test binding for test_arwres.py: kernels/wres wres_ar_step (the step whose update is the pair's all-reduce, in the
// transport's fused-path kernel — core/comm.h Comm::ar_rows) against the all-reduce (Comm::all_reduce_bf16) followed by
// wres_step, on both ranks (TP2); µs a call back-to-back. Calls on torch's current stream.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "core/comm.h"
#include "kernels/comm/rdma_ar.h"
#include "kernels/wres/wres.h"
#include "model/patches.h"

namespace {
namespace P = PLUS_NS;
std::unique_ptr<P::Comm> C;
cudaEvent_t E0, E1;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
void init(int rank, const std::string& ip, int port) {
  C = std::make_unique<P::Comm>(rank, ip, port);
  CUDA_CHECK(cudaEventCreate(&E0));
  CUDA_CHECK(cudaEventCreate(&E1));
}
void close_all() {
  CUDA_CHECK(cudaDeviceSynchronize());
  C.reset();
}
void set_patch(const std::string& n, bool on) { P::patch::set(n, on); }
void tune_rows(int kb) { C->rdma_ar()->tune_rows(kb); }
int hidden() { return P::wres_hidden(); }
P::bf16* bp(const torch::Tensor& t) { return reinterpret_cast<P::bf16*>(t.data_ptr()); }

// one boundary: U [M][ld] (this rank's partial, summed in place), S [M][3·H], logits lg fp32 [3 (rho0) | 3 (rho1) |
// 3 (omega) | 3 (kappa)], norm weights w0 / w1 bf16 [H], outputs y0 / y1 [M][H]; nr reads; two: u = U[:, :H] + U[:, H:]
struct Case {
  P::WresWrite w;
  P::WresRead r[2];
  int nr, M, ld, two;
  P::bf16 *U, *S;
};
Case mk(torch::Tensor U, torch::Tensor S, torch::Tensor lg, torch::Tensor w0, torch::Tensor w1, torch::Tensor y0,
        torch::Tensor y1, int nr, int two) {
  Case c{};
  const int H = P::wres_hidden();
  c.M = int(U.size(0)), c.ld = int(U.size(1)), c.nr = nr, c.two = two, c.U = bp(U), c.S = bp(S);
  const float* l = lg.data_ptr<float>();
  c.w.omega = l + 6, c.w.kappa = l + 9, c.w.max_forget = 0.1f;
  c.w.u = c.U, c.w.ldu = c.ld;
  if (two) c.w.u2 = c.U + H, c.w.ldu2 = c.ld;
  c.r[0].rho = l, c.r[0].w = bp(w0), c.r[0].y = bp(y0), c.r[0].ldy = H, c.r[0].eps = 1e-5f;
  c.r[1].rho = l + 3, c.r[1].w = bp(w1), c.r[1].y = bp(y1), c.r[1].ldy = H, c.r[1].eps = 1e-5f;
  return c;
}
void ref_call(const Case& c, cudaStream_t s) {  // (two 2: the all-reduce form, two 1 — the rows' peer half holds −0)
  C->all_reduce_bf16(c.U, size_t(c.M) * c.ld, s);
  P::wres_step(c.S, 3 * P::wres_hidden(), c.M, nullptr, 0, &c.w, c.r, c.nr, s);
}
bool fused_call(const Case& c, cudaStream_t s) {
  const int H = P::wres_hidden(), wl = c.two == 2 ? H + H / 2 : c.ld;
  return C->ar_rows(c.U, c.M, c.ld, wl, s, [&](const P::ArRowsDesc& d, cudaStream_t x) {
    P::wres_ar_step(d, c.two, c.S, 3 * P::wres_hidden(), &c.w, c.r, c.nr, x);
  });
}
// fused 0: the reference; 1: the fused call (false when it would not take the fused path — nothing issued)
bool step(torch::Tensor U, torch::Tensor S, torch::Tensor lg, torch::Tensor w0, torch::Tensor w1, torch::Tensor y0,
          torch::Tensor y1, int nr, int two, bool fused) {
  const Case c = mk(U, S, lg, w0, w1, y0, y1, nr, two);
  if (!fused) return ref_call(c, cur()), true;
  return fused_call(c, cur());
}
// µs a call (median, min of reps after one warm rep), back-to-back calls
std::vector<double> timed(torch::Tensor U, torch::Tensor S, torch::Tensor lg, torch::Tensor w0, torch::Tensor w1,
                          torch::Tensor y0, torch::Tensor y1, int nr, int two, bool fused, int iters, int reps) {
  const Case c = mk(U, S, lg, w0, w1, y0, y1, nr, two);
  const cudaStream_t s = cur();
  std::vector<double> ts;
  for (int rep = 0; rep < reps + 1; rep++) {
    C->barrier(s);
    CUDA_CHECK(cudaEventRecord(E0, s));
    for (int i = 0; i < iters; i++) {
      if (fused) {
        TORCH_CHECK(fused_call(c, s), "not on the fused path");
      } else {
        ref_call(c, s);
      }
    }
    CUDA_CHECK(cudaEventRecord(E1, s));
    CUDA_CHECK(cudaEventSynchronize(E1));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, E0, E1));
    if (rep) ts.push_back(ms * 1000.0 / iters);
  }
  std::sort(ts.begin(), ts.end());
  return {ts[ts.size() / 2], ts.front()};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("close", &close_all);
  m.def("set_patch", &set_patch);
  m.def("tune_rows", &tune_rows);
  m.def("hidden", &hidden);
  m.def("step", &step);
  m.def("timed", &timed);
}
