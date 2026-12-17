// Test binding for kernels/dspark (dspark.h): the drafter's own kernels on CUDA tensors (tests/test_dspark.py only):
// rms, embed, q / kv RoPE + FP8, ring rows, attention, swiglu, Markov bias, confidence, the chain's bookkeeping, and a
// graph-timed call of each; P3311 / P3312's Markov chain against the base (markov + the common gumbel_part_rows).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <functional>
#include <vector>

#include "core/log.h"
#include "kernels/dspark/dspark.h"
#include "kernels/sample/sample.h"
#include "model/patches.h"

namespace ns = PLUS_NS;

namespace {

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
T* P(const torch::Tensor& t) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "CUDA contiguous tensor");
  return reinterpret_cast<T*>(t.data_ptr());
}
// rows [M, 4] int32 (slot, pos, anchor, b0) → DspRow (same layout)
const ns::DspRow* R(const torch::Tensor& t) {
  TORCH_CHECK(t.dim() == 2 && t.size(1) == 4 && t.dtype() == torch::kInt32, "rows [M, 4] int32");
  return P<ns::DspRow>(t);
}
// ring [S, 192, 528] uint8 → RingView
ns::RingView ring(const torch::Tensor& t) {
  TORCH_CHECK(t.dim() == 3 && t.size(1) == ns::kDspRingRows && t.size(2) == ns::kDspRow && t.dtype() == torch::kUInt8,
              "ring [S, 192, 528] uint8");
  ns::RingView v;
  v.base = P<uint8_t>(t), v.stride = t.size(1) * t.size(2), v.rows = ns::kDspRingRows, v.row = ns::kDspRow;
  return v;
}
torch::Tensor inv32() {
  float h[ns::kDspRope / 2];
  ns::dsp_rope_inv(h);
  return torch::from_blob(h, {ns::kDspRope / 2}, torch::kFloat32).clone().cuda();
}

void init() { ns::dsp_init(); }
void rms(torch::Tensor x, torch::Tensor w, torch::Tensor y) {
  const int M = int(x.size(0)), n = int(x.size(1));
  if (x.dtype() == torch::kFloat32) ns::dsp_rms_f32(P<float>(x), n, M, n, P<ns::bf16>(w), P<ns::bf16>(y), n, cur());
  else ns::dsp_rms(P<ns::bf16>(x), n, M, n, P<ns::bf16>(w), P<ns::bf16>(y), n, cur());
}
// main_proj's range rule: xs, rs from x [M, n] bf16; rms_f32 with the row scales
void main_in(torch::Tensor x, torch::Tensor xs, torch::Tensor rs) {
  const int M = int(x.size(0)), n = int(x.size(1));
  ns::dsp_main_in(P<ns::bf16>(x), n, M, n, P<ns::bf16>(xs), n, P<float>(rs), cur());
}
void rms_rs(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor rs) {
  const int M = int(x.size(0)), n = int(x.size(1));
  ns::dsp_rms_f32(P<float>(x), n, M, n, P<ns::bf16>(w), P<ns::bf16>(y), n, cur(), P<float>(rs));
}
void embed(torch::Tensor ids, torch::Tensor table, torch::Tensor out) {
  ns::dsp_embed(P<int>(ids), int(ids.numel()), P<ns::bf16>(table), int(table.size(1)), P<ns::bf16>(out), cur());
}
void q_rope(torch::Tensor q, torch::Tensor rows, torch::Tensor inv) {
  ns::dsp_q_rope(P<ns::bf16>(q), int(q.size(0)), R(rows), P<float>(inv), cur());
}
void kv_block(torch::Tensor kv, torch::Tensor rows, torch::Tensor inv, torch::Tensor out) {
  ns::dsp_kv_block(P<ns::bf16>(kv), int(kv.size(0)), R(rows), P<float>(inv), P<ns::bf16>(out), cur());
}
void kv_ring(torch::Tensor kv, torch::Tensor pos, torch::Tensor slot, torch::Tensor inv, torch::Tensor rg) {
  ns::dsp_kv_ring(P<ns::bf16>(kv), kv.size(1), int(kv.size(0)), P<int>(pos), P<int>(slot), P<float>(inv), ring(rg), cur());
}
void attn(torch::Tensor q, torch::Tensor kb, torch::Tensor rows, torch::Tensor rg, torch::Tensor sink, torch::Tensor inv,
          torch::Tensor o) {
  ns::dsp_attn(P<ns::bf16>(q), P<ns::bf16>(kb), R(rows), int(q.size(0)), ring(rg), P<float>(sink), P<float>(inv),
               P<ns::bf16>(o), cur());
}
void swiglu(torch::Tensor g, torch::Tensor u, torch::Tensor act) {
  ns::dsp_swiglu(P<ns::bf16>(g), P<ns::bf16>(u), int(g.size(0)), int(g.size(1)), P<ns::bf16>(act), cur());
}
// z [B, ldz] fp32 rows (the part's first Vp columns), prev [B · ps] int32
void markov(torch::Tensor z, int64_t ldz, int64_t B, torch::Tensor prev, int64_t ps, torch::Tensor E, torch::Tensor W,
            bool rev) {
  ns::dsp_markov(P<float>(z), long(ldz), int(B), P<int>(prev), int(ps), P<ns::bf16>(E), P<ns::bf16>(W), int(W.size(0)),
                 cur(), rev);
}
// P3312: the Markov bias and the part rec in one pass; rec [B, 4] int32 (GumbelRec's 16 bytes)
torch::Tensor mk_ws(int64_t B, int64_t Vp) {
  return torch::empty({int64_t(ns::dsp_markov_draw_ws(int(B), int(Vp)))}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
}
void markov_draw(torch::Tensor z, int64_t ldz, int64_t B, torch::Tensor prev, int64_t ps, torch::Tensor E,
                 torch::Tensor W, bool rev, int64_t off, torch::Tensor temp, torch::Tensor seed, torch::Tensor ctr,
                 torch::Tensor rec, torch::Tensor ws) {
  ns::dsp_markov_draw(P<float>(z), long(ldz), int(B), P<int>(prev), int(ps), P<ns::bf16>(E), P<ns::bf16>(W),
                      int(W.size(0)), rev, int(off), P<float>(temp), P<uint64_t>(seed), P<uint64_t>(ctr),
                      P<ns::GumbelRec>(rec), P<uint8_t>(ws), cur());
}
// the base's draw part: the common gumbel_part_rows (kernels/sample) on z's rows
torch::Tensor gp_ws(int64_t B) {
  return torch::empty({int64_t(ns::gumbel_ws_bytes(int(B)))}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
}
void gpart(torch::Tensor z, int64_t ldz, int64_t B, int64_t Vp, int64_t off, torch::Tensor temp, torch::Tensor seed,
           torch::Tensor ctr, torch::Tensor rec, torch::Tensor ws) {
  ns::gumbel_part_rows(P<float>(z), long(ldz), int(B), int(Vp), int(off), P<float>(temp), P<uint64_t>(seed),
                       P<uint64_t>(ctr), P<ns::GumbelRec>(rec), P<uint8_t>(ws), cur());
}
void conf(torch::Tensor ol, torch::Tensor prev, torch::Tensor E, torch::Tensor w, torch::Tensor c) {
  ns::dsp_conf(P<ns::bf16>(ol), int(ol.size(0)), P<int>(prev), P<ns::bf16>(E), P<float>(w), P<float>(c), cur());
}
void put(torch::Tensor tok, int64_t i, torch::Tensor drafts, torch::Tensor prevs) {
  ns::dsp_put(P<int>(tok), int(tok.numel()), int(i), P<int>(drafts), P<int>(prevs), cur());
}

// µs a call: `iters` calls in one CUDA graph, the best of `reps` replays / iters
double time_us(const std::function<void(cudaStream_t)>& f, int iters, int reps) {
  cudaStream_t s = cur();
  f(s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaStream_t cs;
  CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
  cudaGraph_t g;
  CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < iters; i++) f(cs);
  CUDA_CHECK(cudaStreamEndCapture(cs, &g));
  cudaGraphExec_t ge;
  CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
  cudaGraphDestroy(g);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0), cudaEventCreate(&e1);
  float best = 1e30f;
  for (int r = 0; r < reps; r++) {
    CUDA_CHECK(cudaEventRecord(e0, cs));
    CUDA_CHECK(cudaGraphLaunch(ge, cs));
    CUDA_CHECK(cudaEventRecord(e1, cs));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    best = std::min(best, ms);
  }
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  cudaGraphExecDestroy(ge);
  cudaStreamDestroy(cs);
  return 1000.0 * best / iters;
}
double t_attn(torch::Tensor q, torch::Tensor kb, torch::Tensor rows, torch::Tensor rg, torch::Tensor sink, torch::Tensor inv,
              torch::Tensor o) {
  return time_us([&](cudaStream_t s) {
    ns::dsp_attn(P<ns::bf16>(q), P<ns::bf16>(kb), R(rows), int(q.size(0)), ring(rg), P<float>(sink), P<float>(inv),
                 P<ns::bf16>(o), s);
  }, 20, 9);
}
double t_markov(torch::Tensor z, int64_t ldz, int64_t B, torch::Tensor prev, int64_t ps, torch::Tensor E, torch::Tensor W) {
  return time_us([&](cudaStream_t s) {
    ns::dsp_markov(P<float>(z), long(ldz), int(B), P<int>(prev), int(ps), P<ns::bf16>(E), P<ns::bf16>(W), int(W.size(0)), s,
                   false);
  }, 20, 9);
}
// µs of a chain of 5 steps (rows i = 0 … 4 of z [B][5 · Vp]) after a cold read of W2 (an L2 flush, as the head's
// read before the chain): mode 0 markov + gumbel_part_rows (the base), 1 the same with P3311's odd steps reversed,
// 2 P3312 markov_draw, 3 P3312 + P3311, 4 markov alone, 5 markov alone P3311; −1 the flush alone
double t_chain(int64_t mode, torch::Tensor z, int64_t B, torch::Tensor prev, torch::Tensor E, torch::Tensor W,
               torch::Tensor temp, torch::Tensor seed, torch::Tensor ctr, torch::Tensor rec, torch::Tensor gws,
               torch::Tensor mws, torch::Tensor zf, torch::Tensor W2) {
  const int Vp = int(W.size(0)), b = int(B);
  const long ldz = 5L * Vp;
  return time_us([&](cudaStream_t s) {
    ns::dsp_markov(P<float>(zf), long(W2.size(0)), 1, P<int>(prev), 5, P<ns::bf16>(E), P<ns::bf16>(W2), int(W2.size(0)), s);
    if (mode < 0) return;
    for (int i = 0; i < 5; i++) {
      float* zi = P<float>(z) + size_t(i) * Vp;
      const bool rev = (mode == 1 || mode == 3 || mode == 5) && (i & 1);
      if (mode == 2 || mode == 3) {
        ns::dsp_markov_draw(zi, ldz, b, P<int>(prev) + i, 5, P<ns::bf16>(E), P<ns::bf16>(W), Vp, rev, 0, P<float>(temp),
                            P<uint64_t>(seed), P<uint64_t>(ctr) + size_t(i) * b, P<ns::GumbelRec>(rec), P<uint8_t>(mws), s);
      } else {
        ns::dsp_markov(zi, ldz, b, P<int>(prev) + i, 5, P<ns::bf16>(E), P<ns::bf16>(W), Vp, s, rev);
        if (mode <= 1)
          ns::gumbel_part_rows(zi, ldz, b, Vp, 0, P<float>(temp), P<uint64_t>(seed), P<uint64_t>(ctr) + size_t(i) * b,
                               P<ns::GumbelRec>(rec), P<uint8_t>(gws), s);
      }
    }
  }, 10, 9);
}
double t_kv_ring(torch::Tensor kv, torch::Tensor pos, torch::Tensor slot, torch::Tensor inv, torch::Tensor rg) {
  return time_us([&](cudaStream_t s) {
    ns::dsp_kv_ring(P<ns::bf16>(kv), kv.size(1), int(kv.size(0)), P<int>(pos), P<int>(slot), P<float>(inv), ring(rg), s);
  }, 20, 9);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("patch", [](const std::string& name, bool on) { ns::patch::set(name, on); });
  m.def("init", &init);
  m.def("inv32", &inv32);
  m.def("rms", &rms);
  m.def("main_in", &main_in);
  m.def("rms_rs", &rms_rs);
  m.def("embed", &embed);
  m.def("q_rope", &q_rope);
  m.def("kv_block", &kv_block);
  m.def("kv_ring", &kv_ring);
  m.def("attn", &attn);
  m.def("swiglu", &swiglu);
  m.def("markov", &markov, py::arg("z"), py::arg("ldz"), py::arg("B"), py::arg("prev"), py::arg("ps"), py::arg("E"),
        py::arg("W"), py::arg("rev") = false);
  m.def("mk_ws", &mk_ws);
  m.def("markov_draw", &markov_draw);
  m.def("gp_ws", &gp_ws);
  m.def("gpart", &gpart);
  m.def("t_chain", &t_chain);
  m.def("conf", &conf);
  m.def("put", &put);
  m.def("t_attn", &t_attn);
  m.def("t_markov", &t_markov);
  m.def("t_kv_ring", &t_kv_ring);
}
