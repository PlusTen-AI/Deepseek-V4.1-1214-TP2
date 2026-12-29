// Test binding for kernels/dspark (dspark.h): the drafter's own kernels on CUDA tensors (tests/test_dspark.py only):
// rms, embed, q / kv RoPE + FP8, ring rows, attention, swiglu, Markov bias, confidence, the chain's bookkeeping, and a
// graph-timed call of each; P3311 / P3312's Markov chain against the base (markov + the common gumbel_part_rows).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <functional>
#include <vector>

#include "core/log.h"
#include "kernels/dspark/dspark.h"
#include "kernels/exl3/exl3_dense.h"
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

// ---- P3350 / P3351 ---------------------------------------------------------------------------------------------------
// a synthetic EXL3 head slice: trellis [320][Vt/16][16·bits] int16, suh / svh fp16 [5120] / [Vt]
ns::Exl3Lin lin_of(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh) {
  ns::Exl3Lin w;
  w.in = int(tr.size(0)) * 16, w.out = int(tr.size(1)) * 16, w.bits = int(tr.size(2)) / 16, w.cb = ns::kExl3Mul1;
  w.trellis = P<uint16_t>(tr), w.suh = P<half>(suh), w.svh = P<half>(svh);
  return w;
}
ns::DspHead2 h2_of(torch::Tensor code, torch::Tensor rest, torch::Tensor fine, torch::Tensor t8, torch::Tensor s8) {
  ns::DspHead2 h;
  h.code = P<uint8_t>(code), h.rest = P<uint64_t>(rest), h.fine = P<half>(fine), h.Vp = int(fine.size(0));
  h.t8 = P<int8_t>(t8), h.s8 = P<half>(s8);
  return h;
}
torch::Tensor u8(size_t n) { return torch::zeros({int64_t(n)}, torch::dtype(torch::kUInt8).device(torch::kCUDA)); }
std::vector<torch::Tensor> h2_build(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh) {
  const ns::Exl3Lin w = lin_of(tr, suh, svh);
  const int Vp = w.out;
  const size_t rb = size_t(Vp) * 320 * 8, fb = size_t(Vp) * 80 * 2, cb = ns::dsp_h2_bytes(Vp) - rb - fb;
  auto code = u8(cb), rest = torch::zeros({Vp, 320}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  auto fine = torch::zeros({Vp, 80}, torch::dtype(torch::kFloat16).device(torch::kCUDA));
  auto t8 = torch::zeros({Vp, 5120}, torch::dtype(torch::kInt8).device(torch::kCUDA));
  auto s8 = torch::zeros({Vp, 80}, torch::dtype(torch::kFloat16).device(torch::kCUDA));
  ns::DspHead2 h = h2_of(code, rest, fine, t8, s8);
  ns::exl3_init();
  ns::dsp_h2_init();
  ns::dsp_h2_build(w, h, cur());
  return {code, rest, fine, t8, s8};
}
torch::Tensor exl3_ws(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, int64_t M) {
  return u8(std::max<size_t>(16, ns::exl3_ws_bytes(lin_of(tr, suh, svh), int(M))));
}
void head_lin(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, torch::Tensor y, torch::Tensor ws) {
  ns::exl3_linear(lin_of(tr, suh, svh), ns::kExl3Dec, P<ns::bf16>(x), int(x.size(0)), int(x.size(1)), P<float>(y), cur(),
                  P<uint8_t>(ws));
}
void rotate(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, torch::Tensor xh) {
  ns::exl3_rotate(lin_of(tr, suh, svh), P<ns::bf16>(x), int(x.size(0)), int(x.size(1)), P<half>(xh), cur());
}
void reconstruct(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor wp) {
  ns::exl3_reconstruct(lin_of(tr, suh, svh), P<half>(wp), cur());
}
std::vector<torch::Tensor> h2_quant(torch::Tensor xh, int64_t M) {
  auto xq = u8(ns::dsp_h2_xq_bytes(int(M))), xs = u8(ns::dsp_h2_xs_bytes(int(M)));
  ns::dsp_h2_quant(P<half>(xh), int(M), P<uint32_t>(xq), P<float2>(xs), cur());
  return {xq, xs};
}
int64_t h2_parts(int64_t M) { return ns::dsp_h2_parts(int(M)); }
// out [KS][M][Vp] fp32 (pstride M · Vp)
void h2_scan(std::vector<torch::Tensor> H, torch::Tensor xq, torch::Tensor xs, int64_t M, torch::Tensor out) {
  ns::dsp_h2_scan(h2_of(H[0], H[1], H[2], H[3], H[4]), P<uint32_t>(xq), P<float2>(xs), int(M), P<float>(out),
                  long(out.size(1)) * out.size(2), cur());
}
torch::Tensor h2_ws(int64_t B, int64_t Vp) { return u8(ns::dsp_h2_ws(int(B), int(Vp))); }
// parts [KS][M][Vp] (step i: rows b · 5 + i), z [M][Vp]; W8 empty → bf16 W
void h2_step(torch::Tensor parts, int64_t i, torch::Tensor z, int64_t B, torch::Tensor prev, torch::Tensor E,
             torch::Tensor W, torch::Tensor W8, torch::Tensor w8s, bool rev, int64_t off, torch::Tensor temp,
             torch::Tensor seed, torch::Tensor ctr, torch::Tensor ws, bool keep) {
  const int Vp = int(z.size(1));
  const long ps = long(parts.size(1)) * Vp;
  ns::dsp_h2_step(P<float>(parts) + size_t(i) * Vp, int(parts.size(0)), ps, P<float>(z) + size_t(i) * Vp, 5L * Vp,
                  int(B), P<int>(prev) + i, 5, P<ns::bf16>(E), P<ns::bf16>(W),
                  W8.numel() ? P<int8_t>(W8) : nullptr, W8.numel() ? P<float>(w8s) : nullptr, Vp, rev, int(off),
                  P<float>(temp), P<uint64_t>(seed), P<uint64_t>(ctr), P<uint8_t>(ws), cur(), keep);
}
void h2_refine(std::vector<torch::Tensor> H, torch::Tensor xh, int64_t i, int64_t B, torch::Tensor prev, torch::Tensor E,
               torch::Tensor W, torch::Tensor W8, torch::Tensor w8s, int64_t off, torch::Tensor temp, torch::Tensor seed,
               torch::Tensor ctr, torch::Tensor ws, torch::Tensor rec, bool r8, bool keep) {
  ns::dsp_h2_refine(h2_of(H[0], H[1], H[2], H[3], H[4]), P<half>(xh) + size_t(i) * 5120, 5L * 5120, int(B), P<int>(prev) + i, 5,
                    P<ns::bf16>(E), P<ns::bf16>(W), W8.numel() ? P<int8_t>(W8) : nullptr,
                    W8.numel() ? P<float>(w8s) : nullptr, int(off), P<float>(temp), P<uint64_t>(seed), P<uint64_t>(ctr),
                    P<uint8_t>(ws), P<ns::GumbelRec>(rec), cur(), r8, keep);
}
std::vector<torch::Tensor> mk8_build(torch::Tensor W) {
  const int Vp = int(W.size(0));
  auto W8 = torch::zeros({Vp, 256}, torch::dtype(torch::kInt8).device(torch::kCUDA));
  auto s = torch::zeros({Vp}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  ns::dsp_mk8_build(P<ns::bf16>(W), Vp, P<int8_t>(W8), P<float>(s), cur());
  return {W8, s};
}
void markov_draw8(torch::Tensor z, int64_t ldz, int64_t B, torch::Tensor prev, int64_t ps, torch::Tensor E,
                  torch::Tensor W8, torch::Tensor w8s, int64_t off, torch::Tensor temp, torch::Tensor seed,
                  torch::Tensor ctr, torch::Tensor rec, torch::Tensor ws, bool keep) {
  ns::dsp_markov_draw8(P<float>(z), long(ldz), int(B), P<int>(prev), int(ps), P<ns::bf16>(E), P<int8_t>(W8),
                       P<float>(w8s), int(W8.size(0)), int(off), P<float>(temp), P<uint64_t>(seed), P<uint64_t>(ctr),
                       P<ns::GumbelRec>(rec), P<uint8_t>(ws), cur(), keep);
}
// µs of the draft head at M rows: mode 0 the base (exl3_linear 6 bits → out [M][Vp]), 1 P3350 (exl3_rotate + quant +
// scan into parts); after a cold read of W2 (as the drafter's FFN before it)
double t_head(int64_t mode, torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, torch::Tensor y,
              torch::Tensor ws, std::vector<torch::Tensor> H, torch::Tensor xh, torch::Tensor xq, torch::Tensor xs,
              torch::Tensor parts, torch::Tensor zf, torch::Tensor W2, torch::Tensor prev, torch::Tensor E) {
  const ns::Exl3Lin w = lin_of(tr, suh, svh);
  const ns::DspHead2 h = h2_of(H[0], H[1], H[2], H[3], H[4]);
  const int M = int(x.size(0));
  return time_us([&](cudaStream_t s) {
    ns::dsp_markov(P<float>(zf), long(W2.size(0)), 1, P<int>(prev), 5, P<ns::bf16>(E), P<ns::bf16>(W2), int(W2.size(0)), s);
    if (mode == 0) {
      ns::exl3_linear(w, ns::kExl3Dec, P<ns::bf16>(x), M, int(x.size(1)), P<float>(y), s, P<uint8_t>(ws));
    } else if (mode == 1) {
      ns::exl3_rotate(w, P<ns::bf16>(x), M, int(x.size(1)), P<half>(xh), s);
      ns::dsp_h2_quant(P<half>(xh), M, P<uint32_t>(xq), P<float2>(xs), s);
      ns::dsp_h2_scan(h, P<uint32_t>(xq), P<float2>(xs), M, P<float>(parts), long(parts.size(1)) * parts.size(2), s);
    }
  }, 10, 9);
}
// µs of the 5-step chain after a cold read (the head's): mode 0 P3311 + P3312 (the base), 4 the same + P3352 (E in
// registers), 1 P3351 (markov_draw8, L2 policy), 2 P3350 step + refine (2 + 4 bits) on bf16 rows, 3 P3350 + P3351,
// 5 P3350 + P3351 + P3353 (int8 refinement); −1 the flush alone. (the gathers between steps: not here, TP)
double t_chain2(int64_t mode, torch::Tensor parts, torch::Tensor z, int64_t B, torch::Tensor prev, torch::Tensor E,
                torch::Tensor W, torch::Tensor W8, torch::Tensor w8s, torch::Tensor temp, torch::Tensor seed,
                torch::Tensor ctr, torch::Tensor rec, torch::Tensor mws, torch::Tensor hws, std::vector<torch::Tensor> H,
                torch::Tensor xh, torch::Tensor zf, torch::Tensor W2) {
  const int Vp = int(W.size(0)), b = int(B), KS = int(parts.size(0));
  const long ldz = 5L * Vp, ps = long(parts.size(1)) * Vp;
  const ns::DspHead2 h = h2_of(H[0], H[1], H[2], H[3], H[4]);
  ns::patch::set("dsp_mk_reg", mode == 4);
  const double us = time_us([&](cudaStream_t s) {
    ns::dsp_markov(P<float>(zf), long(W2.size(0)), 1, P<int>(prev), 5, P<ns::bf16>(E), P<ns::bf16>(W2), int(W2.size(0)), s);
    if (mode < 0) return;
    for (int i = 0; i < 5; i++) {
      float* zi = P<float>(z) + size_t(i) * Vp;
      const uint64_t* ci = P<uint64_t>(ctr) + size_t(i) * b;
      const bool keep = i < 4;
      if (mode == 0 || mode == 4) {
        ns::dsp_markov_draw(zi, ldz, b, P<int>(prev) + i, 5, P<ns::bf16>(E), P<ns::bf16>(W), Vp, (i & 1), 0,
                            P<float>(temp), P<uint64_t>(seed), ci, P<ns::GumbelRec>(rec), P<uint8_t>(mws), s);
      } else if (mode == 1) {
        ns::dsp_markov_draw8(zi, ldz, b, P<int>(prev) + i, 5, P<ns::bf16>(E), P<int8_t>(W8), P<float>(w8s), Vp, 0,
                             P<float>(temp), P<uint64_t>(seed), ci, P<ns::GumbelRec>(rec), P<uint8_t>(mws), s, keep);
      } else {
        const int8_t* q = mode >= 3 ? P<int8_t>(W8) : nullptr;
        const float* qs = mode >= 3 ? P<float>(w8s) : nullptr;
        ns::dsp_h2_step(P<float>(parts) + size_t(i) * Vp, KS, ps, zi, ldz, b, P<int>(prev) + i, 5, P<ns::bf16>(E),
                        P<ns::bf16>(W), q, qs, Vp, (i & 1), 0, P<float>(temp), P<uint64_t>(seed), ci, P<uint8_t>(hws), s,
                        keep);
        ns::dsp_h2_refine(h, P<half>(xh) + size_t(i) * 5120, 5L * 5120, b, P<int>(prev) + i, 5, P<ns::bf16>(E),
                          P<ns::bf16>(W), q, qs, 0, P<float>(temp), P<uint64_t>(seed), ci, P<uint8_t>(hws),
                          P<ns::GumbelRec>(rec), s, mode == 5, keep);
      }
    }
  }, 10, 9);
  ns::patch::set("dsp_mk_reg", false);
  return us;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("h2_build", &h2_build);
  m.def("exl3_ws", &exl3_ws);
  m.def("head_lin", &head_lin);
  m.def("rotate", &rotate);
  m.def("reconstruct", &reconstruct);
  m.def("h2_quant", &h2_quant);
  m.def("h2_parts", &h2_parts);
  m.def("h2_scan", &h2_scan);
  m.def("h2_ws", &h2_ws);
  m.def("h2_step", &h2_step);
  m.def("h2_refine", &h2_refine);
  m.def("mk8_build", &mk8_build);
  m.def("markov_draw8", &markov_draw8);
  m.def("t_head", &t_head);
  m.def("t_chain2", &t_chain2);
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
