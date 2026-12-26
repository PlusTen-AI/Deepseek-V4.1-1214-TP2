// Test binding for the EXL3 dense linear library (kernels/exl3/exl3_dense.h; kernels: tests/bind/exl3d_k.cu), for
// engine/tests/test_exl3d.py and lib_check.py (family exl3d): the calls by kind and output mode, the pair / epilogue
// entries, W' and xh, the 8-bit kinds' operand (the workspace's layout and the rows layout) and their GEMM over given
// operand rows, the switches, and the call into an allocated-before workspace (graph capture for timing). The library at
// the base revision (test_exl3d.py --prep stages it; its TU defines exl3d_base::*) is reached through weak symbols:
// absent in builds without that TU (base_has() false).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/exl3/exl3_dense.h"

namespace PLUS_NS {
void exl3d_set_model(const Exl3Model& m);
// exl3d_k.cu: the prefill kinds' parts alone (test_exl3d.py --dsv41-pf)
void exl3d_gemm_only(const Exl3Lin& w, int which, const half* xh, int M, void* y, bool f32, cudaStream_t st);
void exl3d_rot_only(const Exl3Lin& w, const bf16* x, int M, int ldx, half* xh, cudaStream_t st);
std::vector<int> exl3d_kinfo(int which);
#ifdef PLUS_EXL3_PFA
void exl3d_rot_ahead(const Exl3Lin& w, const bf16* x, int M, int ldx, half* xh, int* cnt, cudaStream_t st);
#endif
}
namespace exl3d_base {  // the staged base library's TU (tests/test_exl3d.py): mode 0 fp32 · 1 bf16 · 2 acc; dec = kExl3Dec
void init() __attribute__((weak));
size_t ws_bytes(int in, int out, int K, int M) __attribute__((weak));
void linear(const uint16_t* tr, const half* suh, const half* svh, int in, int out, int K, const void* x, bool xf32, int M,
            int ldx, int mode, void* y, bool dec, void* ws, cudaStream_t s) __attribute__((weak));
// op 0 linear2 (ya, yb bf16) · 1 linear2_silu (ya) · 2 linear_round (ya fp32) · 3 linear_acc_bf16 (ya fp32 +=, yb)
bool pair(int op, const uint16_t* const* tr, const half* const* suh, const half* const* svh, const int* in,
          const int* out, int K, const void* x, int M, int ldx, void* ya, void* yb, bool dec, void* ws,
          cudaStream_t s) __attribute__((weak));
}  // namespace exl3d_base

namespace {
namespace P = PLUS_NS;
using P::bf16;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
P::Exl3Lin lin(const torch::Tensor& tr, const torch::Tensor& suh, const torch::Tensor& svh) {
  TORCH_CHECK(tr.is_cuda() && tr.is_contiguous() && tr.scalar_type() == torch::kInt16 && tr.dim() == 3, "trellis");
  TORCH_CHECK(suh.scalar_type() == torch::kHalf && svh.scalar_type() == torch::kHalf, "suh / svh fp16");
  P::Exl3Lin w;
  w.in = int(tr.size(0)) * 16, w.out = int(tr.size(1)) * 16, w.bits = int(tr.size(2)) / 16;
  TORCH_CHECK(suh.numel() == w.in && svh.numel() == w.out, "suh / svh sizes");
  w.trellis = reinterpret_cast<const uint16_t*>(tr.data_ptr());
  w.suh = reinterpret_cast<const half*>(suh.data_ptr());
  w.svh = reinterpret_cast<const half*>(svh.data_ptr());
  return w;
}
torch::Tensor ws_for(size_t bytes, const torch::Tensor& like) {
  return torch::empty({int64_t(bytes) + 256}, like.options().dtype(torch::kUInt8));
}
// an output [M, ld] (ld 0: [M, out]) filled with the -1e30 sentinel, the call's window at columns [off, off + out)
// (y0: its initial values, acc modes); returns the tensor and the window's first element
std::pair<torch::Tensor, void*> out_buf(int M, int out, int ld, int off, at::TensorOptions o,
                                        const c10::optional<torch::Tensor>& y0) {
  const int L = ld ? ld : out;
  TORCH_CHECK(off >= 0 && off + out <= L, "window [off, off + out) inside ld");
  auto t = torch::full({M, L}, -1e30, o);
  if (y0) t.narrow(1, off, out).copy_(y0.value());
  return {t, static_cast<char*>(t.data_ptr()) + size_t(off) * t.element_size()};
}

// switches in exl3_dense.h's order (pdl nocl deep fin pf pair epi w2 pf2 mid mid_fr mid_pair mid_tk | dk pf3 |
// dk2 dkn | dkt | pfa): 13 (P1300–P1312; the others keep the library's defaults, off), 15, 17, 18 or 19
void set_model(std::vector<bool> s) {
#if defined(PLUS_EXL3_PF2A)
  constexpr size_t NS = 21;
#elif defined(PLUS_EXL3_PFA)
  constexpr size_t NS = 19;
#elif defined(PLUS_EXL3_DK16)
  constexpr size_t NS = 18;  // a base library without P1321
#elif defined(PLUS_EXL3_LINEAR_N)
  constexpr size_t NS = 17;  // a base library without P1324
#else
  constexpr size_t NS = 15;  // a base library without P1319 / P1320
#endif
  TORCH_CHECK(s.size() == 13 || s.size() == 15 || s.size() == 17 || s.size() == 18 || s.size() == 19 || s.size() == 21,
              "13, 15, 17, 18, 19 or 21 switches");
  TORCH_CHECK(s.size() <= NS, "the library has ", NS, " switches");
  P::Exl3Model m;
  bool* f[NS] = {&m.pdl, &m.nocl, &m.deep, &m.fin, &m.pf, &m.pair, &m.epi, &m.w2, &m.pf2, &m.mid, &m.mid_fr, &m.mid_pair,
                 &m.mid_tk, &m.dk, &m.pf3
#ifdef PLUS_EXL3_LINEAR_N
                 , &m.dk2, &m.dkn
#endif
#ifdef PLUS_EXL3_DK16
                 , &m.dkt
#endif
#ifdef PLUS_EXL3_PFA
                 , &m.pfa
#endif
#ifdef PLUS_EXL3_PF2A
                 , &m.pf2a, &m.pfn
#endif
  };
  for (size_t i = 0; i < s.size(); ++i) *f[i] = s[i];
  P::exl3d_set_model(m);
}
int64_t ws_bytes(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, int M) {
  return int64_t(P::exl3_ws_bytes(lin(tr, suh, svh), M));
}

// mode 0: fp32 out · 1: bf16 out · 2: y += (y given, fp32) — at yp with row stride ldy (0: out). ws empty → nullptr
// (the cluster path). No allocation here (graph capture).
void call(const P::Exl3Lin& w, const torch::Tensor& x, int kind, int mode, void* yp, int ldy, void* wp) {
  const int M = int(x.size(0)), ld = int(x.stride(0));
  TORCH_CHECK(x.stride(1) == 1 && x.size(1) == w.in, "x [M, in]");
  const bool f = x.scalar_type() == torch::kFloat32;
  const auto* xb = reinterpret_cast<const bf16*>(x.data_ptr());
  const float* xf = f ? x.data_ptr<float>() : nullptr;
  auto* y32 = static_cast<float*>(yp);
  auto* y16 = static_cast<bf16*>(yp);
  if (mode == 0) {
    if (f) P::exl3_linear(w, kind, xf, M, ld, y32, cur(), wp, ldy);
    else P::exl3_linear(w, kind, xb, M, ld, y32, cur(), wp, ldy);
  } else if (mode == 1) {
    if (f) P::exl3_linear(w, kind, xf, M, ld, y16, cur(), wp, ldy);
    else P::exl3_linear(w, kind, xb, M, ld, y16, cur(), wp, ldy);
  } else {
    if (f) P::exl3_linear_acc(w, kind, xf, M, ld, y32, cur(), wp, ldy);
    else P::exl3_linear_acc(w, kind, xb, M, ld, y32, cur(), wp, ldy);
  }
}
// y [M, out] contiguous and ws allocated by the caller
void into(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, int kind, int mode, torch::Tensor y,
          torch::Tensor ws) {
  const auto w = lin(tr, suh, svh);
  TORCH_CHECK(y.is_contiguous() && y.size(0) == x.size(0) && y.size(1) == w.out, "y [M, out]");
  call(w, x, kind, mode, y.data_ptr(), 0, ws.numel() ? ws.data_ptr() : nullptr);
}
// ldy 0: y [M, out]; else y [M, ldy] (sentinel outside the window [off, off + out)) — returned whole
torch::Tensor linear(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, int kind, int mode,
                     bool use_ws, c10::optional<torch::Tensor> y0, int ldy, int off) {
  const auto w = lin(tr, suh, svh);
  const int M = int(x.size(0));
  auto [y, yp] = out_buf(M, w.out, ldy, off, x.options().dtype(mode == 1 ? torch::kBFloat16 : torch::kFloat32),
                         mode == 2 ? y0 : c10::nullopt);
  torch::Tensor ws = use_ws ? ws_for(P::exl3_ws_bytes(w, M), x) : torch::empty({0}, x.options().dtype(torch::kUInt8));
  if (use_ws) ws.fill_(0xFF);  // poisoned scratch
  call(w, x, kind, mode, yp, ldy, use_ws ? ws.data_ptr() : nullptr);
  return y;
}

// op 0 exl3_linear2 → [ya, yb] bf16 · 1 _silu → [act] · 2 _round → [y fp32] · 3 _acc_bf16 (y0 given) → [y, yb];
// [] when not taken. ts: [tr, suh, svh] of a (and b for ops 0 / 1)
// ldy / off: every output [M, ldy] with the call's window at [off, off + out) (ldy 0: [M, out])
std::vector<torch::Tensor> pair(int op, std::vector<torch::Tensor> ta, std::vector<torch::Tensor> tb, torch::Tensor x,
                                int kind, c10::optional<torch::Tensor> y0, int ldy, int off) {
  const auto a = lin(ta[0], ta[1], ta[2]);
  const int M = int(x.size(0)), ld = int(x.stride(0));
  const auto* xb = reinterpret_cast<const bf16*>(x.data_ptr());
  auto bo = x.options().dtype(torch::kBFloat16), fo = x.options().dtype(torch::kFloat32);
  if (op <= 1) {
    const auto b = lin(tb[0], tb[1], tb[2]);
    auto ws = ws_for(P::exl3_ws_bytes2(a, b, M), x).fill_(0xFF);
    auto [ya, pa] = out_buf(M, a.out, ldy, off, bo, c10::nullopt);
    auto [yb, pb] = out_buf(M, b.out, ldy, off, bo, c10::nullopt);
    const bool t = op == 0 ? P::exl3_linear2(a, b, kind, xb, M, ld, static_cast<bf16*>(pa), static_cast<bf16*>(pb), cur(),
                                             ws.data_ptr(), ldy, ldy)
                           : P::exl3_linear2_silu(a, b, kind, xb, M, ld, static_cast<bf16*>(pa), cur(), ws.data_ptr(),
                                                  ldy);
    if (!t) return {};
    return op == 0 ? std::vector<torch::Tensor>{ya, yb} : std::vector<torch::Tensor>{ya};
  }
  auto ws = ws_for(P::exl3_ws_bytes(a, M), x).fill_(0xFF);
  if (op == 2) {
    auto [y, p] = out_buf(M, a.out, ldy, off, fo, c10::nullopt);
    if (!P::exl3_linear_round(a, kind, xb, M, ld, static_cast<float*>(p), cur(), ws.data_ptr(), ldy)) return {};
    return {y};
  }
  auto [y, p] = out_buf(M, a.out, ldy, off, fo, y0);
  auto [yb, pb] = out_buf(M, a.out, ldy, off, bo, c10::nullopt);
  if (!P::exl3_linear_acc_bf16(a, kind, xb, M, ld, static_cast<float*>(p), static_cast<bf16*>(pb), cur(), ws.data_ptr(),
                               ldy))
    return {};
  return {y, yb};
}

#ifdef PLUS_EXL3_LINEAR_N  // P1320 (a base library may not have it)
// exl3_linear_n over members ws[i] = [tr, suh, svh], xs[i] [M, in] (row stride ldx, unit column stride), ys[i] bf16
// [M, out] (row stride ldy: a window of a wider buffer is fine), one workspace (none allocated here: graph capture).
// Returns whether the call was taken.
bool into_n(std::vector<std::vector<torch::Tensor>> ws, std::vector<torch::Tensor> xs, std::vector<torch::Tensor> ys,
            torch::Tensor wsp) {
  const int n = int(ws.size());
  TORCH_CHECK(n >= 1 && n <= 4 && int(xs.size()) == n && int(ys.size()) == n, "1 … 4 members");
  std::vector<P::Exl3Lin> w(n);
  std::vector<P::Exl3Call> c(n);
  const int M = int(xs[0].size(0));
  for (int i = 0; i < n; ++i) {
    w[i] = lin(ws[i][0], ws[i][1], ws[i][2]);
    TORCH_CHECK(xs[i].stride(1) == 1 && xs[i].size(1) == w[i].in && xs[i].size(0) == M &&
                xs[i].scalar_type() == torch::kBFloat16, "x [M, in] bf16");
    TORCH_CHECK(ys[i].stride(1) == 1 && ys[i].size(1) == w[i].out && ys[i].size(0) == M &&
                ys[i].scalar_type() == torch::kBFloat16, "y [M, out] bf16");
    c[i] = P::Exl3Call{&w[i], reinterpret_cast<const bf16*>(xs[i].data_ptr()), int(xs[i].stride(0)),
                       reinterpret_cast<bf16*>(ys[i].data_ptr()), int(ys[i].stride(0))};
  }
  return P::exl3_linear_n(c.data(), n, 0, M, cur(), wsp.numel() ? wsp.data_ptr() : nullptr);
}
#ifdef PLUS_EXL3_PF2A
// P1403: exl3_linear_n at a kind (1: the prefill kind), members as into_n, xhs[i] the member's operand given (an empty
// tensor: x rotated by the call) — [M, in] fp16 contiguous
bool into_nk(std::vector<std::vector<torch::Tensor>> ws, std::vector<torch::Tensor> xs, std::vector<torch::Tensor> ys,
             torch::Tensor wsp, int kind, std::vector<torch::Tensor> xhs) {
  const int n = int(ws.size());
  TORCH_CHECK(n >= 1 && n <= 4 && int(xs.size()) == n && int(ys.size()) == n && int(xhs.size()) == n, "1 … 4 members");
  std::vector<P::Exl3Lin> w(n);
  std::vector<P::Exl3Call> c(n);
  const int M = int(ys[0].size(0));
  for (int i = 0; i < n; ++i) {
    w[i] = lin(ws[i][0], ws[i][1], ws[i][2]);
    TORCH_CHECK(ys[i].stride(1) == 1 && ys[i].size(1) == w[i].out && ys[i].size(0) == M &&
                ys[i].scalar_type() == torch::kBFloat16, "y [M, out] bf16");
    const bool given = xhs[i].numel() > 0;
    if (given) {
      TORCH_CHECK(xhs[i].is_contiguous() && xhs[i].size(0) == M && xhs[i].size(1) == w[i].in &&
                  xhs[i].scalar_type() == torch::kHalf, "xh [M, in] fp16");
    } else {
      TORCH_CHECK(xs[i].stride(1) == 1 && xs[i].size(1) == w[i].in && xs[i].size(0) == M &&
                  xs[i].scalar_type() == torch::kBFloat16, "x [M, in] bf16");
    }
    c[i] = P::Exl3Call{&w[i], given ? nullptr : reinterpret_cast<const bf16*>(xs[i].data_ptr()),
                       given ? 0 : int(xs[i].stride(0)), reinterpret_cast<bf16*>(ys[i].data_ptr()), int(ys[i].stride(0)),
                       given ? reinterpret_cast<const half*>(xhs[i].data_ptr()) : nullptr};
  }
  return P::exl3_linear_n(c.data(), n, kind, M, cur(), wsp.numel() ? wsp.data_ptr() : nullptr);
}
int64_t ws_bytes_pfn(std::vector<std::vector<torch::Tensor>> ws, int M) {
  std::vector<P::Exl3Lin> w;
  for (auto& t : ws) w.push_back(lin(t[0], t[1], t[2]));
  std::vector<const P::Exl3Lin*> p;
  for (auto& x : w) p.push_back(&x);
  return int64_t(P::exl3_ws_bytes_pfn(p.data(), int(p.size()), M));
}
#endif
int64_t ws_bytes_n(std::vector<std::vector<torch::Tensor>> ws, int M) {
  std::vector<P::Exl3Lin> w;
  for (auto& t : ws) w.push_back(lin(t[0], t[1], t[2]));
  std::vector<const P::Exl3Lin*> p;
  for (auto& x : w) p.push_back(&x);
  return int64_t(P::exl3_ws_bytes_n(p.data(), int(p.size()), M));
}
#endif
// the prefill kinds' GEMM alone on xh [M, in] fp16 into y [M, out] (bf16 or fp32): which 0 P1304, 1 P1314, 2 P1308;
// the rotation alone (x bf16 [M, in], any row stride → xh); a GEMM kernel's {regs, dyn smem, CTAs an SM, threads}
void gemm_only(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor xh, int which, torch::Tensor y) {
  const auto w = lin(tr, suh, svh);
  TORCH_CHECK(xh.scalar_type() == torch::kHalf && xh.is_contiguous() && xh.size(1) == w.in, "xh [M, in] fp16");
  TORCH_CHECK(y.is_contiguous() && y.size(0) == xh.size(0) && y.size(1) == w.out, "y [M, out]");
  const bool f = y.scalar_type() == torch::kFloat32;
  TORCH_CHECK(f || y.scalar_type() == torch::kBFloat16, "y fp32 / bf16");
  P::exl3d_gemm_only(w, which, reinterpret_cast<const half*>(xh.data_ptr()), int(xh.size(0)), y.data_ptr(), f, cur());
}
void rot_into(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, torch::Tensor xh) {
  const auto w = lin(tr, suh, svh);
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1 && x.size(1) == w.in, "x [M, in] bf16");
  TORCH_CHECK(xh.scalar_type() == torch::kHalf && xh.is_contiguous() && xh.size(0) == x.size(0) && xh.size(1) == w.in,
              "xh [M, in] fp16");
  P::exl3d_rot_only(w, reinterpret_cast<const bf16*>(x.data_ptr()), int(x.size(0)), int(x.stride(0)),
                    reinterpret_cast<half*>(xh.data_ptr()), cur());
}
#ifdef PLUS_EXL3_PFA
// P1321's rotation alone: x bf16 [M, in] → xh [M, in] fp16, its counters into cnt (int32, ≥ cdiv(M, 64))
void rot_ahead(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, torch::Tensor xh,
               torch::Tensor cnt) {
  const auto w = lin(tr, suh, svh);
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1 && x.size(1) == w.in, "x [M, in] bf16");
  TORCH_CHECK(xh.scalar_type() == torch::kHalf && xh.is_contiguous() && xh.size(0) == x.size(0) && xh.size(1) == w.in,
              "xh [M, in] fp16");
  TORCH_CHECK(cnt.scalar_type() == torch::kInt32 && cnt.numel() >= (x.size(0) + 63) / 64, "cnt int32");
  P::exl3d_rot_ahead(w, reinterpret_cast<const bf16*>(x.data_ptr()), int(x.size(0)), int(x.stride(0)),
                     reinterpret_cast<half*>(xh.data_ptr()), cnt.data_ptr<int>(), cur());
}
#endif
torch::Tensor rotate(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x) {
  const auto w = lin(tr, suh, svh);
  const int M = int(x.size(0));
  auto xh = torch::empty({M, w.in}, x.options().dtype(torch::kHalf));
  auto* o = reinterpret_cast<half*>(xh.data_ptr());
  if (x.scalar_type() == torch::kFloat32) P::exl3_rotate(w, x.data_ptr<float>(), M, int(x.stride(0)), o, cur());
  else P::exl3_rotate(w, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)), o, cur());
  return xh;
}
#if __has_include("kernels/exl3/q8_pf.cuh")  // the 8-bit kinds (a tree that has them; lib_check's base may not)
#define EXL3D_Q8 1
// the 8-bit kinds' operand (kind 2 int8 / 3 fp8): [xq [M, in] uint8 (q8_slot order), sz [in/128, M, 2] fp32 {s, zs}]
std::vector<torch::Tensor> rotate8(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, int kind) {
  const auto w = lin(tr, suh, svh);
  const int M = int(x.size(0));
  TORCH_CHECK(x.stride(1) == 1 && x.size(1) == w.in, "x [M, in]");
  auto xq = torch::empty({M, w.in}, x.options().dtype(torch::kUInt8));
  auto sz = torch::empty({w.in / 128, M, 2}, x.options().dtype(torch::kFloat32));
  auto* q = xq.data_ptr<uint8_t>();
  if (x.scalar_type() == torch::kFloat32)
    P::exl3_rotate8(w, kind, x.data_ptr<float>(), M, int(x.stride(0)), q, sz.data_ptr<float>(), cur());
  else P::exl3_rotate8(w, kind, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)), q, sz.data_ptr<float>(), cur());
  return {xq, sz};
}
#endif
#ifdef PLUS_EXL3_Q8_READY  // the 8-bit kinds with the operand given (a base library may not have them)
// rows [M, in + in/16] uint8 (the rows layout: [in] operand bytes, then in/128 {s, zs}): exl3_operand8 of columns
// [k0, k0 + nk) of x [M, in] written into `rows` (the other bytes untouched); pre 0 / 1 (relu² first)
void operand8(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, int kind, int k0, int nk, int pre,
              torch::Tensor rows) {
  const auto w = lin(tr, suh, svh);
  const int M = int(x.size(0));
  const long ld = w.in + w.in / 16;
  TORCH_CHECK(x.stride(1) == 1 && x.size(1) == w.in && x.scalar_type() == torch::kBFloat16, "x [M, in] bf16");
  TORCH_CHECK(rows.is_contiguous() && rows.scalar_type() == torch::kUInt8 && rows.size(0) == M && rows.size(1) == ld,
              "rows [M, in + in/16] uint8");
  auto* q = rows.data_ptr<uint8_t>();
  P::exl3_operand8(w, kind, reinterpret_cast<const bf16*>(x.data_ptr()) + k0, M, int(x.stride(0)), k0, nk, q, ld,
                   reinterpret_cast<float*>(q + w.in), ld, cur(), pre);
}
// y [M, out] (bf16 or fp32, contiguous, allocated by the caller: graph capture) from operand rows
void into_q8(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor rows, int kind, torch::Tensor y) {
  const auto w = lin(tr, suh, svh);
  const int M = int(rows.size(0));
  const long ld = w.in + w.in / 16;
  TORCH_CHECK(rows.is_contiguous() && rows.scalar_type() == torch::kUInt8 && rows.size(1) == ld, "rows [M, in + in/16]");
  TORCH_CHECK(y.is_contiguous() && y.size(0) == M && y.size(1) == w.out, "y [M, out]");
  const auto* q = rows.data_ptr<uint8_t>();
  const auto* z = reinterpret_cast<const float*>(q + w.in);
  if (y.scalar_type() == torch::kFloat32) P::exl3_linear_q8(w, kind, q, ld, z, ld, M, y.data_ptr<float>(), cur());
  else P::exl3_linear_q8(w, kind, q, ld, z, ld, M, reinterpret_cast<bf16*>(y.data_ptr()), cur());
}
#endif
torch::Tensor reconstruct(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, int how) {
  const auto w = lin(tr, suh, svh);
  auto wp = torch::empty({w.in, w.out}, tr.options().dtype(torch::kHalf));
  P::exl3_reconstruct(w, reinterpret_cast<half*>(wp.data_ptr()), cur(), how);
  return wp;
}

// ---- the base library (weak) ----
bool base_has() { return &exl3d_base::linear != nullptr && &exl3d_base::pair != nullptr; }
torch::Tensor base_linear(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, bool dec, int mode,
                         c10::optional<torch::Tensor> y0) {
  TORCH_CHECK(base_has(), "built without the base library's TU (test_exl3d.py --prep)");
  const auto w = lin(tr, suh, svh);
  const int M = int(x.size(0));
  exl3d_base::init();
  torch::Tensor y = mode == 2 ? y0.value().clone()
                              : torch::full({M, w.out}, -1e30, x.options().dtype(mode == 1 ? torch::kBFloat16 : torch::kFloat32));
  auto ws = ws_for(exl3d_base::ws_bytes(w.in, w.out, w.bits, M), x).fill_(0xFF);
  exl3d_base::linear(w.trellis, w.suh, w.svh, w.in, w.out, w.bits, x.data_ptr(), x.scalar_type() == torch::kFloat32, M,
                    int(x.stride(0)), mode, y.data_ptr(), dec, ws.data_ptr(), cur());
  return y;
}
std::vector<torch::Tensor> base_pair(int op, std::vector<torch::Tensor> ta, std::vector<torch::Tensor> tb,
                                    torch::Tensor x, bool dec, c10::optional<torch::Tensor> y0) {
  TORCH_CHECK(base_has(), "built without the base library's TU");
  const auto a = lin(ta[0], ta[1], ta[2]);
  const auto b = op <= 1 ? lin(tb[0], tb[1], tb[2]) : a;
  const int M = int(x.size(0));
  exl3d_base::init();
  const uint16_t* tr[2] = {a.trellis, b.trellis};
  const half* su[2] = {a.suh, b.suh};
  const half* sv[2] = {a.svh, b.svh};
  const int in[2] = {a.in, b.in}, out[2] = {a.out, b.out};
  auto bo = x.options().dtype(torch::kBFloat16), fo = x.options().dtype(torch::kFloat32);
  const size_t wsb = op <= 1 ? P::exl3_ws_bytes2(a, b, M) : P::exl3_ws_bytes(a, M);  // the base's (the same library)
  auto ws = ws_for(wsb, x).fill_(0xFF);
  torch::Tensor ya, yb;
  if (op == 0) ya = torch::full({M, a.out}, -1e30, bo), yb = torch::full({M, b.out}, -1e30, bo);
  else if (op == 1) ya = torch::full({M, a.out}, -1e30, bo);
  else if (op == 2) ya = torch::full({M, a.out}, -1e30, fo);
  else ya = y0.value().clone(), yb = torch::full({M, a.out}, -1e30, bo);
  if (!exl3d_base::pair(op, tr, su, sv, in, out, a.bits, x.data_ptr(), M, int(x.stride(0)), ya.data_ptr(),
                       yb.defined() ? yb.data_ptr() : nullptr, dec, ws.data_ptr(), cur()))
    return {};
  if (op == 1 || op == 2) return {ya};
  return {ya, yb};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("split", &P::exl3_split);
  m.def("init", &P::exl3_init);
  m.def("set_model", &set_model);
  m.def("force", &P::exl3_test_force);
  m.def("dk", &P::exl3_test_dk);
#ifdef PLUS_EXL3_DK16
  m.def("dk16", &P::exl3_test_dk16);
#endif
  m.def("ws_bytes", &ws_bytes);
  m.def("into", &into);
  m.def("linear", &linear, py::arg("tr"), py::arg("suh"), py::arg("svh"), py::arg("x"), py::arg("kind"), py::arg("mode"),
        py::arg("use_ws") = true, py::arg("y0") = py::none(), py::arg("ldy") = 0, py::arg("off") = 0);
  m.def("pair", &pair, py::arg("op"), py::arg("ta"), py::arg("tb"), py::arg("x"), py::arg("kind"),
        py::arg("y0") = py::none(), py::arg("ldy") = 0, py::arg("off") = 0);
  m.def("rotate", &rotate);
  m.def("gemm_only", &gemm_only);
  m.def("rot_into", &rot_into);
  m.def("kinfo", &P::exl3d_kinfo);
#ifdef PLUS_EXL3_PFA
  m.def("rot_ahead", &rot_ahead);
#endif
#ifdef PLUS_EXL3_LINEAR_N
  m.def("into_n", &into_n);
  m.def("ws_bytes_n", &ws_bytes_n);
#ifdef PLUS_EXL3_PF2A
  m.def("into_nk", &into_nk);
  m.def("ws_bytes_pfn", &ws_bytes_pfn);
#endif
#endif
#ifdef EXL3D_Q8
  m.def("rotate8", &rotate8);
  m.def("q8_slabs", &P::exl3_test_q8);
#endif
#ifdef PLUS_EXL3_Q8_READY
  m.def("operand8", &operand8);
  m.def("into_q8", &into_q8);
#endif
  m.def("reconstruct", &reconstruct);
  m.def("base_has", &base_has);
  m.def("base_linear", &base_linear, py::arg("tr"), py::arg("suh"), py::arg("svh"), py::arg("x"), py::arg("dec"),
        py::arg("mode"), py::arg("y0") = py::none());
  m.def("base_pair", &base_pair, py::arg("op"), py::arg("ta"), py::arg("tb"), py::arg("x"), py::arg("dec"),
        py::arg("y0") = py::none());
}
