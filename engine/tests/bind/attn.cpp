// attn.cpp — test binding of the attention family (engine/src/kernels/attn: csa.cu K3, indexer.cu K4) for
// tests/test_attn.py: every call of csa.h / indexer.h on caller-owned tensors. Rows: int32 [M, 6] (CsaRow), sequences:
// int32 [B, 4] (idxsel::Seq); an empty tensor stands for a null pointer.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/attn/csa.h"
#include "kernels/attn/indexer.h"
#include "model/patches.h"

namespace {
using namespace PLUS_NS;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <typename T>
T* P(const torch::Tensor& t) {
  return t.numel() ? reinterpret_cast<T*>(t.data_ptr()) : nullptr;
}
const CsaRow* R(const torch::Tensor& t) {
  TORCH_CHECK(t.dtype() == torch::kInt32 && t.dim() == 2 && t.size(1) == 6 && t.is_contiguous(), "rows: int32 [M, 6]");
  return reinterpret_cast<const CsaRow*>(t.data_ptr<int>());
}
const idxsel::Seq* S(const torch::Tensor& t) {
  TORCH_CHECK(t.dtype() == torch::kInt32 && t.dim() == 2 && t.size(1) == 4 && t.is_contiguous(), "seqs: int32 [B, 4]");
  return reinterpret_cast<const idxsel::Seq*>(t.data_ptr<int>());
}
RingView ring_of(const torch::Tensor& ring) {  // [slots, kWinRing, 528] uint8
  RingView v;
  v.base = ring.data_ptr<uint8_t>(), v.stride = ring.stride(0), v.rows = int(ring.size(1)), v.row = int(ring.size(2));
  return v;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("kWinRing") = kWinRing;
  m.attr("kCsaStateRows") = kCsaStateRows;
  m.attr("kCsaStateFloats") = kCsaStateFloats;
  m.def("sync", [] { cudaDeviceSynchronize(); });
  m.def("patch", [](const std::string& name, bool on) { patch::set(name, on); });
  m.def("rope_tables", [](torch::Tensor rows, torch::Tensor win, torch::Tensor cmp, torch::Tensor grp) {
    csa_rope_tables(R(rows), int(rows.size(0)), P<float2>(win), P<float2>(cmp), P<float2>(grp), st());
  });
  m.def("q_rope", [](torch::Tensor q, int H, torch::Tensor rows, torch::Tensor cs) {
    csa_q_rope(P<bf16>(q), q.stride(0), H, R(rows), P<float2>(cs), int(rows.size(0)), st());
  });
  m.def("kv_rows", [](torch::Tensor kv, torch::Tensor normw, torch::Tensor rows, torch::Tensor cs, torch::Tensor staged) {
    csa_kv_rows(P<bf16>(kv), kv.stride(0), P<bf16>(normw), R(rows), P<float2>(cs), int(rows.size(0)), P<uint8_t>(staged),
                st());
  });
  m.def("ring_store", [](torch::Tensor staged, torch::Tensor rows, torch::Tensor ring) {
    csa_ring_store(P<uint8_t>(staged), R(rows), int(rows.size(0)), ring_of(ring), st());
  });
  // comp [slots, n, 288], keys [slots, n, 68] uint8; state [slots, kCsaStateFloats] fp32
  m.def("compress", [](int ratio, torch::Tensor kvs, torch::Tensor kv1, torch::Tensor norm, torch::Tensor wk,
                       torch::Tensor knorm, torch::Tensor rows, torch::Tensor cs_cmp, torch::Tensor cs_grp,
                       torch::Tensor comp, torch::Tensor keys, torch::Tensor state) {
    CmpW w;
    w.norm = P<bf16>(norm), w.wk = P<bf16>(wk), w.knorm = P<bf16>(knorm);
    CmpCache c;
    c.comp = P<uint8_t>(comp), c.comp_stride = comp.stride(0), c.keys = P<uint8_t>(keys), c.key_stride = keys.stride(0);
    c.state = P<float>(state), c.state_stride = state.numel() ? state.stride(0) : 0;
    const long ld = ratio == 2 ? kvs.stride(0) : kv1.stride(0);
    csa_compress(ratio, P<float>(kvs), P<bf16>(kv1), ld, w, R(rows), P<float2>(cs_cmp), P<float2>(cs_grp),
                 int(rows.size(0)), c, st());
  });
  m.def("attn_ws_bytes", [](int M) { return (int64_t)csa_attn_ws_bytes(M); });
  m.def("attn", [](torch::Tensor q, torch::Tensor staged, torch::Tensor ring, torch::Tensor comp, torch::Tensor idx,
                   torch::Tensor cnt, torch::Tensor sink, torch::Tensor cs, torch::Tensor o, torch::Tensor rows,
                   bool prefill, torch::Tensor ws, bool q_raw) {
    CsaAttn a;
    a.q_raw = q_raw;  // P4907
    a.q = P<bf16>(q), a.ldq = q.stride(0), a.staged = P<uint8_t>(staged), a.ring = ring_of(ring);
    a.comp = P<uint8_t>(comp), a.comp_stride = comp.numel() ? comp.stride(0) : 0;
    a.idx = P<int>(idx), a.cnt = P<int>(cnt), a.ldi = idx.numel() ? int(idx.stride(0)) : kCsaListLd;
    a.sink = P<float>(sink), a.cs = P<float2>(cs), a.o = P<bf16>(o), a.ldo = o.stride(0);
    csa_attn(a, R(rows), int(rows.size(0)), prefill, P<float>(ws), size_t(ws.numel()) * 4, st());
  }, pybind11::arg("q"), pybind11::arg("staged"), pybind11::arg("ring"), pybind11::arg("comp"), pybind11::arg("idx"), pybind11::arg("cnt"), pybind11::arg("sink"),
     pybind11::arg("cs"), pybind11::arg("o"), pybind11::arg("rows"), pybind11::arg("prefill"), pybind11::arg("ws"), pybind11::arg("q_raw") = false);
  // P4760: the prefill kind with the wo_a operands instead of o — xh [4, rows, 4096] fp16, suh [4, 4096] fp16
  m.def("attn_xh", [](torch::Tensor q, torch::Tensor staged, torch::Tensor ring, torch::Tensor comp, torch::Tensor idx,
                      torch::Tensor cnt, torch::Tensor sink, torch::Tensor cs, torch::Tensor xh, torch::Tensor suh,
                      torch::Tensor rows, torch::Tensor ws) {
    CsaAttn a;
    a.q = P<bf16>(q), a.ldq = q.stride(0), a.staged = P<uint8_t>(staged), a.ring = ring_of(ring);
    a.comp = P<uint8_t>(comp), a.comp_stride = comp.numel() ? comp.stride(0) : 0;
    a.idx = P<int>(idx), a.cnt = P<int>(cnt), a.ldi = idx.numel() ? int(idx.stride(0)) : kCsaListLd;
    a.sink = P<float>(sink), a.cs = P<float2>(cs), a.o = nullptr;
    TORCH_CHECK(xh.is_contiguous() && xh.size(0) == 4 && xh.size(2) == kOGroupIn && xh.scalar_type() == torch::kHalf, "xh");
    TORCH_CHECK(suh.is_contiguous() && suh.size(0) == 4 && suh.size(1) == kOGroupIn && suh.scalar_type() == torch::kHalf, "suh");
    a.xh = reinterpret_cast<half*>(xh.data_ptr()), a.xh_gs = xh.stride(0);
    for (int j = 0; j < 4; j++) a.suh[j] = reinterpret_cast<const half*>(suh.data_ptr()) + j * kOGroupIn;
    csa_attn(a, R(rows), int(rows.size(0)), true, P<float>(ws), size_t(ws.numel()) * 4, st());
  });
  // P4962: the pair call (P4960's 64-head rows) — q0 / q1 the halves' q (row stride as given), xh0 / xh1 [4, rows,
  // 4096] fp16 (the same layout), suh0 / suh1 [4, 4096], sink0 / sink1 [32]
  m.def("attn_xh_pair", [](torch::Tensor q0, torch::Tensor q1, torch::Tensor staged, torch::Tensor ring,
                           torch::Tensor comp, torch::Tensor idx, torch::Tensor cnt, torch::Tensor sink0,
                           torch::Tensor sink1, torch::Tensor cs, torch::Tensor xh0, torch::Tensor xh1,
                           torch::Tensor suh0, torch::Tensor suh1, torch::Tensor rows) {
    CsaAttn a[2];
    torch::Tensor q[2] = {q0, q1}, sk[2] = {sink0, sink1}, xh[2] = {xh0, xh1}, su[2] = {suh0, suh1};
    for (int h = 0; h < 2; h++) {
      a[h].q = P<bf16>(q[h]), a[h].ldq = q[h].stride(0), a[h].staged = P<uint8_t>(staged), a[h].ring = ring_of(ring);
      a[h].comp = P<uint8_t>(comp), a[h].comp_stride = comp.numel() ? comp.stride(0) : 0;
      a[h].idx = P<int>(idx), a[h].cnt = P<int>(cnt), a[h].ldi = idx.numel() ? int(idx.stride(0)) : kCsaListLd;
      a[h].sink = P<float>(sk[h]), a[h].cs = P<float2>(cs), a[h].o = nullptr;
      TORCH_CHECK(xh[h].is_contiguous() && xh[h].size(0) == 4 && xh[h].size(2) == kOGroupIn &&
                  xh[h].scalar_type() == torch::kHalf, "xh");
      TORCH_CHECK(su[h].is_contiguous() && su[h].size(0) == 4 && su[h].size(1) == kOGroupIn, "suh");
      a[h].xh = reinterpret_cast<half*>(xh[h].data_ptr()), a[h].xh_gs = xh[h].stride(0);
      for (int j = 0; j < 4; j++) a[h].suh[j] = reinterpret_cast<const half*>(su[h].data_ptr()) + j * kOGroupIn;
    }
    csa_attn_p4619_pair(a[0], a[1], R(rows), int(rows.size(0)), st());
  });
  m.def("idx_test_pfc", [](int form) { idx_test_pfc(form); });  // P4964's score kernel (0 k_score_d, 1 k_score)
  m.def("idx_q_prep", [](torch::Tensor qi, torch::Tensor wp, torch::Tensor rows, torch::Tensor cs, torch::Tensor q,
                         torch::Tensor w) {
    IdxQ iq;
    iq.q = P<uint8_t>(q), iq.w = P<float>(w);
    idx_q_prep(P<bf16>(qi), qi.stride(0), P<bf16>(wp), wp.stride(0), R(rows), P<float2>(cs), int(rows.size(0)), iq,
               st());
  });
  auto run_of = [](int ratio, torch::Tensor keys, torch::Tensor q, torch::Tensor w, torch::Tensor rows,
                   torch::Tensor seqs, int max_pos, torch::Tensor cand, torch::Tensor blocks) {
    IdxRun a;
    a.ratio = ratio, a.keys = P<uint8_t>(keys), a.key_stride = keys.stride(0);
    a.q.q = P<uint8_t>(q), a.q.w = P<float>(w), a.rows = R(rows);
    a.seqs = seqs.numel() ? S(seqs) : nullptr, a.B = int(seqs.size(0)), a.max_pos = max_pos;
    a.cand = reinterpret_cast<const idxsel::Cand*>(P<int>(cand)), a.ldc = kCandBlocks;  // [M, 2048, 2] int32
    a.blocks = reinterpret_cast<idxsel::Cand*>(P<int>(blocks));
    return a;
  };
  m.def("idx_ws_bytes", [](int ratio, bool blocks, bool cand, int M, int max_pos, int pass_rows) {
    return (int64_t)idx_ws_bytes(ratio, blocks, cand, M, max_pos, pass_rows);
  });
  m.def("idx_run", [run_of](int ratio, torch::Tensor keys, torch::Tensor q, torch::Tensor w, torch::Tensor rows,
                            torch::Tensor seqs, int max_pos, torch::Tensor cand, torch::Tensor blocks, torch::Tensor idx,
                            torch::Tensor cnt, torch::Tensor ws, bool prefill, torch::Tensor qi, torch::Tensor wp,
                            torch::Tensor cs, torch::Tensor test_L) {
    IdxRun a = run_of(ratio, keys, q, w, rows, seqs, max_pos, cand, blocks);
    a.idx = P<int>(idx), a.cnt = P<int>(cnt), a.prefill = prefill;
    if (qi.defined() && qi.numel()) {  // the raw query inputs: idx_run prepares q itself (P4950: one launch)
      a.qi = P<bf16>(qi), a.ldqi = qi.stride(0), a.wp = P<bf16>(wp), a.ldwp = wp.stride(0), a.cs = P<float2>(cs);
    }
    if (test_L.defined() && test_L.numel()) a.test_L = P<float>(test_L), a.test_ldl = int(test_L.stride(0));
    idx_run(a, int(rows.size(0)), P<uint8_t>(ws), size_t(ws.numel()), st());
  }, pybind11::arg("ratio"), pybind11::arg("keys"), pybind11::arg("q"), pybind11::arg("w"), pybind11::arg("rows"),
     pybind11::arg("seqs"), pybind11::arg("max_pos"), pybind11::arg("cand"), pybind11::arg("blocks"),
     pybind11::arg("idx"), pybind11::arg("cnt"), pybind11::arg("ws"), pybind11::arg("prefill") = false,
     // (defaults: empty tensors — an undefined torch::Tensor default does not convert back from Python)
     pybind11::arg("qi") = torch::empty({0}), pybind11::arg("wp") = torch::empty({0}), pybind11::arg("cs") = torch::empty({0}),
     pybind11::arg("test_L") = torch::empty({0}));
  m.def("idx_scores", [run_of](int ratio, torch::Tensor keys, torch::Tensor q, torch::Tensor w, torch::Tensor rows,
                               int max_pos, torch::Tensor cand, int r0, int n, torch::Tensor L, torch::Tensor Lb,
                               torch::Tensor nc, bool prefill) {
    IdxRun a = run_of(ratio, keys, q, w, rows, torch::empty({0, 4}, torch::kInt32), max_pos, cand,
                      torch::empty({0}, torch::kInt32));
    a.prefill = prefill;
    idx_scores(a, r0, n, P<float>(L), int(L.stride(0)), P<float>(Lb), Lb.numel() ? int(Lb.stride(0)) : 0, P<int>(nc),
               st());
  }, pybind11::arg("ratio"), pybind11::arg("keys"), pybind11::arg("q"), pybind11::arg("w"), pybind11::arg("rows"),
     pybind11::arg("max_pos"), pybind11::arg("cand"), pybind11::arg("r0"), pybind11::arg("n"), pybind11::arg("L"),
     pybind11::arg("Lb"), pybind11::arg("nc"), pybind11::arg("prefill") = false);
}
