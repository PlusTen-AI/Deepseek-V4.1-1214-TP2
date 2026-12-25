// Test binding for the common drafter library's kernels (kernels/dsk dsk.cu + dfl2.cu) — lib_check.py's dsk family:
// each DFlash-2 / DSpark kernel whose code changed for Mistral 5 Nano's drafter (the selector's `top`, the attention's
// row parts) at the shapes the engines before it run (top 16; ≤ 64 query rows a kv head), on caller-owned tensors, in
// the calls both the base's and this tree's headers have (no `top` argument: its default 16) — the two builds' outputs
// compared bitwise. Tensors: cuda, contiguous.
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <vector>

#include "kernels/dsk/dfl2.h"
#include "kernels/dsk/dsk.h"

namespace {
namespace n = PLUS_NS;
namespace d = PLUS_NS::dsk;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
T* P(torch::Tensor& t) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "tensor: cuda, contiguous");
  return reinterpret_cast<T*>(t.data_ptr());
}

// candidates: rec int32 [M][kSparseRec][2] (id, float bits of x) → pack [M][16][2], then merge of W such lists
// [M][W][16][2] → ids [M][16], x [M][16]
std::vector<torch::Tensor> cands(torch::Tensor rec, torch::Tensor all, int W, bool muse, bool pdl) {
  const int M = int(rec.size(0));
  auto pk = torch::empty({M, d::kSelTop, 2}, rec.options());
  d::cand_pack(P<n::SparseCand>(rec), M, P<d::Cand>(pk), st(), pdl, muse);
  auto ids = torch::empty({M, d::kSelTop}, rec.options());
  auto x = torch::empty({M, d::kSelTop}, rec.options().dtype(torch::kFloat32));
  d::cand_merge(P<d::Cand>(all), W, M, P<int>(ids), P<float>(x), st(), pdl);
  return {pk, ids, x};
}

// the selector of B sequences × N drafts (block, row0 1): ids int32 [B · block][16], anchor int32 [B], x fp32 [B · block]
// [16], hp bf16 [B · block][rank], the codebook rows given as tables pc / sc bf16 [V][rank] (take_rows) → pidx, sidx, S,
// the greedy walk (drafts, qp) and the drawn rows' q (sel_row at every t, a −inf [B][V] start)
std::vector<torch::Tensor> selector(torch::Tensor ids, torch::Tensor anchor, torch::Tensor x, torch::Tensor hp,
                                    torch::Tensor pc, torch::Tensor sc, int B, int block, bool muse, bool pdl) {
  const int N = block - 1, rank = int(hp.size(1)), T = d::kSelTop, n = B * N * T, V = int(pc.size(0));
  auto pidx = torch::empty({n}, ids.options()), sidx = torch::empty({n}, ids.options());
  d::sel_index(P<int>(ids), P<int>(anchor), B, block, 1, N, P<int>(pidx), P<int>(sidx), st(), pdl);
  auto prow = torch::empty({n, rank}, hp.options()), srow = torch::empty({n, rank}, hp.options());
  d::take_rows(P<n::bf16>(pc), rank, P<int>(pidx), n, P<n::bf16>(prow), st(), pdl);
  d::take_rows(P<n::bf16>(sc), rank, P<int>(sidx), n, P<n::bf16>(srow), st(), pdl);
  auto S = torch::empty({B * N, T, T}, x.options());
  d::sel_edges(P<n::bf16>(prow), P<n::bf16>(srow), P<float>(x), P<n::bf16>(hp), B, block, 1, N, rank, P<float>(S), st(),
               pdl, muse);
  auto prev = anchor.clone(), drafts = torch::empty({B, N}, ids.options());
  auto qp = torch::empty({B, N}, x.options());
  auto q = torch::full({B, V}, -INFINITY, x.options()), old = torch::full({B, T}, -1, ids.options());
  auto qs = torch::empty({N, B, V}, x.options());
  for (int t = 0; t < N; t++) {
    d::sel_row(P<float>(S), P<int>(ids), P<int>(prev), B, block, 1, N, t, P<float>(q), V, P<int>(old), st(), pdl);
    qs[t].copy_(q);
    d::sel_pick(P<float>(S), P<int>(ids), B, block, 1, N, t, N, P<int>(prev), P<int>(drafts), P<float>(qp), st(), pdl);
  }
  return {pidx, sidx, S, drafts, qp, qs};
}

// the block attention: q bf16 [B · block][nqh · 128], cache rows uint8 [B slots][rows][row bytes] of one layer (ring
// `ring` rows or positional), seq int32 [B][2] (slot, pos) → o bf16 [B · block][nqh · 128]
torch::Tensor attn(torch::Tensor q, torch::Tensor seq, torch::Tensor cache, int block, int grp, int kvh, bool kf8,
                   bool vf8, int ring, int causal, int window, bool row_window, int hmax, bool pdl) {
  const int B = int(seq.size(0)), nqh = kvh * grp;
  d::Caches c{};
  c.l[0] = d::Cache{P<uint8_t>(cache), cache.size(1) * cache.size(2), ring};
  c.kvh = kvh, c.kf8 = kf8, c.vf8 = vf8;
  auto ws = torch::empty({int64_t(d::attn_ws(B, kvh, block * grp))}, cache.options());
  auto o = torch::empty({B * block, nqh * 128}, q.options());
  d::attn(P<n::bf16>(q), nqh * 128, P<d::Seq>(seq), B, block, grp, c, 0, causal != 0, window, hmax, P<void>(ws),
          P<n::bf16>(o), st(), pdl, row_window);
  return o;
}

// the conv (unchanged; a control): x / coef bf16, base bf16 [2][2][H] → y
torch::Tensor conv(torch::Tensor x, torch::Tensor coef, int side, torch::Tensor base, int block, int group, bool muse,
                   bool pdl) {
  const int M = int(x.size(0)), H = int(x.size(1));
  auto y = torch::empty_like(x);
  d::conv2(P<n::bf16>(x), P<n::bf16>(coef), side, P<n::bf16>(base) + size_t(side) * 2 * H, M, block, H, group,
           P<n::bf16>(y), st(), pdl, muse);
  return y;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cands", &cands);
  m.def("selector", &selector);
  m.def("attn", &attn);
  m.def("conv", &conv);
  m.def("rec_len", []() { return n::kSparseRec; });
  m.def("row_bytes", [](int kvh, bool kf8, bool vf8) { return d::cache_row_bytes(kvh, kf8, vf8); });
}
