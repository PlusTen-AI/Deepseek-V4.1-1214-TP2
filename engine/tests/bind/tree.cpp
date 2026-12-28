// tree.cpp — engine/tests/test_tree.py: P813 spec_tree's rounds (core/spec Spec::round with side candidates, core/tree.h)
// with a stand-in target and drafter on one GPU — the target's logits of a prefix and the drafter's are fixed
// hash-seeded functions of the prefix (no weights), so a round's rows can be checked against the path each one stands
// for, and whole replies against plain decoding.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "core/log.h"
#include "core/spec.h"
#include "kernels/sample/sample.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {

cudaStream_t st() { return at::cuda::getCurrentCUDAStream(); }
void sync() { CUDA_CHECK(cudaStreamSynchronize(st())); }

uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// logits of a prefix: target (salt 1) scale·(u − ½)·2; the drafter (salt 2): the target's + nz·noise
void logits(const std::vector<int>& pre, int V, uint64_t world, uint64_t salt, float scale, float* out) {
  uint64_t h = mix(world ^ salt);
  for (int t : pre) h = mix(h ^ uint64_t(t + 1));
  for (int v = 0; v < V; v++) out[v] = scale * (float(mix(h ^ uint64_t(v) << 20) >> 40) / 16777216.f * 2.f - 1.f);
}
struct Model {
  int V;
  uint64_t world;
  float scale, nz;
  std::vector<float> p(const std::vector<int>& pre) const {
    std::vector<float> x(static_cast<size_t>(V));
    logits(pre, V, world, 1, scale, x.data());
    return x;
  }
  std::vector<float> q(const std::vector<int>& pre) const {
    std::vector<float> x = p(pre), n(static_cast<size_t>(V));
    logits(pre, V, world, 2, nz, n.data());
    for (int v = 0; v < V; v++) x[size_t(v)] += n[size_t(v)];
    return x;
  }
};

// The stand-in drafter: spine of nd drafts — drawn from q (temperature only, sample_rows, the q rows into sp.qs) when
// prob and the sequence samples, else the argmax of q — then side candidates: at the root and every spine node the
// `width` best tokens of q but the spine child, under each of them its best child (depth ≤ nd), conf = softmax(q / τ)
void draft(Spec& sp, const Model& m, SpecSeq& q, const std::vector<int>& hist, int nd, bool prob, int width,
           float* qrow_dev, int* tok_dev, float* prob_dev, float* tf, int* ti, uint64_t* tu) {
  q.drafts.clear(), q.qp.clear(), q.conf.clear(), q.side.clear(), q.side_use.clear();
  sp.qd[q.slot] = Spec::QDraw{};
  const bool pr = prob && q.temp > 0.f;
  const float tau = q.temp > 0.f ? q.temp : 1.f;
  std::vector<int> pre = hist;
  auto soft = [&](const std::vector<float>& x, int v) {
    double mx = -1e30, z = 0;
    for (float a : x) mx = std::max(mx, double(a));
    for (float a : x) z += std::exp((double(a) - mx) / tau);
    return float(std::exp((double(x[size_t(v)]) - mx) / tau) / z);
  };
  std::vector<std::vector<float>> qs;
  for (int j = 0; j < nd; j++) {
    const std::vector<float> x = m.q(pre);
    int d;
    if (pr) {  // drawn: sample_rows at the temperature only, the row kept as the accept's q
      float* row = sp.qs + (size_t(q.slot) * sp.ndraft() + j) * m.V;
      CUDA_CHECK(cudaMemcpyAsync(row, x.data(), size_t(m.V) * 4, cudaMemcpyHostToDevice, st()));
      tf[0] = q.temp, tf[1] = 1.f, tf[2] = 0.f, ti[0] = 0, tu[0] = q.seed ^ 0x5555, tu[1] = 1ull << 63 | uint64_t(q.pos) << 4 | uint64_t(j);
      CUDA_CHECK(cudaMemcpyAsync(qrow_dev, tf, 12, cudaMemcpyHostToDevice, st()));
      CUDA_CHECK(cudaMemcpyAsync(tok_dev, ti, 4, cudaMemcpyHostToDevice, st()));
      CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint64_t*>(tok_dev + 4), tu, 16, cudaMemcpyHostToDevice, st()));
      sample_rows(row, 1, m.V, qrow_dev, tok_dev, qrow_dev + 1, qrow_dev + 2, reinterpret_cast<uint64_t*>(tok_dev + 4),
                  reinterpret_cast<uint64_t*>(tok_dev + 4) + 1, tok_dev + 8, prob_dev, st());
      int t = 0;
      CUDA_CHECK(cudaMemcpyAsync(&t, tok_dev + 8, 4, cudaMemcpyDeviceToHost, st()));
      sync();
      d = t;
    } else {
      d = int(std::max_element(x.begin(), x.end()) - x.begin());
    }
    q.drafts.push_back(d), q.qp.push_back(soft(x, d));
    pre.push_back(d);
  }
  if (pr) sp.qd[q.slot] = Spec::QDraw{true, q.temp, 1.f, 0.f, 0};
  if (width <= 0) return;
  const int K = nd;
  pre = hist;
  for (int j = 0; j <= K; j++) {
    const std::vector<float> x = m.q(pre);
    std::vector<int> ord(static_cast<size_t>(m.V));
    for (int v = 0; v < m.V; v++) ord[size_t(v)] = v;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return x[size_t(a)] > x[size_t(b)]; });
    int n = 0;
    for (int v : ord) {
      if (n >= width) break;
      if (j < K && v == q.drafts[size_t(j)]) continue;
      if (j + 1 > nd) break;
      const int par = j;  // the root / spine node j
      q.side.tok.push_back(v), q.side.par.push_back(par), q.side.dep.push_back(j + 1);
      q.side.c.push_back(soft(x, v)), q.side.v.push_back(soft(x, v));
      n++;
      if (j + 2 <= nd) {  // its best child
        std::vector<int> p2 = pre;
        p2.push_back(v);
        const std::vector<float> y = m.q(p2);
        const int c = int(std::max_element(y.begin(), y.end()) - y.begin());
        const int me = K + int(q.side.size());  // (node id of the side node just added)
        q.side.tok.push_back(c), q.side.par.push_back(me), q.side.dep.push_back(j + 2);
        q.side.c.push_back(soft(y, c)), q.side.v.push_back(soft(y, c));
      }
    }
    if (j < K) pre.push_back(q.drafts[size_t(j)]);
  }
}

// B sequences from context [b % V, 3] (same_ctx: [1, 3]), ntok tokens each by speculative rounds (tree: side candidates on; gumbel: P811;
// prob: drawn drafts) → [B][ntok] tokens, then the stats (rounds, side rows, kept side rows, tree sequence-rounds) and
// whether every tree_verify row's path, position and anc bits checked out
std::vector<torch::Tensor> tree_run(int64_t V, int64_t B, int64_t ntok, double temp, int64_t top_k, double top_p,
                                    int64_t seed, bool tree, bool gumbel, bool prob, int64_t width, double nz,
                                    int64_t nd, int64_t world, bool same_ctx, int64_t walk) {
  const Model m{int(V), uint64_t(world), 4.f, float(nz)};
  Spec sp(8, 64, 8, int(V), st());
  sp.gumbel = gumbel;
  sp.qs_alloc();
  float* qrow = nullptr;
  int* tok = nullptr;
  float* prob_d = nullptr;
  CUDA_CHECK(cudaMalloc(&qrow, 64));
  CUDA_CHECK(cudaMalloc(&tok, 64));
  CUDA_CHECK(cudaMalloc(&prob_d, 64));
  float tf[4];
  int ti[4];
  uint64_t tu[2];
  auto buf = torch::empty({64, V}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  std::vector<SpecSeq> q(static_cast<size_t>(B));
  std::vector<std::vector<int>> hist(static_cast<size_t>(B)), outt(static_cast<size_t>(B));
  std::vector<SpecSeq*> v;
  for (int b = 0; b < B; b++) {
    hist[size_t(b)] = {same_ctx ? 1 : int(b) % int(V), 3};  // the context; its last token = `last`
    q[size_t(b)].slot = b, q[size_t(b)].pos = 50 + 10 * b, q[size_t(b)].last = 3, q[size_t(b)].src_ok = true;
    q[size_t(b)].temp = float(temp), q[size_t(b)].top_k = int(top_k), q[size_t(b)].top_p = float(top_p);
    q[size_t(b)].seed = uint64_t(seed) * 1000 + uint64_t(b);
    v.push_back(&q[size_t(b)]);
  }
  bool rows_ok = true;
  SpecTarget tg;
  tg.reserve = [](const std::vector<int>&, const std::vector<long>&) {};
  // (b: the call's sequence index; its slot = its index in q / hist)
  auto fill = [&](const std::vector<int>& in, const std::vector<int>& sl, const std::vector<int>& ss,
                  const std::function<std::vector<int>(int, int)>& path) {
    const int M = int(in.size());
    std::vector<float> h(size_t(M) * V);
    for (int b = 0; b < int(ss.size()) - 1; b++)
      for (int r = ss[size_t(b)]; r < ss[size_t(b) + 1]; r++) {
        std::vector<int> pre = hist[size_t(sl[size_t(b)])];
        for (int x : path(b, r)) pre.push_back(x);
        const std::vector<float> x = m.p(pre);
        std::copy(x.begin(), x.end(), h.begin() + size_t(r) * V);
      }
    CUDA_CHECK(cudaMemcpyAsync(buf.data_ptr<float>(), h.data(), h.size() * 4, cudaMemcpyHostToDevice, st()));
    return buf.data_ptr<float>();
  };
  tg.verify = [&](const std::vector<int>& in, const std::vector<int>&, const std::vector<int>& sl, const std::vector<int>& ss,
                  bool) -> const float* {
    return fill(in, sl, ss, [&](int b, int r) { return std::vector<int>(in.begin() + ss[size_t(b)] + 1, in.begin() + r + 1); });
  };
  tg.tree_verify = [&](const std::vector<int>& in, const std::vector<int>& pos, const std::vector<int>& sl,
                       const std::vector<int>& ss, const SpecTree& tr) -> const float* {
    return fill(in, sl, ss, [&](int b, int r) {
      std::vector<int> p;
      uint64_t bits = 0;
      int x = r, d = 0;
      while (x >= 0 && x != ss[size_t(b)]) bits |= 1ull << (x - ss[size_t(b)]), p.push_back(in[size_t(x)]), x = tr.par[size_t(x)], d++;
      if (x == ss[size_t(b)]) bits |= 1ull;
      std::reverse(p.begin(), p.end());
      rows_ok &= x == ss[size_t(b)] && tr.depth[size_t(r)] == d && pos[size_t(r)] == q[size_t(sl[size_t(b)])].pos + d &&
                 tr.anc[size_t(r)] == bits;
      return p;
    });
  };
  tg.commit = [](const std::vector<SpecSeq*>&, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&) {};
  tg.tree_commit = [&](const std::vector<SpecSeq*>&, const std::vector<int>&, const std::vector<int>& n,
                       const std::vector<int>& keep, const std::vector<std::vector<int>>& path) {
    for (size_t b = 0; b < path.size(); b++) {
      rows_ok &= int(path[b].size()) == keep[b] && path[b][0] == 0;
      for (size_t j = 1; j < path[b].size(); j++) rows_ok &= path[b][j] > path[b][j - 1] && path[b][j] < n[b];
    }
  };
  tg.draft = [](const std::vector<SpecSeq*>&) {};
  if (walk > 0)  // a lengths rule: the spine cut `walk` drafts short, those drafts as walk rows (P813 kw), every side
    tg.lengths = [walk](const std::vector<SpecSeq*>& qs) {
      std::vector<int> n;
      for (SpecSeq* s : qs) {
        const int k = std::max(0, int(s->drafts.size()) - int(walk));
        n.push_back(k), s->spine_walk = int(s->drafts.size()) - k, s->side_use.clear();
        for (int i = 0; i < int(s->side.size()); i++) s->side_use.push_back(i);
      }
      return n;
    };
  if (!tree) tg.tree_verify = nullptr, tg.tree_commit = nullptr;
  long rounds = 0;
  for (;;) {
    std::vector<SpecSeq*> go;
    for (int b = 0; b < B; b++)
      if (int(outt[size_t(b)].size()) < ntok) go.push_back(&q[size_t(b)]);
    if (go.empty()) break;
    for (SpecSeq* s : go) draft(sp, m, *s, hist[size_t(s->slot)], int(nd), prob, tree ? int(width) : 0, qrow, tok, prob_d, tf, ti, tu);
    const auto out = sp.round(tg, go, false, false, 0.f);
    rounds++;
    for (size_t i = 0; i < go.size(); i++) {
      const int b = go[i]->slot;
      for (int t : out[i]) hist[size_t(b)].push_back(t), outt[size_t(b)].push_back(t);
    }
  }
  sync();
  cudaFree(qrow), cudaFree(tok), cudaFree(prob_d);
  std::vector<int> flat;
  for (int b = 0; b < B; b++) flat.insert(flat.end(), outt[size_t(b)].begin(), outt[size_t(b)].begin() + ntok);
  auto ti32 = torch::dtype(torch::kInt32);
  return {torch::tensor(flat, ti32).view({B, ntok}),
          torch::tensor(std::vector<int64_t>{rounds, sp.stats.side_rows, sp.stats.side_kept, sp.stats.tree_seqs,
                                             long(rows_ok), sp.stats.emitted}, torch::dtype(torch::kInt64))};
}

// the target's logits of a prefix (the test's exact law and its plain decoding)
torch::Tensor tree_logits(std::vector<int64_t> pre, int64_t V, int64_t world) {
  const Model m{int(V), uint64_t(world), 4.f, 0.f};
  std::vector<int> p(pre.begin(), pre.end());
  const std::vector<float> x = m.p(p);
  return torch::tensor(x, torch::dtype(torch::kFloat32));
}

// plain P811 decoding: the token at position P = sample_rows_gumbel of the target row of the prefix before it, seed
// (q.seed ^ xr_first), ctr P — ntok tokens of sequence b (as tree_run sets it up)
torch::Tensor gumbel_plain(int64_t V, int64_t b, int64_t ntok, double temp, int64_t top_k, double top_p, int64_t seed,
                           int64_t world) {
  const Model m{int(V), uint64_t(world), 4.f, 0.f};
  std::vector<int> hist{int(b) % int(V), 3}, out;
  float* row = nullptr;
  CUDA_CHECK(cudaMalloc(&row, size_t(V) * 4 + 256));
  float* pf = row + V;
  void* ws = nullptr;
  CUDA_CHECK(cudaMalloc(&ws, gumbel_ws_bytes(1)));
  long pos = 50 + 10 * b;
  for (int i = 0; i < ntok; i++) {
    const std::vector<float> x = m.p(hist);
    CUDA_CHECK(cudaMemcpyAsync(row, x.data(), size_t(V) * 4, cudaMemcpyHostToDevice, st()));
    float h[3] = {float(temp), float(top_p), 0.f};
    int k = int(top_k);
    uint64_t s2[2] = {uint64_t(seed) * 1000 + uint64_t(b), uint64_t(pos + 1)};
    CUDA_CHECK(cudaMemcpyAsync(pf, h, 12, cudaMemcpyHostToDevice, st()));
    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<int*>(pf + 4), &k, 4, cudaMemcpyHostToDevice, st()));
    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint64_t*>(pf + 8), s2, 16, cudaMemcpyHostToDevice, st()));
    sample_rows_gumbel(row, 1, int(V), pf, reinterpret_cast<int*>(pf + 4), pf + 1, pf + 2, reinterpret_cast<uint64_t*>(pf + 8),
                       reinterpret_cast<uint64_t*>(pf + 8) + 1, reinterpret_cast<int*>(pf + 16),
                       temp > 0 && (top_k > 0 || top_p < 1.0), ws, st());
    int t = 0;
    CUDA_CHECK(cudaMemcpyAsync(&t, pf + 16, 4, cudaMemcpyDeviceToHost, st()));
    sync();
    out.push_back(t), hist.push_back(t), pos++;
  }
  cudaFree(row), cudaFree(ws);
  return torch::tensor(out, torch::dtype(torch::kInt32));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tree_run", &tree_run);
  m.def("tree_logits", &tree_logits);
  m.def("gumbel_plain", &gumbel_plain);
  m.def("patch", [](const std::string& n, bool on) { patch::set(n, on); });
}
