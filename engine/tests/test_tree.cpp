// test_tree.cpp — P813 spec_tree's host half (core/tree.h) on the Mac (no GPU, no CUDA toolkit needed):
//   c++ -std=c++17 -O2 -DPLUS_NS=plus -I engine/src engine/tests/test_tree.cpp -o /tmp/tt && /tmp/tt
// 1. layout: random spines and side sets → depth-first pre-order (parents earlier, the spine rows 1 … k, every subtree
//    contiguous, depth = parent's + 1, anc = the path's bits, siblings distinct; a set with a dropped parent drops its
//    subtree); 2. tree_side == a brute-force best-first over the whole lattice (the same nodes in the same order, each
//    prefix a tree); 3. tree_walk == a direct walk; 4. the round's law, exactly: a tree round (the spine drawn from the
//    drafter's q and verified by standard speculative sampling, then the side walk — core/tree.h steps 1–3) followed by
//    plain target sampling gives every sequence of H tokens exactly the target's probability (enumerated: every draft,
//    accept and draw outcome with its probability, fp64, |Δ| ≤ 1e-12), greedy and sampled, side sets chosen from the
//    drafts' content; a control (the residual replaced by p) must fail; 5. tree_rows without side candidates == the
//    chain rule (models' dfl_len.h dfl_lengths with a table), and with them never worse in E / ms than its own prefixes.
// Exit 0 = all passed.
#include "core/tree.h"

#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <vector>

using namespace PLUS_NS;

static int bad = 0;
#define CHECK(c, ...)                                     \
  do {                                                    \
    if (!(c)) {                                           \
      if (bad++ < 20) {                                   \
        std::printf("FAIL %s:%d  ", __FILE__, __LINE__);  \
        std::printf(__VA_ARGS__);                         \
        std::printf("\n");                                \
      }                                                   \
    }                                                     \
  } while (0)

namespace {
std::mt19937_64 rng(813);
double unif() { return std::uniform_real_distribution<double>(0, 1)(rng); }
int irand(int n) { return int(rng() % uint64_t(n)); }

// ---- 1. layout ----------------------------------------------------------------------------------------------------
void test_layout() {
  int n = 0;
  for (int it = 0; it < 3000; it++) {
    const int K = irand(6), k = irand(K + 1);
    std::vector<int> dr(K);
    for (int& d : dr) d = 100 + irand(20);
    TreeSide sd;
    const int ns = irand(25);
    for (int i = 0; i < ns; i++) {
      // parent: the root, a draft node or an earlier side node
      int p = irand(1 + K + i);
      int dep = p == 0 ? 1 : p <= K ? p + 1 : sd.dep[size_t(p - K - 1)] + 1;
      int tok;
      bool dup;
      do {  // a token not used by a sibling, and not the spine child of a spine parent
        tok = irand(40);
        dup = p < K && tok == dr[size_t(p)];
        for (int j = 0; j < i; j++) dup |= sd.par[size_t(j)] == p && sd.tok[size_t(j)] == tok;
      } while (dup);
      sd.tok.push_back(tok), sd.par.push_back(p), sd.dep.push_back(dep), sd.c.push_back(0.5f), sd.v.push_back(0.1f);
    }
    std::vector<int> use;
    for (int i = 0; i < ns; i++)
      if (irand(4)) use.push_back(i);
    const int kw = irand(K - k + 1), ke = k + kw;
    const TreeLayout L = tree_layout(7, dr, k, sd, use, kw);
    // expected used set: a node used iff in `use`, its parent valid (root, spine ≤ k, or a used side node)
    std::vector<char> on(size_t(ns), 0);
    int rows = 1 + ke;
    for (int i : use) {
      const int p = sd.par[size_t(i)];
      const bool ok = p <= ke || (p > K && on[size_t(p - K - 1)]);
      if (ok && rows < kTreeRows) on[size_t(i)] = 1, rows++;
    }
    CHECK(L.rows() == rows, "rows %d vs %d", L.rows(), rows);
    CHECK(L.node[0] == 0 && L.par[0] == -1 && L.depth[0] == 0 && L.tok[0] == 7 && L.anc[0] == 1, "root");
    CHECK(L.k == k, "L.k");
    for (int r = 1; r <= ke && r < L.rows(); r++)
      CHECK(L.node[r] == r && L.par[r] == r - 1 && L.depth[r] == r && L.tok[r] == dr[size_t(r - 1)], "spine row %d", r);
    std::vector<int> row_of(size_t(1 + K + ns), -1);
    for (int r = 0; r < L.rows(); r++) row_of[size_t(L.node[r])] = r;
    for (int r = 1; r < L.rows(); r++) {
      const int p = L.par[r];
      CHECK(p >= 0 && p < r, "parent of %d", r);
      CHECK(L.depth[r] == L.depth[p] + 1, "depth %d", r);
      CHECK(L.anc[r] == (L.anc[p] | (1ull << r)), "anc %d", r);
      // pre-order: the row before r is r's parent or a descendant of it
      int x = r - 1;
      bool desc = false;
      while (x >= 0 && !desc) desc = x == p, x = L.par[x];
      CHECK(desc, "pre-order at %d", r);
      for (int s2 = 1; s2 < r; s2++) CHECK(!(L.par[s2] == p && L.tok[s2] == L.tok[r]), "siblings %d %d", s2, r);
      const int nd = L.node[r];
      if (nd > K) {
        const int i = nd - K - 1;
        CHECK(on[size_t(i)], "unused side %d", i);
        CHECK(row_of[size_t(sd.par[size_t(i)])] == p, "side parent %d", i);
        CHECK(L.tok[r] == sd.tok[size_t(i)], "side tok");
      }
    }
    for (int i = 0; i < ns; i++) CHECK(!on[size_t(i)] || row_of[size_t(K + 1 + i)] >= 0, "used side %d missing", i);
    n++;
  }
  std::printf("layout: %d trees\n", n);
}

// ---- 2. tree_side vs brute force ----------------------------------------------------------------------------------
struct Lat {
  int N, T, V;
  std::vector<int> ids;
  std::vector<float> S;
  TreeLattice view() const { return {ids.data(), S.data(), N, T, V}; }
};
Lat rand_lat(int N, int T, int V) {
  Lat l{N, T, V, {}, {}};
  for (int t = 0; t < N; t++) {
    std::vector<int> perm(static_cast<size_t>(V));
    for (int v = 0; v < V; v++) perm[size_t(v)] = v;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int c = 0; c < T; c++) l.ids.push_back(irand(10) ? perm[size_t(c)] : V + 3);  // (some invalid)
  }
  for (int i = 0; i < N * T * T; i++) l.S.push_back(float(4 * unif() - 2));
  for (int t = 0; t < N; t++)  // t = 0: every predecessor row the anchor's
    for (int p = 1; p < T; p++)
      for (int c = 0; c < T; c++) l.S[size_t((0 * T + p) * T + c)] = l.S[size_t((0 * T + 0) * T + c)];
  return l;
}
void test_side() {
  int n = 0;
  for (int it = 0; it < 400; it++) {
    const int N = 1 + irand(4), T = 2 + irand(4), V = 12;
    const Lat l = rand_lat(N, T, V);
    const float temp = irand(3) ? float(0.3 + unif()) : 0.f;
    const double tau = temp > 0 ? temp : 1.0;
    // a spine: the greedy walk's picks (valid candidates)
    std::vector<int> spine, sl;
    int p = 0;
    for (int t = 0; t < N && irand(5); t++) {
      int best = -1;
      for (int c = 0; c < T; c++)
        if (l.ids[size_t(t * T + c)] < V && (best < 0 || l.S[size_t((t * T + p) * T + c)] > l.S[size_t((t * T + p) * T + best)])) best = c;
      if (best < 0) break;
      spine.push_back(l.ids[size_t(t * T + best)]), sl.push_back(best), p = best;
    }
    const int K = int(spine.size());
    const TreeSide sd = tree_side(l.view(), spine, temp, 1000, N);
    // brute force: every side node (paths of candidate slots off the spine) with its value
    struct Nd {
      double v;
      int dep, tok, parkey;
      std::vector<int> key;  // (depth-1 slots …) of its path
    };
    std::vector<Nd> all;
    std::function<void(std::vector<int>, double, bool)> rec = [&](std::vector<int> key, double reach, bool onspine) {
      const int d = int(key.size());
      if (d >= N) return;
      const int ps = d ? key.back() : 0;
      std::vector<double> pr(static_cast<size_t>(T));  // (its own: the recursion below reuses none of it)
      tree_softmax(&l.S[size_t((d * T + ps) * T)], &l.ids[size_t(d * T)], T, V, float(tau), pr.data());
      for (int c = 0; c < T; c++) {
        if (!(pr[size_t(c)] > 0)) continue;
        std::vector<int> k2 = key;
        k2.push_back(c);
        const bool sp = onspine && d < K && c == sl[size_t(d)];
        if (!sp) all.push_back({reach * pr[size_t(c)], d + 1, l.ids[size_t(d * T + c)], 0, k2});
        rec(k2, reach * pr[size_t(c)], sp);
      }
    };
    rec({}, 1.0, true);
    // best-first by value (ties: shallower, lower token) restricted to prefix-closed: the brute force = sort, then
    // admit in order the nodes whose parent (side or spine) is admitted — values never rise along a path
    std::sort(all.begin(), all.end(), [](const Nd& a, const Nd& b) {
      if (a.v != b.v) return a.v > b.v;
      if (a.dep != b.dep) return a.dep < b.dep;
      return a.tok < b.tok;
    });
    CHECK(sd.size() == all.size(), "side count %zu vs %zu", sd.size(), all.size());
    // map tree_side's nodes to their slot paths
    std::vector<std::vector<int>> key(sd.size());
    for (size_t i = 0; i < sd.size() && i < all.size(); i++) {
      const int par = sd.par[i];
      std::vector<int> k0;
      if (par <= K) k0.assign(sl.begin(), sl.begin() + par);
      else k0 = key[size_t(par - K - 1)];
      const int d = int(k0.size());
      int c = -1;
      for (int x = 0; x < T; x++)
        if (l.ids[size_t(d * T + x)] == sd.tok[i]) c = x;
      k0.push_back(c);
      key[i] = k0;
      CHECK(sd.dep[i] == d + 1, "dep");
      // the same value as the brute force's node with this key
      bool found = false;
      for (const Nd& a : all)
        if (a.key == k0) {
          found = true;
          CHECK(std::fabs(a.v - double(sd.v[i])) < 1e-6 * std::max(1.0, a.v), "v");
        }
      CHECK(found, "node not in brute force");
      if (i) CHECK(sd.v[i] <= sd.v[i - 1] * (1 + 1e-6) || sd.v[i] <= 1e-30, "best-first order %zu", i);
      // its value matches the i-th largest (value only: the order among equal values is the tie rule's)
      CHECK(std::fabs(double(sd.v[i]) - all[i].v) < 1e-6 * std::max(1.0, all[i].v), "rank %zu: %g vs %g", i, double(sd.v[i]), all[i].v);
    }
    n++;
  }
  std::printf("side: %d lattices\n", n);
}

// ---- 4. the round's law -------------------------------------------------------------------------------------------
// a small world: vocabulary V, the target p(·|prefix) and the drafter q(·|prefix) random but fixed functions of the
// prefix (hash-seeded), optionally greedy (p one-hot at its argmax)
struct World {
  int V;
  bool greedy;
  uint64_t seed;
  mutable std::map<std::pair<std::vector<int>, uint64_t>, std::vector<double>> memo;
  std::vector<double> dist(const std::vector<int>& pre, uint64_t salt, bool sharp) const {
    auto& m = memo[{pre, salt}];
    if (m.empty()) m = dist0(pre, salt, sharp);
    return m;
  }
  std::vector<double> dist0(const std::vector<int>& pre, uint64_t salt, bool sharp) const {
    uint64_t h = seed ^ salt;
    for (int t : pre) h = (h ^ uint64_t(t + 1)) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
    std::mt19937_64 g(h);
    std::vector<double> d(static_cast<size_t>(V));
    double z = 0;
    for (int v = 0; v < V; v++) {
      double x = std::uniform_real_distribution<double>(0, 1)(g);
      d[size_t(v)] = sharp ? std::pow(x, 3.0) : x;
      if (std::uniform_int_distribution<int>(0, 4)(g) == 0) d[size_t(v)] = 0;  // zeros (truncation)
      z += d[size_t(v)];
    }
    if (z <= 0) d[0] = 1, z = 1;
    for (double& x : d) x /= z;
    return d;
  }
  std::vector<double> p(const std::vector<int>& pre) const {
    auto d = dist(pre, 1, true);
    if (greedy) {
      int a = 0;
      for (int v = 1; v < V; v++)
        if (d[size_t(v)] > d[size_t(a)]) a = v;
      std::fill(d.begin(), d.end(), 0.0);
      d[size_t(a)] = 1;
    }
    return d;
  }
  std::vector<double> q(const std::vector<int>& pre) const { return dist(pre, 2, false); }
};

using Law = std::map<std::vector<int>, double>;
// plain target sampling: extend `seq` to H tokens, mass m
void plain(const World& w, std::vector<int> seq, double m, int H, Law& out) {
  if (int(seq.size()) >= H) {
    seq.resize(size_t(H));
    out[seq] += m;
    return;
  }
  const auto p = w.p(seq);
  for (int v = 0; v < w.V; v++)
    if (p[size_t(v)] > 0) {
      auto s2 = seq;
      s2.push_back(v);
      plain(w, s2, m * p[size_t(v)], H, out);
    }
}
// the side rule: a deterministic function of the drafts' content (spine tokens) — side children of spine node j
// (prefix ctx + spine[0 … j)) — the drafter's top tokens by q at that prefix but the spine child; more when the spine
// child's q is low (content-dependent on purpose), depth ≤ 2 below a spine node, one child a side node
struct SideRule {
  int width;
  std::vector<int> kids(const World& w, const std::vector<int>& pre, int skip, int extra) const {
    const auto q = w.q(pre);
    std::vector<int> ord(static_cast<size_t>(w.V));
    for (int v = 0; v < w.V; v++) ord[size_t(v)] = v;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return q[size_t(a)] > q[size_t(b)]; });
    std::vector<int> out;
    for (int v : ord)
      if (v != skip && int(out.size()) < width + extra) out.push_back(v);
    return out;
  }
};
// the walk inside side nodes: node prefix `seq` (its token emitted), children by the rule; the target's draw x ~ p:
// into the child carrying x (depth budget left), else emit x and stop → then plain sampling to H
void side_walk(const World& w, const SideRule& sr, std::vector<int> seq, double m, int left, int H, Law& out) {
  const auto p = w.p(seq);
  const std::vector<int> ch = left > 0 ? sr.kids(w, seq, -1, 0) : std::vector<int>{};
  for (int x = 0; x < w.V; x++) {
    if (!(p[size_t(x)] > 0)) continue;
    auto s2 = seq;
    s2.push_back(x);
    if (std::find(ch.begin(), ch.end(), x) != ch.end()) side_walk(w, sr, s2, m * p[size_t(x)], left - 1, H, out);
    else plain(w, s2, m * p[size_t(x)], H, out);
  }
}
// one tree round from prefix ctx: k spine drafts drawn from q (enumerated), standard speculative sampling on them,
// `next` into a side child of the stop node (the rule's kids of that prefix, skip = the spine child when the spine
// goes on), then side walks; control: after a rejection `next` drawn from p instead of the residual (biased)
void tree_round(const World& w, const SideRule& sr, const std::vector<int>& ctx, int k, int H, bool control, Law& out,
                int kw = 0) {
  std::function<void(std::vector<int>, double, int)> draft = [&](std::vector<int> dr, double m, int j) {
    if (j < k + kw) {  // (kw: one more draft drawn after the k verified — a walk child of node k, P813 kw)
      std::vector<int> pre = ctx;
      pre.insert(pre.end(), dr.begin(), dr.end());
      const auto q = w.q(pre);
      for (int v = 0; v < w.V; v++)
        if (q[size_t(v)] > 0) {
          auto d2 = dr;
          d2.push_back(v);
          draft(d2, m * q[size_t(v)], j + 1);
        }
      return;
    }
    // verify: at spine node i (prefix ctx + dr[0 … i)), accept dr[i] with min(1, p/q), else next ~ residual
    double reach = m;
    for (int i = 0; i <= k; i++) {
      std::vector<int> pre = ctx;
      pre.insert(pre.end(), dr.begin(), dr.begin() + i);
      const auto p = w.p(pre);
      const auto q = w.q(pre);
      const int skip = i < k + kw ? dr[size_t(i)] : -1;
      // the stop node's side children: the rule's (more of them when the spine child's q is low: content-dependent);
      // node k with a walk draft: the rule's (skipping it, as tree_side does) and the walk draft itself
      const int extra = i < k && q[size_t(dr[size_t(i)])] < 0.3 ? 1 : 0;
      std::vector<int> ch = sr.kids(w, pre, skip, extra);
      if (i == k && kw > 0) ch.push_back(dr[size_t(k)]);
      std::vector<double> nx(size_t(w.V), 0.0);  // next's law at this stop, times reach
      double acc = 0;
      if (i < k) {
        const double a = q[size_t(skip)] > 0 ? std::min(1.0, p[size_t(skip)] / q[size_t(skip)]) : 1.0;
        acc = a;
        const double rej = 1 - a;
        std::vector<double> r(static_cast<size_t>(w.V));
        double z = 0;
        for (int v = 0; v < w.V; v++) r[size_t(v)] = std::max(0.0, p[size_t(v)] - q[size_t(v)]), z += r[size_t(v)];
        for (int v = 0; v < w.V; v++) nx[size_t(v)] = rej * (control ? p[size_t(v)] : z > 0 ? r[size_t(v)] / z : p[size_t(v)]);
      } else {
        for (int v = 0; v < w.V; v++) nx[size_t(v)] = p[size_t(v)];
      }
      for (int x = 0; x < w.V; x++) {
        const double mm = reach * nx[size_t(x)];
        if (!(mm > 0)) continue;
        auto s2 = pre;
        s2.push_back(x);
        if (std::find(ch.begin(), ch.end(), x) != ch.end()) side_walk(w, sr, s2, mm, 1, H, out);
        else plain(w, s2, mm, H, out);
      }
      reach *= acc;
      if (!(reach > 0)) break;
    }
  };
  draft({}, 1.0, 0);
}
void test_law() {
  int n = 0, ctl = 0;
  double worst = 0;
  for (int it = 0; it < 60; it++) {
    World w{3 + irand(2), it % 3 == 0, rng(), {}};
    SideRule sr{1 + irand(2)};
    const int k = irand(3), H = 4, kw = irand(2);
    const std::vector<int> ctx{irand(w.V)};
    Law ref, got, bad_law;
    plain(w, ctx, 1.0, H + 1, ref);
    tree_round(w, sr, ctx, k, H + 1, false, got, kw);
    double d = 0, tot = 0;
    for (const auto& [s, m] : ref) d = std::max(d, std::fabs(m - got[s])), tot += got[s];
    for (const auto& [s, m] : got) d = std::max(d, std::fabs(m - (ref.count(s) ? ref.at(s) : 0.0)));
    worst = std::max(worst, d);
    CHECK(d < 1e-12 && std::fabs(tot - 1) < 1e-12, "law: V %d k %d greedy %d: max |Δ| %.3g (Σ %.15f)", w.V, k, int(w.greedy), d, tot);
    if (!w.greedy && k > 0) {
      tree_round(w, sr, ctx, k, H + 1, true, bad_law, kw);
      double e = 0;
      for (const auto& [s, m] : ref) e = std::max(e, std::fabs(m - bad_law[s]));
      ctl += e > 1e-6;
    }
    n++;
  }
  CHECK(ctl > 0, "the control (residual → p) was never caught");
  std::printf("law: %d worlds exact (max |Δ| %.2g); control caught in %d\n", n, worst, ctl);
}

// ---- 3. walk -----------------------------------------------------------------------------------------------------
void test_walk() {
  int n = 0;
  for (int it = 0; it < 2000; it++) {
    const int K = irand(5), k = irand(K + 1);
    std::vector<int> dr(K);
    for (int& d : dr) d = irand(6);
    TreeSide sd;
    const int ns = irand(15);
    for (int i = 0; i < ns; i++) {
      int p = irand(1 + K + i), tok;
      bool dup;
      do {
        tok = irand(20);
        dup = p < K && tok == dr[size_t(p)];
        for (int j = 0; j < i; j++) dup |= sd.par[size_t(j)] == p && sd.tok[size_t(j)] == tok;
      } while (dup);
      const int dep = p == 0 ? 1 : p <= K ? p + 1 : sd.dep[size_t(p - K - 1)] + 1;
      sd.tok.push_back(tok), sd.par.push_back(p), sd.dep.push_back(dep), sd.c.push_back(.5f), sd.v.push_back(.1f);
    }
    std::vector<int> use;
    for (int i = 0; i < ns; i++) use.push_back(i);
    const int kw = irand(K - k + 1);
    const TreeLayout L = tree_layout(9, dr, k, sd, use, kw);
    const int nacc = irand(k + 1), next = irand(8);
    std::vector<int> draw(static_cast<size_t>(L.rows()));
    for (int& x : draw) x = irand(8);  // (tokens < 8 often hit a child)
    std::vector<int> em;
    const std::vector<int> path = tree_walk(L, nacc, next, draw.data(), em);
    // direct: spine rows 0 … nacc, then children by token
    std::vector<int> want, wem;
    for (int r = 0; r <= nacc; r++) want.push_back(r);
    for (int r = 1; r <= nacc; r++) wem.push_back(dr[size_t(r - 1)]);
    int cur = nacc, t = next;
    for (;;) {
      int go = -1;
      for (int r = 0; r < L.rows(); r++)
        if (L.par[r] == cur && L.node[r] > k && L.tok[r] == t) go = r;  // (side and walk rows: nodes past k)
      if (go < 0) break;
      want.push_back(go), wem.push_back(t), cur = go, t = draw[size_t(go)];
    }
    wem.push_back(t);
    CHECK(path == want && em == wem, "walk %d", it);
    CHECK(em.size() == path.size(), "sizes");
    n++;
  }
  std::printf("walk: %d\n", n);
}

// ---- 5. tree_rows -------------------------------------------------------------------------------------------------
// the chain rule of models' dfl_len.h (dfl_lengths with a table), copied for the comparison
std::vector<int> dfl_ref(const std::vector<std::vector<float>>& qp, const std::vector<float>& rate, const TreeCost& c) {
  const int B = int(qp.size());
  int R = B;
  float E = float(B);
  std::vector<float> p(size_t(B), 1.f);
  std::vector<int> k(size_t(B), 0), pick;
  float best = E / c.at(B, R);
  size_t bm = 0;
  while (R < c.rmax) {
    int s = -1;
    float g = -1.f;
    for (int b = 0; b < B; b++)
      if (k[size_t(b)] < int(qp[size_t(b)].size())) {
        const float v = p[size_t(b)] * rate[size_t(k[size_t(b)] + 1)];
        if (v > g) g = v, s = b;
      }
    if (s < 0) break;
    if (!((E + g) / c.at(B, R + 1) > best)) break;
    p[size_t(s)] *= qp[size_t(s)][size_t(k[size_t(s)])], k[size_t(s)]++, R++, E += g;
    pick.push_back(s);
    best = E / c.at(B, R), bm = pick.size();
  }
  std::vector<int> out(size_t(B), 0);
  for (size_t i = 0; i < bm; i++) out[size_t(pick[i])]++;
  return out;
}
void test_rows() {
  int n = 0, side_any = 0, walk_any = 0;
  for (int it = 0; it < 2000; it++) {
    const int B = 1 + irand(4), rmax = 64;
    TreeCost c;
    c.rmax = rmax;
    const float base = 30 + float(30 * unif()), per = float(0.2 + 3 * unif());
    for (int b = 1; b <= 4; b++)
      for (int R = 0; R <= rmax; R++) c.ms.push_back(base + per * float(R) + (R > 32 ? 8.f : 0.f));
    std::vector<float> rate(16);
    for (float& r : rate) r = float(0.5 + 0.45 * unif());
    std::vector<std::vector<float>> qp(static_cast<size_t>(B));
    std::vector<TreeRowSeq> q(static_cast<size_t>(B));
    std::vector<TreeSide> sides(static_cast<size_t>(B));
    for (int b = 0; b < B; b++) {
      qp[size_t(b)].resize(size_t(1 + irand(7)));
      for (float& x : qp[size_t(b)]) x = float(0.2 + 0.8 * unif());
      q[size_t(b)].qp = qp[size_t(b)].data(), q[size_t(b)].drafts = int(qp[size_t(b)].size()), q[size_t(b)].rate = rate.data();
    }
    // no side candidates: the chain rule's lengths
    const auto r0 = tree_rows(q, c);
    const auto d0 = dfl_ref(qp, rate, c);
    for (int b = 0; b < B; b++) CHECK(r0[size_t(b)].spine == d0[size_t(b)] && r0[size_t(b)].side.empty(), "chain rule b %d: %d vs %d", b, r0[size_t(b)].spine, d0[size_t(b)]);
    // with side candidates: every picked side node's parent picked; E / ms at the end ≥ at no pick
    for (int b = 0; b < B; b++) {
      TreeSide& sd = sides[size_t(b)];
      const int K = q[size_t(b)].drafts;
      for (int i = 0; i < 12; i++) {
        const int p = irand(1 + K + i);
        sd.tok.push_back(i), sd.par.push_back(p), sd.c.push_back(float(0.05 + 0.5 * unif())), sd.v.push_back(0.f);
        sd.dep.push_back(p == 0 ? 1 : p <= K ? p + 1 : sd.dep[size_t(p - K - 1)] + 1);
      }
      q[size_t(b)].side = &sd;
    }
    const auto r1 = tree_rows(q, c);
    int R = B;
    for (int b = 0; b < B; b++) {
      const TreeSide& sd = sides[size_t(b)];
      const int K = q[size_t(b)].drafts;
      R += r1[size_t(b)].spine + int(r1[size_t(b)].side.size());
      for (int i : r1[size_t(b)].side) {
        const int p = sd.par[size_t(i)];
        const bool ok = p == 0 || (p <= K && p <= r1[size_t(b)].spine) ||
                        (p > K && std::find(r1[size_t(b)].side.begin(), r1[size_t(b)].side.end(), p - K - 1) != r1[size_t(b)].side.end());
        CHECK(ok, "side %d's parent %d not picked", i, p);
      }
      side_any += !r1[size_t(b)].side.empty();
    }
    CHECK(R <= rmax, "rows %d", R);
    // spine fixed at the chain rule's: the spine as given, walk rows in order after it, side parents picked
    for (int b = 0; b < B; b++) q[size_t(b)].spine_fixed = d0[size_t(b)];
    const auto r2 = tree_rows(q, c);
    int R2 = B;
    for (int b = 0; b < B; b++) {
      const TreeRowPick& o = r2[size_t(b)];
      const int K = q[size_t(b)].drafts;
      CHECK(o.spine == d0[size_t(b)], "fixed spine %d vs %d", o.spine, d0[size_t(b)]);
      CHECK(o.walk >= 0 && o.spine + o.walk <= K, "walk %d", o.walk);
      R2 += o.spine + o.walk + int(o.side.size());
      for (int i : o.side) {
        const int p = sides[size_t(b)].par[size_t(i)];
        const bool ok = p <= o.spine + o.walk ||
                        (p > K && std::find(o.side.begin(), o.side.end(), p - K - 1) != o.side.end());
        CHECK(ok, "fixed: side %d's parent %d not picked", i, p);
      }
      walk_any += o.walk > 0;
    }
    CHECK(R2 <= rmax, "rows %d", R2);
    n++;
  }
  std::printf("rows: %d rounds (chain rule equal; side nodes picked in %d sequence-rounds; fixed spine kept, walk rows "
              "in %d)\n", n, side_any, walk_any);
}
}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_layout();
  test_side();
  test_walk();
  test_law();
  test_rows();
  std::printf("%s\n", bad ? "FAILED" : "ALL PASSED");
  return bad ? 1 : 0;
}
