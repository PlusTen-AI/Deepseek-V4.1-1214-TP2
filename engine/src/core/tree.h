// tree.h — tree rounds of speculative decoding (P813 spec_tree; the model's switch — the library reads no patch names):
// a round verifies, beside each sequence's chain of drafts (its spine), side branches the drafter ranked but did not
// draft, in one target step whose rows see their own ancestors only; the accept follows the spine as before, then the
// side branch carrying the target's own token. Host only (no CUDA: tests/test_tree.cpp runs it on the Mac); the round
// itself is core/spec.cc Spec::round, the drafter's side candidates core/drafter.cc (kSelector).
//
// The tree of a sequence (nodes): 0 = the root (`last`, the round's first row), 1 … k = the spine (drafts d_1 … d_k
// as the round's rule cut them — drawn from the drafter's q when the sequence samples, its picks when greedy), then
// side nodes: a side node's token is one of the drafter's candidates at its depth, never its parent's spine child, and
// side nodes have side children only. Rows (one a node): the root, the spine in order, then the side subtrees in depth-
// first pre-order (the deepest spine node's first; children by the drafter's rank) — a node's ancestors are earlier
// rows, a chain is rows 0 … k.
//
// Accept — exact at every temperature, one rule (CLAUDE.md §4 drafter rules ②; EAGLE-2 / SpecInfer's recursive
// rejection with the side children as one-hot proposals):
//   1. the spine is verified exactly as the chain round verifies it (spec_accept: greedy match, standard speculative
//      sampling with the q its drafts came from, P016 block verification, P019 / P812 / P811 forms): n_acc of the k
//      drafts kept and the token after them, `next` — drawn from p (all accepted) or from the residual at the stop;
//   2. if `next` is the token of a side child of spine node n_acc, the round goes on in that child (else it ends with
//      `next`, as a chain round does);
//   3. in a side node every child is a side child: the node's row's own target draw (greedy: its argmax; sampled: a
//      draw from its row, spec_accept with no drafts; P811: the Gumbel draw of its position) — the round goes on in the
//      child carrying it, else it ends with that token.
// Why exact: step 1 is a lossless procedure for the tokens up to and including `next` (the target's law of that
// prefix); steps 2–3 then emit target draws, each from the target's row of exactly the prefix emitted so far (a side
// row's logits are the target's for the path ending at it) with fresh randomness — every emitted token is a draw from
// the target given the tokens before it, whatever the side nodes are. So the side nodes may be any function of the
// drafts and the drafter's scores (they never see the target's randomness): any shape, any count, any rule. Drawing
// `next` from the residual and taking the side child it equals is the one-hot recursive rejection of the side
// children (accept child c with probability r(c) / (1 − Σ r of the children rejected before it), else the residual
// without them) — the same law in one draw. Randomness: a side row at depth d draws with key (seed ^ xr_acc, ctr =
// pos + d, j 0) — rows of one depth share it (only one of them is ever on the emitted path); the spine's draws keep
// theirs (ctr = pos, j = 0 … k + 1), so no two draws on the path share a key; the next round starts at the kept
// position, past every key the path used.
//
// Size (CLAUDE.md §4 drafter rule ① ③; no fixed tree): tree_rows below — the round's rows picked one at a time across
// its sequences, each the largest expected-token value available (a node is available once its parent is picked),
// while each raises expected tokens per ms of the round's cost table ms(B, R) — the chain rule of models' dfl_len.h
// (Muse Glimmer, GLM-5.4) with the side nodes as more candidates. Values: a spine draft j — Π_{i<j} qp_i · r_j (the
// chain rule's: the drafts before it accepted with their own q probability, draft j with the measured conditional rate
// r_j); a side node — the probability of reaching its parent (Π of the spine's qp up to it, or the side parent's
// value) times its own conf (the drafter's probability of it among its parent's candidates, the walk's temperature;
// greedy: temperature 1, P809's form) times the side scale (MODEL: the measured ratio of side acceptance to it;
// default 1). One rule for every temperature; only the accept differs as the sampler defines it.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>

namespace PLUS_NS {

constexpr int kTreeRows = 64;  // a sequence's rows in a tree round at most (SpecTree::anc: one bit a row)

// the call's tree rows (SpecTarget::tree_verify: every row of the call, chain sequences as chains)
struct SpecTree {
  std::vector<int> par;       // [M] the parent row (a call row index), −1 for a sequence's first row
  std::vector<int> depth;     // [M] depth in its sequence's tree (the row's position − the sequence's p0)
  std::vector<uint64_t> anc;  // [M] bit i: row ss[b] + i of its sequence is the row itself or one of its ancestors
};

// A sequence's lattice from a kSelector drafter (DFlash-2: core/drafter.h Markov::kSelector, kernels/dsk/dfl2.h
// sel_edges): draft t's candidates ids[t · T + c] (t = 0 … N − 1, c < T; ids outside [0, vocab): none) and the scores
// S[(t · T + p) · T + c] of candidate c of draft t after candidate p of draft t − 1 (t = 0: every p the anchor's).
struct TreeLattice {
  const int* ids = nullptr;
  const float* S = nullptr;
  int N = 0, T = 0, vocab = 0;
};

// side candidates of one sequence in best-first order: node k + 1 + i (k = the spine's drafts) has token tok[i],
// parent par[i] (a node: 0 the root, 1 … k the spine, > k an earlier side node), depth dep[i] ≥ 1, conf c[i] (its
// probability among its parent's candidates at the walk's temperature) and best-first value v[i] (its reach: the
// product of the confs on its path, the spine's included)
struct TreeSide {
  std::vector<int> tok, par, dep;
  std::vector<float> c, v;
  size_t size() const { return tok.size(); }
  void clear() { tok.clear(), par.clear(), dep.clear(), c.clear(), v.clear(); }
};

// softmax over the valid candidates of one score row at temperature tau (> 0); invalid / non-finite: 0
inline void tree_softmax(const float* s, const int* ids, int T, int vocab, float tau, double* out) {
  double m = -INFINITY;
  for (int c = 0; c < T; c++)
    if (ids[c] >= 0 && ids[c] < vocab && std::isfinite(s[c])) m = std::max(m, double(s[c]));
  double z = 0;
  for (int c = 0; c < T; c++) {
    const bool ok = ids[c] >= 0 && ids[c] < vocab && std::isfinite(s[c]) && std::isfinite(m);
    out[c] = ok ? std::exp((double(s[c]) - m) / tau) : 0.0;
    z += out[c];
  }
  for (int c = 0; c < T; c++) out[c] = z > 0 ? out[c] / z : 0.0;
}

// The side candidates from a lattice: the spine (the drafts d_1 … d_k of the round, each a candidate of its draft —
// a spine draft not among them ends the spine's side nodes there), the walk's temperature (temp ≤ 0: 1), at most nmax
// nodes, depth ≤ max_depth (≤ L.N). Best-first by value (ties: the shallower, then the lower token id, then the
// earlier parent): the first n of them are a tree for every n. Deterministic (host fp64 on the lattice's floats): the
// same on every rank for the same lattice.
inline TreeSide tree_side(const TreeLattice& L, const std::vector<int>& spine, float temp, int nmax, int max_depth) {
  TreeSide out;
  if (!L.ids || !L.S || L.N <= 0 || L.T <= 0 || nmax <= 0) return out;
  const int N = std::min(L.N, max_depth), T = L.T;
  const double tau = temp > 0.f ? double(temp) : 1.0;
  std::vector<double> pr(T);
  // the spine's slots among its drafts' candidates and its reach
  std::vector<int> slot;  // slot[j − 1] of d_j
  std::vector<double> reach{1.0};
  for (size_t j = 0; j < spine.size() && int(j) < N; j++) {
    const int* id = L.ids + j * T;
    int sl = -1;
    for (int c = 0; c < T; c++)
      if (id[c] == spine[j]) sl = c;
    if (sl < 0) break;
    tree_softmax(L.S + (j * T + size_t(j ? slot[j - 1] : 0)) * T, id, T, L.vocab, float(tau), pr.data());
    slot.push_back(sl);
    reach.push_back(reach.back() * pr[size_t(sl)]);
  }
  const int ks = int(slot.size()), K = int(spine.size());
  struct Cand {
    double v, c;
    int dep, tok, par, sl;
    bool operator<(const Cand& o) const {  // the heap's top: the largest value, then shallower, lower id, earlier parent
      if (v != o.v) return v < o.v;
      if (dep != o.dep) return dep > o.dep;
      if (tok != o.tok) return tok > o.tok;
      return par > o.par;
    }
  };
  std::priority_queue<Cand> h;
  // children of a node at depth d (its slot among draft d − 1's candidates; the root: 0) — draft d's candidates but
  // `skip` (its spine child's token, −1: none)
  auto push = [&](int node, int d, int sl, double rv, int skip) {
    if (d >= N) return;
    const int* id = L.ids + size_t(d) * T;
    tree_softmax(L.S + (size_t(d) * T + size_t(sl)) * T, id, T, L.vocab, float(tau), pr.data());
    for (int c = 0; c < T; c++)
      if (pr[size_t(c)] > 0 && id[c] != skip) h.push({rv * pr[size_t(c)], pr[size_t(c)], d + 1, id[c], node, c});
  };
  for (int j = 0; j <= ks; j++)
    push(j, j, j ? slot[size_t(j - 1)] : 0, reach[size_t(j)], j < ks ? spine[size_t(j)] : -1);
  while (int(out.size()) < nmax && !h.empty()) {
    const Cand c = h.top();
    h.pop();
    out.tok.push_back(c.tok), out.par.push_back(c.par), out.dep.push_back(c.dep);
    out.c.push_back(float(c.c)), out.v.push_back(float(c.v));
    push(K + int(out.size()), c.dep, c.sl, c.v, -1);  // (node K + 1 + i: side candidate i)
  }
  return out;
}

// One sequence's rows of a tree round: the root, the k spine drafts, then the side nodes used (indices into the
// TreeSide, each one's parent used too) in depth-first pre-order — at a node its spine child first, then its side
// children by their best-first index
struct TreeLayout {
  int k = 0;                  // spine drafts (rows 1 … k)
  std::vector<int> node;      // row → node (0 root, 1 … k spine, k + 1 + i side candidate i)
  std::vector<int> par;       // row → parent row (−1: the root)
  std::vector<int> depth;     // row → depth
  std::vector<int> tok;       // row → its input token (the root: last)
  std::vector<uint64_t> anc;  // row → bit i: row i is the row itself or an ancestor
  int rows() const { return int(node.size()); }
};

// use: the side candidates verified (indices into side, increasing; each one's parent node must be the root, a spine
// node ≤ k + kw or a used side node — others are dropped with their descendants). kw: the drafts after the k verified
// ones taken as side rows too (d_{k+1} … d_{k+kw}: a chain under spine node k, each a side child of the one before —
// accepted by the walk, as any side node: the target's draw equals it). At most kTreeRows rows (the rest of the side
// nodes dropped: the latest first).
inline TreeLayout tree_layout(int last, const std::vector<int>& drafts, int k, const TreeSide& side,
                              const std::vector<int>& use, int kw = 0) {
  TreeLayout L;
  L.k = k;
  const int ns = int(side.size());
  kw = std::max(0, std::min(kw, std::min(int(drafts.size()) - k, kTreeRows - 1 - k)));
  const int ke = k + kw;  // the spine chain's rows 1 … ke (the drafts after k: walk rows)
  std::vector<char> on(size_t(ns), 0);
  int rows = 1 + ke;
  for (int i : use) {
    if (i < 0 || i >= ns || rows >= kTreeRows) continue;
    const int p = side.par[size_t(i)];
    const bool ok = p <= ke || (p > int(drafts.size()) && on[size_t(p - int(drafts.size()) - 1)]);
    // (a parent past the chain's cut: a node ke < p ≤ |drafts| — not verified)
    if (!ok || (p > ke && p <= int(drafts.size()))) continue;
    on[size_t(i)] = 1, rows++;
  }
  // children lists: node → side children (by index)
  const int K = int(drafts.size());
  std::vector<std::vector<int>> ch(static_cast<size_t>(1 + K + ns));
  for (int i = 0; i < ns; i++)
    if (on[size_t(i)]) ch[size_t(side.par[size_t(i)])].push_back(1 + K + i);
  // pre-order: (node, parent row, depth)
  struct F {
    int node, prow, dep;
  };
  std::vector<F> st{{0, -1, 0}};
  while (!st.empty()) {
    const F f = st.back();
    st.pop_back();
    const int r = int(L.node.size());
    L.node.push_back(f.node), L.par.push_back(f.prow), L.depth.push_back(f.dep);
    L.tok.push_back(f.node == 0 ? last : f.node <= K ? drafts[size_t(f.node - 1)] : side.tok[size_t(f.node - 1 - K)]);
    L.anc.push_back((f.prow >= 0 ? L.anc[size_t(f.prow)] : 0ull) | (1ull << r));
    const auto& c = ch[size_t(f.node)];
    for (size_t j = c.size(); j-- > 0;) st.push_back({c[j], r, f.dep + 1});
    if (f.node < ke) st.push_back({f.node + 1, r, f.dep + 1});  // (the spine child first: pushed last)
  }
  return L;
}

// The kept rows of a sequence: rows 0 … nacc of the spine, then the side rows the tokens lead into — `next` (the
// token after the n_acc spine drafts) taken into the side child of row nacc carrying it, then each side row's own
// draw[r] into its child carrying it. Out: the path's rows (path[0] = 0) and the emitted tokens (the path's rows'
// tokens after the root, then the last draw): emitted.size() == path.size().
inline std::vector<int> tree_walk(const TreeLayout& L, int nacc, int next, const int* draw, std::vector<int>& emitted) {
  std::vector<int> path;
  emitted.clear();
  for (int r = 0; r <= nacc; r++) path.push_back(r);
  for (int r = 1; r <= nacc; r++) emitted.push_back(L.tok[size_t(r)]);
  int cur = nacc, t = next;
  for (;;) {
    int go = -1;
    for (int r = cur + 1; r < L.rows() && go < 0; r++)
      if (L.par[size_t(r)] == cur && L.node[size_t(r)] > L.k && L.tok[size_t(r)] == t) go = r;
    if (go < 0) break;
    path.push_back(go), emitted.push_back(t);
    cur = go, t = draw[go];
  }
  emitted.push_back(t);
  return path;
}

// ---- size: the round's rows (CLAUDE.md §4 drafter rule ① ③) ------------------------------------------------------
// a sequence of a round for the rule: the spine's drafts (their q probabilities qp — drawn: the q it was drawn from;
// greedy: P809's temperature-1 argmax probability), the measured conditional rates r_j of the drafter (rate[j],
// j ≥ 1), its side candidates (null: none) and the cap
struct TreeRowSeq {
  const float* qp = nullptr;
  int drafts = 0;
  const float* rate = nullptr;  // [≥ drafts + 1] (null: qp itself — draft j's value Π_{i≤j} qp_i)
  const TreeSide* side = nullptr;
  float side_scale = 1.f;       // MODEL: a side node's value factor (measured side acceptance / its conf; default 1)
  int cap = 0;                  // > 0: at most cap tokens this round (rows deeper than cap − 1 emit nothing)
  bool prob = false;            // drawn drafts: the cap does not cut the spine (core/spec.cc: it cuts the tokens only)
  bool copy = false;            // a copy in a shared round: its drafts verified whole, no side nodes
  // ≥ 0: the spine's drafts verified, as the chain rule chose them (its rows count; never extended or cut here) —
  // the rows add side nodes only, and the drafts after it as walk rows (TreeRowPick::walk: draft k + j's value =
  // the reach of k + j − 1 × its qp × side_scale, available in order). −1: the spine picked here too, by its rates
  int spine_fixed = -1;
};
// ms of a round of B sequences and R verify rows (the model's cost table, interpolated by it; R ≥ B)
struct TreeCost {
  std::vector<float> ms;  // [B][rmax + 1]
  int rmax = 0;
  bool on() const { return rmax > 0 && !ms.empty(); }
  float at(int B, int R) const { return ms[size_t(B - 1) * size_t(rmax + 1) + size_t(R)]; }
};
struct TreeRowPick {
  int spine = 0;          // drafts verified
  int walk = 0;           // the drafts after them verified as side rows (spine_fixed: core/tree.h tree_layout kw)
  std::vector<int> side;  // side candidates verified (indices, increasing)
};
// the rows of every sequence: greedy over the available nodes (the next spine draft — or, with spine_fixed, the next
// draft after the spine as a walk row —; a side node whose parent is picked), the largest value first (ties: the
// earlier sequence, the spine / walk first, the lower side index), while each raises E / ms(B, R) (E = B + Σ values:
// every sequence emits its first row's token; a fixed spine's drafts count with the chain rule's values); the first
// pick that does not ends the rows, and so does R reaching rmax or kTreeRows a sequence. No cost table, or B beyond
// it: every spine draft (to its cap; a fixed spine as given), nothing else.
inline std::vector<TreeRowPick> tree_rows(const std::vector<TreeRowSeq>& q, const TreeCost& c) {
  const int B = int(q.size());
  std::vector<TreeRowPick> out(static_cast<size_t>(B));
  int R = B;
  float E = float(B);
  std::vector<int> nmax(static_cast<size_t>(B));
  for (int b = 0; b < B; b++) {
    const TreeRowSeq& s = q[size_t(b)];
    nmax[size_t(b)] = std::max(0, s.drafts);
    if (s.cap > 0 && (s.copy || !s.prob)) nmax[size_t(b)] = std::min(nmax[size_t(b)], s.cap - 1);
    if (s.spine_fixed >= 0 && !s.copy) nmax[size_t(b)] = std::min(s.spine_fixed, std::max(0, s.drafts));
    if (s.copy) out[size_t(b)].spine = nmax[size_t(b)], R += nmax[size_t(b)], E += float(nmax[size_t(b)]);
  }
  if (!c.on() || B < 1 || size_t(B) * size_t(c.rmax + 1) > c.ms.size() || R > c.rmax) {
    for (int b = 0; b < B; b++) out[size_t(b)].spine = nmax[size_t(b)];
    return out;
  }
  // per sequence: the reach (Π qp of the picked spine / walk drafts), picked side flags, each picked side node's reach
  struct St {
    double reach = 1.0;
    int rows = 1;
    bool fixed = false;
    std::vector<char> on;
    std::vector<double> sv;
  };
  std::vector<St> st(static_cast<size_t>(B));
  for (int b = 0; b < B; b++) {
    const TreeRowSeq& s = q[size_t(b)];
    St& t = st[size_t(b)];
    if (s.side) t.on.assign(s.side->size(), 0), t.sv.assign(s.side->size(), 0.0);
    if (s.spine_fixed >= 0 && !s.copy) {  // the chain rule's spine: its rows and values, as given
      t.fixed = true;
      const int k = nmax[size_t(b)];
      for (int j = 0; j < k; j++) E += float(t.reach * double(s.rate ? s.rate[j + 1] : s.qp[j])), t.reach *= double(s.qp[j]);
      out[size_t(b)].spine = k, t.rows += k, R += k;
    }
  }
  if (R > c.rmax) return out;
  auto chain_reach = [&](int b, int p) {  // reach of spine / walk node p (Π of the first p drafts' qp)
    double pr = 1.0;
    for (int j = 0; j < p; j++) pr *= double(q[size_t(b)].qp[j]);
    return pr;
  };
  // a side node's value: its parent's reach × conf × scale (available: parent picked; depth within the cap)
  auto side_val = [&](int b, int i, double& v) -> bool {
    const TreeRowSeq& s = q[size_t(b)];
    const TreeSide& sd = *s.side;
    if (st[size_t(b)].on[size_t(i)]) return false;
    if (s.cap > 0 && sd.dep[size_t(i)] > s.cap - 1) return false;
    const int p = sd.par[size_t(i)], K = s.drafts;
    double pr;
    if (p <= K) {
      if (p > out[size_t(b)].spine + out[size_t(b)].walk) return false;
      pr = chain_reach(b, p);
    } else {
      const int pi = p - K - 1;
      if (!st[size_t(b)].on[size_t(pi)]) return false;
      pr = st[size_t(b)].sv[size_t(pi)];
    }
    v = pr * double(sd.c[size_t(i)]) * double(s.side_scale);
    return true;
  };
  float best = E / c.at(B, R);
  std::vector<std::pair<int, int>> pick;  // (sequence, −1 spine | −2 walk | side index)
  while (R < c.rmax) {
    int sb = -1, si = -3;
    double g = -1;
    for (int b = 0; b < B; b++) {
      const TreeRowSeq& s = q[size_t(b)];
      const St& t = st[size_t(b)];
      if (s.copy || t.rows >= kTreeRows) continue;
      const int k = out[size_t(b)].spine, w = out[size_t(b)].walk;
      if (!t.fixed && k < nmax[size_t(b)]) {
        const double v = t.reach * double(s.rate ? s.rate[k + 1] : s.qp[k]);
        if (v > g) g = v, sb = b, si = -1;
      }
      if (t.fixed && k + w < s.drafts && !(s.cap > 0 && k + w + 1 > s.cap - 1)) {
        const double v = t.reach * double(s.qp[k + w]) * double(s.side_scale);
        if (v > g) g = v, sb = b, si = -2;
      }
      if (s.side)
        for (int i = 0; i < int(s.side->size()); i++) {
          double v;
          if (side_val(b, i, v) && v > g) g = v, sb = b, si = i;
        }
    }
    if (sb < 0) break;
    if (!((E + float(g)) / c.at(B, R + 1) > best)) break;
    St& t = st[size_t(sb)];
    TreeRowPick& o = out[size_t(sb)];
    const TreeRowSeq& s = q[size_t(sb)];
    if (si == -1) t.reach *= double(s.qp[o.spine]), o.spine++;
    else if (si == -2) t.reach *= double(s.qp[o.spine + o.walk]), o.walk++;
    else t.on[size_t(si)] = 1, t.sv[size_t(si)] = g / double(s.side_scale > 0 ? s.side_scale : 1.f), o.side.push_back(si);
    t.rows++, R++, E += float(g);
    pick.push_back({sb, si});
    best = E / c.at(B, R);
  }
  for (auto& o : out) std::sort(o.side.begin(), o.side.end());
  return out;
}

}  // namespace PLUS_NS
