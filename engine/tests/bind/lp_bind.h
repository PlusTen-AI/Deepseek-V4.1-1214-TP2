// lp_bind.h — the optional iface calls prompt_lp and logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2;
// kernels/lp/lp.h, kernels/lp/tok_lp.h) in a model's binding (tests/bind/engine.cpp).
// prompt_lp: lpb::def(m, [](int row0, const std::vector<int>& targets, int top) { return g_e->prompt_lp(row0, targets,
// top); }) — the engine's hook returns kernels/lp's LpOut; Python gets (lp [n], rank [n], ids [n · top], lps [n · top]).
// The GIL is released around the call (a collective: every rank makes it).
// logit_bias / tok_lp / tok_lp_out: one lpb::Glp in the binding (each slot's top and the records of its last draw
// call), lpb::def_tok(m, g, [] () -> TokLp& { return g_e->tok_lp(); }) for the three m.def lines, and after each draw call (every rank: the same
// calls, a collective when a slot asks) the drawn tokens' records — g.after(rec, slots, rows, tokens) with the rows of
// the last step each token was drawn from (run: sequence b's row b; spec_begin: its lrow), g.round(rec, spec, seqs,
// out) after Spec::round / copy (Spec::emit_rows); rec(rows, targets, top) → the engine's TokLp::records. reset: g.drop.
#pragma once
#include <torch/extension.h>

#include <algorithm>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/spec.h"
#include "kernels/lp/lp.h"
#include "kernels/lp/tok_lp.h"

namespace PLUS_NS {
namespace lpb {

template <class F>
void def(py::module_& m, F f) {
  m.def("prompt_lp", [f](int row0, const std::vector<int>& targets, int top) {
    LpOut o = f(row0, targets, top);
    return std::make_tuple(std::move(o.lp), std::move(o.rank), std::move(o.ids), std::move(o.lps));
  }, py::arg("row0"), py::arg("targets"), py::arg("top"), py::call_guard<py::gil_scoped_release>());
}

// ---- logit_bias / tok_lp / tok_lp_out ------------------------------------------------------------------------------
struct Glp {
  std::map<int, int> top;       // the slots whose draws keep records: their top (0 … kLpTop)
  std::map<int, LpOut> last;    // each slot's records of the last draw call that drew for it
  bool on() const { return !top.empty(); }
  void drop(int slot) { top.erase(slot), last.erase(slot); }
  // after a draw call: sequence i (slot slots[i]) emitted toks[i], drawn from the last step's logit rows rows[i] — the
  // asking slots' records in one rec call (each slot's own top: a prefix of the merged lists); nothing when none asks
  template <class F>
  void after(F rec, const std::vector<int>& slots, const std::vector<std::vector<int>>& rows,
             const std::vector<std::vector<int>>& toks) {
    if (top.empty()) return;
    std::vector<int> rw, tg, own;
    int t = 0;
    for (size_t i = 0; i < slots.size(); i++) {
      last.erase(slots[i]);
      const auto it = top.find(slots[i]);
      if (it == top.end()) continue;
      t = std::max(t, it->second);
      last[slots[i]] = LpOut{};  // (a call that drew none for it: empty)
      for (size_t j = 0; j < toks[i].size() && j < rows[i].size(); j++)
        rw.push_back(rows[i][j]), tg.push_back(toks[i][j]), own.push_back(int(i));
    }
    if (rw.empty()) return;
    const LpOut o = rec(rw, tg, t);
    for (size_t k = 0; k < rw.size(); k++) {
      const int sl = slots[size_t(own[k])], n = top[sl];
      LpOut& r = last[sl];
      r.lp.push_back(o.lp[k]);
      r.rank.push_back(o.rank[k] <= std::max(n, 1) ? o.rank[k] : 0);
      for (int j = 0; j < n; j++) r.ids.push_back(o.ids[k * size_t(t) + j]), r.lps.push_back(o.lps[k * size_t(t) + j]);
    }
  }
  // after Spec::round / Spec::copy: sequence i's emitted tokens out[i] from the verify's rows sp.emit_rows[i]
  template <class F>
  void round(F rec, const Spec& sp, const std::vector<SpecSeq*>& v, const std::vector<std::vector<int>>& out) {
    if (top.empty()) return;
    std::vector<int> sl;
    for (const SpecSeq* q : v) sl.push_back(q->slot);
    after(rec, sl, sp.emit_rows, out);
  }
};

// the three m.def lines: logit_bias(slot, ids, vals) M · tok_lp(slot, top) M (−1 off) · tok_lp_out(slot) P →
// (lp, rank, ids, lps) of the slot's last draw call (empty lists: none). tok() → the engine's TokLp (made at init).
template <class T>
void def_tok(py::module_& m, Glp& g, T tok) {
  m.def("logit_bias", [tok](int s, const std::vector<int>& ids, const std::vector<double>& vals) {
    tok().bias(s, ids, vals);
  }, py::call_guard<py::gil_scoped_release>());
  m.def("tok_lp", [&g, tok](int s, int top) {
    if (top < -1 || top > kLpTop) qlog::fail("tok_lp", "slot %d: top %d (−1 … %d)", s, top, kLpTop);
    if (top < 0) g.drop(s);
    else g.top[s] = top, g.last.erase(s);
    tok().keep(s, top >= 0);
  }, py::call_guard<py::gil_scoped_release>());
  m.def("tok_lp_out", [&g](int s) {
    const auto it = g.last.find(s);
    if (it == g.last.end()) return std::make_tuple(std::vector<double>{}, std::vector<int>{}, std::vector<int>{},
                                                   std::vector<double>{});
    return std::make_tuple(it->second.lp, it->second.rank, it->second.ids, it->second.lps);
  });
}

}  // namespace lpb
}  // namespace PLUS_NS
