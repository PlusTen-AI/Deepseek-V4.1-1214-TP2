// tok_lp.h — the optional iface calls logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2), the engine's half: per
// slot its logit_bias entries and its tok_lp switch, applied to a target step's logit rows by tail() right after the
// head — before anything draws from them (penalties, P807 / P808 masks, temperature, truncation, the accept: vLLM's
// order logit_bias, penalties, …) — and the records of the drawn tokens by records() (kernels/lp's pass).
//   tail(x, ld, R, rslot, part): row r of the step's logit rows x [R][ld] belongs to slot rslot[r] (−1: none). For a
//     slot with tok_lp on, its row's raw logits — this rank's vocabulary part [off, off + part), fp32 as the head gave
//     them: vLLM's raw_logprobs — are kept (row r of a [rows][part] store); then the slot's logit_bias entries are
//     added to its rows (x + v in fp32, one add an entry). part false: x holds the full rows every rank holds alike
//     (gathered) — every rank adds every entry; true: x holds this rank's part only (P812's verify parts) — the entries
//     inside it.
//   records(lp, rows, targets, top): the log-softmax records of the last tail's kept rows `rows` (its row indices r) at
//     `targets` — Lp::run over the kept parts (one row gather, every rank the same call): lp, rank, top ids / lps.
// A model's hook: one TokLp from init (slots, logit rows a step, the vocabulary, this rank's part and offset — Lp's),
// tail() at the end of every target step that has logit rows (never on a drafter's rows: they keep the drafter's own
// distribution — the accept then holds the biased target's: the drafts' law does not matter to an exact accept),
// clear(slot) in reset. Nothing runs and nothing is allocated while no slot asks (idle(): the step's rows untouched —
// the defaults' bits); the kept store (rows × part fp32) is made at the first tok_lp, the entries' staging at the
// first bias. The binding's half: tests/bind/lp_bind.h (Glp: tok_lp's top and records per slot, the m.def lines).
#pragma once
#include <utility>
#include <vector>

#include "core/common.h"
#include "kernels/lp/lp.h"

namespace PLUS_NS {

// x[off[i]] += v[i] for i < n (fp32 round to nearest; offsets distinct)
void add_at(float* x, const long long* off, const float* v, int n, cudaStream_t s);

class TokLp {
 public:
  // slots, logit rows a step at most, the vocabulary, this rank's part [off, off + part)
  TokLp(int slots, int rows, int vocab, int part, int off);
  ~TokLp();
  TokLp(const TokLp&) = delete;
  TokLp& operator=(const TokLp&) = delete;
  // logit_bias(slot, ids, vals): every later tail adds vals[k] at ids[k] of the slot's rows ([] []: none; an id given
  // twice: its values summed in order). Fails on an id outside the vocabulary or a count mismatch.
  void bias(int slot, const std::vector<int>& ids, const std::vector<double>& vals);
  void keep(int slot, bool on);  // tok_lp on / off: the slot's raw rows kept by every later tail
  void clear(int slot);          // reset: no bias, nothing kept
  bool idle() const { return nb_ == 0 && nk_ == 0; }
  void tail(float* x, long ld, int R, const int* rslot, bool part, cudaStream_t s);
  LpOut records(Lp& lp, const std::vector<int>& rows, const std::vector<int>& targets, int top, cudaStream_t s);

 private:
  int S_, LR_, V_, P_, off_;
  std::vector<std::vector<std::pair<int, float>>> b_;  // per slot: (id, value), ids ascending
  std::vector<char> k_;                                // per slot: tok_lp on
  std::vector<char> have_;                             // per logit row: the last tail kept it
  int nb_ = 0, nk_ = 0;                                // slots with entries / with tok_lp on
  float* raw_ = nullptr;                               // [LR_][P_]
  long long* d_off_ = nullptr;
  float* d_val_ = nullptr;
  size_t cap_ = 0;
};

}  // namespace PLUS_NS
