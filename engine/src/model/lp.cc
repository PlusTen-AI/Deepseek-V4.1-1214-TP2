// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): DeepSeek-V4.1-Flash-1214's hook on the common pass
// (kernels/lp/lp.h). The head is head()'s (model.cc): the EXL3 6 output matrix through kernels/exl3 (exl3_linear, the
// dec kind at every step kind — a row's bits do not depend on the rows beside it — fp32 out) over x_, the last step's
// final-norm rows (the last mHC tail's output, the head's input) of every row of the step, on the main stream's EXL3
// workspace (sized for logit_rows head rows: calls of at most that many); this rank's vocabulary half
// [64640 · rank, +64640) — the records' one row gather puts the halves together in rank order.
//
// A prompt step under P4600 pf_replay runs layers 20 … 39 on its last rows only. The scheduler calls prompt_lp_next
// (model.h) before each prompt step of a request that asks for prompt log-probabilities: that step runs every row (no
// replay), the other requests' steps keep the replay. A call that still reaches below the last layer's first row
// (rlo_[39]: a step not marked) is refused as a request error: a RuntimeError "request error · slot N: …" on every rank
// at the same call, nothing changed — the server's request-error class (common/server/link.py REQUEST_ERRORS):
// kvguard.call ends that slot's request on rank 0, the workers' replay goes on; never a process exit.
#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "model/model.h"

namespace PLUS_NS {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  char e[256];
  if (row0 < 0 || row0 + int(targets.size()) > M_) {
    std::snprintf(e, sizeof e, "request error · slot %d: prompt_lp: rows %d … %zu of the last step's %d",
                  slot_.empty() ? -1 : slot_[0], row0, row0 + targets.size(), M_);
    throw std::runtime_error(e);
  }
  if (!targets.empty() && row0 < rlo_[kLayers - 1]) {
    std::snprintf(e, sizeof e, "request error · slot %d: prompt_lp: rows %d … %zu: the last step ran layer %d from row %d "
                  "only (P4600 bounded replay — prompt_lp_next before the step)", slot_.empty() ? -1 : slot_[0], row0,
                  row0 + targets.size(), kLayers - 1, rlo_[kLayers - 1]);
    throw std::runtime_error(e);
  }
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabR, c_.rank * kVocabR);
  return lp_->run([this](int r0, int n, float* y, cudaStream_t s) {
    const int cap = std::max(1, c_.logit_rows);
    for (int o = 0; o < n; o += cap)
      exl3_linear(head_, kExl3Dec, x_ + size_t(r0 + o) * kHidden, std::min(cap, n - o), kHidden,
                  y + size_t(o) * kVocabR, s, ews(0));
  }, row0, targets, top, s_);
}

// *opt* logit_bias / tok_lp / tok_lp_out (kernels/lp/tok_lp.h): the logit rows step() leaves — lg_'s full rows
// (head_gather) or (P812) this rank's part in lg_half_; tail in step(). The DSpark drafter's head writes its own rows.
TokLp& Engine::tok_lp() {
  if (!tl_) tl_ = std::make_unique<TokLp>(c_.slots, c_.logit_rows, kVocab, kVocabR, c_.rank * kVocabR);
  return *tl_;
}

LpOut Engine::tok_lp_rows(const std::vector<int>& rows, const std::vector<int>& targets, int top) {
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabR, c_.rank * kVocabR);
  return tok_lp().records(*lp_, rows, targets, top, s_);
}

}  // namespace PLUS_NS
