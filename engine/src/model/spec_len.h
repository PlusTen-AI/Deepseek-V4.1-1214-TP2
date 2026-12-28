// spec_len.h — how many of a round's drafts each sequence verifies (SpecTarget::lengths): ERNIE / Ergo's P803 conf_gate,
// P804 cap_verify, P805 verify_joint (models/ergo/engine/src/model/model.cc spec_lengths, copied: a candidate for
// common/core — the same rule in three engines), host only (tests/cpu/test_spec_len.cpp runs it on the Mac).
//   P803 off — every draft; on with gate > 0 — a sequence's drafts while Π σ(conf) ≥ gate; gate < 0 with P805 and a
//   round-cost table — the round's rows added one at a time, each the largest next product Π_{i ≤ j} σ(conf_b,i) of
//   any sequence (a prefix of each), while each raises the round's expected emitted tokens per ms(B, R) (the table:
//   ms of a round of B sequences and R verify rows, rank 0's on every rank); the first pick that does not ends the
//   rows. P804: no row past the cap (cap tokens need cap − 1 drafts).
// DeepSeek-V4.1: P811 spec_gumbel on — the emitted tokens are the target's own draws whatever is verified, so any
// length rule is lossless; off — standard speculative sampling (spec_accept, P016) is exact for any length that is a
// stopping time of the drafts, which this rule is: draft j + 1's row is chosen from conf_j (the hidden row j and the
// Markov embedding of draft j — never draft j + 1 itself) and the other sequences' (independent) drafts. It picks the
// rows by the drafter's confidence head (model.py DSparkConfidenceHead) and the round's real row cost —
// the number of drafts follows the sequences in the round and their confidences, one rule
// at every temperature, one drafter. σ(conf_j) is the head's own calibration and is used as it is: on 7,200
// logged rounds (12-17, code / prose, T 1 / T 0, 1 and 4 sequences, every draft verified) the acceptance of draft j + 1
// after j accepted fits σ(1.07 · conf − 0.02) (coupling) / σ(1.06 · conf + 0.05) (spec_accept) — the map's replay
// changes tokens / ms by < 0.2 %, and the rule replays at the Dinkelbach optimum (rows while worth λ · ms, λ the
// throughput it reaches) within 0.5 %.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace PLUS_NS {

struct SpecLenSeq {
  const float* conf = nullptr;  // confidence logits of the drafts (n_conf of them; fewer than the drafts: no gate)
  int n_conf = 0;
  int drafts = 0;  // drafted
  int cap = 0;     // > 0: at most cap tokens this round
  // a copy in a shared round (P168, decode.copy_shared — the binding's spec_round_copy): its drafts are copied tokens
  // without confidences, verified whole (P804: ≤ cap − 1); with P805 its rows count in the round (each copied token
  // as one expected token) and the others' rows are picked beside them
  bool copy = false;
};

inline float spec_sigm(float x) { return 1.f / (1.f + std::exp(-x)); }

// table: [B][rmax + 1] ms (rmax 0: none)
inline std::vector<int> spec_lengths(const std::vector<SpecLenSeq>& q, bool conf_gate, float gate, bool cap_verify,
                                     bool verify_joint, const std::vector<float>& table, int rmax) {
  const int B = int(q.size()), W = rmax + 1;
  const bool joint = conf_gate && gate < 0.f && verify_joint && rmax > 0 && size_t(B) * W <= table.size();
  std::vector<int> k(B, 0), n(B, 0);
  for (int b = 0; b < B; b++) {
    n[b] = q[b].drafts;
    if (q[b].cap > 0 && cap_verify) n[b] = std::max(0, std::min(n[b], q[b].cap - 1));
    if (q[b].copy || !conf_gate || gate == 0.f || q[b].n_conf < q[b].drafts) {
      k[b] = n[b];
    } else if (gate > 0.f) {
      float s = 1.f;
      while (k[b] < n[b] && (s *= spec_sigm(q[b].conf[k[b]])) >= gate) k[b]++;
    }
  }
  if (!joint) {
    for (int b = 0; b < B; b++)
      if (conf_gate && gate < 0.f) k[b] = n[b];  // (no table: every draft)
    return k;
  }
  int R = B;
  float E = float(B);
  for (int b = 0; b < B; b++)  // (copies: their rows whole)
    if (q[b].copy) R += n[b], E += float(n[b]);
  const float* ms = table.data() + size_t(B - 1) * W;
  std::vector<float> p(B, 1.f);
  std::vector<int> nx(B, 0), pick;
  if (R > rmax) return n;
  float best = E / ms[R];
  size_t bm = 0;
  while (R < rmax) {
    int c = -1;
    float g = -1.f;
    for (int i = 0; i < B; i++)
      if (!q[i].copy && nx[i] < n[i] && nx[i] < q[i].n_conf) {
        const float v = p[i] * spec_sigm(q[i].conf[nx[i]]);
        if (v > g) g = v, c = i;
      }
    if (c < 0) break;
    if (!((E + g) / ms[R + 1] > best)) break;  // the first pick that does not raise tokens / ms ends the rows
    p[c] = g, nx[c]++, R++, E += g;
    pick.push_back(c);
    best = E / ms[R], bm = pick.size();
  }
  for (int b = 0; b < B; b++) k[b] = q[b].copy ? n[b] : 0;
  for (size_t i = 0; i < bm; i++) k[pick[i]]++;
  return k;
}

}  // namespace PLUS_NS
