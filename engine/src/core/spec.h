// spec.h — the verify / accept half of speculative decoding, model-free. A round verifies [last, drafts…] of every
// sequence in one target step, accepts by standard speculative sampling (kernels/sample spec_accept: greedy = argmax
// matching; temp > 0 with one-hot q for greedy drafts, or — prob drafts — the q rows the drafts were drawn from), keeps
// the accepted rows and drafts the next round. A copy round verifies caller-given tokens, each row drawn as plain
// decoding draws it. The model supplies the target (SpecTarget: cache room, the verify step, commit, the drafter); the
// drafter writes its drafts / confidences into SpecSeq and, for prob drafts, how each slot's drafts were drawn (qd)
// and their q rows (qs). Every collective-free host decision here is the same on all ranks (same inputs).
// P807 strict_think (core/strict.h; off until the model's strict_set): the strict-thinking mask on every row a draw or
// an accept reads — the first draw's row, a round's verify rows (each row's mode from its own prefix: a draft close
// closes the block for the rows after it), a copy round's rows — and the drafter's chain (core/drafter.cc), from the
// per-slot state the binding moves with strict_step on its fill / step / run rows and the rounds move by their kept rows.
// P808 tool_grammar (off until a binding calls gm_set — the server's call grammar for tool_choice required / named and
// auto's calls): a slot's pending masks limit its next draw to the ids they allow — first()'s row, or a round's (or
// copy round's) verify rows, one mask a row along the drafts; used once by that draw.
// P813 spec_tree (off until the model's drafter fills SpecSeq::side and its target gives tree_verify / tree_commit):
// tree rounds — core/tree.h. The accept's kernels then run on units (a chain sequence one; a tree sequence its spine
// and one a side row, no drafts); a round without a tree sequence sends the arrays and calls of before.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <functional>
#include <vector>

#include "core/step.h"    // StepInputs
#include "core/strict.h"  // P807
#include "core/tree.h"    // P813
#include "kernels/sample/sample.h"

namespace PLUS_NS {

// One sequence in speculative generation. pos = position of `last` (emitted, not yet through the target); drafts =
// the drafter's proposals for pos + 1 …; src_ok: the slot's kept draft source is the row that produced `last` (false:
// the next round verifies none). cap (> 0): emit at most cap tokens this round (verify at most cap − 1 drafts; prob
// drafts are all verified and the cap cuts the emitted tokens only — a verify length chosen from random drafts would
// bias them). Sampling as kernels/sample: temp 0 = greedy, top_k, top_p, min_p, penalties (target rows only; pen
// owned by the caller, cnt == null = off), seed (Philox key). conf: per draft a confidence logit (the drafter's head;
// empty without one) — read by a verify-length gate / the server only, never changes a token. qp: per draft the
// drafter's own probability of it (q_i(d_i) of the truncated distribution it was drawn from; greedy drafts: 1, or —
// P809, a drafter that applies it — the argmax's probability at temperature 1) — SpecRule's input for the LATER drafts
// only.
struct SpecSeq {
  int slot = 0, pos = 0, last = 0, cap = 0;
  float temp = 0.f, top_p = 1.f, min_p = 0.f;
  int top_k = 0;
  float rep = 1.f, freq = 0.f, pres = 0.f;
  PenSeen pen{nullptr, nullptr, nullptr};
  uint64_t seed = 0;
  bool src_ok = false;
  std::vector<int> drafts;
  std::vector<float> conf, qp;
  // P813 spec_tree (core/tree.h; the model's drafter fills it when the model's patch asks — empty: a chain round): the
  // side candidates of these drafts (best-first; parents: 0 the root, 1 … |drafts| the drafts, more: side nodes) and
  // the ones the round verifies (side_use: indices, increasing — the model's lengths rule sets it, core/tree.h
  // tree_rows; no lengths hook: all). A sequence with penalties or P808 masks verifies its chain only.
  TreeSide side;
  std::vector<int> side_use;
  // P813: the drafts after the round's verified ones taken as side rows (core/tree.h tree_layout kw: d_{k+1} … — the
  // walk accepts them as any side node; the lengths rule sets it, TreeRowPick::walk; 0: none)
  int spine_walk = 0;
  bool penal() const { return pen.cnt && (rep != 1.f || freq != 0.f || pres != 0.f); }
};

// P684 spec_adapt (patches.def; the drafter applies it while it drafts): how many drafts a sequence's round drafts and
// verifies. In a draft call of at most `solo` sequences, a sampling sequence: draft 1 always; draft j + 1 (j ≥ 1) is
// drafted and verified only while
//   Π_{i ≤ j} qp_i ≥ th[j + 1]
// — the decision for draft j + 1 reads drafts 1 … j only (their own q probabilities), never draft j + 1 itself: a
// stopping time of the drafts. Exact: it is the fixed-length verification (token-wise or P016 block) of a drafter
// whose step j + 1 is "draw from q_{j+1}" while the rule continues and "draw from the target p_{j+1}" once it stopped
// (a choice made from drafts ≤ j, before the draw) — those oracle drafts are accepted with probability 1 and the
// bonus then comes from p, so stopping there is the same output law; any fixed-length verification is exact for any
// drafter. Greedy sequences (without P809, below), every sequence of a larger call and a sequence's first drafts after
// its prompt: the first `fixed` drafts (the base's count; any length is exact for greedy). Stopping early also skips
// the drafter's later chain steps when no sequence of the call continues. Larger calls keep `fixed`: there the chain
// runs to the longest sequence's length (draft ms about doubled at 4 sequences where it was measured).
// th from expected tokens per ms, no tuning: draft j is worth its row when the tokens it is expected to add,
// P(drafts 1 … j accepted | drafts < j), reach λ · ΔT_j. Estimate: the drafts already drawn are accepted with their own
// q probability (a draft's confidence as its acceptance, EAGLE-2), draft j with the measured conditional rate r_j =
// a_j / a_{j−1} (a_j: the rate draft j is accepted); λ = the tok/s at the fixed count, ΔT_j = the verify ms of one more
// row + one chain step → θ_j = λ · ΔT_j / 1000, th_j = θ_j / r_j. MODEL: th from the model's own a_j, tok/s and ms (the
// defaults: θ ≈ 0.38, r ≈ 0.62–0.67 → 0.56 0.61 0.58 0.59 for drafts 2 … 5, then 0.59). XX_SPEC_TH="t2,t3,…"
// overrides (both ranks read the env).
// P809 spec_greedy (patches.def; MODEL: the drafter applies it, with P684 — off: the above): a greedy sequence in a
// call of at most `solo` sequences drafts by the same rule instead of `fixed`. Its qp_i = the drafter's own probability
// of the token it drafted — its argmax: softmax of the draft logits at temperature 1 (kernels/sample greedy_conf_rows;
// the draft is still the argmax) — and its thresholds are thg: the same formula with the rates a_j, tok/s and ms of
// greedy rounds (MODEL; the defaults are th's). XX_SPEC_THG="t2,t3,…" overrides. Any draft length is exact for greedy
// (above), so the tokens are plain decoding's whatever the rule does: only the rows a round verifies change. Calls of
// more sequences and the first drafts after the prompt keep `fixed`.
constexpr int kSpecRuleMax = 16;
struct SpecRule {
  int fixed = 2;  // drafts a round in calls of more than solo sequences, and for greedy ones without P809 (MODEL)
  int solo = 1;   // the rule runs in draft calls of at most this many sequences
  float th[kSpecRuleMax + 1] = {0.f,  0.f,  .56f, .61f, .58f, .59f, .59f, .59f, .59f,
                                .59f, .59f, .59f, .59f, .59f, .59f, .59f, .59f};  // MODEL: th[2 …] (above)
  float thg[kSpecRuleMax + 1] = {0.f,  0.f,  .56f, .61f, .58f, .59f, .59f, .59f, .59f,
                                 .59f, .59f, .59f, .59f, .59f, .59f, .59f, .59f};  // MODEL: P809's th[2 …] (greedy)
  // drafts a round for a sequence whose first n drafts have q probabilities qp[0 … n − 1] (n ≥ 1): the decision for
  // draft n + 1 (true: draft and verify it, within kmax). greedy (P809): qp = the argmax probabilities, against thg
  bool next(const float* qp, int n, int kmax, bool greedy = false) const {
    if (n >= kmax || n >= kSpecRuleMax) return false;
    float pr = 1.f;
    for (int i = 0; i < n; i++) pr *= qp[i];
    return pr >= (greedy ? thg : th)[n + 1];
  }
};
// A model with two drafters (a default one — the checkpoint's own chain — and a block drafter): which of them drafts a
// sequence's next round. One drafter a sequence a round; a round of several sequences may hold both kinds (each drafter
// drafts its sequences, one verify step, the accept per slot with the q its drafts came from) — any choice is exact:
// the target verifies. The choice is a function of the sequence's own rounds only (what each drafter's rounds
// emitted) and of cost constants the model gives (table ms of the round for this sequence: no clock), so it is the
// same on every rank and on every replay.
//   rate of a drafter = emitted tokens / table ms over a window (sums decayed by 1 / 8 a round of that drafter)
//   start on the default (0). After `warm` rounds, and then every `per` rounds, the other drafter gets a probe of
//   `probe` rounds; it takes over when its probe rate beats the active window's by `margin`, else the next probe
//   comes after twice as many rounds (≤ period_max; back to `period` after a takeover). The first rounds of a reply
//   never lock the choice: every window keeps moving and the probes keep coming.
//   early probe: `up` rounds of the default in a row that verified its full chain and had every draft accepted (the
//   only rounds a longer block can add tokens to) — at once, at most one every `period` / 4 rounds.
//   fallback: the block drafter active and its window under the default's last window by `margin` → the default now.
// The model calls round() for every sequence of a round that verified drafts (never for copy rounds, caps to one row,
// constrained rows) with the drafter that drafted it, then next() when it drafts. Off = never construct it.
struct SpecPick {
  int warm = 8, probe = 4, period = 32, period_max = 128, up = 2;
  float margin = 0.05f;
  struct Slot {
    int active = 0, probing = -1, left = 0, since = 0, per = 0, full_run = 0, last_early = 0;
    bool first = true;
    double e[2] = {0, 0}, t[2] = {0, 0};  // decayed sums: emitted tokens, table ms
    double pe = 0, pt = 0;                // the running probe's sums
    long rounds[2] = {0, 0}, probes = 0, takeovers = 0;
  };
  std::vector<Slot> s;
  void init(int slots) { s.assign(size_t(slots), Slot{}); }
  void reset(int slot) {  // a new reply in the slot: the choice starts over (the counters stay: totals)
    Slot& q = s.at(size_t(slot));
    const Slot o = q;
    q = Slot{};
    q.rounds[0] = o.rounds[0], q.rounds[1] = o.rounds[1], q.probes = o.probes, q.takeovers = o.takeovers;
  }
  int next(int slot) const {
    const Slot& q = s.at(size_t(slot));
    return q.probing >= 0 ? q.probing : q.active;
  }
  static double rate(double e, double t) { return t > 0 ? e / t : 0.0; }
  // one round of `slot` drafted by `drafter`: tokens emitted, its table ms, full = the drafter's full length was
  // verified and every draft accepted
  void round(int slot, int drafter, int emitted, double ms, bool full) {
    Slot& q = s.at(size_t(slot));
    if (drafter < 0 || drafter > 1 || !(ms > 0)) return;
    q.rounds[drafter]++;
    if (q.per <= 0) q.per = period;
    if (q.probing >= 0) {
      if (drafter != q.probing) return;  // (a round the probe did not draft: not counted)
      q.pe += emitted, q.pt += ms;
      if (--q.left > 0) return;
      const int other = q.probing;
      const bool take = rate(q.pe, q.pt) > rate(q.e[q.active], q.t[q.active]) * (1.0 + margin);
      q.e[other] = q.pe, q.t[other] = q.pt;  // the other's window starts from its probe
      if (take) q.active = other, q.per = period, q.takeovers++;
      else q.per = q.per * 2 > period_max ? period_max : q.per * 2;
      q.probing = -1, q.since = 0, q.full_run = 0, q.pe = q.pt = 0, q.first = false;
      return;
    }
    if (drafter != q.active) return;
    q.e[drafter] = q.e[drafter] * 0.875 + emitted, q.t[drafter] = q.t[drafter] * 0.875 + ms;
    q.since++, q.last_early++;
    q.full_run = full ? q.full_run + 1 : 0;
    if (q.active == 1 && q.t[0] > 0 && rate(q.e[1], q.t[1]) < rate(q.e[0], q.t[0]) * (1.0 - margin) && q.since >= probe) {
      q.active = 0, q.since = 0, q.full_run = 0, q.per = period, q.takeovers++;  // fallback to the default
      return;
    }
    const bool early = q.active == 0 && q.full_run >= up && q.last_early >= period / 4 && q.since >= probe;
    if (q.since >= (q.first ? warm : q.per) || early) {
      q.probing = 1 - q.active, q.left = probe, q.pe = q.pt = 0, q.probes++;
      if (early) q.last_early = 0;
    }
  }
};

// round wall time per phase (cudaEvents, ms summed over rounds): verify = the target step, accept = penalties +
// spec_accept, commit = history / rollback / draft source, draft = the drafter for the next round
struct SpecStats {
  double ms_verify = 0, ms_accept = 0, ms_commit = 0, ms_draft = 0;
  double ms_agree = 0;  // P816: the rounds' exchanges (host wall, the stream synchronized)
  long rounds = 0, seqs = 0, rows = 0, verified = 0, accepted = 0, emitted = 0;
  long agree_k = 0, agree_d = 0;  // P816: sequence-rounds whose verify count / a verified draft was rank 0's, not ours
  long tree_seqs = 0, side_rows = 0, side_kept = 0;  // P813: sequence-rounds with side rows, their side rows, kept ones
};

// what the round loop needs from the model
struct SpecTarget {
  // cache room for positions < end of each slot (throws before anything changed when there is none)
  std::function<void(const std::vector<int>& slot, const std::vector<long>& end)> reserve;
  // the target step over the rows (positions consecutive per sequence, all logits [M][V]); copy: a copy round
  std::function<const float*(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                             const std::vector<int>& ss, bool copy)> verify;
  // keep[b] of the n[b] verified rows of sequence b (positions p0[b] …): histories, caches, draft sources
  std::function<void(const std::vector<SpecSeq*>&, const std::vector<int>& p0, const std::vector<int>& n,
                     const std::vector<int>& keep)> commit;
  std::function<void(const std::vector<SpecSeq*>&)> draft;  // drafts at the new anchors
  std::function<void(const std::vector<int>&)> emitted;     // a sequence's emitted tokens (optional)
  // the drafts each sequence's round verifies (optional; null: round()'s rule — the cap, then the gate): the model's
  // own rule in place of it, a stopping time of the drafts (from the drafts' confidences, the caps, its cost tables)
  std::function<std::vector<int>(const std::vector<SpecSeq*>&)> lengths;
  // P816 spec_agree (optional; null: none — each rank's own values): v [n] ints of this rank → rank 0's in place, every
  // rank at the same call with the same n (an all-gather on the engine stream, then synchronized). round() passes
  // through it each sequence's verify count and the drafts it verifies, before it builds the verify step: the rows
  // every rank runs, so drafter values that differ in their bits between the ranks (confidences, a stopping rule's
  // probabilities, a drafted token) cannot give the ranks different steps — whose collectives would never meet (12-30,
  // DSV4.1 TP2: a first round of 4 rows on rank 0 and 5 on rank 1, both ranks stuck). When the ranks agree, rank 0's
  // values are each rank's own: the same rows, the same tokens (bitwise the round without it)
  std::function<void(int* v, int n)> agree;
  // P019 sparse_logits (optional; null: every verify gives full rows). A verify run while Spec::sparse is true may
  // leave each rank's vocab-part top candidates instead of all-gathering the full rows: cands() after it → the records
  // [world][M][kSparseRec] (kernels/sample), or null when it gathered the full rows after all. full(): that verify's
  // full rows now ([M][V]: a row the records cannot decide). halves(rows, n): n rows [n][V] holding this rank's vocab
  // part in their first V/world floats (a sparse drafter's q rows) made full in place. A target with these hooks applies
  // the round's penalties and (P807) strict masks itself, inside its verify before the candidates (Spec::pen_rows while
  // pen_on, Spec::strict_part while strict_live; then sample_cands with ninf_ok).
  std::function<const SparseCand*()> cands;
  std::function<const float*()> full;
  std::function<void(float* rows, int n)> halves;
  // P812 dist_sample (optional; null: every verify gives full rows — the model sets them while its patch is on). A
  // verify run while Spec::part_only is true skips the logit rows' gather and leaves this rank's vocabulary part:
  // part() after it → that verify's rows [R][ld] of ids off … off + vp − 1 (writable: the round's penalties and P807
  // masks go into them), full() → the gather it skipped, now (the full rows [R][V], as a verify without part_only gives
  // them — from the parts as they are then). xchg(send, recv, bytes): every rank's `bytes` (a multiple of 16) from send
  // into recv + r·bytes, rank order — an all-gather on the engine stream, every rank at the same call.
  struct Part {
    float* x;
    int ld, off, vp;
  };
  std::function<Part()> part;
  std::function<void(const void* send, void* recv, size_t bytes)> xchg;
  // P813 spec_tree (optional; null: no tree round — every sequence verifies its chain). A round with a tree sequence
  // (SpecSeq::side: core/tree.h) verifies through tree_verify in place of verify — verify's rows (ids, slot, ss) but
  // pos[r] = the row's position (its sequence's pos + its depth: side rows share positions with spine rows) and tr (each
  // row's parent and the rows of its sequence it sees; chain sequences as chains) — and commits through tree_commit:
  // commit's arguments + path[b], the kept rows of sequence b as indices into its rows (increasing, path[b][0] = 0,
  // keep[b] of them). Spec::sparse / pen_on / strict_live / part_only hold for tree_verify as for verify.
  // The target's contract: row r of sequence b is computed as if the committed prefix (positions < p0) were followed
  // by its ancestors' rows only, in order: its K / V / state written at the sequence's position p0 + (r − ss[b]) (its
  // index: unique — rows ss[b] … ss[b] + n − 1 take p0 … p0 + n − 1, as n chain rows would; reserve covers them),
  // rotated at its position pos[r]; its attention (and a sparse indexer's selection) over the committed positions < p0
  // and the positions p0 + i of the bits i of tr.anc[r]. A chain's rows (anc: every row ≤ r, pos = p0 + i) are verify's
  // rows. tree_commit makes positions p0 … p0 + keep − 1 hold the kept rows — row path[j] → position p0 + j (in place
  // where path[j] == j: the spine's part always) — for everything a later step reads (caches, windows, indexer keys,
  // the drafter's context rows of those positions, states), as commit does for a chain.
  std::function<const float*(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                             const std::vector<int>& ss, const SpecTree& tr)>
      tree_verify;
  std::function<void(const std::vector<SpecSeq*>&, const std::vector<int>& p0, const std::vector<int>& n,
                     const std::vector<int>& keep, const std::vector<std::vector<int>>& path)>
      tree_commit;
};

class Spec {
 public:
  // slots, rows (≥ every verify's rows), drafts per round at most, vocabulary, the stream; world: P019's records a row
  // (the vocabulary parts: 2 or 4; world 1: no records — every verify's full rows, a cands hook unused)
  Spec(int slots, int rows, int ndraft, int vocab, cudaStream_t s, int world = 2);
  // P811's draw arrays and sample_rows_gumbel's workspace (made at the first gumbel draw, or here: a binding's warm-up
  // before the KV pool takes the room left)
  void gumbel_alloc();
  ~Spec();
  // the first token from a logits row (penalties, then sampled with q's parameters, counter q.pos): sets q.last
  int first(SpecSeq& q, float* row);
  // one round of every sequence (gate_on: draft s verified only while Π_{j≤s} σ(conf_j) ≥ gate — a stopping time of
  // the drafts: exact for drawn and greedy drafts). P813: a sequence with side candidates (SpecSeq::side, a target
  // with tree_verify / tree_commit) verifies its side rows beside its drafts — core/tree.h (layout, accept, size)
  std::vector<std::vector<int>> round(const SpecTarget& t, const std::vector<SpecSeq*>& seqs, bool draft_next,
                                      bool gate_on, float gate);
  // a copy round of one sequence: then the drafts unless every copied token and then `follow` (≥ 0) came out
  std::vector<int> copy(const SpecTarget& t, SpecSeq& q, const std::vector<int>& copy, int follow, bool draft_next);
  SpecStats stats;
  std::vector<int> verified;  // the last round's (or copy round's) verified drafts per sequence, in its order
  // the last round's (or copy round's) emitted tokens' rows of its verify step, per sequence in its order: token j of
  // sequence b was drawn from row ss_b + j (P813: its path's row ss_b + path_b[j]) — tok_lp's records (lp_bind.h Glp)
  std::vector<std::vector<int>> emit_rows;
  // P813: the last round's side rows per sequence (verified beside the drafts; 0: a chain) and kept side rows
  std::vector<int> side_rows, side_kept;

  // prob drafts: per slot how its current drafts were drawn (prob: from q with these parameters — the round's temp /
  // top_p / top_k; mp: the min_p of the draws, spec_accept's q_min_p), their q rows; sparse (P019): drawn from
  // candidate records — their records in qc, this rank's vocab half in each qs row's first V/2 floats
  struct QDraw {
    bool prob = false;
    float t = 0.f, tp = 1.f, mp = 0.f;
    int tk = 0;
    bool sparse = false;
  };
  std::vector<QDraw> qd;
  float* qs = nullptr;       // [slots][ndraft][V] fp32 (allocated on first use: qs_alloc)
  SparseCand* qc = nullptr;  // [slots][ndraft][world][kSparseRec] (qs_alloc)
  void qs_alloc();
  SpecRule rule;        // P684's / P809's thresholds (the drafter reads them when the patch is on)
  // XX_SPEC_TH / XX_SPEC_THG onto rule (the constructor calls it; a model that writes its own thresholds into rule
  // after it calls it again, so the env still overrides them)
  void rule_env();
  // MODEL: the seeds of a sequence's first draw and copy-round draws (q.seed ^ xr_first) and of the accept draws
  // (q.seed ^ xr_acc) — an engine whose earlier release keyed these streams apart keeps them
  uint64_t xr_first = 0, xr_acc = 0;
  // P811 spec_gumbel (MODEL: the model's switch, set by its binding from its patch; off = nothing below runs): every
  // target draw of first(), copy() and round() by sample_rows_gumbel (kernels/sample gumbel.cuh: Gumbel-max with the
  // noise g(seed, ctr, id), seed q.seed ^ xr_first, ctr = the drawn token's position — a row's token is a function of
  // its logits and (seed, position) only), and a round with a sampled sequence accepts while the target's draw equals
  // the draft — copy()'s rule ("coupled"): every emitted token is the target's own draw at its position, i.e. plain
  // decoding's token whatever the drafts, their count, their confidences or the round's other sequences (lossless for
  // any verify-length rule). The drafter draws with the same noise (gumbel_part_rows / its own kernels) and leaves
  // qd[slot].prob false; no q rows. Rounds of greedy sequences only keep the base path (its greedy accept is the same
  // rule, P019 records included). The binding's own plain draws (spb::Samp::gumbel) must follow the same switch.
  bool gumbel = false;
  // P816 spec_agree (SpecTarget::agree, world > 1): rank 0's verify counts and verified drafts on every rank, one
  // exchange a round (on by default — a correctness guard; the binding sets it from the patch)
  bool agree = true;
  // P019 (SpecTarget::cands): true while a verify may leave records; pen_on while it applies the round's penalties
  // itself — pen_rows on its logit rows (x [R][ld], this rank's vocabulary part [off, off + Vb))
  bool sparse = false, pen_on = false;
  void pen_rows(float* x, int ld, int off, int Vb, int R, cudaStream_t s) const;
  // P812 (SpecTarget::part): true while a round's verify may leave each rank's vocabulary part (round() decides it
  // from the round's sampling settings before the verify: kernels/sample dist_mode — one form for the whole round —, no
  // P808 masks, P811's coupled draws untruncated); the accept then runs on the parts (spec_accept_dist, or P811's
  // gumbel_part_rows + gumbel_pick) — the same tokens — and a round with a sequence the parts cannot decide (a
  // non-finite row) takes full() and the full kernels
  bool part_only = false;
  int world() const { return W_; }
  // drafts a round at most — the stride of a slot's q rows in qs / qc (a drafter with fewer drafts writes at this
  // stride: a model with two drafters sizes the loop by the longer one)
  int ndraft() const { return ND_; }

  // P840 cert_head (MODEL: the model's switch, set by its binding from its patch; off = nothing below runs): while a
  // round's (or copy round's) verify runs, cert_w holds each of its rows' screening window for a certified head
  // (kernels/cert cert.h): T·ln(1 / min_p) for a row drawn at T > 0 with min_p > 0 (0 with min_p ≥ 1), 0 for a greedy
  // row, −1 (the full head) for a row whose logits something else reads or moves — penalties, P808 masks, P807's
  // masked rows, P811's Gumbel draws, a T > 0 draw without min_p. Empty outside a verify (and with cert off). The target
  // may serve a row with any window ≥ the one given or with the full head; anything it reads beyond the draws
  // (logit_bias, logprobs) it checks itself.
  bool cert = false;
  std::vector<float> cert_w;
  static float cert_win(float t, float mp) {
    if (!(t > 0.f)) return 0.f;  // greedy (T ≤ 0 or NaN: the argmax)
    if (!(mp > 0.f) || !std::isfinite(1.4426950408889634f / t)) return -1.f;  // min_p off, or a T the weights ignore
    if (mp >= 1.f) return 0.f;
    return float(double(t) * -std::log(double(mp)) * (1.0 + 1e-6));
  }

  // P807 strict_think: the model's rule — open / close ids and its special set (close among them or not); off until
  // set (an engine that never calls it: nothing here runs). Every rank calls it alike (the binding, after it made Spec).
  Strict strict;
  void strict_set(int open, int close, const std::vector<int>& special);
  // the binding, on every fill / step / run (every rank alike, before the draw): the step's kind, input ids, slots,
  // seq_start (core/strict.h's table; nothing when off)
  void strict_step(int kind, const std::vector<int>& ids, const std::vector<int>& slot, const std::vector<int>& ss) {
    strict.step(kind, ids.data(), slot.data(), ss.data(), int(slot.size()));
  }
  // while a verify runs with some masked row and a target with candidate records (cands): strict_live — it masks its
  // own logit rows (x [R][ld], this rank's vocabulary part [off, off + Vb)) with strict_part before its candidates
  bool strict_live = false;
  void strict_part(float* x, int ld, int off, int Vb, int R, cudaStream_t s) const;
  const int* strict_ids() const { return s_ids_; }  // device: strict.ids (the drafter's chain)
  int strict_n() const { return int(strict.ids.size()); }

  // P808 tool_grammar: the next draw of `slot` only among the ids whose bit is set in its mask (a row: ⌈vocab / 32⌉
  // little-endian uint32 words — bit id & 31 of word id >> 5; the server's grammar matcher), every other logit −inf
  // after penalties and P807 (kernels/sample allow_rows). nbytes: n ≤ drafts + 1 rows of masks. Used once, by the
  // slot's next draw: first() (run, spec_begin: the first row), round() — verify rows 0 … n − 1 (row j: the masks
  // after the sequence's first j drafts; the rows after them unmasked: the server's masks end at the first draft its
  // grammar refuses, which a masked draw never accepts) — or copy() (a round then); taken at the call's start (a call
  // that throws drops it). nbytes 0 clears. Every rank alike (the binding's mirrored call). Off until called: nothing
  // allocated, no other row touched.
  void gm_set(int slot, const void* mask, size_t nbytes);
  bool gm_on(int slot) const { return slot >= 0 && size_t(slot) < gm_.size() && !gm_[size_t(slot)].empty(); }

 private:
  void agree_round(const SpecTarget& tg, const std::vector<SpecSeq*>& seqs, std::vector<int>& kk);  // P816
  int S_, LR_, ND_, V_, W_;
  cudaStream_t s_;
  float *q_, *a_temp_, *a_topp_, *a_minp_, *a_qminp_, *a_qtopp_, *s_prob_;
  int *a_qtopk_, *a_topk_, *a_next_, *a_nacc_, *a_pst_, *a_qst_, *a_dr_, *a_ntok_;
  uint64_t *a_seed_, *a_ctr_;
  PenSeq* a_pen_;
  SparseCand* qcb_;  // P019: a round's draft records in q_start order [2][rows]
  int pen_B_ = 0;
  StepInputs in_;    // the per-call arrays above (a_temp_ … a_ntok_) in one block, sent as one pinned copy
  // P807 (strict_set): the special set without close, the rows' modes [rows] (one pinned copy a call)
  int* s_ids_ = nullptr;
  int* a_smode_ = nullptr;
  StepInputs smode_;
  void strict_send(const std::vector<int>& md);
  // P808: per slot its pending masks (rows × W words; empty: none); the device block [rows] row indices + [rows][W]
  // masks (a round's rows at most), one pinned copy a draw (made at the first gm_set)
  std::vector<std::vector<uint32_t>> gm_;
  int gm_w_ = 0;
  StepInputs gin_;
  bool gin_on_ = false;
  std::vector<std::vector<uint32_t>> gm_take(const std::vector<int>& slots);  // the slots' masks, now cleared
  void gm_apply(float* x, int ld, const std::vector<int>& rows, const std::vector<const uint32_t*>& masks);
  cudaEvent_t ev_[5];
  void time_round(int B, int M);
  // P812: spec_accept_dist's workspace and q-row pointers (made at the first part round), the gumbel records
  void* dws_ = nullptr;
  StepInputs dqp_;
  bool dqp_on_ = false;
  GumbelRec* grec_ = nullptr;  // [1 + world][rows]: this rank's records, then every rank's
  // the accept of a part round (B sequences, M rows, ND drafts; qrows: draft j's q-row part or null) → nacc / next;
  // false: a sequence needs the full rows
  bool dist_accept(const SpecTarget& tg, const SpecTarget::Part& pt, int B, int M, int ND, bool sampled, bool trunc,
                   bool anyq, const std::vector<const float*>& qrows, std::vector<int>& nacc, std::vector<int>& next);
  // P811: the per-row draw arrays (temp, top_k, top_p, min_p, seed, ctr, token) [rows], one pinned copy a round, and
  // sample_rows_gumbel's workspace (made at the first gumbel draw)
  StepInputs gdr_;
  bool gdr_on_ = false;
  void* gws_ = nullptr;
  static bool truncated(float t, int tk, float tp, float mp, int V) {
    return t > 0.f && ((tk > 0 && tk < V) || tp < 1.f || mp > 0.f);
  }
};

}  // namespace PLUS_NS
