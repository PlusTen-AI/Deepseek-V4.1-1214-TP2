// spec.cc — speculative rounds: verify, accept, commit, next drafts (contract: spec.h).
#include "core/spec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "core/log.h"
#include "core/names.h"
#include "core/step.h"          // parse_list
#include "kernels/misc/misc.h"  // onehot_rows

namespace PLUS_NS {

namespace {
// zeroed device array. The memset runs on the legacy stream, which does not order with the engine's non-blocking
// streams: wait for it, so work issued later (qs_alloc's first use: the drafter's q rows) never races the zeroing.
template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
  return p;
}
}  // namespace

Spec::Spec(int slots, int rows, int ndraft, int vocab, cudaStream_t s, int world)
    : S_(slots), LR_(rows), ND_(ndraft), V_(vocab), W_(world), s_(s) {
  // (P019 records: world 2 or 4; world 1 has none — its sampling and acceptance take the full rows, a model offers no
  // cands hook there)
  if (W_ != 1 && W_ != 2 && W_ != 4) qlog::fail("spec", "world %d (1, 2 or 4)", W_);
  const size_t LR = LR_;
  q_ = dmalloc<float>(LR * V_), s_prob_ = dmalloc<float>(LR), a_qminp_ = dmalloc<float>(LR);
  a_qtopp_ = dmalloc<float>(LR), a_qtopk_ = dmalloc<int>(LR);
  qcb_ = dmalloc<SparseCand>(size_t(W_) * LR * kSparseRec);
  in_.init({LR * 4, LR * 4, LR * 4, LR * 4, LR * 8, LR * 8, (LR + 1) * 4, (LR + 1) * 4, LR * 4, LR * sizeof(PenSeq),
            LR * 4, LR * 4, LR * 4});
  a_temp_ = reinterpret_cast<float*>(in_.at(0)), a_topp_ = reinterpret_cast<float*>(in_.at(1));
  a_minp_ = reinterpret_cast<float*>(in_.at(2)), a_topk_ = reinterpret_cast<int*>(in_.at(3));
  a_seed_ = reinterpret_cast<uint64_t*>(in_.at(4)), a_ctr_ = reinterpret_cast<uint64_t*>(in_.at(5));
  a_pst_ = reinterpret_cast<int*>(in_.at(6)), a_qst_ = reinterpret_cast<int*>(in_.at(7));
  a_dr_ = reinterpret_cast<int*>(in_.at(8)), a_pen_ = reinterpret_cast<PenSeq*>(in_.at(9));
  a_next_ = reinterpret_cast<int*>(in_.at(10)), a_nacc_ = reinterpret_cast<int*>(in_.at(11));
  a_ntok_ = reinterpret_cast<int*>(in_.at(12));
  qd.assign(S_, QDraw{});
  for (auto& e : ev_) CUDA_CHECK(cudaEventCreate(&e));
  rule_env();
}

void Spec::rule_env() {
  auto take = [](const char* e, float* th) {  // "t2,t3,…" → th[2 …] (the ones not named keep their value)
    if (!e || !*e) return;
    double t[kSpecRuleMax - 1];
    for (int i = 0; i < kSpecRuleMax - 1; i++) t[i] = th[i + 2];
    parse_list(e, t, kSpecRuleMax - 1);
    for (int i = 0; i < kSpecRuleMax - 1; i++) th[i + 2] = float(t[i]);
  };
  take(std::getenv(PLUS_ENV("SPEC_TH")), rule.th);    // P684's thresholds t2, t3, … (rule.th[2 …])
  take(std::getenv(PLUS_ENV("SPEC_THG")), rule.thg);  // P809's (greedy sequences: rule.thg[2 …])
}

Spec::~Spec() {
  for (void* p : std::initializer_list<void*>{q_, s_prob_, a_qminp_, a_qtopp_, a_qtopk_, qcb_, qs, qc, s_ids_, dws_,
                                              static_cast<void*>(grec_)})
    if (p) cudaFree(p);
  if (dqp_on_) dqp_.destroy();
  in_.destroy();
  if (a_smode_) smode_.destroy();
  if (gin_on_) gin_.destroy();
  if (gdr_on_) gdr_.destroy();
  if (gws_) cudaFree(gws_);
  for (auto e : ev_) cudaEventDestroy(e);
}

void Spec::gumbel_alloc() {  // P811
  if (gdr_on_) return;
  const size_t LR = LR_;
  gdr_.init({LR * 4, LR * 4, LR * 4, LR * 4, LR * 8, LR * 8, LR * 4});
  gdr_on_ = true;
  gws_ = dmalloc<uint8_t>(gumbel_ws_bytes(LR_));
}

void Spec::qs_alloc() {
  if (!qs) qs = dmalloc<float>(size_t(S_) * ND_ * V_);
  if (!qc) qc = dmalloc<SparseCand>(size_t(S_) * ND_ * W_ * kSparseRec);
}

void Spec::pen_rows(float* x, int ld, int off, int Vb, int R, cudaStream_t s) const {
  if (pen_on) penalize_rows(x, ld, off, Vb, V_, R, a_pst_, a_qst_, a_dr_, pen_B_, a_pen_, s);
}

void Spec::strict_set(int open, int close, const std::vector<int>& special) {
  if (close < 0 || close >= V_ || open < 0 || open >= V_) qlog::fail("spec", "strict_set: open %d, close %d (vocab %d)", open, close, V_);
  strict.set(open, close, special, S_);
  for (int v : strict.ids)
    if (v >= V_) qlog::fail("spec", "strict_set: id %d ≥ vocab %d", v, V_);
  if (s_ids_) CUDA_CHECK(cudaFree(s_ids_));
  s_ids_ = dmalloc<int>(strict.ids.size());
  CUDA_CHECK(cudaMemcpy(s_ids_, strict.ids.data(), strict.ids.size() * 4, cudaMemcpyHostToDevice));
  if (!a_smode_) {
    smode_.init({size_t(LR_) * 4});
    a_smode_ = reinterpret_cast<int*>(smode_.at(0));
  }
  qlog::info("spec", "P807 strict_think · open %d · close %d · %zu ids masked while open", open, close, strict.ids.size());
}

void Spec::strict_send(const std::vector<int>& md) {
  const StepInputs::Up up[] = {{a_smode_, md.data(), md.size() * 4}};
  smode_.send_pinned(up, 1, md.size() * 4, s_);
}

void Spec::strict_part(float* x, int ld, int off, int Vb, int R, cudaStream_t s) const {
  if (strict_live) strict_rows(x, ld, off, Vb, R, a_smode_, s_ids_, strict_n(), strict.close, s);
}

void Spec::gm_set(int slot, const void* mask, size_t nbytes) {
  if (slot < 0 || slot >= S_) qlog::fail("spec", "gm_set: slot %d of %d", slot, S_);
  if (gm_.empty()) gm_.assign(size_t(S_), {});
  std::vector<uint32_t>& g = gm_[size_t(slot)];
  if (!nbytes) {
    g.clear();
    return;
  }
  const int W = (V_ + 31) / 32;
  if (nbytes % (size_t(W) * 4) || nbytes / (size_t(W) * 4) > size_t(ND_ + 1))
    qlog::fail("spec", "gm_set: masks of %zu bytes (vocab %d: %d words a row, ≤ %d rows)", nbytes, V_, W, ND_ + 1);
  if (!gin_on_) {  // (first use: the device block for a round's rows and masks)
    gm_w_ = W;
    gin_.init({size_t(LR_) * 4, size_t(LR_) * W * 4});
    gin_on_ = true;
    qlog::info("spec", "P808 tool_grammar · grammar masks of %d words a row (≤ %d rows a draw)", W, LR_);
  }
  g.resize(nbytes / 4);
  std::memcpy(g.data(), mask, nbytes);
}

std::vector<std::vector<uint32_t>> Spec::gm_take(const std::vector<int>& slots) {
  std::vector<std::vector<uint32_t>> out;
  for (int s : slots) {
    out.push_back(std::move(gm_[size_t(s)]));
    gm_[size_t(s)].clear();
  }
  return out;
}

// the masks (gm_w_ words each) into the device block (one pinned copy) and onto rows `rows` of x (full rows [·][ld])
void Spec::gm_apply(float* x, int ld, const std::vector<int>& rows, const std::vector<const uint32_t*>& masks) {
  const int n = int(rows.size());
  if (!n) return;
  if (n > LR_ || masks.size() != rows.size()) qlog::fail("spec", "gm_apply: %d rows, %zu masks", n, masks.size());
  uint32_t* dm = reinterpret_cast<uint32_t*>(gin_.at(1));
  std::vector<StepInputs::Up> up{{gin_.at(0), rows.data(), size_t(n) * 4}};
  for (int i = 0; i < n; i++) up.push_back({dm + size_t(i) * gm_w_, masks[size_t(i)], size_t(gm_w_) * 4});
  gin_.send_pinned(up.data(), int(up.size()), size_t(gin_.at(1) - gin_.base()) + size_t(n) * gm_w_ * 4, s_);
  allow_rows(x, ld, V_, n, reinterpret_cast<const int*>(gin_.at(0)), dm, gm_w_, s_);
}

bool Spec::dist_accept(const SpecTarget& tg, const SpecTarget::Part& pt, int B, int M, int ND, bool sampled,
                       bool trunc, bool anyq, const std::vector<const float*>& qrows, std::vector<int>& nacc,
                       std::vector<int>& next) {
  const int rows = 2 * LR_;  // target rows + draft rows
  // units (B): a round's sequences, or with P813 tree rounds its chains — at most one a target row, so ≤ max(S_, LR_)
  // (the workspace's sequence capacity; the exchanges move d.B units, not the capacity)
  const int su = std::max(S_, LR_);
  if (!dws_) dws_ = dmalloc<uint8_t>(dist_ws_bytes(rows, su, W_));
  if (!dqp_on_) dqp_.init({size_t(LR_) * sizeof(void*)}), dqp_on_ = true;
  if (ND) {
    const StepInputs::Up up[] = {{dqp_.at(0), qrows.data(), size_t(ND) * sizeof(void*)}};
    dqp_.send_pinned(up, 1, size_t(ND) * sizeof(void*), s_);
  }
  DistAccept d{};
  d.p = pt.x, d.ldp = pt.ld, d.q = reinterpret_cast<const float* const*>(dqp_.at(0));
  d.off = pt.off, d.Vp = pt.vp, d.V = V_, d.world = W_, d.B = B, d.M = M, d.ND = ND;
  d.p_start = a_pst_, d.q_start = a_qst_, d.drafts = a_dr_, d.temp = a_temp_, d.min_p = a_minp_;
  d.q_min_p = anyq ? a_qminp_ : nullptr, d.seed = a_seed_, d.ctr = a_ctr_, d.sampled = sampled;
  d.top_k = a_topk_, d.top_p = a_topp_, d.trunc = trunc;
  d.ws = dws_, d.rows = rows, d.seqs = su, d.n_acc = a_nacc_, d.next = a_next_;
  const int np = dist_phases(d);
  for (int ph = 0; ph < np; ph++) {  // each phase's kernels, then its exchange (every rank alike)
    const DistX x = spec_accept_dist(ph, d, s_);
    tg.xchg(x.send, x.recv, x.bytes);
  }
  spec_accept_dist(np, d, s_);
  CUDA_CHECK(cudaEventRecord(ev_[2], s_));
  CUDA_CHECK(cudaMemcpyAsync(nacc.data(), a_nacc_, B * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaMemcpyAsync(next.data(), a_next_, B * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  return std::find(nacc.begin(), nacc.end(), kSparseDense) == nacc.end();
}

void Spec::time_round(int B, int M) {
  CUDA_CHECK(cudaEventRecord(ev_[4], s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  float ms[4];
  for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev_[i], ev_[i + 1]));
  stats.ms_verify += ms[0], stats.ms_accept += ms[1], stats.ms_commit += ms[2], stats.ms_draft += ms[3];
  stats.rounds++, stats.seqs += B, stats.rows += M;
}

int Spec::first(SpecSeq& q, float* row) {
  const auto gm = gm_on(q.slot) ? gm_take({q.slot}) : std::vector<std::vector<uint32_t>>{};  // P808: taken now
  if (q.penal()) {
    PenSeq ps{q.pen, q.rep, q.freq, q.pres};
    const int st[2] = {0, 1};
    CUDA_CHECK(cudaMemcpyAsync(a_pen_, &ps, sizeof ps, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(a_pst_, st, 8, cudaMemcpyHostToDevice, s_));
    penalize_rows(row, V_, 0, V_, V_, 1, a_pst_, nullptr, nullptr, 1, a_pen_, s_);
  }
  if (const int m = strict.state(q.slot)) {  // P807: the row after the slot's last input (kFirst: close masked too)
    strict_send({m});
    strict_rows(row, V_, 0, V_, 1, a_smode_, s_ids_, strict_n(), strict.close, s_);
  }
  if (!gm.empty()) gm_apply(row, V_, {0}, {gm[0].data()});  // P808: the grammar's allowed ids only (its first mask)
  const float t = q.temp, tp = q.top_p, mp = q.min_p;
  const uint64_t sd = q.seed ^ xr_first, ct = uint64_t(q.pos);
  CUDA_CHECK(cudaMemcpyAsync(a_temp_, &t, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_topp_, &tp, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_minp_, &mp, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_topk_, &q.top_k, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_seed_, &sd, 8, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_ctr_, &ct, 8, cudaMemcpyHostToDevice, s_));
  if (gumbel) {  // P811: the row's Gumbel draw at its position
    gumbel_alloc();
    sample_rows_gumbel(row, 1, V_, a_temp_, a_topk_, a_topp_, a_minp_, a_seed_, a_ctr_, a_next_,
                       truncated(t, q.top_k, tp, mp, V_), gws_, s_);
  } else {
    sample_rows(row, 1, V_, a_temp_, a_topk_, a_topp_, a_minp_, a_seed_, a_ctr_, a_next_, s_prob_, s_);
  }
  int tok = 0;
  CUDA_CHECK(cudaMemcpyAsync(&tok, a_next_, 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  q.last = tok;
  return tok;
}

// P816 spec_agree: rank 0's verify count k and its k verified drafts on every rank — per sequence [k, d_0 … d_{LR−2}]
// ints, one exchange (SpecTarget::agree; the same B and width on every rank: the round's sequences are the server's).
// A sequence whose values were not rank 0's takes them (its drafts past them stay: no row reads them this round)
void Spec::agree_round(const SpecTarget& tg, const std::vector<SpecSeq*>& seqs, std::vector<int>& kk) {
  const auto t0 = std::chrono::steady_clock::now();
  const int B = int(seqs.size()), W = LR_;  // (k ≤ LR_ − 1: a sequence's rows fit the logit rows)
  std::vector<int> v(size_t(B) * W, -1);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    v[size_t(b) * W] = kk[b];
    for (int j = 0; j < kk[b] && j < W - 1; j++) v[size_t(b) * W + 1 + j] = q.drafts[j];
  }
  tg.agree(v.data(), int(v.size()));
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    const int* r = v.data() + size_t(b) * W;
    const int k = std::max(0, std::min(r[0], W - 1));
    if (k != kk[b]) stats.agree_k++;
    if (int(q.drafts.size()) < k) q.drafts.resize(size_t(k), -1);
    bool d = false;
    for (int j = 0; j < k; j++)
      if (q.drafts[j] != r[1 + j]) q.drafts[j] = r[1 + j], d = true;
    stats.agree_d += d;
    kk[b] = k;
  }
  stats.ms_agree += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<std::vector<int>> Spec::round(const SpecTarget& tg, const std::vector<SpecSeq*>& seqs, bool draft_next,
                                          bool gon, float gate) {
  const int B = int(seqs.size()), V = V_;
  if (B < 1 || B > S_) qlog::fail("spec", "round: %d sequences", B);
  std::vector<int> ids, pos, slot, ss{0}, qst{0}, dr, kv(B), p0(B), nr(B), lasts(B);
  std::vector<float> tmp, tpp, mpp;
  std::vector<int> tpk;
  std::vector<uint64_t> sd, ct;
  std::vector<PenSeq> pen(B);
  std::vector<long> end(B);
  bool sampled = false, penal = false, anyq = false, sp = bool(tg.cands) && W_ > 1;  // (world 1: full rows)
  std::vector<char> qp(B);
  std::vector<float> qmp(B);  // spec_accept's q_min_p: the drafts' own (prob drafts), else the sequence's
  std::vector<float> qtp(B);  // … q_top_p / q_top_k: the same
  std::vector<int> qtk(B);
  // P808: a constrained sequence's masks, taken now — its rows 0 … n − 1 under them (row j: after its first j drafts;
  // the server's masks reach the first draft its grammar refuses, which no masked draw accepts: later rows never emit)
  std::vector<int> gsl, grow;
  std::vector<const uint32_t*> gptr;
  for (int b = 0; b < B; b++)
    if (gm_on(seqs[b]->slot)) gsl.push_back(seqs[b]->slot);
  const auto gmk = gm_take(gsl);
  const std::vector<int> len = tg.lengths ? tg.lengths(seqs) : std::vector<int>{};
  if (tg.lengths && int(len.size()) != B) qlog::fail("spec", "round: %zu lengths for %d sequences", len.size(), B);
  // P813: a tree sequence's rows (core/tree.h: its spine, then its side rows) — a sequence with side candidates, its
  // drafts' source kept, no penalties, no P808 masks, a target with the tree hooks
  std::vector<TreeLayout> lay(B);
  std::vector<char> tree(B, 0);
  std::vector<int> rdep;  // every row's depth (P811's draw positions; a chain row: its index)
  bool tr = false;
  // each sequence's verified drafts k — the rows of the step below — first, for all of them: P816 then makes them rank
  // 0's on every rank (and the drafts those rows hold) before any row is built
  std::vector<int> kk(B);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    int k = q.src_ok ? int(q.drafts.size()) : 0;
    // prob drafts drawn from q are verified with that q — all of them: a verify length chosen from their content (a
    // cap at a drafted end token) would bias them; the cap then cuts the emitted tokens only (below), which is lossless.
    // (P684's stopping rule already chose how many there are while drafting: spec.h SpecRule.)
    // Drawn at another temperature than the round's (a changed sequence): none verified. Their truncation may
    // differ from the round's (a drafter drawing at the temperature only — vLLM's DSpark draws): spec_accept truncates
    // the draft rows with what the draws used (q_top_k / q_top_p / q_min_p) and the target rows with the sequence's —
    // exact for the q the drafts really came from.
    const QDraw& w = qd[q.slot];
    qp[b] = k > 0 && w.prob;
    if (qp[b] && !(w.t == q.temp)) k = 0, qp[b] = false;
    anyq |= bool(qp[b]);
    qmp[b] = qp[b] ? w.mp : q.min_p;
    qtp[b] = qp[b] ? w.tp : q.top_p, qtk[b] = qp[b] ? w.tk : q.top_k;
    if (tg.lengths) k = std::min(k, std::max(0, len[b]));  // the model's rule in place of the cap and the gate
    else if (q.cap > 0 && !qp[b]) k = std::min(k, q.cap - 1);
    // the gate: conf_j depends on the drafts before j only — the choice for d_s never looks at d_s (a stopping time
    // of the drafts), so it stays exact for drawn drafts. Host fp32 on the same confidences: every rank the same k.
    if (!tg.lengths && gon && k > 0 && q.conf.size() >= size_t(k)) {
      float pr = 1.f;
      int g = 0;
      while (g < k && (pr *= 1.f / (1.f + std::exp(-q.conf[g]))) >= gate) g++;
      k = g;
    }
    kk[b] = k;
  }
  if (agree && tg.agree && W_ > 1) agree_round(tg, seqs, kk);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    const QDraw& w = qd[q.slot];
    const int k = kk[b];
    kv[b] = k, p0[b] = q.pos, nr[b] = k + 1, lasts[b] = q.last;
    const bool gmb = std::find(gsl.begin(), gsl.end(), q.slot) != gsl.end();
    if (tg.tree_verify && tg.tree_commit && q.src_ok && (!q.side.tok.empty() || q.spine_walk > 0) && !q.penal() && !gmb) {
      std::vector<int> use;
      if (tg.lengths) use = q.side_use;
      else for (int i = 0; i < int(q.side.size()); i++) use.push_back(i);
      lay[b] = tree_layout(q.last, q.drafts, k, q.side, use, tg.lengths ? q.spine_walk : 0);
      tree[b] = lay[b].rows() > k + 1, tr |= bool(tree[b]);
    }
    if (const auto g = std::find(gsl.begin(), gsl.end(), q.slot); g != gsl.end()) {
      const std::vector<uint32_t>& m = gmk[size_t(g - gsl.begin())];
      const int n = std::min(int(m.size()) / gm_w_, k + 1);
      for (int j = 0; j < n; j++) grow.push_back(int(ids.size()) + j), gptr.push_back(m.data() + size_t(j) * gm_w_);
    }
    if (tree[b]) {  // P813: the spine's rows as a chain's, then the side rows (their depth's position)
      const TreeLayout& L = lay[b];
      for (int r = 0; r < L.rows(); r++) ids.push_back(L.tok[r]), pos.push_back(q.pos + L.depth[r]), rdep.push_back(L.depth[r]);
      nr[b] = L.rows();
    } else {
      for (int j = 0; j <= k; j++) ids.push_back(j ? q.drafts[j - 1] : q.last), pos.push_back(q.pos + j), rdep.push_back(j);
    }
    for (int j = 0; j < k; j++) dr.push_back(q.drafts[j]);
    slot.push_back(q.slot);
    ss.push_back(int(ids.size()));
    qst.push_back(int(dr.size()));
    end[b] = q.pos + nr[b];
    tmp.push_back(q.temp), tpp.push_back(q.top_p), mpp.push_back(q.min_p), tpk.push_back(q.top_k);
    sd.push_back(q.seed ^ xr_acc), ct.push_back(uint64_t(q.pos));
    pen[b] = PenSeq{q.penal() ? q.pen : PenSeen{nullptr, nullptr, nullptr}, q.rep, q.freq, q.pres};
    sampled |= q.temp > 0.f;
    penal |= q.penal();
    // P019: records decide every row of the round (sampling parameters inside the records' reach, a drawn q in records)
    sp = sp && sparse_ok(q.temp, q.top_k, q.top_p, V) &&
         (!qp[b] || (w.sparse && w.tp == q.top_p && w.tk == q.top_k));  // (records: q's truncation = the round's)
  }
  const int M = int(ids.size()), ND = int(dr.size());
  if (M > LR_) qlog::fail("spec", "verify of %d rows > %d rows", M, LR_);
  if (!gsl.empty()) sp = false;  // P808: masked rows want full rows (the records cannot carry the mask)
  const bool coupled = gumbel && sampled;  // P811: the rows' Gumbel draws decide (full rows, or P812's parts)
  if (coupled) sp = false;
  // P812: the accept from this rank's vocabulary part (the verify then skips its gather) — every sequence's settings
  // inside what the parts decide exactly (kernels/sample dist_mode; drawn q rows untruncated, not P019's records; at
  // most kSparseMaxK drafts when sampled; one-hot drafts inside [0, V)), no P808 masks; P811's coupled draws
  // untruncated. Form U: no sampled sequence truncated by top-k / top-p; form T: every sampled one inside P019's reach;
  // a round of both kinds, or with one outside them, takes the full rows.
  bool dp = bool(tg.part) && bool(tg.xchg) && W_ > 1 && gsl.empty();
  bool trany = false, fu = false, ft = false;
  for (int b = 0; b < B && dp; b++) {
    const SpecSeq& q = *seqs[b];
    const QDraw& w = qd[q.slot];
    trany |= truncated(q.temp, q.top_k, q.top_p, q.min_p, V);
    if (coupled) continue;
    const int md = dist_mode(q.temp, q.top_k, q.top_p, V);
    fu |= md == 1, ft |= md == 2;
    dp = md >= 0 && (md == 0 || kv[b] <= kSparseMaxK) && (!qp[b] || (!w.sparse && dist_mode(q.temp, qtk[b], qtp[b], V) == 1));
  }
  for (int d : dr) dp = dp && d >= 0 && d < V;
  if (coupled) dp = dp && !trany;
  else dp = dp && !(fu && ft);
  const bool dtrunc = dp && ft;
  if (dp) sp = false;
  // P807: each row's mode, from its own prefix (row 0's input is `last`, row j's the draft before it)
  std::vector<int> smd;
  bool sany = false;
  if (strict.on()) {
    smd.resize(M);
    for (int b = 0; b < B; b++)
      if (tree[b])  // P813: a row's mode from its own path (its parent's mode, then its input)
        for (int r = 0; r < nr[b]; r++)
          smd[ss[b] + r] = strict.after(r ? smd[ss[b] + lay[b].par[r]] : strict.state(slot[b]), ids[ss[b] + r]);
      else
        strict.rows(strict.state(slot[b]), ids.data() + ss[b], ss[b + 1] - ss[b], smd.data() + ss[b]);
    for (int m : smd) sany |= m != 0;
  }
  // P813: the accept's units — a chain sequence one (its rows, its drafts); a tree sequence its spine (rows 0 … k, its
  // drafts) and then one a side row (one row, no drafts: that row's own draw, counter pos + depth). Without a tree
  // sequence: one a sequence — the arrays as they were
  std::vector<int> u0(B), useq, ust{0}, uqs{0}, utk, ulast, uqtk;
  std::vector<float> utmp, utpp, umpp, uqmp, uqtp;
  std::vector<uint64_t> usd, uct;
  std::vector<PenSeq> upen;
  if (tr) {
    for (int b = 0; b < B; b++) {
      const SpecSeq& q = *seqs[b];
      const int k = kv[b], nu = tree[b] ? nr[b] - k : 1;
      u0[b] = int(useq.size());
      for (int u = 0; u < nu; u++) {
        useq.push_back(b);
        ust.push_back(ss[b] + k + 1 + u), uqs.push_back(qst[b + 1]);
        utmp.push_back(tmp[b]), utpp.push_back(tpp[b]), umpp.push_back(mpp[b]), utk.push_back(tpk[b]);
        usd.push_back(sd[b]), uct.push_back(u ? uint64_t(q.pos) + uint64_t(lay[b].depth[k + u]) : ct[b]);
        upen.push_back(u ? PenSeq{PenSeen{nullptr, nullptr, nullptr}, 1.f, 0.f, 0.f} : pen[b]);
        ulast.push_back(lasts[b]);
        uqmp.push_back(qmp[b]), uqtp.push_back(qtp[b]), uqtk.push_back(qtk[b]);
      }
    }
  } else {
    for (int b = 0; b < B; b++) u0[b] = b;
    ust = ss, uqs = qst, utmp = tmp, utpp = tpp, umpp = mpp, utk = tpk, usd = sd, uct = ct, upen = pen, ulast = lasts;
    uqmp = qmp, uqtp = qtp, uqtk = qtk;
  }
  const int BU = int(ust.size()) - 1;
  if (BU > LR_) qlog::fail("spec", "round: %d accept units > %d rows", BU, LR_);
  tg.reserve(slot, end);  // (throws: the round did not happen)
  CUDA_CHECK(cudaEventRecord(ev_[0], s_));
  // the round's arrays, one pinned copy (the target's own penalties read them inside its verify)
  const StepInputs::Up up[] = {{a_temp_, utmp.data(), size_t(BU) * 4}, {a_topp_, utpp.data(), size_t(BU) * 4},
                               {a_minp_, umpp.data(), size_t(BU) * 4},  {a_topk_, utk.data(), size_t(BU) * 4},
                               {a_seed_, usd.data(), size_t(BU) * 8},   {a_ctr_, uct.data(), size_t(BU) * 8},
                               {a_pst_, ust.data(), size_t(BU + 1) * 4}, {a_qst_, uqs.data(), size_t(BU + 1) * 4},
                               {a_dr_, dr.data(), size_t(ND) * 4},    {a_pen_, upen.data(), size_t(BU) * sizeof(PenSeq)},
                               {a_next_, ulast.data(), size_t(BU) * 4}};
  in_.send_pinned(up, int(sizeof up / sizeof up[0]), size_t(in_.at(11) - in_.base()), s_);
  if (penal) penalty_add(a_pen_, BU, nullptr, nullptr, nullptr, a_next_, V, s_);  // the round's `last` counts first
  if (anyq) {
    CUDA_CHECK(cudaMemcpyAsync(a_qminp_, uqmp.data(), BU * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(a_qtopp_, uqtp.data(), BU * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(a_qtopk_, uqtk.data(), BU * 4, cudaMemcpyHostToDevice, s_));
  }
  if (sany) strict_send(smd);
  if (cert) {  // P840: each row's window (spec.h)
    cert_w.assign(size_t(M), -1.f);
    for (int b = 0; b < B; b++) {
      const SpecSeq& q = *seqs[b];
      const bool gmb = std::find(gsl.begin(), gsl.end(), q.slot) != gsl.end();
      const float w = q.penal() || gmb || coupled ? -1.f : cert_win(q.temp, q.min_p);
      for (int r = ss[b]; r < ss[b + 1]; r++) cert_w[size_t(r)] = sany && smd[size_t(r)] ? -1.f : w;
    }
  }
  sparse = sp, pen_on = penal && tg.cands, pen_B_ = BU, strict_live = sany && tg.cands, part_only = dp;
  float* lg;
  if (tr) {  // P813: every row's parent and the rows it sees (chain sequences as chains)
    SpecTree st;
    st.par.assign(size_t(M), -1), st.depth = rdep, st.anc.assign(size_t(M), 0);
    for (int b = 0; b < B; b++)
      for (int r = 0; r < nr[b]; r++) {
        const int pr = tree[b] ? lay[b].par[r] : r - 1;
        st.par[ss[b] + r] = pr >= 0 ? ss[b] + pr : -1;
        st.anc[ss[b] + r] = tree[b] ? lay[b].anc[r] : (2ull << r) - 1;
      }
    lg = const_cast<float*>(tg.tree_verify(ids, pos, slot, ss, st));
  } else {
    lg = const_cast<float*>(tg.verify(ids, pos, slot, ss, false));
  }
  sparse = false, pen_on = false, strict_live = false, part_only = false;
  cert_w.clear();
  const SparseCand* pc = sp ? tg.cands() : nullptr;  // (null: the verify gathered full rows)
  CUDA_CHECK(cudaEventRecord(ev_[1], s_));
  SpecTarget::Part pt{};
  if (dp) {  // P812: this rank's part — the round's penalties and P807 masks into it (the full rows' bits, part by part)
    pt = tg.part();
    if (penal) penalize_rows(pt.x, pt.ld, pt.off, pt.vp, V, M, a_pst_, a_qst_, a_dr_, BU, a_pen_, s_);
    if (sany) strict_rows(pt.x, pt.ld, pt.off, pt.vp, M, a_smode_, s_ids_, strict_n(), strict.close, s_);
  } else {
    if (penal && !tg.cands) penalize_rows(lg, V, 0, V, V, M, a_pst_, a_qst_, a_dr_, BU, a_pen_, s_);
    if (sany && !tg.cands) strict_rows(lg, V, 0, V, M, a_smode_, s_ids_, strict_n(), strict.close, s_);
    gm_apply(lg, V, grow, gptr);  // P808 (full rows: sp and dp are off then)
  }
  std::vector<int> nacc(BU), next(BU);  // per unit (no tree: per sequence)
  auto read = [&] {
    CUDA_CHECK(cudaMemcpyAsync(nacc.data(), a_nacc_, BU * 4, cudaMemcpyDeviceToHost, s_));
    CUDA_CHECK(cudaMemcpyAsync(next.data(), a_next_, BU * 4, cudaMemcpyDeviceToHost, s_));
    CUDA_CHECK(cudaStreamSynchronize(s_));
  };
  bool done = false;  // P812: decided from the parts
  if (dp && !coupled) {
    std::vector<const float*> qrows(size_t(ND), nullptr);  // drawn drafts: their q rows' part; greedy / copied: one-hot
    for (int b = 0; b < B; b++)
      for (int j = 0; j < kv[b] && qp[b]; j++)
        qrows[size_t(qst[b] + j)] = qs + (size_t(seqs[b]->slot) * ND_ + j) * V + pt.off;
    done = dist_accept(tg, pt, BU, M, ND, sampled, dtrunc, anyq, qrows, nacc, next);
    if (!done) lg = const_cast<float*>(tg.full());  // a non-finite row: the full rows (penalised), the full kernels
  } else if (dp) {
    done = true;  // P811's draws from the parts (below)
  }
  if (pc) {  // P019: the drafts' records in q_start order (sampling sequences; greedy rows ignore q)
    const size_t R = kSparseRec * sizeof(SparseCand);
    for (int b = 0; b < B; b++)
      for (int h = 0; h < W_ && qp[b]; h++)  // rank h's records of the drafts → rows q_start[b] … of part h
        CUDA_CHECK(cudaMemcpy2DAsync(qcb_ + (size_t(h) * LR_ + qst[b]) * kSparseRec, R,
                                     qc + (size_t(seqs[b]->slot) * ND_ * W_ + h) * kSparseRec, W_ * R, R, kv[b],
                                     cudaMemcpyDeviceToDevice, s_));
    spec_accept_sparse(pc, W_, M, a_pst_, qcb_, LR_, a_qst_, a_dr_, BU, V, a_temp_, a_topk_, a_topp_, a_minp_,
                       anyq ? a_qminp_ : nullptr, a_seed_, a_ctr_, a_nacc_, a_next_, s_);
    CUDA_CHECK(cudaEventRecord(ev_[2], s_));
    read();
    if (std::find(nacc.begin(), nacc.end(), kSparseDense) != nacc.end())  // a NaN / inf row: the full rows, same keys
      pc = nullptr, lg = const_cast<float*>(tg.full());
  }
  if (coupled) {  // P811: every row drawn at its position (copy()'s keys), kept while the draw equals the draft
    gumbel_alloc();
    std::vector<float> gt(M), gp(M), gm(M);
    std::vector<int> gk(M), drawn(M);
    std::vector<uint64_t> gs(M), gc(M);
    bool tr = false;
    for (int b = 0; b < B; b++) {
      const SpecSeq& q = *seqs[b];
      for (int j = ss[b]; j < ss[b + 1]; j++) {
        gt[j] = q.temp, gk[j] = q.top_k, gp[j] = q.top_p, gm[j] = q.min_p;
        gs[j] = q.seed ^ xr_first, gc[j] = uint64_t(q.pos) + 1 + uint64_t(rdep[j]);  // row j draws pos + 1 + its depth
      }
      tr |= truncated(q.temp, q.top_k, q.top_p, q.min_p, V);
    }
    float *dt = reinterpret_cast<float*>(gdr_.at(0)), *dpp = reinterpret_cast<float*>(gdr_.at(2));
    float* dm = reinterpret_cast<float*>(gdr_.at(3));
    int *dk = reinterpret_cast<int*>(gdr_.at(1)), *dtok = reinterpret_cast<int*>(gdr_.at(6));
    uint64_t *ds = reinterpret_cast<uint64_t*>(gdr_.at(4)), *dc = reinterpret_cast<uint64_t*>(gdr_.at(5));
    const StepInputs::Up gu[] = {{dt, gt.data(), size_t(M) * 4}, {dk, gk.data(), size_t(M) * 4},
                                 {dpp, gp.data(), size_t(M) * 4}, {dm, gm.data(), size_t(M) * 4},
                                 {ds, gs.data(), size_t(M) * 8}, {dc, gc.data(), size_t(M) * 8}};
    gdr_.send_pinned(gu, int(sizeof gu / sizeof gu[0]), size_t(gdr_.at(6) - gdr_.base()), s_);
    if (dp) {  // P812: each rank's part records, every rank's, the pick — sample_rows_gumbel's tokens (untruncated)
      if (!grec_) grec_ = dmalloc<GumbelRec>(size_t(1 + W_) * LR_);
      gumbel_part_rows(pt.x, pt.ld, M, pt.vp, pt.off, dt, ds, dc, grec_, gws_, s_);
      tg.xchg(grec_, grec_ + LR_, size_t(M) * sizeof(GumbelRec));
      gumbel_pick(grec_ + LR_, W_, M, M, dtok, s_);
    } else {
      sample_rows_gumbel(lg, M, V, dt, dk, dpp, dm, ds, dc, dtok, tr, gws_, s_);
    }
    CUDA_CHECK(cudaEventRecord(ev_[2], s_));
    CUDA_CHECK(cudaMemcpyAsync(drawn.data(), dtok, size_t(M) * 4, cudaMemcpyDeviceToHost, s_));
    CUDA_CHECK(cudaStreamSynchronize(s_));
    for (int b = 0; b < B; b++) {
      int n = 0;
      while (n < kv[b] && drawn[ss[b] + n] == seqs[b]->drafts[n]) n++;
      nacc[u0[b]] = n, next[u0[b]] = drawn[ss[b] + n];
      for (int r = kv[b] + 1; tree[b] && r < nr[b]; r++) nacc[u0[b] + r - kv[b]] = 0, next[u0[b] + r - kv[b]] = drawn[ss[b] + r];
    }
  }
  if (!pc && !coupled && !done) {
    const float* qrows = q_;
    if (sampled && ND && !anyq) {
      onehot_rows(q_, V, a_dr_, ND, s_);  // greedy drafts: q one-hot at the draft
    } else if (sampled && ND) {  // prob drafts: their own rows (one sequence: in place), one-hot for greedy drafts
      const size_t QB = size_t(ND_) * V;
      if (B == 1) {
        qrows = qs + size_t(seqs[0]->slot) * QB;
        if (qd[seqs[0]->slot].sparse) tg.halves(const_cast<float*>(qrows), kv[0]);
      } else {
        for (int b = 0; b < B; b++) {
          if (!kv[b]) continue;
          float* dst = q_ + size_t(qst[b]) * V;
          if (qp[b]) {
            CUDA_CHECK(cudaMemcpyAsync(dst, qs + size_t(seqs[b]->slot) * QB, size_t(kv[b]) * V * 4,
                                       cudaMemcpyDeviceToDevice, s_));
            if (qd[seqs[b]->slot].sparse) tg.halves(dst, kv[b]);
          } else {
            onehot_rows(dst, V, a_dr_ + qst[b], kv[b], s_);
          }
        }
      }
    }
    // (prob drafts: q_min_p = the min_p their draws used, QDraw::mp; a one-hot row stays itself under any truncation)
    spec_accept(lg, a_pst_, qrows, a_qst_, a_dr_, BU, V, a_temp_, a_topk_, a_topp_, a_minp_, anyq ? a_qminp_ : nullptr,
                a_seed_, a_ctr_, a_nacc_, a_next_, s_, anyq ? a_qtopk_ : nullptr, anyq ? a_qtopp_ : nullptr);
    CUDA_CHECK(cudaEventRecord(ev_[2], s_));
    read();
  }
  std::vector<std::vector<int>> out(B), path(tr ? B : 0);
  std::vector<int> keep(B), ntok(BU, 0);
  side_rows.assign(size_t(B), 0), side_kept.assign(size_t(B), 0);
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    const int u = u0[b];
    if (nacc[u] < 0 || nacc[u] > kv[b]) qlog::fail("spec", "spec_accept: n_acc %d of %d drafts", nacc[u], kv[b]);
    std::vector<int> t;
    if (tree[b]) {  // P813: the spine's result, then the side rows' draws into the children carrying them
      std::vector<int> draw(size_t(nr[b]), -1);
      for (int r = kv[b] + 1; r < nr[b]; r++) draw[r] = next[u + r - kv[b]];
      path[b] = tree_walk(lay[b], nacc[u], next[u], draw.data(), t);
      side_rows[b] = nr[b] - kv[b] - 1, side_kept[b] = int(path[b].size()) - 1 - nacc[u];
      stats.tree_seqs++, stats.side_rows += side_rows[b], stats.side_kept += side_kept[b];
    } else {
      t.assign(q.drafts.begin(), q.drafts.begin() + nacc[u]);
      t.push_back(next[u]);
      if (tr)
        for (int r = 0; r < int(t.size()); r++) path[b].push_back(r);
    }
    const int na = int(t.size()) - 1;  // (tokens kept before the cap, the last one aside)
    const int kp = q.cap > 0 ? std::min<int>(q.cap, int(t.size())) : int(t.size());
    t.resize(kp);
    if (tr) path[b].resize(kp);
    keep[b] = kp, ntok[u] = kp - 1;
    out[b] = t;
    stats.verified += nr[b] - 1, stats.accepted += na, stats.emitted += kp;
  }
  verified = kv;
  emit_rows.assign(size_t(B), {});
  for (int b = 0; b < B; b++)
    for (int j = 0; j < keep[b]; j++) emit_rows[size_t(b)].push_back(ss[b] + (tr ? path[b][j] : j));
  if (!smd.empty())  // P807: the state after each sequence's kept rows
    for (int b = 0; b < B; b++) strict.set_state(seqs[b]->slot, smd[ss[b] + (tr ? path[b][keep[b] - 1] : keep[b] - 1)]);
  if (tg.emitted)
    for (const auto& t : out) tg.emitted(t);
  if (tr) tg.tree_commit(seqs, p0, nr, keep, path);
  else tg.commit(seqs, p0, nr, keep);
  if (penal) {  // the kept drafts count now; the last emitted token counts with its round (tree sequences: none)
    CUDA_CHECK(cudaMemcpyAsync(a_ntok_, ntok.data(), BU * 4, cudaMemcpyHostToDevice, s_));
    penalty_add(a_pen_, BU, a_dr_, a_qst_, a_ntok_, nullptr, V, s_);
  }
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    q.pos += keep[b];
    q.last = out[b].back();
    q.drafts.clear(), q.conf.clear(), q.qp.clear();
    q.side.clear(), q.side_use.clear(), q.spine_walk = 0;
    q.src_ok = true;
  }
  CUDA_CHECK(cudaEventRecord(ev_[3], s_));
  if (draft_next) tg.draft(seqs);
  time_round(B, M);
  return out;
}

// One sequence's round whose drafts are the caller's c_1 … c_k: one target step over [last, c_1 … c_k], every row
// drawn as plain decoding draws that position (sample_rows, the drawn token's position as the Philox counter,
// penalties with the row's copied tokens before it as extras), c_i kept while row i − 1's draw equals it — the tokens
// of plain decoding itself.
std::vector<int> Spec::copy(const SpecTarget& tg, SpecSeq& q, const std::vector<int>& copy, int follow,
                            bool draft_next) {
  if (gm_on(q.slot)) return round(tg, {&q}, draft_next, false, 0.f)[0];  // P808: a constrained sequence: a round
  const int k = int(copy.size()), M = k + 1, V = V_;
  if (k < 1 || M > LR_ || k > kPenMaxX)
    qlog::fail("spec", "copy round: %d copied tokens (1 … %d)", k, std::min(LR_ - 1, kPenMaxX));
  if (q.cap > 0 && k > q.cap - 1) qlog::fail("spec", "copy round: %d copied tokens, cap %d", k, q.cap);
  std::vector<int> ids(M), pos(M);
  ids[0] = q.last;
  for (int i = 0; i < M; i++) pos[i] = q.pos + i;
  for (int i = 0; i < k; i++) ids[i + 1] = copy[i];
  tg.reserve({q.slot}, {long(q.pos) + M});  // (throws: the round did not happen)
  CUDA_CHECK(cudaEventRecord(ev_[0], s_));
  const bool gd = gumbel && q.temp > 0.f;  // P811: the Gumbel draws (full rows)
  const bool pen = q.penal(), sp = tg.cands && W_ > 1 && sparse_ok(q.temp, q.top_k, q.top_p, V) && !gd;
  std::vector<float> tmp(M, q.temp), tpp(M, q.top_p), mpp(M, q.min_p);
  std::vector<int> tpk(M, q.top_k), drawn(M);
  std::vector<uint64_t> sd(M, q.seed ^ xr_first), ct(M);
  for (int i = 0; i < M; i++) ct[i] = uint64_t(q.pos) + 1 + i;  // row i draws position q.pos + 1 + i
  const PenSeq ps{q.pen, q.rep, q.freq, q.pres};
  const int st[2] = {0, M}, qs2[2] = {0, k};
  const StepInputs::Up up[] = {{a_temp_, tmp.data(), size_t(M) * 4}, {a_topp_, tpp.data(), size_t(M) * 4},
                               {a_minp_, mpp.data(), size_t(M) * 4},  {a_topk_, tpk.data(), size_t(M) * 4},
                               {a_seed_, sd.data(), size_t(M) * 8},   {a_ctr_, ct.data(), size_t(M) * 8},
                               {a_pst_, st, 8},                       {a_qst_, qs2, 8},
                               {a_dr_, copy.data(), size_t(k) * 4},   {a_pen_, &ps, sizeof ps},
                               {a_next_, &q.last, 4}};
  in_.send_pinned(up, int(sizeof up / sizeof up[0]), size_t(in_.at(11) - in_.base()), s_);
  if (pen) penalty_add(a_pen_, 1, nullptr, nullptr, nullptr, a_next_, V, s_);  // `last` counts first
  std::vector<int> smd;  // P807: each row's mode (a copied close closes the block for the rows after it)
  bool sany = false;
  if (strict.on()) {
    smd.resize(M);
    strict.rows(strict.state(q.slot), ids.data(), M, smd.data());
    for (int m : smd) sany |= m != 0;
    if (sany) strict_send(smd);
  }
  sparse = sp, pen_on = pen && tg.cands, pen_B_ = 1, strict_live = sany && tg.cands;
  if (cert) {  // P840: each row's window (spec.h)
    const float w = pen || gd ? -1.f : cert_win(q.temp, q.min_p);
    cert_w.assign(size_t(M), w);
    if (sany)
      for (int r = 0; r < M; r++)
        if (smd[size_t(r)]) cert_w[size_t(r)] = -1.f;
  }
  float* lg = const_cast<float*>(tg.verify(ids, pos, {q.slot}, {0, M}, true));
  sparse = false, pen_on = false, strict_live = false;
  cert_w.clear();
  const SparseCand* pc = sp ? tg.cands() : nullptr;
  CUDA_CHECK(cudaEventRecord(ev_[1], s_));
  if (pen && !tg.cands) penalize_rows(lg, V, 0, V, V, M, a_pst_, a_qst_, a_dr_, 1, a_pen_, s_);
  if (sany && !tg.cands) strict_rows(lg, V, 0, V, M, a_smode_, s_ids_, strict_n(), strict.close, s_);
  auto read = [&] {
    CUDA_CHECK(cudaMemcpyAsync(drawn.data(), a_next_, M * 4, cudaMemcpyDeviceToHost, s_));
    CUDA_CHECK(cudaEventRecord(ev_[2], s_));
    CUDA_CHECK(cudaStreamSynchronize(s_));
  };
  if (pc) {  // P019: drawn from the records (a NaN / inf row: the full rows, same keys)
    sample_rows_sparse(pc, W_, M, M, V, a_temp_, a_topk_, a_topp_, a_minp_, a_seed_, a_ctr_, a_next_, s_prob_, s_);
    read();
    if (std::find(drawn.begin(), drawn.end(), kSparseDense) != drawn.end()) pc = nullptr, lg = const_cast<float*>(tg.full());
  }
  if (!pc && gd) {
    gumbel_alloc();
    sample_rows_gumbel(lg, M, V, a_temp_, a_topk_, a_topp_, a_minp_, a_seed_, a_ctr_, a_next_,
                       truncated(q.temp, q.top_k, q.top_p, q.min_p, V), gws_, s_);
    read();
  } else if (!pc) {
    sample_rows(lg, M, V, a_temp_, a_topk_, a_topp_, a_minp_, a_seed_, a_ctr_, a_next_, s_prob_, s_);
    read();
  }
  int nacc = 0;
  while (nacc < k && drawn[nacc] == copy[nacc]) nacc++;
  std::vector<int> t(copy.begin(), copy.begin() + nacc);
  t.push_back(drawn[nacc]);
  const int kp = q.cap > 0 ? std::min<int>(q.cap, int(t.size())) : int(t.size());
  t.resize(kp);
  stats.verified += k, stats.accepted += nacc, stats.emitted += kp;
  verified.assign(1, k);
  emit_rows.assign(1, {});
  for (int j = 0; j < kp; j++) emit_rows[0].push_back(j);
  if (!smd.empty()) strict.set_state(q.slot, smd[kp - 1]);  // P807: the state after the kept rows
  if (tg.emitted) tg.emitted(t);
  tg.commit({&q}, {q.pos}, {M}, {kp});
  if (pen && kp > 1) {
    const int nt = kp - 1;
    CUDA_CHECK(cudaMemcpyAsync(a_ntok_, &nt, 4, cudaMemcpyHostToDevice, s_));
    penalty_add(a_pen_, 1, a_dr_, a_qst_, a_ntok_, nullptr, V, s_);
  }
  q.pos += kp;
  q.last = t.back();
  q.drafts.clear(), q.conf.clear(), q.qp.clear();
  q.src_ok = true;
  CUDA_CHECK(cudaEventRecord(ev_[3], s_));
  const bool on = follow >= 0 && nacc == k && kp == M && t.back() == follow;  // the copy goes on: no drafts
  if (draft_next && !on) tg.draft({&q});
  time_round(1, M);
  return t;
}

}  // namespace PLUS_NS
