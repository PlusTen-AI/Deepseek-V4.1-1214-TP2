// engine.cpp — the binding of the whole engine (model/model.h), iface 1 (docs/iface.md): one TP2 rank per process.
// Kind table (iface §1.3) — the kind picks the kernels (Engine::step takes it), never the row count:
//   fill(PROMPT) · step(LAST) · run(LAST)                          prefill-kind: prefill kernels (P4600 bounded replay
//                                                                   on a one-sequence step without all-row logits)
//   fill(INJECT) · step(INJECT / DECODE / VERIFY) · run(DECODE)    decode-kind: decode / verify kernels (≤ 64 rows a
//                                                                   sequence)
// The head's logit rows run the EXL3 dec chain at every kind (fp32, this rank's vocabulary half, all-gathered). Plain
// decoding samples each sequence's last row with core/spec's first draw. Draft rounds (cfg.draft {kind "dspark", n 5}):
// core/spec (Spec) with the engine's target (verify, commit, the DSpark drafts and their verify lengths — model/dspark.h
// through model/layer.h DraftIface). P811 spec_gumbel (on): Spec::gumbel — every target draw (run's plain draws through
// Spec::first too) Gumbel-max with the noise f(seed, position, id), a round keeps drafts while the target's draw equals
// them (the binding's draws are all Spec's: no spb::Samp here).
// Vision (model/vision.h; server/media.py feed): vision_encode(uint8 [H, W, 3] cpu) · vision_stage · set_input_embeds,
// all mirrored (the pixels travel in the call; the replicated tower gives the same bits on both ranks).
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

#include <execinfo.h>
#include <unistd.h>

#include "core/log.h"
#include "core/names.h"
#include "core/stage.h"
#include "core/stall.h"
#include "model/model.h"
#include "model/patches.h"
#include "model/vision.h"
#include "disk_bind.h"
#include "iface_bind.h"
#include "lp_bind.h"
#include "spec_bind.h"

using namespace PLUS_NS;

namespace {
std::unique_ptr<Engine> E;
std::unique_ptr<Spec> g_spec;  // the sampling of run() (core/spec first draws) and the draft rounds
SpecTarget g_tg;
std::map<int, SpecSeq> g_sq;   // per slot: its speculative sequence (spec_begin)
spb::Pens g_pen;               // per slot (spec_bind.h)

torch::Tensor rows_out(const float* lg, int R) { return spb::rows_out(lg, R, kVocab, E->stream()); }
// *opt* logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2; lp_bind.h, kernels/lp/tok_lp.h): each draw call's
// records of the tokens it drew for the asking slots (the engine's kept raw rows of the last step)
lpb::Glp g_glp;
LpOut glp_rec(const std::vector<int>& rows, const std::vector<int>& t, int top) { return E->tok_lp_rows(rows, t, top); }
void spec_make() {
  g_spec = std::make_unique<Spec>(E->cfg().slots, E->cfg().logit_rows, E->drafts(), kVocab, E->stream());
  if (E->drafter()) g_spec->qs_alloc();  // drawn drafts' q rows (server/model.py PROB_DRAFTS)
  g_spec->rule.fixed = E->drafts();
  g_spec->gumbel = patch::on(patch::spec_gumbel);  // P811: one rule for every target draw, plain or in a round
  g_spec->agree = patch::on(patch::spec_agree);  // P816: rank 0's verify counts / drafts on every rank
  E->spec = g_spec.get();
  g_tg = E->target();
  g_sq.clear();
}
Spec& spec() {
  if (!g_spec) spec_make();
  g_spec->gumbel = patch::on(patch::spec_gumbel);  // (P811 as it is now: a test may flip it between calls)
  g_spec->agree = patch::on(patch::spec_agree);  // (P816 likewise)
  return *g_spec;
}
std::vector<SpecSeq*> seqs_of(const std::vector<int>& slots) { return spb::seqs_of(g_sq, slots); }

// cfg.extra values arrive as str(): "None" / "" = not given
bool given(const std::string& v) { return !v.empty() && v != "None"; }
bool off_word(const std::string& v) { return !given(v) || v == "off" || v == "0" || v == "False" || v == "false"; }
template <class T, class F>
T num(const ifb::Cfg& k, const char* key, T def, F conv) {
  const std::string v = k.get(key, "");
  if (!given(v)) return def;
  try {
    return T(conv(v));
  } catch (const std::exception&) {
    qlog::fail("init", "cfg.extra %s \"%s\": not a number", key, v.c_str());
  }
}

py::dict init(const py::dict& cfg) {
  const ifb::Cfg k = ifb::read_cfg(cfg);
  if (k.world != kWorld)
    qlog::fail("init", "world %d: DeepSeek-V4.1-Flash's engine runs on %d ranks (server/model.py WORLDS)", k.world, kWorld);
  if (k.draft && (k.draft_kind != "dspark" || k.draft_n != kDrafts))
    qlog::fail("init", "drafter %s × %d (this engine: dspark × %d)", k.draft_kind.c_str(), k.draft_n, kDrafts);
  // the server's own keys (iface §1.2): prefill_8bit "fp8" = the prompt's EXL3 linears at the official FP8 precision
  // (model.py linear 181-198: act_quant's FP8 activations; the routed experts too); no FP8 prompt attention here
  const std::string p8 = k.get("prefill_8bit", "off");
  if (!off_word(p8) && p8 != "fp8")
    qlog::fail("init", "prefill_8bit \"%s\": this model has \"fp8\" (the official precision) or \"off\"", p8.c_str());
  if (!off_word(k.get("prefill_attn_fp8", "False")))
    qlog::fail("init", "prefill_attn_fp8: no FP8 prompt attention in this engine (server/model.py PREFILL_ATTN_FP8)");
  EngineCfg c;
  c.model_dir = k.model, c.table = k.table, c.rank = k.rank, c.world = k.world, c.head_ip = k.head_ip, c.port = k.port;
  c.slots = k.slots, c.ctx = k.ctx, c.max_rows = k.max_rows, c.logit_rows = k.logit_rows, c.kv_pool = k.pool;
  c.draft = k.draft;
  // cfg.extra (server/model.py init_extra): the Engram store (map file, row cache GiB, I/O queue depth, its CPU), the
  // indexer's workspace; the two shards as the container sees them (EXTRA_FILES "env": DSV41_ENGRAM_L1 / _L14)
  if (given(k.get("engram_map"))) c.engram_map = k.get("engram_map");
  c.engram_cache_gib = num<double>(k, "engram_cache_gib", c.engram_cache_gib, [](const std::string& v) { return std::stod(v); });
  c.engram_qd = num<int>(k, "engram_qd", c.engram_qd, [](const std::string& v) { return std::stoi(v); });
  c.engram_cpu = num<int>(k, "engram_cpu", -1, [](const std::string& v) { return std::stoi(v); });
  c.idx_ws_mib = num<size_t>(k, "idx_ws_mib", size_t(512), [](const std::string& v) { return std::stoul(v); });
  c.graph_cap = std::max(32, num<int>(k, "graph_cap", 128, [](const std::string& v) { return std::stoi(v); }));
  // the server's memory floors (server/main.py: the hard floor, the rank 0 HTTP process's growth, a dip; none: 0 = off)
  const auto gib = [](const std::string& v) { return std::stod(v); };
  c.mem_hard_gib = num<double>(k, "memory_hard_floor_gib", 0.0, gib);
  c.mem_rank0_gib = num<double>(k, "memory_rank0_gib", 0.0, gib);
  c.mem_dip_gib = num<double>(k, "memory_dip_gib", 0.0, gib);
  c.pf_fp8 = p8 == "fp8";
  const char* l1 = std::getenv(PLUS_ENV("ENGRAM_L1"));
  const char* l14 = std::getenv(PLUS_ENV("ENGRAM_L14"));
  if (l1 && *l1) c.engram_shard[0] = l1;
  if (l14 && *l14) c.engram_shard[1] = l14;
  {
    py::gil_scoped_release nogil;
    E = std::make_unique<Engine>(c);
    g_pen.init(k.slots, kVocab);
  }
  py::dict f = ifb::facts(k.world, kVocab, kSpecRows, E->drafts());
  f["kv"] = "window fp8 · compressed fp4 · index keys fp4";
  f["drafter"] = E->drafter() ? "dspark" : "";
  f["engram"] = !c.engram_shard[0].empty() && !c.engram_shard[1].empty();
  // the vision tower (model/vision.h, replicated): span rows an image at most, its weights' device GiB a rank
  const Vision* v = E->vision();
  f["vision"] = v != nullptr;
  f["vision_tokens"] = v ? Vision::kMaxSpan : 0;
  f["vision_gib"] = v ? double(v->weight_bytes()) / 1073741824.0 : 0.0;
  return f;
}

void slot_reset(int s) {
  E->reset(s);
  g_sq.erase(s), g_glp.drop(s);  // (logit_bias / tok_lp: reset clears them — the engine's side in reset)
  if (g_spec) g_spec->gm_set(s, nullptr, 0);  // (P808: no mask outlives the slot's sequence)
}

void close_engine() {
  dkb::shutdown();  // ([prefix]: its threads and pinned buffers before the engine)
  if (!E) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  g_sq.clear(), g_glp = lpb::Glp{};
  g_spec.reset();
  g_pen.free_all();
  E.reset();
}

void fill(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& ss, const std::vector<int>&) {
  ifb::check_kind(kind, ifb::kFillKinds, "fill");
  E->step(kind, ids, pos, slot, ss, false);
}

// *opt* server.checkpoint_inside (docs/iface.md): fill of one sequence (PROMPT) that also saves its state at `at`
// rounded down to CKPT_ALIGN 2, inside its rows, into checkpoint buffer id (Engine::ckpt_inside: the bytes ckpt_save
// stores after a fill that ends there) → the position saved, or −1 (buffer id empty — also when the fill throws, e.g.
// KV pool full: the server's books count it free)
long fill_ckpt(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
               const std::vector<int>& ss, const std::vector<int>& nxt, long at, int id) {
  ifb::check_kind(kind, ifb::kFillKinds, "fill_ckpt");
  E->ckpt_inside(slot.size() == 1 && kind == kPrompt ? slot[0] : -1, at, id);
  try {
    fill(kind, ids, pos, slot, ss, nxt);
  } catch (...) {
    E->ckpt_inside(-1, 0, -1);  // (a throw before the step took it: no request left for a later one)
    E->ckpt_drop(id);
    throw;
  }
  return E->ckpt_inside_done();
}

// *opt* server.checkpoint_inside + checkpoint_last (docs/iface.md): a prompt's LAST step of one sequence (step(kind, …,
// false, {}): the last row's logits kept for spec_begin) that also saves its state at `at` rounded down to CKPT_ALIGN 2,
// inside its rows, into checkpoint buffer id — the same Engine::ckpt_inside as fill_ckpt (a LAST step is prefill-kind:
// the same rows, rings and bytes) → the position saved, or −1 (buffer id empty — also when the step throws)
long last_ckpt(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
               const std::vector<int>& ss, long at, int id) {
  ifb::check_kind(kind, ifb::kStepKinds, "last_ckpt");
  E->ckpt_inside(slot.size() == 1 && kind == kLast ? slot[0] : -1, at, id);
  try {
    E->step(kind, ids, pos, slot, ss, false);
  } catch (...) {
    E->ckpt_inside(-1, 0, -1);  // (a throw before the step took it: no request left for a later one)
    E->ckpt_drop(id);
    throw;
  }
  return E->ckpt_inside_done();
}

torch::Tensor step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows) {
  ifb::check_kind(kind, ifb::kStepKinds, "step");
  torch::Tensor out;
  {
    py::gil_scoped_release nogil;
    const float* lg = E->step(kind, ids, pos, slot, ss, all_logits, all_logits ? std::vector<int>{} : rows);
    out = rows_out(lg, E->logit_rows_last());
  }
  return out;
}

// a step + the draw of each sequence's last row (plain decoding): core/spec's first draw (penalties, temperature,
// min_p, top-k, top-p; key (seed, ctr)); DECODE rows count as generated tokens for the penalties
std::vector<int> run(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p, const std::vector<int64_t>& seed,
                     const std::vector<int64_t>& ctr, const std::vector<double>& rep, const std::vector<double>& freq,
                     const std::vector<double>& pres) {
  ifb::check_kind(kind, ifb::kRunKinds, "run");
  const int B = int(slot.size());
  std::vector<SpecSeq> q = spb::run_seqs(g_pen, slot, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres, "run");
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  spb::run_counts(g_pen, kind, q, ids, ss, E->stream());
  float* lg = const_cast<float*>(E->step(kind, ids, pos, slot, ss, false));
  std::vector<int> out(B);
  for (int b = 0; b < B; b++) out[b] = sp.first(q[b], lg + size_t(b) * kVocab);
  if (g_glp.on()) {  // (*opt* tok_lp: sequence b's token from logit row b)
    std::vector<std::vector<int>> lr(static_cast<size_t>(B)), tk(static_cast<size_t>(B));
    for (int b = 0; b < B; b++) lr[size_t(b)] = {b}, tk[size_t(b)] = {out[size_t(b)]};
    g_glp.after(glp_rec, slot, lr, tk);
  }
  return out;
}

void pen_begin(int slot, const std::vector<int>& prompt) { g_pen.begin(slot, prompt, E->stream()); }
void pen_add(int slot, const std::vector<int>& toks) { g_pen.add(slot, toks, E->stream()); }

// P684 spec_adapt's rule (core/spec.h SpecRule; both ranks): th = [t2, t3, …] (empty: keep; P809's greedy thg the same
// table — one rule for every temperature), fixed drafts and solo sequences (≤ 0: keep) → the rule now as [fixed, solo,
// t2, t3, …]
std::vector<double> spec_rule(const std::vector<double>& th, int fixed, int solo) {
  SpecRule& r = spec().rule;
  for (size_t i = 0; i < th.size() && i + 2 <= size_t(kSpecRuleMax); i++) r.th[i + 2] = r.thg[i + 2] = float(th[i]);
  if (fixed > 0) r.fixed = fixed;
  if (solo > 0) r.solo = solo;
  std::vector<double> out{double(r.fixed), double(r.solo)};
  for (int i = 2; i <= kSpecRuleMax; i++) out.push_back(r.th[i]);
  return out;
}

// args (server/model.py draft_args): gate (P803: > 0 the confidence gate, < 0 P805's joint choice by round_cost / rmax,
// 0 every draft), round_cost / rmax (P805's table, server/dspark_cost.py: [B][rmax + 1] ms — a collective, both ranks
// make this call alike), fixed (the block), th / solo (P684's rule; DSV41_SPEC_TH wins over th; DSpark rounds take
// their lengths from the drafter — SpecTarget::lengths — so the rule only sizes the round loop)
py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (!E->cfg().draft || !E->drafter()) qlog::fail("spec", "draft_init: the drafter was not made (init cfg.draft)");
  if (kind != "dspark") qlog::fail("spec", "draft_init %s (this engine: dspark)", kind.c_str());
  const float gate = args.contains("gate") ? args["gate"].cast<float>() : 0.f;
  const std::vector<float> cost =
      args.contains("round_cost") ? args["round_cost"].cast<std::vector<float>>() : std::vector<float>{};
  const int rmax = args.contains("rmax") ? args["rmax"].cast<int>() : 0;
  if (gate < 0.f && cost.empty())
    qlog::fail("spec", "draft_init: gate %g (P805) without a round_cost table (server/model.py draft_args)", gate);
  {
    py::gil_scoped_release nogil;
    spec_make();
    E->set_gate(gate);
    E->spec_round_cost(cost, rmax);  // (empty: none — both ranks alike)
  }
  const char* env = std::getenv(PLUS_ENV("SPEC_TH"));
  std::vector<double> th;
  if (args.contains("th") && !(env && *env)) th = args["th"].cast<std::vector<double>>();
  const auto rule = spec_rule(th, args.contains("fixed") ? args["fixed"].cast<int>() : 0,
                              args.contains("solo") ? args["solo"].cast<int>() : 0);
  py::dict f;
  f["drafts"] = E->drafts();
  f["rule"] = rule;
  f["gate"] = gate;
  f["rmax"] = rmax;
  return f;
}

// the first token from the last step's logit row lrow (its position = the slot's history), then the first drafts at
// that anchor (DSpark: q.last and the drafter's rings, which the prompt steps filled)
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  if (lrow < 0 || lrow >= E->logit_rows_last()) qlog::fail("spec", "logit row %d of %d", lrow, E->logit_rows_last());
  Spec& sp = spec();
  SpecSeq& q = g_sq[slot] = spb::seq_of(g_pen, slot, temp, seed, top_k, top_p, min_p, rep, freq, pres, "run");
  q.pos = int(E->history(slot));
  py::gil_scoped_release nogil;
  const int tok = sp.first(q, const_cast<float*>(E->step_logits()) + size_t(lrow) * kVocab);
  g_glp.after(glp_rec, {slot}, {{lrow}}, {{tok}});  // (*opt* tok_lp: the first token's record)
  q.src_ok = true;
  if (draft && E->drafter()) g_tg.draft({&q});
  return tok;
}

std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  auto v = spb::round_seqs(g_sq, slots, caps, spb::kCapsSet);
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  auto out = sp.round(g_tg, v, draft_next && E->drafter(), false, 0.f);
  g_glp.round(glp_rec, sp, v, out);  // (*opt* tok_lp: each emitted token's verify row)
  return out;
}

std::vector<int> spec_copy(int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
  auto v = seqs_of({slot});
  v[0]->cap = cap;
  // ≤ kSpecRows − 1 copied rows (a sequence's rows a decode-kind step), below the cap, the verify rows inside the context
  const std::vector<int> c = spb::copy_rows(copy, kSpecRows, cap, E->cfg().ctx, v[0]->pos);
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  const bool dn = draft_next && E->drafter();
  auto out = c.empty() ? sp.round(g_tg, v, dn, false, 0.f)[0] : sp.copy(g_tg, *v[0], c, follow, dn);
  g_glp.round(glp_rec, sp, v, {out});
  return out;
}

// *opt* decode.copy_shared (P168 copy drafts in shared rounds; docs/iface.md — ERNIE / Qwen3.8's form): spec_round with
// copies[i] (not empty) verified in place of sequence i's drafts — under the round's accept as a one-token draft (P811:
// kept while the target's draw equals it; off: a one-hot q), so greedy sequences keep plain decoding's tokens and
// sampled ones its distribution; no confidences (model/spec_len.h takes a copy whole, ≤ cap − 1, its rows counted in
// P805's round), ≤ kSpecRows − 1 of them; every sequence's next drafts as spec_round makes them
std::vector<std::vector<int>> spec_round_copy(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps,
                                              const std::vector<std::vector<int>>& copies) {
  if (!patch::on(patch::copy_draft)) qlog::fail("spec", "spec_round_copy with P168 copy_draft off");
  if (copies.size() != slots.size()) qlog::fail("spec", "spec_round_copy: %zu copies for %zu slots", copies.size(), slots.size());
  auto v = seqs_of(slots);
  Spec& sp = spec();
  long rows = 0;
  for (size_t i = 0; i < v.size(); i++) {
    SpecSeq& q = *v[i];
    if (!copies[i].empty()) {
      const int k = int(copies[i].size());
      if (sp.gm_on(q.slot)) qlog::fail("spec", "spec_round_copy: slot %d is constrained (P808)", q.slot);
      if (k > kSpecRows - 1 || (i < caps.size() && caps[i] > 0 && k > caps[i] - 1) || q.pos + k >= E->cfg().ctx)
        qlog::fail("spec", "spec_round_copy: slot %d: %d copied tokens (cap %d, ≤ %d, position %d of %d)", q.slot, k,
                   i < caps.size() ? caps[i] : 0, kSpecRows - 1, q.pos, E->cfg().ctx);
      q.drafts = copies[i], q.conf.clear(), q.qp.clear(), q.src_ok = true;
      sp.qd.at(q.slot) = Spec::QDraw{};  // (one-hot q: not drawn)
    }
    rows += 1 + long(q.drafts.size());
  }
  if (rows > E->cfg().logit_rows) qlog::fail("spec", "spec_round_copy: %ld rows > logit_rows %d", rows, E->cfg().logit_rows);
  return spec_round(slots, draft_next, caps);
}

std::map<std::string, double> spec_stats(bool reset) {
  if (!g_spec) return {};
  const SpecStats s = g_spec->stats;
  if (reset) g_spec->stats = SpecStats{};
  return {{"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit}, {"ms_draft", s.ms_draft},
          {"ms_agree", s.ms_agree}, {"agree_k", double(s.agree_k)}, {"agree_d", double(s.agree_d)},
          {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)}, {"rows", double(s.rows)},
          {"verified", double(s.verified)}, {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)}};
}

std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}

py::dict info(bool full) {
  py::dict d;
  const EngineCfg& c = E->cfg();
  d["rank"] = c.rank, d["world"] = c.world, d["slots"] = c.slots, d["ctx"] = c.ctx, d["max_rows"] = c.max_rows;
  d["logit_rows"] = c.logit_rows, d["drafts"] = E->drafts(), d["vision"] = E->vision() != nullptr;
  d["kv_on"] = E->kv_on();
  if (E->kv_on()) d["kv_total"] = E->kv_total(), d["kv_free"] = E->kv_free();
  d["engram"] = E->engram_stats();
  if (full) d["table"] = E->table();
  return d;
}

// ---- vision (model/vision.h; server/media.py feed) -----------------------------------------------------------------
Vision& tower() {
  if (!E->vision()) qlog::fail("vision", "this engine has no vision tower (the tensor table does not place vision.*)");
  return *E->vision();
}
// every rank (mirrored, the pixels in the call): one image, uint8 [H, W, 3] on the cpu (server/media.py Item.pixels:
// H, W multiples of 14) → the tower's rows out() [R][5120] (held until the next encode); returns R. ValueError (every
// rank alike) for a size the tower does not take.
int vision_encode(torch::Tensor px) {
  TORCH_CHECK(px.device().is_cpu() && px.dtype() == torch::kUInt8 && px.dim() == 3 && px.size(2) == 3,
              "vision_encode: pixels uint8 [H, W, 3] on the cpu");
  const torch::Tensor c = px.contiguous();
  Vision& v = tower();
  py::gil_scoped_release nogil;
  v.encode(c.data_ptr<uint8_t>(), int(c.size(0)), int(c.size(1)));
  return v.out_rows();
}
// tests: the first n rows of the last encode's output (device bf16 [n, 5120])
torch::Tensor vision_out(int n) {
  Vision& v = tower();
  TORCH_CHECK(n >= 0 && n <= v.out_rows(), "vision_out: ", n, " of ", v.out_rows(), " rows");
  auto t = torch::empty({n, kHidden}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  if (n) CUDA_CHECK(cudaMemcpy(t.data_ptr(), v.out(), t.numel() * 2, cudaMemcpyDeviceToDevice));
  return t;
}
// tests: rows [n, 5120] bf16 (any device) → staging rows 0 … n − 1 (e.g. a reference's span rows, for the prompt hook)
void vision_set_staging(torch::Tensor rows) {
  Vision& v = tower();
  TORCH_CHECK(rows.dtype() == torch::kBFloat16 && rows.dim() == 2 && rows.size(1) == kHidden &&
              rows.size(0) <= v.stage_rows(), "vision_set_staging: bf16 [n ≤ staging rows, 5120]");
  auto c = rows.to(torch::kCUDA).contiguous();
  CUDA_CHECK(cudaDeviceSynchronize());  // (torch's copy on its own stream)
  if (c.numel())
    CUDA_CHECK(cudaMemcpy(const_cast<bf16*>(v.staging()), c.data_ptr(), c.numel() * 2, cudaMemcpyDeviceToDevice));
}
// tests: the tower's stage copies of the last encode (vision_set_taps(true) before it) — {name: device bf16 tensor}
py::dict vision_taps() {
  py::dict d;
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  for (const auto& nx : tower().taps()) {
    const std::vector<int64_t> shape(nx.second.second.begin(), nx.second.second.end());
    auto t = torch::empty(shape, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
    if (t.numel()) CUDA_CHECK(cudaMemcpy(t.data_ptr(), nx.second.first, t.numel() * 2, cudaMemcpyDeviceToDevice));
    d[py::str(nx.first)] = t;
  }
  return d;
}

// gate taps (engine/tests/gate.py): {stage: device uint8 [layers][n][bytes a row]} of the last steps (model.h
// set_taps; tap_names order). Every stage has kLayers layers except "embed" and "hidden" (one: the step's input rows,
// the final norm's rows)
py::dict taps() {
  py::dict d;
  if (!E->ntaps()) return d;
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  const auto names = Engine::tap_names();
  const int n = E->ntaps();
  for (size_t k = 0; k < names.size(); k++) {
    const int L = (names[k].first == "embed" || names[k].first == "hidden") ? 1 : kLayers;
    auto t = torch::empty({L, n, names[k].second}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
    if (t.numel()) CUDA_CHECK(cudaMemcpy(t.data_ptr(), E->tap(int(k)), t.numel(), cudaMemcpyDeviceToDevice));
    d[py::str(names[k].first)] = t;
  }
  return d;
}

// tests: a cache's rows → host uint8 [n][bytes]: "win" (layer's window ring, 528 B), "cmp" (kv source's compressed
// rows, 288 B), "idxk" (its index keys, 68 B)
torch::Tensor cache_rows(const std::string& what, int layer, int slot, long p0, int n) {
  const int w = what == "win" ? kWinRowBytes : what == "cmp" ? kCmpRowBytes : what == "idxk" ? kIdxRowBytes : 0;
  if (!w) throw std::invalid_argument("cache_rows: what is \"win\", \"cmp\" or \"idxk\"");
  if (n < 0) throw std::invalid_argument("cache_rows: n < 0");
  auto t = torch::empty({int64_t(n), int64_t(w)}, torch::dtype(torch::kUInt8));
  if (n) {
    py::gil_scoped_release nogil;
    E->cache_rows(what, layer, slot, p0, n, t.data_ptr());
  }
  return t;
}
}  // namespace

// DSV41_SEGV_BT=1 (diagnostics): a host crash prints its native frames (lib(+offset): addr2line on the module), then
// dies as before
namespace {
void segv_bt(int sig) {
  void* f[64];
  const int n = backtrace(f, 64);
  const char h[] = "[segv] native frames:\n";
  (void)!write(2, h, sizeof h - 1);
  backtrace_symbols_fd(f, n, 2);
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  if (const char* e = std::getenv("DSV41_SEGV_BT"); e && *e == '1') std::signal(SIGSEGV, segv_bt);
  // Engine calls release the GIL (the server's HTTP thread keeps serving while a step runs); arguments are converted
  // before and the result after, with the GIL held. One thread drives the engine.
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("init", &init, py::arg("cfg"));
  m.def("close", &close_engine, nogil());
  m.def("fill", &fill, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("next") = std::vector<int>{}, nogil());
  m.def("step", &step, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("all_logits"), py::arg("rows") = std::vector<int>{});
  m.def("fill_ckpt", &fill_ckpt, nogil());  // *opt* server.checkpoint_inside
  m.def("last_ckpt", &last_ckpt, nogil());  // *opt* server.checkpoint_inside + checkpoint_last
  m.def("run", &run);
  m.def("verify", [](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss) {
    return rows_out(E->step(kVerify, ids, pos, slot, ss, true), E->logit_rows_last());
  }, nogil());
  m.def("commit", [](const std::vector<int>& slots, const std::vector<int>& keep) { E->commit(slots, keep); }, nogil());
  m.def("reset", &slot_reset, nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  // *opt* prompt_lp(row0, targets, top) → (lp, rank, ids, lps): prompt log-probabilities (model/lp.cc)
  PLUS_NS::lpb::def(m, [](int row0, const std::vector<int>& t, int top) { return E->prompt_lp(row0, t, top); });
  // *opt* logit_bias(slot, ids, vals) M · tok_lp(slot, top) M (−1 off) · tok_lp_out(slot) P → (lp, rank, ids, lps)
  PLUS_NS::lpb::def_tok(m, g_glp, []() -> TokLp& { return E->tok_lp(); });
  // *opt* [prefix] disk_* (tests/bind/disk_bind.h): the caches' bytes on disk; a load's slot as ckpt_share leaves it
  PLUS_NS::dkb::def(m, [] {
    return PLUS_NS::dkb::caches_src(E->caches(), E->comm(), E->stream(), E->cfg().rank, E->cfg().world,
                                    [](int d, long q, const std::vector<int>& ids) {
                                      g_sq.erase(d);
                                      E->disk_placed(d, q, ids);
                                    }, &slot_reset);
  });
  // *opt* prompt_lp_next(): the next step runs every row (no P4600 bounded replay) — the scheduler, before each prompt
  // step of a request with prompt log-probabilities
  m.def("prompt_lp_next", [] { E->prompt_lp_next(); });
  // *opt* fill_more_rows() → R · fill_more(n): P4630 pf_open (model.h) — the next fill of one prompt leaves layers
  // 20 … 39 to the slot's next prompt step (≥ R rows); R 0 while the patch is off (the server then marks nothing)
  m.def("fill_more_rows", [] { return E->fill_more_rows(); });
  m.def("fill_more", [](int n) { E->fill_more(n); }, py::arg("n"));
  m.def("draft_init", &draft_init);
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow") = 0,
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true);
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{});
  m.def("spec_copy", &spec_copy, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1,
        py::arg("draft_next") = true);
  m.def("spec_round_copy", &spec_round_copy, py::arg("slots"), py::arg("draft_next"), py::arg("caps"),
        py::arg("copies"));  // *opt* decode.copy_shared
  m.def("spec_draft", [](const std::vector<int>& slots) {
    auto v = seqs_of(slots);
    py::gil_scoped_release nogil;
    if (E->drafter()) g_tg.draft(v);
  });
  // the server put `tok` in place of the slot's last token: the pending drafts stay (proposals for the exact accept
  // test, verified with the q they were drawn from)
  m.def("spec_last", [](int s, int tok) { g_sq.at(s).last = tok; }, py::arg("slot"), py::arg("token"));
  // iface *opt* spec_mask (P808 tool_grammar): the slot's next draw only among the ids whose bit is set (rows of
  // ⌈vocab / 32⌉ little-endian uint32 words; b"" clears) — core/spec gm_set
  m.def("spec_mask", [](int s, const py::bytes& mask) {
    const std::string v = mask;
    py::gil_scoped_release nogil;
    spec().gm_set(s, v.data(), v.size());
  }, py::arg("slot"), py::arg("mask"));
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });
  // tests (engine/tests/agree_check.py): this rank's confidences of the slot's pending drafts replaced (another rank
  // keeps its own) — ranks whose round lengths differ, P816's case
  m.def("spec_conf_set", [](int s, const std::vector<float>& c) { g_sq.at(s).conf = c; });
  m.def("spec_qp", [](int s) { return g_sq.at(s).qp; });  // the pending drafts' own q probabilities (P684's input)
  m.def("spec_rule", &spec_rule, py::arg("th") = std::vector<double>{}, py::arg("fixed") = 0, py::arg("solo") = 0);
  m.def("spec_verified", [] { return g_spec ? g_spec->verified : std::vector<int>{}; });
  m.def("spec_stats", &spec_stats, py::arg("reset") = false);
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });
  // tests (gate C): the last draft call's logits (after the Markov biases) [rows][129280] fp32 — a collective, both
  // ranks; the last step's main_hidden rows r0 … r0 + n − 1 [n][15360] bf16
  m.def("draft_logits", [] {
    int n = 0;
    const float* p = E->draft_logits(&n);
    return rows_out(p, n);
  }, nogil());
  m.def("main_hidden", [](int r0, int n) {
    if (!E->main_hidden() || r0 < 0 || n < 1 || r0 + n > E->cfg().max_rows)
      throw std::runtime_error("main_hidden: no drafter, or rows outside the step buffer");
    auto t = torch::empty({int64_t(n), int64_t(3 * kHidden)}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpyAsync(t.data_ptr(), E->main_hidden() + size_t(r0) * 3 * kHidden, size_t(n) * 3 * kHidden * 2,
                               cudaMemcpyDeviceToDevice, E->stream()));
    CUDA_CHECK(cudaStreamSynchronize(E->stream()));
    return t;
  });
  // tests: the last step's logit rows (a verify's: spec_round verifies inside the engine; a P812 part-only verify's
  // gathered now — every rank calls it)
  m.def("spec_logits", [] { return rows_out(E->step_logits_full(), E->logit_rows_last()); }, nogil());
  m.def("ckpt_on", [] { return E->ckpt_on(); });
  m.def("ckpt_init", [](int n) { E->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int s, int id) { return E->ckpt_save(s, id); }, nogil());
  // *opt* server.checkpoint_last: right after a prompt's last step that read past q (≤ 64 rows), its state at q
  m.def("ckpt_save_at", [](int s, int id, long q) { return E->ckpt_save_at(s, id, q); }, nogil());
  // tests: FNV-1a 64 of a slot's rings (40 + the drafter's 3) and open-group records — what a checkpoint copies
  m.def("slot_hash", [](int s) { return E->slot_hash(s); }, nogil());
  m.def("ckpt_restore", [](int s, int id) {
    const long q = E->ckpt_restore(s, id);
    if (q >= 0) g_sq.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_share", [](int d, int id) {
    g_sq.erase(d);
    return E->ckpt_share(d, id);
  }, nogil());
  m.def("ckpt_drop", [](int id) { E->ckpt_drop(id); }, nogil());
  // *opt* server.checkpoint_resend (docs/iface.md §1.2): right after a prompt's LAST step (before spec_begin) its state
  // at the prompt's end + its logit row's head input (model.h last_save); last_load restores it with logit row 0 as
  // that step left it — spec_begin(slot, …, lrow 0) next, as after the cold read's step (tests: spec_logits reads it)
  m.def("last_save", [](int s, int id) { return E->last_save(s, id); }, nogil());
  m.def("last_load", [](int s, int id) {
    const long q = E->last_load(s, id);
    if (q >= 0) g_sq.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_need", [](long q) { return E->ckpt_need(q); });
  m.def("ckpt_chunks", [](int id) { return E->ckpt_chunks(id); });
  m.def("ckpt_pos", [](int id) { return E->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return E->ckpt_slot(id); });
  m.def("kv_pool_init", [](double reserve, double max_gib, bool warm) {
    if (warm) {  // the serving paths' lazy allocations before the pool takes the room left (server/main.py)
      if (g_spec && g_spec->gumbel) g_spec->gumbel_alloc();
      E->warm();
      g_sq.clear();  // (every slot was reset)
    }
    return E->kv_pool_init(reserve, max_gib);
  }, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = false, nogil());
  m.def("kv_on", [] { return E->kv_on(); });
  m.def("kv_free", [] { return E->kv_free(); });
  m.def("kv_total", [] { return E->kv_total(); });
  m.def("kv_need", [](long t) { return E->kv_need(t); });
  m.def("kv_held", [](int s) { return E->kv_held(s); });
  m.def("kv_sole", [](int s) { return E->kv_sole(s); });
  m.def("kv_shared", [](long q) { return E->kv_shared(q); });
  m.def("kv_copies", [](long q) { return E->kv_copies(q); });
  m.def("mem_free", [] { return E->mem_free(); }, nogil());
  // iface mem_reclaim (*opt*; the server below its memory floor, or idle with server.memory_idle_reclaim_s): the step
  // graphs outside the warm-up set dropped (captured again on their next use) and torch's cached free blocks released
  // → GiB this rank gave back (MemAvailable after − before)
  m.def("mem_reclaim", [] { return E->mem_reclaim([] { c10::cuda::CUDACachingAllocator::emptyCache(); }); }, nogil());
  // the stall watch (server/stall.py, its own thread while a call made no progress for long — never mirrored)
  m.def("stall_info", [] { return E ? E->stall_info() : std::string(); }, nogil());
  m.def("stall_streams", [] { return E ? E->stall_streams() : std::string(); }, nogil());
  m.def("stall_stacks", [](int fd) { return stall_stacks(fd, E ? E->cfg().rank : -1); }, nogil());
  m.def("history", [](int s) { return E->history(s); });
  m.def("set_history", [](int s, long n) { E->set_history(s, n); }, nogil());
  m.def("table", [] { return E->table(); });
  m.def("info", &info, py::arg("full") = false);
  m.def("engram_stats", [] { return E->engram_stats(); });
  m.def("patch", [](const std::string& name, bool on) { patch::set(name, on); });
  m.def("patch_on", [](const std::string& name) { return patch::on(name); });
  m.def("sync", [] { CUDA_CHECK(cudaStreamSynchronize(E->stream())); }, nogil());
  m.def("sync_mode", [](int x) { set_sync_mode(x); });
  m.def("prof", &prof);
  // gate (engine/tests/gate.py): rows of the next steps whose stages are kept · the kept stages · their names
  m.def("set_taps", [](const std::vector<int>& rows) { E->set_taps(rows); }, py::arg("rows"), nogil());
  m.def("taps", &taps);
  m.def("tap_names", [] { return Engine::tap_names(); });
  m.def("cache_rows", &cache_rows, py::arg("what"), py::arg("layer"), py::arg("slot"), py::arg("p0"), py::arg("n"));
  // tests (pf_timeline's patch arms): FNV-1a 64 of the last step's final-norm rows [rows][5120] bf16, 16 hex digits.
  // rows: a count n (rows 0 … n − 1: pf_timeline's call) or a list of step rows
  m.def("hidden_hash", [](const py::object& rows) {
    std::vector<int> r;
    if (py::isinstance<py::int_>(rows)) {
      const int n = rows.cast<int>();
      for (int i = 0; i < n; i++) r.push_back(i);
    } else {
      r = rows.cast<std::vector<int>>();
    }
    py::gil_scoped_release nogil;
    return E->hidden_hash(r);
  }, py::arg("rows"));
  // tests (step_prof --experts): the main layers' routed experts while on (counting steps run eager) · per layer the mean
  // distinct local experts a step since the last take, and the steps · that take's mean bytes a step per layer
  m.def("expert_count", [](bool on) { E->expert_count(on); }, py::arg("on"), nogil());
  m.def("expert_take", [] {
    long n = 0;
    auto v = E->expert_take(&n);
    return std::make_pair(v, n);
  }, nogil());
  m.def("expert_bytes", [] { return E->expert_bytes(); });
  // vision (model/vision.h; server/media.py feed): every call mirrored
  m.def("vision_encode", &vision_encode, py::arg("pixels"));
  m.def("vision_stage", [](int r0, int n, int d0) { tower().stage(r0, n, d0); }, py::arg("r0"), py::arg("n"),
        py::arg("d0"), nogil());
  m.def("set_input_embeds", [](const std::vector<int>& rows) { E->set_input_embeds(rows); }, py::arg("rows"), nogil());
  m.def("vision_rows", [] { return E->vision() ? E->vision()->out_rows() : 0; });
  m.def("vision_out", &vision_out, py::arg("n"));
  m.def("vision_set_taps", [](bool on) { tower().set_taps(on); }, py::arg("on"));
  m.def("vision_taps", &vision_taps);
  m.def("vision_set_staging", &vision_set_staging, py::arg("rows"));
}
