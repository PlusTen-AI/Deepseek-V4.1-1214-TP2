// dspark.h — DeepSeek-V4.1-Flash-1214's own drafter: DSpark, 3 stages (the checkpoint's mtp.0–2 at 4 bits in the 2.8
// EXL3 pack), on this rank (TP2). The official forward: inference/model.py
// (HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa) DSparkBlock / DSparkAttention / forward_spec / forward_head
// (1023–1159, 1278–1285); the speculative loop is not in the official code (model.py 129–130: "out of scope"): the
// accept rule is ours (docs/model.md "Our fixed rules") — the target's draw equals the draft, the noise f(seed, position, id), at every
// temperature (common P811 spec_gumbel, core/spec.h Spec::gumbel). docs/model.md "DSpark" has the forward as formulas.
//
// A round (the engine's core/spec rounds with Spec::gumbel; this drafter is SpecTarget::draft / lengths):
//   context  every target row r at position p_r (prompt rows — at least each prompt's last 128 — and every verify
//            row): main_hidden(r) = [mean over the 4 copies of the residual entering layers 37, 38, 39] (bf16, the
//            model's mhc stream_mean; [·][3 · 5120]) → main_x = main_norm(main_proj(main_hidden)) → per stage s:
//            kv = rope(kv_norm_s(wkv_s(main_x)), p_r) → FP8 (E4M3 + UE8M0 / 32) → stage s's ring row of p_r
//            (ring of 192 rows a slot, row p mod 192: rows a verify wrote past its kept ones are rewritten before any
//            later draft reads them — no rollback; model.py writes main_kv of start_pos in the draft call itself: the
//            same rows, written by the target step that made them)
//   block    anchor q.pos (the position of `last`, emitted, not yet through the target): rows j = 0 … 4 at q.pos + j,
//            row 0 = embed(last), rows 1 … 4 = embed(noise 128799) (model.py forward_embed: the block's row 0 is the
//            target's sampled token)
//   stages   s = 0 … 2, each a DeepSeek-V4.1 block (Block.forward 970–996: mHC boundaries, attention, MoE 128 top-3 +
//            shared expert): stage 0's attention boundary MODE 2 (R = [e, e, e, e], the identity pre), then MODE 3;
//            attention (DSparkAttention, start_pos = q.pos − 1): q = rope(wq_b(q_norm(wq_a(x)))), the block's kv =
//            FP8(rope(kv_norm(wkv(x)))), keys = the stage's window [q.pos − n, q.pos − 1] (n = min(128, q.pos)) + the
//            block's 5 rows (no causal mask), sink; o's RoPE undone; wo_a per group (EXL3, no FP8 round trip of o —
//            our wo_a is A16), wo_b → fp32 all-reduce; FFN: MoE (kernels/moe, MoeCfg 128 / 3, no image
//            bias) + the shared expert (its TP half) → fp32 all-reduce
//   head     forward_head: ol = hc_pre(x, the last FFN's pre) (the mHC tail), base = target head(mtp.2.norm(ol))
//            (Hooks::head: this rank's vocabulary half, fp32), then for i = 0 … 4 (sequential): z_i = base_i +
//            markov_head(prev) (prev = last, then d_i), d_{i+1} = the P811 draw of z_i at position q.pos + 1 + i
//            (gumbel_part_rows on each rank's half → the recs gathered → gumbel_pick: the same draft on both ranks;
//            temperature only — any draw rule is exact, this one matches the target's draw most often),
//            conf_i = confidence_head([ol_i ; markov_embed(prev)]) (fp32)
//   verify   SpecTarget::lengths: model/spec_len.h (P803 / P804 / P805: the round's rows by σ(conf) and the cost table)
// TP2: heads 32 / rank (wq_b columns, sink), wo_a groups [4r, 4r + 4), wo_b input half; MoE per MoeCfg::split (the
// tensor table's rule), the shared expert's intermediate half; replicated: wq_a, wkv, norms, main_proj / main_norm,
// markov embed, confidence; the Markov head's rows and the target head: this rank's vocabulary half.
// Weights: EXL3 4 bits (trellis / suh / svh / mul1) for every matrix of the stages and main_proj; BF16 as stored for
// norms, the router, the Markov tables; F32 sink / router bias / hc_*; the confidence row (bf16) promoted to fp32.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "core/cache.h"     // RingView
#include "core/program.h"   // PComm
#include "core/spec.h"      // SpecSeq, Spec
#include "core/weights.h"
#include "kernels/dspark/dspark.h"
#include "kernels/exl3/exl3_dense.h"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

constexpr int kDspMaxSeq = 16;  // sequences a draft call at most (5 rows each: ≤ 80 rows, the MoE's dec kind ≤ 128)

class DsvDraft {
 public:
  struct Init {
    int rank = 0, world = 2;
    PComm* comm = nullptr;  // the collectives (fp32 all-reduce, row gather)
    int slots = 4;          // sequences a draft call at most (≤ kDspMaxSeq)
    int ctx_rows = 512;     // context rows a ctx call piece (larger calls run in pieces)
    int moe_split = kMoeEP; // the tensor table's rule for mtp.*.ffn.experts (EP or TP)
    const bf16* embed = nullptr;  // the target's embedding table on the device (bf16 [kVocab][5120], whole)
    const Exl3Lin* head_w = nullptr;  // the target head's slice (P3350's copy is built from it; null: no P3350)
  };
  struct Hooks {
    // out [M][kVocabR] fp32 = this rank's vocabulary half of the target head's logits of x [M][5120] bf16 (dec kind)
    std::function<void(const bf16* x, int M, float* out, cudaStream_t s)> head;
  };
  DsvDraft() = default;
  ~DsvDraft();
  DsvDraft(const DsvDraft&) = delete;
  DsvDraft& operator=(const DsvDraft&) = delete;

  void load(const Weights& w, const Init& in, const Hooks& hk, cudaStream_t s);
  // the context rings: the model's Caches ring_kind("draft ring", kDspRow, kDrStages, kDspRingRows) views by stage
  // (checkpoints copy them with the slot's other rings)
  void rings(const RingView v[kDrStages]);

  // context rows: K target rows' main_hidden mh [K][3 · 5120] bf16 (row stride ld elements) at device positions /
  // slots [K] → the 3 stages' ring rows (graph-capturable; pieces of Init::ctx_rows)
  void ctx_dev(const bf16* mh, long ld, int K, const int* pos, const int* slot, cudaStream_t s);
  // the same with host positions / slots (one pinned copy)
  void ctx(const bf16* mh, long ld, const std::vector<int>& pos, const std::vector<int>& slot, cudaStream_t s);
  // ctx_dev's calls in three parts over one piece of n ≤ Init::ctx_rows rows (P4991 ctx_side: model.cc's plan ops):
  // ctx_mp — the range rule and main_proj into the context rows' fp32 buffer (P4992 mp_split while on and its copies
  // exist: this rank's 2,560 columns only); ctx_gather — P4992's other rank's columns (one row gather; −1: nothing to
  // gather); ctx_rest — main_norm, the stages' wkv / kv_norm / rings at device positions / slots [n]
  void ctx_mp(const bf16* mh, long ld, int n, cudaStream_t s);
  int ctx_gather(PComm& pc, int n, cudaStream_t s, bool async);
  void ctx_rest(int n, const int* pos, const int* slot, cudaStream_t s);
  bool mp_split() const;  // P4992 on and its column copies built at load

  // drafts at the sequences' anchors: q.drafts (5), q.conf (5 confidence logits); sp->qd[slot] = {prob false} (P811:
  // no q rows). A sequence whose block would pass max_pos (positions q.pos … q.pos + 4 ≥ max_pos) gets none. Waits
  // once (the drafts to the host).
  void draft(const std::vector<SpecSeq*>& seqs, Spec* sp, long max_pos, cudaStream_t s);

  // SpecTarget::lengths (spec_len.h: P803 / P804 / P805 from the model's patches)
  std::vector<int> lengths(const std::vector<SpecSeq*>& seqs) const;
  void set_gate(float g) { gate_ = g; }  // > 0 P803's gate; < 0 P805 (the cost table); 0 every draft
  // P805's table: ms by (B, R) flattened [B][rmax + 1] (server/dspark_cost.py round_cost); rank 0's numbers on every
  // rank (one row gather): the lengths shape the verify step
  void round_cost(const std::vector<float>& ms, int rmax, cudaStream_t s);

  double weight_gib() const { return wbytes_ / 1073741824.0; }
  // tests: the last draft call's rows — ol / head input [M][5120], base logits [M][kVocabR] (after the Markov biases),
  // confidences [M], drafts [B][5]
  const bf16* dbg_ol() const { return ol_; }
  const bf16* dbg_inp() const { return inp_; }
  const float* dbg_base() const { return base_; }
  int dbg_rows() const { return last_m_; }  // the last draft call's rows (sequences × 5; 0: none drafted)

 private:
  struct Stage {
    Exl3Lin wq_a, wq_b, wkv, wo_a[kOGroupsR], wo_b, sh1, sh3, sh2;
    bf16 *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *kv_norm = nullptr;
    float* sink = nullptr;
    DspMixer ma, mf;
    MoeW moe;
    RingView ring{};
  };
  Init in_;
  Hooks hk_;
  PComm* comm_ = nullptr;
  Stage st_[kDrStages];
  Exl3Lin mp_[2];  // main_proj's input halves [0, 7680) / [7680, 15360) (exl3_split: in ≤ 12288)
  Exl3Lin mph_[2];  // P4992: this rank's output columns [2560 r, +2560) of mp_[0] / mp_[1] (copies made at load while on)
  // P4994 dsp_l2pf: the prefetch stream and its fork / done events; pf_on_ for this draft call, pf_open_ a prefetch queued
  cudaStream_t pfs_ = nullptr;
  cudaEvent_t pfe_[2] = {nullptr, nullptr};
  bool pf_on_ = false, pf_open_ = false;
  const bf16* embed_ = nullptr;
  bf16 *main_norm_ = nullptr, *norm_ = nullptr, *mk_e_ = nullptr, *mk_w_ = nullptr;
  float *cw_ = nullptr, *inv_ = nullptr;
  std::vector<void*> allocs_;
  MoeScratch* msc_ = nullptr;
  void* ws_ = nullptr;  // exl3 workspace
  void* gws_ = nullptr; // gumbel_part_rows'
  void* mkws_ = nullptr; // P3312 dsp_markov_draw's
  size_t ws_bytes_ = 0;
  double wbytes_ = 0;
  int maxM_ = 0, last_m_ = 0;
  // draft-call buffers
  int *ids_ = nullptr, *prevs_ = nullptr, *drafts_ = nullptr, *tok_ = nullptr;
  DspRow* rows_ = nullptr;
  float *temp_ = nullptr, *conf_ = nullptr, *post_ = nullptr, *comb_ = nullptr, *pre_ = nullptr, *acc_ = nullptr;
  float *sh_ = nullptr, *base_ = nullptr;
  uint64_t *seed_ = nullptr, *ctr_ = nullptr;
  bf16 *x_ = nullptr, *R_ = nullptr, *inp_ = nullptr, *ol_ = nullptr, *qa_ = nullptr, *qn_ = nullptr, *q_ = nullptr,
       *kv_ = nullptr, *kvn_ = nullptr, *kb_ = nullptr, *o_ = nullptr, *oa_ = nullptr, *ao_ = nullptr, *g_ = nullptr,
       *u_ = nullptr, *act_ = nullptr;
  GumbelRec *rec_ = nullptr, *recs_ = nullptr;
  float *zf_ = nullptr, *sprob_ = nullptr, *stp_ = nullptr;  // P811 off: full q rows of a chain step, sample_rows'
  int* stk_ = nullptr;
  StepInputs din_;
  // ctx buffers
  float* mpo_ = nullptr;
  bf16 *mx_ = nullptr, *ckv_ = nullptr, *ckvn_ = nullptr;
  bf16* mxs_ = nullptr;   // main_proj's input rows after the range rule [K][15360]
  float* mrs_ = nullptr;  // their 2^k [K]
  StepInputs cin_;
  int *cpos_ = nullptr, *cslot_ = nullptr;
  // P3350 dsp_head2 / P3351 dsp_mk8 (built at load when the patch is on then)
  DspHead2 h2_;
  bool h2_ok_ = false;
  half* xh_ = nullptr;      // the head rows' operand [maxM][5120] (exl3_rotate)
  uint32_t* xq_ = nullptr;  // its int8 image (dsp_h2_quant)
  float2* xs_ = nullptr;
  float* h2p_ = nullptr;    // the scan's k parts [KS][maxM][kVocabR] when KS > 1 (else the scan writes base_)
  void* h2ws_ = nullptr;    // the chain step's candidates
  int8_t* mk8_ = nullptr;   // P3351: the Markov rows int8 [kVocabR][256] and their scales
  float* mk8s_ = nullptr;
  // P805
  float gate_ = 0.f;
  std::vector<float> rcost_;
  int rcost_rmax_ = 0;

  void attention(Stage& st, int M, cudaStream_t s);
  void ffn(Stage& st, const Stage* next, int M, cudaStream_t s);
  void pf(const L2Range* r, int n, cudaStream_t s);  // P4994: the ranges into L2 on pfs_ (after s's work so far)
  void pf_join(cudaStream_t s);                       // … s waits for the prefetches queued
  void lin(const Exl3Lin& w, const bf16* x, int M, long ldx, bf16* y, long ldy, cudaStream_t s);
  void lin(const Exl3Lin& w, const bf16* x, int M, long ldx, float* y, cudaStream_t s, bool acc = false);
  void ar(float* x, size_t n, cudaStream_t s);
};

}  // namespace PLUS_NS
