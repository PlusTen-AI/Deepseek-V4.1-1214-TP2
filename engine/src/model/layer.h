// layer.h — one decoder layer's weights on this rank (model.cc loads them; tools/tensor_table.py places them) and the
// drafter seam (K6). Shapes: engine/src/model/consts.h; math: docs/model.md.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/common.h"
#include "core/spec.h"
#include "core/weights.h"
#include "kernels/attn/csa.h"
#include "kernels/attn/indexer.h"
#include "kernels/engram/engram.h"
#include "kernels/exl3/exl3_dense.h"
#include "kernels/linear/linear.h"
#include "kernels/mhc/mhc.h"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

class Comm;
class PComm;

struct Layer {
  int i = 0;
  int ratio = 0;           // compress ratio (consts.h cmp_ratio): 0 window only (0, 1), 2 (2 … 19), 1 (20 … 39)
  bool src = false;        // kv source (2, 8, 14, 20): its compressor and index keys
  bool isrc = false;       // index source (2, 8, 14, 20, 24, 28, 32, 36): its indexer
  bool cand = false;       // index source inside layer 20's candidate blocks (24, 28, 32, 36)
  int eng = -1;            // Engram before this block: 0 (layer 1), 1 (layer 14), else −1
  MhcW hca, hcf;           // the attention / FFN boundary mixers (their norms: attn_norm / ffn_norm)
  // attention (EXL3, A16): wq_a 5120 → 1280 and wkv 5120 → 512 whole; wq_b 1280 → this rank's 32 heads × 512; wo_a this
  // rank's 4 group slices [4096 → 1024] (groups 4r + j); wo_b its input half 4096 → 5120 (a partial)
  Exl3Lin wq_a, wq_b, wkv, wo_a[kOGroupsR], wo_b;
  const bf16 *q_norm = nullptr, *kv_norm = nullptr;
  const float* sink = nullptr;  // attn_sink fp32 [32] (this rank's heads)
  // P4960 enc_cqsp (layers 0 … 19, loaded while the patch is on at load): the peer rank's slices — wq_b of its 32 heads,
  // its 4 wo_a group slices (groups 4p + j), wo_b of its input half, its attn_sink — the bytes the peer loads (cq: set)
  bool cq = false;
  Exl3Lin cq_wq_b, cq_wo_a[kOGroupsR], cq_wo_b;
  const float* cq_sink = nullptr;
  // compressor (kv sources; bf16 as stored): ratio 2 wkv ‖ wgate [1024, 5120] (fp32 products), ratio 1 wkv [512, 5120]
  Lin cmp_kv;
  CmpW cmp;                // norm, indexer wk / k_norm (the index keys the source owns)
  // indexer (index sources): wq_b EXL3 1280 → 32 × 128 (whole), weights_proj bf16 [32, 5120]
  Exl3Lin iq_b;
  Lin iwp;
  // MoE: router + routed experts (kernels/moe, K1: EP or TP by the table), the shared expert (EXL3, every rank its
  // intermediate half: w1 / w3 → 1152, w2 1152 → 5120 partial)
  MoeW moe;
  Exl3Lin sh_w1, sh_w3, sh_w2;
  engram::Wkv ew;          // Engram layers: wkv (FP8 W8A8: the full weight for prefill + this rank's half for decode)
};

// ---- the drafter seam (model/dspark.cc: make_dspark over DsvDraft, model/dspark.h) ------------------------------------
// What the target gives the DSpark drafter (docs/model.md "DSpark drafter"; official model.py 1022-1159, 1277-1285):
//   - main_hidden rows of the step: bf16 [M][3 · 5120] = mean over the 4 copies of the residual at the INPUT of layers
//     37, 38, 39 (mhc_mean = the library's stream_mean, after their attention boundary — no Engram there)
//   - the step's rows (CsaRow: pos, slot) — the drafter's rings (ring kind "draft ring": 3 stages × kDspRingRows × 528 B
//     a slot, in the target's Caches: checkpoints and the pool take them with the rest) get kv_norm(wkv(main_x)) of
//     every row the step computed at 37 … 39 (a bounded-replay prompt step: its last rows ≥ 128 — every row a later
//     draft's window reads; a verify step: every row, rejected ones rewritten before any draft reads them)
//   - the embedding table (bf16, whole), the head (a hook: the target's EXL3 6 head, this rank's vocabulary half, fp32),
//     the MoE placement rule of the table (mtp.*.ffn.experts), the round loop's hooks (SpecTarget::draft / lengths)
struct DraftInit {
  const Weights* w = nullptr;
  PComm* pc = nullptr;
  int rank = 0, world = 2, slots = 0, max_rows = 0;
  cudaStream_t s = nullptr;
  const bf16* embed = nullptr;   // [kVocab][5120] bf16 (replicated)
  // x [M][5120] bf16 → out [M][kVocabR] fp32: this rank's vocabulary half of the target head (dec kind)
  std::function<void(const bf16* x, int M, float* out, cudaStream_t s)> head;
  const Exl3Lin* head_w = nullptr;  // that head's slice (P3350: the drafter builds its two-step copy from it)
};
class DraftIface {
 public:
  virtual ~DraftIface() = default;
  virtual void kinds(Caches& c) = 0;   // its cache kinds, before Caches::ready
  virtual void views(Caches& c) = 0;   // after ready: its views
  virtual int ring_kind() const = 0;   // its context rings' cache kind (server.checkpoint_inside keeps them at d)
  // after a target step: rows r0 … r0 + n − 1 of the step (device CsaRow, main_hidden [·][15360] at the same rows)
  virtual void ctx(const bf16* main_hidden, const CsaRow* rows, int n, cudaStream_t s) = 0;
  // P4991 ctx_side / P4992 mp_split (model.cc's plan ops draft.mp / draft.mp.g / draft.kv of a decode-kind step): ctx's
  // calls in three parts over n rows (one piece) — mp: main_proj (P4992: this rank's columns) into the drafter's context
  // rows; gather: P4992's halves all-gathered (a collective, the op's: −1 when there is nothing to gather); rest:
  // main_norm, the stages' wkv / kv_norm / rings. The same calls as ctx: the same bits
  virtual void ctx_mp(const bf16* main_hidden, const CsaRow* rows, int n, cudaStream_t s) = 0;
  virtual int ctx_gather(PComm& pc, int n, cudaStream_t s, bool async) = 0;
  virtual void ctx_rest(int n, cudaStream_t s) = 0;
  // the drafts at each sequence's anchor (q.pos, q.last); waits once
  virtual void draft(const std::vector<SpecSeq*>& seqs, Spec* spec, long max_pos, cudaStream_t s) = 0;
  // SpecTarget::lengths (P803 / P804 / P805, model/spec_len.h)
  virtual std::vector<int> lengths(const std::vector<SpecSeq*>& seqs) const = 0;
  virtual void set_gate(float g) = 0;  // > 0 P803's gate, < 0 P805 (the cost table), 0 every draft
  // P805's table ms [B][rmax + 1] (server/dspark_cost.py round_cost) — a collective (rank 0's numbers on every rank)
  virtual void round_cost(const std::vector<float>& ms, int rmax, cudaStream_t s) = 0;
  virtual int drafts() const = 0;      // kDrBlock (5)
  // tests (gate C): the last draft call's base logits after the Markov biases, this rank's vocabulary half [rows][kVocabR]
  // (device; row 5 b + i: sequence b's draft i + 1)
  virtual const float* dbg_base(int* rows) const = 0;
  virtual size_t bytes() const = 0;    // device bytes of its weights
};
std::unique_ptr<DraftIface> make_dspark(const DraftInit& in);

}  // namespace PLUS_NS
