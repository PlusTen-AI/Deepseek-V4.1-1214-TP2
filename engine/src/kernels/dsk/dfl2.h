// dfl2.h — DFlash2's own kernels in the common drafter library (core/drafter.h: Config::conv_group, Markov::kSelector).
// Model-free: every size is an argument. The maker's forward: z-lab/dflash dflash/model.py (DFlash2DraftModel —
// GroupedDynamicCausalConv, CandidateSelector); serving: vLLM model_executor/models/qwen3_dflash2.py,
// v1/worker/gpu/spec_decode/dflash2/speculator.py. The draft's numerics are free (the accept rule keeps the output) and
// kept at the maker's rounding points (its bf16 tensors), so the drafts are its drafts. Every kernel is deterministic
// and batch-invariant: a row's (a sequence's) result is one fixed chain over its own inputs; no atomics.
// Family: drafter (DFlash2)  Format: bf16 rows, fp32 scores  Regime: block rows (B sequences × block ≤ 16 rows).
//
// Rows: a call has M = B · block block rows, row m = b · block + j at position p_b + j (j = 0: the anchor). Draft t of
// sequence b (t = 0 … N − 1, N = block − row0) reads block row b · block + row0 + t.
#pragma once
#include <cstddef>

#include "core/common.h"
#include "kernels/sample/sample.h"  // SparseCand

namespace PLUS_NS {
namespace dsk {

constexpr int kSelTop = 16;     // candidates a draft position (selector_top_k): the default — every call below takes
                                // `top` = 16 (the kernels as before) or 32 (Mistral 5 Nano's tlwu drafter: the same
                                // kernels at that width — every operation per candidate pair unchanged)
constexpr int kSelTopMax = 32;  // `top` at most (a warp's lanes; sel_edges: top² threads)
constexpr int kSelRank = 256;   // selector rank at most (rank % 8 == 0)
inline bool sel_top_ok(int top) { return top == 16 || top == 32; }

// a candidate (kernels/sample SparseCand's layout: 8 bytes)
struct Cand {
  int id;
  float x;
};

// Two-tap grouped dynamic convolution over the block rows (GroupedDynamicCausalConv, kernel 2): G = H / group groups,
//   d_tap[m][g] = coef[m][side · 2G + tap · G + g]   (coef = kernel_projection(x) [M][4G] bf16: [side][tap][group];
//                                                     side 0 = prepare, 1 = finish)
//   y[m][c] = (base[0][c] + d_0[m][c / group]) · x[m][c] + (base[1][c] + d_1[m][c / group]) · x[m − 1][c]
// with the maker's bf16 rounding points, in its order (the base terms are a bf16 product and a bf16 sum; the dynamic
// terms are torch.addcmul, whose CUDA kernel rounds o + d · x once — fp32 product, fp32 sum, one bf16 rounding):
//   o = bf16(b0 · x_m); o = bf16(o + d0 · x_m); o = bf16(o + bf16(b1 · x_p)); o = bf16(o + d1 · x_p)
// x_p = x[m − 1] inside the sequence's block, 0 for its first row (m % block == 0). base = the side's base_kernel
// [2][H] bf16. y must not be x. H % 8 == 0, group % 8 == 0.
// muse (Config::muse_round; default off = the z-lab points above): Meta muse-inference's DFlashGroupedConv._convolve
// (examples/models/muse-glimmer/model/dflash2.py — coefficients = base.float() + delta.float(), output = c0 · x_m, output
// = output + c1 · x_p, one .to(bf16)), torch eager's separate fp32 operations in its order (no FMA):
//   c0 = b0 + d0; c1 = b1 + d1; o = c0 · x_m; o = o + c1 · x_p; y = bf16(o)
void conv2(const bf16* x, const bf16* coef, int side, const bf16* base, int M, int block, int H, int group, bf16* y,
           cudaStream_t s, bool pdl = false, bool muse = false);

// Every call below: `top` (16 = kSelTop, the default, or 32) candidates a row — kSelTop in the shapes stands for it.
// A rank's records (kernels/sample sample_cands: [M][kSparseRec], the vocabulary part's candidates from the top —
// larger logit first, ties to the lower id) → its first kSelTop: out [M][kSelTop]
// muse (Config::muse_round): Meta muse-inference's candidates — the top kSelTop of the bf16 head values (ET muse-glimmer
// model/dflash_model.py:553-568 _draft_output: lm_head(h).float() of the bf16 head output; source_transformations/
// cuda.py:497-535 dflash2_top_candidates: a tied cutoff keeps the lowest token ids): the record's
// kSparseK entries re-ranked by (bf16 of the logit, larger first; ties to the lower id), x = that bf16 value. Exact
// unless the bf16 value of the record's last entry equals the kSelTop-th's (a tie group past kSparseK fp32 places)
void cand_pack(const SparseCand* rec, int M, Cand* out, cudaStream_t s, bool pdl = false, bool muse = false,
               int top = kSelTop);
// The W ranks' lists all [M][W][kSelTop] (ids distinct) → the row's kSelTop best in the same order: ids [M][kSelTop],
// x [M][kSelTop] = bf16 of the logit as fp32 (the maker's unary is a bf16 tensor). NaN ranks as −inf.
void cand_merge(const Cand* all, int W, int M, int* ids, float* x, cudaStream_t s, bool pdl = false, int top = kSelTop);

// The codebook rows the edges read, as row indices for dsk nvfp4_rows: for sequence b, draft t, slot k
//   pidx[(b · N + t) · kSelTop + k] = t == 0 ? anchor[b] : ids[b · block + row0 + t − 1][k]     (predecessors)
//   sidx[(b · N + t) · kSelTop + k] = ids[b · block + row0 + t][k]                              (candidates)
void sel_index(const int* ids, const int* anchor, int B, int block, int row0, int N, int* pidx, int* sidx,
               cudaStream_t s, bool pdl = false, int top = kSelTop);
// Selector scores (CandidateSelector.select, every predecessor at once as vLLM's edge kernel): prow / srow
// [B · N · kSelTop][rank] bf16 (the predecessor / successor codebook rows of pidx / sidx), hp [M][rank] bf16
// (hidden_projection of the block rows), x [M][kSelTop]:
//   S[b · N + t][p][c] = bf16(x[row][c] + bf16(Σ_r bf16(prow[p][r] · hp[row][r]) · srow[c][r]))   (fp32; r in order)
// row = b · block + row0 + t. S [B · N][kSelTop][kSelTop] fp32. At t = 0 every p is the anchor's row.
// muse (Config::muse_round): Meta muse-inference's CandidateSelector.forward — unary.float() + pair.float(), S kept fp32
// (no last bf16 rounding): S = x[row][c] + bf16(Σ_r …) (the pair term as above). bf16(S muse) == S off, bitwise.
void sel_edges(const bf16* prow, const bf16* srow, const float* x, const bf16* hp, int B, int block, int row0, int N,
               int rank, float* S, cudaStream_t s, bool pdl = false, bool muse = false, int top = kSelTop);
// The walk. p = the slot of prev[b] among draft t − 1's candidates (0 at t = 0: prev is the anchor).
// greedy step t: the candidate with the largest S[b · N + t][p][·] (ties: the lower token id; NaN as −inf) →
//   prev[b] = drafts[b · nd + t] = its id, qp[b · nd + t] = 1
void sel_pick(const float* S, const int* ids, int B, int block, int row0, int N, int t, int nd, int* prev, int* drafts,
              float* qp, cudaStream_t s, bool pdl = false, int top = kSelTop);
// drawn step t: sequence b's q row (q + b · ldq floats, a full-vocabulary logit row kept at −inf elsewhere) = −inf at
// the ids it wrote last time (old [B][kSelTop], −1 = none; replaced), then S[b · N + t][p][c] at the candidates' ids —
// the row kernels/sample sample_rows draws from and the accept reads
void sel_row(const float* S, const int* ids, const int* prev, int B, int block, int row0, int N, int t, float* q,
             long long ldq, int* old, cudaStream_t s, bool pdl = false, int top = kSelTop);
// greedy step t's confidence (core/drafter.h Switches::conf32, before sel_pick moves prev): the walk row S[b · N + t][p]
// (p as sel_pick's) at temperature 1, the probability of its largest entry — prob[b] = 1 / Σ_c exp(S_c − max) over the
// top candidates (fp32, one warp, lanes in order: a fixed tree) — the value kernels/sample greedy_conf_rows gives on
// sel_row's full-vocabulary row (−inf off the candidates) but for the summation order: a length rule's input only
void sel_conf(const float* S, const int* ids, const int* prev, int B, int block, int row0, int N, int t, float* prob,
              cudaStream_t s, bool pdl = false, int top = kSelTop);
// n floats set to −inf (a q buffer's first use)
void fill_ninf(float* q, size_t n, cudaStream_t s);

}  // namespace dsk
}  // namespace PLUS_NS
