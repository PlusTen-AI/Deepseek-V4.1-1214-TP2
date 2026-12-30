// indexer.h — DeepSeek-V4.1-Flash-1214's indexer (K4): the compressed entries each row attends to — model.py Indexer
// 488-581 and select_candidate_blocks 584-611 — on the index layers 2, 8, 14 (ratio 2), 20 (ratio 1, the candidate
// source) and 24, 28, 32, 36 (ratio 1, inside layer 20's candidate blocks); the other layers reuse their source's list.
// Replicated on both ranks (all 32 index heads: no score all-reduce — consts.h).
//
// Rule (model.py 556-558's dtypes — the official, not an earlier fp32 rule, which is retired; ours only where the
// official leaves it open, docs/model.md "Our fixed rules"):
//   score(row, entry t) = bf16(Σ_h bf16(relu(bf16(q_h · k_t)) · w_h)) — q_h · k_t on the tensor cores (e2m1 × e2m1,
//     UE8M0 / 32, fp32: exact here) rounded to bf16 as the bf16 einsum, relu, × w rounded to bf16, heads summed in
//     fp32 in a fixed tree — per 16-head half Σ_{g<8} (p_g + p_{g+8}) as ((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7)), then
//     half(0 … 15) + half(16 … 31) — and the sum rounded to bf16 (torch's bf16 sum: fp32 accumulation, one rounding)
//     (indexer.cu k_score; tools/ref/attn_ref.py scores_tree mirrors it). bf16 scores tie more often: ties as below
//   w_h = bf16(weights_proj(x))_h · 2^-6 (128^-0.5 · 32^-0.5: exact)
//   top 512 of the row's U = (pos + 1) / ratio entries by (score, then the lower entry) — ties are ours; sorted by
//     entry. U ≤ 512: every entry, nothing scored (the official top-k takes them all: model.py 579).
//   layer 20: also its candidate blocks — the top 2048 blocks of 8 entries by the block's best score (ties: the lower
//     block), the newest block (holding entry U − 1) pinned; ≤ 2048 blocks: all of them.
//   layers 24, 28, 32, 36: only the entries of layer 20's blocks of the same row are scored (the rest are −inf
//     officially and never picked: ≥ 16,384 candidates are finite when there are more than 2048 blocks).
// Decode index keys (DeepSeek's serving): every kv source scores against its own keys at every
// step, over its completed groups only (U = (pos + 1) / ratio; an open group is not scored) — the 1214 model.py
// publishes shared_attn.index_k whenever the layer owns keys (548-549; HF deepseek-ai/DeepSeek-V4.1-Flash 8b3cec70,
// 2026-10-12, fixed the earlier "only when a group completed" — Pico's "model.py bug"), and vLLM / SGLang bind each
// index layer's key cache to its kv source statically.
#pragma once
#include "core/common.h"
#include "kernels/attn/csa.h"
#include "kernels/idxsel/idxsel.h"

namespace PLUS_NS {

// a row's index queries: 32 heads × 68 B (Fp4x32 of 128: [64 B e2m1][4 UE8M0], keyfmt.cuh) and the head weights
struct IdxQ {
  uint8_t* q = nullptr;  // [M][32][68]
  float* w = nullptr;    // [M][32] fp32
};
// qi [M, 32 · 128] bf16 at row stride ldqi: the indexer's wq_b(qr); wp [M, 32] bf16 at row stride ldwp:
// weights_proj(x). q: RoPE of dims 64 … 127 of each head at pos (cs: csa_rope_tables' cmp), bf16, Fp4x32 (model.py
// 551-553); w = wp · 2^-6 (556)
void idx_q_prep(const bf16* qi, long ldqi, const bf16* wp, long ldwp, const CsaRow* rows, const float2* cs, int M,
                IdxQ q, cudaStream_t s);

struct IdxRun {
  int ratio = 1;                     // 2 (layers 2, 8, 14) | 1 (20, 24, 28, 32, 36)
  const uint8_t* keys = nullptr;     // the kv source's index keys: entry j of slot s at keys + s·key_stride + j·68
  long long key_stride = 0;
  IdxQ q;                            // idx_q_prep's
  const CsaRow* rows = nullptr;      // [M]
  const idxsel::Seq* seqs = nullptr; // [B] the call's sequences (rows relative to the call), device
  int B = 0;
  int max_pos = 0;                   // the call's highest position (host: the score grid and the passes)
  const idxsel::Cand* cand = nullptr;  // layers 24 … 36: layer 20's blocks of these rows [M][ldc] (relative to this
  int ldc = kCandBlocks;               //   call's rows); null otherwise
  idxsel::Cand* blocks = nullptr;      // layer 20: its rows' candidate blocks out [M][kCandBlocks]; null otherwise
  int* idx = nullptr;                // out: [M][kCsaListLd] entries ascending, −1 past cnt (csa.h CsaAttn idx)
  int* cnt = nullptr;                // out: [M]
  bool prefill = false;              // a prefill-kind call (the model's pf_): the prefill score form may run (P4613 idx_pf)
  // the raw query inputs (idx_q_prep's arguments; qi null: the caller prepared q). Given, idx_run prepares the queries
  // itself — P4950 idx_fuse's one-launch decode pass reads them directly (q not written), else idx_q_prep into q first
  const bf16* qi = nullptr;
  long ldqi = 0;
  const bf16* wp = nullptr;
  long ldwp = 0;
  const float2* cs = nullptr;
  float* test_L = nullptr;           // tests: P4950's fp32 scores [M][test_ldl] at the compact index (null: none)
  int test_ldl = 0;
};
// workspace: the bytes a call of M rows at max_pos needs for a pass of `pass_rows` rows (the call's rank lists M·4 KiB +
// pass_rows · its scores, block maxima and the selection trees' lists); idx_run takes the passes ws_bytes allows
size_t idx_ws_bytes(int ratio, bool blocks, bool cand, int M, int max_pos, int pass_rows);
// tests: P4964 idx_pf_cand's score kernel (0: k_score_d, 1: k_score's grid — the same scores)
void idx_test_pfc(int form);
void idx_run(const IdxRun& a, int M, void* ws, size_t ws_bytes, cudaStream_t s);

// tests: the scores of one pass (rows r0 … r0 + rows − 1 of the call) into L [rows][ldl] (and Lb [rows][ldb] block
// maxima when given; nc [rows] the compact counts in candidate mode) — idx_run's score kernel alone
void idx_scores(const IdxRun& a, int r0, int rows, float* L, int ldl, float* Lb, int ldb, int* nc, cudaStream_t s);

}  // namespace PLUS_NS
