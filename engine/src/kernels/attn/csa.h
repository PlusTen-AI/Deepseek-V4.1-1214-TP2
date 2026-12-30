// csa.h — DeepSeek-V4.1-Flash-1214 attention on this rank's 32 heads (K3): RoPE, the window rows and their ring, the
// compressors of the kv sources (2, 8, 14: ratio 2; 20: ratio 1) with the index keys they own, and the latent
// attention over the window and the selected compressed rows. The indexer that selects those rows: indexer.h (K4).
// Official code: HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa inference/model.py (lines below) and kernel.py.
//
// Rows. Every call takes the step's rows as CsaRow (device array; padding rows: slot < 0 — nothing written, output 0).
// Rows of a sequence are consecutive in position. Per-row arrays (q, o, kv, kvs, the staged rows) are indexed by the
// row's index r ∈ [0, M) relative to the pointers passed; the keys of this step come from the staged rows at
// r0 + (t − p0) relative to the same pointers (a caller that runs a later piece of the rows passes pointers advanced
// by L rows and r0 − L). Chunked prefill and multi-row verify keep the token-by-token meaning of model.py's decode.
//
// Caches (both ranks hold them whole; consts.h):
//   window ring   RingView of the layer: kWinRing rows a slot, position t at row t mod kWinRing, Fp8x32 528 B
//                 (keyfmt.cuh). A step's own window rows are staged (csa_kv_rows → rows [M][528]); the attention reads
//                 positions ≥ p0 from them and older ones from the ring; csa_ring_store then copies each sequence's
//                 rows within kWinRing of its last position. kWinRing ≥ 128 + the rows of a verify: a rejected row's
//                 ring write never lands on a position the next step reads.
//   compressed    the kv source's rows, entry j (positions j·ratio … j·ratio + ratio − 1) at base + slot·stride + j·288
//                 (Fp4x16; PosView of the kind, ratio 2 | 1); index keys alike at 68 B (Fp4x32 of 128). Entry j is
//                 written by the row that closes its group (pos = j·ratio + ratio − 1).
//   open groups   (ratio 2) StateView page 0 of the slot: kCsaStateRows records of kv ‖ score (fp32 [1024]) of the even
//                 positions q, record (q / 2) mod kCsaStateRows — written for every even row, read by the odd row of
//                 the next step that closes q's group (rows of a verify that get rejected only write records of
//                 positions the next steps rewrite first). kCsaStateRows / 2 > the rows of a verify.
// RoPE (model.py precompute_freqs_cis 369-389, apply_rotary_emb 392-406): adjacent pairs of the last 64 dims, the
// per-step tables of csa_rope_tables — ratio 0 (layers 0, 1, the drafter) θ 10,000 plain; ratio > 0 θ 160,000 with
// YaRN (65,536, factor 16, β 32 / 1). The rotation (complex64 product) is fma(a, c, −(b·s)), fma(b, c, a·s), as
// torch's compiled op contracts it (Pico ds41f engine/attn/attn_common.cuh rope_pair, MIT: 9.8M values bit-exact).
#pragma once
#include "core/cache.h"
#include "core/common.h"

namespace PLUS_NS {

// one row of a call
struct CsaRow {
  int pos;   // position
  int slot;  // sequence slot (< 0: padding row)
  int r0;    // the sequence's first row of this step (relative to the call's row pointers)
  int p0;    // that row's position: keys at ≥ p0 are this step's staged rows
  int pend;  // the sequence's last position in this step (csa_ring_store)
  int wlo;   // the lowest window position the row reads: max(0, pos − 127), or higher (bounded replay: not below the
             // first position the layer computed in this step)
};

// open-group records of the ratio-2 compressors (replaces consts.h kCmpStateFloats)
constexpr int kCsaStateRows = 64;                     // records a slot; > 2 · the rows of a verify, a power of two
constexpr int kCsaStateFloats = kCsaStateRows * 1024;  // kv 512 ‖ score 512 a record
constexpr int kCsaListLd = kIdxTop;                    // compressed entries a row's list holds (indexer.h's idx)

// ---- RoPE ----------------------------------------------------------------------------------------------------------
// per-step tables (cos, sin) [M][32] of each row: win at pos (θ 10,000, no YaRN), cmp at pos (θ 160,000, YaRN), grp at
// pos − 1 (YaRN: a ratio-2 compressed entry closed at odd pos rotates at its group's first position, model.py 754-759);
// any may be null. Padding rows: not written.
void csa_rope_tables(const CsaRow* rows, int M, float2* win, float2* cmp, float2* grp, cudaStream_t s);
// q [M] rows of H heads × 512 at row stride ldq (elements), in place: RoPE on dims 448 … 511 of every head (model.py
// 773: the q of wq_b, bf16 in and out)
void csa_q_rope(bf16* q, long ldq, int H, const CsaRow* rows, const float2* cs, int M, cudaStream_t s);

// ---- window rows (model.py _window_kv 701-721) ------------------------------------------------------------------------
// kv [M, 512] bf16 at row stride ldkv: wkv's output; normw: kv_norm's weight (null: kv already normed) → RMSNorm (fp32,
// eps 1e-20, model.py 288-293), RoPE at pos, Fp8x32 → staged rows [M][528]
void csa_kv_rows(const bf16* kv, long ldkv, const bf16* normw, const CsaRow* rows, const float2* cs, int M,
                 uint8_t* staged, cudaStream_t s);
// the ring takes each sequence's staged rows at positions > pend − kWinRing (after the attention that read them)
void csa_ring_store(const uint8_t* staged, const CsaRow* rows, int M, RingView ring, cudaStream_t s);
// server.checkpoint_inside (model.h ckpt_inside): every given row into the ring, no pend rule — the caller gives the rows
// a step ending at an earlier point d stores there (positions [d − kWinRing, d)); k_ring_store's copy otherwise
void csa_ring_put(const uint8_t* staged, const CsaRow* rows, int M, RingView ring, cudaStream_t s);

// ---- compressor of a kv source (model.py Compressor 429-485, Indexer 537-547, _compress_kv 740-764) -------------------
struct CmpW {
  const bf16* norm = nullptr;   // compressor.norm.weight [512]
  const bf16* wk = nullptr;     // indexer.wk.weight [128, 512]
  const bf16* knorm = nullptr;  // indexer.k_norm.weight [128]
};
struct CmpCache {
  uint8_t* comp = nullptr;  // compressed rows: entry j of slot s at comp + s·comp_stride + j·288
  long long comp_stride = 0;
  uint8_t* keys = nullptr;  // index keys: entry j of slot s at keys + s·key_stride + j·68
  long long key_stride = 0;
  float* state = nullptr;   // ratio 2: open-group records [slots][kCsaStateFloats] at state + s·state_stride (floats)
  long long state_stride = 0;
};
// ratio 2: kvs [M, 1024] fp32 at row stride ld = [wkv ‖ wgate](x) in fp32 (model.py 446-448, 464-465: the bf16 weights
// and x as fp32); ratio 1: kv1 [M, 512] bf16 at row stride ld = wkv(x) (bf16 linear). Each row that closes a group
// (ratio 2: odd pos, its partner pos − 1 from this step's rows or the open-group record; ratio 1: every row) writes
// entry j = pos / ratio: latent = RMSNorm(bf16(Σ kv · softmax(score)) | kv1) → the index key k = RoPE(RMSNorm(wk ·
// latent)) as Fp4x32, then RoPE(latent) as Fp4x16 — both at position j·ratio (cs_cmp: ratio 1, cs_grp: ratio 2). Then
// (ratio 2) every even row's kv ‖ score into its open-group record. Two launches (the records after every read).
void csa_compress(int ratio, const float* kvs, const bf16* kv1, long ld, const CmpW& w, const CsaRow* rows,
                  const float2* cs_cmp, const float2* cs_grp, int M, CmpCache c, cudaStream_t s);
// server.checkpoint_inside (model.h ckpt_inside): every given even row's open-group record (kv ‖ score, k_cmp_state's
// copy, no pend rule) into one slot's record page `state` [kCsaStateFloats] — the caller gives the rows a step ending at
// an earlier point d records (positions [d − 2·kCsaStateRows, d))
void csa_cmp_state_put(const float* kvs, long ld, const CsaRow* rows, int M, float* state, cudaStream_t s);

// ---- attention (model.py Attention.forward 766-783, kernel.py sparse_attn 310-403) ---------------------------------
// Keys of row r at pos p: the window positions max(wlo, p − 127) … p (chunk 0: entries 0 … 127), then the compressed
// entries idx[r][0 … cnt[r]) (chunks 1 … 4), every key the full 512 dims for scores and values; scale 512^-0.5, the
// per-head sink in the denominator (fp32 [32]); o = bf16(final), then the inverse RoPE of its dims 448 … 511 at pos
// (bf16) — wo_a takes o as is (no FP8 round trip: model.py 786-789 not reproduced, the pack's wo_a is A16).
struct CsaAttn {
  const bf16* q = nullptr;  // [M] rows of 32 heads × 512 (csa_q_rope'd) at row stride ldq
  long ldq = 32 * 512;
  const uint8_t* staged = nullptr;  // this step's window rows [M][528] (csa_kv_rows)
  RingView ring;                    // this layer's window ring
  const uint8_t* comp = nullptr;    // the kv source's compressed rows (null: window only — layers 0, 1)
  long long comp_stride = 0;
  const int* idx = nullptr;  // [M][ldi] compressed entries, ascending, −1 past cnt (indexer.h idx_run's)
  const int* cnt = nullptr;  // [M]
  int ldi = kCsaListLd;
  const float* sink = nullptr;  // [32] this rank's heads (attn_sink, fp32)
  const float2* cs = nullptr;   // [M][32] the inverse RoPE of the output (win: layers 0, 1; cmp: 2 … 39)
  bf16* o = nullptr;            // [M] rows of 32 heads × 512 at row stride ldo
  long ldo = 32 * 512;
  // P4907 dec_qrope (the decode kind only): q as wq_b wrote it — the kernel rotates dims 448 … of every head at its load
  // with csa_q_rope's arithmetic and table (cs), the caller skips csa_q_rope
  bool q_raw = false;
  // P4760 attn_xh (prefill kind under P4619 / P4620 only): instead of o, the operands of the 4 wo_a group slices —
  // group j (heads 8j … 8j + 7 of the rank) as rows [M][4096] at xh + j·xh_gs (row stride 4096): the common EXL3
  // library's rot128 of o's bf16 values (fp16(H128(o · suh[j]) · kHad), its fp32 steps in its order), the xh an
  // exl3_linear call on o would make (exl3_linear_n takes it as Exl3Call::xh)
  half* xh = nullptr;
  long xh_gs = 0;
  const half* suh[4] = {};  // wo_a[j].suh (4096 each)
};
// prefill = false: the chunk-fold kernel (latent dec.cuh k_dec + k_dec_fold: decode / verify bits, batch-invariant);
// true: the one-pass kernel (pf.cuh k_pf: the prefill rule — deterministic, chunk-size invariant, its own tiling).
// ws: csa_attn_ws_bytes(M) (the decode kind's chunk partials).
void csa_attn(const CsaAttn& a, const CsaRow* rows, int M, bool prefill, float* ws, size_t ws_bytes, cudaStream_t s);
size_t csa_attn_ws_bytes(int M);
// P4612 csa_pf (p4612_csa_pf.cu): csa_attn's prefill kind in Pico's form — called by csa_attn when the patch is on
void csa_attn_p4612(const CsaAttn& a, const CsaRow* rows, int M, cudaStream_t s);
// P4619 csa_pf32 / P4620 csa_pf32x (p4619_csa_pf32.cu): P4612's form with a CTA a row over the rank's 32 heads (P4961
// csa_pf_stag: its staggered form — the two head groups without a CTA barrier between them, the same bits)
void csa_attn_p4619(const CsaAttn& a, const CsaRow* rows, int M, cudaStream_t s);
// P4962 cq_pair (P4960's row-owned rows, 64 heads): the two head halves of every row as one call — a CTA takes a row's
// half 0, then its half 1 (a0 / a1: each half's csa_attn_p4619 call; every other field the same) — the bits of the two
void csa_attn_p4619_pair(const CsaAttn& a0, const CsaAttn& a1, const CsaRow* rows, int M, cudaStream_t s);

}  // namespace PLUS_NS
