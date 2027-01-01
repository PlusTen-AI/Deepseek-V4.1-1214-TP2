// fitq_dense.h — the FITQ 2.0 dense linear library: y = x · Wᵀ for one rank's slice of a linear stored the FITQ 2.0 way
// (Mia-AiLab's NemoChonk-Flash FITQ2 3.5 pack, HF @382e7a98: streams U32 [K/16, N/16, W] input-major tiles, s_row F32
// [N], one fp32 unit a record, sign_in / out_signs bit records, Hadamard 128 in, 128 or 1 out). Codes fq2p5 / fq3 /
// fq3p5 / fq4 / fq4p5 / fq5 / fq5p5 / fq6 — FORMAT.md v2.0's V = 4 codes (the format policy: kernels/expert/fmt_fitq.cuh
// — the tile decode into mma.m16n8k16 fragments, shared with the expert kernels). Beside the EXL3 library (exl3_dense.h): the same call shapes (step kind, workspace per stream, ldy, bf16 /
// fp32 in and out), its own kernels; the EXL3 files are not touched (their bits: lib_check).
// Header + impl: a model's kernels/fitq/fitq.cu includes "kernels/fitq/fitq_impl.cuh" once and defines fitq_model()
// (its switches, from its patches / settings).
//
// The values: FITQ FORMAT.md v2.0 (public 12-24; v2.0.1 / v2.0.2 keep the binary format) — fq3p5 / fq5 / fq6 were first
// read from Mia's pack (quant/m5f/kl/fitq2.py, the same values; vectors_v2 bit-equal); the FP32 orders are b12x's
// published SM121 FITQ 2.0 contracts (tpurtell/sparkinfer-glmrt @0089dced: gemm/trellis_linear/_fitq_decode.py A16,
// _fitq_a8_decode.py + tests/_reference/fitq2_a8_decode.py A8), not Mia's.
//
// Math (W = diag(σ_out) · H_out · W̃ · H_in · diag(σ_in), W̃[n, k] = (q[n, k] − c) · unit · s_row[n]; H = H128 / √128):
//   xr  = fl( H128(fl(fp32(x) · σ_in)) · 2^-3.5 )  fp32, per 128-block of k — fmt_exl3.cuh rot128's products and
//         butterflies (fwht128's order) with σ_in as fp16 ±1;  xh = fp16(xr) (rot128: the same bits as EXL3's xh)
//   A16 (default): per 128-block b of k one fp32 MMA chain (mma.m16n8k16 f16 × f16 → f32; q − c exact in fp16) over
//         its 8 k16 tiles from +0: acc_b[n] = Σ xh[k] · (q[n, k] − c); per K1024 split s (blocks 8s … 8s + 7)
//         T_s = ((+0 + acc_8s) + acc_8s+1) + …; v = ((+0 + T_0) + T_1) + …
//   A8 (FitqModel::a8 = server.fitq_act "a8", or a8_pf "a8_prefill" for the prompt-chunk kind; off by default):
//         block-128 A8 on xa = xh (default) or, with FitqModel::a8_xr, FORMAT.md §4's fp32 x_rot xa = xr — per (row,
//         128-block): amax = max(max |xa|, 1e-8), a = rne(fl(xa · fl(127 / amax))) (int8; |·| ≤ 127, the spec's clamp a
//         no-op), s = fl(amax / 127);
//         weights int8 = q (fq2p5 … fq4p5, q ≤ 57) or q − 128
//         (q ^ 0x80: fq5, fq5p5, fq6; centre c − 128 — FORMAT.md §2.2); acc_b = Σ a · q8 exact in int32
//         (mma.m16n8k32 s8 × s8); T_s = fma chain
//         fma(fl(acc_b), s_b, ·) from +0 ascending in the split; v = ((+0 + T_0) + T_1) + …; S = Σ_b s_b · fl(Σa_b) as
//         b12x: 32 chains j (fma over blocks j, j + 32, … from +0) then the xor butterfly 1, 2, 4, 8, 16 (lane 0);
//         v = fma(−c8, S, v) (c8 = c or c − 128; skipped when 0)
//   z[n] = v · fl(s_row[n] · unit)
//   rot_out 128: y = H128(z) · 2^-3.5 · σ_out (fp32 butterflies in fmt_exl3.cuh fwht128's order; σ_out exact ±1)
//   rot_out 1 (the head): y = z
//   out: fp32 y, bf16(y) (one rounding) or y_old + y (fp32, one add)
// Bits: a row's y depends only on the row, the weights and the shape (K1024 splits are the shape's) — every kernel, step
// kind and M gives the same bits (batch invariant, deterministic; a prompt-chunk row == the same row decoded).
//
// TP slices: as EXL3 — an input split is a pointer offset (streams rows, σ_in; in/16 tile rows of a k block are
// contiguous), an output split is copied at load into its own [in/16][out_rank/16][W] buffer (s_row, σ_out sliced). Cuts
// at multiples of 128 (the Hadamard blocks; an output cut of a rot_out 1 linear at any multiple of 16: rng1 bounds are
// in tiles); a rank's width need not be an even split (core/weights.h rng<k>).
// Requirements: in a multiple of 128 (any in: ⌈in/1024⌉ K1024 splits, the last one short when in % 1024 ≠ 0); out a
// multiple of 128, or of 16 at rot_out 1 (the head: e.g. a vocabulary of 202048 as it is — the last 128-column block
// short, its missing tiles neither read nor stored; fitq_linear_n's dk members still need 128); x 16-byte aligned, ldx % 4 == 0; y [M, ldy] (ldy 0 = out, else
// ≥ out and % 4 == 0), 16-byte aligned (fp32) / 8-byte (bf16); streams 16-byte aligned; M ≥ 0.
#pragma once
// (the test bindings' guard: switches newer than common-1.6.41 — dk64 … pf8n, dws, a8_xr; 3: fitq_glu_n; 4:
// fitq_linear_relu2c; 5: FitqModel::dc_min_in; 6: FitqModel::dkw; 7: FitqModel::a8d / a8p, fitq_linear_a8o / a8i; 8:
// FitqModel::pf8m / pf8s, fitq_test_r8; 9: fitq_cta_cap; 10: fitq_stripe; 11, 12: m5f-pfC's (FitqModel::dc_min_rows / g16,
// ch1 / q256); 13: P1445 the single-linear operand entry — fitq_linear_n n 1, relu2c op; 14: FitqLin::kcut; 15:
// FitqModel::wtp / wt_end, fitq_test_wt)
#define PLUS_FITQ_SWITCHES 15
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {

// FITQ 2.0 codes (the manifest's "code"): value = 0x80 | 2·bits — never equal to an EXL3 width (K2 4 … 10), so an
// expert table may hold either (kernels/moe with_k2)
enum FitqCode : int {
  kFitqFq2p5 = 0x85, kFitqFq3 = 0x86, kFitqFq3p5 = 0x87, kFitqFq4 = 0x88,
  kFitqFq4p5 = 0x89, kFitqFq5 = 0x8A, kFitqFq5p5 = 0x8B, kFitqFq6 = 0x8C
};
int fitq_code(const char* name);  // "fq2p5" … "fq6" → its FitqCode; any other name → 0
int fitq_words(int code);         // uint32 words of one 16×16 tile: fq2p5 20, fq3 24, fq3p5 28, fq4 32, fq4p5 36, fq5 40,
                                  // fq5p5 44, fq6 48 (0: not a code)
float fitq_centre(int code);      // c: 22.5, 19.0, 21.0, 28.5, 28.5, 114.5, 97.5, 120.0 (the same order)
// host: a signs record's bits (U32, 1.0 §5.5: element i = bit i % 32 of word i / 32) → fp16 ±1 (bit 1 → −1), elements
// [i0, i0 + n) (a rank's slice: i0 its first index)
void fitq_signs(const uint32_t* bits, int i0, int n, half* out);

// One rank's slice of a FITQ 2.0 linear (in = K, out = N; the record's rot_in is 128).
struct FitqLin {
  int in = 0, out = 0;                // this rank's input / output width (multiples of 128; out of 16 at rot_out 1)
  int code = 0;                       // FitqCode
  int rot_out = 128;                  // 128, or 1 (the head: no output rotation, sout unused)
  float unit = 0.f;                   // the record's unit (an fp32 value)
  const uint32_t* streams = nullptr;  // [in/16][out/16][W] as stored (an output slice copied at load)
  const float* s_row = nullptr;       // [out] fp32
  const half* sin = nullptr;          // [in]  σ_in as fp16 ±1 (sign_in bits, 1.0 §5.5 LSB first: bit 1 → −1)
  const half* sout = nullptr;         // [out] σ_out as fp16 ±1 (out_signs bits); nullptr iff rot_out == 1
  bool a8d = false;                   // P1440 (FitqModel::a8d): this linear's decode-kind calls A8 (the model's choice)
  // 0 by default (y as above): a K cut (a multiple of 1024 in (0, in)) — y = bf16(fl(bf16(y_lo)) + fl(bf16(y_hi))),
  // y_lo / y_hi the calls of this linear's K parts [0, kcut) / [kcut, in) as input splits (TP slices below: each its
  // own linear — its K1024 splits, chains and, A8, its own operand's centre sum) — a row-parallel linear's per-rank
  // bf16 partials and their sum, on one rank (Mistral 5 Flash's DSA wo at the official TP2's rounding: P4866). bf16
  // outputs of fitq_linear / fitq_linear_n only (other calls fail or are not taken); y must not overlap x. In one call
  // where the rule's kernel has the form (two totals: fk_k, gemm_n + fin_n, dec_k's splits + fin_k, P1410's gemm8r_k),
  // else as the two parts' calls (the lower one's bf16 y, the upper one's added onto it) — the same bits
  int kcut = 0;
};

// The model's switches (read at every launch). a8 / a8_pf change the numbers (lossy, not patches): the model sets them
// from serve.toml server.fitq_act ("a16" default | "a8" | "a8_prefill", cfg.extra["fitq_act"]; its server/model.py
// FITQ_ACT lists the forms it has).
struct FitqModel {
  bool pdl = true;     // kernels launched as programmatic dependents (weights requested before griddepcontrol.wait)
  bool a8 = false;     // server.fitq_act "a8": every call A8 (above) instead of A16
  bool a8_pf = false;  // server.fitq_act "a8_prefill": the prompt-chunk calls (kind kExl3Prefill) A8, every other kind
                       // (verify / draft / decode) A16 — a row's bits then depend on its step kind too
  // off by default (the A8 operand from xh, the form of common-1.6.41 and before — Mistral 5 Flash's): the A8 operand
  // from the fp32 x_rot as FORMAT.md §4 writes it (fmt_fitq.cuh rot128f) — other numbers (lossy against xh's A8 by a
  // rounding less), read only by the A8 calls; an engine switches it with its own gate and golden (Muse Glimmer: on)
  bool a8_xr = false;
  // off by default (the bits stay the decode kernel's): P1401 fitq_dk — A16 calls of 1 … 32 rows with a workspace and
  // ≤ 16384 outputs by fitq_impl.cuh fdk: the EXL3 P1313 / P1320 form (the rows rotated once by a programmatic-dependent
  // kernel, CTA = column block × K1024 split over 1 or 2 row tiles, the weight stream started before the wait with L2
  // prefetches k rows ahead, a finish kernel) or, for the small calls at ≤ 4 rows, the fused one-kernel form; the head
  // (more outputs) in dec_k's serial order at 2 … 16 rows and by the prefill GEMM above; fitq_linear_n (several calls
  // of one code as one launch of each) — the same chains: same bits
  bool dk = false;
  // off by default (gemm8c_k a call or member): P1410 fitq_pf8n — the cached A8 prompt GEMM persistent with warps of
  // whole rows and the epilogue in registers (gemm8r_k), a fitq_linear_n prompt chunk's members in one launch, the
  // decode cache at K ≥ 2048 (not 3072) — the same chains: same bits
  bool pf8n = false;
  // off by default (the rule above as it is): P1404 fitq_dk64 — with dk, A16 calls of 33 … 64 rows by dk's three-kernel
  // form too (3 or 4 row tiles a CTA: the weight stream read once for all of them) instead of the decode kernel (16-row
  // CTAs: the weights read once a row tile) — the same chains: same bits. At 4 row tiles the code's 2-word tiles
  // (fq4p5 … fq6) take 1 CTA an SM (the chains' registers unspilled), fq4 and below 2
  bool dk64 = false;
  // off by default: P1406 fitq_dkf — with dk, the three-kernel form's calls with the finish in the GEMM (fitq_impl.cuh
  // gemm_nf: a column block's splits side by side, the last CTA of each sums their T from +0 in order and runs the
  // epilogue; no fin_n) — the same chains and sums: same bits
  bool dkf = false;
  // off by default: P1407 fitq_dk128 — with dk + dk64 + dkf, A16 calls of 65 … 128 rows by gemm_nf in 2 row blocks
  // instead of the prompt GEMM — the same chains: same bits
  bool dk128 = false;
  // off by default: P1408 fitq_dcs — with dk, its calls of 17 … 64 rows on 1-word tiles (fq4 and below) and ≥ 64
  // column blocks by the column-serial form (fitq_impl.cuh gemm_cs: a CTA a column block over every K1024 split in
  // turn, the total in shared memory — no split partials, no finish launch; dec_k serial's sums) — same bits
  bool dcs = false;
  // off by default: P1409 fitq_dsw — with dkf, its calls of 49 … 64 rows with the weights streamed by cp.async into a
  // shared-memory ring a warp (a tile one copy) and decoded there (FTile::frag16s), and taken there (≥ 3 splits) —
  // same bits
  bool dsw = false;
  // off by default: P1411 fitq_dws — with dk, its calls of ≤ 56 rows in one wave of one CTA an SM over the whole k
  // (fitq_impl.cuh gemm_wc / gemm_wt: dec_k serial's sums — no split partials —, a producer warp's bulk copies of the
  // CTA's k rows and the A fragments into a shared-memory ring, a consumer warp a column tile decoding from it with the
  // weights as the MMA's M side: ⌈M / 8⌉ MMAs a tile; on the long, wide calls only — ≥ 48 blocks on ≥ 4 K1024 splits:
  // gemm_wc whole 128-column blocks on ≥ 64 blocks to 40 rows, gemm_wt even runs of tiles on the rest) — same bits
  bool dws = false;
  // 0 by default (the grid as it was: one CTA an SM): P4796 (a model's patch) — the SMs P1410's persistent prompt GEMM
  // (gemm8r_k, P1412's too) leaves free: grid min(tiles, SMs − pf_res), so the kernels of the collectives a prompt
  // chunk's lanes run under it (the RDMA all-reduce's add / placement blocks) find SMs while it runs instead of waiting
  // for its end — the same tiles, chains and epilogues: same bits
  int pf_res = 0;
  // 0 by default (the rule: the A8 prompt decode cache takes K ≥ 2048 under pf8n, else ≥ 3072): a model's patch — the
  // cache's K floor (> 0), e.g. 512 for a K-512 down projection (gemm8r_k through the cache instead of
  // gemm8w_k's in-CTA decode) — the same fragments and chains (cached == decoded, force 11): same bits; also read by
  // fitq_dcache_bytes (the model's cache size)
  int dc_min_in = 0;
  // off by default (dk takes ≤ 16384 outputs, wider calls the decode kernel or — past 16 rows — the prompt GEMM): P1420
  // fitq_dkw — with dk, A16 calls of 16385 … 32768 outputs at rot_out 128 (Muse Glimmer's TP1 gate / up, 19968) by the
  // dk family too: with dws, the single calls of ≤ 40 rows by P1411's gemm_wc in column pieces (one rot_n, then a
  // gemm_wc launch a piece of ≤ 2 · SMs 128-column blocks — the pieces even, each as wide as a call P1411 takes alone),
  // else dk's forms that take any width (P1406 / P1408 / the three-kernel form; fitq_linear_n keeps ≤ 16384) — the same
  // chains: same bits
  bool dkw = false;
  // off by default (each call its own rot_n and gemm_wc launch): P1421 fitq_wseq — with dws, A16 decode-kind calls of
  // ≤ 40 rows on ≥ 4 K1024 splits (the long ones): a fitq_linear_n set's members (any codes and widths to 32768, fp32
  // yf members too — e.g. gate and up) and single calls as one rot_n for all, then each member in even pieces of whole
  // 128-column blocks (≥ 24 a piece), a gemm_wc launch a piece back to back (a piece's CTAs take the SMs the previous
  // one's leave) — the same chains: same bits
  bool wseq = false;
  // off by default (fitq_glu_n: prompt chunks only): P1422 fitq_gluw — with wseq, fitq_glu_n on decode-kind calls too:
  // the gate's pieces (fp32 into c[0].yf), then the up's with the SwiGLU in their epilogue (P1412's operations) → y
  // bf16 — no fp32 up values, no SwiGLU launch; the same bits as the two fp32 calls then the SwiGLU
  bool gluw = false;
  // off by default (gemm_wt to 56 rows): P1425 fitq_wt64 — with dws, gemm_wt's calls of 57 … 64 rows too (NJ 8, the
  // totals in shared memory so c and T stay unspilled) instead of P1408 / P1406 — the same adds: same bits
  bool wt64 = false;
  // off by default (gemm_wt lets its dependents launch at its start): P1434 fitq_wt_end — with dws, gemm_wt's PDL
  // trigger after its epilogue (every warp past it), so the next calls' grids launch only as it ends. Left at its start,
  // the next call's kernels (each triggering at its own start) launch at once and sit in flight under gemm_wt's one wave
  // while it still reads the workspace they rewrite after their waits — its A fragments at ws + 0 (the next rot_n's
  // fragments, fk_k's split partials) and its totals vb past them (the next gemm_n's split partials); Flash's a16 prompt
  // steps (GDP wk alone by gemm_wt, then wv / wz on the same workspace: session28 m5f-pdl) got its k wrong run to run
  // there. The same operations: same bits
  bool wt_end = false;
  // off by default: P1426 fitq_wcq — with dws, fitq_linear_n groups of 33 … 40 rows by gemm_wc whatever their block
  // count (q ‖ k ‖ v ‖ gate: 34 blocks) — same bits
  bool wcq = false;
  // off by default: G3 fitq_wtp — with dws, gemm_wt takes a single call of 41 … 64 rows wider than one launch's tiles
  // (Glimmer TP1's gate / up 6656 → 19968) in column pieces of whole blocks after one rot_n: same bits
  bool wtp = false;
  // off by default (the head: the decode kernel to 16 rows, the prompt GEMM past them): P1430 fitq_whd — with dk + wseq
  // + dws, a rot_out 1 call wider than dk takes (the head) at ≤ 40 rows by P1421's gemm_wc sequence (its short last
  // 128-column block's missing tiles neither copied nor decoded) — the same chains: same bits
  bool whd = false;
  // off by default (lossy: numbers change — a model turns it on with its gate and golden): P1440 fitq_a8d — the decode
  // kinds (verify / draft / decode) of the linears the model marks (FitqLin::a8d; rot_out 128, ≤ 16384 outputs — the
  // linear, never M: every row of its calls A8 at every M; Flash TP2: gdp.wo, the latent up, the shared w1 / w2) A8
  // too, and every A8 call of ≤ 64 rows by fitq_impl.cuh gemm8d (fitq_linear_n's marked members as one launch) — one
  // kernel a call (the operand quantized in the CTAs or by one pre-pass launch, no quant_k; the last CTA of a column
  // block sums the splits, no fin_k), the A8 form's chains: the decode kernel's A8 bits. The prompt-chunk kind keeps
  // a8 / a8_pf's form
  bool a8d = false;
  // off by default: P1441 fitq_a8p — with a8d, a decode-kind pair w1 → (clamped ReLU²) → w2 of a8d's linears (w1's
  // outputs w2's inputs: Flash's shared expert) by fitq_linear_a8o / a8i: w1's last CTAs write w2's A8 operand (the bf16
  // values, relu2c, w2's rotation and quant8) instead of w1's bf16 outputs, and w2 reads it — no relu2c launch, no
  // quantizing in w2's CTAs; the same bits as w1's bf16 call, the relu2c pass and w2's call
  bool a8p = false;
  // P900 tune (the model's patch): gemm8d's configuration from the model's core/tune.h table (kFitqA8) where it has a
  // row — the same bits
  bool tune = false;
  // off by default (gemm8r_k's sums from 0, then the s32 → f32 conversion): P1427 fitq_pf8m — with pf8n, each block's
  // s8 sums start at 1.5 · 2^23's fp32 bits and fl(Σ) is one fp32 subtract (exact for |Σ| < 2^22; the A8 sums are
  // < 2^21) instead of the conversion unit's quarter-rate I2F — the same values: same bits
  bool pf8m = false;
  // off by default (a gemm8r_k stage freed after its whole block): with pf8n (Muse Glimmer: P1427 with pf8m), a stage in three parts
  // on barriers of their own (the rows' block + scales freed once read into registers, before the MMAs; each half of
  // the fragments after its MMAs), so the producers refill each part as it is read — the same tiles and chains: same bits
  bool pf8s = false;
  // off by default (a prompt A8 GEMM's row-block groups of 8, a last group of one block its own): a call of 8 k + 1 row
  // blocks (e.g. 2,080 rows) runs its last block in the group before (gemm8r_k / gemm8w_k / gemm8c_k tile order,
  // fitq_impl.cuh tgrp) — the weights streamed k times a call, not k + 1; and gemm8r_k's warps whose rows all lie
  // past M (a partial last row tile) skip their MMAs — the same tiles and stored values: same bits (Mistral 5 Flash
  // P4981)
  bool grp9 = false;
  // 0 by default (the rule: the A8 prompt decode cache takes calls of ≥ 2048 rows; an entry that does not fit drops
  // every entry): P1442 fitq_dc_rows — the cache's row floor (> 0), e.g. 1024 for the SP halves of 2,048-row prefill
  // lanes (gemm8r_k through the cache instead of gemm8w_k's in-CTA decode: the same fragments and chains — cached ==
  // decoded, force 11 — same bits), and the cache a ring: an entry that does not fit at the end goes to the start and
  // drops only the entries it overwrites (oldest first), so one lane segment's set survives the next segment's first
  // entries (a fitq_linear_n call whose new span would overwrite one of its own hits: the old rule, all dropped); and
  // P1410's persistent grid of a call of ≤ 2 waves takes every SM when pf_res's free SMs would cost it a wave (e.g. 96
  // tiles: 2 rounds, not 3 — the same tiles: same bits)
  int dc_min_rows = 0;
  // off by default (a prompt A8 GEMM's row-block groups of 8 — 1024 rows' operand in L2 while the column blocks stream
  // the weights): P1443 fitq_g16 — groups of 16 row blocks (a 2,048-row lane's operand, its weights streamed once a
  // call instead of twice; with grp9 a last group of one block joins the one before) in gemm8w_k / gemm8c_k /
  // gemm8r_k's tile order (tgrp), at K ≤ 6144 (the group's operand ≤ 12 MiB of the L2; K 11264 measured slower) —
  // the same tiles and their operations, only their order: same bits
  bool g16 = false;
  // off by default (an A8 prompt-kind call's sums per K1024 split, the splits added — b12x's order): P1444 fitq_q256 —
  // ch1: every A8 call of the prompt-chunk kind (kExl3Prefill) as one fp32 chain over its K128 blocks from +0 (T =
  // fma(fl(Σ_b), s_b, T), v = +0 + T; the decode kinds keep theirs) — a fixed order at the same precision, but other
  // bits than the splits' (an engine turns it on with its gate --pf and golden); every kernel of the kind alike (dec_k
  // serial at ≤ 64 rows — no split partials —, gemm8w_k, gemm8c_k, gemm8r_k; not with a8d's gemm8d: then dec_k), so a
  // row's bits stay independent of M; q256 (with ch1 and pf8n): the cached calls by gemm8q_k's 256 × 128 tiles (3/4
  // of gemm8r_k's staged bytes a MAC) instead of gemm8r_k — the same chain: the same bits as ch1's other kernels
  bool ch1 = false, q256 = false;
};
FitqModel fitq_model();  // MODEL: kernels/fitq/fitq.cu

// step kind: kExl3Dec (0, verify / draft / decode) / kExl3Prefill (1, prompt chunk) of exl3_dense.h — picks kernels,
// never bits (but the form under FitqModel::a8_pf: A8 for kind 1)
// Workspace bytes for any call of up to M rows on w, either kind, A16 or A8 (reserve per stream at load: the max over
// the stream's matrices at its largest M; a call never allocates). nullptr ws: A16 by a slower kernel (the same bits);
// A8 needs a workspace (its operand lives there).
size_t fitq_ws_bytes(const FitqLin& w, int M);

// y [M, out] fp32 = … / bf16 = bf16(…)  (ldy: y's row stride in elements, 0 = out)
void fitq_linear(const FitqLin& w, int kind, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                 int ldy = 0);
void fitq_linear(const FitqLin& w, int kind, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                 int ldy = 0);
void fitq_linear(const FitqLin& w, int kind, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws,
                 int ldy = 0);
void fitq_linear(const FitqLin& w, int kind, const float* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws,
                 int ldy = 0);
// y [M, out] fp32 += …  (y_new = y_old + y, one fp32 add)
void fitq_linear_acc(const FitqLin& w, int kind, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                     int ldy = 0);
void fitq_linear_acc(const FitqLin& w, int kind, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                     int ldy = 0);

// Several linears (n ≤ 4, each its own x / y, bf16 out) as one launch set — each y bitwise its own fitq_linear call.
// false = not taken (nothing launched; the caller runs the members' fitq_linear calls). ws: fitq_ws_bytes_n.
// Prompt chunks (kind kExl3Prefill, M past the decode kernel's rows): members on one x with one σ_in vector (the same
// device pointer) — the operand made once, then each member's GEMM. Other kinds: FitqModel::dk's members (not taken:
// dk off, a8, no ws, members of different codes, a member outside dk's calls (1 … 32 rows, ≤ 16384 outputs), or the
// members' split grid under a wave).
struct FitqCall {
  const FitqLin* w;
  const bf16* x;
  int ldx;
  bf16* y;
  int ldy;
  // prompt chunks only (kind kExl3Prefill): the member's y as fp32 here instead of y (y then unused) — each bitwise its
  // own fp32 fitq_linear call (e.g. a gate ‖ up pair whose SwiGLU reads the fp32 halves); other kinds: not taken
  float* yf = nullptr;
};
// An A8 operand made by the caller (prompt chunks, the A8 form only: kind kExl3Prefill under FitqModel::a8 / a8_pf):
// row r at base + r · row_bytes = [a: in int8 (natural k order)][s: in / 128 fp32][S: fp32] — FORMAT.md §4 on the fp32
// x_rot of the members' x and σ_in, as quant_k makes it (the same a, s and S bits: a writer that calls fmt_fitq.cuh
// rot128f / quant8 a 128-block a warp, S by 32 chains j over the blocks j, j + 32, … from +0 and the xor butterfly 1 …
// 16), e.g. written by the step's previous boundary kernel into its own row buffer. row_bytes ≥ in + 4 · in / 128 + 4,
// a multiple of 16; base 16-byte aligned.
struct FitqOp8 {
  const void* base;
  int row_bytes;
  // 0 by default (a call of ≤ 64 rows not taken: false): fitq_linear_n with one member (n 1), M ≤ 64 — the decode
  // kernel's A8 form of the call (dec_k: the splits' partials + fin_k, or ch1's serial chain) on the given rows: the
  // same bits as fitq_linear on the rows' x (a model's row-kind form whose prompt calls run at any M, e.g. Mistral 5
  // Flash P4861's whole gdp.wo)
  int dec = 0;
};
// op (optional, prompt chunks): the members' A8 operand as given (no quant_k launch) — each y bitwise its own call's
// (the operand is the same bits); not taken (false) without the A8 form, under a forced kernel other than 0 / 2 / 11.
// P1445: with op, one member (n 1) too — a single linear's call on a given operand
bool fitq_linear_n(const FitqCall* c, int n, int kind, int M, cudaStream_t s, void* ws, const FitqOp8* op = nullptr);
size_t fitq_ws_bytes_n(const FitqLin* const* w, int n, int M);
// P1412 (a model's patch; nothing calls it by default): a gate ‖ up pair's SwiGLU in the GEMM — prompt chunks (kind
// kExl3Prefill) under the A8 form with FitqModel::pf8n, both members taken by the decode cache: c[0] the gate, c[1] the
// up (one x, one σ_in, the same out, a multiple of 128; their y / yf unused) → y [M, out] bf16 (ldy: 0 = out) =
// bf16(fl(fl(g / fl(1 + expf(−g))) · u)) of the members' fp32 outputs g, u — in gemm8r_k's epilogue (a CTA a pair of
// column blocks: the gate's then the up's on the same rows, the gate's fp32 values through a CTA-private scratch in
// ws), no fp32 halves written. Each g / u is bitwise its fp32 fitq_linear call's, the SwiGLU's operations are Muse
// Glimmer's glue swiglu_f32 (muse's fused gate ‖ up epilogue): the same bits as fitq_linear_n with yf members then that
// SwiGLU. op: as fitq_linear_n's. ws ≥ fitq_ws_bytes_glu(gate, the largest M). false = not taken (nothing launched:
// another kind, the A16 form, pf8n off, M ≤ 64, a member the cache does not take, members not a pair as above).
// P1422 (FitqModel::gluw): decode kinds too (op unused: nullptr) — c[0].yf the gate's fp32 outputs (written: [M][ldy],
// ldy the same as y's), M ≤ 40, ws as fitq_ws_bytes_n of the pair; false = not taken (nothing launched)
bool fitq_glu_n(const FitqCall* c, int kind, int M, bf16* y, int ldy, cudaStream_t s, void* ws,
                const FitqOp8* op = nullptr);
size_t fitq_ws_bytes_glu(const FitqLin& w, int M);
// P1413 (a model's patch; nothing calls it by default): one linear's bf16 output with the clamped squared ReLU applied
// in gemm8r_k's store — prompt chunks (kind kExl3Prefill) under the A8 form with FitqModel::pf8n, the linear taken by
// the decode cache: y [M, out] (ldy: 0 = out) = bf16(relu2c(fp32(bf16(v)))) with relu2c(h) = r · r, r = max(0, c ·
// tanhf(h · fl(1/c))) (NaN kept) — kernels/gemm/gemm_fmt.cuh relu2c's operations (Mistral's fork mlp.py), the same bits
// as the bf16 fitq_linear call followed by a pass of that relu2c over its output. ws: fitq_ws_bytes(w, M). false = not
// taken (nothing launched: another kind, the A16 form, pf8n off, M ≤ 64, c 0, the cache does not take it). op
// (optional, P1445): x's A8 operand as given (fitq_linear_n's FitqOp8 form, no quant_k launch; x then unread) — the
// same bits (the operand is the same bits)
bool fitq_linear_relu2c(const FitqLin& w, int kind, const bf16* x, int M, int ldx, bf16* y, float c, cudaStream_t s,
                        void* ws, int ldy = 0, const FitqOp8* op = nullptr);

// P1441 (FitqModel::a8p with a8d): a decode-kind pair w1 → (P1413's clamped ReLU², c; c 0: none) → w2 as two calls
// through an A8 operand buffer op (rows of fitq_a8op_row_bytes(w2) at op_ld bytes, op_ld % 16 == 0: [a: w2.in int8]
// [(s_b, fl(Σa_b)): w2.in / 128 float2]) — fitq_linear_a8o writes it from w1's outputs (no bf16 outputs written),
// fitq_linear_a8i reads it (y [M, w2.out] bf16, ldy 0 = out): y bitwise the bf16 call of w1, the relu2c pass (glue's
// operations) and the bf16 call of w2 under a8d. fitq_a8p_takes: both calls take the pair (else: the three calls);
// either call fails on a pair it does not take. ws: fitq_ws_bytes of the call's linear.
bool fitq_a8p_takes(const FitqLin& w1, const FitqLin& w2, int kind, int M);
size_t fitq_a8op_row_bytes(const FitqLin& w2);
void fitq_linear_a8o(const FitqLin& w1, const FitqLin& w2, int kind, const bf16* x, int M, int ldx, float c, void* op,
                     int op_ld, cudaStream_t s, void* ws);
void fitq_linear_a8i(const FitqLin& w2, const FitqLin& w1, int kind, const void* op, int op_ld, int M, bf16* y, int ldy,
                     cudaStream_t s, void* ws);

// Shared-memory opt-ins of every kernel; call once before any graph capture (calls do it lazily too)
void fitq_init();

// The A8 prompt decode cache (fitqp round 2; fitq_impl.cuh dk8_k / gemm8c_k): a device buffer of `bytes` (allocated
// here, at load: nothing later) into which an A8 prompt-chunk call of ≥ 2048 rows and K ≥ 3072 on stream s decodes its
// linear once (in · out bytes, the MMA fragments), reused by the next calls of that linear while it stays (the prefill
// lanes' calls of a layer); entries are appended in call order and all dropped when one does not fit. Same bits.
// bytes 0: none (the default). Size it ≥ the largest set of linears a lane segment calls.
void fitq_dcache_init(size_t bytes, cudaStream_t s);
void fitq_dcache_clear();  // (tests: forget every entry)
// the cache bytes w's prompt-chunk calls of ≥ 2048 rows take (in · out, or 0: K under the cache's floor — 3072, 2048
// under FitqModel::pf8n): the model's cache size
size_t fitq_dcache_bytes(const FitqLin& w);

// ---- a draft head's shortlist (kernels/lrhead; a model's patch, nothing calls these by default) --------------------
// The head's A16 logits of chosen columns only, each bitwise the column's fitq_linear fp32 output (the same xh, the
// same MMA per k16 tile, the same chain per 128-block from +0, split sums and z = v · fl(s_row · unit)); rot_out 1
// linears only (an output of a rotated one depends on its 128-block).
// The rows copy: [out][in] code bytes q (fp16 q − c exact from the byte, as fmt_fitq.cuh's A16 values), each row's
// 128-block kb at kb · 128 in the MMA's lane order — lane quarter t (lane & 3) at + 32t: for the block's k16 tile i =
// 0 … 7 the bytes of k 16i + 2t, 2t + 1, 2t + 8, 2t + 9 (a lane's B fragments of 8 tiles as two 16-byte loads). Made
// once (e.g. at load) from the stored tiles: out · in bytes (fitq_rows_bytes).
size_t fitq_rows_bytes(const FitqLin& w);
void fitq_rows_make(const FitqLin& w, uint8_t* rows, cudaStream_t s);
// y[r][c] = the fp32 logit of row r of x for column c, for every row r of a group and every column c listed by any
// row of that group: groups of grp ≤ 16 rows (rows [g · grp, g · grp + grp) ∩ [0, M), e.g. a draft block's), each
// group's list = idx rows r0 … grp − 1 of the group (local row; [M][K] local column ids < out — e.g. lr_topsel's),
// each listed column written for all the group's rows (a column listed twice: the same bits twice). Other entries of y
// are not touched. xh: fitq_rotate's rows of x [M][in] (fp16). y [M][ldy] fp32 (ldy ≥ out, % 4 == 0).
void fitq_rerank(const FitqLin& w, const uint8_t* rows, const half* xh, int M, int grp, int r0, const int* idx, int K,
                 float* y, int ldy, cudaStream_t s);
// (tests: fitq_rerank's octets of candidates a warp forced — 1, 2 or 4; 0 the rule — the same bits)
void fitq_test_rerank(int no);

// ---- tests ---------------------------------------------------------------------------------------------------------
// xh [M, in] fp16 as every A16 path computes it; Q [in, out] fp16 = q − c as the kernels decode it (row k, column n);
// the A8 operand of x (from xh, or xr under a8_xr): a [M, in] int8 (natural k order), s [M][in/128] fp32, S [M] fp32
// (the centre sum)
void fitq_rotate(const FitqLin& w, const bf16* x, int M, int ldx, half* xh, cudaStream_t s);
void fitq_rotate(const FitqLin& w, const float* x, int M, int ldx, half* xh, cudaStream_t s);
void fitq_reconstruct(const FitqLin& w, half* q, cudaStream_t s);
void fitq_quant8(const FitqLin& w, const bf16* x, int M, int ldx, int8_t* a, float* sc, float* S, cudaStream_t s);
// the kernel of a call forced (0 the rule; 1 the decode kernel (any M, 16-row CTAs), 2 the prefill GEMM; 7 the prefill
// GEMM, A8 calls in its form before the decode-ahead one, gemm_k<…, true>): same bits; 3 / 4 / 5 the prefill GEMM's
// parts alone (A16: no decode / no MMA / neither — timing only, wrong values); 8 / 9 the A8 GEMM's (no decode / no
// scale fma — timing only); 11 the A8 prompt GEMM through the decode cache at any M and K: same bits; 6 dk's kernels at
// any of its calls (A16, 1 … 32 rows, ≤ 16384 outputs, ws) in the three-kernel form (rot_n → gemm_n → fin_n), 15 in the
// fused form (fk_k: one kernel a call), 16 the decode kernel in its serial order (every split in the CTA, no partials,
// no finish) — whatever FitqModel::dk (fitqd's 7 / 8 renumbered 15 / 16 at the merge with fitqp's 7 / 8); 17 dk's
// calls by P1406's gemm_nf (the finish in the GEMM) whatever FitqModel::dkf; 25 every one of dk's calls by P1408's
// gemm_cs whatever FitqModel::dcs; 32 / 33 dk's calls that P1411's gemm_wc (≤ 40 rows) / gemm_wt (≤ 56) can take by
// it, whatever FitqModel::dws
void fitq_test_force(int kernel);
// fitq_cta_cap: the next A16 decode-kind calls' fused / three-kernel GEMM grids (fk_k, gemm_n, gemm_n2) at most
// ctas CTAs, each CTA its items in turn (grid-stride; the same items' operations: the same bits) — a model's choice
// around a call whose GEMM should leave SMs to a kernel beside it (0: none, the default); returns the value before
int fitq_cta_cap(int ctas);
// P1432 fitq_stripe: the next A16 decode-kind fitq_linear_n groups of 1 … 32 rows (members of one k; not those P1421's
// sequence takes) by the whole-k stripe form (kernels/fitq/fitq_stripe.cuh: rot_n, then one CTA a 128-column block over
// every K1024 split, each warp its 16-column stripe, the CTA's weights through one bulk-copy ring, the splits summed in
// the CTA — a grid of the group's column blocks, 64 registers and ~23–29 KB of shared memory a CTA at ≤ 16 rows) — a
// model's choice around a call whose GEMM should share the SMs with a kernel beside it (0: off, the default); the same
// chains and sums: the same bits. Returns the value before
int fitq_stripe(int on);
// P1432's form forced (form: 0 the rule's — the CTA's bulk-copy ring; FITQ_TEST_KO builds: 1 a ring a warp of 16-byte
// cp.async + the CTA's k rows into L2 16 ahead) — the same bits; st_info: the form's kernel at (code, M), no launch —
// o[0] registers, o[1] local (spill) bytes, o[2] dynamic shared memory, o[3] CTAs an SM alone, o[4] static shared memory
void fitq_test_st(int form);
void fitq_test_st_info(int code, int M, int* o);
// dk's GEMM config forced (pf: 0 the rule, 8 / 16 tiles a warp ahead) and its L2 prefetch distance (pfa: k rows, < 0
// the default 4) — the same bits
void fitq_test_dk(int pf, int pfa);
void fitq_test_cfg(int mtb, int mb, int lv);  // P1406's row tiles a CTA at most (0: 3) / CTAs an SM at 1 row tile
                                              // (0: rule) / the shared-memory weight ring (P1409; 0: off)
void fitq_test_ring(int slots);  // P1406's ring of split slots forced to `slots` (0: the rule) — the same bits
void fitq_test_ws(int ko, int pfa);  // P1411's gemm_wc knockouts (force 32): 1 no MMA, 2 the stream alone, 5 no consumers
                                     // and no A copies — timing only, wrong values; P1411's L2 prefetch depth (k rows
                                     // past the ring, 0 the default) — the same bits
// P1410's gemm8r_k forced (v: −1 the model's form, 0 the base, bits 1 / 2 P1427's pf8m / pf8s) and a knockout (ko,
// FITQ_TEST_KO builds: 1 no MMA, 2 no copies, 4 no epilogue — timing only, wrong values (4 also drops the MMAs, whose
// sums it leaves unread); 8 the phase cycles, right values) — the same bits but the knockouts
void fitq_test_r8(int v, int ko);
// P1444's cached calls forced (q: −1 the model's rule, 0 gemm8r_k, 1 gemm8q_k wherever it can) — the same bits; + 10 ·
// ko (FITQ_TEST_KO builds, timing only): gemm8q_k's knockout 1 (no MMA) / 2 (no copies past the first block)
void fitq_test_q8(int q);
void fitq_test_r8prof(unsigned long long* out);  // (FITQ_TEST_KO builds) ko 8's counters (8), then zeroed
void fitq_test_wt(int pieces, int vs);  // G3: gemm_wt's column pieces of a wide call (1) / its totals in shared memory from NJ vs (6, 7)
void fitq_test_wcs(int pb);  // P1421's blocks a gemm_wc launch at most (0: the rule, 2 · SMs); force 34: P1421 at any call
                             // of ≤ 40 rows it can cut — the same bits
// P1440: gemm8d's pieces forced to ct column tiles a CTA (8 / 4 / 2; 0 the rule; > 32 rows 8) — the same bits; force 40:
// any A8 call of ≤ 64 rows gemm8d takes by it, whatever FitqModel::a8d
void fitq_test_a8d(int ct);
int fitq_test_a8d_rule(int in, int out, int M);  // P1440's rule pick at a shape (tools/tune.py): CT + 10 · pre
void fitq_test_a8d_cfg(int pfa, int pre);  // P1440's L2 prefetch (0 all ahead, > 0 rolling) and operand pre-pass (0 / 1)
                                           // forced (−1: the rule) — the same bits

}  // namespace PLUS_NS
