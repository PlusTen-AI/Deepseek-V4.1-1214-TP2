// cert.h — P840 cert_head: a certified screen of a verify step's lm_head (exact — the step's sampled tokens are the full
// head's). The engine's head writes fp32 logit rows [R][n] (n: this rank's vocabulary part) that a sampler draws from
// with min_p > 0 (or greedily). Here the whole part is first scored by an INT8 copy of the head (kernels/linear's INT8
// format: per row groups of 32, fp16 scale, |q| ≤ 127 — 1.06 B a weight instead of the 12-bit copy's 1.5 or bf16's 2), each
// score with a rigorous error bound, and only the 16-row tiles that hold a token that can matter are computed by the
// head's own kernel (lin_forward_f32_tiles: every such value bitwise the full call's); every other logit is −inf.
//
// The bound (per vocabulary row v, input row x; W the head's bf16 row, Ŵ = q · float(scale) the INT8 copy's, both exact
// reals; y_v the full head's kernel output, ŷ_v the INT8 kernel's):
//   |y_v − ŷ_v| ≤ |y_v − x·W_v| + |x·(W_v − Ŵ_v)| + |x·Ŵ_v − ŷ_v|
//              ≤ γ·‖x‖·‖W_v‖ + ‖x‖·‖W_v − Ŵ_v‖ + γ·‖x‖·‖Ŵ_v‖ = ‖x‖ · c_v                          (Cauchy–Schwarz)
// with c_v = ‖W_v − Ŵ_v‖ + γ(‖W_v‖ + ‖Ŵ_v‖) computed at load in fp64 and stored rounded up, and γ = 2^-11 bounding each
// kernel's fp32 rounding relative to Σ|x_k w_k| ≤ ‖x‖‖w‖ (the head's chain: K / 16 MMA k16 steps (192 at K 3072) and
// the split sums; the INT8 chain: K / 32 groups of two k16 steps from 0, a fused scale-add each — at most ~16 rounding
// units an MMA step, 2^-11 ≥ 4× that at K ≤ 4096). ‖x‖ is computed in fp64 and rounded up; every comparison below is
// done with directed rounding (_ru / _rd) so the reals keep their order.
//   E_v = ‖x‖·c_v;  M = max_v (ŷ_v − E_v) over the whole vocabulary (every rank's part: the exchange) — a lower bound of
//   the full row's maximum m* (the maximising v has y_v ≥ ŷ_v − E_v);  L = M − w − δ;
//   v kept (its tile computed exactly) iff ŷ_v + E_v ≥ L; every other v has y_v ≤ ŷ_v + E_v < L ≤ m* − w − δ.
// w = the row's window (Spec::cert_w): T·ln(1 / min_p) for a draw at temperature T with min_p (the sampler's min_p
// keeps v iff its weight 2^((y − m*)·log2e / T) reaches min_p of the top's — kernels/sample sample.h — so a v with
// y_v < m* − w − δ is outside min_p's set, as −inf is; top-k / top-p are applied inside that set, so they see the same
// tokens and weights), 0 for a greedy row (argmax: every v with y_v < m* − δ is not it). δ = 2^-10 + 2^-12·(|M| + w)
// covers the sampler's own rounding (its weight's ex2 and products: ~2^-21 relative) many times over. Hence the
// truncated distribution of every row — its max, its kept set, every kept weight — is the full row's: the same draws, the
// same accept decisions, bitwise. A row the rule cannot serve (no window: penalties, grammar / strict masks, logprobs,
// logit_bias, min_p off with T > 0 — the caller passes w < 0), a non-finite bound, or more kept tiles than `cap`: the
// whole call falls back to the full head (lin_forward_f32_gated) — the same values as without the patch. A TP part with
// no kept tile (M from another part: every v of this part has ŷ_v + E_v < L) computes no tile — every value −inf.
#pragma once
#include "core/common.h"
#include "kernels/linear/linear.h"

namespace PLUS_NS {

struct CertHead {
  int n = 0, k = 0, cap = 0, rows = 0;  // vocabulary part, hidden, tile-list capacity (a multiple of 4), rows at most
  Lin q8;                    // the screen: the head's INT8 copy (kInt8Only)
  float* c = nullptr;        // [n] the bound's coefficient, rounded up
  int* tl = nullptr;         // [cap] the exact tiles (ascending, padded by repeating the last)
  int* st = nullptr;         // [8] 0 tiles (padded; 0 on fallback) · 1 fallback (1: the full head) · 2 kept tokens ·
                             //     3 kept tiles · 4 the reason of a fallback (1 window, 2 bound, 3 cap) · 5 rows
  uint32_t* bm = nullptr;    // [n / 16 / 32 + 1] the kept tiles' bitmap
  float* rm = nullptr;       // [rows][4] per row: max(ŷ − E) (this part), ‖x‖ (rounded up), 0, 0
  unsigned long long* acc = nullptr;  // [4] running totals (stats): calls, fallbacks, kept tokens, kept tiles
  size_t bytes = 0;          // device bytes held (the INT8 copy, c, the lists)
};

// Builds h from the head's bf16 rows w [n][k] (host, row-major — this rank's part): the INT8 copy, c (on the device, fp64).
// cap: tiles a call may compute exactly (more → the full head); rows: the most logit rows a call holds (≤ 64).
void cert_build(CertHead& h, const uint16_t* w, int n, int k, int cap, int rows);
void cert_free(CertHead& h);
// 1. the screen: y [R][n] = the INT8 copy's logits of x [R][k] (bf16), h.rm = each row's max(ŷ − E) over this part and
//    ‖x‖. (TP: exchange h.rm's rows — [R][4] fp32 a rank, 16 B a row — so every rank has every part's maxima.)
void cert_screen(const CertHead& h, const bf16* x, int R, float* y, cudaStream_t s);
// 2. the choice: rmall [R][W][4] (every part's h.rm rows, rank order; W 1: h.rm itself), win [R] (device: each row's
//    window, < 0: none) → every non-kept logit of y set to −inf, the kept tiles listed (or the fallback set).
void cert_pick(const CertHead& h, const float* rmall, int W, const float* win, int R, float* y, cudaStream_t s);
// 3. the exact values: the listed tiles by the head's kernel (head: the Lin the full call reads — lin_sel_takes), or —
//    on a fallback — the whole head. y then holds, for every row, the values the sampler sees as the full head's.
void cert_exact(const CertHead& h, const Lin& head, const bf16* x, int R, float* y, cudaStream_t s);
// Tests / stats: h.st copied to the host (synchronizes s).
void cert_stats(const CertHead& h, int* out8, cudaStream_t s);
// Stats: the running totals (h.acc: calls, fallbacks, kept tokens, kept tiles — added by every cert_pick) to the host
// (synchronizes s).
void cert_totals(const CertHead& h, unsigned long long* out4, cudaStream_t s);

}  // namespace PLUS_NS
