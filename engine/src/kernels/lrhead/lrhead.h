// lrhead.h — a draft head's shortlist (Mistral 5 Flash P3241 mtp_lrhead's selection, made common for any drafter whose
// candidates come from the top of a big head's logits): a rank-R factor A · (B · g) of the head scores this rank's
// vocabulary part (two kernels/linear calls, the caller's), lr_topsel keeps each row's top K of those scores, and the
// head's own values are computed for those columns only (the head's form: kernels/fitq fitq_rerank for a FITQ 2.0 head;
// Flash's NVFP4 lr_rerank stays in its model folder), every other logit −inf. The drafts' candidates are then the top
// of the shortlist — the same ones whenever the head's true top lies inside it (the values are the head's); the target
// verifies every draft, so the reply keeps its law. Nothing calls this by default (a model's patch).
#pragma once
#include "core/common.h"

namespace PLUS_NS {

// per row b < B of sc [B][n] fp32 (the factor's scores of this rank's vocabulary part), the K largest — idx[b][K]
// (local ids; ties at the K-th value taken by ascending id: deterministic, batch-invariant, one CTA a row) — and lh's row
// b (ld n) set to −inf. n ≤ 2^20, 1 ≤ K ≤ 1024, K ≤ n. (Flash's mtp_k.cu lr_topsel, the same kernel.)
void lr_topsel(const float* sc, int B, int n, int K, int* idx, float* lh, cudaStream_t s);
// the factor's states (a dump for tools/draft_lowrank.py --states): rows r < M of g [M][n] bf16 with r % grp ≥ r0 (e.g.
// a draft block's rows past its anchor) appended to ring [cap][n] at *cnt (atomic, rows past cap dropped) — graph-safe
void lr_rows_append(const bf16* g, int M, int n, int grp, int r0, bf16* ring, unsigned* cnt, int cap, cudaStream_t s);

}  // namespace PLUS_NS
