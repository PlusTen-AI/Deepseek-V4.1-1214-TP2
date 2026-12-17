// glue.h — DeepSeek-V4.1's small step kernels (model.cc): the q_norm RMSNorm, the shared expert's clamped SwiGLU, the
// row views of a call (prefill lanes, bounded replay). Each output is one fixed chain of operations on its own row
// (one CTA a row where a row sums): deterministic and batch-invariant.
#pragma once
#include "core/common.h"
#include "kernels/attn/csa.h"
#include "kernels/idxsel/idxsel.h"

namespace PLUS_NS {
namespace glue {

// model.py RMSNorm (288-293): y = bf16(w · (x · rsqrt(mean(x²) + eps))) — x as fp32, w (bf16) as fp32, one rounding.
// The mean: each of 256 threads sums its dims j ≡ t (mod 256) ascending by fmaf from 0, the warp butterfly (xor 16 … 1),
// warp 0 over the 8 warp sums the same way; mean = sum / D (IEEE), rsqrt correctly rounded. rows M, width D (a
// multiple of 8); x / y row strides in elements (y may be x).
void rms_norm(const bf16* x, long ldx, const bf16* w, int M, int D, float eps, bf16* y, long ldy, cudaStream_t s);
// model.py Expert.forward without the routing weight (the shared expert, swiglu_limit 10): g, u bf16 (the w1 / w3
// outputs), as fp32: u = clamp(u, −10, 10), g = min(g, 10), a = bf16((g / (1 + expf(−g))) · u) — K1's silu form. [M][I]
// contiguous.
void swiglu_clamp(const bf16* g, const bf16* u, int M, int I, bf16* a, cudaStream_t s);
// a call's rows of ONE sequence: out[i] = rows[a + i] with r0 −= a (the kernels index this step's staged rows relative
// to the call's pointers) and wlo = max(wlo, lo) (lo < 0: unchanged — P4600's window floor of the layer); seq[0] =
// {slot, pos of row a, 0, n} (indexer.h IdxRun::seqs, B 1). Device in / out; n > 0.
void call_view(const CsaRow* rows, int a, int n, int lo, CsaRow* out, idxsel::Seq* seq, cudaStream_t s);
// the rows' positions and slots: pos[i] = rows[i].pos, slot[i] = rows[i].slot (the drafter's context rows, dspark.h
// ctx_dev). Device in / out.
void pos_slot(const CsaRow* rows, int n, int* pos, int* slot, cudaStream_t s);

}  // namespace glue
}  // namespace PLUS_NS
