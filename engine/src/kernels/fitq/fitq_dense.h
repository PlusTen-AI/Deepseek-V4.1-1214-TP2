// fitq_dense.h — the FITQ 2.0 dense linear library: y = x · Wᵀ for one rank's slice of a linear stored the FITQ 2.0 way
// (Mia-AiLab's NemoChonk-Flash FITQ2 3.5 pack, HF @382e7a98: streams U32 [K/16, N/16, W] input-major tiles, s_row F32
// [N], one fp32 unit a record, sign_in / out_signs bit records, Hadamard 128 in, 128 or 1 out). Codes fq3p5 / fq5 / fq6
// (the format policy: kernels/expert/fmt_fitq.cuh — the tile decode into mma.m16n8k16 fragments, shared with the expert
// kernels). Beside the EXL3 library (exl3_dense.h): the same call shapes (step kind, workspace per stream, ldy, bf16 /
// fp32 in and out), its own kernels; the EXL3 files are not touched (their bits: lib_check).
// Header + impl: a model's kernels/fitq/fitq.cu includes "kernels/fitq/fitq_impl.cuh" once and defines fitq_model()
// (its switches, from its patches / settings).
//
// FITQ 2.0 has no published spec or runtime (FORMAT.md 1.0 is public; Mia's runtime is private). The values are those
// of quant/m5f/kl/fitq2.py (verified against the pack's fitq_stats wmse to 7–8 digits); the FP32 orders are b12x's
// published SM121 FITQ 2.0 contracts (tpurtell/sparkinfer-glmrt @0089dced: gemm/trellis_linear/_fitq_decode.py A16,
// _fitq_a8_decode.py + tests/_reference/fitq2_a8_decode.py A8), not Mia's.
//
// Math (W = diag(σ_out) · H_out · W̃ · H_in · diag(σ_in), W̃[n, k] = (q[n, k] − c) · unit · s_row[n]; H = H128 / √128):
//   xh  = fp16( H128(fp32(x) · σ_in) · 2^-3.5 )  per 128-block of k — fmt_exl3.cuh rot128 with σ_in as fp16 ±1 (the
//         same bits as EXL3's xh of the same x and signs)
//   A16 (default): per 128-block b of k one fp32 MMA chain (mma.m16n8k16 f16 × f16 → f32; q − c exact in fp16) over
//         its 8 k16 tiles from +0: acc_b[n] = Σ xh[k] · (q[n, k] − c); per K1024 split s (blocks 8s … 8s + 7)
//         T_s = ((+0 + acc_8s) + acc_8s+1) + …; v = ((+0 + T_0) + T_1) + …
//   A8 (FitqModel::a8 = server.fitq_act "a8", or a8_pf "a8_prefill" for the prompt-chunk kind; lossy, off by default):
//         per (row, 128-block) of xh: amax = max(max |xh|, 1e-8),
//         a = rne(xh · fl(127 / amax)) (int8), s = fl(amax / 127); weights int8 = q (fq3p5) or q − 128 (q ^ 0x80: fq5,
//         fq6; centre c − 128); acc_b = Σ a · q8 exact in int32 (mma.m16n8k32 s8 × s8); T_s = fma chain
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
// at multiples of 128 (the Hadamard blocks); a rank's width need not be an even split (core/weights.h rng<k>).
// Requirements: in, out multiples of 128, in ≤ 16384; x 16-byte aligned, ldx % 4 == 0; y [M, ldy] (ldy 0 = out, else
// ≥ out and % 4 == 0), 16-byte aligned (fp32) / 8-byte (bf16); streams 16-byte aligned; M ≥ 0.
#pragma once
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {

// FITQ 2.0 codes (the manifest's "code"): value = 0x80 | 2·bits — never equal to an EXL3 width (K2 4 … 10), so an
// expert table may hold either (kernels/moe with_k2)
enum FitqCode : int { kFitqFq3p5 = 0x87, kFitqFq5 = 0x8A, kFitqFq6 = 0x8C };
int fitq_code(const char* name);  // "fq3p5" / "fq5" / "fq6" → its FitqCode; any other name → 0
int fitq_words(int code);         // uint32 words of one 16×16 tile: 28 / 40 / 48 (0: not a code)
float fitq_centre(int code);      // c: 21.0 / 114.5 / 120.0
// host: a signs record's bits (U32, 1.0 §5.5: element i = bit i % 32 of word i / 32) → fp16 ±1 (bit 1 → −1), elements
// [i0, i0 + n) (a rank's slice: i0 its first index)
void fitq_signs(const uint32_t* bits, int i0, int n, half* out);

// One rank's slice of a FITQ 2.0 linear (in = K, out = N; the record's rot_in is 128).
struct FitqLin {
  int in = 0, out = 0;                // this rank's input / output width (multiples of 128)
  int code = 0;                       // FitqCode
  int rot_out = 128;                  // 128, or 1 (the head: no output rotation, sout unused)
  float unit = 0.f;                   // the record's unit (an fp32 value)
  const uint32_t* streams = nullptr;  // [in/16][out/16][W] as stored (an output slice copied at load)
  const float* s_row = nullptr;       // [out] fp32
  const half* sin = nullptr;          // [in]  σ_in as fp16 ±1 (sign_in bits, 1.0 §5.5 LSB first: bit 1 → −1)
  const half* sout = nullptr;         // [out] σ_out as fp16 ±1 (out_signs bits); nullptr iff rot_out == 1
};

// The model's switches (read at every launch). a8 / a8_pf change the numbers (lossy, not patches): the model sets them
// from serve.toml server.fitq_act ("a16" default | "a8" | "a8_prefill", cfg.extra["fitq_act"]; its server/model.py
// FITQ_ACT lists the forms it has).
struct FitqModel {
  bool pdl = true;     // kernels launched as programmatic dependents (weights requested before griddepcontrol.wait)
  bool a8 = false;     // server.fitq_act "a8": every call A8 (above) instead of A16
  bool a8_pf = false;  // server.fitq_act "a8_prefill": the prompt-chunk calls (kind kExl3Prefill) A8, every other kind
                       // (verify / draft / decode) A16 — a row's bits then depend on its step kind too
  // off by default (the bits stay the decode kernel's): P1401 fitq_dk — A16 calls of 1 … 32 rows with a workspace and
  // ≤ 16384 outputs by fitq_impl.cuh fdk: the EXL3 P1313 / P1320 form (the rows rotated once by a programmatic-dependent
  // kernel, CTA = column block × K1024 split over 1 or 2 row tiles, the weight stream started before the wait with L2
  // prefetches k rows ahead, a finish kernel) or, for the small calls at ≤ 4 rows, the fused one-kernel form; the head
  // (more outputs) in dec_k's serial order at 2 … 16 rows and by the prefill GEMM above; fitq_linear_n (several calls
  // of one code as one launch of each) — the same chains: same bits
  bool dk = false;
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
};
bool fitq_linear_n(const FitqCall* c, int n, int kind, int M, cudaStream_t s, void* ws);
size_t fitq_ws_bytes_n(const FitqLin* const* w, int n, int M);

// Shared-memory opt-ins of every kernel; call once before any graph capture (calls do it lazily too)
void fitq_init();

// The A8 prompt decode cache (fitqp round 2; fitq_impl.cuh dk8_k / gemm8c_k): a device buffer of `bytes` (allocated
// here, at load: nothing later) into which an A8 prompt-chunk call of ≥ 2048 rows and K ≥ 3072 on stream s decodes its
// linear once (in · out bytes, the MMA fragments), reused by the next calls of that linear while it stays (the prefill
// lanes' calls of a layer); entries are appended in call order and all dropped when one does not fit. Same bits.
// bytes 0: none (the default). Size it ≥ the largest set of linears a lane segment calls.
void fitq_dcache_init(size_t bytes, cudaStream_t s);
void fitq_dcache_clear();  // (tests: forget every entry)

// ---- tests ---------------------------------------------------------------------------------------------------------
// xh [M, in] fp16 as every A16 path computes it; Q [in, out] fp16 = q − c as the kernels decode it (row k, column n);
// the A8 operand of x: a [M, in] int8 (natural k order), s [M][in/128] fp32, S [M] fp32 (the centre sum)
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
// no finish) — whatever FitqModel::dk (fitqd's 7 / 8 renumbered 15 / 16 at the merge with fitqp's 7 / 8)
void fitq_test_force(int kernel);
// dk's GEMM config forced (pf: 0 the rule, 8 / 16 tiles a warp ahead) and its L2 prefetch distance (pfa: k rows, < 0
// the default 4) — the same bits
void fitq_test_dk(int pf, int pfa);

}  // namespace PLUS_NS
