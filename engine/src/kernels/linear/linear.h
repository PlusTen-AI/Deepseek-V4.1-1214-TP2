// linear.h — y[M,N] = x[M,K] · Wᵀ. M ≤ 64 (decode): skinny GEMM, weights streamed once per call. 64 < M ≤ 8192
// (prefill): tiled tensor-core GEMM over the same packed weights (linear_prefill.cuh) whose every output is bitwise the
// decode kernel's (same MMA operands, chain and split order) — the switch at M = 64 changes no value. Patch P004
// gemm_tune (p004_gemm_tune.cuh) replaces the prefill tiles of split-1 shapes with faster ones, same bits. Patch P670
// lin_split_pf (p670_lin_parts.cuh) runs the K-split shapes the base prefill kernel does not take (split > 5, before: 64-row
// passes of the decode kernel) as one tiled launch whose split sums are folded in registers in split order, same bits.
// Formats: MXFP8 (W8A16: bf16 activations, weights dequantized exactly e4m3·2^(s−127), fp32 accumulate), bf16, and
// NVFP4 W4A16 (below).
// Note: a checkpoint layer labelled MXFP8 is W8A8 (activations MXFP8 too, docs/new-engine.md §1) — this W8A16 path
// widens it; a new engine runs such layers on a W8A8 format kernel (kernels/gemm) and keeps this one for bf16 weights
// (and the 12-bit copies), or for a weight-only (W8A16) label.
// Patch P013 lin_pack12 (p013_pack12.cuh): a bf16 Lin may also hold a lossless 12-bit copy (pack12 at upload) that the
// decode kernel reads instead (M ≤ 64, same MMA operands → same bits, 25 % fewer bytes); M > 64 reads the bf16 copy.
// Patches P771 lm12_only / P098 lin12_prefill (p098_lin12_prefill.cuh): a Lin uploaded with kPack12Only keeps only the
// 12-bit copy (no bf16 copy: L.w == nullptr) and every M reads it — M ≤ 64 the decode kernel, M > 64 a tiled prefill
// kernel that unpacks the same bf16 operands in registers (same MMAs, chains and split sums → every output bitwise the
// bf16 copy's). With P098 on, a Lin that has both copies also takes that prefill kernel at M > 64. That kernel takes
// K splits with fp32 outputs (summed through y); P775 lin12_split_pf adds those with bf16 outputs (before: 64-row passes
// of the decode kernel) and runs the fp32 ones the same way — the splits as CTAs of a cluster, summed through
// distributed shared memory in split order (same bits). P779 lin12_cl_sum: that sum at split 2 with every partner value
// read at once (same additions); P780 lin12_seq: 8 splits without a cluster — a CTA's warps chain the splits
// in turn, the running sum v = P0, v += P1, … kept beside them (same bits).
// P774 lin12_exc: at upload, a matrix whose 12-bit copy would carry more than 16·k / 1024 exceptions in a 16-row tile
// (0.1 % of its values) keeps the bf16 copy instead (kPack12Only → the bf16 copy alone, kPack12Both → no 12-bit copy):
// the decode kernel walks a tile's exceptions one by one, so such a copy is slower than the bf16 bytes (same bits).
// P791 lin_dec_w2 (default off): at M ≤ 32 a Lin of 3–4 K splits whose base grid is ≤ 32 four-warp CTAs runs on P114's
// decode kernel with two-warp CTAs (twice the CTAs streaming) — the same chains and split sums (same bits).
// P777 lin_dec_deep: the decode kernel on a 12-bit copy whose grid is at most one CTA an SM takes a 96 KB budget (more
// stages in flight) instead of 48 KB — scheduling only, same bits.
// INT8 weight-only copy (W8A16, a model setting, not a patch; int8_copy.cuh): a bf16 Lin uploaded with kInt8Both is also
// quantized at load on the GPU — per row, groups of 32 consecutive k: scale = fp16(amax / 127) (rn), q = clamp(rint(w /
// float(scale)), ±127) (half to even), amax 0 (or a scale that rounds to 0) → scale 0, q 0 — and the decode kernel reads
// that copy at M ≤ 64: per group an fp32 MMA chain of x·q from 0 (two k16 steps), then acc = fma(chain, float(scale),
// acc) over the groups in ascending k, K splits (fixed per shape) summed in order. kInt8Only keeps only the INT8 copy
// (L.w == nullptr). Which copy a call reads is its LinCopy argument: kInt8 the INT8 copy at every M, kBf16 the bf16
// values (bf16 copy, or its lossless 12-bit copy — same bits) at every M, kAuto (default) the INT8 copy when there is no
// bf16 one or at M ≤ 64, else the bf16 copy. An engine with two copies passes the copy of the step kind (decode-kind
// kInt8, prefill-kind kBf16), never kAuto: kAuto ties the copy to M. The INT8 copy at M > 64: a tiled GEMM
// (int8_prefill.cuh) whose every output row is bitwise the decode kernel's (same operands, group chains, scaled adds
// and split sums). K must be a multiple of 128.
// NVFP4 (W4A16: a checkpoint's W4A16_NVFP4 tensors through lin_upload / lin_load_nvfp4, or lin_make_nvfp4's copy of a
// bf16 matrix): every M — the decode kernel at M ≤ 64, above it the tiled kernels of linear_prefill.cuh (base) and
// p004_gemm_tune.cuh (P004 on) with the decode kernel's operands (e2m1 · e4m3 · 2^-8 exact in bf16), chains, split sums
// and one fp32 scale by g · 2^8 before the output rounding: every row bitwise the decode kernel's. Forms 1 / 2
// (lin_nvfp4_muse, Lin::nv_dec): the same kernels with muse-inference's operands bf16(fl(e2m1 · c)) and no scale.
// Several checkpoint tensors can be fused along N at upload (vLLM's local output order):
//   e.g. qkv = q_proj ‖ k_proj ‖ v_proj   ·  gate_up = gate_proj ‖ up_proj   (MODEL: the fusions this model uses)
// Contract (all kernels in this engine): deterministic and batch-invariant — a row's result never depends on M or on
// the other rows (fixed reduction order, no float atomics).
#pragma once
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"

namespace PLUS_NS {

constexpr int kMaxRows = 8192;   // M limit of lin_forward
constexpr int kDecodeRows = 64;  // M ≤ this: skinny decode kernel; above: tiled prefill GEMM (same per-row arithmetic)

struct Lin {
  int fmt = WMat::BF16;  // WMat::BF16 | WMat::MXFP8 | WMat::NVFP4 (lin_make_nvfp4 / lin_load_nvfp4 / lin_upload)
  int n = 0, k = 0;
  void* w = nullptr;      // device, kernel layout (owned); null for a 12-bit-only Lin (kPack12Only)
  uint8_t* s = nullptr;   // device scales, kernel layout (MXFP8)
  int npad = 0;           // n rounded up to the 64-row CTA tile (zero rows)
  int split = 1;          // K splits (fixed per shape at upload, summed in fixed order; never depends on M)
  float gs = 1.f;         // NVFP4: global scale · 2^8
  // NVFP4 weight decode form (lin_nvfp4_muse; default 0 = every other engine): 0 the exact operands e2m1 · e4m3 · 2^-8
  // and one fp32 scale by gs on the sums (vLLM / SGLang); 1 / 2 Meta muse-inference's CudaNVFP4Tensor 16-bit decode:
  // each weight w = bf16(fp32(e2m1 · c)) with c = fl(e4m3 · mscale) (1: a ModelOpt W4A16 without global_scale — the
  // per_tensor_scale multiply) or c = fl(e4m3 / mscale) (2: the IEEE quotient by the quantizer's global scale), the
  // sums not scaled
  int nv_dec = 0;
  float mscale = 0.f;
  // P013 lin_pack12 (bf16 only): 12-bit copy for the decode kernel, layout in p013_pack12.cuh; null when not built
  uint8_t* pk = nullptr;       // device: 768 B per (16-row tile, k32 block)
  uint8_t* pk_base = nullptr;  // device: per row exponent window base, npad bytes
  uint32_t* pk_xo = nullptr;   // device: per tile first exception [npad/16 + 1]
  uint32_t* pk_x = nullptr;    // device: exceptions (kb, lane, slot, exact high byte), sorted per tile
  int pk_nx = 0;               // exceptions in pk_x
  bool dec12 = false;          // the 12-bit copy is for decode only — M > 64 reads the bf16 copy (not P098); set at load
  // INT8 copy (kInt8Both / kInt8Only); null when not built. Per (16-row tile T, k32 block kb), as MXFP8: 512 B, lane (g,t)
  // at lane·16 = [row 16T+g, k 32kb+8t … +7 | row 16T+g+8, same k]; scales 32 B, fp16 of row 16T+g at 4g, of row
  // 16T+g+8 at 4g+2.
  uint8_t* q8 = nullptr;   // device: npad · k bytes
  uint8_t* q8s = nullptr;  // device: npad / 16 · k / 32 · 32 bytes
  int split8 = 1;          // K splits of the INT8 copy (from the shape, like split)
};

// second-copy modes of lin_upload / lin_make (bf16 only): no 12-bit copy · both copies (P013) · the 12-bit copy only (P771 /
// P098: the bf16 copy is never uploaded; every M reads the 12-bit one) · INT8 copy + bf16 copy (decode / prefill) · the
// INT8 copy only (every M)
enum : int { kPack12None = 0, kPack12Both = 1, kPack12Only = 2, kInt8Both = 3, kInt8Only = 4 };
// the copy a lin_forward call reads (a Lin with an INT8 copy): the INT8 copy · the bf16 values (bf16 or 12-bit copy) ·
// automatic (the INT8 copy at M ≤ 64 or when it is the only one, else bf16). A copy the Lin does not have fails.
enum class LinCopy : int { kAuto = 0, kBf16 = 1, kInt8 = 2 };
// Upload this rank's slices of `names` (weights; for MXFP8 the matching `<name>_scale` = `...weight_scale` is used),
// concatenated along N in the given order. pack12 (bf16 only): also build the P013 12-bit copy (checked bit-exact) or
// the INT8 copy (quantized per row, so fusions along N are unchanged). NVFP4 (a U8 `<name>` — modelopt's codes [n, k/2]
// — with `<name>_scale` F8_E4M3 [n, k/16] and `<name>_scale_2` F32): one global scale a Lin, so every fused part's
// `_scale_2` must be the same value (else it fails, naming the part; e.g. a checkpoint whose [q, k, v, gate] share
// one); K splits from the shape (lin_make's rule); pack12 must be kPack12None.
Lin lin_upload(const Weights& W, const std::vector<std::string>& names, int pack12 = kPack12None);
// Same from host row-major bytes: w [n,k] (e4m3 or bf16), s [n,k/32] ue8m0 (MXFP8). split 0 = chosen from the shape.
Lin lin_make(int fmt, int n, int k, const uint8_t* w, const uint8_t* s, int split = 0, int pack12 = kPack12None);
// Tests: the P013 copy unpacked on the device to bf16 [n, k] row-major (same unpacking as the decode kernel).
void lin_pack12_unpack(const Lin& L, bf16* out, cudaStream_t s);
#define PLUS_LIN_NVFP4_ALL_M 1  // NVFP4 Lins take every M (tests: a binding's guard; lib_check: the feature token)
// NVFP4 copy of a bf16 [n, k] matrix (quantized here; k % 256 == 0), e.g. for draft-only weights.
// split: the K splits (summed in fixed order in a cluster, as lin_make's) — 1 (default: as before), 0 = from the shape
// (lin_make's rule: a matrix of fewer than 32 64-row blocks gets more CTAs), or a count that divides k / 256.
Lin lin_make_nvfp4(int n, int k, const bf16* w, int split = 1);
// The same Lin from NVFP4 already quantized (modelopt's stored form: codes [n][k / 2], element 2j the low nibble of
// byte j; e4m3 scales [n][k / 16]; global scale g — w = e2m1 · e4m3 · g); host pointers. split as lin_make_nvfp4's (1:
// as before; 0 = from the shape).
Lin lin_load_nvfp4(int n, int k, const uint8_t* codes, const uint8_t* scales, float g, int split = 1);
// An NVFP4 Lin → muse-inference's 16-bit weight decode (Lin::nv_dec 1: c = e4m3 · scale; div: 2, c = e4m3 / scale):
// every kernel of the Lin (decode, base prefill, P004, P2924; a pair / parts call of NVFP4 Lins runs them one Lin at a
// time — P114 / P670 are bf16-only) then reads the same bf16 operands, so every row stays bitwise the decode kernel's.
// No copy (the kernels decode the stored codes and scales). scale in [2^-100, 2^100] (else it fails). Call after the
// load, before any forward; a Lin left in form 0 is unchanged.
#define PLUS_LIN_NV_MUSE 1
void lin_nvfp4_muse(Lin& L, float scale, bool div);
void lin_free(Lin& L);

// x [M, k] bf16 row-major, 16-byte aligned; M ≤ kMaxRows. No workspace or global state (split-K partials are reduced
// inside a thread-block cluster), so calls may run concurrently on any streams.
// c: the copy (LinCopy; a Lin without an INT8 copy reads its one copy whatever c, except kInt8 → fail).
void lin_forward(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s, LinCopy c = LinCopy::kAuto);  // y bf16 [M, n]
void lin_forward_f32(const Lin& L, const bf16* x, float* y, int M, cudaStream_t s,
                     LinCopy c = LinCopy::kAuto);  // y fp32 [M, n] (logits)
// lin_forward with a footprint for side streams (MODEL: Mistral 5 Nano P4879 inproj_side): a call of P013's 12-bit
// decode kernel (M ≤ 64, the 12-bit copy read) launched with its half-size chunks and a padded shared-memory request —
// at most two CTAs an SM, 30 KB left there for another stream's kernels (a routed-expert CTA) — instead of the 48 KB
// form's two CTAs that leave 12 KB; the same kernel, chains and split sums: every output bitwise lin_forward's. Any
// other call (M > 64, no 12-bit copy, an INT8 copy, P115's one-warp grids): lin_forward itself.
void lin_forward_side(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s);
#define PLUS_LIN_SIDE 1
// P776 lin12_add (the step assembly's switch): y = bf16(fp32(add) + x · Wᵀ) — one rounding, e.g. vLLM's addmm of a bf16
// partial — every output bitwise bf16(fadd(float(add), lin_forward_f32's output)), without the fp32 output written and
// read back: P098's kernel with the addend read in its store (split 1; a K split through P775's cluster). add [M, n]
// bf16 (may be y). lin_add_takes: a call it takes (M > 64, a 12-bit copy, split 1 or P775 on) — else the caller runs
// lin_forward_f32 and its own add; lin_forward_add fails on a call it does not take.
#define PLUS_LIN_ADD 1
bool lin_add_takes(const Lin& L, int M);
void lin_forward_add(const Lin& L, const bf16* x, const bf16* add, bf16* y, int M, cudaStream_t s);
// y [M, n] = bf16(fadd(float(bias[col]), x · Wᵀ)) — bias bf16 [n], one row for every output row: lin_forward_add's kernel
// with the addend's row stride 0 (a call lin_add_takes takes); bias == nullptr: lin_forward (bf16(v), any path). Every
// output bitwise bf16(fadd(lin_forward_f32's output, float(bias[col]))) — a bias-add pass without the fp32 output.
#define PLUS_LIN_BIAS 1
void lin_forward_bias(const Lin& L, const bf16* x, const bf16* bias, bf16* y, int M, cudaStream_t s);
// P778 lin12_glu (the step assembly's switch): y [M, n] = silu_mul(x · Gᵀ, x · Uᵀ) — the gate and up Lins of a SwiGLU
// (12-bit copies, same n, k and split; n a multiple of 64) in one launch of P098's kernel, 64 rows of each in a CTA,
// silu_mul's arithmetic in its store on the bf16-rounded rows (misc.cu k_silu_mul: out = bf16(bf16(x / (1 + e^-x)) ·
// u)): every output bitwise lin_forward(G), lin_forward(U), silu_mul — without the two bf16 outputs and the pass.
// lin_glu_takes: M > 64, both 12-bit, split 1 or P775 on; else the caller runs the three calls.
#define PLUS_LIN_GLU 1
bool lin_glu_takes(const Lin& G, const Lin& U, int M);
void lin_forward_glu(const Lin& G, const Lin& U, const bf16* x, bf16* y, int M, cudaStream_t s);
// P790 lin12_glu_dec (the step assembly's switch, default off): at M ≤ 32 the same y as lin_forward_glu — gate and up
// (same n, k, split and decode copy: both 12-bit or both bf16) as one launch of P114's decode kernel, each CTA half its
// warps on gate tiles, half on the same rows of up, silu_mul's arithmetic in its store on the bf16-rounded rows: every
// output bitwise lin_forward_parts(G, U) (P671) + silu_mul, without the two bf16 outputs and the pass (p790_lin_glu_dec.cuh).
// lin_glu_dec_takes: M ≤ 32 and those shapes; else the caller runs the three calls. lin_glu_dec_warps: tests (2 / 4 a CTA).
#define PLUS_LIN_GLU_DEC 1
bool lin_glu_dec_takes(const Lin& G, const Lin& U, int M);
void lin_forward_glu_dec(const Lin& G, const Lin& U, const bf16* x, bf16* y, int M, cudaStream_t s);
void lin_glu_dec_warps(int w);
// = lin_forward(…, LinCopy::kInt8): the INT8 copy at any M. M > 64 the tiled INT8 GEMM — every row's bits as at M ≤ 64.
void lin_forward_q8(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s);
void lin_forward_q8_f32(const Lin& L, const bf16* x, float* y, int M, cudaStream_t s);
// Meta muse-inference's nvfp4_mxfp8 (act_dtype mxfp8 — SM120 block-scaled FP8 MMA) on an NVFP4 Lin in form 2
// (lin_nvfp4_muse div): the activations → MXFP8 per row (e4m3, one ue8m0 a 32-k group: e = ceil(log2(fl(amax / 448)))
// in [−126, 127], element e4m3_rn_satfinite(x · 2^−e)), the weights converted to MXFP8 in the kernel per 32-k group —
// no copy (c = fl(e4m3 / mscale) a 16-block, e = ceil(log2(fl(fl(6 · max|c|) / 448))), w8 = e4m3_rn_satfinite(
// bf16(fp32(e2m1 · c)) · 2^−e)) — fp32 accumulate in a fixed order, y = bf16(acc) once (the weights carry the global
// scale). Any M ≥ 1; each row a function of its own x only (batch- and chunk-invariant).
#define PLUS_LIN_MX8 1
void lin_forward_mx8(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s);
// P114 lin_pair: two Lins on the same x (same K and split, e.g. P700's column halves) as one launch when the patch is
// on and the shapes allow (M ≤ 32, P772 lin_small64: ≤ 64; one wave); otherwise lin_forward_f32(A), then
// lin_forward_f32(B). Same bits.
void lin_forward_f32_pair(const Lin& A, const Lin& B, const bf16* x, float* ya, float* yb, int M, cudaStream_t s);

// P840 cert_head (kernels/cert): lin_forward_f32's own decode kernel (M ≤ 64; the bf16 values — the 12-bit copy or the
// bf16 one, as lin_forward_f32 reads them) on part of the matrix. _tiles: only the 16-row tiles tl[0 … *tcnt) (device;
// *tcnt ≤ max_tiles, both multiples of 4 — a list padded by repeating a tile), each tile's 16 rows written at their
// places in y [M, n], every value bitwise lin_forward_f32's there, nothing else written. _gated: the whole call, run only
// if *gate == gval (device, read when the kernel starts) — then bitwise lin_forward_f32. Both graph-capturable (the grid
// is fixed: max_tiles / 4 CTAs, the plain grid). lin_sel_takes: a call they take (a bf16 Lin, M ≤ 64, not P115's grids).
#define PLUS_LIN_SEL 1
bool lin_sel_takes(const Lin& L, int M);
void lin_forward_f32_tiles(const Lin& L, const bf16* x, float* y, int M, const int* tl, const int* tcnt, int max_tiles,
                           cudaStream_t s);
void lin_forward_f32_gated(const Lin& L, const bf16* x, float* y, int M, const int* gate, int gval, cudaStream_t s);

// Several Lins (same K and split; bf16 outputs y_i [M, n_i]) on inputs x_i, e.g. the same-input small projections:
// one launch where a variant covers the shape — P671 lin_parts (M ≤ 32: P114's kernel, each part its own x), P670
// lin_split_pf (M > 128, one x shared: the tiled K-split kernel) — else lin_forward for each. Same bits as the latter.
void lin_forward_parts(const Lin* const* Ls, const bf16* const* xs, bf16* const* ys, int n, int M, cudaStream_t s);

// Tests only: force the P004 gemm_tune tile (-1 = automatic, 0 = 128×128, 1 = 128×64, 2 = 128×64 with 5 stages: NVFP4
// only); applies while the patch is on.
void lin_p004_tile(int t);
// Tests only: force the P098 prefill tile (-1 = automatic, 0 = 128×128, 1 = 128×64).
void lin_p098_tile(int t);
// Tests only: P781 lin12_ws — timing knockouts (ko 1 no MMA, 2 no copies, 4 no store: built with PLUS_LIN_TEST_FORMS,
// tests/bind/linear_tf.cu), the raster group (gm 0: 8).
void lin_p781_test(int ko, int gm);
void lin_p781_force(bool on);  // tests: P781 takes the split-1 shapes its rule refuses (a partial last tile)
#define PLUS_LIN_API_P781 1
// Tests only: force the INT8 copy's prefill tile (-1 = automatic, 0 = 128×128, 1 = 128×64, 2 = 128×64 deep; split-1 shapes).
void lin_q8_tile(int t);
// Tests only: P114 / P115 warps a CTA (0 = automatic; 1, 2, 4 forced — same bits).
void lin_p114_warps(int w);
// Tests only: P2924 lin_mid (NVFP4, split 1, ≥ 2 tiles an SM, 17 … 256 rows: one wave of balanced CTAs — same bits).
// lin_mid_cands: its launch shapes for (L, M) as {NT, k32 blocks a stage, stages, CTAs an SM, row groups, column parts,
// warps a CTA, 1 if the rule's choice, the row groups' multiple of ⌈M / 64⌉ (P900 tune's pick 10 · it + CTAs an SM)};
// lin_mid_force: −1 = the rule's choice, ≥ 0 = that candidate (while the patch is
// on; any M ≥ 1). Tests only: P004's NVFP4 tile forced 2 = Small with 5 stages (lin_p004_tile).
#define PLUS_LIN_MID 1
std::vector<std::vector<int>> lin_mid_cands(const Lin& L, int M, bool f32);
void lin_mid_force(int c);

}  // namespace PLUS_NS
