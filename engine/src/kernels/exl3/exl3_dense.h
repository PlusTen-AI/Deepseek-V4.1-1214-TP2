// exl3_dense.h — the EXL3 dense linear library: y = x · W for one rank's slice of a linear stored the exllamav3 way
// (trellis, suh, svh; mul1 codebook; integer K 4 … 8 bits a weight; activations bf16 / fp32: A16). Taken from the HY4
// engine's kernels/exl3 (its repo's branch HY4; it kept its own copy on common-1.5.1) with HY4's defaults as the
// library's defaults: every switch below on (HY4 patches P1300–P1312, numbers kept; docs/patches.tsv). Bits: equal to
// HY4's kernels at its defaults when taken; since then held to the library at the previous common tag on the same
// inputs (tests/test_exl3d.py, lib_check.py family exl3d).
// Header + impl: the model's kernels/exl3/exl3.cu includes "kernels/exl3/exl3_impl.cuh" once and defines exl3_model()
// (its switches, from its patches). The format's decode, MMA and rotations are kernels/expert/fmt_exl3.cuh (shared
// with the expert library: lane_frag, tile_vload / tile_words, rot128, finish_store).
//
// Math, per 128-block of k / of n (exllamav3; tools/ref/exl3_ref.py rotate_in / wprime / linear, Ergo's copy):
//   xh = fp16( H128(fp32(x) · fp32(suh)) · 0.088388347648 )
//   y  = H128( xh @ W' ) · 0.088388347648 · fp32(svh)          W' fp16 [in, out] decoded from the trellis in registers
// MMA mma.m16n8k16 f16 × f16 → f32; butterflies fp32, strides 1, 2, … 64 ascending. Output: fp32 y, bf16(y) (one
// rounding), or y_old + y (fp32 accumulate).
//
// Numerics by step kind (the caller's flag — never inferred from M; M only picks a kernel inside a kind):
//   kExl3Dec (decode ≤ 16 rows, mid 17 … 128, any M of a verify / draft step): the k tiles cut into S = exl3_split(in,
//     out) contiguous groups (shape only), one fp32 MMA chain a group over its k16 tiles ascending from +0, the groups
//     summed v = G0, v += G1, … in order, then the output transform. Every dec kernel (fused, partial + finish, w2,
//     mid, mid_fr, mid_tk, P1304's tiles, tiled, P1313's and P1324's turned-over MMA) runs that chain: a row's bits
//     never depend on M, the kernel or the other rows (batch invariant).
//   kExl3Prefill (prompt chunks): with a workspace, at any M, the prefill kernels — the wide shapes (in and out ≥ 3072,
//     Exl3Model::pf2: HY4 P1308; out ≥ 3072 at any in with Exl3Model::pf2a, P1402) under the prefill rule: per
//     output and 64-k piece one 4-MMA chain from +0, the pieces
//     summed in order in fp32 (deterministic, any chunk / row order gives the same row; not the dec bits); the other
//     shapes P1304's 64-row tiles (the dec chain, the dec bits). Without a workspace a call runs the dec chain.
//   kExl3Prefill8 / kExl3PrefillF8 (prompt chunks under a model's prefill_8bit setting "int8" / "fp8"; lossy, no engine
//     passes them by default): with a workspace, at any M, q8_pf.cuh — the operand per row and 128-block of k from the
//     fp32 rotation (no fp16 step) as int8 / e4m3 with one scale (+ the int8 zero-point sum), the weights' 8-bit form
//     decoded in registers, per output and block 4 mma.m16n8k32 from 0, the blocks folded in order in fp32
//     (fmt_exl3.cuh "8-bit forms", policies Q8I / Q8F) — a row's bits depend only on the row and the shape (batch
//     invariant), not the A16 bits. Without a workspace: the dec chain (as kExl3Prefill).
//     The operand may come from x's producer instead (exl3_linear_q8 over rows that exl3_operand8 or a model kernel
//     wrote: the same bytes and scales, so the same y; no operand pass in the call — e.g. a TP rank that makes a row
//     writes the next linear's operand and that is what travels, 17/32 of the bf16 row).
//
// Kernel ladder (docs/ladder.md) — Family: format linear  Format: EXL3 mul1, K 4–8, A16  Regimes: decode ≤16 | mid
// 17–128 | prefill >128 (long ctx: n/a)
//   - one entry per call kind (kind flag); decode: fused CTA = column block × k group × 16-row tile, rotation in the
//     prologue, weights streamed tile by tile (one vector load a tile, 8–24 tiles ahead), groups as fp32 partials in
//     the workspace + a PDL finish kernel (P1301 / P1303; no workspace: a thread-block cluster sums them on chip),
//     M ≤ 8 half the A fragments (H8), K 5 / 7 / 8 two tiles a warp load (P1307), K 7 / 8 small grids a whole group
//     in registers (P1302);
//   - mid (17 … 128): weights read from DRAM once across row tiles (P1309: K-split row-block kernel, P1304's 64-row
//     tiles, or the tiled 128-row kernel by shape and M; P1310 rotation in the prologue ≤ 32 rows; P1312 tiled
//     narrow outputs split by k group);
//   - P1313 (off by default; 1 … 64 rows of split shapes ≤ 8192 outputs, by its table): rows rotated once by a
//     programmatic-dependent kernel, CTA = column block × group over all row tiles, the weight stream started before
//     the wait with L2 bulk prefetches k rows ahead (DRAM never waits on registers or the rotation) (p1313_dk.cuh);
//     P1319 (off by default) the same kernels by another table (any split shape ≤ 16384 outputs, any group size);
//     P1320 (off by default) several linears of one bits as one launch of each (exl3_linear_n); P1324 (off by default)
//     its calls of 17 … 24 rows with the MMA turned over (weights the A operand, 8 rows the B: 3 MMAs instead of 4);
//   - 8-bit prefill kinds (q8_pf.cuh): P1314's CTA and warp shapes with mma.m16n8k32 s8 / e4m3 (2× the f16 rate on
//     GB10), k chunks of one 128-block, the next k32 step's tiles decoded under the current MMAs, the quantization in
//     row slabs under the GEMM; operand given (exl3_linear_q8): the GEMM alone, one launch;
//   - prefill: 64 × 128 / 128 × 128 tiles, 3-stage cp.async rings, rotation in row slabs under the GEMM (P1304 /
//     P1308); P1314 (off by default) P1304's chain in 128 × 128 CTAs of 128-row warps, 4 stages, cost-chosen slabs;
//     P1321 (off by default) the rotation ahead of one GEMM grid instead of slabs — P1304's kernel for P1304 / P1314's
//     shapes, P1308's for its own: a persistent rotation grid in row-block order counting finished 64-row blocks, the
//     GEMM a programmatic dependent whose CTAs wait for their rows' counts (p1321_pfa.cuh; x bf16, K 4 … 6, y fp32 /
//     bf16, ≥ 1600 rows or ≥ 1280 outputs) — the same chains, same bits; P1402 (off by default) P1308's prefill rule
//     at every shape of ≥ 3072 outputs (its kernel and chain — new bits for the shapes it adds: the prefill rule); P1403 (off by default)
//     exl3_linear_n at the prefill kind: the members as one rotation grid + one GEMM grid in P1321's ready mode (one
//     kernel for all: P1308's or P1304's), an operand given (Exl3Call::xh) not rotated (p1403_pfn.cuh) — same bits;
//   - PDL entry (Exl3Model::pdl: the weights requested before griddepcontrol.wait, x read / y written after it);
//   - same-input pairs as one launch + finish epilogues (P1305 / P1306 / P1311: exl3_linear2 …);
//   - graph-capturable: no host sync, no allocation, no global state written by a call (exl3_init() once before any
//     capture); side-stream safe: all scratch in the caller's ws (one per concurrent stream).
//
// TP slices: an input split (trellis rows, suh) is a pointer offset into the stored tensors (the in/16 tile rows of a
// k block are contiguous); an output split (trellis dim 1, svh) is not contiguous: copy it at load into its own
// [in/16, out_rank/16, 16·bits] buffer (several column ranges — e.g. q | k | v of a fused wqkv — gathered into one).
// Cuts at multiples of 128 (the Hadamard blocks).
// Requirements: in, out multiples of 128; in ≤ 12288 (exl3_split: a k group of ≤ 1536 at most 8 groups — a larger in
// stops at its first call with "no k split"); bits 4 … 8; x 16-byte aligned, ldx % 4 == 0; y [M, ldy] (ldy 0 = out);
// trellis 16-byte aligned; M ≤ 65535 · 16; y (and the row stride ldy) 16-byte aligned for fp32, 8-byte for bf16.
#pragma once
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {

// the step's kind: verify / draft / decode vs prompt chunk; kExl3Prefill8 / kExl3PrefillF8: a prompt chunk under the
// model's prefill_8bit setting "int8" / "fp8" (lossy: 8-bit weights and activations, fmt_exl3.cuh "8-bit forms" Q8I /
// Q8F; no engine passes them by default)
// kExl3PrefillF8U: the fp8 kind with DeepSeek's act_quant scale (Q8FU: a UE8M0 power-of-two scale a 32-block,
// model.py:27 fp8_block_size = 32 — the official precision of DeepSeek-V4.1's linears; that engine's prompt chunks
// under its prefill_8bit "fp8"; no other engine passes it)
enum Exl3Kind : int { kExl3Dec = 0, kExl3Prefill = 1, kExl3Prefill8 = 2, kExl3PrefillF8 = 3, kExl3PrefillF8U = 4 };
enum Exl3Cb : int { kExl3Mul1 = 2 };                     // exllamav3's codebook number (fmt_exl3.cuh exl3::kMul1)

// One rank's slice of an EXL3 linear (K = in, N = out in the usual GEMM names; bits = the trellis' K).
struct Exl3Lin {
  int in = 0, out = 0;                 // input / output width on this rank (multiples of 128)
  int bits = 0;                        // bits a weight: trellis [in/16, out/16, 16·bits] int16
  int cb = kExl3Mul1;                  // codebook (the checkpoint's `mul1` scalar present → mul1; the only one built)
  const uint16_t* trellis = nullptr;   // [in/16, out/16, 16·bits] as stored (an output slice copied, see above)
  const half* suh = nullptr;           // [in]  input signs
  const half* svh = nullptr;           // [out] output signs
};

// The model's switches (its patches; HY4's numbers and defaults). Every one keeps the bits but pf2 (prefill rule).
struct Exl3Model {
  bool pdl = true;       // P1300 exl3_pdl: fused / mid / finish launches as programmatic dependents
  bool nocl = true;      // P1301 exl3_nocl: M ≤ 16, S > 1, ws: group partials in ws + finish kernel (no cluster)
  bool deep = true;      // P1302 exl3_deep: K 7 / 8, M ≤ 8, ≤ 48 CTAs: a whole group in registers before the wait
  bool fin = true;       // P1303 exl3_fin: finish loads unrolled, dependents launched at once
  bool pf = true;        // P1304 exl3_pf: 64-row prefill / mid tiles, rotation slabs under the GEMM
  bool pair = true;      // P1305 exl3_pair: K 8, M ≤ 16: two matrices of one x as one launch (exl3_linear2)
  bool epi = true;       // P1306 exl3_epi: the next elementwise op in the finish (_silu / _round / _acc_bf16)
  bool w2 = true;        // P1307 exl3_w2: M ≤ 8, K 5 / 7 / 8: two tiles a warp load
  bool pf2 = true;       // P1308 exl3_pf2: prefill kind, in and out ≥ 3072: 64-k chains summed in fp32 (prefill rule)
  bool mid = true;       // P1309 exl3_mid: dec kind 17 … 128 rows: the mid kernels (weights once across row tiles)
  bool mid_fr = true;    // P1310 exl3_mid_fr: mid ≤ 32 rows, narrow outputs: rotation in the CTA prologue
  bool mid_pair = true;  // P1311 exl3_mid_pair: the pair / epilogue entries at 17 … 128 rows (one grid)
  bool mid_tk = true;    // P1312 exl3_mid_tk: narrow outputs (≤ 1536) at 33 … 128 rows: tiled kernel split by group
  // off by default (no engine but the one that turns them on takes them; the bits stay the dec chain's / P1304's)
  bool dk = false;       // P1313 exl3_dk: dec kind 1 … 64 rows, split shapes ≤ 8192 outputs (its table): p1313_dk.cuh
  bool pf3 = false;      // P1314 exl3_pf3: prefill kind ≥ 128 rows, P1304's shapes: 128 × 128 CTAs of 128-row warps
  bool dk2 = false;      // P1319 exl3_dk2: P1313's kernels at every split shape of ≤ 16384 outputs, any group size,
                         //   1 … 64 rows (DeepSeek-V4.1's measured table) — instead of P1313's table
  bool dkn = false;      // P1320 exl3_dkn: exl3_linear_n (up to 4 linears of one bits as one call through P1313's kernels)
  bool dkt = false;      // P1324 exl3_dkt: P1313's calls of 17 … 24 rows with the MMA turned over (a weight tile the A
                         //   operand, 8 rows the B operand: 3 MMAs a tile and k step instead of 4) — same bits
  bool pfa = false;      // P1321 exl3_pfa: prefill kind, the rotation ahead of one GEMM grid (ready counters in ws)
                         //   instead of row slabs — P1304's kernel (P1304 / P1314's shapes), P1308's (p1321_pfa.cuh)
  bool pf2a = false;     // P1402 exl3_pf2a: with pf2, P1308's prefill rule at every shape of ≥ 3072 outputs (any in)
                         //   — a shape's prefill rows change bits once (the prefill rule: G1 --pf gates it)
  bool pfn = false;      // P1403 exl3_pfn: exl3_linear_n at the prefill kind — one rotation grid, one GEMM grid for
                         //   the members, an operand given (Exl3Call::xh) rotated by nobody (p1403_pfn.cuh) — same bits
};
#define PLUS_EXL3_PFA 1   // (tests/bind: a base library without Exl3Model::pfa)
#define PLUS_EXL3_PF2A 1  // (tests/bind: a base library without Exl3Model::pf2a / pfn, Exl3Call::xh)
Exl3Model exl3_model();  // MODEL: kernels/exl3/exl3.cu (read at every launch: patch switches apply at once)

constexpr int kExl3Fused = 16;   // rows of one fused-kernel CTA
constexpr int kExl3MidRows = 128;  // dec kind: the mid kernels up to this M (above: 16-row fused CTAs, same bits)

// Groups S of a shape (1, 2, 3, 4, 6 or 8): the K split of the dec chain — part of the numerics, shape only
int exl3_split(int in, int out);
// Workspace bytes for any call of up to M rows on w, any kind (reserve per stream at load: the max over the stream's
// matrices at its largest M, whatever the switches; a call never allocates; the 8-bit kinds use M·in·(1 + 1/16) of the
// prefill kinds' M·in·2 (+ P1321's ready counters, ≤ 256 + M/16 bytes)). nullptr ws: the cluster kernel, dec bits.
size_t exl3_ws_bytes(const Exl3Lin& w, int M);
size_t exl3_ws_bytes2(const Exl3Lin& a, const Exl3Lin& b, int M);  // a pair call (exl3_linear2 …)

// ldy: y's row stride in elements — 0 = out (y contiguous [M, out]); else ≥ out, a multiple of 4: rows land at y + r·ldy,
// columns [out, ldy) of a row are not touched (e.g. a partial written into one half of [rows, 2 × 8192] all-reduce rows)
// y [M, out] fp32 = …
void exl3_linear(const Exl3Lin& w, int kind, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                 int ldy = 0);
void exl3_linear(const Exl3Lin& w, int kind, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                 int ldy = 0);
// y [M, out] bf16 = bf16(…)  (one rounding of the fp32 result)
void exl3_linear(const Exl3Lin& w, int kind, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws,
                 int ldy = 0);
void exl3_linear(const Exl3Lin& w, int kind, const float* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws,
                 int ldy = 0);
// y [M, out] fp32 += …  (y_new = y_old + v, one fp32 add: partial sums)
void exl3_linear_acc(const Exl3Lin& w, int kind, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                     int ldy = 0);
void exl3_linear_acc(const Exl3Lin& w, int kind, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                     int ldy = 0);

// Dec kind only (prefill kind: false). Same bits as the base calls named; false = not taken (switch off or shape
// outside), nothing launched — the caller runs the base calls. ws: exl3_ws_bytes2 (pairs) / exl3_ws_bytes.
//   exl3_linear2: ya = bf16(x @ a), yb = bf16(x @ b) — a and b on the same x, same in / bits / S (P1305 K 8 M ≤ 16;
//     P1311 any bits 17 … 128 rows of the mid shapes)
//   exl3_linear2_silu: act = bf16(silu(bf16(x @ gate)) · bf16(x @ up)) (gate.out == up.out; HY4's SwiGLU, no clamp)
//   exl3_linear_round: y = fp32(bf16(x @ w))
//   exl3_linear_acc_bf16: y += x @ w (fp32, stored), yb = bf16(y)
//   (ldy / ldya / ldyb: the outputs' row strides as exl3_linear's ldy; _acc_bf16: one stride for y and yb)
bool exl3_linear2(const Exl3Lin& a, const Exl3Lin& b, int kind, const bf16* x, int M, int ldx, bf16* ya, bf16* yb,
                  cudaStream_t s, void* ws, int ldya = 0, int ldyb = 0);
bool exl3_linear2_silu(const Exl3Lin& gate, const Exl3Lin& up, int kind, const bf16* x, int M, int ldx, bf16* act,
                       cudaStream_t s, void* ws, int ldy = 0);
bool exl3_linear_round(const Exl3Lin& w, int kind, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                       int ldy = 0);
bool exl3_linear_acc_bf16(const Exl3Lin& w, int kind, const bf16* x, int M, int ldx, float* y, bf16* yb,
                          cudaStream_t s, void* ws, int ldy = 0);

// P1320 exl3_dkn (dec kind, 1 … 64 rows): n ≤ 4 linears of the same bits, each on its own x (ldx) into its own y
// (ldy, 0 = out; bf16 out), as one rotation launch, one GEMM grid and one finish launch through P1313's kernels
// (p1313_dk.cuh run_n) — each y bitwise exl3_linear(*w, kExl3Dec, x, M, ldx, y, …, ldy) (the dec chain of its own
// shape: same groups, same sums). E.g. the 4 wo_a group slices of a rank, the shared expert's w1 and w3 on one x.
// false = not taken (switch off, prefill kind, no ws, a member outside P1313's shapes (S > 1, ≤ 16384 outputs) or of
// other bits): nothing launched, the caller runs the members' exl3_linear calls. ws: exl3_ws_bytes_n of the members at
// the call's M or more (0 when exl3_linear_n can never take them).
// P1403 exl3_pfn (prefill kind kExl3Prefill, any M): the members as one rotation grid (P1321's, the members' pieces
// in turn) and one GEMM grid (P1308's kernel when P1308 takes every member, P1304's when it takes none and the members
// fold alike) in P1321's ready mode — each y bitwise exl3_linear(*w, kExl3Prefill, x, M, ldx, y, …, ldy) under the
// same switches. A member with xh set has its operand given: xh [M, in] fp16 (row stride in), exl3_rotate's values of
// that member's x (x unused) — its rows are not rotated, its CTAs do not wait (xh is older than the call). false = not
// taken (switch off, no ws, K > 6, a member x not bf16 …): the caller runs the members' calls. ws: exl3_ws_bytes_pfn
// of the members that are rotated (an xh member needs none) at the call's M or more.
#define PLUS_EXL3_LINEAR_N 1  // (tests/bind: a base library without exl3_linear_n)
struct Exl3Call {
  const Exl3Lin* w;
  const bf16* x;
  int ldx;
  bf16* y;
  int ldy;
  const half* xh = nullptr;  // P1403 (prefill kind): the member's operand given, [M, in] rows (x unused)
};
bool exl3_linear_n(const Exl3Call* c, int n, int kind, int M, cudaStream_t s, void* ws);
size_t exl3_ws_bytes_n(const Exl3Lin* const* w, int n, int M);
size_t exl3_ws_bytes_pfn(const Exl3Lin* const* w, int n, int M);  // P1403: the rotated members' xh + counters

// Shared-memory opt-ins of every kernel; call once before any graph capture (calls do it lazily too)
void exl3_init();

// Tests: the operand xh [M, in] fp16 as every path computes it; W' [in, out] fp16 (how: 0 lane_frag, 1 state, 2 dq4 /
// dq2x2); the dec mid kernel forced (0 the shape / M table, 1 mid, 2 P1304's, 3 tiled, 4 P1312 — all the same bits);
// P1308's CTA rows forced (0 the rule, 64, 128 — the same bits)
void exl3_rotate(const Exl3Lin& w, const bf16* x, int M, int ldx, half* xh, cudaStream_t s);
void exl3_rotate(const Exl3Lin& w, const float* x, int M, int ldx, half* xh, cudaStream_t s);
void exl3_reconstruct(const Exl3Lin& w, half* wp, cudaStream_t s, int how = 0);
void exl3_test_force(int mid_variant, int pf2_rows);
// P1313's placement (tests; all the same bits): L2 prefetch k rows ahead; rot 0 its table, 1 / 2 every call of ≤ 64
// rows of its shapes, the standard / LITE register config at one row tile
void exl3_test_dk(int pfa, int rot);
// P1324 (tests; all the same bits): the GEMM form of P1313's calls of 17 … 24 rows forced (0 the switch, 1 the row-tile
// CTAs, 3 the turned-over MMA) and its register config (-1 the rule; 0 standard, 1 / 2 LITE at 5 / 6 CTAs an SM)
#define PLUS_EXL3_DK16 1  // (tests/bind: a base library without P1324)
void exl3_test_dk16(int form, int cfg);
// The 8-bit kinds (tests): the operand of kind kExl3Prefill8 / kExl3PrefillF8 as the call computes it — xq [M, in]
// bytes (int8 / e4m3, q8_slot order inside each 16-group), sz [in/128][M][2] fp32 {s, zs} (zs 0 for fp8; F8U: s holds
// the block's four 32-block UE8M0 bytes as a uint32, byte i = k 32i … 32i + 31); the row
// slab count forced (0 the estimate; every count the same bits)
void exl3_rotate8(const Exl3Lin& w, int kind, const bf16* x, int M, int ldx, uint8_t* xq, float* sz, cudaStream_t s);
void exl3_rotate8(const Exl3Lin& w, int kind, const float* x, int M, int ldx, uint8_t* xq, float* sz, cudaStream_t s);
void exl3_test_q8(int slabs);

// ---- the 8-bit kinds with the operand given (nothing calls these unless a model does: no engine by default) --------
#define PLUS_EXL3_Q8_READY 1  // (tests/bind: a base library without these entries)
// Rows layout: row m's [in] operand bytes (int8 / e4m3, q8_slot order) at xq + m·ldq, its in/128 blocks' {s, zs} (fp32
// pairs in block order; zs 0 for fp8) at sz + m·ldsz — ldq, ldsz in bytes; xq and ldq 16-byte aligned, sz and ldsz
// 8-byte (e.g. one buffer of rows [in + in/16]: sz = xq + in, ldsz = ldq).
// exl3_linear_q8: y = the kind's result from those rows — bitwise exl3_linear(w, kind, x, …) (with a workspace) when
// the rows are x's operand (exl3_rotate8's bytes and scales). No workspace, no operand pass: one GEMM launch.
void exl3_linear_q8(const Exl3Lin& w, int kind, const uint8_t* xq, long ldq, const float* sz, long ldsz, int M, bf16* y,
                    cudaStream_t s, int ldy = 0);
void exl3_linear_q8(const Exl3Lin& w, int kind, const uint8_t* xq, long ldq, const float* sz, long ldsz, int M, float* y,
                    cudaStream_t s, int ldy = 0);
// exl3_operand8: those rows from x, for columns [k0, k0 + nk) of w's input (multiples of 128): x [M][nk] (ldx; its
// column 0 is input column k0) → row m's bytes k0 … k0 + nk and blocks k0/128 … — a producer holding a column slice
// of the input (a TP rank's part of an activation) writes its part, every other byte of the rows untouched. pre: an
// elementwise op on x first (kExl3PreRelu2: bf16(relu(x)²), one rounding — the activation between two linears, not
// stored). The bytes and scales are exl3_rotate8's of the (pre-processed) x.
enum Exl3Pre : int { kExl3PreNone = 0, kExl3PreRelu2 = 1 };
void exl3_operand8(const Exl3Lin& w, int kind, const bf16* x, int M, int ldx, int k0, int nk, uint8_t* xq, long ldq,
                   float* sz, long ldsz, cudaStream_t s, int pre = kExl3PreNone);

}  // namespace PLUS_NS
