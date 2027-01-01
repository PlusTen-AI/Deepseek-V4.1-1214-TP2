// fitq_impl.cuh — FITQ 2.0 dense linear library (contract: fitq_dense.h). Header only: a model's kernels/fitq/fitq.cu
// includes this once and defines fitq_model(). The format: kernels/expert/fmt_fitq.cuh (+ fitq_codec.h); the rotation,
// butterflies and MMA wrappers are fmt_exl3.cuh's (the EXL3 library's own files are not touched).
//
// Kernels (one rule of sums for all: fitq_dense.h — per 128-block a chain from +0, per K1024 split their sum from +0,
// the splits' sum from +0; so every kernel gives a row the same bits):
//   rot_k    xh [M, in] fp16 = rot128(x, σ_in) — the prefill GEMM's A16 operand (a warp per row block)
//   quant_k  A8 operand: per row the rotation in registers (rot128's fp16 xh; FitqModel::a8_xr: rot128f's fp32 x_rot,
//            FORMAT.md §4), then a [M, in] int8,
//            s [M][in/128], S [M] (b12x's chain + butterfly order) — every A8 call's first launch
//   dec_k    M ≤ 64 (16-row CTAs): CTA = 128 output columns (8 warps × a 16-column tile) × one K1024 split (or, without
//            a workspace, all splits in turn) × 16 rows; the rows' operand for the split in shared memory as MMA
//            fragments (A16: rotated in the prologue; A8: copied from quant_k's rows); each warp streams its tiles
//            (8 in flight in registers, requested before griddepcontrol.wait), one 128-block chain at a time, T in
//            registers; one split a CTA → T to ws [S][M][out] and fin_k (a programmatic dependent) sums them in order;
//            else the epilogue in the CTA
//   gemm_k   M > 64: CTA = 128 rows × 128 columns (1 CTA an SM), all k: a stage = the rows' 128-block of the operand +
//            the column block's 64 tiles' words (cp.async; A16 2 stages, A8 3; ldmatrix; A8: the rows' block scales
//            beside them); warp w decodes its column tile's 8 tiles a block once for the 128 rows (8 row tiles), then
//            the block chains row-tile pair by pair (the chain set of 2 row tiles live, not 8) → T → total in
//            registers; epilogue through shared memory
//   fdk      FitqModel::dk (P1401): A16 calls of 1 … 16 rows — rot_n (the rows once into ws) → gemm_n (column block ×
//            split, weights before the wait + L2 prefetch, no shared memory) → fin_n; fitq_linear_n (members in one
//            launch of each); see its section; P1406 gemm_nf (the finish in the GEMM, the splits' T in an
//            L2-resident ring), P1408 gemm_cs (column-serial: every split in one CTA, no partials)
//   gemm_wc / gemm_wt  P1411 (FitqModel::dws): A16 calls of ≤ 56 rows in one wave over the whole k (no split partials) —
//            a producer warp's bulk copies into a shared-memory ring, consumer warps with the turned MMA; see its section
//   gemm8w_k the A8 prefill GEMM: gemm_k's tile and chains, warp-specialized (a producer warpgroup stages a ring of 3
//            blocks on mbarriers, the 8 consumer warps decode / multiply / scale without a CTA barrier in the loop)
//   gemm8d   P1440 (FitqModel::a8d): A8 calls of ≤ 64 rows in one kernel (or a set) — see its section
//   gemm8c_k gemm8w_k on the decode cache's fragments; gemm8r_k (P1410) persistent, warps of whole rows, the epilogue
//            in registers, the members of a prompt chunk in one launch (FitqModel::pf_res SMs left free); gemm8r_k<true>
//            (fitq_glu_n, P1412) a gate ‖ up pair with the SwiGLU in the epilogue
// Epilogue (one warp a row's 128 columns): v (A8: v = fma(−c8, S, v)), z = v · fl(s_row · unit), rot_out 128: H128 ·
// 2^-3.5 · σ_out; fp32 / bf16 / += store.
// Structure after the EXL3 library's fused kernel (exl3_impl.cuh: CTA = column block × group × 16 rows, A fragments in
// shared memory, the weight stream ahead of the PDL wait, partials + a PDL finish) and its prefill tiles (p1304_pf.cuh).
#include <algorithm>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/tune.h"
#include "kernels/expert/fmt_fitq.cuh"
#include "kernels/fitq/fitq_dense.h"
#include "kernels/latent/dev.cuh"

namespace PLUS_NS {
namespace {
using namespace fitq;

constexpr int kThreads = 256, kWarps = 8;
constexpr int kDecRows = 16, kDecMaxM = 64;  // decode kernel: rows a CTA; calls of ≤ 64 rows take it
constexpr int kPf = 8;                       // tiles a warp holds ahead (one 128-block)
constexpr int kGemmRows = 128;               // prefill GEMM: rows a CTA (8 row tiles a warp: a tile decoded once a 128 rows)
constexpr int kGemmGroup = 1024 / kGemmRows;  // prefill GEMM: row blocks a CTA group (1024 rows' operand in L2)
constexpr int kPS = 132;                     // fp32 epilogue row stride
int g_force = 0;                             // fitq_test_force

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }

int nsplit(int in) { return (in + 1023) / 1024; }
template <int CODE>
constexpr int tw() {
  return Code<CODE>::W;
}

struct Args {
  const uint32_t* t;  // streams
  const float* s_row;
  const half* sin;
  const half* sout;
  float unit, c8;     // c8: A8 centre term (0: none)
  int in, out, M, ldx, ldy, S, omode, rot;
  const void* x;      // the call's x (A16 dec: rotated in the prologue)
  void* y;
  const int8_t* a8;   // A8 operand [M][in]
  const float* s8;    // [M][in/128]
  const float* S8;    // [M]
  const half* xh;     // A16 GEMM operand [M][in]
  float* z;           // dec partials [S][M][out]
  const uint4* bf;    // A8 prompt: the linear's decoded fragments in the decode cache (gemm8c_k), else null
  // A8 prompt, an operand given packed by rows (fitq_linear_n's FitqOp8): row r at a8 + r · rb8 = [a: in bytes][s: in /
  // 128 fp32][S fp32]; 0: the separate arrays above (every other call)
  int rb8;
  // P1413 (fitq_linear_relu2c; gemm8r_k's bf16 store only): c, fl(1/c) of the clamped squared ReLU on the bf16 output
  // (0: none — every other call)
  float act_c, act_ci;
  // P1422 (omode kGluU: a decode-kind up projection's epilogue): the gate's fp32 outputs [M][ldy], y = bf16 SwiGLU
  const float* g2;
  // FitqModel::grp9 (gemm8w_k / gemm8c_k's tile order, set at their launch): a last row-block group of one block joins
  // the one before it (tgrp) — bit 0; bit 1: P1443 FitqModel::g16 (tgrp's groups of 16 row blocks)
  int g9 = 0;
  // P1444 (FitqModel::ch1, an A8 prompt-kind call): one fp32 chain over every K128 block from +0 (no K1024 splits),
  // v = +0 + that chain — every A8 kernel of the call alike (dec_k serial, gemm8w_k / gemm8c_k / gemm8r_k, gemm8q_k)
  int ch1 = 0;
  // FitqLin::kcut in the call (the forms that take it: fk_k, gemm_n / gemm_n2 + fin_n, dec_k's splits + fin_k,
  // gemm8r_k; every other one runs the call as cut_halves): the K1024 split the upper part starts at (0: no cut) —
  // the lower part's splits [0, cs) and the upper's [cs, S) each summed from +0 in order, each through the epilogue
  // (epi parts 1 / 2); A8: the operand's S8 [2][M] (each part's centre sum, quant_k's chains over its own blocks)
  int cs = 0;
};
// the row-block group of tile t (a prompt GEMM's 1-D order: groups of kGemmGroup row blocks, column blocks fastest
// inside a group — a group's operand rows in L2 while the column blocks stream the weights once a group): the group's
// first row block rb0, its row blocks gs, t's index in it wi. g9 (FitqModel::grp9): a call whose last group would
// hold one row block (nrb = 8 k + 1, e.g. 2,080 rows: 17) runs it in the group before (gs 9) — the weights streamed
// k times, not k + 1; the tiles and their operations are the same, only their order differs: same bits. g9 bit 0:
// FitqModel::grp9; bit 1: P1443 FitqModel::g16 — groups of 16 row blocks (the join the same at 16 k + 1)
__device__ __forceinline__ void tgrp(int t, int nrb, int ncb, int g9, int& rb0, int& gs, int& wi) {
  const int G = (g9 & 2) ? 2 * kGemmGroup : kGemmGroup;
  const int per = G * ncb, ng = nrb / G;
  const bool j = (g9 & 1) && ng >= 1 && nrb % G == 1;
  const int grp = j ? min(t / per, ng - 1) : t / per;
  rb0 = grp * G;
  gs = j && grp == ng - 1 ? G + 1 : min(G, nrb - rb0);
  wi = t - grp * per;
}
// P1412: the SwiGLU of a gate ‖ up pair's fp32 values, fl(fl(g / fl(1 + e^−g)) · u) (bf16 by the store's RN) — expf
// (libdevice; the engines build every .cu with one set of nvcc flags, no fast math) and IEEE division: Muse Glimmer's
// glue swiglu_f32 (muse's gate ‖ up epilogue) operation for operation
__device__ __forceinline__ float glu_f32(float g, float u) {
  return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
}
// P1413: the clamped squared ReLU of a bf16 output h (kernels/gemm/gemm_fmt.cuh gk::relu2c, verbatim — Mistral's fork
// mlp.py: c · tanh(h · ci) (tanhf = libdevice), max(0, ·) with NaN kept, squared; the caller rounds to bf16)
__device__ __forceinline__ float relu2c_f(float h, float c, float ci) {
  const float cl = __fmul_rn(c, tanhf(__fmul_rn(h, ci)));
  const float r = cl != cl ? cl : fmaxf(cl, 0.f);
  return __fmul_rn(r, r);
}
constexpr int kGluU = 3;  // (P1422) an epilogue mode past fmt_fitq.cuh's kF32 / kBF16 / kAcc
// (FitqLin::kcut) the upper K part's bf16 store: y = bf16(fl(y_old) + fl(bf16(v))) — y_old the lower part's bf16
// output, stored before by the same thread (the in-call cut) or by the call before (cut_halves)
constexpr int kAddB = 4;
__device__ __forceinline__ const uint8_t* a8_row(const Args& a, int r) {
  return reinterpret_cast<const uint8_t*>(a.a8) + size_t(r) * (a.rb8 ? a.rb8 : a.in);
}
__device__ __forceinline__ const float* s8_at(const Args& a, int r, int kb) {
  return a.rb8 ? reinterpret_cast<const float*>(a8_row(a, r) + a.in) + kb : a.s8 + size_t(r) * (a.in / 128) + kb;
}
__device__ __forceinline__ float S8_of(const Args& a, int r) {
  return a.rb8 ? *reinterpret_cast<const float*>(a8_row(a, r) + a.in + 4 * (a.in / 128)) : a.S8[r];
}

// the epilogue of one row's 128 columns (lane: 4 of them at col; columns past out — the last block of a rot_out 1
// linear whose out is not a multiple of 128 — stored by no lane: col and out multiples of 4 and 16)
// part (FitqLin::kcut, the in-call cut: Args::cs > 0): 0 the whole k (every call without a cut); 1 the lower K part
// (bf16 store; A8: its centre sum S8[row]); 2 the upper part (A8: S8[M + row]; the kAddB store onto part 1's bf16)
__device__ __forceinline__ void epi(const Args& a, float (&v)[4], int lane, int row, int col, int part = 0) {
  if (col >= a.out) return;  // (rot_out 128: never — out % 128 == 0, every lane stays for fwht128's shuffles)
  if (a.c8 != 0.f) {
    const float S = part == 2 ? a.S8[a.M + row] : S8_of(a, row);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmaf_rn(-a.c8, S, v[j]);
  }
  const size_t at = size_t(row) * a.ldy + col;
  if (part == 2 || a.omode == kAddB) {  // (finish_store<kF32>'s operations, then onto the lower part's bf16 values)
    const float4 s = *reinterpret_cast<const float4*>(a.s_row + col);
    v[0] = __fmul_rn(v[0], __fmul_rn(s.x, a.unit)), v[1] = __fmul_rn(v[1], __fmul_rn(s.y, a.unit));
    v[2] = __fmul_rn(v[2], __fmul_rn(s.z, a.unit)), v[3] = __fmul_rn(v[3], __fmul_rn(s.w, a.unit));
    if (a.rot) {
      fwht128(v, lane);
      float so[4];
      load4(a.sout + col, so);
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), so[j]);
    }
    float lo[4];
    load4(static_cast<const bf16*>(a.y) + at, lo);
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __fadd_rn(lo[j], __bfloat162float(__float2bfloat16_rn(v[j])));
    store4<kBF16>(o, a.y, at);
    return;
  }
  if (a.omode == kGluU) {  // (P1422, rot_out 128: finish_store<kF32>'s operations, then the SwiGLU with the gate's g)
    const float4 s = *reinterpret_cast<const float4*>(a.s_row + col);
    v[0] = __fmul_rn(v[0], __fmul_rn(s.x, a.unit)), v[1] = __fmul_rn(v[1], __fmul_rn(s.y, a.unit));
    v[2] = __fmul_rn(v[2], __fmul_rn(s.z, a.unit)), v[3] = __fmul_rn(v[3], __fmul_rn(s.w, a.unit));
    fwht128(v, lane);
    float so[4];
    load4(a.sout + col, so);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), so[j]);
    const float4 g = *reinterpret_cast<const float4*>(a.g2 + at);
    float o[4] = {glu_f32(g.x, v[0]), glu_f32(g.y, v[1]), glu_f32(g.z, v[2]), glu_f32(g.w, v[3])};
    store4<kBF16>(o, a.y, at);
    return;
  }
  if (a.omode == kF32) a.rot ? finish_store<kF32, true>(v, lane, a.s_row, a.unit, a.sout, col, a.y, at)
                             : finish_store<kF32, false>(v, lane, a.s_row, a.unit, a.sout, col, a.y, at);
  else if (a.omode == kBF16) a.rot ? finish_store<kBF16, true>(v, lane, a.s_row, a.unit, a.sout, col, a.y, at)
                                   : finish_store<kBF16, false>(v, lane, a.s_row, a.unit, a.sout, col, a.y, at);
  else a.rot ? finish_store<kAcc, true>(v, lane, a.s_row, a.unit, a.sout, col, a.y, at)
             : finish_store<kAcc, false>(v, lane, a.s_row, a.unit, a.sout, col, a.y, at);
}

template <class XT>
__global__ void __launch_bounds__(128) rot_k(const XT* x, int ldx, const half* sin, half* xh, int in, int M) {
  pdl_wait();
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
  if (blk * 128 >= in || row >= M) return;
  uint32_t h[2];
  exl3::rot128(x + size_t(row) * ldx, sin, blk * 128, lane, h);
  *reinterpret_cast<uint2*>(xh + size_t(row) * in + blk * 128 + 4 * lane) = make_uint2(h[0], h[1]);
}

// A8 operand of one row a CTA (4 warps; warp w: blocks w, w + 4, … and chains j ≡ w mod 4)
// (xr: FitqModel::a8_xr — the fp32 x_rot of FORMAT.md §4 (rot128f); else rot128's fp16 values xh, the form before it)
// cb (FitqLin::kcut / 128, 0: none — a multiple of 8): S of the blocks [0, cb) to S8[row], of [cb, in / 128) to
// S8[M + row] — each part's own 32 chains (block cb + j its chain j) and butterfly, as a call on that part alone
template <class XT>
__global__ void __launch_bounds__(128) quant_k(const XT* x, int ldx, const half* sin, int in, int M, int8_t* a8,
                                               float* s8, float* S8, bool xr, int cb = 0) {
  pdl_wait();
  __shared__ float ch[2][32];
  const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nkb = in / 128;
  float chain = 0.f, chain2 = 0.f;  // chain j = lane (warp w keeps j ≡ w mod 4); chain2: the upper part's (cb)
  for (int kb = warp; kb < nkb; kb += 4) {
    float v[4];
    if (xr) {
      rot128f(x + size_t(row) * ldx, sin, kb * 128, lane, v);
    } else {
      uint32_t h[2];
      exl3::rot128(x + size_t(row) * ldx, sin, kb * 128, lane, h);
      const float2 p = __half22float2(*reinterpret_cast<const half2*>(&h[0]));
      const float2 q = __half22float2(*reinterpret_cast<const half2*>(&h[1]));
      v[0] = p.x, v[1] = p.y, v[2] = q.x, v[3] = q.y;
    }
    float s;
    int sa;
    const uint32_t b = quant8(v, s, sa);
    *reinterpret_cast<uint32_t*>(a8 + size_t(row) * in + kb * 128 + 4 * lane) = b;
    if (lane == 0) s8[size_t(row) * nkb + kb] = s;
    if (cb > 0 && kb >= cb) {
      if (lane == ((kb - cb) & 31)) chain2 = __fmaf_rn(s, float(sa), chain2);
    } else if (lane == (kb & 31)) chain = __fmaf_rn(s, float(sa), chain);
  }
  if ((lane & 3) == warp) ch[0][lane] = chain, ch[1][lane] = chain2;  // (cb % 8 == 0: chain2's j ≡ w mod 4 too)
  __syncthreads();
  if (warp < (cb > 0 ? 2 : 1)) {
    float v = ch[warp][lane];
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) v = __fadd_rn(v, __shfl_xor_sync(~0u, v, m));
    if (lane == 0) S8[warp * M + row] = v;
  }
  pdl_launch();
}

// ---- decode kernel --------------------------------------------------------------------------------------------------
// shared: A fragments of the split, [k16 tile][32 lanes] uint4 (A16) or [k32 step][32 lanes] uint4 (A8) — ≤ 32 KB —,
// the rows' block scales (A8) [16][8], then the fp32 epilogue tile [16][kPS] (aliases the fragments)
constexpr int kDecSmem = 64 * 32 * 16 + 16 * 8 * 4;
template <int CODE, class XT, bool A8>
__global__ void __launch_bounds__(kThreads) dec_k(Args a) {
  extern __shared__ uint4 sm[];
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW;
  const bool serial = a.z == nullptr;  // no workspace: this CTA runs every split
  const int nb = serial ? blockIdx.x : int(blockIdx.x) / a.S, s0 = serial ? 0 : int(blockIdx.x) % a.S;
  const int s1 = serial ? a.S : s0 + 1, m0 = int(blockIdx.y) * kDecRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int R = min(kDecRows, a.M - m0), KT = a.in / 16;
  const size_t ks = size_t(a.out / 16) * tw<CODE>();
  // column tile nb·8 + w; past out/16 (the short last block of a rot_out 1 linear) the warp streams the last tile again
  // (the block's barriers and prologue stay uniform) and stores nothing
  const int nct = a.out / 16, ct = nb * 8 + warp;
  const bool live = ct < nct;
  const uint32_t* tp = a.t + size_t(live ? ct : nct - 1) * tw<CODE>();
  const FLane<CODE> L(A8 ? lane : a16_step(lane));
  float* sS = reinterpret_cast<float*>(sm + 64 * 32);
  float v0[4] = {0.f, 0.f, 0.f, 0.f}, v1[4] = {0.f, 0.f, 0.f, 0.f};  // Σ splits (n8 blocks 0 / 1)
  float C0[4] = {0.f, 0.f, 0.f, 0.f}, C1[4] = {0.f, 0.f, 0.f, 0.f};  // (P1444: the one chain across splits)
  bool waited = false;
  for (int s = s0; s < s1; ++s) {
    const int kt0 = s * 64, nt = min(64, KT - kt0);  // the split's k tiles (a multiple of 8)
    uint32_t buf[kPf][VW];
#pragma unroll
    for (int d = 0; d < kPf; ++d) FT::load(tp + size_t(kt0 + d) * ks, lane, buf[d]);
    if (!waited) pdl_wait(), waited = true;
    if (s != s0) __syncthreads();  // (serial: the previous split's fragments are dead)
    // prologue: the 16 rows' operand over the split
    uint32_t* A = reinterpret_cast<uint32_t*>(sm);
    if constexpr (!A8) {
      const int nbk = nt / 8;
      for (int u = warp; u < kDecRows * nbk; u += kWarps) {
        const int r = u / nbk, b = u % nbk, k0 = (kt0 / 8 + b) * 128;
        uint32_t h[2] = {0u, 0u};
        if (r < R) exl3::rot128(static_cast<const XT*>(a.x) + size_t(m0 + r) * a.ldx, a.sin, k0, lane, h);
        const int kl = b * 128 + 4 * lane, kt = kl >> 4, kk = kl & 15;
        const int ln = (r & 7) * 4 + ((kk & 7) >> 1), reg = (r >> 3) + 2 * (kk >> 3);
        A[(kt * 32 + ln) * 4 + reg] = h[0];
        A[(kt * 32 + ln + 1) * 4 + reg] = h[1];
      }
    } else {
      // (the operand's rows: op8's arrays, or a given operand packed by rows — Args::rb8, fitq_linear_n's FitqOp8 with
      // dec: a8_row / s8_at, the same words and scales at rb8 0)
      const int wpr = nt * 4;  // operand words a row in the split (16 bytes a k tile)
      for (int u = threadIdx.x; u < kDecRows * wpr; u += kThreads) {
        const int r = u / wpr, w = u % wpr, ks2 = w >> 3, o = w & 7;
        const uint32_t val = r < R ? reinterpret_cast<const uint32_t*>(a8_row(a, m0 + r) + kt0 * 16)[w] : 0u;
        A[(ks2 * 32 + (r & 7) * 4 + (o & 3)) * 4 + (r >> 3) + 2 * (o >> 2)] = val;
      }
      for (int u = threadIdx.x; u < kDecRows * 8; u += kThreads) {
        const int r = u >> 3, b = u & 7;
        sS[u] = (r < R && b < nt / 8) ? *s8_at(a, m0 + r, kt0 / 8 + b) : 0.f;
      }
    }
    __syncthreads();
    float T0[4] = {0.f, 0.f, 0.f, 0.f}, T1[4] = {0.f, 0.f, 0.f, 0.f};
    if (A8 && a.ch1) {  // (P1444: the one chain goes on from the split before — serial: every split in this CTA)
#pragma unroll
      for (int j = 0; j < 4; ++j) T0[j] = C0[j], T1[j] = C1[j];
    }
#pragma unroll 1
    for (int i0 = 0; i0 < nt; i0 += kPf) {
      if constexpr (!A8) {
        float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < kPf; ++d) {
          uint32_t b0[2], b1[2];
          FT::frag16(buf[d], L, lane, b0, b1);
          if (i0 + kPf + d < nt) FT::load(tp + size_t(kt0 + i0 + kPf + d) * ks, lane, buf[d]);
          const uint4 av = sm[(i0 + d) * 32 + lane];
          const uint32_t af[4] = {av.x, av.y, av.z, av.w};
          exl3::mma(c0, af, b0);
          exl3::mma(c1, af, b1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) T0[j] = __fadd_rn(T0[j], c0[j]), T1[j] = __fadd_rn(T1[j], c1[j]);
      } else {
        int c0[4], c1[4];
#pragma unroll
        for (int d = 0; d < kPf; d += 2) {
          uint32_t e0, e1, f0, f1;
          FT::frag8(buf[d], L, e0, e1);
          FT::frag8(buf[d + 1], L, f0, f1);
          if (i0 + kPf + d < nt) {
            FT::load(tp + size_t(kt0 + i0 + kPf + d) * ks, lane, buf[d]);
            FT::load(tp + size_t(kt0 + i0 + kPf + d + 1) * ks, lane, buf[d + 1]);
          }
          const uint4 av = sm[((i0 + d) / 2) * 32 + lane];
          const uint32_t af[4] = {av.x, av.y, av.z, av.w}, bb0[2] = {e0, f0}, bb1[2] = {e1, f1};
          if (d == 0) exl3::mma8_0(c0, af, bb0), exl3::mma8_0(c1, af, bb1);
          else exl3::mma8(c0, af, bb0), exl3::mma8(c1, af, bb1);
        }
        const int b = i0 / 8;
        const float sg = sS[g * 8 + b], sg8 = sS[(g + 8) * 8 + b];
        T0[0] = __fmaf_rn(float(c0[0]), sg, T0[0]), T0[1] = __fmaf_rn(float(c0[1]), sg, T0[1]);
        T0[2] = __fmaf_rn(float(c0[2]), sg8, T0[2]), T0[3] = __fmaf_rn(float(c0[3]), sg8, T0[3]);
        T1[0] = __fmaf_rn(float(c1[0]), sg, T1[0]), T1[1] = __fmaf_rn(float(c1[1]), sg, T1[1]);
        T1[2] = __fmaf_rn(float(c1[2]), sg8, T1[2]), T1[3] = __fmaf_rn(float(c1[3]), sg8, T1[3]);
      }
    }
    if (A8 && a.ch1 && s + 1 < s1) {  // (P1444: carried on; v = +0 + the chain after the last split)
#pragma unroll
      for (int j = 0; j < 4; ++j) C0[j] = T0[j], C1[j] = T1[j];
      continue;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v0[j] = __fadd_rn(v0[j], T0[j]), v1[j] = __fadd_rn(v1[j], T1[j]);
  }
  pdl_launch();
  const int c = nb * 128 + warp * 16 + 2 * t4;
  if (!serial && a.S > 1) {  // this split's T straight from the fragments
    float* Z = a.z + (size_t(s0) * a.M + m0) * a.out + c;
    if (!live) return;
    if (g < R) {
      *reinterpret_cast<float2*>(Z + size_t(g) * a.out) = make_float2(v0[0], v0[1]);
      *reinterpret_cast<float2*>(Z + size_t(g) * a.out + 8) = make_float2(v1[0], v1[1]);
    }
    if (g + 8 < R) {
      *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out) = make_float2(v0[2], v0[3]);
      *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out + 8) = make_float2(v1[2], v1[3]);
    }
    return;
  }
  __syncthreads();
  float* P = reinterpret_cast<float*>(sm);
  {
    const int cc = warp * 16 + 2 * t4;
    *reinterpret_cast<float2*>(P + g * kPS + cc) = make_float2(v0[0], v0[1]);
    *reinterpret_cast<float2*>(P + (g + 8) * kPS + cc) = make_float2(v0[2], v0[3]);
    *reinterpret_cast<float2*>(P + g * kPS + cc + 8) = make_float2(v1[0], v1[1]);
    *reinterpret_cast<float2*>(P + (g + 8) * kPS + cc + 8) = make_float2(v1[2], v1[3]);
  }
  __syncthreads();
  for (int r = warp; r < R; r += kWarps) {
    const float4 q = *reinterpret_cast<const float4*>(P + r * kPS + 4 * lane);
    float v[4] = {q.x, q.y, q.z, q.w};
    epi(a, v, lane, m0 + r, nb * 128 + 4 * lane);
  }
}

// a row's 4 columns of the splits' T (z: split 0's, the splits gs apart) summed from +0 in order, then the epilogue;
// Args::cs: the splits [0, cs) through epi part 1, then [cs, S) through part 2 (the same thread: its store read back)
template <bool CG>
__device__ __forceinline__ void fin_sum(const Args& a, const float* z, size_t gs, int lane, int row, int col) {
  const int s1 = a.cs > 0 ? a.cs : a.S;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < s1; ++s) {
    const float4 p = CG ? __ldcg(reinterpret_cast<const float4*>(z + s * gs)) : *reinterpret_cast<const float4*>(z + s * gs);
    v[0] = __fadd_rn(v[0], p.x), v[1] = __fadd_rn(v[1], p.y), v[2] = __fadd_rn(v[2], p.z), v[3] = __fadd_rn(v[3], p.w);
  }
  if (a.cs <= 0) return epi(a, v, lane, row, col);
  epi(a, v, lane, row, col, 1);
  float u[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = s1; s < a.S; ++s) {
    const float4 p = CG ? __ldcg(reinterpret_cast<const float4*>(z + s * gs)) : *reinterpret_cast<const float4*>(z + s * gs);
    u[0] = __fadd_rn(u[0], p.x), u[1] = __fadd_rn(u[1], p.y), u[2] = __fadd_rn(u[2], p.z), u[3] = __fadd_rn(u[3], p.w);
  }
  epi(a, u, lane, row, col, 2);
}

// the splits' T (z [S][M][out]) summed in order from +0, then the epilogue — a warp a row's 128 columns
__global__ void __launch_bounds__(128) fin_k(Args a) {
  pdl_wait();
  const int row = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, col = blockIdx.x * 128 + 4 * lane;
  if (row >= a.M || col >= a.out) return;  // (col: a rot_out 1 linear's short last block — no shuffles there)
  fin_sum<false>(a, a.z + size_t(row) * a.out + col, size_t(a.M) * a.out, lane, row, col);
}

// ---- prefill GEMM ---------------------------------------------------------------------------------------------------
// CTA = 128 rows × 128 columns, 8 warps, warp w = column tile w over all 128 rows (8 row tiles): each tile decoded once a
// 128 rows (EXL3 P1314's placement; the 64-row CTA decoded it once a 64). A stage = one 128-block of k: the rows' operand
// (A16 256 B / A8 128 B a row; 16-B piece p of row r at r · BB + (p ^ (r & 7)) · 16: ldmatrix without bank conflicts) and
// the column block's 64 tiles' words [8 k tiles][8 column tiles][W] (cp.async; the first stages' words requested before
// the PDL wait); A8: the rows' block scales beside them. ST stages (A16 2, A8 3), one barrier a block.
// Registers: the A16 contract keeps three fp32 sets (the block's chain, the split's T, the total) — at 128 rows × 16
// columns a warp, 3 × 64. So a block runs row-tile pair by pair: the warp decodes its 8 tiles' fragments once (A16 32
// registers, A8 16), then each pair of row tiles runs its block chains over the 8 k tiles (16 registers: 4 chains in
// flight a warp — 2 left the MMA pipe idle, measured) and adds them to T — each chain the same MMAs in the same order as
// the 64-row CTA's (same bits); T and the total 64 registers each. (Measured and not kept: the stage filled in two
// halves of 64 rows with a barrier each — the copies ran better, the GEMM worse.)
template <int CODE, bool A8>
struct GLay {
  static constexpr int BB = A8 ? 128 : 256;               // operand bytes of a row's block
  static constexpr int A_ST = kGemmRows * BB;              // 32 / 16 KB
  static constexpr int W_ST = 64 * Code<CODE>::W * 4;      // the block's 64 tiles' words: 7 / 10 / 12 KB
  static constexpr int STAGE = A_ST + W_ST;
  static constexpr int SS = A8 ? 3 * kGemmRows * 4 : 0;   // (static: the A8 scales of 3 stages)
  static constexpr int ST = 3 * STAGE + SS <= kSmemBlock ? 3 : 2;
  static constexpr int EPI = kGemmRows * kPS * 4;          // fp32 epilogue tile [128][kPS] (aliases the stages)
  static constexpr int SMEM = ST * STAGE > EPI ? ST * STAGE : EPI;
  static_assert(SMEM + SS <= kSmemBlock, "smem");
};
__device__ __forceinline__ void cp16(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}
// d = A · B + (+0): a block chain's first MMA (the same as d = +0, then exl3::mma)
__device__ __forceinline__ void mma0(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.f));
}

// VAR (tests only, fitq_test_force 3 … 5; A16): 1 no decode (constant fragments), 2 no MMA (the decode kept alive by an
// xor into T), 3 neither — the time split of the kernel's parts; 0 = the kernel
template <int CODE, bool A8, int VAR = 0>
__global__ void __launch_bounds__(kThreads, 1) gemm_k(Args a) {
  using Ly = GLay<CODE, A8>;
  using FT = FTile<CODE>;
  constexpr int MI = kGemmRows / 16, W = Code<CODE>::W, ST = Ly::ST, BB = Ly::BB, NP = BB / 16;
  extern __shared__ uint4 sm[];
  unsigned char* smb = reinterpret_cast<unsigned char*>(sm);
  __shared__ float sS[A8 ? ST * kGemmRows : 1];  // A8: the rows' scale of the staged blocks
  // CTA order (1-D grid): groups of kGemmGroup row blocks, column blocks fastest inside a group — a group's operand rows
  // stay in L2 while the weights stream once a group (row blocks fastest re-read the whole operand from DRAM for every
  // column block)
  const int ncb = cdiv(a.out, 128), nrb = cdiv(a.M, kGemmRows);
  int rb0, gs, wi;
  tgrp(int(blockIdx.x), nrb, ncb, a.g9, rb0, gs, wi);  // (FitqModel::grp9, g16)
  const int nb = wi / gs, m0 = (rb0 + wi % gs) * kGemmRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nkb = a.in / 128;
  const int ntl = min(8, a.out / 16 - nb * 8);    // the block's column tiles (8; fewer in a rot_out 1 short last block)
  const size_t ks = size_t(a.out / 16) * W;       // words of a k tile (all column tiles)
  const uint32_t* tb = a.t + size_t(nb) * 8 * W;  // the column block's 8 tiles of k tile 0 (contiguous)
  const uint8_t* src = A8 ? reinterpret_cast<const uint8_t*>(a.a8) : reinterpret_cast<const uint8_t*>(a.xh);
  const size_t ldb = size_t(a.in) * (A8 ? 1 : 2);  // operand row bytes
  auto words = [&](int kb, int sl) {                // block kb's 8 k tiles × 8 column tiles (8 · W words a k tile)
    uint32_t* sw = reinterpret_cast<uint32_t*>(smb + sl * Ly::STAGE + Ly::A_ST);
    for (int u = threadIdx.x; u < 16 * W; u += kThreads) {
      const int kk = u / (2 * W), p = u % (2 * W);
      const bool ok = p * 4 / W < ntl;  // (tiles past out: zeros, decoded, never stored)
      cp16(sw + kk * 8 * W + p * 4, ok ? tb + size_t(kb * 8 + kk) * ks + p * 4 : tb, ok);
    }
  };
  auto rows = [&](int kb, int sl) {  // the rows' block kb (rows past M: zeros, computed, dropped)
    unsigned char* s = smb + sl * Ly::STAGE;
#pragma unroll
    for (int j = 0; j < kGemmRows * NP / kThreads; ++j) {
      const int u = int(threadIdx.x) + j * kThreads, r = u / NP, p = u % NP;
      const bool ok = m0 + r < a.M;
      cp16(s + r * BB + ((p ^ (r & 7)) << 4), src + size_t(ok ? m0 + r : 0) * ldb + size_t(kb) * BB + p * 16, ok);
    }
    if constexpr (A8)  // (read after the barrier that publishes the stage)
      if (threadIdx.x < kGemmRows)
        sS[sl * kGemmRows + threadIdx.x] = m0 + int(threadIdx.x) < a.M ? a.s8[size_t(m0 + threadIdx.x) * nkb + kb] : 0.f;
  };
  const FLane<CODE> L(A8 ? lane : a16_step(lane));
#pragma unroll
  for (int s = 0; s < ST - 1; ++s)
    if (s < nkb) words(s, s);
  pdl_wait();
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < nkb) rows(s, s);
    cp_commit();
  }
  float tot[MI][2][4] = {}, T[MI][2][4] = {};
#pragma unroll 1
  for (int kb = 0; kb < nkb; ++kb) {
    cp_wait<ST - 2>();
    __syncthreads();  // block kb visible to all; every warp is done with the stage block kb − 1 used
    if (kb + ST - 1 < nkb) words(kb + ST - 1, (kb + ST - 1) % ST), rows(kb + ST - 1, (kb + ST - 1) % ST);
    cp_commit();
    const int sl = kb % ST;
    const unsigned char* S0 = smb + sl * Ly::STAGE;
    const uint32_t* tw = reinterpret_cast<const uint32_t*>(S0 + Ly::A_ST) + warp * W;  // tile (k tile d) at d · 8 · W
    if constexpr (!A8) {
      uint32_t B[8][4];  // k tile d: b0 (columns 0–7), b1 (8–15)
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        if constexpr (VAR == 1 || VAR == 3) {
          B[d][0] = 0x3c003c00u ^ uint32_t(lane), B[d][1] = B[d][2] = 0x3c003c00u, B[d][3] = 0x3c003c00u ^ uint32_t(kb);
        } else {
          uint32_t b0[2], b1[2];
          FT::frag16s(tw + d * 8 * W, L, lane, b0, b1);
          B[d][0] = b0[0], B[d][1] = b0[1], B[d][2] = b1[0], B[d][3] = b1[1];
        }
      }
      if constexpr (VAR >= 2) {
        uint32_t x = 0u;
#pragma unroll
        for (int d = 0; d < 8; ++d) x ^= B[d][0] ^ B[d][1] ^ B[d][2] ^ B[d][3];
        T[0][0][0] = __uint_as_float(__float_as_uint(T[0][0][0]) ^ x);
      } else {
#pragma unroll
        for (int mp = 0; mp < MI / 2; ++mp) {  // row tiles 2 mp, 2 mp + 1: their block chains, then T += chain
          float c[2][2][4];
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            const uint32_t b0[2] = {B[d][0], B[d][1]}, b1[2] = {B[d][2], B[d][3]};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const int r = (2 * mp + i) * 16 + (lane & 15), ch = 2 * d + (lane >> 4);
              uint32_t af[4];
              ldsm4(af, S0 + r * 256 + ((ch ^ (r & 7)) << 4));
              if (d == 0) mma0(c[i][0], af, b0), mma0(c[i][1], af, b1);
              else exl3::mma(c[i][0], af, b0), exl3::mma(c[i][1], af, b1);
            }
          }
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
              for (int j = 0; j < 4; ++j) T[2 * mp + i][h][j] = __fadd_rn(T[2 * mp + i][h][j], c[i][h][j]);
        }
      }
    } else {
      uint32_t B[4][4];  // k32 step s: tile 2s | 2s + 1 of output g, then of output g + 8
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        FT::frag8s(tw + 2 * s * 8 * W, L, B[s][0], B[s][2]);
        FT::frag8s(tw + (2 * s + 1) * 8 * W, L, B[s][1], B[s][3]);
      }
#pragma unroll
      for (int mp = 0; mp < MI / 2; ++mp) {
        int c[2][2][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t b0[2] = {B[s][0], B[s][1]}, b1[2] = {B[s][2], B[s][3]};
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = (2 * mp + i) * 16 + (lane & 15), ch = 2 * s + (lane >> 4);
            uint32_t af[4];
            ldsm4(af, S0 + r * 128 + ((ch ^ (r & 7)) << 4));
            if (s == 0) exl3::mma8_0(c[i][0], af, b0), exl3::mma8_0(c[i][1], af, b1);
            else exl3::mma8(c[i][0], af, b0), exl3::mma8(c[i][1], af, b1);
          }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int mt = 2 * mp + i;
          const float s0 = sS[sl * kGemmRows + mt * 16 + g], s1 = sS[sl * kGemmRows + mt * 16 + g + 8];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            T[mt][h][0] = __fmaf_rn(float(c[i][h][0]), s0, T[mt][h][0]);
            T[mt][h][1] = __fmaf_rn(float(c[i][h][1]), s0, T[mt][h][1]);
            T[mt][h][2] = __fmaf_rn(float(c[i][h][2]), s1, T[mt][h][2]);
            T[mt][h][3] = __fmaf_rn(float(c[i][h][3]), s1, T[mt][h][3]);
          }
        }
      }
    }
    if ((kb & 7) == 7 || kb + 1 == nkb) {  // a K1024 split ends: total += T, T = +0
#pragma unroll
      for (int mt = 0; mt < MI; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 4; ++j) tot[mt][h][j] = __fadd_rn(tot[mt][h][j], T[mt][h][j]), T[mt][h][j] = 0.f;
    }
  }
  pdl_launch();
  cp_wait<0>();
  __syncthreads();  // every warp is done with its last stage: the epilogue tile may take the memory
  float* P = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int mt = 0; mt < MI; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cc = warp * 16 + h * 8 + 2 * t4, r = mt * 16 + g;
      *reinterpret_cast<float2*>(P + r * kPS + cc) = make_float2(tot[mt][h][0], tot[mt][h][1]);
      *reinterpret_cast<float2*>(P + (r + 8) * kPS + cc) = make_float2(tot[mt][h][2], tot[mt][h][3]);
    }
  __syncthreads();
  for (int r = warp; r < kGemmRows && m0 + r < a.M; r += kWarps) {
    const float4 q = *reinterpret_cast<const float4*>(P + r * kPS + 4 * lane);
    float v[4] = {q.x, q.y, q.z, q.w};
    epi(a, v, lane, m0 + r, nb * 128 + 4 * lane);
  }
}

// ---- FitqModel::dk (P1401 fitq_dk): calls of 1 … 16 rows, A16, with a workspace, ≤ 16384 outputs -------------------
// The EXL3 library's P1313 / P1320 form (p1313_dk.cuh, 1.05–1.2× the bytes floor in the EXL3 engines) with FITQ's tiles
// and chain. dec_k above holds 33 KB of A fragments a CTA (2 CTAs an SM), rotates its rows again in every CTA (a
// barrier before the first MMA), and each call is its own grid + fin_k (a full drain between the GDP input's four
// linears). Here:
//   1. rot_n: xh of the call's rows (rows past M up to 16: zeros) once into ws as A fragments [k tile][32 lanes] uint4
//      (dec_k's shared layout: the same values in the same registers), a programmatic dependent that lets the GEMM
//      launch at once (every member of an fitq_linear_n call in one launch);
//   2. gemm_n: CTA = a member's column block nb (8 warps, warp w its column tile 8 nb + w) × K1024 split s; the weight
//      stream starts before griddepcontrol.wait (PF tiles a warp in registers by FTile::load, the block's next `pfa`
//      (16) k rows — 8 tiles, contiguous — as L2 bulk prefetches, one row more each k tile); the A fragments from ws (L1,
//      PA tiles ahead); per 128-block of k one MMA chain from +0 (exl3::mma on dec_k's operands, frag16's B), the
//      split's T = ((+0 + c_0) + c_1) + …; T to ws [S][M][out]; no shared memory (3 CTAs an SM);
//   3. fin_n: fin_k's sum over the splits from +0 and epilogue (member = grid z), its dependents launched at once.
// Same operands, chains and sums as dec_k + fin_k: the same bits (test_fitqd.py: every row == dec_k's at M 1 … 16).
template <class... P, class... A>
void launch(void (*k)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A&&... args);
template <class F>
void by_code(int code, F&& f);
size_t al16(size_t b);
namespace fdk {
constexpr int kMaxN = 4, kRows = 16, RW = 8, RU = 4;
// L2 prefetch: k rows ahead of the register stream. 16, measured with the weights truly cold (cycled over ≥ 40 copies,
// the engine's 40 layers; test_fitqd.py --dk-copies, results/runs/2026-12-24-fitq/fitqd logs/unit-r4u2 / r4u3): the GDP
// input group at 1 row 264 → 241 µs (floor 228), dsa.wo 144 → 134, shared w1 65 → 59; 32 no better. (EXL3 P1313's 4
// came from a test whose few copies let the L2 serve part of the stream.)
int g_pfa = 16;
int g_cta_cap = 0;  // fitq_cta_cap: the next calls' fk_k / gemm_n / gemm_n2 grids at most this many CTAs (0: none)

__device__ __forceinline__ void l2pf(const uint32_t* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}

// rotation units: (member, row < 16 · mt, 128-block); rows ≥ M write zeros
struct RArgs {
  const void* x;
  const half* sin;
  uint32_t* xf;  // [in/16][mt row tiles][32 lanes] uint4
  int ldx, in, M, mt;
};
struct RArgsN {
  RArgs r[kMaxN];
  int u0[kMaxN + 1];
  int n, units;
};
__device__ __forceinline__ int unit_of(const RArgsN& a, int u, RArgs& r) {
  r = a.r[0];
  int ul = u;
#pragma unroll
  for (int q = 1; q < kMaxN; ++q)
    if (q < a.n && u >= a.u0[q]) r = a.r[q], ul = u - a.u0[q];
  return ul;
}
// every unit's loads before any butterfly (rot128's products, butterflies and roundings: the same xh bits)
template <class XT>
__global__ void __launch_bounds__(32 * RW) rot_n(RArgsN a) {
  pdl_launch(), pdl_wait();  // the GEMM may launch (its weight stream) while this one waits
  const int lane = threadIdx.x & 31, w0 = int(blockIdx.x) * RW + (threadIdx.x >> 5), nw = int(gridDim.x) * RW;
  float v[RU][4], s[RU][4];
#pragma unroll
  for (int j = 0; j < RU; ++j) {
    const int u = w0 + j * nw;
    RArgs r;
    const int ul = unit_of(a, u, r), nbk = r.in / 128, row = ul / nbk;
#pragma unroll
    for (int e = 0; e < 4; ++e) v[j][e] = 0.f, s[j][e] = 0.f;
    if (u < a.units && row < r.M) {
      load4(static_cast<const XT*>(r.x) + size_t(row) * r.ldx + ul % nbk * 128 + 4 * lane, v[j]);
      load4(r.sin + ul % nbk * 128 + 4 * lane, s[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < RU; ++j) {
    const int u = w0 + j * nw;
    if (u >= a.units) break;  // warp-uniform
    RArgs r;
    const int ul = unit_of(a, u, r), nbk = r.in / 128, row = ul / nbk;
    uint32_t h[2] = {0u, 0u};
    if (row < r.M) {
#pragma unroll
      for (int e = 0; e < 4; ++e) v[j][e] = __fmul_rn(v[j][e], s[j][e]);
      fwht128(v[j], lane);
      const half2 p = __floats2half2_rn(__fmul_rn(v[j][0], kHad), __fmul_rn(v[j][1], kHad));
      const half2 q = __floats2half2_rn(__fmul_rn(v[j][2], kHad), __fmul_rn(v[j][3], kHad));
      h[0] = *reinterpret_cast<const uint32_t*>(&p);
      h[1] = *reinterpret_cast<const uint32_t*>(&q);
    }
    const int k = ul % nbk * 128 + 4 * lane, kk = k & 15, rr = row & 15;  // dec_k's slot of (row, k) in its row tile
    const int ln = (rr & 7) * 4 + ((kk & 7) >> 1), reg = (rr >> 3) + 2 * (kk >> 3);
    uint32_t* f = r.xf + (size_t(k >> 4) * r.mt + (row >> 4)) * 128;
    f[ln * 4 + reg] = h[0];        // k, k + 1
    f[(ln + 1) * 4 + reg] = h[1];  // k + 2, k + 3
  }
}

// a member's CTA b → (column block nb, split s) given NB column blocks: the full K1024 splits first (column blocks
// fastest), a short last split (in % 1024 ≠ 0: half the work or less) at the end of the member's range — short CTAs
// fill the last wave instead of long ones (shape only; each CTA's work and bits as before)
__device__ __forceinline__ void cta_of(int b, int S, int in, int NB, int& nb, int& s) {
  const int full = (in % 1024) ? S - 1 : S;
  if (b < NB * full) s = b / NB, nb = b - s * NB;
  else s = S - 1, nb = b - NB * full;
}
struct GArgs {
  const uint32_t* t;  // streams [in/16][out/16][W]
  const uint4* xf;    // [in/16][mt][32] A fragments (rot_n)
  float* z;           // the splits' T [S][M][out]
  int M, out, S, KT, pfa, mt;
};
struct GArgsN {
  GArgs g[kMaxN];
  int c0[kMaxN + 1];
  int n;
};
// PF tiles a warp ahead (a multiple of 8: whole 128-blocks a turn), PA k tiles of A fragments ahead; MB CTAs an SM
// MT row tiles a CTA (rows ≤ 16 · MT: each weight tile decoded once for all of them)
template <int PF, int MT = 1>
struct Cfg {
  // (P1404's 3 / 4 row tiles: 2 k tiles of A fragments ahead — the fragments a lane holds MT · PA — the same chains)
  static constexpr int PA = MT > 2 ? 2 : 4, MB = PF <= 8 && MT == 1 ? 3 : 2;
};
template <int CODE, int PF, bool GS = false>  // (GS: fk_k's, fitq_cta_cap)
__global__ void __launch_bounds__(kThreads, (Cfg<PF, 1>::MB)) gemm_n(GArgsN an) {
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW, W = Code<CODE>::W, PA = Cfg<PF, 1>::PA;
  constexpr uint32_t RB = 8 * W * 4;  // bytes of a column block's k row: 8 tiles
  static_assert(PF % 8 == 0 && PF % PA == 0, "whole blocks a turn, the A ring aligned");
  const int total = an.c0[an.n];
  for (int bx = int(blockIdx.x);; bx += int(gridDim.x)) {  // (GS: fk_k's form, fitq_cta_cap; else one item)
  const bool fin = !GS || bx + int(gridDim.x) >= total;
  GArgs a = an.g[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.g[j], base = an.c0[j];
  if (fin) pdl_launch();  // (P380's entry: the next kernel may become resident once every CTA here has started — the
                          // next op's weights requested under this grid's last wave; it reads what this grid writes
                          // after its own wait)
  int nb, s;
  cta_of(bx - base, a.S, a.KT * 16, a.out / 128, nb, s);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int kt0 = s * 64, nt = min(64, a.KT - kt0);  // the split's k tiles (a multiple of 8)
  const size_t ks = size_t(a.out / 16) * W;          // words between k tiles
  const uint32_t* rp = a.t + size_t(kt0) * ks + size_t(nb) * 8 * W;  // the block's k row kt0
  const uint32_t* tp = rp + size_t(warp) * W;                        // this warp's tile of it
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < nt) FT::load(tp + size_t(d) * ks, lane, buf[d]);
  if (threadIdx.x == 0)
    for (int i = PF; i < min(nt, PF + a.pfa); ++i) l2pf(rp + size_t(i) * ks, RB);
  const FLane<CODE> L(a16_step(lane));
  pdl_wait();
  const uint4* xa = a.xf + size_t(kt0) * 32 + lane;  // (the 8 warps' reads of a fragment: L1)
  uint4 ab[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) ab[p] = xa[size_t(p) * 32];  // (nt ≥ 8 > PA)
  float T0[4] = {0.f, 0.f, 0.f, 0.f}, T1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int i0 = 0; i0 < nt; i0 += PF) {
#pragma unroll
    for (int bb = 0; bb < PF / 8; ++bb) {
      if (i0 + 8 * bb >= nt) break;  // (warp-uniform: nt a multiple of 8)
      float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int d = 8 * bb + e, i = i0 + d;
        uint32_t b0[2], b1[2];
        FT::frag16(buf[d], L, lane, b0, b1);
        if (i + PF < nt) FT::load(tp + size_t(i + PF) * ks, lane, buf[d]);
        if (threadIdx.x == 0 && i + PF + a.pfa < nt) l2pf(rp + size_t(i + PF + a.pfa) * ks, RB);
        const uint4 av = ab[d % PA];
        if (i + PA < nt) ab[d % PA] = xa[size_t(i + PA) * 32];
        const uint32_t af[4] = {av.x, av.y, av.z, av.w};
        exl3::mma(c0, af, b0);
        exl3::mma(c1, af, b1);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) T0[j] = __fadd_rn(T0[j], c0[j]), T1[j] = __fadd_rn(T1[j], c1[j]);
    }
  }
  const int col = nb * 128 + warp * 16 + 2 * t4;
  float* Z = a.z + size_t(s) * a.M * a.out + col;
  if (g < a.M) {
    *reinterpret_cast<float2*>(Z + size_t(g) * a.out) = make_float2(T0[0], T0[1]);
    *reinterpret_cast<float2*>(Z + size_t(g) * a.out + 8) = make_float2(T1[0], T1[1]);
  }
  if (g + 8 < a.M) {
    *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out) = make_float2(T0[2], T0[3]);
    *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out + 8) = make_float2(T1[2], T1[3]);
  }
  if (fin) break;
  }
}

// gemm_n over MT row tiles a CTA (17 … 32 rows: MT 2) — the same chain a row; gemm_n (one row tile) stays as measured
// (MB: CTAs an SM for the register budget — Cfg's, or 1: tests, fitq_test_dk pf 1 at 3 / 4 row tiles; the same code)
template <int CODE, int PF, int MT, int MB = Cfg<PF, MT>::MB, bool GS = false>
__global__ void __launch_bounds__(kThreads, MB) gemm_n2(GArgsN an) {
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW, W = Code<CODE>::W, PA = Cfg<PF, MT>::PA;
  constexpr uint32_t RB = 8 * W * 4;  // bytes of a column block's k row: 8 tiles
  static_assert(PF % 8 == 0 && PF % PA == 0, "whole blocks a turn, the A ring aligned");
  const int total = an.c0[an.n];
  for (int bx = int(blockIdx.x);; bx += int(gridDim.x)) {  // (GS: fk_k's form, fitq_cta_cap; else one item)
  const bool fin = !GS || bx + int(gridDim.x) >= total;
  GArgs a = an.g[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.g[j], base = an.c0[j];
  if (fin) pdl_launch();  // (P380's entry: the next kernel may become resident once every CTA here has started — the
                          // next op's weights requested under this grid's last wave; it reads what this grid writes
                          // after its own wait)
  int nb, s;
  cta_of(bx - base, a.S, a.KT * 16, a.out / 128, nb, s);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int kt0 = s * 64, nt = min(64, a.KT - kt0);  // the split's k tiles (a multiple of 8)
  const size_t ks = size_t(a.out / 16) * W;          // words between k tiles
  const uint32_t* rp = a.t + size_t(kt0) * ks + size_t(nb) * 8 * W;  // the block's k row kt0
  const uint32_t* tp = rp + size_t(warp) * W;                        // this warp's tile of it
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < nt) FT::load(tp + size_t(d) * ks, lane, buf[d]);
  if (threadIdx.x == 0)
    for (int i = PF; i < min(nt, PF + a.pfa); ++i) l2pf(rp + size_t(i) * ks, RB);
  const FLane<CODE> L(a16_step(lane));
  pdl_wait();
  const uint4* xa = a.xf + size_t(kt0) * MT * 32 + lane;  // (the 8 warps' reads of a fragment: L1)
  uint4 ab[PA][MT];
#pragma unroll
  for (int p = 0; p < PA; ++p)
#pragma unroll
    for (int r = 0; r < MT; ++r) ab[p][r] = xa[(size_t(p) * MT + r) * 32];  // (nt ≥ 8 > PA)
  float T[MT][2][4] = {};
#pragma unroll 1
  for (int i0 = 0; i0 < nt; i0 += PF) {
#pragma unroll
    for (int bb = 0; bb < PF / 8; ++bb) {
      if (i0 + 8 * bb >= nt) break;  // (warp-uniform: nt a multiple of 8)
      float c[MT][2][4] = {};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int d = 8 * bb + e, i = i0 + d;
        uint32_t b0[2], b1[2];
        FT::frag16(buf[d], L, lane, b0, b1);
        if (i + PF < nt) FT::load(tp + size_t(i + PF) * ks, lane, buf[d]);
        if (threadIdx.x == 0 && i + PF + a.pfa < nt) l2pf(rp + size_t(i + PF + a.pfa) * ks, RB);
#pragma unroll
        for (int r = 0; r < MT; ++r) {
          const uint4 av = ab[d % PA][r];
          const uint32_t af[4] = {av.x, av.y, av.z, av.w};
          exl3::mma(c[r][0], af, b0);
          exl3::mma(c[r][1], af, b1);
        }
        if (i + PA < nt)
#pragma unroll
          for (int r = 0; r < MT; ++r) ab[d % PA][r] = xa[(size_t(i + PA) * MT + r) * 32];
      }
#pragma unroll
      for (int r = 0; r < MT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 4; ++j) T[r][h][j] = __fadd_rn(T[r][h][j], c[r][h][j]);
    }
  }
  const int col = nb * 128 + warp * 16 + 2 * t4;
  float* Z = a.z + size_t(s) * a.M * a.out + col;
#pragma unroll
  for (int r = 0; r < MT; ++r) {
    const int m = r * 16 + g;
    if (m < a.M) {
      *reinterpret_cast<float2*>(Z + size_t(m) * a.out) = make_float2(T[r][0][0], T[r][0][1]);
      *reinterpret_cast<float2*>(Z + size_t(m) * a.out + 8) = make_float2(T[r][1][0], T[r][1][1]);
    }
    if (m + 8 < a.M) {
      *reinterpret_cast<float2*>(Z + size_t(m + 8) * a.out) = make_float2(T[r][0][2], T[r][0][3]);
      *reinterpret_cast<float2*>(Z + size_t(m + 8) * a.out + 8) = make_float2(T[r][1][2], T[r][1][3]);
    }
  }
  if (fin) break;
  }
}

// fin_k for member blockIdx.z (its Args: z, the epilogue, y), the next kernel let launch at once
struct FinN {
  Args a[kMaxN];
};
__global__ void __launch_bounds__(128) fin_n(FinN f) {
  pdl_launch();
  pdl_wait();
  const int mb = int(blockIdx.z);
  Args a = f.a[0];
#pragma unroll
  for (int q = 1; q < kMaxN; ++q)
    if (q == mb) a = f.a[q];
  const int row = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, col = blockIdx.x * 128 + 4 * lane;
  if (row >= a.M || int(blockIdx.x) * 128 >= a.out) return;
  fin_sum<false>(a, a.z + size_t(row) * a.out + col, size_t(a.M) * a.out, lane, row, col);
}

// ---- the fused form (fk_k): one kernel a call -----------------------------------------------------------------------
// gemm_n's CTA (column block × split, the weight stream before the wait + L2 prefetch, the same chains) with dec_k's
// prologue (the CTA rotates its split's rows < M into shared memory as A fragments, rows ≥ M zeros: rot128, the same
// slots) and fin_n's sum done by the column block's last CTA (an atomic count a column block, a library counter that
// the last CTA sets back to 0; z read through L2): no rotation launch, no finish launch — rot_n / fin_n's two kernel
// boundaries a call. Every member of an fitq_linear_n call in the one grid. The same operands, chains and sums: the
// same bits.
struct FArgsN {
  Args a[kMaxN];    // per member: t, s_row, sin, sout, unit, in, out, M, ldx, ldy, S, omode, rot, x, y, z
  int* cnt[kMaxN];  // per member: a counter a column block (0 between calls)
  int c0[kMaxN + 1];
  int n, pfa;
};
// GS (fitq_cta_cap): a grid of fewer CTAs than items, each CTA its items bx, bx + grid, … in turn (the same
// item's operations: the same bits); the PDL trigger in each CTA's last item (under the grid's last wave, as before)
template <int CODE, class XT, int PF, bool GS = false>
__global__ void __launch_bounds__(kThreads, 3) fk_k(FArgsN an) {
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW, W = Code<CODE>::W;
  constexpr uint32_t RB = 8 * W * 4;
  static_assert(PF % 8 == 0, "whole blocks a turn");
  extern __shared__ uint4 smA[];  // the split's A fragments [nt][32 lanes] (≤ 32 KB)
  __shared__ int last;
  const int total = an.c0[an.n];
  for (int bx = int(blockIdx.x);; bx += int(gridDim.x)) {
  if (GS && bx != int(blockIdx.x)) __syncthreads();  // (the item before: its smA and last read by every thread)
  const bool fin = !GS || bx + int(gridDim.x) >= total;
  Args a = an.a[0];
  int* cnt = an.cnt[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.a[j], cnt = an.cnt[j], base = an.c0[j];
  if (fin) pdl_launch();  // (as gemm_n: the next op's weights requested under this grid's last wave)
  int nb, s;
  cta_of(bx - base, a.S, a.in, a.out / 128, nb, s);
  const int pfa = an.pfa;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int kt0 = s * 64, nt = min(64, a.in / 16 - kt0);  // the split's k tiles (a multiple of 8)
  const size_t ks = size_t(a.out / 16) * W;
  const uint32_t* rp = a.t + size_t(kt0) * ks + size_t(nb) * 8 * W;
  const uint32_t* tp = rp + size_t(warp) * W;
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < nt) FT::load(tp + size_t(d) * ks, lane, buf[d]);
  if (threadIdx.x == 0)
    for (int i = PF; i < min(nt, PF + pfa); ++i) l2pf(rp + size_t(i) * ks, RB);
  const FLane<CODE> L(a16_step(lane));
  for (int u = threadIdx.x; u < nt * 32; u += kThreads) smA[u] = make_uint4(0u, 0u, 0u, 0u);
  pdl_wait();
  __syncthreads();  // (the zeros before the rows)
  {  // the rows < M of the split's 128-blocks, a warp a (row, block): dec_k's slots
    const int nbk = nt / 8;
    uint32_t* A = reinterpret_cast<uint32_t*>(smA);
    for (int u = warp; u < a.M * nbk; u += kWarps) {
      const int r = u / nbk, bl = u - r * nbk;
      uint32_t h[2];
      exl3::rot128(static_cast<const XT*>(a.x) + size_t(r) * a.ldx, a.sin, (kt0 / 8 + bl) * 128, lane, h);
      const int kl = bl * 128 + 4 * lane, kt = kl >> 4, kk = kl & 15;
      const int ln = (r & 7) * 4 + ((kk & 7) >> 1), reg = (r >> 3) + 2 * (kk >> 3);
      A[(kt * 32 + ln) * 4 + reg] = h[0];
      A[(kt * 32 + ln + 1) * 4 + reg] = h[1];
    }
  }
  __syncthreads();
  float T0[4] = {0.f, 0.f, 0.f, 0.f}, T1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int i0 = 0; i0 < nt; i0 += PF) {
#pragma unroll
    for (int bb = 0; bb < PF / 8; ++bb) {
      if (i0 + 8 * bb >= nt) break;  // (warp-uniform)
      float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int d = 8 * bb + e, i = i0 + d;
        uint32_t b0[2], b1[2];
        FT::frag16(buf[d], L, lane, b0, b1);
        if (i + PF < nt) FT::load(tp + size_t(i + PF) * ks, lane, buf[d]);
        if (threadIdx.x == 0 && i + PF + pfa < nt) l2pf(rp + size_t(i + PF + pfa) * ks, RB);
        const uint4 av = smA[i * 32 + lane];
        const uint32_t af[4] = {av.x, av.y, av.z, av.w};
        exl3::mma(c0, af, b0);
        exl3::mma(c1, af, b1);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) T0[j] = __fadd_rn(T0[j], c0[j]), T1[j] = __fadd_rn(T1[j], c1[j]);
    }
  }
  {
    const int col = nb * 128 + warp * 16 + 2 * t4;
    float* Z = a.z + size_t(s) * a.M * a.out + col;
    if (g < a.M) {
      *reinterpret_cast<float2*>(Z + size_t(g) * a.out) = make_float2(T0[0], T0[1]);
      *reinterpret_cast<float2*>(Z + size_t(g) * a.out + 8) = make_float2(T1[0], T1[1]);
    }
    if (g + 8 < a.M) {
      *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out) = make_float2(T0[2], T0[3]);
      *reinterpret_cast<float2*>(Z + size_t(g + 8) * a.out + 8) = make_float2(T1[2], T1[3]);
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + nb, 1) == a.S - 1;
  __syncthreads();
  if (last) {
  __threadfence();  // the column block's other splits' T are visible
  const size_t gs = size_t(a.M) * a.out;
  for (int r = warp; r < a.M; r += kWarps) {  // fin_k's sum from +0 over the splits in order, then the epilogue
    fin_sum<true>(a, a.z + size_t(r) * a.out + nb * 128 + 4 * lane, gs, lane, r, nb * 128 + 4 * lane);
  }
  if (threadIdx.x == 0) cnt[nb] = 0;  // (the next call of this ws: every count from 0)
  }
  if (fin) break;
  }
}

// the counters: a library buffer (zeroed once at init), kCntPer ints a workspace — each workspace pointer its slot
// (ring of kSlots; one workspace a concurrent stream, as the calls require)
constexpr int kSlots = 64, kCntPer = kMaxN * 256;  // (fk_k: 128 a member; P1406's gemm_nf: the ring's R ≤ 512 + gen)
int* g_cnt = nullptr;
const void* g_slot_ws[kSlots] = {};
int g_slot_next = 0;
std::mutex g_slot_mu;
void counters_init() {
  CUDA_CHECK(cudaMalloc(&g_cnt, size_t(kSlots) * kCntPer * sizeof(int)));
  CUDA_CHECK(cudaMemset(g_cnt, 0, size_t(kSlots) * kCntPer * sizeof(int)));
  CUDA_CHECK(cudaDeviceSynchronize());
}
int* counters(const void* ws) {
  std::lock_guard<std::mutex> lk(g_slot_mu);
  for (int i = 0; i < kSlots; ++i)
    if (g_slot_ws[i] == ws) return g_cnt + size_t(i) * kCntPer;
  const int i = g_slot_next;
  g_slot_next = (g_slot_next + 1) % kSlots;
  g_slot_ws[i] = ws;
  return g_cnt + size_t(i) * kCntPer;
}

// the calls this path takes: A16, 1 … 16 rows, ≤ 16384 outputs (the head's 131072: dec_k, near its floor)
constexpr int kMaxRows = 2 * kRows;  // the three-kernel form: 1 … 32 rows (1 or 2 row tiles a CTA); the fused form ≤ 16
constexpr int kMaxRows64 = 4 * kRows;  // with FitqModel::dk64 (P1404): 1 … 64 rows (3 or 4 row tiles a CTA past 32)
constexpr int kMaxRows128 = 8 * kRows;  // with dk64 + dkf + dk128 (P1407): 1 … 128 rows (run_nf's 2 row blocks past 64)
int max_rows() {
  const FitqModel m = fitq_model();
  return m.dk64 && (m.dkf || m.dcs) && m.dk128 ? kMaxRows128 : m.dk64 ? kMaxRows64 : kMaxRows;
}
// P1420 fitq_dkw: rot_out 128 calls to 32768 outputs (the head's > 16384 stays the decode kernel's: rot_out 1)
constexpr int kOut = 16384, kOutW = 32768;
int max_out(const FitqLin& w) { return fitq_model().dkw && w.rot_out > 1 ? kOutW : kOut; }
bool takes(const FitqLin& w, int M) { return M >= 1 && M <= max_rows() && w.out <= max_out(w) && w.out % 128 == 0; }
int sms() {
  static const int n = [] {
    int d = 0, v = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  return n;
}
int g_pf = 0;  // tests: 0 the rule (8), 8 / 16 forced; 1: 3 / 4 row tiles at 1 CTA an SM (the rule's PF)
int g_ring = 0;  // tests: P1406's ring slots forced (0 the rule)
int g_lv = 0;  // tests: P1409's weight ring (1; 2: PF 16 at 2 row tiles)
int g_mtb = 0, g_mb = 0;  // tests: P1406's row tiles a CTA at most (0: 3; 2) and CTAs an SM at 1 row tile (0: the rule)
int split_ctas(const FitqLin& w) { return (w.out / 128) * nsplit(w.in); }
// split grids of at least two waves of 3 CTAs an SM (Flash TP2: the GDP input's four 720, DSA q | k | v 408, dsa.wo 352,
// dense w1 528 / w2 484; the smaller: shared w1 168 / w2 176, gdp.wo 88, moe.up 88, moe.down 72, indexer wq_b 48)
bool big(int sctas) { return sctas >= 2 * Cfg<8>::MB * sms(); }
size_t xf_bytes(const FitqLin& w, int M) { return size_t(w.in / 16) * cdiv(std::min(M, max_rows()), kRows) * 32 * 16; }
size_t ws_bytes(const FitqLin& w, int M) {  // A fragments, then the splits' T
  M = std::min(M, max_rows());
  return al16(xf_bytes(w, M) + size_t(nsplit(w.in)) * M * w.out * 4);
}
size_t ws_bytes_n(const FitqLin* const* w, int n, int M) {  // members one after another, 256-byte aligned
  size_t b = 0;
  for (int i = 0; i < n; ++i) b += (ws_bytes(*w[i], M) + 255) / 256 * 256;
  return b;
}

// members' calls: c[i] = (w, x, ldx, y, ldy, omode), all A16, takes(), one code; one rot_n, one gemm_n grid, one fin_n
struct Mem {
  const FitqLin* w;
  const void* x;
  int ldx;
  void* y;
  int ldy, omode;
  const float* g = nullptr;  // omode kGluU (P1422): the gate's fp32 outputs at ldy
};
template <class XT>
void run_n(const Mem* c, int n, int M, cudaStream_t st, void* ws) {
  RArgsN r{};
  FinN f{};
  const int mt = cdiv(M, kRows);
  float* zs[kMaxN];
  const uint4* xfs[kMaxN];
  char* p = static_cast<char*>(ws);
  int units = 0, nbmax = 0, code = c[0].w->code;
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    uint32_t* xf = reinterpret_cast<uint32_t*>(p);
    zs[i] = reinterpret_cast<float*>(p + xf_bytes(w, M)), xfs[i] = reinterpret_cast<const uint4*>(xf);
    p += (ws_bytes(w, M) + 255) / 256 * 256;
    r.r[i] = RArgs{c[i].x, w.sin, xf, c[i].ldx, w.in, M, mt};
    r.u0[i] = units, units += kRows * mt * (w.in / 128);
    nbmax = std::max(nbmax, w.out / 128);
    Args& a = f.a[i];
    a = Args{};
    a.t = w.streams, a.s_row = w.s_row, a.sin = w.sin, a.sout = w.sout, a.unit = w.unit;
    a.in = w.in, a.out = w.out, a.M = M, a.ldx = c[i].ldx, a.ldy = c[i].ldy ? c[i].ldy : w.out, a.S = nsplit(w.in);
    a.omode = c[i].omode, a.rot = w.rot_out > 1, a.y = c[i].y, a.z = zs[i], a.cs = w.kcut / 1024;  // (fin_n: kcut)
  }
  r.u0[n] = units, r.n = n, r.units = units;
  launch(rot_n<XT>, dim3(cdiv(units, RW * RU)), dim3(32 * RW), 0, st, r);
  GArgsN g{};
  int ctas = 0;
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    g.g[i] = GArgs{w.streams, xfs[i], zs[i], M, w.out, nsplit(w.in), w.in / 16, g_pfa, mt};
    g.c0[i] = ctas, ctas += split_ctas(w);
  }
  g.c0[n] = ctas, g.n = n;
  // PF 16 (2 CTAs an SM, twice the tiles a warp in flight) for grids under a wave of 3 CTAs an SM (moe.down 72, gdp.wo /
  // moe.up 88, the indexer's wq_b 48 — at > 4 rows, the fused form below that): moe.down at 16 rows 38.8 → 32.0 µs,
  // gdp.wo 33.8 → 31.2 (cold, r4u3); larger grids PF 8 (shared w1 / w2 at 16 rows 67 against 69–70)
  const int pf = g_pf ? g_pf : ctas < Cfg<8>::MB * sms() ? 16 : 8;
  by_code(code, [&](auto cc) {
    constexpr int Cd = decltype(cc)::value;
    // (P1404, 4 row tiles: 1 CTA an SM for 2-word tiles — cold, Glimmer's TP2 shapes at M 64 (test_fitqd_dec.py
    // --time): q ‖ k ‖ v ‖ gate fq5p5 215 → 162 µs, attn.o fq6 92 → 76, gate fq4p5 352 → 330, down fq4p5 358 → 333;
    // fq4's 1-word tiles stay at 2 (gate fq4 272 against 300); at 3 row tiles 2 (gate / down 5–10 % ahead))
    // fitq_cta_cap: the grid-stride forms at most cap CTAs (the same items in turn: the same bits)
    const int cap = g_cta_cap > 0 && g_cta_cap < ctas ? g_cta_cap : 0;
    if (cap && mt == 4) launch(gemm_n2<Cd, 8, 4, Cfg<8, 4>::MB, true>, dim3(cap), dim3(kThreads), 0, st, g);
    else if (cap && mt == 3) launch(gemm_n2<Cd, 8, 3, Cfg<8, 3>::MB, true>, dim3(cap), dim3(kThreads), 0, st, g);
    else if (cap && mt == 2) launch(gemm_n2<Cd, 8, 2, Cfg<8, 2>::MB, true>, dim3(cap), dim3(kThreads), 0, st, g);
    else if (cap && pf == 16) launch(gemm_n<Cd, 16, true>, dim3(cap), dim3(kThreads), 0, st, g);
    else if (cap) launch(gemm_n<Cd, 8, true>, dim3(cap), dim3(kThreads), 0, st, g);
    else if (mt == 4 && (g_pf == 1 || FTile<Cd>::VW == 2)) launch(gemm_n2<Cd, 8, 4, 1>, dim3(ctas), dim3(kThreads), 0, st, g);
    else if (mt == 3 && g_pf == 1) launch(gemm_n2<Cd, 8, 3, 1>, dim3(ctas), dim3(kThreads), 0, st, g);  // (tests)
    else if (mt == 4) launch(gemm_n2<Cd, 8, 4>, dim3(ctas), dim3(kThreads), 0, st, g);  // (P1404: 49 … 64 rows)
    else if (mt == 3) launch(gemm_n2<Cd, 8, 3>, dim3(ctas), dim3(kThreads), 0, st, g);  // (P1404: 33 … 48 rows)
    else if (mt == 2) launch(gemm_n2<Cd, 8, 2>, dim3(ctas), dim3(kThreads), 0, st, g);
    else if (pf == 16) launch(gemm_n<Cd, 16>, dim3(ctas), dim3(kThreads), 0, st, g);
    else launch(gemm_n<Cd, 8>, dim3(ctas), dim3(kThreads), 0, st, g);
  });
  launch(fin_n, dim3(nbmax, cdiv(M, 4), n), dim3(128), 0, st, f);
}
template <class XT>
void run_fk(const Mem* c, int n, int M, cudaStream_t st, void* ws) {
  FArgsN f{};
  char* p = static_cast<char*>(ws);
  int* cn = counters(ws);
  int ctas = 0, ntmax = 0, code = c[0].w->code;
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    Args& a = f.a[i];
    a = Args{};
    a.t = w.streams, a.s_row = w.s_row, a.sin = w.sin, a.sout = w.sout, a.unit = w.unit;
    a.in = w.in, a.out = w.out, a.M = M, a.ldx = c[i].ldx, a.ldy = c[i].ldy ? c[i].ldy : w.out, a.S = nsplit(w.in);
    a.omode = c[i].omode, a.rot = w.rot_out > 1, a.x = c[i].x, a.y = c[i].y, a.z = reinterpret_cast<float*>(p);
    a.cs = w.kcut / 1024;  // (the last CTA's finish: kcut)
    p += (ws_bytes(w, M) + 255) / 256 * 256;
    f.cnt[i] = cn + i * 128;
    f.c0[i] = ctas, ctas += split_ctas(w), ntmax = std::max(ntmax, std::min(64, w.in / 16));
  }
  f.c0[n] = ctas, f.n = n, f.pfa = g_pfa;
  const size_t sm = size_t(ntmax) * 32 * 16;
  by_code(code, [&](auto cc) {
    constexpr int Cd = decltype(cc)::value;
    const int cap = g_cta_cap > 0 && g_cta_cap < ctas ? g_cta_cap : 0;  // (fitq_cta_cap: the grid-stride form)
    if (cap && g_pf == 16) launch(fk_k<Cd, XT, 16, true>, dim3(cap), dim3(kThreads), sm, st, f);
    else if (cap) launch(fk_k<Cd, XT, 8, true>, dim3(cap), dim3(kThreads), sm, st, f);
    else if (g_pf == 16) launch(fk_k<Cd, XT, 16>, dim3(ctas), dim3(kThreads), sm, st, f);
    else launch(fk_k<Cd, XT, 8>, dim3(ctas), dim3(kThreads), sm, st, f);
  });
}
// the form a call takes (shape and M only; every form the same bits): fitq_linear_n groups and split grids of ≥ 2
// waves the three-kernel form; the smaller calls the fused one at ≤ 4 rows (a few rot128 a CTA, no rotation or finish
// launch), above 4 rows the three-kernel form (one rotation a row, not one a CTA) unless the grid is under 64 CTAs (the
// indexer's wq_b: 48) — test_fitqd.py --dk-time r2u1 / r2u2 (results/runs/2026-12-24-fitq/fitqd)
bool fused(const FitqLin& w, int M) {
  const int sc = split_ctas(w);
  return !big(sc) && w.out <= kOut && (M <= 4 || (sc < 64 && M <= kRows));  // (fk_k: 128 counters a member)
}

// ---- P1440 fitq_a8d: A8 calls of 1 … 64 rows in one kernel (gemm8d) -------------------------------------------------
// The A8 form of fitq_dense.h (block-128 operand, s8 × s8 int32 block sums, T_s = fma(fl(acc_b), s_b, ·) from +0 in each
// K1024 split, v = ((+0 + T_0) + T_1) + …, v = fma(−c8, S, v), the epilogue) — dec_k<…, true>'s chains, so the same bits
// as quant_k + dec_k (+ fin_k) — with no quant_k and no fin_k launch:
//   · CTA = a 128-column block's piece of CT column tiles (Q = 8 / CT pieces a block) × one K1024 split; 8 warps =
//     CT column tiles × KP = 8 / CT parts of the split's 128-blocks (contiguous runs, in order);
//   · the warp's tiles of its blocks requested before griddepcontrol.wait (8 in registers), the CTA's k rows of the split
//     L2-prefetched (bulk) all at once;
//   · after the wait the rows' operand of the split's blocks into shared memory: quantized there (a warp a (row, block):
//     quant_k's rotation and quant8 — xh, or the fp32 x_rot under FitqModel::a8_xr), the blocks' (s, Σa) to ws for the S
//     sum (the piece q 0 of each (block, split): every block written before its column block's last CTA counts in);
//   · the turned MMA (mma.m16n8k32 s8: A = a k32 pair of tiles' frag8 — 16 outputs —, B = 8 rows of the operand): ⌈M / 8⌉
//     MMAs a k32 step, the block's 4 steps one exact int32 chain; the first part's warp folds its blocks into T in order,
//     the later parts hold their blocks' sums in registers and continue T after the previous part hands it over (shared
//     memory, KP − 1 turns): T's fma chain in block order, as dec_k;
//   · T to ws z [S][M][out]; the column block's last CTA (an atomic count, fk_k's counters) sums the splits' T from +0
//     in order (__ldcg), S = Σ_b s_b · fl(Σa_b) in quant_k's order (32 chains j over the blocks j, j + 32, … from +0, the
//     xor butterfly 1 … 16, lane 0's) from ws, v = fma(−c8, S, v), the epilogue.
// Same products in the same int32 chains, the same fma chain and sums: the same bits as the decode kernel's A8 form
// (test_fitqd_dec.py --a8d: == force 1 at M 1 … 64, every output mode).
namespace a8d {
struct Args8 {
  // members (fitq_linear_n: one in, one x and σ_in when the operand is the pre-pass's; else 1): t, s_row, sin, sout,
  // unit, c8, in, out, M, ldx, ldy, S, omode, rot, x, y, z (the member's splits' T)
  Args a[kMaxN];
  float2* sab[kMaxN];  // [M][in/128] (s_b, fl(Σa_b)) a member
  int c0[kMaxN + 1];   // the members' first CTAs
  int n;
  int* cnt;      // a counter a 128-column block, member i at cnt + 128 i (0 between calls)
  int xr;        // FitqModel::a8_xr: the operand from rot128f's fp32 x_rot (else rot128's xh)
  // P1441 fitq_a8p: the operand given as rows [a: in int8][(s_b, fl(Σa_b)): in / 128 float2] (null: x or rb8's)
  const uint8_t* opb;
  int opld;  // its row bytes
  // P1441: the output as the next linear's operand rows (that layout; null: y) — the bf16 values (relu2c on them when
  // act_c ≠ 0: P1413's operations) rotated by osin and quantized as quant_k would read them from a bf16 buffer
  uint8_t* ob;
  int obld;
  const half* osin;
  float act_c, act_ci;
  // L2 prefetch: 0 the CTA's k rows of its split all at once before the wait; > 0 each warp its own tiles that many
  // ahead of its register stream (rolling, as gemm_n's)
  int pfa;
};
constexpr int kOpPad = 16;  // bytes past a row's operand in shared memory (the B loads: 8 rows, 4 lanes, no conflicts)
template <int NJ, int CT>
constexpr int mb() { return NJ <= 2 ? 3 : NJ <= 4 ? 2 : 1; }
size_t smem(int NJ, int CT, int nt) {
  const int KP = 8 / CT;
  return size_t(8 * NJ) * (nt * 16 + kOpPad) + size_t(8 * NJ) * 8 * 4 + (KP > 1 ? size_t(CT) * NJ * 512 : 0);
}
int g_ct = 0;  // tests: the pieces' column tiles forced (8 / 4 / 2; 0 the rule)
int g_pfa = -1, g_pre = -1;  // tests: the L2 prefetch (pfa) and the operand pre-pass (0 / 1) forced (−1: the rule)
}  // namespace a8d
// P1441: one row's 128 columns of block nb as the next linear's operand block nb — finish_store<kBF16, true>'s values,
// bf16 as its store rounds them (P1413's relu2c on them when act_c ≠ 0), then quant_k's rotation of those bf16 values
// (rot128 / rot128f's operations on the next σ_in) and quant8 → [a][(s, fl(Σa))] of row `row`
__device__ __forceinline__ void a8d_out(const a8d::Args8& an, const Args& a, float (&v)[4], int lane, int row, int nb) {
  const int col = nb * 128 + 4 * lane;
  const float4 s = *reinterpret_cast<const float4*>(a.s_row + col);
  v[0] = __fmul_rn(v[0], __fmul_rn(s.x, a.unit)), v[1] = __fmul_rn(v[1], __fmul_rn(s.y, a.unit));
  v[2] = __fmul_rn(v[2], __fmul_rn(s.z, a.unit)), v[3] = __fmul_rn(v[3], __fmul_rn(s.w, a.unit));
  fwht128(v, lane);
  float so[4], si[4], h[4];
  load4(a.sout + col, so);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), so[j]);
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    __nv_bfloat162 w = __floats2bfloat162_rn(v[j], v[j + 1]);
    if (an.act_c != 0.f) {
      const float2 t = __bfloat1622float2(w);
      w = __floats2bfloat162_rn(relu2c_f(t.x, an.act_c, an.act_ci), relu2c_f(t.y, an.act_c, an.act_ci));
    }
    const float2 t = __bfloat1622float2(w);
    h[j] = t.x, h[j + 1] = t.y;
  }
  load4(an.osin + col, si);
#pragma unroll
  for (int j = 0; j < 4; ++j) h[j] = __fmul_rn(h[j], si[j]);
  fwht128(h, lane);
  if (an.xr) {
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __fmul_rn(h[j], kHad);
  } else {
    const float2 p = __half22float2(__floats2half2_rn(__fmul_rn(h[0], kHad), __fmul_rn(h[1], kHad)));
    const float2 q = __half22float2(__floats2half2_rn(__fmul_rn(h[2], kHad), __fmul_rn(h[3], kHad)));
    h[0] = p.x, h[1] = p.y, h[2] = q.x, h[3] = q.y;
  }
  float sc;
  int sa;
  const uint32_t pk = quant8(h, sc, sa);
  uint8_t* o = an.ob + size_t(row) * an.obld;
  reinterpret_cast<uint32_t*>(o)[nb * 32 + lane] = pk;
  if (lane == 0) reinterpret_cast<float2*>(o + a.out)[nb] = make_float2(sc, float(sa));
}
template <int CODE, class XT, int CT, int NJ>
__global__ void __launch_bounds__(kThreads, (a8d::mb<NJ, CT>())) gemm8d(const __grid_constant__ a8d::Args8 an) {
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW, W = Code<CODE>::W, KP = 8 / CT, BW = (8 + KP - 1) / KP, PF = 8;
  extern __shared__ __align__(16) uint8_t sm8[];
  __shared__ int last;
  int mi = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && int(blockIdx.x) >= an.c0[j]) mi = j;
  const Args& a = an.a[mi];
  float2* const sab = an.sab[mi];
  int* const cnt = an.cnt + 128 * mi;
  pdl_launch();  // (as gemm_n: the next op's weights requested under this grid's last wave)
  constexpr int Q = 8 / CT;
  const int NB = a.out / 128, per = NB * Q, bx = int(blockIdx.x) - an.c0[mi];
  const int s = bx / per, rem = bx - s * per, nb = rem / Q, q = rem - nb * Q;  // (the short last split: the last CTAs)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int ctl = warp % CT, kp = warp / CT, ct = nb * 8 + q * CT + ctl;
  const int KT = a.in / 16, kt0 = s * 64, nt = min(64, KT - kt0), nbk = nt / 8;
  const int bw0 = kp * nbk / KP, nbw = (kp + 1) * nbk / KP - bw0, ntw = nbw * 8;  // this warp's blocks of the split
  const size_t ks = size_t(a.out / 16) * W;
  const uint32_t* tp = a.t + size_t(kt0 + bw0 * 8) * ks + size_t(ct) * W;
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < ntw) FT::load(tp + size_t(d) * ks, lane, buf[d]);
  const int pfa = an.pfa;
  if (pfa == 0 && warp == 0) {  // the CTA's k rows of the split (its CT tiles each), all ahead
    const uint32_t* rp = a.t + size_t(kt0) * ks + size_t(nb * 8 + q * CT) * W;
    for (int i = lane; i < nt; i += 32) l2pf(rp + size_t(i) * ks, uint32_t(CT * W * 4));
  } else if (pfa > 0) {  // the warp's tiles PF … PF + pfa − 1 (a lane a tile)
    for (int i = PF + lane; i < min(ntw, PF + pfa); i += 32) l2pf(tp + size_t(i) * ks, uint32_t(W * 4));
  }
  const FLane<CODE> L(lane);
  const int M = a.M, nkb = a.in / 128, OPS = nt * 16 + a8d::kOpPad;
  uint8_t* opA = sm8;                                                      // [8 NJ][OPS]: the split's operand bytes
  float* sS = reinterpret_cast<float*>(sm8 + size_t(8 * NJ) * OPS);        // [8 NJ][8]: its block scales
  float* tS = sS + 8 * NJ * 8;                                             // [CT][NJ][4][32]: T handed over (KP > 1)
  pdl_wait();
  if (an.opb) {  // P1441: the previous call's operand rows — the split's bytes and the blocks' s
    const int wpr = nt * 4;
    for (int u = threadIdx.x; u < M * wpr; u += kThreads) {
      const int r = u / wpr, w = u - r * wpr;
      reinterpret_cast<uint32_t*>(opA + size_t(r) * OPS)[w] =
          reinterpret_cast<const uint32_t*>(an.opb + size_t(r) * an.opld + kt0 * 16)[w];
    }
    for (int u = threadIdx.x; u < M * nbk; u += kThreads) {
      const int r = u / nbk, b = u - r * nbk;
      sS[r * 8 + b] = reinterpret_cast<const float2*>(an.opb + size_t(r) * an.opld + a.in)[kt0 / 8 + b].x;
    }
  } else if (a.rb8) {  // a given operand (rows [a | s | S]): the split's bytes and scales
    const int wpr = nt * 4;
    for (int u = threadIdx.x; u < M * wpr; u += kThreads) {
      const int r = u / wpr, w = u - r * wpr;
      reinterpret_cast<uint32_t*>(opA + size_t(r) * OPS)[w] = reinterpret_cast<const uint32_t*>(a8_row(a, r) + kt0 * 16)[w];
    }
    for (int u = threadIdx.x; u < M * nbk; u += kThreads) {
      const int r = u / nbk, b = u - r * nbk;
      sS[r * 8 + b] = *s8_at(a, r, kt0 / 8 + b);
    }
  } else {  // quant_k's operand of the split's blocks: a warp a (row, block)
    for (int u = warp; u < M * nbk; u += kWarps) {
      const int r = u / nbk, b = u - r * nbk, kb = kt0 / 8 + b;
      const XT* xrow = static_cast<const XT*>(a.x) + size_t(r) * a.ldx;
      float v[4];
      if (an.xr) {
        rot128f(xrow, a.sin, kb * 128, lane, v);
      } else {
        uint32_t h[2];
        exl3::rot128(xrow, a.sin, kb * 128, lane, h);
        const float2 p = __half22float2(*reinterpret_cast<const half2*>(&h[0]));
        const float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&h[1]));
        v[0] = p.x, v[1] = p.y, v[2] = p2.x, v[3] = p2.y;
      }
      float sc;
      int sa;
      const uint32_t pk = quant8(v, sc, sa);
      reinterpret_cast<uint32_t*>(opA + size_t(r) * OPS + b * 128)[lane] = pk;
      if (lane == 0) {
        sS[r * 8 + b] = sc;
        if (q == 0) sab[size_t(r) * nkb + kb] = make_float2(sc, float(sa));
      }
    }
  }
  __syncthreads();
  float T[NJ][4];
#pragma unroll
  for (int j = 0; j < NJ; ++j) T[j][0] = T[j][1] = T[j][2] = T[j][3] = 0.f;
  int acc[KP > 1 ? BW : 1][NJ][4];  // (KP > 1, the later parts: their blocks' sums until T reaches them)
  auto fold = [&](const int (&d)[NJ][4], int b) {  // T = fma(fl(acc_b), s_b(row), T) — dec_k's chain step
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int n0 = 8 * j + 2 * t4;
      const float s0 = n0 < M ? sS[n0 * 8 + b] : 0.f, s1 = n0 + 1 < M ? sS[(n0 + 1) * 8 + b] : 0.f;
      T[j][0] = __fmaf_rn(float(d[j][0]), s0, T[j][0]), T[j][1] = __fmaf_rn(float(d[j][1]), s1, T[j][1]);
      T[j][2] = __fmaf_rn(float(d[j][2]), s0, T[j][2]), T[j][3] = __fmaf_rn(float(d[j][3]), s1, T[j][3]);
    }
  };
#pragma unroll
  for (int bb = 0; bb < BW; ++bb) {
    if (bb >= nbw) break;  // (warp-uniform)
    const int b = bw0 + bb;
    int d[NJ][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int i = bb * 8 + 2 * kk;
      uint32_t e0, e1, f0, f1;
      FT::frag8(buf[2 * kk], L, e0, e1);
      FT::frag8(buf[2 * kk + 1], L, f0, f1);
      if (i + PF < ntw) FT::load(tp + size_t(i + PF) * ks, lane, buf[2 * kk]);
      if (i + 1 + PF < ntw) FT::load(tp + size_t(i + 1 + PF) * ks, lane, buf[2 * kk + 1]);
      if (pfa > 0 && lane < 2 && i + lane + PF + pfa < ntw) l2pf(tp + size_t(i + lane + PF + pfa) * ks, uint32_t(W * 4));
      const uint32_t af[4] = {e0, e1, f0, f1};  // (outputs g / g + 8 × k 4t4 … | 16 + 4t4 …: the turned A)
      const int ko = b * 128 + kk * 32 + 4 * t4;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int n = 8 * j + g;
        uint32_t bf[2] = {0u, 0u};
        if (n < M) {
          const uint8_t* p = opA + size_t(n) * OPS + ko;
          bf[0] = *reinterpret_cast<const uint32_t*>(p), bf[1] = *reinterpret_cast<const uint32_t*>(p + 16);
        }
        if (kk == 0) exl3::mma8_0(d[j], af, bf);
        else exl3::mma8(d[j], af, bf);
      }
    }
    if (kp == 0) {
      fold(d, b);
    } else if constexpr (KP > 1) {
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[bb][j][e] = d[j][e];
    }
  }
  if constexpr (KP > 1) {  // T handed from part p − 1 to part p, in block order
    float* th = tS + size_t(ctl) * NJ * 128 + lane;
    for (int p = 1; p < KP; ++p) {
      if (kp == p - 1)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) th[(j * 4 + e) * 32] = T[j][e];
      __syncthreads();
      if (kp == p) {
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) T[j][e] = th[(j * 4 + e) * 32];
#pragma unroll
        for (int bb = 0; bb < BW; ++bb) {
          if (bb >= nbw) break;
          fold(acc[bb], bw0 + bb);
        }
      }
      __syncthreads();
    }
  }
  if (kp == KP - 1) {  // the split's T of the warp's column tile → z [s][row][col] (D: outputs g / g + 8, rows 2t4 / +1)
    const int col = ct * 16 + g;
    float* Z = a.z + size_t(s) * M * a.out + col;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int n0 = 8 * j + 2 * t4;
      if (n0 < M) Z[size_t(n0) * a.out] = T[j][0], Z[size_t(n0) * a.out + 8] = T[j][2];
      if (n0 + 1 < M) Z[size_t(n0 + 1) * a.out] = T[j][1], Z[size_t(n0 + 1) * a.out + 8] = T[j][3];
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + nb, 1) == a.S * Q - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();  // the column block's other CTAs' T and (s, Σa) are visible
  const size_t gs = size_t(M) * a.out;
  Args e = a;
  for (int r = warp; r < M; r += kWarps) {
    const size_t at = size_t(r) * a.out + nb * 128 + 4 * lane;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sp = 0; sp < a.S; ++sp) {
      const float4 p = __ldcg(reinterpret_cast<const float4*>(a.z + sp * gs + at));
      v[0] = __fadd_rn(v[0], p.x), v[1] = __fadd_rn(v[1], p.y), v[2] = __fadd_rn(v[2], p.z), v[3] = __fadd_rn(v[3], p.w);
    }
    if (!a.rb8 && a.c8 != 0.f) {  // S from the blocks' (s, Σa): quant_k's chains and butterfly, lane 0's value
      const float2* sp = an.opb ? reinterpret_cast<const float2*>(an.opb + size_t(r) * an.opld + a.in)
                                : sab + size_t(r) * nkb;
      float c = 0.f;
      for (int kb = lane; kb < nkb; kb += 32) {
        const float2 u = __ldcg(sp + kb);
        c = __fmaf_rn(u.x, u.y, c);
      }
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) c = __fadd_rn(c, __shfl_xor_sync(~0u, c, m));
      const float S = __shfl_sync(~0u, c, 0);
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = __fmaf_rn(-a.c8, S, v[j]);
      e.c8 = 0.f;  // (applied)
    }
    if (an.ob) a8d_out(an, e, v, lane, r, nb);
    else epi(e, v, lane, r, nb * 128 + 4 * lane);
  }
  if (threadIdx.x == 0) cnt[nb] = 0;  // (the next call of this ws: every count from 0)
}
// P1440's operand pre-pass (gemm8d's calls past a few rows: one quantization a row instead of one a CTA): rows [a: in
// int8][(s_b, fl(Σa_b)): in / 128 float2] — a warp a (row, block), quant_k's rotation and quant8 (the same bits); a
// programmatic dependent that lets gemm8d launch at once (its weight stream before its own wait)
template <class XT>
__global__ void __launch_bounds__(256) quant_r(const XT* x, int ldx, const half* sin, int in, int M, uint8_t* op,
                                               int opld, int xr) {
  pdl_launch(), pdl_wait();
  const int u = int(blockIdx.x) * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, nkb = in / 128;
  if (u >= M * nkb) return;
  const int r = u / nkb, kb = u - r * nkb;
  const XT* xrow = x + size_t(r) * ldx;
  float v[4];
  if (xr) {
    rot128f(xrow, sin, kb * 128, lane, v);
  } else {
    uint32_t h[2];
    exl3::rot128(xrow, sin, kb * 128, lane, h);
    const float2 p = __half22float2(*reinterpret_cast<const half2*>(&h[0]));
    const float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&h[1]));
    v[0] = p.x, v[1] = p.y, v[2] = p2.x, v[3] = p2.y;
  }
  float sc;
  int sa;
  const uint32_t pk = quant8(v, sc, sa);
  uint8_t* o = op + size_t(r) * opld;
  reinterpret_cast<uint32_t*>(o)[kb * 32 + lane] = pk;
  if (lane == 0) reinterpret_cast<float2*>(o + in)[kb] = make_float2(sc, float(sa));
}
// the calls gemm8d takes: 1 … 64 rows, rot_out 128, out a multiple of 128 and ≤ dk's widths (128 counters a call)
bool a8d_takes(const FitqLin& w, int M) { return M >= 1 && M <= 64 && w.rot_out > 1 && w.out % 128 == 0 && w.out <= kOut; }
// FitqModel::a8d's linears (the linear alone, never M: its decode-kind rows are A8 at every M): the ones the model marks
// (FitqLin::a8d) that gemm8d takes — rot_out 128, ≤ dk's widths
bool a8d_shape(const FitqLin& w) { return w.a8d && w.rot_out > 1 && w.out % 128 == 0 && w.out <= kOut; }
// the pieces' column tiles CT (tests: a8d::g_ct): 4 (two parts of the split's blocks a column tile) for the grids under
// two waves of a CTA an SM from 4 rows, else 8 — cold unit µs, Flash TP2 (results/runs/2026-12-29-fitq-a8dec
// logs/unit-u1 / u2): gdp.wo M 4 / 8 / 16 25.3 / 26.3 / 29.0 (CT 8 28.0 / 30.0 / 34.8), the indexer's wq_b 21.7 /
// 22.5 / 28.4 (24.4 / 26.0 / 29.4); the shared w1 / w2 (168 / 176 CTAs) CT 8
// (u3, the weights L2-resident as after the engine's P350 prefetch: gdp.wo M 1 CT 4 14.4 / CT 8 18.2, moe.up 16.3 /
// 22.6 µs — the rule from 1 row)
int a8d_ct(const FitqLin& w, int M) {
  if (a8d::g_ct) return M > 32 ? 8 : a8d::g_ct;
  if (M > 32) return 8;
  return split_ctas(w) < 2 * sms() ? 4 : 8;
}
// the operand pre-pass (tests: a8d::g_pre): from 8 rows, and from 4 on the wide calls (≥ 2048 outputs) — one
// quantization a row instead of one a CTA (unit u2: gdp.wo M 16 29.0 against 36.1, the shared w1 M 4 59.2 / 63.5);
// below, each CTA its own rows (the pre-pass launch costs more: the latent down half M 1 15.5 / 24.7)
bool a8d_pre(const FitqLin& w, int M) {
  return a8d::g_pre >= 0 ? a8d::g_pre == 1 : M >= 8 || (M >= 4 && w.out >= 2048);
}
// P1441 fitq_a8p: a pair w1 → w2 (w1's outputs w2's inputs) through the operand rows — both a8d's linears at M
bool a8p_takes(const FitqLin& w1, const FitqLin& w2, int M) {
  const FitqModel m = fitq_model();
  return m.a8d && m.a8p && a8d_shape(w1) && a8d_shape(w2) && a8d_takes(w1, M) && a8d_takes(w2, M) && w1.out == w2.in &&
         !w1.kcut && !w2.kcut;  // (FitqLin::kcut: fitq_linear / fitq_linear_n only)
}
size_t a8d_op_ld(int in) { return al16(size_t(in) + size_t(in / 128) * 8); }  // a pre-pass operand row
size_t a8d_ws_bytes(const FitqLin& w, int M) {  // the splits' T, the (s, Σa) pairs, the pre-pass operand rows
  M = std::min(M, 64);
  return al16(size_t(nsplit(w.in)) * M * w.out * 4) + al16(size_t(M) * (w.in / 128) * 8) + size_t(M) * a8d_op_ld(w.in);
}
// members b[0 … n) (one code and in; n > 1: one x, ldx and σ_in — fitq_linear_n's set) as one gemm8d launch (the
// operand pre-pass once for all); ws: each member's T and (s, Σa) in turn, then the pre-pass rows
template <class XT>
void run_a8d_n(const Args* b, int n, int code, int M, cudaStream_t st, void* ws, bool xr, const a8d::Args8* ex = nullptr) {
  a8d::Args8 an{};
  if (ex) an = *ex;  // (P1441's operand in / out fields: n 1)
  char* p = static_cast<char*>(ws);
  int ctas = 0, outs = 0;
  FitqLin w{};
  w.in = b[0].in;
  for (int i = 0; i < n; ++i) outs += b[i].out;
  w.out = outs;  // (the rule and the table: the launch's Σ out)
  int CT = a8d_ct(w, M);
  FitqLin w0 = w;
  w0.out = b[0].out;
  bool pre = !an.opb && !b[0].rb8 && a8d_pre(w0, M);  // (x given: the operand pre-pass by the rule — a member's width)
  // P900 tune (FitqModel::tune): the model's table row for this shape and M (CT + 10 · pre; tests' forcings first)
  if (M <= 32 && !a8d::g_ct && a8d::g_pre < 0) {
    const int pk = tune::pick(tune::kFitqA8, code, outs, w.in, 0, M, fitq_model().tune);
    if (pk >= 0) CT = pk % 10, pre = !an.opb && !b[0].rb8 && pk >= 10;
  }
  for (int i = 0; i < n; ++i) {
    an.a[i] = b[i];
    an.a[i].z = reinterpret_cast<float*>(p);
    p += al16(size_t(nsplit(b[i].in)) * M * b[i].out * 4);
    an.sab[i] = reinterpret_cast<float2*>(p);
    p += al16(size_t(M) * (b[i].in / 128) * 8);
    an.c0[i] = ctas, ctas += (b[i].out / 128) * (8 / CT) * nsplit(b[i].in);
  }
  an.c0[n] = ctas, an.n = n;
  an.cnt = counters(ws);
  an.xr = xr ? 1 : 0;
  const Args& base = b[0];
  const int NJ = cdiv(M, 8), nt = std::min(64, base.in / 16);
  // the L2 prefetch: each warp's tiles 16 ahead (unit u2 against all rows at once: gdp.wo M 1 24.2 / 31.1, moe.up 27.7 /
  // 33.4, moe.dh 15.5 / 17.9 µs — tests: g_pfa)
  an.pfa = a8d::g_pfa >= 0 ? a8d::g_pfa : 16;
  if (pre) {
    uint8_t* op = reinterpret_cast<uint8_t*>(p);
    const int ld = int(a8d_op_ld(base.in)), units = M * (base.in / 128);
    launch(quant_r<XT>, dim3(cdiv(units, 8)), dim3(256), 0, st, static_cast<const XT*>(base.x), base.ldx, base.sin,
           base.in, M, op, ld, an.xr);
    an.opb = op, an.opld = ld;
  }
  by_code(code, [&](auto cc) {
    constexpr int Cd = decltype(cc)::value;
    auto go = [&](auto ctv, auto njv) {
      constexpr int C = decltype(ctv)::value, J = decltype(njv)::value;
      const size_t sm = a8d::smem(J, C, nt);
      launch(gemm8d<Cd, XT, C, J>, dim3(ctas), dim3(kThreads), sm, st, an);
    };
    if (NJ > 4) go(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
    else if (CT == 8) {
      if (NJ == 1) go(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
      else if (NJ == 2) go(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
      else if (NJ == 3) go(std::integral_constant<int, 8>{}, std::integral_constant<int, 3>{});
      else go(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
    } else if (CT == 4) {
      if (NJ == 1) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
      else if (NJ == 2) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
      else if (NJ == 3) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{});
      else go(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
    } else {
      if (NJ == 1) go(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
      else if (NJ == 2) go(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
      else if (NJ == 3) go(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
      else go(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
    }
  });
}

// ---- P1406 fitq_dkf: the three-kernel form's finish in the GEMM ----------------------------------------------------
// gemm_n / gemm_n2 store every split's T to ws z [S][M][out] and fin_n reads them back after the whole grid: by then the
// weight stream has pushed them out of the L2 — at Glimmer's gate (S 7) z is 0.3 / 4.5 / 9 / 18 MB at M 1 / 16 / 32 /
// 64, and the cold unit times track weights + 2·z through DRAM (33.2 + 2·z MB at 237 GB/s: 142 / 178 / 216 / 291 µs
// against 156 / 165 / 202 / 272 measured, 2026-12-28-mg15-fitqdec unit-r2). Here gemm_nf: CTA b → split s = b % S
// fastest, then row block rb, then column block nb (a column block's splits run side by side in one wave, their z
// still in the L2), each CTA gemm_n2's stream and chains, T to z as before; the (column block, row block)'s last CTA
// (an atomic count, fk_k's counters) sums the splits' T from +0 in order (__ldcg) and runs the epilogue — fin_n's sums,
// same bits; no fin_n launch. Row blocks of ≤ 3 row tiles (the later blocks' weight reads hit the L2). P1407
// fitq_dk128: calls of 65 … 128 rows the same way, instead of the prompt GEMM (one CTA a 128-column block over all k:
// 78 CTAs for gate). A CTA's row tiles mtc ≤ MT (the last block's may be fewer; xf holds mt).
constexpr int kCntMem = 256;  // (the ring: R ≤ 2 · kCntMem slots — arrivals [R], then gen [R], in a workspace's kCntPer)
// The splits' T go to a ring of R slots (a group = a member's (column block, row block); group j of the call takes slot
// j % R, [S][16 · MT rows][128] fp32): a slot is written again while its lines are still in the L2 — the dead dirty
// lines of [S][M][out] were what the weight stream evicted to the DRAM. Group j's CTAs wait (thread 0, before their T
// stores — after their stream) for slot j % R's previous group j − R to finish (gen[q] counts the slot's finished
// groups in this call; the slot's last group of the call sets it back to 0); group j − R's CTAs have lower block
// indices, so they are resident or done (dispatch in block order) — no deadlock. Arrival counts a slot (cnt[q]).
struct NArg {
  const uint32_t* t;  // streams [in/16][out/16][W]
  const uint4* xf;    // [in/16][mt][32] A fragments (rot_n)
  Args e;             // the epilogue's (s_row, unit, sout, rot, omode, y, ldy), out, M, S
  int KT, mt, RB, gid0;  // gid0: the member's first group in the call
};
struct NArgsN {
  NArg g[kMaxN];
  int c0[kMaxN + 1];
  int n, pfa, R, G, zst;  // R slots, G groups in the call, zst floats a slot
  float* zr;              // the ring
  int* cnt;               // [R] arrivals, then [R] gen
};
template <int MT>
constexpr int nf_pa() {  // A fragments a lane holds ahead (k tiles): 2 at 3 row tiles, else 4
  return MT > 2 ? 2 : 4;
}
// SW (P1409 fitq_dsw): the weight stream by cp.async into a ring of PF tiles a warp in shared memory (one 16-byte copy a
// lane: a tile's W words in one request — the register loads take 2-word tiles in two, coarse and fine words), decoded
// there (FTile::frag16s: the same words, the same values)
template <int CODE, int PF, int MT, int MB, bool SW = false>
__global__ void __launch_bounds__(kThreads, MB) gemm_nf(NArgsN an) {
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW, W = Code<CODE>::W, PA = nf_pa<MT>();
  extern __shared__ uint4 swr[];  // SW: [warp][PF][W] words
  constexpr uint32_t RB8 = 8 * W * 4;  // bytes of a column block's k row: 8 tiles
  static_assert(PF % 8 == 0 && PF % PA == 0, "whole blocks a turn, the A ring aligned");
  __shared__ int last;
  const int bx = int(blockIdx.x);
  NArg a = an.g[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.g[j], base = an.c0[j];
  pdl_launch();  // (as gemm_n)
  const int S = a.e.S, bl = bx - base, s = bl % S, q = bl / S, rb = q % a.RB, nb = q / a.RB;
  const int t0 = rb * MT, mtc = min(MT, a.mt - t0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int kt0 = s * 64, nt = min(64, a.KT - kt0);  // the split's k tiles (a multiple of 8)
  const size_t ks = size_t(a.e.out / 16) * W;        // words between k tiles
  const uint32_t* rp = a.t + size_t(kt0) * ks + size_t(nb) * 8 * W;
  const uint32_t* tp = rp + size_t(warp) * W;
  const int pfa = an.pfa;
  uint32_t buf[SW ? 1 : PF][VW];
  uint32_t* wr = reinterpret_cast<uint32_t*>(swr) + warp * PF * W;
  auto cpw = [&](int d, int i) {
    if (lane < W / 4) cp16(wr + d * W + 4 * lane, tp + size_t(i) * ks + 4 * lane, true);
  };
#pragma unroll
  for (int d = 0; d < PF; ++d) {
    if constexpr (SW) {
      if (d < nt) cpw(d, d);
      cp_commit();
    } else if (d < nt) {
      FT::load(tp + size_t(d) * ks, lane, buf[d]);
    }
  }
  if (threadIdx.x == 0)
    for (int i = PF; i < min(nt, PF + pfa); ++i) l2pf(rp + size_t(i) * ks, RB8);
  const FLane<CODE> L(a16_step(lane));
  pdl_wait();
  const size_t xs = size_t(a.mt) * 32;  // uint4s between k tiles of xf
  const uint4* xa = a.xf + size_t(kt0) * xs + size_t(t0) * 32 + lane;
  uint4 ab[PA][MT];
#pragma unroll
  for (int p = 0; p < PA; ++p)
#pragma unroll
    for (int r = 0; r < MT; ++r)
      ab[p][r] = r < mtc ? xa[size_t(p) * xs + r * 32] : make_uint4(0u, 0u, 0u, 0u);
  float T[MT][2][4] = {};
#pragma unroll 1
  for (int i0 = 0; i0 < nt; i0 += PF) {
#pragma unroll
    for (int bb = 0; bb < PF / 8; ++bb) {
      if (i0 + 8 * bb >= nt) break;  // (warp-uniform: nt a multiple of 8)
      float c[MT][2][4] = {};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int d = 8 * bb + e, i = i0 + d;
        uint32_t b0[2], b1[2];
        if constexpr (SW) {
          cp_wait<PF - 1>();  // (tile i's copy: one group a tile, empty ones past the end)
          __syncwarp();
          FT::frag16s(wr + d * W, L, lane, b0, b1);
          __syncwarp();
          if (i + PF < nt) cpw(d, i + PF);
          cp_commit();
        } else {
          FT::frag16(buf[d], L, lane, b0, b1);
          if (i + PF < nt) FT::load(tp + size_t(i + PF) * ks, lane, buf[d]);
        }
        if (threadIdx.x == 0 && i + PF + pfa < nt) l2pf(rp + size_t(i + PF + pfa) * ks, RB8);
#pragma unroll
        for (int r = 0; r < MT; ++r) {
          if (r >= mtc) break;  // (CTA-uniform)
          const uint4 av = ab[d % PA][r];
          const uint32_t af[4] = {av.x, av.y, av.z, av.w};
          exl3::mma(c[r][0], af, b0);
          exl3::mma(c[r][1], af, b1);
        }
        if (i + PA < nt)
#pragma unroll
          for (int r = 0; r < MT; ++r)
            if (r < mtc) ab[d % PA][r] = xa[size_t(i + PA) * xs + r * 32];
      }
#pragma unroll
      for (int r = 0; r < MT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 4; ++j) T[r][h][j] = __fadd_rn(T[r][h][j], c[r][h][j]);
    }
  }
  const int M = a.e.M;
  const int gj = a.gid0 + nb * a.RB + rb, sl = gj % an.R, kq = gj / an.R;
  int* cnt = an.cnt + sl;
  int* gen = an.cnt + an.R + sl;
  if (kq > 0) {  // slot sl's previous group (gj − R) finished
    if (threadIdx.x == 0)
      while (atomicAdd(gen, 0) < kq) __nanosleep(64);
    __syncthreads();
  }
  float* zq = an.zr + size_t(sl) * an.zst;  // [S][16 · MT][128]
  constexpr int RS = 16 * MT;
  {
    float* Z = zq + size_t(s) * RS * 128 + warp * 16 + 2 * t4;
#pragma unroll
    for (int r = 0; r < MT; ++r) {
      const int m = (t0 + r) * 16 + g, ml = r * 16 + g;
      if (r < mtc && m < M) {
        *reinterpret_cast<float2*>(Z + ml * 128) = make_float2(T[r][0][0], T[r][0][1]);
        *reinterpret_cast<float2*>(Z + ml * 128 + 8) = make_float2(T[r][1][0], T[r][1][1]);
      }
      if (r < mtc && m + 8 < M) {
        *reinterpret_cast<float2*>(Z + (ml + 8) * 128) = make_float2(T[r][0][2], T[r][0][3]);
        *reinterpret_cast<float2*>(Z + (ml + 8) * 128 + 8) = make_float2(T[r][1][2], T[r][1][3]);
      }
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt, 1) == S - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();  // the other splits' T are visible
  const int m1 = min(M, (t0 + mtc) * 16), col = nb * 128 + 4 * lane;
  for (int r = t0 * 16 + warp; r < m1; r += kWarps) {  // fin_n's sum from +0 over the splits in order, its epilogue
    const float* zp = zq + (r - t0 * 16) * 128 + 4 * lane;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < S; ++k) {
      const float4 p = __ldcg(reinterpret_cast<const float4*>(zp + size_t(k) * RS * 128));
      v[0] = __fadd_rn(v[0], p.x), v[1] = __fadd_rn(v[1], p.y), v[2] = __fadd_rn(v[2], p.z), v[3] = __fadd_rn(v[3], p.w);
    }
    epi(a.e, v, lane, r, col);
  }
  __syncthreads();  // every read of the slot done
  if (threadIdx.x == 0) {
    *cnt = 0;
    __threadfence();
    atomicExch(gen, gj + an.R >= an.G ? 0 : kq + 1);  // (the slot's last group of the call: back to 0 for the next)
  }
}
template <class XT>
void run_nf(const Mem* c, int n, int M, cudaStream_t st, void* ws) {
  RArgsN r{};
  NArgsN g{};
  // row blocks of ≤ 3 row tiles (4 → 2 × 2, 7 / 8 → 3 × 3): measured ahead of 4 a CTA at 64 and 128 rows (test_fitqd_dec.py
  // --nfcfg, 2026-12-28-mg15-fitq-c4 u6: q ‖ k ‖ v ‖ gate M 64 175 → 163 µs, attn.o fq6 88 → 77–80, down 307 → 302;
  // M 128 down 593 → 513, attn.o 150 → 125; gate fq4 M 128 the one loss, 405 → 445)
  const int mt = cdiv(M, kRows), RB = cdiv(mt, g_mtb == 2 ? 2 : 3), MT = cdiv(mt, RB);
  char* p = static_cast<char*>(ws);
  int units = 0, ctas = 0, code = c[0].w->code, groups = 0, smax = 1;
  size_t have = 0;  // the bytes the caller holds (fitq_ws_bytes(_n) ≥ ws_bytes_n)
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    uint32_t* xf = reinterpret_cast<uint32_t*>(p);
    p += (xf_bytes(w, M) + 255) / 256 * 256;
    have += (ws_bytes(w, M) + 255) / 256 * 256;
    r.r[i] = RArgs{c[i].x, w.sin, xf, c[i].ldx, w.in, M, mt};
    r.u0[i] = units, units += kRows * mt * (w.in / 128);
    NArg& a = g.g[i];
    a.t = w.streams, a.xf = reinterpret_cast<const uint4*>(xf);
    a.e = Args{};
    a.e.t = w.streams, a.e.s_row = w.s_row, a.e.sin = w.sin, a.e.sout = w.sout, a.e.unit = w.unit;
    a.e.in = w.in, a.e.out = w.out, a.e.M = M, a.e.ldx = c[i].ldx, a.e.ldy = c[i].ldy ? c[i].ldy : w.out;
    a.e.S = nsplit(w.in), a.e.omode = c[i].omode, a.e.rot = w.rot_out > 1, a.e.y = c[i].y;
    a.KT = w.in / 16, a.mt = mt, a.RB = RB, a.gid0 = groups;
    groups += (w.out / 128) * RB, smax = std::max(smax, a.e.S);
    g.c0[i] = ctas, ctas += split_ctas(w) * RB;
  }
  // the ring: at most what the workspace holds after the A fragments, ≤ 2 · kCntMem slots
  const size_t used = size_t(p - static_cast<char*>(ws));
  g.zst = smax * 16 * MT * 128;
  const int fit = int((have - std::min(have, used)) / (size_t(g.zst) * 4));
  // (twice the groups 2 CTAs an SM hold, the ring ≤ 4 MB of the L2's 24)
  const int r4 = int((size_t(4) << 20) / (size_t(g.zst) * 4));
  g.R = std::max(1, std::min({groups, 2 * (2 * sms() / smax + 1), r4, fit, 2 * kCntMem}));
  if (g_ring > 0) g.R = std::max(1, std::min({groups, g_ring, fit, 2 * kCntMem}));  // (tests)
  g.G = groups, g.zr = reinterpret_cast<float*>(p), g.cnt = counters(ws);
  r.u0[n] = units, r.n = n, r.units = units;
  launch(rot_n<XT>, dim3(cdiv(units, RW * RU)), dim3(32 * RW), 0, st, r);
  g.c0[n] = ctas, g.n = n, g.pfa = g_pfa;
  // CTAs an SM at 1 row tile: PF 16 at 2 an SM when they hold the grid in one wave, else PF 8 at 3 (attn.o's 104 CTAs
  // at 8 rows 54.0 → 51.1 µs); 2 an SM at 2 row tiles (3 measured no faster: u6) and at 3
  const int mb = g_mb ? g_mb : MT == 1 ? (ctas <= 2 * sms() ? 2 : 3) : 2;
  const int pf = g_pf == 8 || g_pf == 16 ? g_pf : MT == 1 && mb == 2 ? 16 : 8;
  // P1409 fitq_dsw: the weight ring at 4 row tiles (2 blocks of 2; u9 cold µs at M 64, register form → ring: down fq4p5
  // 307 → 263, gate fq4p5 307 → 272, attn.o fq6 81 → 73, q ‖ k ‖ v ‖ gate 159 → 148; at 1 … 48 rows no faster)
  if (g_lv || (g_force == 0 && mt == 4 && fitq_model().dsw)) {  // (tests: lv 1 / 2, PF 8 / 16 at 2 row tiles)
    by_code(code, [&](auto cc) {
      constexpr int Cd = decltype(cc)::value, W = Code<Cd>::W;
      const size_t s8 = size_t(kWarps) * 8 * W * 4, s16 = 2 * s8;
      if (MT == 3) launch(gemm_nf<Cd, 8, 3, 2, true>, dim3(ctas), dim3(kThreads), s8, st, g);
      else if (MT == 2 && g_lv == 2) launch(gemm_nf<Cd, 16, 2, 2, true>, dim3(ctas), dim3(kThreads), s16, st, g);
      else if (MT == 2) launch(gemm_nf<Cd, 8, 2, 2, true>, dim3(ctas), dim3(kThreads), s8, st, g);
      else if (mb == 3) launch(gemm_nf<Cd, 8, 1, 3, true>, dim3(ctas), dim3(kThreads), s8, st, g);
      else launch(gemm_nf<Cd, 16, 1, 2, true>, dim3(ctas), dim3(kThreads), s16, st, g);
    });
    return;
  }
  by_code(code, [&](auto cc) {
    constexpr int Cd = decltype(cc)::value;
    if (MT == 3) launch(gemm_nf<Cd, 8, 3, 2>, dim3(ctas), dim3(kThreads), 0, st, g);
    else if (MT == 2) launch(gemm_nf<Cd, 8, 2, 2>, dim3(ctas), dim3(kThreads), 0, st, g);
    else if (pf == 16) launch(gemm_nf<Cd, 16, 1, 2>, dim3(ctas), dim3(kThreads), 0, st, g);
    else launch(gemm_nf<Cd, 8, 1, 3>, dim3(ctas), dim3(kThreads), 0, st, g);
  });
}
// P1406 on (or force 17): the three-kernel form's calls by run_nf
// P1406's calls (or force 17: any of dk's), from the engine's verify steps (2026-12-28-mg15-fitq-c4 measure-w2 [parts]
// against 2026-12-28-mg15-fitqdec's, TP2, ms a step): past 64 rows always (the three-kernel form stops at 64); the
// calls of ≥ 3 K1024 splits at 13 … 48 rows (single calls from 13, fitq_linear_n groups from 33: B 4 at 32 rows ffn.gu
// 22.60 → 19.64, ffn.down 12.05 → 11.41, q ‖ k ‖ v ‖ gate 6.88 → 6.76, at 48 7.55 / 12.28 against 8.18 / 13.62; ≤ 8
// rows and the groups at 20 … 28 slower: down 1 row 9.74 → 10.75, q ‖ k ‖ v ‖ gate 20 rows 6.19 → 6.45); attn.o's
// 2 splits never (17 … 64 rows 0.3–0.4 ms slower: little z, the finish in one CTA a column block); 49 … 64 rows only
// with P1409 (the register form: down 15.64 → 16.30)
bool nf_take(const Mem* c, int n, int M) {
  if (g_force == 17) return true;
  if (g_force != 0 || !fitq_model().dkf) return false;
  if (M > kMaxRows64) return true;
  if (M <= 12 || nsplit(c[0].w->in) < 3) return false;
  if (M > 48) return fitq_model().dsw;  // (49 … 64 with P1409's weight ring only)
  return M > 32 || n == 1;
}
// P1407's single calls stop at 96 rows: above, the prompt GEMM (its 128-row tile, one CTA a column block) measured
// ahead (B 8 at 104 … 128 rows: ffn.gu 39.4–40.5 against 48.3–51.4 ms, attn.o 6.7–6.9 against 7.1–7.4); fitq_linear_n
// groups to 128 (q ‖ k ‖ v ‖ gate 104 rows 34.0 → 13.7: the prompt GEMM a member each, k and v one CTA)
constexpr int kMaxRows1 = 6 * kRows;

// ---- P1408 fitq_dcs: the column-serial form (no split partials) ------------------------------------------------------
// gemm_nf's knockouts (test_fitqd_dec.py --ko, 2026-12-28-mg15-fitq-c4 u2): with the MMA, the decode and the A loads
// all taken out, gate fq4 still costs 150 / 191 / 270 / 408 µs at M 1 / 32 / 64 / 128 (full: 147 / 193 / 286 / 473) —
// the rows' cost is the splits' T: S · M · out fp32 written (dirty lines the weight stream evicts to the DRAM) and read
// back, not the MMA. Here gemm_cs: CTA = column block nb (8 warps, warp w its column tile) × row block rb, every split
// in turn (dec_k's serial order): per 128-block gemm_n2's chain from +0 (the same stream: PF tiles in registers before
// the wait, L2 bulk prefetches pfa k rows ahead; A fragments from rot_n's xf through L1), the split's T in registers,
// the total v = ((+0 + T_0) + T_1) + … in shared memory (each lane its own slots: [warp][lane][MT][2][4], no barrier
// until the end); then the epilogue rows (a warp a row's 128 columns read from the slots) — dec_k serial's sums: same
// bits; no z, no finish launch. Calls of ≤ 4 row tiles in one row block (all rows a CTA: the weights read once);
// 65 … 128 rows in 2 (the second's weight reads hit the L2). Grid = Σ column blocks × row blocks (gate 78, down / o 52,
// q ‖ k ‖ v ‖ gate 34 at ≤ 64 rows): fewer CTAs than SM slots — each needs out / 128 of the bandwidth, the L2 prefetch
// carries the depth.
struct CArg {
  const uint32_t* t;  // streams [in/16][out/16][W]
  const uint4* xf;    // [in/16][mt][32] A fragments (rot_n)
  Args e;             // the epilogue's (s_row, unit, sout, rot, omode, y, ldy), out, M
  int KT, mt, RB;
};
struct CArgsN {
  CArg g[kMaxN];
  int c0[kMaxN + 1];
  int n, pfa;
};
template <int MT>
struct CsCfg {  // A fragments a lane holds ahead (k tiles); the slots' bytes
  static constexpr int PA = MT <= 2 ? 4 : MT == 3 ? 2 : 1;
  static constexpr int SMEM = kWarps * 32 * MT * 8 * 4;
};
template <int CODE, int PF, int MT, int MB>
__global__ void __launch_bounds__(kThreads, MB) gemm_cs(CArgsN an) {
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW, W = Code<CODE>::W, PA = CsCfg<MT>::PA;
  constexpr uint32_t RB8 = 8 * W * 4;  // bytes of a column block's k row: 8 tiles
  static_assert(PF % 8 == 0 && PF % PA == 0, "whole blocks a turn, the A ring aligned");
  extern __shared__ float vs[];  // [warp][lane][MT][2][4]: v
  const int bx = int(blockIdx.x);
  CArg a = an.g[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.g[j], base = an.c0[j];
  pdl_launch();  // (as gemm_n)
  const int bl = bx - base, rb = bl % a.RB, nb = bl / a.RB;
  const int t0 = rb * MT, mtc = min(MT, a.mt - t0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KT = a.KT, out = a.e.out;
  const size_t ks = size_t(out / 16) * W;  // words between k tiles
  const uint32_t* rp = a.t + size_t(nb) * 8 * W;
  const uint32_t* tp = rp + size_t(warp) * W;
  const int pfa = an.pfa;
  uint32_t buf[PF][VW];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < KT) FT::load(tp + size_t(d) * ks, lane, buf[d]);
  if (threadIdx.x == 0)
    for (int i = PF; i < min(KT, PF + pfa); ++i) l2pf(rp + size_t(i) * ks, RB8);
  const FLane<CODE> L(a16_step(lane));
  float* v = vs + (warp * 32 + lane) * MT * 8;
#pragma unroll
  for (int u = 0; u < MT * 8; ++u) v[u] = 0.f;
  pdl_wait();
  const size_t xs = size_t(a.mt) * 32;  // uint4s between k tiles of xf
  const uint4* xa = a.xf + size_t(t0) * 32 + lane;
  uint4 ab[PA][MT];
#pragma unroll
  for (int p = 0; p < PA; ++p)
#pragma unroll
    for (int r = 0; r < MT; ++r) ab[p][r] = r < mtc ? xa[size_t(p) * xs + r * 32] : make_uint4(0u, 0u, 0u, 0u);
  float T[MT][2][4] = {};
#pragma unroll 1
  for (int i0 = 0; i0 < KT; i0 += PF) {
#pragma unroll
    for (int bb = 0; bb < PF / 8; ++bb) {
      const int ib = i0 + 8 * bb;  // the block's first k tile
      if (ib >= KT) break;         // (warp-uniform: KT a multiple of 8)
      float c[MT][2][4] = {};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int d = 8 * bb + e, i = ib + e;
        uint32_t b0[2], b1[2];
        FT::frag16(buf[d], L, lane, b0, b1);
        if (i + PF < KT) FT::load(tp + size_t(i + PF) * ks, lane, buf[d]);
        if (threadIdx.x == 0 && i + PF + pfa < KT) l2pf(rp + size_t(i + PF + pfa) * ks, RB8);
#pragma unroll
        for (int r = 0; r < MT; ++r) {
          if (r >= mtc) break;  // (CTA-uniform)
          const uint4 av = ab[d % PA][r];
          const uint32_t af[4] = {av.x, av.y, av.z, av.w};
          exl3::mma(c[r][0], af, b0);
          exl3::mma(c[r][1], af, b1);
        }
        if (i + PA < KT)
#pragma unroll
          for (int r = 0; r < MT; ++r)
            if (r < mtc) ab[d % PA][r] = xa[size_t(i + PA) * xs + r * 32];
      }
#pragma unroll
      for (int r = 0; r < MT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 4; ++j) T[r][h][j] = __fadd_rn(T[r][h][j], c[r][h][j]);
      if (((ib >> 3) & 7) == 7 || ib + 8 >= KT) {  // a K1024 split ends: v += T, T = +0
#pragma unroll
        for (int r = 0; r < MT; ++r)
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float& vv = v[r * 8 + h * 4 + j];
              vv = __fadd_rn(vv, T[r][h][j]), T[r][h][j] = 0.f;
            }
      }
    }
  }
  __syncthreads();  // every lane's v in its slots
  const int M = a.e.M, m1 = min(M, (t0 + mtc) * 16);
  for (int m = t0 * 16 + warp; m < m1; m += kWarps) {  // the row's 128 columns from the slots, then the epilogue
    const int ml = m - t0 * 16, r = ml >> 4, rg = ml & 7, jh = (ml >> 3) & 1;
    float q[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int cc = 4 * lane + u, w = cc >> 4, h = (cc >> 3) & 1, tq = (cc >> 1) & 3, j = 2 * jh + (cc & 1);
      q[u] = vs[(w * 32 + rg * 4 + tq) * MT * 8 + r * 8 + h * 4 + j];
    }
    epi(a.e, q, lane, m, nb * 128 + 4 * lane);
  }
}
template <class XT>
void run_cs(const Mem* c, int n, int M, cudaStream_t st, void* ws) {
  RArgsN r{};
  CArgsN g{};
  const int mt = cdiv(M, kRows), RB = cdiv(mt, 4), MT = cdiv(mt, RB);
  char* p = static_cast<char*>(ws);
  int units = 0, ctas = 0, code = c[0].w->code;
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    uint32_t* xf = reinterpret_cast<uint32_t*>(p);
    p += (xf_bytes(w, M) + 255) / 256 * 256;
    r.r[i] = RArgs{c[i].x, w.sin, xf, c[i].ldx, w.in, M, mt};
    r.u0[i] = units, units += kRows * mt * (w.in / 128);
    CArg& a = g.g[i];
    a.t = w.streams, a.xf = reinterpret_cast<const uint4*>(xf);
    a.e = Args{};
    a.e.t = w.streams, a.e.s_row = w.s_row, a.e.sin = w.sin, a.e.sout = w.sout, a.e.unit = w.unit;
    a.e.in = w.in, a.e.out = w.out, a.e.M = M, a.e.ldx = c[i].ldx, a.e.ldy = c[i].ldy ? c[i].ldy : w.out;
    a.e.S = nsplit(w.in), a.e.omode = c[i].omode, a.e.rot = w.rot_out > 1, a.e.y = c[i].y;
    a.KT = w.in / 16, a.mt = mt, a.RB = RB;
    g.c0[i] = ctas, ctas += (w.out / 128) * RB;
  }
  r.u0[n] = units, r.n = n, r.units = units;
  launch(rot_n<XT>, dim3(cdiv(units, RW * RU)), dim3(32 * RW), 0, st, r);
  g.c0[n] = ctas, g.n = n, g.pfa = g_pfa;
  by_code(code, [&](auto cc) {  // (PF 16 at 1 / 2 row tiles: fewer CTAs than SM slots, a deeper register stream each)
    constexpr int Cd = decltype(cc)::value;
    if (MT == 4) launch(gemm_cs<Cd, 8, 4, 2>, dim3(ctas), dim3(kThreads), CsCfg<4>::SMEM, st, g);
    else if (MT == 3) launch(gemm_cs<Cd, 8, 3, 2>, dim3(ctas), dim3(kThreads), CsCfg<3>::SMEM, st, g);
    else if (MT == 2) launch(gemm_cs<Cd, 16, 2, 2>, dim3(ctas), dim3(kThreads), CsCfg<2>::SMEM, st, g);
    else launch(gemm_cs<Cd, 16, 1, 2>, dim3(ctas), dim3(kThreads), CsCfg<1>::SMEM, st, g);
  });
}
// P1408's calls (or force 25: any of dk's): 17 … 64 rows of 1-word tiles (fq4 and below) on ≥ 64 column blocks — where
// it measured ahead of P1406 (u6, gate fq4 6656 → 9984: M 24 / 32 / 40 / 48 / 64 165 / 161 / 174 / 175 / 228 µs against
// 177 / 174 / 196 / 221 / 266); behind it on 2-word tiles and on the narrower grids (one CTA a column block: 52 or 34
// CTAs on 48 SMs)
bool cs_take(const Mem* c, int n, int M) {
  if (g_force == 25) return true;
  if (g_force != 0 || !fitq_model().dcs || M <= kRows || M > kMaxRows64) return false;
  int nb = 0;
  for (int i = 0; i < n; ++i) {
    if (fitq_words(c[i].w->code) > 32) return false;
    nb += c[i].w->out / 128;
  }
  return nb >= 64;
}

// ---- P1411 fitq_dws: column blocks in one wave, warp-specialized, the turned MMA ------------------------------------
// One CTA an SM: CTA = a member's run of 128-column blocks (its blocks split evenly over the CTAs it gets: 1 or 2 each;
// gate / up 78 over 48, down / attn.o 52 over 48, q ‖ k ‖ v ‖ gate 34) over the whole k in order (dec_k serial's sums:
// per 128-block a chain from +0, per K1024 split T = ((+0 + c_0) + c_1) + …, v = ((+0 + T_0) + T_1) + … in registers —
// no split partials, no finish kernel), every CTA at about the same k row. Roles:
//   · a producer warp (lane 0) brings each pair of k tiles as bulk copies into a ring of nst stages on mbarriers (full:
//     the bytes landed; empty: the consumer warps left the stage) — the CTA's run of each of the two k rows (one copy
//     each: 8 or 16 tiles, contiguous, starting on a 128-byte line: 8 · W words a block) and rot_n's A fragments of the
//     two k tiles (all mt row tiles: contiguous); the first stages' weights before griddepcontrol.wait, their
//     fragments after it; the copies .shared::cta (the hardware copy UBLKCP: no driver routine, no stack growth —
//     kernels/latent/dev.cuh);
//   · a consumer warp a column tile decodes it from shared memory (FTile::frag16s: the same words, the same values) and
//     multiplies with the weights as the MMA's M side (the turned MMA): A = the tile's 16 outputs × 16 k — frag16s's
//     b0 / b1 as {b0[0], b1[0], b0[1], b1[1]}, the same registers —, B = 8 rows × 16 k of rot_n's fragments (row tile
//     R: {x, z} its rows 0–7, {y, w} rows 8–15): ⌈M / 8⌉ MMAs a tile instead of 2 · ⌈M / 16⌉, each output the same
//     products at the same k positions into the same chain;
//   · then the v of the CTA's blocks through shared memory (the ring, free by then) and the epilogue a warp a row.
// Same bits as the decode kernel (test_fitqd_dec.py --wcko: == at M 1 … 64 — gemm_wc's calls to 40 —, every output
// mode, fitq_linear_n). Its tile form gemm_wt (below) for the calls whose blocks do not spread evenly.
// Measured on the way (cold unit, 2026-12-28-mg15-fitq-ws): CTAs of one K1024 split (u1) streamed 1.09 … 1.18× the floor
// alone where a TMA probe of 1152-byte line-aligned pieces of the same k rows streamed 0.97 … 0.99× (u4); the L2
// prefetch past the ring cost 2 … 5 % (u4); runs that start inside a 128-byte line 3 … 8 % (u6); clusters of 4 CTAs
// with the totals exchanged in distributed shared memory ran 1.2 … 1.9× (u8: not kept).
namespace dws {
constexpr int kKps = 2, kMaxB = 2, kMaxW = 8 * kMaxB, kSmem = 99 * 1024 - 256;  // k tiles a stage; blocks / warps a CTA
constexpr int kVS = 132;  // fp32 row stride of the totals in shared memory
__device__ __forceinline__ uint32_t sa(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(sa(dst)),
               "l"(src), "r"(bytes), "r"(sa(bar))
               : "memory");
}
struct Mb {
  const uint32_t* t;  // streams [in/16][out/16][W]
  const uint4* xf;    // rot_n's fragments [in/16][mt][32]
  Args e;             // the epilogue's (s_row, unit, sout, rot, omode, y, ldy), out, M
  int nc;             // CTAs of the member
  int bo, nb;         // its 128-column blocks [bo, bo + nb) (P1420's pieces; else 0, out / 128) — k rows out / 16 tiles
};
struct ArgsW {
  Mb m[kMaxN];
  int c0[kMaxN + 1];
  int n, KT, nst, wbs, pfa;  // members, k tiles, ring stages, smem bytes of a stage's k row (the widest CTA's)
};
}  // namespace dws
// KO (tests, FITQ_TEST_KO builds: timing only): 1 no MMA, 2 the stream alone (consumers only wait and leave), 5 no
// consumers and no A copies (the producer waits for a stage's bytes before it reuses it)
template <int CODE, int NJ, int KO = 0>
__global__ void __launch_bounds__(32 * (dws::kMaxW + 1), 1) gemm_wc(dws::ArgsW an) {
  using FT = FTile<CODE>;
  constexpr int W = Code<CODE>::W, MT = (NJ + 1) / 2, TB = W * 4, AB = MT * 512, KP = dws::kKps;
  extern __shared__ __align__(128) uint8_t smw[];
  const int bx = int(blockIdx.x);
  dws::Mb a = an.m[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.m[j], base = an.c0[j];
  pdl_launch();  // (as gemm_n)
  const int NBm = a.nb, jc = bx - base;  // (the member's blocks a.bo … : a P1420 piece, else all)
  const int b0 = a.bo + int(long(jc) * NBm / a.nc), b1 = a.bo + int(long(jc + 1) * NBm / a.nc);
  // (P1430: a rot_out 1 linear's last block may hold fewer than 8 tiles — its missing tiles neither copied nor decoded)
  const int nw = min(8 * b1, a.e.out / 16) - 8 * b0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int KT = an.KT, ns = KT / KP, nst = an.nst, wbs = an.wbs, SB = KP * (wbs + AB);
  // the barriers past both the ring and the totals' area (run_wc's layout; bmax = the widest CTA's blocks)
  const size_t boff = max(size_t(nst) * SB, size_t(wbs / (8 * TB)) * a.e.M * dws::kVS * 4);
  uint64_t* full = reinterpret_cast<uint64_t*>(smw + boff);
  uint64_t* empty = full + nst;
  if (threadIdx.x == 0) {
    for (int i = 0; i < nst; ++i) latent::mb_init(full + i, 1), latent::mb_init(empty + i, nw);
    latent::mb_fence_init();
  }
  __syncthreads();
  float v[NJ][4] = {};
  if (warp == nw) {  // the producer
    if (lane == 0) {
      constexpr bool ACP = KO != 5, HS = KO != 5;
      const size_t kb = size_t(a.e.out / 16) * TB;  // bytes between k rows
      const uint8_t* wp = reinterpret_cast<const uint8_t*>(a.t) + size_t(b0) * 8 * TB;
      const uint8_t* ap = reinterpret_cast<const uint8_t*>(a.xf);
      const uint32_t rb = uint32_t(nw * TB), sb = uint32_t(KP * (rb + (ACP ? AB : 0)));  // (this CTA's bytes a stage)
      const int n0 = min(nst, ns), pfa = an.pfa;
      auto wcopy = [&](int i) {
        uint8_t* d = smw + size_t(i % nst) * SB;
        latent::mb_expect(full + i % nst, sb);
#pragma unroll
        for (int q = 0; q < KP; ++q) dws::bulk(d + q * wbs, wp + size_t(i * KP + q) * kb, rb, full + i % nst);
      };
      auto acopy = [&](int i) {
        if constexpr (ACP)
          dws::bulk(smw + size_t(i % nst) * SB + KP * wbs, ap + size_t(i) * KP * AB, KP * AB, full + i % nst);
      };
      for (int i = 0; i < n0; ++i) wcopy(i);
      for (int r = n0 * KP; r < min(KT, n0 * KP + pfa); ++r) l2pf(reinterpret_cast<const uint32_t*>(wp + size_t(r) * kb), rb);
      pdl_wait();
      for (int i = 0; i < n0; ++i) acopy(i);
      for (int i = n0; i < ns; ++i) {
        if constexpr (HS) latent::mb_wait(empty + i % nst, uint32_t((i / nst) - 1) & 1u);  // the consumers left it
        else latent::mb_wait(full + i % nst, uint32_t((i / nst) - 1) & 1u);
        wcopy(i), acopy(i);
#pragma unroll
        for (int q = 0; q < KP; ++q) {
          const int r = i * KP + q + pfa;  // (pfa k rows past the copies, one a k tile; 0: none)
          if (pfa && r < KT) l2pf(reinterpret_cast<const uint32_t*>(wp + size_t(r) * kb), rb);
        }
      }
      if constexpr (!HS)
        for (int i = max(0, ns - nst); i < ns; ++i) latent::mb_wait(full + i % nst, uint32_t(i / nst) & 1u);
    }
  } else if (warp < nw && KO != 5) {  // a consumer: column tile 8 · b0 + warp of the member
    const FLane<CODE> L(a16_step(lane));
    float c[NJ][4], T[NJ][4] = {};
#pragma unroll 1
    for (int i = 0; i < ns; ++i) {
      const int st = i % nst;
      latent::mb_wait(full + st, uint32_t(i / nst) & 1u);
      const uint8_t* sp = smw + size_t(st) * SB;
      if ((i & 3) == 0)  // a 128-block's first stage (KP 2: 4 stages a block): its chains from +0
#pragma unroll
        for (int j = 0; j < NJ; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
      for (int q = 0; q < KP; ++q) {
        uint32_t b0r[2] = {0u, 0u}, b1r[2] = {0u, 0u};
        if constexpr (KO < 2) FT::frag16s(reinterpret_cast<const uint32_t*>(sp + q * wbs + warp * TB), L, lane, b0r, b1r);
        const uint32_t af[4] = {b0r[0], b1r[0], b0r[1], b1r[1]};
        const uint4* xa = reinterpret_cast<const uint4*>(sp + KP * wbs + q * AB) + lane;
#pragma unroll
        for (int R = 0; R < MT; ++R) {
          if constexpr (KO == 0) {
            const uint4 u = xa[R * 32];
            const uint32_t r0[2] = {u.x, u.z}, r1[2] = {u.y, u.w};
            exl3::mma(c[2 * R], af, r0);
            if (2 * R + 1 < NJ) exl3::mma(c[2 * R + 1], af, r1);
          } else if constexpr (KO == 1) {
            const uint4 u = xa[R * 32];
            c[2 * R][0] += __uint_as_float(af[0] ^ af[1] ^ af[2] ^ af[3] ^ u.x ^ u.y ^ u.z ^ u.w);
          }
        }
      }
      __syncwarp();
      if (lane == 0) latent::mb_arrive(empty + st);
      if ((i & 3) == 3) {  // a 128-block ends: T += c; a K1024 split (32 stages) or k ends: v += T, T = +0
        const bool se = ((i + 1) & 31) == 0 || i + 1 == ns;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            T[j][e] = __fadd_rn(T[j][e], c[j][e]);
            if (se) v[j][e] = __fadd_rn(v[j][e], T[j][e]), T[j][e] = 0.f;
          }
      }
    }
  }
  // the totals into shared memory ([block][row][kVS], the ring's bytes: every stage consumed, every copy landed), then
  // a warp a (block, row): its 128 columns' epilogue
  const int M = a.e.M;
  __syncthreads();
  float* vs = reinterpret_cast<float*>(smw);
  if (warp < nw) {  // D of the turned MMA: d0 / d1 output g, rows 8j + 2t4 (+1); d2 / d3 output g + 8
    float* Z = vs + size_t(warp >> 3) * M * dws::kVS + (warp & 7) * 16 + g;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int m = 8 * j + 2 * t4;
      if (m < M) Z[m * dws::kVS] = v[j][0], Z[m * dws::kVS + 8] = v[j][2];
      if (m + 1 < M) Z[(m + 1) * dws::kVS] = v[j][1], Z[(m + 1) * dws::kVS + 8] = v[j][3];
    }
  }
  __syncthreads();
  const int nwarps = int(blockDim.x) >> 5, items = (b1 - b0) * M;
  for (int it = warp; it < items; it += nwarps) {
    const int bl = it / M, r = it - bl * M;
    const float4 p = *reinterpret_cast<const float4*>(vs + size_t(it) * dws::kVS + 4 * lane);
    float vv[4] = {p.x, p.y, p.z, p.w};
    epi(a.e, vv, lane, r, (b0 + bl) * 128 + 4 * lane);
  }
}
int g_wcko = 0, g_wcpfa = 0;  // tests: gemm_wc's knockouts (FITQ_TEST_KO builds); its L2 prefetch depth (k rows past the
                              // ring, 0: none — the stream alone at M 8, u4: gate fq4p5 pfa 0 / 16 / 48 164.7 / 168.2 /
                              // 172.2 µs, down 162.2 / 163.5 / 172.2)
// piece (P1420, n 1): blocks [bo, bo + nbp) of the member (nbp 0: all of them); rot false: rot_n's fragments in ws already
// (an earlier piece of the same call)
template <class XT>
void run_wc(const Mem* c, int n, int M, cudaStream_t st, void* ws, int bo = 0, int nbp = 0, bool rot = true) {
  RArgsN r{};
  dws::ArgsW g{};
  const int mt = cdiv(M, kRows), nj = cdiv(M, 8), C = sms();
  char* p = static_cast<char*>(ws);
  int units = 0, code = c[0].w->code, NB = 0;
  auto nbm = [&](int i) { return n == 1 && nbp ? nbp : cdiv(c[i].w->out, 128); };  // (P1430: a short last block)
  for (int i = 0; i < n; ++i) NB += nbm(i);
  // CTAs a member: its share of the SMs (≥ 1, ≤ its blocks), the members' sum ≤ C; then ≤ 2 blocks a CTA (wc_can)
  int ctas = 0, left = C, bmax = 1;
  for (int i = 0; i < n; ++i) {
    const int nb = nbm(i), rest = n - 1 - i;
    int nc = std::max(1, std::min(nb, int(long(C) * nb / NB)));
    nc = std::max(1, std::min(nc, left - rest));
    g.m[i].nc = nc, left -= nc;
    bmax = std::max(bmax, cdiv(nb, nc));
  }
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    uint32_t* xf = reinterpret_cast<uint32_t*>(p);
    p += (ws_bytes(w, M) + 255) / 256 * 256;
    r.r[i] = RArgs{c[i].x, w.sin, xf, c[i].ldx, w.in, M, mt};
    r.u0[i] = units, units += kRows * mt * (w.in / 128);
    dws::Mb& a = g.m[i];
    a.t = w.streams, a.xf = reinterpret_cast<const uint4*>(xf), a.bo = n == 1 ? bo : 0, a.nb = nbm(i);
    a.e = Args{};
    a.e.t = w.streams, a.e.s_row = w.s_row, a.e.sin = w.sin, a.e.sout = w.sout, a.e.unit = w.unit;
    a.e.in = w.in, a.e.out = w.out, a.e.M = M, a.e.ldx = c[i].ldx, a.e.ldy = c[i].ldy ? c[i].ldy : w.out;
    a.e.S = nsplit(w.in), a.e.omode = c[i].omode, a.e.rot = w.rot_out > 1, a.e.y = c[i].y, a.e.g2 = c[i].g;
    g.c0[i] = ctas, ctas += a.nc;
  }
  r.u0[n] = units, r.n = n, r.units = units;
  if (rot) launch(rot_n<XT>, dim3(cdiv(units, RW * RU)), dim3(32 * RW), 0, st, r);
  g.c0[n] = ctas, g.n = n, g.KT = c[0].w->in / 16, g.pfa = g_wcpfa;
  by_code(code, [&](auto cc) {
    constexpr int Cd = decltype(cc)::value, TB = Code<Cd>::W * 4;
    g.wbs = bmax * 8 * TB;
    auto go = [&](auto jj) {
      constexpr int NJ = decltype(jj)::value, AB = (NJ + 1) / 2 * 512;
      const int SB = dws::kKps * (g.wbs + AB);
      g.nst = std::min(16, (dws::kSmem - 16 * 16) / SB);
      const size_t vb = size_t(bmax) * M * dws::kVS * 4;  // (the totals reuse the ring's bytes; the barriers past both)
      const size_t smem = std::max(size_t(g.nst) * SB, vb) + size_t(g.nst) * 16;
      if (smem > size_t(dws::kSmem) + 256) qlog::fail("fitq", "P1411 shared memory %zu", smem);
      const dim3 blk(32 * (8 * bmax + 1));
#ifdef FITQ_TEST_KO
      if (g_wcko == 1) return launch(gemm_wc<Cd, NJ, 1>, dim3(ctas), blk, smem, st, g);
      if (g_wcko == 2) return launch(gemm_wc<Cd, NJ, 2>, dim3(ctas), blk, smem, st, g);
      if (g_wcko == 5) return launch(gemm_wc<Cd, NJ, 5>, dim3(ctas), blk, smem, st, g);
#endif
      launch(gemm_wc<Cd, NJ>, dim3(ctas), blk, smem, st, g);
    };
    switch (nj) {
      case 1: go(std::integral_constant<int, 1>{}); break;
      case 2: go(std::integral_constant<int, 2>{}); break;
      case 3: go(std::integral_constant<int, 3>{}); break;
      case 4: go(std::integral_constant<int, 4>{}); break;
      default: go(std::integral_constant<int, 5>{}); break;  // (wc_can: ≤ 40 rows)
    }
  });
}
// P1411's calls (force 32: any of dk's it can take): ≤ 40 rows (NJ 6 / 7's 72 / 84 accumulators spill at 17 warps' 120
// registers: LDL.LU ×11 … 37 in every code), members of one k, ≤ 2 blocks a CTA at one CTA an SM (≤ 2 · SMs blocks:
// gate / up 78, down / attn.o 52, q ‖ k ‖ v ‖ gate 34)
bool wc_can(const Mem* c, int n, int M) {
  if (M < 1 || M > 40) return false;
  int NB = 0;
  for (int i = 0; i < n; ++i) {
    if (c[i].w->in != c[0].w->in) return false;
    NB += c[i].w->out / 128;
  }
  return NB <= dws::kMaxB * sms() - (n - 1);
}
bool wc_take(const Mem* c, int n, int M) {
  if (!wc_can(c, n, M)) return false;
  if (g_force == 32) return true;
  if (g_force != 0 || !fitq_model().dws) return false;
  int nb = 0;
  for (int i = 0; i < n; ++i) nb += c[i].w->out / 128;
  if (nsplit(c[0].w->in) < 4) return false;
  // P1426 fitq_wcq: fitq_linear_n groups past 32 rows too (q ‖ k ‖ v ‖ gate's 34 blocks: the three-kernel / P1406 forms
  // step up there)
  return nb >= 64 || (fitq_model().wcq && n > 1 && M > 32);  // (P1411's rule: below)
}
// P1420 fitq_dkw (with P1411; force 32: any call of > 2 · SMs blocks it can cut): a single call too wide for gemm_wc's
// one launch (Glimmer TP1's gate / up 6656 → 19968: 156 blocks over 48 SMs) in P = ⌈blocks / (2 · SMs)⌉ even pieces of
// whole 128-column blocks — rot_n once, then a gemm_wc launch a piece (78 blocks: the TP2 rank's shape) on the same
// fragments; each piece P1411's rule (≥ 64 blocks on ≥ 4 K1024 splits, ≤ 40 rows). Every column's chain and sums are
// gemm_wc's: same bits
int wcp_pieces(const FitqLin& w) { return cdiv(w.out / 128, dws::kMaxB * sms()); }
bool wcp_take(const Mem* c, int M) {
  const FitqLin& w = *c->w;
  if ((g_force != 0 && g_force != 32) || M < 1 || M > 40 || w.out <= kOut || w.out % 128) return false;
  const int P = wcp_pieces(w);
  if (P < 2 || P > 4) return false;
  if (g_force == 32) return true;
  const FitqModel m = fitq_model();
  return m.dkw && m.dws && (w.out / 128) / P >= 64 && nsplit(w.in) >= 4;
}
template <class XT>
void run_wcp(const Mem* c, int M, cudaStream_t st, void* ws) {
  const int NB = c->w->out / 128, P = wcp_pieces(*c->w);
  for (int q = 0; q < P; ++q) {
    const int b0 = int(long(q) * NB / P), b1 = int(long(q + 1) * NB / P);
    run_wc<XT>(c, 1, M, st, ws, b0, b1 - b0, q == 0);
  }
}
// ---- P1421 fitq_wseq: gemm_wc launches back to back ----------------------------------------------------------------
// A gemm_wc launch holds every SM (one CTA an SM, ~99 KB shared memory) and its CTAs end unevenly (gate's 78 blocks on
// 48 SMs: 30 CTAs of 2, 18 of 1) — an SM whose CTA ended idles until the call ends, and the next call's rot_n stands
// between (P1420's pieces on TP1's 19968-wide gate, no rot_n between them, ran 1.05–1.13× the floor where the same
// bytes as two 9984-wide calls had run 1.2–1.3×: test_fitqd_dec.py --wide, results/runs/2026-12-29-mg15-spd u1). Here:
// the members' rot_n once (one launch for all: each member's fragments at its own workspace offset, run_wc's layout),
// then each member in even pieces of ≤ pb 128-column blocks, a gemm_wc launch a piece one after another — a piece's
// CTAs take the SMs the previous one's leave (programmatic dependents: its producer streams its first stages before
// griddepcontrol.wait). fitq_linear_n's decode-kind members (fp32 yf members too) and single calls. Each column's
// chain and sums are gemm_wc's: same bits.
int g_wcs_pb = 0;  // tests: the blocks a launch at most (0: the rule)
int wcs_pb() { return g_wcs_pb ? g_wcs_pb : dws::kMaxB * sms(); }
bool wcs_take(const Mem* c, int n, int M) {
  if ((g_force != 0 && g_force != 34) || M < 1 || M > 40) return false;
  const FitqModel m = fitq_model();
  if (g_force == 0 && !(m.wseq && m.dws)) return false;
  const int pb = wcs_pb();
  int nl = 0;
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    // P1430 fitq_whd: a rot_out 1 linear (the head: 101024 / 202048 outputs, a short last block) too
    const bool hd = w.rot_out == 1 && w.out % 16 == 0 && (g_force == 34 || m.whd);
    if (!hd && (w.out % 128 || w.out > kOutW || w.rot_out == 1)) return false;
    const int nb = cdiv(w.out, 128), P = cdiv(nb, pb);
    if (g_force == 0 && (nb / P < 24 || nsplit(w.in) < 4)) return false;  // (the long calls: P1411's rule a piece)
    nl += P;
  }
  return nl >= 2;  // (one launch: gemm_wc's own call)
}
template <class XT>
void run_wcs(const Mem* c, int n, int M, cudaStream_t st, void* ws) {
  RArgsN r{};
  const int mt = cdiv(M, kRows), pb = wcs_pb();
  char* p = static_cast<char*>(ws);
  char* wsm[kMaxN];
  int units = 0;
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    wsm[i] = p;
    r.r[i] = RArgs{c[i].x, w.sin, reinterpret_cast<uint32_t*>(p), c[i].ldx, w.in, M, mt};
    r.u0[i] = units, units += kRows * mt * (w.in / 128);
    p += (ws_bytes(w, M) + 255) / 256 * 256;
  }
  r.u0[n] = units, r.n = n, r.units = units;
  launch(rot_n<XT>, dim3(cdiv(units, RW * RU)), dim3(32 * RW), 0, st, r);
  for (int i = 0; i < n; ++i) {
    const int NB = cdiv(c[i].w->out, 128), P = cdiv(NB, pb);
    for (int q = 0; q < P; ++q) {
      const int b0 = int(long(q) * NB / P), b1 = int(long(q + 1) * NB / P);
      run_wc<XT>(c + i, 1, M, st, wsm[i], b0, b1 - b0, false);
    }
  }
}
// ---- P1411's tile form (gemm_wt): runs of ⌈tiles / SMs⌉ column tiles, the totals exchanged through the L2 ----------
// gemm_wc's roles, ring, turned MMA and sums on an even split of the member's column tiles over one CTA an SM (down /
// attn.o 8 – 9 tiles, q ‖ k ‖ v ‖ gate 4 – 6: gemm_wc's whole blocks leave 4 of down's 48 SMs two blocks — compute-bound
// there past 16 rows, u7) with each k row's copy widened to whole 128-byte lines (the neighbours' parts of the end lines
// copied and not read: runs that start or end inside a line streamed 1.04 … 1.12× the floor, u5 / u6); each warp's v to
// vb [M][out] in the workspace, a 128-column block's last CTA (an arrival count of tiles a block) reads its 8 tiles' v
// back (4 rows' loads in flight a warp) and runs the epilogue — the same sums, the same bits (u6: == the decode kernel
// at M 1 … 56).
namespace dwt {
constexpr int kMaxW = 15, kKps = 2, kSmem = 99 * 1024 - 256;  // consumer warps a CTA at most; k tiles a stage
struct Mb {
  const uint32_t* t;  // streams [in/16][out/16][W]
  const uint4* xf;    // rot_n's fragments [in/16][mt][32]
  float* vb;          // [M][out] the totals
  int* cnt;           // [out/128] tiles arrived (0 between calls)
  Args e;             // the epilogue's (s_row, unit, sout, rot, omode, y, ldy), out, M
  int nc;             // CTAs of the member
  int to = 0, nt = 0;  // G3 (fitq_wtp): this launch's column tiles [to, to + nt) of the member (nt 0: all of them)
};
struct ArgsW {
  Mb m[kMaxN];
  int c0[kMaxN + 1];
  int n, KT, nst, wbs, pfa;  // members, k tiles, ring stages, smem bytes of a stage's k row (the widest CTA's), L2 pf
  int end;                   // FitqModel::wt_end (P1434): the PDL trigger after the epilogue, not at the start
};
}  // namespace dwt
int g_wtp = 0;   // tests (G3): 1 gemm_wt takes a call wider than one launch's tiles in column pieces (≤ 64 rows)
// VS (P1425 fitq_wt64, NJ 8: 57 … 64 rows): the totals v in shared memory (each lane its own slots, [j·4 + e][warp]
// [lane] — no bank conflicts), updated once a K1024 split — c and T stay in registers (64 accumulators, unspilled at
// 16 warps' 128 registers, where c + T + v's 96 spilled); the same adds in the same order: same bits
template <int CODE, int NJ>
__global__ void __launch_bounds__(32 * (dwt::kMaxW + 1), 1) gemm_wt(dwt::ArgsW an) {
  using FT = FTile<CODE>;
  constexpr int W = Code<CODE>::W, MT = (NJ + 1) / 2, TB = W * 4, AB = MT * 512, KP = dwt::kKps;
  constexpr bool VS = NJ > 7;
  extern __shared__ __align__(128) uint8_t smw[];
  __shared__ int fin[2];
  const int bx = int(blockIdx.x);
  dwt::Mb a = an.m[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.m[j], base = an.c0[j];
  if (!an.end) pdl_launch();  // (as gemm_n; P1434: after the epilogue)
  // (G3 fitq_wtp: a piece's tiles [to, to + nt) — every index below the member's own: nt 0 = the whole member)
  const int NTa = a.e.out / 16, NTm = a.nt ? a.nt : NTa, jc = bx - base;
  const int t0 = a.to + int(long(jc) * NTm / a.nc), t1 = a.to + int(long(jc + 1) * NTm / a.nc), nw = t1 - t0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int KT = an.KT, ns = KT / KP, nst = an.nst, wbs = an.wbs, SB = KP * (wbs + AB);
  uint64_t* full = reinterpret_cast<uint64_t*>(smw + size_t(nst) * SB);
  uint64_t* empty = full + nst;
  if (threadIdx.x == 0) {
    for (int i = 0; i < nst; ++i) latent::mb_init(full + i, 1), latent::mb_init(empty + i, nw);
    latent::mb_fence_init();
  }
  __syncthreads();
  // a k row's copy: the CTA's tiles' bytes [t0 · TB, t1 · TB) widened to whole 128-byte lines (the k rows start on a
  // line: 8 · TB is a multiple of 128)
  const uint32_t kbr = uint32_t(NTa * TB), aoff = uint32_t(t0 * TB) & ~127u;
  const uint32_t aend = min((uint32_t(t1 * TB) + 127u) & ~127u, kbr);
  float v[VS ? 1 : NJ][4] = {};
  float* vsm = reinterpret_cast<float*>(smw + size_t(nst) * SB + size_t(nst) * 16);  // (VS: [NJ · 4][nw][32])
  auto vslot = [&](int j, int e) -> float& { return vsm[(j * 4 + e) * (nw * 32) + warp * 32 + lane]; };
  if (warp == nw) {  // the producer
    if (lane == 0) {
      const size_t kb = kbr;  // bytes between k rows
      const uint8_t* wp = reinterpret_cast<const uint8_t*>(a.t) + aoff;
      const uint8_t* ap = reinterpret_cast<const uint8_t*>(a.xf);
      const uint32_t rb = aend - aoff, sb = uint32_t(KP * (rb + AB));  // (this CTA's bytes a stage)
      const int n0 = min(nst, ns), pfa = an.pfa;
      auto wcopy = [&](int i) {
        uint8_t* d = smw + size_t(i % nst) * SB;
        latent::mb_expect(full + i % nst, sb);
#pragma unroll
        for (int q = 0; q < KP; ++q) dws::bulk(d + q * wbs, wp + size_t(i * KP + q) * kb, rb, full + i % nst);
      };
      auto acopy = [&](int i) {
        dws::bulk(smw + size_t(i % nst) * SB + KP * wbs, ap + size_t(i) * KP * AB, KP * AB, full + i % nst);
      };
      for (int i = 0; i < n0; ++i) wcopy(i);
      for (int r = n0 * KP; r < min(KT, n0 * KP + pfa); ++r) l2pf(reinterpret_cast<const uint32_t*>(wp + size_t(r) * kb), rb);
      pdl_wait();
      for (int i = 0; i < n0; ++i) acopy(i);
      for (int i = n0; i < ns; ++i) {
        latent::mb_wait(empty + i % nst, uint32_t((i / nst) - 1) & 1u);  // the consumers left the stage's last use
        wcopy(i), acopy(i);
#pragma unroll
        for (int q = 0; q < KP; ++q) {  // (pfa k rows past the copies, one a k tile; 0: none)
          const int r = i * KP + q + pfa;
          if (pfa && r < KT) l2pf(reinterpret_cast<const uint32_t*>(wp + size_t(r) * kb), rb);
        }
      }
    }
  } else if (warp < nw) {  // a consumer: column tile t0 + warp of the member
    const FLane<CODE> L(a16_step(lane));
    float c[NJ][4], T[NJ][4] = {};
    if constexpr (VS)
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) vslot(j, e) = 0.f;
#pragma unroll 1
    for (int i = 0; i < ns; ++i) {
      const int st = i % nst;
      latent::mb_wait(full + st, uint32_t(i / nst) & 1u);
      const uint8_t* sp = smw + size_t(st) * SB;
      if ((i & 3) == 0)  // a 128-block's first stage: its chains from +0
#pragma unroll
        for (int j = 0; j < NJ; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
      for (int q = 0; q < KP; ++q) {
        uint32_t b0[2], b1[2];
        FT::frag16s(reinterpret_cast<const uint32_t*>(sp + q * wbs + (t0 + warp) * TB - aoff), L, lane, b0, b1);
        const uint32_t af[4] = {b0[0], b1[0], b0[1], b1[1]};
        const uint4* xa = reinterpret_cast<const uint4*>(sp + KP * wbs + q * AB) + lane;
#pragma unroll
        for (int R = 0; R < MT; ++R) {
          const uint4 u = xa[R * 32];
          const uint32_t r0[2] = {u.x, u.z}, r1[2] = {u.y, u.w};
          exl3::mma(c[2 * R], af, r0);
          if (2 * R + 1 < NJ) exl3::mma(c[2 * R + 1], af, r1);
        }
      }
      __syncwarp();
      if (lane == 0) latent::mb_arrive(empty + st);
      if ((i & 3) == 3) {  // a 128-block ends: T += c; a K1024 split ends (16 k-tile pairs) or k does: v += T, T = +0
        const bool se = ((i + 1) & 31) == 0 || i + 1 == ns;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            T[j][e] = __fadd_rn(T[j][e], c[j][e]);
            if (se) {
              if constexpr (VS) vslot(j, e) = __fadd_rn(vslot(j, e), T[j][e]);
              else v[j][e] = __fadd_rn(v[j][e], T[j][e]);
              T[j][e] = 0.f;
            }
          }
      }
    }
  }
  const int M = a.e.M;
  if (warp < nw) {  // v (D of the turned MMA: d0 / d1 output g, rows 8j + 2t4 (+1); d2 / d3 output g + 8) → vb
    float* Z = a.vb + (t0 + warp) * 16 + g;
    const int out = a.e.out;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int m = 8 * j + 2 * t4;
      float x[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        if constexpr (VS) x[e] = vslot(j, e);
        else x[e] = v[j][e];
      }
      if (m < M) Z[size_t(m) * out] = x[0], Z[size_t(m) * out + 8] = x[2];
      if (m + 1 < M) Z[size_t(m + 1) * out] = x[1], Z[size_t(m + 1) * out + 8] = x[3];
    }
  }
  __threadfence();
  __syncthreads();
  const int b0 = t0 >> 3, b1 = (t1 - 1) >> 3;  // the 128-column blocks this CTA wrote into
  // the end blocks may be shared with a neighbour: an arrival count; interior blocks are this CTA's alone
  if (threadIdx.x == 0) {  // (the last arriver of a block is the last to touch its count: back to 0 for the next call)
    const int lo0 = max(t0, b0 * 8), hi0 = min(t1, b0 * 8 + 8);
    fin[0] = atomicAdd(a.cnt + b0, hi0 - lo0) + (hi0 - lo0) == 8;
    if (fin[0]) a.cnt[b0] = 0;
    fin[1] = 0;
    if (b1 != b0) {
      const int lo1 = max(t0, b1 * 8), hi1 = min(t1, b1 * 8 + 8);
      fin[1] = atomicAdd(a.cnt + b1, hi1 - lo1) + (hi1 - lo1) == 8;
      if (fin[1]) a.cnt[b1] = 0;
    }
  }
  __syncthreads();
  __threadfence();  // the neighbours' v are visible
  // the (block, row) items of the blocks this CTA finishes, a warp each, 4 rows' v loads in flight before their epilogues
  const int nwarps = int(blockDim.x) >> 5;
  int bl[3], nbm = 0;  // (≤ 15 tiles: ≤ 3 blocks)
  for (int blk = b0; blk <= b1 && nbm < 3; ++blk)
    if (blk == b0 ? fin[0] : blk == b1 ? fin[1] : true) bl[nbm++] = blk;
  const int items = nbm * M;
  for (int i0 = warp; i0 < items; i0 += 4 * nwarps) {
    float4 p[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = i0 + u * nwarps;
      if (i < items)
        p[u] = __ldcg(reinterpret_cast<const float4*>(a.vb + size_t(i % M) * a.e.out + bl[i / M] * 128 + 4 * lane));
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = i0 + u * nwarps;
      if (i >= items) break;  // (warp-uniform)
      float vv[4] = {p[u].x, p[u].y, p[u].z, p[u].w};
      epi(a.e, vv, lane, i % M, bl[i / M] * 128 + 4 * lane);
    }
  }
  if (an.end) {  // P1434: the next calls' grids launch once every warp here is past its epilogue (the workspace read)
    __syncthreads();
    pdl_launch();
  }
}
template <class XT>
void run_wt(const Mem* c, int n, int M, cudaStream_t st, void* ws) {
  RArgsN r{};
  dwt::ArgsW g{};
  const int mt = cdiv(M, kRows), nj = cdiv(M, 8), C = sms();
  char* p = static_cast<char*>(ws);
  int units = 0, code = c[0].w->code, NT = 0;
  int* cn = counters(ws);
  for (int i = 0; i < n; ++i) NT += c[i].w->out / 16;
  // G3 (fitq_wtp): a call whose tiles pass one launch's (kMaxW − 1 a CTA, one CTA an SM) runs in column pieces of
  // whole 128-column blocks, one launch a piece after one rot_n (Glimmer TP1's gate / up 6656 → 19968: 2 × 78 blocks —
  // the TP2 rank's shape); every column's chain, sums and epilogue as one launch's: same bits
  const int TPm = (dwt::kMaxW - 1) * C;
  const int P = NT > TPm ? cdiv(NT, TPm) : 1;
  if (P > 1 && n != 1) qlog::fail("fitq", "G3: gemm_wt pieces of %d members", n);
  // tiles a CTA at most: the smallest that gives every member its CTAs within C
  int tpc = cdiv(NT / P, C);
  for (;; ++tpc) {
    int need = 0;
    for (int i = 0; i < n; ++i) need += cdiv(c[i].w->out / 16 / P, tpc);
    if (need <= C) break;
  }
  if (P > 1) tpc = cdiv(cdiv(c[0].w->out / 128, P) * 8, C);  // (a piece of ≤ ⌈blocks / P⌉ blocks)
  int ctas = 0, cbase = 0;
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    uint32_t* xf = reinterpret_cast<uint32_t*>(p);
    float* vb = reinterpret_cast<float*>(p + (xf_bytes(w, M) + 255) / 256 * 256);
    p += (ws_bytes(w, M) + 255) / 256 * 256;  // (xf, then [S][M][out] ≥ vb's [M][out])
    r.r[i] = RArgs{c[i].x, w.sin, xf, c[i].ldx, w.in, M, mt};
    r.u0[i] = units, units += kRows * mt * (w.in / 128);
    dwt::Mb& a = g.m[i];
    a.t = w.streams, a.xf = reinterpret_cast<const uint4*>(xf), a.vb = vb, a.cnt = cn + cbase;
    cbase += w.out / 128;
    a.e = Args{};
    a.e.t = w.streams, a.e.s_row = w.s_row, a.e.sin = w.sin, a.e.sout = w.sout, a.e.unit = w.unit;
    a.e.in = w.in, a.e.out = w.out, a.e.M = M, a.e.ldx = c[i].ldx, a.e.ldy = c[i].ldy ? c[i].ldy : w.out;
    a.e.S = nsplit(w.in), a.e.omode = c[i].omode, a.e.rot = w.rot_out > 1, a.e.y = c[i].y;
    a.nc = cdiv(w.out / 16, tpc);
    g.c0[i] = ctas, ctas += a.nc;
  }
  r.u0[n] = units, r.n = n, r.units = units;
  launch(rot_n<XT>, dim3(cdiv(units, RW * RU)), dim3(32 * RW), 0, st, r);
  g.c0[n] = ctas, g.n = n, g.KT = c[0].w->in / 16, g.pfa = g_wcpfa, g.end = fitq_model().wt_end;
  const int NBt = c[0].w->out / 128;
  by_code(code, [&](auto cc) {
    constexpr int Cd = decltype(cc)::value, TB = Code<Cd>::W * 4;
    g.wbs = tpc * TB + 256;  // (room for the widened ends)
    auto go = [&](auto jj) {
      constexpr int NJ = decltype(jj)::value, AB = (NJ + 1) / 2 * 512;
      const int SB = dwt::kKps * (g.wbs + AB);
      const int vsl = NJ > 7 ? tpc * 32 * NJ * 4 * 4 : 0;  // (P1425: the totals' slots)
      g.nst = std::min(16, (dwt::kSmem - 16 * 16 - vsl) / SB);
      if (g.nst < 2) qlog::fail("fitq", "P1425: %d stages", g.nst);
      const size_t smem = size_t(g.nst) * SB + size_t(g.nst) * 16 + vsl;
      auto one = [&](const dwt::ArgsW& ga, int nct) {
        launch(gemm_wt<Cd, NJ>, dim3(nct), dim3(32 * (tpc + 1)), smem, st, ga);
      };
      if (P == 1) return one(g, ctas);
      for (int q = 0; q < P; ++q) {  // (G3: a launch a piece, the member's Mb with its tile range)
        dwt::ArgsW gp = g;
        const int b0 = int(long(q) * NBt / P), b1 = int(long(q + 1) * NBt / P);
        gp.m[0].to = 8 * b0, gp.m[0].nt = 8 * (b1 - b0), gp.m[0].nc = cdiv(8 * (b1 - b0), tpc);
        gp.c0[0] = 0, gp.c0[1] = gp.m[0].nc;
        one(gp, gp.m[0].nc);
      }
    };
    switch (nj) {
      case 1: go(std::integral_constant<int, 1>{}); break;
      case 2: go(std::integral_constant<int, 2>{}); break;
      case 3: go(std::integral_constant<int, 3>{}); break;
      case 4: go(std::integral_constant<int, 4>{}); break;
      case 5: go(std::integral_constant<int, 5>{}); break;
      case 6: go(std::integral_constant<int, 6>{}); break;
      case 7: go(std::integral_constant<int, 7>{}); break;  // (wt_can: ≤ 56 rows)
      default: go(std::integral_constant<int, 8>{}); break;  // (P1425: 57 … 64 rows)
    }
  });
}
// gemm_wt's calls: ≤ 56 rows, members of one k, ≤ 14 tiles a CTA at one CTA an SM
bool wt_can(const Mem* c, int n, int M) {
  if (M < 1 || M > (fitq_model().wt64 || g_force == 33 ? 64 : 56)) return false;  // (P1425: to 64 rows)
  int NT = 0;
  for (int i = 0; i < n; ++i) {
    if (c[i].w->in != c[0].w->in) return false;
    NT += c[i].w->out / 16;
  }
  if (NT <= (dwt::kMaxW - 1) * sms()) return true;
  // G3 (fitq_wtp): one member of whole 128-column blocks in ≤ 4 pieces, past 40 rows (≤ 40: P1420's gemm_wc pieces)
  const bool wtp = g_wtp || fitq_model().wtp;
  return wtp && n == 1 && M > 40 && c[0].w->out % 128 == 0 && c[0].w->rot_out > 1 &&
         NT <= 4 * (dwt::kMaxW - 1) * sms();
}
// P1411's rule (dws on; force 32 gemm_wc / 33 gemm_wt at any call they can take): the long, wide calls only — ≥ 48
// 128-column blocks on ≥ 4 K1024 splits (Glimmer's ffn gate / up / down): gemm_wc (whole blocks) on ≥ 64 blocks to
// 40 rows, gemm_wt on the rest to 56. One CTA an SM with ~99 KB of shared memory leaves no room for the neighbouring
// kernels, so a call pays its ramp and drain without PDL overlap: in the engine's verify graph (TP2 C–D, 2026-12-28-
// mg15-fitq-ws tp2/run1, [width] walls) gemm_wt on attn.o and q ‖ k ‖ v ‖ gate cost 2.3 ms a step more than the forms
// before (B 1: 4 → 5 rows 38.37 → 40.47 ms against 40.73 → 40.86) where the synchronized [parts] showed it 0.3 ms
// ahead, while the FFN calls gained in both (B 1 × 4 rows: wall 40.73 → 38.37, [parts] gate / up / down 26.90 →
// 25.13 ms; B 4 × 13 rows: wall 69.49 → 62.03). Cold unit µs, before → P1411 (u6 / u7 against 2026-12-28-mg15-fitq-c4
// u7 / u9), M 8 / 32: gate fq4p5 186 / 207 → 169 / 177, gate fq4 160 / 163 → 146 / 168, down 181 / 211 → 163 / 183
// (floors 158 / 140 / 158).
int ws_blocks(const Mem* c, int n) {
  int nb = 0;
  for (int i = 0; i < n; ++i) nb += c[i].w->out / 128;
  return nb;
}
bool ws_rule(const Mem* c, int n) { return ws_blocks(c, n) >= 48 && nsplit(c[0].w->in) >= 4; }
bool wt_take(const Mem* c, int n, int M) {
  if (!wt_can(c, n, M)) return false;
  if (g_force == 33) return true;
  if (g_force != 0 || !fitq_model().dws) return false;
  return ws_rule(c, n);
}
#include "kernels/fitq/fitq_stripe.cuh"  // (P1432 fitq_stripe: gemm_st, st_take, run_st — inside fdk)
}  // namespace fdk

// ---- prefill GEMM, A8, warp-specialized (fitqp 12-24) ------------------------------------------------------------------
// gemm_k<CODE, true>'s tile, chains and epilogue (the same MMAs in the same order, the same fma chains: same bits) with
// the copies and the compute decoupled — the library's verified form (gemm_pfmx4.cuh k_pfmx4: a producer warpgroup, a
// ring of stages with a full and an empty mbarrier each, setmaxnreg 2 · 224 + 56, no CTA barrier in the loop). The A8
// GEMM was bound by its staging behind a CTA barrier a block (knockouts, 5632 → 7680 M 4096: staging alone 2.35 of
// 4.13 ms, unit-u2.log): here 2 stages stay in flight while the 8 consumer warps decode, multiply and scale on their own
// (warps drift: one decodes while another multiplies).
//   · producers (warps 8–11, 128 threads): block kb into buffer kb % 3 once the consumers released it (empty): the rows'
//     128-block of the operand (8 × 16 B a thread), the column block's 64 tiles' words, the rows' block scales (4 B a
//     thread), arriving on full (cp.async.mbarrier.arrive.noinc); the first blocks' words before griddepcontrol.wait;
//   · consumers (warps 0–7): wait full; decode the warp's 8 tiles, the row-tile pairs' chains, T / the total in
//     registers (gemm_k's); each warp arrives on empty; the epilogue with named barrier 1.
namespace w8 {
constexpr int NC = 256, NP = 128, NTH = NC + NP, RC = 224, RP = 56, ST = 3;
template <int CODE>
struct Lay {
  static constexpr int A_ST = kGemmRows * 128, W_ST = 64 * Code<CODE>::W * 4, S_ST = kGemmRows * 4;
  static constexpr int STAGE = A_ST + W_ST + S_ST, RING = ST * STAGE, EPI = kGemmRows * kPS * 4;
  static constexpr int OBAR = ((RING > EPI ? RING : EPI) + 7) / 8 * 8, SMEM = OBAR + 2 * ST * 8;
  static_assert(SMEM <= kSmemBlock && STAGE % 16 == 0 && 2 * RC + RP == 3 * ((65536 / NTH) / 8 * 8), "gemm8w tile");
};
__device__ __forceinline__ void cp4(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 4 : 0));
}
}  // namespace w8
// (Measured, not kept: the consumers decoding block kb + 1 during block kb's MMAs — 3.55 → 3.90 ms; the same in the
// CTA-barrier form — no gain, 4.13 ms; the decode in the producer warpgroup with 64 × 32 consumer tiles — 5.45 ms, the
// 4 producer warps cannot decode 64 tiles a block in time; unit-u1 / u4 / u6.log.) VAR (tests only, fitq_test_force
// 8 / 9: timing knockouts, wrong values): 1 no decode (constant fragments), 2 no scale fma (the int sums xor-folded
// into T)
template <int CODE, int VAR = 0>
__global__ void __launch_bounds__(w8::NTH, 1) gemm8w_k(Args a) {
  using Ly = w8::Lay<CODE>;
  using FT = FTile<CODE>;
  using namespace w8;
  constexpr int MI = kGemmRows / 16, W = Code<CODE>::W;
  extern __shared__ __align__(128) uint4 sm[];
  unsigned char* smb = reinterpret_cast<unsigned char*>(sm);
  uint64_t* full = reinterpret_cast<uint64_t*>(smb + Ly::OBAR);
  uint64_t* empty = full + ST;
  const int ncb = cdiv(a.out, 128), nrb = cdiv(a.M, kGemmRows);
  int rb0, gs, wi;
  tgrp(int(blockIdx.x), nrb, ncb, a.g9, rb0, gs, wi);  // (FitqModel::grp9, g16)
  const int nb = wi / gs, m0 = (rb0 + wi % gs) * kGemmRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nkb = a.in / 128;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; ++b) latent::mb_init(&full[b], NP), latent::mb_init(&empty[b], NC / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  if (warp >= NC / 32) {  // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC;
    const int ntl = min(8, a.out / 16 - nb * 8);  // (as gemm_k: a rot_out 1 short last block)
    const size_t ks = size_t(a.out / 16) * W;
    const uint32_t* tb = a.t + size_t(nb) * 8 * W;
    auto words = [&](int kb, int bb) {  // block kb's 8 k tiles × the column block's 8 tiles (8 · W words a k tile)
      uint32_t* sw = reinterpret_cast<uint32_t*>(smb + bb * Ly::STAGE + Ly::A_ST);
      for (int u = pt; u < 16 * W; u += NP) {
        const int kk = u / (2 * W), p = u % (2 * W);
        const bool ok = p * 4 / W < ntl;
        cp16(sw + kk * 8 * W + p * 4, ok ? tb + size_t(kb * 8 + kk) * ks + p * 4 : tb, ok);
      }
    };
    auto rows = [&](int kb, int bb) {  // the rows' block kb (rows past M: zeros) and their block scales
      unsigned char* st = smb + bb * Ly::STAGE;
#pragma unroll
      for (int j = 0; j < kGemmRows * 8 / NP; ++j) {
        const int u = pt + j * NP, r = u >> 3, p = u & 7;
        const bool ok = m0 + r < a.M;
        cp16(st + r * 128 + ((p ^ (r & 7)) << 4), a8_row(a, ok ? m0 + r : 0) + size_t(kb) * 128 + p * 16, ok);
      }
      const bool ok = m0 + pt < a.M;
      cp4(st + Ly::A_ST + Ly::W_ST + pt * 4, static_cast<const void*>(s8_at(a, ok ? m0 + pt : 0, ok ? kb : 0)), ok);
    };
    const int pre = min(ST, nkb);
    for (int kb = 0; kb < pre; ++kb) words(kb, kb);
    pdl_wait();
    int b = 0;
    uint32_t ph = 0;  // block kb ≥ ST waits for the consumers' release of block kb − ST
    for (int kb = 0; kb < nkb; ++kb) {
      if (kb >= ST) latent::mb_wait(&empty[b], ph);
      if (kb >= pre) words(kb, b);
      rows(kb, b);
      latent::cp_arrive(&full[b]);
      if (++b == ST) {
        b = 0;
        if (kb >= 2 * ST - 1) ph ^= 1u;
      }
    }
    cp_wait<0>();
    return;
  }
  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t4 = lane & 3;
  const FLane<CODE> L(lane);
  float tot[MI][2][4] = {}, T[MI][2][4] = {};
  int b = 0;
  uint32_t ph = 0;
#pragma unroll 1
  for (int kb = 0; kb < nkb; ++kb) {
    latent::mb_wait(&full[b], ph);
    const unsigned char* S0 = smb + b * Ly::STAGE;
    const uint32_t* tw = reinterpret_cast<const uint32_t*>(S0 + Ly::A_ST) + warp * W;
    const float* sS = reinterpret_cast<const float*>(S0 + Ly::A_ST + Ly::W_ST);
    uint32_t B[4][4];  // k32 step q: tile 2q | 2q + 1 of output g, then of output g + 8 (gemm_k's)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if constexpr (VAR == 1) {
        B[q][0] = 0x01010101u ^ uint32_t(lane), B[q][1] = B[q][2] = 0x01010101u, B[q][3] = uint32_t(kb);
      } else {
        FT::frag8s(tw + 2 * q * 8 * W, L, B[q][0], B[q][2]);
        FT::frag8s(tw + (2 * q + 1) * 8 * W, L, B[q][1], B[q][3]);
      }
    }
#pragma unroll
    for (int mp = 0; mp < MI / 2; ++mp) {
      int c[2][2][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t b0[2] = {B[q][0], B[q][1]}, b1[2] = {B[q][2], B[q][3]};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = (2 * mp + i) * 16 + (lane & 15), ch = 2 * q + (lane >> 4);
          uint32_t af[4];
          ldsm4(af, S0 + r * 128 + ((ch ^ (r & 7)) << 4));
          if (q == 0) exl3::mma8_0(c[i][0], af, b0), exl3::mma8_0(c[i][1], af, b1);
          else exl3::mma8(c[i][0], af, b0), exl3::mma8(c[i][1], af, b1);
        }
      }
      if constexpr (VAR == 2) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h)
            T[2 * mp + i][h][0] = __uint_as_float(__float_as_uint(T[2 * mp + i][h][0]) ^ uint32_t(c[i][h][0] ^ c[i][h][1] ^
                                                                                               c[i][h][2] ^ c[i][h][3]));
        continue;
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int mt = 2 * mp + i;
        const float s0 = sS[mt * 16 + g], s1 = sS[mt * 16 + g + 8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          T[mt][h][0] = __fmaf_rn(float(c[i][h][0]), s0, T[mt][h][0]);
          T[mt][h][1] = __fmaf_rn(float(c[i][h][1]), s0, T[mt][h][1]);
          T[mt][h][2] = __fmaf_rn(float(c[i][h][2]), s1, T[mt][h][2]);
          T[mt][h][3] = __fmaf_rn(float(c[i][h][3]), s1, T[mt][h][3]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) latent::mb_arrive(&empty[b]);
    if (++b == ST) b = 0, ph ^= 1u;
    if ((!a.ch1 && (kb & 7) == 7) || kb + 1 == nkb) {  // a K1024 split ends (P1444: the last only): total += T, T = +0
#pragma unroll
      for (int mt = 0; mt < MI; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 4; ++j) tot[mt][h][j] = __fadd_rn(tot[mt][h][j], T[mt][h][j]), T[mt][h][j] = 0.f;
    }
  }
  pdl_wait();               // (the epilogue reads the operand's S and writes y)
  latent::bar_sync(1, NC);  // every consumer is done with the ring (every block's full was waited: its copies landed)
  pdl_launch();
  float* P = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int mt = 0; mt < MI; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cc = warp * 16 + h * 8 + 2 * t4, r = mt * 16 + g;
      *reinterpret_cast<float2*>(P + r * kPS + cc) = make_float2(tot[mt][h][0], tot[mt][h][1]);
      *reinterpret_cast<float2*>(P + (r + 8) * kPS + cc) = make_float2(tot[mt][h][2], tot[mt][h][3]);
    }
  latent::bar_sync(1, NC);
  for (int r = warp; r < kGemmRows && m0 + r < a.M; r += NC / 32) {
    const float4 q = *reinterpret_cast<const float4*>(P + r * kPS + 4 * lane);
    float v[4] = {q.x, q.y, q.z, q.w};
    epi(a, v, lane, m0 + r, nb * 128 + 4 * lane);
  }
}

// ---- A8 prompt decode cache (fitqp round 2) ---------------------------------------------------------------------------
// A prompt chunk's A8 GEMM decoded every tile once a 128-row CTA (gemm8w_k: the decode the consumers' largest ALU work,
// knockout −15 %), and the prefill lanes (P260: 4 lanes of 2048 rows, each its own call) decode the same linear 4 times
// a chunk. Here a call of ≥ kCacheRows rows (and K ≥ 3072: dcache_get) on the cache's stream decodes the linear once
// into a device buffer as the
// consumers' int8 B fragments — [in/128][out/16][4 k32 steps][32 lanes] uint4 = gemm_k's B[q] {tile 2q c0, tile 2q + 1
// c0, tile 2q c1, tile 2q + 1 c1} of each lane: in · out bytes — and gemm8c_k reads them as staged operands (no decode);
// the next calls of the same linear (the other lanes) find it there. The cache: one buffer, entries appended in call
// order, all dropped when the next does not fit (stream order: an entry is overwritten only after every earlier call
// on the stream has read it — griddepcontrol.wait before the decode's stores). Same values, same chains: same bits.
constexpr int kCacheRows = 2048;
template <int CODE>
__global__ void __launch_bounds__(256) dk8_k(const uint32_t* __restrict__ t, int out, int in, uint4* __restrict__ dst) {
  using FT = FTile<CODE>;
  constexpr int W = Code<CODE>::W;
  const int nct = out / 16, wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= (in / 128) * nct) {
    pdl_wait();
    return;
  }
  const int kb = wid / nct, ct = wid % nct;
  const FLane<CODE> L(lane);
  uint32_t r[8][FT::VW];
#pragma unroll
  for (int d = 0; d < 8; ++d) FT::load(t + (size_t(kb * 8 + d) * nct + ct) * W, lane, r[d]);
  pdl_wait();  // (the previous calls' reads of the cache are done before these stores)
  uint4* o = dst + (size_t(kb) * nct + ct) * 4 * 32 + lane;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint4 v;
    FT::frag8(r[2 * q], L, v.x, v.z);
    FT::frag8(r[2 * q + 1], L, v.y, v.w);
    o[q * 32] = v;
  }
  pdl_launch();
}
// gemm8w_k with the decoded fragments staged instead of the tile words (a stage = the rows' 128-block, the column
// block's 8 column tiles' fragments of the block — 16 KB contiguous in the cache —, the rows' block scales): consumers
// load B[q] (16 bytes a lane) instead of decoding. Same chains: same bits.
namespace c8k {
constexpr int NC = 256, NP = 128, NTH = NC + NP, RC = 224, RP = 56, ST = 3;
constexpr int A_ST = kGemmRows * 128, B_ST = 8 * 4 * 32 * 16, S_ST = kGemmRows * 4;
constexpr int STAGE = A_ST + B_ST + S_ST, RING = ST * STAGE, EPI = kGemmRows * kPS * 4;
constexpr int OBAR = ((RING > EPI ? RING : EPI) + 7) / 8 * 8, SMEM = OBAR + 2 * ST * 8;
static_assert(SMEM <= kSmemBlock && STAGE % 16 == 0 && 2 * RC + RP == 3 * ((65536 / NTH) / 8 * 8), "gemm8c tile");
}  // namespace c8k
__global__ void __launch_bounds__(c8k::NTH, 1) gemm8c_k(Args a) {
  using namespace c8k;
  constexpr int MI = kGemmRows / 16;
  extern __shared__ __align__(128) uint4 sm[];
  unsigned char* smb = reinterpret_cast<unsigned char*>(sm);
  uint64_t* full = reinterpret_cast<uint64_t*>(smb + OBAR);
  uint64_t* empty = full + ST;
  const int ncb = cdiv(a.out, 128), nrb = cdiv(a.M, kGemmRows);
  int rb0, gs, wi;
  tgrp(int(blockIdx.x), nrb, ncb, a.g9, rb0, gs, wi);  // (FitqModel::grp9, g16)
  const int nb = wi / gs, m0 = (rb0 + wi % gs) * kGemmRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nkb = a.in / 128;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; ++b) latent::mb_init(&full[b], NP), latent::mb_init(&empty[b], NC / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  if (warp >= NC / 32) {  // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC;
    const unsigned char* bsrc = reinterpret_cast<const unsigned char*>(a.bf) + size_t(nb) * 8 * 4 * 32 * 16;
    const size_t bstep = size_t(a.out / 16) * 4 * 32 * 16;  // a block's fragments, every column tile
    const int ntl = min(8, a.out / 16 - nb * 8);              // (as gemm_k: a rot_out 1 short last block)
    pdl_wait();
    int b = 0;
    uint32_t ph = 0;
    for (int kb = 0; kb < nkb; ++kb) {
      if (kb >= ST) latent::mb_wait(&empty[b], ph);
      unsigned char* st = smb + b * STAGE;
#pragma unroll
      for (int j = 0; j < B_ST / 16 / NP; ++j) {
        const int u = pt + j * NP;
        const bool ok = u / (4 * 32) < ntl;  // (u: 16-byte pieces, 4 · 32 a column tile)
        cp16(st + A_ST + u * 16, ok ? bsrc + size_t(kb) * bstep + u * 16 : bsrc, ok);
      }
#pragma unroll
      for (int j = 0; j < kGemmRows * 8 / NP; ++j) {
        const int u = pt + j * NP, r = u >> 3, p = u & 7;
        const bool ok = m0 + r < a.M;
        cp16(st + r * 128 + ((p ^ (r & 7)) << 4), a8_row(a, ok ? m0 + r : 0) + size_t(kb) * 128 + p * 16, ok);
      }
      const bool ok = m0 + pt < a.M;
      w8::cp4(st + A_ST + B_ST + pt * 4, static_cast<const void*>(s8_at(a, ok ? m0 + pt : 0, ok ? kb : 0)), ok);
      latent::cp_arrive(&full[b]);
      if (++b == ST) {
        b = 0;
        if (kb >= 2 * ST - 1) ph ^= 1u;
      }
    }
    cp_wait<0>();
    return;
  }
  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t4 = lane & 3;
  float tot[MI][2][4] = {}, T[MI][2][4] = {};
  int b = 0;
  uint32_t ph = 0;
#pragma unroll 1
  for (int kb = 0; kb < nkb; ++kb) {
    latent::mb_wait(&full[b], ph);
    const unsigned char* S0 = smb + b * STAGE;
    const uint4* bq = reinterpret_cast<const uint4*>(S0 + A_ST) + warp * 4 * 32 + lane;
    const float* sS = reinterpret_cast<const float*>(S0 + A_ST + B_ST);
    uint32_t B[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 v = bq[q * 32];
      B[q][0] = v.x, B[q][1] = v.y, B[q][2] = v.z, B[q][3] = v.w;
    }
#pragma unroll
    for (int mp = 0; mp < MI / 2; ++mp) {
      int c[2][2][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t b0[2] = {B[q][0], B[q][1]}, b1[2] = {B[q][2], B[q][3]};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = (2 * mp + i) * 16 + (lane & 15), ch = 2 * q + (lane >> 4);
          uint32_t af[4];
          ldsm4(af, S0 + r * 128 + ((ch ^ (r & 7)) << 4));
          if (q == 0) exl3::mma8_0(c[i][0], af, b0), exl3::mma8_0(c[i][1], af, b1);
          else exl3::mma8(c[i][0], af, b0), exl3::mma8(c[i][1], af, b1);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int mt = 2 * mp + i;
        const float s0 = sS[mt * 16 + g], s1 = sS[mt * 16 + g + 8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          T[mt][h][0] = __fmaf_rn(float(c[i][h][0]), s0, T[mt][h][0]);
          T[mt][h][1] = __fmaf_rn(float(c[i][h][1]), s0, T[mt][h][1]);
          T[mt][h][2] = __fmaf_rn(float(c[i][h][2]), s1, T[mt][h][2]);
          T[mt][h][3] = __fmaf_rn(float(c[i][h][3]), s1, T[mt][h][3]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) latent::mb_arrive(&empty[b]);
    if (++b == ST) b = 0, ph ^= 1u;
    if ((!a.ch1 && (kb & 7) == 7) || kb + 1 == nkb) {  // (P1444: the last only)
#pragma unroll
      for (int mt = 0; mt < MI; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 4; ++j) tot[mt][h][j] = __fadd_rn(tot[mt][h][j], T[mt][h][j]), T[mt][h][j] = 0.f;
    }
  }
  pdl_wait();
  latent::bar_sync(1, NC);
  pdl_launch();
  float* P = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int mt = 0; mt < MI; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cc = warp * 16 + h * 8 + 2 * t4, r = mt * 16 + g;
      *reinterpret_cast<float2*>(P + r * kPS + cc) = make_float2(tot[mt][h][0], tot[mt][h][1]);
      *reinterpret_cast<float2*>(P + (r + 8) * kPS + cc) = make_float2(tot[mt][h][2], tot[mt][h][3]);
    }
  latent::bar_sync(1, NC);
  for (int r = warp; r < kGemmRows && m0 + r < a.M; r += NC / 32) {
    const float4 q = *reinterpret_cast<const float4*>(P + r * kPS + 4 * lane);
    float v[4] = {q.x, q.y, q.z, q.w};
    epi(a, v, lane, m0 + r, nb * 128 + 4 * lane);
  }
}

// ---- P1410 fitq_pf8n (FitqModel::pf8n) gemm8r_k: the cached A8 prompt GEMM persistent, warps of whole rows, the
// epilogue in registers, a prompt chunk's members in one launch ------------------------------------------------------
// One CTA an SM over the tiles t = blockIdx.x, + gridDim.x, … (gemm8c_k's order, the members' column blocks one after
// another in each 1024-row group: q ‖ k ‖ v ‖ gate's narrow k / v no grids of their own); the producers (gemm8c_k's
// copies) stream every tile's blocks through one ring without a drain, so a tile's first stages land while the
// consumers finish the previous one. Consumer warp w: rows 16 w … 16 w + 15, all 8 column tiles (the block's A
// fragments loaded once, 16 registers; the column tiles 4 at a time: 8 chains in flight), so a row's 128 outputs sit
// in its 4 lanes (g) and the epilogue needs no shared memory: v = fma(−c8, S, v), v ·
// fl(s_row · unit), H128 as fwht128's stages (strides 1, 8, 16, 32, 64 in-lane, 2 and 4 across the 4 lanes), · 2^-3.5
// · σ_out, stored from the registers. The int sums are exact (any MMA order), each output's T and total fp32 chains and
// its epilogue operations are gemm8c_k's: same bits (test_fitqd.py --glim). Unit (results/runs/2026-12-28-mg15-a8c
// glim3, M 2048, ms a call off → on): q ‖ k ‖ v ‖ gate 1.104 → 0.918, gate ‖ up 4.298 → 3.876, down 2.366 → 2.235, o
// 0.745 → 0.579 (cold 0.661). (Measured, not kept: the members in one launch of gemm8c_k's form, not persistent —
// q ‖ k ‖ v ‖ gate 0.984, gate ‖ up 4.321; that form's consumers as 2 × 4 warps of 64 × 32 — within ±1 %; this
// kernel with a stage's A by one TMA tensor copy (128B swizzle) and B by one bulk copy (UTMALDG / UBLKCP, .shared::cta)
// — 2–4 % slower at every shape, glim4: gate ‖ up 3.996, down 2.293, o 0.594.)
struct Args8N {
  Args a[4];
  int n, cb[5];  // member i: the launch's column blocks cb[i] … cb[i + 1] − 1
  // P1412 (gemm8r_k<true>, fitq_glu_n): a[0] / a[1] a gate ‖ up pair of the same out — gy [M][gldy] bf16 = the SwiGLU
  // of the pair's fp32 epilogue values; gws the CTAs' scratch (gridDim · kGluWs floats). Unused by gemm8r_k<false>
  float* gws;
  bf16* gy;
  int gldy;
  int g9;  // bit 0 FitqModel::grp9: tgrp's joined last group, the dead warps of a partial row tile; bit 1 g16
};
// P1427 (gemm8r_k V & 1, FitqModel::pf8m): a block's s8 sums start at 1.5 · 2^23 as fp32 bits (0x4B400000) instead of
// 0 — the MMA's d then holds fl(Σ) + 1.5 · 2^23's bits (|Σ| ≤ 128 · 127 · 128 < 2^22: exact), and fl(Σ) =
// fl(bits − 1.5 · 2^23) is one fp32 subtract (exact) instead of the s32 → f32 conversion (the conversion unit's quarter
// rate): the same value, the same fma chains — same bits
__device__ __forceinline__ void mma8_m(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], int m) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(m));
}
#ifdef FITQ_TEST_KO
// (tests: gemm8r_k KO 8's phase cycles, summed over a launch's CTAs — consumers 0 full waits, 1 main loops, 2
// epilogues, 3 tiles · warps; producer 0's thread 0: 4 empty waits, 5 the CTA's cycles, 6 CTAs)
__device__ unsigned long long g_r8p[8];
#endif
namespace r8 {
// the ring, full / empty [ST], the V & 2 B halves' full / empty [2][ST]
constexpr int SMEM = c8k::RING + 6 * c8k::ST * 8;
static_assert(SMEM <= kSmemBlock, "gemm8r smem");
}  // namespace r8
// P1412: a CTA's scratch — each consumer thread's 64 fp32 epilogue values of the gate's tile (8 column tiles × 2 × 4),
// a value i of thread t at [i][t] (coalesced; written and read back by the same thread only)
constexpr int kGluWs = 64 * c8k::NC;
// (glu_f32: above, beside Args)
__device__ __forceinline__ void tile8(const Args8N& an, int t, int nrb, int ncb, int& mi, int& nb, int& m0) {
  int rb0, gs, wi;
  tgrp(t, nrb, ncb, an.g9, rb0, gs, wi);  // (FitqModel::grp9, g16)
  const int cbg = wi / gs;
  m0 = (rb0 + wi % gs) * kGemmRows;
  mi = 0;
  while (mi + 1 < an.n && cbg >= an.cb[mi + 1]) ++mi;
  nb = cbg - an.cb[mi];
}
// a butterfly pair (lo, hi) → (lo + hi, lo − hi), fwht128's operations
__device__ __forceinline__ void bfly(float& lo, float& hi) {
  const float a = __fadd_rn(lo, hi), b = __fsub_rn(lo, hi);
  lo = a, hi = b;
}
// GLU (P1412, fitq_glu_n): a tile is a pair — the gate's column block nb (a[0]) then the up's nb (a[1]) on the same rows,
// in gemm8c_k's group order over the gate's column blocks; each member's main loop and epilogue operations as below
// (same bits as each its own member), then the gate's fp32 values to the CTA's scratch, the up's with them through
// glu_f32 to gy as bf16 (no fp32 output written)
// V (the model's forms, each the same bits): 1 P1427's sums from 1.5 · 2^23 (mma8_m) — fl(Σ) by an fp32 subtract;
// 2 a stage in three parts on barriers of their own — the rows' block + scales (released once the consumers' A
// fragments and scales are in registers, before the MMAs), the column tiles 0–3's fragments and 4–7's (each released
// after its MMAs) — so the producers refill a stage's parts as each is read, not after the whole block (P1427 with 1)
// (P1429 fitq_pf8e retired 12-30: V 4, the epilogue under the next tile's MMAs by a warpgroup of epilogue warps fed the
// totals through L2-resident slots — same bits, but the slots' traffic cost what the hidden epilogue saved: TP2 chunk
// @0 1,840 → 1,855 ms, TP1 3,480 → 3,486 (mg15-pf e1); code removed)
// KO (tests, FITQ_TEST_KO builds: timing only, wrong values): 1 consumers without the block's MMAs / fma (waits and
// arrives only), 2 producers without copies (arrives only), 4 no epilogue; 8 the phase cycles into g_r8p (right values)
// F (the call's compile-time forms, each the same stored values): bit 0 grp9's dead warps (a call with a partial last row
// tile only — the runtime test in the loop cost the full-tile calls 5–7 %: m5f-pfC reg.log, 372877cd → d2eb0cc2's
// form at Flash's shapes), bit 1 P1444's one chain
template <bool GLU, int V = 0, int KO = 0, int F = 0>
__global__ void __launch_bounds__(c8k::NTH, 1) gemm8r_k(const __grid_constant__ Args8N an) {
  using namespace c8k;
#ifdef FITQ_TEST_KO
#define R8P(...) \
  if constexpr ((KO & 8) != 0) { __VA_ARGS__; }
#define R8C ((KO & 8) ? clock64() : 0ll)
#else
  static_assert(KO == 0, "gemm8r_k knockouts: test builds only");
#define R8P(...)
#define R8C 0ll
#endif
  [[maybe_unused]] const long long ck0_ = R8C;
  [[maybe_unused]] unsigned long long pwait_ = 0, cwait_ = 0, cloop_ = 0, cepi_ = 0;
  constexpr int NM = GLU ? 2 : 1;  // members a tile
  extern __shared__ __align__(128) uint4 sm[];
  unsigned char* smb = reinterpret_cast<unsigned char*>(sm);
  auto Aof = [&](int b) { return smb + b * STAGE; };  // a stage: the rows' block | the fragments | the block scales
  auto Bof = [&](int b) { return smb + b * STAGE + A_ST; };
  auto Sof = [&](int b) { return smb + b * STAGE + A_ST + B_ST; };
  uint64_t* full = reinterpret_cast<uint64_t*>(smb + RING);
  uint64_t* empty = full + ST;
  uint64_t* fullb = empty + ST;      // (V & 2) [2][ST]: the column tiles 0–3 | 4–7's fragments of a stage
  uint64_t* emptyb = fullb + 2 * ST;
  static_assert(V >= 0 && V < 4, "gemm8r_k forms: V 0 … 3");
  constexpr int NPV = NP;  // producer threads
  static_assert(!(KO & 1) || V == 0, "gemm8r_k: knockout 1 with the base form only");
  const int ncb = GLU ? an.cb[1] : an.cb[an.n], nrb = cdiv(an.a[0].M, kGemmRows), ntile = nrb * ncb;
  const int M = an.a[0].M, in = an.a[0].in, nkb = in / 128;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; ++b) latent::mb_init(&full[b], NPV), latent::mb_init(&empty[b], NC / 32);
    if constexpr ((V & 2) != 0)
#pragma unroll
      for (int b = 0; b < 2 * ST; ++b) latent::mb_init(&fullb[b], NPV), latent::mb_init(&emptyb[b], NC / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  if (warp >= NC / 32) {  // ================= producers (gemm8c_k's copies, every tile's blocks in turn) =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC;
    pdl_wait();
    int b = 0, kg = 0;
    uint32_t ph = 0;
    for (int t = blockIdx.x; t < ntile; t += gridDim.x) {
      int mt, nb, m0;
      tile8(an, t, nrb, ncb, mt, nb, m0);  // (GLU: the gate's column blocks only — mt 0)
#pragma unroll 1
      for (int h = 0; h < NM; ++h) {
      const int mi = GLU ? h : mt;
      const Args& a = an.a[mi];
      const int out = a.out, rb = a.rb8 ? a.rb8 : in, rb8 = a.rb8;
      const uint8_t* a8 = reinterpret_cast<const uint8_t*>(a.a8);
      const float* s8 = a.s8;
      const unsigned char* bsrc = reinterpret_cast<const unsigned char*>(a.bf) + size_t(nb) * 8 * 4 * 32 * 16;
      const size_t bstep = size_t(out / 16) * 4 * 32 * 16;
      const int ntl = min(8, out / 16 - nb * 8);
      for (int kb = 0; kb < nkb; ++kb, ++kg) {
        [[maybe_unused]] const long long w0_ = R8C;
        if (kg >= ST) latent::mb_wait(&empty[b], ph);
        R8P(if (pt == 0) pwait_ += clock64() - w0_);
        auto cpb = [&](int j0, int j1) {  // the fragments' 16-byte pieces pt + NPV j, j0 ≤ j < j1 (column tile u / 128)
#pragma unroll
          for (int j = j0; j < j1; ++j) {
            const int u = pt + j * NPV;
            const bool ok = u / (4 * 32) < ntl;
            cp16(Bof(b) + u * 16, ok ? bsrc + size_t(kb) * bstep + u * 16 : bsrc, ok);
          }
        };
        if constexpr (!(KO & 2)) {
        if constexpr (!(V & 2)) cpb(0, B_ST / 16 / NPV);
#pragma unroll
        for (int j = 0; j < kGemmRows * 8 / NPV; ++j) {
          const int u = pt + j * NPV, r = u >> 3, p = u & 7;
          const bool ok = m0 + r < M;
          cp16(Aof(b) + r * 128 + ((p ^ (r & 7)) << 4), a8 + size_t(ok ? m0 + r : 0) * rb + size_t(kb) * 128 + p * 16, ok);
        }
#pragma unroll
        for (int sr = pt; sr < kGemmRows; sr += NPV) {
          const bool ok = m0 + sr < M;
          const int r = ok ? m0 + sr : 0, k = ok ? kb : 0;
          const float* sp = rb8 ? reinterpret_cast<const float*>(a8 + size_t(r) * rb + in) + k : s8 + size_t(r) * nkb + k;
          w8::cp4(Sof(b) + sr * 4, static_cast<const void*>(sp), ok);
        }
        }
        latent::cp_arrive(&full[b]);
        if constexpr ((V & 2) != 0)  // (P1429: each half of the fragments when its slot is read)
#pragma unroll
          for (int hb = 0; hb < 2; ++hb) {
            [[maybe_unused]] const long long w1_ = R8C;
            if (kg >= ST) latent::mb_wait(&emptyb[hb * ST + b], ph);
            R8P(if (pt == 0) pwait_ += clock64() - w1_);
            if constexpr (!(KO & 2)) cpb(hb * (B_ST / 32 / NPV), (hb + 1) * (B_ST / 32 / NPV));
            latent::cp_arrive(&fullb[hb * ST + b]);
          }
        if (++b == ST) {
          b = 0;
          if (kg >= 2 * ST - 1) ph ^= 1u;
        }
      }
      }
    }
    cp_wait<0>();
    R8P(if (pt == 0) atomicAdd(&g_r8p[4], pwait_), atomicAdd(&g_r8p[5], (unsigned long long)(clock64() - ck0_)),
        atomicAdd(&g_r8p[6], 1ull));
    return;
  }
  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t4 = lane & 3;
  int b = 0;
  uint32_t ph = 0;
  bool first = true;
  [[maybe_unused]] long long el_ = 0;  // (KO 8: the last epilogue's start)
  [[maybe_unused]] unsigned long long ntl_ = 0;
  int cq = 0;  // (V & 1: 1.5 · 2^23 a lane, opaque — one register the chains' first MMAs read)
  if constexpr ((V & 1) != 0) asm volatile("mov.b32 %0, 0x4B400000;\n" : "=r"(cq));
  for (int t = blockIdx.x; t < ntile; t += gridDim.x) {
#pragma unroll 1
    for (int hm = 0; hm < NM; ++hm) {
    int mi, nb, m0;
    tile8(an, t, nrb, ncb, mi, nb, m0);
    if (GLU) mi = hm;
    // FitqModel::grp9: a warp whose 16 rows all lie past M (a call's last, partial row tile) reads and multiplies
    // nothing — its stages' barriers kept, nothing of it stored (rows past M never are): the same stored values
    const bool dead = (F & 1) && (an.g9 & 1) && m0 + 16 * warp >= M;
    float tot[8][2][4] = {}, T[8][2][4] = {};  // [column tile][half][j]: rows 16 w + g (j 0, 1), + 8 (j 2, 3)
    [[maybe_unused]] const long long l0_ = R8C;
    R8P(if (el_) cepi_ += l0_ - el_; ++ntl_);
    const int cb8 = (F & 4) ? an.a[mi].cs * 8 : 0;  // (FitqLin::kcut: the upper part's first K128 block; 0 none)
    // ---- epilogue from the registers (epi / finish_store's operations): row 16 w + g (j 0, 1), + 8 (j 2, 3); column
    // 16 ct + 8 h + 2 t4 + e of the block. part: 0 the whole k (after the loop); F & 4 (FitqLin::kcut) 1 the lower
    // part at the cut, 2 the upper after the loop — epi's parts (S, the kAddB store)
    // Load order (s26 EPI; each value's operations and their order unchanged — same bits): the call's fields read once
    // into registers; the centre sums and s_row issued together first, sout's before the butterflies; the stores'
    // read halves (kAddB / kAcc's y, the GLU gate's scratch) a row's all before that row's stores, the output mode
    // chosen once a tile (not per element) — a store no longer orders the next element's loads behind it
    auto epil = [&](int part) {
      const Args& a = an.a[mi];
      const float c8 = a.c8, unit = a.unit;
      const int out = a.out, omode = a.omode, ldy = a.ldy, rot = a.rot;
      const float* const s_row = a.s_row;
      const half* const sout = a.sout;
      const int r0 = m0 + 16 * warp + g, c0 = nb * 128 + 2 * t4;
      float S0r = 0.f, S1r = 0.f;  // (rows past M: computed, not stored — the shuffles below need every lane)
      if (c8 != 0.f) {
        // (part 2, FitqLin::kcut: the upper part's centre sums S8[M + row])
        auto S8p = [&](int r) { return part == 2 ? a.S8[M + r] : S8_of(a, r); };
        S0r = r0 < M ? S8p(r0) : 0.f, S1r = r0 + 8 < M ? S8p(r0 + 8) : 0.f;
      }
      float2 sr[8][2];
#pragma unroll
      for (int ct = 0; ct < 8; ++ct)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = c0 + 16 * ct + 8 * h;
          sr[ct][h] = col < out ? *reinterpret_cast<const float2*>(s_row + col) : make_float2(0.f, 0.f);
        }
      if (c8 != 0.f) {
#pragma unroll
        for (int ct = 0; ct < 8; ++ct)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float* x = tot[ct][h];
            x[0] = __fmaf_rn(-c8, S0r, x[0]), x[1] = __fmaf_rn(-c8, S0r, x[1]);
            x[2] = __fmaf_rn(-c8, S1r, x[2]), x[3] = __fmaf_rn(-c8, S1r, x[3]);
          }
      }
#pragma unroll
      for (int ct = 0; ct < 8; ++ct)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float u0 = __fmul_rn(sr[ct][h].x, unit), u1 = __fmul_rn(sr[ct][h].y, unit);
          float* x = tot[ct][h];
          x[0] = __fmul_rn(x[0], u0), x[1] = __fmul_rn(x[1], u1), x[2] = __fmul_rn(x[2], u0), x[3] = __fmul_rn(x[3], u1);
        }
      if (rot && !(KO & 32)) {
        __half2 so[8][2];  // (issued here: in flight under the butterflies)
#pragma unroll
        for (int ct = 0; ct < 8; ++ct)
#pragma unroll
          for (int h = 0; h < 2; ++h) so[ct][h] = *reinterpret_cast<const __half2*>(sout + c0 + 16 * ct + 8 * h);
        // stride 1: e (j 0 | 1, 2 | 3)
#pragma unroll
        for (int ct = 0; ct < 8; ++ct)
#pragma unroll
          for (int h = 0; h < 2; ++h) bfly(tot[ct][h][0], tot[ct][h][1]), bfly(tot[ct][h][2], tot[ct][h][3]);
        // strides 2, 4: t4's bits (lane xor 1, 2), fwht128's shuffle stage
#pragma unroll
        for (int m = 1; m < 4; m <<= 1)
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const float v = tot[ct][h][j], o = __shfl_xor_sync(0xffffffffu, v, m);
                tot[ct][h][j] = (lane & m) ? __fsub_rn(o, v) : __fadd_rn(v, o);
              }
        // stride 8: h; strides 16, 32, 64: ct's bits
#pragma unroll
        for (int ct = 0; ct < 8; ++ct)
#pragma unroll
          for (int j = 0; j < 4; ++j) bfly(tot[ct][0][j], tot[ct][1][j]);
#pragma unroll
        for (int sb = 1; sb < 8; sb <<= 1)
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
            if (!(ct & sb))
#pragma unroll
              for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) bfly(tot[ct][h][j], tot[ct | sb][h][j]);
#pragma unroll
        for (int ct = 0; ct < 8; ++ct)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float o0 = __low2float(so[ct][h]), o1 = __high2float(so[ct][h]);
            float* x = tot[ct][h];
            x[0] = __fmul_rn(__fmul_rn(x[0], kHad), o0), x[1] = __fmul_rn(__fmul_rn(x[1], kHad), o1);
            x[2] = __fmul_rn(__fmul_rn(x[2], kHad), o0), x[3] = __fmul_rn(__fmul_rn(x[3], kHad), o1);
          }
      }
      if constexpr ((KO & 16) != 0) {  // (G4 study: no stores — the values kept live)
        float z = 0.f;
#pragma unroll
        for (int ct = 0; ct < 8; ++ct)
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j) z += tot[ct][h][j];
        if (z == 1.2345e-30f) an.gy[0] = __float2bfloat16_rn(z);
        return;
      }
      if constexpr (GLU) {  // P1412: the gate's values kept (the CTA's scratch, this thread's slots), the up's stored with them
        float* ws = an.gws + size_t(blockIdx.x) * kGluWs + tid;
        if (hm == 0) {
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
              for (int j = 0; j < 4; ++j) __stcg(ws + ((ct * 2 + h) * 4 + j) * NC, tot[ct][h][j]);
          return;
        }
#pragma unroll
        for (int rs = 0; rs < 2; ++rs) {
          const int row = r0 + 8 * rs;
          if (row >= M) continue;
          float gv[8][2][2];  // (the row's gate values first — this thread's own slots, written at hm 0)
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int i = (ct * 2 + h) * 4 + 2 * rs;
              gv[ct][h][0] = __ldcg(ws + i * NC), gv[ct][h][1] = __ldcg(ws + (i + 1) * NC);
            }
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = c0 + 16 * ct + 8 * h;
              if (col >= out) continue;
              const __nv_bfloat162 w = __floats2bfloat162_rn(glu_f32(gv[ct][h][0], tot[ct][h][2 * rs]),
                                                             glu_f32(gv[ct][h][1], tot[ct][h][2 * rs + 1]));
              *reinterpret_cast<__nv_bfloat162*>(an.gy + size_t(row) * an.gldy + col) = w;
            }
        }
        return;
      }
      if (omode == kF32) {
        float* const yf = static_cast<float*>(a.y);
#pragma unroll
        for (int rs = 0; rs < 2; ++rs) {
          const int row = r0 + 8 * rs;
          if (row >= M) continue;
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = c0 + 16 * ct + 8 * h;
              if (col >= out) continue;
              *reinterpret_cast<float2*>(yf + size_t(row) * ldy + col) =
                  make_float2(tot[ct][h][2 * rs], tot[ct][h][2 * rs + 1]);
            }
        }
      } else if (omode == kAcc) {
        float* const yf = static_cast<float*>(a.y);
#pragma unroll
        for (int rs = 0; rs < 2; ++rs) {
          const int row = r0 + 8 * rs;
          if (row >= M) continue;
          float2 o[8][2];  // (the row's old values first)
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = c0 + 16 * ct + 8 * h;
              o[ct][h] = col < out ? *reinterpret_cast<const float2*>(yf + size_t(row) * ldy + col) : make_float2(0.f, 0.f);
            }
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = c0 + 16 * ct + 8 * h;
              if (col >= out) continue;
              o[ct][h].x = __fadd_rn(o[ct][h].x, tot[ct][h][2 * rs]), o[ct][h].y = __fadd_rn(o[ct][h].y, tot[ct][h][2 * rs + 1]);
              *reinterpret_cast<float2*>(yf + size_t(row) * ldy + col) = o[ct][h];
            }
        }
      } else if (part == 2 || omode == kAddB) {  // (the upper part onto the lower's bf16: epi's kAddB)
        bf16* const yb = static_cast<bf16*>(a.y);
        __nv_bfloat162 lo[2][8][2];  // (both rows' lower-part values first: this thread's own part 1 stores)
#pragma unroll
        for (int rs = 0; rs < 2; ++rs)
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int row = r0 + 8 * rs, col = c0 + 16 * ct + 8 * h;
              lo[rs][ct][h] = row < M && col < out
                                  ? *reinterpret_cast<const __nv_bfloat162*>(yb + size_t(row) * ldy + col)
                                  : __floats2bfloat162_rn(0.f, 0.f);
            }
#pragma unroll
        for (int rs = 0; rs < 2; ++rs) {
          const int row = r0 + 8 * rs;
          if (row >= M) continue;
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = c0 + 16 * ct + 8 * h;
              if (col >= out) continue;
              const float v0 = tot[ct][h][2 * rs], v1 = tot[ct][h][2 * rs + 1];
              const float2 l = __bfloat1622float2(lo[rs][ct][h]);
              *reinterpret_cast<__nv_bfloat162*>(yb + size_t(row) * ldy + col) =
                  __floats2bfloat162_rn(__fadd_rn(l.x, __bfloat162float(__float2bfloat16_rn(v0))),
                                        __fadd_rn(l.y, __bfloat162float(__float2bfloat16_rn(v1))));
            }
        }
      } else {
        bf16* const yb = static_cast<bf16*>(a.y);
        const float act_c = a.act_c, act_ci = a.act_ci;
#pragma unroll
        for (int rs = 0; rs < 2; ++rs) {
          const int row = r0 + 8 * rs;
          if (row >= M) continue;
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = c0 + 16 * ct + 8 * h;
              if (col >= out) continue;
              __nv_bfloat162 w = __floats2bfloat162_rn(tot[ct][h][2 * rs], tot[ct][h][2 * rs + 1]);
              if (act_c != 0.f) {  // P1413: relu2c on the bf16 values (the separate pass's operations)
                const float2 hv = __bfloat1622float2(w);
                w = __floats2bfloat162_rn(relu2c_f(hv.x, act_c, act_ci), relu2c_f(hv.y, act_c, act_ci));
              }
              *reinterpret_cast<__nv_bfloat162*>(yb + size_t(row) * ldy + col) = w;
            }
        }
      }
    };
#pragma unroll 1
    for (int kb = 0; kb < nkb; ++kb) {
      [[maybe_unused]] const long long w0_ = R8C;
      latent::mb_wait(&full[b], ph);
      R8P(cwait_ += clock64() - w0_);
      if (dead) {
        if constexpr ((V & 2) != 0) {  // (P1429's barriers as a reading warp's)
          __syncwarp();
          if (lane == 0) latent::mb_arrive(&empty[b]);
#pragma unroll 1
          for (int hc = 0; hc < 2; ++hc) {
            latent::mb_wait(&fullb[hc * ST + b], ph);
            __syncwarp();
            if (lane == 0) latent::mb_arrive(&emptyb[hc * ST + b]);
          }
        }
      } else if constexpr (!(KO & 1)) {
      const unsigned char* S0 = Aof(b);
      const uint4* bq = reinterpret_cast<const uint4*>(Bof(b)) + lane;
      const float* sS = reinterpret_cast<const float*>(Sof(b));
      const float s0 = sS[16 * warp + g], s1 = sS[16 * warp + g + 8];
      uint32_t af[4][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int r = 16 * warp + (lane & 15), ch = 2 * q + (lane >> 4);
        ldsm4(af[q], S0 + r * 128 + ((ch ^ (r & 7)) << 4));
      }
      if constexpr ((V & 2) != 0) {  // (P1429: the rows' block and scales read — their slot free)
        __syncwarp();
        if (lane == 0) latent::mb_arrive(&empty[b]);
      }
#pragma unroll
      for (int hc = 0; hc < 2; ++hc) {
        if constexpr ((V & 2) != 0) {
          [[maybe_unused]] const long long w1_ = R8C;
          latent::mb_wait(&fullb[hc * ST + b], ph);
          R8P(cwait_ += clock64() - w1_);
        }
        int c[4][2][4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = bq[(4 * hc + u) * 128 + q * 32];
            const uint32_t b0[2] = {v.x, v.y}, b1[2] = {v.z, v.w};
            if (q == 0) {
              if constexpr ((V & 1) != 0) mma8_m(c[u][0], af[q], b0, cq), mma8_m(c[u][1], af[q], b1, cq);
              else exl3::mma8_0(c[u][0], af[q], b0), exl3::mma8_0(c[u][1], af[q], b1);
            } else exl3::mma8(c[u][0], af[q], b0), exl3::mma8(c[u][1], af[q], b1);
          }
        }
        // fl(Σ): the conversion, or (V & 1) the sum's bits less 1.5 · 2^23 — the same value
        auto fl = [&](int v) {
          if constexpr ((V & 1) != 0) return __fsub_rn(__int_as_float(v), 12582912.0f);
          else return float(v);
        };
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float* x = T[4 * hc + u][h];
            x[0] = __fmaf_rn(fl(c[u][h][0]), s0, x[0]);
            x[1] = __fmaf_rn(fl(c[u][h][1]), s0, x[1]);
            x[2] = __fmaf_rn(fl(c[u][h][2]), s1, x[2]);
            x[3] = __fmaf_rn(fl(c[u][h][3]), s1, x[3]);
          }
        if constexpr ((V & 2) != 0) {  // (P1429: this half's fragments read)
          __syncwarp();
          if (lane == 0) latent::mb_arrive(&emptyb[hc * ST + b]);
        }
      }
      }
      if constexpr (!(V & 2)) {
        __syncwarp();
        if (lane == 0) latent::mb_arrive(&empty[b]);
      }
      if (++b == ST) b = 0, ph ^= 1u;
      // a K1024 split ends (P1444: the last only; F & 4: the cut's too): total += T, T = +0
      if ((!(F & 2) && (kb & 7) == 7) || kb + 1 == nkb || ((F & 4) && kb + 1 == cb8)) {
#pragma unroll
        for (int ct = 0; ct < 8; ++ct)
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j) tot[ct][h][j] = __fadd_rn(tot[ct][h][j], T[ct][h][j]), T[ct][h][j] = 0.f;
      }
      if constexpr ((F & 4) != 0) {  // FitqLin::kcut: the lower part's epilogue (bf16 to y) here, the total from +0 again
        if (kb + 1 == cb8) {
          if (first) {
            pdl_wait();
            first = false;
          }
          if (!dead && !(KO & 4)) epil(1);
#pragma unroll
          for (int ct = 0; ct < 8; ++ct)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
              for (int j = 0; j < 4; ++j) tot[ct][h][j] = 0.f;
        }
      }
    }
    R8P(el_ = clock64(); cloop_ += el_ - l0_);
    // ---- the epilogue (epil above: epi / finish_store's operations from the registers)
    if (first) {
      pdl_wait();  // (the epilogue reads the operand's S and writes y)
      first = false;
    }
    if (t + int(gridDim.x) >= ntile && hm == NM - 1) pdl_launch();
    if constexpr ((KO & 4) != 0) continue;
    if (dead) continue;  // (grp9: no row of it stored)
    epil(cb8 > 0 ? 2 : 0);
    }
  }
  R8P(if (el_) cepi_ += clock64() - el_;
      if (lane == 0) atomicAdd(&g_r8p[0], cwait_), atomicAdd(&g_r8p[1], cloop_), atomicAdd(&g_r8p[2], cepi_),
      atomicAdd(&g_r8p[3], ntl_));
}
#undef R8P
#undef R8C

// ---- P1444 fitq_q256 (FitqModel::ch1 + q256): the cached A8 prompt GEMM in 192 × 128 tiles ------------------------------
// Only with P1444's one chain a K128 block (v = +0 + fma(fl(Σ_b), s_b, ·) over every block from +0 — no K1024 split's
// second fp32 set): a CTA a 192-row × 128-column tile (one an SM), 12 warps of 32 rows × 64 columns (64 fp32
// accumulators and a block's 64 int sums a thread: ≤ 168 registers at 384 threads), the weights as the MMA's A (16
// columns × k32 from the decode cache's B fragments, the registers swapped), the operand rows as its B (ldmatrix of
// 8-row groups); the blocks through a ring of 4 half-block (k64) slots filled by the warps themselves 3 halves ahead
// (a half's copies by one warp in turn — warp h % 12 refills the slot of half h − 4 once every warp is done with it, on
// mbarriers: no CTA barrier, the warps drift so one's loads overlap another's MMAs; ~62 KB in flight — the L2 → shared
// copies need ~50 KB at ~16.8 B/clk an SM; a 2-stage ring of whole 256-row blocks held 48 KB and ran its copies at
// ~10.5 B/clk, m5f-pfC u7 ko1; a CTA barrier a half kept the warps in step: compute alone 1.73× the floor, u8); the int sums from 1.5 · 2^23
// (P1427's fl(Σ) by one fp32 subtract), the k32 loop not unrolled (ptxas hoisted the next steps' fragments: spills —
// u2–u7). The staged bytes a MAC are 0.83 of the 128 × 128 tile's. Each output's int sums (exact), its chain and the
// epilogue's operations are the other kernels' under P1444 (gemm8c_k's epi; P1413's relu2c on the bf16 store): same bits.
// KO (tests, FITQ_TEST_KO builds: timing only, wrong values): 1 no MMA / chain (copies and barriers only), 2 no copies
// past the first 3 halves (compute on the slots as they are)
namespace q8 {
constexpr int NT = 384, MR = 192, NS = 4;
constexpr int A_H = MR * 64, B_H = 8 * 2 * 32 * 16, S_H = MR * 4, SLOT = A_H + B_H + S_H;  // a half-block slot
constexpr int O_BAR = NS * SLOT, SMEM = O_BAR + 2 * NS * 8;  // the slots, full / empty [NS]
static_assert(SMEM <= kSmemBlock && 96 * kPS * 4 <= O_BAR && SLOT % 128 == 0, "gemm8q tile");
}  // namespace q8
template <int KO = 0>
__global__ void __launch_bounds__(q8::NT, 1) gemm8q_k(const __grid_constant__ Args8N an) {
  using namespace q8;
#ifndef FITQ_TEST_KO
  static_assert(KO == 0, "gemm8q_k knockouts: test builds only");
#endif
  extern __shared__ __align__(128) uint4 sm[];
  unsigned char* smb = reinterpret_cast<unsigned char*>(sm);
  const int ncb = an.cb[an.n], nrb = cdiv(an.a[0].M, MR), M = an.a[0].M, in = an.a[0].in, nkb = in / 128;
  // tile order: groups of G row blocks — as many as keep their operand ≤ 12 MiB of the L2 (GDP input, K 5632: 11, a
  // 2,048-row lane whole: the weights' fragments read once a call) — the row blocks fastest in a group
  const int G = max(1, min(nrb, int((size_t(12) << 20) / (size_t(MR) * in))));
  const int t = blockIdx.x, per = G * ncb, grp = t / per, wi = t - grp * per, gs = min(G, nrb - G * grp);
  const int cbg = wi / gs, m0 = (G * grp + wi % gs) * MR;
  int mi = 0;
  while (mi + 1 < an.n && cbg >= an.cb[mi + 1]) ++mi;
  const Args& a = an.a[mi];
  const int nb = cbg - an.cb[mi];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, c = lane & 3;
  const int m_off = (wid >> 1) * 32, n0 = (wid & 1) * 4;
  const int last = min(MR, M - m0) - 1;  // the tile's last row (rows past it: zeros, computed, never stored)
  const int nh2 = 2 * nkb;               // half blocks
  // half h's copies into slot h % NS: the rows' 64 bytes kb · 128 + 64 (h & 1) … (4 pieces of 16 B, piece p of row r
  // at p ^ ((r >> 1) & 3): ldmatrix's 8 rows on distinct bank groups), the column block's fragments of k32 steps
  // 2 (h & 1), + 1 (8 tiles × 1 KB), and with the second half the rows' block scales
  uint64_t* full = reinterpret_cast<uint64_t*>(smb + O_BAR);
  uint64_t* empty = full + NS;
  // (half h's copies by warp h % 12 alone, its lanes over the pieces: the other warps never wait for them)
  auto copies = [&](int h) {
    int tid = lane;
    asm("" : "+r"(tid) : "r"(h));
    const int kb = h >> 1, hh = h & 1;
    unsigned char* S0 = smb + (h % NS) * SLOT;
    const int rb = a.rb8 ? a.rb8 : in;
    const uint8_t* a8 = reinterpret_cast<const uint8_t*>(a.a8);
#pragma unroll 4
    for (int j = 0; j < MR * 4 / 32; ++j) {  // 192 rows × 4 pieces
      const int u = tid + j * 32, r = u >> 2, p = u & 3;
      const bool ok = r <= last;
      cp16(S0 + r * 64 + ((p ^ ((r >> 1) & 3)) << 4),
           a8 + size_t(ok ? m0 + r : 0) * rb + size_t(kb) * 128 + hh * 64 + p * 16, ok);
    }
    const unsigned char* bs = reinterpret_cast<const unsigned char*>(a.bf) + size_t(nb) * 8 * 4 * 32 * 16 +
                              size_t(kb) * size_t(a.out / 16) * 4 * 32 * 16 + hh * 2 * 32 * 16;
#pragma unroll 4
    for (int u = tid; u < B_H / 16; u += 32) {  // tile ct's k32 steps 2 hh, + 1: 1 KB at ct · 4 · 512 (+ hh · 1 KB)
      const int ct = u >> 6, w = u & 63;
      cp16(S0 + A_H + u * 16, bs + ct * 4 * 32 * 16 + w * 16, true);
    }
    if (hh)
#pragma unroll
      for (int sr = tid; sr < MR; sr += 32) {  // the rows' block scales
        const bool ok = sr <= last;
        const int r = ok ? m0 + sr : 0;
        const float* sp = a.rb8 ? reinterpret_cast<const float*>(a8 + size_t(r) * rb + in) + (ok ? kb : 0)
                                : a.s8 + size_t(r) * nkb + (ok ? kb : 0);
        w8::cp4(S0 + A_H + B_H + sr * 4, static_cast<const void*>(sp), ok);
      }
    latent::cp_arrive(&full[h % NS]);
  };
  float acc[4][4][4];  // [column tile n0 + nn][row group 8 nm][d]: P1444's one chain, from +0
#pragma unroll
  for (int nn = 0; nn < 4; ++nn)
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[nn][q][j] = 0.f;
  int d[4][4][4];  // a block's int sums, from 1.5 · 2^23's bits (P1427: fl(Σ) one fp32 subtract)
  const bool real = m_off <= last;  // (the warp's rows all past M: no products)
  // a lane's ldmatrix row and 16-byte piece (lanes 8 – 15 / 24 – 31: the k32 step's upper 16 bytes)
  const int lrow = m_off + ((lane >> 4) << 3) + (lane & 7), lkh = (lane >> 3) & 1;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < NS; ++i) latent::mb_init(&full[i], 32), latent::mb_init(&empty[i], NT / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  pdl_wait();
#pragma unroll 1
  for (int h = wid; h < NS - 1 && h < nh2; h += NT / 32) copies(h);  // (warps 0 … 2: the first 3 halves)
#pragma unroll 1
  for (int h = 0; h < nh2; ++h) {
    // warp (h + 3) % 12 refills the slot of half h − 1 with half h + 3 once every warp is done with h − 1
    const int hn = h + NS - 1;
    if (hn < nh2 && hn % (NT / 32) == wid) {
      if (hn >= NS) latent::mb_wait(&empty[hn % NS], uint32_t(((hn / NS) - 1) & 1));
      if (KO == 2) latent::cp_arrive(&full[hn % NS]);  // (no copies: the slot as it is)
      else copies(hn);
    }
    latent::mb_wait(&full[h % NS], uint32_t((h / NS) & 1));  // half h landed
    const unsigned char* S0 = smb + (h % NS) * SLOT;
    if (!real || KO == 1) {
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&empty[h % NS]);
      continue;
    }
    const uint32_t A = latent::sm(S0);
    const uint4* W = reinterpret_cast<const uint4*>(S0 + A_H);
    if (!(h & 1)) {
      int cq;
      asm volatile("mov.b32 %0, 0x4B400000;\n" : "=r"(cq));
#pragma unroll
      for (int nn = 0; nn < 4; ++nn)
#pragma unroll
        for (int nm = 0; nm < 4; ++nm)
#pragma unroll
          for (int j = 0; j < 4; ++j) d[nn][nm][j] = cq;
    }
#pragma unroll 1
    for (int ql = 0; ql < 2; ++ql) {  // the half's k32 steps (not unrolled: no fragments of later steps held)
      const int p = 2 * ql + lkh;
      uint32_t b[8];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                   : "r"(A + lrow * 64 + ((p ^ ((lrow >> 1) & 3)) << 4)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(b[4]), "=r"(b[5]), "=r"(b[6]), "=r"(b[7])
                   : "r"(A + (lrow + 16) * 64 + ((p ^ (((lrow + 16) >> 1) & 3)) << 4)));
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) {
        const uint4 v = W[((n0 + nn) * 2 + ql) * 32 + lane];  // the cache's {c0 lo, c0 hi, c1 lo, c1 hi}
        const uint32_t af[4] = {v.x, v.z, v.y, v.w};          // … as the 16 columns' A fragment
#pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
          const uint32_t bb[2] = {b[2 * nm], b[2 * nm + 1]};
          exl3::mma8(d[nn][nm], af, bb);
        }
      }
    }
    if (h & 1) {  // the block's sums done: T = fma(fl(Σ), s_row, T) — d j 0 / 2 row 2c, 1 / 3 row 2c + 1
      const float* sS = reinterpret_cast<const float*>(S0 + A_H + B_H);
#pragma unroll
      for (int nm = 0; nm < 4; ++nm) {
        const float2 sc = *reinterpret_cast<const float2*>(sS + m_off + 8 * nm + 2 * c);
#pragma unroll
        for (int nn = 0; nn < 4; ++nn)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            acc[nn][nm][j] = __fmaf_rn(__fsub_rn(__int_as_float(d[nn][nm][j]), 12582912.0f), (j & 1) ? sc.y : sc.x,
                                       acc[nn][nm][j]);
      }
    }
    __syncwarp();
    if (lane == 0) latent::mb_arrive(&empty[h % NS]);  // (this warp's reads of the slot done)
  }
  cp_wait<0>();
  __syncthreads();  // every slot read, every copy landed: the slots' bytes are the epilogue's
  pdl_launch();
  // the epilogue in two passes of 96 rows through shared memory: v = +0 + the chain, then gemm8c_k's epi a warp a row
  // (P1413: relu2c on the bf16 store)
  float* P = reinterpret_cast<float*>(sm);
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    if (m_off / 96 == pass) {
#pragma unroll
      for (int nn = 0; nn < 4; ++nn)
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = m_off - 96 * pass + 8 * q + 2 * c + (j & 1), cc = 16 * (n0 + nn) + g + 8 * (j >> 1);
            P[r * kPS + cc] = __fadd_rn(0.f, acc[nn][q][j]);
          }
    }
    __syncthreads();
    for (int r = wid; r < 96 && 96 * pass + r <= last; r += NT / 32) {
      const float4 q4 = *reinterpret_cast<const float4*>(P + r * kPS + 4 * lane);
      float v[4] = {q4.x, q4.y, q4.z, q4.w};
      const int row = m0 + 96 * pass + r, col = nb * 128 + 4 * lane;
      if (a.act_c == 0.f) {
        epi(a, v, lane, row, col);
        continue;
      }
      // P1413 (bf16 out, rot_out 128): epi's operations to the bf16 values, then relu2c's (gemm8r_k's store)
      if (a.c8 != 0.f) {
        const float S = S8_of(a, row);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmaf_rn(-a.c8, S, v[j]);
      }
      const float4 sr = *reinterpret_cast<const float4*>(a.s_row + col);
      v[0] = __fmul_rn(v[0], __fmul_rn(sr.x, a.unit)), v[1] = __fmul_rn(v[1], __fmul_rn(sr.y, a.unit));
      v[2] = __fmul_rn(v[2], __fmul_rn(sr.z, a.unit)), v[3] = __fmul_rn(v[3], __fmul_rn(sr.w, a.unit));
      fwht128(v, lane);
      float so[4];
      load4(a.sout + col, so);
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), so[j]);
      __nv_bfloat162 w0 = __floats2bfloat162_rn(v[0], v[1]), w1 = __floats2bfloat162_rn(v[2], v[3]);
      const float2 h0 = __bfloat1622float2(w0), h1 = __bfloat1622float2(w1);
      w0 = __floats2bfloat162_rn(relu2c_f(h0.x, a.act_c, a.act_ci), relu2c_f(h0.y, a.act_c, a.act_ci));
      w1 = __floats2bfloat162_rn(relu2c_f(h1.x, a.act_c, a.act_ci), relu2c_f(h1.y, a.act_c, a.act_ci));
      bf16* yp = static_cast<bf16*>(a.y) + size_t(row) * a.ldy + col;
      *reinterpret_cast<__nv_bfloat162*>(yp) = w0, *reinterpret_cast<__nv_bfloat162*>(yp + 2) = w1;
    }
    __syncthreads();
  }
}

// ---- host ------------------------------------------------------------------------------------------------------------
template <class... P, class... A>
void launch(void (*k)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A&&... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = fitq_model().pdl ? 1 : 0;
  cudaLaunchConfig_t cfg{g, b, smem, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}
template <class F>
void by_code(int code, F&& f) {
  if (code == kFitqFq3p5) f(std::integral_constant<int, 0x87>{});
  else if (code == kFitqFq5) f(std::integral_constant<int, 0x8A>{});
  else if (code == kFitqFq6) f(std::integral_constant<int, 0x8C>{});
  else if (code == kFitqFq2p5) f(std::integral_constant<int, 0x85>{});
  else if (code == kFitqFq3) f(std::integral_constant<int, 0x86>{});
  else if (code == kFitqFq4) f(std::integral_constant<int, 0x88>{});
  else if (code == kFitqFq4p5) f(std::integral_constant<int, 0x89>{});
  else if (code == kFitqFq5p5) f(std::integral_constant<int, 0x8B>{});
  else qlog::fail("fitq", "code 0x%x", code);
}
void check(const FitqLin& w) {
  if (w.in % 128 || w.out % (w.rot_out > 1 ? 128 : 16) || w.in <= 0 || w.out <= 0 || !fitq_words(w.code) ||
      (w.rot_out != 128 && w.rot_out != 1) || !w.streams || !w.s_row || !w.sin || (w.rot_out > 1 && !w.sout) ||
      (w.kcut != 0 && (w.kcut < 0 || w.kcut % 1024 || w.kcut >= w.in)))
    qlog::fail("fitq", "unsupported linear %d→%d code 0x%x rot_out %d kcut %d", w.in, w.out, w.code, w.rot_out, w.kcut);
}
size_t al16(size_t b) { return (b + 15) & ~size_t(15); }
size_t op8_bytes(const FitqLin& w, int M) {  // the A8 operand: a, s, S (FitqLin::kcut: S [2][M])
  return al16(size_t(M) * w.in) + al16(size_t(M) * (w.in / 128) * 4) + al16(size_t(M) * 4 * (w.kcut > 0 ? 2 : 1));
}
size_t part_bytes(const FitqLin& w, int M) {  // the decode kernel's split partials (calls of ≤ 64 rows)
  const int S = nsplit(w.in);
  return S > 1 ? size_t(S) * std::min(M, kDecMaxM) * w.out * 4 : 0;
}
std::once_flag g_init;
void init_once() {
  std::call_once(g_init, [] {
    fdk::sms();  // (its device query before any graph capture)
    fdk::counters_init();
    auto opt = [](const void* k, int b) { CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, b)); };
    auto codes = [&](auto c) {
      constexpr int C = decltype(c)::value;
      opt((const void*)dec_k<C, bf16, false>, kDecSmem), opt((const void*)dec_k<C, float, false>, kDecSmem);
      opt((const void*)dec_k<C, bf16, true>, kDecSmem);
      opt((const void*)gemm_k<C, false>, GLay<C, false>::SMEM), opt((const void*)gemm_k<C, true>, GLay<C, true>::SMEM);
      opt((const void*)gemm_k<C, false, 1>, GLay<C, false>::SMEM), opt((const void*)gemm_k<C, false, 2>, GLay<C, false>::SMEM);
      opt((const void*)gemm_k<C, false, 3>, GLay<C, false>::SMEM);
      opt((const void*)gemm8w_k<C>, w8::Lay<C>::SMEM), opt((const void*)gemm8w_k<C, 1>, w8::Lay<C>::SMEM);
      opt((const void*)gemm8w_k<C, 2>, w8::Lay<C>::SMEM);
      opt((const void*)gemm8c_k, c8k::SMEM), opt((const void*)gemm8r_k<false>, r8::SMEM);
      opt((const void*)gemm8q_k<0>, q8::SMEM);  // (P1444)
#ifdef FITQ_TEST_KO
      opt((const void*)gemm8q_k<1>, q8::SMEM), opt((const void*)gemm8q_k<2>, q8::SMEM);
#endif
      opt((const void*)gemm8r_k<true>, r8::SMEM);
      opt((const void*)gemm8r_k<false, 1>, r8::SMEM), opt((const void*)gemm8r_k<true, 1>, r8::SMEM);  // (P1427)
      auto r8v = [&](auto vv) {  // (P1427: V 1 … 3)
        constexpr int V = decltype(vv)::value;
        opt((const void*)gemm8r_k<false, V>, r8::SMEM), opt((const void*)gemm8r_k<true, V>, r8::SMEM);
      };
      r8v(std::integral_constant<int, 2>{}), r8v(std::integral_constant<int, 3>{});
      auto r8f = [&](auto vv) {  // (the F forms: grp9's dead warps, P1444's one chain)
        constexpr int V = decltype(vv)::value;
        opt((const void*)gemm8r_k<false, V, 0, 1>, r8::SMEM), opt((const void*)gemm8r_k<true, V, 0, 1>, r8::SMEM);
        opt((const void*)gemm8r_k<false, V, 0, 2>, r8::SMEM), opt((const void*)gemm8r_k<true, V, 0, 2>, r8::SMEM);
        opt((const void*)gemm8r_k<false, V, 0, 3>, r8::SMEM), opt((const void*)gemm8r_k<true, V, 0, 3>, r8::SMEM);
        // (FitqLin::kcut's forms, F & 4: not GLU)
        opt((const void*)gemm8r_k<false, V, 0, 4>, r8::SMEM), opt((const void*)gemm8r_k<false, V, 0, 5>, r8::SMEM);
        opt((const void*)gemm8r_k<false, V, 0, 6>, r8::SMEM), opt((const void*)gemm8r_k<false, V, 0, 7>, r8::SMEM);
      };
      r8f(std::integral_constant<int, 0>{}), r8f(std::integral_constant<int, 1>{});
      r8f(std::integral_constant<int, 2>{}), r8f(std::integral_constant<int, 3>{});
#ifdef FITQ_TEST_KO
      opt((const void*)gemm8r_k<false, 0, 1>, r8::SMEM), opt((const void*)gemm8r_k<true, 0, 1>, r8::SMEM);
      opt((const void*)gemm8r_k<false, 0, 2>, r8::SMEM), opt((const void*)gemm8r_k<true, 0, 2>, r8::SMEM);
      opt((const void*)gemm8r_k<false, 0, 4>, r8::SMEM), opt((const void*)gemm8r_k<true, 0, 4>, r8::SMEM);
      opt((const void*)gemm8r_k<false, 0, 8>, r8::SMEM), opt((const void*)gemm8r_k<true, 0, 8>, r8::SMEM);
      opt((const void*)gemm8r_k<false, 1, 8>, r8::SMEM), opt((const void*)gemm8r_k<true, 1, 8>, r8::SMEM);
      opt((const void*)gemm8r_k<false, 3, 8>, r8::SMEM), opt((const void*)gemm8r_k<true, 3, 8>, r8::SMEM);
      opt((const void*)gemm8r_k<false, 0, 16>, r8::SMEM), opt((const void*)gemm8r_k<true, 0, 16>, r8::SMEM);  // (G4 study)
      opt((const void*)gemm8r_k<false, 0, 32>, r8::SMEM), opt((const void*)gemm8r_k<true, 0, 32>, r8::SMEM);
      opt((const void*)gemm8r_k<false, 0, 48>, r8::SMEM), opt((const void*)gemm8r_k<true, 0, 48>, r8::SMEM);
#endif
      auto wc = [&](auto jj) {  // (P1411 form 2: up to 99 KB)
        constexpr int J = decltype(jj)::value;
        opt((const void*)fdk::gemm_wc<C, J>, fdk::dws::kSmem);
#ifdef FITQ_TEST_KO
        opt((const void*)fdk::gemm_wc<C, J, 1>, fdk::dws::kSmem), opt((const void*)fdk::gemm_wc<C, J, 2>, fdk::dws::kSmem);
        opt((const void*)fdk::gemm_wc<C, J, 5>, fdk::dws::kSmem);
#endif
      };
      wc(std::integral_constant<int, 1>{}), wc(std::integral_constant<int, 2>{}), wc(std::integral_constant<int, 3>{});
      wc(std::integral_constant<int, 4>{}), wc(std::integral_constant<int, 5>{});
      auto wt = [&](auto jj) {  // (P1411's tile form: up to 99 KB)
        opt((const void*)fdk::gemm_wt<C, decltype(jj)::value>, fdk::dwt::kSmem);
      };
      wt(std::integral_constant<int, 1>{}), wt(std::integral_constant<int, 2>{}), wt(std::integral_constant<int, 3>{});
      wt(std::integral_constant<int, 4>{}), wt(std::integral_constant<int, 5>{}), wt(std::integral_constant<int, 6>{});
      wt(std::integral_constant<int, 7>{}), wt(std::integral_constant<int, 8>{});  // (8: P1425)
      auto a8 = [&](auto ctv, auto njv) {  // (P1440: NJ 8 past 48 KB)
        constexpr int CT = decltype(ctv)::value, J = decltype(njv)::value;
        opt((const void*)fdk::gemm8d<C, bf16, CT, J>, int(fdk::a8d::smem(J, CT, 64)));
      };
      using I1 = std::integral_constant<int, 1>;
      using I2 = std::integral_constant<int, 2>;
      using I3 = std::integral_constant<int, 3>;
      using I4 = std::integral_constant<int, 4>;
      using I8 = std::integral_constant<int, 8>;
      a8(I8{}, I1{}), a8(I8{}, I2{}), a8(I8{}, I3{}), a8(I8{}, I4{}), a8(I8{}, I8{});
      a8(I4{}, I1{}), a8(I4{}, I2{}), a8(I4{}, I3{}), a8(I4{}, I4{});
      a8(I2{}, I1{}), a8(I2{}, I2{}), a8(I2{}, I3{}), a8(I2{}, I4{});
    };
    codes(std::integral_constant<int, 0x87>{}), codes(std::integral_constant<int, 0x8A>{});
    codes(std::integral_constant<int, 0x8C>{});
    codes(std::integral_constant<int, 0x85>{}), codes(std::integral_constant<int, 0x86>{});
    codes(std::integral_constant<int, 0x88>{}), codes(std::integral_constant<int, 0x89>{});
    codes(std::integral_constant<int, 0x8B>{});
  });
}

// the A8 operand of M rows of x in ws (a, s, S) — one quant_k launch; sets a.a8 / s8 / S8, returns the bytes it took
template <class XT>
size_t op8(Args& a, const FitqLin& w, const XT* x, int M, int ldx, void* ws, cudaStream_t s) {
  uint8_t* p = static_cast<uint8_t*>(ws);
  a.a8 = reinterpret_cast<int8_t*>(p);
  a.s8 = reinterpret_cast<float*>(p + al16(size_t(M) * w.in));
  a.S8 = reinterpret_cast<float*>(p + al16(size_t(M) * w.in) + al16(size_t(M) * (w.in / 128) * 4));
  launch(quant_k<XT>, dim3(M), dim3(128), 0, s, x, ldx, w.sin, w.in, M, const_cast<int8_t*>(a.a8),
         const_cast<float*>(a.s8), const_cast<float*>(a.S8), fitq_model().a8_xr, w.kcut / 128);
  return op8_bytes(w, M);
}
struct DCache {
  uint8_t* buf = nullptr;
  size_t cap = 0, next = 0;
  cudaStream_t s = nullptr;
  struct Ent {
    const uint32_t* t;  // the linear's streams
    size_t off, len;    // its bytes in buf (len rounded up to 256)
  };
  std::vector<Ent> ent;
};
DCache g_dc;
int g_cache_rows = kCacheRows;  // (tests: force 11 → every GEMM call)
// the cache's row floor: kCacheRows, or P1442's FitqModel::dc_min_rows (> 0)
int dcache_min_rows() {
  const int r = fitq_model().dc_min_rows;
  return r > 0 ? r : g_cache_rows;
}
bool dc_ring() { return fitq_model().dc_min_rows > 0; }  // (P1442: the ring's eviction)
size_t dc_len(size_t b) { return (b + 255) & ~size_t(255); }
// the offset a new span of len bytes takes, its entries dropped: the rule — at next, every entry dropped first when it
// does not fit; P1442's ring — at next, or at 0 when it does not fit, only the entries it overlaps dropped (stream
// order keeps the old readers safe: an entry is overwritten only after every earlier call on the stream read it)
size_t dc_place(size_t len) {
  if (g_dc.next + len > g_dc.cap) {
    if (!dc_ring()) g_dc.ent.clear();
    g_dc.next = 0;
  }
  const size_t off = g_dc.next, end = off + len;
  if (dc_ring())
    g_dc.ent.erase(std::remove_if(g_dc.ent.begin(), g_dc.ent.end(),
                                  [&](const DCache::Ent& e) { return e.off < end && off < e.off + e.len; }),
                   g_dc.ent.end());
  g_dc.next = end;
  return off;
}
// the cache's K floor: 3072 (gemm8c_k: shorter K measured slower, below), 2048 under P1410 (gemm8r_k: o_proj's 2048 →
// 6656 at M 2048 0.745 → 0.579 ms warm, 0.661 cold — mg15-a8c glim3)
int dcache_min_in() {  // (FitqModel::dc_min_in > 0: the model's floor)
  const FitqModel m = fitq_model();
  return m.dc_min_in > 0 ? m.dc_min_in : m.pf8n ? 2048 : 3072;
}
// the linear's decoded fragments in the cache (decoded now when not there), or nullptr: no cache for this call
template <int C>
const uint4* dcache_get(const uint32_t* t, int in, int out, int M, cudaStream_t s) {
  const size_t need = size_t(in) * out;
  // the calls it measured faster on (unit-u11 / u12, the lanes' 4 calls: cold + 3 hits): K ≥ 3072 at M ≥ 2048 (the
  // GDP input 3.51 → 3.03, sh.w1 0.94 → 0.82, wk M 4096 3.53 → 3.12 ms); short K (gdp.wo 1280: 0.43 → 0.46) and the
  // 1024-row SP calls (moe.down: 0.21 → 0.21 mean) not
  // (P1442's row floor: gemm8r_k at short K and the SP halves — fitq_dense.h FitqModel::dc_min_rows)
  const bool shape = g_force == 11 || (M >= dcache_min_rows() && in >= dcache_min_in());
  if (!g_dc.buf || s != g_dc.s || !shape || need > g_dc.cap ||
      (g_force != 0 && g_force != 2 && g_force != 11))
    return nullptr;
  for (const auto& e : g_dc.ent)  // (the streams and the size: a K part's view of a linear is its own entry — kcut)
    if (e.t == t && e.len == dc_len(need)) return reinterpret_cast<const uint4*>(g_dc.buf + e.off);
  const size_t off = dc_place(dc_len(need));
  g_dc.ent.push_back(DCache::Ent{t, off, dc_len(need)});
  const int warps = (in / 128) * (out / 16);
  launch(dk8_k<C>, dim3(cdiv(warps, 8)), dim3(256), 0, s, t, out, in, reinterpret_cast<uint4*>(g_dc.buf + off));
  return reinterpret_cast<const uint4*>(g_dc.buf + off);
}
// P1410's persistent grid: one CTA an SM, less FitqModel::pf_res SMs (P4796; at least one CTA)
// P1442 (FitqModel::dc_min_rows > 0): a call of ≤ 2 waves whose free SMs would cost it a wave takes every SM (e.g.
// moe.down's SP half, 96 tiles: 2 rounds instead of 3 — the collectives wait at most that short call)
int grid8(int tiles) {
  const FitqModel fm = fitq_model();
  const int sm = fdk::sms(), res = std::clamp(fm.pf_res, 0, sm - 1);
  if (res > 0 && fm.dc_min_rows > 0 && cdiv(tiles, sm) <= 2 && cdiv(tiles, sm - res) > cdiv(tiles, sm))
    return std::min(tiles, sm);
  return std::min(tiles, sm - res);
}
// the prompt A8 GEMMs' tile-order flags (Args / Args8N g9) of a call of K = in: bit 0 FitqModel::grp9, bit 1 P1443
// FitqModel::g16 at K ≤ 6144 (a 16-block group's operand, 2048 rows × K, ≤ 12 MiB of the L2; at K 11264 measured
// slower: dense w2 M 2048 2.111 → 2.257 ms, m5f-pfC unit u1)
int g9f(int in) {
  const FitqModel fm = fitq_model();
  return (fm.grp9 ? 1 : 0) | (fm.g16 && in <= 6144 ? 2 : 0);
}
// gemm8r_k's form: V from the model (P1427: FitqModel::pf8m → 1, pf8s → 2) — and, tests, either forced or a knockout
// (fitq_test_r8: −1 the model's)
int g_r8v = -1, g_r8ko = 0;
using K8 = void (*)(Args8N);
int r8form() {
  const FitqModel fm = fitq_model();
  return g_r8v >= 0 ? g_r8v & 3 : (fm.pf8m ? 1 : 0) | (fm.pf8s ? 2 : 0);
}
template <bool GLU, int F>
K8 k8rv(int v) {
  switch (v) {
    case 1: return gemm8r_k<GLU, 1, 0, F>;
    case 2: return gemm8r_k<GLU, 2, 0, F>;
    case 3: return gemm8r_k<GLU, 3, 0, F>;
    default: return gemm8r_k<GLU, 0, 0, F>;
  }
}
// f: the call's F forms (gemm8r_k) — bit 0 grp9 with a partial last row tile, bit 1 P1444's one chain, bit 2 a member
// with FitqLin::kcut (not GLU)
template <bool GLU>
K8 k8r(int v, int f) {
#ifdef FITQ_TEST_KO
  switch (g_r8ko) {
    case 1: return gemm8r_k<GLU, 0, 1>;
    case 2: return gemm8r_k<GLU, 0, 2>;
    case 4: return gemm8r_k<GLU, 0, 4>;
    case 8: return v == 3 ? gemm8r_k<GLU, 3, 8> : v & 1 ? gemm8r_k<GLU, 1, 8> : gemm8r_k<GLU, 0, 8>;
    case 16: return gemm8r_k<GLU, 0, 16>;  // (G4 study: the epilogue without its global stores / GLU scratch)
    case 32: return gemm8r_k<GLU, 0, 32>;  // (G4 study: the epilogue without H128)
    case 48: return gemm8r_k<GLU, 0, 48>;
    default: break;
  }
#endif
  if constexpr (!GLU)
    switch (f & 7) {
      case 4: return k8rv<GLU, 4>(v);
      case 5: return k8rv<GLU, 5>(v);
      case 6: return k8rv<GLU, 6>(v);
      case 7: return k8rv<GLU, 7>(v);
      default: break;
    }
  switch (f & 3) {
    case 1: return k8rv<GLU, 1>(v);
    case 2: return k8rv<GLU, 2>(v);
    case 3: return k8rv<GLU, 3>(v);
    default: return k8rv<GLU, 0>(v);
  }
}
// P1410: gemm8r_k over members m[0 … n) (one operand, each its decoded fragments in m[i].bf)
int g_q8 = -1, g_q8ko = 0;  // (fitq_test_q8: the form, a knockout)
// P1444 q256: gemm8q_k takes a call of whole 128-column blocks under ch1 (the rule: q256 on; tests: forced)
bool q8_takes(const Args* m, int n) {
  const FitqModel fm = fitq_model();
  if (!m[0].ch1 || g_q8 == 0 || (g_q8 < 0 && !fm.q256)) return false;
  for (int i = 0; i < n; ++i)
    if (m[i].out % 128 || !m[i].bf || m[i].cs > 0) return false;  // (FitqLin::kcut: gemm8r_k's cut form)
  return true;
}
void launch8n(const Args* m, int n, cudaStream_t s) {
  Args8N an{};
  int cb = 0;
  for (int i = 0; i < n; ++i) an.a[i] = m[i], an.cb[i] = cb, cb += cdiv(m[i].out, 128);
  an.n = n, an.cb[n] = cb, an.g9 = g9f(m[0].in);
  if (q8_takes(m, n)) {  // P1444 q256
    auto k = gemm8q_k<0>;
#ifdef FITQ_TEST_KO
    if (g_q8ko == 1) k = gemm8q_k<1>;
    if (g_q8ko == 2) k = gemm8q_k<2>;
#endif
    launch(k, dim3(cdiv(m[0].M, q8::MR) * cb), dim3(q8::NT), q8::SMEM, s, an);
    return;
  }
  const int v = r8form();
  int f = ((an.g9 & 1) && m[0].M % kGemmRows ? 1 : 0) | (m[0].ch1 ? 2 : 0);
  for (int i = 0; i < n; ++i) f |= m[i].cs > 0 ? 4 : 0;  // (FitqLin::kcut: the cut form)
  launch(k8r<false>(v, f), dim3(grid8(cdiv(m[0].M, kGemmRows) * cb)), dim3(c8k::NTH), r8::SMEM, s, an);
}
// P1412: gemm8r_k<true> over a gate ‖ up pair m[0], m[1] (the same out; decoded fragments in m[i].bf) → y bf16 (ldy),
// the CTAs' scratch at gws (≥ fdk::sms() · kGluWs floats: the grid is at most one CTA an SM)
size_t glu_ws_bytes() { return al16(size_t(fdk::sms()) * kGluWs * 4); }
void launch8g(const Args* m, bf16* y, int ldy, float* gws, cudaStream_t s) {
  Args8N an{};
  const int cb = cdiv(m[0].out, 128);
  an.a[0] = m[0], an.a[1] = m[1], an.n = 2, an.cb[0] = 0, an.cb[1] = cb, an.cb[2] = 2 * cb;
  an.gws = gws, an.gy = y, an.gldy = ldy, an.g9 = g9f(m[0].in);
  const int v = r8form();
  const int f = ((an.g9 & 1) && m[0].M % kGemmRows ? 1 : 0) | (m[0].ch1 ? 2 : 0);
  launch(k8r<true>(v, f), dim3(grid8(cdiv(m[0].M, kGemmRows) * cb)), dim3(c8k::NTH), r8::SMEM, s, an);
}
// dcache_n's conditions for members m[0 … n) without launching anything: true = dcache_n takes them
bool dcache_takes(const Args* m, int n, cudaStream_t s) {
  if (!g_dc.buf || s != g_dc.s || (g_force != 0 && g_force != 11)) return false;
  size_t all = 0;
  for (int i = 0; i < n; ++i) {
    if (!(g_force == 11 || (m[i].M >= dcache_min_rows() && m[i].in >= dcache_min_in()))) return false;
    all += dc_len(size_t(m[i].in) * m[i].out);
  }
  return all <= g_dc.cap;
}
// P1410: a prompt chunk's members' fragments all in the cache at once (one gemm8r_k reads them after every decode): the
// misses decoded into one span that does not wrap — a wrap clears every entry first, the hits then decoded again —
// false (nothing launched): a member the cache does not take, or the set larger than the cache
bool dcache_n(Args* m, const int* code, int n, cudaStream_t s) {
  if (!g_dc.buf || s != g_dc.s || (g_force != 0 && g_force != 11)) return false;
  size_t need = 0, all = 0;
  const uint32_t* hit[4];  // a hit's streams (its entry found again below: the list changes when the span is placed)
  for (int i = 0; i < n; ++i) {
    if (!(g_force == 11 || (m[i].M >= dcache_min_rows() && m[i].in >= dcache_min_in()))) return false;
    hit[i] = nullptr;
    const size_t b = dc_len(size_t(m[i].in) * m[i].out);
    for (const auto& e : g_dc.ent)
      if (e.t == m[i].t && e.len == b) hit[i] = e.t;
    all += b, need += hit[i] ? 0 : b;
  }
  if (all > g_dc.cap) return false;
  // the misses' span (one, not wrapping): the rule — every entry dropped when it does not fit, the hits decoded again;
  // P1442's ring — where dc_place puts it, unless it would overwrite one of this call's hits (then the rule's)
  size_t at = g_dc.next;
  if (at + need > g_dc.cap) at = 0;
  bool clear = !dc_ring() && g_dc.next + need > g_dc.cap;
  for (int i = 0; i < n && dc_ring() && need; ++i)
    for (const auto& e : g_dc.ent)
      if (hit[i] && e.t == hit[i] && e.off < at + need && at < e.off + e.len) clear = true;
  if (clear) {
    g_dc.ent.clear(), g_dc.next = 0;  // (stream order keeps the old readers safe)
    need = all;
    for (int i = 0; i < n; ++i) hit[i] = nullptr;
  }
  if (need) dc_place(need), g_dc.next = (g_dc.next - need);  // (the span's entries dropped; next back at its start)
  for (int i = 0; i < n; ++i) {
    if (hit[i]) {
      for (const auto& e : g_dc.ent)
        if (e.t == hit[i] && e.len == dc_len(size_t(m[i].in) * m[i].out)) m[i].bf = reinterpret_cast<const uint4*>(g_dc.buf + e.off);
      continue;
    }
    const size_t off = g_dc.next, len = dc_len(size_t(m[i].in) * m[i].out);
    g_dc.ent.push_back(DCache::Ent{m[i].t, off, len}), g_dc.next += len;
    m[i].bf = reinterpret_cast<const uint4*>(g_dc.buf + off);
    const int warps = (m[i].in / 128) * (m[i].out / 16);
    by_code(code[i], [&](auto c) {
      launch(dk8_k<decltype(c)::value>, dim3(cdiv(warps, 8)), dim3(256), 0, s, m[i].t, m[i].out, m[i].in,
             const_cast<uint4*>(m[i].bf));
    });
  }
  return true;
}
// the prefill GEMM of one linear on its prepared operand (A16: a.xh; A8: a.a8 / s8 / S8)
template <int C>
void gemm(const Args& a, bool a8, cudaStream_t s) {
  const dim3 grid(cdiv(a.M, kGemmRows) * cdiv(a.out, 128));
  constexpr int S16 = GLay<C, false>::SMEM, S8 = GLay<C, true>::SMEM;
  if (a8) {
    if (g_force == 7) launch(gemm_k<C, true>, grid, dim3(kThreads), S8, s, a);  // (tests: the A8 GEMM before fitqp)
    else if (g_force == 8) launch(gemm8w_k<C, 1>, grid, dim3(w8::NTH), w8::Lay<C>::SMEM, s, a);  // (tests: knockouts)
    else if (g_force == 9) launch(gemm8w_k<C, 2>, grid, dim3(w8::NTH), w8::Lay<C>::SMEM, s, a);
    else if (const uint4* bf = dcache_get<C>(a.t, a.in, a.out, a.M, s)) {  // the decode cache
      Args ac = a;
      ac.bf = bf, ac.g9 = g9f(a.in);
      if (fitq_model().pf8n) launch8n(&ac, 1, s);
      else launch(gemm8c_k, grid, dim3(c8k::NTH), c8k::SMEM, s, ac);
    } else {
      Args aw = a;
      aw.g9 = g9f(a.in);
      launch(gemm8w_k<C>, grid, dim3(w8::NTH), w8::Lay<C>::SMEM, s, aw);
    }
  } else if (g_force == 3) launch(gemm_k<C, false, 1>, grid, dim3(kThreads), S16, s, a);  // (tests: parts)
  else if (g_force == 4) launch(gemm_k<C, false, 2>, grid, dim3(kThreads), S16, s, a);
  else if (g_force == 5) launch(gemm_k<C, false, 3>, grid, dim3(kThreads), S16, s, a);
  else launch(gemm_k<C, false>, grid, dim3(kThreads), S16, s, a);
}
Args args_of(const FitqLin& w, int M, int ldx, void* y, int ldy, int omode, const void* x) {
  Args a{};
  a.t = w.streams, a.s_row = w.s_row, a.sin = w.sin, a.sout = w.sout, a.unit = w.unit;
  a.in = w.in, a.out = w.out, a.M = M, a.ldx = ldx, a.ldy = ldy, a.S = nsplit(w.in), a.omode = omode;
  a.rot = w.rot_out > 1, a.x = x, a.y = y;
  return a;
}
bool a8_for(int kind) {
  const FitqModel fm = fitq_model();
  return fm.a8 || (fm.a8_pf && kind == 1);  // (a8_pf: the prompt-chunk kind, kExl3Prefill)
}

template <class XT>
void run(const FitqLin& w, int kind, const XT* x, int M, int ldx, void* y, int ldy, int omode, cudaStream_t s,
         void* ws);
// ---- FitqLin::kcut: y = bf16(fl(bf16(y_lo)) + fl(bf16(y_hi))) -------------------------------------------------------
// The K parts' views of w: [0, kcut) and [kcut, in) — an input split (fitq_dense.h "TP slices": the streams' k rows
// and σ_in by a pointer offset), each a linear of its own whose call is that part's y (its splits, chains and, A8,
// its own operand's centre sum).
void cut_parts(const FitqLin& w, FitqLin& lo, FitqLin& hi) {
  lo = hi = w;
  lo.kcut = hi.kcut = 0, lo.in = w.kcut, hi.in = w.in - w.kcut;
  hi.streams = w.streams + size_t(w.kcut / 16) * (w.out / 16) * fitq_words(w.code), hi.sin = w.sin + w.kcut;
}
// the generic form: the two parts' calls, the lower bf16 into y, the upper onto it (kAddB) — any kernel either takes
template <class XT>
void cut_halves(const FitqLin& w, int kind, const XT* x, int M, int ldx, void* y, int ldy, cudaStream_t s, void* ws) {
  FitqLin lo, hi;
  cut_parts(w, lo, hi);
  run(lo, kind, x, M, ldx, y, ldy, kBF16, s, ws);
  run(hi, kind, x + w.kcut, M, ldx, y, ldy, kAddB, s, ws);
}
// the in-call form where the rule's kernel has it (Args::cs: two totals, one call — the same bits as cut_halves):
// A16 dk calls (fk_k at the fused rule's calls, else gemm_n / gemm_n2 + fin_n), dec_k's split partials + fin_k (≤ 64
// rows with a workspace, A16 or A8 — not P1444's one chain), the A8 prompt GEMM through the decode cache under P1410
// (gemm8r_k F & 4); every other call cut_halves
template <class XT>
void cut_call(const FitqLin& w, int kind, const XT* x, int M, int ldx, void* y, int ldy, int omode, cudaStream_t s,
              void* ws) {
  if (omode != kBF16) qlog::fail("fitq", "kcut %d: bf16 outputs only", w.kcut);
  const FitqModel fm = fitq_model();
  const bool a8 = a8_for(kind) || (fm.a8d && kind != 1 && fdk::a8d_shape(w));
  if (g_force != 0 || !ws) return cut_halves(w, kind, x, M, ldx, y, ldy, s, ws);
  if (!a8 && fm.dk && fdk::takes(w, M) && M <= fdk::kMaxRows64) {
    const fdk::Mem c{&w, x, ldx, y, ldy, kBF16};
    if (M <= fdk::kRows && fdk::fused(w, M)) fdk::run_fk<XT>(&c, 1, M, s, ws);
    else fdk::run_n<XT>(&c, 1, M, s, ws);
    return;
  }
  Args a = args_of(w, M, ldx, y, ldy, kBF16, x);
  a.cs = w.kcut / 1024;
  const bool ch1 = a8 && kind == 1 && fm.ch1;
  if (M <= kDecMaxM && !ch1) {
    uint8_t* p = static_cast<uint8_t*>(ws);
    if (a8) by_code(w.code, [&](auto c) { a.c8 = c8<decltype(c)::value>(); }), p += op8(a, w, x, M, ldx, ws, s);
    a.z = reinterpret_cast<float*>(p);
    const int nbk = cdiv(w.out, 128);
    by_code(w.code, [&](auto c) {
      constexpr int C = decltype(c)::value;
      if (a8) launch(dec_k<C, bf16, true>, dim3(nbk * a.S, cdiv(M, kDecRows)), dim3(kThreads), kDecSmem, s, a);
      else launch(dec_k<C, XT, false>, dim3(nbk * a.S, cdiv(M, kDecRows)), dim3(kThreads), kDecSmem, s, a);
    });
    launch(fin_k, dim3(nbk, cdiv(M, 4)), dim3(128), 0, s, a);
    return;
  }
  if (a8 && kind == 1 && fm.pf8n && M > kDecMaxM) {
    by_code(w.code, [&](auto c) { a.c8 = c8<decltype(c)::value>(); });
    a.ch1 = ch1, a.g9 = g9f(w.in);
    if (dcache_takes(&a, 1, s)) {
      op8(a, w, x, M, ldx, ws, s);
      int code = w.code;
      if (!dcache_n(&a, &code, 1, s)) qlog::fail("fitq", "kcut: the decode cache refused a linear it takes");
      launch8n(&a, 1, s);
      return;
    }
  }
  cut_halves(w, kind, x, M, ldx, y, ldy, s, ws);
}

template <class XT>
void run(const FitqLin& w, int kind, const XT* x, int M, int ldx, void* y, int ldy, int omode, cudaStream_t s,
         void* ws) {
  check(w);
  if (kind < 0 || kind > 4) qlog::fail("fitq", "step kind %d", kind);
  if (M <= 0) return;
  if (!ldy) ldy = w.out;
  if (ldy < w.out || ldy % 4) qlog::fail("fitq", "ldy %d for %d outputs", ldy, w.out);
  init_once();
  if (w.kcut) return cut_call(w, kind, x, M, ldx, y, ldy, omode, s, ws);
  const FitqModel fm = fitq_model();
  // P1440 fitq_a8d: the decode kinds of its linears (fdk::a8d_shape) A8 too
  const bool a8 = a8_for(kind) || (fm.a8d && kind != 1 && fdk::a8d_shape(w));
  if (a8 && !ws) qlog::fail("fitq", "A8 needs a workspace");
  Args a = args_of(w, M, ldx, y, ldy, omode, x);
  a.ch1 = a8 && kind == 1 && fm.ch1;  // (P1444: the prompt kind's one chain)
  // P1440: an A8 call of ≤ 64 rows by gemm8d (force 40: any A8 call it takes) — the decode kernel's A8 bits
  if constexpr (std::is_same<XT, bf16>::value) {  // (fp32 x: the A8 path below)
    if (a8 && !a.ch1 && fdk::a8d_takes(w, M) && ((g_force == 0 && fm.a8d) || g_force == 40)) {
      by_code(w.code, [&](auto c) { a.c8 = c8<decltype(c)::value>(); });
      fdk::run_a8d_n<XT>(&a, 1, w.code, M, s, ws, fm.a8_xr);
      return;
    }
  }
  // P1430 fitq_whd: the head (rot_out 1, wider than dk takes) at ≤ 40 rows by P1421's gemm_wc sequence
  if (!a8 && ws && w.rot_out == 1 && w.out > fdk::kOut && (g_force == 0 || g_force == 34) && fitq_model().dk) {
    const fdk::Mem c{&w, x, ldx, y, ldy, omode};
    if (fdk::wcs_take(&c, 1, M)) {
      fdk::run_wcs<XT>(&c, 1, M, s, ws);
      return;
    }
  }
  // P1401 fitq_dk: the three-kernel or the fused form by fdk::fused (forced: 6 the three-kernel, 15 the fused form)
  if (!a8 && ws && fdk::takes(w, M) && (M <= fdk::kMaxRows1 || g_force != 0) &&
      (g_force == 6 || g_force == 15 || g_force == 17 || g_force == 25 || g_force == 32 || g_force == 33 ||
       g_force == 34 ||
       (g_force == 0 && fitq_model().dk))) {
    const fdk::Mem c{&w, x, ldx, y, ldy, omode};
    if (fdk::wcs_take(&c, 1, M)) fdk::run_wcs<XT>(&c, 1, M, s, ws);  // (P1421: pieces back to back)
    else if (fdk::wc_take(&c, 1, M)) fdk::run_wc<XT>(&c, 1, M, s, ws);  // (P1411)
    else if (fdk::wcp_take(&c, M)) fdk::run_wcp<XT>(&c, M, s, ws);  // (P1420: gemm_wc in column pieces)
    else if (fdk::wt_take(&c, 1, M)) fdk::run_wt<XT>(&c, 1, M, s, ws);
    else if (fdk::cs_take(&c, 1, M)) fdk::run_cs<XT>(&c, 1, M, s, ws);  // (P1408)
    else if (M <= fdk::kRows && ((g_force == 15 && w.out <= fdk::kOut) || (g_force == 0 && fdk::fused(w, M))))
      fdk::run_fk<XT>(&c, 1, M, s, ws);
    else if (fdk::nf_take(&c, 1, M) || M > fdk::kMaxRows64) fdk::run_nf<XT>(&c, 1, M, s, ws);  // (P1406 / P1407)
    else fdk::run_n<XT>(&c, 1, M, s, ws);
    return;
  }
  uint8_t* p = static_cast<uint8_t*>(ws);
  if (a8) {
    by_code(w.code, [&](auto c) { a.c8 = c8<decltype(c)::value>(); });
    p += op8(a, w, x, M, ldx, ws, s);
  }
  // P1401 (dk on, A16): the head (out > 16384) above 16 rows by the prefill GEMM — its weights read once (dec_k's 16-row
  // CTAs read them once a row tile: M 20 5.5 ms against 3.0, results/runs/2026-12-24-fitq/fitqd logs/unit-r2u5.log)
  const bool head_gemm = g_force == 0 && !a8 && fitq_model().dk && w.out > 16384 && M > fdk::kRows;
  const bool dec = g_force == 1 || g_force == 16 || (g_force < 2 && M <= kDecMaxM && !head_gemm) || !ws;
  by_code(w.code, [&](auto c) {
    constexpr int C = decltype(c)::value;
    if (dec) {
      // P1401 (dk on, A16): the calls dk leaves (the head's 131072 outputs) run every split in the CTA (dec_k's serial
      // order, no partials: at 16 rows the head's z was 6 · 16 · 131072 · 4 B written and read again) — force 16 the same
      const bool serial = g_force == 16 || (g_force == 0 && !a8 && fitq_model().dk && M > 1 && w.out > 16384);
      a.z = ws && a.S > 1 && M <= kDecMaxM && !serial && !a.ch1 ? reinterpret_cast<float*>(p) : nullptr;  // (P1444: serial)
      const int nbk = cdiv(w.out, 128);
      const dim3 grid(a.z ? nbk * a.S : nbk, cdiv(M, kDecRows));
      if (a8) launch(dec_k<C, bf16, true>, grid, dim3(kThreads), kDecSmem, s, a);
      else launch(dec_k<C, XT, false>, grid, dim3(kThreads), kDecSmem, s, a);
      if (a.z) launch(fin_k, dim3(nbk, cdiv(M, 4)), dim3(128), 0, s, a);
    } else {
      if (!a8) {
        a.xh = reinterpret_cast<half*>(p);
        launch(rot_k<XT>, dim3(cdiv(w.in / 128, 4), M), dim3(128), 0, s, x, ldx, w.sin, const_cast<half*>(a.xh), w.in, M);
      }
      gemm<C>(a, a8, s);
    }
  });
}

// prompt chunks (kind kExl3Prefill) of several linears on the same x whose σ_in is one record (the loader shares the
// device vector: GDP wq / wk / wv / wo_gate, DSA wq / wk / wv) — the operand (A16 xh / A8 a, s, S) made once, then each
// member's prefill GEMM: each y bitwise its own fitq_linear call's (the operand is a function of x and σ_in only).
// false (nothing launched): calls the GEMM does not take (M ≤ the decode kernel's rows, no workspace, a forced kernel),
// or members with other inputs.
bool pf_n(const FitqCall* c, int n, int M, cudaStream_t s, void* ws, const FitqOp8* op8in) {
  if (!ws || n < (op8in ? 1 : 2) || n > 4 || M <= kDecMaxM ||  // (P1445: one member with a given operand)
      (g_force != 0 && g_force != 2 && g_force != 7 && g_force != 11))
    return false;
  if (op8in && (!a8_for(1) || (g_force != 0 && g_force != 2 && g_force != 11) || !op8in->base ||
                op8in->row_bytes % 16 || op8in->row_bytes < c[0].w->in + 4 * (c[0].w->in / 128) + 4))
    return false;  // (a given operand: the A8 GEMMs' packed-row reads — gemm8w_k / gemm8c_k)
  for (int i = 0; i < n; ++i) {
    if (!c[i].w || !c[i].x || (!c[i].y && !c[i].yf)) return false;
    check(*c[i].w);
    if (c[i].x != c[0].x || c[i].ldx != c[0].ldx || c[i].w->in != c[0].w->in || c[i].w->sin != c[0].w->sin) return false;
    const int ldy = c[i].ldy ? c[i].ldy : c[i].w->out;
    if (ldy < c[i].w->out || ldy % 4) qlog::fail("fitq", "ldy %d for %d outputs", ldy, c[i].w->out);
  }
  init_once();
  const bool a8 = a8_for(1);
  const FitqLin& w0 = *c[0].w;
  // FitqLin::kcut members (one kcut for all, bf16 out): only gemm8r_k's cut form through the decode cache (P1410) —
  // checked before anything is launched; else not taken (the members' own calls: cut_call)
  if (w0.kcut) {
    if (op8in || !a8 || !fitq_model().pf8n || g_force != 0) return false;
    Args tm[4];
    for (int i = 0; i < n; ++i) {
      if (c[i].w->kcut != w0.kcut || c[i].yf) return false;
      tm[i] = args_of(*c[i].w, M, c[i].ldx, c[i].y, c[i].w->out, kBF16, c[i].x);
    }
    if (!dcache_takes(tm, n, s)) return false;
  }
  Args op{};
  if (op8in) op.a8 = static_cast<const int8_t*>(op8in->base), op.rb8 = op8in->row_bytes;  // (given: no quant_k)
  else if (a8) op8(op, w0, c[0].x, M, c[0].ldx, ws, s);
  else {
    op.xh = static_cast<half*>(ws);
    launch(rot_k<bf16>, dim3(cdiv(w0.in / 128, 4), M), dim3(128), 0, s, c[0].x, c[0].ldx, w0.sin,
           const_cast<half*>(op.xh), w0.in, M);
  }
  Args m[4];
  int code[4];
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    Args& a = m[i];
    a = args_of(w, M, c[i].ldx, c[i].yf ? static_cast<void*>(c[i].yf) : static_cast<void*>(c[i].y),
                c[i].ldy ? c[i].ldy : w.out, c[i].yf ? kF32 : kBF16, c[i].x);  // (yf: fp32 out)
    a.a8 = op.a8, a.s8 = op.s8, a.S8 = op.S8, a.xh = op.xh, a.rb8 = op.rb8, code[i] = w.code;
    a.ch1 = a8 && fitq_model().ch1;  // (P1444)
    a.cs = w.kcut / 1024;  // (FitqLin::kcut: gemm8r_k's cut form)
    if (a8) by_code(w.code, [&](auto cc) { a.c8 = c8<decltype(cc)::value>(); });
  }
  // P1410: every member through the cache → one gemm8r_k launch for all
  if (a8 && fitq_model().pf8n && dcache_n(m, code, n, s)) {
    launch8n(m, n, s);
    return true;
  }
  if (w0.kcut) qlog::fail("fitq", "kcut: the decode cache refused members it takes");
  for (int i = 0; i < n; ++i) by_code(code[i], [&](auto cc) { gemm<decltype(cc)::value>(m[i], a8, s); });
  return true;
}

// FitqOp8::dec (a model's call; nothing passes it by default): one linear's A8 prompt-kind call of ≤ 64 rows on a given
// operand — run()'s decode-kernel form of that call (dec_k A8: the K1024 splits' partials + fin_k, or P1444 ch1's serial
// chain) with the operand read from the given rows (Args::rb8) instead of op8's quant_k pass: the same bits as
// fitq_linear on the x those rows were made from. Every condition checked before anything is launched (false: nothing
// launched — another form would take the call: a8d's gemm8d, a kcut linear, a forced kernel, no workspace, fp32 out)
bool dec_op8(const FitqCall* c, int n, int M, cudaStream_t s, void* ws, const FitqOp8& op) {
  if (n != 1 || !ws || M <= 0 || M > kDecMaxM || !a8_for(1) || g_force != 0 || !c[0].w || !c[0].y || c[0].yf) return false;
  const FitqLin& w = *c[0].w;
  if (w.kcut || !op.base || op.row_bytes % 16 || op.row_bytes < w.in + 4 * (w.in / 128) + 4) return false;
  check(w);
  const FitqModel fm = fitq_model();
  if (fm.a8d && !fm.ch1 && fdk::a8d_takes(w, M)) return false;  // (run(): gemm8d's form)
  const int ldy = c[0].ldy ? c[0].ldy : w.out;
  if (ldy < w.out || ldy % 4) qlog::fail("fitq", "ldy %d for %d outputs", ldy, w.out);
  init_once();
  Args a = args_of(w, M, c[0].ldx, c[0].y, ldy, kBF16, c[0].x);
  a.ch1 = fm.ch1;  // (P1444: the prompt kind's one chain — dec_k serial)
  a.a8 = static_cast<const int8_t*>(op.base), a.rb8 = op.row_bytes;
  a.z = a.S > 1 && !a.ch1 ? static_cast<float*>(ws) : nullptr;
  const int nbk = cdiv(w.out, 128);
  const dim3 grid(a.z ? nbk * a.S : nbk, cdiv(M, kDecRows));
  by_code(w.code, [&](auto cc) {
    constexpr int C = decltype(cc)::value;
    a.c8 = c8<C>();
    launch(dec_k<C, bf16, true>, grid, dim3(kThreads), kDecSmem, s, a);
  });
  if (a.z) launch(fin_k, dim3(nbk, cdiv(M, 4)), dim3(128), 0, s, a);
  return true;
}

// P1412 (fitq_dense.h fitq_glu_n): pf_n's pair through P1410's cache and gemm8r_k<true> — every condition checked
// before anything is launched (false: nothing launched)
bool glu_n(const FitqCall* c, int M, bf16* y, int ldy, cudaStream_t s, void* ws, const FitqOp8* op8in) {
  if (!ws || !y || M <= kDecMaxM || !a8_for(1) || !fitq_model().pf8n || (g_force != 0 && g_force != 11)) return false;
  if (c[0].w->kcut || c[1].w->kcut) return false;  // (FitqLin::kcut: fitq_linear / fitq_linear_n only)
  if (op8in && (!op8in->base || op8in->row_bytes % 16 ||
                op8in->row_bytes < c[0].w->in + 4 * (c[0].w->in / 128) + 4))
    return false;
  for (int i = 0; i < 2; ++i) {
    if (!c[i].w || !c[i].x) return false;
    check(*c[i].w);
    if (c[i].x != c[0].x || c[i].ldx != c[0].ldx || c[i].w->in != c[0].w->in || c[i].w->sin != c[0].w->sin ||
        c[i].w->out != c[0].w->out || c[i].w->out % 128)
      return false;
  }
  if (!ldy) ldy = c[0].w->out;
  if (ldy < c[0].w->out || ldy % 4) qlog::fail("fitq", "glu: ldy %d for %d outputs", ldy, c[0].w->out);
  init_once();
  const FitqLin& w0 = *c[0].w;
  Args m[2];
  int code[2];
  for (int i = 0; i < 2; ++i) {
    const FitqLin& w = *c[i].w;
    m[i] = args_of(w, M, c[i].ldx, nullptr, w.out, kF32, c[i].x);  // (the epilogue's fp32 values; y unused)
    m[i].ch1 = fitq_model().ch1;  // (P1444)
    code[i] = w.code;
    by_code(w.code, [&](auto cc) { m[i].c8 = c8<decltype(cc)::value>(); });
  }
  if (!dcache_takes(m, 2, s)) return false;
  Args op{};
  uint8_t* p = static_cast<uint8_t*>(ws);
  if (op8in) op.a8 = static_cast<const int8_t*>(op8in->base), op.rb8 = op8in->row_bytes;  // (given: no quant_k)
  else p += op8(op, w0, c[0].x, M, c[0].ldx, ws, s);
  for (int i = 0; i < 2; ++i) m[i].a8 = op.a8, m[i].s8 = op.s8, m[i].S8 = op.S8, m[i].rb8 = op.rb8;
  if (!dcache_n(m, code, 2, s)) qlog::fail("fitq", "glu: the decode cache refused a pair it takes");
  launch8g(m, y, ldy, reinterpret_cast<float*>(p), s);
  return true;
}

// P1413 (fitq_dense.h fitq_linear_relu2c): one linear's prompt chunk through P1410's cache and gemm8r_k with relu2c on
// its bf16 store — every condition checked before anything is launched (false: nothing launched)
bool relu2c_1(const FitqLin& w, const bf16* x, int M, int ldx, bf16* y, int ldy, float c, cudaStream_t s, void* ws,
              const FitqOp8* op8in) {
  if (!ws || !y || c == 0.f || M <= kDecMaxM || !a8_for(1) || !fitq_model().pf8n || g_force != 0 || w.kcut) return false;
  if (op8in && (!op8in->base || op8in->row_bytes % 16 || op8in->row_bytes < w.in + 4 * (w.in / 128) + 4)) return false;
  check(w);
  if (!ldy) ldy = w.out;
  if (ldy < w.out || ldy % 4) qlog::fail("fitq", "relu2c: ldy %d for %d outputs", ldy, w.out);
  init_once();
  Args m = args_of(w, M, ldx, y, ldy, kBF16, x);
  m.ch1 = fitq_model().ch1;  // (P1444)
  int code = w.code;
  by_code(code, [&](auto cc) { m.c8 = c8<decltype(cc)::value>(); });
  if (!dcache_takes(&m, 1, s)) return false;
  m.act_c = c, m.act_ci = float(1.0 / double(c));  // (fl(1/c): the separate pass's argument)
  if (op8in) m.a8 = static_cast<const int8_t*>(op8in->base), m.rb8 = op8in->row_bytes;  // (P1445: given, no quant_k)
  else op8(m, w, x, M, ldx, ws, s);
  if (!dcache_n(&m, &code, 1, s)) qlog::fail("fitq", "relu2c: the decode cache refused a linear it takes");
  launch8n(&m, 1, s);
  return true;
}

}  // namespace

int fitq_code(const char* n) {
  const std::string s(n ? n : "");
  return s == "fq2p5" ? kFitqFq2p5 : s == "fq3" ? kFitqFq3 : s == "fq3p5" ? kFitqFq3p5 : s == "fq4" ? kFitqFq4
       : s == "fq4p5" ? kFitqFq4p5 : s == "fq5" ? kFitqFq5 : s == "fq5p5" ? kFitqFq5p5 : s == "fq6" ? kFitqFq6 : 0;
}
template <class F>
static auto by_code_or(int code, F&& f, decltype(f(std::integral_constant<int, 0x87>{})) none) {
  switch (code) {
    case kFitqFq2p5: return f(std::integral_constant<int, 0x85>{});
    case kFitqFq3: return f(std::integral_constant<int, 0x86>{});
    case kFitqFq3p5: return f(std::integral_constant<int, 0x87>{});
    case kFitqFq4: return f(std::integral_constant<int, 0x88>{});
    case kFitqFq4p5: return f(std::integral_constant<int, 0x89>{});
    case kFitqFq5: return f(std::integral_constant<int, 0x8A>{});
    case kFitqFq5p5: return f(std::integral_constant<int, 0x8B>{});
    case kFitqFq6: return f(std::integral_constant<int, 0x8C>{});
    default: return none;
  }
}
int fitq_words(int code) {
  return by_code_or(code, [](auto c) { return fitq::Code<decltype(c)::value>::W; }, 0);
}
float fitq_centre(int code) {
  return by_code_or(code, [](auto c) { return fitq::Code<decltype(c)::value>::C; }, 0.f);
}
void fitq_signs(const uint32_t* bits, int i0, int n, half* out) {
  for (int i = 0; i < n; ++i) {
    const int k = i0 + i;
    out[i] = __float2half(((bits[k >> 5] >> (k & 31)) & 1u) ? -1.0f : 1.0f);
  }
}

size_t fitq_ws_bytes(const FitqLin& w, int M) {
  if (M <= 0) return 0;
  return std::max({al16(size_t(M) * w.in * 2), op8_bytes(w, M) + part_bytes(w, M), fdk::ws_bytes(w, M),
                   fitq_model().a8d || g_force == 40 ? fdk::a8d_ws_bytes(w, M) : size_t(0)});  // (P1440 on: gemm8d's T and (s, Σa))
}
void fitq_linear(const FitqLin& w, int kind, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws, int ldy) {
  run(w, kind, x, M, ldx, y, ldy, kF32, s, ws);
}
void fitq_linear(const FitqLin& w, int kind, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                 int ldy) {
  run(w, kind, x, M, ldx, y, ldy, kF32, s, ws);
}
void fitq_linear(const FitqLin& w, int kind, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws, int ldy) {
  run(w, kind, x, M, ldx, y, ldy, kBF16, s, ws);
}
void fitq_linear(const FitqLin& w, int kind, const float* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws,
                 int ldy) {
  run(w, kind, x, M, ldx, y, ldy, kBF16, s, ws);
}
void fitq_linear_acc(const FitqLin& w, int kind, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                     int ldy) {
  run(w, kind, x, M, ldx, y, ldy, kAcc, s, ws);
}
void fitq_linear_acc(const FitqLin& w, int kind, const float* x, int M, int ldx, float* y, cudaStream_t s, void* ws,
                     int ldy) {
  run(w, kind, x, M, ldx, y, ldy, kAcc, s, ws);
}
bool fitq_linear_n(const FitqCall* c, int n, int kind, int M, cudaStream_t s, void* ws, const FitqOp8* op) {
  if (kind == 1 && op && op->dec && M <= kDecMaxM) return dec_op8(c, n, M, s, ws, *op);  // (FitqOp8::dec)
  if (kind == 1) return pf_n(c, n, M, s, ws, op);  // prompt chunks: one operand for members sharing x and σ_in (fitqp)
  if (op) return false;  // (a given operand: prompt chunks only)
  const FitqModel m = fitq_model();
  if (!m.dk || m.a8 || !ws || n < 1 || n > fdk::kMaxN || kind < 0 || kind > 4 || M <= 0) return false;
  // FitqLin::kcut members: fk_k (≤ 16 rows) / gemm_n + fin_n with the cut (bf16 out, one code, dk's calls), else not
  // taken (each member's own call: cut_call)
  bool cut = false;
  for (int i = 0; i < n; ++i) cut = cut || (c[i].w && c[i].w->kcut);
  if (cut) {
    if (M > fdk::kMaxRows64 || g_force != 0) return false;
    fdk::Mem mc[fdk::kMaxN];
    for (int i = 0; i < n; ++i) {
      check(*c[i].w);
      if (c[i].yf || !c[i].y || !fdk::takes(*c[i].w, M) || c[i].w->code != c[0].w->code || c[i].w->out > fdk::kOut ||
          (m.a8d && fdk::a8d_shape(*c[i].w)))
        return false;
      const int ldy = c[i].ldy ? c[i].ldy : c[i].w->out;
      if (ldy < c[i].w->out || ldy % 4) qlog::fail("fitq", "ldy %d for %d outputs", ldy, c[i].w->out);
      mc[i] = fdk::Mem{c[i].w, c[i].x, c[i].ldx, c[i].y, ldy, kBF16};
    }
    init_once();
    if (M <= fdk::kRows) fdk::run_fk<bf16>(mc, n, M, s, ws);
    else fdk::run_n<bf16>(mc, n, M, s, ws);
    return true;
  }
  // P1440: members A8 in the decode kinds — all of them (one code and in, one x and σ_in, bf16 out, ≤ 64 rows) as one
  // gemm8d launch; a set with some A8 member and some not: each its own call
  if (m.a8d) {
    int na = 0;
    for (int i = 0; i < n; ++i) na += c[i].w && fdk::a8d_shape(*c[i].w);
    if (na) {
      if (na != n) return false;
      for (int i = 0; i < n; ++i) {
        check(*c[i].w);
        if (c[i].yf || !c[i].y || c[i].w->code != c[0].w->code || c[i].w->in != c[0].w->in || c[i].x != c[0].x ||
            c[i].ldx != c[0].ldx || c[i].w->sin != c[0].w->sin || !fdk::a8d_takes(*c[i].w, M) || g_force != 0)
          return false;
      }
      init_once();
      Args b[fdk::kMaxN];
      for (int i = 0; i < n; ++i) {
        const int ldy = c[i].ldy ? c[i].ldy : c[i].w->out;
        if (ldy < c[i].w->out || ldy % 4) qlog::fail("fitq", "ldy %d for %d outputs", ldy, c[i].w->out);
        b[i] = args_of(*c[i].w, M, c[i].ldx, c[i].y, ldy, kBF16, c[i].x);
        by_code(c[i].w->code, [&](auto cc) { b[i].c8 = c8<decltype(cc)::value>(); });
      }
      fdk::run_a8d_n<bf16>(b, n, c[0].w->code, M, s, ws, m.a8_xr);
      return true;
    }
  }
  fdk::Mem mc[fdk::kMaxN];
  bool f32 = false;
  for (int i = 0; i < n; ++i) {
    check(*c[i].w);
    f32 = f32 || c[i].yf;
    if (!fdk::takes(*c[i].w, M)) return false;
    const int ldy = c[i].ldy ? c[i].ldy : c[i].w->out;
    if (ldy < c[i].w->out || ldy % 4) qlog::fail("fitq", "ldy %d for %d outputs", ldy, c[i].w->out);
    mc[i] = c[i].yf ? fdk::Mem{c[i].w, c[i].x, c[i].ldx, c[i].yf, ldy, kF32} : fdk::Mem{c[i].w, c[i].x, c[i].ldx, c[i].y, ldy, kBF16};
  }
  // P1421: the members' gemm_wc launches back to back (any codes and widths; fp32 members too)
  if (fdk::wcs_take(mc, n, M)) {
    init_once();
    fdk::run_wcs<bf16>(mc, n, M, s, ws);
    return true;
  }
  for (int i = 0; i < n; ++i)  // (the one-launch forms: one code, ≤ 16384 outputs, bf16 out — fp32 members: prompt chunks)
    if (c[i].yf || c[i].w->code != c[0].w->code || c[i].w->out > fdk::kOut) return false;
  init_once();
  // ≤ 16 rows the fused form (engine 12-24 r3base: the three-kernel form +0.3 ms a 1-row verify, +0.6 at B4 — r2f's
  // form kept), above 16 rows (or force 6) the three-kernel one
  if (fdk::st_take(mc, n, M)) fdk::run_st<bf16>(mc, n, M, s, ws);  // (P1432: fitq_stripe on)
  else if (fdk::wc_take(mc, n, M)) fdk::run_wc<bf16>(mc, n, M, s, ws);  // (P1411)
  else if (fdk::wt_take(mc, n, M)) fdk::run_wt<bf16>(mc, n, M, s, ws);
  else if (fdk::cs_take(mc, n, M)) fdk::run_cs<bf16>(mc, n, M, s, ws);  // (P1408)
  else if (g_force != 6 && g_force != 17 && M <= fdk::kRows) fdk::run_fk<bf16>(mc, n, M, s, ws);
  else if (fdk::nf_take(mc, n, M) || M > fdk::kMaxRows64) fdk::run_nf<bf16>(mc, n, M, s, ws);  // (P1406 / P1407)
  else fdk::run_n<bf16>(mc, n, M, s, ws);
  return true;
}
size_t fitq_ws_bytes_n(const FitqLin* const* w, int n, int M) {
  size_t b = 0;
  for (int i = 0; i < n; ++i) b = std::max(b, fitq_ws_bytes(*w[i], M));
  if (M > 0 && n <= fdk::kMaxN && (fitq_model().a8d || g_force == 40)) {  // (P1440: the members' gemm8d launch)
    size_t a = 0;
    for (int i = 0; i < n; ++i) a += fdk::a8d_ws_bytes(*w[i], M);
    b = std::max(b, a);
  }
  return M > 0 && n <= fdk::kMaxN ? std::max(b, fdk::ws_bytes_n(w, n, M)) : b;
}
// P1422 fitq_gluw (decode kinds): the pair through P1421's sequence — the gate's pieces (fp32 into c[0].yf), then the
// up's with the SwiGLU in their epilogue (kGluU: the gate's g read there — its launches ended before the up's first
// one passed griddepcontrol.wait) → y bf16; no fp32 up values, no SwiGLU launch. Every condition before any launch.
bool glu_dec(const FitqCall* c, int M, bf16* y, int ldy, cudaStream_t s, void* ws) {
  const FitqModel fm = fitq_model();
  if (!fm.gluw || !fm.dk || fm.a8 || !ws || !y || !c[0].yf || M <= 0 || c[0].w->kcut || c[1].w->kcut) return false;
  if (!ldy) ldy = c[0].w->out;
  for (int i = 0; i < 2; ++i) {
    if (!c[i].w || !c[i].x) return false;
    check(*c[i].w);
    if (c[i].w->in != c[0].w->in || c[i].w->out != c[0].w->out || c[i].w->rot_out == 1 || !fdk::takes(*c[i].w, M))
      return false;
    if (fm.a8d && fdk::a8d_shape(*c[i].w)) return false;  // (P1440: A8 calls)
  }
  if ((c[0].ldy ? c[0].ldy : c[0].w->out) != ldy || ldy < c[0].w->out || ldy % 4) return false;
  const fdk::Mem mc[2] = {fdk::Mem{c[0].w, c[0].x, c[0].ldx, c[0].yf, ldy, kF32},
                          fdk::Mem{c[1].w, c[1].x, c[1].ldx, y, ldy, kGluU, c[0].yf}};
  if (!fdk::wcs_take(mc, 2, M)) return false;
  init_once();
  fdk::run_wcs<bf16>(mc, 2, M, s, ws);
  return true;
}
bool fitq_glu_n(const FitqCall* c, int kind, int M, bf16* y, int ldy, cudaStream_t s, void* ws, const FitqOp8* op) {
  if (!c || kind < 0 || kind > 4) return false;
  if (kind != 1) return !op && glu_dec(c, M, y, ldy, s, ws);  // (P1422)
  return glu_n(c, M, y, ldy, s, ws, op);
}
size_t fitq_ws_bytes_glu(const FitqLin& w, int M) { return M > 0 ? op8_bytes(w, M) + glu_ws_bytes() : 0; }
bool fitq_linear_relu2c(const FitqLin& w, int kind, const bf16* x, int M, int ldx, bf16* y, float c, cudaStream_t s,
                        void* ws, int ldy, const FitqOp8* op) {
  return kind == 1 && relu2c_1(w, x, M, ldx, y, ldy, c, s, ws, op);
}
bool fitq_a8p_takes(const FitqLin& w1, const FitqLin& w2, int kind, int M) {
  return kind != 1 && g_force == 0 && fdk::a8p_takes(w1, w2, M);
}
size_t fitq_a8op_row_bytes(const FitqLin& w2) { return size_t(w2.in) + size_t(w2.in / 128) * 8; }
void fitq_linear_a8o(const FitqLin& w1, const FitqLin& w2, int kind, const bf16* x, int M, int ldx, float c, void* op,
                     int op_ld, cudaStream_t s, void* ws) {
  check(w1), check(w2);
  if (!ws || !op || !fitq_a8p_takes(w1, w2, kind, M) || op_ld % 16 || size_t(op_ld) < fitq_a8op_row_bytes(w2))
    qlog::fail("fitq", "a8o: a pair it does not take (%d→%d→%d, M %d)", w1.in, w1.out, w2.out, M);
  init_once();
  Args a = args_of(w1, M, ldx, nullptr, w1.out, kBF16, x);
  by_code(w1.code, [&](auto cc) { a.c8 = c8<decltype(cc)::value>(); });
  fdk::a8d::Args8 ex{};
  ex.ob = static_cast<uint8_t*>(op), ex.obld = op_ld, ex.osin = w2.sin;
  ex.act_c = c, ex.act_ci = c != 0.f ? float(1.0 / double(c)) : 0.f;  // (fl(1/c): the separate pass's argument)
  fdk::run_a8d_n<bf16>(&a, 1, w1.code, M, s, ws, fitq_model().a8_xr, &ex);
}
void fitq_linear_a8i(const FitqLin& w2, const FitqLin& w1, int kind, const void* op, int op_ld, int M, bf16* y, int ldy,
                     cudaStream_t s, void* ws) {
  check(w2);
  if (!ldy) ldy = w2.out;
  if (!ws || !op || !fitq_a8p_takes(w1, w2, kind, M) || ldy < w2.out || ldy % 4)
    qlog::fail("fitq", "a8i: a pair it does not take (%d→%d, M %d)", w2.in, w2.out, M);
  init_once();
  Args a = args_of(w2, M, 0, y, ldy, kBF16, nullptr);
  by_code(w2.code, [&](auto cc) { a.c8 = c8<decltype(cc)::value>(); });
  fdk::a8d::Args8 ex{};
  ex.opb = static_cast<const uint8_t*>(op), ex.opld = op_ld;
  fdk::run_a8d_n<bf16>(&a, 1, w2.code, M, s, ws, fitq_model().a8_xr, &ex);
}
void fitq_init() { init_once(); }
void fitq_dcache_init(size_t bytes, cudaStream_t s) {
  if (g_dc.buf) CUDA_CHECK(cudaFree(g_dc.buf));
  g_dc = DCache{};
  if (!bytes) return;
  CUDA_CHECK(cudaMalloc(&g_dc.buf, bytes));
  g_dc.cap = bytes, g_dc.s = s;
}
void fitq_dcache_clear() { g_dc.ent.clear(), g_dc.next = 0; }
size_t fitq_dcache_bytes(const FitqLin& w) { return w.in >= dcache_min_in() ? size_t(w.in) * w.out : 0; }

void fitq_rotate(const FitqLin& w, const bf16* x, int M, int ldx, half* xh, cudaStream_t s) {
  check(w);
  rot_k<bf16><<<dim3(cdiv(w.in / 128, 4), M), 128, 0, s>>>(x, ldx, w.sin, xh, w.in, M);
  CUDA_CHECK(cudaGetLastError());
}
void fitq_rotate(const FitqLin& w, const float* x, int M, int ldx, half* xh, cudaStream_t s) {
  check(w);
  rot_k<float><<<dim3(cdiv(w.in / 128, 4), M), 128, 0, s>>>(x, ldx, w.sin, xh, w.in, M);
  CUDA_CHECK(cudaGetLastError());
}
namespace {
// one warp a tile (kt, nt): the A16 fragments as the kernels make them → q − c [in][out] fp16
template <int CODE>
__global__ void __launch_bounds__(256) recon_k(const uint32_t* t, half* q, int in, int out) {
  const int nt_ = out / 16, tile = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (tile >= (in / 16) * nt_) return;
  const int kt = tile / nt_, nt = tile % nt_;
  uint32_t r[FTile<CODE>::VW], b0[2], b1[2];
  FTile<CODE>::load(t + size_t(tile) * tw<CODE>(), lane, r);
  FTile<CODE>::frag16(r, FLane<CODE>(a16_step(lane)), lane, b0, b1);
  const int g = lane >> 2, k = 2 * (lane & 3);
  const uint32_t u[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const half2 h = *reinterpret_cast<const half2*>(&u[i]);
    const int kk = kt * 16 + k + (i & 1) * 8, n = nt * 16 + g + (i >> 1) * 8;
    q[size_t(kk) * out + n] = __low2half(h);
    q[size_t(kk + 1) * out + n] = __high2half(h);
  }
}
}  // namespace
void fitq_reconstruct(const FitqLin& w, half* q, cudaStream_t s) {
  check(w);
  const int tiles = (w.in / 16) * (w.out / 16);
  by_code(w.code, [&](auto c) { recon_k<decltype(c)::value><<<cdiv(tiles, 8), 256, 0, s>>>(w.streams, q, w.in, w.out); });
  CUDA_CHECK(cudaGetLastError());
}
void fitq_quant8(const FitqLin& w, const bf16* x, int M, int ldx, int8_t* a, float* sc, float* S, cudaStream_t s) {
  check(w);
  quant_k<bf16><<<M, 128, 0, s>>>(x, ldx, w.sin, w.in, M, a, sc, S, fitq_model().a8_xr);
  CUDA_CHECK(cudaGetLastError());
}
// ---- a draft head's shortlist: the rows copy and the chosen columns' logits (fitq_dense.h) ------------------------
namespace {
// one warp a tile (kt, nt): frag16's exact q − c (recon_k's values) → the code bytes q in the rows copy's lane order
// (fitq_dense.h): a lane's column g's word of tile kt = its four bytes at k 2t, 2t + 1, 2t + 8, 2t + 9
template <int CODE>
__global__ void __launch_bounds__(256) rows8_k(const uint32_t* t, uint8_t* rows, int in, int out) {
  const int nt_ = out / 16, tile = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (tile >= (in / 16) * nt_) return;
  const int kt = tile / nt_, nt = tile % nt_;
  uint32_t r[FTile<CODE>::VW], b0[2], b1[2];
  FTile<CODE>::load(t + size_t(tile) * tw<CODE>(), lane, r);
  FTile<CODE>::frag16(r, FLane<CODE>(a16_step(lane)), lane, b0, b1);
  constexpr float C = Code<CODE>::C;
  auto qb = [](uint32_t u, int sh) {  // the two halves of u → bytes q = (q − c) + c (exact integers ≤ 255)
    const float2 f = __half22float2(*reinterpret_cast<const half2*>(&u));
    return (uint32_t(__float2int_rn(f.x + C)) | uint32_t(__float2int_rn(f.y + C)) << 8) << sh;
  };
  const int g = lane >> 2, t4 = lane & 3;
  const size_t off = size_t(kt >> 3) * 128 + t4 * 32 + (kt & 7) * 4;
  *reinterpret_cast<uint32_t*>(rows + size_t(nt * 16 + g) * in + off) = qb(b0[0], 0) | qb(b0[1], 16);
  *reinterpret_cast<uint32_t*>(rows + size_t(nt * 16 + g + 8) * in + off) = qb(b1[0], 0) | qb(b1[1], 16);
}

int g_rr_no = 0;  // fitq_test_rerank
__device__ __forceinline__ uint4 ld_nc16(const uint8_t* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
// CTA = 8 warps × NO octets of a group's list entries (a warp's octet: the MMA's 8 columns, lane = (column gq, quarter
// t4)); the group's 16 rows as the A side, one K1024 split's fragments at a time in shared memory (dec_k's layout); a
// lane's B fragments of a 128-block from its column's rows copy (two 16-byte loads, the next block's in flight); the
// chains as dec_k's: per 128-block 8 MMAs from +0, T += per block in the split from +0, v += T per split from +0; then
// z = v · fl(s_row · unit) to every group row
template <int NO>
__global__ void __launch_bounds__(kThreads) rerank_k(const uint8_t* __restrict__ rows, const half* __restrict__ xh, int in,
                                                     int M, int grp, int r0, const int* __restrict__ idx, int K,
                                                     const float* __restrict__ s_row, float unit, uint32_t csub,
                                                     bool chalf, float* __restrict__ y, int ldy) {
  __shared__ uint4 sm[64 * 32];  // one split's A fragments [64 k tiles][32 lanes]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
  const int g0 = int(blockIdx.y) * grp, R = min(grp, M - g0), nl = max(0, R - r0) * K;
  if (int(blockIdx.x) * kWarps * NO * 8 >= nl) return;  // (uniform over the CTA)
  const int e0 = (int(blockIdx.x) * kWarps + warp) * NO * 8;
  const int* ib = idx + size_t(g0 + r0) * K;  // the group's list: rows r0 … R − 1 of [M][K], entries e < nl
  const int first = ib[0];
  int cid[NO];
  const uint8_t* rp[NO];
#pragma unroll
  for (int o = 0; o < NO; ++o) {
    const int e = e0 + o * 8 + gq;
    cid[o] = e < nl ? ib[e] : first;  // (past the list: a valid column, nothing stored)
    rp[o] = rows + size_t(cid[o]) * in + t4 * 32;
  }
  const half2 cs = *reinterpret_cast<const half2*>(&csub), c5 = __float2half2_rn(0.5f);
  auto bfrag = [&](uint32_t q, uint32_t (&b)[2]) {  // fmt_fitq.cuh qh: q − c exact in fp16
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t u = __byte_perm(q, 0x64646464u, i ? 0x4342u : 0x4140u);
      half2 v = __hsub2(*reinterpret_cast<const half2*>(&u), cs);
      if (chalf) v = __hsub2(v, c5);
      b[i] = *reinterpret_cast<const uint32_t*>(&v);
    }
  };
  const int NB = in / 128, KT = in / 16;
  float v[NO][4], T[NO][4];
#pragma unroll
  for (int o = 0; o < NO; ++o)
#pragma unroll
    for (int j = 0; j < 4; ++j) v[o][j] = 0.f, T[o][j] = 0.f;
  uint4 cur[NO][2];
#pragma unroll
  for (int o = 0; o < NO; ++o) cur[o][0] = ld_nc16(rp[o]), cur[o][1] = ld_nc16(rp[o] + 16);
#pragma unroll 1
  for (int kb = 0; kb < NB; ++kb) {
    if ((kb & 7) == 0) {  // a new K1024 split: the previous one's T into v, the split's fragments
      if (kb) {
#pragma unroll
        for (int o = 0; o < NO; ++o)
#pragma unroll
          for (int j = 0; j < 4; ++j) v[o][j] = __fadd_rn(v[o][j], T[o][j]), T[o][j] = 0.f;
      }
      __syncthreads();
      const int kt0 = kb * 8, wpr = min(64, KT - kt0) * 8;  // uint32 words (2 halves) of a row in the split
      uint32_t* A = reinterpret_cast<uint32_t*>(sm);
      for (int u = threadIdx.x; u < 16 * wpr; u += kThreads) {
        const int r = u / wpr, w = u % wpr, kl = 2 * w, kt = kl >> 4, kk = kl & 15;
        const uint32_t val =
            r < R ? reinterpret_cast<const uint32_t*>(xh + size_t(g0 + r) * in + size_t(kt0) * 16)[w] : 0u;
        A[(kt * 32 + (r & 7) * 4 + ((kk & 7) >> 1)) * 4 + (r >> 3) + 2 * (kk >> 3)] = val;
      }
      __syncthreads();
    }
    uint4 nxt[NO][2];
    if (kb + 1 < NB) {
#pragma unroll
      for (int o = 0; o < NO; ++o)
        nxt[o][0] = ld_nc16(rp[o] + size_t(kb + 1) * 128), nxt[o][1] = ld_nc16(rp[o] + size_t(kb + 1) * 128 + 16);
    }
    float c[NO][4];
#pragma unroll
    for (int o = 0; o < NO; ++o)
#pragma unroll
      for (int j = 0; j < 4; ++j) c[o][j] = 0.f;
    const int tb = (kb & 7) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 av = sm[(tb + i) * 32 + lane];
      const uint32_t af[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
      for (int o = 0; o < NO; ++o) {
        const uint4 q4 = cur[o][i >> 2];
        const uint32_t q = (i & 3) == 0 ? q4.x : (i & 3) == 1 ? q4.y : (i & 3) == 2 ? q4.z : q4.w;
        uint32_t b[2];
        bfrag(q, b);
        exl3::mma(c[o], af, b);
      }
    }
#pragma unroll
    for (int o = 0; o < NO; ++o) {
#pragma unroll
      for (int j = 0; j < 4; ++j) T[o][j] = __fadd_rn(T[o][j], c[o][j]);
      if (kb + 1 < NB) cur[o][0] = nxt[o][0], cur[o][1] = nxt[o][1];
    }
  }
#pragma unroll
  for (int o = 0; o < NO; ++o) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[o][j] = __fadd_rn(v[o][j], T[o][j]);
    // D: rows gq / gq + 8, the octet's columns 2t4 / 2t4 + 1 (lanes 8t4 / 8t4 + 4 hold their ids)
    const int ca = __shfl_sync(~0u, cid[o], 8 * t4), cb = __shfl_sync(~0u, cid[o], 8 * t4 + 4);
    const int ea = e0 + o * 8 + 2 * t4;
    const float za = __fmul_rn(s_row[ca], unit), zb = __fmul_rn(s_row[cb], unit);
    if (gq < R) {
      float* yr = y + size_t(g0 + gq) * ldy;
      if (ea < nl) yr[ca] = __fmul_rn(v[o][0], za);
      if (ea + 1 < nl) yr[cb] = __fmul_rn(v[o][1], zb);
    }
    if (gq + 8 < R) {
      float* yr = y + size_t(g0 + gq + 8) * ldy;
      if (ea < nl) yr[ca] = __fmul_rn(v[o][2], za);
      if (ea + 1 < nl) yr[cb] = __fmul_rn(v[o][3], zb);
    }
  }
}
}  // namespace
size_t fitq_rows_bytes(const FitqLin& w) { return size_t(w.in) * w.out; }
void fitq_rows_make(const FitqLin& w, uint8_t* rows, cudaStream_t s) {
  check(w);
  if (w.rot_out != 1) qlog::fail("fitq", "fitq_rows_make: rot_out %d (the head's form: 1)", w.rot_out);
  const int tiles = (w.in / 16) * (w.out / 16);
  by_code(w.code, [&](auto c) { rows8_k<decltype(c)::value><<<cdiv(tiles, 8), 256, 0, s>>>(w.streams, rows, w.in, w.out); });
  CUDA_CHECK(cudaGetLastError());
}
void fitq_rerank(const FitqLin& w, const uint8_t* rows, const half* xh, int M, int grp, int r0, const int* idx, int K,
                 float* y, int ldy, cudaStream_t s) {
  check(w);
  if (w.rot_out != 1 || grp < 1 || grp > 16 || r0 < 0 || r0 >= grp || K < 1 || ldy < w.out || ldy % 4)
    qlog::fail("fitq", "fitq_rerank: rot_out %d, grp %d, r0 %d, K %d, ldy %d", w.rot_out, grp, r0, K, ldy);
  if (M <= 0) return;
  const float c = fitq_centre(w.code), cf = floorf(c);
  const half2 cs = __float2half2_rn(1024.f + cf);
  const uint32_t csub = *reinterpret_cast<const uint32_t*>(&cs);
  const int nl = (grp - r0) * K, G = cdiv(M, grp);
  int no = g_rr_no;
  if (!no) {  // the most octets a warp with the grid still ≥ one CTA an SM (else 1)
    no = 1;
    for (int n : {4, 2})
      if (long(cdiv(nl, kWarps * 8 * n)) * G >= fdk::sms()) {
        no = n;
        break;
      }
  }
  const dim3 grid(cdiv(nl, kWarps * 8 * no), G);
  const bool ch = c != cf;
  if (no == 4) rerank_k<4><<<grid, kThreads, 0, s>>>(rows, xh, w.in, M, grp, r0, idx, K, w.s_row, w.unit, csub, ch, y, ldy);
  else if (no == 2) rerank_k<2><<<grid, kThreads, 0, s>>>(rows, xh, w.in, M, grp, r0, idx, K, w.s_row, w.unit, csub, ch, y, ldy);
  else rerank_k<1><<<grid, kThreads, 0, s>>>(rows, xh, w.in, M, grp, r0, idx, K, w.s_row, w.unit, csub, ch, y, ldy);
  CUDA_CHECK(cudaGetLastError());
}
void fitq_test_rerank(int no) {
  if (no != 0 && no != 1 && no != 2 && no != 4) qlog::fail("fitq", "fitq_test_rerank: %d (0, 1, 2 or 4)", no);
  g_rr_no = no;
}

void fitq_test_force(int kernel) { g_force = kernel; }
int fitq_cta_cap(int ctas) {
  const int was = fdk::g_cta_cap;
  fdk::g_cta_cap = ctas;
  return was;
}
int fitq_stripe(int on) {
  const int was = fdk::g_stripe;
  fdk::g_stripe = on;
  return was;
}
void fitq_test_st(int form) { fdk::g_st_form = form; }
void fitq_test_st_info(int code, int M, int* o) {  // (the form's kernel at M: no launch)
  FitqLin w{};
  w.code = code, w.in = 1024, w.out = 128;
  const fdk::Mem c{&w, nullptr, 0, nullptr, 0, kBF16};
  fdk::run_st<bf16>(&c, 1, M, nullptr, nullptr, o);
}
void fitq_test_dk(int pf, int pfa) { fdk::g_pf = pf, fdk::g_pfa = pfa < 0 ? 4 : pfa; }
void fitq_test_ring(int slots) { fdk::g_ring = slots; }
void fitq_test_cfg(int mtb, int mb, int lv) { fdk::g_mtb = mtb, fdk::g_mb = mb, fdk::g_lv = lv; }
void fitq_test_ws(int ko, int pfa) { fdk::g_wcko = ko, fdk::g_wcpfa = pfa; }
void fitq_test_r8(int v, int ko) { g_r8v = v, g_r8ko = ko; }
void fitq_test_q8(int q) { g_q8 = q % 10, g_q8ko = q / 10; }
#ifdef FITQ_TEST_KO
void fitq_test_r8prof(unsigned long long* out) {  // (g_r8p's 8 counters, then zeroed)
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpyFromSymbol(out, g_r8p, sizeof(unsigned long long) * 8));
  static const unsigned long long z[8] = {};
  CUDA_CHECK(cudaMemcpyToSymbol(g_r8p, z, sizeof(z)));
}
#endif
void fitq_test_wcs(int pb) { fdk::g_wcs_pb = pb; }
void fitq_test_wt(int pieces, int vs) { fdk::g_wtp = pieces, (void)vs; }  // (G3: vs — the 01-01 probe, removed)
void fitq_test_a8d(int ct) { fdk::a8d::g_ct = ct; }
void fitq_test_a8d_cfg(int pfa, int pre) { fdk::a8d::g_pfa = pfa, fdk::a8d::g_pre = pre; }
int fitq_test_a8d_rule(int in, int out, int M) {  // (tools/tune.py: the rule's pick, CT + 10 · pre)
  FitqLin w{};
  w.in = in, w.out = out;
  return fdk::a8d_ct(w, M) + (fdk::a8d_pre(w, M) ? 10 : 0);
}

}  // namespace PLUS_NS
