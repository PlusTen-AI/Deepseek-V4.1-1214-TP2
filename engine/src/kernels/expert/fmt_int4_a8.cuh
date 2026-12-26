// fmt_int4_a8.cuh — expert GEMM library (kernels/expert/expert.h), format policy INT4 W4A8: symmetric INT4 weights,
// one bf16 scale a row a 128-k group (compressed-tensors `pack-quantized`, type int, num_bits 4, strategy group,
// group_size 128, symmetric: `weight_packed` int32 [N, K/8] = bytes [N, K/2] with the lower k in the low nibble, codes
// offset binary u = q + 8, q in −8 … 7; `weight_scale` bf16 [N, K/128]) × FP8 e4m3 activations quantized per token
// (the whole K of the call) at run time — MODEL: Hy4.1-flash's routed experts (and, through kernels/gemm/gemm_i4.cuh,
// its drafter's INT4 linears). Tensor cores: mma.sync m16n8k32 e4m3 × e4m3, fp32 accumulate.
//
// Official arithmetic (the numerics reference — vLLM main c5b74da, PR #77374, + humming-kernels 0.1.21.post1; files
// under models/hy4.1-flash/ref, COMMITS.txt). The MoE backend: oracle/w4a8.py:64 tries CUTLASS (W4A8 group GEMM, SM90
// only: experts/cutlass_moe.py:1419) then HUMMING, set up at :131 (b_dtype uint4, weight_scale_group_size 128, a_dtype
// e4m3); the activation is quantized inside Humming per token (utils/humming/moe.py:86-90 "deferred path"). In Humming
// this layer is neither UMMA (config/config.py:110-153: a group weight scale with FP8 activations is not a UMMA case)
// nor block-scaled MMA (:200-209, :248-) on SM100 and on SM12x, so both run the mma.sync kernel:
//   weights   symmetric uint4 → the e0m3 form (schema/humming.py:295-317, sign-magnitude; a tensor with code −8 keeps
//             uint4) → e4m3 operand bytes of q · 2^-9 (arith/exp_offset.cuh:9-30, offset 9 — the e4m3 subnormals
//             k · 2^-9, and 2^-6 for |q| = 8), undone after the output rounding (epilogue_arith.cuh:83-90, :221-229:
//             bf16 · 2^9, exact)
//   MMA       mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (config/mma.py:338-342; A = the activation there,
//             the weights here: each output the same 32-product dot product)
//   groups    a 128-k group's MMAs into a stage accumulator from 0, then acc += bs · stage (mainloop_arith.cuh:460,
//             one fma.rn.ftz under --use_fast_math, jit/compiler.py:763), bs = the group's bf16 scale widened to fp32
//             (:351); groups in ascending k (a tuning with 64-k warp tiles splits a group's stage — the same precision,
//             a different sum order: ours is the 128-k stage)
//   output    y = bf16_rn(acc · s_tok) (epilogue_arith.cuh:144, mul.ftz; smem_writer.cuh:157 __float22bfloat162_rn)
//   act       per token over the call's K (process_input/quantization.cuh:540-565 + :325-347, compiled with
//             --use_fast_math — PTX/SASS checked on GB10, nvcc 13.3): s = max.ftz(amax · fl(1/448), 1e-30) (the
//             division by the constant folds to FMUL.FTZ by 0x3B124925), m = rcp.approx.ftz(s) (MUFU.RCP), q =
//             cvt.rn.satfinite.e4m3(x · m) (mul.ftz); s is the token scale of the output
// This file: the same operands (q · 2^-9 e4m3 bytes, Humming's), the same instruction, the same 128-k stage and fma,
// y = bf16(acc · s) with the 2^9 folded into the stored scale at pack time (bs · 512 in bf16 — exact: a power of two
// on a normal bf16; stage · 2^-9 · bs · 2^9 is the same real product, so fma(stage', bs', acc) has the official bits).
// Every op as the official PTX (fma.rn.ftz, mul.rn.ftz, rcp.approx.ftz, max.ftz); the ftz differs from IEEE only on
// subnormal fp32 values, which these sums and scales never are (a stage is a multiple of 2^-18 or 0). Not matched,
// and not matchable: SM100's MMA internal rounding on sums that are not exact in fp32, and SM100's MUFU.RCP table
// (GB10 runs its own of both — on exact sums every order and rounding gives the same bits).
//
// Weight layout = fmt_mxfp4_a4's pair / super-chunk grid (Pairs<H, I>: gate/up pair i = gate rows 16i … 16i + 15 (tile
// T 0) and up rows 16i … (tile 1), so a lane holds gate and up of the same (row, token) — down pair j = rows 32j + 16T
// …; a super-chunk = one 128-k group of a pair) with 2112-B super-chunks:
//   [w = 2·kk + T][lane][16 B] = {x0, x1 of k32 block 2kk, x0, x1 of block 2kk + 1} of tile T             2048 B
//       x0 byte j = row g's code at k 32·b + 4t + j (low nibble) | row g + 8's code at that k (high nibble);
//       x1 the same at k 32·b + 16 + 4t + j (lane g = lane >> 2, t = lane & 3; the m16n8k32 A fragment's k)
//   [g = 0 … 7][4 bf16] = 512 · scale of (T 0, row g), (T 0, row g + 8), (T 1, row g), (T 1, row g + 8)       64 B
// so a lane's four 16-B loads are both tiles of the group, its 8-B scale load (at 2048 + 8g) the four scales of its
// D rows, and the A operand of (tile, block) is i4e4(x0) | i4e4<HI>(x0) | i4e4(x1) | i4e4<HI>(x1) — 5 or 6 integer ops
// a 4-code word, no shuffles. Packing (k_pack) re-tiles the checkpoint's codes and moves its scales: every q and every
// scale reaches the MMA / the fma with its value. Super-chunks start 64-B aligned (2112 = 33 · 64; GB10 reads 64 B).
//
// Decode (pair_chain: one warp streams a pair's super-chunks, two in flight, against one n8 token tile; more rows: the
// chain again a tile, the weights from L2) and prefill (pf::tile_mma: 256 weight rows × 64 token rows a CTA, 8 warps =
// 4 row quarters × 2 token halves, one 128-k group a stage through a 3-stage cp.async pipeline, outputs staged in
// shared memory) run the same chain per output — the 4 k32 MMAs of a group in ascending k from 0, groups in ascending
// k, one rounding at the end — so a row's bits do not depend on M, the kernel, the tile or the other rows (dec ==
// prefill bitwise). The regime around them (routing, tile lists, the gated activation, combine) is the engine's; this
// file's k_dec / k_pf are the expert calls a regime launches (and the unit test times), gate/up writing the official
// w13 output (bf16 gate ‖ up), down the official w2 output (bf16), both per pair.
// TP note: the activation scale is per token over the call's K — the down input on a rank is its intermediate slice
// (Hy4.1 TP2: 768), as vLLM's TP rank quantizes its own slice (design table ②).
#pragma once
#include <cuda_bf16.h>

#include <cstdint>

#include "core/common.h"
#include "kernels/gemm/gemm_prim.cuh"

namespace PLUS_NS::expert::int4a8 {

constexpr int kSuperB = 2112;  // a super-chunk (pair, 128 k): 2048 B codes + 64 B scales
constexpr int kCodeB = 2048;

// expert hidden H (gate/up K, down N) and intermediate I on this rank (gate/up rows, down K)
template <int H, int I>
struct Pairs {
  static constexpr int kH = H, kI = I;
  static constexpr int kUpSC = H / 128, kDnSC = I / 128;  // super-chunks a gate/up pair, a down pair
  static constexpr int kUpPairs = I / 16, kDnPairs = H / 32;
  static constexpr size_t kUpPairB = size_t(kUpSC) * kSuperB, kDnPairB = size_t(kDnSC) * kSuperB;
  static constexpr size_t kUpBytes = size_t(kUpPairs) * kUpPairB, kDnBytes = size_t(kDnPairs) * kDnPairB;
  static constexpr size_t kExpertBytes = kUpBytes + kDnBytes;
  static_assert(H % 256 == 0 && I % 128 == 0, "256-row prefill tiles of both matrices, whole 128-k groups");
};

// ---- PTX of the official fast-math ops -------------------------------------------------------------------------------
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
  float r;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float mul_ftz(float a, float b) {
  float r;
  asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float rcp_approx_ftz(float a) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

// ---- operands --------------------------------------------------------------------------------------------------------
// a word of 4 interleaved code bytes → the e4m3 bytes of q · 2^-9 of one row (HI: the high nibbles, row g + 8):
// q ≥ 0 (u ≥ 8): u − 8 = u ^ 8; q < 0: 0x80 | (8 − u) = (u ^ 15) + 0x79 — sign << 7 | |q| (|q| = 8: 0x88, the first
// normal 2^-6). Per byte, no carries: t − n ∈ {0, 7}, the sum ≤ 0x88.
template <bool HI>
__device__ __forceinline__ uint32_t i4e4(uint32_t w) {
  if constexpr (HI) w >>= 4;
  const uint32_t t = ~w & 0x08080808u;           // 8 where q < 0
  const uint32_t n = t >> 3;                     // 1 where q < 0
  const uint32_t m = (t - n) + 0x08080808u;      // 15 where q < 0, else 8
  return ((w & 0x0F0F0F0Fu) ^ m) + n * 0x79u;
}
struct AFrag {
  uint32_t a[4];
};
// tile T's A operand of k32 block gi (0 / 1) of a lane's 16-B code piece {block 0: x0, x1; block 1: x0, x1}
__device__ __forceinline__ AFrag a_frag(const uint4& c, int gi) {
  const uint32_t x0 = gi ? c.z : c.x, x1 = gi ? c.w : c.y;
  return AFrag{{i4e4<false>(x0), i4e4<true>(x0), i4e4<false>(x1), i4e4<true>(x1)}};
}
// d += A · B: m16n8k32 e4m3 × e4m3, fp32 (Humming's instruction for this layer: config/mma.py:338-342)
__device__ __forceinline__ void mma(float d[4], const AFrag& A, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(A.a[0]), "r"(A.a[1]), "r"(A.a[2]), "r"(A.a[3]), "r"(b0), "r"(b1));
}
// a group's stage joins the running sum: rows g (d0, d1) and g + 8 (d2, d3) with their scales (512 · bs)
__device__ __forceinline__ void promote(float (&acc)[4], const float (&st)[4], float sg, float sg8) {
  acc[0] = fma_ftz(sg, st[0], acc[0]);
  acc[1] = fma_ftz(sg, st[1], acc[1]);
  acc[2] = fma_ftz(sg8, st[2], acc[2]);
  acc[3] = fma_ftz(sg8, st[3], acc[3]);
}
// the output rounding: bf16(acc · s_tok)
__device__ __forceinline__ float out_f32(float acc, float s) { return mul_ftz(acc, s); }
__device__ __forceinline__ bf16 out_bf16(float acc, float s) { return __float2bfloat16_rn(mul_ftz(acc, s)); }

// ---- activation quantization (per token, the official fast-math rule above) -----------------------------------------
__device__ __forceinline__ float tok_scale(float amax) {
  const float v = mul_ftz(amax, __uint_as_float(0x3B124925u));  // fl(1/448)
  float s;
  asm("max.ftz.f32 %0, %1, %2;" : "=f"(s) : "f"(v), "f"(1e-30f));
  return s;
}
__device__ __forceinline__ float tok_mult(float s) { return rcp_approx_ftz(s); }
// two values → two e4m3 bytes (x0 the low byte): cvt.rn.satfinite of x · m
__device__ __forceinline__ uint32_t tok_q2(float x0, float x1, float m) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(mul_ftz(x1, m)), "f"(mul_ftz(x0, m)));
  return r;
}
__device__ __forceinline__ float ld_f(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float ld_f(const float* p) { return *p; }
// rows x [M][ldx] (bf16 or fp32; the first K values, K % 8 == 0) → q [M][ldq] e4m3, s [M] fp32. A warp a row: amax over
// the row (fmax: exact in any order), then the row again for the codes. grid ⌈M / 4⌉, 128 threads.
template <class T>
__global__ void __launch_bounds__(128) k_act_tok(const T* __restrict__ x, int ldx, int M, int K, uint8_t* __restrict__ q,
                                                int ldq, float* __restrict__ s) {
  const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= M) return;
  const T* xr = x + size_t(r) * ldx;
  float amax = 0.f;
  for (int k = 2 * lane; k < K; k += 64) amax = fmaxf(amax, fmaxf(fabsf(ld_f(xr + k)), fabsf(ld_f(xr + k + 1))));
  amax = gk::warp_max(amax);
  const float sc = tok_scale(amax), m = tok_mult(sc);
  uint8_t* qr = q + size_t(r) * ldq;
  for (int k = 2 * lane; k < K; k += 64) {
    const uint32_t v = tok_q2(ld_f(xr + k), ld_f(xr + k + 1), m);
    *reinterpret_cast<uint16_t*>(qr + k) = uint16_t(v);
  }
  if (lane == 0) s[r] = sc;
}
template <class T>
inline void act_tok(const T* x, int ldx, int M, int K, uint8_t* q, int ldq, float* s, cudaStream_t st) {
  if (M > 0) k_act_tok<T><<<(M + 3) / 4, 128, 0, st>>>(x, ldx, M, K, q, ldq, s);
}

// ---- pack (device kernel): checkpoint bytes → pair super-chunks -------------------------------------------------------
// One matrix on this rank in the checkpoint's form: codes [rows][K/2] bytes (row stride ldw bytes), scales bf16 bits
// [rows][K/128] (row stride lds elements)
struct Src {
  const uint8_t* w = nullptr;
  const uint16_t* s = nullptr;
  long ldw = 0, lds = 0;
};
// a matrix of pairs: npairs pairs of nsc super-chunks; GU: gate/up (tile 0 = a rows 16p + r, tile 1 = b rows 16p + r),
// else rows 32p + 16T + r of a (down; a dense matrix)
struct PackJob {
  Src a, b;
  int npairs = 0, nsc = 0;
  bool gu = false;
  uint8_t* dst = nullptr;  // npairs · nsc · kSuperB bytes
};
__device__ __forceinline__ uint32_t code_at(const Src& m, int row, int k) {
  return (m.w[size_t(row) * m.ldw + (k >> 1)] >> (4 * (k & 1))) & 15u;
}
__device__ __forceinline__ void tile_row(const PackJob& j, int pair, int T, int r, const Src*& m, int& row) {
  if (j.gu) m = T ? &j.b : &j.a, row = 16 * pair + r;
  else m = &j.a, row = 32 * pair + 16 * T + r;
}
// grid: one thread per 16-B code piece (pair, super-chunk, w, lane) and per 8-B scale word (pair, super-chunk, g)
// static: internal linkage, so more than one translation unit of an engine can include this header (moe + dhead)
static __global__ void k_pack(PackJob j) {
  const long nc = long(j.npairs) * j.nsc * 128, ns = long(j.npairs) * j.nsc * 8;
  const long id = long(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= nc + ns) return;
  if (id < nc) {
    const int lane = int(id & 31), w = int((id >> 5) & 3);
    const long rest = id >> 7;
    const int sc = int(rest % j.nsc), pair = int(rest / j.nsc), g = lane >> 2, t = lane & 3, kk = w >> 1, T = w & 1;
    const Src* m;
    int r0, r8;
    tile_row(j, pair, T, g, m, r0);
    tile_row(j, pair, T, g + 8, m, r8);
    uint32_t v[4];
#pragma unroll
    for (int h = 0; h < 4; h++) {  // x0 / x1 of blocks 2kk, 2kk + 1
      const int kb = 128 * sc + 32 * (2 * kk + (h >> 1)) + 16 * (h & 1) + 4 * t;
      uint32_t x = 0;
#pragma unroll
      for (int b = 0; b < 4; b++) x |= (code_at(*m, r0, kb + b) | code_at(*m, r8, kb + b) << 4) << (8 * b);
      v[h] = x;
    }
    *reinterpret_cast<uint4*>(j.dst + (size_t(pair) * j.nsc + sc) * kSuperB + (w * 32 + lane) * 16) =
        make_uint4(v[0], v[1], v[2], v[3]);
  } else {
    const long y = id - nc;
    const int g = int(y & 7), sc = int((y >> 3) % j.nsc), pair = int((y >> 3) / j.nsc);
    uint16_t o[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {  // (T 0, g), (T 0, g + 8), (T 1, g), (T 1, g + 8)
      const Src* m;
      int row;
      tile_row(j, pair, i >> 1, g + 8 * (i & 1), m, row);
      const float f = __uint_as_float(uint32_t(m->s[size_t(row) * m->lds + sc]) << 16) * 512.f;  // exact
      o[i] = __bfloat16_as_ushort(__float2bfloat16_rn(f));
    }
    *reinterpret_cast<uint2*>(j.dst + (size_t(pair) * j.nsc + sc) * kSuperB + kCodeB + 8 * g) =
        make_uint2(o[0] | uint32_t(o[1]) << 16, o[2] | uint32_t(o[3]) << 16);
  }
}
inline void pack(const PackJob& j, cudaStream_t st) {
  const long n = long(j.npairs) * j.nsc * 136;
  if (n > 0) k_pack<<<unsigned((n + 255) / 256), 256, 0, st>>>(j);
}
// one expert of P: gate / up rows [I] × H/2 B (scales [I] × H/128), down [H] × I/2 (scales [H] × I/128) → dst
// (P::kExpertBytes: gate/up pairs, then down pairs)
template <class P>
inline void pack_expert(const Src& gate, const Src& up, const Src& down, uint8_t* dst, cudaStream_t st) {
  PackJob u;
  u.a = gate, u.b = up, u.npairs = P::kUpPairs, u.nsc = P::kUpSC, u.gu = true, u.dst = dst;
  pack(u, st);
  PackJob d;
  d.a = down, d.npairs = P::kDnPairs, d.nsc = P::kDnSC, d.dst = dst + P::kUpBytes;
  pack(d, st);
}

// ---- the decode chain -------------------------------------------------------------------------------------------------
struct Sc {
  uint4 w[4];
  uint2 s;
};
__device__ __forceinline__ uint4 ld_stream16(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ld_stream8(const void* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
// a super-chunk: four 512-B code requests, one 64-B scale request
__device__ __forceinline__ void sc_load(Sc& d, const uint8_t* p, int lane) {
#pragma unroll
  for (int w = 0; w < 4; w++) d.w[w] = ld_stream16(p + w * 512 + lane * 16);
  d.s = ld_stream8(p + kCodeB + 8 * (lane >> 2));
}
// a super-chunk's B operands from the lane's token row (e4m3, row g of the n8 tile; nullptr: zeros)
struct BRow {
  uint32_t b[4][2];
};
__device__ __forceinline__ void ldb(BRow& d, const uint8_t* row, int sc, int t) {
#pragma unroll
  for (int j = 0; j < 4; j++) {
    d.b[j][0] = row ? __ldg(reinterpret_cast<const uint32_t*>(row + 128 * sc + 32 * j + 4 * t)) : 0u;
    d.b[j][1] = row ? __ldg(reinterpret_cast<const uint32_t*>(row + 128 * sc + 32 * j + 16 + 4 * t)) : 0u;
  }
}
// one super-chunk (one 128-k group) of a pair against one n8 tile: per tile the 4 k32 MMAs in ascending k into a stage
// from 0, then acc = fma(512 · bs, stage, acc) per D row
__device__ __forceinline__ void sc_mma(const Sc& c, const BRow& b, float (&acc)[2][4]) {
  float st[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int kk = j >> 1, gi = j & 1;
#pragma unroll
    for (int T = 0; T < 2; T++) mma(st[T], a_frag(c.w[2 * kk + T], gi), b.b[j][0], b.b[j][1]);
  }
  promote(acc[0], st[0], gk::bf16_lo(c.s.x), gk::bf16_hi(c.s.x));
  promote(acc[1], st[1], gk::bf16_lo(c.s.y), gk::bf16_hi(c.s.y));
}
// stream nsc super-chunks of the pair at W (two in flight) against one n8 token tile (row: the lane's token row g)
__device__ __forceinline__ void pair_chain(const uint8_t* W, int nsc, const uint8_t* row, int lane, float (&acc)[2][4]) {
  const int t = lane & 3;
  Sc c0, c1;
  BRow b0, b1;
  sc_load(c0, W, lane);
  ldb(b0, row, 0, t);
  if (nsc > 1) {
    sc_load(c1, W + kSuperB, lane);
    ldb(b1, row, 1, t);
  }
#pragma unroll 1
  for (int sc = 0; sc < nsc; sc += 2) {
    sc_mma(c0, b0, acc);
    if (sc + 2 < nsc) {
      sc_load(c0, W + size_t(sc + 2) * kSuperB, lane);
      ldb(b0, row, sc + 2, t);
    }
    if (sc + 1 < nsc) {
      sc_mma(c1, b1, acc);
      if (sc + 3 < nsc) {
        sc_load(c1, W + size_t(sc + 3) * kSuperB, lane);
        ldb(b1, row, sc + 3, t);
      }
    }
  }
}

// ---- the expert calls --------------------------------------------------------------------------------------------------
// A call's routed rows, grouped by expert (the engine's plan): slot s = expert e[s], its rows the pairs off[s] … off[s] +
// cnt[s] − 1. prow[p]: the activation row of pair p (gate/up: the token's quantized row; down reads h by pair).
struct Plan {
  const int *e = nullptr, *off = nullptr, *cnt = nullptr, *prow = nullptr;
};
// An activation: e4m3 rows [*][ld] and their token scales
struct ActRows {
  const uint8_t* q = nullptr;
  const float* s = nullptr;
  int ld = 0;
};
// output feature of (pair, tile T, row r): gate/up — gate rows 16p + r at column 16p + r, up rows at I + 16p + r (the
// w13 output gate ‖ up); down / dense — row 32p + 16T + r
template <bool GU>
__device__ __forceinline__ int out_col(int pair, int T, int r, int I) {
  return GU ? (T ? I : 0) + 16 * pair + r : 32 * pair + 16 * T + r;
}
// decode / mid: grid (npairs / 4, slots), 128 threads; warp w: pair 4·blockIdx.x + w of slot blockIdx.y, every n8 tile
// of its rows (the chain once a tile). GU: gate/up (x = the gathered token rows), else down (x = h by pair). y bf16
// [pair][ldy] at out_col.
template <class P, bool GU>
__global__ void __launch_bounds__(128) k_dec(const uint8_t* __restrict__ experts, Plan pl, ActRows x, bf16* __restrict__ y,
                                             int ldy) {
  const int lane = threadIdx.x & 31, pair = blockIdx.x * 4 + (threadIdx.x >> 5), slot = blockIdx.y;
  const int npairs = GU ? P::kUpPairs : P::kDnPairs, nsc = GU ? P::kUpSC : P::kDnSC;
  if (pair >= npairs) return;
  const int e = pl.e[slot], off = pl.off[slot], cnt = pl.cnt[slot], g = lane >> 2, t = lane & 3;
  const uint8_t* W = experts + size_t(e) * P::kExpertBytes + (GU ? 0 : P::kUpBytes) +
                     size_t(pair) * (GU ? P::kUpPairB : P::kDnPairB);
  for (int n0 = 0; n0 < cnt; n0 += 8) {
    const int r = n0 + g;
    const uint8_t* row = nullptr;
    if (r < cnt) row = x.q + size_t(GU ? pl.prow[off + r] : off + r) * x.ld;
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    pair_chain(W, nsc, row, lane, acc);
#pragma unroll
    for (int c = 0; c < 2; c++) {
      const int rr = n0 + 2 * t + c;
      if (rr >= cnt) continue;
      const int p = off + rr;
      const float s = x.s[GU ? pl.prow[p] : p];
      bf16* yr = y + size_t(p) * ldy;
#pragma unroll
      for (int T = 0; T < 2; T++) {
        yr[out_col<GU>(pair, T, g, P::kI)] = out_bf16(acc[T][c], s);
        yr[out_col<GU>(pair, T, g + 8, P::kI)] = out_bf16(acc[T][2 + c], s);
      }
    }
  }
}

// ---- prefill tiles -----------------------------------------------------------------------------------------------------
namespace pf {
constexpr int kRows = 256, kPairs = 8, kTok = 64, kST = 3;  // weight rows, pairs, token rows a tile; stages
constexpr int kWB = kPairs * kSuperB;                        // 16,896: a stage's weights (8 pairs × one group)
constexpr int kXS = 144;                                     // token row stride in a stage (128 B + 16: conflict-free)
constexpr int kXB = kTok * kXS;                              // 9,216
constexpr int kStageB = kWB + kXB;                           // 26,112
constexpr int kYS = 2 * kRows + 16;                          // staged output row stride (bytes)
constexpr int kSmem = kST * kStageB + kTok * 8 + kTok * 4;   // stages + the tile's row pointers and token scales
static_assert(kTok * kYS <= kST * kStageB, "the output stage fits in the pipeline stages");

__device__ __forceinline__ uint4 lds16(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint32_t lds4(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// One tile's chains: weight pairs wbase + q · pairB (q < npv ≤ 8: the rest zero-filled), ng groups, against the 64 token
// rows rows[r] (nullptr: zeros) in shared memory; into acc of warp (rq, th): tiles 4rq … 4rq + 3 (pairs 2rq, 2rq + 1, T
// 0 / 1) × token n8 tiles 4th … 4th + 3. Per (tile, n8) the decode chain's operands and order. On return every stage
// read is done (cp_wait<0> + barrier): the stages are free for the output.
__device__ __forceinline__ void tile_mma(uint8_t* smem, const uint8_t* __restrict__ wbase, size_t pairB, int npv,
                                         const uint8_t* const* rows, int ng, float (&acc)[4][4][4]) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rq = warp & 3, th = warp >> 2, g = lane >> 2, t = lane & 3;
  auto load = [&](int stg, int grp) {
    uint8_t* S = smem + stg * kStageB;
    for (int c = tid; c < kPairs * (kSuperB / 16); c += 256) {
      const int q = c / (kSuperB / 16), o = c % (kSuperB / 16);
      gk::cp16(S + q * kSuperB + 16 * o, wbase + size_t(q < npv ? q : 0) * pairB + size_t(grp) * kSuperB + 16 * o, q < npv);
    }
    for (int c = tid; c < kTok * 8; c += 256) {
      const int r = c >> 3, o = c & 7;
      const uint8_t* p = rows[r];
      gk::cp16(S + kWB + r * kXS + 16 * o, p ? p + 128 * grp + 16 * o : wbase, p != nullptr);
    }
  };
#pragma unroll
  for (int s = 0; s < kST - 1; s++) {
    if (s < ng) load(s, s);
    gk::cp_commit();
  }
#pragma unroll 1
  for (int grp = 0; grp < ng; grp++) {
    gk::cp_wait<kST - 2>();
    __syncthreads();
    if (grp + kST - 1 < ng) load((grp + kST - 1) % kST, grp + kST - 1);
    gk::cp_commit();
    const uint8_t* S = smem + (grp % kST) * kStageB;
    const uint8_t* W0 = S + (2 * rq) * kSuperB;
    const uint8_t* W1 = W0 + kSuperB;
    const uint8_t* X = S + kWB + (32 * th + g) * kXS + 4 * t;
    float st[4][4][4];
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
      for (int n = 0; n < 4; n++) st[a][n][0] = st[a][n][1] = st[a][n][2] = st[a][n][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const uint4 c[4] = {lds16(W0 + (2 * kk) * 512 + lane * 16), lds16(W0 + (2 * kk + 1) * 512 + lane * 16),
                          lds16(W1 + (2 * kk) * 512 + lane * 16), lds16(W1 + (2 * kk + 1) * 512 + lane * 16)};
#pragma unroll
      for (int gi = 0; gi < 2; gi++) {
        const int j = 2 * kk + gi;
        uint32_t b[4][2];
#pragma unroll
        for (int n = 0; n < 4; n++) {
          b[n][0] = lds4(X + 8 * n * kXS + 32 * j);
          b[n][1] = lds4(X + 8 * n * kXS + 32 * j + 16);
        }
#pragma unroll
        for (int a = 0; a < 4; a++) {
          const AFrag A = a_frag(c[a], gi);
#pragma unroll
          for (int n = 0; n < 4; n++) mma(st[a][n], A, b[n][0], b[n][1]);
        }
      }
    }
    const uint2 s0 = *reinterpret_cast<const uint2*>(W0 + kCodeB + 8 * g);
    const uint2 s1 = *reinterpret_cast<const uint2*>(W1 + kCodeB + 8 * g);
    const float sg[4][2] = {{gk::bf16_lo(s0.x), gk::bf16_hi(s0.x)}, {gk::bf16_lo(s0.y), gk::bf16_hi(s0.y)},
                            {gk::bf16_lo(s1.x), gk::bf16_hi(s1.x)}, {gk::bf16_lo(s1.y), gk::bf16_hi(s1.y)}};
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
      for (int n = 0; n < 4; n++) promote(acc[a][n], st[a][n], sg[a][0], sg[a][1]);
  }
  gk::cp_wait<0>();
  __syncthreads();
}
// the outputs of a tile → shared memory [64 token rows][256 local features] bf16 (local feature 32·q + 16T + r of pair
// q), y = bf16(acc · s_tok); the caller stores the rows
__device__ __forceinline__ void tile_out(uint8_t* smem, const float* ss, const float (&acc)[4][4][4]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, rq = warp & 3, th = warp >> 2, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int a = 0; a < 4; a++) {
    const int f = 32 * (2 * rq + (a >> 1)) + 16 * (a & 1) + g;
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int tok = 32 * th + 8 * n + 2 * t + c;
        bf16* yr = reinterpret_cast<bf16*>(smem + tok * kYS);
        yr[f] = out_bf16(acc[a][n][c], ss[tok]);
        yr[f + 8] = out_bf16(acc[a][n][2 + c], ss[tok]);
      }
  }
}

// Prefill tile list (the engine's plan): tile i = slot ts[i], its pairs from tp[i] (64 a tile, the last of a slot partial)
struct Tiles {
  const int *slot = nullptr, *p0 = nullptr;
};
// expert prefill: grid (rows / 256, tiles), 256 threads, kSmem bytes. GU: gate/up (x gathered by prow), else down (x =
// h by pair). y bf16 [pair][ldy] at out_col (gate/up: the tile's gate block and up block, 128 columns each).
template <class P, bool GU>
__global__ void __launch_bounds__(256, 1) k_pf(const uint8_t* __restrict__ experts, Plan pl, Tiles tl, ActRows x,
                                               bf16* __restrict__ y, int ldy) {
  extern __shared__ __align__(16) uint8_t smem[];
  const uint8_t** rows = reinterpret_cast<const uint8_t**>(smem + kST * kStageB);
  float* ss = reinterpret_cast<float*>(smem + kST * kStageB + kTok * 8);
  const int slot = tl.slot[blockIdx.y], p0 = tl.p0[blockIdx.y], by = blockIdx.x;
  const int e = pl.e[slot], off = pl.off[slot], nr = min(kTok, off + pl.cnt[slot] - p0);
  for (int r = threadIdx.x; r < kTok; r += 256) {
    const int src = r < nr ? (GU ? pl.prow[p0 + r] : p0 + r) : 0;
    rows[r] = r < nr ? x.q + size_t(src) * x.ld : nullptr;
    ss[r] = r < nr ? x.s[src] : 0.f;
  }
  __syncthreads();
  const size_t pairB = GU ? P::kUpPairB : P::kDnPairB;
  const uint8_t* wbase = experts + size_t(e) * P::kExpertBytes + (GU ? 0 : P::kUpBytes) + size_t(by) * kPairs * pairB;
  float acc[4][4][4];
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int n = 0; n < 4; n++) acc[a][n][0] = acc[a][n][1] = acc[a][n][2] = acc[a][n][3] = 0.f;
  tile_mma(smem, wbase, pairB, kPairs, rows, GU ? P::kUpSC : P::kDnSC, acc);
  tile_out(smem, ss, acc);
  __syncthreads();
  // store: a token row's 256 local features = 512 B (gate/up: gate 128 ‖ up 128 of the local order 32q + 16T + r)
  for (int c = threadIdx.x; c < nr * 32; c += 256) {
    const int r = c >> 5, o = c & 31;  // 16-B piece o: local features 8o … 8o + 7
    const uint4 v = *reinterpret_cast<const uint4*>(smem + r * kYS + 16 * o);
    if constexpr (GU) {
      // local f = 32q + 16T + rr → column (T ? I : 0) + 16 · (8by + q) + rr: piece o covers q = o >> 2, T = (o >> 1) & 1
      const int q = o >> 2, T = (o >> 1) & 1, rr = 8 * (o & 1);
      *reinterpret_cast<uint4*>(y + size_t(p0 + r) * ldy + (T ? P::kI : 0) + 16 * (kPairs * by + q) + rr) = v;
    } else {
      *reinterpret_cast<uint4*>(y + size_t(p0 + r) * ldy + kRows * by + 8 * o) = v;
    }
  }
}
}  // namespace pf

// ---- reference chain from the row-major checkpoint layout (tests; one warp a (16-row tile, 8-token tile)) -------------
// codes w [N][K/2] (offset binary, low nibble = even k), scales s bf16 bits [N][K/128] (as stored: ·512 here), rows aq
// [R][K] e4m3 with token scales as [R] → y fp32 [R][N] = fl(acc · s_tok) (the caller rounds to bf16). The arithmetic
// alone (no packed layout, no pair grid): the operands built from the stored codes, the same instruction and order.
static __global__ void k_ref(const uint8_t* __restrict__ aq, const float* __restrict__ as, int R, const uint8_t* __restrict__ w,
                      const uint16_t* __restrict__ s, int N, int K, float* __restrict__ y) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, tile = blockIdx.x, r0 = blockIdx.y * 8;
  const int tok = r0 + g, K2 = K / 2, KG = K / 128;
  const bool live = tok < R;
  const uint8_t* xr = aq + size_t(live ? tok : 0) * K;
  const int ra = 16 * tile + g, rb = ra + 8;
  auto word = [&](int k0) {  // x0-form word of rows ra / rb at k0 … k0 + 3
    uint32_t x = 0;
    for (int b = 0; b < 4; b++) {
      const int k = k0 + b;
      const uint32_t ca = (w[size_t(ra) * K2 + k / 2] >> (4 * (k & 1))) & 15u;
      const uint32_t cb = (w[size_t(rb) * K2 + k / 2] >> (4 * (k & 1))) & 15u;
      x |= (ca | cb << 4) << (8 * b);
    }
    return x;
  };
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int gp = 0; gp < KG; gp++) {
    float st[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < 4; j++) {
      const int kb = 128 * gp + 32 * j;
      const uint32_t x0 = word(kb + 4 * t), x1 = word(kb + 16 + 4 * t);
      const AFrag A{{i4e4<false>(x0), i4e4<true>(x0), i4e4<false>(x1), i4e4<true>(x1)}};
      const uint32_t b0 = live ? *reinterpret_cast<const uint32_t*>(xr + kb + 4 * t) : 0u;
      const uint32_t b1 = live ? *reinterpret_cast<const uint32_t*>(xr + kb + 16 + 4 * t) : 0u;
      mma(st, A, b0, b1);
    }
    const float sa = __uint_as_float(uint32_t(s[size_t(ra) * KG + gp]) << 16) * 512.f;
    const float sb = __uint_as_float(uint32_t(s[size_t(rb) * KG + gp]) << 16) * 512.f;
    promote(acc, st, sa, sb);
  }
#pragma unroll
  for (int c = 0; c < 2; c++) {
    const int col = r0 + 2 * t + c;
    if (col >= R) continue;
    y[size_t(col) * N + ra] = out_f32(acc[c], as[col]);
    y[size_t(col) * N + rb] = out_f32(acc[2 + c], as[col]);
  }
}
// launch: grid (N / 16, ⌈R / 8⌉), 32 threads

}  // namespace PLUS_NS::expert::int4a8
