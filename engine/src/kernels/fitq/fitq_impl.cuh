// fitq_impl.cuh — FITQ 2.0 dense linear library (contract: fitq_dense.h). Header only: a model's kernels/fitq/fitq.cu
// includes this once and defines fitq_model(). The format: kernels/expert/fmt_fitq.cuh (+ fitq_codec.h); the rotation,
// butterflies and MMA wrappers are fmt_exl3.cuh's (the EXL3 library's own files are not touched).
//
// Kernels (one rule of sums for all: fitq_dense.h — per 128-block a chain from +0, per K1024 split their sum from +0,
// the splits' sum from +0; so every kernel gives a row the same bits):
//   rot_k    xh [M, in] fp16 = rot128(x, σ_in) — the prefill GEMM's A16 operand (a warp per row block)
//   quant_k  A8 operand: per row the rotation in registers (rot128's fp16 values), then a [M, in] int8, s [M][in/128],
//            S [M] (b12x's chain + butterfly order) — every A8 call's first launch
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
//            launch of each); see its section
//   gemm8w_k the A8 prefill GEMM: gemm_k's tile and chains, warp-specialized (a producer warpgroup stages a ring of 3
//            blocks on mbarriers, the 8 consumer warps decode / multiply / scale without a CTA barrier in the loop)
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
};

// the epilogue of one row's 128 columns (lane: 4 of them at col)
__device__ __forceinline__ void epi(const Args& a, float (&v)[4], int lane, int row, int col) {
  if (a.c8 != 0.f) {
    const float S = a.S8[row];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmaf_rn(-a.c8, S, v[j]);
  }
  const size_t at = size_t(row) * a.ldy + col;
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
template <class XT>
__global__ void __launch_bounds__(128) quant_k(const XT* x, int ldx, const half* sin, int in, int M, int8_t* a8,
                                               float* s8, float* S8) {
  pdl_wait();
  __shared__ float ch[32];
  const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nkb = in / 128;
  float chain = 0.f;  // chain j = lane (warp w keeps j ≡ w mod 4)
  for (int kb = warp; kb < nkb; kb += 4) {
    uint32_t h[2];
    exl3::rot128(x + size_t(row) * ldx, sin, kb * 128, lane, h);
    const float2 p = __half22float2(*reinterpret_cast<const half2*>(&h[0]));
    const float2 q = __half22float2(*reinterpret_cast<const half2*>(&h[1]));
    const float v[4] = {p.x, p.y, q.x, q.y};
    float s;
    int sa;
    const uint32_t b = quant8(v, s, sa);
    *reinterpret_cast<uint32_t*>(a8 + size_t(row) * in + kb * 128 + 4 * lane) = b;
    if (lane == 0) s8[size_t(row) * nkb + kb] = s;
    if (lane == (kb & 31)) chain = __fmaf_rn(s, float(sa), chain);
  }
  if ((lane & 3) == warp) ch[lane] = chain;
  __syncthreads();
  if (warp == 0) {
    float v = ch[lane];
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) v = __fadd_rn(v, __shfl_xor_sync(~0u, v, m));
    if (lane == 0) S8[row] = v;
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
  const uint32_t* tp = a.t + size_t(nb * 8 + warp) * tw<CODE>();
  const FLane<CODE> L(A8 ? lane : a16_step(lane));
  float* sS = reinterpret_cast<float*>(sm + 64 * 32);
  float v0[4] = {0.f, 0.f, 0.f, 0.f}, v1[4] = {0.f, 0.f, 0.f, 0.f};  // Σ splits (n8 blocks 0 / 1)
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
      const int wpr = nt * 4;  // operand words a row in the split (16 bytes a k tile)
      for (int u = threadIdx.x; u < kDecRows * wpr; u += kThreads) {
        const int r = u / wpr, w = u % wpr, ks2 = w >> 3, o = w & 7;
        const uint32_t val =
            r < R ? reinterpret_cast<const uint32_t*>(a.a8 + size_t(m0 + r) * a.in + kt0 * 16)[w] : 0u;
        A[(ks2 * 32 + (r & 7) * 4 + (o & 3)) * 4 + (r >> 3) + 2 * (o >> 2)] = val;
      }
      for (int u = threadIdx.x; u < kDecRows * 8; u += kThreads) {
        const int r = u >> 3, b = u & 7;
        sS[u] = (r < R && b < nt / 8) ? a.s8[size_t(m0 + r) * (a.in / 128) + kt0 / 8 + b] : 0.f;
      }
    }
    __syncthreads();
    float T0[4] = {0.f, 0.f, 0.f, 0.f}, T1[4] = {0.f, 0.f, 0.f, 0.f};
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
#pragma unroll
    for (int j = 0; j < 4; ++j) v0[j] = __fadd_rn(v0[j], T0[j]), v1[j] = __fadd_rn(v1[j], T1[j]);
  }
  pdl_launch();
  const int c = nb * 128 + warp * 16 + 2 * t4;
  if (!serial && a.S > 1) {  // this split's T straight from the fragments
    float* Z = a.z + (size_t(s0) * a.M + m0) * a.out + c;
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

// the splits' T (z [S][M][out]) summed in order from +0, then the epilogue — a warp a row's 128 columns
__global__ void __launch_bounds__(128) fin_k(Args a) {
  pdl_wait();
  const int row = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, col = blockIdx.x * 128 + 4 * lane;
  if (row >= a.M) return;
  const size_t at = size_t(row) * a.out + col, gs = size_t(a.M) * a.out;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < a.S; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(a.z + s * gs + at);
    v[0] = __fadd_rn(v[0], p.x), v[1] = __fadd_rn(v[1], p.y), v[2] = __fadd_rn(v[2], p.z), v[3] = __fadd_rn(v[3], p.w);
  }
  epi(a, v, lane, row, col);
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
  const int ncb = a.out / 128, nrb = cdiv(a.M, kGemmRows), per = kGemmGroup * ncb;
  const int grp = int(blockIdx.x) / per, rb0 = grp * kGemmGroup, gs = min(kGemmGroup, nrb - rb0);
  const int wi = int(blockIdx.x) % per, nb = wi / gs, m0 = (rb0 + wi % gs) * kGemmRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nkb = a.in / 128;
  const size_t ks = size_t(a.out / 16) * W;       // words of a k tile (all column tiles)
  const uint32_t* tb = a.t + size_t(nb) * 8 * W;  // the column block's 8 tiles of k tile 0 (contiguous)
  const uint8_t* src = A8 ? reinterpret_cast<const uint8_t*>(a.a8) : reinterpret_cast<const uint8_t*>(a.xh);
  const size_t ldb = size_t(a.in) * (A8 ? 1 : 2);  // operand row bytes
  auto words = [&](int kb, int sl) {                // block kb's 8 k tiles × 8 column tiles (8 · W words a k tile)
    uint32_t* sw = reinterpret_cast<uint32_t*>(smb + sl * Ly::STAGE + Ly::A_ST);
    for (int u = threadIdx.x; u < 16 * W; u += kThreads) {
      const int kk = u / (2 * W), p = u % (2 * W);
      cp16(sw + kk * 8 * W + p * 4, tb + size_t(kb * 8 + kk) * ks + p * 4, true);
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
  static constexpr int PA = 4, MB = PF <= 8 && MT == 1 ? 3 : 2;
};
template <int CODE, int PF>
__global__ void __launch_bounds__(kThreads, (Cfg<PF, 1>::MB)) gemm_n(GArgsN an) {
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW, W = Code<CODE>::W, PA = Cfg<PF, 1>::PA;
  constexpr uint32_t RB = 8 * W * 4;  // bytes of a column block's k row: 8 tiles
  static_assert(PF % 8 == 0 && PF % PA == 0, "whole blocks a turn, the A ring aligned");
  const int bx = int(blockIdx.x);
  GArgs a = an.g[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.g[j], base = an.c0[j];
  pdl_launch();  // (P380's entry: the next kernel may become resident once every CTA here has started — the next op's
                 // weights requested under this grid's last wave; it reads what this grid writes after its own wait)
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
}

// gemm_n over MT row tiles a CTA (17 … 32 rows: MT 2) — the same chain a row; gemm_n (one row tile) stays as measured
template <int CODE, int PF, int MT>
__global__ void __launch_bounds__(kThreads, (Cfg<PF, MT>::MB)) gemm_n2(GArgsN an) {
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW, W = Code<CODE>::W, PA = Cfg<PF, MT>::PA;
  constexpr uint32_t RB = 8 * W * 4;  // bytes of a column block's k row: 8 tiles
  static_assert(PF % 8 == 0 && PF % PA == 0, "whole blocks a turn, the A ring aligned");
  const int bx = int(blockIdx.x);
  GArgs a = an.g[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.g[j], base = an.c0[j];
  pdl_launch();  // (P380's entry: the next kernel may become resident once every CTA here has started — the next op's
                 // weights requested under this grid's last wave; it reads what this grid writes after its own wait)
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
  const size_t at = size_t(row) * a.out + col, gs = size_t(a.M) * a.out;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < a.S; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(a.z + s * gs + at);
    v[0] = __fadd_rn(v[0], p.x), v[1] = __fadd_rn(v[1], p.y), v[2] = __fadd_rn(v[2], p.z), v[3] = __fadd_rn(v[3], p.w);
  }
  epi(a, v, lane, row, col);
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
template <int CODE, class XT, int PF>
__global__ void __launch_bounds__(kThreads, 3) fk_k(FArgsN an) {
  using FT = FTile<CODE>;
  constexpr int VW = FT::VW, W = Code<CODE>::W;
  constexpr uint32_t RB = 8 * W * 4;
  static_assert(PF % 8 == 0, "whole blocks a turn");
  extern __shared__ uint4 smA[];  // the split's A fragments [nt][32 lanes] (≤ 32 KB)
  __shared__ int last;
  const int bx = int(blockIdx.x);
  Args a = an.a[0];
  int* cnt = an.cnt[0];
  int base = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) a = an.a[j], cnt = an.cnt[j], base = an.c0[j];
  pdl_launch();  // (as gemm_n: the next op's weights requested under this grid's last wave)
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
  if (!last) return;
  __threadfence();  // the column block's other splits' T are visible
  const size_t gs = size_t(a.M) * a.out;
  for (int r = warp; r < a.M; r += kWarps) {  // fin_k's sum from +0 over the splits in order, then the epilogue
    const size_t at = size_t(r) * a.out + nb * 128 + 4 * lane;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < a.S; ++q) {
      const float4 p = __ldcg(reinterpret_cast<const float4*>(a.z + q * gs + at));
      v[0] = __fadd_rn(v[0], p.x), v[1] = __fadd_rn(v[1], p.y), v[2] = __fadd_rn(v[2], p.z), v[3] = __fadd_rn(v[3], p.w);
    }
    epi(a, v, lane, r, nb * 128 + 4 * lane);
  }
  if (threadIdx.x == 0) cnt[nb] = 0;  // (the next call of this ws: every count from 0)
}

// the counters: a library buffer (zeroed once at init), kCntPer ints a workspace — each workspace pointer its slot
// (ring of kSlots; one workspace a concurrent stream, as the calls require)
constexpr int kSlots = 64, kCntPer = kMaxN * 128;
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
bool takes(const FitqLin& w, int M) { return M >= 1 && M <= kMaxRows && w.out <= 16384; }
int sms() {
  static const int n = [] {
    int d = 0, v = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  return n;
}
int g_pf = 0;  // tests: 0 the rule (8), 8 / 16 forced
int split_ctas(const FitqLin& w) { return (w.out / 128) * nsplit(w.in); }
// split grids of at least two waves of 3 CTAs an SM (Flash TP2: the GDP input's four 720, DSA q | k | v 408, dsa.wo 352,
// dense w1 528 / w2 484; the smaller: shared w1 168 / w2 176, gdp.wo 88, moe.up 88, moe.down 72, indexer wq_b 48)
bool big(int sctas) { return sctas >= 2 * Cfg<8>::MB * sms(); }
size_t xf_bytes(const FitqLin& w, int M) { return size_t(w.in / 16) * cdiv(std::min(M, kMaxRows), kRows) * 32 * 16; }
size_t ws_bytes(const FitqLin& w, int M) {  // A fragments, then the splits' T
  M = std::min(M, kMaxRows);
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
    a.omode = c[i].omode, a.rot = w.rot_out > 1, a.y = c[i].y, a.z = zs[i];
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
    if (mt == 2) launch(gemm_n2<Cd, 8, 2>, dim3(ctas), dim3(kThreads), 0, st, g);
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
    p += (ws_bytes(w, M) + 255) / 256 * 256;
    f.cnt[i] = cn + i * 128;
    f.c0[i] = ctas, ctas += split_ctas(w), ntmax = std::max(ntmax, std::min(64, w.in / 16));
  }
  f.c0[n] = ctas, f.n = n, f.pfa = g_pfa;
  const size_t sm = size_t(ntmax) * 32 * 16;
  by_code(code, [&](auto cc) {
    constexpr int Cd = decltype(cc)::value;
    if (g_pf == 16) launch(fk_k<Cd, XT, 16>, dim3(ctas), dim3(kThreads), sm, st, f);
    else launch(fk_k<Cd, XT, 8>, dim3(ctas), dim3(kThreads), sm, st, f);
  });
}
// the form a call takes (shape and M only; every form the same bits): fitq_linear_n groups and split grids of ≥ 2
// waves the three-kernel form; the smaller calls the fused one at ≤ 4 rows (a few rot128 a CTA, no rotation or finish
// launch), above 4 rows the three-kernel form (one rotation a row, not one a CTA) unless the grid is under 64 CTAs (the
// indexer's wq_b: 48) — test_fitqd.py --dk-time r2u1 / r2u2 (results/runs/2026-12-24-fitq/fitqd)
bool fused(const FitqLin& w, int M) {
  const int sc = split_ctas(w);
  return !big(sc) && (M <= 4 || (sc < 64 && M <= kRows));
}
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
  const int ncb = a.out / 128, nrb = cdiv(a.M, kGemmRows), per = kGemmGroup * ncb;
  const int grp = int(blockIdx.x) / per, rb0 = grp * kGemmGroup, gs = min(kGemmGroup, nrb - rb0);
  const int wi = int(blockIdx.x) % per, nb = wi / gs, m0 = (rb0 + wi % gs) * kGemmRows;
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
    const size_t ks = size_t(a.out / 16) * W;
    const uint32_t* tb = a.t + size_t(nb) * 8 * W;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(a.a8);
    auto words = [&](int kb, int bb) {  // block kb's 8 k tiles × the column block's 8 tiles (8 · W words a k tile)
      uint32_t* sw = reinterpret_cast<uint32_t*>(smb + bb * Ly::STAGE + Ly::A_ST);
      for (int u = pt; u < 16 * W; u += NP) {
        const int kk = u / (2 * W), p = u % (2 * W);
        cp16(sw + kk * 8 * W + p * 4, tb + size_t(kb * 8 + kk) * ks + p * 4, true);
      }
    };
    auto rows = [&](int kb, int bb) {  // the rows' block kb (rows past M: zeros) and their block scales
      unsigned char* st = smb + bb * Ly::STAGE;
#pragma unroll
      for (int j = 0; j < kGemmRows * 8 / NP; ++j) {
        const int u = pt + j * NP, r = u >> 3, p = u & 7;
        const bool ok = m0 + r < a.M;
        cp16(st + r * 128 + ((p ^ (r & 7)) << 4), src + size_t(ok ? m0 + r : 0) * a.in + size_t(kb) * 128 + p * 16, ok);
      }
      const bool ok = m0 + pt < a.M;
      cp4(st + Ly::A_ST + Ly::W_ST + pt * 4, ok ? static_cast<const void*>(a.s8 + size_t(m0 + pt) * nkb + kb) : a.s8, ok);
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
    if ((kb & 7) == 7 || kb + 1 == nkb) {  // a K1024 split ends: total += T, T = +0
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
  const int ncb = a.out / 128, nrb = cdiv(a.M, kGemmRows), per = kGemmGroup * ncb;
  const int grp = int(blockIdx.x) / per, rb0 = grp * kGemmGroup, gs = min(kGemmGroup, nrb - rb0);
  const int wi = int(blockIdx.x) % per, nb = wi / gs, m0 = (rb0 + wi % gs) * kGemmRows;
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
    const uint8_t* src = reinterpret_cast<const uint8_t*>(a.a8);
    pdl_wait();
    int b = 0;
    uint32_t ph = 0;
    for (int kb = 0; kb < nkb; ++kb) {
      if (kb >= ST) latent::mb_wait(&empty[b], ph);
      unsigned char* st = smb + b * STAGE;
#pragma unroll
      for (int j = 0; j < B_ST / 16 / NP; ++j) {
        const int u = pt + j * NP;
        cp16(st + A_ST + u * 16, bsrc + size_t(kb) * bstep + u * 16, true);
      }
#pragma unroll
      for (int j = 0; j < kGemmRows * 8 / NP; ++j) {
        const int u = pt + j * NP, r = u >> 3, p = u & 7;
        const bool ok = m0 + r < a.M;
        cp16(st + r * 128 + ((p ^ (r & 7)) << 4), src + size_t(ok ? m0 + r : 0) * a.in + size_t(kb) * 128 + p * 16, ok);
      }
      const bool ok = m0 + pt < a.M;
      w8::cp4(st + A_ST + B_ST + pt * 4, ok ? static_cast<const void*>(a.s8 + size_t(m0 + pt) * nkb + kb) : a.s8, ok);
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
    if ((kb & 7) == 7 || kb + 1 == nkb) {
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
  else qlog::fail("fitq", "code 0x%x", code);
}
void check(const FitqLin& w) {
  if (w.in % 128 || w.out % 128 || w.in <= 0 || w.out <= 0 || w.in > 16384 || !fitq_words(w.code) ||
      (w.rot_out != 128 && w.rot_out != 1) || !w.streams || !w.s_row || !w.sin || (w.rot_out > 1 && !w.sout))
    qlog::fail("fitq", "unsupported linear %d→%d code 0x%x rot_out %d", w.in, w.out, w.code, w.rot_out);
}
size_t al16(size_t b) { return (b + 15) & ~size_t(15); }
size_t op8_bytes(const FitqLin& w, int M) {  // the A8 operand: a, s, S
  return al16(size_t(M) * w.in) + al16(size_t(M) * (w.in / 128) * 4) + al16(size_t(M) * 4);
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
      opt((const void*)gemm8c_k, c8k::SMEM);
    };
    codes(std::integral_constant<int, 0x87>{}), codes(std::integral_constant<int, 0x8A>{});
    codes(std::integral_constant<int, 0x8C>{});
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
         const_cast<float*>(a.s8), const_cast<float*>(a.S8));
  return op8_bytes(w, M);
}
struct DCache {
  uint8_t* buf = nullptr;
  size_t cap = 0, next = 0;
  cudaStream_t s = nullptr;
  std::vector<std::pair<const uint32_t*, size_t>> ent;  // (the linear's streams, its offset)
};
DCache g_dc;
int g_cache_rows = kCacheRows;  // (tests: force 11 → every GEMM call)
// the linear's decoded fragments in the cache (decoded now when not there), or nullptr: no cache for this call
template <int C>
const uint4* dcache_get(const uint32_t* t, int in, int out, int M, cudaStream_t s) {
  const size_t need = size_t(in) * out;
  // the calls it measured faster on (unit-u11 / u12, the lanes' 4 calls: cold + 3 hits): K ≥ 3072 at M ≥ 2048 (the
  // GDP input 3.51 → 3.03, sh.w1 0.94 → 0.82, wk M 4096 3.53 → 3.12 ms); short K (gdp.wo 1280: 0.43 → 0.46) and the
  // 1024-row SP calls (moe.down: 0.21 → 0.21 mean) not
  const bool shape = g_force == 11 || (M >= g_cache_rows && in >= 3072);
  if (!g_dc.buf || s != g_dc.s || !shape || need > g_dc.cap ||
      (g_force != 0 && g_force != 2 && g_force != 11))
    return nullptr;
  for (const auto& e : g_dc.ent)
    if (e.first == t) return reinterpret_cast<const uint4*>(g_dc.buf + e.second);
  if (g_dc.next + need > g_dc.cap) g_dc.ent.clear(), g_dc.next = 0;  // (stream order keeps the old readers safe)
  const size_t off = g_dc.next;
  g_dc.ent.emplace_back(t, off), g_dc.next += (need + 255) & ~size_t(255);
  const int warps = (in / 128) * (out / 16);
  launch(dk8_k<C>, dim3(cdiv(warps, 8)), dim3(256), 0, s, t, out, in, reinterpret_cast<uint4*>(g_dc.buf + off));
  return reinterpret_cast<const uint4*>(g_dc.buf + off);
}
// the prefill GEMM of one linear on its prepared operand (A16: a.xh; A8: a.a8 / s8 / S8)
template <int C>
void gemm(const Args& a, bool a8, cudaStream_t s) {
  const dim3 grid(cdiv(a.M, kGemmRows) * (a.out / 128));
  constexpr int S16 = GLay<C, false>::SMEM, S8 = GLay<C, true>::SMEM;
  if (a8) {
    if (g_force == 7) launch(gemm_k<C, true>, grid, dim3(kThreads), S8, s, a);  // (tests: the A8 GEMM before fitqp)
    else if (g_force == 8) launch(gemm8w_k<C, 1>, grid, dim3(w8::NTH), w8::Lay<C>::SMEM, s, a);  // (tests: knockouts)
    else if (g_force == 9) launch(gemm8w_k<C, 2>, grid, dim3(w8::NTH), w8::Lay<C>::SMEM, s, a);
    else if (const uint4* bf = dcache_get<C>(a.t, a.in, a.out, a.M, s)) {  // the decode cache
      Args ac = a;
      ac.bf = bf;
      launch(gemm8c_k, grid, dim3(c8k::NTH), c8k::SMEM, s, ac);
    } else launch(gemm8w_k<C>, grid, dim3(w8::NTH), w8::Lay<C>::SMEM, s, a);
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
         void* ws) {
  check(w);
  if (kind < 0 || kind > 4) qlog::fail("fitq", "step kind %d", kind);
  if (M <= 0) return;
  if (!ldy) ldy = w.out;
  if (ldy < w.out || ldy % 4) qlog::fail("fitq", "ldy %d for %d outputs", ldy, w.out);
  init_once();
  const bool a8 = a8_for(kind);
  if (a8 && !ws) qlog::fail("fitq", "A8 needs a workspace");
  Args a = args_of(w, M, ldx, y, ldy, omode, x);
  // P1401 fitq_dk: the three-kernel or the fused form by fdk::fused (forced: 6 the three-kernel, 15 the fused form)
  if (!a8 && ws && fdk::takes(w, M) && (g_force == 6 || g_force == 15 || (g_force == 0 && fitq_model().dk))) {
    const fdk::Mem c{&w, x, ldx, y, ldy, omode};
    if (M <= fdk::kRows && (g_force == 15 || (g_force == 0 && fdk::fused(w, M)))) fdk::run_fk<XT>(&c, 1, M, s, ws);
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
      a.z = ws && a.S > 1 && M <= kDecMaxM && !serial ? reinterpret_cast<float*>(p) : nullptr;
      const int nbk = w.out / 128;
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
bool pf_n(const FitqCall* c, int n, int M, cudaStream_t s, void* ws) {
  if (!ws || n < 2 || n > 4 || M <= kDecMaxM || (g_force != 0 && g_force != 2 && g_force != 7 && g_force != 11))
    return false;
  for (int i = 0; i < n; ++i) {
    if (!c[i].w || !c[i].x || !c[i].y) return false;
    check(*c[i].w);
    if (c[i].x != c[0].x || c[i].ldx != c[0].ldx || c[i].w->in != c[0].w->in || c[i].w->sin != c[0].w->sin) return false;
    const int ldy = c[i].ldy ? c[i].ldy : c[i].w->out;
    if (ldy < c[i].w->out || ldy % 4) qlog::fail("fitq", "ldy %d for %d outputs", ldy, c[i].w->out);
  }
  init_once();
  const bool a8 = a8_for(1);
  const FitqLin& w0 = *c[0].w;
  Args op{};
  if (a8) op8(op, w0, c[0].x, M, c[0].ldx, ws, s);
  else {
    op.xh = static_cast<half*>(ws);
    launch(rot_k<bf16>, dim3(cdiv(w0.in / 128, 4), M), dim3(128), 0, s, c[0].x, c[0].ldx, w0.sin,
           const_cast<half*>(op.xh), w0.in, M);
  }
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    Args a = args_of(w, M, c[i].ldx, c[i].y, c[i].ldy ? c[i].ldy : w.out, kBF16, c[i].x);
    a.a8 = op.a8, a.s8 = op.s8, a.S8 = op.S8, a.xh = op.xh;
    by_code(w.code, [&](auto cc) {
      constexpr int C = decltype(cc)::value;
      if (a8) a.c8 = c8<C>();
      gemm<C>(a, a8, s);
    });
  }
  return true;
}

}  // namespace

int fitq_code(const char* n) {
  const std::string s(n ? n : "");
  return s == "fq3p5" ? kFitqFq3p5 : s == "fq5" ? kFitqFq5 : s == "fq6" ? kFitqFq6 : 0;
}
int fitq_words(int code) { return code == kFitqFq3p5 ? 28 : code == kFitqFq5 ? 40 : code == kFitqFq6 ? 48 : 0; }
float fitq_centre(int code) { return code == kFitqFq3p5 ? 21.0f : code == kFitqFq5 ? 114.5f : code == kFitqFq6 ? 120.0f : 0.f; }
void fitq_signs(const uint32_t* bits, int i0, int n, half* out) {
  for (int i = 0; i < n; ++i) {
    const int k = i0 + i;
    out[i] = __float2half(((bits[k >> 5] >> (k & 31)) & 1u) ? -1.0f : 1.0f);
  }
}

size_t fitq_ws_bytes(const FitqLin& w, int M) {
  if (M <= 0) return 0;
  return std::max({al16(size_t(M) * w.in * 2), op8_bytes(w, M) + part_bytes(w, M), fdk::ws_bytes(w, M)});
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
bool fitq_linear_n(const FitqCall* c, int n, int kind, int M, cudaStream_t s, void* ws) {
  if (kind == 1) return pf_n(c, n, M, s, ws);  // prompt chunks: one operand for members sharing x and σ_in (fitqp)
  const FitqModel m = fitq_model();
  if (!m.dk || m.a8 || !ws || n < 1 || n > fdk::kMaxN || kind < 0 || kind > 4 || M <= 0) return false;
  fdk::Mem mc[fdk::kMaxN];
  for (int i = 0; i < n; ++i) {
    check(*c[i].w);
    if (c[i].w->code != c[0].w->code || !fdk::takes(*c[i].w, M)) return false;
    const int ldy = c[i].ldy ? c[i].ldy : c[i].w->out;
    if (ldy < c[i].w->out || ldy % 4) qlog::fail("fitq", "ldy %d for %d outputs", ldy, c[i].w->out);
    mc[i] = fdk::Mem{c[i].w, c[i].x, c[i].ldx, c[i].y, ldy, kBF16};
  }
  init_once();
  // ≤ 16 rows the fused form (engine 12-24 r3base: the three-kernel form +0.3 ms a 1-row verify, +0.6 at B4 — r2f's
  // form kept), above 16 rows (or force 6) the three-kernel one
  if (g_force != 6 && M <= fdk::kRows) fdk::run_fk<bf16>(mc, n, M, s, ws);
  else fdk::run_n<bf16>(mc, n, M, s, ws);
  return true;
}
size_t fitq_ws_bytes_n(const FitqLin* const* w, int n, int M) {
  size_t b = 0;
  for (int i = 0; i < n; ++i) b = std::max(b, fitq_ws_bytes(*w[i], M));
  return M > 0 && n <= fdk::kMaxN ? std::max(b, fdk::ws_bytes_n(w, n, M)) : b;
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
  quant_k<bf16><<<M, 128, 0, s>>>(x, ldx, w.sin, w.in, M, a, sc, S);
  CUDA_CHECK(cudaGetLastError());
}
void fitq_test_force(int kernel) { g_force = kernel; }
void fitq_test_dk(int pf, int pfa) { fdk::g_pf = pf, fdk::g_pfa = pfa < 0 ? 4 : pfa; }

}  // namespace PLUS_NS
