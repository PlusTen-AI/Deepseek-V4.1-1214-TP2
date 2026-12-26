// vit.cu — kernels/vision/vit.h (the math and the contracts there). The attention is GLM-5.3-Flash's k_attn with its
// shape constants (heads, the qkv / output row layout) as arguments and the head dimension HD a template constant (64:
// the same loads, MMAs and float operations in the same order, so its bits for GLM's shape are GLM's; 128: the same
// loop over twice the chunks / k-steps / output tiles; 96: 1.5 × 64's, in 128's shared-memory rows; 72: 80 dims a row
// with the last 8 zero-filled, in 128's rows — base kernel only, no turns form). NW, the warps a
// CTA (4: 64 query rows, the base; 8: 128, P2934 vit_q128), only changes how many warps share a K / V tile: each warp's
// instructions on its 16 rows are the same.
#include <cmath>

#include <cuda_fp16.h>

#include "core/log.h"
#include "kernels/gemm/gemm_act.cuh"  // gk::mxbc_scale / mxbc_q (P2940)
#include "kernels/vision/vit.h"

namespace PLUS_NS {
namespace vit {
namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  const int n = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(uint32_t r[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t r[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
// d += a · b, m16n8k16 fp16 (P902's P · V), fp32 accumulate
__device__ __forceinline__ void mma_h(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a bf16 pair → the fp16 pair (exact for |v| < 65,520 above fp16's subnormal range)
__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t x) {
  const __half2 h = __floats2half2_rn(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
// d += a · b, m16n8k16 bf16, fp32 accumulate
__device__ __forceinline__ void mma(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

constexpr int AK = 64;
template <int NW> constexpr int kAQ = 16 * NW;   // query rows a CTA (4 warps: kQTile)
template <int NW> constexpr int kNth = 32 * NW;  // threads a CTA
// d^-½ · log2(e) in fp32: 64 as it always was (0.125 exact); 128 as FlashAttention's softmax_scale_log2 (the fp32
// softmax scale times M_LOG2E in double, stored as fp32)
template <int HD> struct Hd;
template <> struct Hd<64> { static constexpr float kScaleLog2 = 0.125f * 1.4426950408889634f; };
template <> struct Hd<96> {  // Muse Glimmer 1.5's tower (16 heads × 96): FlashAttention's form, as 128
  static constexpr float kScaleLog2 = float(double(float(0.10206207261596575410)) * 1.4426950408889634074);
};
template <> struct Hd<128> {
  static constexpr float kScaleLog2 = float(double(float(0.08838834764831844055)) * 1.4426950408889634074);
};
template <> struct Hd<72> {  // Hy4.1-flash's tower (16 heads × 72): FlashAttention's form, as 96 / 128
  static constexpr float kScaleLog2 = float(double(float(0.11785113019775792073)) * 1.4426950408889634074);
};
// a row of q / k / v in shared memory: HD / 8 chunks of 16 B, chunk ch of row r at r · kRowB + ((ch ^ (r & 7)) << 4);
// kRowB = 2HD for 64 / 128; 96 (12 chunks) keeps 128's 256-B rows (chunks 12 … 15 unused) so the 3-bit XOR swizzle
// stays inside the row: the same bank pattern as 128. 72 (9 chunks, Hy4.1-flash): a row holds kHdP = 80 dims — the
// 10th chunk zero-filled by the loads (dims 72 … 79 = 0 in q, k and v) — so S runs 5 k16 steps and P·V 10 n8 tiles; the
// zero dims add exact zeros to S (FlashAttention pads 72 to 96 the same way) and their o tile is never stored; 256-B
// rows as 96. Every other HD: kHdP = HD, kNchR = kNch, and each 72-only term below is a compile-time constant (same code).
template <int HD> constexpr int kHdP = HD == 72 ? 80 : HD;
template <int HD> constexpr int kRowB = (HD == 96 || HD == 72) ? 256 : HD * 2;
template <int HD> constexpr int kNch = kHdP<HD> / 8;
template <int HD> constexpr int kNchR = HD / 8;  // chunks that hold data (72: 9 of 10)
template <int HD, int NW> constexpr int kSmem = (kAQ<NW> + 4 * AK) * kRowB<HD>;  // q, then K / V × 2 stages
static_assert(kAQ<4> == kQTile && kSmem<64, 4> == 40960 && kSmem<96, 4> == 81920 && kSmem<128, 4> == 81920,
              "40 / 80 / 80 KiB a CTA");
static_assert(kSmem<64, 8> == 49152 && kSmem<96, 8> == 98304 && kSmem<128, 8> == 98304 && kSmem<128, 8> <= 101376,
              "q_rows 128: 48 / 96 / 96 KiB a CTA (GB10: 101,376 B a block)");
static_assert(kSmem<72, 4> == 81920 && kSmem<72, 8> == 98304, "72: as 96");

template <int HD, int NW>
__device__ __forceinline__ void a_load_kv(uint8_t* ks, uint8_t* vs, const bf16* qkv, const AttnShape& sh, int start,
                                          int len, int k0, int h, int tid) {
  constexpr int kN = AK * kNch<HD>;  // 72 at 8 warps: 640 pieces over 256 threads (the last round partial)
  static_assert(HD == 72 || kN % kNth<NW> == 0, "K / V chunks a thread");
#pragma unroll
  for (int i = 0; i < (kN + kNth<NW> - 1) / kNth<NW>; i++) {  // K and V: 64 rows × HD / 8 chunks each
    const int c = tid + i * kNth<NW>, r = c / kNch<HD>, ch = c % kNch<HD>, key = k0 + r;
    if (kN % kNth<NW> != 0 && c >= kN) break;
    const bool ok = key < len && (HD != 72 || ch < kNchR<HD>);
    const bf16* src = qkv + (ok ? size_t(start + key) * sh.ld_qkv + h * HD + ch * 8 : 0);
    const int off = r * kRowB<HD> + ((ch ^ (r & 7)) << 4);
    cp16(ks + off, src + (ok ? sh.off_k : 0), ok);
    cp16(vs + off, src + (ok ? sh.off_v : 0), ok);
  }
}

// FORM 0: P bf16 (the base) · 1: P901, P as a bf16 pair through two PV MMAs · 2: P902, P fp16 and V converted to
// fp16 in registers, one PV MMA.  HD: the head dimension (64, 96, 128); NW: warps (4, 8); shared memory dynamic,
// kSmem<HD, NW> bytes.
template <int FORM, int HD, int NW>
__global__ void __launch_bounds__(kNth<NW>) k_attn(const bf16* __restrict__ qkv, bf16* __restrict__ o,
                                                   const int4* __restrict__ tiles, const AttnShape sh) {
  constexpr int AQ = kAQ<NW>, kAThreads = kNth<NW>;
  constexpr int KS = kHdP<HD> / 16, NT = kHdP<HD> / 8;  // k-steps of S, output n-tiles of 8 dims
  constexpr float kScaleLog2 = Hd<HD>::kScaleLog2;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* qs = smem;                                                      // [AQ][2HD]
  auto kvs = [&](int st, int kv) { return smem + (AQ + (2 * st + kv) * AK) * kRowB<HD>; };  // [stage][K / V][AK][2HD]
  static_assert(AQ * kNch<HD> % kAThreads == 0, "q chunks a thread");
  const int4 tl = tiles[blockIdx.x];
  const int start = tl.x, len = tl.y, q0 = tl.z, h = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int i = 0; i < AQ * kNch<HD> / kAThreads; i++) {
    const int c = tid + i * kAThreads, r = c / kNch<HD>, ch = c % kNch<HD>, q = q0 + r;
    const bool ok = q < len && (HD != 72 || ch < kNchR<HD>);
    cp16(qs + r * kRowB<HD> + ((ch ^ (r & 7)) << 4),
         qkv + (ok ? size_t(start + q) * sh.ld_qkv + h * HD + ch * 8 : 0), ok);
  }
  a_load_kv<HD, NW>(kvs(0, 0), kvs(0, 1), qkv, sh, start, len, 0, h, tid);
  cp_commit();
  const int nkt = (len + AK - 1) / AK;
  uint32_t qf[KS][4];
  float oacc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) oacc[j][e] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  for (int kt = 0; kt < nkt; kt++) {
    if (kt + 1 < nkt)
      a_load_kv<HD, NW>(kvs((kt + 1) & 1, 0), kvs((kt + 1) & 1, 1), qkv, sh, start, len, (kt + 1) * AK, h, tid);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    if (kt == 0) {
#pragma unroll
      for (int s = 0; s < KS; s++) {
        const int r = warp * 16 + (lane & 15), ch = s * 2 + (lane >> 4);
        ldsm4(qf[s], qs + r * kRowB<HD> + ((ch ^ (r & 7)) << 4));
      }
    }
    const uint8_t* ks = kvs(kt & 1, 0);
    const uint8_t* vs = kvs(kt & 1, 1);
    float sacc[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) sacc[j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < KS; s++) {
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {  // key tiles 2jj, 2jj + 1
        uint32_t b[4];
        const int mi = lane >> 3, r = (2 * jj + (mi >> 1)) * 8 + (lane & 7), ch = 2 * s + (mi & 1);
        ldsm4(b, ks + r * kRowB<HD> + ((ch ^ (r & 7)) << 4));
        mma(sacc[2 * jj], qf[s], b[0], b[1]);
        mma(sacc[2 * jj + 1], qf[s], b[2], b[3]);
      }
    }
    // mask keys past the sequence, online softmax (rows g, g + 8 of this warp's 16)
    const int kbase = kt * AK;
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int key = kbase + j * 8 + 2 * t + (e & 1);
        float v = key < len ? sacc[j][e] * kScaleLog2 : -INFINITY;
        sacc[j][e] = v;
        mx[e >> 1] = fmaxf(mx[e >> 1], v);
      }
    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      const float mn = fmaxf(mrow[r], mx[r]);
      corr[r] = mrow[r] == -INFINITY ? 0.f : ex2(mrow[r] - mn);
      mrow[r] = mn;
      lrow[r] *= corr[r];
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      oacc[j][0] *= corr[0], oacc[j][1] *= corr[0], oacc[j][2] *= corr[1], oacc[j][3] *= corr[1];
    }
    uint32_t pf[4][4], pl[4][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float p[4];
#pragma unroll
      for (int e = 0; e < 4; e++) p[e] = ex2(sacc[j][e] - mrow[e >> 1]);
      lrow[0] += p[0] + p[1], lrow[1] += p[2] + p[3];  // fp32 P sums (FlashAttention-2), bf16 P for the PV MMA
      if constexpr (FORM == 2) {
        pf[j >> 1][(j & 1) * 2 + 0] = pack_h2(p[0], p[1]);
        pf[j >> 1][(j & 1) * 2 + 1] = pack_h2(p[2], p[3]);
      } else {
        pf[j >> 1][(j & 1) * 2 + 0] = pack_bf2(p[0], p[1]);
        pf[j >> 1][(j & 1) * 2 + 1] = pack_bf2(p[2], p[3]);
      }
      if constexpr (FORM == 1) {  // P901: P's remainder past its bf16 as a second bf16 (P ≈ hi + lo to ~16 bits)
        const uint32_t h0 = pf[j >> 1][(j & 1) * 2 + 0], h1 = pf[j >> 1][(j & 1) * 2 + 1];
        pl[j >> 1][(j & 1) * 2 + 0] = pack_bf2(p[0] - __uint_as_float(h0 << 16), p[1] - __uint_as_float(h0 & 0xffff0000u));
        pl[j >> 1][(j & 1) * 2 + 1] = pack_bf2(p[2] - __uint_as_float(h1 << 16), p[3] - __uint_as_float(h1 & 0xffff0000u));
      }
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {  // keys 16u … 16u + 15
      const uint32_t a4[4] = {pf[u][0], pf[u][1], pf[u][2], pf[u][3]};
#pragma unroll
      for (int jj = 0; jj < NT / 2; jj++) {  // dim tiles 2jj, 2jj + 1
        uint32_t b[4];
        const int mi = lane >> 3, r = u * 16 + (mi & 1) * 8 + (lane & 7), ch = 2 * jj + (mi >> 1);
        ldsm4t(b, vs + r * kRowB<HD> + ((ch ^ (r & 7)) << 4));
        if constexpr (FORM == 2) {
          mma_h(oacc[2 * jj], a4, bf2_to_h2(b[0]), bf2_to_h2(b[1]));
          mma_h(oacc[2 * jj + 1], a4, bf2_to_h2(b[2]), bf2_to_h2(b[3]));
          continue;
        }
        mma(oacc[2 * jj], a4, b[0], b[1]);
        mma(oacc[2 * jj + 1], a4, b[2], b[3]);
        if constexpr (FORM == 1) {
          const uint32_t l4[4] = {pl[u][0], pl[u][1], pl[u][2], pl[u][3]};
          mma(oacc[2 * jj], l4, b[0], b[1]);
          mma(oacc[2 * jj + 1], l4, b[2], b[3]);
        }
      }
    }
    __syncthreads();
  }
  cp_wait<0>();
#pragma unroll
  for (int r = 0; r < 2; r++) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int q = q0 + warp * 16 + g + r * 8;
    if (q >= len) continue;
    const float inv = 1.f / lrow[r];
    bf16* orow = o + size_t(start + q) * sh.ld_o + h * HD;
#pragma unroll
    for (int j = 0; j < NT; j++)
      if (HD != 72 || j < kNchR<HD>)  // (72: the zero dims' tile is not stored)
        *reinterpret_cast<uint32_t*>(orow + j * 8 + 2 * t) = pack_bf2(oacc[j][2 * r] * inv, oacc[j][2 * r + 1] * inv);
  }
}

// ---- P2939 vit_turns: k_attn at 128 query rows (8 warps) in the GQA library's turns schedule ------------------------
// (common kernels/gqa/pf_turns.cuh, Ergo's P2911): two groups of 4 warps (rows 0 … 63, 64 … 127 of the tile) with one
// turn a key tile each — a group's turn u is its P·V of tile u − 1 then its QK of tile u, so its softmax of tile u runs
// under the other group's turn (named barriers 1 | 2; 3: group 1's own); group 0 loads the K tiles, group 1 the V tiles,
// three stages each read in place (tile u + 2 issued after turn u into the stage of tile u − 1); the q fragments from
// global memory into registers (the values k_attn's ldmatrix gives). Each warp's arithmetic is k_attn's: the same q
// fragments, per tile QK (k-steps in order), the masked scaled scores, the online softmax with its per-thread l
// partials, P (FORM) and the P·V chain, per row in k_attn's order QK(u), softmax(u) (O · corr), P·V(u), QK(u + 1); O ·
// corr skipped when every corr of the warp is 1 (O · 1 == O exactly); a warp whose 16 rows are all past the sequence
// skips its MMAs (k_attn computes and drops them). Shared memory 6 tiles: 96 KiB at 96 / 128, 48 at 64.
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
template <int HD> constexpr int kTileT = AK * kRowB<HD>;  // a K or V tile
template <int HD> constexpr int kSmemT = 6 * kTileT<HD>;
static_assert(kSmemT<64> == 49152 && kSmemT<96> == 98304 && kSmemT<128> == 98304 && kSmemT<128> <= 101376, "turns smem");

template <int FORM, int HD>
__global__ void __launch_bounds__(256, 1) k_attn_t(const bf16* __restrict__ qkv, bf16* __restrict__ o,
                                                   const int4* __restrict__ tiles, const AttnShape sh) {
  constexpr int KS = HD / 16, NT = HD / 8;
  constexpr float kScaleLog2 = Hd<HD>::kScaleLog2;
  extern __shared__ __align__(128) uint8_t smem[];
  const int4 tl = tiles[blockIdx.x];
  const int start = tl.x, len = tl.y, q0 = tl.z, h = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 2, gt = tid & 127, me = 1 + grp, other = 2 - grp;
  const int nkt = (len + AK - 1) / AK;
  const bool wact = q0 + warp * 16 < len;
  auto stg = [&](int isv, int i) { return smem + (isv * 3 + i % 3) * kTileT<HD>; };
  auto load = [&](int i) {  // tile i of K (group 0) / V (group 1): a_load_kv's addresses and zero fill
    if (i >= nkt) return;
    uint8_t* base = stg(grp, i);
    const long off = grp ? sh.off_v : sh.off_k;
    static_assert(AK * kNch<HD> % 128 == 0, "pieces a group thread");
#pragma unroll
    for (int k = 0; k < AK * kNch<HD> / 128; k++) {
      const int c = gt + 128 * k, r = c / kNch<HD>, ch = c % kNch<HD>, key = i * AK + r;
      const bool ok = key < len;
      const bf16* src = qkv + (ok ? size_t(start + key) * sh.ld_qkv + h * HD + ch * 8 : 0);
      cp16(base + r * kRowB<HD> + ((ch ^ (r & 7)) << 4), src + (ok ? off : 0), ok);
    }
  };
  load(0);
  cp_commit();
  load(1);
  cp_commit();
  if (grp == 1) bar_arrive(1, 256);  // group 0 takes the first turn
  uint32_t qf[KS][4];
  {
    const int qa = q0 + warp * 16 + g, qb = qa + 8;
    const bool va = qa < len, vb = qb < len;
    const bf16* pa = qkv + size_t(start + (va ? qa : 0)) * sh.ld_qkv + h * HD;
    const bf16* pb = qkv + size_t(start + (vb ? qb : 0)) * sh.ld_qkv + h * HD;
#pragma unroll
    for (int s = 0; s < KS; s++) {
      const int d = 16 * s + 2 * t;
      qf[s][0] = va ? *reinterpret_cast<const uint32_t*>(pa + d) : 0u;
      qf[s][1] = vb ? *reinterpret_cast<const uint32_t*>(pb + d) : 0u;
      qf[s][2] = va ? *reinterpret_cast<const uint32_t*>(pa + d + 8) : 0u;
      qf[s][3] = vb ? *reinterpret_cast<const uint32_t*>(pb + d + 8) : 0u;
    }
  }
  cp_wait<1>();  // tile 0's pieces of this thread
  float oacc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) oacc[j][e] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  uint32_t pf[4][4], pl[4][4];
  for (int u = 0; u <= nkt; u++) {
    const uint8_t* ks = stg(0, u);
    const uint8_t* vs = stg(1, u > 0 ? u - 1 : 0);
    float sacc[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) sacc[j][e] = 0.f;
    bar_sync(me, 256);  // ---- this group's turn: O += P(u − 1) · V(u − 1), then S = q · K(u)ᵀ ----
    if (wact && u > 0) {
#pragma unroll
      for (int uu = 0; uu < 4; uu++) {  // keys 16uu … 16uu + 15
        const uint32_t a4[4] = {pf[uu][0], pf[uu][1], pf[uu][2], pf[uu][3]};
#pragma unroll
        for (int jj = 0; jj < NT / 2; jj++) {  // dim tiles 2jj, 2jj + 1
          uint32_t b[4];
          const int mi = lane >> 3, r = uu * 16 + (mi & 1) * 8 + (lane & 7), ch = 2 * jj + (mi >> 1);
          ldsm4t(b, vs + r * kRowB<HD> + ((ch ^ (r & 7)) << 4));
          if constexpr (FORM == 2) {
            mma_h(oacc[2 * jj], a4, bf2_to_h2(b[0]), bf2_to_h2(b[1]));
            mma_h(oacc[2 * jj + 1], a4, bf2_to_h2(b[2]), bf2_to_h2(b[3]));
            continue;
          }
          mma(oacc[2 * jj], a4, b[0], b[1]);
          mma(oacc[2 * jj + 1], a4, b[2], b[3]);
          if constexpr (FORM == 1) {
            const uint32_t l4[4] = {pl[uu][0], pl[uu][1], pl[uu][2], pl[uu][3]};
            mma(oacc[2 * jj], l4, b[0], b[1]);
            mma(oacc[2 * jj + 1], l4, b[2], b[3]);
          }
        }
      }
    }
    if (wact && u < nkt) {
#pragma unroll
      for (int s = 0; s < KS; s++) {
#pragma unroll
        for (int jj = 0; jj < 4; jj++) {  // key tiles 2jj, 2jj + 1
          uint32_t b[4];
          const int mi = lane >> 3, r = (2 * jj + (mi >> 1)) * 8 + (lane & 7), ch = 2 * s + (mi & 1);
          ldsm4(b, ks + r * kRowB<HD> + ((ch ^ (r & 7)) << 4));
          mma(sacc[2 * jj], qf[s], b[0], b[1]);
          mma(sacc[2 * jj + 1], qf[s], b[2], b[3]);
        }
      }
    }
    if (grp == 0 || u < nkt) bar_arrive(other, 256);  // (group 1's last one has no taker)
    if (u == nkt) break;
    if (wact) {  // ---- softmax of tile u (under the other group's turn): k_attn's ----
      const int kbase = u * AK;
      float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int key = kbase + j * 8 + 2 * t + (e & 1);
          float v = key < len ? sacc[j][e] * kScaleLog2 : -INFINITY;
          sacc[j][e] = v;
          mx[e >> 1] = fmaxf(mx[e >> 1], v);
        }
      float corr[2];
#pragma unroll
      for (int r = 0; r < 2; r++) {
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
        const float mn = fmaxf(mrow[r], mx[r]);
        corr[r] = mrow[r] == -INFINITY ? 0.f : ex2(mrow[r] - mn);
        mrow[r] = mn;
        lrow[r] *= corr[r];
      }
      if (__any_sync(0xffffffffu, corr[0] != 1.f || corr[1] != 1.f)) {
#pragma unroll
        for (int j = 0; j < NT; j++) {
          oacc[j][0] *= corr[0], oacc[j][1] *= corr[0], oacc[j][2] *= corr[1], oacc[j][3] *= corr[1];
        }
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float p[4];
#pragma unroll
        for (int e = 0; e < 4; e++) p[e] = ex2(sacc[j][e] - mrow[e >> 1]);
        lrow[0] += p[0] + p[1], lrow[1] += p[2] + p[3];
        if constexpr (FORM == 2) {
          pf[j >> 1][(j & 1) * 2 + 0] = pack_h2(p[0], p[1]);
          pf[j >> 1][(j & 1) * 2 + 1] = pack_h2(p[2], p[3]);
        } else {
          pf[j >> 1][(j & 1) * 2 + 0] = pack_bf2(p[0], p[1]);
          pf[j >> 1][(j & 1) * 2 + 1] = pack_bf2(p[2], p[3]);
        }
        if constexpr (FORM == 1) {
          const uint32_t h0 = pf[j >> 1][(j & 1) * 2 + 0], h1 = pf[j >> 1][(j & 1) * 2 + 1];
          pl[j >> 1][(j & 1) * 2 + 0] =
              pack_bf2(p[0] - __uint_as_float(h0 << 16), p[1] - __uint_as_float(h0 & 0xffff0000u));
          pl[j >> 1][(j & 1) * 2 + 1] =
              pack_bf2(p[2] - __uint_as_float(h1 << 16), p[3] - __uint_as_float(h1 & 0xffff0000u));
        }
      }
    }
    // ---- the next tile (under the other group's turn). V (group 1): tile u − 1's stage was read by group 0's turn u
    // and by this group's warps in turn u — the group barrier; K (group 0): tile u − 1 by both groups' turns ≤ u − 1.
    if (grp == 1) bar_sync(3, 128);
    load(u + 2);  // into the stage of tile u − 1
    cp_commit();
    cp_wait<1>();  // tile u + 1's pieces of this thread
  }
  cp_wait<0>();
#pragma unroll
  for (int r = 0; r < 2; r++) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
  }
  if (sh.q8) {  // P2940: the bf16 values below as gemm_act_quant (ActMxBc) would quantize them, a lane quad a 32-group
    const long qrow = sh.ld_o >> 5;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int q = q0 + warp * 16 + g + r * 8;
      const float inv = 1.f / lrow[r];
#pragma unroll
      for (int gi = 0; gi < NT / 4; gi++) {  // the head's 32-column groups (n8 tiles 4gi … 4gi + 3)
        float hv[8], mx = 0.f;
#pragma unroll
        for (int jj = 0; jj < 4; jj++) {
          hv[2 * jj] = __bfloat162float(__float2bfloat16_rn(oacc[4 * gi + jj][2 * r] * inv));
          hv[2 * jj + 1] = __bfloat162float(__float2bfloat16_rn(oacc[4 * gi + jj][2 * r + 1] * inv));
          mx = fmaxf(mx, fmaxf(fabsf(hv[2 * jj]), fabsf(hv[2 * jj + 1])));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const uint32_t e = gk::mxbc_scale(mx);
        uint32_t pr[4];
#pragma unroll
        for (int jj = 0; jj < 4; jj++) pr[jj] = gk::mxbc_q(hv[2 * jj], e) | gk::mxbc_q(hv[2 * jj + 1], e) << 8;
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int rr = 0; rr < 4; rr++) {  // lane t gathers tile 4gi + t's 8 bytes from the quad
          const int js = (t + rr) & 3, st = (t - rr) & 3;
          const uint32_t send = js == 0 ? pr[0] : js == 1 ? pr[1] : js == 2 ? pr[2] : pr[3];
          const uint32_t got = __shfl_sync(0xffffffffu, send, (lane & ~3) | st);
          if (st < 2) w0 |= got << (16 * st);
          else w1 |= got << (16 * (st - 2));
        }
        if (q < len) {
          const long c0 = long(h) * HD + 32 * gi;
          *reinterpret_cast<uint2*>(sh.q8 + size_t(start + q) * sh.ld_o + c0 + 8 * t) = make_uint2(w0, w1);
          if (t == 0) sh.q8s[size_t(start + q) * qrow + (c0 >> 5)] = uint8_t(e);
        }
      }
    }
    return;
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int q = q0 + warp * 16 + g + r * 8;
    if (q >= len) continue;
    const float inv = 1.f / lrow[r];
    bf16* orow = o + size_t(start + q) * sh.ld_o + h * HD;
#pragma unroll
    for (int j = 0; j < NT; j++)
      *reinterpret_cast<uint32_t*>(orow + j * 8 + 2 * t) = pack_bf2(oacc[j][2 * r] * inv, oacc[j][2 * r + 1] * inv);
  }
}

}  // namespace

int attn_tiles(const int* seq_rows, int nseq, int* tiles, int cap, int q_rows) {
  if (q_rows != kAQ<4> && q_rows != kAQ<8>) qlog::fail("vit", "attention tiles of %d query rows (64 or 128)", q_rows);
  int n = 0, start = 0;
  for (int i = 0; i < nseq; i++) {
    for (int q0 = 0; q0 < seq_rows[i]; q0 += q_rows) {
      if (n >= cap) qlog::fail("vit", "attention tiles > %d", cap);
      tiles[4 * n] = start, tiles[4 * n + 1] = seq_rows[i], tiles[4 * n + 2] = q0, tiles[4 * n + 3] = 0;
      n++;
    }
    start += seq_rows[i];
  }
  return n;
}

namespace {
template <int FORM, int HD, int NW>
void launch(const AttnShape& sh, const bf16* qkv, bf16* o, const int* tiles, int ntiles, cudaStream_t s) {
  constexpr int smem = kSmem<HD, NW>;
  if constexpr (smem > 48 * 1024) {  // above the default dynamic limit: opt in once per instance
    static bool set = false;
    if (!set) {
      CUDA_CHECK(cudaFuncSetAttribute(k_attn<FORM, HD, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      set = true;
    }
  }
  k_attn<FORM, HD, NW><<<dim3(unsigned(ntiles), unsigned(sh.heads)), kNth<NW>, smem, s>>>(
      qkv, o, reinterpret_cast<const int4*>(tiles), sh);
}
template <int HD, int NW>
void launch_nw(const AttnShape& sh, const bf16* qkv, bf16* o, const int* tiles, int ntiles, cudaStream_t s) {
  if (sh.p16)  // P902 vit_p16
    launch<2, HD, NW>(sh, qkv, o, tiles, ntiles, s);
  else if (sh.p32)  // P901 vit_p32
    launch<1, HD, NW>(sh, qkv, o, tiles, ntiles, s);
  else
    launch<0, HD, NW>(sh, qkv, o, tiles, ntiles, s);
}
template <int FORM, int HD>
void launch_t(const AttnShape& sh, const bf16* qkv, bf16* o, const int* tiles, int ntiles, cudaStream_t s) {
  constexpr int smem = kSmemT<HD>;
  if constexpr (smem > 48 * 1024) {
    static bool set = false;
    if (!set) {
      CUDA_CHECK(cudaFuncSetAttribute(k_attn_t<FORM, HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      set = true;
    }
  }
  k_attn_t<FORM, HD><<<dim3(unsigned(ntiles), unsigned(sh.heads)), 256, smem, s>>>(
      qkv, o, reinterpret_cast<const int4*>(tiles), sh);
}
template <int HD>
void launch_form(const AttnShape& sh, const bf16* qkv, bf16* o, const int* tiles, int ntiles, cudaStream_t s) {
  if constexpr (HD != 72) {  // (72: no turns form — attn() refuses it)
    if (sh.turns) {  // P2939 vit_turns (q_rows 128)
      if (sh.p16)
        launch_t<2, HD>(sh, qkv, o, tiles, ntiles, s);
      else if (sh.p32)
        launch_t<1, HD>(sh, qkv, o, tiles, ntiles, s);
      else
        launch_t<0, HD>(sh, qkv, o, tiles, ntiles, s);
      return;
    }
  }
  if (sh.q_rows == kAQ<8>)  // P2934 vit_q128
    launch_nw<HD, 8>(sh, qkv, o, tiles, ntiles, s);
  else
    launch_nw<HD, 4>(sh, qkv, o, tiles, ntiles, s);
}
}  // namespace

void attn(const AttnShape& sh, const bf16* qkv, bf16* o, const int* tiles, int ntiles, cudaStream_t s) {
  if (ntiles <= 0) return;
  const long d = sh.head_dim;
  if ((d != 64 && d != 72 && d != 96 && d != 128) || (d == 72 && (sh.turns || sh.q8)) ||
      (sh.q_rows != kAQ<4> && sh.q_rows != kAQ<8>) ||
      (sh.turns && sh.q_rows != kAQ<8>) || (sh.q8 && (!sh.turns || !sh.q8s || sh.ld_o % 128)) || sh.heads <= 0 ||
      sh.ld_qkv % 8 || sh.off_k % 8 || sh.off_v % 8 || sh.ld_o % 2 ||
      sh.off_k < long(sh.heads) * d || sh.off_v < sh.off_k + long(sh.heads) * d ||
      sh.ld_qkv < sh.off_v + long(sh.heads) * d || sh.ld_o < long(sh.heads) * d)
    qlog::fail("vit", "attention shape: %d heads × %ld, ld %ld, k %ld, v %ld, ld_o %ld, q rows %d", sh.heads, d,
               sh.ld_qkv, sh.off_k, sh.off_v, sh.ld_o, sh.q_rows);
  if (d == 128)
    launch_form<128>(sh, qkv, o, tiles, ntiles, s);
  else if (d == 72)
    launch_form<72>(sh, qkv, o, tiles, ntiles, s);
  else if (d == 96)
    launch_form<96>(sh, qkv, o, tiles, ntiles, s);
  else
    launch_form<64>(sh, qkv, o, tiles, ntiles, s);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace vit
}  // namespace PLUS_NS
