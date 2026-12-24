// p4619_csa_pf32.cu — P4619 csa_pf32 / P4620 csa_pf32x: the prefill-kind attention (csa.h csa_attn, prefill = true,
// under P4612) with a CTA a row over this rank's 32 heads, after Mia's sparse_attn_p64 (Mia ds41f-4xgx10-switchless
// engine/kernels/prefill_attn.cu 466-971 @2e1ff66, MIT: a CTA owns one query across its head groups, every packed key
// block staged once for all of them; the dim halves' partial scores handed one way, the softmax in the dim-0 warps
// only). Mia's 32-key blocks, sums of the rounded P, sink form and FP8 output are not taken: P4612's arithmetic is kept.
//
// What it computes is p4612_csa_pf.cu's (that file's header: keys, formats, f16 operands, scale, sink, inverse RoPE).
// Form: 16 warps = 2 head groups (heads 16·hg … +15) × P4612's 8 warp roles — QK warp (kg, dg): keys 16kg … +15 over
// dims 256dg … +255, PV warp lw: dims 64lw … +63 for all 64 keys. The block's keys are staged once (cp.async, two
// stages) for both groups. Per head group, P4612's steps on the same operands in the same order:
//   - each (head, key) score is __fadd_rn(dim half 0's MMA chain, dim half 1's) — the dg 1 warp hands its partial
//     scores to the dg 0 warp through shared memory (one pair barrier); only the dg 0 warps scale, mask, take block
//     maxima, P = e^(s − m) (bf16-rounded into P), the sums of the unrounded P (P4612: both halves did it, dg 0 wrote)
//   - csa_pf32 (P4619): P4612's lazy reference max — the group moves its m only when a block maximum passes m + 8 for
//     any of its 16 heads (P4612's item = one head group: the same vote) → P4612's bits
//   - csa_pf32x (P4620): the exact running max — every block m = max(m, block max) before P (a key at the running max
//     has P = 1 exactly, the official kernel.py's form; P4612's error vs fp64 came from the lazy max's P up to e^8 in
//     bf16); one more group barrier a block, no speculative P — not P4612's bits (G1 --pf gates it)
// q comes from global memory at a row's first block (its 32 KB prefetched into L2 a row ahead): k-steps 0 … 9 of a
// warp's dim half in registers, 10 … 15 in shared memory (written by the kg 0 warps, read by the four kg warps of the
// same group and half) — 512 threads hold ≤ 128 registers. One CTA (≈ 96 KB) an SM walks rows c, c + G, ….
#include <algorithm>
#include <cmath>
#include <cuda_fp16.h>

#include "core/log.h"
#include "kernels/attn/csa.h"
#include "kernels/attn/csa_dev.cuh"
#include "kernels/latent/math.cuh"
#include "model/patches.h"

namespace PLUS_NS {
namespace {

// ---- device helpers (p4612_csa_pf.cu's, Pico pa_common.cuh) ---------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
// named barrier with an OR of the n threads' votes (P4612's __syncthreads_or for one head group)
__device__ __forceinline__ bool bar_or(int id, int n, bool v) {
  uint32_t r;
  asm volatile(
      "{\n .reg .pred p, q;\n setp.ne.u32 q, %2, 0;\n bar.red.or.pred p, %1, %3, q;\n selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(r)
      : "r"(id), "r"((uint32_t)v), "r"(n)
      : "memory");
  return r != 0;
}
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p))
               : "memory");
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e2m1x2_h2(uint32_t v) {
  uint32_t r;
  asm("{.reg .b8 lo; cvt.u8.u32 lo, %1; cvt.rn.f16x2.e2m1x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t ue8m0_h(uint32_t e) {
  const int k = (int)e - 127;
  return k >= -14 ? (uint32_t)(k + 15) << 10 : k >= -24 ? 1u << (k + 24) : 0u;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 r = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// ---- shapes ------------------------------------------------------------------------------------------------------------
constexpr int kD = kHeadDim;        // 512
constexpr int kNopeD = kD - kRope;  // 448
constexpr int kHH = 16;             // heads a group (MMA M)
constexpr int kHG = 2;              // head groups a CTA: the rank's 32 heads
constexpr int kThreads = 512;
constexpr int kBlk = 64;
constexpr float kLazy = 8.0f;
constexpr float kScale = 0.044194173824159216f;  // 512^-0.5
constexpr int kQReg = 10;            // q k-steps a warp keeps in registers; the rest in shared memory
constexpr int kQHi = 16 - kQReg;
constexpr int kCodeB = kBlk * 512;
constexpr int kSclB = kBlk * 32;
constexpr int kPS = kBlk + 8;
constexpr int kOffCode = 0;
constexpr int kOffScl = kOffCode + 2 * kCodeB;
constexpr int kOffValid = kOffScl + 2 * kSclB;
constexpr int kOffQhi = kOffValid + 2 * kBlk;             // [hg][dg][k-step − kQReg][lane] 16 B
constexpr int kOffTk = kOffQhi + kHG * 2 * kQHi * 32 * 16;
constexpr int kOffSx = kOffTk + kCsaListLd * 4;           // [hg][kg][lane] 8 floats: the dg 1 warp's partial scores
constexpr int kOffP = kOffSx + kHG * 4 * 32 * 8 * 4;      // [hg][16][kPS] halves
constexpr int kOffRed = kOffP + kHG * kHH * kPS * 2;      // [hg] { max [4][16], sums [4][16] }
constexpr int kOffTab = kOffRed + kHG * 2 * 4 * kHH * 4;  // the row's output RoPE table (32 float2), two slots
constexpr int kSmem = kOffTab + 2 * (kRope / 2) * 8;
static_assert(kSmem <= 101376, "GB10 shared memory a block");
static_assert(kHeadsR == kHG * kHH, "a CTA takes the rank's heads");
static_assert(kWinRowBytes == 528 && kCmpRowBytes == 288 && kWindow == 2 * kBlk && kCsaListLd % kBlk == 0,
              "Fp8x32 rows [512 codes][16 UE8M0], Fp4x16 rows [256 codes][32 e4m3], two window blocks");
static_assert(kOffQhi % 16 == 0 && kOffSx % 16 == 0 && kOffP % 16 == 0 && kOffTab % 16 == 0, "16-byte alignment");

__device__ __forceinline__ int swz(int k, int c) { return c ^ ((k ^ ((c >> 2) & 2)) & 7); }

struct Args {
  CsaAttn a;
  const CsaRow* rows;
  int M;
};
struct RI {  // a row r and its fields, its blocks (0: none — the walk's end)
  int r, slot, pos, p0, r0, lo, ncmp, nb;
};
__device__ __forceinline__ RI item(const Args& A, int r) {
  RI x{};
  x.r = r;
  if (r >= A.M) return x;
  const CsaRow rw = A.rows[r];
  x.slot = rw.slot, x.pos = rw.pos, x.p0 = rw.p0, x.r0 = rw.r0;
  x.lo = max(max(rw.wlo, rw.pos - (kWindow - 1)), 0);
  x.ncmp = (A.a.comp && rw.slot >= 0) ? min(A.a.ldi, __ldg(A.a.cnt + r)) : 0;
  x.nb = rw.slot < 0 ? 0 : 2 + (x.ncmp + kBlk - 1) / kBlk;
  return x;
}
__device__ __forceinline__ RI next_item(const Args& A, int r) {
  RI x = item(A, r + gridDim.x);
  while (x.r < A.M && x.nb == 0) x = item(A, x.r + gridDim.x);
  return x;
}

// block b of row x into stage st (p4612_csa_pf.cu issue_block's keys and zero fill, by 512 threads)
__device__ __forceinline__ void issue_block(const Args& A, uint8_t* sm, const RI& x, int b, int st) {
  const int tid = threadIdx.x;
  uint8_t* cod = sm + kOffCode + st * kCodeB;
  uint8_t* scl = sm + kOffScl + st * kSclB;
  uint8_t* val = sm + kOffValid + st * kBlk;
  const uint8_t* dummy = reinterpret_cast<const uint8_t*>(A.a.q);
  if (b < 2) {
    const int c = tid & 31;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 5) + 16 * it, kp = x.pos - (kWindow - 1) + kBlk * b + k;
      const bool ok = kp >= x.lo;
      const uint8_t* row = !ok ? dummy
                           : kp >= x.p0 ? A.a.staged + (long)(x.r0 + kp - x.p0) * kWinRowBytes
                                        : A.a.ring.base + x.slot * A.a.ring.stride +
                                              (size_t)(kp % A.a.ring.rows) * A.a.ring.row;  // (RingView.at, 32-bit p)
      cp16(cod + k * 512 + swz(k, c) * 16, row + c * 16, ok);
      if (c == 0) {
        cp16(scl + k * 32, row + 512, ok);
        val[k] = ok;
      }
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOffTk) + kBlk * (b - 2);
    const int c = tid & 15;
    int es[2];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int k = (tid >> 4) + 32 * it;
      es[it] = kBlk * (b - 2) + k < x.ncmp ? tk[k] : -1;
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int k = (tid >> 4) + 32 * it;
      const bool ok = es[it] >= 0;
      const uint8_t* row = ok ? A.a.comp + x.slot * A.a.comp_stride + (size_t)es[it] * kCmpRowBytes : dummy;
      cp16(cod + k * 512 + swz(k, c) * 16, row + c * 16, ok);
      if (c < 2) cp16(scl + k * 32 + c * 16, row + 256 + c * 16, ok);
      if (c == 0) val[k] = ok;
    }
  }
}
__device__ __forceinline__ void issue_tab(const Args& A, uint8_t* sm, const RI& x, int slot) {
  if (threadIdx.x < kRope / 4)
    cp16(sm + kOffTab + slot * kRope * 4 + threadIdx.x * 16,
         reinterpret_cast<const uint8_t*>(A.a.cs + (size_t)x.r * (kRope / 2)) + threadIdx.x * 16, true);
}
__device__ __forceinline__ void issue_tk(const Args& A, uint8_t* sm, const RI& x) {
  const int* src = A.a.idx + (size_t)x.r * A.a.ldi;
  const int n4 = (x.ncmp + 3) >> 2;
  for (int i = threadIdx.x; i < n4; i += kThreads) cp16(sm + kOffTk + i * 16, src + i * 4, true);
}
// the next row's q (its 32 heads, 32 KB) into L2
__device__ __forceinline__ void prefetch_q(const Args& A, const RI& x) {
  if (threadIdx.x < kHeadsR * kD * 2 / 128)
    prefetch_l2(reinterpret_cast<const uint8_t*>(A.a.q + (size_t)x.r * A.a.ldq) + threadIdx.x * 128);
}

// q fragments of (group hg, dim half dg) — p4612_csa_pf.cu load_q's values and k-step order: k-step s holds dims
// 256dg + 64t + 4s … +3 of heads g (a0, a2) and g + 8 (a1, a3); s < kQReg into registers, the rest (kg 0's warps) into
// shared memory
__device__ __forceinline__ void load_q(const Args& A, uint8_t* sm, int r, int hg, int kg, int dg,
                                       uint32_t (&qa)[kQReg][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const bf16* qg = A.a.q + (size_t)r * A.a.ldq + (size_t)(kHH * hg) * kD;
  uint4* qhi = reinterpret_cast<uint4*>(sm + kOffQhi) + (hg * 2 + dg) * kQHi * 32 + lane;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (2 * i >= kQReg && kg != 0) continue;
    uint32_t f[2][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int h = g + 8 * hh, c = 32 * dg + 8 * t + i;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(qg + (size_t)h * kD + 8 * c));
      f[0][hh] = pack_h2(latent::bf_lo(v.x), latent::bf_hi(v.x));
      f[0][2 + hh] = pack_h2(latent::bf_lo(v.y), latent::bf_hi(v.y));
      f[1][hh] = pack_h2(latent::bf_lo(v.z), latent::bf_hi(v.z));
      f[1][2 + hh] = pack_h2(latent::bf_lo(v.w), latent::bf_hi(v.w));
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int s = 2 * i + e;
      if (s < kQReg) {
#pragma unroll
        for (int u = 0; u < 4; ++u) qa[s < kQReg ? s : 0][u] = f[e][u];
      } else {
        qhi[(s - kQReg) * 32] = make_uint4(f[e][0], f[e][1], f[e][2], f[e][3]);
      }
    }
  }
}
__device__ __forceinline__ void q_frag(const uint32_t (&qa)[kQReg][4], const uint4* qhi, int s, uint32_t (&q)[4]) {
  if (s < kQReg) {
#pragma unroll
    for (int u = 0; u < 4; ++u) q[u] = qa[s < kQReg ? s : 0][u];
  } else {
    const uint4 v = qhi[(s - kQReg) * 32];
    q[0] = v.x, q[1] = v.y, q[2] = v.z, q[3] = v.w;
  }
}

// partial scores of keys 16kg … +15 (n-tiles j: keys 16kg + 8j + g) over dims 256dg … +255 (p4612_csa_pf.cu qk_block)
template <bool FP8>
__device__ __forceinline__ void qk_block(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                         const uint32_t (&qa)[kQReg][4], const uint4* qhi, float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 512;
    if constexpr (FP8) {
      uint4 c[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 16 * dg + 4 * t + i) * 16);
      const uint32_t e2 = *reinterpret_cast<const uint16_t*>(scl + k * 32 + 8 * dg + 2 * t);
      uint32_t h0 = ue8m0_h(e2 & 0xff), h1 = ue8m0_h(e2 >> 8);
      h0 |= h0 << 16;
      h1 |= h1 << 16;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = word_of(c[s >> 2], s & 3), hs = s < 8 ? h0 : h1;
        uint32_t q[4];
        q_frag(qa, qhi, s, q);
        mma_f16(acc[j], q, hmul2(e4m3x2_h2(wd), hs), hmul2(e4m3x2_h2(wd >> 16), hs));
      }
    } else {
      uint4 c[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + i) * 16);
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(scl + k * 32 + 16 * dg + 4 * t);
      uint32_t hs[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t b = (e4 >> (8 * q)) & 0xff;
        hs[q] = e4m3x2_h2(b | (b << 8));
      }
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = word_of(c[s >> 3], (s & 7) >> 1) >> (16 * (s & 1));
        uint32_t q[4];
        q_frag(qa, qhi, s, q);
        mma_f16(acc[j], q, hmul2(e2m1x2_h2(wd), hs[s >> 2]), hmul2(e2m1x2_h2(wd >> 8), hs[s >> 2]));
      }
    }
  }
}

// O[16 heads][dims 64w … +63] += P[16][64] V[64][…] (p4612_csa_pf.cu pv_block)
template <bool FP8>
__device__ __forceinline__ void pv_block(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                         float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < kBlk / 16; ++s) {
    uint32_t af[4];
    ldsm_x4(af, ps + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (FP8) {
      const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
      uint2 v[4];
      uint32_t sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = ue8m0_h(scl[ks[i] * 32 + 2 * w + (g >> 2)]);
      }
      const uint32_t s01 = sc[0] | sc[1] << 16, s23 = sc[2] | sc[3] << 16;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t sel = (n & 3) | ((4 + (n & 3)) << 4);
        const uint32_t x01 = __byte_perm(n < 4 ? v[0].x : v[0].y, n < 4 ? v[1].x : v[1].y, sel);
        const uint32_t x23 = __byte_perm(n < 4 ? v[2].x : v[2].y, n < 4 ? v[3].x : v[3].y, sel);
        mma_f16(o[n], af, hmul2(e4m3x2_h2(x01), s01), hmul2(e4m3x2_h2(x23), s23));
      }
    } else {
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sb[i] = scl[ks[i] * 32 + 4 * w + (g >> 1)];
      }
      const uint32_t s01 = e4m3x2_h2(sb[0] | sb[1] << 8), s23 = e4m3x2_h2(sb[2] | sb[3] << 8);
      const uint32_t e01 = (v[0] & 0x0F0F0F0Fu) | ((v[1] & 0x0F0F0F0Fu) << 4);
      const uint32_t o01 = ((v[0] >> 4) & 0x0F0F0F0Fu) | (v[1] & 0xF0F0F0F0u);
      const uint32_t e23 = (v[2] & 0x0F0F0F0Fu) | ((v[3] & 0x0F0F0F0Fu) << 4);
      const uint32_t o23 = ((v[2] >> 4) & 0x0F0F0F0Fu) | (v[3] & 0xF0F0F0F0u);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1)), x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
        mma_f16(o[n], af, hmul2(e2m1x2_h2(x01), s01), hmul2(e2m1x2_h2(x23), s23));
      }
    }
  }
}

// P4760 attn_xh: a head's 16 values (dims dbase … +15, bf16 as stored) → the wo_a operand (the common EXL3 library's
// rot128: x · suh, the butterflies of strides 1, 2, … 64 in that order — lo' = lo + hi, hi' = lo − hi, fp32 — then
// fp16(· kHad)). Strides 1 … 8 in the thread, 16 / 32 across the lanes t (xor 1 / 2), 64 across the PV warp pair
// (lw, lw ^ 1: the even warp holds dims 0 … 63 of the 128-block) through shared memory (the group's score handoff and
// q areas, free between its last block and the next row's first barrier): each warp hands the other the 8 values it
// needs and makes 8 of the 16 output pairs. Called by every warp of the group (its barriers).
constexpr float kHadX = 0.088388347648f;  // fmt_exl3.cuh kHad
__device__ __forceinline__ void xh_store(const Args& A, uint8_t* sm, int r, int hg, int hh, int lw, int dbase,
                                         const uint32_t (&wv)[8], int bar_hg) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, j = 2 * hg + hh;
  const half* su = (j == 0 ? A.a.suh[0] : j == 1 ? A.a.suh[1] : j == 2 ? A.a.suh[2] : A.a.suh[3]) + g * kD + dbase;
  float v[16];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(su + 8 * i));
    const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&sw[q]));
      v[8 * i + 2 * q] = __fmul_rn(latent::bf_lo(wv[4 * i + q]), sf.x);
      v[8 * i + 2 * q + 1] = __fmul_rn(latent::bf_hi(wv[4 * i + q]), sf.y);
    }
  }
#pragma unroll
  for (int st = 1; st < 16; st <<= 1)
#pragma unroll
    for (int e = 0; e < 16; ++e)
      if (!(e & st)) {
        const float lo = v[e], hi = v[e + st];
        v[e] = __fadd_rn(lo, hi);
        v[e + st] = __fsub_rn(lo, hi);
      }
#pragma unroll
  for (int m = 1; m <= 2; m <<= 1)
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
      v[e] = (t & m) ? __fsub_rn(o, v[e]) : __fadd_rn(v[e], o);
    }
  // the pair's handoff: the odd warp's dims 0 … 7 to the even warp (area a), the even warp's 8 … 15 to the odd (area b);
  // the even warp makes outputs e 0 … 7 of both halves, the odd e 8 … 15 (lo' = even + odd, hi' = even − odd)
  const int slot = ((lw >> 1) * 32 + lane) * 8;
  float* xa = reinterpret_cast<float*>(sm + kOffSx) + hg * (4 * 32 * 8) + slot;
  float* xb = reinterpret_cast<float*>(sm + kOffQhi + hg * (2 * kQHi * 32 * 16)) + slot;
  const bool odd = lw & 1;
  if (hh) bar_sync(bar_hg, 256);  // the previous head half's handoff read
  float* mine = odd ? xa : xb;
  float hv[8];  // the values handed over (static indices: v stays in registers)
#pragma unroll
  for (int e = 0; e < 8; ++e) hv[e] = odd ? v[e] : v[8 + e];
  *reinterpret_cast<float4*>(mine) = make_float4(hv[0], hv[1], hv[2], hv[3]);
  *reinterpret_cast<float4*>(mine + 4) = make_float4(hv[4], hv[5], hv[6], hv[7]);
  bar_sync(bar_hg, 256);
  const float* theirs = odd ? xb : xa;
  float p[8];
  *reinterpret_cast<float4*>(p) = *reinterpret_cast<const float4*>(theirs);
  *reinterpret_cast<float4*>(p + 4) = *reinterpret_cast<const float4*>(theirs + 4);
  const int k0 = odd ? 8 : 0;  // this warp's outputs e = k0 … k0 + 7
  uint32_t lo[4], hi[4];
#pragma unroll
  for (int e = 0; e < 8; e += 2) {
    const float a0 = odd ? p[e] : v[e], b0 = odd ? v[8 + e] : p[e];  // the even warp's, the odd warp's value
    const float a1 = odd ? p[e + 1] : v[e + 1], b1 = odd ? v[9 + e] : p[e + 1];
    const half2 x = __floats2half2_rn(__fmul_rn(__fadd_rn(a0, b0), kHadX), __fmul_rn(__fadd_rn(a1, b1), kHadX));
    const half2 y = __floats2half2_rn(__fmul_rn(__fsub_rn(a0, b0), kHadX), __fmul_rn(__fsub_rn(a1, b1), kHadX));
    lo[e >> 1] = *reinterpret_cast<const uint32_t*>(&x);
    hi[e >> 1] = *reinterpret_cast<const uint32_t*>(&y);
  }
  // the even warp's dims (lo') and the odd warp's (hi'): dbase of the even warp = this dbase − 64 · odd
  half* dst = A.a.xh + (size_t)j * A.a.xh_gs + (size_t)r * kOGroupIn + g * kD + (dbase - 64 * odd) + k0;
  *reinterpret_cast<uint4*>(dst) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
  *reinterpret_cast<uint4*>(dst + 64) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
}

__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, int d, const float2* tb) {
  x0 = latent::rbf(x0), x1 = latent::rbf(x1);
  if (d >= kNopeD) {
    const float2 c = tb[(d - kNopeD) >> 1];
    rope2(x0, x1, c.x, -c.y);
  }
  return latent::pack2(x0, x1);
}

template <bool kExact>
__global__ void __launch_bounds__(kThreads, 1) k_attn_pf32(Args A) {
  extern __shared__ __align__(16) uint8_t sm[];
  // warp w: group w >> 3, QK roles kg = w & 3, dg = (w >> 2) & 1 (a pair's warps w, w ^ 4 on one SM sub-partition, each
  // sub-partition (w & 3) holding two dg 0 warps — the softmax spread over all four), PV slice lw = w & 7
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, hg = w >> 3, lw = w & 7, kg = w & 3, dg = (w >> 2) & 1;
  const int g = lane >> 2, t = lane & 3;
  const int bar_pair = 1 + 4 * hg + kg, bar_hg = 9 + hg;  // named barriers: the (kg) warp pair, the head group
  float* sx = reinterpret_cast<float*>(sm + kOffSx) + ((hg * 4 + kg) * 32 + lane) * 8;
  float* red_m = reinterpret_cast<float*>(sm + kOffRed) + hg * 8 * kHH;
  float* red_l = red_m + 4 * kHH;
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOffP) + hg * kHH * kPS;
  const uint4* qhi = reinterpret_cast<const uint4*>(sm + kOffQhi) + (hg * 2 + dg) * kQHi * 32 + lane;
  // padding rows of this CTA's rows: o = 0 (P4760: their operands, rot128(0) = +0)
  for (int r = blockIdx.x; r < A.M; r += gridDim.x) {
    if (A.rows[r].slot >= 0) continue;
    if (A.a.xh) {
      for (int i = tid; i < kHeadsR * kD / 8; i += kThreads)
        reinterpret_cast<uint4*>(A.a.xh + (size_t)(i / (kOGroupIn / 8)) * A.a.xh_gs + (size_t)r * kOGroupIn)
            [i % (kOGroupIn / 8)] = make_uint4(0, 0, 0, 0);
      continue;
    }
    uint4* dst = reinterpret_cast<uint4*>(A.a.o + (size_t)r * A.a.ldo);
    for (int i = tid; i < kHeadsR * kD / 8; i += kThreads) dst[i] = make_uint4(0, 0, 0, 0);
  }
  RI cur = item(A, blockIdx.x);
  if (cur.r < A.M && cur.nb == 0) cur = next_item(A, cur.r);
  if (cur.nb == 0) return;
  RI nxt = next_item(A, cur.r);
  const float sk0 = __ldg(A.a.sink + kHH * hg + g), sk1 = __ldg(A.a.sink + kHH * hg + g + 8);
  issue_tab(A, sm, cur, 0);
  issue_block(A, sm, cur, 0, 0);
  cp_commit();

  uint32_t qa[kQReg][4];
  float o[8][4];
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // heads g, g + 8 of the group (every warp the same copy)
  int b = 0, tsl = 0;
  for (int it = 0;; ++it) {
    const int st = it & 1;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOffTab + tsl * kRope * 4);
    cp_wait_all();
    __syncthreads();
    if (b == 0) {
      load_q(A, sm, cur.r, hg, kg, dg, qa);
#pragma unroll
      for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
      m0 = m1 = -1e30f;
      l0 = l1 = 0.f;
    }
    if (b + 1 < cur.nb) issue_block(A, sm, cur, b + 1, st ^ 1);
    else if (nxt.nb) issue_block(A, sm, nxt, 0, st ^ 1);
    if (b == 0 && cur.ncmp > 0) issue_tk(A, sm, cur);
    if (b == 1 && nxt.nb) {
      issue_tab(A, sm, nxt, tsl ^ 1);
      prefetch_q(A, nxt);
    }
    cp_commit();
    if (b == 0) bar_sync(bar_hg, 256);  // the group's q k-steps ≥ kQReg in shared memory

    const uint8_t* cod = sm + kOffCode + st * kCodeB;
    const uint8_t* scl = sm + kOffScl + st * kSclB;
    const uint8_t* val = sm + kOffValid + st * kBlk;
    float s[2][4];
    if (b < 2) qk_block<true>(cod, scl, kg, dg, qa, qhi, s);
    else qk_block<false>(cod, scl, kg, dg, qa, qhi, s);
    // the dim halves' partial scores: dg 1 hands its to dg 0 (s = half 0 + half 1, P4612's order)
    if (dg == 1) {
      *reinterpret_cast<float4*>(sx) = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
      *reinterpret_cast<float4*>(sx + 4) = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
    }
    bar_sync(bar_pair, 64);
    // P = e^(s − m) rounded to bf16 into ps (as f16), block sums of the unrounded P into red_l (dg 0 warps)
    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float e0 = expf(__fsub_rn(s[j][0], mm0)), e1 = expf(__fsub_rn(s[j][1], mm0));
        const float e2 = expf(__fsub_rn(s[j][2], mm1)), e3 = expf(__fsub_rn(s[j][3], mm1));
        sum0 = __fadd_rn(__fadd_rn(sum0, e0), e1);
        sum1 = __fadd_rn(__fadd_rn(sum1, e2), e3);
        const int col = 16 * kg + 8 * j + 2 * t;
        *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_h2(latent::rbf(e0), latent::rbf(e1));
        *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_h2(latent::rbf(e2), latent::rbf(e3));
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (t == 0) {
        red_l[kg * kHH + g] = sum0;
        red_l[kg * kHH + g + 8] = sum1;
      }
    };
    bool vote = false;
    if (dg == 0) {
      const float4 p0 = *reinterpret_cast<const float4*>(sx), p1 = *reinterpret_cast<const float4*>(sx + 4);
      const float os[2][4] = {{p0.x, p0.y, p0.z, p0.w}, {p1.x, p1.y, p1.z, p1.w}};
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int key = 16 * kg + 8 * j + 2 * t + (e & 1);
          const float x = __fadd_rn(s[j][e], os[j][e]);
          s[j][e] = val[key] ? __fmul_rn(x, kScale) : -INFINITY;
          if (e < 2) mx0 = fmaxf(mx0, s[j][e]);
          else mx1 = fmaxf(mx1, s[j][e]);
        }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
      }
      if (t == 0) {
        red_m[kg * kHH + g] = mx0;
        red_m[kg * kHH + g + 8] = mx1;
      }
      if (!kExact) {
        if (b > 0) make_p(m0, m1);
        vote = b == 0 || mx0 > m0 + kLazy || mx1 > m1 + kLazy;
      }
    }
    if constexpr (!kExact) {
      if (bar_or(bar_hg, 256, vote)) {  // rare after block 0: the group moves its max (P4612's step)
        float bm0 = red_m[g], bm1 = red_m[g + 8];
#pragma unroll
        for (int q = 1; q < 4; ++q) {
          bm0 = fmaxf(bm0, red_m[q * kHH + g]);
          bm1 = fmaxf(bm1, red_m[q * kHH + g + 8]);
        }
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
        l0 = __fmul_rn(l0, al0);
        l1 = __fmul_rn(l1, al1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o[n][0] = __fmul_rn(o[n][0], al0);
          o[n][1] = __fmul_rn(o[n][1], al0);
          o[n][2] = __fmul_rn(o[n][2], al1);
          o[n][3] = __fmul_rn(o[n][3], al1);
        }
        m0 = mn0;
        m1 = mn1;
        if (dg == 0) make_p(m0, m1);
        bar_sync(bar_hg, 256);
      }
    } else {  // the running max: m = max(m, block max) every block, then P against it
      bar_sync(bar_hg, 256);
      float bm0 = red_m[g], bm1 = red_m[g + 8];
#pragma unroll
      for (int q = 1; q < 4; ++q) {
        bm0 = fmaxf(bm0, red_m[q * kHH + g]);
        bm1 = fmaxf(bm1, red_m[q * kHH + g + 8]);
      }
      if (bm0 > m0) {
        const float al0 = expf(__fsub_rn(m0, bm0));
        l0 = __fmul_rn(l0, al0);
#pragma unroll
        for (int n = 0; n < 8; ++n) o[n][0] = __fmul_rn(o[n][0], al0), o[n][1] = __fmul_rn(o[n][1], al0);
        m0 = bm0;
      }
      if (bm1 > m1) {
        const float al1 = expf(__fsub_rn(m1, bm1));
        l1 = __fmul_rn(l1, al1);
#pragma unroll
        for (int n = 0; n < 8; ++n) o[n][2] = __fmul_rn(o[n][2], al1), o[n][3] = __fmul_rn(o[n][3], al1);
        m1 = bm1;
      }
      if (dg == 0) make_p(m0, m1);
      bar_sync(bar_hg, 256);
    }
    l0 = __fadd_rn(l0, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g], red_l[kHH + g]), red_l[2 * kHH + g]), red_l[3 * kHH + g]));
    l1 = __fadd_rn(l1, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g + 8], red_l[kHH + g + 8]), red_l[2 * kHH + g + 8]),
                                 red_l[3 * kHH + g + 8]));
    if (b < 2) pv_block<true>(cod, scl, ps, lw, o);
    else pv_block<false>(cod, scl, ps, lw, o);

    if (b + 1 < cur.nb) {
      ++b;
      continue;
    }
    {  // finish the row: the sink (M = max(m, sink)), normalise, bf16, the inverse RoPE
      float a0, d0, a1, d1;
      latent::final_ml<latent::ExpE>(m0, l0, sk0, a0, d0);
      latent::final_ml<latent::ExpE>(m1, l1, sk1, a1, d1);
      const int dbase = 64 * lw + 16 * t;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float aa = hh ? a1 : a0, dd = hh ? d1 : d0;
        uint32_t wv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wv[i] = finish_pair(latent::final_o(o[2 * i][2 * hh], aa, dd), latent::final_o(o[2 * i + 1][2 * hh], aa, dd),
                              dbase + 2 * i, tb);
          wv[4 + i] = finish_pair(latent::final_o(o[2 * i][2 * hh + 1], aa, dd),
                                  latent::final_o(o[2 * i + 1][2 * hh + 1], aa, dd), dbase + 8 + 2 * i, tb);
        }
        if (A.a.xh) {  // P4760: the wo_a operand of these values instead of o
          xh_store(A, sm, cur.r, hg, hh, lw, dbase, wv, bar_hg);
        } else {
          uint4* dst = reinterpret_cast<uint4*>(A.a.o + (size_t)cur.r * A.a.ldo +
                                                (size_t)(kHH * hg + g + 8 * hh) * kD + dbase);
          dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
          dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
        }
      }
    }
    if (!nxt.nb) break;
    cur = nxt;
    nxt = next_item(A, cur.r);
    b = 0;
    tsl ^= 1;
  }
}

}  // namespace

void csa_attn_p4619(const CsaAttn& a, const CsaRow* rows, int M, cudaStream_t s) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(k_attn_pf32<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CUDA_CHECK(cudaFuncSetAttribute(k_attn_pf32<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    return n;
  }();
  if (M <= 0) return;
  if (a.comp && (a.ldi % 4 || a.ldi < kCsaListLd)) qlog::fail("csa", "P4619: list stride %d", a.ldi);
  const Args A{a, rows, M};
  const int G = std::max(1, std::min(M, nsm));
  if (patch::on(patch::csa_pf32x)) k_attn_pf32<true><<<G, kThreads, kSmem, s>>>(A);
  else k_attn_pf32<false><<<G, kThreads, kSmem, s>>>(A);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
