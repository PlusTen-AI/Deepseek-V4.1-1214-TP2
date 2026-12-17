// p4612_csa_pf.cu — P4612 csa_pf: the prefill-kind attention (csa.h csa_attn, prefill = true) in the form of Pico's
// prefill sparse attention (DeepSeekV4.1-Flash-Pico ds41f engine/kernels/prefill_attn.cu + pa_common.cuh, MIT,
// Copyright (c) 2026 Andy Shu — ported to this engine's rows, caches and 32 heads a rank; NOTICE).
//
// What it computes is csa.h's attention (model.py Attention.forward 766-783, kernel.py sparse_attn 310-403): a row's
// keys are its window positions max(wlo, pos − 127, 0) … pos and its compressed entries idx[r][0 … cnt[r]), every key
// the full 512 dims (Fp8x32 window rows, Fp4x16 compressed rows: code × scale, exact), scale 512^-0.5, an online
// softmax over blocks of 64 keys with P rounded to bf16 for P·V (fp32 sums of the unrounded P, as kernel.py), the
// per-head sink in the denominator (latent::final_ml: M = max(m, sink)), o = bf16, then the inverse RoPE of dims
// 448 … 511 at pos. The prefill rule: deterministic and batch-invariant (a row's bits depend on its own
// q, keys and list only), its own tiling — not the decode kernel's bits; G1 --pf gates it.
//
// Form (Pico's): an item is (row, 16-head half) — MMA M = 16 heads. A block's keys stay packed in shared memory
// (cp.async, two stages) and every warp widens just its operands to f16 in registers (cvt e4m3x2 / e2m1x2 → f16x2,
// times the scale in f16: exact for these formats in f16's normal range; q and P are bf16 values, exact in f16 there).
// The 8 warps split a 64-key block twice:
//   QK  warp w = (kg = w >> 1, dg = w & 1): keys 16kg … +15 over dims 256dg … +255, q in registers (k dims permuted so
//       a lane reads 64 contiguous code bits a key); the two dim halves add their partial scores through shared memory
//   PV  warp w: output dims 64w … +63 for all 64 keys, P (bf16-rounded, as f16) from shared memory
// A lazy reference max: P is taken against the current reference m and only when a block's max exceeds m + 8 does the
// CTA move m (o and l rescaled, P retaken) — P ≤ e^8, bf16 rounding of P is relative, so the same values up to the
// rounding of the rescale. One CTA (≈ 98 KB of shared memory) an SM walks its items: G CTAs (even), CTA c takes items
// c, c + G, … — the head half fixed a CTA (c & 1), the two halves of a row on neighbouring CTAs at the same time (the
// row's keys come from L2 for the second). Each row runs 2 window blocks + ⌈cnt / 64⌉ compressed blocks (Pico: always
// kmax / 64); the next block's keys and the next row's q, list and RoPE table are prefetched under the current block.
#include <algorithm>
#include <cmath>
#include <cuda_fp16.h>

#include "core/log.h"
#include "kernels/attn/csa.h"
#include "kernels/attn/csa_dev.cuh"
#include "kernels/latent/math.cuh"

namespace PLUS_NS {
namespace {

// ---- device helpers (Pico pa_common.cuh) ------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 16 bytes global → shared, zero-filled when !pred (the source then not read)
__device__ __forceinline__ void cp16(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p))
               : "memory");
}
// D += A (16×16 f16, row) · B (16×8 f16, col), fp32 accumulate
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t v) {  // two e4m3 (low byte first) → f16x2, exact
  uint32_t r;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e2m1x2_h2(uint32_t v) {  // two e2m1 (one byte, low nibble first) → f16x2, exact
  uint32_t r;
  asm("{.reg .b8 lo; cvt.u8.u32 lo, %1; cvt.rn.f16x2.e2m1x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t ue8m0_h(uint32_t e) {  // 2^(e − 127) as f16 bits (exact down to 2^-24, else 0)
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
constexpr int kHH = 16;             // heads an item
constexpr int kThreads = 256;
constexpr int kBlk = 64;            // keys a block
constexpr float kLazy = 8.0f;       // P may reach e^8 before the reference max moves
constexpr float kScale = 0.044194173824159216f;  // 512^-0.5 (model.py softmax_scale)
constexpr int kCodeB = kBlk * 512;  // a block's codes: 512 B (fp8) or 256 B (fp4) a key row
constexpr int kSclB = kBlk * 32;    // scales: 16 B (fp8) or 32 B (fp4) a key
constexpr int kPS = kBlk + 8;       // P row stride (halves)
constexpr int kOffCode = 0;
constexpr int kOffScl = kOffCode + 2 * kCodeB;
constexpr int kOffValid = kOffScl + 2 * kSclB;
constexpr int kOffQ = kOffValid + 2 * kBlk;
constexpr int kOffTk = kOffQ + kHH * kD * 2;
constexpr int kOffSx = kOffTk + kCsaListLd * 4;
constexpr int kOffRed = kOffSx + 8 * 32 * 8 * 4;
constexpr int kOffP = kOffRed + 2 * 4 * kHH * 4;
constexpr int kOffTab = kOffP + kHH * kPS * 2;  // the row's output RoPE table (32 float2), two slots
constexpr int kSmem = kOffTab + 2 * (kRope / 2) * 8;
static_assert(kSmem <= 101376, "GB10 shared memory a block");
static_assert(kWinRowBytes == 528 && kCmpRowBytes == 288 && kWindow == 2 * kBlk && kCsaListLd % kBlk == 0,
              "Fp8x32 rows [512 codes][16 UE8M0], Fp4x16 rows [256 codes][32 e4m3], two window blocks");

// 16-byte chunk c of key row k: the low three chunk bits XORed with k and with bit 3 of c (conflict-free QK and PV)
__device__ __forceinline__ int swz(int k, int c) { return c ^ ((k ^ ((c >> 2) & 2)) & 7); }
__device__ __forceinline__ int qswz(int h, int c) { return c ^ (((c >> 3) ^ (h << 2)) & 7); }

struct Args {
  CsaAttn a;
  const CsaRow* rows;
  int items;  // 2·M
};
struct RI {  // an item: row r, its row fields, its blocks (0: none — the walk's end)
  int v, r, slot, pos, p0, r0, lo, ncmp, nb;
};
__device__ __forceinline__ RI item(const Args& A, int v) {
  RI x{};
  x.v = v;
  if (v >= A.items) return x;  // nb 0
  x.r = v >> 1;
  const CsaRow rw = A.rows[x.r];
  x.slot = rw.slot, x.pos = rw.pos, x.p0 = rw.p0, x.r0 = rw.r0;
  x.lo = max(max(rw.wlo, rw.pos - (kWindow - 1)), 0);
  x.ncmp = (A.a.comp && rw.slot >= 0) ? min(A.a.ldi, __ldg(A.a.cnt + x.r)) : 0;
  x.nb = rw.slot < 0 ? 0 : 2 + (x.ncmp + kBlk - 1) / kBlk;
  return x;
}
// the next real item after v (padding rows' items: written as zeros by the prologue)
__device__ __forceinline__ RI next_item(const Args& A, int v) {
  RI x = item(A, v + gridDim.x);
  while (x.v < A.items && x.nb == 0) x = item(A, x.v + gridDim.x);
  return x;
}

// block b of item x into stage st: b < 2 the window (positions pos − 127 + 64b + k from lo on), else list entries
// 64(b − 2) + k. Invalid keys zero-filled (scores masked; zero codes keep P·V finite).
__device__ __forceinline__ void issue_block(const Args& A, uint8_t* sm, const RI& x, int b, int st) {
  const int tid = threadIdx.x;
  uint8_t* cod = sm + kOffCode + st * kCodeB;
  uint8_t* scl = sm + kOffScl + st * kSclB;
  uint8_t* val = sm + kOffValid + st * kBlk;
  const uint8_t* dummy = reinterpret_cast<const uint8_t*>(A.a.q);
  if (b < 2) {
    const int c = tid & 31;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int k = (tid >> 5) + 8 * it, kp = x.pos - (kWindow - 1) + kBlk * b + k;
      const bool ok = kp >= x.lo;
      const uint8_t* row = !ok ? dummy
                           : kp >= x.p0 ? A.a.staged + (long)(x.r0 + kp - x.p0) * kWinRowBytes
                                        : A.a.ring.at(x.slot, kp);
      cp16(cod + k * 512 + swz(k, c) * 16, row + c * 16, ok);
      if (c == 0) {
        cp16(scl + k * 32, row + 512, ok);
        val[k] = ok;
      }
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOffTk) + kBlk * (b - 2);
    const int c = tid & 15;
    int es[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 4) + 16 * it;
      es[it] = kBlk * (b - 2) + k < x.ncmp ? tk[k] : -1;
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 4) + 16 * it;
      const bool ok = es[it] >= 0;
      const uint8_t* row = ok ? A.a.comp + x.slot * A.a.comp_stride + (size_t)es[it] * kCmpRowBytes : dummy;
      cp16(cod + k * 512 + swz(k, c) * 16, row + c * 16, ok);
      if (c < 2) cp16(scl + k * 32 + c * 16, row + 256 + c * 16, ok);
      if (c == 0) val[k] = ok;
    }
  }
}
// item x's q (its 16 heads) and its output RoPE table into table slot `slot`
__device__ __forceinline__ void issue_q(const Args& A, uint8_t* sm, const RI& x, int slot) {
  const uint8_t* src = reinterpret_cast<const uint8_t*>(A.a.q + (size_t)x.r * A.a.ldq + (size_t)(kHH * (x.v & 1)) * kD);
  for (int i = threadIdx.x; i < kHH * 64; i += kThreads)
    cp16(sm + kOffQ + (i >> 6) * 1024 + qswz(i >> 6, i & 63) * 16, src + i * 16, true);
  if (threadIdx.x < kRope / 4)
    cp16(sm + kOffTab + slot * kRope * 4 + threadIdx.x * 16,
         reinterpret_cast<const uint8_t*>(A.a.cs + (size_t)x.r * (kRope / 2)) + threadIdx.x * 16, true);
}
__device__ __forceinline__ void issue_tk(const Args& A, uint8_t* sm, const RI& x) {
  const int* src = A.a.idx + (size_t)x.r * A.a.ldi;
  const int n4 = (x.ncmp + 3) >> 2;  // (the list's rows are 16-byte aligned: ldi a multiple of 4)
  for (int i = threadIdx.x; i < n4; i += kThreads) cp16(sm + kOffTk + i * 16, src + i * 4, true);
}

// q fragments of warp half dg: k-step s holds dims 256dg + 64t + 4s … +3 (pairs at MMA k 2t / 2t + 8) of heads g
// (a0, a2) and g + 8 (a1, a3); q is csa_q_rope's bf16 (RoPE'd already), f16 here
__device__ __forceinline__ void load_q(const uint8_t* sm, int dg, uint32_t (&qa)[16][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = 32 * dg + 8 * t + i;
      const uint4 v = *reinterpret_cast<const uint4*>(sm + kOffQ + h * 1024 + qswz(h, c) * 16);
      qa[2 * i][hh] = pack_h2(latent::bf_lo(v.x), latent::bf_hi(v.x));
      qa[2 * i][2 + hh] = pack_h2(latent::bf_lo(v.y), latent::bf_hi(v.y));
      qa[2 * i + 1][hh] = pack_h2(latent::bf_lo(v.z), latent::bf_hi(v.z));
      qa[2 * i + 1][2 + hh] = pack_h2(latent::bf_lo(v.w), latent::bf_hi(v.w));
    }
  }
}

// partial scores of keys 16kg … +15 (n-tiles j: keys 16kg + 8j + g) over dims 256dg … +255
template <bool FP8>
__device__ __forceinline__ void qk_block(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                         const uint32_t (&qa)[16][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 512;
    if constexpr (FP8) {  // 64 bytes: dims 64t … +63 of the half; UE8M0 a 32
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
        mma_f16(acc[j], qa[s], hmul2(e4m3x2_h2(wd), hs), hmul2(e4m3x2_h2(wd >> 16), hs));
      }
    } else {  // 32 bytes: dims 64t … +63 of the half, the low nibble first; e4m3 a 16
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
        mma_f16(acc[j], qa[s], hmul2(e2m1x2_h2(wd), hs[s >> 2]), hmul2(e2m1x2_h2(wd >> 8), hs[s >> 2]));
      }
    }
  }
}

// O[16 heads][dims 64w … +63] += P[16][64] V[64][…]: n-tile n, column c ↔ dim 64w + 8c + n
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
    if constexpr (FP8) {  // 8 bytes a key: dims 64w + 8g … +7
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
    } else {  // 4 bytes a key: dims 64w + 8g … +7
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sb[i] = scl[ks[i] * 32 + 4 * w + (g >> 1)];
      }
      const uint32_t s01 = e4m3x2_h2(sb[0] | sb[1] << 8), s23 = e4m3x2_h2(sb[2] | sb[3] << 8);
      // byte i of e: (nibble 2i of key a, nibble 2i of key b); of od: nibbles 2i + 1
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

// o (bf16) of dims (d, d + 1), then the inverse RoPE on dims 448 … 511 of the bf16 values (csa.cu out2)
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, int d, const float2* tb) {
  x0 = latent::rbf(x0), x1 = latent::rbf(x1);
  if (d >= kNopeD) {
    const float2 c = tb[(d - kNopeD) >> 1];
    rope2(x0, x1, c.x, -c.y);
  }
  return latent::pack2(x0, x1);
}

__global__ void __launch_bounds__(kThreads, 1) k_attn_pf(Args A) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + kOffSx);
  float* red_m = reinterpret_cast<float*>(sm + kOffRed);
  float* red_l = red_m + 4 * kHH;
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOffP);
  const int hs = blockIdx.x & 1;  // this CTA's head half (gridDim.x even)
  // padding rows of this CTA's items: o = 0
  for (int v = blockIdx.x; v < A.items; v += gridDim.x) {
    const int r = v >> 1;
    if (A.rows[r].slot >= 0) continue;
    uint4* dst = reinterpret_cast<uint4*>(A.a.o + (size_t)r * A.a.ldo + (size_t)(kHH * hs) * kD);
    for (int i = tid; i < kHH * kD / 8; i += kThreads) dst[i] = make_uint4(0, 0, 0, 0);
  }
  RI cur = item(A, blockIdx.x);
  if (cur.v < A.items && cur.nb == 0) cur = next_item(A, cur.v);
  if (cur.nb == 0) return;
  RI nxt = next_item(A, cur.v);
  const float sk0 = __ldg(A.a.sink + kHH * hs + g), sk1 = __ldg(A.a.sink + kHH * hs + g + 8);
  issue_q(A, sm, cur, 0);
  issue_block(A, sm, cur, 0, 0);
  cp_commit();

  uint32_t qa[16][4];
  float o[8][4];
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // heads g, g + 8 (every warp keeps the same copy)
  int b = 0, tsl = 0;
  for (int it = 0;; ++it) {
    const int st = it & 1;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOffTab + tsl * kRope * 4);
    cp_wait_all();
    __syncthreads();
    if (b == 0) {
      load_q(sm, dg, qa);
#pragma unroll
      for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
      m0 = m1 = -1e30f;
      l0 = l1 = 0.f;
    }
    // prefetch the next block (this item's, else the next item's first); with block 0 this item's list (first read by
    // block 1's prefetch of block 2), with block 1 the next item's q (this item's was read at block 0)
    if (b + 1 < cur.nb) issue_block(A, sm, cur, b + 1, st ^ 1);
    else if (nxt.nb) issue_block(A, sm, nxt, 0, st ^ 1);
    if (b == 0 && cur.ncmp > 0) issue_tk(A, sm, cur);
    if (b == 1 && nxt.nb) issue_q(A, sm, nxt, tsl ^ 1);
    cp_commit();

    const uint8_t* cod = sm + kOffCode + st * kCodeB;
    const uint8_t* scl = sm + kOffScl + st * kSclB;
    const uint8_t* val = sm + kOffValid + st * kBlk;
    float s[2][4];
    if (b < 2) qk_block<true>(cod, scl, kg, dg, qa, s);
    else qk_block<false>(cod, scl, kg, dg, qa, s);
    {  // the two dim halves of a key group add their partial scores (in warp order: the dg 0 half first)
      float* mine = sx + (w * 32 + lane) * 8;
      *reinterpret_cast<float4*>(mine) = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
      *reinterpret_cast<float4*>(mine + 4) = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
      bar_sync(1 + kg, 64);
      const float* oth = sx + ((w ^ 1) * 32 + lane) * 8;
      const float4 o0 = *reinterpret_cast<const float4*>(oth), o1 = *reinterpret_cast<const float4*>(oth + 4);
      const float os[2][4] = {{o0.x, o0.y, o0.z, o0.w}, {o1.x, o1.y, o1.z, o1.w}};
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) s[j][e] = dg == 0 ? __fadd_rn(s[j][e], os[j][e]) : __fadd_rn(os[j][e], s[j][e]);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = 16 * kg + 8 * j + 2 * t + (e & 1);
        s[j][e] = val[key] ? __fmul_rn(s[j][e], kScale) : -INFINITY;
        if (e < 2) mx0 = fmaxf(mx0, s[j][e]);
        else mx1 = fmaxf(mx1, s[j][e]);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    if (dg == 0 && t == 0) {
      red_m[kg * kHH + g] = mx0;
      red_m[kg * kHH + g + 8] = mx1;
    }
    // P = e^(s − m) rounded to bf16 into ps (as f16; dim half 0 writes), block sums of the unrounded P into red_l
    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float e0 = expf(__fsub_rn(s[j][0], mm0)), e1 = expf(__fsub_rn(s[j][1], mm0));
        const float e2 = expf(__fsub_rn(s[j][2], mm1)), e3 = expf(__fsub_rn(s[j][3], mm1));
        sum0 = __fadd_rn(__fadd_rn(sum0, e0), e1);
        sum1 = __fadd_rn(__fadd_rn(sum1, e2), e3);
        if (dg == 0) {
          const int col = 16 * kg + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_h2(latent::rbf(e0), latent::rbf(e1));
          *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_h2(latent::rbf(e2), latent::rbf(e3));
        }
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (dg == 0 && t == 0) {
        red_l[kg * kHH + g] = sum0;
        red_l[kg * kHH + g + 8] = sum1;
      }
    };
    if (b > 0) make_p(m0, m1);
    if (__syncthreads_or(b == 0 || mx0 > m0 + kLazy || mx1 > m1 + kLazy)) {  // rare after block 0: move the max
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
      make_p(m0, m1);
      __syncthreads();
    }
    l0 = __fadd_rn(l0, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g], red_l[kHH + g]), red_l[2 * kHH + g]), red_l[3 * kHH + g]));
    l1 = __fadd_rn(l1, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g + 8], red_l[kHH + g + 8]), red_l[2 * kHH + g + 8]),
                                 red_l[3 * kHH + g + 8]));
    if (b < 2) pv_block<true>(cod, scl, ps, w, o);
    else pv_block<false>(cod, scl, ps, w, o);

    if (b + 1 < cur.nb) {
      ++b;
      continue;
    }
    {  // finish the item: the sink (M = max(m, sink)), normalise, bf16, the inverse RoPE
      float a0, d0, a1, d1;
      latent::final_ml<latent::ExpE>(m0, l0, sk0, a0, d0);
      latent::final_ml<latent::ExpE>(m1, l1, sk1, a1, d1);
      const int dbase = 64 * w + 16 * t;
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
        uint4* dst = reinterpret_cast<uint4*>(A.a.o + (size_t)cur.r * A.a.ldo + (size_t)(kHH * hs + g + 8 * hh) * kD +
                                              dbase);
        dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
      }
    }
    if (!nxt.nb) break;
    cur = nxt;
    nxt = next_item(A, cur.v);
    b = 0;
    tsl ^= 1;
  }
}

}  // namespace

void csa_attn_p4612(const CsaAttn& a, const CsaRow* rows, int M, cudaStream_t s) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(k_attn_pf, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    return n;
  }();
  if (M <= 0) return;
  if (a.comp && (a.ldi % 4 || a.ldi < kCsaListLd)) qlog::fail("csa", "P4612: list stride %d", a.ldi);
  Args A{a, rows, 2 * M};
  const int G = std::max(2, std::min(2 * M, nsm & ~1));
  k_attn_pf<<<G, kThreads, kSmem, s>>>(A);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
