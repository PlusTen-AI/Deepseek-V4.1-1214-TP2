// csa.cu — DeepSeek-V4.1-Flash-1214 attention kernels (contract: csa.h; the indexer: indexer.cu).
#include "kernels/attn/csa.h"

#include <algorithm>
#include <cmath>

#include "core/log.h"
#include "kernels/attn/csa_dev.cuh"
#include "kernels/latent/dec.cuh"
#include "kernels/latent/keyfmt.cuh"
#include "kernels/latent/pf.cuh"
#include "model/patches.h"

namespace PLUS_NS {
namespace {

namespace kf = latent::kf;
constexpr int kD = kHeadDim;          // 512
constexpr int kNopeD = kD - kRope;    // 448
constexpr int kPairs = kRope / 2;     // 32
static_assert(kWinRowBytes == 528 && kCmpRowBytes == 288 && kIdxRowBytes == 68, "the official cache row formats");
static_assert(kWinRing >= kWindow + 16 && kCsaStateRows >= 32, "rings longer than a verify's rows");

// ---- RoPE tables ------------------------------------------------------------------------------------------------------
__global__ void k_rope_tab(const CsaRow* __restrict__ rows, float2* win, float2* cmp, float2* grp, float low,
                           float inv_span) {
  const int r = blockIdx.x, i = threadIdx.x;
  const CsaRow rw = rows[r];
  if (rw.slot < 0) return;
  if (win) {
    const float a = __fmul_rn(float(rw.pos), rope_freq(i, kRopeTheta, false, 0.f, 1.f));
    win[(size_t)r * kPairs + i] = make_float2(cosf(a), sinf(a));
  }
  if (cmp || grp) {
    const float f = rope_freq(i, kCmpRopeTheta, true, low, inv_span);
    if (cmp) {
      const float a = __fmul_rn(float(rw.pos), f);
      cmp[(size_t)r * kPairs + i] = make_float2(cosf(a), sinf(a));
    }
    if (grp) {
      const float a = __fmul_rn(float(max(rw.pos - 1, 0)), f);
      grp[(size_t)r * kPairs + i] = make_float2(cosf(a), sinf(a));
    }
  }
}

// q RoPE in place: grid (M, H), 32 threads = the pairs of dims 448 …
__global__ void k_q_rope(bf16* q, long ldq, const CsaRow* __restrict__ rows, const float2* __restrict__ cs) {
  const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
  if (rows[r].slot < 0) return;
  bf16* p = q + (size_t)r * ldq + (size_t)h * kD + kNopeD + 2 * i;
  float x0 = __bfloat162float(p[0]), x1 = __bfloat162float(p[1]);
  const float2 c = cs[(size_t)r * kPairs + i];
  rope2(x0, x1, c.x, c.y);
  *reinterpret_cast<uint32_t*>(p) = latent::pack2(x0, x1);
}

// ---- window rows: one warp a row (lane: dims 16l … 16l + 15) ----------------------------------------------------------
__global__ void __launch_bounds__(32) k_kv_rows(const bf16* __restrict__ kv, long ldkv, const bf16* __restrict__ normw,
                                               const CsaRow* __restrict__ rows, const float2* __restrict__ cs,
                                               uint8_t* staged) {
  const int r = blockIdx.x, lane = threadIdx.x;
  const CsaRow rw = rows[r];
  if (rw.slot < 0) return;
  float v[16];
  load16(kv + (size_t)r * ldkv + 16 * lane, v);
  if (normw) rms16_warp(v, normw + 16 * lane, lane);
  if (lane >= kNopeD / 16) rope16(v, (lane - kNopeD / 16) * 8, cs + (size_t)r * kPairs, false);
  kf::fp8x32_store16(staged + (size_t)r * kWinRowBytes, lane, v);
}

// ring store: one warp a row, 33 pieces of 16 B
__global__ void __launch_bounds__(32) k_ring_store(const uint8_t* __restrict__ staged, const CsaRow* __restrict__ rows,
                                                  RingView ring) {
  const int r = blockIdx.x, lane = threadIdx.x;
  const CsaRow rw = rows[r];
  if (rw.slot < 0 || rw.pos <= rw.pend - kWinRing) return;
  const uint4* src = reinterpret_cast<const uint4*>(staged + (size_t)r * kWinRowBytes);
  uint4* dst = reinterpret_cast<uint4*>(ring.at(rw.slot, rw.pos));
  for (int i = lane; i < kWinRowBytes / 16; i += 32) dst[i] = src[i];
}
// server.checkpoint_inside: every given row (the caller picks them)
__global__ void __launch_bounds__(32) k_ring_put(const uint8_t* __restrict__ staged, const CsaRow* __restrict__ rows,
                                                RingView ring) {
  const int r = blockIdx.x, lane = threadIdx.x;
  const CsaRow rw = rows[r];
  if (rw.slot < 0) return;
  const uint4* src = reinterpret_cast<const uint4*>(staged + (size_t)r * kWinRowBytes);
  uint4* dst = reinterpret_cast<uint4*>(ring.at(rw.slot, rw.pos));
  for (int i = lane; i < kWinRowBytes / 16; i += 32) dst[i] = src[i];
}

// ---- compressor: one CTA (4 warps) a row that closes a group ------------------------------------------------------------
// thread t: latent dims 4t … 4t + 3; warp w: wk outputs 32w … 32w + 31 (lane: inputs 16l … 16l + 15)
struct CmpArgs {
  int ratio;
  const float* kvs;
  const bf16* kv1;
  long ld;
  CmpW w;
  const CsaRow* rows;
  const float2* cs_cmp;
  const float2* cs_grp;
  CmpCache c;
};
__global__ void __launch_bounds__(128) k_cmp(CmpArgs a) {
  __shared__ float lat[kD];        // the latent (bf16 values) before RoPE
  __shared__ float kk[kIdxDim];    // the index key (bf16 values)
  __shared__ float red[4];
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const CsaRow rw = a.rows[r];
  if (rw.slot < 0 || (a.ratio == 2 && !(rw.pos & 1))) return;
  const int j = rw.pos / a.ratio;  // the entry this row closes
  // 1. the pooled (ratio 2) or plain (ratio 1) kv of dims 4t …, as bf16 values
  float v[4];
  if (a.ratio == 2) {
    const float* cur = a.kvs + (size_t)r * a.ld;
    const float* prv = rw.pos - 1 >= rw.p0  // the row of pos − 1: r0 + (pos − 1 − p0) = r − 1 (may be < 0: a lane)
                           ? a.kvs + (long)(rw.r0 + rw.pos - 1 - rw.p0) * a.ld
                           : a.c.state + rw.slot * a.c.state_stride + (size_t)(((rw.pos - 1) >> 1) & (kCsaStateRows - 1)) * 1024;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int d = 4 * tid + i;
      v[i] = pool2(prv[d], prv[kD + d], cur[d], cur[kD + d]);
    }
  } else {
    const bf16* x = a.kv1 + (size_t)r * a.ld + 4 * tid;
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = __bfloat162float(x[i]);
  }
  // 2. RMSNorm (compressor.norm) → bf16
  {
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) sq = __fadd_rn(sq, __fmul_rn(v[i], v[i]));
    sq = latent::warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    const float tot = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
    const float rs = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.f / kD), kEps));
#pragma unroll
    for (int i = 0; i < 4; i++)
      lat[4 * tid + i] = latent::rbf(__fmul_rn(__bfloat162float(a.w.norm[4 * tid + i]), __fmul_rn(v[i], rs)));
    __syncthreads();
  }
  // 3. index key: bf16(wk · latent) (128), RMSNorm (k_norm) → bf16
  {
    float xin[16];
#pragma unroll
    for (int i = 0; i < 16; i++) xin[i] = lat[16 * lane + i];
    for (int o = 32 * warp; o < 32 * warp + 32; o++) {
      float w16[16];
      load16(a.w.wk + (size_t)o * kD + 16 * lane, w16);
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) acc = __fmaf_rn(w16[i], xin[i], acc);
      acc = latent::warp_sum(acc);
      if (lane == 0) kk[o] = latent::rbf(acc);
    }
    __syncthreads();
    const float x = kk[tid];
    float sq = latent::warp_sum(__fmul_rn(x, x));
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    const float tot = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
    const float rs = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.f / kIdxDim), kEps));
    __syncthreads();
    kk[tid] = latent::rbf(__fmul_rn(__bfloat162float(a.w.knorm[tid]), __fmul_rn(x, rs)));
    __syncthreads();
  }
  // 4. RoPE of both at position j·ratio, then the rows (warp 0: the index key, warp 1: the compressed row)
  const float2* cs = (a.ratio == 2 ? a.cs_grp : a.cs_cmp) + (size_t)r * kPairs;
  if (warp == 0) {  // Fp4x32 of the index key: lane l values 4l … 4l + 3 (RoPE on 64 … 127: lanes 16 …)
    float kv4[4] = {kk[4 * lane], kk[4 * lane + 1], kk[4 * lane + 2], kk[4 * lane + 3]};
    if (lane >= 16) {
      const int p0 = 2 * (lane - 16);  // pairs p0, p0 + 1 of the rope half
      rope2(kv4[0], kv4[1], cs[p0].x, cs[p0].y);
      rope2(kv4[2], kv4[3], cs[p0 + 1].x, cs[p0 + 1].y);
#pragma unroll
      for (int i = 0; i < 4; i++) kv4[i] = latent::rbf(kv4[i]);
    }
    kf::fp4x32_store4(a.c.keys + rw.slot * a.c.key_stride + (size_t)j * kIdxRowBytes, lane, kv4);
  } else if (warp == 1) {  // Fp4x16 of the latent: lane l values 16l … 16l + 15 (RoPE on 448 …: lanes 28 …)
    float lv[16];
#pragma unroll
    for (int i = 0; i < 16; i++) lv[i] = lat[16 * lane + i];
    if (lane >= kNopeD / 16) rope16(lv, (lane - kNopeD / 16) * 8, cs, false);
    kf::fp4x16_store16(a.c.comp + rw.slot * a.c.comp_stride + (size_t)j * kCmpRowBytes, lane, lv);
  }
}
// the open-group records (ratio 2): even rows within 2·kCsaStateRows of their sequence's last position — kv ‖ score
__global__ void __launch_bounds__(256) k_cmp_state(const float* __restrict__ kvs, long ld,
                                                  const CsaRow* __restrict__ rows, CmpCache c) {
  const int r = blockIdx.x;
  const CsaRow rw = rows[r];
  if (rw.slot < 0 || (rw.pos & 1) || rw.pos <= rw.pend - 2 * kCsaStateRows) return;
  float* dst = c.state + rw.slot * c.state_stride + (size_t)((rw.pos >> 1) & (kCsaStateRows - 1)) * 1024;
  const float4* src = reinterpret_cast<const float4*>(kvs + (size_t)r * ld);
  reinterpret_cast<float4*>(dst)[threadIdx.x] = src[threadIdx.x];
}
// server.checkpoint_inside: every given even row's record into one page (the caller picks the rows)
__global__ void __launch_bounds__(256) k_cmp_state_put(const float* __restrict__ kvs, long ld,
                                                      const CsaRow* __restrict__ rows, float* __restrict__ state) {
  const int r = blockIdx.x;
  const CsaRow rw = rows[r];
  if (rw.slot < 0 || (rw.pos & 1)) return;
  float* dst = state + (size_t)((rw.pos >> 1) & (kCsaStateRows - 1)) * 1024;
  const float4* src = reinterpret_cast<const float4*>(kvs + (size_t)r * ld);
  reinterpret_cast<float4*>(dst)[threadIdx.x] = src[threadIdx.x];
}

// ---- attention: the latent library's skeletons with two key kinds ----------------------------------------------------
constexpr int kWinList = kWindow;                    // chunk 0: the window (128 entries)
constexpr int kList = kWinList + kCsaListLd;         // 640 entries a row
constexpr int kCmpBit = 1 << 30;                     // a compressed entry's code
struct AttnP {
  CsaAttn a;
  const CsaRow* rows;
  int M, nch;  // chunks a row: 1 (window only) | 5
};
__device__ __forceinline__ void out2(const AttnP& P, int r, int head, int d, float x0, float x1) {
  const CsaRow rw = P.rows[r];
  bf16* o = P.a.o + (size_t)r * P.a.ldo + (size_t)head * kD + d;
  if (rw.slot < 0) {
    *reinterpret_cast<uint32_t*>(o) = 0u;
    return;
  }
  x0 = latent::rbf(x0), x1 = latent::rbf(x1);  // sparse_attn's bf16 output
  if (d >= kNopeD) {                            // then its RoPE tail rotated back (inverse)
    const float2 c = P.a.cs[(size_t)r * kPairs + (d - kNopeD) / 2];
    rope2(x0, x1, c.x, -c.y);
  }
  *reinterpret_cast<uint32_t*>(o) = latent::pack2(x0, x1);
}
struct CsaPol {
  using Params = AttnP;
  struct Row {
    int slot, pos, p0, r0, lo, ncmp;  // lo: the first window position
  };
  using Exp = latent::ExpE;
  static constexpr int kQk = kD, kChunk = kWinList, kMaxList = kList, kKeyPad = kList;
  static constexpr bool kFp8 = true;
  static constexpr int kRowBytes = kWinRowBytes, kRowBytes2 = kCmpRowBytes;
  static constexpr float kScale = 0.044194173824159216f;  // 512^-0.5 (model.py softmax_scale)
  static constexpr int kOff = (kD + 8) * 2 - kWinRowBytes;  // both kinds' bytes at the slot's offset 512
  __device__ __forceinline__ static Row row(const AttnP& P, int r) {
    const CsaRow rw = P.rows[r];
    Row o;
    o.slot = rw.slot, o.pos = rw.pos, o.p0 = rw.p0, o.r0 = rw.r0;
    o.lo = max(max(rw.wlo, rw.pos - (kWindow - 1)), 0);
    o.ncmp = (P.a.comp && rw.slot >= 0) ? min(P.a.ldi, __ldg(P.a.cnt + r)) : 0;
    return o;
  }
  __device__ __forceinline__ static int pairs(const AttnP&) { return 1; }
  __device__ __forceinline__ static int chunks(const AttnP& P) { return P.nch; }
  __device__ __forceinline__ static int width(const AttnP& P, const Row& rw) {
    return rw.slot < 0 ? 0 : P.nch == 1 ? kWinList : kList;
  }
  __device__ __forceinline__ static int entry(const AttnP& P, const Row& rw, int r, int i, bool stream) {
    if (i < kWinList) {
      const int t = rw.lo + i;
      return t <= rw.pos ? t : -1;
    }
    const int j = i - kWinList;
    if (j >= rw.ncmp) return -1;
    const int* p = P.a.idx + (size_t)r * P.a.ldi + j;
    const int e = stream ? __ldcs(p) : __ldg(p);
    return e < 0 ? -1 : (e | kCmpBit);
  }
  __device__ __forceinline__ static int code(const AttnP& P, const Row& rw, int r, int i) {
    return entry(P, rw, r, i, false);
  }
  __device__ __forceinline__ static int kind(int code) { return code >> 30; }
  __device__ __forceinline__ static const void* key(const AttnP& P, const Row& rw, int code) {
    if (code & kCmpBit)
      return P.a.comp + rw.slot * P.a.comp_stride + (size_t)(code & (kCmpBit - 1)) * kCmpRowBytes;
    if (code >= rw.p0) return P.a.staged + (long)(rw.r0 + code - rw.p0) * kWinRowBytes;
    return P.a.ring.at(rw.slot, code);
  }
  __device__ __forceinline__ static const void* dummy(const AttnP& P) { return P.a.q; }
  __device__ __forceinline__ static const bf16* q(const AttnP& P, int r, int head) {
    return P.a.q + (size_t)r * P.a.ldq + (size_t)head * kD;
  }
  __device__ __forceinline__ static void expand(bf16* row, int lane) { kf::fp8x32_expand<kOff>(row, lane); }
  __device__ __forceinline__ static void expand2(bf16* row, int lane) { kf::fp4x16_expand<kOff>(row, lane); }
  // chunk-fold (decode / verify): the final with the sink
  __device__ __forceinline__ static void dec_head(const AttnP& P, int, int hs, int h, float m, float l, float& a,
                                                  float& b, int&) {
    latent::final_ml<Exp>(m, l, P.a.sink[16 * hs + h], a, b);
  }
  __device__ __forceinline__ static void dec_out2(const AttnP& P, int r, int hs, int h, int d, float v0, float v1,
                                                  float a, float b, int) {
    out2(P, r, 16 * hs + h, d, latent::final_o(v0, a, b), latent::final_o(v1, a, b));
  }
  __device__ __forceinline__ static void fold_out(const AttnP& P, int r, int hs, int h, int d, float4 v, float m,
                                                  float l, bool) {
    float a, den;
    latent::final_ml<Exp>(m, l, P.a.sink[16 * hs + h], a, den);
    out2(P, r, 16 * hs + h, d, latent::final_o(v.x, a, den), latent::final_o(v.y, a, den));
    out2(P, r, 16 * hs + h, d + 2, latent::final_o(v.z, a, den), latent::final_o(v.w, a, den));
  }
  // one pass (prefill): o · c, c = e^(ref − m) · e^(m − M) / (l·e^(m − M) + e^(sink − M)) (no keys: 0)
  __device__ __forceinline__ static bool listed(const AttnP&) { return true; }
  __device__ __forceinline__ static void window(const AttnP&, const Row&, int& st, int& nk) { st = 0, nk = 0; }
  __device__ __forceinline__ static int pf_code(const AttnP& P, const Row& rw, int r, int i) {
    return entry(P, rw, r, i, true);
  }
  __device__ __forceinline__ static float pf_head(const AttnP& P, int, int hs, int h, float m, float l, float rp) {
    const float e = m == -INFINITY ? 0.f : expf(__fsub_rn(rp, m));
    float a, den;
    latent::final_ml<Exp>(m, l, P.a.sink[16 * hs + h], a, den);
    return a < 0.f ? 0.f : __fmul_rn(e, __fdiv_rn(a, den));
  }
  __device__ __forceinline__ static void pf_out2(const AttnP& P, int r, int hs, int h, int d, float x0, float x1) {
    out2(P, r, 16 * hs + h, d, x0, x1);
  }
};
static_assert(CsaPol::kOff == latent::dec::row_stride<CsaPol>() * 2 - latent::row_bytes_max<CsaPol>() &&
                  CsaPol::kOff == 512,
              "both key kinds at the skeleton's offset of the longer row: byte 512 of a 1040-byte slot");

// P4616 dec_keys: the decode kind's key rows (k_dec) through CsaPolK — the same bytes into the same slots and the same
// values, so the same bits; only where the time went (test_attn decprof: lane-0 clock stamps of k_dec):
//   1  a list entry's row resolved once, at the compaction (its code: the ring row t mod rows, | kStgBit the step's
//      staged row t − p0, | kCmpBit the compressed entry; the row's ring / compressed / staged bases in Row), so the
//      skeleton's issue loop reads a base + index · row bytes a 16-byte piece instead of RingView::at's division and
//      the window / staged choice a piece (group 1's issue was ~4.9K cycles of a window tile, on the turn chain)
//   2  the compressed rows (Fp4x16) widened by cvt.rn.f16x2.e2m1x2 (exact, as P4612's widening) instead of keyfmt's
//      e2m1_val — its three-way branch a nibble ran ~15K cycles a 32-row tile in group 0, the whole CTA waiting on it.
//      e2m1 · e4m3 is exact in fp32 either way (≤ 6 significant bits), so the bf16 of the product is the same
template <int V>
struct CsaPolK : CsaPol {
  static constexpr bool kRes = (V & 1) != 0, kHw = (V & 2) != 0;
  static constexpr int kStgBit = 1 << 29, kIdxMask = kStgBit - 1;
  struct Row : CsaPol::Row {
    const uint8_t* cb;  // this slot's compressed rows
    const uint8_t* rb;  // this slot's ring
    const uint8_t* sb;  // the staged row of the sequence's first step row (r0; may lie before staged: lanes)
  };
  __device__ __forceinline__ static Row row(const AttnP& P, int r) {
    Row o;
    static_cast<CsaPol::Row&>(o) = CsaPol::row(P, r);
    if constexpr (kRes) {
      const int s = max(o.slot, 0);
      o.cb = P.a.comp ? P.a.comp + s * P.a.comp_stride : nullptr;
      o.rb = P.a.ring.base + s * P.a.ring.stride;
      o.sb = P.a.staged + (long)o.r0 * kWinRowBytes;
    }
    return o;
  }
  __device__ __forceinline__ static int code(const AttnP& P, const Row& rw, int r, int i) {
    const int c = CsaPol::entry(P, rw, r, i, false);
    if constexpr (kRes)
      if (c >= 0 && !(c & kCmpBit)) return c >= rw.p0 ? (c - rw.p0) | kStgBit : c % P.a.ring.rows;
    return c;
  }
  __device__ __forceinline__ static const void* key(const AttnP& P, const Row& rw, int code) {
    if constexpr (kRes) {
      if (code & kCmpBit) return rw.cb + (size_t)(code & kIdxMask) * kCmpRowBytes;
      if (code & kStgBit) return rw.sb + (size_t)(code & kIdxMask) * kWinRowBytes;
      return rw.rb + (size_t)code * P.a.ring.row;
    }
    return CsaPol::key(P, rw, code);
  }
  __device__ __forceinline__ static void expand2(bf16* row, int lane) {
    if constexpr (kHw) {  // keyfmt fp4x16_expand's reads, values and writes; the nibbles by cvt e2m1x2 → f16x2
      uint8_t* b = reinterpret_cast<uint8_t*>(row);
      const uint2 x = *reinterpret_cast<const uint2*>(b + kOff + 8 * lane);
      const float s = kf::e4m3_val(b[kOff + 256 + lane]);
      __syncwarp();
      uint32_t w[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        uint32_t h;
        asm("{.reg .b8 lo; cvt.u8.u32 lo, %1; cvt.rn.f16x2.e2m1x2 %0, lo;}" : "=r"(h) : "r"(((i < 4 ? x.x : x.y) >> (8 * (i & 3))) & 0xFFu));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
        w[i] = latent::pack2(__fmul_rn(f.x, s), __fmul_rn(f.y, s));
      }
      *reinterpret_cast<uint4*>(b + 32 * lane) = make_uint4(w[0], w[1], w[2], w[3]);
      *reinterpret_cast<uint4*>(b + 32 * lane + 16) = make_uint4(w[4], w[5], w[6], w[7]);
      __syncwarp();
    } else {
      CsaPol::expand2(row, lane);
    }
  }
};
using CsaPolD = CsaPolK<3>;  // P4616 on

// decode pieces a row: one wave of 48 CTAs, ≤ the chunks (a row's bits do not depend on it)
int pieces(int M, int nch) { return M >= 48 ? 1 : std::max(1, std::min(nch, 48 / M)); }

#include "kernels/attn/p4907_dec.cuh"  // P4907 dec_qrope (inside this namespace: AttnP, CsaPol, pieces)

template <class Pol>
void dec_launch(const AttnP& P, int M, float* ws, size_t ws_bytes, cudaStream_t s) {
  constexpr int smem = int(sizeof(latent::dec::Smem<Pol, false>));
  static const bool init = [] {
    CUDA_CHECK(cudaFuncSetAttribute(latent::k_dec<Pol, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)init;
  int G = pieces(M, P.nch);
  if (G > 1 && (!ws || ws_bytes < latent::dec::ws_bytes(M, P.nch))) G = 1;
  latent::k_dec<Pol, false><<<M * G, 256, smem, s>>>(P, G, ws);
  CUDA_CHECK(cudaGetLastError());
  if (G == 1) return;
  cudaLaunchConfig_t f = {};
  f.gridDim = dim3(M * 32);
  f.blockDim = dim3(128);
  f.stream = s;
  cudaLaunchAttribute fa[1];
  fa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  fa[0].val.programmaticStreamSerializationAllowed = 1;
  f.attrs = fa;
  f.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&f, latent::k_dec_fold<Pol>, P, ws));
}

}  // namespace

void csa_rope_tables(const CsaRow* rows, int M, float2* win, float2* cmp, float2* grp, cudaStream_t s) {
  if (M <= 0) return;
  // model.py precompute_freqs_cis' YaRN band in Python doubles (dim 64, original_seq_len 65536, base 160000, β 32 / 1):
  // low = max(floor(d(32)), 0), high = min(ceil(d(1)), 63), ramp = (i − low) · fl(1 / max(high − low, 1e-3)) (torch
  // divides by a Python scalar as a multiply by its fp32 reciprocal)
  static const float2 band = [] {
    const double dim = kRope, orig = kRopeOrig, base = kCmpRopeTheta;
    auto corrected = [&](double rot) { return dim * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    const double lo = std::max(std::floor(corrected(kBetaFast)), 0.0);
    const double hi = std::min(std::ceil(corrected(kBetaSlow)), dim - 1);
    return make_float2(float(lo), 1.0f / float(std::max(hi - lo, 1e-3)));
  }();
  k_rope_tab<<<M, kPairs, 0, s>>>(rows, win, cmp, grp, band.x, band.y);
  CUDA_CHECK(cudaGetLastError());
}

void csa_q_rope(bf16* q, long ldq, int H, const CsaRow* rows, const float2* cs, int M, cudaStream_t s) {
  if (M <= 0) return;
  k_q_rope<<<dim3(M, H), kPairs, 0, s>>>(q, ldq, rows, cs);
  CUDA_CHECK(cudaGetLastError());
}

void csa_kv_rows(const bf16* kv, long ldkv, const bf16* normw, const CsaRow* rows, const float2* cs, int M,
                 uint8_t* staged, cudaStream_t s) {
  if (M <= 0) return;
  k_kv_rows<<<M, 32, 0, s>>>(kv, ldkv, normw, rows, cs, staged);
  CUDA_CHECK(cudaGetLastError());
}

void csa_ring_store(const uint8_t* staged, const CsaRow* rows, int M, RingView ring, cudaStream_t s) {
  if (M <= 0) return;
  k_ring_store<<<M, 32, 0, s>>>(staged, rows, ring);
  CUDA_CHECK(cudaGetLastError());
}

void csa_ring_put(const uint8_t* staged, const CsaRow* rows, int M, RingView ring, cudaStream_t s) {
  if (M <= 0) return;
  k_ring_put<<<M, 32, 0, s>>>(staged, rows, ring);
  CUDA_CHECK(cudaGetLastError());
}

void csa_cmp_state_put(const float* kvs, long ld, const CsaRow* rows, int M, float* state, cudaStream_t s) {
  if (M <= 0) return;
  k_cmp_state_put<<<M, 256, 0, s>>>(kvs, ld, rows, state);
  CUDA_CHECK(cudaGetLastError());
}

void csa_compress(int ratio, const float* kvs, const bf16* kv1, long ld, const CmpW& w, const CsaRow* rows,
                  const float2* cs_cmp, const float2* cs_grp, int M, CmpCache c, cudaStream_t s) {
  if (M <= 0) return;
  if (ratio != 1 && ratio != 2) qlog::fail("csa", "compress: ratio %d", ratio);
  CmpArgs a{ratio, kvs, kv1, ld, w, rows, cs_cmp, cs_grp, c};
  k_cmp<<<M, 128, 0, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
  if (ratio == 2) {
    k_cmp_state<<<M, 256, 0, s>>>(kvs, ld, rows, c);
    CUDA_CHECK(cudaGetLastError());
  }
}

size_t csa_attn_ws_bytes(int M) { return latent::dec::ws_bytes(std::max(M, 1), kList / kWinList); }

void csa_attn(const CsaAttn& a, const CsaRow* rows, int M, bool prefill, float* ws, size_t ws_bytes, cudaStream_t s) {
  if (M <= 0) return;
  const AttnP P{a, rows, M, a.comp ? kList / kWinList : 1};
  const bool p32 = patch::on(patch::csa_pf32) || patch::on(patch::csa_pf32x);
  if (a.xh && !(prefill && patch::on(patch::csa_pf) && p32)) qlog::fail("csa", "P4760: xh output needs P4619 / P4620");
  if (a.q_raw && prefill) qlog::fail("csa", "P4907: an unrotated q is the decode kind's only");
  if (prefill && patch::on(patch::csa_pf)) {
    (p32 ? csa_attn_p4619 : csa_attn_p4612)(a, rows, M, s);
    return;
  }
  if (prefill) {
    constexpr int smem = int(sizeof(latent::pf::Smem<CsaPol, false>));
    static const bool init = [] {
      CUDA_CHECK(cudaFuncSetAttribute(latent::k_pf<CsaPol, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      smem));
      return true;
    }();
    (void)init;
    // CPA: key rows by cp.async pieces (no bulk-copy driver routine: dev.cuh cp_async16_hint)
    latent::k_pf<CsaPol, false, true><<<M, latent::pf::threads<CsaPol>(), smem, s>>>(P);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (a.q_raw) {  // P4907 dec_qrope: q unrotated — k_dec7 rotates it at its load (same bits)
    if (patch::on(patch::dec_keys)) p4907::launch<CsaPolD>(P, M, ws, ws_bytes, s);
    else p4907::launch<CsaPol>(P, M, ws, ws_bytes, s);
    return;
  }
  if (patch::on(patch::dec_keys)) dec_launch<CsaPolD>(P, M, ws, ws_bytes, s);
  else dec_launch<CsaPol>(P, M, ws, ws_bytes, s);
}

}  // namespace PLUS_NS
