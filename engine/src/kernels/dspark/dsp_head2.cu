// dsp_head2.cu — P3350 dsp_head2: the DSpark draft head in two steps, and P3351's chain-step form (contract and
// numerics: dspark.h "P3350"). The technique (a low-bit copy of the EXL3 head in the operand basis read whole, the best
// words read again with more bits) is ArcFlash's 0218 / PLI Labs' 0245 (Apache-2.0); written anew for this drafter:
// fp16 steps, the candidates taken a chain step after the Markov bias and the P811 noise, refined on the unrounded
// operand, a fixed order of every sum (deterministic, batch invariant).
#include "kernels/dspark/dspark.h"

#include <algorithm>
#include <type_traits>

#include "core/log.h"
#include "kernels/dspark/dsp_mk.cuh"
#include "kernels/sample/gumbel.cuh"

namespace PLUS_NS {
namespace {

constexpr int kK = 5120;                  // the head's input
constexpr int kG = kK / 64;               // groups of 64 k (80)
constexpr int kCh = kK / 256;             // chunks of 4 groups (20)
constexpr int kPiece = 1024 + 128;        // a tile's chunk: [16 words][4 lanes][4 groups] u32 codes ‖ [16][4] fp16 sc
constexpr int kTile = kCh * kPiece;       // a tile of 16 words: 23,040 B
constexpr int kRestW = kK / 16;           // a word's rest u64s (320)
constexpr int kMaxP = kH2MaxB * kDspBlock / 8;  // n-tiles of 8 rows (5)
constexpr int kStT = 256;
constexpr float kHad = 0.088388347648f;   // 1/√128 as the EXL3 kernels write it

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__host__ __device__ __forceinline__ size_t piece(int v, int ch) { return size_t(v >> 4) * kTile + size_t(ch) * kPiece; }
__device__ __forceinline__ float h_at(uint32_t w, int hi) {
  return __half2float(__ushort_as_half((unsigned short)(hi ? w >> 16 : w & 0xffffu)));
}
// candidate order: a above b (gumbel::above), an absent one (id < 0) below every present one
__device__ __forceinline__ bool better(float a, int ia, float b, int ib) {
  if (ib < 0) return ia >= 0;
  if (ia < 0) return false;
  return gumbel::above(a, ia, b, ib);
}

// ---- the copy --------------------------------------------------------------------------------------------------------
// T [n][5120] fp32 of a slice of n words: per k row, H128 over each 128-word block of W' (fp32 butterflies, strides
// 1 … 64), × 1/√128 × svh (exl3_ref.py linear: y = H128(xh @ W') · HAD_SCALE · svh). A warp a (k, block): lane l
// holds words 4 l … 4 l + 3 of the block.
__global__ void __launch_bounds__(256) k_turn(const half* wp, int n, const half* svh, float* T) {
  const int lane = threadIdx.x & 31, k = blockIdx.y * 8 + (threadIdx.x >> 5), c0 = blockIdx.x * 128 + 4 * lane;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = __half2float(wp[size_t(k) * n + c0 + j]);
  float a, b;
  a = v[0], b = v[1], v[0] = a + b, v[1] = a - b;
  a = v[2], b = v[3], v[2] = a + b, v[3] = a - b;
  a = v[0], b = v[2], v[0] = a + b, v[2] = a - b;
  a = v[1], b = v[3], v[1] = a + b, v[3] = a - b;
#pragma unroll
  for (int t = 1; t < 32; t <<= 1)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], t);
      v[j] = (lane & t) ? o - v[j] : v[j] + o;
    }
#pragma unroll
  for (int j = 0; j < 4; j++) T[size_t(c0 + j) * kK + k] = v[j] * kHad * __half2float(svh[c0 + j]);
}
// a warp a (word, group): 2 values a lane (weight c = 2 lane + j); the coarse step the best of 7 cuts of the group's
// max (by squared error), the fine step the rest's max / 7.5 rounded up to fp16
__global__ void __launch_bounds__(256) k_pack(const float* T, int n, int v0, uint8_t* code, uint64_t* rest, half* fine) {
  const int lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (i >= n * kG) return;
  const int vl = i / kG, g = i % kG, v = v0 + vl;
  float x[2];
#pragma unroll
  for (int j = 0; j < 2; j++) x[j] = T[size_t(vl) * kK + 64 * g + 2 * lane + j];
  const float top = warp_max(fmaxf(fabsf(x[0]), fabsf(x[1])));
  const float cut[7] = {1.f, .8f, .65f, .55f, .45f, .38f, .33f};
  float be = INFINITY;
  half bs = __float2half_rn(0.f);
  for (int c = 0; c < 7; c++) {
    const half sh = __float2half_rn(top * cut[c] / 1.5f);
    const float st = __half2float(sh);
    float e = 0.f;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const float q = st > 0.f ? fminf(fmaxf(rintf(x[j] / st + 1.5f), 0.f), 3.f) : 1.f;
      const float d = x[j] - (q - 1.5f) * st;
      e += d * d;
    }
    e = warp_sum(e);
    if (e < be) be = e, bs = sh;
  }
  const float st = __half2float(bs);
  uint32_t t[2];
  float d[2];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const float q = st > 0.f ? fminf(fmaxf(rintf(x[j] / st + 1.5f), 0.f), 3.f) : 1.f;
    t[j] = uint32_t(q), d[j] = x[j] - (q - 1.5f) * st;
  }
  const half fh = __float2half_ru(warp_max(fmaxf(fabsf(d[0]), fabsf(d[1]))) / 7.5f);
  const float ft = __half2float(fh);
  uint32_t cw[4] = {0, 0, 0, 0}, rl[4] = {0, 0, 0, 0}, rh[4] = {0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const uint32_t r = ft > 0.f ? uint32_t(fminf(fmaxf(rintf(d[j] / ft + 7.5f), 0.f), 15.f)) : 7u;
    const int c = 2 * lane + j, l4 = (c >> 2) & 3, bb = c & 3, q = c >> 4, nb = 4 * (4 * q + bb);
#pragma unroll
    for (int l = 0; l < 4; l++)
      if (l == l4) {
        cw[l] |= t[j] << (8 * bb + 2 * q);
        if (nb < 32) rl[l] |= r << nb;
        else rh[l] |= r << (nb - 32);
      }
  }
#pragma unroll
  for (int l = 0; l < 4; l++)
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      cw[l] |= __shfl_xor_sync(0xffffffffu, cw[l], o);
      rl[l] |= __shfl_xor_sync(0xffffffffu, rl[l], o);
      rh[l] |= __shfl_xor_sync(0xffffffffu, rh[l], o);
    }
  if (lane == 0) {
    const int ch = g >> 2, jg = g & 3;
    uint8_t* p = code + piece(v, ch);
#pragma unroll
    for (int l = 0; l < 4; l++) {
      reinterpret_cast<uint32_t*>(p)[(v & 15) * 16 + 4 * l + jg] = cw[l];
      if (rest) rest[size_t(v) * kRestW + ch * 16 + 4 * l + jg] = uint64_t(rh[l]) << 32 | rl[l];
    }
    reinterpret_cast<half*>(p + 1024)[(v & 15) * 4 + jg] = bs;
    if (fine) fine[size_t(v) * kG + g] = fh;
  }
}

// P3353 dsp_h2r8: the refinement's int8 rows — per (word, group of 64) s = fp16(max|T| / 127) rounded up, q = rn(T / s)
// in ±127; a warp a (word, group), 2 values a lane
__global__ void __launch_bounds__(256) k_pack8(const float* T, int n, int v0, int8_t* t8, half* s8) {
  const int lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (i >= n * kG) return;
  const int vl = i / kG, g = i % kG, v = v0 + vl;
  const float x0 = T[size_t(vl) * kK + 64 * g + 2 * lane], x1 = T[size_t(vl) * kK + 64 * g + 2 * lane + 1];
  const half sh = __float2half_ru(warp_max(fmaxf(fabsf(x0), fabsf(x1))) / 127.f);
  const float st = __half2float(sh);
  const int q0 = st > 0.f ? max(-127, min(127, __float2int_rn(x0 / st))) : 0;
  const int q1 = st > 0.f ? max(-127, min(127, __float2int_rn(x1 / st))) : 0;
  char2 o;
  o.x = char(q0), o.y = char(q1);
  reinterpret_cast<char2*>(t8 + size_t(v) * kK + 64 * g)[lane] = o;
  if (lane == 0) s8[size_t(v) * kG + g] = sh;
}

// ---- the operand rows --------------------------------------------------------------------------------------------------
// 16 lanes a (row, group): lane l holds k = 4 l … 4 l + 3 of the group (quarter l >> 2, lane slot l & 3 of the MMA)
__global__ void __launch_bounds__(256) k_quant(const half* xh, int M, int R, uint32_t* xq, float2* xs) {
  const int t = threadIdx.x, pi = blockIdx.x * 16 + (t >> 4), l = t & 15;  // (R · 80 pairs: whole blocks of 16)
  const int r = pi / kG, g = pi % kG;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  if (r < M) {
    const uint2 u = *reinterpret_cast<const uint2*>(xh + size_t(r) * kK + 64 * g + 4 * l);
    v[0] = h_at(u.x, 0), v[1] = h_at(u.x, 1), v[2] = h_at(u.y, 0), v[3] = h_at(u.y, 1);
  }
  float top = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int o = 8; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
  const float st = __fmul_rn(fmaxf(top, 1e-12f), 1.f / 127.f), inv = __fdiv_rn(1.f, st);
  int sum = 0;
  uint32_t w = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int z = max(-127, min(127, __float2int_rn(__fmul_rn(v[j], inv))));
    sum += z;
    w |= uint32_t(z & 255) << (8 * j);
  }
#pragma unroll
  for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  xq[(size_t(r) * kG + g) * 16 + (l & 3) * 4 + (l >> 2)] = w;
  if (l == 0) xs[size_t(g) * R + r] = make_float2(st, __fmul_rn(__fmul_rn(-1.5f, float(sum)), st));
}

// ---- the scan --------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void mma_u8s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int P>
constexpr int ks_of() { return P <= 2 ? 1 : P <= 4 ? 2 : 4; }
template <int P>
constexpr int rs_of() { return (kG / ks_of<P>()) * 16 + 16; }  // a row's u32 stride in shared memory (+16: no bank pairs)
template <int P>
constexpr size_t smem_of() { return size_t(8 * P) * rs_of<P>() * 4 + size_t(kG / ks_of<P>()) * 8 * P * 8; }

// a CTA: part h = blockIdx.y of the k range (chunks [h · 20 / KS, (h + 1) · 20 / KS)), its rows' operand in shared
// memory, warps over tiles of 16 words; lane (w8, l4) holds words w8 and w8 + 8, rows 8 p + 2 l4 (+1) of n-tile p
template <int P>
__global__ void __launch_bounds__(256) k_scan(const uint32_t* xq, const float2* xs, const uint8_t* code, int ntile,
                                              float* out, long pstride, int M, int Vp) {
  constexpr int R = 8 * P, KS = ks_of<P>(), Gp = kG / KS, CP = kCh / KS, RS = rs_of<P>();
  extern __shared__ __align__(16) uint32_t dyn[];
  uint32_t* q = dyn;
  float2* sx = reinterpret_cast<float2*>(dyn + size_t(R) * RS);
  const int h = blockIdx.y;
  for (int i = threadIdx.x; i < R * Gp * 4; i += 256) {
    const int r = i / (Gp * 4), rem = i % (Gp * 4);
    reinterpret_cast<uint4*>(q)[r * (RS / 4) + rem] = reinterpret_cast<const uint4*>(xq)[(size_t(r) * kG + h * Gp) * 4 + rem];
  }
  for (int i = threadIdx.x; i < Gp * R; i += 256) sx[i] = xs[size_t(h * Gp) * R + i];
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, w8 = lane >> 2, l4 = lane & 3;
  float* o = out + size_t(h) * pstride;
  for (int tile = blockIdx.x * 8 + warp; tile < ntile; tile += gridDim.x * 8) {
    const uint8_t* at = code + size_t(tile) * kTile + size_t(h) * CP * kPiece;
    float acc[P][4], qp[P][4], hp[P][4], res[P][4];
#pragma unroll
    for (int p = 0; p < P; p++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[p][i] = 0.f, qp[p][i] = 0.f, hp[p][i] = 0.f, res[p][i] = 0.f;
    auto ld = [&](int k, uint4& ca, uint4& cb, uint2& sa, uint2& sb) {
      const uint8_t* p = at + size_t(k) * kPiece;
      ca = *reinterpret_cast<const uint4*>(p + 64 * w8 + 16 * l4);
      cb = *reinterpret_cast<const uint4*>(p + 64 * (w8 + 8) + 16 * l4);
      sa = *reinterpret_cast<const uint2*>(p + 1024 + 8 * w8);
      sb = *reinterpret_cast<const uint2*>(p + 1024 + 8 * (w8 + 8));
    };
    uint4 na0, nb0, na1, nb1;
    uint2 ta0, tb0, ta1, tb1;
    ld(0, na0, nb0, ta0, tb0);
    if (CP > 1) ld(1, na1, nb1, ta1, tb1);
#pragma unroll 1
    for (int k = 0; k < CP; k++) {
      const uint4 wa = na0, wb = nb0;
      const uint2 ga = ta0, gb = tb0;
      na0 = na1, nb0 = nb1, ta0 = ta1, tb0 = tb1;
      if (k + 2 < CP) ld(k + 2, na1, nb1, ta1, tb1);
      const uint32_t ua[4] = {wa.x, wa.y, wa.z, wa.w}, ub[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int gl = 4 * k + j;
        const uint32_t x = ua[j], y = ub[j], m = 0x03030303u;
        const float fa = h_at(j < 2 ? ga.x : ga.y, j & 1), fb = h_at(j < 2 ? gb.x : gb.y, j & 1);
#pragma unroll
        for (int p = 0; p < P; p++) {
          const uint4 z = *reinterpret_cast<const uint4*>(q + (8 * p + w8) * RS + gl * 16 + 4 * l4);
          int c[4] = {0, 0, 0, 0};
          mma_u8s8(c, x & m, y & m, (x >> 2) & m, (y >> 2) & m, z.x, z.y);
          mma_u8s8(c, (x >> 4) & m, (y >> 4) & m, (x >> 6) & m, (y >> 6) & m, z.z, z.w);
          const float4 s = *reinterpret_cast<const float4*>(sx + gl * R + 8 * p + 2 * l4);
          acc[p][0] = __fadd_rn(acc[p][0], __fmul_rn(fa, __fadd_rn(__fmul_rn(float(c[0]), s.x), s.y)));
          acc[p][1] = __fadd_rn(acc[p][1], __fmul_rn(fa, __fadd_rn(__fmul_rn(float(c[1]), s.z), s.w)));
          acc[p][2] = __fadd_rn(acc[p][2], __fmul_rn(fb, __fadd_rn(__fmul_rn(float(c[2]), s.x), s.y)));
          acc[p][3] = __fadd_rn(acc[p][3], __fmul_rn(fb, __fadd_rn(__fmul_rn(float(c[3]), s.z), s.w)));
        }
      }
      const int ch = h * CP + k;
      if ((ch + 1) % 5 == 0) {  // a quarter ends: (Q0 + Q1) + (Q2 + Q3) whatever KS is
        const int qi = ch / 5;
#pragma unroll
        for (int p = 0; p < P; p++)
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float qv = acc[p][i];
            if (KS == 4) {
              res[p][i] = qv;
            } else if (!(qi & 1)) {
              qp[p][i] = qv;
            } else {
              const float hv = __fadd_rn(qp[p][i], qv);
              if (KS == 2) res[p][i] = hv;
              else if (qi == 1) hp[p][i] = hv;
              else res[p][i] = __fadd_rn(hp[p][i], hv);
            }
            acc[p][i] = 0.f;
          }
      }
    }
#pragma unroll
    for (int p = 0; p < P; p++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = 8 * p + 2 * l4 + (i & 1), v = tile * 16 + w8 + (i & 2) * 4;
        if (r < M && v < Vp) o[size_t(r) * Vp + v] = res[p][i];
      }
  }
}

int g_scan_ctas[kMaxP + 1];  // CTAs a part (dsp_h2_init: all of a part's CTAs resident at once)
bool g_h2_init = false;

// ---- the chain step ----------------------------------------------------------------------------------------------------
constexpr int kStG = 32;   // rows a warp group (a lane a row)
// groups a warp: 2 (127 CTAs at 64 640 rows; ≤ 80 registers at ≤ 4 sequences: 3 CTAs an SM, one wave on 48 SMs). u4:
// 3 groups a warp with 4-row chunks (85 CTAs, 2 an SM) was slower at B 4 (P3350 + P3351 chain 622 µs vs this form's
// 522, u2) — the step is bound by each warp's sequential rows, not by its loads
constexpr int st_gw(int) { return 2; }
int st_parts(int Vp, int) {
  return std::max(1, ((Vp + kStG - 1) / kStG + (kStT / 32) * 2 - 1) / ((kStT / 32) * 2));
}
int st_parts(int Vp) { return st_parts(Vp, 1); }  // (the largest grid: workspaces)

__device__ __forceinline__ float comb(const float* p, int KS, long ps, size_t at) {
  if (KS == 1) return p[at];
  if (KS == 2) return __fadd_rn(p[at], p[ps + at]);
  return __fadd_rn(__fadd_rn(p[at], p[ps + at]), __fadd_rn(p[2 * ps + at], p[3 * ps + at]));
}

// a CTA's 512 rows (8 warps × 2 groups of 32): z' = comb + the row's bias (dsp_mk.cuh: the lane's E values in
// registers; W8: P3351's rows, L2 policy keep), its score (P811's noise; greedy rows z'), then warp b: the CTA's kH2KC
// best of row b → cand
template <int NB, bool W8>
__global__ void __launch_bounds__(kStT) k_step(const float* parts, int KS, long pstride, float* z, long ldz, int B,
                                               const int* prev, int ps, const bf16* E, const void* W, const float* w8s,
                                               int Vp, int rev, int off, const float* temp, const uint64_t* seed,
                                               const uint64_t* ctr, float2* cand, int keep) {
  using Row = dspmk::Row<W8>;
  constexpr int GW = st_gw(NB), NS = (kStT / 32) * GW * kStG;  // a CTA's rows (512 or 768)
  __shared__ float e[NB][kDspMarkov];
  __shared__ float sc[NB];
  __shared__ bool smp[NB];
  __shared__ uint64_t sd[NB], ct[NB];
  __shared__ float ss[NB][NS];
  __shared__ int si[NB][NS];
  for (int i = threadIdx.x; i < B * kDspMarkov; i += kStT)
    e[i / kDspMarkov][i % kDspMarkov] = __bfloat162float(E[size_t(prev[(i / kDspMarkov) * ps]) * kDspMarkov + i % kDspMarkov]);
  for (int i = threadIdx.x; i < NB * NS; i += kStT) ss[i / NS][i % NS] = -INFINITY, si[i / NS][i % NS] = -1;
  if (threadIdx.x < B) {
    const float t = temp[threadIdx.x];
    smp[threadIdx.x] = t > 0.f;
    sc[threadIdx.x] = t > 0.f ? __fdiv_rn(1.44269504088896341f, t) : 0.f;
    sd[threadIdx.x] = seed[threadIdx.x], ct[threadIdx.x] = ctr[threadIdx.x];
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wg = blockIdx.x * (kStT / 32) + w, nw = gridDim.x * (kStT / 32);
  const int ng = (Vp + kStG - 1) / kStG;
  float er[NB][8];
#pragma unroll
  for (int b = 0; b < NB; b++)
#pragma unroll
    for (int k = 0; k < 8; k++) er[b][k] = e[b][8 * lane + k];
  const uint64_t pol = W8 ? dspmk::policy(keep) : 0;
  int slot = 0;
  for (int g = wg; g < ng; g += nw, slot++) {
    const int i0 = g * kStG, nj = min(kStG, Vp - i0);
    float mine[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) mine[b] = 0.f;
    // rows in chunks of CK (1: the next row's load ahead of this row's sums — u2's form)
    constexpr int CK = 1;
    typename Row::T cur[CK], nx[CK];
    float cs[CK], ns[CK];
#pragma unroll
    for (int u = 0; u < CK; u++)
      if (u < nj) {
        const int v = rev ? Vp - 1 - (i0 + u) : i0 + u;
        cur[u] = Row::load(W, v, lane, pol), cs[u] = W8 ? w8s[v] : 1.f;
      }
    for (int j0 = 0; j0 < nj; j0 += CK) {
#pragma unroll
      for (int u = 0; u < CK; u++)
        if (j0 + CK + u < nj) {
          const int v = rev ? Vp - 1 - (i0 + j0 + CK + u) : i0 + j0 + CK + u;
          nx[u] = Row::load(W, v, lane, pol), ns[u] = W8 ? w8s[v] : 1.f;
        }
#pragma unroll
      for (int u = 0; u < CK; u++)
        if (j0 + u < nj) {
          float wf[8];
          Row::unpack(cur[u], wf);
#pragma unroll
          for (int b = 0; b < NB; b++)
            if (b < B) {
              const float sb = Row::bias(wf, er[b], cs[u]);
              if (lane == j0 + u) mine[b] = sb;
            }
        }
#pragma unroll
      for (int u = 0; u < CK; u++) cur[u] = nx[u], cs[u] = ns[u];
    }
    if (lane < nj) {
      const int v = rev ? Vp - 1 - (i0 + lane) : i0 + lane, id = off + v, at = (w * GW + slot) * kStG + lane;
#pragma unroll
      for (int b = 0; b < NB; b++)
        if (b < B) {
          const size_t zi = size_t(b) * ldz + v;
          const float x = __fadd_rn(comb(parts, KS, pstride, zi), mine[b]);
          z[zi] = x;
          ss[b][at] = smp[b] ? gumbel::score(x, sc[b], gumbel::noise(sd[b], ct[b], id)) : x;
          si[b][at] = id;
        }
    }
  }
  __syncthreads();
  if (w < B) {  // warp b: the CTA's kH2KC best of row b (NS / 32 entries a lane)
    const int b = w;
    float lv[NS / 32];
    int li[NS / 32];
#pragma unroll
    for (int k = 0; k < NS / 32; k++) lv[k] = ss[b][lane + 32 * k], li[k] = si[b][lane + 32 * k];
    for (int kk = 0; kk < kH2KC; kk++) {
      float bv = -INFINITY;
      int bi = -1, bk = -1;
#pragma unroll
      for (int k = 0; k < NS / 32; k++)
        if (better(lv[k], li[k], bv, bi)) bv = lv[k], bi = li[k], bk = k;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
      }
#pragma unroll
      for (int k = 0; k < NS / 32; k++)
        if (k == bk && li[k] == bi && bi >= 0) li[k] = -1, lv[k] = -INFINITY;
      if (lane == 0) cand[(size_t(b) * gridDim.x + blockIdx.x) * kH2KC + kk] = make_float2(bv, __int_as_float(bi));
    }
  }
}

// ---- the refinement ----------------------------------------------------------------------------------------------------
constexpr int kRfT = 512;
// the order of better() as one 64-bit key (larger = better; 0 = absent): the score's sortable bits (NaN the largest),
// then the lower id
__device__ __forceinline__ uint64_t cand_key(float s, int id) {
  if (id < 0) return 0;
  uint32_t u = __float_as_uint(s);
  u = s != s ? 0xffffffffu : (u & 0x80000000u ? ~u : u | 0x80000000u);
  return uint64_t(u) << 32 | uint32_t(0xffffffffu - uint32_t(id));
}
// a word's value from code + rest (2 + 4 bits) on x (fp16, shared memory): per group a = Σ x (c − 1.5), r = Σ x (n − 7.5),
// acc += sc · a + sf · r; lane l the u32s l, l + 32, … (every load issued before the sums); the xor tree
__device__ __forceinline__ float dot6(const uint8_t* code, const uint64_t* rest, const half* fine, const half* x, int v,
                                      int lane) {
  constexpr int NT = kRestW / 32;
  uint32_t cw[NT];
  unsigned short sch[NT], sfh[NT];
  uint64_t rw[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    const int idx = lane + 32 * t, ch = idx >> 4, l4 = (idx >> 2) & 3, jg = idx & 3;
    const uint8_t* p = code + piece(v, ch);
    cw[t] = reinterpret_cast<const uint32_t*>(p)[(v & 15) * 16 + 4 * l4 + jg];
    sch[t] = reinterpret_cast<const unsigned short*>(p + 1024)[(v & 15) * 4 + jg];
    rw[t] = rest[size_t(v) * kRestW + idx];
    sfh[t] = reinterpret_cast<const unsigned short*>(fine)[size_t(v) * kG + 4 * ch + jg];
  }
  float acc = 0.f;
#pragma unroll
  for (int t = 0; t < NT; t++) {
    const int idx = lane + 32 * t, ch = idx >> 4, l4 = (idx >> 2) & 3, jg = idx & 3, g = 4 * ch + jg;
    float a = 0.f, r = 0.f;
#pragma unroll
    for (int qq = 0; qq < 4; qq++) {
      const uint2 u = *reinterpret_cast<const uint2*>(x + 64 * g + 16 * qq + 4 * l4);
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const float xv = h_at(b < 2 ? u.x : u.y, b & 1);
        const float cb = float((cw[t] >> (8 * b + 2 * qq)) & 3u) - 1.5f;
        const float nb = float(uint32_t(rw[t] >> (4 * (4 * qq + b))) & 15u) - 7.5f;
        a = __fmaf_rn(xv, cb, a), r = __fmaf_rn(xv, nb, r);
      }
    }
    acc = __fmaf_rn(__half2float(__ushort_as_half(sch[t])), a, acc);
    acc = __fmaf_rn(__half2float(__ushort_as_half(sfh[t])), r, acc);
  }
  return warp_sum(acc);
}
// P3353: from the int8 rows — lane l the 16-byte pieces l, l + 32, … (k = 16 idx …, group idx / 4): acc += s8 · Σ x q
__device__ __forceinline__ float dot8(const int8_t* t8, const half* s8, const half* x, int v, int lane) {
  constexpr int NT = kK / 16 / 32;
  uint4 q[NT];
  unsigned short sh[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    const int idx = lane + 32 * t;
    q[t] = reinterpret_cast<const uint4*>(t8 + size_t(v) * kK)[idx];
    sh[t] = reinterpret_cast<const unsigned short*>(s8)[size_t(v) * kG + (idx >> 2)];
  }
  float acc = 0.f;
#pragma unroll
  for (int t = 0; t < NT; t++) {
    const int idx = lane + 32 * t;
    const int8_t* qb = reinterpret_cast<const int8_t*>(&q[t]);
    const uint4 u0 = reinterpret_cast<const uint4*>(x + 16 * idx)[0], u1 = reinterpret_cast<const uint4*>(x + 16 * idx)[1];
    const uint32_t xu[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float a = 0.f;
#pragma unroll
    for (int k = 0; k < 16; k++) a = __fmaf_rn(h_at(xu[k >> 1], k & 1), float(qb[k]), a);
    acc = __fmaf_rn(__half2float(__ushort_as_half(sh[t])), a, acc);
  }
  return warp_sum(acc);
}
// a CTA a row b: the nc candidates' keys sorted (bitonic, 512 threads, descending), the kH2KR best refined (a warp
// 2 of them: code + rest or P3353's int8 rows, + the bias by k_step's chain), the row's GumbelRec over them
template <bool W8>
__global__ void __launch_bounds__(kRfT) k_refine(DspHead2 h, int r8, const half* xh, long ldxh, int nc, const int* prev,
                                                 int ps, const bf16* E, const void* W, const float* w8s, int off,
                                                 const float* temp, const uint64_t* seed, const uint64_t* ctr,
                                                 const float2* cand, GumbelRec* rec, int keep) {
  using Row = dspmk::Row<W8>;
  const int b = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  __shared__ uint64_t key[kRfT];
  __shared__ __align__(16) half xs[kK];
  __shared__ float rz[kH2KR], rsc[kH2KR];
  {
    const float2 c = threadIdx.x < nc ? cand[size_t(b) * nc + threadIdx.x] : make_float2(-INFINITY, __int_as_float(-1));
    key[threadIdx.x] = cand_key(c.x, __float_as_int(c.y));
  }
  for (int i = threadIdx.x; i < kK / 8; i += kRfT)
    reinterpret_cast<uint4*>(xs)[i] = reinterpret_cast<const uint4*>(xh + size_t(b) * ldxh)[i];
  float er[8];
  {
    const bf16* ep = E + size_t(prev[b * ps]) * kDspMarkov + 8 * lane;
#pragma unroll
    for (int k = 0; k < 8; k++) er[k] = __bfloat162float(ep[k]);
  }
  __syncthreads();
  for (int k = 2; k <= kRfT; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int i = threadIdx.x, ixj = i ^ j;
      if (ixj > i) {
        const uint64_t x = key[i], y = key[ixj];
        if ((x < y) == ((i & k) == 0)) key[i] = y, key[ixj] = x;
      }
      __syncthreads();
    }
  const float t = temp[b];
  const bool sm = t > 0.f;
  const float c = sm ? __fdiv_rn(1.44269504088896341f, t) : 0.f;
  const uint64_t pol = W8 ? dspmk::policy(keep) : 0;
  for (int k = w; k < kH2KR; k += kRfT / 32) {
    const uint64_t kv = key[k];
    if (!kv) continue;
    const int id = int(0xffffffffu - uint32_t(kv)), v = id - off;
    const float ex = r8 ? dot8(h.t8, h.s8, xs, v, lane) : dot6(h.code, h.rest, h.fine, xs, v, lane);
    float wf[8];
    Row::unpack(Row::load(W, v, lane, pol), wf);
    const float mk = Row::bias(wf, er, W8 ? w8s[v] : 1.f);
    const float x = __fadd_rn(ex, mk);
    if (lane == 0) rz[k] = x, rsc[k] = sm ? gumbel::score(x, c, gumbel::noise(seed[b], ctr[b], id)) : x;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    GumbelRec a{-INFINITY, -1, -INFINITY, -1};
    for (int k = 0; k < kH2KR; k++) {
      const uint64_t kv = key[k];
      if (!kv) continue;
      const int id = int(0xffffffffu - uint32_t(kv));
      if (a.aid < 0 || gumbel::above(rz[k], id, a.ax, a.aid)) a.ax = rz[k], a.aid = id;
      if (sm && (a.gid < 0 || gumbel::above(rsc[k], id, a.gs, a.gid))) a.gs = rsc[k], a.gid = id;
    }
    rec[b] = a;
  }
}

void ok(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) qlog::fail("dspark", "%s: %s", what, cudaGetErrorString(e));
}

template <int P>
void scan_init(int sms) {
  CUDA_CHECK(cudaFuncSetAttribute(k_scan<P>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_of<P>())));
  int occ = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_scan<P>, 256, smem_of<P>()));
  g_scan_ctas[P] = std::max(1, sms * std::max(occ, 1) / ks_of<P>());
}
template <int P>
void scan_run(const DspHead2& h, const uint32_t* xq, const float2* xs, int M, float* out, long pstride, cudaStream_t s) {
  k_scan<P><<<dim3(g_scan_ctas[P], ks_of<P>()), 256, smem_of<P>(), s>>>(xq, xs, h.code, h.Vp / 16, out, pstride, M, h.Vp);
}

}  // namespace

size_t dsp_h2_bytes(int Vp) { return size_t(Vp / 16) * kTile + size_t(Vp) * kRestW * 8 + size_t(Vp) * kG * 2; }
size_t dsp_h2_code_bytes(int Vp) { return size_t(Vp / 16) * kTile; }
size_t dsp_h2_r8_bytes(int Vp) { return size_t(Vp) * kK + size_t(Vp) * kG * 2; }

void dsp_h2_init() {
  if (g_h2_init) return;
  int dev = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  scan_init<1>(sms), scan_init<2>(sms), scan_init<3>(sms), scan_init<4>(sms), scan_init<5>(sms);
  g_h2_init = true;
}

void dsp_h2_build(const Exl3Lin& head, DspHead2& h, cudaStream_t s) {
  if (head.in != kK || head.out % 128 || head.bits < 4 || head.bits > 8 || !h.code || !h.rest != !h.fine ||
      !h.t8 != !h.s8 || (!h.rest && !h.t8))
    qlog::fail("dspark", "head2: the head slice is %d × %d at %d bits (want 5120 × 128 n)", head.in, head.out, head.bits);
  h.Vp = head.out;
  const int Vp = head.out, n = 2048, kt = kK / 16;
  const size_t tb = size_t(32) * head.bits;  // bytes a 16 × 16 tile
  void *tr = nullptr, *wp = nullptr, *T = nullptr;
  CUDA_CHECK(cudaMalloc(&tr, size_t(kt) * (n / 16) * tb));
  CUDA_CHECK(cudaMalloc(&wp, size_t(kK) * n * 2));
  CUDA_CHECK(cudaMalloc(&T, size_t(n) * kK * 4));
  for (int c0 = 0; c0 < Vp; c0 += n) {
    const int nn = std::min(n, Vp - c0);
    CUDA_CHECK(cudaMemcpy2DAsync(tr, size_t(nn / 16) * tb, reinterpret_cast<const uint8_t*>(head.trellis) + size_t(c0 / 16) * tb,
                                 size_t(Vp / 16) * tb, size_t(nn / 16) * tb, kt, cudaMemcpyDeviceToDevice, s));
    Exl3Lin sl = head;
    sl.out = nn, sl.trellis = static_cast<const uint16_t*>(tr), sl.svh = head.svh + c0;
    exl3_reconstruct(sl, static_cast<half*>(wp), s);
    k_turn<<<dim3(nn / 128, kK / 8), 256, 0, s>>>(static_cast<const half*>(wp), nn, head.svh + c0, static_cast<float*>(T));
    ok("head2 turn");
    k_pack<<<(nn * kG + 7) / 8, 256, 0, s>>>(static_cast<const float*>(T), nn, c0, h.code, h.rest, h.fine);
    ok("head2 pack");
    if (h.t8) {
      k_pack8<<<(nn * kG + 7) / 8, 256, 0, s>>>(static_cast<const float*>(T), nn, c0, h.t8, h.s8);
      ok("head2 pack8");
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaFree(tr), cudaFree(wp), cudaFree(T);
}

int dsp_h2_parts(int M) {
  const int P = (M + 7) / 8;
  return P <= 2 ? 1 : P <= 4 ? 2 : 4;
}
size_t dsp_h2_xq_bytes(int M) { return size_t((M + 7) / 8 * 8) * kG * 16 * 4; }
size_t dsp_h2_xs_bytes(int M) { return size_t((M + 7) / 8 * 8) * kG * 8; }

void dsp_h2_quant(const half* xh, int M, uint32_t* xq, float2* xs, cudaStream_t s) {
  if (M <= 0) return;
  const int R = (M + 7) / 8 * 8;
  k_quant<<<R * kG / 16, 256, 0, s>>>(xh, M, R, xq, xs);
  ok("head2 quant");
}

void dsp_h2_scan(const DspHead2& h, const uint32_t* xq, const float2* xs, int M, float* out, long pstride,
                 cudaStream_t s) {
  if (M <= 0) return;
  if (!g_h2_init) dsp_h2_init();
  const int P = (M + 7) / 8;
  if (P > kMaxP) qlog::fail("dspark", "head2 scan: %d rows > %d", M, kMaxP * 8);
  switch (P) {
    case 1: scan_run<1>(h, xq, xs, M, out, pstride, s); break;
    case 2: scan_run<2>(h, xq, xs, M, out, pstride, s); break;
    case 3: scan_run<3>(h, xq, xs, M, out, pstride, s); break;
    case 4: scan_run<4>(h, xq, xs, M, out, pstride, s); break;
    default: scan_run<5>(h, xq, xs, M, out, pstride, s); break;
  }
  ok("head2 scan");
}

size_t dsp_h2_ws(int B, int Vp) { return size_t(std::max(B, 1)) * st_parts(Vp) * kH2KC * sizeof(float2); }

void dsp_h2_step(const float* parts, int KS, long pstride, float* z, long ldz, int B, const int* prev, int ps,
                 const bf16* E, const bf16* W, const int8_t* W8, const float* w8s, int Vp, bool rev, int off,
                 const float* temp, const uint64_t* seed, const uint64_t* ctr, void* ws, cudaStream_t s, bool keep) {
  if (B <= 0) return;
  if (B > kH2MaxB) qlog::fail("dspark", "head2 step: %d sequences > %d", B, kH2MaxB);
  if (KS != 1 && KS != 2 && KS != 4) qlog::fail("dspark", "head2 step: %d parts", KS);
  const int C = st_parts(Vp, B);
  if (C * kH2KC > 512) qlog::fail("dspark", "head2 step: %d candidates a row > 512", C * kH2KC);
  float2* cd = static_cast<float2*>(ws);
  const void* Wr = W8 ? static_cast<const void*>(W8) : static_cast<const void*>(W);
#define H2_STEP(NB, Q)                                                                                                   \
  k_step<NB, Q><<<C, kStT, 0, s>>>(parts, KS, pstride, z, ldz, B, prev, ps, E, Wr, w8s, Vp, int(rev), off, temp, seed, \
                                    ctr, cd, int(keep))
  if (W8) {
    if (B == 1) H2_STEP(1, true);
    else if (B <= 4) H2_STEP(4, true);
    else H2_STEP(8, true);
  } else {
    if (B == 1) H2_STEP(1, false);
    else if (B <= 4) H2_STEP(4, false);
    else H2_STEP(8, false);
  }
#undef H2_STEP
  ok("head2 step");
}

void dsp_h2_refine(const DspHead2& h, const half* xh, long ldxh, int B, const int* prev, int ps, const bf16* E,
                   const bf16* W, const int8_t* W8, const float* w8s, int off, const float* temp, const uint64_t* seed,
                   const uint64_t* ctr, const void* ws, GumbelRec* rec, cudaStream_t s, bool r8, bool keep) {
  if (B <= 0) return;
  const int nc = st_parts(h.Vp, B) * kH2KC;  // (the step's grid at B)
  if (nc > kRfT) qlog::fail("dspark", "head2 refine: %d candidates a row > %d", nc, kRfT);
  if (r8 && !h.t8) qlog::fail("dspark", "head2 refine: P3353's int8 rows were not built");
  if (!r8 && !h.rest) qlog::fail("dspark", "head2 refine: the 2 + 4-bit rest was not built");
  const float2* cd = static_cast<const float2*>(ws);
  if (W8)
    k_refine<true><<<B, kRfT, 0, s>>>(h, int(r8), xh, ldxh, nc, prev, ps, E, W8, w8s, off, temp, seed, ctr, cd, rec,
                                      int(keep));
  else
    k_refine<false><<<B, kRfT, 0, s>>>(h, int(r8), xh, ldxh, nc, prev, ps, E, W, w8s, off, temp, seed, ctr, cd, rec,
                                       int(keep));
  ok("head2 refine");
}

}  // namespace PLUS_NS
