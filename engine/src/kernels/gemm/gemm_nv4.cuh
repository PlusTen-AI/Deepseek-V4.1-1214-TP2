// gemm_nv4.cuh — the format GEMM library's kGemmNv4A4 (gemm.h): NVFP4 W4A4 dense GEMM kernels — the dec kind (decode
// ≤ 16 and mid 17–128 rows: one kernel, token tiles MT 8 / 16 / 32 by the host's rule; MT 64 spilled; more rows: passes
// of 128 — with P2923 nv4_dec_pf a split-1 call at the rule's rows (gemm_impl.cuh nv4_dec_route: gate‖up past 128,
// down 33–64 / 97+) runs as one launch of a prefill form below, whose chains are the dec kernel's at split 1) and the prefill
// kind — the activation quantization launch and its producer helper (q16: a kernel that writes the next GEMM's NVFP4
// activation itself, e.g. a norm). Included by gemm_impl.cuh where the model's TU defines PLUS_GEMM_NV4 1 (every kernel
// here is a template: a producer's TU may include this header for q16 alone).
//
// Starting points (verified paths, shapes adapted — no new schedule):
//   dec      gemm_dec.cuh k_dec (ERNIE P1000 / P1003 / P1006 / P1012 / P1013): a warp = one 16-row weight tile streaming
//            8 k-steps in registers from its first instruction (before griddepcontrol.wait), CTA = a 64-row block × K
//            split z × MT tokens, the token tiles of a block adjacent (the weights from DRAM once, the other tiles from
//            L2), the activation in a cp.async ring, the split partials summed in a thread-block cluster in split order,
//            the next 8 steps prefetched into L2 after the wait — here with NVFP4's k64 step for k32 block: the lane's
//            16-B code word + its row's scale word (4 bytes a lane a step, streamed beside the codes, no shared copy);
//   prefill  GLM moe.cu k_pf_a4 (its P2707 gate/up tile: 256 weight rows × 128 tokens, 16 warps of 64 × 32, 4 cp.async
//            stages of one k64 step, ldmatrix B fragments, h → NVFP4 in the epilogue by quant_h16) on dense tiles —
//            glu weights; non-glu weights in GLM's down tile (128 × 128, 8 warps, 4 stages, 2 CTAs an SM) — with
//            gemm_pf.cuh's grouped raster and its store (fp32 tile passes, 16-B stores); P2920 nv4_pf2 (k_pf2, below):
//            the same tiles' chains in GLM P1101's inner-loop form (gemm_pf.cuh k_pfmx) with NVFP4's k64 step;
//   quant    GLM moe.cu k_pf_xquant (one thread a 16-k block) — kernels/expert fmt_nvfp4_a4.cuh block_scale, e2m1x2
//            and mma (the GB10-measured mxf4nvf4 fragments) are used as they are.
// Arithmetic (one rule a regime, fixed by (n, k) alone: deterministic, batch-invariant):
//   · out = acc · α (glu: gate α0, up α1), acc = the m16n8k64 kind::mxf4nvf4 scale_vec::4X chain over the k64 steps in
//     ascending k from 0 (each MMA's C = acc) on the stored codes and ue4m3 scales — dec: over its split's range, the S
//     partials summed v = p0, v += p1 … in split order; prefill: all of K. So dec == prefill where L.split == 1, rows
//     alone == batched, chunk invariant;
//   · stores: bf16(v) | fp32 v | bf16(bf16(v) + e) | glu: h = bf16(silu(g')·u'), g = bf16(v_g), u = bf16(v_u), g' =
//     min(g, L), u' = clamp(u, ±L) (L = gemm_model().glu_limit, +inf: none), silu(x) = x / (1 + expf(−x)) fp32, one
//     rounding (GLM moe.cu swiglu: the formula of SGLang's SiluAndMul) | gluq: that bf16 h → NVFP4 by the next weight's
//     gs / rgs (q16's arithmetic; a 16-feature block always lies in one CTA: no cross-CTA quantization);
//   · two hooks a weight sets, both off by default (every other engine's bits as before): GemmLin::glu_f32 — g, u the
//     fp32 v_g, v_u themselves (gin; muse-inference's gated epilogue), h = bf16(silu(g')·u') as above; GemmLin::os_div —
//     the activation quantizer's multiplier os = fl(gs / sf) with +0 codes where sf = 0 (F4::block_scale_div; muse's
//     _block_scale_values) instead of 1 / (sf · rgs), in gemm_act_quant_nv4 (the weight's own) and gluq (the next
//     weight's).
// Weight bytes (gemm_make): codes [npad/16][k/64][32 lanes][16 B] (kPackNat on the byte rows: a0 a1 a2 a3 = row g bytes
// 4t … | row g+8 4t … | row g 16+4t … | row g+8 16+4t …, the A fragment of fmt_nvfp4_a4.cuh), scales [npad/16][k/64][16
// rows][4 B] (a lane's sfa = row g + 8·(lane & 1)'s word). Activation: codes [M][ldx] (k/2 bytes a row), scales [M][ldxs
// bytes] (4 a k64 step: a token's sfb word).
#pragma once
#include <cooperative_groups.h>

#include "kernels/expert/fmt_nvfp4_a4.cuh"
#include "kernels/gemm/gemm.h"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/latent/dev.cuh"

namespace PLUS_NS {
namespace gnv4 {
namespace cg = cooperative_groups;
using namespace gk;
namespace F4 = expert::nvfp4a4;

constexpr int kD = 8;     // dec: k64 steps a warp in flight (codes + scale words in registers)
constexpr int kSG = 4;    // dec: k64 steps a ring stage (128 code bytes + 16 scale bytes a token)
constexpr int kXR = 144;  // dec: staged code row (128 B + 16 pad: a warp's 4-byte B reads, rows g × lanes t, 32 banks)
constexpr int kPS = 68;   // dec: partial tile row stride (fp32) [MT tokens][64 rows + 4]
constexpr int kGM = 8;    // prefill: token tiles a raster group

__device__ __forceinline__ uint32_t ldg32_stream(const void* p) {  // a weight-scale word: read once, L1 bypassed
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
  return r;
}

// SwiGLU of two bf16 GEMM outputs (GLM moe.cu swiglu, with the clamp L; +inf: none) — the caller rounds to bf16
__device__ __forceinline__ float glu(float g, float u, float L) {
  if (g > L) g = L;
  if (u > L) u = L;
  if (u < -L) u = -L;
  return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
}
// A SwiGLU input from its scaled fp32 accumulator v = fl(acc · α): bf16(v) (SGLang's SiluAndMul on the GEMM's bf16
// output — the default) or, f32 set (GemmLin::glu_f32: Meta muse-inference's fused gate / up epilogue,
// backends/cuda/triton/kernels/nvfp4_gated_gemm.py:40-45 _silu_mul, :150-156 — gate and up stay fp32), v itself
__device__ __forceinline__ float gin(float v, int f32) { return f32 ? v : bf16r(v); }

// One 16-k block of an activation row (fp32 values of bf16 numbers) → NVFP4 with the GEMM's gs / rgs: returns the ue4m3
// scale byte, codes = 8 bytes (two e2m1 a byte, the lower k in the low nibble). gemm_act_quant_nv4's arithmetic (GLM
// k_pf_xquant: amax from 0, F4::block_scale, F4::e2m1x2) — a producer that calls it writes the same bytes. div (the
// weight's GemmLin::os_div, default false): F4::block_scale_div's os = fl(gs / sf) and +0 codes where sf = 0 (muse).
__device__ __forceinline__ uint32_t q16(const float (&v)[16], float gs, float rgs, uint2& codes, int div = 0) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(v[i]));
  float os;
  const uint32_t sb = div ? F4::block_scale_div(am, gs, os) : F4::block_scale(am, gs, rgs, os);
  uint32_t q0 = 0, q1 = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    q0 |= F4::e2m1x2(v[2 * j], v[2 * j + 1], os) << (8 * j);
    q1 |= F4::e2m1x2(v[8 + 2 * j], v[9 + 2 * j], os) << (8 * j);
  }
  if (div && sb == 0) q0 = q1 = 0;
  codes = make_uint2(q0, q1);
  return sb;
}
// The same block spread over a warp as lane (g, t) holding features g (v0) and g + 8 (v1) of one token (a row pair of
// an m16 accumulator tile) — kernels/expert pair_chain.cuh quant_h16 (GLM's gate/up epilogue): the maximum over the 8 g
// lanes (exact: the same as q16's), codes paired with lane g ^ 1 into bytes; byte blk·8 + … of hrow, scale hsrow[blk];
// every lane calls it (shuffles); div: as q16's
__device__ __forceinline__ void q16_lanes(float v0, float v1, float gs, float rgs, int lane, bool ok, uint8_t* hrow,
                                          uint8_t* hsrow, int blk, int div = 0) {
  float am = fmaxf(fabsf(v0), fabsf(v1));
  am = fmaxf(am, __shfl_xor_sync(~0u, am, 4));
  am = fmaxf(am, __shfl_xor_sync(~0u, am, 8));
  am = fmaxf(am, __shfl_xor_sync(~0u, am, 16));
  float os;
  const uint32_t sb = div ? F4::block_scale_div(am, gs, os) : F4::block_scale(am, gs, rgs, os);
  const float p0 = __shfl_xor_sync(~0u, v0, 4), p1 = __shfl_xor_sync(~0u, v1, 4);
  const int r = lane >> 2;
  if (ok && !(r & 1)) {
    const bool z = div && sb == 0;  // (muse: +0 codes where the scale is 0)
    hrow[8 * blk + (r >> 1)] = z ? uint8_t(0) : uint8_t(F4::e2m1x2(v0, p0, os));
    hrow[8 * blk + 4 + (r >> 1)] = z ? uint8_t(0) : uint8_t(F4::e2m1x2(v1, p1, os));
    if (r == 0) hsrow[blk] = uint8_t(sb);
  }
}

// ---- activation quantization: x bf16 [M][ldx] → codes [M][ldq], scales [M][ldqs bytes]; one thread a 16-k block ----
template <int D = 0>
__global__ void __launch_bounds__(256) k_quant(const bf16* __restrict__ x, int ldx, int M, int nb, float gs, float rgs,
                                               uint8_t* q, int ldq, uint8_t* qs, int ldqs, int div) {
  pdl_wait();
  pdl_launch();
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= (long)M * nb) return;
  const int r = int(i / nb), b = int(i - (long)r * nb);
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)r * ldx + 16 * b);
  const uint4 u0 = src[0], u1 = src[1];
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  float v[16];
#pragma unroll
  for (int j = 0; j < 8; j++) v[2 * j] = bf16_lo(w[j]), v[2 * j + 1] = bf16_hi(w[j]);
  uint2 c;
  const uint32_t sb = q16(v, gs, rgs, c, div);
  *reinterpret_cast<uint2*>(q + (size_t)r * ldq + 8 * b) = c;
  qs[(size_t)r * ldqs + b] = uint8_t(sb);
}

// ---- dec kind ---------------------------------------------------------------------------------------------------------
struct DecArgs {
  const uint4* w;      // codes (GemmLin::w)
  const uint32_t* ws;  // scale words (GemmLin::s)
  int n, split, blocks, glu, epi;  // blocks = npad / 64
  float a0, a1, lim;
  void* y;  // bf16 / fp32 [M][ldy] (not kEpiGluQ)
  int ldy;
  const bf16* e;  // kEpiAdd [M][lde]
  int lde;
  uint8_t* q;  // kEpiGluQ: codes [M][ldq], scales [M][ldqs bytes], the next weight's gs / rgs (and os_div: qdiv)
  uint8_t* qs;
  int ldq, ldqs;
  float qgs, qrgs;
  int gf32, qdiv;  // glu: GemmLin::glu_f32 of this weight (gin); kEpiGluQ: the next weight's os_div (q16)
  int kb;  // code bytes a row (k / 2)
  int H, M, pfn;
  const uint8_t* x;  // activation codes [M][ldx], scales [M][ldxs bytes]
  long ldx;
  const uint8_t* xs;
  long ldxs;
};
template <int MT>
constexpr int dec_stages() {
  return MT >= 64 ? 2 : 3;
}
template <int MT>
constexpr int dec_stage_bytes() {
  return MT * kXR + MT * 16;
}
template <int MT>
constexpr int dec_smem() {  // the ring, or the partial tile that aliases it
  return dec_stages<MT>() * dec_stage_bytes<MT>() > MT * kPS * 4 ? dec_stages<MT>() * dec_stage_bytes<MT>()
                                                                  : MT * kPS * 4;
}

// grid (S, blocks × H), cluster (S): blockIdx.x = the split (cluster rank), blockIdx.y = block · H + token tile
template <int MT>
__global__ void __launch_bounds__(128) k_dec(DecArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr int NT = MT / 8, XB = MT * kXR, STB = dec_stage_bytes<MT>(), NS = dec_stages<MT>();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.y / a.H, h = blockIdx.y - blk * a.H;
  const int t0 = h * MT, Mv = min(MT, a.M - t0);
  const int S = a.split, zl = blockIdx.x;
  const int T = blk * 4 + warp;
  const int KB = a.kb >> 5, klen = a.kb / S, kbeg = zl * klen, nkb = klen >> 5, ng = klen >> 7;

  // 1. the weight stream (codes + the lane's scale word a step), before the wait
  const uint4* wt = a.w + ((size_t)T * KB + (kbeg >> 5)) * 32 + lane;
  const uint32_t* wst = a.ws + ((size_t)T * KB + (kbeg >> 5)) * 16 + g + 8 * (lane & 1);
  uint4 wr[kD];
  uint32_t sr[kD];
#pragma unroll
  for (int i = 0; i < kD; i++)
    if (i < nkb) wr[i] = ldg_stream(wt + i * 32), sr[i] = ldg32_stream(wst + i * 16);
  pdl_wait();
  pdl_launch();
  if (a.pfn && lane == 0 && nkb > kD) {  // (lane 0: row g = 0, wst at the tile's first word)
    const uint32_t ns = uint32_t(min(nkb - kD, a.pfn));
    l2_prefetch(wt + kD * 32, ns * 512u);
    l2_prefetch(wst + kD * 16, ns * 64u);
  }

  // 2. the activation ring: stage gi = k64 steps 4gi … 4gi+3 of the split (codes rows of kXR, then scales 16 B a row)
  uint8_t* ring = sm;
  auto load = [&](int gi, int buf) {
    uint8_t* d = ring + buf * STB;
    for (int c = tid; c < MT * 8; c += 128) {
      const int r = c >> 3, ch = c & 7;
      const bool ok = r < Mv;
      cp16(d + r * kXR + ch * 16, a.x + (size_t)(t0 + (ok ? r : 0)) * a.ldx + kbeg + gi * 128 + ch * 16, ok);
    }
    for (int r = tid; r < MT; r += 128) {
      const bool ok = r < Mv;
      cp16(d + XB + r * 16, a.xs + (size_t)(t0 + (ok ? r : 0)) * a.ldxs + (kbeg >> 3) + gi * 16, ok);
    }
  };
#pragma unroll
  for (int i = 0; i < NS - 1; i++) {
    if (i < ng) load(i, i);
    cp_commit();
  }

  // 3. the chain: k64 steps in ascending k, 8 in flight (two stages)
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  for (int g0 = 0; g0 < ng; g0 += 2) {
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int gi = g0 + hh;
      if (gi >= ng) break;
      cp_wait<NS - 2>();
      __syncthreads();  // stage gi landed; buffer (gi − 1) % NS free
      if (gi + NS - 1 < ng) load(gi + NS - 1, (gi + NS - 1) % NS);
      cp_commit();
      const uint8_t* st = ring + (gi % NS) * STB;
#pragma unroll
      for (int i = 0; i < kSG; i++) {
        const int kb = gi * kSG + i;  // in wr / sr[hh · 4 + i]
        const uint4 wa = wr[hh * 4 + i];
        const uint32_t sa = sr[hh * 4 + i];
        if (kb + kD < nkb)
          wr[hh * 4 + i] = ldg_stream(wt + (size_t)(kb + kD) * 32), sr[hh * 4 + i] = ldg32_stream(wst + (size_t)(kb + kD) * 16);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          const uint8_t* p = st + (nt * 8 + g) * kXR + i * 32 + 4 * t;
          F4::mma(acc[nt], wa, *reinterpret_cast<const uint32_t*>(p), *reinterpret_cast<const uint32_t*>(p + 16), sa,
                  *reinterpret_cast<const uint32_t*>(st + XB + (nt * 8 + g) * 16 + i * 4));
        }
      }
    }
  }

  // 4. partial tile Pt[token][row of the 64] (aliases the ring), the fold in split order, the epilogue
  cp_wait<0>();
  __syncthreads();
  float* Pt = reinterpret_cast<float*>(sm);
  {
    const int ra = warp * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int m = nt * 8 + 2 * t;
      Pt[m * kPS + ra] = acc[nt][0];
      Pt[(m + 1) * kPS + ra] = acc[nt][1];
      Pt[m * kPS + ra + 8] = acc[nt][2];
      Pt[(m + 1) * kPS + ra + 8] = acc[nt][3];
    }
  }
  if (S > 1) cg::this_cluster().sync();
  else __syncthreads();
  auto fold = [&](int o) {
    if (S == 1) return Pt[o];
    cg::cluster_group cl = cg::this_cluster();
    float v = cl.map_shared_rank(Pt, 0)[o];
    for (int s = 1; s < S; s++) v += cl.map_shared_rank(Pt, s)[o];
    return v;
  };
  if (a.epi == kEpiGluQ) {  // (token, 16-feature block): 2 blocks of the 64 rows' 32 features
    for (int it = zl * 128 + tid; it < Mv * 2; it += S * 128) {
      const int m = it >> 1, j0 = (it & 1) * 16, tok = t0 + m;
      float v[16];
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const float hg = gin(__fmul_rn(fold(m * kPS + j0 + j), a.a0), a.gf32);
        const float hu = gin(__fmul_rn(fold(m * kPS + 32 + j0 + j), a.a1), a.gf32);
        v[j] = bf16r(glu(hg, hu, a.lim));
      }
      uint2 c;
      const uint32_t sb = q16(v, a.qgs, a.qrgs, c, a.qdiv);
      const int f = blk * 32 + j0;
      *reinterpret_cast<uint2*>(a.q + (size_t)tok * a.ldq + (f >> 1)) = c;
      a.qs[(size_t)tok * a.ldqs + (f >> 4)] = uint8_t(sb);
    }
  } else if (a.glu) {
    for (int it = zl * 128 + tid; it < Mv * 32; it += S * 128) {
      const int m = it >> 5, j = it & 31, tok = t0 + m;
      const float hg = gin(__fmul_rn(fold(m * kPS + j), a.a0), a.gf32);
      const float hu = gin(__fmul_rn(fold(m * kPS + 32 + j), a.a1), a.gf32);
      reinterpret_cast<bf16*>(a.y)[(size_t)tok * a.ldy + blk * 32 + j] = __float2bfloat16_rn(glu(hg, hu, a.lim));
    }
  } else {
    for (int it = zl * 128 + tid; it < Mv * 64; it += S * 128) {
      const int m = it >> 6, j = it & 63, tok = t0 + m, r = blk * 64 + j;
      if (r >= a.n) continue;
      const float v = __fmul_rn(fold(m * kPS + j), a.a0);
      if (a.epi == kEpiF32) {
        reinterpret_cast<float*>(a.y)[(size_t)tok * a.ldy + r] = v;
      } else {
        const float o = a.epi == kEpiAdd ? __fadd_rn(bf16r(v), __bfloat162float(a.e[(size_t)tok * a.lde + r])) : v;
        reinterpret_cast<bf16*>(a.y)[(size_t)tok * a.ldy + r] = __float2bfloat16_rn(o);
      }
    }
  }
  if (S > 1) cg::this_cluster().sync();  // every rank's partial tile stays until all have read it
}

// ---- prefill kind -----------------------------------------------------------------------------------------------------
// CTA = BN weight rows × BM tokens, warps (BN / 64) × (BM / 32), warp tile 64 × 32 (4 m16 × 4 n8 MMAs a k64 step: each
// A fragment used 4 times, each B fragment 4 times); a stage = one k64 step: weights [BN/16 tiles][512 B] as packed,
// their scales [BN/16][64 B], activation codes [BM][48 B] (32 + 16 pad: ldmatrix rows conflict-free, GLM kA4XS), its
// scales [BM][4 B]
template <int BN, int BM, int ST>
struct PfCfg {
  static constexpr int WR = BN / 64, WC = BM / 32, NW = WR * WC, NTH = NW * 32;
  static constexpr int XR = 48;
  static constexpr int OWS = BN * 32, OX = OWS + BN * 4, OXS = OX + BM * XR, STAGE = OXS + BM * 4;
  static constexpr int EPP = BN >= 256 ? 4 : 2, EP = BM / EPP, ES = BN + 4, EB = EP * ES * 4;  // non-glu fp32 passes
  static constexpr int HR = BN / 2 + 8, HB = BM * HR * 2;                                   // glu: bf16 h rows
  static constexpr int QB = BM * (BN / 4) + BM * (BN / 32);                                 // gluq: codes + scales
  static constexpr int M1 = ST * STAGE > EB ? ST * STAGE : EB, M2 = HB > QB ? HB : QB;
  static constexpr int SMEM = M1 > M2 ? M1 : M2;
  static_assert(STAGE % 16 == 0 && SMEM <= kSmemBlock && WR * 64 == BN && WC * 32 == BM && EP % 8 == 0, "tile");
};
struct PfArgs {
  const uint8_t* w;
  const uint8_t* ws;
  int n, npad, glu, epi, ntiles, mtiles, M, kb;
  float a0, a1, lim, qgs, qrgs;
  int gf32, qdiv;  // as DecArgs's
  void* y;
  int ldy;
  const bf16* e;
  int lde;
  uint8_t* q;
  uint8_t* qs;
  int ldq, ldqs;
  const uint8_t* x;
  long ldx;
  const uint8_t* xs;
  long ldxs;
};

template <int BN, int BM, int ST>
__global__ void __launch_bounds__(PfCfg<BN, BM, ST>::NTH, BN >= 256 ? 1 : 2) k_pf(PfArgs a) {
  using C = PfCfg<BN, BM, ST>;
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wrow = warp / C::WC, wcol = warp - wrow * C::WC;
  // grouped raster (gemm_pf.cuh): kGM token tiles × every weight tile, token tiles fast inside a group
  const int per = kGM * a.ntiles, grp = blockIdx.x / per, rem = blockIdx.x - grp * per;
  const int gm0 = grp * kGM, gsz = min(kGM, a.mtiles - gm0);
  const int mt = gm0 + rem % gsz, nl = rem / gsz;
  const int row0 = nl * BN, tok0 = mt * BM, T0 = row0 >> 4, tiles16 = a.npad >> 4, KB = a.kb >> 5;
  auto stage = [&](int s) { return sm + (s % ST) * C::STAGE; };
  auto load_w = [&](int s) {
    uint8_t* d = stage(s);
    for (int c = tid; c < BN * 2; c += C::NTH) {
      const int T = T0 + (c >> 5);
      const bool ok = T < tiles16;
      cp16(d + c * 16, a.w + ((size_t)(ok ? T : 0) * KB + s) * 512 + (c & 31) * 16, ok);
    }
    for (int c = tid; c < BN / 4; c += C::NTH) {
      const int T = T0 + (c >> 2);
      const bool ok = T < tiles16;
      cp16(d + C::OWS + c * 16, a.ws + ((size_t)(ok ? T : 0) * KB + s) * 64 + (c & 3) * 16, ok);
    }
  };
  auto load_x = [&](int s) {
    uint8_t* d = stage(s);
    for (int c = tid; c < BM * 2; c += C::NTH) {
      const int r = c >> 1, tok = tok0 + r;
      const bool ok = tok < a.M;
      cp16(d + C::OX + r * C::XR + (c & 1) * 16, a.x + (size_t)(ok ? tok : 0) * a.ldx + s * 32 + (c & 1) * 16, ok);
    }
    for (int r = tid; r < BM; r += C::NTH) {
      const int tok = tok0 + r;
      const bool ok = tok < a.M;
      cp4(d + C::OXS + r * 4, a.xs + (size_t)(ok ? tok : 0) * a.ldxs + s * 4, ok);
    }
  };
  // prologue: the first stages' weights before the wait, the activation after it
#pragma unroll
  for (int i = 0; i < ST - 1; i++)
    if (i < KB) load_w(i);
  pdl_wait();
  pdl_launch();
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < KB) load_x(i);
    cp_commit();
  }
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  const bool act = tok0 + wcol * 32 < a.M;  // warp-uniform: tokens of this warp exist (else its MMAs: zeros anyway)
  const int lr = 8 * (lane >> 4) + (lane & 7), lk = 16 * ((lane >> 3) & 1), srow = (g + 8 * (lane & 1)) * 4;
#pragma unroll 1
  for (int s = 0; s < KB; s++) {
    cp_wait<ST - 2>();
    __syncthreads();  // stage s landed; buffer (s − 1) % ST free
    if (s + ST - 1 < KB) load_w(s + ST - 1), load_x(s + ST - 1);
    cp_commit();
    if (!act) continue;
    const uint8_t* st = stage(s);
    uint4 A[4];
    uint32_t sa[4], sb[4], b[2][4];
#pragma unroll
    for (int mi = 0; mi < 4; mi++) {
      const int tl = wrow * 4 + mi;
      A[mi] = *reinterpret_cast<const uint4*>(st + tl * 512 + lane * 16);
      sa[mi] = *reinterpret_cast<const uint32_t*>(st + C::OWS + tl * 64 + srow);
    }
#pragma unroll
    for (int np = 0; np < 2; np++)
      ldsm_x4(b[np][0], b[np][1], b[np][2], b[np][3], st + C::OX + (wcol * 32 + 16 * np + lr) * C::XR + lk);
#pragma unroll
    for (int nn = 0; nn < 4; nn++) sb[nn] = *reinterpret_cast<const uint32_t*>(st + C::OXS + (wcol * 32 + 8 * nn + g) * 4);
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
      for (int nn = 0; nn < 4; nn++)
        F4::mma(acc[mi][nn], A[mi], b[nn >> 1][2 * (nn & 1)], b[nn >> 1][2 * (nn & 1) + 1], sa[mi], sb[nn]);
  }
  cp_wait<0>();
  __syncthreads();  // the pipeline is drained: the epilogue's staging aliases it

  const int f0 = row0 >> 1, nout = a.n >> 1;  // glu: the tile's first feature (its 64-row blocks: gate 32 ‖ up 32)
  if (a.glu && a.epi == kEpiGluQ) {  // h → NVFP4 rows [BM][BN/4 B] + scales [BM][BN/32] staged, then 16-B / byte stores
    uint8_t* hq = sm;
    uint8_t* hs = sm + BM * (BN / 4);
    if (act) {
#pragma unroll
      for (int mi = 0; mi < 2; mi++)  // gate tile mi ↔ up tile mi + 2: features wrow·32 + 16mi + g (+ 8)
#pragma unroll
        for (int nn = 0; nn < 4; nn++)
#pragma unroll
          for (int cc = 0; cc < 2; cc++) {
            const int tl = wcol * 32 + nn * 8 + 2 * t + cc;
            const float v0 = bf16r(glu(gin(__fmul_rn(acc[mi][nn][cc], a.a0), a.gf32),
                                       gin(__fmul_rn(acc[mi + 2][nn][cc], a.a1), a.gf32), a.lim));
            const float v1 = bf16r(glu(gin(__fmul_rn(acc[mi][nn][cc + 2], a.a0), a.gf32),
                                       gin(__fmul_rn(acc[mi + 2][nn][cc + 2], a.a1), a.gf32), a.lim));
            q16_lanes(v0, v1, a.qgs, a.qrgs, lane, true, hq + tl * (BN / 4), hs + tl * (BN / 32), wrow * 2 + mi,
                      a.qdiv);
          }
    }
    __syncthreads();
    for (int i = tid; i < BM * (BN / 64); i += C::NTH) {
      const int r = i / (BN / 64), pc = i - r * (BN / 64), tok = tok0 + r;
      if (tok < a.M && f0 + 32 * pc < nout)
        *reinterpret_cast<uint4*>(a.q + (size_t)tok * a.ldq + (f0 >> 1) + 16 * pc) =
            *reinterpret_cast<const uint4*>(hq + r * (BN / 4) + 16 * pc);
    }
    for (int i = tid; i < BM * (BN / 32); i += C::NTH) {
      const int r = i / (BN / 32), j = i - r * (BN / 32), tok = tok0 + r;
      if (tok < a.M && f0 + 16 * j < nout) a.qs[(size_t)tok * a.ldqs + (f0 >> 4) + j] = hs[r * (BN / 32) + j];
    }
    return;
  }
  if (a.glu) {  // bf16 h rows [BM][HR] staged, then 16-B stores
    bf16* H = reinterpret_cast<bf16*>(sm);
    if (act) {
#pragma unroll
      for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int nn = 0; nn < 4; nn++)
#pragma unroll
          for (int c = 0; c < 4; c++) {
            const int tl = wcol * 32 + nn * 8 + 2 * t + (c & 1), fl = wrow * 32 + mi * 16 + g + 8 * (c >> 1);
            H[tl * C::HR + fl] = __float2bfloat16_rn(
                glu(gin(__fmul_rn(acc[mi][nn][c], a.a0), a.gf32), gin(__fmul_rn(acc[mi + 2][nn][c], a.a1), a.gf32),
                    a.lim));
          }
    }
    __syncthreads();
    for (int i = tid; i < BM * (BN / 16); i += C::NTH) {
      const int r = i / (BN / 16), j8 = (i - r * (BN / 16)) * 8, tok = tok0 + r;
      if (tok < a.M && f0 + j8 < nout)
        *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(a.y) + (size_t)tok * a.ldy + f0 + j8) =
            *reinterpret_cast<const uint4*>(H + r * C::HR + j8);
    }
    return;
  }
  // non-glu: E[token][row] fp32 in EPP passes of EP tokens, then v = E · α0 with the store's op (gemm_pf.cuh pf_store)
  float* E = reinterpret_cast<float*>(sm);
#pragma unroll 1
  for (int pass = 0; pass < C::EPP; pass++) {
    if (pass) __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
      for (int nn = 0; nn < 4; nn++) {
        const int r = wrow * 64 + mi * 16 + g, m = wcol * 32 + nn * 8 + 2 * t - pass * C::EP;
        if (m < 0 || m >= C::EP) continue;
        E[m * C::ES + r] = acc[mi][nn][0];
        E[(m + 1) * C::ES + r] = acc[mi][nn][1];
        E[m * C::ES + r + 8] = acc[mi][nn][2];
        E[(m + 1) * C::ES + r + 8] = acc[mi][nn][3];
      }
    __syncthreads();
    const int tb = tok0 + pass * C::EP;
    for (int c = tid; c < C::EP * (BN / 8); c += C::NTH) {
      const int m = c / (BN / 8), j8 = (c - m * (BN / 8)) * 8, tok = tb + m, rr = row0 + j8;
      if (tok >= a.M || rr >= a.n) continue;
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = __fmul_rn(E[m * C::ES + j8 + i], a.a0);
      if (a.epi == kEpiF32) {
        float4* yp = reinterpret_cast<float4*>(reinterpret_cast<float*>(a.y) + (size_t)tok * a.ldy + rr);
        yp[0] = make_float4(v[0], v[1], v[2], v[3]);
        yp[1] = make_float4(v[4], v[5], v[6], v[7]);
        continue;
      }
      if (a.epi == kEpiAdd) {
        const uint4 eu = *reinterpret_cast<const uint4*>(a.e + (size_t)tok * a.lde + rr);
        const uint32_t ew[4] = {eu.x, eu.y, eu.z, eu.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          v[2 * i] = __fadd_rn(bf16r(v[2 * i]), bf16_lo(ew[i]));
          v[2 * i + 1] = __fadd_rn(bf16r(v[2 * i + 1]), bf16_hi(ew[i]));
        }
      }
      uint32_t o[4];
#pragma unroll
      for (int i = 0; i < 4; i++) o[i] = pack_bf16x2(v[2 * i], v[2 * i + 1]);
      *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(a.y) + (size_t)tok * a.ldy + rr) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

// k_pf2 / k_pf4's epilogue: a CTA of BN weight rows × 128 tokens whose warps (wrow, wcol) hold 64 × 64 accumulators
// acc[mi][nj] (rows wrow·64 + 16mi + g (+ 8), tokens wcol·64 + 8nj + 2t (+ 1)); NT threads (tid 0 … NT − 1) store, sync()
// is their barrier; k_pf's arithmetic and stores (glu: gate tiles mi 0, 1 ↔ up tiles 2, 3)
// QS (P2922 nv4_gluq_s): kEpiGluQ as the kEpiGlu staging (bf16 h rows [BM][HR] in shared memory) then one thread a
// (token, 16-feature block) quantizing it with q16 (gemm_act_quant_nv4's arithmetic on the same bf16 h: the same bytes as
// q16_lanes) — no shuffles, the block scale once a block instead of once a lane
template <int BN, int NT, bool QS = false, class Sync>
__device__ __forceinline__ void epi64(const PfArgs& a, float (&acc)[4][8][4], uint8_t* sm, int tid, int wrow, int wcol,
                                      bool act, int row0, int tok0, Sync sync) {
  constexpr int BM = 128, HR = BN / 2 + 8, EPP = 2, EP = BM / EPP, ES = BN + 4;
  const int lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int f0 = row0 >> 1, nout = a.n >> 1;  // glu: the tile's first feature (its 64-row blocks: gate 32 ‖ up 32)
  if (QS && a.glu && a.epi == kEpiGluQ) {
    bf16* H = reinterpret_cast<bf16*>(sm);
    if (act) {
#pragma unroll
      for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int nj = 0; nj < 8; nj++)
#pragma unroll
          for (int c = 0; c < 4; c++) {
            const int tl = wcol * 64 + nj * 8 + 2 * t + (c & 1), fl = wrow * 32 + mi * 16 + g + 8 * (c >> 1);
            H[tl * HR + fl] = __float2bfloat16_rn(
                glu(gin(__fmul_rn(acc[mi][nj][c], a.a0), a.gf32), gin(__fmul_rn(acc[mi + 2][nj][c], a.a1), a.gf32),
                    a.lim));
          }
    }
    sync();
    for (int i = tid; i < BM * (BN / 32); i += NT) {
      const int r = i / (BN / 32), j = i - r * (BN / 32), tok = tok0 + r;
      if (tok >= a.M || f0 + 16 * j >= nout) continue;
      const uint4 u0 = *reinterpret_cast<const uint4*>(H + r * HR + 16 * j);
      const uint4 u1 = *reinterpret_cast<const uint4*>(H + r * HR + 16 * j + 8);
      const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      float v[16];
#pragma unroll
      for (int k = 0; k < 8; k++) v[2 * k] = bf16_lo(w[k]), v[2 * k + 1] = bf16_hi(w[k]);
      uint2 cw;
      const uint32_t sb = q16(v, a.qgs, a.qrgs, cw, a.qdiv);
      *reinterpret_cast<uint2*>(a.q + (size_t)tok * a.ldq + (f0 >> 1) + 8 * j) = cw;
      a.qs[(size_t)tok * a.ldqs + (f0 >> 4) + j] = uint8_t(sb);
    }
    return;
  }
  if (a.glu && a.epi == kEpiGluQ) {  // h → NVFP4 rows [BM][BN/4 B] + scales [BM][BN/32] staged, then 16-B / byte stores
    uint8_t* hq = sm;
    uint8_t* hs = sm + BM * (BN / 4);
    if (act) {
#pragma unroll
      for (int mi = 0; mi < 2; mi++)  // gate tile mi ↔ up tile mi + 2: features wrow·32 + 16mi + g (+ 8)
#pragma unroll
        for (int nj = 0; nj < 8; nj++)
#pragma unroll
          for (int cc = 0; cc < 2; cc++) {
            const int tl = wcol * 64 + nj * 8 + 2 * t + cc;
            const float v0 = bf16r(glu(gin(__fmul_rn(acc[mi][nj][cc], a.a0), a.gf32),
                                       gin(__fmul_rn(acc[mi + 2][nj][cc], a.a1), a.gf32), a.lim));
            const float v1 = bf16r(glu(gin(__fmul_rn(acc[mi][nj][cc + 2], a.a0), a.gf32),
                                       gin(__fmul_rn(acc[mi + 2][nj][cc + 2], a.a1), a.gf32), a.lim));
            q16_lanes(v0, v1, a.qgs, a.qrgs, lane, true, hq + tl * (BN / 4), hs + tl * (BN / 32), wrow * 2 + mi,
                      a.qdiv);
          }
    }
    sync();
    for (int i = tid; i < BM * (BN / 64); i += NT) {
      const int r = i / (BN / 64), pc = i - r * (BN / 64), tok = tok0 + r;
      if (tok < a.M && f0 + 32 * pc < nout)
        *reinterpret_cast<uint4*>(a.q + (size_t)tok * a.ldq + (f0 >> 1) + 16 * pc) =
            *reinterpret_cast<const uint4*>(hq + r * (BN / 4) + 16 * pc);
    }
    for (int i = tid; i < BM * (BN / 32); i += NT) {
      const int r = i / (BN / 32), j = i - r * (BN / 32), tok = tok0 + r;
      if (tok < a.M && f0 + 16 * j < nout) a.qs[(size_t)tok * a.ldqs + (f0 >> 4) + j] = hs[r * (BN / 32) + j];
    }
    return;
  }
  if (a.glu) {  // bf16 h rows [BM][HR] staged, then 16-B stores
    bf16* H = reinterpret_cast<bf16*>(sm);
    if (act) {
#pragma unroll
      for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int nj = 0; nj < 8; nj++)
#pragma unroll
          for (int c = 0; c < 4; c++) {
            const int tl = wcol * 64 + nj * 8 + 2 * t + (c & 1), fl = wrow * 32 + mi * 16 + g + 8 * (c >> 1);
            H[tl * HR + fl] = __float2bfloat16_rn(
                glu(gin(__fmul_rn(acc[mi][nj][c], a.a0), a.gf32), gin(__fmul_rn(acc[mi + 2][nj][c], a.a1), a.gf32),
                    a.lim));
          }
    }
    sync();
    for (int i = tid; i < BM * (BN / 16); i += NT) {
      const int r = i / (BN / 16), j8 = (i - r * (BN / 16)) * 8, tok = tok0 + r;
      if (tok < a.M && f0 + j8 < nout)
        *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(a.y) + (size_t)tok * a.ldy + f0 + j8) =
            *reinterpret_cast<const uint4*>(H + r * HR + j8);
    }
    return;
  }
  // non-glu: E[token][row] fp32 in EPP passes of EP tokens, then v = E · α0 with the store's op (k_pf's)
  float* E = reinterpret_cast<float*>(sm);
#pragma unroll 1
  for (int pass = 0; pass < EPP; pass++) {
    if (pass) sync();
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
      for (int nj = 0; nj < 8; nj++) {
        const int r = wrow * 64 + mi * 16 + g, m = wcol * 64 + nj * 8 + 2 * t - pass * EP;
        if (m < 0 || m >= EP) continue;
        E[m * ES + r] = acc[mi][nj][0];
        E[(m + 1) * ES + r] = acc[mi][nj][1];
        E[m * ES + r + 8] = acc[mi][nj][2];
        E[(m + 1) * ES + r + 8] = acc[mi][nj][3];
      }
    sync();
    const int tb = tok0 + pass * EP;
    for (int c = tid; c < EP * (BN / 8); c += NT) {
      const int m = c / (BN / 8), j8 = (c - m * (BN / 8)) * 8, tok = tb + m, rr = row0 + j8;
      if (tok >= a.M || rr >= a.n) continue;
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = __fmul_rn(E[m * ES + j8 + i], a.a0);
      if (a.epi == kEpiF32) {
        float4* yp = reinterpret_cast<float4*>(reinterpret_cast<float*>(a.y) + (size_t)tok * a.ldy + rr);
        yp[0] = make_float4(v[0], v[1], v[2], v[3]);
        yp[1] = make_float4(v[4], v[5], v[6], v[7]);
        continue;
      }
      if (a.epi == kEpiAdd) {
        const uint4 eu = *reinterpret_cast<const uint4*>(a.e + (size_t)tok * a.lde + rr);
        const uint32_t ew[4] = {eu.x, eu.y, eu.z, eu.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          v[2 * i] = __fadd_rn(bf16r(v[2 * i]), bf16_lo(ew[i]));
          v[2 * i + 1] = __fadd_rn(bf16r(v[2 * i + 1]), bf16_hi(ew[i]));
        }
      }
      uint32_t o[4];
#pragma unroll
      for (int i = 0; i < 4; i++) o[i] = pack_bf16x2(v[2 * i], v[2 * i + 1]);
      *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(a.y) + (size_t)tok * a.ldy + rr) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

// ---- prefill kind, P2920 nv4_pf2 (gemm_model().nv4_pf2): k_pf's tiles in GLM P1101's inner-loop form -----------------
// (gemm_pf.cuh k_pfmx, ERNIE P1007: 64-k cp.async stages of the codes alone from pointers fixed at entry, the scales in
// registers one step ahead from global memory, 4 m16 × 8 n8 MMA tiles a warp) with NVFP4's k64 step:
//   · CTA = BN = 64·WR weight rows × 128 tokens, WR × 2 warps of 64 × 64 (each A fragment used 8 times, each B fragment 4
//     times); WR 2: 128 × 128, 4 warps, 2 CTAs an SM (48 KB) — P1101's tile; WR 4: 256 × 128, 8 warps, 1 CTA an SM;
//   · a stage = 2 k64 steps: weights [BN/16 tiles][2 steps][512 B] as packed (a tile's 1 KB contiguous in gemm_make's
//     layout), activation rows [128][64 B] with the 16-byte chunk c of token r at c ^ ((r >> 1) & 3) (ldmatrix rows
//     conflict-free, no padding); ST stages; a thread's 4 weight + 4 | 2 activation copies a stage;
//   · weight scales: a lane's word (row g + 8·(lane & 1)) of its 4 m16 tiles for the 2 steps of the next stage by
//     __ldg; activation scales: lane l holds 16 B (4 k64 steps) of tokens l and l + 32 of its warp's 64, read one
//     4-step group ahead, each n8 tile's word taken from lane (nj & 3)·8 + g by a shuffle;
//   · epilogues as k_pf (the same arithmetic and stores; a warp's tokens 64).
// Every output element: the k64 steps in ascending k straight into acc from 0 on the same operands and scales as k_pf —
// the same bits; deterministic, chunk invariant. KO (tests only, gemm_test_nv4_pf; bits): 1 = no MMA (the loads folded
// into a word), 2 = no staging in the loop (no copies, waits or barriers; the operand reads and MMAs on stale stages) —
// timing knockouts, their outputs meaningless. (A no-epilogue knockout is not possible this way: ptxas drops the MMAs
// whose accumulators are never read — run 2: REG 48, ×0.95 of the MMA floor.)
template <int WR, int ST>
struct Pf2Cfg {
  static constexpr int BN = WR * 64, BM = 128, NW = WR * 2, NTH = NW * 32, MINB = WR >= 4 ? 1 : 2;
  static constexpr int WST = BN * 64, XST = BM * 64, STAGE = WST + XST, RING = ST * STAGE;  // a stage: 2 k64 steps
  static constexpr int WCP = BN * 4 / NTH, XCP = BM * 4 / NTH;  // 16-byte copies a thread a stage
  static constexpr int EPP = 2, EP = BM / EPP, ES = BN + 4, EB = EP * ES * 4;  // non-glu fp32 passes
  static constexpr int HR = BN / 2 + 8, HB = BM * HR * 2;                    // glu: bf16 h rows
  static constexpr int QB = BM * (BN / 4) + BM * (BN / 32);                  // gluq: codes + scales
  static constexpr int M1 = RING > EB ? RING : EB, M2 = HB > QB ? HB : QB;
  static constexpr int SMEM = M1 > M2 ? M1 : M2;
  static_assert(WR * 64 == BN && WCP * NTH == BN * 4 && XCP * NTH == BM * 4 && STAGE % 128 == 0 &&
                    SMEM <= (MINB == 2 ? kSmemHalf : kSmemBlock),
                "nv4 pf2 tile");
};

template <int WR, int ST, int KO>
__global__ void __launch_bounds__(Pf2Cfg<WR, ST>::NTH, Pf2Cfg<WR, ST>::MINB) k_pf2(PfArgs a) {
  using C = Pf2Cfg<WR, ST>;
  constexpr int BN = C::BN, BM = C::BM, NTH = C::NTH, WTS = NTH / 64, XTS = NTH / 4;
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wrow = warp >> 1, wcol = warp & 1;
  // grouped raster (k_pf's): kGM token tiles × every weight tile, token tiles fast inside a group
  const int per = kGM * a.ntiles, grp = blockIdx.x / per, rem = blockIdx.x - grp * per;
  const int gm0 = grp * kGM, gsz = min(kGM, a.mtiles - gm0);
  const int mt = gm0 + rem % gsz, nl = rem / gsz;
  const int row0 = nl * BN, tok0 = mt * BM, T0 = row0 >> 4, tiles16 = a.npad >> 4, KB = a.kb >> 5;
  const int nst = KB >> 1, KG = KB >> 2;  // stages of 2 k64 steps, scale groups of 4 (k % 256 == 0)

  // copies: weight chunk tid + NTH·i = tile (tid >> 6) + WTS·i, chunk tid & 63 of its stage's 1 KB; activation chunk
  // tid + NTH·i = token (tid >> 2) + XTS·i, chunk tid & 3 (its swizzled slot the same for every i: XTS % 8 == 0)
  const int wtl = tid >> 6, xr = tid >> 2, xc = tid & 3;
  const uint8_t* wsrc = a.w + (size_t)(T0 + wtl) * KB * 512 + (tid & 63) * 16;
  const size_t wstep = (size_t)WTS * KB * 512;
  const uint8_t* xsrc = a.x + (size_t)(tok0 + xr) * a.ldx + xc * 16;
  const int xdst = C::WST + xr * 64 + ((xc ^ ((xr >> 1) & 3)) << 4);
  auto load_w = [&](int s, int buf) {
    uint8_t* d = sm + buf * C::STAGE + tid * 16;
#pragma unroll
    for (int i = 0; i < C::WCP; i++) {
      const bool ok = T0 + wtl + WTS * i < tiles16;
      cp16(d + i * WTS * 1024, ok ? wsrc + i * wstep + (size_t)s * 1024 : a.w, ok);
    }
  };
  auto load_x = [&](int s, int buf) {
    uint8_t* d = sm + buf * C::STAGE + xdst;
#pragma unroll
    for (int i = 0; i < C::XCP; i++) {
      const bool ok = tok0 + xr + XTS * i < a.M;
      cp16(d + i * XTS * 64, ok ? xsrc + (size_t)i * XTS * a.ldx + (size_t)s * 64 : a.x, ok);
    }
  };
  // weight scale words of stage s: [mi · 2 + kk] = tile T0 + wrow·4 + mi, step 2s + kk, row g + 8·(lane & 1)
  const uint8_t* wsp = a.ws + (size_t)(T0 + wrow * 4) * KB * 64 + (g + 8 * (lane & 1)) * 4;
  auto ld_sa = [&](int s, uint32_t (&w)[8]) {
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
      for (int kk = 0; kk < 2; kk++)
        w[mi * 2 + kk] = T0 + wrow * 4 + mi < tiles16
                             ? __ldg(reinterpret_cast<const uint32_t*>(wsp + ((size_t)mi * KB + 2 * s + kk) * 64))
                             : 0u;
  };
  // activation scale words of group G (k64 steps 4G … 4G + 3): tokens l (xa) and l + 32 (xb) of the warp's 64
  const int ta = tok0 + wcol * 64 + lane;
  const uint8_t* xsa = a.xs + (size_t)ta * a.ldxs;
  const bool oka = ta < a.M, okb = ta + 32 < a.M;
  auto ld_xs = [&](int G, uint4& xa, uint4& xb) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    xa = oka ? __ldg(reinterpret_cast<const uint4*>(xsa + 16 * G)) : z;
    xb = okb ? __ldg(reinterpret_cast<const uint4*>(xsa + 32 * a.ldxs + 16 * G)) : z;
  };
  auto word = [](const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; };

  // prologue: the first stages' weights and the first weight scales before the wait, the activation after it
  uint32_t sa0[8], sa1[8];
  uint4 xa0, xb0, xa1, xb1;
#pragma unroll
  for (int i = 0; i < ST - 1; i++)
    if (i < nst) load_w(i, i);
  ld_sa(0, sa0);
  pdl_wait();
  pdl_launch();
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < nst) load_x(i, i);
    cp_commit();
  }
  ld_xs(0, xa0, xb0);

  float acc[4][8][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  const bool act = tok0 + wcol * 64 < a.M;  // warp-uniform: tokens of this warp exist (else its MMAs: zeros anyway)
  // ldmatrix rows: lane l gives token wcol·64 + 16p + 8·(l >> 4) + (l & 7), logical chunk 2kk + ((l >> 3) & 1)
  const int xrow = (wcol * 64 + 8 * (lane >> 4) + (lane & 7)) * 64, xsw = (lane >> 1) & 3, xhi = (lane >> 3) & 1;
  const int xo0 = (xhi ^ xsw) << 4, xo1 = ((2 + xhi) ^ xsw) << 4;
  uint32_t kf = 0;  // KO 1: the loads folded

  int rd = 0;  // the buffer of stage s (s % ST)
  // stage s: k64 steps 2s, 2s + 1 = steps j0, j0 + 1 of their scale group (xa, xb), weight scales sa
  auto stage = [&](int s, const uint32_t (&sa)[8], const uint4& xa, const uint4& xb, int j0) {
    if constexpr (!(KO & 2)) {
      cp_wait<ST - 2>();
      __syncthreads();  // stage s landed for everyone; buffer (s − 1) % ST is free
      if (s + ST - 1 < nst) {
        const int wb = rd == 0 ? ST - 1 : rd - 1;
        load_w(s + ST - 1, wb);
        load_x(s + ST - 1, wb);
      }
      cp_commit();
    }
    if (act) {
      const uint8_t* W = sm + rd * C::STAGE + wrow * 4 * 1024 + lane * 16;
      const uint8_t* X = sm + rd * C::STAGE + C::WST + xrow;
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        uint32_t b[4][4], sb[8];
#pragma unroll
        for (int p = 0; p < 4; p++) ldsm_x4(b[p][0], b[p][1], b[p][2], b[p][3], X + p * 1024 + (kk ? xo1 : xo0));
#pragma unroll
        for (int nj = 0; nj < 8; nj++)
          sb[nj] = __shfl_sync(~0u, word(nj < 4 ? xa : xb, j0 + kk), (nj & 3) * 8 + g);
#pragma unroll
        for (int mi = 0; mi < 4; mi++) {
          const uint4 A = *reinterpret_cast<const uint4*>(W + mi * 1024 + kk * 512);
          if constexpr (KO & 1) {
            kf ^= A.x ^ A.y ^ A.z ^ A.w ^ sa[mi * 2 + kk];
          } else {
#pragma unroll
            for (int nj = 0; nj < 8; nj++)
              F4::mma(acc[mi][nj], A, b[nj >> 1][2 * (nj & 1)], b[nj >> 1][2 * (nj & 1) + 1], sa[mi * 2 + kk], sb[nj]);
          }
        }
        if constexpr (KO & 1) {
#pragma unroll
          for (int p = 0; p < 4; p++) kf ^= b[p][0] ^ b[p][1] ^ b[p][2] ^ b[p][3] ^ sb[2 * p] ^ sb[2 * p + 1];
        }
      }
    }
    rd = rd == ST - 1 ? 0 : rd + 1;
  };
  // scale group G = stages 2G, 2G + 1; two groups a turn so the scale registers alternate without copies: a stage's
  // weight scales read one stage ahead (sa0 even stages, sa1 odd), a group's activation scales one group ahead
  for (int G = 0; G < KG; G += 2) {
    ld_sa(2 * G + 1, sa1);
    if (G + 1 < KG) ld_xs(G + 1, xa1, xb1);
    stage(2 * G, sa0, xa0, xb0, 0);
    if (G + 1 < KG) ld_sa(2 * G + 2, sa0);
    stage(2 * G + 1, sa1, xa0, xb0, 2);
    if (G + 1 < KG) {
      ld_sa(2 * G + 3, sa1);
      if (G + 2 < KG) ld_xs(G + 2, xa0, xb0);
      stage(2 * G + 2, sa0, xa1, xb1, 0);
      if (G + 2 < KG) ld_sa(2 * G + 4, sa0);
      stage(2 * G + 3, sa1, xa1, xb1, 2);
    }
  }
  if constexpr (KO & 1) acc[0][0][0] = __uint_as_float(kf & 0x3F000000u);
  cp_wait<0>();
  __syncthreads();  // the pipeline is drained: the epilogue's staging aliases it
  epi64<BN, NTH>(a, acc, sm, tid, wrow, wcol, act, row0, tok0, [] { __syncthreads(); });
}

// ---- prefill kind, P2921 nv4_pf4 (gemm_model().nv4_pf4): 256 × 128 with the copies and the MMAs decoupled ------------
// The schedule of the verified warp-specialized pipelines (GLM P2016 mla_pf_ws p630_pf.cuh: 8 consumer warps + one
// producer warpgroup, setmaxnreg 2 · 224 + 56 = 3 · 168, full / empty mbarriers a ring stage; the latent library's
// P2034 form: the producer's cp.async pieces arriving on the full mbarrier through cp.async.mbarrier.arrive.noinc) on
// k_pf2's 256 × 128 tile:
//   · producers (warps 8–11): stage s into buffer s % ST once the consumers released its previous use (empty): the
//     weight codes [16 tiles][2 steps][512 B] and their scale words [16 tiles][2 steps][16 rows][4 B] (gemm_make's bytes,
//     16-B copies), the activation codes (k_pf2's swizzled rows) and scales [128 tokens][2 steps][4 B] (8-B copies); each
//     thread's copies arrive on full[s % ST];
//   · consumers (warps 0–7, k_pf2's 64 × 64 warp tiles): wait full, the A / B fragments and both scales from the stage
//     (LDS — no global loads, no shuffles), the MMAs, then each warp arrives on empty; no CTA barrier in the loop;
//   · the epilogue (epi64) by the 256 consumer threads with named barrier 1.
// The same MMA chains on the same operands as k_pf / k_pf2: the same bits. KO as k_pf2's (1 no MMA, 2 no staging: the
// producers arrive without copying) and 4 = no epilogue (the accumulators summed, nothing stored); QS: epi64's (P2922).
template <int ST>
struct Pf4Cfg {
  static constexpr int BN = 256, BM = 128, NC = 256, NP = 128, NTH = NC + NP, RC = 224, RP = 56;
  static constexpr int WST = BN * 64, XST = BM * 64, WSS = BN / 16 * 128, XSS = BM * 8;  // a stage: 2 k64 steps
  static constexpr int OX = WST, OWS = OX + XST, OXS = OWS + WSS, STAGE = OXS + XSS, RING = ST * STAGE;
  static constexpr int EB = 64 * (BN + 4) * 4, HB = BM * (BN / 2 + 8) * 2, QB = BM * (BN / 4) + BM * (BN / 32);
  static constexpr int E1 = EB > HB ? EB : HB, E2 = E1 > QB ? E1 : QB;
  static constexpr int OBAR = (RING > E2 ? RING : E2), SMEM = OBAR + 2 * ST * 8;
  static_assert(2 * RC + RP == 3 * ((65536 / NTH) / 8 * 8) && STAGE % 128 == 0 && SMEM <= kSmemBlock, "nv4 pf4");
};

__device__ __forceinline__ void cp8(void* smem, const void* gmem, bool ok) {  // 8 B, zero-filled when !ok
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s), "l"(gmem), "r"(ok ? 8 : 0));
}

template <int ST, int KO, bool QS = false>
__global__ void __launch_bounds__(Pf4Cfg<ST>::NTH, 1) k_pf4(PfArgs a) {
  using C = Pf4Cfg<ST>;
  constexpr int BN = C::BN, BM = C::BM;
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + C::OBAR);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int per = kGM * a.ntiles, grp = blockIdx.x / per, rem = blockIdx.x - grp * per;
  const int gm0 = grp * kGM, gsz = min(kGM, a.mtiles - gm0);
  const int mt = gm0 + rem % gsz, nl = rem / gsz;
  const int row0 = nl * BN, tok0 = mt * BM, T0 = row0 >> 4, tiles16 = a.npad >> 4, KB = a.kb >> 5;
  const int nst = KB >> 1;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; b++) latent::mb_init(&full[b], C::NP), latent::mb_init(&empty[b], C::NC / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  pdl_launch();

  if (warp >= C::NC / 32) {  // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(C::RP));
    const int pt = tid - C::NC;
    // weight codes: tile (pt >> 6) + 2i, chunk pt & 63 of its 1 KB; scales: tile pt >> 3, 16-B chunk pt & 7 of its 128 B;
    // activation codes: token (pt >> 2) + 32i, chunk pt & 3 (k_pf2's swizzle); activation scales: token pt, 8 B
    const uint8_t* wsrc = a.w + (size_t)(T0 + (pt >> 6)) * KB * 512 + (pt & 63) * 16;
    const size_t wstep = (size_t)2 * KB * 512;
    const bool wsok = T0 + (pt >> 3) < tiles16;
    const uint8_t* ssrc = a.ws + (size_t)(T0 + (pt >> 3)) * KB * 64 + (pt & 7) * 16;
    const int xr = pt >> 2, xc = pt & 3;
    const uint8_t* xsrc = a.x + (size_t)(tok0 + xr) * a.ldx + xc * 16;
    const int xdst = C::OX + xr * 64 + ((xc ^ ((xr >> 1) & 3)) << 4);
    const bool tsok = tok0 + pt < a.M;
    const uint8_t* tsrc = a.xs + (size_t)(tok0 + pt) * a.ldxs;
    auto load_w = [&](int s, int b) {
      uint8_t* d = sm + b * C::STAGE;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const bool ok = T0 + (pt >> 6) + 2 * i < tiles16;
        cp16(d + pt * 16 + i * 2048, ok ? wsrc + i * wstep + (size_t)s * 1024 : a.w, ok);
      }
      cp16(d + C::OWS + pt * 16, wsok ? ssrc + (size_t)s * 128 : a.ws, wsok);
    };
    auto load_x = [&](int s, int b) {
      uint8_t* d = sm + b * C::STAGE;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const bool ok = tok0 + xr + 32 * i < a.M;
        cp16(d + xdst + i * 32 * 64, ok ? xsrc + (size_t)i * 32 * a.ldx + (size_t)s * 64 : a.x, ok);
      }
      cp8(d + C::OXS + pt * 8, tsok ? tsrc + (size_t)s * 8 : a.xs, tsok);
    };
    if constexpr (!(KO & 2)) {
      for (int s = 0; s < ST && s < nst; s++) load_w(s, s);
    }
    pdl_wait();
    int b = 0;
    uint32_t ph = 0;  // stage s ≥ ST waits for the consumers' release of stage s − ST: empty[b]'s parity (s / ST − 1) & 1
    for (int s = 0; s < nst; s++) {
      if (s >= ST) latent::mb_wait(&empty[b], ph);
      if constexpr (!(KO & 2)) {
        if (s >= ST) load_w(s, b);
        load_x(s, b);
        latent::cp_arrive(&full[b]);
      } else {
        latent::mb_arrive(&full[b]);
      }
      if (++b == ST) {
        b = 0;
        if (s >= 2 * ST - 1) ph ^= 1u;
      }
    }
    cp_wait<0>();
    return;
  }

  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(C::RC));
  pdl_wait();
  const int g = lane >> 2, t = lane & 3, wrow = warp >> 1, wcol = warp & 1;
  float acc[4][8][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  const bool act = tok0 + wcol * 64 < a.M;
  const int xrow = (wcol * 64 + 8 * (lane >> 4) + (lane & 7)) * 64, xsw = (lane >> 1) & 3, xhi = (lane >> 3) & 1;
  const int xo0 = (xhi ^ xsw) << 4, xo1 = ((2 + xhi) ^ xsw) << 4;
  const int srow = (g + 8 * (lane & 1)) * 4;
  uint32_t kf = 0;
  int b = 0;
  uint32_t ph = 0;  // full parity of buffer b
  for (int s = 0; s < nst; s++) {
    latent::mb_wait(&full[b], ph);
    if (act) {
      const uint8_t* st = sm + b * C::STAGE;
      const uint8_t* W = st + wrow * 4 * 1024 + lane * 16;
      const uint8_t* X = st + C::OX + xrow;
      const uint8_t* WS = st + C::OWS + wrow * 4 * 128 + srow;
      uint2 sb2[8];
#pragma unroll
      for (int nj = 0; nj < 8; nj++)
        sb2[nj] = *reinterpret_cast<const uint2*>(st + C::OXS + (wcol * 64 + nj * 8 + g) * 8);
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        uint32_t bb[4][4];
#pragma unroll
        for (int p = 0; p < 4; p++) ldsm_x4(bb[p][0], bb[p][1], bb[p][2], bb[p][3], X + p * 1024 + (kk ? xo1 : xo0));
#pragma unroll
        for (int mi = 0; mi < 4; mi++) {
          const uint4 A = *reinterpret_cast<const uint4*>(W + mi * 1024 + kk * 512);
          const uint32_t sa = *reinterpret_cast<const uint32_t*>(WS + mi * 128 + kk * 64);
          if constexpr (KO & 1) {
            kf ^= A.x ^ A.y ^ A.z ^ A.w ^ sa;
          } else {
#pragma unroll
            for (int nj = 0; nj < 8; nj++)
              F4::mma(acc[mi][nj], A, bb[nj >> 1][2 * (nj & 1)], bb[nj >> 1][2 * (nj & 1) + 1], sa,
                      kk ? sb2[nj].y : sb2[nj].x);
          }
        }
        if constexpr (KO & 1) {
#pragma unroll
          for (int p = 0; p < 4; p++) kf ^= bb[p][0] ^ bb[p][1] ^ bb[p][2] ^ bb[p][3] ^ sb2[2 * p].x ^ sb2[2 * p + 1].y;
        }
      }
    }
    __syncwarp();
    if (lane == 0) latent::mb_arrive(&empty[b]);
    if (++b == ST) b = 0, ph ^= 1u;
  }
  if constexpr (KO & 1) acc[0][0][0] = __uint_as_float(kf & 0x3F000000u);
  if constexpr (KO & 4) {  // knockout: no epilogue work — one sum of the accumulators keeps the MMAs (a never-taken store)
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 8; j++) sum += acc[i][j][0] + acc[i][j][1] + acc[i][j][2] + acc[i][j][3];
    if (sum == 1.25e-37f) *reinterpret_cast<float*>(a.epi == kEpiGluQ ? static_cast<void*>(a.qs) : a.y) = sum;
    return;
  }
  latent::bar_sync(1, C::NC);  // every consumer done with the ring (all its copies landed: each stage's full was waited)
  epi64<BN, C::NC, QS>(a, acc, sm, tid, wrow, wcol, act, row0, tok0, [] { latent::bar_sync(1, C::NC); });
}

}  // namespace gnv4
}  // namespace PLUS_NS
