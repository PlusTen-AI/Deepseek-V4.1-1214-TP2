// gemm_pfmxw.cuh — P1065 pf_mxw (gemm_model().pf_mxw): the MXFP8 W8A8 prefill kind (fmt_mxfp8_a8) on k_pfmx4's
// 256 × 128 warp-specialized tile (gemm_pfmx4.cuh, P2941) with the tile's epilogue off the CTA: each consumer warp
// rounds its own 64 × 64 accumulators through a private staging slot (16 tokens a pass, bf16 rows padded to 144 B: lane
// pairs swap one value so every shared store is a bf16x2 of two adjacent features, conflict-free) and stores whole
// 128-B lines (16 B a lane) — no CTA barrier, no aliasing of the ring: the producers may fill the next tile's stages
// while the consumers store (form 17, persistent: one CTA an SM over the tiles in the raster's order, tile b, b + grid
// …), and with a CTA a tile (form 7: the same kernel on a grid of every tile, its loop taken once) a CTA exits as soon as
// its warps have issued their stores. (One instance per LATE: a separate straight-line one-tile instance spilled — STACK
// 32–48 B in cuobjdump, test_gemmlib p3/p4's guard; the loop form builds with STACK 0.) Built where the model's TU
// defines PLUS_GEMM_PFMXW 1 before gemm_impl.cuh (Mistral 5 Nano: its MXFP8 trunk at K 2048 … 12288).
//   · Why (k_pfmx4 at short K, glim-u9): its stages run at ×1.10 of the MMA floor but the tile's epilogue (pf_store:
//     fp32 through the drained ring in 2 passes behind CTA barriers, then the stores) is not hidden with one CTA an SM;
//     k_pfmx's two CTAs an SM hide it but move 66 B a QMMA through L2 → shared (the ~34 GB/s/SM data path: ~×1.21 at
//     best) where this tile moves 49 B.
//   · shared memory: the ring (3 stages of 64 k, k_pfmx4's 26,112 B layout and copies) | 8 staging slots of 2,304 B |
//     the full / empty mbarriers — 96,816 B, 1 CTA an SM.
//   · the raster: k_pfmx's grouped order (token tiles fast inside a group) with groups of 16 token tiles where the
//     group's activation rows fit a 12 MiB share of L2 (16 · 128 · k bytes ≤ 12 MiB: each weight tile read from DRAM
//     once a 2048-row lane), else 8 (k_pfmx's GM).
// Epilogues: kEpiBf16, kEpiRelu2, kEpiAdd of a plain weight (the rule sends glu / f32 weights elsewhere) — pf_store's
// arithmetic per element: h = bf16(v); relu2c(h) rounded to bf16; bf16(fl(h + e)) — and kEpiRelu2Q (these forms alone):
// kEpiRelu2's bf16 values quantized by ActMxBc as gemm_act_quant (k_act_q8) does over the same rows: a 32-feature group's
// amax (fmaxf of |x| from 0: exact in any order) on its 4 lanes, the scale byte and e4m3 bytes. Every output element: the k32 blocks
// in ascending k from 0 into acc on the same operands and scales as k_pfmx / k_pfmx4 — the same bits; deterministic,
// chunk invariant, whichever CTA takes a tile.
#pragma once
#include "kernels/latent/dev.cuh"

namespace PLUS_NS {
namespace gpf {

namespace pmxw {
constexpr int BN = 256, BM = 128, KS = 64, ST = 3, NJ = 8, NC = 256, NP = 128, NTH = NC + NP, RC = 224, RP = 56;
constexpr int WST = BN * KS, XST = BM * KS, WSS = BN / 16 * 64, XSS = BM * 4;  // a stage: 2 k32 blocks (k_pfmx4's)
constexpr int OX = WST, OWS = OX + XST, OXS = OWS + WSS, STAGE = OXS + XSS, RING = ST * STAGE;
constexpr int SROW = 144, SSLOT = 16 * SROW;  // staging: 16 tokens × 64 bf16 features, rows padded to 144 B
constexpr int OSTG = RING, OBAR = OSTG + (NC / 32) * SSLOT, SMEM = OBAR + 2 * ST * 8;
static_assert(STAGE % 128 == 0 && OSTG % 16 == 0 && OBAR % 8 == 0 && SMEM <= kSmemBlock &&
                  2 * RC + RP == 3 * ((65536 / NTH) / 8 * 8),
              "pf_mxw tile");
// the raster group (token tiles) of a call: 16 where 16 · 128 · k bytes of activation rows fit 12 MiB, else GM
__host__ __device__ __forceinline__ int group(int mtiles, int k) {
  return mtiles >= 16 && 16l * BM * k <= (12l << 20) ? 16 : GM;
}
}  // namespace pmxw

// one consumer warp's epilogue: acc (its 64 weight rows f0 … f0 + 63 × 64 tokens t0 … t0 + 63) → y, 16 tokens a pass
// through the warp's staging slot stg
__device__ __forceinline__ void pfw_store(const Args& a, const Part& P_, const float (&acc)[4][8][4], uint8_t* stg,
                                          int f0, int t0, int lane) {
  using namespace pmxw;
  const int g = lane >> 2, t = lane & 3, odd = g & 1;
  const int epi = P_.epi, nout = P_.n;
  const bool r2 = epi == kEpiRelu2 || epi == kEpiRelu2Q;
  auto val = [&](float v) { return r2 ? relu2c(bf16r(v), a.rc, a.rci) : v; };  // (rounded at the pack)
#pragma unroll
  for (int c = 0; c < 4; c++) {  // tokens t0 + 16c … + 15: the n8 tiles 2c, 2c + 1 (unrolled: acc's indices constant)
#pragma unroll
    for (int j = 0; j < 2; j++) {
#pragma unroll
      for (int mi = 0; mi < 4; mi++) {
        const int nj = 2 * c + j;
        const float v0 = val(acc[mi][nj][0]), v1 = val(acc[mi][nj][1]);  // (r, m) (r, m + 1)
        const float v2 = val(acc[mi][nj][2]), v3 = val(acc[mi][nj][3]);  // (r + 8, m) (r + 8, m + 1)
        // lane pairs g, g ^ 1: the even lane keeps token m (features r, r + 1), the odd one token m + 1 (r − 1, r)
        const float r01 = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
        const float r23 = __shfl_xor_sync(0xffffffffu, odd ? v2 : v3, 4);
        const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(r01, v1) : __floats2bfloat162_rn(v0, r01);
        const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(r23, v3) : __floats2bfloat162_rn(v2, r23);
        const int lt = j * 8 + 2 * t + odd, lf = mi * 16 + (g & ~1);
        *reinterpret_cast<__nv_bfloat162*>(stg + lt * SROW + lf * 2) = lo;
        *reinterpret_cast<__nv_bfloat162*>(stg + lt * SROW + (lf + 8) * 2) = hi;
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; it++) {  // 4 tokens an instruction, 8 lanes a token's 128 B
      const int lt = it * 4 + (lane >> 3), pc = lane & 7, tok = t0 + c * 16 + lt, f = f0 + pc * 8;
      const bool ok = tok < a.M && f < nout;
      if (epi == kEpiRelu2Q) {  // the token's 32-feature group on 4 lanes: gemm_act_quant's ActMxBc bytes (every lane
                                // takes part in the shuffles)
        const uint4 v = ok ? *reinterpret_cast<const uint4*>(stg + lt * SROW + pc * 16) : make_uint4(0, 0, 0, 0);
        const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
        float x8[8], m = ActMxBc::kM0;
#pragma unroll
        for (int e = 0; e < 4; e++) {
          x8[2 * e] = __uint_as_float(w4[e] << 16), x8[2 * e + 1] = __uint_as_float(w4[e] & 0xffff0000u);
          m = fmaxf(m, fmaxf(fabsf(x8[2 * e]), fabsf(x8[2 * e + 1])));
        }
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        if (!ok) continue;
        const ActMxBc::S sc = ActMxBc::scale(m);
        uint32_t q0 = 0, q1 = 0;
#pragma unroll
        for (int e = 0; e < 4; e++) q0 |= ActMxBc::q(x8[e], sc) << (8 * e), q1 |= ActMxBc::q(x8[4 + e], sc) << (8 * e);
        uint8_t* qr = P_.q + (size_t)tok * P_.ldq;
        *reinterpret_cast<uint2*>(qr + f) = make_uint2(q0, q1);
        if (!(pc & 3)) reinterpret_cast<uint8_t*>(P_.qs)[(size_t)tok * P_.ldq + (f >> 5)] = uint8_t(sc);
        continue;
      }
      if (!ok) continue;
      uint4 v = *reinterpret_cast<const uint4*>(stg + lt * SROW + pc * 16);
      if (epi == kEpiAdd) {
        const uint4 eu = *reinterpret_cast<const uint4*>(P_.e + (size_t)tok * P_.lde + f);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        const uint32_t ew[4] = {eu.x, eu.y, eu.z, eu.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float lo = __fadd_rn(__uint_as_float(w[i] << 16), __uint_as_float(ew[i] << 16));
          const float hi = __fadd_rn(__uint_as_float(w[i] & 0xffff0000u), __uint_as_float(ew[i] & 0xffff0000u));
          __nv_bfloat162 hb = __floats2bfloat162_rn(lo, hi);
          w[i] = *reinterpret_cast<uint32_t*>(&hb);
        }
        v = make_uint4(w[0], w[1], w[2], w[3]);
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(P_.y) + (size_t)tok * P_.ldy + f) = v;
    }
    __syncwarp();  // (the slot's next pass overwrites it)
  }
}

template <bool LATE>
__global__ void __launch_bounds__(pmxw::NTH, 1) k_pfmxw(Args a) {
  using P = fmt_mxfp8_a8;
  using namespace pmxw;
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + OBAR);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int ntot = a.mtiles * a.ntiles, gm = group(a.mtiles, a.k);
  const int KB = a.k >> 5, nst = a.k / KS;
  // the raster (k_pfmx's form, group gm): tile index → token tile mt, launch weight tile ntg
  auto place = [&](int idx, int& mt, int& ntg) {
    const int per = gm * a.ntiles, grp = idx / per, rem = idx - grp * per;
    const int gm0 = grp * gm, gsz = min(gm, a.mtiles - gm0);
    mt = gm0 + rem % gsz, ntg = rem / gsz;
  };
  auto part = [&](int ntg) {
    Part p = a.p[0];
#pragma unroll
    for (int i = 1; i < kGemmMaxParts; i++)
      if (i < a.np && ntg >= a.p[i].nt0) p = a.p[i];
    return p;
  };
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; b++) latent::mb_init(&full[b], NP), latent::mb_init(&empty[b], NC / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  pdl_launch();

  if (warp >= NC / 32) {  // ================= producers (k_pfmx4's copies; stages counted over the CTA's tiles) =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC, xr = pt >> 2, xc = pt & 3;
    const int xdst = OX + xr * KS + (P::xchunk(xr, xc, KS) << 4);
    int it = 0;  // the CTA's stage count: buffer it % ST, its use it / ST
    auto tile = [&](int idx, bool first) {
      int mt, ntg;
      place(idx, mt, ntg);
      const Part P_ = part(ntg);
      const int T0 = (ntg - P_.nt0) * (BN / 16), tok0 = mt * BM, tiles16 = P_.npad >> 4;
      const uint8_t* wsrc = P_.w + (size_t)(T0 + (pt >> 6)) * KB * 512 + (pt & 63) * 16;
      const size_t wstep = (size_t)2 * KB * 512;
      const bool wsok = pt < 64 && T0 + (pt >> 2) < tiles16;
      const uint8_t* ssrc = P_.ws + (size_t)(T0 + (pt >> 2)) * KB * 16 + (pt & 3) * 16;
      const uint8_t* xsrc = a.x + (size_t)(tok0 + xr) * a.ldx + xc * 16;
      const bool tsok = tok0 + pt < a.M;
      const uint32_t* tsrc = reinterpret_cast<const uint32_t*>(a.xs) + (size_t)(tok0 + pt) * a.ldxs;
      auto load_w = [&](int s, int bb) {
        uint8_t* d = sm + bb * STAGE;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const bool ok = T0 + (pt >> 6) + 2 * i < tiles16;
          cp16(d + pt * 16 + i * 2048, ok ? wsrc + i * wstep + (size_t)s * 1024 : P_.w, ok);
        }
        if (!(s & 1) && pt < 64) cp16(d + OWS + pt * 16, wsok ? ssrc + (size_t)(s >> 1) * 64 : P_.ws, wsok);
      };
      auto load_x = [&](int s, int bb) {
        uint8_t* d = sm + bb * STAGE;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const bool ok = tok0 + xr + 32 * i < a.M;
          cp16(d + xdst + i * 32 * KS, ok ? xsrc + (size_t)i * 32 * a.ldx + (size_t)s * KS : a.x, ok);
        }
        if (!(s & 1)) cp4(d + OXS + pt * 4, tsok ? static_cast<const void*>(tsrc + (s >> 1)) : a.xs, tsok);
      };
      // the first tile: its first stages' weights before griddepcontrol.wait (their buffers free)
      const int pre = first ? min(ST, nst) : 0;
      for (int s = 0; s < pre; s++) load_w(s, s);
      if constexpr (!LATE)
        if (first) pdl_wait();
      for (int s = 0; s < nst; s++, it++) {
        const int b = it % ST;
        if (it >= ST) latent::mb_wait(&empty[b], uint32_t((it / ST - 1) & 1));
        if (s >= pre) load_w(s, b);
        load_x(s, b);
        latent::cp_arrive(&full[b]);
      }
    };
    for (int idx = blockIdx.x; idx < ntot; idx += int(gridDim.x)) tile(idx, idx == int(blockIdx.x));
    cp_wait<0>();
    return;
  }

  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t4 = lane & 3, wrow = warp >> 1, wcol = warp & 1;
  const int srow = (g + 8 * (lane & 1)) * 4;
  uint8_t* stg = sm + OSTG + warp * SSLOT;
  int it = 0;
  auto tile = [&](int idx, bool first) {
    int mt, ntg;
    place(idx, mt, ntg);
    const Part P_ = part(ntg);
    const int row0 = (ntg - P_.nt0) * BN, tok0 = mt * BM;
    const bool act = tok0 + wcol * 64 < a.M;  // warp-uniform: tokens of this warp exist (else its MMAs: zeros anyway)
    float acc[4][NJ][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    uint32_t ws[4], xs[NJ];
    for (int s = 0; s < nst; s++, it++) {
      const int b = it % ST;
      latent::mb_wait(&full[b], uint32_t((it / ST) & 1));
      if (act) {
        const uint8_t* st = sm + b * STAGE;
        if (!(s & 1)) {  // a group's first stage: its scale words, kept for its second
#pragma unroll
          for (int mi = 0; mi < 4; mi++)
            ws[mi] = *reinterpret_cast<const uint32_t*>(st + OWS + (wrow * 4 + mi) * 64 + srow);
#pragma unroll
          for (int nj = 0; nj < NJ; nj++)
            xs[nj] = *reinterpret_cast<const uint32_t*>(st + OXS + (wcol * 64 + nj * 8 + g) * 4);
        }
        const uint8_t* W = st + wrow * 4 * 1024 + lane * 16;
        const uint8_t* X = st + OX;
        const int kq0 = (s & 1) * 2;
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
          const int sh = 8 * (kq0 + kk);
          uint32_t B[NJ][2], sb[NJ];
#pragma unroll
          for (int nj = 0; nj < NJ; nj++) {
            const int r = wcol * 64 + nj * 8 + g;
            const uint2 v =
                *reinterpret_cast<const uint2*>(X + r * KS + (P::xchunk(r, kk * 2 + (t4 >> 1), KS) << 4) + (t4 & 1) * 8);
            B[nj][0] = v.x, B[nj][1] = v.y, sb[nj] = (xs[nj] >> sh) & 0xffu;
          }
#pragma unroll
          for (int mi = 0; mi < 4; mi++) {
            const uint4 A = *reinterpret_cast<const uint4*>(W + mi * 1024 + kk * 512);
            const uint32_t sa = (ws[mi] >> sh) & 0xffu;
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) mma_mx(acc[mi][nj], A.x, A.y, A.z, A.w, B[nj][0], B[nj][1], sa, sb[nj]);
          }
        }
      }
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&empty[b]);
    }
    if (first) pdl_wait();  // (LATE: the predecessor finishes before the first store)
    if (act) pfw_store(a, P_, acc, stg, row0 + wrow * 64, tok0 + wcol * 64, lane);
  };
  for (int idx = blockIdx.x; idx < ntot; idx += int(gridDim.x)) tile(idx, idx == int(blockIdx.x));
}

}  // namespace gpf
}  // namespace PLUS_NS
