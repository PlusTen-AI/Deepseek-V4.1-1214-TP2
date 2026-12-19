// gemm_pfmx4.cuh — P2941 pf_mx4 (gemm_model().pf_mx4): the MXFP8 W8A8 prefill kind (fmt_mxfp8_a8) at long K on
// 256 × 128 tiles with the copies and the MMAs decoupled — the library's verified warp-specialized form (gemm_nv4.cuh
// k_pf4, Glimmer P2921; from GLM P2016 p630_pf.cuh and the latent library's P2034) with k_pfmx's operand forms
// (gemm_pf.cuh, GLM P1101). Built where the model's TU defines PLUS_GEMM_PFMX4 1 before gemm_impl.cuh (Muse Glimmer
// 1.5: the vision tower's fc2); off, not built or k < 4096: k_pfmx.
//   · CTA = 256 weight rows × 128 tokens: 8 consumer warps (warp w: rows 64·(w >> 1), tokens 64·(w & 1) — k_pfmx's
//     64 × 64 warp tile: 4 m16 × 8 n8 MMA tiles, each A fragment used 8 times, each B fragment 4 times) + a producer
//     warpgroup; setmaxnreg 2 · 224 + 56 = 3 · 168 (k_pf4's); 3 ring stages of 64 k, a full and an empty mbarrier each;
//     1 CTA an SM;
//   · a stage (26,112 B): weights [16 tiles][2 k32 blocks][512 B] as packed (a tile's 1 KB contiguous in gemm_make's
//     layout), activation rows [128][64 B] (fmt_mxfp8_a8::xchunk's swizzle, k_pfmx's), and — written on a 128-k group's
//     first stage only — the group's weight scales [16 tiles][16 rows][4 blocks] (gemm_make's 64 B a tile a group) and
//     the activation's [128 tokens][4 blocks] (its 4-byte word a token a group);
//   · producers (warps 8–11): stage s into buffer s % 3 once the consumers released its previous use (empty): 8 weight
//     + 4 activation 16-B copies a thread (+ on a group's first stage: a 16-B weight-scale copy for threads < 64, the
//     token's 4-B scale word), arriving on full (cp.async.mbarrier.arrive.noinc); the first stages' weights before
//     griddepcontrol.wait;
//   · consumers: wait full; on a group's first stage the lane's scale words into registers (k_pfmx's words: its row g +
//     8·(lane & 1) of its 4 m16 tiles, its token g of its 8 n8 tiles), kept for the group's second stage; A as one 16-B
//     load a tile a block, B as k_pfmx's 8-B loads; the MMAs; each warp arrives on empty — no CTA barrier in the loop;
//   · the epilogue: pf_store (k_pfmx's arithmetic and stores; E aliasing the drained ring, 2 passes of 64 tokens) by the
//     256 consumers with named barrier 1.
// Every output element: the k32 blocks in ascending k from 0 into acc on the same operands and scales as k_pfmx / the
// base kernel — the same bits; deterministic, chunk invariant. LATE (a chained call): the producers load the activation
// without griddepcontrol.wait, the consumers wait before the store (k_pfmx's rule). KO (tests only,
// PLUS_GEMM_PFMX4_TEST_FORMS; k_pf4's): 1 = no MMA (the operand loads folded into a word), 2 = no staging (the producers
// arrive without copies), 4 = no epilogue (the accumulators summed, nothing stored) — timing knockouts, their outputs
// meaningless.
// Why long K only (glim-u9, C 12-19): the stage runs at ~1.08 µs (×1.10 of the MMA floor), but a tile's epilogue (its
// 64 KB of stores) is not hidden with one CTA an SM — at k 1536 (24 stages a tile) it is 27 % of the time (knockout 4:
// qkv M 16384 1.94 → 1.42 ms) and k_pfmx's two CTAs an SM win; at k 8960 (fc2) it is free. Retired: P2942 (the same
// kernel persistent, also with the CTAs' starts spread over a tile) and P2943 (the store straight from the
// accumulators in 4-byte lane pairs) — neither moved the epilogue (glim-u9 runs 1–3).
#pragma once
#include "kernels/latent/dev.cuh"

namespace PLUS_NS {
namespace gpf {

namespace pmx4 {
constexpr int BN = 256, BM = 128, KS = 64, ST = 3, NJ = 8, NC = 256, NP = 128, NTH = NC + NP, RC = 224, RP = 56;
constexpr int WST = BN * KS, XST = BM * KS, WSS = BN / 16 * 64, XSS = BM * 4;  // a stage: 2 k32 blocks
constexpr int OX = WST, OWS = OX + XST, OXS = OWS + WSS, STAGE = OXS + XSS, RING = ST * STAGE;
using C = Cfg<fmt_mxfp8_a8, BN, BM, ST, KS, NJ, 2>;  // the consumers' warp layout and pf_store's: E aliases the ring
constexpr int OBAR = RING > C::EB ? RING : C::EB, SMEM = OBAR + 2 * ST * 8;
static_assert(C::NTH == NC && C::WC == 2 && STAGE % 128 == 0 && OBAR % 8 == 0 && SMEM <= kSmemBlock &&
                  2 * RC + RP == 3 * ((65536 / NTH) / 8 * 8),
              "pf_mx4 tile");
}  // namespace pmx4

template <bool LATE, int KO>
__global__ void __launch_bounds__(pmx4::NTH, 1) k_pfmx4(Args a) {
  using P = fmt_mxfp8_a8;
  using namespace pmx4;
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + OBAR);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // grouped raster (k_pfmx's): GM token tiles × every weight tile, token tiles fast inside a group
  const int per = GM * a.ntiles, grp = blockIdx.x / per, rem = blockIdx.x - grp * per;
  const int gm0 = grp * GM, gsz = min(GM, a.mtiles - gm0);
  const int mt = gm0 + rem % gsz, ntg = rem / gsz;
  Part P_ = a.p[0];
#pragma unroll
  for (int i = 1; i < kGemmMaxParts; i++)
    if (i < a.np && ntg >= a.p[i].nt0) P_ = a.p[i];
  const int nl = ntg - P_.nt0, row0 = nl * BN, tok0 = mt * BM, T0 = row0 >> 4, tiles16 = P_.npad >> 4;
  const int KB = a.k >> 5, nst = a.k / KS;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; b++) latent::mb_init(&full[b], NP), latent::mb_init(&empty[b], NC / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  pdl_launch();

  if (warp >= NC / 32) {  // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC;
    // weight codes: tile (pt >> 6) + 2i, chunk pt & 63 of its stage's 1 KB; weight scales (pt < 64): tile pt >> 2, 16-B
    // chunk pt & 3 of its group's 64 B; activation codes: token (pt >> 2) + 32i, chunk pt & 3 (its swizzled slot the same
    // for every i); activation scale word: token pt
    const uint8_t* wsrc = P_.w + (size_t)(T0 + (pt >> 6)) * KB * 512 + (pt & 63) * 16;
    const size_t wstep = (size_t)2 * KB * 512;
    const bool wsok = pt < 64 && T0 + (pt >> 2) < tiles16;
    const uint8_t* ssrc = P_.ws + (size_t)(T0 + (pt >> 2)) * KB * 16 + (pt & 3) * 16;
    const int xr = pt >> 2, xc = pt & 3;
    const uint8_t* xsrc = a.x + (size_t)(tok0 + xr) * a.ldx + xc * 16;
    const int xdst = OX + xr * KS + (P::xchunk(xr, xc, KS) << 4);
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
    const int pre = min(ST, nst);  // the first stages' weights before griddepcontrol.wait (their buffers free)
    if constexpr (!(KO & 2))
      for (int s = 0; s < pre; s++) load_w(s, s);
    if constexpr (!LATE) pdl_wait();
    int b = 0;
    uint32_t ph = 0;  // stage s ≥ ST waits for the consumers' release of stage s − ST: empty[b]'s parity (s / ST − 1) & 1
    for (int s = 0; s < nst; s++) {
      if (s >= ST) latent::mb_wait(&empty[b], ph);
      if constexpr (KO & 2) {
        latent::mb_arrive(&full[b]);
      } else {
        if (s >= pre) load_w(s, b);
        load_x(s, b);
        latent::cp_arrive(&full[b]);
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
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t4 = lane & 3, wrow = warp >> 1, wcol = warp & 1;
  const int srow = (g + 8 * (lane & 1)) * 4;
  const bool act = tok0 + wcol * 64 < a.M;  // warp-uniform: tokens of this warp exist (else its MMAs: zeros anyway)
  float acc[4][NJ][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  uint32_t ws[4], xs[NJ];
  uint32_t kf = 0;  // KO 1: the loads folded
  int b = 0;
  uint32_t ph = 0;  // full parity of buffer b
  for (int s = 0; s < nst; s++) {
    latent::mb_wait(&full[b], ph);
    if (act) {
      const uint8_t* st = sm + b * STAGE;
      if (!(s & 1)) {  // a group's first stage: its scale words, kept for its second
#pragma unroll
        for (int mi = 0; mi < 4; mi++) ws[mi] = *reinterpret_cast<const uint32_t*>(st + OWS + (wrow * 4 + mi) * 64 + srow);
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) xs[nj] = *reinterpret_cast<const uint32_t*>(st + OXS + (wcol * 64 + nj * 8 + g) * 4);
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
          if constexpr (KO & 1) {
            kf ^= A.x ^ A.y ^ A.z ^ A.w ^ sa;
          } else {
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) mma_mx(acc[mi][nj], A.x, A.y, A.z, A.w, B[nj][0], B[nj][1], sa, sb[nj]);
          }
        }
        if constexpr (KO & 1) {
#pragma unroll
          for (int nj = 0; nj < NJ; nj++) kf ^= B[nj][0] ^ B[nj][1] ^ sb[nj];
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
      for (int j = 0; j < NJ; j++) sum += acc[i][j][0] + acc[i][j][1] + acc[i][j][2] + acc[i][j][3];
    if (sum == 1.25e-37f) *reinterpret_cast<float*>(P_.y ? P_.y : P_.qs) = sum;
    return;
  }
  pdl_wait();  // (LATE: the predecessor finishes before the store)
  latent::bar_sync(1, NC);  // every consumer is done with the ring (every stage's full was waited: its copies landed)
  pf_store<P, C>(a, P_, acc, sm, nl, row0, tok0, [] { latent::bar_sync(1, NC); });
}

}  // namespace gpf
}  // namespace PLUS_NS
