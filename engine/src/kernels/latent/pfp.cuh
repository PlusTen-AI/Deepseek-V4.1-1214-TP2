// pfp.cuh — the one-pass prefill skeleton (pf.cuh k_pf) as a persistent grid: k_pfp<Pol, XP>. k_pf's bits — every
// output element the same — for the two-group policies k_pf serves with bf16 rows (kHeads 32, not kFp8, one key kind):
// the same items (row, 32-head pair), the same compacted list (the valid entries in list order) or window, tiles of
// KT = 16 keys (the last one zero past its keys), the same QK chains, online softmax, bf16(P)·V chain and the end
// (Pol::pf_head / pf_out2). Scheduling only:
//  - one CTA an SM, items blockIdx.x, + gridDim.x, … (row-major (row, pair) as k_pf's grid): the producer warp streams
//    every item's tiles through the NB tile buffers with no gap between items (a sentinel tile of 0 keys ends an item;
//    the consumers release it as a tile); a listed item's row comes into the key array by cp.async right after the
//    previous item's last tile was issued and is compacted there in place by the producer's lanes (32 entries a step,
//    a ballot each: the list order); it prefetches the next item's q rows and list row into L2 when it starts an item;
//    the key rows come by the hardware bulk copy (dev.cuh bulk_row_cta: no driver routine); the consumers load an
//    item's q fragments at its first tile — k_pf's per-CTA start (mbarrier init, compaction by all threads, the first
//    copies' latency) and tail (o stores, CTA exit) once a CTA instead of once an item;
//  - the turns as k_pf's (G0 QK, G1 QK, G0 P·V, G1 P·V); its QK-only and P·V-only steps as separate code (no runtime
//    test inside the unrolled k16 loops); the softmax on all 32 lanes of a consumer warp, 2 keys a lane (k_pf: 16 lanes,
//    4 keys each) — the same sums in the same tree (each per-head value the same in every lane of the head).
// Listed policies also give const int* pf_list(P, r) (row r's list, width() entries, a multiple of 4) and
// int pf_conv(P, entry) (an entry → its code, −1: none; pf_code = pf_conv of the entry). Smem as k_pf's two-group form
// (96 KB at kQk 576: one CTA an SM).
// FR (the third template argument, default false = the form above): the two groups free-running — no tensor-core turns;
// each group's own barrier orders its scores → softmax → P·V, the buffers' empty mbarriers (every consumer warp) the
// reuse as before. The same bits. Measured for Hy4.1's DSA partials (P2047, A 12-26, 8192 rows): −13 … −16 %; four
// producer warps instead of one (bulk rows spread over them) gave nothing, alone or with FR.
#pragma once
#include <type_traits>  // std::true_type (the step forms)

#include "kernels/latent/pf.cuh"

namespace PLUS_NS {
namespace latent {

namespace pfp {
constexpr int KT = 16, NB = 4;
template <class Pol>
constexpr int threads() { return 32 * (8 + 1); }  // 8 consumer warps + the producer

template <class Pol, bool XP>
struct Smem {
  bf16 k[NB][KT][dec::row_stride<Pol>()];
  float s[2][4][16][KT + 4];
  bf16 p[2][16][KT + 8];
  bf16 pl[2][16][XP ? KT + 8 : 1];
  float f[2][16];
  float fin[2][16];
  alignas(16) int key[Pol::kKeyPad];  // an item's list row (cp.async), then its codes
  int n[NB];
  uint64_t full[NB], empty[NB];
};

__device__ __forceinline__ void l2_prefetch(const void* p) {
  asm volatile("prefetch.global.L2::evict_normal [%0];\n" ::"l"(p));
}
// item (r, pr): its q rows (the pair's 32 heads) and list row → L2, by the 32 lanes of a warp
template <class Pol>
__device__ __forceinline__ void prefetch_item(const typename Pol::Params& P, int r, int pr, int lane) {
  constexpr int LPH = (Pol::kQk * 2 + 127) / 128;  // 128-byte lines a head's q
  for (int i = lane; i < 32 * LPH; i += 32)
    l2_prefetch(reinterpret_cast<const uint8_t*>(Pol::q(P, r, 32 * pr + i / LPH)) + 128 * (i % LPH));
  if (Pol::listed(P)) {
    const int* li = Pol::pf_list(P, r);
    const int w = Pol::width(P, Pol::row(P, r));
    for (int i = 32 * lane; i < w; i += 32 * 32) l2_prefetch(li + i);
  }
}
}  // namespace pfp

// grid min(items, SMs) (items = rows × pairs), pfp::threads<Pol>() threads, sizeof(pfp::Smem<Pol, XP>) bytes
template <class Pol, bool XP, bool FR = false>
__global__ void __launch_bounds__(pfp::threads<Pol>(), 1) k_pfp(typename Pol::Params P, int items) {
  using namespace pfp;
  using E = typename Pol::Exp;
  constexpr int kThr = threads<Pol>(), QQ = Pol::kQk / 4, KS = QQ / 16, RB = row_bytes_max<Pol>();
  static_assert(check_shape<Pol>() && groups<Pol>() == 2 && !Pol::kFp8 && !Kinds2<Pol>::value,
                "k_pfp: two 16-head groups over bf16 rows of one kind");
  constexpr int HC = heads_cta<Pol>(), NC = 8;
  constexpr int VD = vdims<Pol>(), VO = voff<Pol>(), VW = VD / 4, NJ = VD / 32, NJJ = VW / 16;
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem<Pol, XP>& S = *reinterpret_cast<Smem<Pol, XP>*>(smraw);
  pdl_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int npr = Pol::pairs(P);
  const int i0 = blockIdx.x, i1 = items, di = gridDim.x;  // the CTA's items: blockIdx.x, + gridDim.x, …
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mb_init(&S.full[b], 1), mb_init(&S.empty[b], NC);
    mb_fence_init();
  }
  pdl_wait();
  __syncthreads();
  (void)kThr;
  const bool listed = Pol::listed(P);

  if (warp == NC) {  // producer: every item's tiles, then its sentinel; tile ti → buffer ti % NB
    const uint64_t pol = pol_last();
    const unsigned below = (1u << lane) - 1;
    int ti = 0;
    for (int it = i0; it < i1; it += di) {
      const int r = it / npr;
      const typename Pol::Row rw = Pol::row(P, r);
      if (it + di < i1) prefetch_item<Pol>(P, (it + di) / npr, (it + di) % npr, lane);
      int st = 0, nk = 0;
      if (listed) {  // the list row → S.key by cp.async (the previous item's codes all issued), compacted in place:
        // its valid entries (codes: Pol::pf_conv) in list order — 32 entries a step, a write never past a read
        const int w = Pol::width(P, rw);
        const int* li = Pol::pf_list(P, r);
        for (int j = lane; 4 * j < w; j += 32) cp_async16(&S.key[4 * j], li + 4 * j, true);
        cp_commit();
        cp_wait0();
        __syncwarp();
        for (int k = 0; 32 * k < w; k++) {
          const int i = 32 * k + lane;
          const int c = i < w ? Pol::pf_conv(P, S.key[i]) : -1;
          __syncwarp();
          const unsigned bb = __ballot_sync(0xffffffffu, c >= 0);
          if (c >= 0) S.key[nk + __popc(bb & below)] = c;
          nk += __popc(bb);
        }
        __syncwarp();
      } else {
        Pol::window(P, rw, st, nk);
      }
      for (int e = 0;; e += KT) {
        const int b = ti % NB;
        const int n = max(0, min(KT, nk - e));
        const int code = lane < n ? (listed ? S.key[e + lane] : st + e + lane) : -1;
        if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
        if (n > 0 && n < KT) {  // the item's last tile: rows n … 15 zero (read by the MMAs, P = 0 there)
          for (int i = lane; i < (KT - n) * (row_vals<Pol>() / 8); i += 32) {
            const int kk = n + i / (row_vals<Pol>() / 8), part = i % (row_vals<Pol>() / 8);
            *reinterpret_cast<uint4*>(&S.k[b][kk][part * 8]) = make_uint4(0, 0, 0, 0);
          }
          fence_async_smem();
        }
        __syncwarp();
        if (lane == 0) {
          S.n[b] = n;
          mb_expect(&S.full[b], uint32_t(n) * RB);
        }
        __syncwarp();
        if (lane < n) bulk_row_cta<RB>(&S.k[b][lane][0], Pol::key(P, rw, code), &S.full[b], pol);
        ti++;
        if (n == 0) break;
      }
    }
    return;
  }

  // consumers
  const int grp = warp >> 2, wg = warp & 3, kq = wg;          // QK: dims QQ·kq …, the tile's 16 keys
  // softmax: head sh, keys 2·kg, 2·kg + 1 — all 32 lanes, 8 a head (k_pf: lanes 0…15, 4 keys each; the same sum tree)
  const int sh = 4 * wg + (lane >> 3), kg = lane & 7;
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;        // my turn, the other group's turn, my group
  int ti = 0;
  for (int it = i0; it < i1; it += di) {
    const int pr = it % npr, r = it / npr;
    const int hb = HC * pr + 16 * grp, hs = 2 * pr + grp;  // the group's first head, its 16-head set
    uint32_t qb[2][KS][2];
#pragma unroll
    for (int nt = 0; nt < 2; nt++) {
      const bf16* q0 = Pol::q(P, r, hb + g + 8 * nt) + QQ * kq + 2 * t;
#pragma unroll
      for (int kk = 0; kk < KS; kk++)
        qb[nt][kk][0] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk)),
        qb[nt][kk][1] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk + 8));
    }
    float o[NJ][4];  // P·V: dims VO + VW·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
    for (int j = 0; j < NJ; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m = -INFINITY, l = 0.f, rp = -INFINITY;  // max, sum (against m), o's reference
    if constexpr (!FR)
      if (grp == 1) bar_arrive(1, 256);  // G0 starts

    // QK of buffer b: the group's Sᵀ partial (dims QQ·kq …) → S.s; K fragments two k16 steps ahead. step(kk) issues
    // k16 step kk (T1: interleaved with the P·V steps)
    // online softmax of the tile, head sh of the group: k_pf's arithmetic — the scores' quarter sums, the tile max, ref,
    // p, the sum ((p0 + p1) + (p2 + p3)) of 4 consecutive keys, then of 4-key sums (xor 1 | xor 2 there, xor 2 | xor 4
    // here) — on 2 keys a lane
    const auto softmax = [&](int n) {
      float sc[2], p[2];
      {
        const float2 a0 = *reinterpret_cast<const float2*>(&S.s[grp][0][sh][2 * kg]);
        const float2 a1 = *reinterpret_cast<const float2*>(&S.s[grp][1][sh][2 * kg]);
        const float2 a2 = *reinterpret_cast<const float2*>(&S.s[grp][2][sh][2 * kg]);
        const float2 a3 = *reinterpret_cast<const float2*>(&S.s[grp][3][sh][2 * kg]);
        sc[0] = 2 * kg < n ? __fmul_rn(__fadd_rn(__fadd_rn(a0.x, a1.x), __fadd_rn(a2.x, a3.x)), Pol::kScale) : -INFINITY;
        sc[1] = 2 * kg + 1 < n ? __fmul_rn(__fadd_rn(__fadd_rn(a0.y, a1.y), __fadd_rn(a2.y, a3.y)), Pol::kScale)
                               : -INFINITY;
      }
      float mt = fmaxf(sc[0], sc[1]);
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
      const float mn = fmaxf(m, mt), ref = __fsub_rn(m, mt) > 64.f ? mn : mt;
      p[0] = E::ex(__fsub_rn(sc[0], ref)), p[1] = E::ex(__fsub_rn(sc[1], ref));
      const float up = E::ex(__fsub_rn(rp, ref)), dn = E::ex(__fsub_rn(ref, mn)), fac = E::ex(__fsub_rn(m, mn));
      float sum = __fadd_rn(p[0], p[1]);                          // (p0 + p1) | (p2 + p3) of 4 consecutive keys
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));  // the 4 keys
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
      l = __fadd_rn(__fmul_rn(l, fac), __fmul_rn(sum, dn));
      m = mn, rp = ref;
      *reinterpret_cast<uint32_t*>(&S.p[grp][sh][2 * kg]) = pack2(p[0], p[1]);
      if constexpr (XP)
        *reinterpret_cast<uint32_t*>(&S.pl[grp][sh][2 * kg]) =
            pack2(__fsub_rn(p[0], rbf(p[0])), __fsub_rn(p[1], rbf(p[1])));
      if (kg == 0) S.f[grp][sh] = up;
    };
    const auto store_s = [&](const float (&acc)[2][4]) {
#pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        const int hh = 8 * nt + 2 * t;
        S.s[grp][kq][hh][g] = acc[nt][0], S.s[grp][kq][hh + 1][g] = acc[nt][1];
        S.s[grp][kq][hh][g + 8] = acc[nt][2], S.s[grp][kq][hh + 1][g + 8] = acc[nt][3];
      }
    };
    const auto scale_o = [&]() {  // o·f (the tile's ex(ref' − ref) a head)
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < NJ; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
    };
    // QK of buffer kb (QK: acc, the scores) or P·V of buffer vb (PV) — each its own code
    const auto mmas = [&](auto qk, auto pv, int kb, int vb, float (&acc)[2][4]) {
      constexpr bool QK = decltype(qk)::value, PV = decltype(pv)::value;
      uint32_t a[3][4], v[3][4], pa[4], pq[4];
      const bf16* kr = &S.k[kb][lane & 15][QQ * kq + (lane >> 4) * 8];
      const bf16* vr = &S.k[vb][lane & 15][VO + VW * wg + (lane >> 4) * 8];
      if constexpr (PV) {
        ldsm_x4(pa[0], pa[1], pa[2], pa[3], &S.p[grp][lane & 15][(lane >> 4) * 8]);
        if constexpr (XP) ldsm_x4(pq[0], pq[1], pq[2], pq[3], &S.pl[grp][lane & 15][(lane >> 4) * 8]);
        ldsm_x4_t(v[0][0], v[0][1], v[0][2], v[0][3], vr);
        ldsm_x4_t(v[1][0], v[1][1], v[1][2], v[1][3], vr + 16);
      }
      if constexpr (QK) {
        ldsm_x4(a[0][0], a[0][1], a[0][2], a[0][3], kr);
        ldsm_x4(a[1][0], a[1][1], a[1][2], a[1][3], kr + 16);
      }
      constexpr int NS = !PV ? KS : !QK ? NJJ : KS > NJJ ? KS : NJJ;
#pragma unroll
      for (int i = 0; i < NS; i++) {
        if constexpr (QK) {
          if (i < KS) {
            if (i + 2 < KS) {
              uint32_t* an = a[(i + 2) % 3];
              ldsm_x4(an[0], an[1], an[2], an[3], kr + 16 * (i + 2));
            }
            const uint32_t* ak = a[i % 3];
            mma_bf16(acc[0], ak[0], ak[1], ak[2], ak[3], qb[0][i][0], qb[0][i][1]);
            mma_bf16(acc[1], ak[0], ak[1], ak[2], ak[3], qb[1][i][0], qb[1][i][1]);
          }
        }
        if constexpr (PV) {
          if (i < NJJ) {
            if (i + 2 < NJJ) {
              uint32_t* vn = v[(i + 2) % 3];
              ldsm_x4_t(vn[0], vn[1], vn[2], vn[3], vr + 16 * (i + 2));
            }
            const uint32_t* vc = v[i % 3];
            mma_bf16(o[2 * i], pa[0], pa[1], pa[2], pa[3], vc[0], vc[1]);
            mma_bf16(o[2 * i + 1], pa[0], pa[1], pa[2], pa[3], vc[2], vc[3]);
            if constexpr (XP) {
              mma_bf16(o[2 * i], pq[0], pq[1], pq[2], pq[3], vc[0], vc[1]);
              mma_bf16(o[2 * i + 1], pq[0], pq[1], pq[2], pq[3], vc[2], vc[3]);
            }
          }
        }
      }
    };
    using Y = std::true_type;
    using N = std::false_type;
    const auto release = [&](int b) {  // this warp is done with buffer b
      __syncwarp();
      if (lane == 0) mb_arrive(&S.empty[b]);
    };

    // k_pf's turns: G0 QK, G1 QK, G0 P·V, G1 P·V (FR: none — each group free-running, its own barrier orders scores →
    // softmax → P·V)
    for (;; ti++) {
      const int b = ti % NB;
      if constexpr (!FR) bar_sync(bt, 256);  // my turn (QK)
      mb_wait(&S.full[b], (ti / NB) & 1);
      const int n = S.n[b];
      if (n == 0) {
        if constexpr (!FR)
          if (grp == 0) bar_arrive(bo, 256);  // G1's turn to see the end
        release(b);
        ti++;
        break;
      }
      {
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        mmas(Y{}, N{}, b, b, acc);
        store_s(acc);
      }
      if constexpr (!FR) bar_arrive(bo, 256);  // the other group's turn
      bar_sync(bg, 128);                       // the group's scores complete
      softmax(n);
      if constexpr (!FR) bar_sync(bt, 256);  // my turn again (P·V; the group's P complete)
      else bar_sync(bg, 128);                // the group's P complete
      scale_o();
      {
        float acc[2][4];
        mmas(N{}, Y{}, b, b, acc);
      }
      release(b);
      if constexpr (!FR) bar_arrive(bo, 256);  // the other group's turn
    }

    // the item's end: the model's scale c a head (from m, l, ref), then o·c
    if (kg == 0) S.fin[grp][sh] = Pol::pf_head(P, r, hs, sh, m, l, rp);
    bar_sync(bg, 128);
    const float c0 = S.fin[grp][g], c1 = S.fin[grp][g + 8];
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      const int d = VW * wg + 8 * j + 2 * t;
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float c = hf ? c1 : c0;
        Pol::pf_out2(P, r, hs, g + 8 * hf, d, __fmul_rn(o[j][2 * hf], c), __fmul_rn(o[j][2 * hf + 1], c));
      }
    }
  }
}

}  // namespace latent
}  // namespace PLUS_NS
