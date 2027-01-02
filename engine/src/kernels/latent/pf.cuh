// pf.cuh — the one-pass skeleton of the latent-attention library (kernels/latent), prefill kind (the prefill rule
// 11-28: its own key tiling, deterministic and chunk-size invariant, gated against the reference — not decode's bits):
// HY4's P2025 attn_pf3 (k_pf3) and GLM's mla_attn kPrefill with bf16 Q / P (pf::k_pf) are this kernel with their
// policies. Both engines' bits, unchanged:
//
//   the row's keys in order (the list's valid entries, or the policy's window) cut into tiles of KT = 16; one online
//   softmax over the tiles from m = −inf, l = 0, o = 0 (no chunks, no fold); P rounded against the tile's own max:
//     s   = ((Σ_q0 + Σ_q1) + (Σ_q2 + Σ_q3)) · kScale    four m16n8k16 chains of kQk/64 k16 steps over the dims quarters
//     mt  = max_tile s;  mn = max(m, mt);  ref = mt, or mn when m − mt > 64
//     p   = ex(s − ref);  lt = Σ p (4 lanes a head: ((p0 + p1) + (p2 + p3)) of 4 consecutive keys, then xor 1, xor 2)
//     l   = l·ex(m − mn) + lt·ex(ref − mn);  m = mn
//     o   = o·ex(ref' − ref) + bf16(p)·V   (ref' the previous tile's; XP: + (p − bf16(p))·V)
//   end of the row: the model's per-head scale c (Pol::pf_head: from m, l, ref) and o·c (Pol::pf_out2 stores it).
// Schedule (no effect on the bits): a CTA per (row, 32-head pair) — two 16-head groups of 4 consumer warps taking turns
// on the tensor cores, a producer warp bringing key rows by TMA bulk copies (L2 evict_last) into 4 tile buffers
// (full / empty mbarriers), FP8 rows (Pol::kFp8) expanded in place by two expander warps (ready mbarriers); the list
// compacted at the start by all threads. QK warp = dims quarter × 16 keys × 16 heads, K / V fragments two steps ahead.
// CPA (the third template argument; P2034 lat_pf_cpa at the engine's launch site, default false = the form above): the
// producer brings a key row as 16-byte cp.async pieces (two lanes a row — lane l the even, lane l + 16 the odd pieces
// of row l & 15 —, L2 evict_last) and every producer lane's copies arrive on the tile's full mbarrier (count 32)
// instead of one TMA bulk copy a row: the same bytes in the same slots before any consumer reads them — the same
// bits. Why: on sm_121 the bulk copy is a driver routine (dev.cuh cp_async16_hint), this form links none.
// CTA (the fourth template argument, default false = the form above; a model's switch at its launch site, e.g. Flash's
// P4927 pf_bulk_cta): the same one bulk copy a row with a .shared::cta destination (dev.cuh bulk_row_cta: the hardware
// copy UBLKCP, no driver routine, no stack growth) — the same bytes into the same slots on the same mbarrier: the same
// bits, and no 16-byte pieces (CPA's form costs time where the bulk form is the faster one).
//
// The policy: dec.cuh's (Params, Row, Exp, kQk, kKeyPad, kFp8, kRowBytes, kScale, row, pairs, key, q, expand) and
//   bool listed(P)                         the row's keys are a list (compacted) — else the policy's window
//   void window(P, rw, int& st, int& nk)   not listed: the keys are codes st … st + nk − 1
//   int width(P, rw)                       listed: list entries a row
//   int pf_code(P, rw, r, i)               listed, entry i < width → the key's code, −1: none (streaming loads)
//   float pf_head(P, r, hs, h, m, l, ref)  lane 0 of head h of set hs: the row's state → the scale c of its o (and any
//                                          m / l / lse output)
//   void pf_out2(P, r, hs, h, d, x0, x1)   dims d, d + 1 of o·c
// Two key kinds (dec.cuh's optional members kRowBytes2, kind, expand2): the producer brings each row's own bytes (the
// tile's full mbarrier expects their sum) at the longer kind's slot offset, the expanders expand each row by its kind.
// Value / head shapes (dec.cuh's optional kV, kVOff, kHeads; with them also kMaxList, the widest list): rows of
// max(kQk, kVOff + kV) values, P·V over kVOff … (kV / 4 dims a warp); kHeads 16 = one consumer group of 4 warps (no
// tensor-core turns: the group's own barriers order its QK, softmax and P·V), the producer and expander warps after it.
#pragma once
#include "kernels/latent/dec.cuh"
#include "kernels/latent/keyfmt.cuh"

namespace PLUS_NS {
namespace latent {

namespace pf {
constexpr int KT = 16, NB = 4;
template <class Pol>
constexpr int consumers() { return 4 * groups<Pol>(); }  // consumer warps (8 | 4)
template <class Pol>
constexpr int threads() { return 32 * (consumers<Pol>() + 1 + (Pol::kFp8 ? 2 : 0)); }  // + 1 producer (+ 2 expanders)
// list entries a thread compacts at most: 8 (the two-group form's lists of ≤ 2056 at 288 / 352 threads), else the
// policy's widest list over the threads
template <class Pol>
constexpr int ept_max() {
  if constexpr (groups<Pol>() == 2) return 8;
  else return (Pol::kMaxList + threads<Pol>() - 1) / threads<Pol>() > 8 ? (Pol::kMaxList + threads<Pol>() - 1) / threads<Pol>() : 8;
}

template <class Pol, bool XP>
struct Smem {
  bf16 k[NB][KT][dec::row_stride<Pol>()];  // key rows of the tile in buffer b
  float s[2][4][16][KT + 4];               // [group][dims quarter][head][key] (rows 16-B aligned)
  bf16 p[2][16][KT + 8];
  bf16 pl[2][16][XP ? KT + 8 : 1];         // exact_p: p − bf16(p)
  float f[2][16];                          // the tile's ex(ref' − ref) per head
  float fin[2][16];                        // the final scale per head
  int key[Pol::kKeyPad];                   // the row's compacted codes
  int wcnt[11], nkey;
  int n[NB];                               // keys of the tile in buffer b (0: the row's end)
  uint64_t full[NB], empty[NB], ready[NB];
};
}  // namespace pf

// grid (row, 32-head pair | 16-head set) row-major; pf::threads<Pol>() threads. CPA: key rows by cp.async pieces, CTA:
// the bulk copies' .shared::cta form (the head comment)
template <class Pol, bool XP, bool CPA = false, bool CTA = false>
__global__ void __launch_bounds__(pf::threads<Pol>(), 1) k_pf(typename Pol::Params P) {
  using namespace pf;
  using E = typename Pol::Exp;
  constexpr int kThr = threads<Pol>(), QQ = Pol::kQk / 4, KS = QQ / 16, RB = row_bytes_max<Pol>();
  constexpr int kRS = dec::row_stride<Pol>();
  static_assert(check_shape<Pol>(), "the value / head shape");
  constexpr int NG = groups<Pol>(), HC = heads_cta<Pol>(), NC = consumers<Pol>(), KE = ept_max<Pol>();
  constexpr int VD = vdims<Pol>(), VO = voff<Pol>(), VW = VD / 4, NJ = VD / 32, NJJ = VW / 16;
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem<Pol, XP>& S = *reinterpret_cast<Smem<Pol, XP>*>(smraw);
  pdl_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int npr = Pol::pairs(P), pr = blockIdx.x % npr, r = blockIdx.x / npr;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) {
      mb_init(&S.full[b], CPA ? 32 : 1), mb_init(&S.empty[b], NC);  // (CPA: the 32 producer lanes' async arrives)
      if constexpr (Pol::kFp8) mb_init(&S.ready[b], 64);
    }
    mb_fence_init();
  }
  pdl_wait();
  const typename Pol::Row rw = Pol::row(P, r);
  const bool listed = Pol::listed(P);

  // consumers: Q fragments first (in flight during the list compaction)
  const int grp = (warp >> 2) & 1, wg = warp & 3, kq = wg;  // QK: dims QQ·kq …, the tile's 16 keys
  const int hb = HC * pr + 16 * grp, hs = NG * pr + grp;   // the group's first head, its 16-head set
  uint32_t qb[2][KS][2];
  if (warp < NC) {
#pragma unroll
    for (int nt = 0; nt < 2; nt++) {
      const bf16* q0 = Pol::q(P, r, hb + g + 8 * nt) + QQ * kq + 2 * t;
#pragma unroll
      for (int kk = 0; kk < KS; kk++)
        qb[nt][kk][0] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk)),
        qb[nt][kk][1] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk + 8));
    }
  }

  if (listed) {  // compaction of the list (all threads; each ≤ KE consecutive entries, in list order)
    const int w = Pol::width(P, rw);
    const int ept = (w + kThr - 1) / kThr, e0 = tid * ept;
    int c[KE], cnt = 0;
#pragma unroll
    for (int k = 0; k < KE; k++) {
      const int i = e0 + k;
      c[k] = -1;
      if (k < ept && i < w) c[k] = Pol::pf_code(P, rw, r, i);
      cnt += c[k] >= 0;
    }
    int inc = cnt;  // warp inclusive scan
#pragma unroll
    for (int x = 1; x < 32; x <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, x);
      if (lane >= x) inc += v;
    }
    if (lane == 31) S.wcnt[warp] = inc;
    __syncthreads();
    int pre = inc - cnt;
    for (int w2 = 0; w2 < warp; w2++) pre += S.wcnt[w2];
#pragma unroll
    for (int k = 0; k < KE; k++)
      if (c[k] >= 0) S.key[pre++] = c[k];
    if (tid == kThr - 1) S.nkey = pre;
  }
  __syncthreads();

  if (warp == NC) {  // producer: tile ti → buffer ti % NB, after the consumers released tile ti − NB
    int st = 0, nk = 0;
    if (listed) nk = S.nkey;
    else Pol::window(P, rw, st, nk);
    const uint64_t pol = pol_last();
    for (int ti = 0;; ti++) {
      const int b = ti % NB, e = ti * KT;
      const int n = max(0, min(KT, nk - e));
      const int code = lane < n ? (listed ? S.key[e + lane] : st + e + lane) : -1;
      if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
      if (n > 0 && n < KT) {  // the row's last tile: rows n … 15 zero (read by the MMAs, P = 0 there)
        for (int i = lane; i < (KT - n) * (row_vals<Pol>() / 8); i += 32) {
          const int kk = n + i / (row_vals<Pol>() / 8), part = i % (row_vals<Pol>() / 8);
          *reinterpret_cast<uint4*>(&S.k[b][kk][part * 8]) = make_uint4(0, 0, 0, 0);
        }
        if constexpr (!CPA) fence_async_smem();
      }
      __syncwarp();
      if constexpr (CPA) {  // row kk = lane & 15 by lanes kk (even 16-byte pieces) and kk + 16 (odd), then the arrives
        constexpr int NP = RB / 16;
        (void)code;
        static_assert(RB % 16 == 0 && (kRS * 2) % 16 == 0, "key rows in 16-byte pieces at 16-byte slot offsets");
        if (lane == 0) S.n[b] = n;
        const int kk = lane & 15, odd = lane >> 4;
        if (kk < n) {
          const int kc = listed ? S.key[e + kk] : st + e + kk;
          const uint8_t* src = static_cast<const uint8_t*>(Pol::key(P, rw, kc)) + 16 * odd;
          uint8_t* dst = reinterpret_cast<uint8_t*>(&S.k[b][kk][0]) + (Pol::kFp8 ? kRS * 2 - RB : 0) + 16 * odd;
          if constexpr (Kinds2<Pol>::value) {  // this row's own pieces
            const int np = row_bytes_of<Pol>(kc) / 16;
            for (int j = 0; 2 * j < NP; j++)
              if (2 * j + odd < np) cp_async16_hint(dst + 32 * j, src + 32 * j, pol);
          } else {
#pragma unroll
            for (int j = 0; 2 * j < NP; j++)
              if (2 * j + odd < NP) cp_async16_hint(dst + 32 * j, src + 32 * j, pol);
          }
        }
        cp_arrive(&S.full[b]);
      } else if constexpr (Kinds2<Pol>::value) {  // bulk copies of each row's own bytes; the tile expects their sum
        static_assert(Pol::kRowBytes % 16 == 0 && Pol::kRowBytes2 % 16 == 0, "bulk rows: multiples of 16 bytes");
        const int rb = lane < n ? row_bytes_of<Pol>(code) : 0;
        const unsigned tot = __reduce_add_sync(0xffffffffu, unsigned(rb));
        if (lane == 0) {
          S.n[b] = n;
          mb_expect(&S.full[b], tot);
        }
        __syncwarp();
        if (lane < n) {
          uint8_t* dst = reinterpret_cast<uint8_t*>(&S.k[b][lane][0]) + kRS * 2 - RB;
          if constexpr (CTA) {
            if (Pol::kind(code)) bulk_row_cta<Pol::kRowBytes2>(dst, Pol::key(P, rw, code), &S.full[b], pol);
            else bulk_row_cta<Pol::kRowBytes>(dst, Pol::key(P, rw, code), &S.full[b], pol);
          } else {
            if (Pol::kind(code)) bulk_row<Pol::kRowBytes2>(dst, Pol::key(P, rw, code), &S.full[b], pol);
            else bulk_row<Pol::kRowBytes>(dst, Pol::key(P, rw, code), &S.full[b], pol);
          }
        }
      } else {
        if (lane == 0) {
          S.n[b] = n;
          mb_expect(&S.full[b], uint32_t(n) * RB);
        }
        __syncwarp();
        if (lane < n) {
          uint8_t* dst = reinterpret_cast<uint8_t*>(&S.k[b][lane][0]) + (Pol::kFp8 ? kRS * 2 - RB : 0);
          if constexpr (CTA) bulk_row_cta<RB>(dst, Pol::key(P, rw, code), &S.full[b], pol);
          else bulk_row<RB>(dst, Pol::key(P, rw, code), &S.full[b], pol);
        }
      }
      if (n == 0) return;
    }
  }
  if constexpr (Pol::kFp8) {
    if (warp >= NC + 1) {  // expanders: rows 8·(warp − NC − 1) … of each tile, then ready[b]
      const int r0 = 8 * (warp - NC - 1);
      int wst = 0, wnk = 0;  // (two kinds, window form: the codes are wst + index)
      if constexpr (Kinds2<Pol>::value)
        if (!listed) Pol::window(P, rw, wst, wnk);
      (void)wst, (void)wnk;
      for (int ti = 0;; ti++) {
        const int b = ti % NB;
        mb_wait(&S.full[b], (ti / NB) & 1);
        const int n = S.n[b];
        for (int kk = r0; kk < r0 + 8 && kk < n; kk++) {
          if constexpr (Kinds2<Pol>::value) {
            const int kc = listed ? S.key[ti * KT + kk] : wst + ti * KT + kk;
            if (Pol::kind(kc)) Pol::expand2(&S.k[b][kk][0], lane);
            else Pol::expand(&S.k[b][kk][0], lane);
          } else {
            Pol::expand(&S.k[b][kk][0], lane);
          }
        }
        mb_arrive(&S.ready[b]);
        if (n == 0) return;
      }
    }
  }

  // consumers
  float o[NJ][4];  // P·V: dims VO + VW·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < NJ; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  const int sh = 4 * wg + ((lane >> 2) & 3), kg = lane & 3;  // softmax (lanes 0…15): head sh, keys 4·kg …
  float m = -INFINITY, l = 0.f, rp = -INFINITY;               // max, sum (against m), o's reference
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;         // my turn, the other group's turn, my group
  if constexpr (NG == 2)
    if (grp == 1) bar_arrive(1, 256);  // G0 starts

  for (int ti = 0;; ti++) {
    const int b = ti % NB;
    if constexpr (NG == 2) bar_sync(bt, 256);  // my turn (QK)
    mb_wait(Pol::kFp8 ? &S.ready[b] : &S.full[b], (ti / NB) & 1);
    const int n = S.n[b];
    if (n == 0) {
      if constexpr (NG == 2)
        if (grp == 0) bar_arrive(bo, 256);  // G1's turn to see the end
      break;
    }
    {  // Sᵀ partial (dims QQ·kq …) of the tile's keys × the group's heads; K fragments two k16 steps ahead
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      const bf16* kr = &S.k[b][lane & 15][QQ * kq + (lane >> 4) * 8];
      uint32_t a[3][4];
      ldsm_x4(a[0][0], a[0][1], a[0][2], a[0][3], kr);
      ldsm_x4(a[1][0], a[1][1], a[1][2], a[1][3], kr + 16);
#pragma unroll
      for (int kk = 0; kk < KS; kk++) {
        if (kk + 2 < KS) {
          uint32_t* an = a[(kk + 2) % 3];
          ldsm_x4(an[0], an[1], an[2], an[3], kr + 16 * (kk + 2));
        }
        const uint32_t* ak = a[kk % 3];
        mma_bf16(acc[0], ak[0], ak[1], ak[2], ak[3], qb[0][kk][0], qb[0][kk][1]);
        mma_bf16(acc[1], ak[0], ak[1], ak[2], ak[3], qb[1][kk][0], qb[1][kk][1]);
      }
#pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        const int hh = 8 * nt + 2 * t;
        S.s[grp][kq][hh][g] = acc[nt][0], S.s[grp][kq][hh + 1][g] = acc[nt][1];
        S.s[grp][kq][hh][g + 8] = acc[nt][2], S.s[grp][kq][hh + 1][g + 8] = acc[nt][3];
      }
    }
    if constexpr (NG == 2) bar_arrive(bo, 256);  // the other group's turn
    bar_sync(bg, 128);                           // the group's scores complete
    if (lane < 16) {      // online softmax: head sh of the group, keys 4·kg … 4·kg + 3 (4 lanes a head)
      float sc[4], p[4];
      {
        const float4 a0 = *reinterpret_cast<const float4*>(&S.s[grp][0][sh][4 * kg]);
        const float4 a1 = *reinterpret_cast<const float4*>(&S.s[grp][1][sh][4 * kg]);
        const float4 a2 = *reinterpret_cast<const float4*>(&S.s[grp][2][sh][4 * kg]);
        const float4 a3 = *reinterpret_cast<const float4*>(&S.s[grp][3][sh][4 * kg]);
        const float x0[4] = {a0.x, a0.y, a0.z, a0.w}, x1[4] = {a1.x, a1.y, a1.z, a1.w};
        const float x2[4] = {a2.x, a2.y, a2.z, a2.w}, x3[4] = {a3.x, a3.y, a3.z, a3.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
          sc[i] = 4 * kg + i < n ? __fmul_rn(__fadd_rn(__fadd_rn(x0[i], x1[i]), __fadd_rn(x2[i], x3[i])), Pol::kScale)
                                 : -INFINITY;
      }
      float mt = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
      mt = fmaxf(mt, __shfl_xor_sync(0x0000ffffu, mt, 1));
      mt = fmaxf(mt, __shfl_xor_sync(0x0000ffffu, mt, 2));
      const float mn = fmaxf(m, mt), ref = __fsub_rn(m, mt) > 64.f ? mn : mt;
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = E::ex(__fsub_rn(sc[i], ref));
      const float up = E::ex(__fsub_rn(rp, ref)), dn = E::ex(__fsub_rn(ref, mn)), fac = E::ex(__fsub_rn(m, mn));
      float sum = __fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3]));
      sum = __fadd_rn(sum, __shfl_xor_sync(0x0000ffffu, sum, 1));
      sum = __fadd_rn(sum, __shfl_xor_sync(0x0000ffffu, sum, 2));
      l = __fadd_rn(__fmul_rn(l, fac), __fmul_rn(sum, dn));
      m = mn, rp = ref;
      *reinterpret_cast<uint2*>(&S.p[grp][sh][4 * kg]) = make_uint2(pack2(p[0], p[1]), pack2(p[2], p[3]));
      if constexpr (XP)
        *reinterpret_cast<uint2*>(&S.pl[grp][sh][4 * kg]) =
            make_uint2(pack2(__fsub_rn(p[0], rbf(p[0])), __fsub_rn(p[1], rbf(p[1]))),
                       pack2(__fsub_rn(p[2], rbf(p[2])), __fsub_rn(p[3], rbf(p[3]))));
      if (kg == 0) S.f[grp][sh] = up;
    }
    if constexpr (NG == 2) bar_sync(bt, 256);  // my turn again (P·V; the group's P complete)
    else bar_sync(bg, 128);                    // the group's P complete
    {
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < NJ; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
      uint32_t pa[4], pq[4];
      ldsm_x4(pa[0], pa[1], pa[2], pa[3], &S.p[grp][lane & 15][(lane >> 4) * 8]);
      if constexpr (XP) ldsm_x4(pq[0], pq[1], pq[2], pq[3], &S.pl[grp][lane & 15][(lane >> 4) * 8]);
      const bf16* vr = &S.k[b][lane & 15][VO + VW * wg + (lane >> 4) * 8];
      uint32_t v[3][4];
      ldsm_x4_t(v[0][0], v[0][1], v[0][2], v[0][3], vr);
      ldsm_x4_t(v[1][0], v[1][1], v[1][2], v[1][3], vr + 16);
#pragma unroll
      for (int jj = 0; jj < NJJ; jj++) {
        if (jj + 2 < NJJ) {
          uint32_t* vn = v[(jj + 2) % 3];
          ldsm_x4_t(vn[0], vn[1], vn[2], vn[3], vr + 16 * (jj + 2));
        }
        const uint32_t* vc = v[jj % 3];
        mma_bf16(o[2 * jj], pa[0], pa[1], pa[2], pa[3], vc[0], vc[1]);
        mma_bf16(o[2 * jj + 1], pa[0], pa[1], pa[2], pa[3], vc[2], vc[3]);
        if constexpr (XP) {
          mma_bf16(o[2 * jj], pq[0], pq[1], pq[2], pq[3], vc[0], vc[1]);
          mma_bf16(o[2 * jj + 1], pq[0], pq[1], pq[2], pq[3], vc[2], vc[3]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(&S.empty[b]);       // this warp is done with buffer b
    if constexpr (NG == 2) bar_arrive(bo, 256);  // the other group's turn
  }

  // output: the model's scale c a head (from m, l, ref), then o·c
  if (lane < 16 && kg == 0) S.fin[grp][sh] = Pol::pf_head(P, r, hs, sh, m, l, rp);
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

// ---- k_pfr: the one-group Fp8x128f [K 256 | V 256] form, raw rows in shared memory (Mistral 5's sparse MQA prefill,
// P2970 dsa_pfm) -------------------------------------------------------------------------------------------------------
// k_pf's bits for a listed one-group policy over Fp8x128f rows of [K 256 | V 256] (kQk 256, kV 256 at kVOff 256, 528
// bytes): the same compacted list in order, tiles of KT = 16 keys (the last one zero past its keys), the same consumer
// arithmetic — QK chains, online softmax, bf16(P)·V chains, the end — on the same bf16 operand values. Only the operands'
// path changes: k_pf expands every row to bf16 in shared memory (two expander warps) and loads the MMA fragments by
// ldmatrix, one CTA an SM (87 KB); here the rows stay raw in shared memory (528 B; NB = 2 tile buffers: 23 KB, 4 CTAs
// an SM) and each consumer lane builds its own fragments from the codes — a code's value is e4m3 · s (the row's group
// scale): the exact bf16 keyfmt.cuh's expansion writes (deq8_fp8's arithmetic) — fragment by fragment:
//   QK  a0 = (row g, dims 2t, 2t + 1), a1 = (g + 8, …), a2 = (g, 2t + 8, 2t + 9), a3 = (g + 8, …) of the k16 step: the
//       ldmatrix x4 fragments k_pf reads (rows lane & 15, column halves lane >> 4)
//   P·V b0 = (keys 2t, 2t + 1; dim g), b1 = (keys 2t + 8, 2t + 9; dim g) of the n8 tile: ldmatrix.trans's
// One loader warp: the list compacted on the fly (64 entries a step, two ballots, into a code FIFO), each tile's 16 rows
// as 16-byte cp.async pieces (L2 evict_last; rows past the keys zero-filled: code 0, scale 0 → 0, as k_pf's zero rows),
// the pieces arriving on the tile's full mbarrier (count 32), NB tiles ahead of the consumers. No bulk copy (P2034's
// reason). Measured (test_dsa, rank 0, one GPU): 8192 rows from position 0 k_pf 9.05 ms (bulk) / 9.59 (cp.async) →
// 5.58 (5.18 on P2971's own lists); 1024 rows at 130,048 1.39 / 1.59 → 1.18 (1.12). Tried and slower: expanding in
// shared memory by 2–8 loader-expander warps (6.8 ms best), 3 buffers at 3 CTAs (6.8), the integer conversion (5.67).
// LD (the fourth template argument; default 0 = the form above, the same code): 1 = the loader brings each key row by
// one bulk copy with a .shared::cta destination (dev.cuh bulk_row_cta: the hardware copy UBLKCP, no driver routine, no
// stack growth — P2034's reason does not hold for this form) — lanes 0 … n − 1 one row each, the tile's full mbarrier
// (count 1) expecting n · 528 bytes from lane 0's arrival; rows n … 15 of the last tile zeroed by generic stores (then
// fence.proxy.async) — the same bytes in the same slots before any consumer reads them: the same bits.
// (PLUS_PFR_KO, timing probes only — never in an engine build: 8 / 10 the consumers only wait and release (LD 0 / 1's
// loader alone), 9 the loader copies nothing (the consumers alone, on stale rows).)
namespace pfr {
constexpr int KT = 16, RB = 528, kFifo = 128;  // (the FIFO: < 16 codes + 64 a step)
template <int NB>
struct Smem {
  uint8_t raw[NB][KT][RB];      // the tile's raw rows in buffer b
  float s[4][16][KT + 4];       // [dims quarter][head][key]
  bf16 p[16][KT + 8];
  float f[16], fin[16];
  int fifo[kFifo];              // the loader's compacted codes (a ring)
  int n[NB];
  uint64_t full[NB], empty[NB];
};
constexpr int threads() { return 160; }  // 4 consumer warps + the loader
// two codes (the low 16 bits of p) → bf16x2 of code · s (deq8_fp8's arithmetic)
struct Cv {
  struct K {
    float s0, s1;
  };
  __device__ __forceinline__ static K prep(float s0, float s1) { return {s0, s1}; }
  __device__ __forceinline__ static uint32_t pair(uint32_t p, const K& k) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(p & 0xFFFFu), __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
    return pack2(__fmul_rn(f.x, k.s0), __fmul_rn(f.y, k.s1));
  }
};
}  // namespace pfr

template <class Pol, int NB, int MINB, int LD = 0>
__global__ void __launch_bounds__(pfr::threads(), MINB) k_pfr(typename Pol::Params P) {
  using namespace pfr;
  constexpr bool kBulk = LD == 1 || LD == 10, kNoCopy = LD == 9, kNoMath = LD == 8 || LD == 10;
  static_assert(LD == 0 || LD == 1 || LD >= 8, "k_pfr: loader form");
  using E = typename Pol::Exp;
  using C = Cv;
  constexpr int NC = 4, NPC = RB / 16, NJ = 8, NJJ = 4;
  static_assert(check_shape<Pol>() && groups<Pol>() == 1 && Pol::kFp8 && !Kinds2<Pol>::value && Pol::kQk == 256 &&
                    vdims<Pol>() == 256 && voff<Pol>() == 256 && Pol::kRowBytes == RB,
                "k_pfr: one 16-head group over Fp8x128f [K 256 | V 256] rows");
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem<NB>& S = *reinterpret_cast<Smem<NB>*>(smraw);
  pdl_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r = blockIdx.x;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mb_init(&S.full[b], kBulk ? 1 : 32), mb_init(&S.empty[b], NC);
    mb_fence_init();
  }
  pdl_wait();
  const typename Pol::Row rw = Pol::row(P, r);
  __syncthreads();

  if (warp == NC) {  // the loader
    const uint64_t pol = pol_last();
    const int w = Pol::width(P, rw);
    int head = 0, tail = 0, li = 0;
    for (int ti = 0;; ti++) {
      while (tail - head < KT && li < w) {  // the list's next valid codes, in order (64 entries a step: two loads)
        const int i = li + lane;
        const int c0 = i < w ? Pol::pf_code(P, rw, r, i) : -1;
        const int c1 = i + 32 < w ? Pol::pf_code(P, rw, r, i + 32) : -1;
        const unsigned b0 = __ballot_sync(0xffffffffu, c0 >= 0), b1 = __ballot_sync(0xffffffffu, c1 >= 0);
        const unsigned below = (1u << lane) - 1;
        if (c0 >= 0) S.fifo[(tail + __popc(b0 & below)) & (kFifo - 1)] = c0;
        if (c1 >= 0) S.fifo[(tail + __popc(b0) + __popc(b1 & below)) & (kFifo - 1)] = c1;
        tail += __popc(b0) + __popc(b1), li += 64;
      }
      __syncwarp();
      const int b = ti % NB, n = min(KT, tail - head);
      if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
      if constexpr (kBulk) {  // LD 1: one bulk copy a row (lanes 0 … n − 1), rows n … 15 zero
        if (n > 0 && n < KT) {
          for (int i = lane; i < (KT - n) * NPC; i += 32)
            *reinterpret_cast<uint4*>(&S.raw[b][n + i / NPC][16 * (i % NPC)]) = make_uint4(0u, 0u, 0u, 0u);
          fence_async_smem();
        }
        __syncwarp();
        if (lane == 0) {
          S.n[b] = n;
          mb_expect(&S.full[b], uint32_t(n) * RB);
        }
        __syncwarp();
        if (lane < n)
          bulk_row_cta<RB>(&S.raw[b][lane][0], Pol::key(P, rw, S.fifo[(head + lane) & (kFifo - 1)]), &S.full[b], pol);
        head += n;
        if (n == 0) return;
        __syncwarp();
        continue;
      }
      if (lane == 0) S.n[b] = n;
      if (n > 0 && !kNoCopy)
        for (int pc = lane; pc < KT * NPC; pc += 32) {
          const int kk = pc / NPC, q = pc % NPC;
          uint8_t* dst = &S.raw[b][kk][16 * q];
          if (kk < n)
            cp_async16_hint(dst, static_cast<const uint8_t*>(Pol::key(P, rw, S.fifo[(head + kk) & (kFifo - 1)])) + 16 * q,
                            pol);
          else
            cp_async16(dst, Pol::dummy(P), false);  // zeros
        }
      head += n;
      cp_arrive(&S.full[b]);
      if (n == 0) return;
      __syncwarp();
    }
  }

  // consumers: Q fragments (k_pf's), then per tile
  const int wg = warp, kq = wg;
  uint32_t qb[2][4][2];
#pragma unroll
  for (int nt = 0; nt < 2; nt++) {
    const bf16* q0 = Pol::q(P, r, g + 8 * nt) + 64 * kq + 2 * t;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
      qb[nt][kk][0] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk)),
      qb[nt][kk][1] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk + 8));
  }
  float o[NJ][4];
#pragma unroll
  for (int j = 0; j < NJ; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  const int sh = 4 * wg + ((lane >> 2) & 3), kg = lane & 3;
  float m = -INFINITY, l = 0.f, rp = -INFINITY;
  const int hw = t & 1, wd = t >> 1;      // QK: the pair's 16-bit half and word of a 16-byte k16 block
  const int vsg = 2 + (wg >> 1);          // P·V: the V scale group of this warp's dims
  const int vbo = 256 + 64 * wg + g;      // P·V: byte of dim g of n8 tile 0
  const uint32_t vsel = uint32_t(g & 3) | (uint32_t(4 + (g & 3)) << 4);  // bytes g & 3 of two words → a pair
  for (int ti = 0;; ti++) {
    const int b = ti % NB;
    mb_wait(&S.full[b], (ti / NB) & 1);
    const int n = S.n[b];
    if (n == 0) break;
    if constexpr (kNoMath) {  // (probe: the loader alone)
      __syncwarp();
      if (lane == 0) mb_arrive(&S.empty[b]);
      continue;
    }
    {  // Sᵀ partial (dims 64·kq …) — the K fragments from the raw rows g, g + 8
      const uint8_t* R0 = &S.raw[b][g][0];
      const uint8_t* R8 = &S.raw[b][g + 8][0];
      const float s0 = reinterpret_cast<const float*>(R0 + 512)[kq >> 1];
      const float s8 = reinterpret_cast<const float*>(R8 + 512)[kq >> 1];
      const typename C::K c0 = C::prep(s0, s0), c8 = C::prep(s8, s8);
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const uint4 x0 = *reinterpret_cast<const uint4*>(R0 + 64 * kq + 16 * kk);
        const uint4 x8 = *reinterpret_cast<const uint4*>(R8 + 64 * kq + 16 * kk);
        const uint32_t w0 = wd ? x0.y : x0.x, w2 = wd ? x0.w : x0.z;
        const uint32_t v0 = wd ? x8.y : x8.x, v2 = wd ? x8.w : x8.z;
        const uint32_t a0 = C::pair(w0 >> (16 * hw), c0), a1 = C::pair(v0 >> (16 * hw), c8);
        const uint32_t a2 = C::pair(w2 >> (16 * hw), c0), a3 = C::pair(v2 >> (16 * hw), c8);
        mma_bf16(acc[0], a0, a1, a2, a3, qb[0][kk][0], qb[0][kk][1]);
        mma_bf16(acc[1], a0, a1, a2, a3, qb[1][kk][0], qb[1][kk][1]);
      }
#pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        const int hh = 8 * nt + 2 * t;
        S.s[kq][hh][g] = acc[nt][0], S.s[kq][hh + 1][g] = acc[nt][1];
        S.s[kq][hh][g + 8] = acc[nt][2], S.s[kq][hh + 1][g + 8] = acc[nt][3];
      }
    }
    bar_sync(1, 128);  // the scores complete
    if (lane < 16) {
      float sc[4], p[4];
      {
        const float4 a0 = *reinterpret_cast<const float4*>(&S.s[0][sh][4 * kg]);
        const float4 a1 = *reinterpret_cast<const float4*>(&S.s[1][sh][4 * kg]);
        const float4 a2 = *reinterpret_cast<const float4*>(&S.s[2][sh][4 * kg]);
        const float4 a3 = *reinterpret_cast<const float4*>(&S.s[3][sh][4 * kg]);
        const float x0[4] = {a0.x, a0.y, a0.z, a0.w}, x1[4] = {a1.x, a1.y, a1.z, a1.w};
        const float x2[4] = {a2.x, a2.y, a2.z, a2.w}, x3[4] = {a3.x, a3.y, a3.z, a3.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
          sc[i] = 4 * kg + i < n ? __fmul_rn(__fadd_rn(__fadd_rn(x0[i], x1[i]), __fadd_rn(x2[i], x3[i])), Pol::kScale)
                                 : -INFINITY;
      }
      float mt = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
      mt = fmaxf(mt, __shfl_xor_sync(0x0000ffffu, mt, 1));
      mt = fmaxf(mt, __shfl_xor_sync(0x0000ffffu, mt, 2));
      const float mn = fmaxf(m, mt), ref = __fsub_rn(m, mt) > 64.f ? mn : mt;
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = E::ex(__fsub_rn(sc[i], ref));
      const float up = E::ex(__fsub_rn(rp, ref)), dn = E::ex(__fsub_rn(ref, mn)), fac = E::ex(__fsub_rn(m, mn));
      float sum = __fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3]));
      sum = __fadd_rn(sum, __shfl_xor_sync(0x0000ffffu, sum, 1));
      sum = __fadd_rn(sum, __shfl_xor_sync(0x0000ffffu, sum, 2));
      l = __fadd_rn(__fmul_rn(l, fac), __fmul_rn(sum, dn));
      m = mn, rp = ref;
      *reinterpret_cast<uint2*>(&S.p[sh][4 * kg]) = make_uint2(pack2(p[0], p[1]), pack2(p[2], p[3]));
      if (kg == 0) S.f[sh] = up;
    }
    bar_sync(1, 128);  // P complete
    {  // o = o·f + bf16(P)·V — the V fragments from the raw rows 2t, 2t + 1, 2t + 8, 2t + 9
      const float f0 = S.f[g], f1 = S.f[g + 8];
#pragma unroll
      for (int j = 0; j < NJ; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
      uint32_t pa[4];
      ldsm_x4(pa[0], pa[1], pa[2], pa[3], &S.p[lane & 15][(lane >> 4) * 8]);
      const uint8_t* V0 = &S.raw[b][2 * t][0];
      const uint8_t* V1 = &S.raw[b][2 * t + 1][0];
      const uint8_t* V8 = &S.raw[b][2 * t + 8][0];
      const uint8_t* V9 = &S.raw[b][2 * t + 9][0];
      const typename C::K cl = C::prep(reinterpret_cast<const float*>(V0 + 512)[vsg],
                                       reinterpret_cast<const float*>(V1 + 512)[vsg]);
      const typename C::K ch = C::prep(reinterpret_cast<const float*>(V8 + 512)[vsg],
                                       reinterpret_cast<const float*>(V9 + 512)[vsg]);
      const int wo = (vbo & ~3);  // the word of dim g of tile 0 (tile j: + 8j)
#pragma unroll
      for (int jj = 0; jj < NJJ; jj++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int j = 2 * jj + h, off = wo + 8 * j;
          const uint32_t b0 = C::pair(__byte_perm(*reinterpret_cast<const uint32_t*>(V0 + off),
                                                  *reinterpret_cast<const uint32_t*>(V1 + off), vsel), cl);
          const uint32_t b1 = C::pair(__byte_perm(*reinterpret_cast<const uint32_t*>(V8 + off),
                                                  *reinterpret_cast<const uint32_t*>(V9 + off), vsel), ch);
          mma_bf16(o[j], pa[0], pa[1], pa[2], pa[3], b0, b1);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(&S.empty[b]);
  }

  if (lane < 16 && kg == 0) S.fin[sh] = Pol::pf_head(P, r, 0, sh, m, l, rp);
  bar_sync(1, 128);
  const float c0 = S.fin[g], c1 = S.fin[g + 8];
#pragma unroll
  for (int j = 0; j < NJ; j++) {
    const int d = 64 * wg + 8 * j + 2 * t;
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const float c = hf ? c1 : c0;
      Pol::pf_out2(P, r, 0, g + 8 * hf, d, __fmul_rn(o[j][2 * hf], c), __fmul_rn(o[j][2 * hf + 1], c));
    }
  }
}

}  // namespace latent
}  // namespace PLUS_NS
