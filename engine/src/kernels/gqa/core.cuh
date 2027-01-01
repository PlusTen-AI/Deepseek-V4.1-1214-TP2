// core.cuh — the GQA attention core of the block library (kernels/gqa): paged / ring KV rows (bf16, FP8 e4m3, the
// Hadamard INT4 or the NVFP4 of dev.cuh), head dim 128, the online softmax over absolute 64-key units — Ergo's and
// Inkling-2-Small's attn_core (models/*/kernels/attn/attn.cu) are this kernel with their policies (12-14 C1: the two
// engines held it as line-identical copies). Both engines' bits, unchanged: the skeleton is the code both had, the shape
// constants come from the policy and each difference is the policy's (a template flag or a hook).
//
// Rows of a CTA = (token, head) pairs of one sequence and one KV head, token-major (G a token), NW warps × 16 rows; TN
// keys a tile (64 prefill-kind, 32 decode-kind), tiles at absolute key positions in ascending order:
//   s  = fl(q·k · kC1) (+ the policy's bias: fma(q·k, kC1, bf16(r·P[:, t − j])·log2 e) with kRel), q·k a bf16 MMA chain
//        over d = 0 … 127 (k-steps in order), fp32; keys j > t (and j < t − (window − 1) on local layers) −inf
//   m' = max(m, max s), α = ex2(m − m'), p = ex2(s − m') (ex2.approx.ftz), l = l·α + Σp (fixed order),
//   o = o·α + bf16(p)·V (bf16 MMA, fp32). INT4 rows: the rotated space (o multiplied by H once: prefill-kind here before
//   the out step, decode-kind in the policy's fold_out)
//   prefill-kind: one pass over all the row's tiles → Pol::pf_out (its final y)
//   decode-kind: the row's keys cut into chunks of tpc 64-key units at absolute unit indices (dec_tpc / dec_clo: from the
//   sequence's last position in the step only), one partial (m, l, o) a chunk → the workspace; fold_k folds them in
//   chunk order: M = max m_c, L = Σ l_c·ex2(m_c − M), o = Σ o_c·ex2(m_c − M) → Pol::fold_out
// A tile in which a row sees no key is an exact no-op for that row: which rows share a CTA never changes a row's bits.
// Decode-kind halves (a policy with kDecSplit 2 — Muse Glimmer's P2931; none other has it: their chunks as above): a
// non-local chunk of tpc ≥ Pol::kDecSplitMin units (from the sequence's last position, as dec_tpc) as two halves at a
// 64-key unit boundary (units [0, h) and [h, tpc) of the chunk, h = tpc / 2), each half the online softmax above from
// (−inf, 0, 0) over its tiles in ascending order, the chunk's partial their merge (half_merge / half_o: M = max of the
// halves that saw a key, each half weighted by ex2(m − M), L = l0·w0 + l1·w1, o = o0·w0 + o1·w1, each product and sum
// rounded); shorter chunks as above. How the halves run never changes a bit: core_k and the decode turns kernel run
// them in turn (at the second half's first tile a thread's first-half state goes to its stash in the workspace — L2,
// A.px: 17 float4 a thread of the launch, element-major — and comes back at the item's end: no registers held across
// the second half); the turns kernel's cluster form runs them on a cluster's two CTAs and merges through an L2 exchange
// behind a cluster barrier (dec_turns.cuh).
//
// The policy (template argument Pol, the model's; functions static __device__ __forceinline__):
//   Args                         the kernel's arguments (by value): R (pos, slot, seq [B + 1], M, B), q, ldq, kv (pages:
//                                PageView, ring, ring_stride), kvw (prefill-kind local rows or null), local, po, pml
//                                (decode-kind partials o [kMaxCh][M][G·KvH][128], (m, l) [kMaxCh][M][G·KvH][2]), pv (patch
//                                bits below); kRel: also rc, ldrc (r rows [M][G·KvH][kDRel]), rel_t ([kRelExtent][kDRel])
//   kG, kKvH                     q heads a KV head, KV heads (of this rank)
//   kTile, kMaxCh                keys a decode chunk unit (64), decode-kind chunks a sequence at most (≤ 64)
//   kWindow, kRing               local layers: keys t − (kWindow − 1) … t, ring rows a slot (position p → row p mod kRing)
//   kLocalBf16                   true: a layer is local iff its rows are bf16 (a template fact); false: Args::local
//   kNv4KHalves                  NVFP4 rows only (kFmtNvfp4): the K rows' block map (dev.cuh nv4_sword)
//   kRel, kDRel, kRelExtent      the relative bias (Inkling): r · P[:, d] for distances d < kRelExtent (local: any)
//   kDecPf                       decode-kind: the tiles kDecPf ahead of the cp.async ring requested into L2 (0: none)
//   kDecSplit (optional, 0)      decode-kind: 2 = a non-local chunk of ≥ kDecSplitMin units as two halves (above) —
//                                Args then has px (the stash / exchange rows, dec_x_bytes); absent or 0: none
//   int stages(int KF, bool PF)  cp.async stages of a tile
//   int row_bytes<KF>(A)         bytes of a KV row (K [KvH] ‖ V [KvH], or the INT4 / NVFP4 record)
//   pf_out(A, O, m, l, hr, srow, qh, t4)              prefill-kind: row hr of the warp's (qh, srow) — its final y
//   FoldIn, fold_prefetch(A, r, qh, lane), fold_load(A, r, qh, lane, in), fold_out(A, r, qh, lane, o[4], M, L, in)
//                                the fold's epilogue: L2 prefetches before the wait (PRE), its loads, its y
// A.pv bits (runtime, uniform; each the same bits as without it): 1 PRE (decode-kind with PDL: launch_dependents at
// entry, the tiles older than the step's first row before griddepcontrol.wait), 4 no L2 prefetches (kDecPf), 8 a tile's
// row addresses from one page lookup (full layers, page_rows ≥ TN), 64 the decode-kind item order row tile before chunk
// (below). REL (template, needs kRel): a tile's rel words loaded before the tile's barrier.
// Decode-kind item order (which CTA takes which item; an item's arithmetic is its own: any order, the same bits): the
// base runs a sequence's items KV head fastest, then the chunk, then the row tile — with more items than CTAs (TP1's two
// KV heads, a verify of 2+ row tiles) a chunk's second row tile comes a wave later and reads the chunk from DRAM again;
// pv 64 runs KV head, then row tile, then chunk — a chunk's row tiles on neighbouring CTAs at about the same time (the
// second reads from L2). The same items.
#pragma once
#include <cuda_runtime.h>

#include <climits>
#include <type_traits>
#include <utility>

#include "core/cache.h"
#include "core/common.h"
#include "core/log.h"
#include "kernels/gqa/dev.cuh"
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {
namespace gqa {

enum : int { kFmtBf16 = 0, kFmtFp8 = 1, kFmtInt4 = 2, kFmtNvfp4 = 3 };  // KV row formats (template KF)

template <class Rows>
__device__ __forceinline__ int seq_of(const Rows& R, int r) {
  int b = 0;
  while (b + 1 < R.B && R.seq[b + 1] <= r) ++b;
  return b;
}
// decode-kind chunking of one sequence: 64-key units a chunk, the first chunk
template <class Pol>
__device__ __forceinline__ int dec_tpc(bool local, int pend) {
  return local ? 2 : max(4, (pend / Pol::kTile + 1 + Pol::kMaxCh - 1) / Pol::kMaxCh);
}
template <class Pol>
__device__ __forceinline__ int dec_clo(bool local, int p0, int tpc) {
  return local ? (max(0, p0 - (Pol::kWindow - 1)) / Pol::kTile) / tpc : 0;
}
// decode-kind halves (above): the policy's kDecSplit (0 when it has none); a chunk's units in its first half (0: none)
template <class P, class = void>
struct split_of {
  static constexpr int v = 0;
};
template <class P>
struct split_of<P, std::void_t<decltype(P::kDecSplit)>> {
  static constexpr int v = P::kDecSplit;
};
template <class Pol>
__device__ __forceinline__ int dec_half(bool local, int tpc) {
  static_assert(split_of<Pol>::v == 0 || split_of<Pol>::v == 2, "kDecSplit: 0 or 2 halves");
  if constexpr (split_of<Pol>::v == 0) return 0;
  else return !local && tpc >= Pol::kDecSplitMin ? tpc / 2 : 0;
}
// decode-kind tree groups (a policy with kDecTree true — Muse Glimmer's P2993 attn_dec_tree; none other has it):
// R's sequences are a tree verify step's chains (Muse Glimmer's AttnRows::wpos — rows of a chain consecutive
// positions, each chain's keys from its first position p_c on at Args::kvw row r_c + j − p_c, the cache below it).
// The base runs every chain as its own sequence: a 1–3-row side chain takes a whole row tile and reads every chunk of
// the context again. With kDecTree the items run over groups — a maximal run of consecutive chains of one slot and one
// tpc (dec_tpc of each chain's last position; a tree whose chains straddle a tpc step splits there) — row tiles of the
// group's rows (any chains), the group's chunks (clo from its smallest first position, nch to its largest last one).
// Each item's tiles are virtual: the tiles below the group's first position's tile (rounded down to NS tiles from ta)
// once for every row of the tile (cache rows only), then for each chain of the row tile, in chain order, the rest of
// the chunk's tiles with that chain's keys (core_k's per-key rule with the chain's r_c, p_c; keys past its last
// position zero-filled), padded to NS tiles (empty). A warp's 16 rows are one token: it takes the shared tiles and
// its own chain's, so its tiles are the base's in the base's ascending order, the same keys' bytes, the same per-tile
// arithmetic; a tile it does not see is skipped (exact no-op, core.cuh above); its partial goes to its own chain's
// chunk index (absolute chunk − the chain's clo, only the chain's chunks) — fold_k unchanged. Halves (kDecSplit): the
// second half from the warp's own first tile ≥ t1 (block aligned: t1, ta and the tails' first tile are NS-aligned).
// Every partial = the base's for that row: bitwise.
template <class P, class = void>
struct tree_of {
  static constexpr bool v = false;
};
template <class P>
struct tree_of<P, std::void_t<decltype(P::kDecTree)>> {
  static constexpr bool v = P::kDecTree;
};
// a sequence's key source (Rows::src, optional; null or absent: its own first row — every engine's form): the row
// whose position its keys in Args::kvw start at (kvw row src + j − pos[src]; the cache below it) — Muse Glimmer's P2994
// cuts a chain at a dec_tpc step into sequences whose later parts keep the chain's first row as their source, so each
// row's chunks follow its own position and its keys the chain's bytes
template <class Rows, class = void>
struct src_of {
  static constexpr bool v = false;
};
template <class Rows>
struct src_of<Rows, std::void_t<decltype(std::declval<Rows>().src)>> {
  static constexpr bool v = true;
};
template <class Rows>
__device__ __forceinline__ int chain_src(const Rows& R, int c) {
  if constexpr (src_of<Rows>::v) {
    if (R.src) return R.src[c];
  }
  return R.seq[c];
}
// the chain (sequence of R) holding row r, from chain c on
template <class Rows>
__device__ __forceinline__ int chain_from(const Rows& R, int c, int r) {
  while (R.seq[c + 1] <= r) ++c;
  return c;
}
// item rem of the tree enumeration (RT rows a row tile) → the group: chains c0 …, rows r0 … r0 + n − 1, its smallest
// first position p0, tpc, clo, nch; rem left as the item within the group (false: past the last item)
template <class Pol, int RT, class Rows>
__device__ __forceinline__ bool tree_find(const Rows& R, bool local, int& rem, int& c0, int& r0, int& n, int& p0,
                                          int& tpc, int& clo, int& nch) {
  for (int b = 0; b < R.B;) {
    const int a = R.seq[b], na = R.seq[b + 1] - a;
    if (na <= 0 || R.pos[a] < 0) {
      ++b;
      continue;
    }
    const int sl = R.slot[a];
    int pe = R.pos[a + na - 1], pm = R.pos[chain_src(R, b)], e = b + 1;
    const int tp = dec_tpc<Pol>(local, pe);
    for (; e < R.B; ++e) {
      const int a2 = R.seq[e], n2 = R.seq[e + 1] - a2;
      if (n2 <= 0 || R.pos[a2] < 0 || R.slot[a2] != sl) break;
      const int pe2 = R.pos[a2 + n2 - 1];
      if (dec_tpc<Pol>(local, pe2) != tp) break;
      pe = max(pe, pe2), pm = min(pm, R.pos[chain_src(R, e)]);
    }
    const int ng = R.seq[e] - a, cl = dec_clo<Pol>(local, pm, tp), nc = (pe / Pol::kTile) / tp - cl + 1;
    const int items = (Pol::kG * ng + RT - 1) / RT * Pol::kKvH * nc;
    if (rem < items) {
      c0 = b, r0 = a, n = ng, p0 = pm, tpc = tp, clo = cl, nch = nc;
      return true;
    }
    rem -= items;
    b = e;
  }
  return false;
}

// a row's two half states (first, second) → the chunk's M, L and each half's o weight (a half without a key: l = 0)
__device__ __forceinline__ void half_merge(float m0, float l0, float m1, float l1, float& M, float& L, float& w0,
                                           float& w1) {
  M = fmaxf(l0 > 0.f ? m0 : -INFINITY, l1 > 0.f ? m1 : -INFINITY);
  w0 = l0 > 0.f ? ex2a(m0 - M) : 0.f;
  w1 = l1 > 0.f ? ex2a(m1 - M) : 0.f;
  L = __fadd_rn(__fmul_rn(l0, w0), __fmul_rn(l1, w1));
}
__device__ __forceinline__ float half_o(float o0, float w0, float o1, float w1) {
  return __fadd_rn(__fmul_rn(o0, w0), __fmul_rn(o1, w1));
}
// (the stash's lines kept in L2 — createpolicy evict_last on the stores, evict_first on the loads: read once)
__device__ __forceinline__ uint64_t l2_policy_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t l2_policy_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void st_l2(float4* p, float4 v, uint64_t pol) {
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(p), "f"(v.x),
               "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol)
               : "memory");
}
__device__ __forceinline__ float4 ld_l2(const float4* p, uint64_t pol) {
  float4 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p), "l"(pol)
               : "memory");
  return v;
}
// in-turn halves: a thread's first-half state (O[16][4], then m0, m1, l0, l1) → its stash (17 float4, L2: element x at
// xs[x·st] — xs = the stash + the thread's index in the launch, st = the launch's threads: a warp's stores and loads
// 512 contiguous bytes), the state reset for the second half; at the item's end merge(stash, current) → current. A
// second half without a tile: half_alone (merge(current, (−inf, 0, 0)) — the cluster form's merge with an empty half,
// the same operations)
__device__ __forceinline__ void half_put(float4* xs, size_t st, float m[2], float l[2], float O[16][4]) {
  const uint64_t pol = l2_policy_last();
#pragma unroll
  for (int x = 0; x < 16; ++x) {
    st_l2(xs + x * st, make_float4(O[x][0], O[x][1], O[x][2], O[x][3]), pol);
    O[x][0] = O[x][1] = O[x][2] = O[x][3] = 0.f;
  }
  st_l2(xs + 16 * st, make_float4(m[0], m[1], l[0], l[1]), pol);
  m[0] = m[1] = -INFINITY, l[0] = l[1] = 0.f;
}
__device__ __forceinline__ void half_get(const float4* xs, size_t st, float m[2], float l[2], float O[16][4]) {
  const uint64_t pol = l2_policy_first();
  const float4 q = ld_l2(xs + 16 * st, pol);
  const float m0[2] = {q.x, q.y}, l0[2] = {q.z, q.w};
  float w0[2], w1[2];
#pragma unroll
  for (int hr = 0; hr < 2; ++hr) half_merge(m0[hr], l0[hr], m[hr], l[hr], m[hr], l[hr], w0[hr], w1[hr]);
#pragma unroll
  for (int x = 0; x < 16; ++x) {
    const float4 v = ld_l2(xs + x * st, pol);
    O[x][0] = half_o(v.x, w0[0], O[x][0], w1[0]), O[x][1] = half_o(v.y, w0[0], O[x][1], w1[0]);
    O[x][2] = half_o(v.z, w0[1], O[x][2], w1[1]), O[x][3] = half_o(v.w, w0[1], O[x][3], w1[1]);
  }
}
__device__ __forceinline__ void half_alone(float m[2], float l[2], float O[16][4]) {
  float w0[2], w1[2];
#pragma unroll
  for (int hr = 0; hr < 2; ++hr) half_merge(m[hr], l[hr], -INFINITY, 0.f, m[hr], l[hr], w0[hr], w1[hr]);
#pragma unroll
  for (int x = 0; x < 16; ++x)
#pragma unroll
    for (int e = 0; e < 4; ++e) O[x][e] = half_o(O[x][e], w0[e >> 1], 0.f, w1[e >> 1]);
}
// the workspace rows the halves need beyond the partials (A.px): the in-turn stash (17 float4 a thread of the launch)
// or the cluster form's exchange (two parities × clusters × 2 CTAs × 256 threads × 9 float4) — the larger of the two
// for launches of ≤ threads threads / ≤ clusters clusters
constexpr size_t dec_x_bytes(int threads, int clusters) {
  return size_t(threads) * 17 * 16 > size_t(clusters) * 2 * 2 * 256 * 9 * 16 ? size_t(threads) * 17 * 16
                                                                              : size_t(clusters) * 2 * 2 * 256 * 9 * 16;
}

inline int num_sms() {
  static int n = 0;
  if (!n) {
    int d = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
  }
  return n;
}

// shared memory: the raw stages of a tile — bf16: K ‖ V rows (16 swizzled 16-B chunks a key, read in place); FP8:
// K [TN][128] ‖ V [TN][128] e4m3; INT4 / NVFP4: K codes [TN][64] ‖ V codes [TN][64] ‖ the scales [TN][16] — FP8 / INT4 /
// NVFP4 converted to the bf16 rows (kConv) after the tile's barrier; kRel: a warp's bias rows (its 16 rows × the TN + 8
// distances)
template <class Pol, int KF, bool PF, int TN>
struct CoreSmem {
  static constexpr int kStages = Pol::stages(KF, PF);
  static constexpr int kStage =
      KF == kFmtInt4 || KF == kFmtNvfp4 ? TN * 144 : KF == kFmtFp8 ? 2 * TN * 128 : 2 * TN * 256;
  static constexpr int kConv = KF != kFmtBf16 ? 2 * TN * 256 : 0;  // bf16 K ‖ V (swizzled)
  static constexpr int GW = TN + 8;                                 // bias row: the warp's distances
  static constexpr int kWarp = Pol::kRel ? 16 * GW * 2 : 0;
  static constexpr int bytes(int nw) { return kStages * kStage + kConv + nw * kWarp; }
};

// CTAs an SM: prefill-kind 1; decode-kind 2 up to 5 warps (≤ 204 registers a thread), 1 for 8 warps
constexpr int core_per_sm(int NW, bool PF) { return PF || NW > 5 ? 1 : 2; }

template <class Pol, int NW, int TN, int KF, bool PF, bool PDL, bool REL>
__global__ void __launch_bounds__(NW * 32, core_per_sm(NW, PF)) core_k(typename Pol::Args A) {
  static_assert(!REL || Pol::kRel, "REL loads the relative bias' words");
  static_assert(!Pol::kRel || Pol::kDRel == 16, "the bias MMA is one k16 step");
  constexpr bool FP8 = KF == kFmtFp8, I4 = KF == kFmtInt4, NV4 = KF == kFmtNvfp4;
  constexpr bool REC = I4 || NV4;  // the 144·KvH-byte record (codes ‖ scales)
  constexpr int kG = Pol::kG, kKvH = Pol::kKvH, kHd = 128, kQH = kG * kKvH;
  using SM = CoreSmem<Pol, KF, PF, TN>;
  constexpr int GW = SM::GW, NT = TN / 8, KT = TN / 16, TPU = Pol::kTile / TN;
  constexpr int RT = NW * 16;
  constexpr int NST = SM::kStages;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* stg = sm;
  uint8_t* kvb = sm + NST * SM::kStage;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  uint32_t* Gs = reinterpret_cast<uint32_t*>(sm + NST * SM::kStage + SM::kConv + warp * SM::kWarp);
  bool waited = true;
  const int pv = A.pv;
  constexpr bool TREE = !PF && tree_of<Pol>::v;  // decode-kind tree groups (above; no early loads)
  static_assert(!TREE || (!REL && Pol::kDecPf == 0), "tree groups: no relative bias, no L2 prefetch ahead");
  const bool PRE = PDL && (pv & 1) && !TREE;
  if (PRE) gk::pdl_launch(), waited = false;
  else if constexpr (PDL) p380::enter();
  const auto& R = A.R;
  const bool local = Pol::kLocalBf16 ? KF == kFmtBf16 : bool(A.local);
  const int RB = Pol::template row_bytes<KF>(A), esz = FP8 ? 1 : 2;  // (bytes an element: FP8 / bf16)

  for (int it = blockIdx.x;; it += gridDim.x) {
    // ---- the item: sequence b, row tile rt, KV head g, chunk c ----
    int b, rem = it, r0 = 0, n = 0, p0 = 0, tpc = 1, clo = 0, nch = 1;
    bool found = false;
    int tc0 = 0;  // TREE: the group's first chain
    if constexpr (TREE) found = tree_find<Pol, RT>(R, local, rem, tc0, r0, n, p0, tpc, clo, nch);
    else
    for (b = 0; b < R.B; ++b) {
      r0 = R.seq[b], n = R.seq[b + 1] - r0;
      if (n <= 0) continue;
      p0 = R.pos[r0];
      if (p0 < 0) continue;
      int items = (kG * n + RT - 1) / RT * kKvH;
      if (!PF) {
        const int pend = p0 + n - 1;
        tpc = dec_tpc<Pol>(local, pend), clo = dec_clo<Pol>(local, p0, tpc);
        nch = (pend / Pol::kTile) / tpc - clo + 1;
        items *= nch;
      }
      if (rem < items) {
        found = true;
        break;
      }
      rem -= items;
    }
    if (!found) break;
    const int slot = R.slot[r0];
    int rs = r0, ps = p0;  // the sequence's key source in kvw (chain_src; TREE: each chain's, in load)
    if constexpr (!TREE) rs = chain_src(R, b), ps = R.pos[rs];
    (void)rs, (void)ps;
    int c = 0, g, rt;
    if (PF) {  // the longest row tiles (most keys) first
      g = rem % kKvH, rt = (kG * n + RT - 1) / RT - 1 - rem / kKvH;
    } else if (pv & 64) {  // a chunk's row tiles (and KV heads) on neighbouring CTAs (the chunk's rows read once)
      const int nrt = (kG * n + RT - 1) / RT;
      g = rem % kKvH, rt = (rem / kKvH) % nrt, c = rem / kKvH / nrt;
    } else {  // the KV heads of a chunk on neighbouring CTAs (the same rows at about the same time)
      g = rem % kKvH, c = (rem / kKvH) % nch, rt = rem / kKvH / nch;
    }
    const int RT0 = rt * RT, RTe = min(RT0 + RT, kG * n);
    int Pf = p0 + RT0 / kG, Pl = p0 + (RTe - 1) / kG;
    int cA = 0, nK = 1;  // TREE: the row tile's chains cA … cA + nK − 1 (its rows' positions: Pf … Pl)
    if constexpr (TREE) {
      Pf = INT_MAX, Pl = -1;
      for (int r = r0 + RT0 / kG; r <= r0 + (RTe - 1) / kG; ++r) Pf = min(Pf, R.pos[r]), Pl = max(Pl, R.pos[r]);
      cA = chain_from(R, tc0, r0 + RT0 / kG);
      nK = chain_from(R, cA, r0 + (RTe - 1) / kG) - cA + 1;
    }
    const int lo = local ? max(0, Pf - (Pol::kWindow - 1)) : 0, hi = Pl;
    int ta = lo / TN, tb = hi / TN;
    if (!PF) {  // chunk ca: keys of 64-key units ca·tpc … (ca + 1)·tpc − 1
      const int ca = clo + c;
      ta = max(ta, ca * tpc * TPU), tb = min(tb, (ca + 1) * tpc * TPU - 1);
    }
    int ntl = tb - ta + 1;
    // TREE's virtual tiles: ta … ta + vS − 1 shared, then chain cA + k's tiles vz … vz + vL − 1 (k = 0 … nK − 1)
    int vS = ntl, vz = 0, vL = 0;
    if constexpr (TREE) {
      const int tz = max(p0 / TN, ta);
      if (tz <= tb) vS = tz - ta, vz = tz, vL = tb - tz + 1, ntl = vS + nK * vL;
    }
    // virtual tile i → its tile, its chain − cA in kc (−1: shared)
    auto vt = [&](int i, int& kc) {
      if (!TREE || i < vS) {
        kc = -1;
        return ta + i;
      }
      const int u = i - vS;
      kc = u / vL;
      return vz + u - kc * vL;
    };
    (void)vt;
    // decode-kind halves (kDecSplit): the second half's first tile (INT_MAX: no halves)
    int t1 = INT_MAX;
    if constexpr (!PF && split_of<Pol>::v != 0) {
      const int h = dec_half<Pol>(local, tpc);
      if (h) t1 = ((clo + c) * tpc + h) * TPU;
    }

    // ---- this warp's rows ----
    const int wr0 = RT0 + 16 * warp;
    const bool wact = wr0 < RTe;
    const int wrl = min(wr0 + 15, RTe - 1);
    int twf = p0 + wr0 / kG, twl = p0 + wrl / kG;
    const int rowA = wr0 + g8, rowB = rowA + 8;
    const bool vA = wact && rowA < RTe, vB = wact && rowB < RTe;
    int tA = vA ? p0 + rowA / kG : twf, tB = vB ? p0 + rowB / kG : twf;
    // TREE: the warp's token (its 16 rows), its chain − cA, that chain's chunks; the virtual tile of its second half
    int wk = 0, wclo = clo, wnch = nch, ih = INT_MAX;
    if constexpr (TREE) {
      if (wact) {
        const int tok = r0 + wr0 / kG, wc = chain_from(R, cA, tok);
        const int pc = R.pos[R.seq[wc]], pe = R.pos[R.seq[wc + 1] - 1];
        wk = wc - cA, wclo = dec_clo<Pol>(local, pc, tpc), wnch = (pe / Pol::kTile) / tpc - wclo + 1;
        twf = twl = tA = tB = R.pos[tok];
      }
      if (t1 != INT_MAX && t1 <= tb) ih = vL == 0 || t1 < vz ? t1 - ta : vS + wk * vL + (t1 - vz);
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, O[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
    bool hset = false;  // decode-kind halves: the first half's state in the stash (the second half started)

    // ---- tile loads (cp.async; keys outside [lo, hi] zero-filled) ----
    auto load = [&](int tile, int st, int kc = -1) {
      constexpr int PPK = REC ? 9 : FP8 ? 16 : 32;  // 16-byte pieces of a key (K then V; INT4 / NVFP4: 4 K, 4 V, the scales)
      const int j0 = tile * TN;
      uint8_t* base = stg + st * SM::kStage;
      // TREE: chain cA + kc's keys (kc ≥ 0) — from its first position pk at kvw row rk + j − pk, none past its last
      int rk = 0, pk = INT_MAX, hk = hi;
      if constexpr (TREE) {
        if (kc >= 0) {
          rk = chain_src(R, cA + kc), pk = R.pos[rk], hk = min(hi, R.pos[R.seq[cA + kc + 1] - 1]);
        }
      }
      (void)rk, (void)pk, (void)hk;
      // P2902: the tile's keys lie on page j0 / page_rows and maybe the next one (when TN ≤ page_rows; ratio 1)
      const bool pa = (pv & 8) && !local && A.kv.pages.page_rows >= TN;
      const uint8_t *pg0 = nullptr, *pg1 = nullptr;
      int off0 = 0, prw = 0;
      if (pa) {
        const PageView& P = A.kv.pages;
        prw = P.page_rows;
        const int g0 = j0 / prw;
        off0 = j0 - g0 * prw;
        pg0 = P.table[slot * P.pages + g0];
        if (off0 + TN > prw && g0 + 1 < P.pages) pg1 = P.table[slot * P.pages + g0 + 1];
      }
      for (int p = tid; p < TN * PPK; p += NW * 32) {
        const int key = p / PPK, q = p % PPK, isv = REC ? q >= 4 : q >= PPK / 2, c16 = REC ? q & 3 : q % (PPK / 2);
        const int j = j0 + key;
        const bool ok = j >= lo && j <= (TREE ? hk : hi);
        const uint8_t* src = reinterpret_cast<const uint8_t*>(A.q);
        if (ok) {
          const uint8_t* rp;
          if (TREE ? j >= pk : A.kvw && j >= ps) rp = TREE ? A.kvw + (long)(rk + j - pk) * RB : A.kvw + (long)(rs + j - ps) * RB;
          else if (pa) {
            const int e = off0 + key;
            rp = e < prw ? pg0 + (long)e * RB : pg1 + (long)(e - prw) * RB;
          } else if (!local) rp = A.kv.pages.at(slot, j);
          else rp = A.kv.ring + slot * A.kv.ring_stride + (long long)(j % Pol::kRing) * RB;
          if constexpr (REC)
            src = q == 8 ? rp + 2 * kKvH * kI4Codes + g * 16 : rp + ((isv ? kKvH : 0) + g) * kI4Codes + c16 * 16;
          else
            src = rp + ((isv ? kKvH : 0) + g) * kHd * esz + c16 * 16;
        }
        uint8_t* dst;
        if constexpr (REC)
          dst = q == 8 ? base + 2 * TN * 64 + key * 16 : base + isv * (TN * 64) + key * 64 + c16 * 16;
        else
          dst = FP8 ? base + isv * (TN * 128) + key * 128 + c16 * 16
                    : base + isv * (TN * 256) + key * 256 + ((c16 ^ (key & 7)) << 4);
        gk::cp16(dst, src, ok);
      }
    };
    // decode-kind (kDecPf): the tiles kPf ahead of the cp.async ring requested into L2 (the K / V rows of this KV head)
    constexpr int kPf = PF ? 0 : Pol::kDecPf;
    auto prefetch = [&](int tile) {
      if ((pv & 4) || tile > tb || tid >= 2 * TN) return;
      const int j = tile * TN + (tid >> 1), isv = tid & 1;
      if (j < lo || j > hi) return;
      const uint8_t* rp;
      if (!local) rp = A.kv.pages.at(slot, j);
      else rp = A.kv.ring + slot * A.kv.ring_stride + (long long)(j % Pol::kRing) * RB;
      if constexpr (REC)  // the head's codes (64 B); its scales ride on the same row's last line
        gk::l2_prefetch(rp + ((isv ? kKvH : 0) + g) * kI4Codes, kI4Codes);
      else
        gk::l2_prefetch(rp + ((isv ? kKvH : 0) + g) * kHd * esz, kHd * esz);
    };
    (void)prefetch, (void)Gs;  // (kDecPf, kRel only)
    int issued = 0;
    if (!waited) {  // P2900: before the wait
      if constexpr (kPf > 0) {
        for (int i = NST - 1; i < NST - 1 + kPf; ++i) prefetch(ta + i);
      }
      if constexpr (Pol::kRel) {  // the rel rows of the item's distances (32 B a row, 4 a line)
        const int dlo = max(0, Pf - (tb * TN + TN - 1)), dhi = min(Pol::kRelExtent - 1, Pl - ta * TN);
        for (int ln = dlo / 4 + tid; ln <= dhi / 4; ln += NW * 32) l2pf(A.rel_t + ln * 4 * Pol::kDRel);
      }
      for (; issued < NST - 1; ++issued) {  // whole tiles of rows older than the step's (earlier steps wrote them)
        if (issued >= ntl || (ta + issued) * TN + TN - 1 >= p0) break;
        load(ta + issued, issued);
        gk::cp_commit();
      }
      gk::pdl_wait();
      waited = true;
    } else if constexpr (kPf > 0) {
      for (int i = NST - 1; i < NST - 1 + kPf; ++i) prefetch(ta + i);
    }
    uint32_t qa[8][4], ra[4];
    {
      const bf16* qA = A.q + (long)(r0 + rowA / kG) * A.ldq + (g * kG + rowA % kG) * kHd;
      const bf16* qB = A.q + (long)(r0 + rowB / kG) * A.ldq + (g * kG + rowB % kG) * kHd;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int d = ks * 16 + 2 * t4;
        qa[ks][0] = vA ? *reinterpret_cast<const uint32_t*>(qA + d) : 0u;
        qa[ks][1] = vB ? *reinterpret_cast<const uint32_t*>(qB + d) : 0u;
        qa[ks][2] = vA ? *reinterpret_cast<const uint32_t*>(qA + d + 8) : 0u;
        qa[ks][3] = vB ? *reinterpret_cast<const uint32_t*>(qB + d + 8) : 0u;
      }
      if constexpr (Pol::kRel) {
        const bf16* rA = A.rc + (long)(r0 + rowA / kG) * A.ldrc + (g * kG + rowA % kG) * Pol::kDRel;
        const bf16* rB = A.rc + (long)(r0 + rowB / kG) * A.ldrc + (g * kG + rowB % kG) * Pol::kDRel;
        ra[0] = vA ? *reinterpret_cast<const uint32_t*>(rA + 2 * t4) : 0u;
        ra[1] = vB ? *reinterpret_cast<const uint32_t*>(rB + 2 * t4) : 0u;
        ra[2] = vA ? *reinterpret_cast<const uint32_t*>(rA + 2 * t4 + 8) : 0u;
        ra[3] = vB ? *reinterpret_cast<const uint32_t*>(rB + 2 * t4 + 8) : 0u;
      }
    }
#pragma unroll
    for (int i = 0; i < NST - 1; ++i) {
      if (i < issued) continue;
      if (i < ntl) {
        int kc;
        const int T = vt(i, kc);
        load(T, i, kc);
      }
      gk::cp_commit();
    }
    for (int i = 0; i < ntl; ++i) {
      if constexpr (!PF && split_of<Pol>::v != 0) {
        // (at the loop's head: no branch inside the tile's body) the second half from (−inf, 0, 0) — tile i − 1's P·V
        // ended the first, tile i's softmax comes below
        // (a warp without rows: nothing to keep — its state stays empty, no row of it is written)
        if ((TREE ? i == ih : ta + i == t1) && wact) {
          half_put(reinterpret_cast<float4*>(A.px) + size_t(blockIdx.x) * blockDim.x + tid,
                   size_t(gridDim.x) * blockDim.x, m, l, O);
          hset = true;
        }
      }
      // REL (P2904): this tile's rel words (the bias MMA's b operands) requested before the barrier
      uint32_t rw[GW / 8][2];
      if constexpr (REL) {
        const int j0e = (ta + i) * TN, dse = twf - j0e - (TN - 1);
        const bool use = wact && j0e <= twl && (!local || j0e + TN - 1 >= twf - (Pol::kWindow - 1)) &&
                         (local || dse < Pol::kRelExtent);
#pragma unroll
        for (int nb = 0; nb < GW / 8; ++nb) {
          const int d = dse + 8 * nb + g8;
          rw[nb][0] = rw[nb][1] = 0u;
          if (use && d >= 0 && d < Pol::kRelExtent) {
            const uint32_t* pp = reinterpret_cast<const uint32_t*>(A.rel_t + d * Pol::kDRel);
            rw[nb][0] = pp[t4], rw[nb][1] = pp[t4 + 4];
          }
        }
      }
      gk::cp_wait<NST - 2>();
      __syncthreads();
      const int st = i % NST;
      if constexpr (FP8) {  // e4m3 → bf16, swizzled rows of 16 chunks
        const uint8_t* src = stg + st * SM::kStage;
        for (int q = tid; q < 2 * TN * 8; q += NW * 32) {
          const int isv = q / (TN * 8), key = (q % (TN * 8)) >> 3, c16 = q & 7;
          const uint4 v = *reinterpret_cast<const uint4*>(src + isv * (TN * 128) + key * 128 + c16 * 16);
          const uint2 a = fp8x4_bf16(v.x), bq = fp8x4_bf16(v.y), cq = fp8x4_bf16(v.z), dq = fp8x4_bf16(v.w);
          uint8_t* row = kvb + isv * (TN * 256) + key * 256;
          *reinterpret_cast<uint4*>(row + (((2 * c16) ^ (key & 7)) << 4)) = make_uint4(a.x, a.y, bq.x, bq.y);
          *reinterpret_cast<uint4*>(row + (((2 * c16 + 1) ^ (key & 7)) << 4)) = make_uint4(cq.x, cq.y, dq.x, dq.y);
        }
      } else if constexpr (I4) {  // codes × scale → bf16, the same swizzled rows
        const uint8_t* src = stg + st * SM::kStage;
        for (int q = tid; q < 2 * TN * 4; q += NW * 32) {
          const int isv = q / (TN * 4), key = (q % (TN * 4)) >> 2, grp = q & 3;
          const uint4 cw = *reinterpret_cast<const uint4*>(src + isv * (TN * 64) + key * 64 + grp * 16);
          const float sc = __half2float(*reinterpret_cast<const __half*>(src + 2 * TN * 64 + key * 16 + isv * 8 + grp * 2));
          kv4_group(cw, sc, kvb + isv * (TN * 256) + key * 256, grp, key);
        }
      } else if constexpr (NV4) {  // e2m1 codes × e4m3 scales → bf16 (exact), the same swizzled rows
        const uint8_t* src = stg + st * SM::kStage;
        for (int q = tid; q < 2 * TN * 4; q += NW * 32) {
          const int isv = q / (TN * 4), key = (q % (TN * 4)) >> 2, grp = q & 3;
          const uint4 cw = *reinterpret_cast<const uint4*>(src + isv * (TN * 64) + key * 64 + grp * 16);
          const uint32_t sw = *reinterpret_cast<const uint32_t*>(src + 2 * TN * 64 + key * 16 +
                                                                 nv4_sword<Pol::kNv4KHalves>(isv, grp));
          nv4_group<Pol::kNv4KHalves>(cw, sw, kvb + isv * (TN * 256) + key * 256, isv, grp, key);
        }
      }
      {
        const int nx = i + NST - 1;
        if (nx < ntl) {
          int kc;
          const int T = vt(nx, kc);
          load(T, nx % NST, kc);
        }
        gk::cp_commit();
        if constexpr (kPf > 0) prefetch(ta + nx + kPf);
      }
      if constexpr (KF != kFmtBf16) __syncthreads();  // the converted rows (bf16: the stage itself, visible already)
      const uint8_t* Kb = KF != kFmtBf16 ? kvb : stg + st * SM::kStage;
      const uint8_t* Vb = Kb + TN * 256;
      int kv_ = -1;
      const int j0 = vt(i, kv_) * TN;
      // a tile where none of the warp's rows sees a key is an exact no-op: skipped (TREE: another chain's tile too)
      if (!wact || j0 > twl || (local && j0 + TN - 1 < twf - (Pol::kWindow - 1))) continue;
      if (TREE && kv_ >= 0 && kv_ != wk) continue;

      // S = q · kᵀ (16 rows × TN keys), k-steps in order
      float S[NT][4];
#pragma unroll
      for (int j = 0; j < NT; ++j) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (int jp = 0; jp < KT; ++jp) {
          const int mi = lane >> 3, nt = 2 * jp + (mi >> 1), kc = 2 * ks + (mi & 1), key = nt * 8 + (lane & 7);
          uint32_t b0, b1, b2, b3;
          gk::ldsm_x4(b0, b1, b2, b3, Kb + key * 256 + ((kc ^ (key & 7)) << 4));
          gk::mma_bf16(S[2 * jp], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
          gk::mma_bf16(S[2 * jp + 1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
        }
      }
      float mt[2] = {-INFINITY, -INFINITY};
      // every key of the tile visible to all 16 rows: the same values without the per-key mask
      const bool inner = wrl - wr0 == 15 && j0 + TN - 1 <= twf && (!local || j0 >= twl - (Pol::kWindow - 1));
      if constexpr (Pol::kRel) {
        // relative bias of the warp's distances ds … ds + TN + 7: G = bf16(r · P[:, d]) → Gs (none when all ≥ extent)
        const int ds = twf - j0 - (TN - 1);
        const bool needb = local || ds < Pol::kRelExtent;
        if (needb) {
#pragma unroll
          for (int nb = 0; nb < GW / 8; ++nb) {
            const int d = ds + 8 * nb + g8;
            uint32_t b0 = 0u, b1 = 0u;
            if constexpr (REL) {
              b0 = rw[nb][0], b1 = rw[nb][1];
            } else if (d >= 0 && d < Pol::kRelExtent) {
              const uint32_t* pp = reinterpret_cast<const uint32_t*>(A.rel_t + d * Pol::kDRel);
              b0 = pp[t4], b1 = pp[t4 + 4];
            }
            float G[4] = {0.f, 0.f, 0.f, 0.f};
            gk::mma_bf16(G, ra[0], ra[1], ra[2], ra[3], b0, b1);
            Gs[(g8 * GW + 8 * nb + 2 * t4) >> 1] = gk::pack_bf16x2(G[0], G[1]);
            Gs[((g8 + 8) * GW + 8 * nb + 2 * t4) >> 1] = gk::pack_bf16x2(G[2], G[3]);
          }
          __syncwarp();
        }
        const bf16* Gh = reinterpret_cast<const bf16*>(Gs);
        if (inner) {
#pragma unroll
          for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int hr = e >> 1, j = j0 + 8 * jn + 2 * t4 + (e & 1), t = hr ? tB : tA;
              const float bb = needb ? __bfloat162float(Gh[(g8 + 8 * hr) * GW + (t - j - ds)]) : 0.f;
              S[jn][e] = fmaf(S[jn][e], kC1, __fmul_rn(bb, kL2E));
              mt[hr] = fmaxf(mt[hr], S[jn][e]);
            }
          }
        } else {
#pragma unroll
          for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int hr = e >> 1, j = j0 + 8 * jn + 2 * t4 + (e & 1), t = hr ? tB : tA;
              const bool vis = (hr ? vB : vA) && j <= t && (!local || j >= t - (Pol::kWindow - 1));
              const float bb = needb ? __bfloat162float(Gh[(g8 + 8 * hr) * GW + (t - j - ds)]) : 0.f;
              S[jn][e] = vis ? fmaf(S[jn][e], kC1, __fmul_rn(bb, kL2E)) : -INFINITY;
              mt[hr] = fmaxf(mt[hr], S[jn][e]);
            }
          }
        }
      } else {  // no bias: s = fl(q·k · kC1)
        if (inner) {
#pragma unroll
          for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              S[jn][e] = __fmul_rn(S[jn][e], kC1);
              mt[e >> 1] = fmaxf(mt[e >> 1], S[jn][e]);
            }
          }
        } else {
#pragma unroll
          for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int hr = e >> 1, j = j0 + 8 * jn + 2 * t4 + (e & 1), t = hr ? tB : tA;
              const bool vis = (hr ? vB : vA) && j <= t && (!local || j >= t - (Pol::kWindow - 1));
              S[jn][e] = vis ? __fmul_rn(S[jn][e], kC1) : -INFINITY;
              mt[hr] = fmaxf(mt[hr], S[jn][e]);
            }
          }
        }
      }
      float alpha[2];
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 1));
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 2));
        const float mn = fmaxf(m[hr], mt[hr]), ms = mn == -INFINITY ? 0.f : mn;
        alpha[hr] = ex2a(m[hr] - ms);
        m[hr] = mn, mt[hr] = ms;
      }
      float rs[2] = {0.f, 0.f};
#pragma unroll
      for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          S[jn][e] = ex2a(S[jn][e] - mt[e >> 1]);
          rs[e >> 1] += S[jn][e];
        }
      }
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 1);
        rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 2);
        l[hr] = __fadd_rn(__fmul_rn(l[hr], alpha[hr]), rs[hr]);
      }
#pragma unroll
      for (int i2 = 0; i2 < 16; ++i2) {
        O[i2][0] *= alpha[0], O[i2][1] *= alpha[0], O[i2][2] *= alpha[1], O[i2][3] *= alpha[1];
      }
      // O += bf16(P) · V
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const uint32_t a0 = gk::pack_bf16x2(S[2 * kk][0], S[2 * kk][1]), a1 = gk::pack_bf16x2(S[2 * kk][2], S[2 * kk][3]);
        const uint32_t a2 = gk::pack_bf16x2(S[2 * kk + 1][0], S[2 * kk + 1][1]);
        const uint32_t a3 = gk::pack_bf16x2(S[2 * kk + 1][2], S[2 * kk + 1][3]);
#pragma unroll
        for (int np = 0; np < 8; ++np) {
          const int mi = lane >> 3, key = 16 * kk + 8 * (mi & 1) + (lane & 7), dc = 2 * np + (mi >> 1);
          uint32_t b0, b1, b2, b3;
          ldsm_x4_t(b0, b1, b2, b3, Vb + key * 256 + ((dc ^ (key & 7)) << 4));
          gk::mma_bf16(O[2 * np], a0, a1, a2, a3, b0, b1);
          gk::mma_bf16(O[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
    gk::cp_wait<0>();
    __syncthreads();  // the next item's loads reuse the stages
    if constexpr (I4 && PF) had_frag(O, t4);  // o = H · Σ bf16(p)·(Hv) (decode-kind: the policy's fold_out)
    if constexpr (!PF && split_of<Pol>::v != 0) {
      // the chunk's partial: merge(first half, second half) — a second half without a tile: (−inf, 0, 0)
      if (t1 != INT_MAX) {
        if (hset)
          half_get(reinterpret_cast<const float4*>(A.px) + size_t(blockIdx.x) * blockDim.x + tid,
                   size_t(gridDim.x) * blockDim.x, m, l, O);
        else half_alone(m, l, O);
      }
    }

    // ---- out: final y (prefill-kind) or this chunk's partials (decode-kind) ----
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const bool v = hr ? vB : vA;
      if (!v) continue;
      const int row = hr ? rowB : rowA, srow = r0 + row / kG, qh = g * kG + row % kG;
      if (PF) {
        Pol::pf_out(A, O, m[hr], l[hr], hr, srow, qh, t4);
      } else {
        const int cw = TREE ? clo + c - wclo : c;  // (TREE: the warp's chain's chunk index; only its chunks)
        if (TREE && (cw < 0 || cw >= wnch)) continue;
        const long idx = ((long)cw * R.M + srow) * kQH + qh;
        float* op = A.po + idx * kHd;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
          *reinterpret_cast<float2*>(op + 8 * dt + 2 * t4) = make_float2(O[dt][2 * hr], O[dt][2 * hr + 1]);
        if (t4 == 0) *reinterpret_cast<float2*>(A.pml + idx * 2) = make_float2(m[hr], l[hr]);
      }
    }
    if (PF) break;
  }
}

// decode-kind fold: one warp a (row, head), grid (M, G·KvH / 8), 256 threads; lane c holds chunk c's (m, l) (and chunk
// c + 32's when kMaxCh > 32); M = max m; each chunk weighted by ex2(m_c − M), summed in chunk order; then fold_out.
// PRE (decode-kind with PDL): launch_dependents at entry, the row arithmetic and the epilogue's L2 prefetches before
// griddepcontrol.wait, every load after it issued before the first use. The same operations in the same order: the
// same bits.
template <class Pol, bool PDL, bool PRE = false>
__global__ void __launch_bounds__(256) fold_k(typename Pol::Args A) {
  static_assert(Pol::kMaxCh <= 64, "two chunks a lane at most");
  constexpr int kQH = Pol::kG * Pol::kKvH, kHd = 128;
  constexpr bool TWO = Pol::kMaxCh > 32;
  if constexpr (PDL && PRE) gk::pdl_launch();
  else if constexpr (PDL) p380::enter();
  const auto& R = A.R;
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qh = blockIdx.y * 8 + warp;
  if (R.pos[r] < 0) {
    if constexpr (PDL && PRE) gk::pdl_wait();
    return;
  }
  const int b = seq_of(R, r), r0 = R.seq[b], p0 = R.pos[r0], pend = R.pos[R.seq[b + 1] - 1];
  if (p0 < 0) {
    if constexpr (PDL && PRE) gk::pdl_wait();
    return;
  }
  const bool local = A.local;
  const int tpc = dec_tpc<Pol>(local, pend), clo = dec_clo<Pol>(local, p0, tpc);
  const int nch = (pend / Pol::kTile) / tpc - clo + 1;
  const long base = (long)r * kQH + qh, cstr = (long)R.M * kQH;
  float2 ml0 = make_float2(-INFINITY, 0.f), ml1 = make_float2(-INFINITY, 0.f);
  typename Pol::FoldIn fin;
  float4 ov0[8];
  if constexpr (PRE) {
    Pol::fold_prefetch(A, r, qh, lane);
    if constexpr (PDL) gk::pdl_wait();
    if (lane < nch) ml0 = *reinterpret_cast<const float2*>(A.pml + (lane * cstr + base) * 2);
    if constexpr (TWO) {
      if (lane + 32 < nch) ml1 = *reinterpret_cast<const float2*>(A.pml + ((lane + 32) * cstr + base) * 2);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
      ov0[k] = k < nch ? *reinterpret_cast<const float4*>(A.po + (k * cstr + base) * kHd + lane * 4)
                       : make_float4(0.f, 0.f, 0.f, 0.f);
    Pol::fold_load(A, r, qh, lane, fin);
  } else {
    if (lane < nch) ml0 = *reinterpret_cast<const float2*>(A.pml + (lane * cstr + base) * 2);
    if constexpr (TWO) {
      if (lane + 32 < nch) ml1 = *reinterpret_cast<const float2*>(A.pml + ((lane + 32) * cstr + base) * 2);
    }
  }
  float M2;
  if constexpr (TWO) M2 = fmaxf(ml0.y > 0.f ? ml0.x : -INFINITY, ml1.y > 0.f ? ml1.x : -INFINITY);
  else M2 = ml0.y > 0.f ? ml0.x : -INFINITY;
  M2 = gk::warp_max(M2);
  const float wc0 = ml0.y > 0.f ? ex2a(ml0.x - M2) : 0.f, lw0 = __fmul_rn(ml0.y, wc0);
  float wc1 = 0.f, lw1 = 0.f;
  if constexpr (TWO) wc1 = ml1.y > 0.f ? ex2a(ml1.x - M2) : 0.f, lw1 = __fmul_rn(ml1.y, wc1);
  float L = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
  for (int c0 = 0; c0 < nch; c0 += 8) {  // 8 chunks' rows requested at once
    float4 ov[8];
    if (PRE && c0 == 0) {
#pragma unroll
      for (int k = 0; k < 8; ++k) ov[k] = ov0[k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k)
        ov[k] = c0 + k < nch ? *reinterpret_cast<const float4*>(A.po + ((c0 + k) * cstr + base) * kHd + lane * 4)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int cc = c0 + k;
      float w, lk;
      if constexpr (TWO) {
        w = __shfl_sync(0xffffffffu, cc < 32 ? wc0 : wc1, cc & 31);
        lk = __shfl_sync(0xffffffffu, cc < 32 ? lw0 : lw1, cc & 31);
      } else {
        w = __shfl_sync(0xffffffffu, wc0, cc & 31), lk = __shfl_sync(0xffffffffu, lw0, cc & 31);
      }
      if (cc >= nch || w == 0.f) continue;
      L = __fadd_rn(L, lk);
      o[0] = __fadd_rn(o[0], __fmul_rn(ov[k].x, w));
      o[1] = __fadd_rn(o[1], __fmul_rn(ov[k].y, w));
      o[2] = __fadd_rn(o[2], __fmul_rn(ov[k].z, w));
      o[3] = __fadd_rn(o[3], __fmul_rn(ov[k].w, w));
    }
  }
  if constexpr (!PRE) Pol::fold_load(A, r, qh, lane, fin);
  Pol::fold_out(A, r, qh, lane, o, M2, L, fin);
}

template <class Pol, int NW, int TN, int KF, bool PF, bool PDL, bool REL = false>
void launch_core(const typename Pol::Args& a, int grid, cudaStream_t s) {
  constexpr int smem = CoreSmem<Pol, KF, PF, TN>::bytes(NW);
  auto k = core_k<Pol, NW, TN, KF, PF, PDL, REL>;
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set = true;
  }
  if constexpr (PDL) p380::launch(k, dim3(grid), dim3(NW * 32), smem, s, a);
  else k<<<grid, NW * 32, smem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace gqa
}  // namespace PLUS_NS
