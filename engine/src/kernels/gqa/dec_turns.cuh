// dec_turns.cuh — the GQA library's decode-kind turns kernel: core_k<Pol, 8, 32, KF, false, PDL> (core.cuh, the 8-warp
// decode-kind core: 128 (token, head) rows an item, 32-key tiles) as two groups of 4 warps with one turn a tile each —
// pf_turns.cuh's schedule (Ergo's P2911 made a policy form) on the decode-kind items: a group's turn u is its P·V of
// tile u − 1 then its QK of tile u (64 MMAs a warp), so its softmax of tile u runs under the other group's turn (the
// 8-warp core runs all 8 warps in step: QK, then every warp's softmax with the tensor cores idle, then P·V — at long
// context it ran at about half the mma.sync rate; glim-u2 12-19). Any policy without the relative bias, rows bf16
// (KF = kFmtBf16: read in place), FP8 e4m3 (kFmtFp8) or NVFP4 (kFmtNvfp4, dev.cuh) converted to bf16 rows, local from
// Pol (kLocalBf16) or Args::local; no L2 prefetch ahead (kDecPf: not used here). Muse Glimmer's P2929 attn_dec_turns
// (global layers, 8-warp row tiles); this file adds a path, it changes none.
// NS = 2 (P2930 attn_dec_pair): a turn takes two consecutive 32-key tiles — P·V of the previous pair's tiles, then QK
// of this pair's (128 MMAs a warp, as the prefill turns kernel's 64-key turn) — loaded and converted as one 64-key block
// (96 KiB of shared memory, pf_turns.cuh's sizes); per row the tiles' arithmetic stays the base's: softmax(2v) scales O
// right after the turn that added P·V(2v − 1), softmax(2v + 1)'s α is kept and applied in the next turn between P·V(2v)
// and P·V(2v + 1) (O·α(u) immediately before P·V(u), as core_k).
//
// Bitwise contract — every partial (m, l, o) is core_k's decode-kind one: the same items (sequence, row tile of 128
// rows, KV head, chunk) in the same order (pv 64 as core_k), the same 32-key tiles ta … tb of the chunk with the same
// zero-filled keys, each warp's 16 rows with the same q fragments, the same QK chain (k-steps in order), masked scores,
// online softmax, bf16(P)·V chain; per row the order stays QK(u), softmax(u) (O·α), P·V(u), QK(u + 1) … Exact
// shortcut: O·α skipped when every α of a warp is 1 (O·1 == O). The partials go where core_k writes them (fold_k folds
// them unchanged). Scheduling only:
//  - turns G0 v, G1 v for v = 0 … nv (nv = ⌈ntl / NS⌉ turn blocks of NS tiles; turn 0: QK only; turn nv: P·V only),
//    named barriers 1 | 2;
//  - group 0 loads (and converts) the K rows, group 1 the V rows, each thread exactly the pieces it loaded (cp.async);
//  - FP8 / NVFP4 rows: raw stages K 0, 1 | V 0, 1 and the converted bf16 blocks double-buffered (block v in buffer
//    v & 1); bf16 rows (read in place): three stages each. 48 KiB (NS 1) / 96 KiB (NS 2) of shared memory (NVFP4 42 /
//    84 KiB); 1 CTA an SM. NVFP4 raw stage (a tensor): the head's codes [TB][64], then a 4-byte scale word a code piece
//    [TB][4][4], copied by the piece's thread beside it (cp.async 4 B; dev.cuh nv4_sword) — a thread converts only
//    what it copied, as the FP8 form.
//  - persistent items (it += gridDim.x, core_k's loop); between two items every pending copy is drained and the CTA
//    syncs (the stages and buffers are reused).
// pv bits (runtime, uniform): 8 a tile's row addresses from one page lookup (non-local layers, page_rows ≥ 32: P2902's
// form), 64 the decode-kind item order of core.cuh. PDL: launch_dependents + griddepcontrol.wait at entry (p380::enter;
// core_k's PRE early loads are not done here).
// Args needs what core_k reads for a decode-kind item: R, q, ldq, kv (pages, ring, ring_stride), kvw, local, po, pml, pv.
// Decode-kind halves (a policy with kDecSplit 2: core.cuh, Muse Glimmer's P2931) — the same partials as core_k's in
// either form:
//  - CL 1: an item's halves in turn — at the turn whose P·V ends the first half (the second half's first block next) a
//    thread's state goes to its stash slot (core.cuh half_put: L2) and a fresh one takes the second half; at the item's
//    end the two merge (half_get);
//  - CL 2 (the cluster form: thread-block clusters of 2, a launch with few items — B 1): a job is a chunk with halves —
//    cluster CTA rank r runs half r — or, for a sequence without halves, two chunks (rank r: chunk 2j + r); a halves
//    job then merges through an L2 exchange (ERNIE P2001's form on GB10 — distributed shared memory measured far slower
//    there): each thread stores what its partner needs — its (m, l) and the o of the dims the partner owns (rank 0 dims
//    0 … 63, rank 1 64 … 127): 8 + 1 float4, read by the thread of the same place (the same rows and dims) — into the
//    job's parity of the exchange rows (element-major: a warp's 512 contiguous bytes), cluster barrier (release /
//    acquire), each merges its dims (half_merge / half_o in half order) and writes them (rank 0 also m, l). Two
//    parities: a CTA writes a parity again only past the next job's barrier, which its partner reaches after reading.
#pragma once
#include <cuda_runtime.h>

#include "kernels/gqa/core.cuh"
#include "kernels/gqa/pf_turns.cuh"

namespace PLUS_NS {
namespace gqa {
namespace dtn {

using pft::bar_arrive;
using pft::bar_sync;

constexpr int NW = 8, TN = 32, NT = TN / 8, KT = TN / 16, RT = NW * 16;
constexpr int kTileB = TN * 256;  // a tile's bf16 K (or V): 32 rows of 16 swizzled 16-B chunks

// cluster barrier (every thread of both CTAs; release / acquire: the exchange rows stored before it are seen after it)
__device__ __forceinline__ void cl_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

// NS tiles a turn: a block of TB = NS · 32 keys loaded, converted and buffered as one
template <int KF, int NS>
struct Smem {
  static_assert(KF == kFmtBf16 || KF == kFmtFp8 || KF == kFmtNvfp4, "bf16, FP8 or NVFP4 rows");
  static_assert(NS == 1 || NS == 2, "one or two tiles a turn");
  static constexpr bool SL = KF == kFmtBf16;               // read in place
  static constexpr bool NV = KF == kFmtNvfp4;              // codes + a scale word a piece
  static constexpr int TB = NS * TN, kBlkB = TB * 256;      // keys a block, its bf16 K (or V) bytes
  static constexpr int kRaw = SL ? kBlkB : NV ? TB * 80 : TB * 128;  // a stage: the bf16 block, the raw e4m3 rows, or
                                                                      // the codes [TB][64] ‖ scale words [TB][16]
  static constexpr int kNRaw = SL ? 3 : 2;                  // stages a tensor (K, V)
  static constexpr int kConv = 2 * kNRaw * kRaw;            // FP8 / NVFP4: the converted blocks K 0, 1 | V 0, 1 from here
  static constexpr int bytes = kConv + (SL ? 0 : 4 * kBlkB);  // NS 1: 49,152 bf16 and FP8, 43,008 NVFP4; NS 2: 98,304 /
                                                              // 86,016
};

template <class Pol, int KF, bool PDL, int NS, int CL>
__global__ void __launch_bounds__(NW * 32, 1) dturns_k(typename Pol::Args A) {
  static_assert(!Pol::kRel, "the turns kernel has no relative bias");
  static_assert(CL == 1 || (CL == 2 && split_of<Pol>::v == 2), "the cluster form: a policy with halves");
  constexpr bool TREE = tree_of<Pol>::v;  // core.cuh's decode-kind tree groups (virtual tiles, NS-aligned)
  static_assert(!TREE || CL == 1, "tree groups: the in-turn form only");
  using SM = Smem<KF, NS>;
  constexpr bool SL = SM::SL, NV = SM::NV;
  constexpr int TB = SM::TB;
  // HB: bytes of a head's K (or V) in a row (NVFP4: its codes; the scales at 2·kKvH·64 + 16·g), PPH: its 16-B pieces
  constexpr int kG = Pol::kG, kKvH = Pol::kKvH, kHd = 128, kQH = kG * kKvH, HB = SL ? 256 : NV ? 64 : 128, PPH = HB / 16;
  constexpr int TPU = Pol::kTile / TN;
  static_assert(Pol::kTile % TN == 0, "a chunk unit is whole tiles");
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int grp = warp >> 2, gt = tid & 127;
  const int me = 1 + grp, other = 2 - grp;  // named barriers: this group's turn, the other group's turn
  if constexpr (PDL) p380::enter();
  const auto& R = A.R;
  const bool local = Pol::kLocalBf16 ? SL : bool(A.local);
  const int RB = Pol::template row_bytes<KF>(A);
  const int pv = A.pv;

  // the cluster form: CTA rank cr of cluster it0 (jobs it0, it0 + clusters, …); else items blockIdx.x, + gridDim.x, …
  const int cr = CL == 2 ? int(blockIdx.x & 1) : 0;
  const int it0 = CL == 2 ? int(blockIdx.x >> 1) : int(blockIdx.x);
  const int its = CL == 2 ? int(gridDim.x >> 1) : int(gridDim.x);
  int jx = 0;  // the cluster form: this cluster's halves jobs so far (the exchange parity)
  (void)jx;
  for (int it = it0;; it += its) {
    // ---- the item: sequence b, row tile rt, KV head g, chunk c (core_k's decode-kind enumeration and order; the
    // cluster form: jobs — a chunk with halves, or chunks 2j, 2j + 1 without) ----
    int b, rem = it, r0 = 0, n = 0, p0 = 0, tpc = 1, clo = 0, nch = 1, h = 0, nj = 1;
    bool found = false;
    int tc0 = 0;  // TREE: the group's first chain
    if constexpr (TREE) {
      found = tree_find<Pol, RT>(R, local, rem, tc0, r0, n, p0, tpc, clo, nch);
      h = dec_half<Pol>(local, tpc), nj = nch;
    } else
    for (b = 0; b < R.B; ++b) {
      r0 = R.seq[b], n = R.seq[b + 1] - r0;
      if (n <= 0) continue;
      p0 = R.pos[r0];
      if (p0 < 0) continue;
      const int pend = p0 + n - 1;
      tpc = dec_tpc<Pol>(local, pend), clo = dec_clo<Pol>(local, p0, tpc);
      nch = (pend / Pol::kTile) / tpc - clo + 1;
      h = dec_half<Pol>(local, tpc);
      nj = CL == 2 && !h ? (nch + 1) / 2 : nch;
      const int items = (kG * n + RT - 1) / RT * kKvH * nj;
      if (rem < items) {
        found = true;
        break;
      }
      rem -= items;
    }
    if (!found) break;
    const int slot = R.slot[r0], nrt = (kG * n + RT - 1) / RT;
    int rs = r0, ps = p0;  // the sequence's key source in kvw (core.cuh chain_src; TREE: each chain's, in load)
    if constexpr (!TREE) rs = chain_src(R, b), ps = R.pos[rs];
    (void)rs, (void)ps;
    int c, g, rt;
    if (pv & 64) {
      g = rem % kKvH, rt = (rem / kKvH) % nrt, c = rem / kKvH / nrt;
    } else {
      g = rem % kKvH, c = (rem / kKvH) % nj, rt = rem / kKvH / nj;
    }
    if (CL == 2 && !h) {  // two chunks a job: this CTA's (none past the last)
      c = 2 * c + cr;
      if (c >= nch) continue;
    }
    const bool xch = CL == 2 && h;  // a halves job of the cluster form: this CTA runs half cr, then the exchange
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
    const int ca = clo + c;  // chunk ca: keys of 64-key units ca·tpc … (ca + 1)·tpc − 1
    int ta = max(lo / TN, ca * tpc * TPU), tb = min(hi / TN, (ca + 1) * tpc * TPU - 1);
    // halves: the second half's first tile; the cluster form cuts the tiles to this CTA's half, CL 1 sets the first
    // half aside at the turn that ends it (block vh: whole units a half, so a block never straddles)
    int vh = INT_MAX, t1 = INT_MAX;
    if (h) {
      t1 = (ca * tpc + h) * TPU;
      if (CL == 2) {
        if (cr == 0) tb = min(tb, t1 - 1);
        else ta = max(ta, t1);
      } else {
        vh = (t1 - ta) / NS;  // (ta: the chunk's first tile — non-local, lo 0)
      }
    }
    int ntl = max(0, tb - ta + 1);  // (0: no key of the chunk for these rows — core_k writes the empty partial)
    // TREE's virtual tiles (core.cuh): ta … ta + vS − 1 shared, then chain cA + k's tiles vz … vz + vL − 1 (vS, vL whole
    // blocks: a block is NS consecutive tiles of one chain or shared; tiles past tb empty)
    int vS = ntl, vz = 0, vL = 0;
    if constexpr (TREE) {
      const int tz = max(p0 / TN, ta), z2 = ta + (tz - ta) / NS * NS;
      if (z2 <= tb) vS = z2 - ta, vz = z2, vL = (tb - z2 + NS) / NS * NS, ntl = vS + nK * vL;
    }
    auto vt = [&](int i, int& kc) {  // virtual tile i → its tile, its chain − cA in kc (−1: shared)
      if (!TREE || i < vS) {
        kc = -1;
        return ta + i;
      }
      const int u = i - vS;
      kc = u / vL;
      return vz + u - kc * vL;
    };
    (void)vt;
    const int nv = (ntl + NS - 1) / NS;   // turn blocks: tiles ta + NS·v … ta + NS·v + NS − 1

    // ---- this warp's rows (core_k's) ----
    const int wr0 = RT0 + 16 * warp;
    const bool wact = wr0 < RTe;
    const int wrl = min(wr0 + 15, RTe - 1);
    int twf = p0 + wr0 / kG, twl = p0 + wrl / kG;
    const int rowA = wr0 + g8, rowB = rowA + 8;
    const bool vA = wact && rowA < RTe, vB = wact && rowB < RTe;
    int tA = vA ? p0 + rowA / kG : twf, tB = vB ? p0 + rowB / kG : twf;
    // TREE: the warp's token, its chain − cA, that chain's chunks; its second half's first block (t1 past tb: none —
    // INT_MAX − 1, the merge with an empty half at the end as the base)
    int wk = 0, wclo = clo, wnch = nch;
    if constexpr (TREE) {
      if (wact) {
        const int tok = r0 + wr0 / kG, wc = chain_from(R, cA, tok);
        const int pc = R.pos[R.seq[wc]], pe = R.pos[R.seq[wc + 1] - 1];
        wk = wc - cA, wclo = dec_clo<Pol>(local, pc, tpc), wnch = (pe / Pol::kTile) / tpc - wclo + 1;
        twf = twl = tA = tB = R.pos[tok];
      }
      if (h) vh = t1 > tb ? INT_MAX - 1 : (vL == 0 || t1 < vz ? t1 - ta : vS + wk * vL + (t1 - vz)) / NS;
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, O[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
    bool hset = false;  // CL 1 halves: the first half's state in the stash (the second half started)
    (void)hset, (void)vh;

    auto raw = [&](int isv, int i) { return sm + (isv * SM::kNRaw + i % SM::kNRaw) * SM::kRaw; };
    auto conv = [&](int isv, int i) { return sm + SM::kConv + (2 * isv + (i & 1)) * SM::kBlkB; };
    // a piece's place in a stage: bf16 the swizzled rows (read in place), FP8 the raw rows (converted later)
    auto dst = [&](uint8_t* base, int key, int c16) {
      return SL ? base + key * 256 + ((c16 ^ (key & 7)) << 4) : base + key * HB + c16 * 16;
    };
    // NVFP4: piece (key, c16)'s scale word: its place in the stage, its offset in the row
    auto sdst = [&](uint8_t* base, int key, int c16) { return base + TB * 64 + key * 16 + c16 * 4; };
    auto soff = [&](int isv, int c16) {
      if constexpr (NV) return 2 * kKvH * 64 + g * 16 + nv4_sword<Pol::kNv4KHalves>(isv, c16);
      else return 0;
    };
    // block i's (tiles ta + NS·i …) K (isv 0, group 0) or V (isv 1, group 1) rows of KV head g → its stage (core_k's
    // addresses and zero fill for keys outside [lo, hi]); this thread's 16-B pieces p = gt + 128k (HB / 16 a key)
    auto load = [&](int isv, int i) {
      if (i >= nv) return;
      int kc;
      const int j0 = vt(NS * i, kc) * TN;
      // TREE: chain cA + kc's keys (kc ≥ 0) — from its first position pk at kvw row rk + j − pk, none past its last
      int rk = 0, pk = INT_MAX, hk = hi;
      if constexpr (TREE) {
        if (kc >= 0) rk = chain_src(R, cA + kc), pk = R.pos[rk], hk = min(hi, R.pos[R.seq[cA + kc + 1] - 1]);
      }
      (void)rk, (void)pk, (void)hk;
      uint8_t* base = raw(isv, i);
      const PageView& P = A.kv.pages;
      const int hoff = (isv ? kKvH * HB : 0) + g * HB;
      const bool pa = (pv & 8) && !local && P.page_rows >= TB;
      const uint8_t *pg0 = nullptr, *pg1 = nullptr;
      int off0 = 0, prw = 0;
      if (pa) {  // the tile's keys lie on page j0 / page_rows and maybe the next one (P2902's lookup)
        prw = P.page_rows;
        const int g0 = j0 / prw;
        off0 = j0 - g0 * prw;
        pg0 = P.table[slot * P.pages + g0];
        if (off0 + TB > prw && g0 + 1 < P.pages) pg1 = P.table[slot * P.pages + g0 + 1];
      }
      auto rowp = [&](int key) {  // key j0 + key's row (in [lo, hi])
        const int j = j0 + key;
        if (TREE ? j >= pk : A.kvw && j >= ps)
          return TREE ? A.kvw + (long)(rk + j - pk) * RB : A.kvw + (long)(rs + j - ps) * RB;
        if (pa) {
          const int e = off0 + key;
          return e < prw ? pg0 + (long)e * RB : pg1 + (long)(e - prw) * RB;
        }
        if (!local) return P.at(slot, j);
        return static_cast<const uint8_t*>(A.kv.ring + slot * A.kv.ring_stride + (long long)(j % Pol::kRing) * RB);
      };
#pragma unroll
      for (int k = 0; k < TB * PPH / 128; ++k) {
        const int p = gt + 128 * k, key = p / PPH, c16 = p % PPH, j = j0 + key;
        const bool ok = j >= lo && j <= (TREE ? hk : hi);
        const uint8_t* rp = ok ? rowp(key) : nullptr;
        gk::cp16(dst(base, key, c16), ok ? rp + hoff + c16 * 16 : reinterpret_cast<const uint8_t*>(A.q), ok);
        if constexpr (NV)
          gk::cp4(sdst(base, key, c16), ok ? rp + soff(isv, c16) : reinterpret_cast<const uint8_t*>(A.q), ok);
      }
    };
    // FP8 / NVFP4 rows: the pieces this thread loaded of block i → bf16, core_k's swizzled rows (exact), buffer i & 1
    auto convert = [&](int isv, int i) {
      if (SL || i >= nv) return;
      const uint8_t* src = raw(isv, i);
      uint8_t* dstb = conv(isv, i);
      if constexpr (NV) {
#pragma unroll
        for (int k = 0; k < TB * PPH / 128; ++k) {
          const int p = gt + 128 * k, key = p / PPH, c16 = p % PPH;
          const uint4 v = *reinterpret_cast<const uint4*>(src + key * 64 + c16 * 16);
          const uint32_t sw = *reinterpret_cast<const uint32_t*>(src + TB * 64 + key * 16 + c16 * 4);
          nv4_group<Pol::kNv4KHalves>(v, sw, dstb + key * 256, isv, c16, key);
        }
      } else {
#pragma unroll
        for (int k = 0; k < TB * 8 / 128; ++k) {
          const int p = gt + 128 * k, key = p >> 3, c16 = p & 7;
          const uint4 v = *reinterpret_cast<const uint4*>(src + key * 128 + c16 * 16);
          const uint2 a = fp8x4_bf16(v.x), bq = fp8x4_bf16(v.y), cq = fp8x4_bf16(v.z), dq = fp8x4_bf16(v.w);
          uint8_t* row = dstb + key * 256;
          *reinterpret_cast<uint4*>(row + (((2 * c16) ^ (key & 7)) << 4)) = make_uint4(a.x, a.y, bq.x, bq.y);
          *reinterpret_cast<uint4*>(row + (((2 * c16 + 1) ^ (key & 7)) << 4)) = make_uint4(cq.x, cq.y, dq.x, dq.y);
        }
      }
    };
    auto act_of = [&](int i) {  // a tile where none of the warp's rows sees a key is an exact no-op (core_k skips it)
      int kc;
      const int T = vt(i, kc), j0 = T * TN;
      if (TREE && (T > tb || (kc >= 0 && kc != wk))) return false;  // (an empty tile / another chain's)
      return wact && j0 <= twl && (!local || j0 + TN - 1 >= twf - (Pol::kWindow - 1));
    };

    load(grp, 0);
    gk::cp_commit();
    load(grp, 1);
    gk::cp_commit();
    if (grp == 1) bar_arrive(1, 256);  // group 0 takes the first turn
    uint32_t qa[8][4];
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
    }
    gk::cp_wait<1>();  // tile 0's pieces of this thread
    if constexpr (!SL) {
      convert(grp, 0);
      load(grp, 2);  // into raw stage 0: its pieces read just now by this thread
      gk::cp_commit();
    }

    uint32_t pfr[NS][KT][4];  // bf16(P) of the previous block's tiles (A fragments of P·V)
    bool actp[NS];            // the previous block's tiles' act
    float ald[2] = {1.f, 1.f};  // NS 2: the previous block's second tile's α, applied before its P·V
    bool apd = false;           // … when some α of the warp is not 1 (O·1 == O: skipped, exact)
#pragma unroll
    for (int t = 0; t < NS; ++t) actp[t] = false;
    for (int v = 0; v <= nv; ++v) {
      bool act[NS];
#pragma unroll
      for (int t = 0; t < NS; ++t) act[t] = v < nv && NS * v + t < ntl && act_of(NS * v + t);
      const uint8_t* Kb = SL ? raw(0, v) : conv(0, v);
      const uint8_t* Vb = SL ? raw(1, max(v - 1, 0)) : conv(1, max(v - 1, 0));
      float S[NS][NT][4];
#pragma unroll
      for (int t = 0; t < NS; ++t)
#pragma unroll
        for (int j = 0; j < NT; ++j) S[t][j][0] = S[t][j][1] = S[t][j][2] = S[t][j][3] = 0.f;

      // ---- this group's turn: O += bf16(P) · V of the previous block's tiles, then S = q · Kᵀ of this block's ----
      bar_sync(me, 256);
#pragma unroll
      for (int t = 0; t < NS; ++t) {
        if (!actp[t]) continue;
        if (t > 0 && apd) {  // softmax(tile t)'s α, kept from the last softmax: O·α right before P·V of that tile
#pragma unroll
          for (int x = 0; x < 16; ++x) {
            O[x][0] *= ald[0], O[x][1] *= ald[0], O[x][2] *= ald[1], O[x][3] *= ald[1];
          }
        }
        const uint8_t* Vt = Vb + t * kTileB;
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
#pragma unroll
          for (int np = 0; np < 8; ++np) {
            const int mi = lane >> 3, key = 16 * kk + 8 * (mi & 1) + (lane & 7), dc = 2 * np + (mi >> 1);
            uint32_t b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, Vt + key * 256 + ((dc ^ (key & 7)) << 4));
            gk::mma_bf16(O[2 * np], pfr[t][kk][0], pfr[t][kk][1], pfr[t][kk][2], pfr[t][kk][3], b0, b1);
            gk::mma_bf16(O[2 * np + 1], pfr[t][kk][0], pfr[t][kk][1], pfr[t][kk][2], pfr[t][kk][3], b2, b3);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < NS; ++t) {
        if (!act[t]) continue;
        const uint8_t* Kt = Kb + t * kTileB;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
          for (int jp = 0; jp < KT; ++jp) {
            const int mi = lane >> 3, nt = 2 * jp + (mi >> 1), kc = 2 * ks + (mi & 1), key = nt * 8 + (lane & 7);
            uint32_t b0, b1, b2, b3;
            gk::ldsm_x4(b0, b1, b2, b3, Kt + key * 256 + ((kc ^ (key & 7)) << 4));
            gk::mma_bf16(S[t][2 * jp], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
            gk::mma_bf16(S[t][2 * jp + 1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
          }
        }
      }
      if (grp == 0 || v < nv) bar_arrive(other, 256);  // (group 1's last one has no taker)
      if (v == nv) break;
      if constexpr (CL == 1 && split_of<Pol>::v != 0) {
        // this turn's P·V ended the first half (QK touches no state): the second from (−inf, 0, 0) before softmax(vh) —
        // here, past the turn (the other group's turn runs meanwhile; vh == nv: the break above, half_alone at the end)
        // (a warp without rows: nothing to keep — its state stays empty, no row of it is written)
        if (v == vh && wact) {
          half_put(reinterpret_cast<float4*>(A.px) + size_t(blockIdx.x) * (NW * 32) + tid,
                   size_t(gridDim.x) * (NW * 32), m, l, O);
          hset = true;
        }
      }

      // ---- softmax of this block's tiles in order (under the other group's turn; core_k's no-bias form) ----
      apd = false;
#pragma unroll
      for (int t = 0; t < NS; ++t) {
        if (!act[t]) continue;
        int kc_;
        const int j0 = vt(NS * v + t, kc_) * TN;
        float mt[2] = {-INFINITY, -INFINITY};
        const bool inner = wrl - wr0 == 15 && j0 + TN - 1 <= twf && (!local || j0 >= twl - (Pol::kWindow - 1));
        if (inner) {
#pragma unroll
          for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              S[t][jn][e] = __fmul_rn(S[t][jn][e], kC1);
              mt[e >> 1] = fmaxf(mt[e >> 1], S[t][jn][e]);
            }
          }
        } else {
#pragma unroll
          for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int hr = e >> 1, j = j0 + 8 * jn + 2 * t4 + (e & 1), tt = hr ? tB : tA;
              const bool vis = (hr ? vB : vA) && j <= tt && (!local || j >= tt - (Pol::kWindow - 1));
              S[t][jn][e] = vis ? __fmul_rn(S[t][jn][e], kC1) : -INFINITY;
              mt[hr] = fmaxf(mt[hr], S[t][jn][e]);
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
            S[t][jn][e] = ex2a(S[t][jn][e] - mt[e >> 1]);
            rs[e >> 1] += S[t][jn][e];
          }
        }
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 1);
          rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 2);
          l[hr] = __fadd_rn(__fmul_rn(l[hr], alpha[hr]), rs[hr]);
        }
        // O·α (skipped when every α of the warp is 1: O·1 == O exactly) — the first tile's now (O holds P·V of every
        // earlier tile), a later tile's in the next turn right before its P·V
        const bool any = __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f);
        if (t == 0) {
          if (any) {
#pragma unroll
            for (int x = 0; x < 16; ++x) {
              O[x][0] *= alpha[0], O[x][1] *= alpha[0], O[x][2] *= alpha[1], O[x][3] *= alpha[1];
            }
          }
        } else {
          ald[0] = alpha[0], ald[1] = alpha[1], apd = any;
        }
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
          pfr[t][kk][0] = gk::pack_bf16x2(S[t][2 * kk][0], S[t][2 * kk][1]);
          pfr[t][kk][1] = gk::pack_bf16x2(S[t][2 * kk][2], S[t][2 * kk][3]);
          pfr[t][kk][2] = gk::pack_bf16x2(S[t][2 * kk + 1][0], S[t][2 * kk + 1][1]);
          pfr[t][kk][3] = gk::pack_bf16x2(S[t][2 * kk + 1][2], S[t][2 * kk + 1][3]);
        }
      }
#pragma unroll
      for (int t = 0; t < NS; ++t) actp[t] = act[t];

      // ---- the next blocks' operands (under the other group's turn) ----
      // V (group 1): block v − 1's buffer / stage was read by group 0's turn v and by the group's own warps in turn v —
      // the group barrier. K (group 0): block v − 1 was read by both groups' turns ≤ v − 1.
      if (grp == 1) bar_sync(3, 128);
      if constexpr (SL) {
        load(grp, v + 2);  // into the stage of block v − 1
        gk::cp_commit();
        gk::cp_wait<1>();  // block v + 1's pieces of this thread
      } else {
        gk::cp_wait<1>();     // block v + 1's pieces of this thread (block v + 2's may be in flight)
        convert(grp, v + 1);  // into the buffer of block v − 1
        load(grp, v + 3);     // into raw stage (v + 1) & 1: its pieces read just now by this thread
        gk::cp_commit();
      }
    }
    gk::cp_wait<0>();

    // ---- halves: the chunk's partial = merge(first half, second half) ----
    int d0 = 0, d1 = 16;  // the dims (dt) this CTA writes; the cluster form's halves jobs: rank cr's 8
    if constexpr (CL == 1 && split_of<Pol>::v != 0) {
      if (vh != INT_MAX) {  // (a second half without a turn: (−inf, 0, 0))
        if (hset)
          half_get(reinterpret_cast<const float4*>(A.px) + size_t(blockIdx.x) * (NW * 32) + tid,
                   size_t(gridDim.x) * (NW * 32), m, l, O);
        else half_alone(m, l, O);
      }
    }
    if constexpr (CL == 2) {
      if (xch) {
        // the exchange rows of this job's parity: [parity][cluster][rank][9][thread] float4 (a warp's 512 contiguous B)
        const int ncl = int(gridDim.x >> 1);
        auto slot = [&](int r) {
          return reinterpret_cast<float4*>(A.px) + ((size_t(jx & 1) * ncl + it0) * 2 + r) * (256 * 9) + tid;
        };
        float4* mine = slot(cr);
        // (compile-time dims: the accumulators stay in registers) the dims the partner owns, then this CTA's merge
        auto send = [&](auto P) {
          constexpr int ps = decltype(P)::value;
#pragma unroll
          for (int k = 0; k < 8; ++k)
            __stcg(mine + 256 * k, make_float4(O[ps + k][0], O[ps + k][1], O[ps + k][2], O[ps + k][3]));
        };
        if (cr == 0) send(std::integral_constant<int, 8>{});
        else send(std::integral_constant<int, 0>{});
        __stcg(mine + 256 * 8, make_float4(m[0], m[1], l[0], l[1]));
        cl_sync();  // the partner's rows stored
        const float4* rx = slot(cr ^ 1);
        const float4 q = __ldcg(rx + 256 * 8);
        const float pm[2] = {q.x, q.y}, pl[2] = {q.z, q.w};
        d0 = 8 * cr, d1 = d0 + 8;
        float w0[2], w1[2];
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {  // (the first half = rank 0's)
          float M, L;
          if (cr == 0) half_merge(m[hr], l[hr], pm[hr], pl[hr], M, L, w0[hr], w1[hr]);
          else half_merge(pm[hr], pl[hr], m[hr], l[hr], M, L, w0[hr], w1[hr]);
          m[hr] = M, l[hr] = L;
        }
        auto merge = [&](auto D) {
          constexpr int d = decltype(D)::value;  // 0: rank 0 (its o the first half's), 8: rank 1
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float4 po = __ldcg(rx + 256 * k);
            const float pe[4] = {po.x, po.y, po.z, po.w};
#pragma unroll
            for (int e = 0; e < 4; ++e)
              O[d + k][e] = d == 0 ? half_o(O[d + k][e], w0[e >> 1], pe[e], w1[e >> 1])
                                   : half_o(pe[e], w0[e >> 1], O[d + k][e], w1[e >> 1]);
          }
        };
        if (cr == 0) merge(std::integral_constant<int, 0>{});
        else merge(std::integral_constant<int, 8>{});
        ++jx;
      }
    }

    // ---- out: this chunk's partials (core_k's decode-kind out step; the cluster form's halves: rank cr's dims, rank
    // 0 the (m, l)) ----
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const bool v = hr ? vB : vA;
      if (!v) continue;
      const int row = hr ? rowB : rowA, srow = r0 + row / kG, qh = g * kG + row % kG;
      const int cw = TREE ? clo + c - wclo : c;  // (TREE: the warp's chain's chunk index; only its chunks)
      if (TREE && (cw < 0 || cw >= wnch)) continue;
      const long idx = ((long)cw * R.M + srow) * kQH + qh;
      float* op = A.po + idx * kHd;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt)
        if (dt >= d0 && dt < d1)
          *reinterpret_cast<float2*>(op + 8 * dt + 2 * t4) = make_float2(O[dt][2 * hr], O[dt][2 * hr + 1]);
      if (t4 == 0 && (CL == 1 || !xch || cr == 0))
        *reinterpret_cast<float2*>(A.pml + idx * 2) = make_float2(m[hr], l[hr]);
    }
    __syncthreads();  // the next item's loads and conversions reuse the stages and buffers
  }
}

// CL 2: the cluster form (grid even — clusters of 2 CTAs; PDL as p380::launch)
template <class Pol, int KF, bool PDL, int NS = 1, int CL = 1>
void launch(const typename Pol::Args& a, int grid, cudaStream_t s) {
  constexpr int smem = Smem<KF, NS>::bytes;
  static_assert(smem <= kSmemBlock, "48 / 96 KiB a CTA (NVFP4 42 / 84 KiB)");
  auto k = dturns_k<Pol, KF, PDL, NS, CL>;
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set = true;
  }
  if constexpr (CL == 2) {
    if (grid & 1) qlog::fail("gqa", "the decode turns kernel's cluster form: an even grid (%d)", grid);
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{dim3(grid), dim3(NW * 32), size_t(smem), s, at, PDL ? 2u : 1u};
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, a));
  } else if constexpr (PDL) {
    p380::launch(k, dim3(grid), dim3(NW * 32), smem, s, a);
  } else {
    k<<<grid, NW * 32, smem, s>>>(a);
  }
  CUDA_CHECK(cudaGetLastError());
}

// the cluster form's clusters of 2 that can be resident at once (cudaOccupancyMaxActiveClusters; tests)
template <class Pol, int KF, int NS>
int max_clusters() {
  constexpr int smem = Smem<KF, NS>::bytes;
  auto k = dturns_k<Pol, KF, false, NS, 2>;
  CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg{dim3(2 * num_sms()), dim3(NW * 32), size_t(smem), nullptr, at, 1};
  int n = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, k, &cfg));
  return n;
}

}  // namespace dtn
}  // namespace gqa
}  // namespace PLUS_NS
