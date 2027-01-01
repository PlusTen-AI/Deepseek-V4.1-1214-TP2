// score8h.cuh — P2127 idx_score_hs: the indexer's score pass for rules of 8 query heads (Mistral 5 Flash) with the
// heads taken one after another — k_score's ≤ 8-head arithmetic (score.cuh) a (row, entry), with 8 ROWS of one head as
// the MMA's n8 tile instead of the 8 heads of one row. Header only: the model's indexer .cu includes it after score.cuh
// (file scope, once a module) and launches k_score8h when it turns P2127 on — nothing else includes it, so no engine's
// output changes until one does.
//
// Why: k_score's ≤ 8-head branch puts the 8 heads on the n8 tile (B = the heads of one row), so a lane holds 2 heads of
// its entries and every score needs the quad's shuffle tree; each warp-row is 8 MMAs with ~90 other instructions (its
// q8 / w / T0 loads, the tree, okey / T0 test / ballot / atomic / appends): 2.2× its MMA floor (m5f-pfarc D knockouts:
// the MMAs + the tree with no per-row loads and no appends run at the floor). Here a lane holds the 8 heads of its
// (row, entry) pairs in registers: no shuffles in the sum, one atomic a row a warp as before, and the loads and the
// appends' work amortized over 64 MMAs a group of 8 rows.
//
// The same bits a (row, entry) as k_score (KO 0 / 8), by construction:
//   MMA     A = the entries' keys, exactly k_score's fragments (warp w: entries 32w … 32w + 31 of the CTA's 256, two tiles
//           of 16; ka / kb the same words); B column n = row j0 + n's query of head h (q8[row][h], the same 32 bytes a
//           lane that k_score loads for column n = head h of that row). So D[entry][n] is the same A row · B column over
//           the same 4 k-steps chained from 0 (m16n8k32 e4m3, fp32) as k_score's D[entry][h] of that row.
//   terms   e_h = __fmul_rn(w[row][h], fmaxf(d, 0.f)) — k_score's w·relu(d) (no contraction)
//   sum     T = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)) — k_score's pair sums P_t4 = e(2t4) + e(2t4 + 1) and
//           its quad tree (xor 1, then xor 2); IEEE adds commute, so only the grouping matters
//   score   v = (T + 0) · s_entry (k_score's finish), okey(v), key64 = okey << 32 | ~g
// Modes (k_score's): 0 fp32 scores at the local index (tests); 2 (okey, g) with okey ≥ T0[row]'s high word appended to
// the row's candidates — T0 = lo << 32 (P2126's k_t0p), so key64 ≥ T0 exactly; another low word would add that okey's
// ties (a superset, still every entry ≥ T0) — no skip: every local entry; the candidate SET is k_score's, the order is
// free (k_csel2 / k_rowfix8 read a set); 3 okeys at sample index i of the local entries st · i (P2126's pilot).
// Block = 256 entries × ≤ 64 rows of one sequence (k_score's row ranges and local counts; the grid's axes swapped: row
// tiles on x, so the CTAs resident at once spread their atomics over many rows' counters); a warp takes its rows in
// groups of 8 (from the first row that sees one of its entries), each group 8 heads × 8 MMAs, the next head's q8
// reloaded right behind this head's MMAs. Lane (g, t4): entries i0 + 16u + g + 8hf (u, hf ∈ {0, 1}) × rows j0 + 2t4 + p
// (p ∈ {0, 1}) — d[u][2hf + p]. Mode 2: a group's finish (the keeps, the rows' counts scanned over the 8 lanes of one t4,
// lane g = 7's atomic on each row's counter — one a row a warp, as k_score) runs under the next group's first MMAs, its
// stores three heads later (the last group's after the loop).
#pragma once

namespace PLUS_NS {
namespace idxsel {
namespace {

template <class R, int kMode>
__global__ void __launch_bounds__(256, 2) k_score8h(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                    const Seq* __restrict__ seqs, int B, int r0, int nrows, Keys c,
                                                    int st, float* __restrict__ L, uint32_t* __restrict__ Lk, int ldl,
                                                    const uint64_t* __restrict__ T0, int* __restrict__ cnt,
                                                    uint32_t* __restrict__ ck, int* __restrict__ cg, long cand_ld) {
  constexpr int kH = heads_of<R>();
  static_assert(kH == 8, "8 query heads: one head's 8 rows fill the n8 tile");
  static_assert(kMode == 0 || kMode == 2 || kMode == 3, "k_score's modes 0 / 2 / 3");
  __shared__ int sul[kCR];
  // grid (rtiles + B, entry chunks): k_score's two axes swapped, so the CTAs resident at once spread over the row tiles
  // (the rows' counters) instead of all sharing one tile's 64 (one counter's atomics queue at L2)
  const int bx = blockIdx.y;
  int t = blockIdx.x, si = -1, tr0 = 0, tn = 0;  // k_score's row tile
  for (int i = 0; i < B; i++) {
    const int a = max(seqs[i].row0, r0), b = min(seqs[i].row0 + seqs[i].n, r0 + nrows);
    const int nt = b > a ? (b - a + kCR - 1) / kCR : 0;
    if (t < nt) {
      si = i, tr0 = a + kCR * t, tn = min(kCR, b - tr0);
      break;
    }
    t -= nt;
  }
  if (si < 0) return;
  const Seq q = seqs[si];
  const int ulmax = row_local<R>(q.pos0 + tr0 + tn - 1 - q.row0, c.rank, c.nrank);
  auto bound = [&](int ul) { return kMode == 3 ? (ul + st - 1) / st : ul; };
  auto map = [&](int i) { return kMode == 3 ? i * st : i; };
  const int imax = bound(ulmax);
  if (bx * kCG >= imax) return;
  if (threadIdx.x < tn) {
    const int ul = row_local<R>(q.pos0 + tr0 + int(threadIdx.x) - q.row0, c.rank, c.nrank);
    sul[threadIdx.x] = bound(ul);
  }
  __syncthreads();
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int i0 = bx * kCG + 32 * w;
  if (i0 >= imax) return;
  const uint8_t* base = c.keys + (size_t)q.slot * c.slot_blocks * kKeyBlock;
  uint32_t ka[2][8], kb[2][8];  // k_score's A fragments
  float sc[2][2];               // scale of entry i0 + 16u + g + 8hf
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int ia = i0 + 16 * u + g, ib = ia + 8;
    const int la = map(ia), lb = map(ib);
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, v3 = v0;
    float sa = 0.f, sb = 0.f;
    if (ia < imax) {
      const uint8_t* pg = base + (size_t)(la >> 6) * kKeyBlock;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (la & 63) * kKeyBytes + 32 * t4);
      v0 = __ldg(p), v1 = __ldg(p + 1);
      sa = reinterpret_cast<const float*>(pg + kBlkEnt * kKeyBytes)[la & 63];
    }
    if (ib < imax) {
      const uint8_t* pg = base + (size_t)(lb >> 6) * kKeyBlock;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (lb & 63) * kKeyBytes + 32 * t4);
      v2 = __ldg(p), v3 = __ldg(p + 1);
      sb = reinterpret_cast<const float*>(pg + kBlkEnt * kKeyBytes)[lb & 63];
    }
    ka[u][0] = v0.x, ka[u][1] = v0.y, ka[u][2] = v0.z, ka[u][3] = v0.w;
    ka[u][4] = v1.x, ka[u][5] = v1.y, ka[u][6] = v1.z, ka[u][7] = v1.w;
    kb[u][0] = v2.x, kb[u][1] = v2.y, kb[u][2] = v2.z, kb[u][3] = v2.w;
    kb[u][4] = v3.x, kb[u][5] = v3.y, kb[u][6] = v3.z, kb[u][7] = v3.w;
    sc[u][0] = sa, sc[u][1] = sb;
  }
  int rs = 0;  // rows ascend in bound: skip those that see none of the warp's entries
  while (rs < tn && sul[rs] <= i0) rs++;
  if (rs >= tn) return;

  // B of head h for the group at row j0: lane g's column = row j0 + g (clamped into the tile: columns past it are
  // never finished)
  auto ldq = [&](int j0, int h, uint4 (&x)[2]) {
    const int rq = tr0 + min(j0 + g, tn - 1);
    const uint4* p = reinterpret_cast<const uint4*>(q8 + ((size_t)rq * kH + h) * kKeyDim + 32 * t4);
    x[0] = __ldg(p), x[1] = __ldg(p + 1);
  };
  // the token of entry i0 + 16u + g + 8hf (k_score's gown; recomputed where used: fewer live registers)
  auto tok = [&](int u, int hf) { return global<R>(map(i0 + 16 * u + g + 8 * hf), c.rank, c.nrank); };
  // k_score's mma1: D[entry][n] over the 4 k-steps from 0
  auto mmah = [&](const uint4 (&x)[2], float (&d)[2][4]) {
    const uint32_t b[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int k = 0; k < 4; k++) d[u][k] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
      for (int u = 0; u < 2; u++)
        mma_e4m3(d[u], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b[2 * kk], b[2 * kk + 1]);
  };
  const unsigned lt4 = 4u * 7u + unsigned(t4);  // lane g = 7 of this t4: the rows' counters
  // mode 2: the previous group's appends (their places asked for at its end): keep bits (4u + q), okeys, the
  // exclusive counts (p 0 low half, p 1 high half), the two rows' answers (lane g = 7) and row offsets
  bool pend = false, pfin = false;
  unsigned pkm = 0, pex = 0;
  int pb0 = 0, pb1 = 0, pj0 = 0;
  uint32_t pkv[2][4];
  float pT[2][4];  // mode 2: the previous group's sums T, finished under this group's first MMAs
  // the lane's row p of the group at j0 (clamped into the tile)
  auto lrow = [&](int j0, int p) { return tr0 + min(j0 + 2 * t4 + p, tn - 1); };
  auto flush = [&]() {  // (warp-uniform: pend)
    const int b0 = __shfl_sync(kFull, pb0, lt4) + int(pex & 0xffffu);
    const int b1 = __shfl_sync(kFull, pb1, lt4) + int(pex >> 16);
    if (pkm) {
      int p0 = b0, p1 = b1;
      const size_t rw0 = (size_t)(lrow(pj0, 0) - r0) * cand_ld, rw1 = (size_t)(lrow(pj0, 1) - r0) * cand_ld;
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int qq = 0; qq < 4; qq++)
          if (pkm >> (4 * u + qq) & 1) {
            const size_t o = (qq & 1) ? rw1 + p1++ : rw0 + p0++;
            ck[o] = pkv[u][qq], cg[o] = tok(u, qq >> 1);
          }
    }
    pend = false;
  };

  // B: this head's q8 fragments, reloaded for the next head right behind this head's MMAs (they read it at issue); the
  // lane's rows' head weights w[row][h] (p 0, 1), the next head's behind this head's terms
  // mode 2's finish of the group at fj0 from its sums T: the lane's 8 (row, entry) keeps (k_score's v = (T + 0) · s,
  // okey, key64 ≥ T0[row]), the rows' counts scanned over the 8 lanes of this t4 (lanes 4g + t4, inclusive in g),
  // lane g = 7 asks the rows' counters — the places used by flush (pend)
  auto finish2 = [&](int fj0, const float (&T)[2][4]) {  // (warp-uniform)
    const int ua = fj0 + 2 * t4, ub = ua + 1;  // the rows themselves (≥ tn: nothing)
    const int la_ = ua < tn ? sul[ua] : 0, lb_ = ub < tn ? sul[ub] : 0;
    const int ra = lrow(fj0, 0) - r0, rb = lrow(fj0, 1) - r0;  // the pass's rows (clamped: no keeps past the tile)
    // T0's high word: okey ≥ it ⟺ key64 ≥ T0 when T0's low word is 0 (P2126's k_t0p writes lo << 32 — the same set
    // as k_score's test); with another low word a superset by the ties at that okey (still every entry ≥ T0: the
    // exact selections after take a set ⊇ the top K)
    const uint32_t ta = reinterpret_cast<const uint32_t*>(T0 + ra)[1], tb = reinterpret_cast<const uint32_t*>(T0 + rb)[1];
    unsigned km = 0;
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int qq = 0; qq < 4; qq++) {
        const int e = i0 + 16 * u + g + 8 * (qq >> 1);
        const float v = __fmul_rn(__fadd_rn(T[u][qq], 0.f), sc[u][qq >> 1]);
        const uint32_t kv = okey(v);
        const bool keep = (qq & 1) ? e < lb_ && kv >= tb : e < la_ && kv >= ta;
        km |= keep ? 1u << (4 * u + qq) : 0u;
        pkv[u][qq] = kv;
      }
    const unsigned cc = unsigned(__popc(km & 0x55u)) | unsigned(__popc(km & 0xaau)) << 16;
    unsigned x = cc, y;
    y = __shfl_up_sync(kFull, x, 4);
    if (g >= 1) x += y;
    y = __shfl_up_sync(kFull, x, 8);
    if (g >= 2) x += y;
    y = __shfl_up_sync(kFull, x, 16);
    if (g >= 4) x += y;
    pex = x - cc, pkm = km, pj0 = fj0;
    if (g == 7) {  // x = the rows' totals
      if (x & 0xffffu) pb0 = atomicAdd(cnt + ra, int(x & 0xffffu));
      if (x >> 16) pb1 = atomicAdd(cnt + rb, int(x >> 16));
    }
    pend = true, pfin = false;
  };

  uint4 xb[2];
  ldq(rs & ~7, 0, xb);
  float w0 = __ldg(wq + (size_t)lrow(rs & ~7, 0) * kH), w1 = __ldg(wq + (size_t)lrow(rs & ~7, 1) * kH);
  for (int j0 = rs & ~7; j0 < tn; j0 += 8) {
    const bool more = j0 + 8 < tn;  // (warp-uniform)
    float A[2][4], Bp[2][4], C[2][4], d[2][4];
#pragma unroll
    for (int h = 0; h < 8; h++) {
      mmah(xb, d);
      if (h < 7) ldq(j0, h + 1, xb);
      else if (more) ldq(j0 + 8, 0, xb);
      if (kMode == 2 && h == 0 && pfin) finish2(pj0, pT);  // (the previous group's, under these MMAs)
      if (kMode == 2 && h == 3 && pend) flush();
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int qq = 0; qq < 4; qq++) {
          const float e = __fmul_rn((qq & 1) ? w1 : w0, fmaxf(d[u][qq], 0.f));
          if (h == 0) A[u][qq] = e;
          else if (h == 1) A[u][qq] = __fadd_rn(A[u][qq], e);                                  // e0 + e1
          else if (h == 2) C[u][qq] = e;
          else if (h == 3) A[u][qq] = __fadd_rn(A[u][qq], __fadd_rn(C[u][qq], e));             // + (e2 + e3)
          else if (h == 4) Bp[u][qq] = e;
          else if (h == 5) Bp[u][qq] = __fadd_rn(Bp[u][qq], e);                                // e4 + e5
          else if (h == 6) C[u][qq] = e;
          else A[u][qq] = __fadd_rn(A[u][qq], __fadd_rn(Bp[u][qq], __fadd_rn(C[u][qq], e)));  // T
        }
      if (h < 7) {
        w0 = __ldg(wq + (size_t)lrow(j0, 0) * kH + h + 1), w1 = __ldg(wq + (size_t)lrow(j0, 1) * kH + h + 1);
      } else if (more) {
        w0 = __ldg(wq + (size_t)lrow(j0 + 8, 0) * kH), w1 = __ldg(wq + (size_t)lrow(j0 + 8, 1) * kH);
      }
    }
    // finish: the lane's 8 (row, entry) pairs — k_score's v = (T + 0) · s (mode 2: under the next group's first MMAs)
    const int ua = j0 + 2 * t4, ub = ua + 1;  // the rows themselves (≥ tn: nothing)
    if constexpr (kMode == 2) {
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int qq = 0; qq < 4; qq++) pT[u][qq] = A[u][qq];
      pj0 = j0, pfin = true;
    } else {
      const int la_ = ua < tn ? sul[ua] : 0, lb_ = ub < tn ? sul[ub] : 0;
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int qq = 0; qq < 4; qq++) {
          const int e = i0 + 16 * u + g + 8 * (qq >> 1);
          const float v = __fmul_rn(__fadd_rn(A[u][qq], 0.f), sc[u][qq >> 1]);
          const int r = tr0 + ((qq & 1) ? ub : ua);
          if (e < ((qq & 1) ? lb_ : la_)) {
            if (kMode == 0) L[(size_t)(r - r0) * ldl + e] = v;
            else Lk[(size_t)(r - r0) * ldl + e] = okey(v);
          }
        }
    }
  }
  if (kMode == 2 && pend) flush();  // (a group before the last: its finish ran, its stores not yet)
  if (kMode == 2 && pfin) finish2(pj0, pT), flush();
}

}  // namespace
}  // namespace idxsel
}  // namespace PLUS_NS
