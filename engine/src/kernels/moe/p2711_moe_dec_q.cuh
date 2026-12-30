// p2711_moe_dec_q.cuh — P2711 moe_dec_q on DSV41 (included by moe.cu inside its anonymous namespace, after the decode
// kernels): the decode-kind experts (dec, kTMin ≤ T ≤ kTMax: 8 … 48 rows) as one persistent launch instead of k_rot + k_up_dec +
// k_dn_dec, the work cut into warp-sized units pulled from one integer counter. HY4's P2711 (HY4.1-Flash-TP2 branch HY4:
// kernels/moe/p410_moe_dec_q.cuh) in this engine's form: the plan stays k_plan_dec (the router's top-K is inside it, so no unit can
// run under it), the combine stays k_comb (moe_combine adds the shared expert there), every expert its own width (a
// unit's body is with_k2's, warp-uniform), Grp pairs of column tiles.
//   k_dq   persistent warps (2 CTAs an SM), units in this order:
//          rotation (member m, matrix, half of the 40 blocks of 128) = k_rot's rot4 → xh row m; ticket rc[mat][m]
//          up (item j, Grp pair np, matrix) = an up_dec warp's chain (the same chain_dec call: 320 k tiles), after its
//            rows' rotations of that matrix; fp32 sums → sgu[mat][m][ni]; the 8th unit of an (item, 128-column block)
//            (integer ticket after a fence) runs up_finish on them → xd (the base epilogue's code and inputs)
//          down (item j, Grp pair np of the 160) = a dn_dec warp's chain (ni/16 k tiles), after the item's ni/128 up
//            blocks (its weight lines prefetched into L2 meanwhile); fp32 sums → sdn[m][5120]; the 4th unit of an
//            (item, 128-column block) runs dn_finish → dq (by pair)
// Units of a 128-column block finish in any order: no wave quantization at the end of three kernels (the down units
// fill the up tail, the last ones are short). Same chains (same A / B fragments, k ascending from 0), the fp32 sums
// through memory unchanged, the same epilogue code: same bits. Scheduling is dynamic, arithmetic is not (integer
// tickets, no float atomics). Every counter is 0 between calls (each reset by its last user; q / exits by the last warp
// out); none is touched before griddepcontrol.wait (the previous call ended before this one's plan did).
// Progress: a warp takes its next unit at the start of the current one; a unit waits only on lower-numbered units, so
// the lowest unfinished unit is always some warp's current unit — no deadlock whatever the residency.
#pragma once

namespace p2711 {

using moe_common::ld_acquire;
using moe_common::take;
using moe_common::ticket;

constexpr int kThreads = 256, kMinB = 2;
// the decode-kind calls of kTMin ≤ T ≤ kTMax rows take the queue (test_moe --q, TP rank 0, layer 10 real routing, experts
// µs off → on, 12-17 B): M 2 / 3 / 4 / 6 283.3 → 290.9 / 362.0 → 367.4 / 416.7 → 419.2 / 516.5 → 509.9 (c1 widths: no
// gain — the base is 1.09–1.16× its byte floor there), M 8 / 12 / 24 / 48 731.2 → 693.9 / 978.7 → 929.2 / 1722.4 →
// 1664.4 / 2803.3 → 2786.9, M 96 4336.4 → 4424.1 (slower: the base's grids are full)
constexpr int kTMin = 8, kTMax = 48;
constexpr int kNbD = H / 128;  // 40 down 128-column blocks
constexpr int kRH = H / 128 / 2;  // 20 rotation blocks a unit (half a matrix)

// counters (uint32, 0 between calls): q, exits, it[items], gu[items][ni/128], dn[items][40], rc[2][P], cc[rows][40]
struct Ctr {
  uint32_t* q;
  uint32_t* exits;
  uint32_t* it;  // the item's up blocks done (xd complete at nbu), then its down blocks (→ 0 at nbu + 40)
  uint32_t* gu;  // (item, up block) units done (8 → 0)
  uint32_t* dn;  // (item, down block) units done (4 → 0)
  uint32_t* rc;  // [2][pq] (matrix, member) rotation units done (2, P4941: 4; → 0 with the item's last up block)
  uint32_t* cc;  // P4944: [kTMax][40] (row, down block) of the row's local pairs done (→ 0 by the one that combines)
};
inline size_t ctr_words(int items, int nbu, int pq) {
  return 2 + size_t(items) * (1 + nbu + kNbD) + 2 * size_t(pq) + size_t(kTMax) * kNbD;
}
inline Ctr ctr_at(uint32_t* b, int items, int nbu, int pq) {
  Ctr c;
  c.q = b, c.exits = b + 1, c.it = b + 2, c.gu = c.it + items, c.dn = c.gu + size_t(items) * nbu;
  c.rc = c.dn + size_t(items) * kNbD;
  c.cc = c.rc + 2 * size_t(pq);
  return c;
}

// P4944 moe_q_comb: moe_combine's work inside the queue (out null: off) — its operands as moe_combine's
struct Comb {
  const int* ids;   // [T][K] global expert ids (slot order)
  const void* add;  // [T][lda] fp32 / bf16 or null
  void* out;        // [T][ldo] fp32 / bf16
  long lda, ldo;
  int add_f32, out_f32, ep;  // ep: EP split (a row may have no local pair: an empty-row unit writes it)
  int e0, ne;                // this rank's experts (global ids [e0, e0 + ne))
};
struct Args {
  ExpArgs a;  // the base's views (W, K, items / info / members / lid / wts after the wait, xh, xd, dq, raw probes)
  const bf16* y;
  float* sgu;  // [2][pq][ni] up fp32 sums by member
  float* sdn;  // [pq][5120] down fp32 sums by member
  Ctr c;
  int pq;      // the scratch's decode pairs (rows of sgu / sdn / rc)
  int T;       // rows of the call
  Comb cb;     // P4944 (cb.out null: off)
};

__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
// P4942: the down's weight prefetch kept in L2 while the evict_first stream passes
__device__ __forceinline__ void pf_l2_last(const void* p) {
  asm volatile("prefetch.global.L2::evict_last [%0];\n" ::"l"(p));
}
// the form flags of k_dq (template F): P4904 the transposed chain at ≤ 8 members, P4941 10-block rotation units with
// the loads first, P4942 evict_first weight loads, P4944 the combine inside (built with P4904's flag only)
constexpr int kT8 = 1, kRQ = 2, kEF = 4, kCB = 8;
__device__ __forceinline__ void ldcg4f(const float* p, float (&v)[4]) {
  const float4 f = moe_common::ldcg4(p);
  v[0] = f.x, v[1] = f.y, v[2] = f.z, v[3] = f.w;
}
// 4 bf16 through L2 → fp32 (exact)
__device__ __forceinline__ void ldcg4b(const bf16* p, float (&v)[4]) {
  const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}
// P4944: out row t, columns c … c + 3 (lane's 4 of a 128-column block) = k_comb's: acc = 0, + fp32(dq) of the row's
// local pairs in expert-id order (k_comb's insertion sort on the ids), + add; fp32 or bf16
__device__ __forceinline__ void comb_cols(const Args& A, int t, int c) {
  const ExpArgs& a = A.a;
  const Comb& cb = A.cb;
  constexpr int kNo = 0x7fffffff;
  int ek[8], n = 0;  // the row's slots' expert ids (another rank's / past K: kNo); every index constant: registers
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int e = k < a.K ? cb.ids[t * a.K + k] : kNo;
    ek[k] = e >= cb.e0 && e < cb.e0 + cb.ne ? e : kNo;
    n += ek[k] != kNo;
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int r = 0; r < 8; ++r) {  // the local pairs in ascending expert id (the ids of a row differ): k_comb's order
    if (r >= n) break;
    int p = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int below = 0;
#pragma unroll
      for (int q = 0; q < 8; ++q) below += ek[q] < ek[k];
      if (ek[k] != kNo && below == r) p = t * a.K + k;
    }
    float d[4];
    ldcg4b(a.dq + size_t(p) * H + c, d);
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[q] = __fadd_rn(acc[q], d[q]);
  }
  if (cb.add) {
    float v[4];
    if (cb.add_f32) load4(static_cast<const float*>(cb.add) + size_t(t) * cb.lda + c, v);
    else load4(static_cast<const bf16*>(cb.add) + size_t(t) * cb.lda + c, v);
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[q] = __fadd_rn(acc[q], v[q]);
  }
  if (cb.out_f32) {
    st4(static_cast<float*>(cb.out) + size_t(t) * cb.ldo + c, acc);
  } else {
    const __nv_bfloat162 a0 = __floats2bfloat162_rn(acc[0], acc[1]), a1 = __floats2bfloat162_rn(acc[2], acc[3]);
    *reinterpret_cast<uint2*>(static_cast<bf16*>(cb.out) + size_t(t) * cb.ldo + c) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1));
  }
}
// the row's pairs on this rank (TP: all K)
__device__ __forceinline__ int row_local(const Args& A, int t) {
  if (!A.cb.ep) return A.a.K;
  int n = 0;
  for (int k = 0; k < A.a.K; ++k) n += A.a.lid[t * A.a.K + k] >= 0;
  return n;
}
// all lanes' conditions true (relaxed-acquire polls), then a fence: the writers' stores (fenced before their ticket)
// are read after it
template <class F>
__device__ __forceinline__ void wait_all(F ok, int ns) {
  while (!__all_sync(0xffffffffu, ok())) __nanosleep(ns);
  __threadfence();
}

// P4904: a transposed chain's sums (column c0 + 16 n + g | + 8 of rows 2t, 2t + 1 of the item) into the sums by member
__device__ __forceinline__ void t8_store(float* S, int ld, int4 it, int c0, int g, int t, const float (&acc)[2][4]) {
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int r = 2 * t + q;
      if (r < it.z) {
        float* o = S + size_t(it.y + r) * ld + c0 + 16 * n + g;
        o[0] = acc[n][q], o[8] = acc[n][2 + q];
      }
    }
}

// P4941: rotation unit of 10 blocks — member m, matrix mat, blocks 10 q … 10 q + 9 — every block's y / suh loads first,
// then rot4's arithmetic on each (k_rot_ld's form: the same values a block)
__device__ __forceinline__ void rot_unit10(const Args& A, int m, int mat, int q, int lane) {
  const ExpArgs& a = A.a;
  const int p = a.members[m], t = p / a.K, le = a.lid[p];
  const bf16* yr = A.y + size_t(t) * H;
  half* o = a.xh + size_t(m) * 2 * H + mat * H;
  const half* su = (mat ? a.W.suh3 : a.W.suh1) + size_t(le) * H;
  constexpr int NB = H / 128 / 4;
  float v[NB][4], sv[NB][4];
#pragma unroll
  for (int i = 0; i < NB; ++i) {
    const int blk = q * NB + i;
    load4(yr + blk * 128 + 4 * lane, v[i]);
    load4(su + blk * 128 + 4 * lane, sv[i]);
  }
#pragma unroll
  for (int i = 0; i < NB; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[i][j] = __fmul_rn(v[i][j], sv[i][j]);
    fwht128(v[i], lane);
    *reinterpret_cast<uint2*>(o + (q * NB + i) * 128 + 4 * lane) = pack_h4(v[i]);
  }
  ticket(A.c.rc + size_t(mat) * A.pq + m, lane);
}
// rotation unit: member m, matrix mat, blocks kRH h … kRH h + kRH − 1 (k_rot's rot4 each, m0 = 0)
__device__ __forceinline__ void rot_unit(const Args& A, int m, int mat, int h, int lane) {
  const ExpArgs& a = A.a;
  const int p = a.members[m], t = p / a.K, le = a.lid[p];
  const bf16* yr = A.y + size_t(t) * H;
  half* o = a.xh + size_t(m) * 2 * H + mat * H;
  const half* su = (mat ? a.W.suh3 : a.W.suh1) + size_t(le) * H;
#pragma unroll 4
  for (int i = 0; i < kRH; ++i) {
    const int blk = h * kRH + i;
    *reinterpret_cast<uint2*>(o + blk * 128 + 4 * lane) = rot4(yr + blk * 128, su + blk * 128, lane);
  }
  ticket(A.c.rc + size_t(mat) * A.pq + m, lane);
}

// up unit: item j, Grp pair np (column tiles 2 np, 2 np + 1), matrix mat — up_dec's warp (mat, np % 4) of block np / 4
template <int K2, int NI, int F>
__device__ __forceinline__ void up_unit(const Args& A, int j, int4 it, int np, int mat, int lane) {
  constexpr bool T8 = F & kT8, EF = F & kEF;
  constexpr uint32_t kRot = (F & kRQ) ? 4u : 2u;  // rotation units a (matrix, member)
  using GG = G<K2>;
  constexpr int NG = H / 16 / GG::KT, NP = NI / 32, NBU = NI / 128;
  constexpr size_t kQ = moe_q_words(NI, K2), kStride = size_t(NP) * GG::kGW;
  const ExpArgs& a = A.a;
  const int le = it.x, g = lane >> 2, t = lane & 3;
  const uint32_t* wg = a.W.gu + a.W.eu[le].x + size_t(mat) * kQ + size_t(np) * GG::kGW;
  const uint64_t pol = EF ? pol_first() : 0;
  uint4 wn[8 / GG::KT];
#pragma unroll
  for (int d = 0; d < 8 / GG::KT; ++d) wn[d] = wload<K2, EF>(wg + size_t(d) * kStride, lane, pol);  // no wait needed
  const int m0 = g < it.z ? it.y + g : -1, m1 = g + 8 < it.z ? it.y + g + 8 : -1;
  const uint32_t* rc = A.c.rc + size_t(mat) * A.pq + it.y;
  wait_all([&] { return lane >= it.z || ld_acquire(rc + lane) >= kRot; }, 200);  // the rows' rotations of this matrix
  float* S = A.sgu + size_t(mat) * A.pq * NI;
  if (T8 && it.z <= 8) {  // P4904: the transposed chain (moe.cu chain_dec_t8; rows 2t, 2t + 1 × columns g, g + 8)
    float acc[2][4] = {};
    chain_dec_t8<K2, NG, EF>(wg, kStride, a.xh + size_t(max(m0, 0)) * 2 * H + mat * H + 2 * t, m0 >= 0, lane, acc, wn,
                             pol);
    t8_store(S, NI, it, np * 32, g, t, acc);
  } else {
    float acc[2][2][4] = {};
    chain_dec<K2, NG, 0, EF>(wg, kStride, a.xh + size_t(max(m0, 0)) * 2 * H + mat * H + 2 * t,
                             a.xh + size_t(max(m1, 0)) * 2 * H + mat * H + 2 * t, m0 >= 0, m1 >= 0, lane, acc, wn, pol);
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = np * 32 + n * 16 + h * 8 + 2 * t;
        if (m0 >= 0) *reinterpret_cast<float2*>(S + size_t(m0) * NI + c) = make_float2(acc[n][h][0], acc[n][h][1]);
        if (m1 >= 0) *reinterpret_cast<float2*>(S + size_t(m1) * NI + c) = make_float2(acc[n][h][2], acc[n][h][3]);
      }
  }
  const int b = np >> 2;
  uint32_t* gc = A.c.gu + size_t(j) * NBU + b;
  if (ticket(gc, lane) != 8u - 1u) return;
  __threadfence();  // the block's last unit: up_dec's epilogue on the stored sums → xd
  if (lane == 0) *gc = 0u;
  const int col = b * 128;
  for (int r = 0; r < it.z; ++r) {
    const int m = it.y + r;
    float vg[4], vu[4];
    ldcg4f(A.sgu + size_t(m) * NI + col + 4 * lane, vg);
    ldcg4f(A.sgu + (size_t(A.pq) + m) * NI + col + 4 * lane, vu);
    if (a.raw_up) {
      st4(a.raw_up + (size_t(m) * 2 + 0) * NI + col + 4 * lane, vg);
      st4(a.raw_up + (size_t(m) * 2 + 1) * NI + col + 4 * lane, vu);
    }
    up_finish(vg, vu, lane, a.W.svh1 + size_t(le) * NI + col, a.W.svh3 + size_t(le) * NI + col,
              a.W.suh2 + size_t(le) * NI + col, a.wts[a.members[m]], a.xd + size_t(m) * NI + col);
  }
  if (ticket(A.c.it + j, lane) != uint32_t(NBU) - 1u) return;
  // the item's last up block: every up unit of it is past its rotation wait
  for (int r = lane; r < it.z; r += 32) A.c.rc[it.y + r] = 0u, A.c.rc[size_t(A.pq) + it.y + r] = 0u;
}

// down unit: item j, Grp pair np of the 160 (column tiles 2 np, 2 np + 1) — dn_dec's warp np % 8 of block np / 8
template <int K2, int NI, int F>
__device__ __forceinline__ void dn_unit(const Args& A, int j, int4 it, int np, int lane) {
  constexpr bool T8 = F & kT8, EF = F & kEF;
  using GG = G<K2>;
  constexpr int NG = NI / 16 / GG::KT, NP = H / 32, NBU = NI / 128;
  constexpr size_t kStride = size_t(NP) * GG::kGW;
  const ExpArgs& a = A.a;
  const int le = it.x, g = lane >> 2, t = lane & 3;
  const uint32_t* wg = a.W.d + a.W.ed[le].x + size_t(np) * GG::kGW;
  const uint64_t pol = EF ? pol_first() : 0;
  uint4 wn[8 / GG::KT];
#pragma unroll
  for (int d = 0; d < 8 / GG::KT; ++d) wn[d] = wload<K2, EF>(wg + size_t(d) * kStride, lane, pol);
  const int m0 = g < it.z ? it.y + g : -1, m1 = g + 8 < it.z ? it.y + g + 8 : -1;
  const uint32_t* ic = A.c.it + j;
  if (ld_acquire(ic) < uint32_t(NBU)) {  // the item's xd not complete yet: the unit's later weight lines into L2
    constexpr int kL = GG::kGW / 32;     // 128-byte lines a group
    for (int q = lane; q < (NG - 8 / GG::KT) * kL; q += 32) {
      const uint32_t* ln = wg + size_t(8 / GG::KT + q / kL) * kStride + (q % kL) * 32;
      if constexpr (EF) pf_l2_last(ln);
      else pf_l2(ln);
    }
  }
  wait_all([&] { return ld_acquire(ic) >= uint32_t(NBU); }, 500);
  if (T8 && it.z <= 8) {  // P4904 (as up_unit's)
    float acc[2][4] = {};
    chain_dec_t8<K2, NG, EF>(wg, kStride, a.xd + size_t(max(m0, 0)) * NI + 2 * t, m0 >= 0, lane, acc, wn, pol);
    t8_store(A.sdn, H, it, np * 32, g, t, acc);
  } else {
    float acc[2][2][4] = {};
    chain_dec<K2, NG, 0, EF>(wg, kStride, a.xd + size_t(max(m0, 0)) * NI + 2 * t,
                             a.xd + size_t(max(m1, 0)) * NI + 2 * t, m0 >= 0, m1 >= 0, lane, acc, wn, pol);
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = np * 32 + n * 16 + h * 8 + 2 * t;
        if (m0 >= 0) *reinterpret_cast<float2*>(A.sdn + size_t(m0) * H + c) = make_float2(acc[n][h][0], acc[n][h][1]);
        if (m1 >= 0) *reinterpret_cast<float2*>(A.sdn + size_t(m1) * H + c) = make_float2(acc[n][h][2], acc[n][h][3]);
      }
  }
  const int b = np >> 2;
  uint32_t* dc = A.c.dn + size_t(j) * kNbD + b;
  if (ticket(dc, lane) != 4u - 1u) return;
  __threadfence();  // the block's last unit: dn_finish on the stored sums → dq
  if (lane == 0) *dc = 0u;
  const int col = b * 128;
  for (int r = 0; r < it.z; ++r) {
    const int m = it.y + r;
    float v[4];
    ldcg4f(A.sdn + size_t(m) * H + col + 4 * lane, v);
    if (a.raw_dn) st4(a.raw_dn + size_t(m) * H + col + 4 * lane, v);
    dn_finish(v, lane, a.W.svh2 + size_t(le) * H + col, a.dq + size_t(a.members[m]) * H + col);
  }
  if constexpr ((F & kCB) != 0) {
    // P4944: the item ticket's fence orders every lane's dq stores of the block before the rows' counts (lane r: the
    // item's row r — distinct rows: one expert a row once), posted without waiting; a combine unit at the queue's end
    // waits for its (row, block) count (moe2-r2-u1 / u3: the combine here — one ticket a row, then lane tickets — held
    // the finisher's next unit, already taken: M 24 +36.9 / +47.9 µs)
    __threadfence();
    __syncwarp();
    if (lane < it.z) atomicAdd(A.c.cc + size_t(a.members[it.y + lane] / a.K) * kNbD + b, 1u);
    uint32_t old = 0;
    if (lane == 0) old = atomicAdd(A.c.it + j, 1u);
    if (__shfl_sync(0xffffffffu, old, 0) == uint32_t(NBU + kNbD) - 1u && lane == 0) A.c.it[j] = 0u;
  } else {
    // the item's last down block: its counter back to 0 (every down unit of it is past its wait)
    if (ticket(A.c.it + j, lane) == uint32_t(NBU + kNbD) - 1u && lane == 0) A.c.it[j] = 0u;
  }
}

template <int NI, int F = 0>
__global__ void __launch_bounds__(kThreads, kMinB) k_dq(const Args A) {
  constexpr unsigned kU = 2 * (NI / 32), kD = H / 32;  // up / down units an item
  constexpr unsigned kRU = (F & kRQ) ? 8u : 4u;        // rotation units a member (P4941: 4 a matrix)
  pdl_wait();  // the plan (and the previous call) done
  pdl_trigger();
  const int lane = threadIdx.x & 31;
  const ExpArgs& a = A.a;
  const unsigned nm = unsigned(a.info[2]), nit = unsigned(a.info[0]);
  // rotation [0, nr), up [nr, ngu), down [ngu, ndn), P4944: combine [ndn, n) — (block b, row t) = ndn + T b + t
  const unsigned nr = kRU * nm, ngu = nr + nit * kU, ndn = ngu + nit * kD;
  const unsigned n = ndn + ((F & kCB) != 0 ? unsigned(A.T) * kNbD : 0u);
  unsigned u = take(A.c.q, lane);
  while (u < n) {
    const unsigned nx = take(A.c.q, lane);
    if (u < nr) {
      if constexpr ((F & kRQ) != 0) rot_unit10(A, int(u >> 3), int((u >> 2) & 1u), int(u & 3u), lane);
      else rot_unit(A, int(u >> 2), int((u >> 1) & 1u), int(u & 1u), lane);
    } else if (u < ngu) {
      const unsigned j = (u - nr) / kU, r = (u - nr) % kU;
      const int4 it = a.items[j];
      with_k2(int(a.W.eu[it.x].y), [&](auto k) { up_unit<decltype(k)::value, NI, F>(A, int(j), it, int(r >> 1), int(r & 1u), lane); });
    } else if ((F & kCB) == 0 || u < ndn) {
      const unsigned j = (u - ngu) / kD, r = (u - ngu) % kD;
      const int4 it = a.items[j];
      with_k2(int(a.W.ed[it.x].y), [&](auto k) { dn_unit<decltype(k)::value, NI, F>(A, int(j), it, int(r), lane); });
    } else if constexpr ((F & kCB) != 0) {  // P4944: (block b, row t) once its local pairs' dq of the block are written
      const unsigned v = u - ndn;
      const int b = int(v / unsigned(A.T)), t = int(v % unsigned(A.T));
      const uint32_t need = uint32_t(row_local(A, t));  // (EP: 0 — the row's out = 0 + add, k_comb's)
      uint32_t* cc = A.c.cc + size_t(t) * kNbD + b;
      if (need) {
        wait_all([&] { return ld_acquire(cc) >= need; }, 200);  // (then a fence: the pairs' dq read after it)
        if (lane == 0) *cc = 0u;  // every pair of the row has counted this block
      }
      comb_cols(A, t, b * 128 + 4 * lane);
    }
    u = nx;
  }
  if (moe_common::leave(A.c.exits, gridDim.x * (kThreads / 32), lane) && lane == 0) {
    __threadfence();
    *A.c.q = 0u, *A.c.exits = 0u;
  }
}

template <int NI>
using DqK = void (*)(const Args);
template <int NI>
DqK<NI> k_dq_form(int f) {  // the form flags (kT8 | kRQ | kEF | kCB) → its instantiation (kCB only with kT8)
  switch (f & 15) {
    case 9: return k_dq<NI, 9>;
    case 11: return k_dq<NI, 11>;
    case 13: return k_dq<NI, 13>;
    case 15: return k_dq<NI, 15>;
    case 1: return k_dq<NI, 1>;
    case 2: return k_dq<NI, 2>;
    case 3: return k_dq<NI, 3>;
    case 4: return k_dq<NI, 4>;
    case 5: return k_dq<NI, 5>;
    case 6: return k_dq<NI, 6>;
    case 7: return k_dq<NI, 7>;
    default: return k_dq<NI, 0>;
  }
}

inline int sms() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
  }
  return n;
}

}  // namespace p2711
