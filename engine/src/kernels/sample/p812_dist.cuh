// p812_dist.cuh — P812 dist_sample: spec_accept from each rank's vocabulary part (contract and conditions: sample.h
// "P812"). Included by sample.cu inside its anonymous namespace after p016_block_verify.cuh (uses Arg, upd, weight,
// temp_scale, mp_thr, scale, philox and p016's big integers, cls / big_take / form_gt, chain, row_setup / row_num /
// row_test).
//
// What spec_accept's result is made of, each a fold over the vocabulary that the full kernels already compute from
// exact partials of contiguous chunks: a row's maximum (the argmax order: NaN first, larger values, ties to the lower
// id — a total order), a row's kept-weight sum W' (u64, exact), a draft token's kept weight, a residual row's taken
// sums S_p / S_q (u64, exact; a token with r_v = 0 adds 0 to every F whichever side it lands on) and the index-order
// search of a draw (prefix sums, exact). Here a rank's part is one more chunk boundary — the ranks hold ascending id
// ranges — so each phase reduces this rank's part, the ranks' records are all-gathered in rank order, and every rank
// folds them alike. The per-sequence decisions run the full kernels' integer code itself (one thread, as k_accept's
// chain): the base tests, P016's pass 1 / chain / h_k test / rows whose test can pass, row_test, big_scale.
//   phase 0  k_dmax    per row (target rows, prob-draft q rows): the part's maximum                       → X0
//   phase 1  k_dsum    per row of a sampled sequence: m = X0 folded, the part's W' and the draft's kept w  → X1
//   phase 2  k_dplan   per sampled sequence: the base tests or P016's pass 1 + chain + h_k test → the rows
//                      whose residual sums decide (α, β of each: P016's row_setup; the base rule α = W'q, β = W'p)
//            k_dres    per such row: the part's taken sums S_p, S_q                                       → X2
//   phase 3  k_dpick0  per sequence: τ (P016's row tests in the full kernel's order), the draw — residual F form or
//                      a row's kept weights — its target t, owner rank and the earlier ranks' offset
//            k_dpick   the owner's index-order search in its part → the token (other ranks −1)           → X3
//   phase 4  k_dout    n_acc / next; greedy sequences straight from X0 (accept while d_i = argmax, as k_accept)
// Rows that P016 would never pass over are requested anyway when their test can pass (the full kernel's `need`, rows
// kr − 1 … 1, then row 0): one exchange for all of them instead of one a row — the results read are the same.
#pragma once

namespace p812 {

constexpr int kT = 1024, kNW = kT / 32;
constexpr int kReq = p016::kBvMax + 1;  // residual rows a sequence at most (P016: kr − 1 … 1, then 0; base: 1)
constexpr u64 kOne = 1ull << 44;        // a one-hot q row: weight 2^44 at its draft (e = 1), 0 elsewhere

struct R0 {  // a row's part maximum (i −1: none)
  float v;
  int i, pad0, pad1;
};
struct R1 {  // a row's part W' and its draft token's kept weight (0: not in this part)
  u64 W, wd;
};
struct R2 {  // a residual row's part taken sums
  u64 Sp, Sq;
};
struct R3 {  // the drawn token (−1: not this part's)
  int tok, pad0, pad1, pad2;
};
enum Kind : int { kGreedy = 0, kDense, kDraw, kBvS, kBaseS };
enum Pick : int { kNone = 0, kRow, kRes };
constexpr int kDone = 99;  // the last phase (n_acc, next)

struct Seq {  // one sampled sequence's state between phases 2 and 3 (device)
  int kind, nacc, kr, nreq, req[kReq];
  int pick, prow, owner, jsel;
  u64 t;           // kRow: the draw's t relative to the owner's part
  u64 offp, offq;  // kRes: the earlier ranks' taken sums
  p016::Flt f[kReq];
  p016::Big al[kReq], be[kReq], ts;  // α, β of each requested row; kRes: t*
  p016::Bv bv;
};

struct A {
  const float* p;
  long ldp;
  const float* const* q;
  int off, Vp, V, W, rank, B, M, ND, bv, fx;
  int r0s, lo;  // X0's rank stride (R0 entries: M + ND, mode T its whole block); the first row k_dmax / k_dsum take
  const int *ps, *qs, *dr;
  const float *temp, *minp, *qminp, *tp;
  const int* tk;
  const u64 *seed, *ctr;
  R0 *s0, *r0;
  R1 *s1, *r1;
  R2 *s2, *r2;
  R3 *s3, *r3;
  Seq* st;
  int *n_acc, *next;
};

// ---- block reductions (kT threads) ----------------------------------------------------------------------------------
// The argmax order over the block (empty: {−inf, INT_MAX}, which every element beats)
__device__ __forceinline__ Arg block_arg(Arg a, Arg* sm) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) upd(a, __shfl_xor_sync(~0u, a.v, o), __shfl_xor_sync(~0u, a.i, o));
  if (lane == 0) sm[warp] = a;
  __syncthreads();
  if (warp == 0) {
    a = lane < kNW ? sm[lane] : Arg{-INFINITY, INT_MAX};
#pragma unroll
    for (int o = 16; o; o >>= 1) upd(a, __shfl_xor_sync(~0u, a.v, o), __shfl_xor_sync(~0u, a.i, o));
    if (lane == 0) sm[0] = a;
  }
  __syncthreads();
  return sm[0];
}
__device__ __forceinline__ void block_sum2(u64& a, u64& b, u64 (*sm)[2]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) a += shfl_xor(a, o), b += shfl_xor(b, o);
  if (lane == 0) sm[warp][0] = a, sm[warp][1] = b;
  __syncthreads();
  if (warp == 0) {
    a = lane < kNW ? sm[lane][0] : 0ull, b = lane < kNW ? sm[lane][1] : 0ull;
#pragma unroll
    for (int o = 16; o; o >>= 1) a += shfl_xor(a, o), b += shfl_xor(b, o);
    if (lane == 0) sm[0][0] = a, sm[0][1] = b;
  }
  __syncthreads();
  a = sm[0][0], b = sm[0][1];
}
// Exclusive block scan of pairs (thread order) → this thread's prefix
__device__ __forceinline__ void block_scan2(u64& a, u64& b, u64 (*sm)[2]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  u64 ia = a, ib = b;
  p016::scan2(ia, ib);
  if (lane == 31) sm[warp][0] = ia, sm[warp][1] = ib;
  __syncthreads();
  if (warp == 0) {
    u64 wa = lane < kNW ? sm[lane][0] : 0ull, wb = lane < kNW ? sm[lane][1] : 0ull;
    const u64 va = wa, vb = wb;
    p016::scan2(wa, wb);
    if (lane < kNW) sm[lane][0] = wa - va, sm[lane][1] = wb - vb;  // the warps' exclusive prefixes
  }
  __syncthreads();
  const u64 ea = sm[warp][0], eb = sm[warp][1];
  __syncthreads();
  a = ea + ia - a, b = eb + ib - b;
}

// ---- row records -----------------------------------------------------------------------------------------------------
// Row r (r < M: target row r; else draft row r − M): sequence b, its row i
__device__ __forceinline__ void row_of(const A& a, int r, int& b, int& i, bool& isq) {
  isq = r >= a.M;
  const int* st = isq ? a.qs : a.ps;
  const int rr = isq ? r - a.M : r;
  b = 0;
  while (b + 1 < a.B && st[b + 1] <= rr) b++;
  i = rr - st[b];
}
// The ranks' maxima of row r folded (rank order — ascending ids; the order is total, so the fold is the full row's)
__device__ __forceinline__ Arg fold0(const A& a, int r) {
  Arg g{-INFINITY, INT_MAX};
  for (int k = 0; k < a.W; k++) {
    const R0 x = a.r0[k * a.r0s + r];
    if (x.i >= 0) upd(g, x.v, x.i);
  }
  return g;
}
__device__ __forceinline__ void tot1(const A& a, int r, u64& W, u64& wd) {
  const int R = a.M + a.ND;
  W = 0, wd = 0;
  for (int k = 0; k < a.W; k++) W += a.r1[k * R + r].W, wd += a.r1[k * R + r].wd;
}
__device__ __forceinline__ u64 kw(float x, float m, float c, u64 mt) {  // a kept weight (min_p's set: w ≥ t_mp)
  const u64 w = weight(x, m, c);
  return w >= mt ? w : 0ull;
}
__device__ __forceinline__ const float* prow_of(const A& a, int r) { return a.p + long(r) * a.ldp; }
__device__ __forceinline__ float qmin_of(const A& a, int b) { return a.qminp ? a.qminp[b] : 0.f; }

// phase 0: grid M + ND − lo (mode U: every row; mode T: the draft rows)
__global__ void __launch_bounds__(kT) k_dmax(A a) {
  __shared__ Arg sm[kNW];
  const int r = a.lo + blockIdx.x;
  const float* x = r < a.M ? prow_of(a, r) : a.q[r - a.M];
  Arg b{-INFINITY, INT_MAX};
  if (x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int g = threadIdx.x; g < a.Vp / 4; g += kT) {
      const float4 v = __ldg(x4 + g);
      const int id = a.off + 4 * g;
      upd(b, v.x, id), upd(b, v.y, id + 1), upd(b, v.z, id + 2), upd(b, v.w, id + 3);
    }
  }
  b = block_arg(b, sm);
  if (threadIdx.x == 0) a.s0[r] = R0{b.v, b.i == INT_MAX ? -1 : b.i, 0, 0};
}

// phase 1: grid M + ND − lo — W' of this part, the draft token's kept weight (target / draft row i < k_b: d_i)
__global__ void __launch_bounds__(kT) k_dsum(A a) {
  __shared__ u64 sm[kNW][2];
  const int r = a.lo + blockIdx.x;
  int b, i;
  bool isq;
  row_of(a, r, b, i, isq);
  const float t = a.temp[b];
  const float* x = isq ? a.q[r - a.M] : prow_of(a, r);
  const Arg g = fold0(a, r);
  if (!(t > 0.f) || !x || !(g.v - g.v == 0.f)) {  // (greedy, one-hot or a non-finite row: not read)
    if (threadIdx.x == 0) a.s1[r] = R1{0, 0};
    return;
  }
  const float c = temp_scale(t), m = g.v;
  const u64 mt = mp_thr(isq ? qmin_of(a, b) : a.minp[b]);
  u64 s = 0, z = 0;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int k = threadIdx.x; k < a.Vp / 4; k += kT) {
    const float4 v = __ldg(x4 + k);
    s += kw(v.x, m, c, mt) + kw(v.y, m, c, mt) + kw(v.z, m, c, mt) + kw(v.w, m, c, mt);
  }
  block_sum2(s, z, sm);
  const int q0 = a.qs[b], nd = a.qs[b + 1] - q0;
  const int d = i < nd ? a.dr[q0 + i] : -1;
  if (threadIdx.x == 0)
    a.s1[r] = R1{s, d >= a.off && d < a.off + a.Vp ? kw(__ldg(x + (d - a.off)), m, c, mt) : 0ull};
}

// ---- phase 2: the decisions up to the residual rows (one thread a sequence) ------------------------------------------
__device__ void add_req(Seq& q, int i, int fx) {
  const int j = q.nreq++;
  q.req[j] = i;
  p016::row_setup(q.bv, i, fx != 0);  // α = N_i·W'q_i, β = D_i·W'p_i and the classification constants
  q.al[j] = q.bv.al, q.be[j] = q.bv.be, q.f[j] = q.bv.f;
}

__global__ void k_dplan(A a) {
  if (threadIdx.x) return;
  const int b = blockIdx.x;
  Seq& q = a.st[b];
  q.pick = kNone, q.nreq = 0;
  const float t = a.temp[b];
  if (!(t > 0.f)) {
    q.kind = kGreedy;
    return;
  }
  const int p0 = a.ps[b], q0 = a.qs[b], nd = a.qs[b + 1] - q0;
  const u64 sd = a.seed[b], ct = a.ctr[b];
  p016::Bv& bv = q.bv;
  u64 wpd[kReq], wqd[kReq];
  bool fin = true;
  for (int i = 0; i <= nd; i++) {  // target rows 0 … k (the bonus row's W' too)
    const Arg g = fold0(a, p0 + i);
    fin &= g.v - g.v == 0.f;
    u64 W, wd;
    tot1(a, p0 + i, W, wd);
    bv.Wp[i] = W, wpd[i] = wd;
  }
  for (int i = 0; i < nd; i++) {  // draft rows: prob (their q rows) or one-hot at the draft
    if (a.q[q0 + i]) {
      const Arg g = fold0(a, a.M + q0 + i);
      fin &= g.v - g.v == 0.f;
      u64 W, wd;
      tot1(a, a.M + q0 + i, W, wd);
      bv.Wq[i] = W, wqd[i] = wd;
    } else {
      bv.Wq[i] = kOne, wqd[i] = kOne;  // (drafts inside [0, V): the caller's condition)
    }
  }
  if (!fin) {
    q.kind = kDense;
    return;
  }
  if (a.bv && nd >= 1 && nd <= p016::kBvMax) {  // P016: k_accept's accept_full / accept_cut, then rounds()
    int kr = 0;
    bool dead = false;
    while (kr < nd) {
      const int i = kr++;
      bv.ra[i] = u128(wpd[i]) * bv.Wq[i], bv.rb[i] = u128(wqd[i]) * bv.Wp[i];
      if (wpd[i] == 0 || bv.Wq[i] == 0) {  // a_i = 0: c = 0 from here on
        dead = true;
        break;
      }
    }
    p016::chain(bv, kr);
    if (!dead && p016::big_lt_scaled(bv.D[nd], philox(sd, ct, nd, 1), bv.N[nd], bv.tmp)) {
      q.kind = kDraw, q.nacc = nd, q.prow = nd;  // τ = k: the bonus row
      return;
    }
    q.kr = kr;
    for (int i = kr - 1; i >= 1; i--) {  // rows whose test can pass (rounds()' need), top down
      const bool deg = bv.Wp[i] == 0 || bv.Wq[i] == 0;
      if (bv.N[i].n && (deg || p016::big_lt_scaled(bv.D[i], philox(sd, ct, i, 1), bv.N[i], bv.tmp))) add_req(q, i, a.fx);
    }
    add_req(q, 0, a.fx);  // τ = 0's row (N_0 = D_0 = 1: the base residual weights)
    q.kind = kBvS;
    return;
  }
  for (int i = 0; i < nd; i++) {  // the base rule: accept with probability min(1, p'(d) / q'(d))
    const u128 Ap = u128(wpd[i]) * bv.Wq[i], Bq = u128(wqd[i]) * bv.Wp[i];
    if (scale(philox(sd, ct, 1 + i, 1), Bq) < Ap) continue;
    p016::big_set(bv.N[i], 1), p016::big_set(bv.D[i], 1);  // residual (w'p·W'q − w'q·W'p)⁺: α = W'q, β = W'p
    q.kind = kBaseS, q.nacc = i;
    add_req(q, i, a.fx);
    return;
  }
  q.kind = kDraw, q.nacc = nd, q.prow = nd;  // every draft accepted: the bonus row
}

// grid (B, kReq): the requested row's taken sums over this part (P016's row_pass: cls, the unsure ones exactly)
__global__ void __launch_bounds__(kT) k_dres(A a) {
  __shared__ u64 sm[kNW][2];
  __shared__ p016::Big al, be;
  const int b = blockIdx.x, j = blockIdx.y;
  const Seq& q = a.st[b];
  R2& out = a.s2[b * kReq + j];
  if ((q.kind != kBvS && q.kind != kBaseS) || j >= q.nreq) {
    if (threadIdx.x == 0) out = R2{0, 0};
    return;
  }
  const int i = q.req[j], p0 = a.ps[b], q0 = a.qs[b];
  if (threadIdx.x == 0) al = q.al[j], be = q.be[j];
  const p016::Flt f = q.f[j];
  const float c = temp_scale(a.temp[b]);
  const float mp = fold0(a, p0 + i).v;
  const u64 pm = mp_thr(a.minp[b]);
  const float* qx = a.q[q0 + i];
  const float mq = qx ? fold0(a, a.M + q0 + i).v : 0.f;
  const u64 qm = mp_thr(qmin_of(a, b));
  const int d = a.dr[q0 + i];
  const float4* p4 = reinterpret_cast<const float4*>(prow_of(a, p0 + i));
  const float4* q4 = reinterpret_cast<const float4*>(qx);
  __syncthreads();
  u64 sp = 0, sq = 0;
  for (int g = threadIdx.x; g < a.Vp / 4; g += kT) {
    const float4 y = __ldg(p4 + g), z = qx ? __ldg(q4 + g) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float ys[4] = {y.x, y.y, y.z, y.w}, zs[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int id = a.off + 4 * g + e;
      const u64 wp = kw(ys[e], mp, c, pm), wq = qx ? kw(zs[e], mq, c, qm) : (id == d ? kOne : 0ull);
      bool take, uns;
      p016::cls(wp, wq, f, take, uns);
      if (uns) take = p016::big_take(al, be, wp, wq);
      sp += take ? wp : 0ull, sq += take ? wq : 0ull;
    }
  }
  block_sum2(sp, sq, sm);
  if (threadIdx.x == 0) out = R2{sp, sq};
}

// ---- phase 3: τ and the draw ---------------------------------------------------------------------------------------
// the row draw (kRow): t = ⌊U·W' / 2^64⌋ over target row r's kept weights → its owner rank, t within the owner's part
__device__ void plan_row(const A& a, Seq& q, int b, int r, u64 U) {
  const int R = a.M + a.ND, pr = a.ps[b] + r;
  u64 W = 0;
  for (int k = 0; k < a.W; k++) W += a.r1[k * R + pr].W;
  const u64 t = __umul64hi(U, W);
  u64 acc = 0;
  q.pick = kRow, q.prow = r, q.owner = -1;
  for (int k = 0; k < a.W; k++) {
    const u64 w = a.r1[k * R + pr].W;
    if (t < acc + w) {
      q.owner = k, q.t = t - acc;
      return;
    }
    acc += w;
  }
}

__global__ void k_dpick0(A a) {
  if (threadIdx.x) return;
  const int b = blockIdx.x;
  Seq& q = a.st[b];
  q.pick = kNone;
  if (q.kind == kGreedy || q.kind == kDense) return;
  const u64 sd = a.seed[b], ct = a.ctr[b], U = philox(sd, ct, 0, 1);
  if (q.kind == kDraw) return plan_row(a, q, b, q.prow, U);
  p016::Bv& bv = q.bv;
  auto sums = [&](int j, u64& Sp, u64& Sq) {
    Sp = 0, Sq = 0;
    for (int k = 0; k < a.W; k++) {
      const R2 x = a.r2[(k * a.B + b) * kReq + j];
      Sp += x.Sp, Sq += x.Sq;
    }
  };
  int js = q.nreq - 1, tau = q.req[js];  // P016: row 0 unless a higher row's test passes; base: the rejected row
  u64 Sp, Sq;
  if (q.kind == kBvS) {
    for (int j = 0; j < q.nreq - 1; j++) {  // rows kr − 1 … 1 whose test can pass, top down (rounds())
      const int i = q.req[j];
      sums(j, Sp, Sq);
      bv.al = q.al[j], bv.be = q.be[j];
      p016::row_num(bv, Sp, Sq);
      if (p016::row_test(bv, i, philox(sd, ct, i, 1))) {
        js = j, tau = i;
        break;
      }
    }
  }
  sums(js, Sp, Sq);
  bv.al = q.al[js], bv.be = q.be[js];
  p016::row_num(bv, Sp, Sq);  // num = α·S_p − β·S_q = Σ_v max(r_v, 0)
  q.nacc = tau;
  if (bv.num.n == 0) return plan_row(a, q, b, tau, U);  // Σr = 0: p_τ drawn as a row
  p016::big_scale(q.ts, bv.num, U, bv.tmp);             // t* = ⌊U·num / 2^64⌋
  u64 ip = 0, iq = 0;
  q.pick = kRes, q.prow = tau, q.jsel = js, q.owner = -1;
  for (int k = 0; k < a.W; k++) {  // the owner: the first rank whose inclusive F = α·ΣS_p − β·ΣS_q exceeds t*
    const R2 x = a.r2[(k * a.B + b) * kReq + js];
    if (p016::form_gt(q.al[js], q.be[js], ip + x.Sp, iq + x.Sq, q.ts)) {
      q.owner = k, q.offp = ip, q.offq = iq;
      return;
    }
    ip += x.Sp, iq += x.Sq;
  }
}

// grid B: the owner's search (index order) in its part of the draw's row. Each thread a contiguous run of float4,
// its sums, a block scan; the first thread whose inclusive total passes t holds the token; warp 0 then takes that run
// one float4 a lane (in groups of 32), a lane scan, the lane, the element.
__global__ void __launch_bounds__(kT) k_dpick(A a) {
  __shared__ u64 sm[kNW][2];
  __shared__ p016::Big al, be, ts;
  __shared__ int th, tok;
  const int b = blockIdx.x;
  const Seq& q = a.st[b];
  if (q.pick == kNone || q.owner != a.rank) {
    if (threadIdx.x == 0) a.s3[b] = R3{-1, 0, 0, 0};
    return;
  }
  const bool res = q.pick == kRes;
  const int r = q.prow, p0 = a.ps[b], q0 = a.qs[b];
  const float c = temp_scale(a.temp[b]);
  const float mp = fold0(a, p0 + r).v;
  const u64 pm = mp_thr(a.minp[b]);
  const float* qx = res ? a.q[q0 + r] : nullptr;
  const float mq = qx ? fold0(a, a.M + q0 + r).v : 0.f;
  const u64 qm = mp_thr(qmin_of(a, b));
  const int d = res ? a.dr[q0 + r] : -1;
  const p016::Flt f = res ? q.f[q.jsel] : p016::Flt{0, 0, 0};
  if (threadIdx.x == 0) {
    th = kT, tok = -1;
    if (res) al = q.al[q.jsel], be = q.be[q.jsel], ts = q.ts;
  }
  __syncthreads();
  const float4* p4 = reinterpret_cast<const float4*>(prow_of(a, p0 + r));
  const float4* q4 = reinterpret_cast<const float4*>(qx);
  // the weights of float4 g: kRow the kept target weights (in cp); kRes the taken (wp, wq)
  auto w4 = [&](int g, u64 (&cp)[4], u64 (&cq)[4]) {
    const float4 y = __ldg(p4 + g), z = qx ? __ldg(q4 + g) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float ys[4] = {y.x, y.y, y.z, y.w}, zs[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const u64 wp = kw(ys[e], mp, c, pm);
      if (!res) {
        cp[e] = wp, cq[e] = 0;
        continue;
      }
      const u64 wq = qx ? kw(zs[e], mq, c, qm) : (a.off + 4 * g + e == d ? kOne : 0ull);
      bool take, uns;
      p016::cls(wp, wq, f, take, uns);
      if (uns) take = p016::big_take(al, be, wp, wq);
      cp[e] = take ? wp : 0ull, cq[e] = take ? wq : 0ull;
    }
  };
  // past(Σp, Σq): the inclusive total through some token reaches past t (the draw lies at or before it)
  auto past = [&](u64 sp, u64 sq) {
    return res ? p016::form_gt(al, be, q.offp + sp, q.offq + sq, ts) : sp > q.t;
  };
  const int n4 = a.Vp / 4, L = cdiv(n4, kT), g0 = min(int(threadIdx.x) * L, n4), g1 = min(g0 + L, n4);
  u64 sp = 0, sq = 0;
  for (int g = g0; g < g1; g++) {
    u64 cp[4], cq[4];
    w4(g, cp, cq);
    sp += cp[0] + cp[1] + cp[2] + cp[3], sq += cq[0] + cq[1] + cq[2] + cq[3];
  }
  u64 ep = sp, eq = sq;
  block_scan2(ep, eq, sm);  // this run's exclusive prefix
  if (g0 < g1 && past(ep + sp, eq + sq)) atomicMin(&th, int(threadIdx.x));
  __syncthreads();
  const int h = th;
  if (h < kT && threadIdx.x == unsigned(h)) sm[0][0] = ep, sm[0][1] = eq;
  __syncthreads();
  if (threadIdx.x < 32 && h < kT) {
    const int lane = threadIdx.x;
    u64 bp = sm[0][0], bq = sm[0][1];
    const int h0 = h * L, h1 = min(h0 + L, n4);
    for (int g = h0; g < h1; g += 32) {
      u64 cp[4] = {0, 0, 0, 0}, cq[4] = {0, 0, 0, 0};
      if (g + lane < h1) w4(g + lane, cp, cq);
      const u64 lp = cp[0] + cp[1] + cp[2] + cp[3], lq = cq[0] + cq[1] + cq[2] + cq[3];
      u64 ip = lp, iq = lq;
      p016::scan2(ip, iq);
      const bool hit = g + lane < h1 && past(bp + ip, bq + iq);
      const unsigned m = __ballot_sync(~0u, hit);
      if (m) {
        const int l = __ffs(m) - 1;
        if (lane == l) {
          u64 xp = bp + ip - lp, xq = bq + iq - lq;
          for (int e = 0; e < 4; e++) {
            xp += cp[e], xq += cq[e];
            if (past(xp, xq)) {
              tok = a.off + 4 * (g + l) + e;
              break;
            }
          }
        }
        break;
      }
      bp += __shfl_sync(~0u, ip, 31), bq += __shfl_sync(~0u, iq, 31);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) a.s3[b] = R3{tok, 0, 0, 0};
}

// ---- phase 4 ---------------------------------------------------------------------------------------------------------
__global__ void k_dout(A a) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= a.B) return;
  const int p0 = a.ps[b], q0 = a.qs[b], nd = a.qs[b + 1] - q0;
  if (!(a.temp[b] > 0.f)) {  // greedy: accept while the draft is the target's argmax
    int i = 0;
    Arg g;
    for (;; i++) {
      g = fold0(a, p0 + i);
      if (i == nd || a.dr[q0 + i] != g.i) break;
    }
    a.n_acc[b] = i, a.next[b] = g.i;
    return;
  }
  const Seq& q = a.st[b];
  if (q.kind == kDense) {
    a.n_acc[b] = kSparseDense, a.next[b] = kSparseDense;
    return;
  }
  int t = -1;
  for (int k = 0; k < a.W; k++) t = max(t, a.r3[k * a.B + b].tok);
  a.n_acc[b] = q.nacc, a.next[b] = t;
}

// ---- mode T: truncated target rows (1 ≤ top-k ≤ kSparseK, top-p, min_p) -----------------------------------------------
// The target's kept set lies inside its top kk ≤ 64 (sample.h P019), so P019's records decide every target quantity:
// each rank's sample_cands of its part, exchanged once beside the draft rows' maxima (X0), then X1 the draft rows' W'.
// A residual r_v = (α·w'p_v − β·wq_v)⁺ is 0 outside the target's kept set (w'p_v = 0 there), so the residual sums and
// draws run over those ≤ 64 tokens — with the draft row's weight read from its full row (a drawn draft's q rows are
// whole on every rank: Spec::qs; one-hot: 2^44 at its draft), every rank alike: no owner search, no more exchanges.
// k_dtrunc is P019's k_accept_sparse with the draft rows as these accessors in place of their records (q untruncated:
// a drafter drawing at the temperature only, q_min_p its kept set) — the same integers, tests and draws.
struct QAcc {  // draft row i's q: the full row x (max m, W' = W, q_min_p's mt), or one-hot at d (x null)
  const float* x;
  float m, c;
  u64 W, mt;
  int d;
  __device__ __forceinline__ u64 w(int id) const { return x ? kw(__ldg(x + id), m, c, mt) : (id == d ? kOne : 0ull); }
};

// Warp: the base rule's residual draw (P019 resid_draw with Q's weights read from its row)
__device__ int t_resid(const p019::SRow& P, const QAcc& Q, u64 U) {
  const int lane = threadIdx.x & 31;
  u128 x[2];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int j = 2 * lane + h;
    x[h] = 0;
    if (j < P.n) {
      const u128 u = u128(P.w[j]) * Q.W, v = u128(Q.w(P.id[j])) * P.W;
      x[h] = u > v ? u - v : u128(0);
    }
  }
  u128 tot = x[0] + x[1];
#pragma unroll
  for (int o = 16; o; o >>= 1) tot += shfl_xor(tot, o);
  if (tot == 0) return p019::draw_rec(P, U);
  return p019::find<u128>(P, scale(U, tot), x[0], x[1]);
}
__device__ __forceinline__ bool t_take(const p019::SRow& P, const QAcc& Q, int j, const p016::Bv& bv, u64& wp, u64& wq) {
  wp = P.w[j], wq = Q.w(P.id[j]);
  bool take, uns;
  p016::cls(wp, wq, bv.f, take, uns);
  if (uns) take = p016::big_take(bv.al, bv.be, wp, wq);
  return take;
}
__device__ p016::S2 t_sums(const p019::SRow& P, const QAcc& Q, const p016::Bv& bv) {  // P019 bv_sums
  const int lane = threadIdx.x & 31;
  u64 sp = 0, sq = 0;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int j = 2 * lane + h;
    u64 wp, wq;
    if (j < P.n && t_take(P, Q, j, bv, wp, wq)) sp += wp, sq += wq;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) sp += shfl_xor(sp, o), sq += shfl_xor(sq, o);
  return {sp, sq};
}
__device__ int t_pick(const p019::SRow& P, const QAcc& Q, const p016::Bv& bv) {  // P019 bv_pick
  const int lane = threadIdx.x & 31;
  u64 cp[2] = {0, 0}, cq[2] = {0, 0};
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int j = 2 * lane + h;
    u64 wp, wq;
    if (j < P.n && t_take(P, Q, j, bv, wp, wq)) cp[h] = wp, cq[h] = wq;
  }
  u64 ip = cp[0] + cp[1], iq = cq[0] + cq[1];
  p016::scan2(ip, iq);
  const u64 ep = ip - cp[0] - cp[1], eq = iq - cq[0] - cq[1];
  const bool g0 = 2 * lane < P.n && p016::form_gt(bv.al, bv.be, ep + cp[0], eq + cq[0], bv.t);
  const bool g1 = 2 * lane + 1 < P.n && p016::form_gt(bv.al, bv.be, ip, iq, bv.t);
  const unsigned b0 = __ballot_sync(~0u, g0), b1 = __ballot_sync(~0u, g1);
  const int L = __ffs(b0 | b1) - 1;
  return P.id[2 * L + ((b0 >> L & 1) ? 0 : 1)];
}

struct TSm {
  p016::Bv bv;
  p019::SRow row[kSparseMaxK + 1];
  u64 st[p019::kAW][4 * p019::kK];
  int dense;
};

// grid B, p019::kAT threads: sequence b (rec: the ranks' records of the target rows, rank q's of row r at rec + q·rs +
// r·kRec). BV: P016 for T > 0 and 1 ≤ k ≤ kBvMax (k_accept_sparse's rule).
template <bool BV, int W>
__global__ void __launch_bounds__(p019::kAT) k_dtrunc(A a, const SparseCand* rec, size_t rs) {
  extern __shared__ __align__(16) unsigned char raw[];
  TSm& sm = *reinterpret_cast<TSm*>(raw);
  const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int p0 = a.ps[b], q0 = a.qs[b], nd = a.qs[b + 1] - q0;
  const float T = a.temp[b];
  const u64 sd = a.seed[b], ct = a.ctr[b];
  const bool greedy = !(T > 0.f);
  int kk = 0;
  float pp = 1.f;
  const float c = greedy ? 0.f : temp_scale(T);
  if (!greedy) trunc_params(a.tk[b], a.tp[b], a.V, kk, pp);
  auto prec = [&](int i) { return rec + size_t(p0 + i) * p019::kRec; };
  int f = 0;  // the target rows' flags (a non-finite value, a part of −inf only); the drawn drafts' maxima finite
  for (int j = t; j < W * (nd + 1); j += p019::kAT) f |= prec(j / W)[size_t(j % W) * rs + p019::kK].id;
  if (!greedy)
    for (int i = t; i < nd; i += p019::kAT)
      if (a.q[q0 + i]) {
        const float m = fold0(a, a.M + q0 + i).v;
        f |= !(m - m == 0.f);
      }
  if (__syncthreads_or(f != 0)) {
    if (t == 0) a.n_acc[b] = kSparseDense, a.next[b] = kSparseDense;
    return;
  }
  if (greedy) {  // accept while d_i == argmax p_i (the records' top)
    if (t == 0) {
      int i = 0, x;
      for (;; i++) {
        u64 m = p019::ckey(prec(i)[0]);
        for (int q2 = 1; q2 < W; q2++) m = max(m, p019::ckey(prec(i)[size_t(q2) * rs]));
        x = p019::cand(m).id;
        if (i == nd || a.dr[q0 + i] != x) break;
      }
      a.n_acc[b] = i, a.next[b] = x;
    }
    return;
  }
  const u64 pm = mp_thr(a.minp[b]), qm = mp_thr(qmin_of(a, b));
  for (int j = warp; j <= nd; j += p019::kAW) p019::cut_rec<W>(prec(j), rs, c, kk, pp, pm, sm.row[j], sm.st[warp]);
  __syncthreads();
  if (warp) return;
  auto qacc = [&](int i) {
    const float* x = a.q[q0 + i];
    QAcc Q{nullptr, 0.f, c, kOne, qm, a.dr[q0 + i]};
    if (x) {
      u64 W1, wd;
      tot1(a, a.M + q0 + i, W1, wd);
      Q.x = x - a.off, Q.m = fold0(a, a.M + q0 + i).v, Q.W = W1;
    }
    return Q;
  };
  const u64 U0 = philox(sd, ct, 0, 1);
  int tau = nd, x = -1;
  if (BV && nd >= 1 && nd <= p016::kBvMax) {  // P016 on the kept sets (k_accept_sparse's)
    p016::Bv& bv = sm.bv;
    int kr = 0;
    bool dead = false;
    while (kr < nd) {
      const int i = kr++;
      const p019::SRow& P = sm.row[i];
      const QAcc Q = qacc(i);
      const int d = a.dr[q0 + i];
      const bool in = d >= 0 && d < a.V;
      const u64 wpd = in ? p019::lookup(P, d) : 0ull, wqd = in ? Q.w(d) : 0ull;
      if (lane == 0) bv.Wp[i] = P.W, bv.Wq[i] = Q.W, bv.ra[i] = u128(wpd) * Q.W, bv.rb[i] = u128(wqd) * P.W;
      if (wpd == 0 || Q.W == 0) {
        dead = true;
        break;
      }
    }
    __syncwarp();
    if (lane == 0) {
      p016::chain(bv, kr);
      bv.flag = !dead && p016::big_lt_scaled(bv.D[nd], philox(sd, ct, nd, 1), bv.N[nd], bv.tmp);
      uint32_t need = 0;
      for (int i = 1; i < kr && !bv.flag; i++) {
        const bool deg = bv.Wp[i] == 0 || bv.Wq[i] == 0;
        if (bv.N[i].n && (deg || p016::big_lt_scaled(bv.D[i], philox(sd, ct, i, 1), bv.N[i], bv.tmp))) need |= 1u << i;
      }
      bv.need = need;
    }
    __syncwarp();
    if (bv.flag) {
      x = p019::draw_rec(sm.row[nd], U0);
    } else {
      tau = 0;
      const uint32_t need = bv.need;
      for (int i = kr - 1; i >= 1; i--) {
        if (!(need >> i & 1)) continue;
        if (lane == 0) p016::row_setup(bv, i, a.fx != 0);
        __syncwarp();
        const p016::S2 s2 = t_sums(sm.row[i], qacc(i), bv);
        if (lane == 0) p016::row_num(bv, s2.p, s2.q), bv.flag = p016::row_test(bv, i, philox(sd, ct, i, 1));
        __syncwarp();
        if (bv.flag) {
          tau = i;
          break;
        }
      }
      if (tau == 0) {
        if (lane == 0) p016::row_setup(bv, 0, a.fx != 0);
        __syncwarp();
        const p016::S2 s2 = t_sums(sm.row[0], qacc(0), bv);
        if (lane == 0) p016::row_num(bv, s2.p, s2.q);
        __syncwarp();
      }
      if (bv.num.n == 0) {
        x = p019::draw_rec(sm.row[tau], U0);
      } else {
        if (lane == 0) p016::big_scale(bv.t, bv.num, U0, bv.tmp);
        __syncwarp();
        x = t_pick(sm.row[tau], qacc(tau), bv);
      }
    }
  } else {  // the base rule (accept_trunc on the kept sets)
    for (int i = 0; i < nd; i++) {
      const p019::SRow& P = sm.row[i];
      const QAcc Q = qacc(i);
      const int d = a.dr[q0 + i];
      const bool in = d >= 0 && d < a.V;
      const u64 wpd = in ? p019::lookup(P, d) : 0ull, wqd = in ? Q.w(d) : 0ull;
      if (scale(philox(sd, ct, 1 + i, 1), u128(wqd) * P.W) < u128(wpd) * Q.W) continue;  // min(1, p'(d) / q'(d))
      tau = i;
      x = t_resid(P, Q, U0);
      break;
    }
    if (tau == nd) x = p019::draw_rec(sm.row[nd], U0);
  }
  if (lane == 0) a.n_acc[b] = tau, a.next[b] = x;
}

// ---- the workspace: the exchanges' send / receive blocks and the sequences' states ------------------------------------
// X0's bytes a rank: mode U the rows' R0; mode T the R0 block, then M records (16-byte multiple)
inline size_t x0_bytes(int R, int M) { return (size_t(R) * sizeof(R0) + size_t(M) * p019::kRec * sizeof(SparseCand) + 15) & ~size_t(15); }
struct Lay {
  size_t s0, r0, s1, r1, s2, r2, s3, r3, st, end;
};
inline Lay lay(int rows, int seqs, int W) {
  auto up = [](size_t x) { return (x + 255) & ~size_t(255); };
  Lay l{};
  size_t o = 0;
  const size_t x0 = x0_bytes(rows, rows);  // (mode T: the R0 block + the target rows' records)
  l.s0 = o, o = up(o + x0);
  l.r0 = o, o = up(o + size_t(W) * x0);
  l.s1 = o, o = up(o + size_t(rows) * sizeof(R1));
  l.r1 = o, o = up(o + size_t(W) * rows * sizeof(R1));
  l.s2 = o, o = up(o + size_t(seqs) * kReq * sizeof(R2));
  l.r2 = o, o = up(o + size_t(W) * seqs * kReq * sizeof(R2));
  l.s3 = o, o = up(o + size_t(seqs) * sizeof(R3));
  l.r3 = o, o = up(o + size_t(W) * seqs * sizeof(R3));
  l.st = o, o = up(o + size_t(seqs) * sizeof(Seq));
  l.end = o;
  return l;
}

}  // namespace p812
