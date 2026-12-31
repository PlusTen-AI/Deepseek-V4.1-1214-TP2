// delta_pfw.cuh — the delta-rule library's wide prefill for product-form policies (Mistral 5 Nano P2960 gdp_pf_wide,
// NC 4; Mistral 5 Flash P2962 gdp_pf_two, NC 2): delta_pf.cuh's arithmetic value for value — core, o, S and the conv
// state bitwise delta_pf's (hence dec_kernel's) for any rows — on NC CTAs a head (Nano NC 4: 48 SMs instead of 24;
// Flash NC 2: delta_pf's 40 CTAs, one wave), twice the preparing warps, and the gated norm as a second kernel. delta_pf ran a chunk's preparation (conv, l2norm, Gram, norm) on 8 warps of each of its two CTAs;
// those chains (an IEEE division a conv value, one after another) were longer than the recurrence (2048 rows: 1.01 µs a
// token). Measured on GB10 and not taken: sharing the preparation between a head's CTAs by DSMEM (12 KB a chunk a CTA by
// st.async or bulk copies cost ~10K cycles a chunk and stalled the cp.async fetch), cluster-scope mbarrier waits /
// release arrivals (CCTL.IVALL / MEMBAR.GPU a chunk), the next token's k̂ read under the current token, 8 or 12 producer
// warps (slower), 20 (same).
//   pfw_kernel: grid (H × NC, B), cluster NC = one head (only for the start / end barriers: the old q|k conv state is
//   read by every CTA before rank 0 writes the new one), CTA rank cr the v rows [cr·R, cr·R + R) (R = DV / NC):
//   • recurrence warpgroup (4 warps: R / 4 rows a warp, a row on 8 lanes, RM = R / 16 rows a lane — dec_kernel's
//     layout (rows rb + 4m) and arithmetic, prod_token; setmaxnreg kRegRec) holds the CTA's S slice [R, 128] fp32 in
//     registers; o (bf16) straight to core;
//   • 16 producer warps (4 warpgroups, setmaxnreg kRegProd) a chunk ahead (double-buffered stage of row records): the
//     raw rows by cp.async two chunks ahead (ring of 3, a per-thread copy list made once); conv + silu of two rows of a
//     channel a thread (a window of 5 raw rows; q|k of the head, own v rows), e^g and β (the last producer warp, which
//     has the fewest conv pairs); l2norm a (row, vector) a warp; Gram scalars a (row, scalar) a warp. Handoffs by named
//     barriers (stage full / stage free).
//   pfw_norm_kernel: the gated RMSNorm a (row, head) a warp, in place on core: delta_pf's expressions and tree (per
//   delta_pf slice Σ fmaf(x, x, ·) over r = lane, lane + 32 …, warp_sum, slices added in order from 0.f).
// Variant (template V; the engine's patch picks it; V 0 = the form above, unchanged), the same values in the same order —
// only the instructions around the arithmetic differ:
//   kPfwConv2 (1): conv + silu of two rows of two adjacent channels a thread (bf16x2 reads of the window, the two
//     channels' taps as one 16-B read, float2 stores) — the same conv_silu expression a value. The producers' conv loop
//     was issue-bound (113 instructions a 2-value task → 182 a 4-value task); their instructions share the SM
//     sub-partitions' issue with the recurrence warp (12-23 stamps: recurrence alone ~765 / producers alone ~855 /
//     both ~1127 clk a token, Nano). Unit µs 8192 rows: Nano NC 4 4,413 → 4,226, Flash NC 2 5,248 → 5,005.
//   Measured and not taken (12-23): the next token's operands read under the current token (a second register set,
//     setmaxnreg 184 / 216 — producers 72 / 64; as LDS ptxas sinks the reads to just before their use, as generic loads
//     it keeps them early, 2 or 4 tokens a block): every form slower, Nano +1.6 … +5.6 %, Flash +3.2 … +7.5 %.
// Pending verify rows must be committed first (as for dec_kernel's plain form).
#pragma once
#include "kernels/delta/delta_pf.cuh"
#ifdef PLUS_DELTA_STAMP
#include "kernels/delta/delta_stamp.cuh"  // test only (test_delta --stamp)
#endif

namespace PLUS_NS {
namespace delta {

template <class P>
struct __align__(16) PfwRow {  // one prepared row: q̂·128^-½ | k̂_u | β_u, Gram scalars (Shape::gi / qi), e^g, pad
  static constexpr int NSC = Shape<P>::NSC, EG = NSC, SCP = (NSC + 1 + 3) / 4 * 4;
  alignas(16) float q[kD];
  float k[Shape<P>::U * kD];
  float sc[SCP];
};

template <class P, int NC_>
struct PfwShape {
  using K = Shape<P>;
  static constexpr int NC = NC_, U = K::U, DV = K::DV, R = DV / NC, TC = OptPfTC<P>::v;
  static constexpr int QK = (1 + U) * kD, VC = U * R, CH = QK + VC;  // q|k of the head, own v rows: raw channels a CTA
  static constexpr int RM = R / 16;  // S rows a recurrence lane (rows rb + 4m): NC 4 → 1, NC 2 → 2
  static constexpr int RECW = 4, REC = RECW * 32, PRODW = 16, PROD = PRODW * 32, THREADS = REC + PROD;
  static constexpr int NV = 1 + U, NGS = K::NG + U;  // vectors a row (q̂, k̂_u), Gram scalars a row (k̂_w·k̂_u, q̂·k̂_u)
  static constexpr int XC = CH / 8, NFX = (TC + 3) * XC, NF = NFX + TC * (U + 1);  // copies of a full chunk
  static constexpr int FPT = (NF + PROD - 1) / PROD;                               // … a producer thread
  // registers a thread after setmaxnreg: the launch pool THREADS × (65536 / THREADS rounded down to 8) split between the
  // recurrence warpgroup (prod_token's ≤ 127 at RM 1; RM 2 holds 16 more S values a lane: 160) and the producer warpgroups
  static constexpr int kRegLaunch = (65536 / THREADS) / 8 * 8, kRegRec = RM == 1 ? 128 : 160;
  static constexpr int kRegProd = (THREADS * kRegLaunch - REC * kRegRec) / PROD / 8 * 8;
  static_assert(NC >= 2 && DV % NC == 0 && R % 16 == 0 && RM <= 2, "delta_pfw: NC (the recurrence: one warpgroup)");
  static_assert(kRegProd >= 64 && REC * kRegRec + PROD * kRegProd <= THREADS * kRegLaunch, "delta_pfw: setmaxnreg");
};

template <class P, int NC>
struct __align__(16) PfwSmem {
  using W = PfwShape<P, NC>;
  static constexpr int TC = W::TC, U = W::U, CH = W::CH;
  alignas(16) bf16 xs[3][TC + 3][CH];  // raw rows t0−3 … t0+n−1 of the CTA's channels, ring of 3 (chunk j % 3)
  alignas(16) PfwRow<P> rows[2][TC];   // stage: row records
  alignas(16) float vs[2][TC][W::VC];  // stage: own v rows (conv outputs)
  alignas(16) typename P::ConvW cws[CH][4];
  uint32_t bws[3][TC][U], aws[3][TC];  // raw β / gate words, ring of 3 (with xs)
};

constexpr int kPfwConv2 = 1;

template <class P, int NC, int V = 0>
__global__ void __launch_bounds__(PfwShape<P, NC>::THREADS, 1)
    pfw_kernel(Consts<P> w, In in, bf16* __restrict__ ob, State* const* __restrict__ states,
               const int* __restrict__ seq_start) {
  using K = Shape<P>;
  using W = PfwShape<P, NC>;
  using Sm = PfwSmem<P, NC>;
  using Row = PfwRow<P>;
  constexpr int TC = W::TC, U = K::U, R = W::R, RM = W::RM, CH = W::CH, DV = K::DV, QK = W::QK, VC = W::VC;
  constexpr int REC = W::REC;
  constexpr int PROD = W::PROD, NV = W::NV, NGS = W::NGS, XC = W::XC, NFX = W::NFX, NF = W::NF, FPT = W::FPT;
  constexpr int HDV = K::H * DV, THR = W::THREADS;
  constexpr int kBarFull = 1, kBarFree = 3, kBarProd = 5;  // +stage: stage full (producers → recurrence) / free (back)
  static_assert(U > 1 && K::HPK == 1 && !P::kGateCh && TC % 2 == 0, "delta_pfw: product form, a per-head gate");
  extern __shared__ __align__(16) unsigned char pfw_raw[];
  Sm& sm = *reinterpret_cast<Sm*>(pfw_raw);
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  const int cr = int(cl.block_rank()), h = blockIdx.x / NC, v0 = cr * R, b = blockIdx.y, tid = threadIdx.x;
  const int row0 = seq_start[b], T = seq_start[b + 1] - row0;
  if (T <= 0) return;  // uniform over the cluster: no barrier is reached
  const int nch = (T + TC - 1) / TC;
  auto nrows = [&](int j) { return min(TC, T - j * TC); };
  const State st = *states[b];
  auto chan = [&](int c) {  // local raw channel → channel of the rank's q|k|v (delta_pf's, own rows v0 …)
    if (c < kD) return h * kD + c;
    if (c < QK) return K::KQ + h * U * kD + (c - kD);
    const int cv = c - QK;
    return K::KQ + K::KK + h * U * DV + (cv / R) * DV + v0 + cv % R;
  };
  const int pt = tid - REC, pw = pt >> 5, lane = tid & 31;  // producer thread / warp (valid if tid ≥ REC)
  // copy f of a chunk (f < NF; x rows first, then β words, then gate words): source row offset from t0, global source
  // of row 0 of the call, shared destination in ring slot 0 and the slot stride
  auto copy_of = [&](int f, int& ro, const bf16*& src, long& ld, uint32_t& dst, uint32_t& slot, bool& big) {
    if (f < NFX) {
      const int r = f / XC, c = (f % XC) * 8;
      ro = r - 3, src = in.qkv + chan(c), ld = in.ld_qkv, big = true;
      dst = smem_u32(&sm.xs[0][r][c]), slot = uint32_t(sizeof(sm.xs[0]));
    } else if (f < NFX + TC * U) {
      const int r = (f - NFX) / U, u = (f - NFX) % U;
      ro = r, src = in.beta + ((h * U + u) & ~1), ld = in.ld_beta, big = false;
      dst = smem_u32(&sm.bws[0][r][u]), slot = uint32_t(sizeof(sm.bws[0]));
    } else {
      const int r = f - NFX - TC * U;
      ro = r, src = in.g + (h & ~1), ld = in.ld_g, big = false;
      dst = smem_u32(&sm.aws[0][r]), slot = uint32_t(sizeof(sm.aws[0]));
    }
  };
  auto cpa = [](uint32_t dst, const void* src, bool big) {
    if (big) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
  };
  auto fetch0 = [&](int j) {  // producers, chunks 0 and 1 (chunk 0 reads the old conv state rows)
    const int t0 = j * TC, n = nrows(j);
    for (int f = pt; f < NF; f += PROD) {
      int ro;
      const bf16* src;
      long ld;
      uint32_t dst, slot;
      bool big;
      copy_of(f, ro, src, ld, dst, slot, big);
      if (ro >= n) continue;
      const int t = t0 + ro;
      const bf16* x = big && t < 0 ? st.conv + size_t(3 + t) * K::QKV + (src - in.qkv) : src + size_t(row0 + t) * ld;
      cpa(dst + uint32_t(j % 3) * slot, x, big);
    }
  };

  if (tid >= REC) {
    constexpr int CPC = 16 / (4 * int(sizeof(typename P::ConvW))), NCW = CH / CPC;  // channels a 16-B copy
    for (int i = pt; i < NCW; i += PROD) cp16(&sm.cws[i * CPC][0], w.conv_w + size_t(chan(i * CPC)) * 4);
    fetch0(0);
    cp_commit();
    if (nch > 1) fetch0(1);
    cp_commit();
    cp_wait<0>();  // chunk 0 (with the old conv state rows) has landed before the cluster barrier
  }
  __syncthreads();
  cl_arrive(), cl_wait();  // all old q|k conv state reads of the cluster done (rank 0 writes the new one at the end)

  if (tid < REC) {
    // ---------------- recurrence warpgroup: dec_kernel's lane layout and arithmetic on R rows ----------------
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(W::kRegRec));
    const int wp = tid >> 5, g = lane >> 3, p = lane & 7, rb = wp * (4 * RM) + g;
    float* Sg = st.S + (size_t(h) * DV + v0 + rb) * kD + p * 4;
    bf16* orow = ob + size_t(row0) * HDV + h * DV + v0 + rb;
    float4 S[RM][4];
#pragma unroll
    for (int m = 0; m < RM; m++)
#pragma unroll
      for (int j = 0; j < 4; j++) S[m][j] = __ldcs(reinterpret_cast<const float4*>(Sg + m * (4 * kD) + j * 32));
#ifdef PLUS_DELTA_STAMP
    unsigned acc[kDstSlots] = {};
    const unsigned t_start = dst_clk();
    unsigned tp = t_start;
    const int mode = g_dst_mode;
#endif
    for (int c = 0; c < nch; c++) {
      const int s = c & 1, n = nrows(c), t0 = c * TC;
#ifdef PLUS_DELTA_STAMP
      const unsigned tw = dst_clk();
#endif
      pf_sync(kBarFull + s, THR);
#ifdef PLUS_DELTA_STAMP
      tp = dst_clk(), acc[1] += tp - tw;
#endif
      for (int i = 0; i < n; i++) {
        const Row& rw = sm.rows[s][i];
        const float e = rw.sc[Row::EG];
        const float4 ee[4] = {make_float4(e, e, e, e), make_float4(e, e, e, e), make_float4(e, e, e, e),
                              make_float4(e, e, e, e)};
        float o[RM];
#ifdef PLUS_DELTA_STAMP
        const unsigned ts = tp;
        if (mode == 2) {
#pragma unroll
          for (int m = 0; m < RM; m++) o[m] = 0.f;
        } else {
          prod_token_st<P, RM, R>(S, rw.q, rw.k, ee, rw.sc, sm.vs[s][i], rb, p, o, tp, acc);
        }
#else
        prod_token<P, false, RM, R>(S, rw.q, rw.k, ee, rw.sc, sm.vs[s][i], rb, p, nullptr, o);
#endif
        if (p == 0) {
#pragma unroll
          for (int m = 0; m < RM; m++) orow[size_t(t0 + i) * HDV + 4 * m] = __float2bfloat16_rn(o[m]);
        }
#ifdef PLUS_DELTA_STAMP
        {
          const unsigned t = dst_clk();
          acc[8] += t - tp, acc[2] += t - ts, tp = t;
        }
#endif
      }
      if (c + 2 < nch) pf_arrive(kBarFree + s, THR);  // stage s read: the producers may fill it with chunk c + 2
    }
#ifdef PLUS_DELTA_STAMP
    acc[0] = dst_clk() - t_start;
    if (tid == 0) {
      unsigned* g = g_dst[blockIdx.y * gridDim.x + blockIdx.x];
#pragma unroll
      for (int i = 0; i < 9; i++) g[i] = acc[i];
    }
#endif
#pragma unroll
    for (int m = 0; m < RM; m++)
#pragma unroll
      for (int j = 0; j < 4; j++) __stcs(reinterpret_cast<float4*>(Sg + m * (4 * kD) + j * 32), S[m][j]);
  } else {
    // ---------------- producer warpgroups ----------------
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(W::kRegProd));
    const float ga = __ldg(w.a + h), gdt = __ldg(w.dt_bias + h);
    // this thread's copies of a chunk ≥ 2 (all rows t ≥ 0): made once
    int f_ro[FPT];
    const bf16* f_src[FPT];
    long f_ld[FPT];
    uint32_t f_dst[FPT], f_slot[FPT];
    bool f_big[FPT];
#pragma unroll
    for (int k = 0; k < FPT; k++) {
      const int f = pt + k * PROD;
      f_ro[k] = TC, f_src[k] = in.qkv, f_ld[k] = 0, f_dst[k] = 0, f_slot[k] = 0, f_big[k] = false;  // TC: never valid
      if (f < NF) copy_of(f, f_ro[k], f_src[k], f_ld[k], f_dst[k], f_slot[k], f_big[k]);
    }
    const int pe = pt - (PROD - 32);  // the last producer warp's lane (e^g, β): its conv pairs are the fewest
#ifdef PLUS_DELTA_STAMP
    unsigned pacc[8] = {};
    const unsigned pt_start = dst_clk();
    const int mode = g_dst_mode;
#endif
    for (int j = 0; j < nch; j++) {
#ifdef PLUS_DELTA_STAMP
      unsigned tq = dst_clk(), tn;
#define PLUS_DST_N(x) (mode == 1 && j >= 2 ? 0 : (x))  // mode 1: no preparation past chunk 1 (stale rows)
#define PLUS_DST_P(k) (tn = dst_clk(), pacc[k] += tn - tq, tq = tn)
#else
#define PLUS_DST_N(x) (x)
#define PLUS_DST_P(k) (void)0
#endif
      const int s = j & 1, bx = j % 3, n = PLUS_DST_N(nrows(j));
      cp_wait<1>();  // chunk j's copies (issued at the end of iteration j − 2; j + 1's may be in flight)
      pf_sync(kBarProd, PROD);  // chunk j's raw rows visible to every producer thread
      PLUS_DST_P(1);
      if (j >= 2) pf_sync(kBarFree + s, THR);  // the recurrence is done with chunk j − 2 (stage s)
      PLUS_DST_P(2);
      // conv + silu (dec_kernel's expression), rows 2r, 2r + 1 of a channel a thread (a window of 5 raw rows): q|k of
      // the head, own v rows
      if constexpr ((V & kPfwConv2) != 0) {  // … of two adjacent channels c, c + 1 (c even: one segment, aligned pairs)
        static_assert(std::is_same_v<typename P::ConvW, bf16> && CH % 2 == 0 && QK % 2 == 0 && VC % 2 == 0,
                      "kPfwConv2: bf16 taps, even segments");
        constexpr int CP = CH / 2;
        auto lo = [](uint32_t w) { return __uint_as_float(w << 16); };  // bf16 → fp32, exact (= bf())
        auto hi = [](uint32_t w) { return __uint_as_float(w & 0xffff0000u); };
        for (int e = pt; e < (n + 1) / 2 * CP; e += PROD) {
          const int i = 2 * (e / CP), c = 2 * (e % CP);
          const uint4 wr = *reinterpret_cast<const uint4*>(&sm.cws[c][0]);  // taps of c, then of c + 1
          const float4 wa = make_float4(lo(wr.x), hi(wr.x), lo(wr.y), hi(wr.y));
          const float4 wb = make_float4(lo(wr.z), hi(wr.z), lo(wr.w), hi(wr.w));
          const bool two = i + 1 < n;
          uint32_t r[5];
#pragma unroll
          for (int k = 0; k < 4; k++) r[k] = *reinterpret_cast<const uint32_t*>(&sm.xs[bx][i + k][c]);
          r[4] = two ? *reinterpret_cast<const uint32_t*>(&sm.xs[bx][i + 4][c]) : 0u;  // 0u: +0.f, delta_pf's x4
          float ya0, ya1, yb0, yb1;
          if constexpr (P::kConv == Conv::fma) {
            ya0 = conv_silu_fma(lo(r[0]), lo(r[1]), lo(r[2]), lo(r[3]), wa);
            ya1 = conv_silu_fma(lo(r[1]), lo(r[2]), lo(r[3]), lo(r[4]), wa);
            yb0 = conv_silu_fma(hi(r[0]), hi(r[1]), hi(r[2]), hi(r[3]), wb);
            yb1 = conv_silu_fma(hi(r[1]), hi(r[2]), hi(r[3]), hi(r[4]), wb);
          } else {
            ya0 = conv_silu_bfp(lo(r[0]), lo(r[1]), lo(r[2]), lo(r[3]), wa);
            ya1 = conv_silu_bfp(lo(r[1]), lo(r[2]), lo(r[3]), lo(r[4]), wa);
            yb0 = conv_silu_bfp(hi(r[0]), hi(r[1]), hi(r[2]), hi(r[3]), wb);
            yb1 = conv_silu_bfp(hi(r[1]), hi(r[2]), hi(r[3]), hi(r[4]), wb);
          }
          float* d0 = c < kD ? &sm.rows[s][i].q[c] : c < QK ? &sm.rows[s][i].k[c - kD] : &sm.vs[s][i][c - QK];
          *reinterpret_cast<float2*>(d0) = make_float2(ya0, yb0);
          if (two) {
            float* d1 = c < kD ? &sm.rows[s][i + 1].q[c] : c < QK ? &sm.rows[s][i + 1].k[c - kD] : &sm.vs[s][i + 1][c - QK];
            *reinterpret_cast<float2*>(d1) = make_float2(ya1, yb1);
          }
        }
      } else
      for (int e = pt; e < (n + 1) / 2 * CH; e += PROD) {
        const int i = 2 * (e / CH), c = e % CH;
        float4 wc;
        if constexpr (std::is_same_v<typename P::ConvW, float>) wc = *reinterpret_cast<const float4*>(sm.cws[c]);
        else wc = make_float4(bf(sm.cws[c][0]), bf(sm.cws[c][1]), bf(sm.cws[c][2]), bf(sm.cws[c][3]));
        const bool two = i + 1 < n;
        const float x0 = bf(sm.xs[bx][i][c]), x1 = bf(sm.xs[bx][i + 1][c]), x2 = bf(sm.xs[bx][i + 2][c]),
                    x3 = bf(sm.xs[bx][i + 3][c]), x4 = two ? bf(sm.xs[bx][i + 4][c]) : 0.f;
        float y0, y1;
        if constexpr (P::kConv == Conv::fma) {
          y0 = conv_silu_fma(x0, x1, x2, x3, wc), y1 = conv_silu_fma(x1, x2, x3, x4, wc);
        } else {
          y0 = conv_silu_bfp(x0, x1, x2, x3, wc), y1 = conv_silu_bfp(x1, x2, x3, x4, wc);
        }
        float* d0 = c < kD ? &sm.rows[s][i].q[c] : c < QK ? &sm.rows[s][i].k[c - kD] : &sm.vs[s][i][c - QK];
        float* d1 = c < kD ? &sm.rows[s][i + 1].q[c] : c < QK ? &sm.rows[s][i + 1].k[c - kD] : &sm.vs[s][i + 1][c - QK];
        *d0 = y0;
        if (two) *d1 = y1;
      }
      if (pe >= 0) {  // e^g and β of the chunk's rows (dec_kernel's expressions)
        if (pe < n) sm.rows[s][pe].sc[Row::EG] = decay<P>(word_bf(sm.aws[bx][pe], h), gdt, ga);
        for (int e = pe; e < n * U; e += 32) {
          const int i = e / U, u = e % U;
          sm.rows[s][i].sc[u] = beta_of<P>(word_bf(sm.bws[bx][i][u], h * U + u));
        }
      }
      pf_sync(kBarProd, PROD);
      PLUS_DST_P(3);
      // l2norm (l2_gram's expressions), a (row, vector) a warp
      for (int task = pw; task < n * NV; task += W::PRODW) {
        const int i = task / NV, vv = task % NV;
        float* vec = vv == 0 ? sm.rows[s][i].q : sm.rows[s][i].k + (vv - 1) * kD;
        float4 x = reinterpret_cast<float4*>(vec)[lane];
        if constexpr (P::kL2 == L2::div) {
          const float nx = sqrtf(warp_sum(dot4(x, x)) + P::kL2Eps);
          if (vv == 0) {
            x.x = x.x / nx * kQScale, x.y = x.y / nx * kQScale, x.z = x.z / nx * kQScale, x.w = x.w / nx * kQScale;
          } else {
            x.x /= nx, x.y /= nx, x.z /= nx, x.w /= nx;
          }
        } else if constexpr (P::kL2 == L2::rsq) {
          const float rx = rsqrtf(warp_sum(dot4(x, x)) + P::kL2Eps);
          if (vv == 0) {
            x.x = x.x * rx * kQScale, x.y = x.y * rx * kQScale, x.z = x.z * rx * kQScale, x.w = x.w * rx * kQScale;
          } else {
            x.x *= rx, x.y *= rx, x.z *= rx, x.w *= rx;
          }
        } else {  // L2::cake (l2_gram's)
          l2_apply<P>(x, warp_sum(dot4(x, x)), vv == 0);
        }
        reinterpret_cast<float4*>(vec)[lane] = x;
      }
      pf_sync(kBarProd, PROD);
      PLUS_DST_P(4);
      // Gram scalars (l2_gram's warp_sum(dot4(·, ·)) on the normalized vectors), a (row, scalar) a warp
      for (int task = pw; task < n * NGS; task += W::PRODW) {
        const int i = task / NGS, gs = task % NGS;
        int a = 0, bb, idx;  // k̂_a·k̂_bb (a < bb, l2_gram's order) or q̂·k̂_bb
        if (gs < K::NG) {
          int t = gs;
          while (t >= U - 1 - a) t -= U - 1 - a, a++;
          bb = a + 1 + t, idx = K::gi(a, bb);
        } else {
          bb = gs - K::NG, idx = K::qi(bb);
        }
        const float4 kb = reinterpret_cast<const float4*>(sm.rows[s][i].k + bb * kD)[lane];
        const float4 ka = gs < K::NG ? reinterpret_cast<const float4*>(sm.rows[s][i].k + a * kD)[lane]
                                     : reinterpret_cast<const float4*>(sm.rows[s][i].q)[lane];
        const float v = warp_sum(dot4(ka, kb));
        if (lane == 0) sm.rows[s][i].sc[idx] = v;
      }
      PLUS_DST_P(5);
      pf_arrive(kBarFull + s, THR);  // stage s of chunk j written (by this thread): the recurrence may read it
      if (j + 2 < nch) {  // chunk j + 2 into ring slot (j + 2) % 3 = chunk j − 1's (read by its conv, before this point)
        const int t0 = (j + 2) * TC, n2 = nrows(j + 2), sl = (j + 2) % 3;
#pragma unroll
        for (int k = 0; k < FPT; k++)
          if (f_ro[k] < n2)
            cpa(f_dst[k] + uint32_t(sl) * f_slot[k], f_src[k] + size_t(row0 + t0 + f_ro[k]) * f_ld[k], f_big[k]);
      }
      cp_commit();  // one group an iteration (maybe empty)
      PLUS_DST_P(6);
    }
#undef PLUS_DST_P
#undef PLUS_DST_N
#ifdef PLUS_DELTA_STAMP
    pacc[0] = dst_clk() - pt_start;
    if (lane == 0 && (pw == 0 || pw == W::PRODW - 1)) {
      unsigned* g = g_dst[blockIdx.y * gridDim.x + blockIdx.x] + (pw == 0 ? 16 : 24);
#pragma unroll
      for (int i = 0; i < 7; i++) g[i] = pacc[i];
    }
#endif
    {  // new conv state = x(T−3 … T−1) = rows n … n+2 of the last chunk (q|k by cluster rank 0, v rows by their owner)
      const int bx = (nch - 1) % 3, n = nrows(nch - 1);
      for (int i = pt; i < 3 * (CH / 8); i += PROD) {
        const int s = i / (CH / 8), c = (i % (CH / 8)) * 8;
        if (c >= QK || cr == 0)
          *reinterpret_cast<uint4*>(st.conv + size_t(s) * K::QKV + chan(c)) =
              *reinterpret_cast<const uint4*>(&sm.xs[bx][n + s][c]);
      }
    }
  }
  cl_arrive(), cl_wait();  // the cluster's CTAs stay until all are done (the start barrier's counterpart)
}

// The gated RMSNorm in place: core [M][H·DV] holds o (bf16) and receives the output; o_tap gets o first (if set).
template <class P>
__global__ void __launch_bounds__(256) pfw_norm_kernel(Consts<P> w, In in, bf16* __restrict__ core,
                                                        bf16* __restrict__ o_tap, int M) {
  using K = Shape<P>;
  constexpr int DV = K::DV, R0 = K::R, E = DV / 32;
  static_assert(DV % 32 == 0 && R0 % 32 == 0, "pfw_norm: rows");
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= M * K::H) return;  // warp-uniform
  const int m = wid / K::H, h = wid % K::H;
  bf16* orow = core + size_t(m) * (K::H * DV) + h * DV;
  const bf16* zrow = in.z + size_t(m) * in.ld_z + h * DV;
  const bf16* nwh = w.norm_w + (K::NWH ? h * DV : 0);
  float o[E], z[E], x[E];
#pragma unroll
  for (int e = 0; e < E; e++) {
    o[e] = bf(orow[lane + 32 * e]), z[e] = bf(zrow[lane + 32 * e]);
    x[e] = gate_in<P>(o[e], z[e]);
  }
  float tot = 0.f;  // delta_pf's slices (R0 rows each): Σ fmaf over r = lane, lane + 32 …, warp_sum, in slice order
#pragma unroll
  for (int sl = 0; sl < DV / R0; sl++) {
    float a = 0.f;
#pragma unroll
    for (int r = 0; r < R0 / 32; r++) a = fmaf(x[sl * (R0 / 32) + r], x[sl * (R0 / 32) + r], a);
    tot += warp_sum(a);
  }
  const float rstd = rsqrtf(tot / float(DV) + P::kNormEps);
#pragma unroll
  for (int e = 0; e < E; e++) {
    const int r = lane + 32 * e;
    if (o_tap) o_tap[size_t(m) * (K::H * DV) + h * DV + r] = orow[r];
    if constexpr (K::OG == OGate::silu_before)  // gate_out = ((o·(z·σ(z)))·rstd)·w = (x·rstd)·w
      orow[r] = __float2bfloat16_rn(x[e] * rstd * bf(nwh[r]));
    else orow[r] = __float2bfloat16_rn(gate_out<P>(o[e], z[e], rstd, bf(nwh[r])));
  }
}

// One layer, B sequences (seq_start [B+1], states [B] device), M rows: the recurrence (a head on NC CTAs) writes o to
// core, then the norm. Opts in to its shared memory on the first call (make that call outside a graph capture, e.g. at
// warm-up). Needs H·B clusters of NC co-resident for the speed (one wave); the result does not depend on it.
template <class P, int NC, int V>
void launch_pfw_v(const Consts<P>& w, const In& in, bf16* core, bf16* o_tap, State* const* states,
                  const int* seq_start, int B, int M, cudaStream_t s) {
  using W = PfwShape<P, NC>;
  constexpr int smem = int(sizeof(PfwSmem<P, NC>));
  static_assert(smem <= kSmemBlock, "delta_pfw: shared memory");
  static const bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(pfw_kernel<P, NC, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)attr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(P::kH * NC, B);
  cfg.blockDim = dim3(W::THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = NC, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
#ifdef PLUS_DELTA_STAMP
  const int dmode = dst_begin();
#endif
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, pfw_kernel<P, NC, V>, w, in, core, states, seq_start));
#ifdef PLUS_DELTA_STAMP
  dst_end(dmode, P::kH * NC * B, NC, P::kH, B == 1 ? M : -1, W::TC);
#endif
  const int warps = M * P::kH;
  pfw_norm_kernel<P><<<(warps + 7) / 8, 256, 0, s>>>(w, in, core, o_tap, M);
  CUDA_CHECK(cudaGetLastError());
}
// v: the variant (kPfwConv2; 0 = the base form)
template <class P, int NC>
void launch_pfw(const Consts<P>& w, const In& in, bf16* core, bf16* o_tap, State* const* states, const int* seq_start,
                int B, int M, cudaStream_t s, int v = 0) {
  if (B <= 0 || M <= 0) return;
  if (v & kPfwConv2) return launch_pfw_v<P, NC, kPfwConv2>(w, in, core, o_tap, states, seq_start, B, M, s);
  launch_pfw_v<P, NC, 0>(w, in, core, o_tap, states, seq_start, B, M, s);
}

}  // namespace delta
}  // namespace PLUS_NS
