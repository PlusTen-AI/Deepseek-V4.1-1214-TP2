// fitq_stripe.cuh — P1432 fitq_stripe: fitq_linear_n groups of 1 … 32 rows (A16) with one CTA a 128-column block over
// the whole k, each warp its 16-column stripe (included by fitq_impl.cuh inside namespace fdk; a model turns it on around
// a call with fitq_stripe — off by default).
// The shape of Mia's decode in-proj (ref nemochonk-engine fitq_kernels.cu fitq_a8_imma_decode_n128_kernel: grid N/128,
// 256 threads, a warp a 16-column stripe over the whole K, ~20 KB shared memory, few registers) with the library's A16
// arithmetic: a group's grid is its column blocks (the Flash TP2 GDP input: 120 CTAs instead of fk_k's 720 split CTAs)
// and a CTA's footprint leaves an SM room for a routed-expert CTA (k_gemm_dec_fq: 118 registers, 18 KB) beside it.
//   1. rot_n (fdk's, programmatic dependent: this kernel launches at once): every member's rows once into ws as A
//      fragments [k tile][row tiles][32 lanes] uint4 (run_n's layout and bits);
//   2. gemm_st: CTA = a member's 128-column block nb; warp w = column tile 8 nb + w over all k tiles in order. The
//      weights through one ring a CTA of NST stages × 4 k rows of the block (the 8 warps' tiles side by side, as in
//      memory): thread 0 copies each row by one bulk copy (1280 bytes from a 128-byte line for fq5) onto the stage's
//      full mbarrier — the first NST − 1 stages before griddepcontrol.wait — and refills a slot once the 8 warps left it
//      (its empty mbarrier: one arrival a warp): gemm_wc's copies without its producer warp. (Mia's ring a warp of 16-byte
//      cp.async streamed at 1.2–1.3× the default call here — her pack keeps a warp's K128 run in its own lines, in ours a
//      warp's 160-byte tile shares lines with its neighbours' —, 0.93–1.08× with the CTA's rows requested into L2 ahead
//      too, the bulk ring 0.89–1.03×: test_fitq_stripe.py u1 … u3.) The A fragments of the next stage prefetched into L1
//      (the CTA's 8 warps read the same ones there). A tile: FTile::frag16s from shared memory (the same words, the same
//      fp16 values) as the turned MMA's A (gemm_wc's form: the tile's 16 outputs × 16 k, B = 8 rows of rot_n's
//      fragments — ⌈M / 8⌉ MMAs a tile, each output the same products at the same k positions into the same chain).
//      Sums dec_k serial's / gemm_wc's: per 128-block a chain from +0, per K1024 split T = ((+0 + c_0) + c_1) + … in
//      registers, v = ((+0 + T_0) + T_1) + … in the lane's shared-memory slots of the CTA's totals — fin_n's / fk_k's
//      last-CTA sum over the splits in the same order, so no split partials and no counters;
//   3. a warp a row's 128 columns of the totals: epi (the same epilogue).
// Same operands, chains and sums as fk_k (≤ 16 rows) and rot_n + gemm_n2 + fin_n (17 … 32): the same bits
// (test_fitq_stripe.py: every output == the default call's at M 1 … 32).
namespace dst {
constexpr int kVS = 132;  // fp32 row stride of the totals in shared memory
// the rule's ring: 4 k rows a stage, 4 stages at ≤ 16 rows (20 KB: 3 … 4 CTAs an SM with the totals), 3 above (15 KB:
// 3 CTAs an SM at 80 registers where 4 stages leave room for 2 — M 24 265.5 against 322.9 µs, test_fitq_stripe.py u4 / u3)
constexpr int kTps = 4, kNstLo = 4, kNstHi = 3;
struct Mb {
  const uint32_t* t;  // streams [in/16][out/16][W]
  const uint4* xf;    // rot_n's fragments [in/16][mt][32]
  Args e;             // the epilogue's (s_row, unit, sout, rot, omode, y, ldy, g2), out, M
};
struct ArgsS {
  Mb m[kMaxN];
  int c0[kMaxN + 1];  // the members' first CTAs (= their first 128-column blocks)
  int n, KT;          // members, k tiles
};
__device__ __forceinline__ void cp16(uint32_t s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void pf_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];\n" ::"l"(p)); }
template <int CODE, int NST, int TPS, bool BULK>
constexpr int smem(int M) {  // the rings, then the totals [M][kVS] (BULK: then its 2 · NST mbarriers)
  return 8 * NST * TPS * Code<CODE>::W * 4 + M * kVS * 4 + (BULK ? 2 * NST * 8 : 0);
}
}  // namespace dst

// NJ = ⌈M / 8⌉ (8-row MMA columns), NST stages of TPS k rows; ≤ 16 rows ≤ 64 registers (4 CTAs an SM), 17 … 32 rows ≤ 80
// (3). The totals v live in shared memory (each lane's slots of [row][kVS], from +0, += T at a split's end): the registers
// hold the block chains c and the split's T only. BULK: the CTA's bulk-copy ring (the rule's); else (tests, form 1) a
// ring a warp of its own tiles by 16-byte cp.async, PFA: thread 0 then requests the CTA's k rows (8 tiles, contiguous)
// into L2 PFA rows ahead of the ring's copies of them (fk_k's l2pf; 0: none)
template <int CODE, int NJ, int NST, int TPS, int PFA, bool BULK>
__global__ void __launch_bounds__(kThreads, NJ <= 2 ? 4 : 3) gemm_st(const __grid_constant__ dst::ArgsS an) {
  using FT = FTile<CODE>;
  constexpr int W = Code<CODE>::W, MT = (NJ + 1) / 2, CPT = W / 4, SW = TPS * W, CH = TPS * CPT;
  static_assert(W % 4 == 0 && 8 % TPS == 0 && NST >= 2, "16-byte chunks; whole stages a block");
  extern __shared__ __align__(16) uint32_t smst[];
  const int bx = int(blockIdx.x);
  int mi = 0;
#pragma unroll
  for (int j = 1; j < kMaxN; ++j)
    if (j < an.n && bx >= an.c0[j]) mi = j;
  const dst::Mb& a = an.m[mi];
  const int nb = bx - an.c0[mi];
  pdl_launch();  // (as gemm_n / gemm_wc: the next kernel may become resident once every CTA here has started)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int KT = an.KT, ns = KT / TPS, M = a.e.M;
  const uint32_t ks = uint32_t(a.e.out / 16) * W;                // words between k rows
  const uint32_t* tp = a.t + (size_t(nb) * 8 + warp) * W;         // this warp's tile of the block's k row 0
  const uint32_t rs = uint32_t(__cvta_generic_to_shared(smst)) + uint32_t(warp * NST * SW) * 4u;  // its ring
  constexpr int RW8 = 8 * W;  // (BULK) words of the block's k row
  uint64_t* full = reinterpret_cast<uint64_t*>(smst + 8 * NST * SW + M * dst::kVS);  // (BULK; past the totals)
  uint64_t* empty = full + NST;
  if constexpr (BULK) {
    if (threadIdx.x == 0) {
      for (int q = 0; q < NST; ++q) latent::mb_init(full + q, 1), latent::mb_init(empty + q, kWarps);
      latent::mb_fence_init();
    }
    __syncthreads();
  }
  auto issue = [&](int i) {  // stage i (k tiles TPS i … ) into slot i % NST — one commit group, empty past the end
    if constexpr (BULK) {  // (thread 0 — warp 0's tile pointer is the block's k row)
      if (i < ns) {
        const int q0 = i % NST;
        const uint32_t* src = tp + size_t(uint32_t(i) * TPS) * ks;
        if constexpr (PFA > 0) {
#pragma unroll
          for (int q = 0; q < TPS; ++q)
            if (i * TPS + PFA + q < KT) l2pf(src + size_t(uint32_t(PFA + q) * ks), RW8 * 4);
        }
        latent::mb_expect(full + q0, uint32_t(TPS * RW8 * 4));
#pragma unroll
        for (int q = 0; q < TPS; ++q)
          dws::bulk(smst + (q0 * TPS + q) * RW8, src + size_t(uint32_t(q) * ks), RW8 * 4, full + q0);
      }
      return;
    }
    if (i < ns) {
      const uint32_t* src = tp + size_t(uint32_t(i) * TPS) * ks;
      const uint32_t so = rs + uint32_t((i % NST) * SW) * 4u;
      if constexpr (PFA > 0) {  // (thread 0: warp 0's tile pointer is the block's k row)
        if (threadIdx.x == 0) {
#pragma unroll
          for (int q = 0; q < TPS; ++q)
            if (i * TPS + PFA + q < KT) l2pf(src + size_t(uint32_t(PFA + q) * ks), 8 * W * 4);
        }
      }
#pragma unroll
      for (int c0 = 0; c0 < CH; c0 += 32) {
        const int c = c0 + lane;
        if (c < CH) {
          const int d = c / CPT, p = c - d * CPT;
          dst::cp16(so + uint32_t(d * W + 4 * p) * 4u, src + size_t(uint32_t(d) * ks + 4 * p));
        }
      }
    }
    cp_commit();
  };
  if constexpr (PFA > 0)  // (rows past the prologue's copies that no stage's request reaches: from the start)
    if (threadIdx.x == 0)
      for (int r = (NST - 1) * TPS; r < min(KT, PFA); ++r) l2pf(tp + size_t(uint32_t(r) * ks), 8 * W * 4);
  if (!BULK || threadIdx.x == 0)
#pragma unroll
    for (int i = 0; i < NST - 1; ++i) issue(i);
  // this lane's slots of the totals (D of the turned MMA: d0 / d1 output g, rows 8j + 2t4 (+1); d2 / d3 output g + 8)
  float* Z = reinterpret_cast<float*>(smst + 8 * NST * SW) + warp * 16 + g;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int m = 8 * j + 2 * t4;
    if (m < M) Z[m * dst::kVS] = 0.f, Z[m * dst::kVS + 8] = 0.f;
    if (m + 1 < M) Z[(m + 1) * dst::kVS] = 0.f, Z[(m + 1) * dst::kVS + 8] = 0.f;
  }
  const FLane<CODE> L(a16_step(lane));
  pdl_wait();
  float c[NJ][4], T[NJ][4] = {};
#pragma unroll 1
  for (int i = 0; i < ns; ++i) {
    if constexpr (BULK) {  // thread 0 refills the slot of stage i − 1 once every warp left it
      if (threadIdx.x == 0 && i + NST - 1 < ns) {
        if (i >= 1) latent::mb_wait(empty + ((i - 1) % NST), uint32_t((i - 1) / NST) & 1u);
        issue(i + NST - 1);
      }
      __syncwarp();
    } else {
      issue(i + NST - 1);
    }
    if (i + 1 < ns)  // the next stage's A fragments into L1: TPS · MT · 512 bytes, 128 a lane's prefetch
#pragma unroll
      for (int l = lane; l < TPS * MT * 4; l += 32)
        dst::pf_l1(reinterpret_cast<const uint8_t*>(a.xf + size_t(i + 1) * TPS * MT * 32) + l * 128);
    if constexpr (BULK) {
      latent::mb_wait(full + (i % NST), uint32_t(i / NST) & 1u);
    } else {
      cp_wait<NST - 1>();  // (this lane's copies of stage i; the warp's after the barrier)
      __syncwarp();
    }
    constexpr int DS = BULK ? RW8 : W;  // words between the stage's k rows of this warp's tile
    const uint32_t* sp = BULK ? smst + (i % NST) * TPS * RW8 + warp * W : smst + warp * NST * SW + (i % NST) * SW;
    const uint4* xs = a.xf + size_t(i) * TPS * MT * 32 + lane;  // [k tile][MT][32]
#pragma unroll
    for (int d = 0; d < TPS; ++d) {
      const int kt = i * TPS + d;
      if ((kt & 7) == 0)  // a 128-block's first tile: its chains from +0
#pragma unroll
        for (int j = 0; j < NJ; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
      uint32_t b0[2], b1[2];
      FT::frag16s(sp + d * DS, L, lane, b0, b1);
      const uint32_t af[4] = {b0[0], b1[0], b0[1], b1[1]};
#pragma unroll
      for (int R = 0; R < MT; ++R) {
        const uint4 u = xs[(d * MT + R) * 32];
        const uint32_t r0[2] = {u.x, u.z}, r1[2] = {u.y, u.w};
        exl3::mma(c[2 * R], af, r0);
        if (2 * R + 1 < NJ) exl3::mma(c[2 * R + 1], af, r1);
      }
      if ((kt & 7) == 7) {  // a 128-block ends: T += c; a K1024 split (64 tiles) or k ends: v += T, T = +0
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) T[j][e] = __fadd_rn(T[j][e], c[j][e]);
        if (((kt + 1) & 63) == 0 || kt + 1 == KT) {
#pragma unroll
          for (int j = 0; j < NJ; ++j) {
            const int m = 8 * j + 2 * t4;
            float* z0 = Z + m * dst::kVS;
            if (m < M) z0[0] = __fadd_rn(z0[0], T[j][0]), z0[8] = __fadd_rn(z0[8], T[j][2]);
            if (m + 1 < M) z0[dst::kVS] = __fadd_rn(z0[dst::kVS], T[j][1]), z0[dst::kVS + 8] = __fadd_rn(z0[dst::kVS + 8], T[j][3]);
#pragma unroll
            for (int e = 0; e < 4; ++e) T[j][e] = 0.f;
          }
        }
      }
    }
    __syncwarp();  // (every lane's reads of the slot before its refill)
    if constexpr (BULK)
      if (lane == 0) latent::mb_arrive(empty + (i % NST));
  }
  if constexpr (!BULK) cp_wait<0>();  // (only empty groups left)
  // a warp a row: its 128 columns' epilogue on the totals
  __syncthreads();
  const float* vs = reinterpret_cast<const float*>(smst + 8 * NST * SW);
  for (int r = warp; r < M; r += kWarps) {
    const float4 p = *reinterpret_cast<const float4*>(vs + r * dst::kVS + 4 * lane);
    float vv[4] = {p.x, p.y, p.z, p.w};
    epi(a.e, vv, lane, r, nb * 128 + 4 * lane);
  }
}

int g_stripe = 0;              // fitq_stripe: the next fitq_linear_n groups by this form (0: off)
int g_st_form = 0;  // tests (fitq_test_st): the form (0 the rule's; 1 the warps' rings — FITQ_TEST_KO builds)
// the groups it takes (with fitq_stripe on): 1 … 32 rows (fitq_linear_n's checks before: A16, one code, bf16 out, ≤ 16384
// outputs, 128-column blocks), members of one k
bool st_take(const Mem* c, int n, int M) {
  if (!g_stripe || g_force != 0 || M < 1 || M > kMaxRows) return false;
  for (int i = 0; i < n; ++i)
    if (c[i].w->in != c[0].w->in || c[i].w->out % 128) return false;
  return true;
}
// launch the form (code, rows) for args g on stream s (info: no launch — its attributes into o instead)
template <int Cd, int NLO, int NHI, int TPS, int PFA, bool BULK>
void st_go(int nj, int ctas, const dst::ArgsS& g, int M, cudaStream_t s, int* o) {
  auto go = [&](auto jj) {
    constexpr int NJ = decltype(jj)::value, NST = NJ <= 2 ? NLO : NHI;
    auto k = gemm_st<Cd, NJ, NST, TPS, PFA, BULK>;
    const int sm = dst::smem<Cd, NST, TPS, BULK>(M);
    if (o) {
      cudaFuncAttributes fa{};
      CUDA_CHECK(cudaFuncGetAttributes(&fa, (const void*)k));
      int occ = 0;
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, kThreads, sm));
      o[0] = fa.numRegs, o[1] = int(fa.localSizeBytes), o[2] = sm, o[3] = occ, o[4] = int(fa.sharedSizeBytes);
      return;
    }
    launch(k, dim3(ctas), dim3(kThreads), size_t(sm), s, g);
  };
  switch (nj) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    default: go(std::integral_constant<int, 4>{}); break;  // (st_take: ≤ 32 rows)
  }
}
template <class XT>
void run_st(const Mem* c, int n, int M, cudaStream_t st, void* ws, int* info = nullptr) {
  RArgsN r{};
  dst::ArgsS g{};
  const int mt = cdiv(M, kRows), nj = cdiv(M, 8);
  char* p = static_cast<char*>(ws);
  int units = 0, ctas = 0, code = c[0].w->code;
  for (int i = 0; i < n; ++i) {
    const FitqLin& w = *c[i].w;
    uint32_t* xf = reinterpret_cast<uint32_t*>(p);  // (run_n's layout: ws_bytes_n)
    p += (ws_bytes(w, M) + 255) / 256 * 256;
    r.r[i] = RArgs{c[i].x, w.sin, xf, c[i].ldx, w.in, M, mt};
    r.u0[i] = units, units += kRows * mt * (w.in / 128);
    dst::Mb& a = g.m[i];
    a.t = w.streams, a.xf = reinterpret_cast<const uint4*>(xf);
    a.e = Args{};
    a.e.t = w.streams, a.e.s_row = w.s_row, a.e.sin = w.sin, a.e.sout = w.sout, a.e.unit = w.unit;
    a.e.in = w.in, a.e.out = w.out, a.e.M = M, a.e.ldx = c[i].ldx, a.e.ldy = c[i].ldy ? c[i].ldy : w.out;
    a.e.S = nsplit(w.in), a.e.omode = c[i].omode, a.e.rot = w.rot_out > 1, a.e.y = c[i].y, a.e.g2 = c[i].g;
    g.c0[i] = ctas, ctas += w.out / 128;
  }
  r.u0[n] = units, r.n = n, r.units = units;
  g.c0[n] = ctas, g.n = n, g.KT = c[0].w->in / 16;
  if (!info) launch(rot_n<XT>, dim3(cdiv(units, RW * RU)), dim3(32 * RW), 0, st, r);
  by_code(code, [&](auto cc) {
    constexpr int Cd = decltype(cc)::value;
#ifdef FITQ_TEST_KO  // (form 1: the warps' rings, 4 stages × 4 k tiles, the CTA's rows into L2 16 ahead — u2's best of
                     // that kind; measured and not kept, u1 … u3: the warps' copies alone (Mia's L2 evict-first + 256-byte
                     // hint or plain, 4 × 4 or 2 × 8), 2 × 8 with the L2 rows, 3 stages, the bulk ring with the L2 rows)
    if (g_st_form == 1) return st_go<Cd, 4, 4, dst::kTps, 16, false>(nj, ctas, g, M, st, info);
#endif
    st_go<Cd, dst::kNstLo, dst::kNstHi, dst::kTps, 0, true>(nj, ctas, g, M, st, info);
  });
}
