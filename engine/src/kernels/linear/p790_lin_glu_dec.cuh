// p790_lin_glu_dec.cuh — P790 lin12_glu_dec (default off): decode / verify (M ≤ 32) SwiGLU gate and up Lins (same n, k,
// split, decode format) as one launch with silu_mul's arithmetic in the store — instead of lin_forward_parts (P671: the
// two Lins' row blocks side by side) + misc.cu's silu_mul pass. Included by linear.cu inside its anonymous namespace,
// after p114_lin_pair.cuh (Fmt, cp16, cp16z, cp_commit, cp_wait, mma, p013, p114::Geo / fmt_of / ck_of).
//
// A CTA of W warps holds W / 2 16-row tiles of the gate and the same W / 2 tiles of the up (warp w < W / 2: gate tile
// blk · W / 2 + w; w ≥ W / 2: the up's tile of the same rows) over one K split; the splits are a cluster along y, as P114.
// Per warp the base's work (p114 k_lin / lin_kernel): one 16-row tile of one K split, the same shared-memory staging
// of weights and x pieces, the same unpacking (P013) and the same MMAs in the same order into one fp32 accumulator;
// the split partials summed in rank order v = P0 + P1 + … through the cluster's shared memory. The store takes the
// gate's and the up's sums of one (row, column), rounds each to bf16 as lin_forward does, and writes
// out = bf16(bf16(g / (1 + e^-g)) · u) — misc.cu k_silu_mul's operations on those bf16 values: every output bitwise
// lin_forward(G), lin_forward(U), silu_mul.
#pragma once

namespace p790 {

struct Args {
  const uint8_t *wg, *wu;    // kernel-layout weights (12-bit copy or bf16) of the gate / up
  const uint8_t *pbg, *pbu;  // P013 row bases
  const uint32_t *xog, *xou; // P013 per tile exception offsets
  const uint32_t *xeg, *xeu; // P013 exceptions
  const bf16* x;             // [M, K]
  bf16* y;                   // [M, ldy]
  int n, ldy, M, K, KB, kb_split;
};

template <int FMT, int NT, class C, int CK>
__global__ void __launch_bounds__(C::THREADS) k_glu(Args a) {
  constexpr int TB = Fmt<FMT>::TB, HW = C::WARPS / 2, HR = 16 * HW;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int S = gridDim.y, kb0 = blockIdx.y * a.kb_split, nch = a.kb_split / CK;
  const size_t tile0 = size_t(blockIdx.x) * HW;  // this CTA's first tile of each Lin

  auto load_w = [&](int c, int buf) {
    uint8_t* st = sm + buf * C::STAGE;
    const int kb = kb0 + c * CK;
#pragma unroll
    for (int p = tid; p < C::WST / 16; p += C::THREADS) {  // warp slot p / PT: its tile's CK·TB contiguous bytes
      const int wi = p / C::PT;
      const uint8_t* w = wi < HW ? a.wg : a.wu;
      cp16(st + p * 16, w + ((tile0 + wi % HW) * a.KB + kb) * TB + (p % C::PT) * 16);
    }
  };
  auto load_x = [&](int c, int buf, auto sync) {  // p114 k_lin's pieces: p = (kbl·NT + nt)·32 + lane'
    uint8_t* st = sm + buf * C::STAGE;
    const int kb = kb0 + c * CK;
#pragma unroll
    for (int p = tid; p < NT * CK * 32; p += C::THREADS) {
      const int ln = p & 31, nt = (p >> 5) % NT, kbl = (p >> 5) / NT, m = nt * 8 + (ln >> 2);
      const bf16* src = a.x + size_t(min(m, a.M - 1)) * a.K + (kb + kbl) * 32 + (ln & 3) * 8;
      if constexpr (decltype(sync)::value)
        *reinterpret_cast<uint4*>(st + C::WST + p * 16) = m < a.M ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
      else
        cp16z(st + C::WST + p * 16, src, m < a.M);
    }
  };

  // 1. the weights of the first ST − 1 stages (they do not depend on the previous kernel)
#pragma unroll
  for (int i = 0; i < C::ST - 1; i++) {
    if (i < nch) load_w(i, i);
    cp_commit();
  }

  // 2. P013: this warp's row bases and exceptions (its own Lin)
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  const bool up = warp >= HW;
  const uint32_t* xe = up ? a.xeu : a.xeg;
  [[maybe_unused]] uint32_t bb0 = 0, bb1 = 0;
  [[maybe_unused]] p013::Exc ex;
  if constexpr (FMT == kPack12) {
    const int T = int(tile0) + warp % HW;
    const uint8_t* pb = up ? a.pbu : a.pbg;
    bb0 = pb[16 * T + g] * 0x01010101u, bb1 = pb[16 * T + g + 8] * 0x01010101u;
    ex.init(up ? a.xou : a.xog, xe, T, kb0, lane);
  }

  // 3. griddepcontrol.wait (a no-op without a programmatic launch), then the activation; the warp's next ST − 1 chunks
  //    into L2 meanwhile (P061's order, as p114 k_lin)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  if (lane == 0 && nch > C::ST - 1) {
    const int c0 = C::ST - 1, nc = min(nch - c0, C::ST - 1);
    const uint8_t* p = (up ? a.wu : a.wg) + ((tile0 + warp % HW) * a.KB + kb0 + c0 * CK) * TB;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(uint32_t(nc * CK * TB)) : "memory");
  }
#pragma unroll
  for (int i = 0; i < C::ST - 1; i++)
    if (i < nch) load_x(i, i, std::true_type{});

  // 4. the chain — lin_kernel's loop
  for (int c = 0; c < nch; c++) {
    cp_wait<C::ST - 2>();
    __syncthreads();
    if (c + C::ST - 1 < nch) {
      load_w(c + C::ST - 1, (c + C::ST - 1) % C::ST);
      load_x(c + C::ST - 1, (c + C::ST - 1) % C::ST, std::false_type{});
    }
    cp_commit();
    const uint8_t* st = sm + (c % C::ST) * C::STAGE;
#pragma unroll
    for (int kbl = 0; kbl < CK; kbl++) {
      uint32_t A0[4], A1[4];
      if constexpr (FMT == kPack12) {
        const uint8_t* b = st + (warp * CK + kbl) * TB;
        const uint4 lo = *reinterpret_cast<const uint4*>(b + lane * 16);
        const uint2 nb = *reinterpret_cast<const uint2*>(b + 512 + lane * 8);
        uint32_t w[8];
        p013::unpack8(lo.x, lo.y, nb.x, bb0, w);
        p013::unpack8(lo.z, lo.w, nb.y, bb1, w + 4);
        const int kb = kb0 + c * CK + kbl;
        if (kb == int(ex.nk)) ex.apply(xe, kb, lane, w);
        A0[0] = w[0], A0[1] = w[4], A0[2] = w[1], A0[3] = w[5];
        A1[0] = w[2], A1[1] = w[6], A1[2] = w[3], A1[3] = w[7];
      } else {
        const uint8_t* b = st + (warp * CK + kbl) * TB;
        const uint4 u = *reinterpret_cast<const uint4*>(b + lane * 16), v = *reinterpret_cast<const uint4*>(b + 512 + lane * 16);
        A0[0] = u.x, A0[1] = v.x, A0[2] = u.y, A0[3] = v.y;
        A1[0] = u.z, A1[1] = v.z, A1[2] = u.w, A1[3] = v.w;
      }
      uint4 xv[NT];
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
        xv[nt] = *reinterpret_cast<const uint4*>(st + C::WST + ((kbl * NT + nt) * 32 + lane) * 16);
#pragma unroll
      for (int nt = 0; nt < NT; nt++) mma(acc[nt], A0, xv[nt].x, xv[nt].y);  // k16 step j = 0 for all n tiles
#pragma unroll
      for (int nt = 0; nt < NT; nt++) mma(acc[nt], A1, xv[nt].z, xv[nt].w);  // then j = 1
    }
  }
  cp_wait<0>();
  __syncthreads();

  // 5. split sums in rank order through the cluster's shared memory (gate rows r < HR, up rows HR + r), then the
  //    SwiGLU of the two bf16 values
  float* Pt = reinterpret_cast<float*>(sm);
  const int r = warp * 16 + g;
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const int m = nt * 8 + 2 * t;
    Pt[m * C::PSTRIDE + r] = acc[nt][0];
    Pt[(m + 1) * C::PSTRIDE + r] = acc[nt][1];
    Pt[m * C::PSTRIDE + r + 8] = acc[nt][2];
    Pt[(m + 1) * C::PSTRIDE + r + 8] = acc[nt][3];
  }
  cg::cluster_group cl = cg::this_cluster();
  if (S > 1) cl.sync();
  else __syncthreads();
  const int n0 = int(blockIdx.x) * HR, rank = S > 1 ? int(cl.block_rank()) : 0;
  for (int i = rank * C::THREADS + tid; i < a.M * HR; i += S * C::THREADS) {  // ranks share the store work
    const int m = i / HR, rr = i % HR, o = m * C::PSTRIDE + rr;
    float vg, vu;
    if (S > 1) {
      vg = cl.map_shared_rank(Pt, 0)[o], vu = cl.map_shared_rank(Pt, 0)[o + HR];
      for (int s = 1; s < S; s++) vg += cl.map_shared_rank(Pt, s)[o], vu += cl.map_shared_rank(Pt, s)[o + HR];
    } else {
      vg = Pt[o], vu = Pt[o + HR];
    }
    if (n0 + rr < a.n) {
      const float gx = __bfloat162float(__float2bfloat16_rn(vg)), ux = __bfloat162float(__float2bfloat16_rn(vu));
      const float sl = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(gx, __fadd_rn(1.f, expf(-gx)))));
      a.y[size_t(m) * a.ldy + n0 + rr] = __float2bfloat16_rn(__fmul_rn(sl, ux));
    }
  }
  if (S > 1) cl.sync();  // keep shared memory alive until every rank has read it
}

int g_warps = 0;  // tests (lin_glu_dec_warps): 2 or 4 warps a CTA (0: the rule in forward)

template <int FMT, int NT, int CK, int W>
void launch(const Args& a, const Lin& G, cudaStream_t s) {
  using C = p114::Geo<FMT, NT, CK, W>;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G.npad / (16 * (W / 2)), G.split);
  cfg.blockDim = dim3(C::THREADS);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = s;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (G.split > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = 1, at[na].val.clusterDim.y = G.split, at[na].val.clusterDim.z = 1;
    na++;
  }
  if (patch::on(patch::lin_pdl)) {  // P061: a programmatic dependent, as P114 / the base at M ≤ 32
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_glu<FMT, NT, C, CK>, a));
}

template <int FMT, int NT, int CK>
void set_smem1() {
  CUDA_CHECK(cudaFuncSetAttribute(k_glu<FMT, NT, p114::Geo<FMT, NT, CK, 2>, CK>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, p114::Geo<FMT, NT, CK, 2>::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(k_glu<FMT, NT, p114::Geo<FMT, NT, CK, 4>, CK>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, p114::Geo<FMT, NT, CK, 4>::SMEM));
}
template <int FMT, int CK, int... I>
void set_smem(std::integer_sequence<int, I...>) {
  (set_smem1<FMT, I + 1, CK>(), ...);
}
void init() {
  constexpr auto nts = std::make_integer_sequence<int, 4>{};  // NT 1 … 4 (≤ 32 rows)
  set_smem<kPack12, 4>(nts), set_smem<kPack12, 2>(nts), set_smem<WMat::BF16, 2>(nts);
}

// G and U as one launch here? M ≤ 32; the same decode format (p114::fmt_of), n, npad (a multiple of 32), k, split and
// chunk size; one wave of 4-warp CTAs (2 an SM)
inline bool takes(const Lin& G, const Lin& U, int M) {
  if (M < 1 || M > 32) return false;
  const int f = p114::fmt_of(G);
  if (f < 0 || p114::fmt_of(U) != f || G.n != U.n || G.npad != U.npad || G.k != U.k || G.split != U.split ||
      p114::ck_of(G, f) != p114::ck_of(U, f) || G.npad % 32)
    return false;
  return G.npad / 32 * G.split <= 2 * p114::g_sms;
}

void forward(const Lin& G, const Lin& U, const bf16* x, bf16* y, int M, cudaStream_t s) {
  const int f = p114::fmt_of(G), ck = p114::ck_of(G, f);
  // two-warp CTAs at ≤ 8 rows (gate ‖ up 768 × 3072 split 2: 96 CTAs; four-warp 48 at more rows) — measured
  // (test_moe_dec u1: the block µs a layer at 1 / 5 / 8 rows −2.5 / −3.5 / −4.3 with two, −1.0 / −1.2 / −2.0 with four;
  // 32 rows +0.7 / −0.2)
  const int w = g_warps ? (g_warps == 2 || G.npad % 64 ? 2 : 4) : (M <= 8 || G.npad % 64 ? 2 : 4);
  Args a{};
  const bool pk = f == kPack12;
  a.wg = pk ? G.pk : static_cast<const uint8_t*>(G.w), a.wu = pk ? U.pk : static_cast<const uint8_t*>(U.w);
  a.pbg = G.pk_base, a.pbu = U.pk_base, a.xog = G.pk_xo, a.xou = U.pk_xo, a.xeg = G.pk_x, a.xeu = U.pk_x;
  a.x = x, a.y = y, a.n = G.n, a.ldy = G.n, a.M = M, a.K = G.k, a.KB = G.k / 32, a.kb_split = G.k / 32 / G.split;
  auto go = [&](auto nt) {
    constexpr int NT = decltype(nt)::value;
    auto by_w = [&](auto fmt, auto ckc) {
      constexpr int FM = decltype(fmt)::value, CK = decltype(ckc)::value;
      if (w == 2) launch<FM, NT, CK, 2>(a, G, s);
      else launch<FM, NT, CK, 4>(a, G, s);
    };
    if (pk && ck == 4) by_w(std::integral_constant<int, kPack12>{}, std::integral_constant<int, 4>{});
    else if (pk) by_w(std::integral_constant<int, kPack12>{}, std::integral_constant<int, 2>{});
    else by_w(std::integral_constant<int, WMat::BF16>{}, std::integral_constant<int, 2>{});
  };
  switch ((M + 7) / 8) {
    case 1: return go(std::integral_constant<int, 1>{});
    case 2: return go(std::integral_constant<int, 2>{});
    case 3: return go(std::integral_constant<int, 3>{});
    default: return go(std::integral_constant<int, 4>{});
  }
}

}  // namespace p790
