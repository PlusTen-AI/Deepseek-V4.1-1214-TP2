// p4754_route_tc.cuh — P4754 moe_route_tc (a fragment of moe.cu's anonymous namespace): the prompt kind's router
// logits on the tensor cores, in a prefill rule whose fp64 error is not above the dec chain's.
//
// lp[t][h][e] (each half h's 2560 k, as the base) = Σ_{q=0..4} S_q (in q order, fp32 add RN from 0),
//   S_q = Σ_{r=0..3} G_{4q+r},  G_i = Σ_{j=0..7} M_{8i+j},  M_k = one bf16 mma.m16n8k16 from 0 over k16 tile k (fp32)
// — 160 single-MMA partials of 16 k, summed in k order by three RN levels (128 k, 512 k, the half). The products are
// the base's (bf16 × bf16, exact); only the sum order differs: the prefill rule (P1308's kind), not the dec chain's bits.
// Why this order (CPU emulation, the tensor core's k16 sum as exact-then-truncated to fp32, which reproduces the measured
// rms of the base and of a plain MMA chain): |logit − fp64| / (u · Σ|x·w|) rms, random rows / rows with outlier channels:
// dec chain 0.044 / 0.089; MMA chains of 64 k summed in order 0.071 / 0.130 (measured on GB10: 0.070 / 0.110 — 1.6× the
// base: rejected); this order 0.043 / 0.077.
// Row-wise and batch invariant (a row's sums never depend on the others), deterministic.
// CTA = 128 rows × 64 experts × one half: blockIdx.x = expert block × 2 + half (fastest: a row tile's 12 CTAs run
// together, so its x rows come from DRAM once), blockIdx.y = row tile; 16 warps of 32 rows × 16 experts; x and the
// router rows staged in 64-k chunks through 4 buffers (16-B pieces XOR-swizzled by row), one CTA an SM.
constexpr int kRtM = 128, kRtN = 64, kRtK = 64, kRtST = 4, kRtT = 512;
constexpr int kRtStage = (kRtM + kRtN) * kRtK;      // halves a stage (24 KiB)
constexpr int kRtSmem = kRtST * kRtStage * 2;       // 98,304 B (the opt-in: moe_scratch)
static_assert(kHalf % (8 * kRtK) == 0 && kHalf / (8 * kRtK) == 5, "five 512-k sums a half");
__device__ __forceinline__ int rt_at(int row, int k) { return row * 64 + (((k >> 3) ^ (row & 7)) << 3) + (k & 7); }
__device__ __forceinline__ void mma_bf16_0(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {  // from 0
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%10,%10,%10,%10};\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.f));
}
__device__ __forceinline__ void ldsm4u(uint32_t (&a)[4], const uint16_t* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(s));
}
__global__ void __launch_bounds__(kRtT, 1) k_router_tc(const bf16* __restrict__ x, const bf16* __restrict__ wr, int T,
                                                       int E, float* __restrict__ lp) {
  extern __shared__ __align__(128) uint16_t rts[];
  constexpr int NC = kHalf / kRtK;  // 40 chunks of 64 k a half
  pdl_wait();
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int h = blockIdx.x & 1, e0 = (blockIdx.x >> 1) * kRtN, t0 = blockIdx.y * kRtM, k0 = h * kHalf;
  const int wm = (warp >> 2) * 32, wn = (warp & 3) * 16;
  auto stage = [&](int c) {  // chunk c into buffer c % ST: x 128 × 128 B, w 64 × 128 B (1536 pieces, 3 a thread)
    uint16_t* X = rts + (c % kRtST) * kRtStage;
    uint16_t* W = X + kRtM * kRtK;
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      const int s = q * kRtT + threadIdx.x, r = s >> 3, p = s & 7;
      if (r < kRtM)
        cp16(X + rt_at(r, p * 8), x + size_t(min(t0 + r, T - 1)) * H + k0 + c * kRtK + p * 8, true);
      else
        cp16(W + rt_at(r - kRtM, p * 8), wr + size_t(e0 + r - kRtM) * H + k0 + c * kRtK + p * 8, true);
    }
    cp_commit();
  };
  float gs[2][2][4] = {}, ss[2][2][4] = {}, run[2][2][4] = {};  // [m16][n8][4]: the 128-k, 512-k and half sums
#pragma unroll
  for (int c = 0; c < kRtST - 1; ++c) stage(c);
  for (int c = 0; c < NC; ++c) {
    cp_wait<kRtST - 2>();  // chunk c landed
    __syncthreads();       // visible to all; every warp done with chunk c − 1's buffer
    if (c + kRtST - 1 < NC) stage(c + kRtST - 1);
    else cp_commit();
    const uint16_t* X = rts + (c % kRtST) * kRtStage;
    const uint16_t* W = X + kRtM * kRtK;
#pragma unroll
    for (int kk = 0; kk < kRtK / 16; ++kk) {
      uint32_t af[2][4], bw[4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) ldsm4u(af[mi], X + rt_at(wm + 16 * mi + (lane & 15), 16 * kk + (lane >> 4) * 8));
      ldsm4u(bw, W + rt_at(wn + (lane & 7) + ((lane >> 4) << 3), 16 * kk + ((lane >> 3) & 1) * 8));
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          const uint32_t b[2] = {bw[2 * ni], bw[2 * ni + 1]};
          float d[4];
          mma_bf16_0(d, af[mi], b);
#pragma unroll
          for (int q = 0; q < 4; ++q) gs[mi][ni][q] = __fadd_rn(gs[mi][ni][q], d[q]);
        }
    }
    if (c & 1) {  // 128 k: G into S
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
          for (int q = 0; q < 4; ++q) ss[mi][ni][q] = __fadd_rn(ss[mi][ni][q], gs[mi][ni][q]), gs[mi][ni][q] = 0.f;
      if ((c & 7) == 7) {  // 512 k: S into the half's sum
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) run[mi][ni][q] = __fadd_rn(run[mi][ni][q], ss[mi][ni][q]), ss[mi][ni][q] = 0.f;
      }
    }
  }
  cp_wait<0>();
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int r0 = t0 + wm + 16 * mi + g, e = e0 + wn + 8 * ni + 2 * t;
      if (r0 < T)
        *reinterpret_cast<float2*>(lp + (size_t(r0) * 2 + h) * E + e) = make_float2(run[mi][ni][0], run[mi][ni][1]);
      if (r0 + 8 < T)
        *reinterpret_cast<float2*>(lp + (size_t(r0 + 8) * 2 + h) * E + e) = make_float2(run[mi][ni][2], run[mi][ni][3]);
    }
}
