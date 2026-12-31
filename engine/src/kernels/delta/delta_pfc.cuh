// delta_pfc.cuh — the delta-rule library's chunked prefill for product-form policies with three updates a token (Mistral 5
// Nano / Flash GDP, P2966 gdp_pf_chunk): the arithmetic of cuDNN Frost's GDP prefill (NVIDIA cudnn-frontend 1.35.1
// python/cudnn/linear_attention/frost: kernel/gdn_prefill_f16.py on the num_householder-expanded timeline of
// gdp_engine.py, common/blockwise_inverse.py; Apache-2.0) — the maker's Blackwell server path (the fork's F/gdp.py
// prefills_in_cudnn) — on mma.sync bf16 (fp32 accumulate) for sm_121, where Frost's tcgen05 / TMEM kernel does not run.
// Its rounding points and dtypes are Frost's; its sum orders (MMA k order, tile split) are ours, fixed.
//
// ---- the form (one sequence, one head; S [DV][128] fp32; every product / sum fp32 unless a bf16 rounding is named) ----
// Timeline: token t's three updates are expanded positions p = 3t + u (u = 0, 1, 2); the decay sits on u = 0, the
// readout after u = 2. Chunks of 64 positions, blocks of 64 tokens (= 3 chunks), both on a grid fixed at the
// sequence's position 0 (`pos`: the rows' absolute positions) — a call that starts or ends inside a chunk takes the
// chunk with the positions outside the call neutral (k̂ = v = 0, β = 0, log decay 0), so a sequence split at multiples of
// 64 tokens gives the bits of one call, and a sequence's rows never depend on the other sequences.
//   inputs   q̂ = bf16(q·rsqrt(Σq² + eps)), k̂ = bf16(k·rsqrt(Σk² + eps)) (q, k: the conv outputs; Frost's l2norm kernel
//            stores them bf16; 128^-½ is applied later), v (the bf16 conv output), β = σ(b) fp32, g2 = log decay ·log2 e
//   chunk    cs = the chunk's inclusive scan of g2 (two 32-lane halves, Hillis–Steele shuffles, the first half's total
//            added to the second: Frost's gate warp), cp = ex2(cs), dc = ex2(cs[63] − cs)
//            M[i][j] = bf16((k̂_i·k̂_j · ex2(cs_i − cs_j)) · β_i) for j ≤ i, else 0
//            T⁻¹ = (I + strict_lower(M))⁻¹ blockwise: 8×8 diagonal blocks by Gauss–Jordan rows in fp32 → bf16; then
//            8 → 16 → 32 → 64: C ← bf16(bf16(−(D⁻¹·C)) · A⁻¹) (bf16 MMA operands, fp32 sums; C the raw M block)
//            Tβ[i][j] = bf16(T⁻¹[i][j]·β_j)
//            S_b = bf16(S) ; Y_i = bf16(v_i − bf16((k̂_i·S_b)·cp_i))  (the subtraction in bf16: sub.bf16x2)
//            U = Tβ·Y (fp32) ; dU = bf16(U·dc) ; U_b = bf16(U) ; S ← S·cp[63] + dUᵀ·k̂ (MMA onto the scaled S)
//   block    at its first chunk in the call: O_r = ((q̂_r·S_b)·ex2(ct_r))·128^-½, ct = the block's scan of the tokens'
//            g2 (same scan); per chunk c (0 … 2) of the block: A[r][j] = bf16((q̂_r·k̂_j · ex2((ct_r − ct[(64c−1)/3]) −
//            cs_j))·128^-½) for j ≤ 3r + 2 − 64c, else 0 (ct[…] = 0 for c = 0); O += A·U_b; after the block's last chunk
//            o = bf16(O) — Frost's token-domain readout of the expanded timeline (Q·S once a block, A over its chunks)
// The gated norm after it is delta_pfw's (pfw_norm_kernel). Function-level ulps (ex2 / rsqrt approximations, the
// conv's silu) are ours; the conv, β and the decay formula are the policy's (the dec kernel's expressions).
//
// ---- the kernel: grid (H × NC, B), cluster NC = one head (start / end barriers: the old q|k conv state is read by every
// CTA of the head before rank 0 writes the new one); CTA rank cr owns v rows [cr·R, cr·R + R), R = DV / NC, and
// computes the head's v-independent tiles (KK, T⁻¹, A) itself; the q̂ / k̂ preparation is shared by the cluster.
//   • 8 math warps (setmaxnreg 112), two groups after S_b: group 0 (warps 0–3) M (pairs round robin) and its inverse
//     (Frost's blockwise steps) then Tβ, group 1 (warps 4–7) the A tile (warp: a 16-position column) and, at a block's
//     first chunk, Q·S; then all eight the chain — S split by k columns (warp w: 16w … 16w + 15), KS → Y and U → dU
//     over positions 8w …, the S update — and group 1 O += A·U_b, o (tokens 16(w − 4) …); exchanges through shared
//     memory, named barriers;
//   • 6 share warps (setmaxnreg 144): the CTA's share of the head's q̂ / k̂ — SP = 64 / NC positions of every chunk
//     (k̂: update stream × half of its tokens), SP tokens of every block (q̂, warps 0–3) — conv + silu + l2norm into the
//     CTA's slot of a static workspace (L2), then a published-share count (fence + store; see PfcWs); up to L chunks
//     ahead of the stage warps (ring barriers), raw window rows two chunks ahead in registers;
//   • 2 stage warps a chunk ahead of the math (stage of 2): once every owner's count says chunk j's shares are there,
//     the 64 k̂ rows gathered by cp.async (L2 only), own v rows (conv + silu), β, the chunk's scans (cs, cp, dc) and tc;
//     at a block's first chunk the block's q̂ rows gathered, its token scan ct. Raw v rows and β / gate words two
//     chunks ahead, token gate words a block ahead.
// Handoffs by named barriers (stage full / free, block q full / free, ring, published rows). Deterministic,
// batch-invariant (a sequence's CTAs read only its rows), graph-capturable; the only global scratch is the static
// workspace (slots by SM id, counts from 0 at each CTA's start). Pending verify rows must be committed first.
#pragma once
#include "kernels/delta/delta_pfw.cuh"

namespace PLUS_NS {
namespace delta {

constexpr int kPfcB = 64;           // positions a chunk (Frost B_T), tokens a block
constexpr int kPfcKP = kD + 8;      // bf16 pitch of a 128-wide tile (ldmatrix rows 16 B apart mod 128 B)
constexpr int kPfcTP = kPfcB + 8;   // bf16 pitch of a 64-wide tile
#ifdef PLUS_DELTA_STAMP  // test only (test_delta --pfc --stamp): phase clocks of math warp 0, share warp 0, stage warp 6
#define PFC_ST(k)                  \
  do {                             \
    const unsigned t_ = dst_clk(); \
    pst[k] += t_ - ptp, ptp = t_;  \
  } while (0)
#else
#define PFC_ST(k) \
  do {            \
  } while (0)
#endif

template <class P, int NC>
struct PfcShape {
  using K = Shape<P>;
  static constexpr int U = K::U, DV = K::DV, R = DV / NC, MT = R / 16, VCH = U * R, NP = VCH / 2;
  static constexpr int QK = (1 + U) * kD, CH = QK + VCH;  // the CTA's pre-conv channels: q | k_u | own v rows
  static constexpr int MATHW = 8, MATH = MATHW * 32, PREPW = 8, PREP = PREPW * 32, THREADS = MATH + PREP;  // prep: 6
  // share + 2 stage warps. Registers a thread after setmaxnreg: the launch pool THREADS × (65536 / THREADS rounded down
  // to 8) split between the math warps and the prep warps
  static constexpr int kRegLaunch = (65536 / THREADS) / 8 * 8, kRegMath = 112;
  static constexpr int kRegPrep = (THREADS * kRegLaunch - MATH * kRegMath) / PREP / 8 * 8;
  // the CTA's share of the head's q̂ / k̂ preparation: SP positions of a chunk (k̂), SP tokens of a block (q̂); a k̂ warp
  // (update stream, half) stores ≤ NT tokens, computed in KG groups of 4 (the second from token NT − 4: its first
  // tokens computed twice, stored once) over NRK raw window rows
  static constexpr int SP = kPfcB / NC, NT = ((SP + 2) / 3 + 1) / 2, KG = NT <= 4 ? 1 : 2;
  static constexpr int NRK = (KG == 1 ? 4 : NT) + 3;
  static_assert(U == 3, "delta_pfc: 64-token blocks of 3 chunks (three updates a token)");
  static_assert(DV % NC == 0 && R % 16 == 0 && MT >= 1 && MT <= 2 && NP <= 64, "delta_pfc: v rows a CTA");
  static_assert((NC == 2 || NC == 4) && NT <= 8 && SP % 16 == 0, "delta_pfc: the cluster's shares");
  static_assert(MATHW == 8 && kRegPrep >= kRegMath && MATH * kRegMath + PREP * kRegPrep <= THREADS * kRegLaunch,
                "delta_pfc: two math groups of 4 warps; setmaxnreg");
};

// The q̂ / k̂ shares travel through L2: each CTA writes its share rows (bf16, normalized) into its slot of a static
// workspace — indexed by the SM it runs on (one CTA an SM: no two live CTAs share a slot) — and raises its published-
// share count; the head's CTAs gather every share of a chunk (cp.async, L2 only) once the owners' counts say it is
// there (release / acquire at GPU scope, CUTLASS GenericBarrier's form). Rings: k̂ shares of 2L chunks, q̂ of RQ blocks
// (L = kPfcLead): a CTA computes chunk c's share only after its own stage warps gathered chunk c − L, which waited for
// every peer's share of c − L, which each peer computed only after its stage warps gathered c − 2L — so every reader of
// the slot's previous content (chunk c − 2L; block b − RQ, whose first chunk is ≥ 3RQ − 2 ≥ 2L chunks before block b's)
// is done.
constexpr int kPfcLead = 2;  // L: chunks the share warps run ahead of the stage warps (a 3-chunk lead measured the same)
constexpr int kPfcSlots = 128, kPfcRK = 2 * kPfcLead, kPfcRQ = (2 * kPfcLead + 4) / 3;  // SM slots (GB10: 48), rings
constexpr int kPfcWsRows = kPfcB / 2;  // rows of a share (NC ≥ 2)
struct PfcWs {
  bf16 k[kPfcRK][kPfcWsRows][kD];  // k̂ share of chunk j in ring slot j % 2L (rows: positions from the share's first)
  bf16 q[kPfcRQ][kPfcWsRows][kD];  // q̂ share of block b in ring slot b % RQ (rows: tokens from the share's first)
};
__device__ PfcWs g_pfc_ws[kPfcSlots];
__device__ unsigned g_pfc_cnt[kPfcSlots][32];  // [slot][0]: shares published by the slot's CTA (one 128-B line each)

__device__ __forceinline__ unsigned pfc_smid() {
  unsigned r;
  asm volatile("mov.u32 %0, %%smid;\n" : "=r"(r));
  return r;
}
__device__ __forceinline__ unsigned pfc_ld_cl(uint32_t a) {  // a cluster peer's shared word (mapa address)
  unsigned r;
  asm volatile("ld.shared::cluster.u32 %0, [%1];\n" : "=r"(r) : "r"(a) : "memory");
  return r;
}
__device__ __forceinline__ unsigned pfc_ld_relaxed(const unsigned* p) {
  unsigned r;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ unsigned pfc_ld_acquire(const unsigned* p) {
  unsigned r;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void pfc_st_relaxed(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void pfc_publish(unsigned* p, unsigned v) {  // after a barrier of the writers
  asm volatile("fence.acq_rel.gpu;\n st.relaxed.gpu.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

template <class P, int NC>
struct __align__(16) PfcSmem {
  using W = PfcShape<P, NC>;
  alignas(16) bf16 kt[2][kPfcB][kPfcKP];  // stage: k̂ rows of a chunk's positions (0 outside the call)
  alignas(16) bf16 vt[2][W::R][kPfcTP];   // stage: own v rows, transposed [v][position]
  alignas(16) float bt[2][kPfcB];         // stage: β a position
  alignas(16) float cs[2][kPfcB], cp[2][kPfcB], dc[2][kPfcB], tc[2][kPfcB];  // stage: the chunk's scans; tc = ct − the
                                          // chunk's prefix (the stage warps compute them)
  alignas(16) bf16 qt[kPfcB][kPfcKP];     // block: q̂ rows of its 64 tokens (unscaled)
  alignas(16) float ct[kPfcB];            // block: the scan of its tokens' log2 decays
  alignas(16) bf16 mt[kPfcB][kPfcTP];     // M → T⁻¹ → Tβ
  alignas(16) bf16 at[kPfcB][kPfcTP];     // A [token][position]
  alignas(16) bf16 sb[W::R][kPfcKP];      // S_b; then U_b [v][position] (pitch kPfcTP)
  alignas(16) bf16 yt[W::R][kPfcTP];      // Yᵀ [v][position]; then dUᵀ
  alignas(16) bf16 hist[3][W::CH];        // the old conv rows of the CTA's channels
  unsigned slot;                          // this CTA's workspace slot (its SM), read by the cluster's peers
};

// ---- fragment helpers (m16n8k16 / m16n8k8 bf16, g = lane / 4, t = lane % 4) ---------------------------------------
__device__ __forceinline__ uint32_t pfc_pk(float lo, float hi) {  // two bf16 (RN), lo in the low half
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void pfc_ld4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void pfc_ld4t(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ uint32_t pfc_ld1(uint32_t a) {
  uint32_t r;
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t pfc_ld1t(uint32_t a) {
  uint32_t r;
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n" : "=r"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ void pfc_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pfc_mma8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(b0));
}
// ldmatrix lane addresses (bf16 tile, row pitch `pitch` elements): A of rows r0 …, k columns c0 … (16 × 16) — also a
// B pair from a [k][n] tile through .trans; Bn: a B pair (two n8 tiles × k16) from an [n][k] tile at (n0, k0)
__device__ __forceinline__ uint32_t pfc_aA(const bf16* base, int pitch, int r0, int c0, int lane) {
  return smem_u32(base + (r0 + (lane & 15)) * pitch + c0 + (lane >> 4) * 8);
}
__device__ __forceinline__ uint32_t pfc_aB(const bf16* base, int pitch, int n0, int k0, int lane) {
  return smem_u32(base + (n0 + (lane & 7) + (lane >> 4) * 8) * pitch + k0 + ((lane >> 3) & 1) * 8);
}
// Bk2: one n8 tile's B pairs of two k steps (k0, k0 + 16) from an [n][k] tile at (n0, k0): regs 0, 1 | 2, 3
__device__ __forceinline__ uint32_t pfc_aBk2(const bf16* base, int pitch, int n0, int k0, int lane) {
  return smem_u32(base + (n0 + (lane & 7)) * pitch + k0 + (lane >> 3) * 8);
}
__device__ __forceinline__ float pfc_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float pfc_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// the policy's log decay (Gate::softplus: A · softplus(x + dt_bias), clamped from below with kDecayLB) — softplus_eg's
// expressions before its expf
template <class P>
__device__ __forceinline__ float pfc_logdecay(float x, float dtb, float a) {
  static_assert(P::kGate == Gate::softplus, "delta_pfc: Gate::softplus");
  const float xa = x + dtb;
  const float sp = xa <= 20.f ? logf(1.f + expf(xa)) : xa;
  float g = a * sp;
  if constexpr (HasDecayLB<P>::value) g = g < P::kDecayLB ? P::kDecayLB : g;
  return g;
}
// kPfcSafeGate (delta.cuh): cuDNN Frost's in-kernel gate, already in the log2 domain — a2 = the head's
// −ex2(A_log · log2 e) · log2 e (pfc_safe_a), softplus2's x < 20 ? log(exp(x) + 1) : x with fastmath exp / log
template <class P>
__device__ __forceinline__ float pfc_safe_a(float alog) {
  static_assert(P::kGate == Gate::softplus && !HasDecayLB<P>::value, "kPfcSafeGate: Gate::softplus, no decay bound");
  return __fmul_rn(-ex2_ftz(__fmul_rn(alog, kLog2e)), kLog2e);
}
__device__ __forceinline__ float pfc_safe_g2(float x, float dtb, float a2) {
  const float xa = __fadd_rn(x, dtb);
  const float sp = xa < 20.f ? __fmul_rn(lg2_ftz(__fadd_rn(__expf(xa), 1.0f)), kLn2f) : xa;
  return __fmul_rn(sp, a2);
}
// conv (the policy's tap form: conv_silu_fma / conv_silu_bfp's sums) + silu with a fast division: bf16(c / (1 + e^−c))
// with c·rcp.approx(1 + e^−c) (__fdividef) in place of the IEEE division — a function-level ulp (≤ 2 ulp fp32 before the
// bf16 rounding), free like ex2 / rsqrt (CLAUDE.md §1: function-level approximations are not matched); the IEEE
// division's slow-path branch made the prep warps' conv issue-bound (~55 instructions a value, 12-23 stamps)
template <class P>
__device__ __forceinline__ float pfc_conv(float x0, float x1, float x2, float x3, const float4& w) {
  float acc;
  if constexpr (P::kConv == Conv::fma) {
    acc = x0 * w.x;
    acc = fmaf(x1, w.y, acc);
    acc = fmaf(x2, w.z, acc);
    acc = fmaf(x3, w.w, acc);
  } else {
    acc = bfr(w.x * x0);
    acc += bfr(w.y * x1);
    acc += bfr(w.z * x2);
    acc += bfr(w.w * x3);
  }
  return bfr(__fdividef(acc, 1.f + __expf(-acc)));
}
// four tokens' Σx² over the warp at once (lane-partial sums p[k] → totals in every lane): reduce-scatter by xor 16 and 8
// (each lane keeps one token), xor 4 / 2 / 1, then each token's total from lane 8k — 10 shuffles in 6 dependent steps
// instead of 4 × 5 (the sums' order is ours, as the l2norm kernel's is Frost's)
__device__ __forceinline__ void pfc_sum4(float (&p)[4], int lane) {
  const bool b4 = lane & 16, b3 = lane & 8;
  float a0 = b4 ? p[2] : p[0], a1 = b4 ? p[3] : p[1];
  const float s0 = b4 ? p[0] : p[2], s1 = b4 ? p[1] : p[3];
  a0 += __shfl_xor_sync(0xffffffffu, s0, 16), a1 += __shfl_xor_sync(0xffffffffu, s1, 16);
  float bsum = (b3 ? a1 : a0) + __shfl_xor_sync(0xffffffffu, b3 ? a0 : a1, 8);
  bsum += __shfl_xor_sync(0xffffffffu, bsum, 4);
  bsum += __shfl_xor_sync(0xffffffffu, bsum, 2);
  bsum += __shfl_xor_sync(0xffffffffu, bsum, 1);
#pragma unroll
  for (int k = 0; k < 4; k++) p[k] = __shfl_sync(0xffffffffu, bsum, 8 * k);
}

// Frost's chunk scan over 64 values held two a lane (lane l: positions l, l + 32), in place
__device__ __forceinline__ void pfc_scan(float& a, float& b, int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float na = __shfl_up_sync(0xffffffffu, a, off), nb = __shfl_up_sync(0xffffffffu, b, off);
    if (lane >= off) a = __fadd_rn(a, na), b = __fadd_rn(b, nb);
  }
  b = __fadd_rn(b, __shfl_sync(0xffffffffu, a, 31));
}

template <class P, int NC>
__global__ void __launch_bounds__(PfcShape<P, NC>::THREADS, 1)
    pfc_kernel(Consts<P> w, In in, bf16* __restrict__ ob, State* const* __restrict__ states,
               const int* __restrict__ seq_start, const int* __restrict__ pos) {
  using K = Shape<P>;
  using W = PfcShape<P, NC>;
  using Sm = PfcSmem<P, NC>;
  constexpr int U = K::U, DV = K::DV, R = W::R, MT = W::MT, CH = W::CH, QK = W::QK, NP = W::NP;
  constexpr int MATH = W::MATH, PREP = W::PREP, THR = W::THREADS, HDV = K::H * DV;
  constexpr int kBarMath = 1, kBarFull = 2, kBarFree = 4, kBarQFull = 6, kBarQFree = 7, kBarStage = 9, kBarG0 = 10;
  constexpr int kBarRing = 11, kBarPubA = 8, kBarPubB = 14;  // ring: 11 … 13 (chunk % L); published rows: 8, 14, 15
  constexpr int FB = MATH + 64, QB = 128 + 64;  // stage handoffs: math + the stage warps; q̂: math group 1 + stage warps
  static_assert(U > 1 && K::HPK == 1 && !P::kGateCh, "delta_pfc: product form, a per-head gate");
  extern __shared__ __align__(16) unsigned char pfc_raw[];
  Sm& sm = *reinterpret_cast<Sm*>(pfc_raw);
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  const int cr = int(cl.block_rank()), h = blockIdx.x / NC, v0 = cr * R, b = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31;
  const int row0 = seq_start[b], T = seq_start[b + 1] - row0;
  if (T <= 0) return;  // uniform over the cluster: no barrier is reached
  const int pos0 = pos ? pos[row0] : 0;
  const int cg0 = 3 * pos0 / kPfcB, nch = (3 * (pos0 + T) - 1) / kPfcB - cg0 + 1;
  const State st = *states[b];
  auto chan = [&](int c) {  // CTA channel → channel of the rank's q|k|v
    if (c < kD) return h * kD + c;
    if (c < QK) return K::KQ + h * U * kD + (c - kD);
    const int cv = c - QK;
    return K::KQ + K::KK + h * U * DV + (cv / R) * DV + v0 + cv % R;
  };

  // the old conv rows (every CTA of the head reads them before rank 0 writes the new q|k rows: the cluster barrier)
  for (int i = tid; i < 3 * (CH / 8); i += THR) {
    const int s = i / (CH / 8), c = (i % (CH / 8)) * 8;
    *reinterpret_cast<uint4*>(&sm.hist[s][c]) = *reinterpret_cast<const uint4*>(st.conv + size_t(s) * K::QKV + chan(c));
  }
  if (tid == 0) {  // this CTA's workspace slot, its count from 0 (ordered before the peers' first reads by the barrier)
    const unsigned smid = pfc_smid();
    if (smid >= kPfcSlots) __trap();
    sm.slot = smid;
    pfc_st_relaxed(&g_pfc_cnt[smid][0], 0u);
  }
  __syncthreads();
  cl_arrive(), cl_wait();

  if (tid < MATH) {
    // ======================= math warps =======================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(W::kRegMath));
    const int wp = tid >> 5, w4 = wp & 3, g = lane >> 2, t4 = lane & 3;
    const bool g1 = wp >= 4;  // group 0 (warps 0–3): M, its inverse, Tβ · group 1 (warps 4–7): A, Q·S, O
    // S [v 16mt + g (+8)][k 16wp + 8nt + 2t4 (+1)]; O (group 1) [v 16mt + g (+8)][token 16w4 + 8nt + 2t4 (+1)]
    float S[MT][2][4], O[MT][2][4];
    float* Sg = st.S + size_t(h) * DV * kD + size_t(v0) * kD;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const float2 x = *reinterpret_cast<const float2*>(Sg + (16 * mt + g + 8 * hh) * kD + 16 * wp + 8 * nt + 2 * t4);
          S[mt][nt][2 * hh] = x.x, S[mt][nt][2 * hh + 1] = x.y;
        }
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) O[mt][nt][e] = 0.f;
    bf16* ut = &sm.sb[0][0];  // U_b [v][position] (pitch kPfcTP) in S_b's place
#ifdef PLUS_DELTA_STAMP
    unsigned pst[16] = {}, ptp = dst_clk();
    const unsigned pt0 = ptp;
#endif

    for (int j = 0; j < nch; j++) {
      const int s = j & 1, cgl = cg0 + j, blk = cgl / 3, cb = cgl % 3;
      const bool head = j == 0 || cb == 0, tail = j == nch - 1 || cb == 2;
      pf_sync(kBarFull + s, FB);
      PFC_ST(1);
#ifdef PLUS_DELTA_STAMP
      if (g_dst_mode >= 2) {  // the prep warps alone (numbers only: no math)
        if (g1 && head) pf_sync(kBarQFull, QB);
        if (g1 && tail && j + 1 < nch) pf_arrive(kBarQFree, QB);
        if (j + 2 < nch) pf_arrive(kBarFree + s, FB);
        continue;
      }
#endif
      // ---- S_b (the scans came with the stage) ----
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
          for (int hh = 0; hh < 2; hh++)
            *reinterpret_cast<uint32_t*>(&sm.sb[16 * mt + g + 8 * hh][16 * wp + 8 * nt + 2 * t4]) =
                pfc_pk(S[mt][nt][2 * hh], S[mt][nt][2 * hh + 1]);
      PFC_ST(3);
      const bf16* kt = &sm.kt[s][0][0];
      const float* cs = sm.cs[s];
      pf_sync(kBarMath, MATH);  // S_b written
      PFC_ST(4);
      if (!g1) {
        const int gt_ = tid;  // 0 … 127
        // ---- M = bf16((k̂_i·k̂_j · ex2(cs_i − cs_j)) · β_i), j ≤ i: the 10 lower 16 × 16 pairs (rb, cpb ≤ rb) round
        // robin (warp w4: pairs w4, w4 + 4, w4 + 8, their chains interleaved); the 6 upper pairs 0 ----
        for (int e = gt_; e < 6 * 16 * 8; e += 128) {
          const int q = e >> 7, rb = q < 3 ? 0 : q < 5 ? 1 : 2, cpb = q < 3 ? q + 1 : q < 5 ? q - 1 : 3, x = e & 127;
          *reinterpret_cast<uint32_t*>(&sm.mt[16 * rb + (x >> 3)][16 * cpb + 2 * (x & 7)]) = 0u;
        }
        {
          int prb[3], pcb[3];
#pragma unroll
          for (int x = 0; x < 3; x++) {
            const int q = min(w4 + 4 * x, 9);
            prb[x] = q < 1 ? 0 : q < 3 ? 1 : q < 6 ? 2 : 3, pcb[x] = q - prb[x] * (prb[x] + 1) / 2;
          }
          const bool p3 = w4 < 2;  // warps 0, 1: three pairs; 2, 3: two
          float acc[3][2][4] = {};
#pragma unroll
          for (int kk = 0; kk < 8; kk++)
#pragma unroll
            for (int x = 0; x < 3; x++) {
              if (x == 2 && !p3) continue;
              uint32_t a[4], bb[4];
              pfc_ld4(a, pfc_aA(kt, kPfcKP, 16 * prb[x], 16 * kk, lane));
              pfc_ld4(bb, pfc_aB(kt, kPfcKP, 16 * pcb[x], 16 * kk, lane));
              pfc_mma(acc[x][0], a, bb[0], bb[1]);
              pfc_mma(acc[x][1], a, bb[2], bb[3]);
            }
#pragma unroll
          for (int x = 0; x < 3; x++) {
            if (x == 2 && !p3) continue;
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
              for (int hh = 0; hh < 2; hh++) {
                const int i = 16 * prb[x] + g + 8 * hh, j0 = 16 * pcb[x] + 8 * nt + 2 * t4;
                const float ci = cs[i], bi = sm.bt[s][i];
                const float2 cj = *reinterpret_cast<const float2*>(&cs[j0]);
                const float m0 = j0 <= i ? __fmul_rn(__fmul_rn(acc[x][nt][2 * hh], ex2(__fsub_rn(ci, cj.x))), bi) : 0.f;
                const float m1 =
                    j0 + 1 <= i ? __fmul_rn(__fmul_rn(acc[x][nt][2 * hh + 1], ex2(__fsub_rn(ci, cj.y))), bi) : 0.f;
                *reinterpret_cast<uint32_t*>(&sm.mt[i][j0]) = pfc_pk(m0, m1);
              }
          }
        }
        pf_sync(kBarG0, 128);
        // ---- (I + M)⁻¹: 8 × 8 diagonal blocks, Gauss–Jordan rows (Frost's invert_diagonal_NxN) ----
        if (gt_ < 64) {
          const int d = gt_ >> 3, i = gt_ & 7;
          bf16* rp = &sm.mt[8 * d + i][8 * d];
          const uint4 raw = *reinterpret_cast<const uint4*>(rp);
          float row[8] = {pfc_lo(raw.x), pfc_hi(raw.x), pfc_lo(raw.y), pfc_hi(raw.y),
                          pfc_lo(raw.z), pfc_hi(raw.z), pfc_lo(raw.w), pfc_hi(raw.w)};
#pragma unroll
          for (int c = 0; c < 8; c++) row[c] = c == i ? 1.f : row[c];
#pragma unroll
          for (int sr = 0; sr < 7; sr++) {
            const float sc = -row[sr];
#pragma unroll
            for (int c = 0; c < sr; c++) {
              const float v = __shfl_sync(0xffffffffu, row[c], sr, 8);
              if (i > sr) row[c] = __fadd_rn(row[c], __fmul_rn(sc, v));
            }
            if (i > sr) row[sr] = sc;
          }
          uint4 o;
          o.x = pfc_pk(row[0], row[1]), o.y = pfc_pk(row[2], row[3]), o.z = pfc_pk(row[4], row[5]), o.w = pfc_pk(row[6], row[7]);
          *reinterpret_cast<uint4*>(rp) = o;
        }
        pf_sync(kBarG0, 128);
        // ---- 8 → 16 (warp w4: the block at 16w4): C ← bf16(bf16(−(D⁻¹·C))·A⁻¹), m16n8k8 (rows 8 … 15 repeat 0 … 7) ----
        {
          const int d = 16 * w4, r8 = lane & 7;
          const uint32_t dinv = pfc_ld1(smem_u32(&sm.mt[d + 8 + r8][d + 8]));
          const uint32_t cc = pfc_ld1t(smem_u32(&sm.mt[d + 8 + r8][d]));
          float acc[4] = {};
          pfc_mma8(acc, dinv, dinv, cc);
          const uint32_t t0 = pfc_pk(-acc[0], -acc[1]), t1 = pfc_pk(-acc[2], -acc[3]);
          const uint32_t ainv = pfc_ld1t(smem_u32(&sm.mt[d + r8][d]));
          float acc2[4] = {};
          pfc_mma8(acc2, t0, t1, ainv);
          __syncwarp();
          *reinterpret_cast<uint32_t*>(&sm.mt[d + 8 + g][d + 2 * t4]) = pfc_pk(acc2[0], acc2[1]);
        }
        pf_sync(kBarG0, 128);
        // ---- 16 → 32 (warps 0, 1: the block at 32w4) ----
        if (w4 < 2) {
          const int d = 32 * w4;
          uint32_t a[4], bb[4];
          pfc_ld4(a, pfc_aA(&sm.mt[0][0], kPfcTP, d + 16, d + 16, lane));
          pfc_ld4t(bb, pfc_aA(&sm.mt[0][0], kPfcTP, d + 16, d, lane));
          float acc[2][4] = {};
          pfc_mma(acc[0], a, bb[0], bb[1]);
          pfc_mma(acc[1], a, bb[2], bb[3]);
          const uint32_t ta[4] = {pfc_pk(-acc[0][0], -acc[0][1]), pfc_pk(-acc[0][2], -acc[0][3]),
                                  pfc_pk(-acc[1][0], -acc[1][1]), pfc_pk(-acc[1][2], -acc[1][3])};
          pfc_ld4t(bb, pfc_aA(&sm.mt[0][0], kPfcTP, d, d, lane));
          float acc2[2][4] = {};
          pfc_mma(acc2[0], ta, bb[0], bb[1]);
          pfc_mma(acc2[1], ta, bb[2], bb[3]);
          __syncwarp();
#pragma unroll
          for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
              *reinterpret_cast<uint32_t*>(&sm.mt[d + 16 + g + 8 * hh][d + 8 * nt + 2 * t4]) =
                  pfc_pk(acc2[nt][2 * hh], acc2[nt][2 * hh + 1]);
        }
        pf_sync(kBarG0, 128);
        // ---- 32 → 64 (warps 0, 1: rows 32 + 16w4 … of the lower-left block; both read all of C before either writes) ----
        if (w4 < 2) {
          const int rb = 32 + 16 * w4;
          float acc[4][4] = {};
#pragma unroll
          for (int ks = 0; ks < 2; ks++) {
            uint32_t a[4];
            pfc_ld4(a, pfc_aA(&sm.mt[0][0], kPfcTP, rb, 32 + 16 * ks, lane));
#pragma unroll
            for (int np = 0; np < 2; np++) {
              uint32_t bb[4];
              pfc_ld4t(bb, pfc_aA(&sm.mt[0][0], kPfcTP, 32 + 16 * ks, 16 * np, lane));
              pfc_mma(acc[2 * np], a, bb[0], bb[1]);
              pfc_mma(acc[2 * np + 1], a, bb[2], bb[3]);
            }
          }
          float acc2[4][4] = {};
#pragma unroll
          for (int ks = 0; ks < 2; ks++) {
            const uint32_t ta[4] = {pfc_pk(-acc[2 * ks][0], -acc[2 * ks][1]), pfc_pk(-acc[2 * ks][2], -acc[2 * ks][3]),
                                    pfc_pk(-acc[2 * ks + 1][0], -acc[2 * ks + 1][1]),
                                    pfc_pk(-acc[2 * ks + 1][2], -acc[2 * ks + 1][3])};
#pragma unroll
            for (int np = 0; np < 2; np++) {
              uint32_t bb[4];
              pfc_ld4t(bb, pfc_aA(&sm.mt[0][0], kPfcTP, 16 * ks, 16 * np, lane));
              pfc_mma(acc2[2 * np], ta, bb[0], bb[1]);
              pfc_mma(acc2[2 * np + 1], ta, bb[2], bb[3]);
            }
          }
          pf_sync(kBarG0, 128);  // both warps read all of C before either writes
#pragma unroll
          for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
              *reinterpret_cast<uint32_t*>(&sm.mt[rb + g + 8 * hh][8 * nt + 2 * t4]) =
                  pfc_pk(acc2[nt][2 * hh], acc2[nt][2 * hh + 1]);
        } else {
          pf_sync(kBarG0, 128);
        }
        pf_sync(kBarG0, 128);
        PFC_ST(5);
        // ---- Tβ = bf16(T⁻¹·β_j) in place ----
        {
          const int i = gt_ >> 1, jb = (gt_ & 1) * 32;
#pragma unroll
          for (int e = 0; e < 32; e += 2) {
            uint32_t* p = reinterpret_cast<uint32_t*>(&sm.mt[i][jb + e]);
            const uint32_t x = *p;
            *p = pfc_pk(__fmul_rn(pfc_lo(x), sm.bt[s][jb + e]), __fmul_rn(pfc_hi(x), sm.bt[s][jb + e + 1]));
          }
        }
      } else {
        if (head) pf_sync(kBarQFull, QB);  // the block's q̂, ct (and this chunk's tc): the stage warps, after the stage
        PFC_ST(2);
        // ---- A [token r][position j] = bf16((q̂_r·k̂_j · ex2(tc_r − cs_j))·128^-½), j ≤ 3r + 2 − 64cb ----
        {  // warp w4: positions 16w4 … (cpb), token blocks rb ≥ rbm (below: every slot short of the block's columns,
          // 0) — one k̂ fragment a k step for its pairs, their chains interleaved
          const int cpb = w4, rbm = max(0, (16 * cpb + 64 * cb - 47 + 47) / 48);  // ⌈(16·cpb + 64·cb − 47) / 48⌉
          float acc[4][2][4] = {};
#pragma unroll
          for (int kk = 0; kk < 8; kk++) {
            uint32_t bb[4];
            pfc_ld4(bb, pfc_aB(kt, kPfcKP, 16 * cpb, 16 * kk, lane));
#pragma unroll
            for (int rb = 0; rb < 4; rb++) {
              if (rb < rbm) continue;
              uint32_t a[4];
              pfc_ld4(a, pfc_aA(&sm.qt[0][0], kPfcKP, 16 * rb, 16 * kk, lane));
              pfc_mma(acc[rb][0], a, bb[0], bb[1]);
              pfc_mma(acc[rb][1], a, bb[2], bb[3]);
            }
          }
#pragma unroll
          for (int rb = 0; rb < 4; rb++) {
            if (rb < rbm) {
#pragma unroll
              for (int e = lane; e < 16 * 8; e += 32)
                *reinterpret_cast<uint32_t*>(&sm.at[16 * rb + (e >> 3)][16 * cpb + 2 * (e & 7)]) = 0u;
              continue;
            }
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
              for (int hh = 0; hh < 2; hh++) {
                const int r = 16 * rb + g + 8 * hh, j0 = 16 * cpb + 8 * nt + 2 * t4, slot = 3 * r + 2 - 64 * cb;
                const float tr = sm.tc[s][r];
                const float2 cj = *reinterpret_cast<const float2*>(&cs[j0]);
                const float a0 =
                    j0 <= slot ? __fmul_rn(__fmul_rn(acc[rb][nt][2 * hh], ex2(__fsub_rn(tr, cj.x))), kQScale) : 0.f;
                const float a1 = j0 + 1 <= slot
                                     ? __fmul_rn(__fmul_rn(acc[rb][nt][2 * hh + 1], ex2(__fsub_rn(tr, cj.y))), kQScale)
                                     : 0.f;
                *reinterpret_cast<uint32_t*>(&sm.at[r][j0]) = pfc_pk(a0, a1);
              }
          }
        }
        // ---- the block's first chunk: O = ((q̂_r·S_b)·ex2(ct_r))·128^-½, tokens 16w4 … ----
        if (head) {
#pragma unroll
          for (int mt = 0; mt < MT; mt++) {
            float acc[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
              uint32_t a[4], bb[4];
              pfc_ld4(a, pfc_aA(&sm.sb[0][0], kPfcKP, 16 * mt, 16 * kk, lane));
              pfc_ld4(bb, pfc_aB(&sm.qt[0][0], kPfcKP, 16 * w4, 16 * kk, lane));
              pfc_mma(acc[0], a, bb[0], bb[1]);
              pfc_mma(acc[1], a, bb[2], bb[3]);
            }
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
              for (int e = 0; e < 4; e++) {
                const int r = 16 * w4 + 8 * nt + 2 * t4 + (e & 1);
                O[mt][nt][e] = __fmul_rn(__fmul_rn(acc[nt][e], ex2(sm.ct[r])), kQScale);
              }
          }
        }
        if (tail && j + 1 < nch) pf_arrive(kBarQFree, QB);  // this thread's q̂ reads done
      }
      pf_sync(kBarMath, MATH);  // Tβ, A written
      PFC_ST(6);
      // ---- Yᵀ[v][i] = bf16(v − bf16(KSᵀ·cp_i)), positions 8wp … (one n8 tile a warp) ----
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        float acc[4] = {};
#pragma unroll
        for (int kp = 0; kp < 4; kp++) {  // two k steps a B load
          uint32_t bb[4];
          pfc_ld4(bb, pfc_aBk2(kt, kPfcKP, 8 * wp, 32 * kp, lane));
#pragma unroll
          for (int h2 = 0; h2 < 2; h2++) {
            uint32_t a[4];
            pfc_ld4(a, pfc_aA(&sm.sb[0][0], kPfcKP, 16 * mt, 32 * kp + 16 * h2, lane));
            pfc_mma(acc, a, bb[2 * h2], bb[2 * h2 + 1]);
          }
        }
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const int v = 16 * mt + g + 8 * hh, i = 8 * wp + 2 * t4;
          const uint32_t kb = pfc_pk(__fmul_rn(acc[2 * hh], sm.cp[s][i]), __fmul_rn(acc[2 * hh + 1], sm.cp[s][i + 1]));
          const __nv_bfloat162 y = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&sm.vt[s][v][i]),
                                           *reinterpret_cast<const __nv_bfloat162*>(&kb));
          *reinterpret_cast<__nv_bfloat162*>(&sm.yt[v][i]) = y;
        }
      }
      pf_sync(kBarMath, MATH);
      PFC_ST(7);
      // ---- Uᵀ = Yᵀ·Tβᵀ (positions 8wp …): U_b = bf16(U), dU = bf16(U·dc) ----
      uint32_t ub[MT][2], du[MT][2];
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        float acc[4] = {};
#pragma unroll
        for (int kp = 0; kp < 2; kp++) {
          uint32_t bb[4];
          pfc_ld4(bb, pfc_aBk2(&sm.mt[0][0], kPfcTP, 8 * wp, 32 * kp, lane));
#pragma unroll
          for (int h2 = 0; h2 < 2; h2++) {
            uint32_t a[4];
            pfc_ld4(a, pfc_aA(&sm.yt[0][0], kPfcTP, 16 * mt, 32 * kp + 16 * h2, lane));
            pfc_mma(acc, a, bb[2 * h2], bb[2 * h2 + 1]);
          }
        }
        const int i = 8 * wp + 2 * t4;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          ub[mt][hh] = pfc_pk(acc[2 * hh], acc[2 * hh + 1]);
          du[mt][hh] = pfc_pk(__fmul_rn(acc[2 * hh], sm.dc[s][i]), __fmul_rn(acc[2 * hh + 1], sm.dc[s][i + 1]));
        }
      }
      pf_sync(kBarMath, MATH);  // Yᵀ and S_b read by every warp
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const int v = 16 * mt + g + 8 * hh, i = 8 * wp + 2 * t4;
          *reinterpret_cast<uint32_t*>(&ut[v * kPfcTP + i]) = ub[mt][hh];
          *reinterpret_cast<uint32_t*>(&sm.yt[v][i]) = du[mt][hh];
        }
      pf_sync(kBarMath, MATH);
      PFC_ST(8);
      // ---- S ← S·cp[63] + dUᵀ·k̂ (k columns 16wp …) ----
      {
        const float c63 = sm.cp[s][63];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
          for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) S[mt][nt][e] = __fmul_rn(S[mt][nt][e], c63);
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
          for (int kk = 0; kk < 4; kk++) {
            uint32_t a[4], bb[4];
            pfc_ld4(a, pfc_aA(&sm.yt[0][0], kPfcTP, 16 * mt, 16 * kk, lane));
            pfc_ld4t(bb, pfc_aA(kt, kPfcKP, 16 * kk, 16 * wp, lane));
            pfc_mma(S[mt][0], a, bb[0], bb[1]);
            pfc_mma(S[mt][1], a, bb[2], bb[3]);
          }
      }
      PFC_ST(9);
      if (j + 2 < nch) pf_arrive(kBarFree + s, FB);  // stage s read: the stage warps may fill it with chunk j + 2
      if (g1) {
        // ---- O += A·U_b (tokens 16w4 …; A's structurally zero blocks skipped) ----
        const int lim = 48 * w4 + 47 - 64 * cb;  // the largest slot of the warp's tokens
        if (lim >= 0) {
#pragma unroll
          for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
              if (16 * kk > lim) break;
              uint32_t a[4], bb[4];
              pfc_ld4(a, pfc_aA(ut, kPfcTP, 16 * mt, 16 * kk, lane));
              pfc_ld4(bb, pfc_aB(&sm.at[0][0], kPfcTP, 16 * w4, 16 * kk, lane));
              pfc_mma(O[mt][0], a, bb[0], bb[1]);
              pfc_mma(O[mt][1], a, bb[2], bb[3]);
            }
        }
        // ---- the block's last chunk in the call: o = bf16(O) of its tokens in the call ----
        if (tail) {
#pragma unroll
          for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
              for (int e = 0; e < 4; e++) {
                const int v = 16 * mt + g + 8 * (e >> 1), r = 16 * w4 + 8 * nt + 2 * t4 + (e & 1);
                const int t = 64 * blk + r - pos0;
                if (t >= 0 && t < T) ob[size_t(row0 + t) * HDV + h * DV + v0 + v] = __float2bfloat16_rn(O[mt][nt][e]);
              }
        }
      }
      PFC_ST(10);
    }
#ifdef PLUS_DELTA_STAMP
    pst[0] = dst_clk() - pt0;
    if (tid == 0) {
      unsigned* gd = g_dst[blockIdx.y * gridDim.x + blockIdx.x];
#pragma unroll
      for (int i = 0; i < 12; i++) gd[i] = pst[i];
    }
#endif
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
          *reinterpret_cast<float2*>(Sg + (16 * mt + g + 8 * hh) * kD + 16 * wp + 8 * nt + 2 * t4) =
              make_float2(S[mt][nt][2 * hh], S[mt][nt][2 * hh + 1]);
  } else {
    // ======================= prep warps =======================
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(W::kRegPrep));
    constexpr int SP = W::SP, NT = W::NT, KG = W::KG, NRK = W::NRK, QR = SP / 4;  // QR: q̂ tokens a share warp 0 … 3
    const int pt = tid - MATH, pw = pt >> 5;
    const float ga = __ldg(w.a + h), gdt = __ldg(w.dt_bias + h);
    auto taps = [&](int c) {  // CTA channel c's four taps (oldest first)
      const typename P::ConvW* p = w.conv_w + size_t(chan(c)) * 4;
      if constexpr (std::is_same_v<typename P::ConvW, float>) return *reinterpret_cast<const float4*>(p);
      else {
        const uint2 r = *reinterpret_cast<const uint2*>(p);
        return make_float4(pfc_lo(r.x), pfc_hi(r.x), pfc_lo(r.y), pfc_hi(r.y));
      }
    };
    auto inrow = [&](int t) { return t >= pos0 && t < pos0 + T; };  // token t (absolute) is a row of the call
    auto ld8 = [&](int c, int t) {  // CTA channels c … c + 3 of token t's pre-conv row (0 outside the window rows)
      uint2 x = make_uint2(0u, 0u);
      if (t >= pos0 - 3 && t < pos0 + T)
        x = t < pos0 ? *reinterpret_cast<const uint2*>(&sm.hist[3 + t - pos0][c])
                     : __ldg(reinterpret_cast<const uint2*>(in.qkv + size_t(row0 + t - pos0) * in.ld_qkv + chan(c)));
      return x;
    };
    auto ld4 = [&](int c, int t) {  // CTA channels c, c + 1
      uint32_t x = 0u;
      if (t >= pos0 - 3 && t < pos0 + T)
        x = t < pos0 ? *reinterpret_cast<const uint32_t*>(&sm.hist[3 + t - pos0][c])
                     : __ldg(reinterpret_cast<const uint32_t*>(in.qkv + size_t(row0 + t - pos0) * in.ld_qkv + chan(c)));
      return x;
    };
    // conv + silu of 4 channels (bf16 values) of the four tokens whose windows start at rows i … i + 3, then
    // bf16(y·rsqrt(Σy² + eps)) (Frost's l2norm) as 8 B each into o[k] — 0 where ok[k] is false
    auto conv16 = [&](const uint32_t* xw, int i, const float4 (&wc)[4], const bool (&ok)[4], uint2 (&o)[4]) {
      float y[4][4], ss[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint32_t* a = xw + 2 * (i + k);  // rows i + k … i + k + 3: words (0, 1), (2, 3), (4, 5), (6, 7)
        y[k][0] = pfc_conv<P>(pfc_lo(a[0]), pfc_lo(a[2]), pfc_lo(a[4]), pfc_lo(a[6]), wc[0]);
        y[k][1] = pfc_conv<P>(pfc_hi(a[0]), pfc_hi(a[2]), pfc_hi(a[4]), pfc_hi(a[6]), wc[1]);
        y[k][2] = pfc_conv<P>(pfc_lo(a[1]), pfc_lo(a[3]), pfc_lo(a[5]), pfc_lo(a[7]), wc[2]);
        y[k][3] = pfc_conv<P>(pfc_hi(a[1]), pfc_hi(a[3]), pfc_hi(a[5]), pfc_hi(a[7]), wc[3]);
        const float4 yy = make_float4(y[k][0], y[k][1], y[k][2], y[k][3]);
        ss[k] = dot4(yy, yy);
      }
      pfc_sum4(ss, lane);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float r = rsqrtf(ss[k] + P::kL2Eps);
        o[k] = ok[k] ? make_uint2(pfc_pk(__fmul_rn(y[k][0], r), __fmul_rn(y[k][1], r)),
                                  pfc_pk(__fmul_rn(y[k][2], r), __fmul_rn(y[k][3], r)))
                     : make_uint2(0u, 0u);
      }
    };
#ifdef PLUS_DELTA_STAMP
    unsigned pst[8] = {}, ptp = dst_clk();
    const unsigned pt0 = ptp;
    const int smode = g_dst_mode;  // 1: the math warps alone (no shares / v rows prepared from chunk 1 on: stale rows)
    const bool work0 = smode != 3, loads = smode != 4;  // 3: loads only · 4: no loads after the first (stale rows)
#else
    constexpr bool work0 = true, loads = true;
#endif
    if (pw < 6) {
      // ---- share warps: the CTA's k̂ share of every chunk (update stream pw >> 1, half pw & 1 of its tokens) and, at a
      // chunk that opens a block in the call, the block's q̂ share (warps 0 … 3: QR tokens each) → its workspace slot,
      // then the published-share count. At most L chunks ahead of the stage warps (kBarRing): a peer's slot is
      // overwritten only after every CTA gathered what it held (rings of 2L chunks, 3 blocks; see PfcWs). Raw window rows
      // two chunks ahead (two register sets), q̂'s a block ahead.
      constexpr int NQ = QR + 3;
      const int ku = pw >> 1;
      PfcWs* const wsme = &g_pfc_ws[sm.slot];
      unsigned* const cnt = &g_pfc_cnt[sm.slot][0];
      auto kspan = [&](int cgl, int& ta, int& n) {  // the warp's tokens in the CTA's share of chunk cgl
        const int p0 = kPfcB * cgl + SP * cr, tlo = (p0 - ku + 2) / 3, thi = (p0 + SP - 1 - ku) / 3, na = thi - tlo + 1;
        const int n0 = (na + 1) / 2;
        ta = (pw & 1) ? tlo + n0 : tlo, n = (pw & 1) ? na - n0 : n0;
      };
      auto load_k = [&](int cgl, uint32_t (&r)[2 * NRK]) {
        int ta, n;
        kspan(cgl, ta, n);
#pragma unroll
        for (int i = 0; i < NRK; i++) {
          const uint2 x = i < n + 3 ? ld8(kD + ku * kD + 4 * lane, ta - 3 + i) : make_uint2(0u, 0u);
          r[2 * i] = x.x, r[2 * i + 1] = x.y;
        }
      };
      uint32_t xq[2 * NQ];
      auto load_q = [&](int blk) {  // warps 0 … 3: tokens 64 blk + SP cr + QR pw …
        if (pw < 4) {
#pragma unroll
          for (int i = 0; i < NQ; i++) {
            const uint2 x = ld8(4 * lane, 64 * blk + SP * cr + QR * pw - 3 + i);
            xq[2 * i] = x.x, xq[2 * i + 1] = x.y;
          }
        }
      };
      uint32_t kb0[2 * NRK], kb1[2 * NRK];
      load_q(cg0 / 3);
      load_k(cg0, kb0);
      if (nch > 1) load_k(cg0 + 1, kb1);
      auto step = [&](int c, uint32_t (&kbc)[2 * NRK]) {
        const int cgl = cg0 + c, p0 = kPfcB * cgl + SP * cr;
#ifdef PLUS_DELTA_STAMP
        const bool work = work0 && !(smode == 1 && c >= 1);
#else
        constexpr bool work = true;
#endif
        if (c >= kPfcLead) pf_sync(kBarRing + c % kPfcLead, 64 + 6 * 32);  // the stage warps gathered chunk c − L
        PFC_ST(1);
        if (work) {
          int ta, n;
          kspan(cgl, ta, n);
          bf16(*wk_)[kD] = wsme->k[c % kPfcRK];
          float4 wk[4];  // the stream's channels' taps (read a chunk: not held across the chunks)
#pragma unroll
          for (int e = 0; e < 4; e++) wk[e] = taps(kD + ku * kD + 4 * lane + e);
#pragma unroll
          for (int gi = 0; gi < KG; gi++) {
            const int k0 = gi == 0 ? 0 : NT - 4;
            const bool ok[4] = {inrow(ta + k0), inrow(ta + k0 + 1), inrow(ta + k0 + 2), inrow(ta + k0 + 3)};
            uint2 o[4];
            conv16(kbc, k0, wk, ok, o);
#pragma unroll
            for (int k = 0; k < 4; k++)
              if (k0 + k < n && (gi == 0 || k0 + k >= 4))
                *reinterpret_cast<uint2*>(&wk_[3 * (ta + k0 + k) + ku - p0][4 * lane]) = o[k];
          }
        }
        if (c == 0 || cgl % 3 == 0) {
          const int blk = cgl / 3;
          if (work && pw < 4) {
            float4 wq[4];  // the q channels' taps (read at a block's share: not held across the chunks)
#pragma unroll
            for (int e = 0; e < 4; e++) wq[e] = taps(4 * lane + e);
#pragma unroll
            for (int k0 = 0; k0 < QR; k0 += 4) {
              const int t0 = 64 * blk + SP * cr + QR * pw + k0;
              const bool ok[4] = {inrow(t0), inrow(t0 + 1), inrow(t0 + 2), inrow(t0 + 3)};
              uint2 o[4];
              conv16(xq, k0, wq, ok, o);
#pragma unroll
              for (int k = 0; k < 4; k++)
                *reinterpret_cast<uint2*>(&wsme->q[blk % kPfcRQ][QR * pw + k0 + k][4 * lane]) = o[k];
            }
          }
          if (64 * (blk + 1) < pos0 + T && loads) load_q(blk + 1);  // the next block's q̂ rows, under its chunks
        }
        PFC_ST(2);
        // published: the share warps' rows written (arrive; the publishing warp waits, fences, counts)
        {  // (L ids: a share warp arrives at chunk c + L only after the count of chunk c was published)
          const int pb_ = c % kPfcLead == 0 ? kBarPubA : kBarPubB + c % kPfcLead - 1;
          if (pw == 5) {
            pf_sync(pb_, 6 * 32);
            if (lane == 0) pfc_publish(cnt, unsigned(c + 1));
            __syncwarp();
          } else {
            pf_arrive(pb_, 6 * 32);
          }
        }
        PFC_ST(3);
        if (c + 2 < nch && loads) load_k(cgl + 2, kbc);
        PFC_ST(4);
      };
      for (int c = 0; c < nch; c += 2) {
        step(c, kb0);
        if (c + 1 < nch) step(c + 1, kb1);
      }
    } else {
      // ---- stage warps (pw 6, 7): stage s of chunk j — every share of its k̂ rows gathered once their owners' counts
      // say so, own v rows (half pw − 6 of the chunk's 22 tokens), β, g2 —, then at a block's first chunk its q̂ and
      // token gates; then the ring barrier for the share warps. Raw v rows two chunks ahead (two register sets), the
      // β / gate words likewise, the token gate words a block ahead.
      constexpr int NRV = 11 + 3, NPP = NP > 32 ? 2 : 1;  // v channel pairs a lane
      const int hv = pw - 6, p2 = pt - 6 * 32;           // 0 … 63
      unsigned slot[NC];  // the cluster's workspace slots, rank order (the peers' SM ids, once from their shared memory)
      PfcWs* wsr[NC];
#pragma unroll
      for (int r = 0; r < NC; r++) slot[r] = pfc_ld_cl(pf_mapa(smem_u32(&sm.slot), r)), wsr[r] = &g_pfc_ws[slot[r]];
      float4 wv[2][2];
#pragma unroll
      for (int pp = 0; pp < NPP; pp++) {
        const int p = min(lane + 32 * pp, NP - 1);
        wv[pp][0] = taps(QK + 2 * p), wv[pp][1] = taps(QK + 2 * p + 1);
      }
      auto load_v = [&](int cgl, uint32_t (&r)[NPP * NRV]) {
        const int ta = kPfcB * cgl / 3 + 11 * hv;
#pragma unroll
        for (int pp = 0; pp < NPP; pp++) {
          const int p = min(lane + 32 * pp, NP - 1);
#pragma unroll
          for (int i = 0; i < NRV; i++) r[pp * NRV + i] = ld4(QK + 2 * p, ta - 3 + i);
        }
      };
      auto load_bg = [&](int cgl, bf16 (&wd)[2]) {  // positions lane, lane + 32 of chunk cgl: gate words (warp 6), β (7)
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
          const int p = kPfcB * cgl + lane + 32 * rr, t = p / 3, u = p % 3;
          wd[rr] = __float2bfloat16_rn(0.f);
          if (inrow(t)) {
            if (hv == 1) wd[rr] = in.beta[size_t(row0 + t - pos0) * in.ld_beta + h * U + u];
            else if (u == 0) wd[rr] = in.g[size_t(row0 + t - pos0) * in.ld_g + h];
          }
        }
      };
      auto load_gt = [&](int blk, bf16 (&gw)[2]) {  // warp 6: the token gate words of block blk
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
          const int t = 64 * blk + lane + 32 * rr;
          gw[rr] = inrow(t) ? in.g[size_t(row0 + t - pos0) * in.ld_g + h] : __float2bfloat16_rn(0.f);
        }
      };
      // (P4877-style policies, kPfcSafeGate: Frost's own log2 gate from A_log — Consts::a holds A_log for them)
      float ga2 = 0.f;
      if constexpr (OptPfcSafe<P>::v) ga2 = pfc_safe_a<P>(ga);
      auto gate2w = [&](bf16 x) {
        if constexpr (OptPfcSafe<P>::v) return pfc_safe_g2(bf(x), gdt, ga2);
        else return __fmul_rn(pfc_logdecay<P>(bf(x), gdt, ga), kLog2e);
      };
      // 16-B pieces of a 64-row tile a stage thread copies: piece i → row (p2 >> 4) + 4 i, column 8 (p2 & 15), of share
      // 4 i / SP (a compile-time owner a piece)
      auto gather = [&](bf16 (*dst)[kPfcKP], bool kq, int ring) {
#pragma unroll
        for (int i = 0; i < 16; i++) {
          const int row = (p2 >> 4) + 4 * i, col = 8 * (p2 & 15), r = 4 * i / SP;
          const bf16* src = kq ? &wsr[r]->k[ring][row - SP * r][col] : &wsr[r]->q[ring][row - SP * r][col];
          cp16(&dst[row][col], src);
        }
        cp_commit();
      };
      // tc = ct − ct[(64cb − 1) / 3] of a chunk at cb (warp 6; a, c: ct at lane, lane + 32)
      auto tc_of = [&](int s, int cb, float a, float c) {
        const float pre = cb > 0 ? __shfl_sync(0xffffffffu, (64 * cb - 1) / 3 < 32 ? a : c, ((64 * cb - 1) / 3) & 31) : 0.f;
        sm.tc[s][lane] = __fsub_rn(a, pre), sm.tc[s][lane + 32] = __fsub_rn(c, pre);
      };
      uint32_t vb0[NPP * NRV], vb1[NPP * NRV];
      bf16 bg0[2], bg1[2], gtw[2];
      load_v(cg0, vb0);
      load_bg(cg0, bg0);
      if (nch > 1) load_v(cg0 + 1, vb1), load_bg(cg0 + 1, bg1);
      if (hv == 0) load_gt(cg0 / 3, gtw);
      auto step = [&](int j, uint32_t (&vbj)[NPP * NRV], bf16 (&bgj)[2]) {
        const int s = j & 1, cgl = cg0 + j, blk = cgl / 3, pb = kPfcB * cgl;
#ifdef PLUS_DELTA_STAMP
        const bool work = work0 && !(smode == 1 && j >= 1);
#else
        constexpr bool work = true;
#endif
        if (j >= 2) pf_sync(kBarFree + s, FB);
        PFC_ST(1);
        if (p2 < NC) {  // every owner (this CTA too) has published chunk j's share
#pragma unroll
          for (int r = 0; r < NC; r++) {
            if (p2 == r) {
              const unsigned* pc = &g_pfc_cnt[slot[r]][0];
              while (int(pfc_ld_relaxed(pc) - unsigned(j + 1)) < 0) {
              }
              (void)pfc_ld_acquire(pc);
            }
          }
        }
        pf_sync(kBarStage, 64);
        PFC_ST(2);
        gather(sm.kt[s], true, j % kPfcRK);
        if (work) {  // own v rows (two channels of one update a lane pair)
          const int ta = pb / 3 + 11 * hv;
#pragma unroll
          for (int k = 0; k < 11; k++) {
            const int t = ta + k;
            const bool ok = inrow(t);
#pragma unroll
            for (int pp = 0; pp < NPP; pp++) {
              const int p = lane + 32 * pp, cv = 2 * p, u = cv / R, r = cv % R, i = 3 * t + u - pb;
              const uint32_t* xv = vbj + pp * NRV;
              const float y0 =
                  pfc_conv<P>(pfc_lo(xv[k]), pfc_lo(xv[k + 1]), pfc_lo(xv[k + 2]), pfc_lo(xv[k + 3]), wv[pp][0]);
              const float y1 =
                  pfc_conv<P>(pfc_hi(xv[k]), pfc_hi(xv[k + 1]), pfc_hi(xv[k + 2]), pfc_hi(xv[k + 3]), wv[pp][1]);
              if (p < NP && i >= 0 && i < kPfcB) {
                sm.vt[s][r][i] = __float2bfloat16_rn(ok ? y0 : 0.f);
                sm.vt[s][r + 1][i] = __float2bfloat16_rn(ok ? y1 : 0.f);
              }
            }
          }
        }
        if (hv == 1) {  // β of positions lane, lane + 32
#pragma unroll
          for (int rr = 0; rr < 2; rr++) sm.bt[s][lane + 32 * rr] = inrow((pb + lane + 32 * rr) / 3) ? sig<P>(bf(bgj[rr])) : 0.f;
        } else {  // the chunk's scan of the log2 decays (sub-token 0; else 0): cs, cp = ex2(cs), dc = ex2(cs₆₃ − cs); tc
          float a, c;
          {
            const int pa = pb + lane, pc = pa + 32;
            a = inrow(pa / 3) && pa % 3 == 0 ? gate2w(bgj[0]) : 0.f;
            c = inrow(pc / 3) && pc % 3 == 0 ? gate2w(bgj[1]) : 0.f;
          }
          pfc_scan(a, c, lane);
          const float last = __shfl_sync(0xffffffffu, c, 31);
          sm.cs[s][lane] = a, sm.cs[s][lane + 32] = c;
          sm.cp[s][lane] = ex2(a), sm.cp[s][lane + 32] = ex2(c);
          sm.dc[s][lane] = ex2(__fsub_rn(last, a)), sm.dc[s][lane + 32] = ex2(__fsub_rn(last, c));
          if (!(j == 0 || cgl % 3 == 0)) tc_of(s, cgl % 3, sm.ct[lane], sm.ct[lane + 32]);  // (a block's first: below)
        }
        if (j + 2 < nch && loads) load_v(cgl + 2, vbj), load_bg(cgl + 2, bgj);
        cp_wait<0>();
        pf_arrive(kBarFull + s, FB);
        PFC_ST(3);
        if (j == 0 || cgl % 3 == 0) {  // the block's q̂ and token gates — after the chunk's stage: the math warps read q̂
          if (j > 0) pf_sync(kBarQFree, QB);  // only from the A tile on
          gather(sm.qt, false, blk % kPfcRQ);
          if (hv == 0) {  // the block's token scan ct, this chunk's tc
            float a = inrow(64 * blk + lane) ? gate2w(gtw[0]) : 0.f, c = inrow(64 * blk + lane + 32) ? gate2w(gtw[1]) : 0.f;
            pfc_scan(a, c, lane);
            sm.ct[lane] = a, sm.ct[lane + 32] = c;
            tc_of(s, cgl % 3, a, c);
            if (64 * (blk + 1) < pos0 + T && loads) load_gt(blk + 1, gtw);
          }
          cp_wait<0>();
          pf_arrive(kBarQFull, QB);
        }
        if (j + kPfcLead < nch) pf_arrive(kBarRing + j % kPfcLead, 64 + 6 * 32);  // this thread's copies of chunk j landed: the
        PFC_ST(4);                                                       // share warps may refill its ring slots
      };
      for (int j = 0; j < nch; j += 2) {
        step(j, vb0, bg0);
        if (j + 1 < nch) step(j + 1, vb1, bg1);
      }
    }
#ifdef PLUS_DELTA_STAMP
    pst[0] = dst_clk() - pt0;
    if (lane == 0 && (pw == 0 || pw == 6)) {
      unsigned* gd = g_dst[blockIdx.y * gridDim.x + blockIdx.x] + (pw == 0 ? 16 : 24);
#pragma unroll
      for (int i = 0; i < 5; i++) gd[i] = pst[i];
    }
#endif
    // new conv state = the last 3 pre-conv rows of the sequence (q|k by cluster rank 0, own v rows by each CTA)
    for (int i = pt; i < 3 * (CH / 8); i += PREP) {
      const int sr = i / (CH / 8), c = (i % (CH / 8)) * 8, t = pos0 + T - 3 + sr;
      if (c >= QK || cr == 0) {
        const uint4 x = t < pos0 ? *reinterpret_cast<const uint4*>(&sm.hist[3 + t - pos0][c])
                                 : *reinterpret_cast<const uint4*>(in.qkv + size_t(row0 + t - pos0) * in.ld_qkv + chan(c));
        *reinterpret_cast<uint4*>(st.conv + size_t(sr) * K::QKV + chan(c)) = x;
      }
    }
  }
  cl_arrive(), cl_wait();  // the start barrier's counterpart
}

// One layer, B sequences (seq_start [B+1], states [B] device, pos [M] the rows' absolute positions — null: each
// sequence's first row at 0), M rows: the chunked core (a head on NC CTAs) writes o to core, then delta_pfw's gated norm.
// Opts in to its shared memory on the first call (make that call outside a graph capture, e.g. at warm-up). The q̂ / k̂
// shares go through the module's static workspace (g_pfc_ws, g_pfc_cnt: 128 SM slots, 6 MiB).
template <class P, int NC>
void launch_pfc(const Consts<P>& w, const In& in, bf16* core, bf16* o_tap, State* const* states, const int* seq_start,
                const int* pos, int B, int M, cudaStream_t s) {
  if (B <= 0 || M <= 0) return;
  using W = PfcShape<P, NC>;
  constexpr int smem = int(sizeof(PfcSmem<P, NC>));
  static_assert(smem <= kSmemBlock, "delta_pfc: shared memory");
  static const bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(pfc_kernel<P, NC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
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
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, pfc_kernel<P, NC>, w, in, core, states, seq_start, pos));
#ifdef PLUS_DELTA_STAMP
  if (dmode >= 0) {  // phase clocks, averaged over the CTAs, a chunk (one sequence: B 1)
    CUDA_CHECK(cudaDeviceSynchronize());
    static unsigned hd[kDstCta][kDstSlots];
    CUDA_CHECK(cudaMemcpyFromSymbol(hd, g_dst, sizeof(hd)));
    const int ctas = P::kH * NC * B;
    double a[kDstSlots] = {};
    for (int c = 0; c < ctas && c < kDstCta; c++)
      for (int i = 0; i < kDstSlots; i++) a[i] += hd[c][i];
    const double nch = double(3 * M + kPfcB - 1) / kPfcB * ctas;  // chunks (B 1 at position 0) × CTAs
    std::printf("[pstamp] %d CTAs · %d rows · clk a chunk — math warp 0 (group 0): total %.0f · full wait %.0f · "
                "S_b %.0f · S_b barrier %.0f · M + inverse %.0f · Tβ + join %.0f · KS→Y %.0f · U %.0f · S update %.0f\n",
                ctas, M, a[0] / nch, a[1] / nch, a[3] / nch, a[4] / nch, a[5] / nch, a[6] / nch, a[7] / nch, a[8] / nch,
                a[9] / nch);
    for (int w = 0; w < 2; w++) {
      const double* q = a + 16 + 8 * w;
      if (w == 0)
        std::printf("[pstamp]   share warp 0: total %.0f · ring wait %.0f · k̂ + q̂ share %.0f · publish %.0f · loads %.0f\n",
                    q[0] / nch, q[1] / nch, q[2] / nch, q[3] / nch, q[4] / nch);
      else
        std::printf("[pstamp]   stage warp 6: total %.0f · stage free wait %.0f · counts wait %.0f · gather + v %.0f · "
                    "q̂ + ring %.0f\n", q[0] / nch, q[1] / nch, q[2] / nch, q[3] / nch, q[4] / nch);
    }
    std::fflush(stdout);
  }
#endif
  const int warps = M * P::kH;
  pfw_norm_kernel<P><<<(warps + 7) / 8, 256, 0, s>>>(w, in, core, o_tap, M);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace delta
}  // namespace PLUS_NS
