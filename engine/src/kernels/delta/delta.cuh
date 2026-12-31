// delta.cuh — gated delta-rule linear attention (Gated DeltaNet, Kimi Delta Attention, Gated DeltaProduct): decode /
// verify / commit as one kernel skeleton, each model's numerics as a policy. Included by the model's kernel file
// (models/<m>/engine/src/kernels/<family>/<family>.cu: Qwen gdn, GLM kda, Mistral 5 Nano / Flash gdp), which defines its
// policy, wraps the launches in its own API and keeps its prefill kernels (they take the device helpers below; a
// product-form policy may take the library's prefill, delta_pf.cuh, or its wide form delta_pfw.cuh). Types: delta.h.
// Header-only: no build list changes.
//
// dec_kernel<P, SPEC, PEND> (from Qwen Plus gdn.cu: P2503's base kernel + P2504's fused commit; GLM's KDA decode was its
// port with a per-channel decay): grid (H × NC, B), cluster HPK × NC = the HPK v-heads of one k-head × NC V-slices of
// R = DV / NC rows. Each CTA cp.asyncs its constants (conv taps, norm weight, a per-channel dt_bias) before the PDL
// wait, then the rows' inputs (conv window of the k-head's q|k channels and its own v rows, z, β, gate input), then
// streams its S slice [R, 128] fp32 into registers. Per on-chip chunk of ≤ TC rows: conv + silu, e^g, β, l2norm →
// delta rule per row with S in registers → bf16 o → gated RMSNorm (the head's sum over the NC slices through DSMEM,
// fixed order) → core. S is read once and written once a call (stored after the norm's cluster barrier).
//   S in registers: warp wp owns rows v0 + wp·RW + [0, RW); lane (g = lane/8, p = lane%8) holds rows g + 4m (m < RM)
//   at float4 columns p + 8j (j < 4) — every load / store instruction covers whole 128-B lines, a row reduces over 8
//   lanes only (dot4 then row_sum8, the same tree for every policy).
//   Conv state race: q|k channels are shared by the cluster; every CTA has its copy of the old state before the first
//   cluster barrier, cluster rank 0 writes the new q|k state after it. v channels have one owner.
// SPEC (verify): the same arithmetic and outputs, S and the conv state only read; the record of sequence b receives
//   per row e^g, δ, k̂ and the pre-conv x. Once δ is known the update S ← fma(δ, k̂, S·e^g) is elementwise, so the
//   state after any prefix of the rows is rebuilt from the record with the kernel's roundings in its order.
// PEND (with SPEC): the previous verify's kept rows (pending: rows 0 … np−1 of pend[b], np = npend[b] ≤ 0: none) are
//   applied first — the conv window of the new rows comes from (old conv ‖ pending x rows), stored as the committed
//   conv state after the first cluster barrier; S is replayed in registers before the delta rule (commit_kernel's
//   arithmetic, row after row) and stored at once. S read once + written once a round. In place (pend[b] == recs[b])
//   is safe: every pending value a CTA reads is shared at most within its cluster (δ: own rows; k̂, e^g, q|k x: the
//   k-head's cluster; v x: own rows), all of it lands in smem before the first cluster barrier, and every record store
//   comes after it.
// commit_kernel<P>: the pending rows without a new verify (flush; before prefill, snapshots, plain steps), all layers
//   in one launch: pair p = l·B + b advances *states[p] by the first n[b] rows of *recs[p].
// Contracts (every policy): verify + commit(n) == plain on those n rows — S, conv state and core bitwise; a row's bits
// never depend on B or the other sequences (rows alone == batched); a chain of pending verifies + a flush == verify +
// commit after each round. Graph-capturable (device-indexed states / rows, no host sync), no global scratch.
//
// Product form (kUpd = U > 1: Gated DeltaProduct, U Householder updates a token, each with its own key k_u, value v_u
// and strength β_u, one decay a token before the first; Mistral 5 Nano's GDP): per token and v row r
//   S0 = S·e^g (once) ; a_u = S0·k̂_u, aq = S0·q̂ (one round of U + 1 row reductions on S0)
//   δ_u = β_u·(v_u[r] − (a_u + Σ_{w<u} δ_w·(k̂_w·k̂_u)))      fma chain over w ascending
//   o = aq + Σ_u δ_u·(q̂·k̂_u)                                fma chain over u ascending
//   S ← fma(δ_U−1, k̂_U−1, … fma(δ_0, k̂_0, S0))             commit's replay: the same roundings in the same order
// — the sequential rule (δ_u from S after update u−1, o from S after the last) in exact arithmetic, with one reduction
// round a token instead of U + 1; the Gram scalars k̂_w·k̂_u, q̂·k̂_u come from the l2norm phase (same warp tree).
// The library prefill (delta_pf.cuh, delta_pfw.cuh) runs the same per-token function: prefill == dec bitwise for such a
// policy.
//
// ---- the policy: a struct of static constexpr fields (the model's kernel file) ------------------------------------
//   shape     kH, kHK          v-heads / k-heads of the rank (HPK = kH / kHK v-heads share a k-head's q, k)
//             kTC              rows a chunk on chip (smem)
//             kMinBlocks       __launch_bounds__ min blocks an SM
//             kRecRows         rows of one sequence a verify call holds (record capacity)
//             kRecEg, kRecDl, kRecK, kRecX   the record's per-row strides (elements)
//   numerics  ConvW, kConv     conv taps: Conv::bfp — bf16 taps, each product rounded to bf16, fp32 adds (vLLM's
//                              causal_conv1d_update) | Conv::fma — fp32 taps, an fma chain in tap order
//             kGateCh          e^g per key channel (true) or one per v-head (false); dt_bias likewise
//             kGate, kGateLB   e^g: Gate::softplus — exp(A·softplus(a + dt_bias)), IEEE expf / logf, A = −exp(A_log)
//                              | Gate::lbsig — ex2.approx(lb·sigmoid(expA·(g + dt_bias))·log2 e), expA = exp(A_log)
//             kL2, kL2Eps      l2norm: L2::div — x / sqrtf(Σx² + eps) | L2::rsq — x · rsqrtf(Σx² + eps); q also ·128^-½
//                              ((q · r) · 128^-½) | L2::cake — L2::rsq with q · (r · 128^-½) (FlashInfer Cake's q_norm)
//             kSig             sigmoid of β and of the output gate z: Sig::ieee — 1/(1 + expf(−x)) | Sig::fast — __expf
//             kNormEps         gated RMSNorm eps (see kOGate), o bf16
//   launch    kPdlAlways       PDL entry (launch_dependents, then wait) always | only when the launch asks (`pdl`)
//   optional (a policy without the field gets the default — Qwen's and GLM's shape):
//             kUpd   (1)       updates a token, U; > 1: the product form above
//             kDV    (128)     v rows of a head (state [DV][128]); z, core and the norm group are DV wide
//             kNC    (2)       CTAs a v-head (V-slices of R = DV / NC rows; R a multiple of 32)
//             kOGate (sig_after)  OGate::sig_after — core = bf16(((o·rsqrt(Σo²/DV + eps))·w)·sigmoid(z)) |
//                              OGate::silu_before (mamba2) — u = o·(z·sigmoid(z)), core = bf16((u·rsqrt(Σu²/DV + eps))·w)
//             kNormPerHead (false)  norm weight [DV] shared by the heads | [H][DV] one per head
//             kPfTC  (8)       rows a chunk of the library prefill (delta_pf.cuh)
//             kDecayLB (none)  Gate::softplus only: a lower bound of the log decay — g = A·softplus(a + dt_bias), then
//                              g < kDecayLB ? kDecayLB : g (torch clamp_min: NaN kept), e^g = expf(g) (Mistral 5 Flash:
//                              −20, params.json gdp.decay.lower_bound; the fork's F/gdp.py compute_log_decay /
//                              F/gdp_log_decay.py tl.maximum). Absent: no bound — decay<P> compiles to the unbounded
//                              softplus_eg as before (an `if constexpr` on the field's presence), so a policy without
//                              it keeps its bits. With it, a value above the bound takes the same multiply and expf.
//             kSoftplusLog1p (false)  with kDecayLB: softplus = log1pf(expf(x)) (torch F.softplus — Mistral 5 Flash's
//                              official decode, P4868) instead of logf(1 + expf(x)); a policy for the decode / verify
//                              launches (the library prefills take the same decay<P>: give them the policy without it
//                              where the official prefill keeps log(1 + exp))
//             kGateCake (false)  Gate::softplus without kDecayLB: e^g as FlashInfer 0.7.6.post1's Cake GDP decode
//                              kernel (cake_gdp_backend/csrc *_kernel.cu, built -O3 without fast math): Consts::a holds
//                              A_log (not −exp(A_log)); x = a + dt_bias, sp = x ≤ 20 ? lg2.approx.ftz(1 + __expf(x)) ·
//                              0.6931472f : x, e^g = __expf(−__expf(A_log) · sp) (Mistral 5 Nano's official decode /
//                              verify, P4876); a policy for the decode / verify launches
//             kBetaRcp (false)  β (not the output gate z) as Cake's: rcp.approx.ftz(1 + __expf(−b)) instead of sig<P>
//             kPfcSafeGate (false)  delta_pfc.cuh (P2966) only: the chunk scan's log2 decay as cuDNN Frost's in-kernel
//                              gate (safe_gate, the fork's prefill of a checkpoint without a decay bound: Consts::a holds
//                              A_log): a' = −ex2.approx.ftz(A_log · log2 e) · log2 e, sp = x < 20 ? lg2.approx.ftz(__expf(x)
//                              + 1) · ln 2 : x, g₂ = sp · a' (Frost gdn_prefill_f16.py safe_gate, tile_dsl softplus2; its
//                              fastmath exp / log lowered as CUDA's __expf / lg2.approx.ftz · ln 2) instead of
//                              (A · softplus) · log2 e (Mistral 5 Nano P4877)
// Fixed for every policy: q / k head dim 128, 4 conv taps, conv silu = bf16(c / (1 + __expf(−c))), 256 threads, the S
// layout and reduction trees above, the commit's 64-row blocks.
// Rank-local channel order of the pre-conv row (conv taps, conv state, record x): q [HK][128] | k [HK][U][128] |
// v [H][U][DV]. Record per row: e^g [H] (or [H][128]), δ [H][U][DV], k̂ [HK][U][128], x [QKV] — each at its stride.
#pragma once
#include <cooperative_groups.h>

#include <cstdio>
#include <type_traits>

#include "core/common.h"
#include "core/log.h"
#include "kernels/delta/delta.h"

namespace PLUS_NS {
namespace delta {

enum class Conv : int { bfp = 0, fma = 1 };
enum class Gate : int { softplus = 0, lbsig = 1 };
enum class L2 : int { div = 0, rsq = 1, cake = 2 };
enum class Sig : int { ieee = 0, fast = 1 };
enum class OGate : int { sig_after = 0, silu_before = 1 };

constexpr int kD = 128;                      // q / k head dim (and v of the default policies)
constexpr int kNC = 2, kR = kD / kNC;        // defaults: CTAs a v-head, v rows a CTA
constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kCH = 2 * kD + kR;             // default conv channels a CTA: q | k of the k-head, own v rows
constexpr int kRW = kR / kWarps, kRM = kRW / 4;  // default S rows a warp, a lane
constexpr int kCmRows = 64, kCmJ = kCmRows / kWarps;  // commit: S rows a block, a thread
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kQScale = 0.08838834764831845f;  // 128^-½
static_assert(kRW % 4 == 0 && kR % kWarps == 0 && kR % 8 == 0, "split");

// ---- device helpers (also the models' prefill kernels') ----------------------------------------------------------
__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }      // Sig::fast
__device__ __forceinline__ float sig_ieee(float x) { return 1.f / (1.f + expf(-x)); }   // Sig::ieee
__device__ __forceinline__ float word_bf(uint32_t word, int h) {  // column h's bf16 from the 4-B word holding it
  const uint16_t u = (h & 1) ? uint16_t(word >> 16) : uint16_t(word & 0xffffu);
  return __bfloat162float(__ushort_as_bfloat16(u));
}
// Gate::lbsig in log2: lb · sigmoid(expA · (g + dtb)) · log2(e) (decay e^g = ex2 of it)
__device__ __forceinline__ float lbsig_g2(float g, float dtb, float expA, float lb) {
  return lb * sigm(expA * (g + dtb)) * kLog2e;
}
// Gate::softplus: exp(A · softplus(a + dtb)), softplus linear above 20
__device__ __forceinline__ float softplus_eg(float a, float dtb, float A) {
  const float xa = a + dtb;
  const float sp = xa <= 20.f ? logf(1.f + expf(xa)) : xa;
  return expf(A * sp);
}
// Gate::softplus with a log-decay lower bound (policy kDecayLB): g = A · softplus(a + dtb) as softplus_eg, clamped from
// below to lb (NaN kept, as torch clamp_min), e^g = expf(g). L1P (policy kSoftplusLog1p, off by default): softplus as
// torch's F.softplus (beta 1, threshold 20: x > 20 ? x : log1pf(expf(x)) — ATen's CUDA softplus kernel, opmath fp32)
// instead of logf(1 + expf(x))
template <bool L1P = false>
__device__ __forceinline__ float softplus_g_lb(float a, float dtb, float A, float lb) {
  const float xa = a + dtb;
  const float sp = xa <= 20.f ? (L1P ? log1pf(expf(xa)) : logf(1.f + expf(xa))) : xa;
  const float g = A * sp;
  return g < lb ? lb : g;
}
__device__ __forceinline__ float softplus_eg_lb(float a, float dtb, float A, float lb) {
  return expf(softplus_g_lb(a, dtb, A, lb));
}
// the approximate MUFU forms (ftz) the official Cake / Frost kernels spell out (kGateCake, kBetaRcp, kPfcSafeGate)
__device__ __forceinline__ float lg2_ftz(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float ex2_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcp_ftz(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
constexpr float kLn2f = 0.6931472f;  // the Cake kernels' literal (= fl(ln 2))
// kGateCake: Cake's fused gate — x = a + dtb; softplus threshold 20 (x ≤ 20: lg2.approx.ftz(1 + __expf(x)) · ln 2);
// e^g = __expf(−__expf(A_log) · softplus) — the kernel's own statements, in its order
__device__ __forceinline__ float cake_eg(float a, float dtb, float alog) {
  const float x = a + dtb;
  float sp = x;
  if (x <= 20.f) sp = lg2_ftz(1.0f + __expf(x)) * kLn2f;
  const float ea = __expf(alog);
  return __expf(-ea * sp);
}
// kBetaRcp: Cake's β = approx_rcp(1 + __expf(−b))
__device__ __forceinline__ float cake_beta(float b) { return rcp_ftz(1.0f + __expf(-b)); }
// conv1d (4 taps) + silu, rounded to bf16. Conv::fma: fp32 fma chain in tap order; Conv::bfp: products rounded to bf16
__device__ __forceinline__ float silu_bf(float acc) { return bfr(acc / (1.f + __expf(-acc))); }
__device__ __forceinline__ float conv_silu_fma(float x0, float x1, float x2, float x3, const float4& w) {
  float acc = x0 * w.x;
  acc = fmaf(x1, w.y, acc);
  acc = fmaf(x2, w.z, acc);
  acc = fmaf(x3, w.w, acc);
  return silu_bf(acc);
}
__device__ __forceinline__ float conv_silu_bfp(float x0, float x1, float x2, float x3, const float4& w) {
  float acc = bfr(w.x * x0);
  acc += bfr(w.y * x1);
  acc += bfr(w.z * x2);
  acc += bfr(w.w * x3);
  return silu_bf(acc);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);  // identical result in every lane
  return v;
}
__device__ __forceinline__ float row_sum8(float v) {  // over the 8 lanes of a row group, same result in each
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v + __shfl_xor_sync(0xffffffffu, v, 4);
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {  // async 16-B global → smem (L2 only)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N = 0>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
// split cluster barrier (all threads, converged): arrive has release semantics unless relaxed; wait is acquire
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }

// More rows than a record holds: `say` threads print, every thread traps. Not inlined and noreturn, so the printf call
// stays out of the kernels' register allocation: nothing is live across the call.
[[noreturn]] static __device__ __noinline__ void rec_overflow(const char* fn, int seq, int rows, int cap, bool say) {
  if (say) printf("[delta] %s: sequence %d: %d rows > record capacity %d\n", fn, seq, rows, cap);
  __trap();
}

// ---- policy-derived shape and numerics ---------------------------------------------------------------------------
// optional policy fields: the policy's value, else the default
#define PLUS_DELTA_OPT(NAME, FIELD, TYPE, DEF)                                      \
  template <class P, class = void>                                                  \
  struct NAME {                                                                     \
    static constexpr TYPE v = DEF;                                                  \
  };                                                                                \
  template <class P>                                                                \
  struct NAME<P, std::void_t<decltype(P::FIELD)>> {                                 \
    static constexpr TYPE v = P::FIELD;                                             \
  };
PLUS_DELTA_OPT(OptUpd, kUpd, int, 1)
PLUS_DELTA_OPT(OptDV, kDV, int, kD)
PLUS_DELTA_OPT(OptNC, kNC, int, kNC)
PLUS_DELTA_OPT(OptOGate, kOGate, OGate, OGate::sig_after)
PLUS_DELTA_OPT(OptNormPerHead, kNormPerHead, bool, false)
PLUS_DELTA_OPT(OptPfTC, kPfTC, int, 8)
PLUS_DELTA_OPT(OptLog1p, kSoftplusLog1p, bool, false)
PLUS_DELTA_OPT(OptCake, kGateCake, bool, false)
PLUS_DELTA_OPT(OptBetaRcp, kBetaRcp, bool, false)
PLUS_DELTA_OPT(OptPfcSafe, kPfcSafeGate, bool, false)
#undef PLUS_DELTA_OPT
// presence-only optional field (no default value: absent = the code path without it)
template <class P, class = void>
struct HasDecayLB : std::false_type {};
template <class P>
struct HasDecayLB<P, std::void_t<decltype(P::kDecayLB)>> : std::true_type {};

template <class P>
struct Shape {
  static constexpr int H = P::kH, HK = P::kHK, HPK = H / HK;
  static constexpr int U = OptUpd<P>::v, DV = OptDV<P>::v, NC = OptNC<P>::v, R = DV / NC;  // R: v rows a CTA
  static constexpr int KQ = HK * kD, KK = HK * U * kD, QKV = KQ + KK + H * U * DV;  // q | k | v channels of the rank
  static constexpr int CH = (1 + U) * kD + U * R;  // conv channels a CTA: q | k of the k-head, own v rows (each update)
  static constexpr int RW = R / kWarps, RM = RW / 4;  // S rows a warp, a lane
  static constexpr int TC = P::kTC, GW = P::kGateCh ? kD : 1;  // e^g values a row of a v-head
  static constexpr int NG = U * (U - 1) / 2;                    // product form: Gram scalars k̂_w·k̂_u (w < u)
  static constexpr int NSC = U == 1 ? 1 : U + NG + U;           // scalars a row: β_u (| k̂_w·k̂_u | q̂·k̂_u)
  static constexpr OGate OG = OptOGate<P>::v;
  static constexpr bool NWH = OptNormPerHead<P>::v;
  static constexpr int CMB = DV / kCmRows;  // commit blocks a head
  static_assert(H % HK == 0 && TC >= 1 && TC <= P::kRecRows, "policy shape");
  static_assert(U >= 1 && DV % kCmRows == 0 && DV % NC == 0 && R % 32 == 0 && RW % 4 == 0, "policy shape: U, DV, NC");
  static_assert(P::kGateCh || P::kRecEg % 4 == 0, "a head gate's pending e^g is read as the 16-B chunk holding it");
  static_assert(cdiv(QKV, kThreads * 8) <= H * CMB, "commit: conv-shift blocks");
  // product form, row scalar index: Gram k̂_w·k̂_u (w < u), q̂·k̂_u
  static __host__ __device__ constexpr int gi(int w, int u) { return U + w * (2 * U - w - 1) / 2 + (u - w - 1); }
  static __host__ __device__ constexpr int qi(int u) { return U + NG + u; }
};

// The model's constants for one layer (device pointers): conv taps [QKV][4] (ConvW), the gate's per-head scale a [H]
// (Gate::softplus: A = −exp(A_log); Gate::lbsig: exp(A_log)), dt_bias [H] or [H][128] (kGateCh), norm weight [DV]
// ([H][DV] with kNormPerHead).
template <class P>
struct Consts {
  const typename P::ConvW* conv_w = nullptr;
  const float* a = nullptr;
  const float* dt_bias = nullptr;
  const bf16* norm_w = nullptr;
};

template <class P>
__device__ __forceinline__ float sig(float x) {
  if constexpr (P::kSig == Sig::ieee) return sig_ieee(x);
  else return sigm(x);
}
template <class P>
__device__ __forceinline__ float beta_of(float x) {  // β from its logit (the output gate z keeps sig<P>)
  if constexpr (OptBetaRcp<P>::v) return cake_beta(x);
  else return sig<P>(x);
}
// l2norm of one vector's lane float4 from its sum of squares ss (warp_sum of dot4): q (with 128^-½) or a key
template <class P>
__device__ __forceinline__ void l2_apply(float4& x, float ss, bool is_q) {
  if constexpr (P::kL2 == L2::div) {
    const float n = sqrtf(ss + P::kL2Eps);
    if (is_q) x.x = x.x / n * kQScale, x.y = x.y / n * kQScale, x.z = x.z / n * kQScale, x.w = x.w / n * kQScale;
    else x.x /= n, x.y /= n, x.z /= n, x.w /= n;
  } else if constexpr (P::kL2 == L2::rsq) {
    const float r = rsqrtf(ss + P::kL2Eps);
    if (is_q) x.x = x.x * r * kQScale, x.y = x.y * r * kQScale, x.z = x.z * r * kQScale, x.w = x.w * r * kQScale;
    else x.x *= r, x.y *= r, x.z *= r, x.w *= r;
  } else {  // L2::cake: Cake's k · k_norm, q · (rsqrt · scale)
    const float r = rsqrtf(ss + P::kL2Eps);
    const float f = is_q ? r * kQScale : r;
    x.x *= f, x.y *= f, x.z *= f, x.w *= f;
  }
}
template <class P>
__device__ __forceinline__ float decay(float x, float dtb, float a) {  // e^g from the raw gate input x
  if constexpr (P::kGate == Gate::softplus) {
    if constexpr (OptCake<P>::v) {  // (a = A_log: Consts' contract for such a policy)
      static_assert(!HasDecayLB<P>::value, "kGateCake: no decay bound (Cake is taken only without one)");
      return cake_eg(x, dtb, a);
    } else if constexpr (HasDecayLB<P>::value) return expf(softplus_g_lb<OptLog1p<P>::v>(x, dtb, a, P::kDecayLB));
    else return softplus_eg(x, dtb, a);
  } else {
    static_assert(!HasDecayLB<P>::value, "kDecayLB: Gate::softplus only");
    return ex2(lbsig_g2(x, dtb, a, P::kGateLB));
  }
}
// the gated norm: the value its sum of squares runs over (o, or mamba2's o·silu(z)), and one output element
template <class P>
__device__ __forceinline__ float gate_in(float o, float z) {
  if constexpr (Shape<P>::OG == OGate::silu_before) return o * (z * sig<P>(z));
  else return o;
}
template <class P>
__device__ __forceinline__ float gate_out(float o, float z, float rstd, float w) {
  if constexpr (Shape<P>::OG == OGate::silu_before) return o * (z * sig<P>(z)) * rstd * w;
  else return o * rstd * w * sig<P>(z);
}

// product form, l2norm of one row (warp-wide, lane = float4 column): q̂·128^-½ and the U keys k̂_u in place (the
// sequential form's expressions), then the row's Gram scalars into sc (warp_sum of dot4, lane 0 stores)
template <class P>
__device__ __forceinline__ void l2_gram(float* q, float* k, float* sc, int lane) {
  using K = Shape<P>;
  constexpr int U = K::U;
  float4 qv = reinterpret_cast<float4*>(q)[lane], kv[U];
#pragma unroll
  for (int u = 0; u < U; u++) kv[u] = reinterpret_cast<float4*>(k + u * kD)[lane];
  if constexpr (P::kL2 == L2::div) {
    const float nq = sqrtf(warp_sum(dot4(qv, qv)) + P::kL2Eps);
    qv.x = qv.x / nq * kQScale, qv.y = qv.y / nq * kQScale, qv.z = qv.z / nq * kQScale, qv.w = qv.w / nq * kQScale;
#pragma unroll
    for (int u = 0; u < U; u++) {
      const float nk = sqrtf(warp_sum(dot4(kv[u], kv[u])) + P::kL2Eps);
      kv[u].x /= nk, kv[u].y /= nk, kv[u].z /= nk, kv[u].w /= nk;
    }
  } else if constexpr (P::kL2 == L2::rsq) {
    const float rq = rsqrtf(warp_sum(dot4(qv, qv)) + P::kL2Eps);
    qv.x = qv.x * rq * kQScale, qv.y = qv.y * rq * kQScale, qv.z = qv.z * rq * kQScale, qv.w = qv.w * rq * kQScale;
#pragma unroll
    for (int u = 0; u < U; u++) {
      const float rk = rsqrtf(warp_sum(dot4(kv[u], kv[u])) + P::kL2Eps);
      kv[u].x *= rk, kv[u].y *= rk, kv[u].z *= rk, kv[u].w *= rk;
    }
  } else {  // L2::cake
    l2_apply<P>(qv, warp_sum(dot4(qv, qv)), true);
#pragma unroll
    for (int u = 0; u < U; u++) l2_apply<P>(kv[u], warp_sum(dot4(kv[u], kv[u])), false);
  }
  reinterpret_cast<float4*>(q)[lane] = qv;
#pragma unroll
  for (int u = 0; u < U; u++) reinterpret_cast<float4*>(k + u * kD)[lane] = kv[u];
#pragma unroll
  for (int u = 1; u < U; u++)
#pragma unroll
    for (int w = 0; w < u; w++) {
      const float s = warp_sum(dot4(kv[w], kv[u]));
      if (lane == 0) sc[K::gi(w, u)] = s;
    }
#pragma unroll
  for (int u = 0; u < U; u++) {
    const float s = warp_sum(dot4(qv, kv[u]));
    if (lane == 0) sc[K::qi(u)] = s;
  }
}

// product form, one token on the S rows a lane holds (rows rb + 4m, float4 columns p + 8j): q / k the row's l2-normed
// q̂·128^-½ | k̂ [U][128], ee its e^g as float4 columns, sc its scalars (β_u | Gram), v its conv outputs [U][R] of the
// CTA's rows. o[m] = the row's output (fp32; same value in the row's 8 lanes); REC: δ into dl [U][R] (lane p == 0).
// RM / R: rows a lane and v rows a CTA (default the policy's; delta_pfw.cuh's wider grid has fewer rows a CTA).
// prod_math: the arithmetic on operands already in registers (kk: k̂_u's float4 columns p + 8j, qq: q̂'s)
template <class P, bool REC, int RM, int R>
__device__ __forceinline__ void prod_math(float4 (&S)[RM][4], const float4 (&kk)[Shape<P>::U][4], const float4 (&qq)[4],
                                          const float4 (&ee)[4], const float* sc, const float* v, int rb, int p,
                                          float* dl, float (&o)[RM]) {
  using K = Shape<P>;
  constexpr int U = K::U;
  float a[U][RM], aq[RM];
#pragma unroll
  for (int m = 0; m < RM; m++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      S[m][j].x = __fmul_rn(S[m][j].x, ee[j].x), S[m][j].y = __fmul_rn(S[m][j].y, ee[j].y);
      S[m][j].z = __fmul_rn(S[m][j].z, ee[j].z), S[m][j].w = __fmul_rn(S[m][j].w, ee[j].w);
    }
#pragma unroll
    for (int u = 0; u < U; u++)
      a[u][m] = row_sum8((dot4(S[m][0], kk[u][0]) + dot4(S[m][1], kk[u][1])) +
                         (dot4(S[m][2], kk[u][2]) + dot4(S[m][3], kk[u][3])));
    aq[m] = row_sum8((dot4(S[m][0], qq[0]) + dot4(S[m][1], qq[1])) + (dot4(S[m][2], qq[2]) + dot4(S[m][3], qq[3])));
  }
#pragma unroll
  for (int m = 0; m < RM; m++) {
    const int r = rb + 4 * m;
    float d[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      float c = a[u][m];
#pragma unroll
      for (int w = 0; w < u; w++) c = fmaf(d[w], sc[K::gi(w, u)], c);
      d[u] = (v[u * R + r] - c) * sc[u];
    }
    if (REC && p == 0) {
#pragma unroll
      for (int u = 0; u < U; u++) dl[u * R + r] = d[u];
    }
    float oo = aq[m];
#pragma unroll
    for (int u = 0; u < U; u++) oo = fmaf(d[u], sc[K::qi(u)], oo);
    o[m] = oo;
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        S[m][j].x = fmaf(d[u], kk[u][j].x, S[m][j].x), S[m][j].y = fmaf(d[u], kk[u][j].y, S[m][j].y);
        S[m][j].z = fmaf(d[u], kk[u][j].z, S[m][j].z), S[m][j].w = fmaf(d[u], kk[u][j].w, S[m][j].w);
      }
  }
}
template <class P, bool REC, int RM = Shape<P>::RM, int R = Shape<P>::R>
__device__ __forceinline__ void prod_token(float4 (&S)[RM][4], const float* q, const float* k, const float4 (&ee)[4],
                                           const float* sc, const float* v, int rb, int p, float* dl, float (&o)[RM]) {
  constexpr int U = Shape<P>::U;
  float4 kk[U][4], qq[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    qq[j] = reinterpret_cast<const float4*>(q)[p + 8 * j];
#pragma unroll
    for (int u = 0; u < U; u++) kk[u][j] = reinterpret_cast<const float4*>(k + u * kD)[p + 8 * j];
  }
  prod_math<P, REC, RM, R>(S, kk, qq, ee, sc, v, rb, p, dl, o);
}

template <class P, bool SPEC, bool PEND>
struct __align__(16) DecSmem {
  using K = Shape<P>;
  static constexpr int TC = K::TC, GC = P::kGateCh ? TC : 1, U = K::U, R = K::R;
  alignas(16) bf16 xs[TC + 3][K::CH];             // pre-conv x(t0−3 … t0+n−1) of the CTA's channels (q|k, own v)
  alignas(16) bf16 zs[TC][R];                     // z of own v rows
  alignas(16) bf16 os[TC][R];                     // bf16 o of own v rows
  alignas(16) bf16 gr[GC][P::kGateCh ? kD : 8];   // raw per-channel gate of the head
  alignas(16) float qs[TC][kD], ks[TC][U * kD];   // q̂·128^-½, k̂ (each update)
  alignas(16) float egs[TC][K::GW];               // e^g
  alignas(16) float vs[TC][U * R];                // v (conv output) of own rows (each update)
  alignas(16) float dls[SPEC ? TC : 1][U * R];    // δ of own rows (record; pending rows staged here first)
  alignas(16) float kp[PEND ? TC : 1][U * kD];    // pending rows: k̂ of the k-head
  alignas(16) float ep[PEND ? TC : 1][P::kGateCh ? kD : 4];  // pending e^g (a head gate: the 16-B chunk holding it)
  alignas(16) typename P::ConvW cws[K::CH][4];    // conv taps
  alignas(16) float dtb[P::kGateCh ? kD : 4];     // per-channel dt_bias of the head
  alignas(16) bf16 nw[R];                         // norm weight of own rows
  uint32_t bw[TC][U], aw[TC];                     // raw β words, raw per-head gate words
  float beta[TC][K::NSC], part[TC], rstd[TC];     // β (product form: | Gram scalars), Σ partials, 1/rms
};

template <class P, bool SPEC, bool PEND>
__global__ void __launch_bounds__(kThreads, P::kMinBlocks)
    dec_kernel(Consts<P> w, In in, bf16* __restrict__ core, bf16* __restrict__ o_tap, State* const* __restrict__ states,
               const int* __restrict__ seq_start, Rec* const* __restrict__ recs, Rec* const* __restrict__ pend,
               const int* __restrict__ npend, int pdl) {
  static_assert(SPEC || !PEND, "PEND needs SPEC");
  using K = Shape<P>;
  constexpr int TC = K::TC, U = K::U, R = K::R, CH = K::CH, RW = K::RW, RM = K::RM, NC = K::NC, DV = K::DV;
  constexpr int QK = (1 + U) * kD;  // q|k channels a CTA (shared by the cluster)
  extern __shared__ __align__(16) unsigned char delta_raw[];
  DecSmem<P, SPEC, PEND>& sm = *reinterpret_cast<DecSmem<P, SPEC, PEND>*>(delta_raw);
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  const int cr = int(cl.block_rank()), hk = blockIdx.x / (K::HPK * NC), hl = cr / NC, v0 = (cr % NC) * R;
  const int h = hk * K::HPK + hl, b = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  auto chan = [&](int c) {  // local conv channel → channel of the rank's q|k|v (8-aligned groups stay contiguous)
    if constexpr (U == 1) {
      return c < kD ? hk * kD + c : c < 2 * kD ? K::KQ + hk * kD + (c - kD) : 2 * K::KQ + h * DV + v0 + (c - 2 * kD);
    } else {
      if (c < kD) return hk * kD + c;
      if (c < QK) return K::KQ + hk * U * kD + (c - kD);
      const int cv = c - QK;
      return K::KQ + K::KK + h * U * DV + (cv / R) * DV + v0 + cv % R;
    }
  };
  // constants first (no step kernel writes them): requested before griddepcontrol.wait
  {
    constexpr int CPC = 16 / (4 * int(sizeof(typename P::ConvW))), NCW = CH / CPC;  // channels a 16-B copy
    constexpr int ND = P::kGateCh ? kD / 4 : 0;
    if constexpr (K::NWH) {  // norm weight [H][DV]
      const bf16* nwh = w.norm_w + h * DV + v0;
      for (int i = tid; i < NCW + ND + R / 8; i += kThreads) {
        if (i < NCW) cp16(&sm.cws[i * CPC][0], w.conv_w + size_t(chan(i * CPC)) * 4);
        else if (i < NCW + ND) cp16(&sm.dtb[(i - NCW) * 4], w.dt_bias + h * kD + (i - NCW) * 4);
        else cp16(&sm.nw[(i - NCW - ND) * 8], nwh + (i - NCW - ND) * 8);
      }
    } else {
      for (int i = tid; i < NCW + ND + R / 8; i += kThreads) {
        if (i < NCW) cp16(&sm.cws[i * CPC][0], w.conv_w + size_t(chan(i * CPC)) * 4);
        else if (i < NCW + ND) cp16(&sm.dtb[(i - NCW) * 4], w.dt_bias + h * kD + (i - NCW) * 4);
        else cp16(&sm.nw[(i - NCW - ND) * 8], w.norm_w + v0 + (i - NCW - ND) * 8);
      }
    }
    cp_commit();
  }
  const float ga = __ldg(w.a + h), gdt = P::kGateCh ? 0.f : __ldg(w.dt_bias + h);
  if (P::kPdlAlways || pdl) {
    pdl_launch();
    pdl_wait();
  }
  const int row0 = seq_start[b], T = seq_start[b + 1] - row0;
  if (T <= 0) {  // uniform over the cluster: no barrier is reached
    cp_wait<0>();
    return;
  }
  if (SPEC && T > P::kRecRows) rec_overflow("verify", b, T, P::kRecRows, tid == 0 && cr == 0 && hk == 0);
  const State st = *states[b];
  Rec rc;
  if constexpr (SPEC) rc = *recs[b];
  int np = 0;  // PEND: pending rows of sequence b (≤ 0: none)
  Rec pr;
  if constexpr (PEND) {
    np = max(npend[b], 0);
    if (np > P::kRecRows) rec_overflow("commit", b, np, P::kRecRows, tid == 0 && cr == 0 && hk == 0);
    if (np) pr = *pend[b];
  }
  auto fetch = [&](int t0, int n) {
    constexpr int XC = CH / 8, GC = P::kGateCh ? kD / 8 : 1, ZC = R / 8, WC = U + (P::kGateCh ? 0 : 1);
    const int nx = (n + 3) * XC, ng = P::kGateCh ? n * GC : 0, nz = n * ZC;
    for (int i = tid; i < nx + ng + nz + n * WC; i += kThreads) {
      if (i < nx) {
        const int r = i / XC, c = (i % XC) * 8, t = t0 - 3 + r;
        const bf16* x;
        if (t >= 0) {
          x = in.qkv + size_t(row0 + t) * in.ld_qkv;
        } else if constexpr (PEND) {  // committed conv state = (old conv ‖ pending x) rows np … np+2
          const int k = 3 + t + np;
          x = k < 3 ? st.conv + size_t(k) * K::QKV : pr.x + size_t(k - 3) * P::kRecX;
        } else {
          x = st.conv + size_t(3 + t) * K::QKV;
        }
        cp16(&sm.xs[r][c], x + chan(c));
      } else if (i < nx + ng) {
        const int j = i - nx, r = j / GC, c = (j % GC) * 8;
        cp16(&sm.gr[r][c], in.g + size_t(row0 + t0 + r) * in.ld_g + h * kD + c);
      } else if (i < nx + ng + nz) {
        const int j = i - nx - ng, r = j / ZC, c = (j % ZC) * 8;
        cp16(&sm.zs[r][c], in.z + size_t(row0 + t0 + r) * in.ld_z + h * DV + v0 + c);
      } else if constexpr (U == 1) {
        const int j = i - nx - ng - nz, r = j % n;
        if (j < n) cp4(&sm.bw[r][0], in.beta + size_t(row0 + t0 + r) * in.ld_beta + (h & ~1));
        else cp4(&sm.aw[r], in.g + size_t(row0 + t0 + r) * in.ld_g + (h & ~1));
      } else {
        const int j = i - nx - ng - nz;
        if (j < n * U) {  // β of (head h, update u) at column h·U + u
          const int r = j / U, u = j % U;
          cp4(&sm.bw[r][u], in.beta + size_t(row0 + t0 + r) * in.ld_beta + ((h * U + u) & ~1));
        } else {
          const int r = j - n * U;
          cp4(&sm.aw[r], in.g + size_t(row0 + t0 + r) * in.ld_g + (h & ~1));
        }
      }
    }
    cp_commit();
  };
  auto fetch_pend = [&](int t1, int n) {  // pending rows t1 … t1+n−1: δ of own rows, k̂ of the k-head, e^g of the head
    constexpr int DC = R / 4, KC = kD / 4, EC = P::kGateCh ? kD / 4 : 1, PC = U * DC + U * KC + EC;
    for (int i = tid; i < n * PC; i += kThreads) {
      const int t = i / PC, c = i % PC;
      const size_t tt = size_t(t1 + t);
      if constexpr (U == 1) {
        if (c < DC) cp16(&sm.dls[t][c * 4], pr.dl + tt * P::kRecDl + h * DV + v0 + c * 4);
        else if (c < DC + KC) cp16(&sm.kp[t][(c - DC) * 4], pr.k + tt * P::kRecK + hk * kD + (c - DC) * 4);
        else if constexpr (P::kGateCh)
          cp16(&sm.ep[t][(c - DC - KC) * 4], pr.eg + tt * P::kRecEg + h * kD + (c - DC - KC) * 4);
        else cp16(&sm.ep[t][0], pr.eg + tt * P::kRecEg + (h & ~3));
      } else if (c < U * DC) {
        const int u = c / DC, c4 = (c % DC) * 4;
        cp16(&sm.dls[t][u * R + c4], pr.dl + tt * P::kRecDl + (h * U + u) * DV + v0 + c4);
      } else if (c < U * DC + U * KC) {
        cp16(&sm.kp[t][(c - U * DC) * 4], pr.k + tt * P::kRecK + hk * U * kD + (c - U * DC) * 4);
      } else if constexpr (P::kGateCh) {
        cp16(&sm.ep[t][(c - U * DC - U * KC) * 4], pr.eg + tt * P::kRecEg + h * kD + (c - U * DC - U * KC) * 4);
      } else {
        cp16(&sm.ep[t][0], pr.eg + tt * P::kRecEg + (h & ~3));
      }
    }
    cp_commit();
  };
  fetch(0, min(TC, T));
  if constexpr (PEND) {
    if (np) fetch_pend(0, min(TC, np));
  }
  cp_wait<0>();  // inputs land before the S stream starts (issued alongside, they would arrive only after it)
  __syncthreads();

  const int g = lane >> 3, p = lane & 7;
  float* Sg = st.S + (size_t(h) * DV + v0 + wp * RW + g) * kD + p * 4;
  float4 S[RM][4];
#pragma unroll
  for (int m = 0; m < RM; m++)
#pragma unroll
    for (int j = 0; j < 4; j++) S[m][j] = __ldcs(reinterpret_cast<const float4*>(Sg + m * 512 + j * 32));

  for (int t0 = 0; t0 < T; t0 += TC) {
    const int n = min(TC, T - t0);
    if (t0) {
      fetch(t0, n);
      cp_wait<0>();
      __syncthreads();
    }
    for (int c = tid; c < CH; c += kThreads) {  // conv1d + silu
      float4 wc;
      if constexpr (std::is_same_v<typename P::ConvW, float>) {
        wc = *reinterpret_cast<const float4*>(sm.cws[c]);
      } else {
        wc = make_float4(bf(sm.cws[c][0]), bf(sm.cws[c][1]), bf(sm.cws[c][2]), bf(sm.cws[c][3]));
      }
      float x0 = bf(sm.xs[0][c]), x1 = bf(sm.xs[1][c]), x2 = bf(sm.xs[2][c]);
      for (int i = 0; i < n; i++) {
        const float x3 = bf(sm.xs[3 + i][c]);
        float y;
        if constexpr (P::kConv == Conv::fma) y = conv_silu_fma(x0, x1, x2, x3, wc);
        else y = conv_silu_bfp(x0, x1, x2, x3, wc);
        if (c < kD) sm.qs[i][c] = y;
        else if (c < QK) sm.ks[i][c - kD] = y;
        else sm.vs[i][c - QK] = y;
        x0 = x1, x1 = x2, x2 = x3;
      }
    }
    if constexpr (P::kGateCh) {  // e^g per key channel
      for (int e = tid; e < n * kD; e += kThreads) {
        const int i = e / kD, c = e % kD;
        sm.egs[i][c] = decay<P>(bf(sm.gr[i][c]), sm.dtb[c], ga);
      }
    } else if (tid < n) {  // e^g of the v-head
      sm.egs[tid][0] = decay<P>(word_bf(sm.aw[tid], h), gdt, ga);
    }
    if constexpr (U == 1) {
      if (tid < n) sm.beta[tid][0] = beta_of<P>(word_bf(sm.bw[tid][0], h));
    } else {
      for (int e = tid; e < n * U; e += kThreads) {  // β of each update
        const int i = e / U, u = e % U;
        sm.beta[i][u] = beta_of<P>(word_bf(sm.bw[i][u], h * U + u));
      }
    }
    __syncthreads();
    for (int i = wp; i < n; i += kWarps) {  // l2norm (eps inside the root), q·128^-½
      if constexpr (U == 1) {
        float4 q = reinterpret_cast<float4*>(sm.qs[i])[lane], k = reinterpret_cast<float4*>(sm.ks[i])[lane];
        if constexpr (P::kL2 == L2::div) {
          const float nq = sqrtf(warp_sum(dot4(q, q)) + P::kL2Eps), nk = sqrtf(warp_sum(dot4(k, k)) + P::kL2Eps);
          q.x = q.x / nq * kQScale, q.y = q.y / nq * kQScale, q.z = q.z / nq * kQScale, q.w = q.w / nq * kQScale;
          k.x /= nk, k.y /= nk, k.z /= nk, k.w /= nk;
        } else if constexpr (P::kL2 == L2::rsq) {
          const float rq = rsqrtf(warp_sum(dot4(q, q)) + P::kL2Eps), rk = rsqrtf(warp_sum(dot4(k, k)) + P::kL2Eps);
          q.x = q.x * rq * kQScale, q.y = q.y * rq * kQScale, q.z = q.z * rq * kQScale, q.w = q.w * rq * kQScale;
          k.x *= rk, k.y *= rk, k.z *= rk, k.w *= rk;
        } else {  // L2::cake
          l2_apply<P>(q, warp_sum(dot4(q, q)), true);
          l2_apply<P>(k, warp_sum(dot4(k, k)), false);
        }
        reinterpret_cast<float4*>(sm.qs[i])[lane] = q;
        reinterpret_cast<float4*>(sm.ks[i])[lane] = k;
      } else {  // product form: each key on its own, then the row's Gram scalars
        l2_gram<P>(sm.qs[i], sm.ks[i], sm.beta[i], lane);
      }
    }
    __syncthreads();
    if constexpr (PEND) {
      if (t0 == 0 && np) {  // pending commit: commit_kernel's replay (S·e^g rounded, then the fma(s)), S stored
        for (int t1 = 0; t1 < np; t1 += TC) {
          const int nn = min(TC, np - t1);
          if (t1) {
            __syncthreads();
            fetch_pend(t1, nn);
            cp_wait<0>();
            __syncthreads();
          }
          for (int t = 0; t < nn; t++) {
            if constexpr (U == 1) {
              float4 kk[4], ee[4];
#pragma unroll
              for (int j = 0; j < 4; j++) {
                kk[j] = reinterpret_cast<const float4*>(sm.kp[t])[p + 8 * j];
                if constexpr (P::kGateCh) {
                  ee[j] = reinterpret_cast<const float4*>(sm.ep[t])[p + 8 * j];
                } else {
                  const float e = sm.ep[t][h & 3];
                  ee[j] = make_float4(e, e, e, e);
                }
              }
#pragma unroll
              for (int m = 0; m < RM; m++) {
                const float dl = sm.dls[t][wp * RW + g + 4 * m];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                  S[m][j].x = fmaf(dl, kk[j].x, __fmul_rn(S[m][j].x, ee[j].x));
                  S[m][j].y = fmaf(dl, kk[j].y, __fmul_rn(S[m][j].y, ee[j].y));
                  S[m][j].z = fmaf(dl, kk[j].z, __fmul_rn(S[m][j].z, ee[j].z));
                  S[m][j].w = fmaf(dl, kk[j].w, __fmul_rn(S[m][j].w, ee[j].w));
                }
              }
            } else {  // product form: S·e^g, then one fma an update in order
              float4 kk[U][4], ee[4];
#pragma unroll
              for (int j = 0; j < 4; j++) {
#pragma unroll
                for (int u = 0; u < U; u++) kk[u][j] = reinterpret_cast<const float4*>(sm.kp[t] + u * kD)[p + 8 * j];
                if constexpr (P::kGateCh) {
                  ee[j] = reinterpret_cast<const float4*>(sm.ep[t])[p + 8 * j];
                } else {
                  const float e = sm.ep[t][h & 3];
                  ee[j] = make_float4(e, e, e, e);
                }
              }
#pragma unroll
              for (int m = 0; m < RM; m++) {
                const int r = wp * RW + g + 4 * m;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                  S[m][j].x = __fmul_rn(S[m][j].x, ee[j].x), S[m][j].y = __fmul_rn(S[m][j].y, ee[j].y);
                  S[m][j].z = __fmul_rn(S[m][j].z, ee[j].z), S[m][j].w = __fmul_rn(S[m][j].w, ee[j].w);
                }
#pragma unroll
                for (int u = 0; u < U; u++) {
                  const float dl = sm.dls[t][u * R + r];
#pragma unroll
                  for (int j = 0; j < 4; j++) {
                    S[m][j].x = fmaf(dl, kk[u][j].x, S[m][j].x), S[m][j].y = fmaf(dl, kk[u][j].y, S[m][j].y);
                    S[m][j].z = fmaf(dl, kk[u][j].z, S[m][j].z), S[m][j].w = fmaf(dl, kk[u][j].w, S[m][j].w);
                  }
                }
              }
            }
          }
        }
#pragma unroll
        for (int m = 0; m < RM; m++)
#pragma unroll
          for (int j = 0; j < 4; j++) __stcs(reinterpret_cast<float4*>(Sg + m * 512 + j * 32), S[m][j]);
        __syncwarp();  // the delta rule below rewrites dls rows of this warp (row group's lane 0)
      }
    }
    for (int i = 0; i < n; i++) {
      if constexpr (U == 1) {  // delta rule: S ← S·e^g; δ = β(v − S k̂); S ← S + δ k̂ᵀ; o = S q̂
        float4 kk[4], qq[4], ee[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          kk[j] = reinterpret_cast<const float4*>(sm.ks[i])[p + 8 * j];
          qq[j] = reinterpret_cast<const float4*>(sm.qs[i])[p + 8 * j];
          if constexpr (P::kGateCh) {
            ee[j] = reinterpret_cast<const float4*>(sm.egs[i])[p + 8 * j];
          } else {
            const float e = sm.egs[i][0];
            ee[j] = make_float4(e, e, e, e);
          }
        }
        const float beta = sm.beta[i][0];
        float d[RM];
#pragma unroll
        for (int m = 0; m < RM; m++) {
#pragma unroll
          for (int j = 0; j < 4; j++) {
            S[m][j].x = __fmul_rn(S[m][j].x, ee[j].x), S[m][j].y = __fmul_rn(S[m][j].y, ee[j].y);
            S[m][j].z = __fmul_rn(S[m][j].z, ee[j].z), S[m][j].w = __fmul_rn(S[m][j].w, ee[j].w);
          }
          d[m] = row_sum8((dot4(S[m][0], kk[0]) + dot4(S[m][1], kk[1])) + (dot4(S[m][2], kk[2]) + dot4(S[m][3], kk[3])));
        }
#pragma unroll
        for (int m = 0; m < RM; m++) {
          const int r = wp * RW + g + 4 * m;
          const float dl = (sm.vs[i][r] - d[m]) * beta;
          if (SPEC && p == 0) sm.dls[i][r] = dl;  // same value in the row's 8 lanes
#pragma unroll
          for (int j = 0; j < 4; j++) {
            S[m][j].x = fmaf(dl, kk[j].x, S[m][j].x), S[m][j].y = fmaf(dl, kk[j].y, S[m][j].y);
            S[m][j].z = fmaf(dl, kk[j].z, S[m][j].z), S[m][j].w = fmaf(dl, kk[j].w, S[m][j].w);
          }
          d[m] = row_sum8((dot4(S[m][0], qq[0]) + dot4(S[m][1], qq[1])) + (dot4(S[m][2], qq[2]) + dot4(S[m][3], qq[3])));
        }
        if (p == 0) {
#pragma unroll
          for (int m = 0; m < RM; m++) sm.os[i][wp * RW + g + 4 * m] = __float2bfloat16_rn(d[m]);
        }
      } else {  // product form (prod_token, shared with the library prefill)
        float4 ee[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          if constexpr (P::kGateCh) {
            ee[j] = reinterpret_cast<const float4*>(sm.egs[i])[p + 8 * j];
          } else {
            const float e = sm.egs[i][0];
            ee[j] = make_float4(e, e, e, e);
          }
        }
        float o[RM];
        prod_token<P, SPEC>(S, sm.qs[i], sm.ks[i], ee, sm.beta[i], sm.vs[i], wp * RW + g, p, sm.dls[SPEC ? i : 0], o);
        if (p == 0) {
#pragma unroll
          for (int m = 0; m < RM; m++) sm.os[i][wp * RW + g + 4 * m] = __float2bfloat16_rn(o[m]);
        }
      }
    }
    __syncthreads();
    for (int i = wp; i < n; i += kWarps) {  // Σ x² over this CTA's rows (x = bf16 o, or mamba2's o·silu(z))
      float s = 0.f;
      for (int r = lane; r < R; r += 32) {
        if constexpr (K::OG == OGate::sig_after) {
          const float o = bf(sm.os[i][r]);
          s = fmaf(o, o, s);
        } else {
          const float x = gate_in<P>(bf(sm.os[i][r]), bf(sm.zs[i][r]));
          s = fmaf(x, x, s);
        }
      }
      s = warp_sum(s);
      if (lane == 0) sm.part[i] = s;
    }
    // After this barrier the head's partial sums are visible and every CTA of the cluster holds the old conv state.
    // No global stores are in flight here (a release arrive would wait for them), so S is stored after it.
    cl_arrive(), cl_wait();
    if (tid < n) {
      float tot = 0.f;
#pragma unroll
      for (int j = 0; j < NC; j++) tot += *cl.map_shared_rank(&sm.part[tid], hl * NC + j);
      sm.rstd[tid] = rsqrtf(tot / float(DV) + P::kNormEps);
    }
    cl_arrive_relaxed();  // done reading remote smem; matched by the wait at the end of the chunk
    __syncthreads();
    const bool last = t0 + n == T;
    if (!SPEC && last) {
#pragma unroll
      for (int m = 0; m < RM; m++)
#pragma unroll
        for (int j = 0; j < 4; j++) __stcs(reinterpret_cast<float4*>(Sg + m * 512 + j * 32), S[m][j]);
    }
    for (int e = tid; e < n * R; e += kThreads) {  // gated RMSNorm (kOGate)
      const int i = e / R, r = e % R;
      const size_t at = size_t(row0 + t0 + i) * (K::H * DV) + h * DV + v0 + r;
      const float o = bf(sm.os[i][r]);
      if constexpr (K::OG == OGate::sig_after)
        core[at] = __float2bfloat16_rn(o * sm.rstd[i] * bf(sm.nw[r]) * sig<P>(bf(sm.zs[i][r])));
      else core[at] = __float2bfloat16_rn(gate_out<P>(o, bf(sm.zs[i][r]), sm.rstd[i], bf(sm.nw[r])));
      if (o_tap) o_tap[at] = sm.os[i][r];
    }
    if (!SPEC && last) {  // new conv state = x(T−3 … T−1) = xs rows n … n+2 (q|k by cluster rank 0, v rows by owner)
      for (int i = tid; i < 3 * (CH / 8); i += kThreads) {
        const int s = i / (CH / 8), c = (i % (CH / 8)) * 8;
        if (c >= QK || cr == 0)
          *reinterpret_cast<uint4*>(st.conv + size_t(s) * K::QKV + chan(c)) =
              *reinterpret_cast<const uint4*>(&sm.xs[n + s][c]);
      }
    }
    if constexpr (PEND) {  // committed conv state = x(−3 … −1) = xs rows 0 … 2 of the first chunk, same owners
      if (t0 == 0 && np) {
        for (int i = tid; i < 3 * (CH / 8); i += kThreads) {
          const int s = i / (CH / 8), c = (i % (CH / 8)) * 8;
          if (c >= QK || cr == 0)
            *reinterpret_cast<uint4*>(st.conv + size_t(s) * K::QKV + chan(c)) =
                *reinterpret_cast<const uint4*>(&sm.xs[s][c]);
        }
      }
    }
    if constexpr (SPEC) {  // record rows t0 … t0+n−1: δ of own rows; e^g of the v-head (V-slice 0); k̂ of the k-head
      // and x of the q|k channels (cluster rank 0); x of own v rows — each value written by one CTA
      if constexpr (U == 1) {
        for (int e = tid; e < n * (R / 4); e += kThreads) {
          const int i = e / (R / 4), c = (e % (R / 4)) * 4;
          *reinterpret_cast<float4*>(rc.dl + size_t(t0 + i) * P::kRecDl + h * DV + v0 + c) =
              *reinterpret_cast<const float4*>(&sm.dls[i][c]);
        }
      } else {
        for (int e = tid; e < n * U * (R / 4); e += kThreads) {
          const int i = e / (U * (R / 4)), uc = e % (U * (R / 4)), u = uc / (R / 4), c = (uc % (R / 4)) * 4;
          *reinterpret_cast<float4*>(rc.dl + size_t(t0 + i) * P::kRecDl + (h * U + u) * DV + v0 + c) =
              *reinterpret_cast<const float4*>(&sm.dls[i][u * R + c]);
        }
      }
      if (v0 == 0) {
        if constexpr (P::kGateCh) {
          for (int e = tid; e < n * (kD / 4); e += kThreads)
            reinterpret_cast<float4*>(rc.eg + size_t(t0 + e / (kD / 4)) * P::kRecEg + h * kD)[e % (kD / 4)] =
                reinterpret_cast<const float4*>(sm.egs[e / (kD / 4)])[e % (kD / 4)];
        } else if (tid < n) {
          rc.eg[size_t(t0 + tid) * P::kRecEg + h] = sm.egs[tid][0];
        }
      }
      if (cr == 0) {
        constexpr int KF = U * kD / 4;  // float4 of k̂ a row (the k-head's U keys, contiguous)
        for (int e = tid; e < n * KF; e += kThreads)
          reinterpret_cast<float4*>(rc.k + size_t(t0 + e / KF) * P::kRecK + hk * U * kD)[e % KF] =
              reinterpret_cast<const float4*>(sm.ks[e / KF])[e % KF];
      }
      for (int e = tid; e < n * (CH / 8); e += kThreads) {
        const int i = e / (CH / 8), c = (e % (CH / 8)) * 8;
        if (c >= QK || cr == 0)
          *reinterpret_cast<uint4*>(rc.x + size_t(t0 + i) * P::kRecX + chan(c)) =
              *reinterpret_cast<const uint4*>(&sm.xs[3 + i][c]);
      }
    }
    if (!last) __syncthreads();  // smem reads of this chunk done before the next chunk overwrites it
    cl_wait();  // peers are done with this CTA's part[] before reuse / exit
  }
}

// commit_kernel: grid (H × DV/64, L·B), pair p = blockIdx.y. Block x: v-head x / (DV/64), rows [64 (x % (DV/64)), +64)
// of its S [DV, 128] fp32; thread (warp wp, lane) holds rows wp + 8j (j < 8) at float4 column `lane`, so every load /
// store covers a whole 512-B row. The block stages e^g, δ of its rows and k̂ of the k-head for the n rows, then replays
// row after row S ← fma(δ_t[r], k̂_t[c], S·e^g_t) (product form: S·e^g, then one fma an update in order) —
// dec_kernel's roundings in its order (__fmul_rn keeps the product a separate rounding). The first blocks also shift
// the conv state, one 16-B column chunk a thread (all three rows read before any is written: in place). n ≤ 0: the
// block exits without touching memory.
template <class P>
__global__ void __launch_bounds__(kThreads) commit_kernel(State* const* __restrict__ states,
                                                          Rec* const* __restrict__ recs, const int* __restrict__ nacc,
                                                          int B) {
  using K = Shape<P>;
  constexpr int U = K::U, DV = K::DV;
  __shared__ __align__(16) float egs[P::kRecRows][K::GW], kss[P::kRecRows][U * kD], dls[P::kRecRows][U * kCmRows];
  const int pr = blockIdx.y, n = nacc[pr % B], tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  if (n <= 0) return;
  if (n > P::kRecRows) rec_overflow("commit", pr, n, P::kRecRows, tid == 0 && blockIdx.x == 0 && pr < B);
  const State st = *states[pr];
  const Rec rc = *recs[pr];
  const int h = blockIdx.x / K::CMB, hk = h / K::HPK, r0 = (blockIdx.x % K::CMB) * kCmRows;
  float* Sg = st.S + (size_t(h) * DV + r0 + wp) * kD + lane * 4;
  float4 S[kCmJ];
#pragma unroll
  for (int j = 0; j < kCmJ; j++) S[j] = __ldcs(reinterpret_cast<const float4*>(Sg + j * kWarps * kD));
  // float4 a row: δ (U × 16) | k̂ (U × 32) | e^g (32, per channel)
  constexpr int DC = kCmRows / 4, KC = U * kD / 4, EC = P::kGateCh ? kD / 4 : 0, RC = U * DC + KC + EC;
  for (int e = tid; e < n * RC; e += kThreads) {
    const int t = e / RC, c = e % RC;
    if constexpr (U == 1) {
      if (c < DC) {
        reinterpret_cast<float4*>(dls[t])[c] =
            reinterpret_cast<const float4*>(rc.dl + size_t(t) * P::kRecDl + h * DV + r0)[c];
      } else if (c < DC + kD / 4) {
        reinterpret_cast<float4*>(kss[t])[c - DC] =
            reinterpret_cast<const float4*>(rc.k + size_t(t) * P::kRecK + hk * kD)[c - DC];
      } else {
        reinterpret_cast<float4*>(egs[t])[c - DC - kD / 4] =
            reinterpret_cast<const float4*>(rc.eg + size_t(t) * P::kRecEg + h * kD)[c - DC - kD / 4];
      }
    } else if (c < U * DC) {
      const int u = c / DC;
      reinterpret_cast<float4*>(dls[t] + u * kCmRows)[c % DC] =
          reinterpret_cast<const float4*>(rc.dl + size_t(t) * P::kRecDl + (h * U + u) * DV + r0)[c % DC];
    } else if (c < U * DC + KC) {
      reinterpret_cast<float4*>(kss[t])[c - U * DC] =
          reinterpret_cast<const float4*>(rc.k + size_t(t) * P::kRecK + hk * U * kD)[c - U * DC];
    } else {
      reinterpret_cast<float4*>(egs[t])[c - U * DC - KC] =
          reinterpret_cast<const float4*>(rc.eg + size_t(t) * P::kRecEg + h * kD)[c - U * DC - KC];
    }
  }
  if constexpr (!P::kGateCh) {
    if (tid < n) egs[tid][0] = rc.eg[size_t(tid) * P::kRecEg + h];
  }
  if (blockIdx.x < cdiv(K::QKV, kThreads * 8)) {
    const int c = (blockIdx.x * kThreads + tid) * 8;
    if (c < K::QKV) {
      uint4 x[3];
#pragma unroll
      for (int s = 0; s < 3; s++) {
        const bf16* src = s + n < 3 ? st.conv + size_t(s + n) * K::QKV : rc.x + size_t(s + n - 3) * P::kRecX;
        x[s] = *reinterpret_cast<const uint4*>(src + c);
      }
#pragma unroll
      for (int s = 0; s < 3; s++) *reinterpret_cast<uint4*>(st.conv + size_t(s) * K::QKV + c) = x[s];
    }
  }
  __syncthreads();
  for (int t = 0; t < n; t++) {
    if constexpr (U == 1) {
      const float4 k = reinterpret_cast<const float4*>(kss[t])[lane];
      float4 e;
      if constexpr (P::kGateCh) e = reinterpret_cast<const float4*>(egs[t])[lane];
      else e = make_float4(egs[t][0], egs[t][0], egs[t][0], egs[t][0]);
#pragma unroll
      for (int j = 0; j < kCmJ; j++) {
        const float dl = dls[t][wp + j * kWarps];
        S[j].x = fmaf(dl, k.x, __fmul_rn(S[j].x, e.x)), S[j].y = fmaf(dl, k.y, __fmul_rn(S[j].y, e.y));
        S[j].z = fmaf(dl, k.z, __fmul_rn(S[j].z, e.z)), S[j].w = fmaf(dl, k.w, __fmul_rn(S[j].w, e.w));
      }
    } else {
      float4 e;
      if constexpr (P::kGateCh) e = reinterpret_cast<const float4*>(egs[t])[lane];
      else e = make_float4(egs[t][0], egs[t][0], egs[t][0], egs[t][0]);
#pragma unroll
      for (int j = 0; j < kCmJ; j++) {
        S[j].x = __fmul_rn(S[j].x, e.x), S[j].y = __fmul_rn(S[j].y, e.y);
        S[j].z = __fmul_rn(S[j].z, e.z), S[j].w = __fmul_rn(S[j].w, e.w);
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        const float4 k = reinterpret_cast<const float4*>(kss[t] + u * kD)[lane];
#pragma unroll
        for (int j = 0; j < kCmJ; j++) {
          const float dl = dls[t][u * kCmRows + wp + j * kWarps];
          S[j].x = fmaf(dl, k.x, S[j].x), S[j].y = fmaf(dl, k.y, S[j].y);
          S[j].z = fmaf(dl, k.z, S[j].z), S[j].w = fmaf(dl, k.w, S[j].w);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kCmJ; j++) __stcs(reinterpret_cast<float4*>(Sg + j * kWarps * kD), S[j]);
}

// ---- launches (host) ---------------------------------------------------------------------------------------------
// One layer, B sequences (seq_start [B+1] device, states / recs / pend [B] device): plain (SPEC = PEND = false), verify
// (SPEC), verify with the pending rows applied first (SPEC + PEND). recs / pend / npend unused when their flag is off.
// pdl: launched as a programmatic dependent of the kernel before it (the model's rule, e.g. P380 dec_pdl).
template <class P, bool SPEC, bool PEND>
void launch_dec(const Consts<P>& w, const In& in, bf16* core, bf16* o_tap, State* const* states, Rec* const* recs,
                Rec* const* pend, const int* npend, const int* seq_start, int B, bool pdl, cudaStream_t s) {
  using K = Shape<P>;
  constexpr int smem = int(sizeof(DecSmem<P, SPEC, PEND>));
  if constexpr (smem > kSmemDefault) {  // > 48 KiB dynamic smem: opt in once per instance
    static const bool attr = [] {
      CUDA_CHECK(cudaFuncSetAttribute(dec_kernel<P, SPEC, PEND>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      return true;
    }();
    (void)attr;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(K::H * K::NC, B);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = K::HPK * K::NC, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, dec_kernel<P, SPEC, PEND>, w, in, core, o_tap, states, seq_start, recs, pend,
                                npend, pdl ? 1 : 0));
}

// L layers × B sequences: pair p = l·B + b advances *states[p] by the first n[b] rows of *recs[p] (states, recs [L·B],
// n [B] device; n[b] ≤ 0: unchanged).
template <class P>
void launch_commit(State* const* states, Rec* const* recs, const int* n, int L, int B, cudaStream_t s) {
  if (L <= 0 || B <= 0) return;
  commit_kernel<P><<<dim3(P::kH * Shape<P>::CMB, L * B), kThreads, 0, s>>>(states, recs, n, B);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace delta
}  // namespace PLUS_NS
