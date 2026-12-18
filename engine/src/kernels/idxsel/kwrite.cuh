// kwrite.cuh — writers of the e4m3 key cache the score kernels read (score.cuh Keys: a slot's local index in blocks of
// 64 entries, an entry's 128 e4m3 bytes in MMA order at 128·entry of its block, its fp32 scale after the block's 64
// keys: 8448 B a block) and of the queries they score (q8 [rows][kHeads][128] in the same byte order, fp32 head
// weights [rows][kHeads]) — the lightning indexer of Mistral 5 (Mistral5-NemoChonk-Preview @16916ca8
// vllm/models/mistral/mistral_large5/nvidia/indexer.py: _fused_indexer_k_norm_cache_kernel with
// _fp8_quant_and_cache_write, _fused_indexer_q_quant_scale_kernel with _ue8m0_scale_from_amax), operation by operation:
//   key    kn = bf16(LayerNorm₁₂₈(fp32 k; w, b, eps)) — Triton's order (lane l: dims 4l … 4l + 3, its 4 values summed in
//          order, then xor 16 … 1; mean = Σ · 1/128; var = (d0² then FMA chain) · 1/128 the same way; rstd = rsqrtf(var
//          + eps) (tl.rsqrt); y = fma((x − mean)·rstd, w, b) (Triton contracts), then the bf16 cast) — then
//          s = pow2_up(div_full(max(amax(kn), floor), 448)), q = e4m3(clamp(kn · div_full(1, s), ±448)) (keyfmt.cuh's
//          pow2 rule: Triton's `/` is div.full.f32), stored at the slot's local index of the token when this rank owns
//          it (the rule's position split: idxsel.h owner<R> / local<R>)
//   query  per (row, head): the same s and q of fp32 q (no norm) → q8; wq = (w · s) · ws (w the head weight as given —
//          the fork's bf16 weights_proj output —, ws the fork's weights_scale 128^-½ · H^-½ as one fp32), q's pow2
//          scale folded into the head weight as the fork does
// floor: the fork's amax floors (dsa_fp8_indexer_k / q_amax_floor; Mistral 5's config sets 0). Header only (internal
// linkage); a model's indexer .cu includes it after score.cuh and instantiates the kernels with its rule R.
// Byte order (score.cuh's MMA order, GLM's idx_pos_of): byte P = 32t + 8kk + 4h + i holds dim D = 32kk + 16h + 2t +
// {0,1,8,9}[i] — one 32-byte load a lane feeds the 4 k-steps.
#pragma once
#include "kernels/idxsel/score.cuh"
#include "kernels/latent/keyfmt.cuh"

namespace PLUS_NS {
namespace idxsel {

// MMA byte order of a 128-dim row: the byte of dim d, and the dim at byte p
__host__ __device__ inline int pos_of(int d) {
  const int kk = d >> 5, h = (d >> 4) & 1, r = d & 15;
  return 32 * ((r & 7) >> 1) + 8 * kk + 4 * h + ((r & 1) | ((r >> 3) << 1));
}
__host__ __device__ inline int dim_of(int p) {
  const int t = p >> 5, kk = (p >> 3) & 3, h = (p >> 2) & 1, i = p & 3;
  return 32 * kk + 16 * h + 2 * t + ((i & 1) | ((i >> 1) << 3));
}

namespace {

__device__ __forceinline__ float kw_bf(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float kw_bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void kw_ld4(const bf16* p, float (&v)[4], int l) {
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p) + l);
  const bf16* e = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = kw_bf(e[j]);
}
// LayerNorm₁₂₈ of one row on a warp (lane l: dims 4l … 4l + 3), the order in the head comment → bf16 values (as floats)
__device__ __forceinline__ void kw_ln128(float (&v)[4], const bf16* __restrict__ lw, const bf16* __restrict__ lb,
                                         float eps, int l) {
  float s = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[1]), v[2]), v[3]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(kFull, s, o));
  const float mean = __fmul_rn(s, 0.0078125f);
  float d[4];
#pragma unroll
  for (int j = 0; j < 4; j++) d[j] = __fsub_rn(v[j], mean);
  float ss = __fmul_rn(d[0], d[0]);
#pragma unroll
  for (int j = 1; j < 4; j++) ss = __fmaf_rn(d[j], d[j], ss);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(kFull, ss, o));
  const float rstd = rsqrtf(__fadd_rn(__fmul_rn(ss, 0.0078125f), eps));
#pragma unroll
  for (int j = 0; j < 4; j++)
    v[j] = kw_bfr(__fmaf_rn(__fmul_rn(d[j], rstd), kw_bf(lw[4 * l + j]), kw_bf(lb[4 * l + j])));
}
// e4m3 of a warp's 128 values (lane l: 4l … 4l + 3) with the pow2 scale → bytes in MMA order at out (through the warp's
// 128 B of shared memory); returns s
__device__ __forceinline__ float kw_q128(const float (&v)[4], float floor, uint8_t* out, uint8_t* stage, int l) {
  float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, o));
  const float s = latent::kf::pow2_scale(am, floor), inv = latent::kf::pow2_inv(s);
#pragma unroll
  for (int j = 0; j < 4; j++) stage[pos_of(4 * l + j)] = uint8_t(latent::kf::fp8_code_inv(v[j], inv));
  __syncwarp();
  reinterpret_cast<uint32_t*>(out)[l] = reinterpret_cast<const uint32_t*>(stage)[l];
  __syncwarp();
  return s;
}

// keys: warp per row (4 a block). kraw [M] rows at stride ldk (bf16, 128 dims), row m = token pos[m] of slot slot[m];
// written when this rank owns the token
template <class R>
__global__ void __launch_bounds__(128) k_kstore(const bf16* __restrict__ kraw, long ldk, const bf16* __restrict__ lw,
                                                const bf16* __restrict__ lb, float eps, float floor,
                                                const int* __restrict__ slot, const int* __restrict__ pos, int M,
                                                Keys c) {
  __shared__ __align__(16) uint8_t stage[4][128];
  const int wi = threadIdx.x >> 5, m = blockIdx.x * 4 + wi, l = threadIdx.x & 31;
  if (m >= M) return;
  const int t = __ldg(pos + m);
  if (t < 0 || owner<R>(t, c.nrank) != c.rank) return;
  const int lg = local<R>(t, c.nrank);
  uint8_t* blk = const_cast<uint8_t*>(c.keys) + ((size_t)__ldg(slot + m) * c.slot_blocks + (lg >> 6)) * kKeyBlock;
  float v[4];
  kw_ld4(kraw + (size_t)m * ldk, v, l);
  kw_ln128(v, lw, lb, eps, l);
  const float s = kw_q128(v, floor, blk + (lg & 63) * kKeyBytes, stage[wi], l);
  if (l == 0) reinterpret_cast<float*>(blk + kBlkEnt * kKeyBytes)[lg & 63] = s;
}

// queries: warp per (row, head), 4 a block. q [M] rows at stride ldq (bf16, NH × 128), w [M] rows at stride ldw (bf16,
// NH) → q8 [M][NH][128] (MMA order), wq [M][NH] fp32
template <int NH>
__global__ void __launch_bounds__(128) k_query(const bf16* __restrict__ q, long ldq, const bf16* __restrict__ w,
                                               long ldw, int M, float ws, float floor, uint8_t* __restrict__ q8,
                                               float* __restrict__ wq) {
  __shared__ __align__(16) uint8_t stage[4][128];
  const int wi = threadIdx.x >> 5, u = blockIdx.x * 4 + wi, l = threadIdx.x & 31;
  if (u >= M * NH) return;
  const int m = u / NH, h = u - m * NH;
  float v[4];
  kw_ld4(q + (size_t)m * ldq + (size_t)h * kKeyDim, v, l);
  const float s = kw_q128(v, floor, q8 + (size_t)u * kKeyDim, stage[wi], l);
  if (l == 0) wq[u] = __fmul_rn(__fmul_rn(kw_bf(w[(size_t)m * ldw + h]), s), ws);
}

}  // namespace
}  // namespace idxsel
}  // namespace PLUS_NS
