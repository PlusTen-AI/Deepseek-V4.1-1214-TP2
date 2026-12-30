// p4950_idx_fused.cuh — P4950 idx_fuse (included by indexer.cu after p4615_idx_dec.cuh): a decode-kind indexer pass
// (P4615's bounds: ≤ 64 rows, ≤ kDselMax compact entries a row) as ONE launch from the raw query inputs — k_q_prep +
// k_score_d + k_dsel (+ layer 20's k_blk0) of the base become a cluster of C CTAs a row:
//   queries   every CTA of a row's cluster runs k_q_prep's lines for the row's 32 heads into shared memory (the same
//             fp4 bytes), then each warp takes the A fragments of both 16-head halves from them (k_score's expansion)
//   scores    CTA c of the cluster takes the c-th run of the row's 8-entry tiles; a warp a tile (tiles warp, warp + 8,
//             …), its key words straight from the cache into registers (one tile ahead) — the bytes k_score's tile
//             stores put in shared memory, the same e2m1 MMA chain over the 4 k-groups for each half, k_score's
//             bf16(dot) → relu → bf16(· w), its head-sum butterfly and bf16(half 0 + half 1): the same score a key
//             (rows do not share tiles here; a row's scores never depended on its neighbours). Kept as the high 16 bits
//             of okey in shared memory (bf16 values: exact, P4951's argument)
//   select    P4951's rule over the cluster: two 8-bit histogram passes (each CTA its slice, summed over the cluster
//             through distributed shared memory) → T16 and the ties to take; each CTA's (> T16, == T16) counts, the
//             CTAs before it in compact order summed the same way, then its selected entries written at their places
//             in the final list (ascending entry), count 512 — the list k_dsel writes, bit for bit
//   blocks    layer 20 (plain, U ≤ 16,384 here: ≤ 2048 blocks) — k_blk0's list without a selection: every block g < nb as
//             {g == nb − 1 ? okey(+inf) : 0, g}, the rest {0, INT_MAX}
// Rows with U ≤ 512 (and padding rows): every entry, count U (merge_final's dense_row) — the whole cluster.
#pragma once

namespace p4950 {
namespace cg = cooperative_groups;

constexpr int kNT = 256, kCMax = 8;

struct FP {
  const bf16* qi;
  long ldqi;
  const bf16* wp;
  long ldwp;
  const float2* cs;
  const uint8_t* keys;
  long long key_stride;
  const CsaRow* rows;
  int ratio;
  const Cand* cand;
  int ldc;
  Cand* blocks;
  int* idx;
  int* cnt;
  float* L;  // tests: fp32 scores [M][ldl] at the compact index (null: none)
  int ldl;
};
struct Sm {
  uint8_t q[kIdxHeads * kIdxRowBytes];  // the row's queries (k_q_prep's bytes)
  float w[kIdxHeads];
  int h1[256], h2[256];
  int ws[kNT / 32];
  int sel[4];
  int tot;  // this CTA's packed (> T16) << 16 | (== T16) count
  int nb;
};

__device__ __forceinline__ void cl_sync() {
  asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}

template <bool CAND>
__global__ void __launch_bounds__(kNT) k_fused(FP p, int C) {
  extern __shared__ __align__(16) uint8_t smraw[];
  Sm& S = *reinterpret_cast<Sm*>(smraw);
  cg::cluster_group cl = cg::this_cluster();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = blockIdx.x, r = blockIdx.y;
  latent::pdl_launch();
  latent::pdl_wait();  // q (wq_b), w (weights_proj), layer 20's blocks: the kernels before
  const CsaRow rw = p.rows[r];
  const int U = rw.slot < 0 ? 0 : (rw.pos + 1) / p.ratio;
  int* orow = p.idx + (size_t)r * kCsaListLd;
  if constexpr (!CAND) {
    if (p.blocks) {  // k_blk0 (one chunk, no selection)
      const int nb = (U + kBlk - 1) / kBlk;
      Cand* o = p.blocks + (size_t)r * kCandBlocks;
      for (int i = c * kNT + tid; i < kCandBlocks; i += C * kNT)
        o[i] = i < nb ? Cand{i == nb - 1 ? idxsel::okey(INFINITY) : 0u, i} : Cand{0u, INT_MAX};
    }
  }
  if (U <= kIdxTop) {  // dense_row (the whole cluster: U is the row's)
    for (int i = c * kNT + tid; i < kCsaListLd; i += C * kNT) orow[i] = i < U ? i : -1;
    if (c == 0 && tid == 0) p.cnt[r] = U;
    return;
  }
  int n = U;
  if constexpr (CAND) {  // k_score's n: kBlk · (valid blocks − the newest block's) + U (cand_count: valid ones first)
    if (tid == 0) S.nb = 0;
    __syncthreads();
    int k = 0;
    for (int j = tid; j < kCandBlocks; j += kNT) k += p.cand[(size_t)r * p.ldc + j].g != INT_MAX;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) k += __shfl_xor_sync(0xffffffffu, k, o);
    if (lane == 0) atomicAdd(&S.nb, k);
    __syncthreads();
    n = kBlk * (S.nb - (U + kBlk - 1) / kBlk) + U;
  }
  const int nt8 = (n + kBlk - 1) / kBlk, T = (nt8 + C - 1) / C, j0 = min(nt8, c * T), j1 = min(nt8, j0 + T);
  const int lo = kBlk * j0, len = max(0, min(n, kBlk * j1) - lo);
  int* sbg = reinterpret_cast<int*>(smraw + sizeof(Sm));
  uint16_t* sk = reinterpret_cast<uint16_t*>(sbg + (CAND ? T : 0));
  if constexpr (CAND)
    for (int j = tid; j < j1 - j0; j += kNT) sbg[j] = p.cand[(size_t)r * p.ldc + j0 + j].g;
  {  // k_q_prep: warp w the heads w, w + 8, …; lane: values 4l … 4l + 3
    const bf16* qr = p.qi + (size_t)r * p.ldqi;
    for (int h = warp; h < kIdxHeads; h += kNT / 32) {
      const uint2 u = *reinterpret_cast<const uint2*>(qr + (size_t)h * kIdxDim + 4 * lane);
      float v[4] = {latent::bf_lo(u.x), latent::bf_hi(u.x), latent::bf_lo(u.y), latent::bf_hi(u.y)};
      if (lane >= 16) {
        const float2* cc = p.cs + (size_t)r * (kRope / 2) + 2 * (lane - 16);
        rope2(v[0], v[1], cc[0].x, cc[0].y);
        rope2(v[2], v[3], cc[1].x, cc[1].y);
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = latent::rbf(v[i]);
      }
      kf::fp4x32_store4(S.q + h * kIdxRowBytes, lane, v);
    }
    if (warp == 0) S.w[lane] = __fmul_rn(__bfloat162float(p.wp[(size_t)r * p.ldwp + lane]), 0.015625f);
  }
  if (tid < 256) S.h1[tid] = 0, S.h2[tid] = 0;
  __syncthreads();
  // the A fragments of both halves (k_score's sq expansion of the same bytes)
  uint32_t A[2][4][4], SA[2][4];
  float W0[2], W1[2];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const uint8_t* q0 = S.q + (16 * hh + g) * kIdxRowBytes;
    const uint8_t* q1 = S.q + (16 * hh + g + 8) * kIdxRowBytes;
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      A[hh][kk][0] = gk::e2m1x4_expand(*reinterpret_cast<const uint16_t*>(q0 + 16 * kk + 2 * t));
      A[hh][kk][1] = gk::e2m1x4_expand(*reinterpret_cast<const uint16_t*>(q1 + 16 * kk + 2 * t));
      A[hh][kk][2] = gk::e2m1x4_expand(*reinterpret_cast<const uint16_t*>(q0 + 16 * kk + 8 + 2 * t));
      A[hh][kk][3] = gk::e2m1x4_expand(*reinterpret_cast<const uint16_t*>(q1 + 16 * kk + 8 + 2 * t));
      SA[hh][kk] = S.q[(16 * hh + g + 8 * (lane & 1)) * kIdxRowBytes + 64 + kk];
    }
    W0[hh] = S.w[16 * hh + g], W1[hh] = S.w[16 * hh + g + 8];
  }
  // scores: warp → tiles j0 + warp, j0 + warp + 8, …; lane (g, t): key g of the tile, its words 4kk + t/2 and
  // 4kk + 2 + t/2 (k_score's b0 / b1 halves t & 1) and the scale word 16
  const uint8_t* kb = p.keys + (long long)max(rw.slot, 0) * p.key_stride;
  auto load = [&](int j, uint32_t (&x)[9]) {
    const int ci = kBlk * j + g;
    if (j < j1 && ci < n) {
      int e = ci;
      if constexpr (CAND) e = kBlk * sbg[j - j0] + g;
      const uint32_t* kr = reinterpret_cast<const uint32_t*>(kb + (size_t)e * kIdxRowBytes);
#pragma unroll
      for (int kk = 0; kk < 4; kk++) x[2 * kk] = __ldg(kr + 4 * kk + (t >> 1)), x[2 * kk + 1] = __ldg(kr + 4 * kk + 2 + (t >> 1));
      x[8] = __ldg(kr + 16);
    } else {
#pragma unroll
      for (int i = 0; i < 9; i++) x[i] = 0;
    }
  };
  uint32_t xn[9];
  load(j0 + warp, xn);
  for (int j = j0 + warp; j < j1; j += kNT / 32) {
    uint32_t x[9];
#pragma unroll
    for (int i = 0; i < 9; i++) x[i] = xn[i];
    load(j + kNT / 32, xn);  // the warp's next tile in flight under this one
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      const uint32_t b0 = gk::e2m1x4_expand((t & 1) ? x[2 * kk] >> 16 : x[2 * kk] & 0xFFFFu);
      const uint32_t b1 = gk::e2m1x4_expand((t & 1) ? x[2 * kk + 1] >> 16 : x[2 * kk + 1] & 0xFFFFu);
      const uint32_t sfb = (x[8] >> (8 * kk)) & 0xFFu;
#pragma unroll
      for (int hh = 0; hh < 2; hh++)
        gk::mma_e2m1_e2m1(acc[hh], A[hh][kk][0], A[hh][kk][1], A[hh][kk][2], A[hh][kk][3], b0, b1, SA[hh][kk], sfb);
    }
    auto pr = [](float d, float w) { return latent::rbf(__fmul_rn(fmaxf(latent::rbf(d), 0.f), w)); };
    float s0[2], s1[2];
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      s0[hh] = __fadd_rn(pr(acc[hh][0], W0[hh]), pr(acc[hh][2], W1[hh]));
      s1[hh] = __fadd_rn(pr(acc[hh][1], W0[hh]), pr(acc[hh][3], W1[hh]));
#pragma unroll
      for (int off = 4; off < 32; off <<= 1)
        s0[hh] = __fadd_rn(s0[hh], __shfl_xor_sync(0xffffffffu, s0[hh], off)),
        s1[hh] = __fadd_rn(s1[hh], __shfl_xor_sync(0xffffffffu, s1[hh], off));
    }
    if (g == 0) {  // keys 2t, 2t + 1 of the tile: bf16(half 0 + half 1)
      const float sc[2] = {latent::rbf(__fadd_rn(s0[0], s0[1])), latent::rbf(__fadd_rn(s1[0], s1[1]))};
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int ci = kBlk * j + 2 * t + e;
        if (ci < n) {
          sk[ci - lo] = uint16_t(idxsel::okey(sc[e]) >> 16);
          if (p.L) p.L[(size_t)r * p.ldl + ci] = sc[e];
        }
      }
    }
  }
  __syncthreads();
  // select: pass 1 over the high byte, the cluster's sum
  for (int i = tid; i < len; i += kNT) atomicAdd(&S.h1[sk[i] >> 8], 1);
  cl_sync();
  int h = 0;
  for (int q = 0; q < C; q++) h += *cl.map_shared_rank(&S.h1[255 - tid], q);
  bin_find<kNT>(h, kIdxTop, S.ws, S.sel);
  const int b1 = S.sel[0];
  for (int i = tid; i < len; i += kNT)
    if ((sk[i] >> 8) == b1) atomicAdd(&S.h2[sk[i] & 255], 1);
  cl_sync();
  h = 0;
  for (int q = 0; q < C; q++) h += *cl.map_shared_rank(&S.h2[255 - tid], q);
  bin_find<kNT>(h, S.sel[1], S.ws, S.sel + 2);
  const int T16 = b1 << 8 | S.sel[2], need = S.sel[3];
  // this CTA's run in compact order: thread t the entries [t·E, t·E + E) of the slice
  const int E = (len + kNT - 1) / kNT, i0 = min(len, tid * E), i1 = min(len, i0 + E);
  int gt = 0, eq = 0;
  for (int i = i0; i < i1; i++) gt += sk[i] > T16, eq += sk[i] == T16;
  int tot;
  const int pre = blk_excl<kNT>(gt << 16 | eq, S.ws, &tot);
  if (tid == 0) S.tot = tot;
  cl_sync();
  int before = 0;
  for (int q = 0; q < c; q++) before += *cl.map_shared_rank(&S.tot, q);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");  // (its last reads of the others' memory)
  int gr = (before >> 16) + (pre >> 16), er = (before & 0xFFFF) + (pre & 0xFFFF);
  for (int i = i0; i < i1; i++) {
    const int k = sk[i];
    if (k < T16) continue;
    const int ci = lo + i;
    int e = ci;
    if constexpr (CAND) e = kBlk * sbg[ci / kBlk - j0] + ci % kBlk;
    if (k > T16) {
      orow[gr + min(er, need)] = e;
      gr++;
    } else {
      if (er < need) orow[gr + er] = e;
      er++;
    }
  }
  if (c == 0 && tid == 0) p.cnt[r] = kIdxTop;
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // (the others' reads of this CTA's memory done)
}

inline int sms() {
  static const int n = [] {
    int dev = 0, v = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  return n;
}
// rows: the call's (the pass is the whole call); ce: the most compact entries a row (≤ kDselMax)
template <bool CAND>
void launch(const FP& p, int rows, int ce, cudaStream_t s) {
  static const bool init = [] {
    CUDA_CHECK(cudaFuncSetAttribute(k_fused<CAND>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(sizeof(Sm)) + kDselMax / kBlk * 4 + kDselMax * 2 + 64));
    return true;
  }();
  (void)init;
  const int C = std::max(1, std::min(kCMax, sms() / rows));
  const int T = cdiv(cdiv(ce, kBlk), C);
  const size_t smem = sizeof(Sm) + (CAND ? size_t(T) * 4 : 0) + size_t(T) * kBlk * 2;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C, rows);
  cfg.blockDim = dim3(kNT);
  cfg.dynamicSmemBytes = (smem + 15) & ~size_t(15);
  cfg.stream = s;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_fused<CAND>, p, C));
}

}  // namespace p4950
