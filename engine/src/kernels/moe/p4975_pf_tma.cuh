// p4975_pf_tma.cuh — P4975 moe_pf_tma (+ P4974 moe_pf_l2w): the prompt-kind up and down (64-row
// items, the rank's ni columns) with their operand rows brought by tensor TMA into rings of two 64-k stages on
// mbarriers — no block barrier in the k loop. A fragment of moe.cu's namespace (after the prefill kernels: ExpArgs,
// PfSm, kEyS, kSmemUpPf / kSmemDnPf, up_finish, dn_finish, mma, ldsm4).
// Each (member, 16 × 16 tile) is k_up_pf / k_dn_pf's MMA chain on the same operands (acc = 0; the 64-k chunks
// ascending, in a chunk the 16-k steps ascending), the same epilogues: same bits.
//   operands  the xh rows (up: [rows][2 · 5120] fp16, row stride 20,480 B — the range buffer) / the xd rows (down:
//             [P][ni]) as 2-D tensor maps with a box of 16 rows × 64 k and the 128-byte swizzle; a stage of an operand
//             is the item's ⌈rows / 16⌉ boxes from its first row (rows past the item: other members' rows or the
//             map's zero fill — their MMA rows are never stored, and a row of an MMA's D depends on its A row only);
//             the stage [64][64] fp16 unpadded, row r's 16-byte piece j at j ^ (r & 7) (the swizzle), ldmatrix there
//   up        unit = (item, 128-column block b): warps 0–3 the w1 tiles (gate operand), 4–7 the w3 tiles, as
//             k_up_pf; two rings (one an operand)
//   down      unit = (item, 256-column block): one ring of xd rows, read by all 8 warps
//   release   after a warp's MMAs on a stage (__syncwarp), lane 0 adds 1 to the stage's count (acq_rel, monotone);
//             the warp that brings it to a multiple of the ring's warps issues that stage's next chunk (lane 0:
//             fence.proxy.async, expect_tx, the boxes) — a warp waits only on its stage's bytes (try_wait.parity)
//   the epilogue (k_up_pf's / k_dn_pf's, its fp32 tile over the stages) between block barriers
//   P4974 moe_pf_l2w: each warp's weight groups asked of L2 (bulk prefetch) kPfL2 chunks ahead of their register loads
// (P4971 moe_pf_mb, retired 12-29: the same rings fed by one 128-byte bulk copy a row — 128 copies a chunk: the up
// 21 → 42 ms, the down 10.4 → 16.7. P4972 moe_pf_pers, retired 12-30: one persistent launch of two CTAs an SM taking
// the units from a counter — experts +0.25 ms (pfm2-r2-u6). P4978 moe_pf_tma4, retired 12-30: the rings in 32-k stages,
// four a ring (64-byte swizzle, 96 k ahead) — +2.46 ms (pfm2-r2-u7). Their code: commit 37411697.)
namespace pftma {
using latent::fence_async_smem;
using latent::mb_expect;
using latent::mb_fence_init;
using latent::mb_init;
using latent::mb_wait;
__device__ __forceinline__ uint32_t sa(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
// box (x = k column, y = row) of map tm → dst (1024-byte aligned stage + 2 KB a box), complete_tx on bar
__device__ __forceinline__ void box(void* dst, const CUtensorMap* tm, int x, int y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
          sa(dst)),
      "l"(reinterpret_cast<uint64_t>(tm)), "r"(x), "r"(y), "r"(sa(bar))
      : "memory");
}
__device__ __forceinline__ void l2pf(const void* p, uint32_t bytes) {  // P4974
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint32_t add_acqrel(uint32_t* p) {
  uint32_t old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;\n" : "=r"(old) : "r"(sa(p)) : "memory");
  return old;
}
struct Ctl {
  uint64_t full[2][2];  // [ring][stage]: the stage's bytes landed (count 1: the issuer's expect_tx)
  uint32_t cnt[2][2];   // releases of [ring][stage]
};
__device__ __forceinline__ void init(Ctl& cl) {
  if (threadIdx.x == 0) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int s = 0; s < 2; ++s) mb_init(&cl.full[r][s], 1), cl.cnt[r][s] = 0;
    mb_fence_init();
  }
}
// the stages: 1024-byte aligned inside the dynamic shared memory (the swizzle's unit)
__device__ __forceinline__ half* stages(unsigned char* smem) {
  return reinterpret_cast<half*>(smem + ((1024u - (sa(smem) & 1023u)) & 1023u));
}
constexpr int kStage = 64 * 64;  // fp16 a stage of an operand (8 KB)
}  // namespace pftma

// the k loop of one warp over NC 64-k chunks of its ring (stage s at A0 + s · abuf; chunk c of the unit is ring
// sequence number q = seq0 + c, stage q & 1, that stage's use q >> 1): chain_pf's MMAs in its order. NW: the ring's
// warps; issue(c, s): the warp that releases a stage last brings chunk c + 2 into it; l2d: P4974's distance (0 off)
template <int K2, int NC, int NW, class Issue>
__device__ __forceinline__ void chain_tma(const uint32_t* wg, size_t kStride, const half* A0, int abuf, int nm,
                                          int lane, uint64_t* full, uint32_t* cnt, uint32_t seq0, Issue&& issue,
                                          float (&acc)[4][2][2][4], uint4 (&wn)[4 / G<K2>::KT], int l2d) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, GPC = 4 / KT;
  if (l2d > 0 && lane == 0)
    for (int c = 1; c < l2d && c < NC; ++c)
#pragma unroll
      for (int p = 0; p < GPC; ++p) pftma::l2pf(wg + size_t(c * GPC + p) * kStride, GG::kGW * 4);
  for (int c = 0; c < NC; ++c) {
    const uint32_t q = seq0 + uint32_t(c);
    const int s = int(q & 1u);
    if (l2d > 0 && lane == 0 && c + l2d < NC)
#pragma unroll
      for (int p = 0; p < GPC; ++p) pftma::l2pf(wg + size_t((c + l2d) * GPC + p) * kStride, GG::kGW * 4);
    uint4 wc[GPC];
#pragma unroll
    for (int p = 0; p < GPC; ++p) wc[p] = wn[p];
    if (c + 1 < NC)
#pragma unroll
      for (int p = 0; p < GPC; ++p) wn[p] = GG::load(wg + size_t((c + 1) * GPC + p) * kStride, lane);
    pftma::mb_wait(full + s, (q >> 1) & 1u);
    const half* A = A0 + size_t(s) * abuf;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t bq[2][2][2];
#pragma unroll
      for (int n = 0; n < 2; ++n) GG::dec(wc[i / KT], i % KT, n, lane, bq[n][0], bq[n][1]);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nm) break;
        const int r = m * 16 + (lane & 15);
        uint32_t af[4];
        ldsm4(af, A + r * 64 + (((2 * i + (lane >> 4)) ^ (r & 7)) << 3));
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          mma(acc[m][n][0], af, bq[n][0]);
          mma(acc[m][n][1], af, bq[n][1]);
        }
      }
    }
    __syncwarp();
    uint32_t old = 0;
    if (lane == 0) old = pftma::add_acqrel(cnt + s);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old % NW == NW - 1 && c + 2 < NC) issue(c + 2, s);
  }
}

// up unit (k_up_pf's tiles, epilogue and bits); tm: the range buffer's map (x = k of [gate | up], y = m − mr.x)
template <int K2, int NI>
__device__ __forceinline__ void up_tma(const ExpArgs& a, const CUtensorMap* tm, const int2 mr, const int4 it,
                                       const int b, const uint32_t* wgu, unsigned char* smem, PfSm& sm, pftma::Ctl& cl,
                                       uint32_t seq0, bool first, int l2d) {
  using GG = G<K2>;
  constexpr int NP = NI / 32, NC = H / 64, abuf = 2 * pftma::kStage;
  constexpr size_t kQ = moe_q_words(NI, K2), kStride = size_t(NP) * GG::kGW;
  half* As = pftma::stages(smem);
  float* ey = reinterpret_cast<float*>(smem);
  const int le = it.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const int mat = warp >> 2, j = warp & 3;
  const uint32_t* wg = wgu + size_t(mat) * kQ + size_t(4 * b + j) * GG::kGW;
  uint4 wn[4 / GG::KT];
#pragma unroll
  for (int q = 0; q < 4 / GG::KT; ++q) wn[q] = GG::load(wg + size_t(q) * kStride, lane);
  if (threadIdx.x < 64) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if (m < mr.x || m >= mr.y) m = -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
  }
  if (first) {
    pdl_wait();
    pdl_trigger();
  }
  __syncthreads();  // the table; the previous unit's epilogue reads of the stages' space are past
  const int nm = (it.z + 15) >> 4, y0 = it.y - mr.x;
  half* R = As + mat * pftma::kStage;  // this warp's ring: stage s at R + s · abuf
  auto issue = [&](int c, int s) {     // lane 0 of a warp of ring mat: chunk c's nm boxes into stage s
    if (lane == 0) {
      uint64_t* fb = &cl.full[mat][s];
      pftma::fence_async_smem();
      pftma::mb_expect(fb, uint32_t(nm) * 2048u);
      for (int mt = 0; mt < nm; ++mt) pftma::box(R + s * abuf + mt * 1024, tm, mat * H + c * 64, y0 + 16 * mt, fb);
    }
  };
  if (j == 0) {  // seq0 is even (NC even): chunks 0 / 1 → stages 0 / 1
    issue(0, 0);
    issue(1, 1);
  }
  float acc[4][2][2][4] = {};
  chain_tma<K2, NC, 4>(wg, kStride, R, abuf, nm, lane, cl.full[mat], cl.cnt[mat], seq0, issue, acc, wn, l2d);
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    __syncthreads();  // hf 0: every warp's last stage reads are past (ey over the stages); hf 1: ey's rows read
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = mat * 128 + (2 * j + n) * 16 + h * 8 + 2 * t, r = mm * 16 + g, m4 = 2 * hf + mm;
          ey[r * kEyS + c] = acc[m4][n][h][0], ey[r * kEyS + c + 1] = acc[m4][n][h][1];
          ey[(r + 8) * kEyS + c] = acc[m4][n][h][2], ey[(r + 8) * kEyS + c + 1] = acc[m4][n][h][3];
        }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, row = hf * 32 + r, m = sm.rm[row];
      if (m < 0) continue;
      float vg[4], vu[4];
#pragma unroll
      for (int z = 0; z < 4; ++z) vg[z] = ey[r * kEyS + 4 * lane + z], vu[z] = ey[r * kEyS + 128 + 4 * lane + z];
      const int col = b * 128;
      if (a.raw_up) {
        st4(a.raw_up + (size_t(m) * 2 + 0) * NI + col + 4 * lane, vg);
        st4(a.raw_up + (size_t(m) * 2 + 1) * NI + col + 4 * lane, vu);
      }
      up_finish(vg, vu, lane, a.W.svh1 + size_t(le) * NI + col, a.W.svh3 + size_t(le) * NI + col,
                a.W.suh2 + size_t(le) * NI + col, a.wts[sm.rp[row]], a.xd + size_t(m) * NI + col);
    }
  }
}

// down unit (k_dn_pf's tiles, epilogue and bits); tm: xd's map (x = k of ni, y = member)
template <int K2, int NI>
__device__ __forceinline__ void dn_tma(const ExpArgs& a, const CUtensorMap* tm, const int4 it, const int nb,
                                       const uint32_t* wd, unsigned char* smem, PfSm& sm, pftma::Ctl& cl, uint32_t seq0,
                                       bool first, int l2d) {
  using GG = G<K2>;
  constexpr int NP = H / 32, NC = NI / 64, abuf = pftma::kStage;
  constexpr size_t kStride = size_t(NP) * GG::kGW;
  half* As = pftma::stages(smem);
  float* ey = reinterpret_cast<float*>(smem);
  const int le = it.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const uint32_t* wg = wd + size_t(nb * 8 + warp) * GG::kGW;
  uint4 wn[4 / GG::KT];
#pragma unroll
  for (int q = 0; q < 4 / GG::KT; ++q) wn[q] = GG::load(wg + size_t(q) * kStride, lane);
  if (threadIdx.x < 64) {
    const int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
  }
  if (first) {
    pdl_wait();
    pdl_trigger();
  }
  __syncthreads();
  const int nm = (it.z + 15) >> 4;
  auto issue = [&](int c, int s) {
    if (lane == 0) {
      uint64_t* fb = &cl.full[0][s];
      pftma::fence_async_smem();
      pftma::mb_expect(fb, uint32_t(nm) * 2048u);
      for (int mt = 0; mt < nm; ++mt) pftma::box(As + s * abuf + mt * 1024, tm, c * 64, it.y + 16 * mt, fb);
    }
  };
  if (warp == 0) {  // seq0 even (NC = ni / 64 even)
    issue(0, 0);
    issue(1, 1);
  }
  float acc[4][2][2][4] = {};
  chain_tma<K2, NC, 8>(wg, kStride, As, abuf, nm, lane, cl.full[0], cl.cnt[0], seq0, issue, acc, wn, l2d);
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = (2 * warp + n) * 16 + h * 8 + 2 * t, r = mm * 16 + g, m4 = 2 * hf + mm;
          ey[r * kEyS + c] = acc[m4][n][h][0], ey[r * kEyS + c + 1] = acc[m4][n][h][1];
          ey[(r + 8) * kEyS + c] = acc[m4][n][h][2], ey[(r + 8) * kEyS + c + 1] = acc[m4][n][h][3];
        }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, row = hf * 32 + r, m = sm.rm[row];
      if (m < 0) continue;
#pragma unroll
      for (int bb = 0; bb < 2; ++bb) {
        float v[4];
#pragma unroll
        for (int z = 0; z < 4; ++z) v[z] = ey[r * kEyS + bb * 128 + 4 * lane + z];
        const int col = nb * 256 + bb * 128;
        if (a.raw_dn) st4(a.raw_dn + size_t(m) * H + col + 4 * lane, v);
        dn_finish(v, lane, a.W.svh2 + size_t(le) * H + col, a.dq + size_t(sm.rp[row]) * H + col);
      }
    }
  }
}

// grid (column blocks, items): one unit a CTA (k_up_pf's / k_dn_pf's grids)
template <int NI>
__global__ void __launch_bounds__(256, 2) k_up_tma(const ExpArgs a, const __grid_constant__ CUtensorMap tm,
                                                   const int2 mr, int l2d) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ PfSm sm;
  __shared__ pftma::Ctl cl;
  pftma::init(cl);
  const int nit = a.info[0];  // items (the plan finished ≥ 2 launches back)
  __syncthreads();            // the barriers' init
  const int item = int(blockIdx.y), b = int(blockIdx.x);
  if (item >= nit) return;
  const int4 it = a.items[item];
  if (it.y + it.z > mr.x && it.y < mr.y) {
    const uint2 x = a.W.eu[it.x];
    with_k2(int(x.y), [&](auto k) {
      up_tma<decltype(k)::value, NI>(a, &tm, mr, it, b, a.W.gu + x.x, smem, sm, cl, 0u, true, l2d);
    });
  }
}
template <int NI>
__global__ void __launch_bounds__(256, 2) k_dn_tma(const ExpArgs a, const __grid_constant__ CUtensorMap tm, int l2d) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ PfSm sm;
  __shared__ pftma::Ctl cl;
  pftma::init(cl);
  const int nit = a.info[0];
  __syncthreads();
  const int item = int(blockIdx.y), nb = int(blockIdx.x);
  if (item >= nit) return;
  const int4 it = a.items[item];
  const uint2 x = a.W.ed[it.x];
  with_k2(int(x.y), [&](auto k) {
    dn_tma<decltype(k)::value, NI>(a, &tm, it, nb, a.W.d + x.x, smem, sm, cl, 0u, true, l2d);
  });
}
static_assert((H / 64) % 2 == 0 && (kMoeI / 2 / 64) % 2 == 0 && (kMoeI / 64) % 2 == 0, "even chunk counts (stage 0 first)");
static_assert(kSmemUpPf >= 2 * 2 * pftma::kStage * 2 + 1024 && kSmemDnPf >= 2 * pftma::kStage * 2 + 1024 &&
                  kSmemUpPf >= 32 * kEyS * 4 && kSmemDnPf >= 32 * kEyS * 4,
              "P4975 smem: the aligned stages, the epilogue tile");

// host: a 2-D fp16 tensor map of rows × cols (row stride ld elements) with a box of 16 rows × 64 columns and the
// 128-byte swizzle (zero fill outside) — cuTensorMapEncodeTiled through the runtime's driver entry point
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline CUtensorMap tma_map(const void* base, long rows, long cols, long ld) {
  static EncodeTiled enc = nullptr;
  if (!enc) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess || !f)
      qlog::fail("moe", "P4975: cuTensorMapEncodeTiled not found");
    enc = reinterpret_cast<EncodeTiled>(f);
  }
  CUtensorMap tm;
  const cuuint64_t dim[2] = {cuuint64_t(cols), cuuint64_t(rows)}, str[1] = {cuuint64_t(ld) * 2};
  const cuuint32_t bx[2] = {64, 16}, es[2] = {1, 1};
  const CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(base), dim, str, bx, es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) qlog::fail("moe", "P4975: tensor map (%ld × %ld, ld %ld): CUresult %d", rows, cols, ld, int(r));
  return tm;
}
