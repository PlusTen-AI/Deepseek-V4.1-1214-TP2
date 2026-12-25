// dfl2.cu — DFlash2's kernels of the common drafter library (contract: dfl2.h). From GLM-5.3-Flash's DFlash2 kernels
// (models/glm-5.3-flash kernels/dflash: conv2, candidates, edges, walk), every size an argument, any world (the
// candidates' merge takes W lists), the maker's bf16 rounding points (or, muse, Meta muse-inference's: conv2, sel_edges,
// cand_pack).
// Fixed orders throughout: deterministic,
// batch-invariant. No local arrays indexed at run time (registers only).
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>

#include "core/log.h"
#include "kernels/dsk/dfl2.h"
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {
namespace dsk {
namespace {

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float nn(float v) { return v == v ? v : -INFINITY; }  // NaN ranks as −inf
// candidate order: the larger value first, ties to the lower id (a total order over distinct ids)
__device__ __forceinline__ bool above(float ax, int ai, float bx, int bi) { return ax > bx || (ax == bx && ai < bi); }
__device__ __forceinline__ void unpack8(uint4 u, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 x = __bfloat1622float2(p[k]);
    f[2 * k] = x.x, f[2 * k + 1] = x.y;
  }
}

// ---- the two-tap grouped dynamic conv: grid (M, ⌈H / 2048⌉), 256 threads, 8 channels a thread --------------------------
template <bool PDL>
__global__ void __launch_bounds__(256) k_conv2(const bf16* __restrict__ x, const bf16* __restrict__ coef, int side,
                                               const bf16* __restrict__ base, int block, int H, int group,
                                               bf16* __restrict__ y, bool muse) {
  if constexpr (PDL) p380::enter();
  const int m = blockIdx.x, c0 = (blockIdx.y * 256 + threadIdx.x) * 8;
  if (c0 >= H) return;
  const int G = H / group, g = c0 / group;
  const bf16* cf = coef + size_t(m) * 4 * G + size_t(side) * 2 * G;
  const float d0 = b2f(cf[g]), d1 = b2f(cf[G + g]);
  float xv[8], pv[8], b0[8], b1[8];
  unpack8(*reinterpret_cast<const uint4*>(x + size_t(m) * H + c0), xv);
  unpack8(*reinterpret_cast<const uint4*>(base + c0), b0);
  unpack8(*reinterpret_cast<const uint4*>(base + H + c0), b1);
  // the previous block row (the sequence's first row: zeros — the maker pads; the same four operations then)
  uint4 pu = make_uint4(0, 0, 0, 0);
  if (m % block) pu = *reinterpret_cast<const uint4*>(x + size_t(m - 1) * H + c0);
  unpack8(pu, pv);
  uint4 u;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
  if (muse) {  // muse-inference: fp32 coefficients (base + delta), fp32 taps (product, then sum), one bf16 rounding
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float a0 = __fadd_rn(__fmul_rn(__fadd_rn(b0[2 * k], d0), xv[2 * k]),
                                 __fmul_rn(__fadd_rn(b1[2 * k], d1), pv[2 * k]));
      const float a1 = __fadd_rn(__fmul_rn(__fadd_rn(b0[2 * k + 1], d0), xv[2 * k + 1]),
                                 __fmul_rn(__fadd_rn(b1[2 * k + 1], d1), pv[2 * k + 1]));
      p[k] = __floats2bfloat162_rn(a0, a1);
    }
    *reinterpret_cast<uint4*>(y + size_t(m) * H + c0) = u;
    return;
  }
#pragma unroll
  for (int k = 0; k < 4; k++) {
    // (the base terms: a bf16 product, then a bf16 sum; the dynamic terms: torch.addcmul — one bf16 rounding of
    // o + d · x computed in fp32, as its CUDA kernel does: unit 12-11)
    float a0 = rbf(__fmul_rn(b0[2 * k], xv[2 * k]));
    a0 = rbf(__fadd_rn(a0, __fmul_rn(d0, xv[2 * k])));
    a0 = rbf(__fadd_rn(a0, rbf(__fmul_rn(b1[2 * k], pv[2 * k]))));
    a0 = rbf(__fadd_rn(a0, __fmul_rn(d1, pv[2 * k])));
    float a1 = rbf(__fmul_rn(b0[2 * k + 1], xv[2 * k + 1]));
    a1 = rbf(__fadd_rn(a1, __fmul_rn(d0, xv[2 * k + 1])));
    a1 = rbf(__fadd_rn(a1, rbf(__fmul_rn(b1[2 * k + 1], pv[2 * k + 1]))));
    a1 = rbf(__fadd_rn(a1, __fmul_rn(d1, pv[2 * k + 1])));
    p[k] = __floats2bfloat162_rn(a0, a1);
  }
  *reinterpret_cast<uint4*>(y + size_t(m) * H + c0) = u;
}

// ---- candidates (TOP: the call's `top`, 16 or 32 — the TOP 16 instances are the kernels before `top` existed) ----------
template <bool PDL, int TOP>
__global__ void k_cand_pack(const SparseCand* __restrict__ rec, int n, Cand* __restrict__ out) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const SparseCand c = rec[size_t(i / TOP) * kSparseRec + i % TOP];
  Cand o;
  o.id = c.id, o.x = c.x;
  out[i] = o;
}
// muse: grid M, kSparseK threads (one a record entry): the entry's place among the record's kSparseK by (bf16 of the
// logit, larger first; ties to the lower id) — the first TOP written with the bf16 value
template <bool PDL, int TOP>
__global__ void __launch_bounds__(kSparseK) k_cand_pack_bf(const SparseCand* __restrict__ rec, Cand* __restrict__ out) {
  if constexpr (PDL) p380::enter();
  const int m = blockIdx.x, j = threadIdx.x;
  const SparseCand* r = rec + size_t(m) * kSparseRec;
  const float x = rbf(nn(r[j].x));
  const int id = r[j].id;
  int place = 0;
  for (int i = 0; i < kSparseK; i++) place += (i != j && above(rbf(nn(r[i].x)), r[i].id, x, id)) ? 1 : 0;
  if (place < TOP) {
    Cand o;
    o.id = id, o.x = x;
    out[size_t(m) * TOP + place] = o;
  }
}
// grid M, n = W · TOP threads: each entry's place = the entries above it (distinct ids: distinct places)
template <bool PDL, int TOP>
__global__ void k_cand_merge(const Cand* __restrict__ all, int n, int* __restrict__ ids, float* __restrict__ x) {
  if constexpr (PDL) p380::enter();
  const int m = blockIdx.x, i = threadIdx.x;
  if (i >= n) return;
  const Cand* a = all + size_t(m) * n;
  const float mx = nn(a[i].x);
  const int mi = a[i].id;
  int place = 0;
  for (int j = 0; j < n; j++) place += (j != i && above(nn(a[j].x), a[j].id, mx, mi)) ? 1 : 0;
  if (place < TOP) ids[size_t(m) * TOP + place] = mi, x[size_t(m) * TOP + place] = rbf(mx);
}

// ---- selector --------------------------------------------------------------------------------------------------------
template <bool PDL, int TOP>
__global__ void k_sel_index(const int* __restrict__ ids, const int* __restrict__ anchor, int block, int row0, int N,
                            int n, int* __restrict__ pidx, int* __restrict__ sidx) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int k = i % TOP, bt = i / TOP, b = bt / N, t = bt % N;
  const size_t row = size_t(b) * block + row0 + t;
  sidx[i] = ids[row * TOP + k];
  pidx[i] = t ? ids[(row - 1) * TOP + k] : anchor[b];
}
// grid B · N, TOP² threads: thread (p, c); the gated predecessor rows and the successor rows in shared memory first
// (TOP · (kSelRank + 1) floats each: dynamic — 32.9 KB at TOP 16, 65.8 KB at 32)
template <int TOP>
constexpr size_t sel_edges_smem() { return size_t(2) * TOP * (kSelRank + 1) * sizeof(float); }
template <bool PDL, int TOP>
__global__ void __launch_bounds__(TOP * TOP) k_sel_edges(const bf16* __restrict__ prow, const bf16* __restrict__ srow,
                                                         const float* __restrict__ x, const bf16* __restrict__ hp,
                                                         int block, int row0, int N, int rank, float* __restrict__ S,
                                                         bool muse) {
  if constexpr (PDL) p380::enter();
  extern __shared__ __align__(16) float sel_sm[];
  float(*Wp)[kSelRank + 1] = reinterpret_cast<float(*)[kSelRank + 1]>(sel_sm);
  float(*Us)[kSelRank + 1] = Wp + TOP;
  constexpr int NT = TOP * TOP;
  const int bt = blockIdx.x, b = bt / N, t = bt % N, tid = threadIdx.x;
  const size_t row = size_t(b) * block + row0 + t;
  const bf16* hr = hp + row * rank;
  const bf16* pr = prow + size_t(bt) * TOP * rank;
  const bf16* sr = srow + size_t(bt) * TOP * rank;
  for (int i = tid; i < TOP * rank; i += NT) {
    const int p = i / rank, r = i % rank;
    Wp[p][r] = rbf(__fmul_rn(b2f(pr[i]), b2f(hr[r])));
    Us[p][r] = b2f(sr[i]);
  }
  __syncthreads();
  const int p = tid / TOP, c = tid % TOP;
  float acc = 0.f;
  for (int r = 0; r < rank; r++) acc = __fmaf_rn(Wp[p][r], Us[c][r], acc);
  const float sc = __fadd_rn(x[row * TOP + c], rbf(acc));  // (muse: fp32 S; else one more bf16 rounding)
  S[(size_t(bt) * TOP + p) * TOP + c] = muse ? sc : rbf(sc);
}
// the slot of token pv among block row `row`'s candidates (one warp; 0 when absent)
template <int TOP>
__device__ __forceinline__ int slot_of(const int* __restrict__ ids, size_t row, int pv) {
  const int lane = threadIdx.x;
  const unsigned hit = __ballot_sync(0xffffffffu, lane < TOP && ids[row * TOP + (lane & (TOP - 1))] == pv);
  return hit ? __ffs(hit) - 1 : 0;
}
// grid B, one warp
template <bool PDL, int TOP>
__global__ void __launch_bounds__(32) k_sel_pick(const float* __restrict__ S, const int* __restrict__ ids, int block,
                                                 int row0, int N, int t, int nd, int* prev, int* drafts, float* qp) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x, lane = threadIdx.x;
  const size_t row = size_t(b) * block + row0 + t, bt = size_t(b) * N + t;
  const int pv = prev[b];
  int p = 0;
  if (t > 0) p = slot_of<TOP>(ids, row - 1, pv);
  float v = -INFINITY;
  int id = INT_MAX;
  if (lane < TOP) v = nn(S[(bt * TOP + p) * TOP + lane]), id = ids[row * TOP + lane];
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, id, o);
    if (above(ov, oi, v, id)) v = ov, id = oi;
  }
  if (lane == 0) prev[b] = id, drafts[b * nd + t] = id, qp[b * nd + t] = 1.f;
}
template <bool PDL, int TOP>
__global__ void __launch_bounds__(32) k_sel_row(const float* __restrict__ S, const int* __restrict__ ids,
                                                const int* __restrict__ prev, int block, int row0, int N, int t,
                                                float* q, long long ldq, int* old) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x, lane = threadIdx.x;
  float* rq = q + size_t(b) * ldq;
  if (lane < TOP) {
    const int o = old[b * TOP + lane];
    if (o >= 0) rq[o] = -INFINITY;
  }
  __syncwarp();
  const size_t row = size_t(b) * block + row0 + t, bt = size_t(b) * N + t;
  const int pv = prev[b];
  int p = 0;
  if (t > 0) p = slot_of<TOP>(ids, row - 1, pv);
  if (lane < TOP) {
    const int id = ids[row * TOP + lane];
    rq[id] = nn(S[(bt * TOP + p) * TOP + lane]);
    old[b * TOP + lane] = id;
  }
}
// grid B, one warp: the walk row's softmax at T 1 at its largest entry (Switches::conf32)
template <bool PDL, int TOP>
__global__ void __launch_bounds__(32) k_sel_conf(const float* __restrict__ S, const int* __restrict__ ids,
                                                 const int* __restrict__ prev, int block, int row0, int N, int t,
                                                 float* __restrict__ prob) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x, lane = threadIdx.x;
  const size_t row = size_t(b) * block + row0 + t, bt = size_t(b) * N + t;
  int p = 0;
  if (t > 0) p = slot_of<TOP>(ids, row - 1, prev[b]);
  const float v = lane < TOP ? nn(S[(bt * TOP + p) * TOP + lane]) : -INFINITY;
  float mx = v;
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float e = (lane < TOP && v != -INFINITY) ? expf(v - mx) : 0.f;
#pragma unroll
  for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
  if (lane == 0) prob[b] = mx == -INFINITY ? 0.f : 1.f / e;
}
__global__ void k_fill_ninf(float* q, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    q[i] = -INFINITY;
}

}  // namespace

// a kernel's base instance (<<<>>>) or, pdl, its programmatic-dependent instance (p380::launch)
#define DFL_GO(KERN, GRID, BLOCK, SMEM, STREAM, PDL_ON, ...)                       \
  do {                                                                             \
    if (PDL_ON) p380::launch(KERN<true>, GRID, BLOCK, SMEM, STREAM, __VA_ARGS__);  \
    else KERN<false><<<GRID, BLOCK, SMEM, STREAM>>>(__VA_ARGS__);                  \
    CUDA_CHECK(cudaGetLastError());                                                \
  } while (0)

void conv2(const bf16* x, const bf16* coef, int side, const bf16* base, int M, int block, int H, int group, bf16* y,
           cudaStream_t s, bool pdl, bool muse) {
  if (M <= 0) return;
  if (H % 8 || group % 8 || H % group || block < 1 || x == y)
    qlog::fail("dfl2", "conv2: hidden %d, group %d, block %d%s", H, group, block, x == y ? ", in place" : "");
  DFL_GO(k_conv2, dim3(M, (H / 8 + 255) / 256), dim3(256), 0, s, pdl, x, coef, side, base, block, H, group, y, muse);
}
// the call's `top` → the kernel's TOP instance (16: the kernels as before)
#define DFL_TOP(TOPV, ...)                                                       \
  do {                                                                           \
    if (!sel_top_ok(TOPV)) qlog::fail("dfl2", "top %d (16 or 32)", int(TOPV));   \
    if ((TOPV) == 16) {                                                          \
      constexpr int TOP = 16;                                                    \
      __VA_ARGS__;                                                               \
    } else {                                                                     \
      constexpr int TOP = 32;                                                    \
      __VA_ARGS__;                                                               \
    }                                                                            \
  } while (0)
// a TOP-templated kernel's base instance or, pdl, its programmatic-dependent instance
#define DFL_GOT(KERN, GRID, BLOCK, SMEM, STREAM, PDL_ON, ...)                          \
  do {                                                                                 \
    if (PDL_ON) p380::launch(KERN<true, TOP>, GRID, BLOCK, SMEM, STREAM, __VA_ARGS__); \
    else KERN<false, TOP><<<GRID, BLOCK, SMEM, STREAM>>>(__VA_ARGS__);                 \
    CUDA_CHECK(cudaGetLastError());                                                    \
  } while (0)

void cand_pack(const SparseCand* rec, int M, Cand* out, cudaStream_t s, bool pdl, bool muse, int top) {
  if (M <= 0) return;
  DFL_TOP(top, {
    if (muse) {
      DFL_GOT(k_cand_pack_bf, dim3(M), dim3(kSparseK), 0, s, pdl, rec, out);
    } else {
      const int n = M * TOP;
      DFL_GOT(k_cand_pack, dim3((n + 127) / 128), dim3(128), 0, s, pdl, rec, n, out);
    }
  });
}
void cand_merge(const Cand* all, int W, int M, int* ids, float* x, cudaStream_t s, bool pdl, int top) {
  if (M <= 0) return;
  if (W < 1 || W * top > 1024) qlog::fail("dfl2", "cand_merge: world %d, top %d", W, top);
  DFL_TOP(top, DFL_GOT(k_cand_merge, dim3(M), dim3(W * TOP), 0, s, pdl, all, W * TOP, ids, x));
}
void sel_index(const int* ids, const int* anchor, int B, int block, int row0, int N, int* pidx, int* sidx,
               cudaStream_t s, bool pdl, int top) {
  if (B <= 0 || N <= 0) return;
  DFL_TOP(top, {
    const int n = B * N * TOP;
    DFL_GOT(k_sel_index, dim3((n + 127) / 128), dim3(128), 0, s, pdl, ids, anchor, block, row0, N, n, pidx, sidx);
  });
}
void sel_edges(const bf16* prow, const bf16* srow, const float* x, const bf16* hp, int B, int block, int row0, int N,
               int rank, float* S, cudaStream_t s, bool pdl, bool muse, int top) {
  if (B <= 0 || N <= 0) return;
  if (rank < 1 || rank > kSelRank) qlog::fail("dfl2", "sel_edges: rank %d (≤ %d)", rank, kSelRank);
  DFL_TOP(top, {
    static bool attr = false;  // (per TOP instance: the dynamic shared memory past 48 KB at TOP 32)
    if (!attr) {
      for (auto k : {k_sel_edges<false, TOP>, k_sel_edges<true, TOP>})
        CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sel_edges_smem<TOP>())));
      attr = true;
    }
    DFL_GOT(k_sel_edges, dim3(B * N), dim3(TOP * TOP), sel_edges_smem<TOP>(), s, pdl, prow, srow, x, hp, block, row0,
            N, rank, S, muse);
  });
}
void sel_pick(const float* S, const int* ids, int B, int block, int row0, int N, int t, int nd, int* prev, int* drafts,
              float* qp, cudaStream_t s, bool pdl, int top) {
  if (B <= 0) return;
  DFL_TOP(top, DFL_GOT(k_sel_pick, dim3(B), dim3(32), 0, s, pdl, S, ids, block, row0, N, t, nd, prev, drafts, qp));
}
void sel_row(const float* S, const int* ids, const int* prev, int B, int block, int row0, int N, int t, float* q,
             long long ldq, int* old, cudaStream_t s, bool pdl, int top) {
  if (B <= 0) return;
  DFL_TOP(top, DFL_GOT(k_sel_row, dim3(B), dim3(32), 0, s, pdl, S, ids, prev, block, row0, N, t, q, ldq, old));
}
void sel_conf(const float* S, const int* ids, const int* prev, int B, int block, int row0, int N, int t, float* prob,
              cudaStream_t s, bool pdl, int top) {
  if (B <= 0) return;
  DFL_TOP(top, DFL_GOT(k_sel_conf, dim3(B), dim3(32), 0, s, pdl, S, ids, prev, block, row0, N, t, prob));
}
void fill_ninf(float* q, size_t n, cudaStream_t s) {
  if (!n) return;
  k_fill_ninf<<<int(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, s>>>(q, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
}  // namespace PLUS_NS
