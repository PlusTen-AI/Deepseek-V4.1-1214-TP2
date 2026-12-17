// q8_pf.cuh — the 8-bit prefill kinds (included by exl3_impl.cuh after p1314_pf3.cuh): kExl3Prefill8 (int8, policy Q8I),
// kExl3PrefillF8 (fp8 e4m3, Q8F) and kExl3PrefillF8U (fp8, act_quant's UE8M0 scale a 32-block, Q8FU: blk_bytes'
// kB 32 branch, the block-scale MMA summing in place — no per-128-block fmaf), a prompt chunk under a model's
// prefill_8bit setting. The numerics are
// fmt_exl3.cuh "8-bit forms", followed exactly — one template on the policy Q:
//   operand (rot_kernel): per row and 128-block of k the fp32 x = H128(x_in · suh) · kHad (no fp16 step), amax over the
//     block → Q::scale (inv, s), the lane's 4 values → Q::pack4 (each byte a function of its value alone, so packing
//     in k order and moving the bytes to q8_slot order gives the policy's bytes), stored in q8_slot order:
//     ws = xq [M][in] bytes, then sz [in/128][M] {s, zs} (zs = s · Σq for int8, 0 for fp8);
//     the operand may also be given (exl3_linear_q8: run_ready over rows a producer wrote — row m's bytes at
//     xq + m·ldq, its blocks' {s, zs} at sz + m·ldsz; exl3_operand8 writes that layout for a column range of the
//     input, an elementwise op in front if asked: rot_rows_kernel, rot_kernel's operations): the same bytes and
//     scales, so the same y — only where they are kept (the kernel's third template argument: QArgs the workspace,
//     QRows the rows; the workspace instantiations are the kernels of before) and that no operand pass runs;
//   GEMM (kernel): per output and 128-block the block's 4 mma.m16n8k32 from 0 (A = xq by ldmatrix, B = Q::frag of the
//     trellis tiles: n8 block 0 {T0.c0, T1.c0}, block 1 {T0.c1, T1.c1}), F = Q::blk(F, s, acc) from +0 over the
//     blocks in order; int8 Z = Σ zs from +0 in block order; y = Q::out(F, Z); then the output transform
//     (H · kHad · svh) and the store mode (finish_store).
// A row's bits depend only on the row and the shape: batch invariant (any M, chunk, slab cut or row range gives the same
// row); not the A16 kernels' bits.
// Work placement (none of it changes bits): P1314's — CTA 128 rows × 128 columns (one output Hadamard block), 8 warps of
// 128 rows × 16 columns (each trellis tile decoded once per 128 rows), 1 CTA an SM, k chunks of one 128-block (xq rows,
// trellis tiles, the rows' {s, zs}) through a 3-stage cp.async ring (2 where 3 do not fit), the next k32 step's two
// tiles decoded under the current step's MMAs, CTAs in groups of GM row blocks; the quantization in row slabs (each
// GEMM slab a programmatic dependent of its quantization, which runs beside the previous slab's GEMM on the SMs that
// slab leaves free: the GEMM's 231–243 registers leave no room for it on its own), the count by an estimate of waves
// + exposed quantization. int8's s32 chain starts at 0x4B400000 (12582912 = 1.5 · 2^23 as fp32 bits): float(acc) is
// then one fp32 subtraction instead of a quarter-rate conversion (|Σ| ≤ 128 · 127 · 128 < 2^22: the same exact
// value). Store mode and slab mode are kernel arguments (one kernel per K and form).
// Dead (12-09, same bits, measured at Ergo's shapes): CTA 128 × 64 halves as a 2-CTA cluster (epilogue through
// distributed shared memory), 4 warps, 2 CTAs an SM at ≤ 168 registers so the quantization fits beside the GEMM — the
// GEMM alone no faster (×1.9–2.4 of the 8-bit floor either way), with slabs 4–19 % slower.
// Tiling after ExLlamaV3 quant/exl3_gemm_inner.cuh (MIT, Copyright (c) 2025 Turboderp) and TensorFold exl3_prompt.cuh
// (Apache-2.0), as P1314.
#pragma once

namespace PLUS_NS {
namespace {
namespace q8 {

using tiled::cp16;
using tiled::cp_commit;
using tiled::cp_wait;
using tiled::ldsm4;

constexpr int BM = 128, BK = 128, KT = BK / 16, NW = 8, NTH = 32 * NW, GM = 8, PS = 132, kMaxSlabs = 8, MI = BM / 16;
constexpr int kMagicI = 0x4B400000;  // int8 chain start; as fp32: 12582912
constexpr float kMagicF = 12582912.f;
constexpr double kOpsSm = 2.3e12;    // slabs(): the GEMM's 8-bit MMA ops a second an SM (estimate)
int g_slabs = 0;                     // exl3_test_q8: the slab count forced (tests; 0 = the estimate)

template <int K>
struct Lay {
  static constexpr int TW = 8 * K, A_ST = BM * BK, B_ST = KT * 8 * TW * 4, Z_ST = BM * 8;
  static constexpr int STAGE = A_ST + B_ST + Z_ST;
  static constexpr int ST = 3 * STAGE <= kSmemBlock ? 3 : 2;
  static constexpr int EPI = BM * PS * 4 + BM * 4;  // the fp32 F tile + the rows' Z
  static constexpr int SMEM = ST * STAGE > EPI ? ST * STAGE : EPI;
};

struct QArgs {
  const unsigned char* xq;  // operand rows [M][in] (q8_slot order)
  const float2* sz;         // {s, zs} [in/128][ldsz]
  const uint32_t* t;        // trellis words
  const half* svh;
  void* y;
  int M, in, out, ldsz, ldy;
  int mode;                 // store: kF32 / kBF16 / kAcc
  int pdl;                  // slab mode: launched as a programmatic dependent of its quantization
  long long ks, bs;         // words between k tiles / between 128-column blocks (layout)
};
// the operand as rows given (exl3_dense.h "rows layout"): row m's [in] bytes at xq + m·ldq, its blocks' {s, zs} at
// sz + m·szr + c (ldsz unused) — the kernel's argument type picks the addresses, nothing else differs
struct QRows : QArgs {
  long long ldq;            // bytes between operand rows
  long long szr;            // float2 between the rows' scale blocks
};
__device__ __forceinline__ const unsigned char* q_row(const QArgs& a, int row) { return a.xq + size_t(row) * a.in; }
__device__ __forceinline__ const float2* q_sz(const QArgs& a, int c, int row) { return a.sz + size_t(c) * a.ldsz + row; }
__device__ __forceinline__ const unsigned char* q_row(const QRows& a, int row) {
  return a.xq + size_t(row) * size_t(a.ldq);
}
__device__ __forceinline__ const float2* q_sz(const QRows& a, int c, int row) {
  return a.sz + size_t(row) * size_t(a.szr) + c;
}

__device__ __forceinline__ void cp8(void* dst, const void* src) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src));
}
// byte offset of xq piece (row r, 16-B piece ch) in a stage: ldmatrix's 8 rows hit 8 distinct 16-B bank groups
__device__ __forceinline__ int aoff(int r, int ch) { return r * 128 + ((ch ^ (r & 7)) << 4); }
// int8 chain's first MMA: d = A·B + 0x4B400000
__device__ __forceinline__ void mma8_m(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(kMagicI));
}

template <int K, class Q, class A = QArgs>
__global__ void __launch_bounds__(NTH, 1) kernel(A a) {
  if (a.pdl) pdl_wait(), pdl_launch();  // this slab's operand is complete; the next slab's quantization may start
  using C = Lay<K>;
  using Acc = typename Q::Acc;
  constexpr bool kI = Q::kZ;  // int8: the zero-point term, the magic chain start
  constexpr int TW = C::TW, ST = C::ST, LW = lane_words<K>(), BCH = 8 * TW / 4;  // BCH: 16-B pieces of a k tile's 8 tiles
  extern __shared__ __align__(128) unsigned char sm[];
  const int NB = a.out / 128, MB = (a.M + BM - 1) / BM, bid = blockIdx.x;
  const int grp = bid / (GM * NB), fm = grp * GM, gm = min(MB - fm, GM), ig = bid % (GM * NB);
  const int nb = ig / gm, m0 = (fm + ig % gm) * BM;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int nkc = a.in / BK;
  const uint32_t* tb = a.t + size_t(nb) * a.bs;  // this column block's 8 tiles of a k tile are contiguous

  auto load = [&](int c, int slot) {  // rows past M: clamped (computed, dropped)
    unsigned char* st = sm + slot * C::STAGE;
#pragma unroll
    for (int j = 0; j < BM * 8 / NTH; ++j) {
      const int idx = tid + j * NTH, r = idx >> 3, ch = idx & 7, row = min(m0 + r, a.M - 1);
      cp16(st + aoff(r, ch), q_row(a, row) + c * BK + ch * 16);
    }
    unsigned char* sb = st + C::A_ST;
#pragma unroll
    for (int j = 0; j < (KT * BCH + NTH - 1) / NTH; ++j) {
      const int idx = tid + j * NTH;
      if ((KT * BCH) % NTH == 0 || idx < KT * BCH) {
        const int kk = idx / BCH, p = idx % BCH;
        cp16(sb + (kk * 8 * TW + p * 4) * 4, tb + size_t(c * KT + kk) * size_t(a.ks) + p * 4);
      }
    }
    if (tid < BM) cp8(st + C::A_ST + C::B_ST + tid * 8, q_sz(a, c, min(m0 + tid, a.M - 1)));
  };

  float F[MI][2][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) F[i][n][e] = 0.f;
  float Z = 0.f;  // int8, threads < BM: row m0 + tid's Σ zs

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < nkc) load(s, s);
    cp_commit();
  }
#pragma unroll 1
  for (int c = 0; c < nkc; ++c) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (c + ST - 1 < nkc) load(c + ST - 1, (c + ST - 1) % ST);
    cp_commit();
    const unsigned char* st = sm + (c % ST) * C::STAGE;
    const uint32_t* sb = reinterpret_cast<const uint32_t*>(st + C::A_ST);
    const float2* ssz = reinterpret_cast<const float2*>(st + C::A_ST + C::B_ST);
    if constexpr (kI)
      if (tid < BM) Z = __fadd_rn(Z, ssz[tid].y);
    // this warp's column tile at k32 step j (k tiles 2j, 2j + 1) → B fragments of its two n8 blocks
    auto dec2 = [&](int j, uint32_t (&b)[2][2]) {
      uint32_t w0[LW], w1[LW], c00, c01, c10, c11;
      lane_load<K>(sb + (2 * j * 8 + warp) * TW, lane, w0);
      lane_load<K>(sb + ((2 * j + 1) * 8 + warp) * TW, lane, w1);
      Q::template frag<K>(w0, lane, c00, c01);
      Q::template frag<K>(w1, lane, c10, c11);
      b[0][0] = c00, b[0][1] = c10, b[1][0] = c01, b[1][1] = c11;
    };
    uint32_t bc[2][2], bn[2][2];
    dec2(0, bc);
    Acc acc[MI][2][4];
    uint32_t sw[Q::kB == 32 ? MI : 1];  // Q8FU: m16 tile i's A-row scale word (row g + 8·(lane & 1): mma_f8s's sfa)
    if constexpr (Q::kB == 32) {
#pragma unroll
      for (int i = 0; i < MI; ++i) sw[i] = __float_as_uint(ssz[i * 16 + g + 8 * (lane & 1)].x);
    }
#pragma unroll
    for (int j = 0; j < KT / 2; ++j) {
      if (j + 1 < KT / 2) dec2(j + 1, bn);  // under this step's MMAs
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        uint32_t af[4];
        ldsm4(af, st + aoff(i * 16 + (lane & 15), 2 * j + (lane >> 4)));
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          if constexpr (Q::kB == 32) {
            Q::mma_s(F[i][n], af, bc[n], sw[i] >> (8 * j), kUe8m0One);  // scaled in the MMA, summed in place
          } else if (j == 0) {
            if constexpr (kI) mma8_m(acc[i][n], af, bc[n]);
            else Q::mma0(acc[i][n], af, bc[n]);
          } else {
            Q::mma(acc[i][n], af, bc[n]);
          }
        }
      }
      if (j + 1 < KT / 2) {
#pragma unroll
        for (int n = 0; n < 2; ++n) bc[n][0] = bn[n][0], bc[n][1] = bn[n][1];
      }
    }
    if constexpr (Q::kB != 32) {  // the block's sums into F (Q8FU: in the MMAs above)
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const float s0 = ssz[i * 16 + g].x, s1 = ssz[i * 16 + g + 8].x;  // rows g, g + 8 of m16 tile i
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float s = e < 2 ? s0 : s1;
            if constexpr (kI) F[i][n][e] = __fmaf_rn(s, __fsub_rn(__int_as_float(acc[i][n][e]), kMagicF), F[i][n][e]);
            else F[i][n][e] = Q::blk(F[i][n][e], s, acc[i][n][e]);
          }
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  float* P = reinterpret_cast<float*>(sm);
  float* Zs = P + BM * PS;
  if constexpr (kI)
    if (tid < BM) Zs[tid] = Z;
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int row = i * 16 + g, col = warp * 16 + n * 8 + 2 * t4;
      *reinterpret_cast<float2*>(P + row * PS + col) = make_float2(F[i][n][0], F[i][n][1]);
      *reinterpret_cast<float2*>(P + (row + 8) * PS + col) = make_float2(F[i][n][2], F[i][n][3]);
    }
  __syncthreads();
  const int col = nb * 128 + 4 * lane;
  for (int r = warp; r < BM && m0 + r < a.M; r += NW) {
    const float4 u = *reinterpret_cast<const float4*>(P + r * PS + 4 * lane);
    const float z = kI ? Zs[r] : 0.f;
    float v[4] = {Q::out(u.x, z), Q::out(u.y, z), Q::out(u.z, z), Q::out(u.w, z)};
    const size_t at = size_t(m0 + r) * a.ldy + col;
    if (a.mode == kF32) finish_store<kF32>(v, lane, a.svh, col, a.y, at);
    else if (a.mode == kBF16) finish_store<kBF16>(v, lane, a.svh, col, a.y, at);
    else finish_store<kAcc>(v, lane, a.svh, col, a.y, at);
  }
}

// One 128-block of the fp32 operand (lane: k = 4·lane + j) → this lane's 4 bytes in k order (Q::pack4), the block's
// {s, zs} but zs (blk_zs, after the bytes' store: the order of before) and the lane's Σq. Q::kB 128 (Q8I / Q8F): one
// scale over the warp's 128 values. Q::kB 32 (Q8FU, act_quant's block): a scale a 32-block (lanes 8i … 8i + 7: amax by
// xor shuffles over the 8 lanes), the 4 UE8M0 bytes as one word in s (byte i = block i), zs 0.
template <class Q>
__device__ __forceinline__ uint32_t blk_bytes(const float (&v)[4], float2& sv, int& sum) {
  const float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  float inv, s;
  if constexpr (Q::kB == 32) {
    uint32_t mb = __float_as_uint(m);  // |x| bits order as floats
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) mb = max(mb, __shfl_xor_sync(0xffffffffu, mb, o));
    Q::scale(__uint_as_float(mb), inv, s);
    const uint32_t b = Q::pack4(v, inv, sum);
    const uint32_t e = __float_as_uint(s) >> 23;
    const uint32_t w = __shfl_sync(0xffffffffu, e, 0) | __shfl_sync(0xffffffffu, e, 8) << 8 |
                       __shfl_sync(0xffffffffu, e, 16) << 16 | __shfl_sync(0xffffffffu, e, 24) << 24;
    sv = make_float2(__uint_as_float(w), 0.f);
    return b;
  } else {
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(m)));  // |x| bits order as floats
    Q::scale(amax, inv, s);
    const uint32_t b = Q::pack4(v, inv, sum);  // bytes of k = 4·lane + 0 … 3
    sv = make_float2(s, 0.f);
    return b;
  }
}
template <class Q>
__device__ __forceinline__ void blk_zs(float2& sv, int sum) {  // int8: zs = s · Σq over the warp
  if constexpr (Q::kZ) sv.y = __fmul_rn(sv.x, float(__reduce_add_sync(0xffffffffu, sum)));
}

// The operand of rows [0, gridDim.y): xq (q8_slot order) and sz [in/128][ldsz]. In slab mode (launched as a
// programmatic dependent of the previous slab's GEMM; x is older than both) it lets its GEMM launch at once and CTA
// (0, 0) exits only after the previous GEMM (a GEMM's completion implies every earlier slab's).
template <class XT, class Q>
__global__ void __launch_bounds__(128) rot_kernel(const XT* x, int ldx, const half* suh, unsigned char* xq, float2* sz,
                                                  int in, int ldsz) {
  pdl_launch();
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
  if (blk * 128 < in) {
    float v[4], su[4];
    load4(x + size_t(row) * ldx + blk * 128 + 4 * lane, v);
    load4(suh + blk * 128 + 4 * lane, su);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], su[j]);
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kHad);
    float2 sv;
    int sum = 0;
    const uint32_t b = blk_bytes<Q>(v, sv, sum);  // bytes of k = 4·lane + 0 … 3
    // q8_slot order: lane (G, t) stores storage word t of 16-group G, k = 2t + {0, 1, 8, 9}: bytes 2(t & 1) + {0, 1}
    // of lanes 4G + t / 2 and 4G + t / 2 + 2
    const int t = lane & 3, src = (lane & ~3) | (t >> 1);
    const uint32_t wa = __shfl_sync(0xffffffffu, b, src), wb = __shfl_sync(0xffffffffu, b, src + 2);
    *reinterpret_cast<uint32_t*>(xq + size_t(row) * in + blk * 128 + 4 * lane) =
        __byte_perm(wa, wb, (t & 1) ? 0x7632 : 0x5410);
    blk_zs<Q>(sv, sum);
    if (lane == 0) sz[size_t(blk) * ldsz + row] = sv;
  }
  if (blockIdx.x == 0 && blockIdx.y == 0) pdl_wait();
}

// rot_kernel for the rows layout (exl3_operand8): the operand of rows [0, gridDim.y) over `in` columns (x, suh, xq, sz
// at the first of them) — row m's bytes at xq + m·ldq, block c's {s, zs} at sz + m·szr + c — by rot_kernel's
// operations in its order (test_exl3d --q8: the rows == rotate8's, bitwise). A plain launch: x may be the previous
// kernel's output. PRE (exl3_operand8's `pre`): kExl3PreRelu2 — x_in = bf16(relu(x)²) first (r = x > 0 ? x : 0,
// fl(r · r), one rounding to bf16: the stored activation's value, not stored).
template <class XT, class Q, int PRE>
__global__ void __launch_bounds__(128) rot_rows_kernel(const XT* x, int ldx, const half* suh, unsigned char* xq,
                                                       float2* sz, int in, long long ldq, long long szr) {
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
  if (blk * 128 >= in) return;
  float v[4], su[4];
  load4(x + size_t(row) * ldx + blk * 128 + 4 * lane, v);
  if constexpr (PRE == kExl3PreRelu2) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float r = v[j] > 0.f ? v[j] : 0.f;
      v[j] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(r, r)));
    }
  }
  load4(suh + blk * 128 + 4 * lane, su);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], su[j]);
  fwht128(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kHad);
  float2 sv;
  int sum = 0;
  const uint32_t b = blk_bytes<Q>(v, sv, sum);
  const int t = lane & 3, src = (lane & ~3) | (t >> 1);
  const uint32_t wa = __shfl_sync(0xffffffffu, b, src), wb = __shfl_sync(0xffffffffu, b, src + 2);
  *reinterpret_cast<uint32_t*>(xq + size_t(row) * size_t(ldq) + blk * 128 + 4 * lane) =
      __byte_perm(wa, wb, (t & 1) ? 0x7632 : 0x5410);
  blk_zs<Q>(sv, sum);
  if (lane == 0) sz[size_t(row) * size_t(szr) + blk] = sv;
}

template <int K>
void init_k() {
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, Q8I>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<K>::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, Q8F>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<K>::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, Q8I, QRows>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<K>::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, Q8F, QRows>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<K>::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, Q8FU>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<K>::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, Q8FU, QRows>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<K>::SMEM));
}
void init() {
  static std::once_flag once;
  std::call_once(once, [] { init_k<4>(), init_k<5>(), init_k<6>(), init_k<7>(), init_k<8>(); });
}

// Row slabs (shape and M; rows are independent, so never the bits): n slabs of cdiv(row blocks, n) row blocks (the last
// the rest), n ≤ kMaxSlabs, with the least estimated time — slab 0's quantization, then each GEMM slab starting when the
// previous one has ended and its own quantization (run beside the previous GEMM) is done, waves of 128 × 128 × in at
// kOpsSm an SM, the quantization's bytes (x in, one byte out) at 237.6 GB/s
int slabs(int M, int in, int out, int xbytes) {
  const int mb = cdiv(M, BM), nb = out / 128, slots = pf::sms();
  if (g_slabs) return std::min(g_slabs, mb);
  const double wave = 2.0 * BM * 128 * in / kOpsSm, rb = (xbytes + 1.0) * BM * in / 237.6e9;  // rb: a row block
  auto gemm = [&](int s) { return cdiv(s * nb, slots) * wave; };
  int best = 1;
  double bt = 1e30;
  for (int n = 1; n <= kMaxSlabs && n <= mb; ++n) {
    const int rs = cdiv(mb, n);
    if ((n - 1) * rs >= mb) continue;  // an empty slab
    double t = rb * rs;
    for (int i = 0; i < n; ++i) {
      const int s = std::min(rs, mb - i * rs), nx = i + 1 < n ? std::min(rs, mb - (i + 1) * rs) : 0;
      t += std::max(gemm(s), rb * nx);
    }
    if (t < bt * 0.999) best = n, bt = t;
  }
  return best;
}

template <class XT, class Q>
void quantize(const Exl3Lin& w, const XT* x, int rows, int ldx, unsigned char* xq, float2* sz, int ldsz, bool pdl,
              cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cdiv(w.in / 128, 4), rows);
  cfg.blockDim = dim3(128);
  cfg.stream = st;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &at;
  cfg.numAttrs = pdl ? 1 : 0;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, rot_kernel<XT, Q>, x, ldx, w.suh, xq, sz, w.in, ldsz));
}

// The call (an 8-bit prefill kind, any M; ws = xq [M][in] bytes, then sz [in/128][M] float2: M·in·(1 + 1/16) bytes,
// within exl3_ws_bytes' M·in·2)
template <int K, class XT, class Q>
void run(const Exl3Lin& w, const XT* x, int M, int ldx, void* y, int ldy, int mode, cudaStream_t st, void* ws) {
  init();
  auto* xq = static_cast<unsigned char*>(ws);
  auto* sz = reinterpret_cast<float2*>(xq + size_t(M) * w.in);
  QArgs a{xq, sz, reinterpret_cast<const uint32_t*>(w.trellis), w.svh, y, M, w.in, w.out, M, ldy, mode, 0, 0, 0};
  strides(w, a.ks, a.bs);
  const int ns = slabs(M, w.in, w.out, int(sizeof(XT))), rs = cdiv(cdiv(M, BM), ns) * BM;
  for (int i = 0; i < ns; ++i) {
    const int r0 = i * rs, rows = std::min(rs, M - r0);
    if (rows <= 0) break;
    quantize<XT, Q>(w, x + size_t(r0) * ldx, rows, ldx, xq + size_t(r0) * w.in, sz + r0, M, i > 0, st);
    QArgs b = a;
    b.xq = xq + size_t(r0) * w.in, b.sz = sz + r0, b.M = rows, b.pdl = ns > 1;
    b.y = mode == kBF16 ? static_cast<void*>(static_cast<bf16*>(y) + size_t(r0) * ldy)
                        : static_cast<void*>(static_cast<float*>(y) + size_t(r0) * ldy);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((w.out / 128) * cdiv(rows, BM));
    cfg.blockDim = dim3(NTH);
    cfg.dynamicSmemBytes = Lay<K>::SMEM;
    cfg.stream = st;
    cudaLaunchAttribute at;
    at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &at;
    cfg.numAttrs = ns > 1 ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, Q>, b));
  }
}
template <class XT, class Q>
void run_bits(const Exl3Lin& w, const XT* x, int M, int ldx, void* y, int ldy, int mode, cudaStream_t st, void* ws) {
  if (w.bits == 4) run<4, XT, Q>(w, x, M, ldx, y, ldy, mode, st, ws);
  else if (w.bits == 5) run<5, XT, Q>(w, x, M, ldx, y, ldy, mode, st, ws);
  else if (w.bits == 6) run<6, XT, Q>(w, x, M, ldx, y, ldy, mode, st, ws);
  else if (w.bits == 7) run<7, XT, Q>(w, x, M, ldx, y, ldy, mode, st, ws);
  else run<8, XT, Q>(w, x, M, ldx, y, ldy, mode, st, ws);
}


// exl3_operand8: the operand of columns [k0, k0 + nk) of rows [0, M) in the rows layout (row m's bytes at
// xq + m·ldq + k0 …, its blocks' {s, zs} at sz + m·ldsz + 8·(k0 / 128) …; ldq, ldsz in bytes) from x [M][nk]
template <class XT, class Q, int PRE>
void operand(const Exl3Lin& w, const XT* x, int M, int ldx, int k0, int nk, unsigned char* xq, long long ldq, float2* sz,
             long long ldsz, cudaStream_t st) {
  rot_rows_kernel<XT, Q, PRE><<<dim3(cdiv(nk / 128, 4), M), 128, 0, st>>>(x, ldx, w.suh + k0, xq + k0, sz + k0 / 128,
                                                                         nk, ldq, ldsz / 8);
  CUDA_CHECK(cudaGetLastError());
}
// exl3_linear_q8: the GEMM over operand rows given (the rows layout: ldq, ldsz in bytes) — one launch, no operand pass,
// no workspace; the kernel's sums are run()'s, so y is run()'s when the rows hold what its operand pass writes
template <int K, class Q>
void run_ready(const Exl3Lin& w, const unsigned char* xq, long long ldq, const float2* sz, long long ldsz, int M, void* y,
               int ldy, int mode, cudaStream_t st) {
  init();
  QRows a{};
  static_cast<QArgs&>(a) =
      QArgs{xq, sz, reinterpret_cast<const uint32_t*>(w.trellis), w.svh, y, M, w.in, w.out, 0, ldy, mode, 0, 0, 0};
  a.ldq = ldq, a.szr = ldsz / 8;
  strides(w, a.ks, a.bs);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((w.out / 128) * cdiv(M, BM));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = Lay<K>::SMEM;
  cfg.stream = st;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, Q, QRows>, a));
}
template <class Q>
void run_ready_bits(const Exl3Lin& w, const unsigned char* xq, long long ldq, const float2* sz, long long ldsz, int M,
                    void* y, int ldy, int mode, cudaStream_t st) {
  if (w.bits == 4) run_ready<4, Q>(w, xq, ldq, sz, ldsz, M, y, ldy, mode, st);
  else if (w.bits == 5) run_ready<5, Q>(w, xq, ldq, sz, ldsz, M, y, ldy, mode, st);
  else if (w.bits == 6) run_ready<6, Q>(w, xq, ldq, sz, ldsz, M, y, ldy, mode, st);
  else if (w.bits == 7) run_ready<7, Q>(w, xq, ldq, sz, ldsz, M, y, ldy, mode, st);
  else run_ready<8, Q>(w, xq, ldq, sz, ldsz, M, y, ldy, mode, st);
}

}  // namespace q8
}  // namespace
}  // namespace PLUS_NS
