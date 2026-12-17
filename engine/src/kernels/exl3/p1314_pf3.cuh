// p1314_pf3.cuh — P1314 exl3_pf3 (included by exl3_impl.cuh after p1313_dk.cuh): prefill-kind calls of ≥ 128 rows of the
// shapes P1304 takes (not P1308's: those keep the prefill rule) — the same chain as P1304 / tiled::kernel, so the same
// bits: per output the S groups' chains over ascending k16 tiles from +0 (mma.m16n8k16, A by ldmatrix of xh, B by
// lane_frag of the trellis), folded v = G0, v += G1, … at the group ends, then the output transform.
// Work placement only: CTA 128 rows × 128 columns, 8 warps of 128 rows × 16 columns (one column tile: each tile
// decoded once per 128 rows — P1304's 64 × 32 warps decode it once per 64 — with half of P1308's registers per row, so
// the fold's running sum fits beside the chain), 1 CTA an SM, k chunks of 64 through a 4-stage cp.async ring (xh rows
// swizzled per 16 B, trellis tiles as stored), CTAs in groups of GM row blocks (concurrent CTAs share xh rows and
// trellis columns in L2); P1304's input rotation in row slabs (pf::rot_kernel, each GEMM slab a programmatic
// dependent of its rotation), the slab count by an estimate of the GEMM waves plus the exposed rotation (slabs()).
// Tiling after ExLlamaV3 quant/exl3_gemm_inner.cuh (MIT, Copyright (c) 2025 Turboderp) and TensorFold exl3_prompt.cuh
// (Apache-2.0).
#pragma once

namespace PLUS_NS {
namespace {
namespace pf3 {

using tiled::TArgs;
using tiled::cp16;
using tiled::cp_commit;
using tiled::cp_wait;
using tiled::ldsm4;

constexpr int BM = 128, BK = 64, KT = BK / 16, NW = 8, NTH = 32 * NW, GM = 8, PS = 132, kMaxSlabs = 8, MI = BM / 16;

template <int K>
struct Lay {
  static constexpr int TW = 8 * K, A_ST = BM * BK * 2, B_ST = KT * 8 * TW * 4, STAGE = A_ST + B_ST;
  static constexpr int ST = 4 * STAGE <= kSmemBlock ? 4 : 3;
  static constexpr int SMEM = ST * STAGE > BM * PS * 4 ? ST * STAGE : BM * PS * 4;
};

// FOLD: S > 1; KF: groups end inside a chunk (fold after each k16 step); PDL: slab mode
template <int K, int OUT, bool FOLD, bool KF, bool PDL>
__global__ void __launch_bounds__(NTH, 1) kernel(TArgs a) {
  if constexpr (PDL) pdl_wait(), pdl_launch();  // this slab's xh is complete; the next slab's rotation may start
  using C = Lay<K>;
  constexpr int TW = C::TW, ST = C::ST, LW = lane_words<K>(), CH = 8 * TW / 4;  // CH: 16-B pieces of a k tile's 8 tiles
  extern __shared__ __align__(128) unsigned char sm[];
  const int NB = a.out / 128, MB = (a.M + BM - 1) / BM, bid = blockIdx.x;
  const int grp = bid / (GM * NB), fm = grp * GM, gm = min(MB - fm, GM), ig = bid % (GM * NB);
  const int nb = ig / gm, m0 = (fm + ig % gm) * BM;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nkc = a.in / BK;
  const uint32_t* tb = a.t + size_t(nb) * a.bs;  // this column block's 8 tiles of a k tile are contiguous

  auto load = [&](int c, int slot) {
    unsigned char* st = sm + slot * C::STAGE;
#pragma unroll
    for (int j = 0; j < BM * 8 / NTH; ++j) {
      const int idx = threadIdx.x + j * NTH, r = idx >> 3, ch = idx & 7, row = min(m0 + r, a.M - 1);
      cp16(st + r * 128 + ((ch ^ (r & 7)) << 4), a.xh + size_t(row) * a.in + c * BK + ch * 8);  // rows past M: dropped
    }
    unsigned char* sb = st + C::A_ST;
    for (int idx = threadIdx.x; idx < KT * CH; idx += NTH) {
      const int kk = idx / CH, p = idx % CH;
      cp16(sb + (kk * 8 * TW + p * 4) * 4, tb + size_t(c * KT + kk) * size_t(a.ks) + p * 4);
    }
  };

  float acc[MI][2][4], tot[FOLD ? MI : 1][2][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc[i][h][e] = 0.f;
        if constexpr (FOLD) tot[i][h][e] = 0.f;
      }
  int left = a.Tg, gi = 0;  // k tiles left in the current group, its index
  auto fold = [&] {         // group boundary: v = G0, then v += G_gi
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          tot[FOLD ? i : 0][h][e] = gi ? __fadd_rn(tot[FOLD ? i : 0][h][e], acc[i][h][e]) : acc[i][h][e];
          acc[i][h][e] = 0.f;
        }
    left = a.Tg;
    ++gi;
  };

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
#pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
      uint32_t b0[2], b1[2], w[LW];
      lane_load<K>(sb + (kk * 8 + warp) * TW, lane, w);
      lane_frag<K>(w, lane, b0, b1);
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        uint32_t af[4];
        const int r = i * 16 + (lane & 15), ch = kk * 2 + (lane >> 4);
        ldsm4(af, st + r * 128 + ((ch ^ (r & 7)) << 4));
        mma(acc[i][0], af, b0);
        mma(acc[i][1], af, b1);
      }
      if constexpr (FOLD && KF)
        if (--left == 0) fold();
    }
    if constexpr (FOLD && !KF) {
      left -= KT;
      if (left == 0) fold();
    }
  }
  cp_wait<0>();
  __syncthreads();

  float* P = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float* v = FOLD ? tot[FOLD ? i : 0][h] : acc[i][h];
      const int row = i * 16 + g, col = warp * 16 + h * 8 + 2 * t4;
      *reinterpret_cast<float2*>(P + row * PS + col) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(P + (row + 8) * PS + col) = make_float2(v[2], v[3]);
    }
  __syncthreads();
  const int col = nb * 128 + 4 * lane;
  for (int r = warp; r < BM && m0 + r < a.M; r += NW) {
    const float4 u = *reinterpret_cast<const float4*>(P + r * PS + 4 * lane);
    float v[4] = {u.x, u.y, u.z, u.w};
    finish_store<OUT>(v, lane, a.svh, col, a.y, size_t(m0 + r) * a.ldy + col);
  }
}

template <int K, int OUT, bool FOLD, bool KF>
void set_smem() {
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, OUT, FOLD, KF, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  Lay<K>::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<K, OUT, FOLD, KF, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  Lay<K>::SMEM));
}
template <int K, int OUT>
void init_o() {
  set_smem<K, OUT, false, false>(), set_smem<K, OUT, true, false>(), set_smem<K, OUT, true, true>();
}
template <int K>
void init_k() {
  init_o<K, kF32>(), init_o<K, kBF16>(), init_o<K, kAcc>();
}
void init() {
  static std::once_flag once;
  std::call_once(once, [] { init_k<4>(), init_k<5>(), init_k<6>(), init_k<7>(), init_k<8>(); });
}

// Rotation slabs (shape and M; rows are independent, so never the bits): n (dividing the row blocks, ≤ kMaxSlabs) with
// the least estimated time — the slabs' GEMM waves (a slab's GEMM starts when the previous one has ended) plus the
// first slab's rotation (the others run beside the previous slab's GEMM): one wave of 128 × 128 × in at ~1.6 TFLOP/s
// an SM, the rotation's bytes (x bf16 in, xh fp16 out) at 237.6 GB/s. More slabs can cost a partial wave each.
int slabs(int M, int in, int out) {
  const int mb = cdiv(M, BM), nb = out / 128, slots = pf::sms();
  const double wave = 2.0 * BM * 128 * in / 1.6e12, rot = 4.0 * M * in / 237.6e9;
  int best = 1;
  double bt = 1e30;
  for (int n = 1; n <= kMaxSlabs; ++n)
    if (mb % n == 0) {
      const double t = n * cdiv(mb / n * nb, slots) * wave + rot / n;
      if (t < bt * 0.999) best = n, bt = t;
    }
  return best;
}

template <int K, int OUT, bool PDL>
void gemm(const TArgs& a, int S, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((a.out / 128) * cdiv(a.M, BM));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = Lay<K>::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &at;
  cfg.numAttrs = PDL ? 1 : 0;
  if (S == 1) CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, OUT, false, false, PDL>, a));
  else if (a.Tg % KT) CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, OUT, true, true, PDL>, a));
  else CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<K, OUT, true, false, PDL>, a));
}

// the calls taken: ≥ 128 rows (any shape P1304 would take; the caller checks P1308 first)
bool takes(const Exl3Lin& w, int M) { return M >= BM; }

// The call (prefill kind; ws = xh [M, in] fp16), P1304's slab structure
template <int K, class XT, int OUT>
void run(const Exl3Lin& w, const XT* x, int M, int ldx, void* y, int ldy, cudaStream_t st, void* ws) {
  init();
  half* xh = static_cast<half*>(ws);
  const int S = exl3_split(w.in, w.out);
  TArgs a{xh, reinterpret_cast<const uint32_t*>(w.trellis), w.svh, y, M, w.in, w.out, w.in / 16 / S, 0, 0};
  a.ldy = ldy;
  long long ks, bs;
  strides(w, ks, bs);
  a.ks = ks, a.bs = bs;
  const int ns = slabs(M, w.in, w.out), rs = cdiv(cdiv(M, BM), ns) * BM;
  pf::slab_run<OUT>(w, x, M, ldx, y, ldy, xh, a, ns, rs, st,
                    [&](const TArgs& b, auto pdl) { gemm<K, OUT, decltype(pdl)::value>(b, S, st); });
}

}  // namespace pf3
}  // namespace
}  // namespace PLUS_NS
