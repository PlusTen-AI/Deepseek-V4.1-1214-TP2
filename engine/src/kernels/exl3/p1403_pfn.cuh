// p1403_pfn.cuh — P1403 exl3_pfn (included by exl3_impl.cuh after p1321_pfa.cuh): exl3_linear_n at the prefill kind.
// The members (≤ 4 linears of one bits, K 4 … 6, x bf16, y bf16, each its own x / y / strides) as P1321's form over
// all of them at once:
//   - one memset of the rotated members' ready counters, one rotation grid (P1321's rot_kernel with the members' pieces
//     in turn: member 0's 64-row blocks, then member 1's, …; every value rot128's) — a member with its operand given
//     (Exl3Call::xh, e.g. written by the producer of x) has no pieces and no counters;
//   - one GEMM grid (a programmatic dependent of the rotation; an ordinary launch when no member is rotated): member
//     i's CTAs are its own call's CTAs in order (p1308_pf2.cuh / p1304_pf.cuh kernel_n → the same body), its CTAs
//     wait for its rows' counters (none for a given operand).
// Kernel: P1308's when it takes every member (the prefill rule: P1308 / P1402), P1304's when it takes none and the
// members fold alike (S > 1 or not, groups ending inside a chunk or not; P1304 / P1314's chain); else not taken. So
// each member's y is the bits of its own exl3_linear call under the same switches; the gain is the calls' starts and
// tails (a call's rotation start and its last partial wave, once instead of once a member).
// Workspace: the rotated members' xh [M, in] fp16 (256-byte aligned, in member order), then their counters
// (cdiv(M, 64) ints each) — exl3_ws_bytes_pfn.
#pragma once

namespace PLUS_NS {
namespace {
namespace pfn {

using tiled::TArgs;

constexpr int kMax = 4;

struct RotN {  // the rotated members' pieces: member i's are [q0[i], q0[i + 1]) (none for a given operand)
  const bf16* x[kMax];
  const half* suh[kMax];
  half* xh[kMax];
  int* rdy[kMax];
  int ldx[kMax], in[kMax], q0[kMax + 1];
  int n, M;
};
__device__ __forceinline__ int member_of(const RotN& R, int q) {
  int i = 0;
#pragma unroll
  for (int j = 1; j < kMax; ++j) i += j < R.n && q >= R.q0[j];
  return i;
}

// pfa::rot_kernel over the members' pieces (piece q → member i, its own piece q − q0[i] in P1321's order)
template <int NS>
__global__ void __launch_bounds__(128, 8) rot_kernel(const __grid_constant__ RotN R) {
  pdl_launch();  // the GEMM grid may launch now: its CTAs wait for their rows' counters
  constexpr int PR = pfa::PR;
  __shared__ __align__(16) unsigned char buf[NS][PR * 256];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nq = R.q0[R.n], G = gridDim.x, M = R.M;
  auto issue = [&](int q, int st) {  // piece q's x rows → stage st (rows past M: the last row, not stored)
    if (q < nq) {
      const int i = member_of(R, q), ql = q - R.q0[i], nblk = R.in[i] >> 7;
      const int rb = ql / (4 * nblk), rest = ql - rb * 4 * nblk, k0 = (rest >> 2) * 128, row0 = rb * 64 + (rest & 3) * PR;
      const bf16* x = R.x[i];
      const int ldx = R.ldx[i];
#pragma unroll
      for (int j = 0; j < PR * 16 / 128; ++j) {
        const int idx = threadIdx.x + j * 128, r = idx >> 4, p = idx & 15;
        tiled::cp16(buf[st] + r * 256 + p * 16, x + size_t(min(row0 + r, M - 1)) * ldx + k0 + p * 8);
      }
    }
    tiled::cp_commit();  // (an empty group past the end keeps the count)
  };
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) issue(blockIdx.x + s * G, s);
  for (int it = 0;; ++it) {
    const int q = blockIdx.x + it * G;
    if (q >= nq) break;
    issue(q + (NS - 1) * G, (it + NS - 1) % NS);
    tiled::cp_wait<NS - 1>();
    __syncthreads();  // piece q's rows in stage it % NS
    const int i = member_of(R, q), ql = q - R.q0[i], in = R.in[i], nblk = in >> 7;
    const int rb = ql / (4 * nblk), rest = ql - rb * 4 * nblk, k0 = (rest >> 2) * 128 + 4 * lane;
    const int row0 = rb * 64 + (rest & 3) * PR + warp * (PR / 4);
    half* xh = R.xh[i];
    float s[4];
    load4(R.suh[i] + k0, s);
    const unsigned char* b = buf[it % NS] + warp * (PR / 4) * 256 + lane * 8;
#pragma unroll
    for (int r = 0; r < PR / 4; ++r) {  // rot128 (fmt_exl3.cuh) on the staged values
      float v[4];
      load4(reinterpret_cast<const bf16*>(b + r * 256), v);
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
      fwht128(v, lane);
      const half2 p = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
      const half2 h = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
      if (row0 + r < M)
        *reinterpret_cast<uint2*>(xh + size_t(row0 + r) * in + k0) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&p), *reinterpret_cast<const uint32_t*>(&h));
    }
    __syncthreads();  // the stage is free; every row of the piece stored
    if (threadIdx.x == 0) {
      __threadfence();
      atomicAdd(R.rdy[i] + rb, 1);
    }
  }
  tiled::cp_wait<0>();
}

size_t xh_bytes(const Exl3Lin& w, int M) { return (size_t(M) * w.in * sizeof(half) + 255) & ~size_t(255); }

template <class AN, class KF>
void launch(KF kern, const AN& g, int ctas, int smem, bool dep, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &at;
  cfg.numAttrs = dep ? 1 : 0;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, g));
}

// The call (prefill kind; the caller checked: switch on, ws, 1 … 4 members of bits K, x or xh, y). false: not taken
template <int K>
bool run_n(const Exl3Call* c, int n, int M, cudaStream_t st, void* ws) {
  static_assert(tiled::rdy_form(K, kBF16), "P1403: K 4 … 6");
  const Exl3Model md = exl3_model();
  int np2 = 0;
  for (int i = 0; i < n; ++i) np2 += md.pf2 && pf2::takes(*c[i].w);
  if (np2 && np2 != n) return false;
  const bool p2 = np2 == n;
  if (!p2 && !md.pf) return false;
  int S[kMax];
  for (int i = 0; i < n; ++i) {
    const Exl3Lin& w = *c[i].w;
    S[i] = exl3_split(w.in, w.out);
    if (!p2 && ((S[i] > 1) != (S[0] > 1) || ((w.in / 16 / S[i]) % pf::KT != 0) !=
                                                ((c[0].w->in / 16 / S[0]) % pf::KT != 0)))
      return false;  // P1304's kernel_n: one FOLD / KF form a grid
  }
  // the workspace: the rotated members' xh, then their counters
  RotN R{};
  R.n = n, R.M = M;
  size_t off = 0;
  int nrot = 0, q = 0;
  half* xh[kMax];
  for (int i = 0; i < n; ++i) {
    R.q0[i] = q;
    if (c[i].xh) {
      xh[i] = const_cast<half*>(c[i].xh);
    } else {
      if (!c[i].x) return false;
      xh[i] = reinterpret_cast<half*>(static_cast<char*>(ws) + off);
      off += xh_bytes(*c[i].w, M);
      q += cdiv(M, 64) * 4 * (c[i].w->in / 128), ++nrot;
    }
    R.x[i] = c[i].x, R.ldx[i] = c[i].ldx, R.suh[i] = c[i].w->suh, R.xh[i] = xh[i], R.in[i] = c[i].w->in;
  }
  R.q0[n] = q;
  int* cnt = reinterpret_cast<int*>(static_cast<char*>(ws) + off);
  const int nrb = cdiv(M, 64);
  for (int i = 0, k = 0; i < n; ++i) R.rdy[i] = c[i].xh ? nullptr : cnt + nrb * k++;
  const bool dep = nrot > 0;
  if (dep) {
    for (int i = 0; i < n; ++i)
      if (!c[i].xh && c[i].ldx % 8) return false;  // (16-byte x pieces)
    CUDA_CHECK(cudaMemsetAsync(cnt, 0, size_t(nrot) * nrb * sizeof(int), st));
    if (p2) rot_kernel<pfa::kStages1308><<<pf::sms(), 128, 0, st>>>(R);
    else rot_kernel<pfa::kStages1304><<<pf::sms(), 128, 0, st>>>(R);
    CUDA_CHECK(cudaGetLastError());
  }
  auto args = [&](int i) {
    const Exl3Lin& w = *c[i].w;
    TArgs a{xh[i], reinterpret_cast<const uint32_t*>(w.trellis), w.svh, c[i].y, M, w.in, w.out,
            p2 ? w.in / 16 : w.in / 16 / S[i], 0, 0};
    a.ldy = out_ld(w, c[i].ldy), a.rdy = R.rdy[i], a.need = 4 * (w.in / 128);
    strides(w, a.ks, a.bs);
    return a;
  };
  if (p2) {
    pf2::init();
    // CTA rows by the merged grid's waves (pf2::rows_cta's rule over all members; the bits do not depend on it)
    int c128 = 0, c64 = 0;
    for (int i = 0; i < n; ++i) c128 += cdiv(M, 128) * (c[i].w->out / 128), c64 += cdiv(M, 64) * (c[i].w->out / 128);
    const int slots = pf2::MINB * pf::sms();
    const int BM = g_pf2_rows ? (g_pf2_rows == 64 ? 64 : 128)  // (tests: exl3_test_force)
                   : 0.575 * cdiv(c64, slots) < double(cdiv(c128, slots)) ? 64 : 128;
    pf2::TArgsN g{};
    g.n = n;
    for (int i = 0; i < n; ++i) g.a[i] = args(i), g.c0[i + 1] = g.c0[i] + cdiv(M, BM) * (c[i].w->out / 128);
    if (BM == 64) {
      if (dep) launch(pf2::kernel_n<K, kBF16, 64, true>, g, g.c0[n], pf2::Lay<K, 64>::SMEM, true, st);
      else launch(pf2::kernel_n<K, kBF16, 64, false>, g, g.c0[n], pf2::Lay<K, 64>::SMEM, false, st);
    } else {
      if (dep) launch(pf2::kernel_n<K, kBF16, 128, true>, g, g.c0[n], pf2::Lay<K, 128>::SMEM, true, st);
      else launch(pf2::kernel_n<K, kBF16, 128, false>, g, g.c0[n], pf2::Lay<K, 128>::SMEM, false, st);
    }
  } else {
    pf::init();
    pf::TArgsN g{};
    g.n = n;
    for (int i = 0; i < n; ++i) g.a[i] = args(i), g.c0[i + 1] = g.c0[i] + cdiv(M, pf::BM) * (c[i].w->out / 128);
    const bool fold = S[0] > 1, kf = (g.a[0].Tg % pf::KT) != 0;
    auto go = [&](auto kern) { launch(kern, g, g.c0[n], pf::Lay<K>::SMEM, dep, st); };
    if (!fold) dep ? go(pf::kernel_n<K, kBF16, false, false, true>) : go(pf::kernel_n<K, kBF16, false, false, false>);
    else if (kf) dep ? go(pf::kernel_n<K, kBF16, true, true, true>) : go(pf::kernel_n<K, kBF16, true, true, false>);
    else dep ? go(pf::kernel_n<K, kBF16, true, false, true>) : go(pf::kernel_n<K, kBF16, true, false, false>);
  }
  return true;
}

size_t ws_bytes(const Exl3Lin* const* w, int n, int M) {
  size_t b = 0;
  for (int i = 0; i < n; ++i) b += xh_bytes(*w[i], M);
  return b + 256 + size_t(n) * cdiv(M, 64) * sizeof(int);
}

}  // namespace pfn
}  // namespace
}  // namespace PLUS_NS
