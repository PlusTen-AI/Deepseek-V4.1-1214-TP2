// wres_impl.cuh — the wide-residual library's kernel and host entry (contract and arithmetic: wres.h). Included once by
// a model's kernels/wres/wres.cu after #define PLUS_WRES_H / PLUS_WRES_NS (Mistral 5 Nano: 3072, 3).
//
// Kernel ladder: Family: wide residual  Regimes: decode / verify (T ≤ 128) | prefill (T > 128) — one kernel, one CTA
// (H / 8 threads) a row; a row's bits never depend on T. Floor: bytes (NS + 1 + NS) · H · 2 a row written + read
// (write: S in and out, u) + the reads' outputs; a decode step's boundaries are a few µs each (launch-bound): the
// fusion (write + both reads + norm + quant in one launch, the fork's ①) is the point, not the inner loop.
// Hooks: programmatic launch (norm weights and factors before griddepcontrol.wait), graph-capturable (no allocation, no
// host sync).
#pragma once
#include <algorithm>

#include "core/log.h"
#include "kernels/gemm/gemm_act.cuh"
#include "kernels/wres/wres.h"

#ifndef PLUS_WRES_H
#error "define PLUS_WRES_H (and PLUS_WRES_NS) before kernels/wres/wres_impl.cuh"
#endif
#ifndef PLUS_WRES_NS
#define PLUS_WRES_NS 3
#endif

namespace PLUS_NS {
namespace wres {

constexpr int H = PLUS_WRES_H, NS = PLUS_WRES_NS, NT = H / 8, NW = NT / 32;
static_assert(H % 256 == 0 && NT <= 1024 && NS >= 1 && NS <= 4, "wres: H a multiple of 256 (≤ 8192), 1–4 streams");

// Triton's tl.sigmoid (1 / (1 + exp(−x))) as the fork's kernels run it: exp → ex2.approx.f32 of x · fl(log2 e), the
// fp32 division → div.full.f32 (Triton's lowering of arith.divf f32); 0 − x for the negation (same value but ±0)
__device__ __forceinline__ float sig_t(float x) {
  const float t = __fmul_rn(-x, 1.4426950408889634f);
  float e, r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
  const float d = __fadd_rn(1.f, e);
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(1.f), "f"(d));
  return r;
}
// the read factor: tldevice.div_rn(1, 1 + tldevice.exp(−x)) (libdevice expf)
__device__ __forceinline__ float sig_r(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) f[2 * i] = __uint_as_float(w[i] << 16), f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {  // bf16 round to nearest even
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    w[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

struct Args {
  bf16* S;
  int lds, T;
  const bf16* x;  // init
  int ldx;
  WresWrite wr;
  int write;
  WresRead r[2];
  int nr;
};

template <int NR>
__global__ void __launch_bounds__(NT) k_wres(Args a) {
  constexpr int NA = NR > 0 ? NR : 1;  // (array extents)
  __shared__ float red[NA][NW];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c0 = tid * 8;
  const size_t row = blockIdx.x;
  // before the wait: the weights of the norms and every factor (static tensors)
  float wn[NA][8], f[NA][NS], wf[NS], rf[NS];
#pragma unroll
  for (int i = 0; i < NR; i++) {
    unpack8(*reinterpret_cast<const uint4*>(a.r[i].w + c0), wn[i]);
#pragma unroll
    for (int s = 0; s < NS; s++) f[i][s] = bfr(sig_r(a.r[i].rho[s]));
  }
  if (a.write) {
#pragma unroll
    for (int s = 0; s < NS; s++) {
      wf[s] = __fmul_rn(sig_t(a.wr.omega[s]), 2.f);
      rf[s] = __fmaf_rn(sig_t(-a.wr.kappa[s]), -a.wr.max_forget, 1.f);
    }
  }
  gk::pdl_wait();
  gk::pdl_launch();
  bf16* sr = a.S + row * a.lds;
  float x[NS][8];
  if (a.x) {
    float v[8];
    unpack8(*reinterpret_cast<const uint4*>(a.x + row * a.ldx + c0), v);
#pragma unroll
    for (int s = 0; s < NS; s++) {
#pragma unroll
      for (int j = 0; j < 8; j++) x[s][j] = v[j];
      *reinterpret_cast<uint4*>(sr + s * H + c0) = *reinterpret_cast<const uint4*>(a.x + row * a.ldx + c0);
    }
  } else {
#pragma unroll
    for (int s = 0; s < NS; s++) unpack8(*reinterpret_cast<const uint4*>(sr + s * H + c0), x[s]);
  }
  if (a.write) {
    float u[8];
    unpack8(*reinterpret_cast<const uint4*>(a.wr.u + row * a.wr.ldu + c0), u);
    if (a.wr.u2) {
      float u2[8];
      unpack8(*reinterpret_cast<const uint4*>(a.wr.u2 + row * a.wr.ldu2 + c0), u2);
#pragma unroll
      for (int j = 0; j < 8; j++) u[j] = __fadd_rn(u[j], u2[j]);
    }
#pragma unroll
    for (int s = 0; s < NS; s++) {
#pragma unroll
      for (int j = 0; j < 8; j++) x[s][j] = bfr(__fmaf_rn(u[j], wf[s], __fmul_rn(x[s][j], rf[s])));
      *reinterpret_cast<uint4*>(sr + s * H + c0) = pack8(x[s]);
    }
  }
  // the reads: mix, bf16, Σ a²
  float am[NA][8], ss[NA];
#pragma unroll
  for (int i = 0; i < NR; i++) {
    ss[i] = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float m = 0.f;
#pragma unroll
      for (int s = 0; s < NS; s++) m = __fmaf_rn(f[i][s], x[s][j], m);
      am[i][j] = bfr(m);
      const float p = __fmul_rn(am[i][j], am[i][j]);
      ss[i] = j ? __fadd_rn(ss[i], p) : p;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[i] = __fadd_rn(ss[i], __shfl_xor_sync(0xffffffffu, ss[i], o));
    if (lane == 0) red[i][warp] = ss[i];
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NR; i++) {
    float t = red[i][0];
#pragma unroll
    for (int w = 1; w < NW; w++) t = __fadd_rn(t, red[i][w]);
    const float rs = rsqrtf(__fadd_rn(__fdiv_rn(t, float(H)), a.r[i].eps));
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; j++) y[j] = bfr(__fmul_rn(__fmul_rn(am[i][j], rs), wn[i][j]));
    const WresRead& R = a.r[i];
    if (R.y) *reinterpret_cast<uint4*>(R.y + row * R.ldy + c0) = pack8(y);
    if (R.q) {  // ActMxBc: a 32-group = 4 consecutive lanes
      float mx = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) mx = fmaxf(mx, fabsf(y[j]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const uint32_t e = gk::mxbc_scale(mx);
      uint32_t q0 = 0, q1 = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) q0 |= gk::mxbc_q(y[j], e) << (8 * j), q1 |= gk::mxbc_q(y[4 + j], e) << (8 * j);
      *reinterpret_cast<uint2*>(R.q + row * R.ldq + c0) = make_uint2(q0, q1);
      if ((lane & 3) == 0) R.qs[row * (R.ldq / 32) + c0 / 32] = uint8_t(e);
    }
  }
}

__global__ void k_factors(const float* l, float mf, float* out) {
  const int s = threadIdx.x;
  if (s >= NS) return;
  out[s] = __fmul_rn(sig_t(l[s]), 2.f);
  out[NS + s] = __fmaf_rn(sig_t(-l[s]), -mf, 1.f);
  out[2 * NS + s] = sig_r(l[s]);
  out[3 * NS + s] = bfr(sig_r(l[s]));
}

template <class K>
void launch(K* fn, int T, const Args& a, cudaStream_t s) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T), cfg.blockDim = dim3(NT), cfg.dynamicSmemBytes = 0, cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = 1;
  Args aa = a;
  void* args[] = {&aa};
  CUDA_CHECK(cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(fn), args));
}

}  // namespace wres

int wres_hidden() { return wres::H; }
int wres_streams() { return wres::NS; }

void wres_step(bf16* S, int lds, int T, const bf16* init, int ldx, const WresWrite* wr, const WresRead* r, int nr,
               cudaStream_t s) {
  using namespace wres;
  if (T <= 0) return;
  if (nr < 0 || nr > 2 || (nr && !r) || (init && wr) || lds < NS * H || lds % 8)
    qlog::fail("wres", "step: %d reads, init and write, or lds %d", nr, lds);
  Args a{};
  a.S = S, a.lds = lds, a.T = T, a.x = init, a.ldx = ldx, a.nr = nr, a.write = wr != nullptr;
  if (init && ldx % 8) qlog::fail("wres", "init ldx %d", ldx);
  if (wr) {
    a.wr = *wr;
    if (!wr->omega || !wr->kappa || !wr->u || wr->ldu % 8 || (wr->u2 && wr->ldu2 % 8))
      qlog::fail("wres", "write: logits, update, strides");
  }
  for (int i = 0; i < nr; i++) {
    a.r[i] = r[i];
    if (!r[i].rho || !r[i].w || (!r[i].y && !r[i].q) || (r[i].y && r[i].ldy % 8) ||
        (r[i].q && (!r[i].qs || r[i].ldq % 32 || r[i].ldq < H)))
      qlog::fail("wres", "read %d: logits, weight, an output, strides", i);
  }
  if (nr == 0) {  // a write (or init) alone
    if (!wr && !init) return;
    return launch(k_wres<0>, T, a, s);
  }
  if (nr == 1) return launch(k_wres<1>, T, a, s);
  launch(k_wres<2>, T, a, s);
}

void wres_factors(const float* l, float max_forget, float* out, cudaStream_t s) {
  wres::k_factors<<<1, 32, 0, s>>>(l, max_forget, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
