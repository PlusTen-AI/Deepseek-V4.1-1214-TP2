// fitqd_k.cu — the FITQ 2.0 dense linear library (src/kernels/fitq, fitq_dense.h) built for its tests (test_fitqd.py),
// in any engine's tree: the model's switches settable from the test (fitqd_set_model).
#include <vector>

#define FITQ_TEST_KO 1  // (the kernels' timing knockouts: test builds only)
#include "kernels/fitq/fitq_impl.cuh"

namespace PLUS_NS {
FitqModel g_fitqd_model;
FitqModel fitq_model() { return g_fitqd_model; }
void fitqd_set_model(bool pdl, bool a8) { g_fitqd_model.pdl = pdl, g_fitqd_model.a8 = a8; }
void fitqd_set_dk(bool on) { g_fitqd_model.dk = on; }
// the switches and probes newer than common-1.6.41 (lib_check builds this file on an older library too: there they
// are absent)
#ifdef PLUS_FITQ_SWITCHES
void fitqd_set_pf8n(bool on) { g_fitqd_model.pf8n = on; }  // (P1410)
void fitqd_set_dk64(bool on) { g_fitqd_model.dk64 = on; }
void fitqd_set_dkf(bool on, bool dk128) { g_fitqd_model.dkf = on, g_fitqd_model.dk128 = dk128; }
void fitqd_set_dcs(bool on) { g_fitqd_model.dcs = on; }
void fitqd_set_dsw(bool on) { g_fitqd_model.dsw = on; }
void fitqd_set_a8_xr(bool on) { g_fitqd_model.a8_xr = on; }  // (the A8 operand from FORMAT.md §4's fp32 x_rot)
void fitqd_set_dws(bool on) { g_fitqd_model.dws = on; }
#if PLUS_FITQ_SWITCHES >= 5
void fitqd_set_dc_min_in(int k) { g_fitqd_model.dc_min_in = k; } 
#endif
#if PLUS_FITQ_SWITCHES >= 6
void fitqd_set_dkw(bool on) { g_fitqd_model.dkw = on; }  // (P1420)
void fitqd_set_wseq(bool on) { g_fitqd_model.wseq = on; }  // (P1421)
void fitqd_set_gluw(bool on) { g_fitqd_model.gluw = on; }  // (P1422)
void fitqd_set_wt64(bool on, bool wcq) { g_fitqd_model.wt64 = on, g_fitqd_model.wcq = wcq; }  // (P1425 / P1426)
void fitqd_set_whd(bool on) { g_fitqd_model.whd = on; }  // (P1430)
#endif
#if PLUS_FITQ_SWITCHES >= 7
void fitqd_set_a8d(bool on) { g_fitqd_model.a8d = on; }  // (P1440)
void fitqd_set_a8p(bool on) { g_fitqd_model.a8p = on; }  // (P1441)
void fitqd_set_tune(bool on) { g_fitqd_model.tune = on; }  // (P900's kFitqA8 rows)
void fitqd_tune_force(int fam, int v) { tune::g_force[fam] = v; }  // (tools/tune.py: −2 the rule, ≥ 0 a pick, −1 off)
#endif
#if PLUS_FITQ_SWITCHES >= 8
void fitqd_set_pf8(bool m, bool s) { g_fitqd_model.pf8m = m, g_fitqd_model.pf8s = s; }  // (P1427)
#endif
#if PLUS_FITQ_SWITCHES >= 11
void fitqd_set_pf_grp(bool grp9, bool g16, int pf_res) {  // (P4981's grp9, P1443, P4798's pf_res)
  g_fitqd_model.grp9 = grp9, g_fitqd_model.g16 = g16, g_fitqd_model.pf_res = pf_res;
}
void fitqd_set_dc_rows(int rows, int min_in) { g_fitqd_model.dc_min_rows = rows, g_fitqd_model.dc_min_in = min_in; }
#endif
#if PLUS_FITQ_SWITCHES >= 12
void fitqd_set_ch1(bool ch1, bool q256) { g_fitqd_model.ch1 = ch1, g_fitqd_model.q256 = q256; }  // (P1444)
#endif

// test_fitqd_dec.py --ws: the bytes of a call read as plain sequential streams (a warp a contiguous 16 KB run, 8 16-byte
// loads a lane in flight, L1 bypassed) — the stream ceiling of a linear's bytes without FITQ's tile order
namespace {
__global__ void __launch_bounds__(256, 3) probe_seq_k(const uint4* p, long n16, int* sink) {
  const int lane = threadIdx.x & 31;
  const long w = long(blockIdx.x) * 8 + (threadIdx.x >> 5), b = w * 1024;  // 1024 uint4 = 16 KB a warp
  uint32_t acc = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < 1024; i0 += 256) {
    uint4 v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const long at = b + i0 + j * 32 + lane;
      if (at < n16) asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w) : "l"(p + at));
      else v[j] = make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) acc ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
  }
  if (acc == 0x9e3779b9u) atomicAdd(sink, 1);
}
}  // namespace
// test_fitqd_dec.py --pat: a linear's [in/16][out/16][W] stream read in pieces — CTA b: column piece b % npc (pb bytes of
// each k row) over k rows (b / npc) · kpc … + kpc; tma 0: 8 warps, a warp's (row, 512-byte chunk) items 8 in flight by
// 16-byte loads (L1 bypassed); tma 1: thread 0 brings each row's piece by one bulk copy (.shared::cta) into a ring of nst
// slots on mbarriers (the stream alone, nothing read back) — which piece / order the DRAM streams at the bytes floor
__global__ void __launch_bounds__(256, 3) probe_pat_k(const uint8_t* base, long kb, int KT, int pb, int npc, int kpc,
                                                      int* sink) {
  const int b = blockIdx.x, p = b % npc, k0 = (b / npc) * kpc, k1 = min(KT, k0 + kpc);
  const long po = long(p) * pb;
  const int len = int(min(long(pb), kb - po)), nch = (len + 511) / 512;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rows = max(0, (k1 - k0 - warp + 7) / 8), items = rows * nch;
  uint32_t acc = 0;
  for (int i0 = 0; i0 < items; i0 += 8) {
    uint4 v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int it = i0 + j, r = k0 + warp + 8 * (it / nch), c = it % nch, off = c * 512 + lane * 16;
      v[j] = make_uint4(0u, 0u, 0u, 0u);
      if (it < items && off < len)
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w) : "l"(base + long(r) * kb + po + off));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) acc ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
  }
  if (acc == 0x9e3779b9u) atomicAdd(sink, 1);
}
__global__ void __launch_bounds__(32, 8) probe_pat_tma_k(const uint8_t* base, long kb, int KT, int pb, int npc, int kpc,
                                                          int nst, int* sink) {
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + size_t(nst) * pb);
  const int b = blockIdx.x, p = b % npc, k0 = (b / npc) * kpc, k1 = min(KT, k0 + kpc);
  const long po = long(p) * pb;
  const uint32_t len = uint32_t(min(long(pb), kb - po));
  if (threadIdx.x != 0) return;
  for (int i = 0; i < nst; ++i) latent::mb_init(bar + i, 1);
  latent::mb_fence_init();
  for (int r = k0; r < k1; ++r) {
    const int i = r - k0, st = i % nst;
    if (i >= nst) latent::mb_wait(bar + st, uint32_t((i / nst) - 1) & 1u);
    latent::mb_expect(bar + st, len);
    fdk::dws::bulk(sm + size_t(st) * pb, base + long(r) * kb + po, len, bar + st);
  }
  for (int r = max(k0, k1 - nst); r < k1; ++r) {
    const int i = r - k0;
    latent::mb_wait(bar + i % nst, uint32_t(i / nst) & 1u);
  }
  if (reinterpret_cast<const uint32_t*>(sm)[0] == 0x9e3779b9u) atomicAdd(sink, 1);
}
double fitqd_probe_pat(const std::vector<const void*>& ptrs, long kb, int KT, int pb, int kpc, int tma, int iters,
                       cudaStream_t s) {
  int* sink = nullptr;
  CUDA_CHECK(cudaMalloc(&sink, 4));
  const int G = int(ptrs.size()), npc = int((kb + pb - 1) / pb), nk = (KT + kpc - 1) / kpc;
  const int nst = std::max(2, std::min(32, (40 * 1024) / pb));
  const size_t smem = size_t(nst) * pb + size_t(nst) * 8;
  if (tma) CUDA_CHECK(cudaFuncSetAttribute(probe_pat_tma_k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
  auto one = [&](int g) {
    const uint8_t* bp = static_cast<const uint8_t*>(ptrs[g]);
    if (tma) probe_pat_tma_k<<<npc * nk, 32, smem, s>>>(bp, kb, KT, pb, npc, kpc, nst, sink);
    else probe_pat_k<<<npc * nk, 256, 0, s>>>(bp, kb, KT, pb, npc, kpc, sink);
  };
  for (int i = 0; i < 2 * G; ++i) one(i % G);
  CUDA_CHECK(cudaGetLastError());
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, s);
  for (int i = 0; i < iters; ++i) one(i % G);
  cudaEventRecord(b, s);
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  CUDA_CHECK(cudaFree(sink));
  return double(ms) / iters;
}
double fitqd_probe_seq(const std::vector<const void*>& ptrs, const std::vector<long>& bytes, int iters,
                       cudaStream_t s) {
  int* sink = nullptr;
  CUDA_CHECK(cudaMalloc(&sink, 4));
  const int G = int(ptrs.size());
  auto one = [&](int g) {
    const long n16 = bytes[g] / 16;
    probe_seq_k<<<unsigned((n16 + 8 * 1024 - 1) / (8 * 1024)), 256, 0, s>>>(static_cast<const uint4*>(ptrs[g]), n16, sink);
  };
  for (int i = 0; i < 2 * G; ++i) one(i % G);
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, s);
  for (int i = 0; i < iters; ++i) one(i % G);
  cudaEventRecord(b, s);
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  CUDA_CHECK(cudaFree(sink));
  return double(ms) / iters;
}
#endif  // PLUS_FITQ_SWITCHES
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 3
// test_fitqd.py --glu: P1412's reference — Muse Glimmer's glue swiglu_f32 (models/muse-glimmer-1.5 kernels/glue
// glue.cu swiglu_f32_k), its kernel and launch copied as they are, on fitq_linear_n's fp32 gate / up halves
namespace {
__global__ void swiglu_ref_k(const float* __restrict__ g, const float* __restrict__ u, size_t n, bf16* __restrict__ o) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const float x = g[i];
    o[i] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(x, __fadd_rn(1.0f, expf(-x))), u[i]));
  }
}
}  // namespace
void fitqd_swiglu(const float* g, const float* u, size_t n, bf16* out, cudaStream_t s) {
  if (!n) return;
  const size_t blocks = std::min<size_t>((n + 255) / 256, 65535);
  swiglu_ref_k<<<unsigned(blocks), 256, 0, s>>>(g, u, n, out);
  CUDA_CHECK(cudaGetLastError());
}
#endif
#if defined(PLUS_FITQ_SWITCHES) && PLUS_FITQ_SWITCHES >= 4
// test_fitqd.py --relu2c: P1413's reference — Mistral 5 Flash's glue relu2c (models/mistral-5-flash kernels/glue glue.cu
// relu2c_v / k_relu2c, = kernels/gemm/gemm_fmt.cuh relu2c), its kernel and launch copied as they are (out of place)
namespace {
__device__ __forceinline__ float relu2c_v(float h, float c, float ci) {
  const float cl = __fmul_rn(c, tanhf(__fmul_rn(h, ci)));
  const float r = cl != cl ? cl : fmaxf(cl, 0.f);
  return __fmul_rn(r, r);
}
__global__ void __launch_bounds__(256) relu2c_ref_k(const bf16* x, long ldx, bf16* y, long ldy, int n8, float c,
                                                     float ci) {
  const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(blockIdx.x) * ldx);
  uint4* yr = reinterpret_cast<uint4*>(y + size_t(blockIdx.x) * ldy);
  for (int v = threadIdx.x; v < n8; v += blockDim.x) {
    uint4 u = xr[v];
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f = __bfloat1622float2(p[k]);
      p[k] = __floats2bfloat162_rn(relu2c_v(f.x, c, ci), relu2c_v(f.y, c, ci));
    }
    yr[v] = u;
  }
}
}  // namespace
void fitqd_relu2c(const bf16* x, int M, int n, bf16* y, float c, cudaStream_t s) {
  if (M <= 0) return;
  relu2c_ref_k<<<M, 256, 0, s>>>(x, n, y, n, n / 8, c, float(1.0 / double(c)));
  CUDA_CHECK(cudaGetLastError());
}
#endif
}  // namespace PLUS_NS
