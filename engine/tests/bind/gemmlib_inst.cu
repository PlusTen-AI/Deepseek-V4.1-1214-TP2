// gemmlib_inst.cu — the format GEMM library (src/kernels/gemm, gemm.h) built for its unit test (test_gemmlib.py): every
// format (PLUS_GEMM_E8, PLUS_GEMM_NV4 with its test forms, PLUS_GEMM_PFMX4, PLUS_GEMM_PFMXW — a base library without them ignores the
// macros), the ActMxBc rule (PLUS_GEMM_MXBC; on through set_mx), the model's switches settable from the test
// (g_test_model), in any engine's tree.
#define PLUS_GEMM_E8 1
#define PLUS_GEMM_MXBC 1
#define PLUS_GEMM_NV4 1
#define PLUS_GEMM_NV4_TEST_FORMS 1  // (P2920's other forms and its timing knockouts: test_gemmlib --nv4 n8)
#define PLUS_GEMM_PFMX4 1  // (the mxfp8_a8 prefill form 6, P2941: test_gemmlib --mx8pf)
#define PLUS_GEMM_PFMX4_TEST_FORMS 1  // (and its timing knockouts 16 / 26 / 46)
#define PLUS_GEMM_PFMXW 1  // (the mxfp8_a8 prefill forms 7 / 17, P1065: test_gemmlib --mx8pf p3 / p4)
#define PLUS_GEMM_E8WS_TEST_FORMS 1  // (P1030's timing knockouts: test_gemmlib --e8ws)
#include "kernels/gemm/gemm_impl.cuh"

namespace PLUS_NS {
GemmModel g_test_model;
GemmModel gemm_model() { return g_test_model; }
#ifdef PLUS_GEMM_API_E8WS
void gemm_test_e8ws_gm(int gm, int all) { ge8::ws2::g_gm = gm, ge8::ws2::g_all = all; }
#endif

#ifdef PLUS_GEMM_API_NV4PF2
// test (test_gemmlib --nv4 n8): the m16n8k64 kind::mxf4nvf4 MMA rate on registers — mode 4: scale_vec::4X ue4m3
// (kGemmNv4A4's instruction, fmt_nvfp4_a4.cuh mma), mode 2: scale_vec::2X ue8m0 (the form of the 412.6 TFLOPS in
// ERNIE P2105, p091_select_pf.cuh mma_k64) — 16 independent chains a warp, 2 CTAs × 4 warps an SM; TFLOPS
namespace {
template <int MODE>
__global__ void __launch_bounds__(128, 2) k_mma_peak(float* out, int iters, uint32_t seed) {
  const uint32_t l = threadIdx.x & 31;
  const uint4 A = make_uint4(seed ^ (l * 0x9E3779B9u), seed + 3u * l, (seed * 5u) ^ l, seed * 7u + l);
  const uint32_t b0 = seed ^ (l * 0x85EBCA6Bu), b1 = b0 * 13u + 1u;
  const uint32_t sa = MODE == 4 ? 0x30303030u : 0x7F7F7F7Fu, sb = sa;
  float acc[16][4];
#pragma unroll
  for (int j = 0; j < 16; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  for (int i = 0; i < iters; i++) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
      if constexpr (MODE == 4) {
        expert::nvfp4a4::mma(acc[j], A, b0, b1, sa, sb);
      } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%12, 0};\n"
            : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
            : "r"(A.x), "r"(A.y), "r"(A.z), "r"(A.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(0));
      }
    }
  }
  float v = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) v += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = v;
}
}  // namespace
double gemm_test_mma_peak(int mode, int iters) {
  int dev = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const int grid = 2 * sms;
  float* out = nullptr;
  CUDA_CHECK(cudaMalloc(&out, sizeof(float) * grid * 128));
  auto run = [&](int it) {
    if (mode == 4) k_mma_peak<4><<<grid, 128>>>(out, it, 0x1234567u);
    else k_mma_peak<2><<<grid, 128>>>(out, it, 0x1234567u);
  };
  run(iters / 10);
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0));
  run(iters);
  CUDA_CHECK(cudaEventRecord(e1));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  CUDA_CHECK(cudaFree(out));
  return 2.0 * 16 * 8 * 64 * 16.0 * double(iters) * grid * 4 / (ms * 1e-3) / 1e12;
}
#endif
}  // namespace PLUS_NS
