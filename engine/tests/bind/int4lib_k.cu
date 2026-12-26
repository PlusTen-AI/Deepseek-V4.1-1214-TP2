// int4lib_k.cu — the INT4 g128 W4A8 library's calls for tests/bind/int4lib.cpp: the expert format policy
// (kernels/expert/fmt_int4_a8.cuh) at Hy4.1-flash's TP2 rank shape (latent 1536, intermediate 768 a rank, 512 experts),
// its dense form (kernels/gemm/gemm_i4.cuh) and the UE8M0 load re-rounding (kernels/gemm/gemm_e8rq.h).
#include "kernels/expert/fmt_int4_a8.cuh"
#include "kernels/gemm/gemm_e8rq.h"
#include "kernels/gemm/gemm_i4.cuh"

#include <vector>

namespace PLUS_NS {
namespace x4 = expert::int4a8;
using P41 = x4::Pairs<1536, 768>;  // MODEL: Hy4.1-flash routed experts on a TP2 rank (H latent, I = 1536 / 2)

int i4t_shape(int what) {
  switch (what) {
    case 0: return P41::kH;
    case 1: return P41::kI;
    case 2: return int(P41::kExpertBytes);
    case 3: return int(P41::kUpBytes);
    case 4: return int(P41::kDnBytes);
    case 5: return x4::pf::kSmem;
  }
  return -1;
}
// E experts' checkpoint bytes (row-major, this rank's slices): gate / up codes [E][I][H/2], scales [E][I][H/128] (bf16
// bits); down codes [E][H][I/2], scales [E][H][I/128] → dst [E][kExpertBytes]
void i4t_pack_experts(int E, const uint8_t* gw, const uint16_t* gs, const uint8_t* uw, const uint16_t* us,
                      const uint8_t* dw, const uint16_t* ds, uint8_t* dst, cudaStream_t s) {
  constexpr int H = P41::kH, I = P41::kI;
  for (int e = 0; e < E; e++) {
    x4::Src g{gw + size_t(e) * I * (H / 2), gs + size_t(e) * I * (H / 128), H / 2, H / 128};
    x4::Src u{uw + size_t(e) * I * (H / 2), us + size_t(e) * I * (H / 128), H / 2, H / 128};
    x4::Src d{dw + size_t(e) * H * (I / 2), ds + size_t(e) * H * (I / 128), I / 2, I / 128};
    x4::pack_expert<P41>(g, u, d, dst + size_t(e) * P41::kExpertBytes, s);
  }
}
void i4t_act(const void* x, bool f32, int ldx, int M, int K, uint8_t* q, int ldq, float* sc, cudaStream_t s) {
  if (f32) x4::act_tok(static_cast<const float*>(x), ldx, M, K, q, ldq, sc, s);
  else x4::act_tok(static_cast<const bf16*>(x), ldx, M, K, q, ldq, sc, s);
}
__global__ void k_rcp(const float* x, float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x4::rcp_approx_ftz(x[i]);
}
void i4t_rcp(const float* x, float* y, int n, cudaStream_t s) {
  if (n > 0) k_rcp<<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
}
void i4t_dec(bool gu, const uint8_t* experts, const int* e, const int* off, const int* cnt, const int* prow, int nslots,
             const uint8_t* xq, const float* xs, int ldx, bf16* y, int ldy, cudaStream_t s) {
  if (nslots <= 0) return;
  x4::Plan pl{e, off, cnt, prow};
  x4::ActRows x{xq, xs, ldx};
  if (gu) x4::k_dec<P41, true><<<dim3(P41::kUpPairs / 4, nslots), 128, 0, s>>>(experts, pl, x, y, ldy);
  else x4::k_dec<P41, false><<<dim3(P41::kDnPairs / 4, nslots), 128, 0, s>>>(experts, pl, x, y, ldy);
}
void i4t_pf(bool gu, const uint8_t* experts, const int* e, const int* off, const int* cnt, const int* prow,
            const int* tslot, const int* tp0, int ntiles, const uint8_t* xq, const float* xs, int ldx, bf16* y, int ldy,
            cudaStream_t s) {
  if (ntiles <= 0) return;
  x4::Plan pl{e, off, cnt, prow};
  x4::pf::Tiles tl{tslot, tp0};
  x4::ActRows x{xq, xs, ldx};
  if (gu) {
    auto k = x4::pf::k_pf<P41, true>;
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, x4::pf::kSmem));
    k<<<dim3(2 * P41::kI / x4::pf::kRows, ntiles), 256, x4::pf::kSmem, s>>>(experts, pl, tl, x, y, ldy);
  } else {
    auto k = x4::pf::k_pf<P41, false>;
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, x4::pf::kSmem));
    k<<<dim3(P41::kH / x4::pf::kRows, ntiles), 256, x4::pf::kSmem, s>>>(experts, pl, tl, x, y, ldy);
  }
}
void i4t_ref(const uint8_t* aq, const float* as, int R, const uint8_t* w, const uint16_t* sc, int N, int K, float* y,
             cudaStream_t s) {
  if (R > 0) x4::k_ref<<<dim3(N / 16, (R + 7) / 8), 32, 0, s>>>(aq, as, R, w, sc, N, K, y);
}
// dense form (the linears kept here, by handle)
static std::vector<gk::i4::Lin> g_dense;
int i4t_dense_make(const uint8_t* w, const uint16_t* sc, int n, int k, cudaStream_t s) {
  x4::Src m{w, sc, k / 2, k / 128};
  g_dense.push_back(gk::i4::make(m, n, k, s));
  return int(g_dense.size()) - 1;
}
void i4t_dense_free(int h) { gk::i4::free(g_dense.at(h)); }
void i4t_dense_gemm(int kind, int h, const uint8_t* xq, const float* xs, int ldx, int M, void* y, int ldy, int epi,
                    cudaStream_t s) {
  gk::i4::gemm(kind, g_dense.at(h), x4::ActRows{xq, xs, ldx}, M, y, ldy, epi, s);
}
// UE8M0 load re-rounding (host)
void i4t_e8rq(const uint8_t* w, const float* sc, int n, int k, uint8_t* q, float* so) {
  gk::e8rq::requant(w, sc, n, k, q, so);
}
}  // namespace PLUS_NS
