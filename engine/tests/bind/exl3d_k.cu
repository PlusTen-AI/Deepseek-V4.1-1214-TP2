// exl3d_k.cu — the EXL3 dense linear library (src/kernels/exl3, exl3_dense.h) built for its tests (test_exl3d.py,
// lib_check.py family exl3d), in any engine's tree: the model's switches settable from the test (exl3d_set_model).
#include <vector>

#include "kernels/exl3/exl3_impl.cuh"

namespace PLUS_NS {
Exl3Model g_exl3d_test_model;
Exl3Model exl3_model() { return g_exl3d_test_model; }
void exl3d_set_model(const Exl3Model& m) { g_exl3d_test_model = m; }

// ---- tests (test_exl3d.py --dsv41-pf): the prefill kinds' parts alone — nothing of the library calls these ----------
// the GEMM of a prefill-kind call on a given xh [M, in] fp16 (no rotation, one ordinary launch): which 0 P1304's,
// 1 P1314's, 2 P1308's (its CTA rows by its rule); f32: fp32 out, else bf16; y [M, out]
template <int K>
void exl3d_gemm_k(const Exl3Lin& w, int which, const half* xh, int M, void* y, bool f32, cudaStream_t st) {
  const int S = exl3_split(w.in, w.out);
  tiled::TArgs a{xh, reinterpret_cast<const uint32_t*>(w.trellis), w.svh, y, M, w.in, w.out, w.in / 16 / S, 0, 0};
  a.ldy = w.out;
  strides(w, a.ks, a.bs);
  if (which == 0) {
    pf::init();
    if (f32) pf::gemm<K, kF32, false>(a, S, st);
    else pf::gemm<K, kBF16, false>(a, S, st);
  } else if (which == 1) {
    pf3::init();
    if (f32) pf3::gemm<K, kF32, false>(a, S, st);
    else pf3::gemm<K, kBF16, false>(a, S, st);
  } else {
    pf2::init();
    a.Tg = w.in / 16;
    const bool r64 = pf2::rows_cta(M, w.out) == 64;
    if (f32) r64 ? pf2::gemm<K, kF32, 64, false>(a, st) : pf2::gemm<K, kF32, 128, false>(a, st);
    else r64 ? pf2::gemm<K, kBF16, 64, false>(a, st) : pf2::gemm<K, kBF16, 128, false>(a, st);
  }
}
void exl3d_gemm_only(const Exl3Lin& w, int which, const half* xh, int M, void* y, bool f32, cudaStream_t st) {
  if (w.bits == 4) exl3d_gemm_k<4>(w, which, xh, M, y, f32, st);
  else if (w.bits == 5) exl3d_gemm_k<5>(w, which, xh, M, y, f32, st);
  else if (w.bits == 6) exl3d_gemm_k<6>(w, which, xh, M, y, f32, st);
  else qlog::fail("exl3d", "gemm_only: bits %d", w.bits);
}
// the prefill kinds' input rotation alone (P1304's rot_kernel as a call's first slab: x bf16 [M, in] → xh)
void exl3d_rot_only(const Exl3Lin& w, const bf16* x, int M, int ldx, half* xh, cudaStream_t st) {
  pf::rot_kernel<bf16><<<dim3(cdiv(w.in / 128, 4), M), 128, 0, st>>>(x, ldx, w.suh, xh, w.in);
  CUDA_CHECK(cudaGetLastError());
}
#ifdef PLUS_EXL3_PFA
// P1321's rotation alone (its grid as beside P1304, the counters zeroed first): x bf16 [M, in] (row stride ldx) → xh,
// cnt [cdiv(M, 64)]
void exl3d_rot_ahead(const Exl3Lin& w, const bf16* x, int M, int ldx, half* xh, int* cnt, cudaStream_t st) {
  pfa::rotate<pfa::kStages1304>(w, x, M, ldx, xh, cnt, st);
}
#endif
// a prefill GEMM kernel's resources at K 4, bf16 out, S > 1 chain-end folds (which as exl3d_gemm_only; 3 rot_kernel;
// P1321: 4 / 6 its rotation beside P1304 / P1308, 5 / 7 the ready-mode P1304 / P1308):
// {registers a thread, dynamic shared memory, CTAs an SM, threads, static shared memory}
std::vector<int> exl3d_kinfo(int which) {
  cudaFuncAttributes fa{};
  int smem = 0, nb = 0, th = 0;
  auto get = [&](const void* f, int s, int t) {
    CUDA_CHECK(cudaFuncGetAttributes(&fa, f));
    smem = s, th = t;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, t, s));
  };
  if (which == 0) pf::init(), get(reinterpret_cast<const void*>(pf::kernel<4, kBF16, true, false, true>), pf::Lay<4>::SMEM, pf::NTH);
  else if (which == 1) pf3::init(), get(reinterpret_cast<const void*>(pf3::kernel<4, kBF16, true, false, true>), pf3::Lay<4>::SMEM, pf3::NTH);
  else if (which == 2) pf2::init(), get(reinterpret_cast<const void*>(pf2::kernel<4, kBF16, 128, true>), pf2::Lay<4, 128>::SMEM, pf2::NTH);
#ifdef PLUS_EXL3_PFA
  // P1321: its rotation kernel (as beside P1304 / P1308), the ready-mode GEMMs (K 4, bf16 out, folds at chunk ends)
  else if (which == 4) get(reinterpret_cast<const void*>(pfa::rot_kernel<pfa::kStages1304>), 0, 128);
  else if (which == 6) get(reinterpret_cast<const void*>(pfa::rot_kernel<pfa::kStages1308>), 0, 128);
  else if (which == 5) pf::init(), get(reinterpret_cast<const void*>(pf::kernel<4, kBF16, true, false, true, true>), pf::Lay<4>::SMEM, pf::NTH);
  else if (which == 7) pf2::init(), get(reinterpret_cast<const void*>(pf2::kernel<4, kBF16, 128, true, true>), pf2::Lay<4, 128>::SMEM, pf2::NTH);
#endif
#ifdef PLUS_EXL3_PF2A
  // P1403: P1308's BM 64 ready mode, the members' grids (P1308 BM 128 / 64, P1304 folds at chunk ends), its rotation
  else if (which == 8) pf2::init(), get(reinterpret_cast<const void*>(pf2::kernel<4, kBF16, 64, true, true>), pf2::Lay<4, 64>::SMEM, pf2::NTH);
  else if (which == 9) pf2::init(), get(reinterpret_cast<const void*>(pf2::kernel_n<4, kBF16, 128, true>), pf2::Lay<4, 128>::SMEM, pf2::NTH);
  else if (which == 10) pf2::init(), get(reinterpret_cast<const void*>(pf2::kernel_n<4, kBF16, 64, true>), pf2::Lay<4, 64>::SMEM, pf2::NTH);
  else if (which == 11) pf::init(), get(reinterpret_cast<const void*>(pf::kernel_n<4, kBF16, true, false, true>), pf::Lay<4>::SMEM, pf::NTH);
  else if (which == 12) get(reinterpret_cast<const void*>(pfn::rot_kernel<pfa::kStages1308>), 0, 128);
#endif
  else get(reinterpret_cast<const void*>(pf::rot_kernel<bf16>), 0, 128);
  return {fa.numRegs, smem, nb, th, int(fa.sharedSizeBytes)};
}
}  // namespace PLUS_NS
