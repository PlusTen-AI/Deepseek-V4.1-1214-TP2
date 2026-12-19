// gqa family (lib_check.py): the GQA core under Ergo's policy shape — models/ergo/engine/src/kernels/attn/attn.cu
// ErgoGqa (kvh 2, 8 q heads a KV head, window 512, ring 576, 48 decode chunks; a sliding layer = bf16 rows (1 KiB, a
// template fact), full layers e4m3 rows (512 B); y = bf16(o ⊘ l), no gate / sink / bias; stages 2 prefill-kind, 3
// decode-kind; no L2 prefetch ahead). Ergo itself stays on its pinned common (common-1.6.22); the shape here keeps the
// library's paths it runs under test.
#include "gqalib_k.cuh"

namespace gqat {
namespace {
struct ErgoP {
  using Args = gqat::Args;
  static constexpr int kG = 8, kKvH = 2, kTile = 64, kMaxCh = 48;
  static constexpr int kWindow = 512, kRing = 576;
  static constexpr bool kLocalBf16 = true, kRel = false;
  static constexpr int kDRel = 0, kRelExtent = 0, kDecPf = 0;
  static constexpr int stages(int, bool PF) { return PF ? 2 : 3; }
  template <int KF>
  static __device__ __forceinline__ int row_bytes(const Args&) { return KF == Q::kFmtBf16 ? 1024 : 512; }
  static __device__ __forceinline__ void pf_out(const Args& A, float O[16][4], float m, float l, int hr, int srow, int qh,
                                                int t4) {
    bf16* yp = A.y + srow * A.ldy + qh * 128;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const float y0 = __fdiv_rn(O[dt][2 * hr], l), y1 = __fdiv_rn(O[dt][2 * hr + 1], l);
      *reinterpret_cast<uint32_t*>(yp + 8 * dt + 2 * t4) = gk::pack_bf16x2(y0, y1);
    }
  }
  struct FoldIn {};
  static __device__ __forceinline__ void fold_prefetch(const Args&, int, int, int) {}
  static __device__ __forceinline__ void fold_load(const Args&, int, int, int, FoldIn&) {}
  static __device__ __forceinline__ void fold_out(const Args& A, int r, int qh, int lane, float o[4], float, float L,
                                                  const FoldIn&) {
    *reinterpret_cast<uint2*>(A.y + r * A.ldy + qh * 128 + lane * 4) = make_uint2(
        gk::pack_bf16x2(__fdiv_rn(o[0], L), __fdiv_rn(o[1], L)), gk::pack_bf16x2(__fdiv_rn(o[2], L), __fdiv_rn(o[3], L)));
  }
};
}  // namespace

void run_ergo(const Args& a, int kind, int kf, int nw, bool pdl, bool pre, int grid, cudaStream_t s) {
  if (kf == Q::kFmtBf16) run_kf<ErgoP, Q::kFmtBf16, false, true>(a, kind, nw, pdl, pre, grid, s);
  else run_kf<ErgoP, Q::kFmtFp8, false, true>(a, kind, nw, pdl, pre, grid, s);
}
}  // namespace gqat
