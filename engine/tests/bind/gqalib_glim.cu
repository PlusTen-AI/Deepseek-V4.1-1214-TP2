// gqa family (lib_check.py): the GQA core under Muse Glimmer's policy shape — models/muse-glimmer-1.5/engine/src/
// kernels/attn/attn.cu GlimGqa<kvh> (kvh 1 = TP2's rank, 2 = TP1; 16 q heads a KV head, window 2048, ring 2112, 24
// decode chunks; rows bf16 512·kvh B or e4m3 256·kvh B, local from the call; y = bf16((o ⊘ l) · σ(g)); stages 2
// prefill-kind, 3 decode-kind; no L2 prefetch ahead).
#include "gqalib_k.cuh"

namespace gqat {
namespace {
template <int KVH>
struct GlimP {
  using Args = gqat::Args;
  static constexpr int kG = 16, kKvH = KVH, kTile = 64, kMaxCh = 24;
  static constexpr int kWindow = 2048, kRing = 2112;
  static constexpr bool kLocalBf16 = false, kRel = false;
  static constexpr int kDRel = 0, kRelExtent = 0, kDecPf = 0;
  static constexpr int stages(int, bool PF) { return PF ? 2 : 3; }
  template <int KF>
  static __device__ __forceinline__ int row_bytes(const Args&) { return (KF == Q::kFmtBf16 ? 4 : 2) * KVH * 128; }
  static __device__ __forceinline__ void pf_out(const Args& A, float O[16][4], float m, float l, int hr, int srow, int qh,
                                                int t4) {
    const bf16* gp = A.g + srow * A.ldg + qh * 128;
    bf16* yp = A.y + srow * A.ldy + qh * 128;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int d = 8 * dt + 2 * t4;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(gp + d);
      const float y0 = __fmul_rn(__fdiv_rn(O[dt][2 * hr], l), sigm(gk::bf16_lo(gv)));
      const float y1 = __fmul_rn(__fdiv_rn(O[dt][2 * hr + 1], l), sigm(gk::bf16_hi(gv)));
      *reinterpret_cast<uint32_t*>(yp + d) = gk::pack_bf16x2(y0, y1);
    }
  }
  struct FoldIn {
    float gv[4];
  };
  static __device__ __forceinline__ void fold_prefetch(const Args& A, int r, int qh, int lane) {
    if (lane < 2) Q::l2pf(A.g + r * A.ldg + qh * 128 + lane * 64);
  }
  static __device__ __forceinline__ void fold_load(const Args& A, int r, int qh, int lane, FoldIn& in) {
    Q::ld4(A.g + r * A.ldg + qh * 128 + lane * 4, in.gv);
  }
  static __device__ __forceinline__ void fold_out(const Args& A, int r, int qh, int lane, float o[4], float, float L,
                                                  const FoldIn& in) {
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(__fdiv_rn(o[i], L), sigm(in.gv[i]));
    *reinterpret_cast<uint2*>(A.y + r * A.ldy + qh * 128 + lane * 4) =
        make_uint2(gk::pack_bf16x2(y[0], y[1]), gk::pack_bf16x2(y[2], y[3]));
  }
};
template <int KVH>
void glim_kvh(const Args& a, int kind, int kf, int nw, bool pdl, bool pre, int grid, cudaStream_t s) {
  if (kf == Q::kFmtBf16) run_kf<GlimP<KVH>, Q::kFmtBf16, false, true>(a, kind, nw, pdl, pre, grid, s);
  else run_kf<GlimP<KVH>, Q::kFmtFp8, false, true>(a, kind, nw, pdl, pre, grid, s);
}
}  // namespace

void run_glim(int kvh, const Args& a, int kind, int kf, int nw, bool pdl, bool pre, int grid, cudaStream_t s) {
  kvh == 1 ? glim_kvh<1>(a, kind, kf, nw, pdl, pre, grid, s) : glim_kvh<2>(a, kind, kf, nw, pdl, pre, grid, s);
}
}  // namespace gqat
