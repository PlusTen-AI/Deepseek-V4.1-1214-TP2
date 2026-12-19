// gqa family (lib_check.py): the GQA core under Inkling-2-Small's policy shape — models/inkling-2-small/engine/src/
// kernels/attn/attn.cu InkGqa (kvh 4, 6 q heads a KV head, window 1024, ring 1088, 24 decode chunks; rows from the call:
// bf16 2 KiB, e4m3 1 KiB, the Hadamard INT4 576 B (full layers); the relative bias r · P (16 dims, distances < 1024, REL
// both ways); y = bf16((o ⊘ l) · σ(g) · σ(lse − sink)), INT4: the fold multiplies o by H; stages 3 for a decode-kind
// FP8 / INT4 tile, else 2; decode-kind: tiles 8 ahead requested into L2 — pv 4 drops them). Inkling itself stays on
// its pinned common (common-1.6.22); the shape here keeps the library's paths it runs under test.
#include "gqalib_k.cuh"

namespace gqat {
namespace {
constexpr float kLn2 = 0.69314718055994531f;
__device__ __forceinline__ float lse_sig(float m2, float L, float sink) {
  const float lse = __fmul_rn(__fadd_rn(m2, log2f(L)), kLn2);
  return sigm(__fadd_rn(lse, -sink));
}
struct InkP {
  using Args = gqat::Args;
  static constexpr int kG = 6, kKvH = 4, kTile = 64, kMaxCh = 24;
  static constexpr int kWindow = 1024, kRing = 1088;
  static constexpr bool kLocalBf16 = false, kRel = true;
  static constexpr int kDRel = 16, kRelExtent = 1024, kDecPf = 8;
  static constexpr int stages(int KF, bool PF) { return KF != Q::kFmtBf16 && !PF ? 3 : 2; }
  template <int KF>
  static __device__ __forceinline__ int row_bytes(const Args& A) { return A.kv.rb; }
  static __device__ __forceinline__ void pf_out(const Args& A, float O[16][4], float m, float l, int hr, int srow, int qh,
                                                int t4) {
    const float ss = lse_sig(m, l, __bfloat162float(A.sk[srow * A.lds + qh]));
    const bf16* gp = A.g + srow * A.ldg + qh * 128;
    bf16* yp = A.y + srow * A.ldy + qh * 128;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int d = 8 * dt + 2 * t4;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(gp + d);
      const float y0 = __fmul_rn(__fmul_rn(__fdiv_rn(O[dt][2 * hr], l), sigm(gk::bf16_lo(gv))), ss);
      const float y1 = __fmul_rn(__fmul_rn(__fdiv_rn(O[dt][2 * hr + 1], l), sigm(gk::bf16_hi(gv))), ss);
      *reinterpret_cast<uint32_t*>(yp + d) = gk::pack_bf16x2(y0, y1);
    }
  }
  struct FoldIn {
    float gv[4], skv;
  };
  static __device__ __forceinline__ void fold_prefetch(const Args& A, int r, int qh, int lane) {
    const bf16* gp = A.g + r * A.ldg + qh * 128;
    if (lane < 2) Q::l2pf(gp + lane * 64);
    if (lane == 2) Q::l2pf(A.sk + r * A.lds + qh);
  }
  static __device__ __forceinline__ void fold_load(const Args& A, int r, int qh, int lane, FoldIn& in) {
    Q::ld4(A.g + r * A.ldg + qh * 128 + lane * 4, in.gv);
    in.skv = __bfloat162float(A.sk[r * A.lds + qh]);
  }
  static __device__ __forceinline__ void fold_out(const Args& A, int r, int qh, int lane, float o[4], float M2, float L,
                                                  const FoldIn& in) {
    if (A.kf == Q::kFmtInt4) Q::had_lane(o, lane);
    const float ss = lse_sig(M2, L, in.skv);
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(__fmul_rn(__fdiv_rn(o[i], L), sigm(in.gv[i])), ss);
    *reinterpret_cast<uint2*>(A.y + r * A.ldy + qh * 128 + lane * 4) =
        make_uint2(gk::pack_bf16x2(y[0], y[1]), gk::pack_bf16x2(y[2], y[3]));
  }
};
template <int KF>
void ink_kf(const Args& a, int kind, int nw, bool pdl, bool rel, bool pre, int grid, cudaStream_t s) {
  rel ? run_kf<InkP, KF, true, false>(a, kind, nw, pdl, pre, grid, s)
      : run_kf<InkP, KF, false, false>(a, kind, nw, pdl, pre, grid, s);
}
}  // namespace

void run_ink(const Args& a, int kind, int kf, int nw, bool pdl, bool rel, bool pre, int grid, cudaStream_t s) {
  if (kf == Q::kFmtInt4) ink_kf<Q::kFmtInt4>(a, kind, nw, pdl, rel, pre, grid, s);
  else if (kf == Q::kFmtFp8) ink_kf<Q::kFmtFp8>(a, kind, nw, pdl, rel, pre, grid, s);
  else ink_kf<Q::kFmtBf16>(a, kind, nw, pdl, rel, pre, grid, s);
}
}  // namespace gqat
