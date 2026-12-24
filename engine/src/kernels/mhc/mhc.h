// mhc.h — DeepSeek-V4.1's mHC boundaries (docs/model.md "Block", official model.py 950-996, 1162-1166, 1271-1272) on
// the common mHC library (kernels/mhc/mhc_lib.cuh, K2: kHidden 5120, kPrePrev, kNormRounded) under the policy below;
// this file: the policy, the weight upload and the dispatch by step kind (mhc.cu). Residual R [M][4][5120] bf16 (both
// ranks the same: replicated), post / comb / pre fp32 [M][4] / [M][16] / [M][4], inp bf16 [M][5120] (the next
// sublayer's normed input). Every schedule is the library base's bits (engine/tests/test_mhc.py, lib_check mhc).
//
// The calls of one forward (model.cc; the official lines):
//   layer 0 attention   mhc_first:    MODE 2 — e (the embedding rows) → R = [e, e, e, e], post / comb / pre, inp =
//                                     attn_norm(e) (the collapse with the identity pre: model.py make_identity_pre_mix)
//   L FFN               mhc_boundary: MODE 3 — out = the attention output (after its all-reduce): R ← post(R, out),
//                                     the FFN mixer's post / comb / pre_out, inp = ffn_norm(Σ pre_in · R') with pre_in =
//                                     this layer's ATTENTION pre (kPrePrev: the previous mixer's)
//   L + 1 attention     mhc_boundary: MODE 3 — out = the MoE output (after its all-reduce), pre_in = L's FFN pre
//   Engram (1, 14)      mhc_post (post alone, layer L − 1's FFN) → the Engram gate changes R → mhc_stored (MODE 0: the
//                                     attention mixer of L on the stored R, pre_in = L − 1's FFN pre)
//   DSpark taps 37…39   mhc_mean: bf16(((R0 + R1) + R2) + R3 · 1/4) of the block's input R (model.py 1268-1269)
//   end                 mhc_last: post of layer 39's FFN, the collapse with its pre, norm.weight → inp (the head's rows)
// pre_in = pre_out may be one buffer (a row's pre is read before it is written). r0: the call's first absolute row
// (the library's workspace rows: calls on disjoint rows may run concurrently).
#pragma once
#include <string>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/mhc/mhc_policy.h"

namespace PLUS_NS {

// the library's policy (the same values as the dsv41 policy of tests/bind/mhcfam_k.cu — change both together)
struct MhcPolicy {
  static constexpr int kHidden = 5120;
  static constexpr bool kFnF32 = true;  // hc_*_fn F32 [24, 20480] as stored (bf16-exact? check once, then kFnF32 false)
  static constexpr mhclib::Factor kFactor = mhclib::Factor::rsqrt_eps;  // rsqrt(mean x² + norm_eps)
  static constexpr float kFactorEps = 1e-20f, kHcEps = 1e-6f, kNormEps = 1e-20f, kPostMult = 2.0f;
  static constexpr int kSinkhorn = 20;
  static constexpr mhclib::Col kCol = mhclib::Col::mul0;
  static constexpr bool kEmbedFromR = false;  // MODE 2 reads e from `in`, writes R = [e, e, e, e]
  static constexpr bool kPrePrev = true;
  static constexpr bool kNormRounded = true;
};
// P4742 mhc_y32: the prompt chunks' MODE 3 boundary reading the fp32 all-reduced sum itself (mhc_lib kInF32: each value
// rounded to bf16 as loaded — the bits of y = bf16(sum)), so no y is written before it
struct MhcPolicy32 : MhcPolicy {
  static constexpr bool kInF32 = true;
};

// one mixer (a sublayer boundary): the library's Mixer — fnq [5120 h][24][4 j] fp32, fnb (layer 0's / a drafter's first
// attention mixer only), sb [27] (base, scale), nw [5120] (the norm of the sublayer after the boundary)
struct MhcW {
  void* fnq = nullptr;
  float* fnb = nullptr;
  float* sb = nullptr;
  bf16* nw = nullptr;
};
// prefix "layers.<L>." / "mtp.<S>." and which = "attn" | "ffn": <prefix>hc_<which>_{fn,base,scale} and the norm
// <prefix><which>_norm.weight (attn_norm / ffn_norm); broadcast: also fnb (layer 0's / a drafter's first attention)
MhcW mhc_upload(const Weights& W, const std::string& prefix, const std::string& which, bool broadcast);
void mhc_free(MhcW& m);
// the library's workspace for absolute rows [0, rows) (once at load, before any graph capture)
void mhc_reserve(int rows);

// dec: a decode-kind step (decode / verify / draft) — else a prompt chunk; it picks schedules, never bits.
// Pointers at row 0 of their buffers (r0 is applied inside), M rows from r0.
void mhc_first(const MhcW& m, const bf16* e, bf16* R, int r0, int M, float* post, float* comb, float* pre, bf16* inp,
               bool dec, cudaStream_t s);
void mhc_boundary(const MhcW& m, const bf16* out, bf16* R, int r0, int M, float* post, float* comb, float* pre,
                  bf16* inp, bool dec, cudaStream_t s);
// P4742: the same prompt-chunk boundary (pf2) with out the fp32 sum [·][5120] (MhcPolicy32) — mhc_boundary's bits on
// y = bf16(out)
void mhc_boundary32(const MhcW& m, const float* out, bf16* R, int r0, int M, float* post, float* comb, float* pre,
                    bf16* inp, cudaStream_t s);
void mhc_stored(const MhcW& m, bf16* R, int r0, int M, float* post, float* comb, float* pre, bf16* inp, bool dec,
                cudaStream_t s);
// post alone (R ← post(R, out)); pointers at the call's first row
void mhc_post(const bf16* out, bf16* R, const float* post, const float* comb, int M, cudaStream_t s);
// the last boundary: R ← post(R, out), inp = norm(Σ pre · R') with nw (norm.weight / a drafter's mtp.2.norm), ol (or
// null) = bf16(Σ pre · R') before the norm (the DSpark confidence head's input); pointers at the call's first row
void mhc_last(const bf16* out, bf16* R, const float* post, const float* comb, const float* pre, const bf16* nw,
              bf16* inp, bf16* ol, int M, cudaStream_t s);
// bf16(mean of the 4 copies) of R's rows → out [M] at row stride ldo (elements)
void mhc_mean(const bf16* R, int M, bf16* out, long ldo, cudaStream_t s);

}  // namespace PLUS_NS
