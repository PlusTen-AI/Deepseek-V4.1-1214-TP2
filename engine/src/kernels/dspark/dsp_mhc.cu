// dsp_mhc.cu — the drafter's mHC boundaries (dspark.h): common kernels/mhc/mhc_lib.cuh with the model's MhcPolicy
// (kernels/mhc/mhc.h: hidden 5120, kPrePrev, kNormRounded), the decode-kind schedule (chunk_rows, one row
// block, early rows) at every draft call. The same calls as the main layers' decode boundaries (MODE 2 at stage 0's
// attention, MODE 3 after, tail at the head; P2417 mhc_fn_cpa's form as theirs) — the model's kernels/mhc/mhc.cu may
// take these over (one TU with the library); the workspace is the library's one (reserve: the largest rows of any
// caller).
#include "kernels/dspark/dspark.h"
#include "kernels/mhc/mhc.h"
#include "kernels/mhc/mhc_lib.cuh"
#include "model/patches.h"

namespace PLUS_NS {

using DspP = MhcPolicy;

DspMixer dsp_mhc_upload(const float* fn, const float* base, const float* scale, const uint16_t* nw, bool broadcast) {
  const auto m = mhclib::upload<DspP>([fn](int n, int q) { return fn[size_t(n) * kHcDim + q]; }, base, scale, nw, broadcast);
  return DspMixer{m.fnq, m.fnb, m.sb, m.nw};
}

void dsp_mhc_free(DspMixer& m) {
  for (void* p : {m.fnq, static_cast<void*>(m.fnb), static_cast<void*>(m.sb), static_cast<void*>(m.nw)})
    if (p) cudaFree(p);
  m = DspMixer{};
}

void dsp_mhc_reserve(int rows) { mhclib::reserve<DspP>(rows); }

void dsp_mhc_first(const DspMixer& x, const bf16* emb, bf16* R, int M, float* post, float* comb, bf16* inp, float* pre,
                   cudaStream_t s) {
  if (!x.fnb) qlog::fail("dspark", "stage 0's attention mixer without its broadcast fn (dsp_mhc_upload broadcast)");
  const auto a = mhclib::make_args<DspP>(x.fnb, x.sb, x.nw, emb, R, 0, M, post, comb, inp, nullptr, pre);
  mhclib::chunk_rows<DspP, 2>(a, mhclib::kDecRB, true, s, patch::on(patch::mhc_fn_cpa));
}

void dsp_mhc_mid(const DspMixer& x, const bf16* in, bf16* R, int M, float* post, float* comb, bf16* inp, float* pre,
                 cudaStream_t s) {
  const auto a = mhclib::make_args<DspP>(x.fnq, x.sb, x.nw, in, R, 0, M, post, comb, inp, pre, pre);
  mhclib::chunk_rows<DspP, 3>(a, mhclib::kDecRB, true, s, patch::on(patch::mhc_fn_cpa));
}

void dsp_mhc_tail(bf16* R, const bf16* in, const float* post, const float* comb, const float* pre, const bf16* nw,
                  bf16* inp, bf16* ol, int M, cudaStream_t s) {
  mhclib::tail<DspP>(mhclib::Tail{R, in, post, comb, pre, nw, inp, ol, M}, s);
}

}  // namespace PLUS_NS
