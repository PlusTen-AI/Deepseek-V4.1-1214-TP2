// mhc.cu — DeepSeek-V4.1's mHC dispatch (contract: mhc.h) on the common library (kernels/mhc/mhc_lib.cuh) under its
// policy: decode-kind steps chunk_rows (one block of rows a chunk CTA at decode sizes), prompt chunks pf2 (MODE 3, 4
// row blocks a CTA; P4965 mhc_pf_col: pf3 NB 2, the collapse in the units — kPrePrev + kNormRounded) / chunk_rows in
// 16-row blocks (MODE 0 / 2; P4966 mhc_pf_m02: MODE 0 pf3 NB 4, MODE 2 pf2 NB 4 — the faster of the measured forms, with
// P4919's discard). Every schedule is the library base's bits; P2417
// mhc_fn_cpa picks the cp.async fn form (the same bytes). The tail and the stream mean: the library's.
#include "kernels/mhc/mhc.h"

#include <cstring>
#include <vector>

#include "core/log.h"
#include "kernels/mhc/mhc_lib.cuh"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
namespace lib = mhclib;
using P = MhcPolicy;
constexpr int kH = P::kHidden, kFnCols = 4 * P::kHidden, kMix = lib::kMix;

std::vector<float> f32(const Weights& W, const std::string& n, size_t want) {
  if (!W.has(n)) qlog::fail("mhc", "%s: not in the tensor table", n.c_str());
  auto b = W.slice(n);
  if (b.size() != want * 4) qlog::fail("mhc", "%s: %zu bytes, expected %zu fp32", n.c_str(), b.size(), want);
  std::vector<float> v(want);
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
bool cpa() { return patch::on(patch::mhc_fn_cpa); }
}  // namespace

void mhc_reserve(int rows) { lib::reserve<P>(rows); }

MhcW mhc_upload(const Weights& W, const std::string& prefix, const std::string& which, bool broadcast) {
  const std::string h = prefix + "hc_" + which + "_";
  const auto fn = f32(W, h + "fn", size_t(kMix) * kFnCols);  // [24][20480]: q = j·5120 + h (model.py x.flatten(2))
  const auto base = f32(W, h + "base", kMix), scale = f32(W, h + "scale", 3);
  const std::string nn = prefix + which + "_norm.weight";
  const auto nw = W.slice(nn);
  if (nw.size() != size_t(kH) * 2) qlog::fail("mhc", "%s: %zu bytes, expected bf16 [%d]", nn.c_str(), nw.size(), kH);
  const auto m = lib::upload<P>([&](int n, int q) { return fn[size_t(n) * kFnCols + q]; }, base.data(), scale.data(),
                                reinterpret_cast<const uint16_t*>(nw.data()), broadcast);
  return MhcW{m.fnq, m.fnb, m.sb, m.nw};
}

void mhc_free(MhcW& m) {
  cudaFree(m.fnq), cudaFree(m.fnb), cudaFree(m.sb), cudaFree(m.nw);
  m = MhcW{};
}

void mhc_first(const MhcW& m, const bf16* e, bf16* R, int r0, int M, float* post, float* comb, float* pre, bf16* inp,
               bool dec, cudaStream_t s) {
  if (M <= 0) return;
  if (!m.fnb) qlog::fail("mhc", "mhc_first: a mixer without its broadcast fn (upload with broadcast)");
  const auto a = lib::make_args<P>(m.fnb, m.sb, m.nw, e, R, r0, M, post, comb, inp, nullptr, pre);
  if (!dec && patch::on(patch::mhc_pf_m02)) lib::pf2<P, 2>(a, 4, patch::on(patch::mhc_pf_disc), s, cpa());  // P4966 (pf2)
  else lib::chunk_rows<P, 2>(a, dec ? lib::kDecRB : lib::kPfRB, true, s, cpa());
}

void mhc_boundary(const MhcW& m, const bf16* out, bf16* R, int r0, int M, float* post, float* comb, float* pre,
                  bf16* inp, bool dec, cudaStream_t s) {
  if (M <= 0) return;
  const auto a = lib::make_args<P>(m.fnq, m.sb, m.nw, out, R, r0, M, post, comb, inp, pre, pre);
  if (dec) lib::chunk_rows<P, 3>(a, lib::kDecRB, true, s, cpa());
  else if (patch::on(patch::mhc_pf_col)) lib::pf3<P, 3>(a, 2, patch::on(patch::mhc_pf_disc), s, cpa());  // P4965 (NB 2)
  else lib::pf2<P, 3>(a, 4, patch::on(patch::mhc_pf_disc), s, cpa());  // (P4919: the library's discard form)
}

void mhc_boundary32(const MhcW& m, const float* out, bf16* R, int r0, int M, float* post, float* comb, float* pre,
                    bf16* inp, cudaStream_t s) {
  if (M <= 0) return;
  const auto a = lib::make_args<MhcPolicy32>(m.fnq, m.sb, m.nw, reinterpret_cast<const bf16*>(out), R, r0, M, post, comb,
                                             inp, pre, pre);
  if (patch::on(patch::mhc_pf_col)) lib::pf3<MhcPolicy32, 3>(a, 2, patch::on(patch::mhc_pf_disc), s, cpa());  // P4965 (NB 2)
  else lib::pf2<MhcPolicy32, 3>(a, 4, patch::on(patch::mhc_pf_disc), s, cpa());  // (P4919)
}

void mhc_stored(const MhcW& m, bf16* R, int r0, int M, float* post, float* comb, float* pre, bf16* inp, bool dec,
                cudaStream_t s) {
  if (M <= 0) return;
  const auto a = lib::make_args<P>(m.fnq, m.sb, m.nw, nullptr, R, r0, M, post, comb, inp, pre, pre);
  if (!dec && patch::on(patch::mhc_pf_m02)) lib::pf3<P, 0>(a, 4, patch::on(patch::mhc_pf_disc), s, cpa());  // P4966
  else lib::chunk_rows<P, 0>(a, dec ? lib::kDecRB : lib::kPfRB, true, s, cpa());
}

void mhc_post(const bf16* out, bf16* R, const float* post, const float* comb, int M, cudaStream_t s) {
  if (M <= 0) return;
  lib::tail<P>(lib::Tail{R, out, post, comb, nullptr, nullptr, nullptr, nullptr, M}, s);
}

void mhc_last(const bf16* out, bf16* R, const float* post, const float* comb, const float* pre, const bf16* nw,
              bf16* inp, bf16* ol, int M, cudaStream_t s) {
  if (M <= 0) return;
  lib::tail<P>(lib::Tail{R, out, post, comb, pre, nw, inp, ol, M}, s);
}

void mhc_mean(const bf16* R, int M, bf16* out, long ldo, cudaStream_t s) {
  if (M <= 0) return;
  lib::stream_mean<P>(R, M, out, int(ldo), s);
}

}  // namespace PLUS_NS
