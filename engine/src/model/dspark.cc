// dspark.cc — the DSpark drafter on this rank (contract: model/dspark.h; kernels: kernels/dspark/dspark.h).
#include "model/dspark.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "core/log.h"
#include "core/stage.h"
#include "model/layer.h"
#include "kernels/glue/glue.h"
#include "kernels/sample/sample.h"
#include "model/patches.h"
#include "model/spec_len.h"

namespace PLUS_NS {

namespace {
// the drafter's stages for step_prof / conc_prof (sync mode 2; names "draft.*": server/model.py DRAFT_PREFIXES), lines
// past model.cc's (core/stage.h: a drafter file + 2048)
inline void chk(cudaStream_t s, const char* what, int line) { chk_stage(s, what, 2048 + line); }
}  // namespace
namespace {

constexpr int kMainIn = 3 * kHidden;    // main_proj's input (3 target layers)
constexpr int kMainHalf = kMainIn / 2;  // 7680: exl3_split's in ≤ 12288 — two calls, the second accumulating

void* dev_bytes(const Weights& w, const std::string& name, size_t expect, std::vector<void*>& allocs, cudaStream_t s) {
  if (!w.has(name)) qlog::fail("dspark", "%s: not in the tensor table", name.c_str());
  const auto b = w.slice(name);
  if (expect && b.size() != expect)
    qlog::fail("dspark", "%s: %zu bytes on rank %d, expected %zu", name.c_str(), b.size(), w.rank(), expect);
  void* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(b.size(), 16)));
  allocs.push_back(d);
  CUDA_CHECK(cudaMemcpyAsync(d, b.data(), b.size(), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaStreamSynchronize(s));  // (b is pageable and goes out of scope)
  return d;
}
std::vector<float> host_f32(const Weights& w, const std::string& name, size_t n) {
  const auto& ti = w.info(name);
  const auto b = w.slice(name);
  std::vector<float> v(n);
  if (ti.dtype == "F32" && b.size() == n * 4) {
    std::memcpy(v.data(), b.data(), b.size());
  } else if (ti.dtype == "BF16" && b.size() == n * 2) {
    for (size_t i = 0; i < n; i++) {
      const uint32_t u = uint32_t(b[2 * i] | (b[2 * i + 1] << 8)) << 16;
      std::memcpy(&v[i], &u, 4);
    }
  } else {
    qlog::fail("dspark", "%s: %s, %zu bytes (want %zu values)", name.c_str(), ti.dtype.c_str(), b.size(), n);
  }
  return v;
}
std::vector<uint16_t> host_bf16(const Weights& w, const std::string& name, size_t n) {
  const auto b = w.slice(name);
  if (b.size() != n * 2) qlog::fail("dspark", "%s: %zu bytes (want %zu bf16)", name.c_str(), b.size(), n);
  std::vector<uint16_t> v(n);
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
template <class T>
T* dalloc(size_t n, std::vector<void*>& allocs) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  allocs.push_back(p);
  return static_cast<T*>(p);
}
// one EXL3 linear's slice on this rank (<key>.trellis / .suh / .svh / .mul1, the table's split), bits 4 (the drafter)
Exl3Lin load_exl3(const Weights& w, const std::string& k, int in, int out, std::vector<void*>& allocs, cudaStream_t s,
                  double& bytes) {
  for (const char* p : {".trellis", ".suh", ".svh", ".mul1"})
    if (!w.has(k + p)) qlog::fail("dspark", "%s%s: not in the tensor table", k.c_str(), p);
  const auto ts = w.local_shape(k + ".trellis");
  if (ts.size() != 3 || ts[2] % 16 || ts[2] / 16 < 4 || ts[2] / 16 > 8)
    qlog::fail("dspark", "%s.trellis: local shape is not [in/16, out/16, 16·bits], bits 4 … 8", k.c_str());
  Exl3Lin L;
  L.in = int(ts[0] * 16), L.out = int(ts[1] * 16), L.bits = int(ts[2] / 16), L.cb = kExl3Mul1;
  if (L.in != in || L.out != out)
    qlog::fail("dspark", "%s: %d × %d on rank %d, expected %d × %d", k.c_str(), L.in, L.out, w.rank(), in, out);
  const size_t tb = size_t(L.in) * L.out * L.bits / 8;
  L.trellis = static_cast<const uint16_t*>(dev_bytes(w, k + ".trellis", tb, allocs, s));
  L.suh = static_cast<const half*>(dev_bytes(w, k + ".suh", size_t(L.in) * 2, allocs, s));
  L.svh = static_cast<const half*>(dev_bytes(w, k + ".svh", size_t(L.out) * 2, allocs, s));
  bytes += double(tb) + 2.0 * (L.in + L.out);
  return L;
}
// P4992: the output columns [c0, c0 + nc) of w as their own linear — per k-tile row a run of nc / 16 tiles (16·bits
// int16 each) copied into [in/16, nc/16, 16·bits]; svh a pointer into w's, suh w's (exl3_dense.h "TP slices")
Exl3Lin cols_copy(const Exl3Lin& w, int c0, int nc, std::vector<void*>& allocs, cudaStream_t s) {
  if (c0 < 0 || nc <= 0 || c0 % 128 || nc % 128 || c0 + nc > w.out) qlog::fail("dspark", "columns %d + %d of %d", c0, nc, w.out);
  Exl3Lin x = w;
  const size_t tb = size_t(16) * w.bits * 2;  // one 16 × 16 tile's bytes
  void* t = nullptr;
  CUDA_CHECK(cudaMalloc(&t, size_t(w.in / 16) * size_t(nc / 16) * tb));
  allocs.push_back(t);
  CUDA_CHECK(cudaMemcpy2DAsync(t, size_t(nc / 16) * tb, reinterpret_cast<const char*>(w.trellis) + size_t(c0 / 16) * tb,
                               size_t(w.out / 16) * tb, size_t(nc / 16) * tb, size_t(w.in / 16), cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  x.out = nc, x.trellis = static_cast<const uint16_t*>(t), x.svh = w.svh + c0;
  return x;
}
// an input slice [k0, k0 + n) of w (the in/16 tile rows of a k block are contiguous: a pointer offset)
Exl3Lin in_slice(const Exl3Lin& w, int k0, int n) {
  Exl3Lin p = w;
  p.in = n;
  p.trellis = w.trellis + size_t(k0 / 16) * (w.out / 16) * (16 * w.bits);
  p.suh = w.suh + k0;
  return p;
}

}  // namespace

DsvDraft::~DsvDraft() {
  if (pfs_) cudaStreamSynchronize(pfs_), cudaStreamDestroy(pfs_);
  for (cudaEvent_t e : pfe_)
    if (e) cudaEventDestroy(e);
  for (auto& st : st_) dsp_mhc_free(st.ma), dsp_mhc_free(st.mf);
  if (msc_) moe_scratch_free(msc_);
  for (void* p : allocs_) cudaFree(p);
  din_.destroy();
  cin_.destroy();
}

void DsvDraft::load(const Weights& w, const Init& in, const Hooks& hk, cudaStream_t s) {
  in_ = in, hk_ = hk, comm_ = in.comm, embed_ = in.embed;
  if (in.world != kWorld || in.rank < 0 || in.rank >= kWorld) qlog::fail("dspark", "rank %d of %d (TP2)", in.rank, in.world);
  if (in.world > 1 && !comm_) qlog::fail("dspark", "world %d without the collectives", in.world);
  if (in.slots < 1 || in.slots > kDspMaxSeq) qlog::fail("dspark", "%d sequences a call (1 … %d)", in.slots, kDspMaxSeq);
  if (!embed_ || !hk.head) qlog::fail("dspark", "the target's embedding table and head hook are needed");
  dsp_init();
  maxM_ = in.slots * kDspBlock;
  const int r = in.rank;
  double& B = wbytes_;
  for (int i = 0; i < kDrStages; i++) {
    Stage& st = st_[i];
    const std::string p = "mtp." + std::to_string(i) + ".", a = p + "attn.", f = p + "ffn.";
    st.wq_a = load_exl3(w, a + "wq_a", kHidden, kQLora, allocs_, s, B);
    st.wq_b = load_exl3(w, a + "wq_b", kQLora, kQR, allocs_, s, B);
    st.wkv = load_exl3(w, a + "wkv", kHidden, kHeadDim, allocs_, s, B);
    for (int g = 0; g < kOGroupsR; g++)
      st.wo_a[g] = load_exl3(w, a + "wo_a.slice." + std::to_string(kOGroupsR * r + g), kOGroupIn, kOLora, allocs_, s, B);
    st.wo_b = load_exl3(w, a + "wo_b", kOLoraR, kHidden, allocs_, s, B);
    st.q_norm = static_cast<bf16*>(dev_bytes(w, a + "q_norm.weight", kQLora * 2, allocs_, s));
    st.kv_norm = static_cast<bf16*>(dev_bytes(w, a + "kv_norm.weight", kHeadDim * 2, allocs_, s));
    st.sink = static_cast<float*>(dev_bytes(w, a + "attn_sink", kHeadsR * 4, allocs_, s));
    st.attn_norm = static_cast<bf16*>(dev_bytes(w, p + "attn_norm.weight", kHidden * 2, allocs_, s));
    st.ffn_norm = static_cast<bf16*>(dev_bytes(w, p + "ffn_norm.weight", kHidden * 2, allocs_, s));
    st.sh1 = load_exl3(w, f + "shared_experts.w1", kHidden, kSharedInterR, allocs_, s, B);
    st.sh3 = load_exl3(w, f + "shared_experts.w3", kHidden, kSharedInterR, allocs_, s, B);
    st.sh2 = load_exl3(w, f + "shared_experts.w2", kSharedInterR, kHidden, allocs_, s, B);
    moe_load(w, f, MoeCfg{kDrExperts, kDrTopK, in.moe_split, r}, false, st.moe, allocs_, s);
    for (int m = 0; m < 2; m++) {  // the attention / FFN mixers with the norm of the sublayer after them
      const std::string h = p + (m ? "hc_ffn_" : "hc_attn_");
      const auto fn = host_f32(w, h + "fn", size_t(kHcMix) * kHcDim);
      const auto base = host_f32(w, h + "base", kHcMix), scale = host_f32(w, h + "scale", 3);
      const auto nw = host_bf16(w, p + (m ? "ffn_norm.weight" : "attn_norm.weight"), kHidden);
      (m ? st.mf : st.ma) = dsp_mhc_upload(fn.data(), base.data(), scale.data(), nw.data(), m == 0 && i == 0);
      B += double(kHcMix) * kHcDim * 4;
    }
  }
  {
    const Exl3Lin mp = load_exl3(w, "mtp.0.main_proj", kMainIn, kHidden, allocs_, s, B);
    mp_[0] = in_slice(mp, 0, kMainHalf), mp_[1] = in_slice(mp, kMainHalf, kMainHalf);
    if (patch::on(patch::mp_split) && in.world == kWorld) {  // P4992: this rank's columns (the whole's k split: its chains)
      constexpr int nh = kHidden / kWorld;
      if (exl3_split(kMainHalf, nh) != exl3_split(kMainHalf, kHidden))
        qlog::fail("dspark", "P4992: main_proj's column half would take another k split (%d vs %d)",
                   exl3_split(kMainHalf, nh), exl3_split(kMainHalf, kHidden));
      for (int h = 0; h < 2; h++) mph_[h] = cols_copy(mp_[h], r * nh, nh, allocs_, s);
      B += double(kMainIn) * nh * mp.bits / 8;
    }
  }
  main_norm_ = static_cast<bf16*>(dev_bytes(w, "mtp.0.main_norm.weight", kHidden * 2, allocs_, s));
  norm_ = static_cast<bf16*>(dev_bytes(w, "mtp.2.norm.weight", kHidden * 2, allocs_, s));
  mk_e_ = static_cast<bf16*>(dev_bytes(w, "mtp.2.markov_head.embed.weight", size_t(kVocab) * kDspMarkov * 2, allocs_, s));
  mk_w_ = static_cast<bf16*>(dev_bytes(w, "mtp.2.markov_head.head.weight", size_t(kVocabR) * kDspMarkov * 2, allocs_, s));
  B += double(kVocab + kVocabR) * kDspMarkov * 2;
  {
    const auto cw = host_f32(w, "mtp.2.confidence_head.proj.weight", kHidden + kDspMarkov);
    cw_ = dalloc<float>(cw.size(), allocs_);
    CUDA_CHECK(cudaMemcpyAsync(cw_, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice, s));
    float inv[kDspRope / 2];
    dsp_rope_inv(inv);
    inv_ = dalloc<float>(kDspRope / 2, allocs_);
    CUDA_CHECK(cudaMemcpyAsync(inv_, inv, sizeof inv, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  // buffers: draft calls of ≤ maxM rows, context pieces of ≤ ctx_rows
  const int M = maxM_, K = std::max(1, in.ctx_rows), S = in.slots;
  prevs_ = dalloc<int>(M, allocs_), drafts_ = dalloc<int>(M, allocs_);
  tok_ = dalloc<int>(S, allocs_);
  conf_ = dalloc<float>(M, allocs_), post_ = dalloc<float>(size_t(M) * 4, allocs_);
  comb_ = dalloc<float>(size_t(M) * 16, allocs_), pre_ = dalloc<float>(size_t(M) * 4, allocs_);
  acc_ = dalloc<float>(size_t(M) * kHidden, allocs_), sh_ = dalloc<float>(size_t(M) * kHidden, allocs_);
  base_ = dalloc<float>(size_t(M) * kVocabR, allocs_);
  x_ = dalloc<bf16>(size_t(M) * kHidden, allocs_), R_ = dalloc<bf16>(size_t(M) * kHcDim, allocs_);
  inp_ = dalloc<bf16>(size_t(M) * kHidden, allocs_), ol_ = dalloc<bf16>(size_t(M) * kHidden, allocs_);
  qa_ = dalloc<bf16>(size_t(M) * kQLora, allocs_), qn_ = dalloc<bf16>(size_t(M) * kQLora, allocs_);
  q_ = dalloc<bf16>(size_t(M) * kQR, allocs_), o_ = dalloc<bf16>(size_t(M) * kQR, allocs_);
  kv_ = dalloc<bf16>(size_t(M) * kHeadDim, allocs_), kvn_ = dalloc<bf16>(size_t(M) * kHeadDim, allocs_);
  kb_ = dalloc<bf16>(size_t(M) * kHeadDim, allocs_), oa_ = dalloc<bf16>(size_t(M) * kOLoraR, allocs_);
  ao_ = dalloc<bf16>(size_t(M) * kHidden, allocs_);
  g_ = dalloc<bf16>(size_t(M) * kSharedInterR, allocs_), u_ = dalloc<bf16>(size_t(M) * kSharedInterR, allocs_);
  act_ = dalloc<bf16>(size_t(M) * kSharedInterR, allocs_);
  rec_ = dalloc<GumbelRec>(S, allocs_), recs_ = dalloc<GumbelRec>(size_t(kWorld) * S, allocs_);
  gws_ = dalloc<uint8_t>(gumbel_ws_bytes(S), allocs_);
  mkws_ = dalloc<uint8_t>(dsp_markov_draw_ws(S, kVocabR), allocs_);  // P3312
  // P811 off: a chain step's full q rows (both vocabulary halves) and sample_rows' arrays (no truncation: top_k 0,
  // top_p 1 — the drafts are drawn at the temperature only)
  zf_ = dalloc<float>(size_t(S) * kVocab, allocs_), sprob_ = dalloc<float>(S, allocs_);
  stk_ = dalloc<int>(S, allocs_), stp_ = dalloc<float>(S, allocs_);
  {
    const std::vector<float> one(S, 1.f);
    CUDA_CHECK(cudaMemcpyAsync(stp_, one.data(), size_t(S) * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  din_.init({size_t(M) * 4, size_t(M) * sizeof(DspRow), size_t(M) * 4, size_t(S) * 4, size_t(S) * 8,
             size_t(kDspBlock) * S * 8});
  ids_ = reinterpret_cast<int*>(din_.at(0)), rows_ = reinterpret_cast<DspRow*>(din_.at(1));
  // (prevs_ is written by the chain: din_'s third array is its initial content, copied at each call)
  temp_ = reinterpret_cast<float*>(din_.at(3)), seed_ = reinterpret_cast<uint64_t*>(din_.at(4));
  ctr_ = reinterpret_cast<uint64_t*>(din_.at(5));
  mpo_ = dalloc<float>(size_t(K) * kHidden, allocs_), mx_ = dalloc<bf16>(size_t(K) * kHidden, allocs_);
  mxs_ = dalloc<bf16>(size_t(K) * kMainIn, allocs_), mrs_ = dalloc<float>(K, allocs_);
  ckv_ = dalloc<bf16>(size_t(K) * kHeadDim, allocs_), ckvn_ = dalloc<bf16>(size_t(K) * kHeadDim, allocs_);
  cin_.init({size_t(K) * 4, size_t(K) * 4});
  cpos_ = reinterpret_cast<int*>(cin_.at(0)), cslot_ = reinterpret_cast<int*>(cin_.at(1));
  // workspaces: every linear at its largest call
  size_t wsb = 0;
  for (const Stage& st : st_) {
    for (const Exl3Lin* l : {&st.wq_a, &st.wq_b, &st.wo_b, &st.sh1, &st.sh3, &st.sh2}) wsb = std::max(wsb, exl3_ws_bytes(*l, M));
    for (const Exl3Lin& l : st.wo_a) wsb = std::max(wsb, exl3_ws_bytes(l, M));
    const Exl3Lin* oa[kOGroupsR];  // P1320: the wo_a group slices, w1 + w3, wq_a + wkv as one exl3_linear_n call each
    for (int g = 0; g < kOGroupsR; g++) oa[g] = &st.wo_a[g];
    const Exl3Lin* sh[2] = {&st.sh1, &st.sh3}, *qk[2] = {&st.wq_a, &st.wkv};
    wsb = std::max({wsb, exl3_ws_bytes_n(oa, kOGroupsR, M), exl3_ws_bytes_n(sh, 2, M), exl3_ws_bytes_n(qk, 2, M)});
    wsb = std::max(wsb, exl3_ws_bytes(st.wkv, std::max(M, K)));
  }
  for (const Exl3Lin& l : mp_) wsb = std::max(wsb, exl3_ws_bytes(l, K));
  for (const Exl3Lin& l : mph_)
    if (l.trellis) wsb = std::max(wsb, exl3_ws_bytes(l, K));
  ws_ = dalloc<uint8_t>(wsb, allocs_), ws_bytes_ = wsb;
  {  // P4994: the prefetch stream (any priority: it only touches L2) and its events
    CUDA_CHECK(cudaStreamCreateWithFlags(&pfs_, cudaStreamNonBlocking));
    for (cudaEvent_t& e : pfe_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  }
  msc_ = moe_scratch(MoeCfg{kDrExperts, kDrTopK, in.moe_split, r}, M);
  dsp_mhc_reserve(M);
  exl3_init();
  // P3351 / P3350: their copies only when the patch is on at load (the memory only then)
  double h2b = 0;
  if (patch::on(patch::dsp_mk8)) {
    mk8_ = dalloc<int8_t>(size_t(kVocabR) * kDspMarkov, allocs_), mk8s_ = dalloc<float>(kVocabR, allocs_);
    dsp_mk8_build(mk_w_, kVocabR, mk8_, mk8s_, s);
    h2b += double(kVocabR) * (kDspMarkov + 4);
  }
  if (patch::on(patch::dsp_head2) && in.head_w && S <= kH2MaxB) {
    // the scan's code; the refinement's form: P3353's int8 rows when it is on at load, else the 2 + 4-bit rest
    // (DSV41_DSP_H2_REST=1: the rest as well — both forms in one load, for measuring P3353 against it)
    dsp_h2_init();
    const size_t cb = dsp_h2_code_bytes(kVocabR), rb = dsp_h2_bytes(kVocabR) - cb, tb = dsp_h2_r8_bytes(kVocabR);
    const bool r8 = patch::on(patch::dsp_h2r8), both = std::getenv("DSV41_DSP_H2_REST") != nullptr;
    h2_.code = dalloc<uint8_t>(cb, allocs_);
    size_t hb = cb;
    if (!r8 || both) {
      uint8_t* p = dalloc<uint8_t>(rb, allocs_);
      h2_.rest = reinterpret_cast<uint64_t*>(p), h2_.fine = reinterpret_cast<half*>(p + size_t(kVocabR) * (kHidden / 16) * 8);
      hb += rb;
    }
    if (r8) {
      uint8_t* p = dalloc<uint8_t>(tb, allocs_);
      h2_.t8 = reinterpret_cast<int8_t*>(p), h2_.s8 = reinterpret_cast<half*>(p + size_t(kVocabR) * kHidden);
      hb += tb;
    }
    dsp_h2_build(*in.head_w, h2_, s);
    xh_ = reinterpret_cast<half*>(dalloc<uint8_t>(size_t(M) * kHidden * 2, allocs_));
    xq_ = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(dsp_h2_xq_bytes(M), allocs_));
    xs_ = reinterpret_cast<float2*>(dalloc<uint8_t>(dsp_h2_xs_bytes(M), allocs_));
    const int ks = dsp_h2_parts(M);
    if (ks > 1) h2p_ = dalloc<float>(size_t(ks) * M * kVocabR, allocs_);
    h2ws_ = dalloc<uint8_t>(dsp_h2_ws(S, kVocabR), allocs_);
    h2_ok_ = true;
    h2b += double(hb);
  }
  B += h2b;
  CUDA_CHECK(cudaStreamSynchronize(s));
  qlog::ok("dspark", "rank%d · drafter loaded (3 stages, 4-bit EXL3; Markov + confidence heads) · %.2f GiB (P3350 / "
           "P3351 copies %.0f MiB) · %d sequences a call · %.0f MiB workspaces", r, weight_gib(), h2b / 1048576.0, S,
           (wsb + moe_scratch_bytes(MoeCfg{kDrExperts, kDrTopK, in.moe_split, r}, M)) / 1048576.0);
}

void DsvDraft::rings(const RingView v[kDrStages]) {
  for (int i = 0; i < kDrStages; i++) {
    if (v[i].row != kDspRow || v[i].rows != kDspRingRows)
      qlog::fail("dspark", "stage %d ring: %d rows × %d B (want %d × %d)", i, v[i].rows, v[i].row, kDspRingRows, kDspRow);
    st_[i].ring = v[i];
  }
}

void DsvDraft::lin(const Exl3Lin& w, const bf16* x, int M, long ldx, bf16* y, long ldy, cudaStream_t s) {
  exl3_linear(w, kExl3Dec, x, M, int(ldx), y, s, ws_, int(ldy));
}
void DsvDraft::lin(const Exl3Lin& w, const bf16* x, int M, long ldx, float* y, cudaStream_t s, bool acc) {
  if (acc) exl3_linear_acc(w, kExl3Dec, x, M, int(ldx), y, s, ws_);
  else exl3_linear(w, kExl3Dec, x, M, int(ldx), y, s, ws_);
}
void DsvDraft::ar(float* x, size_t n, cudaStream_t s) {
  if (in_.world > 1) comm_->all_reduce(x, n, true, s, false);
}

// ---- context rows -----------------------------------------------------------------------------------------------------
void DsvDraft::ctx_dev(const bf16* mh, long ld, int K, const int* pos, const int* slot, cudaStream_t s) {
  if (!st_[0].ring.base) qlog::fail("dspark", "ctx before rings()");
  const int P = std::max(1, in_.ctx_rows);
  for (int k0 = 0; k0 < K; k0 += P) {
    const int n = std::min(P, K - k0);
    ctx_mp(mh + size_t(k0) * ld, ld, n, s);
    if (mp_split()) ctx_gather(*comm_, n, s, false);  // (P4992: the other rank's columns)
    ctx_rest(n, pos + k0, slot + k0, s);
  }
  chk(s, "draft.ctx", __LINE__);
}

bool DsvDraft::mp_split() const { return mph_[0].trellis && in_.world > 1 && patch::on(patch::mp_split); }

void DsvDraft::ctx_mp(const bf16* mh, long ld, int n, cudaStream_t s) {
  if (n > std::max(1, in_.ctx_rows)) qlog::fail("dspark", "ctx_mp: %d rows (a piece is at most %d)", n, in_.ctx_rows);
  // main_proj's input range rule (dspark.h dsp_main_in): one k a row over the whole 15,360 (both halves)
  dsp_main_in(mh, ld, n, kMainIn, mxs_, kMainIn, mrs_, s);
  if (mp_split()) {  // P4992: this rank's columns of both K halves, into their place of the [n][5120] rows
    float* y = mpo_ + size_t(in_.rank) * (kHidden / kWorld);
    exl3_linear(mph_[0], kExl3Dec, mxs_, n, kMainIn, y, s, ws_, kHidden);
    exl3_linear_acc(mph_[1], kExl3Dec, mxs_ + kMainHalf, n, kMainIn, y, s, ws_, kHidden);
    return;
  }
  lin(mp_[0], mxs_, n, kMainIn, mpo_, s);
  lin(mp_[1], mxs_ + kMainHalf, n, kMainIn, mpo_, s, true);
}

int DsvDraft::ctx_gather(PComm& pc, int n, cudaStream_t s, bool async) {
  if (!mp_split() || n <= 0) return -1;
  const long long rb = (long long)kHidden * 4, hb = rb / kWorld;  // a row · a rank's columns of it (fp32)
  const AgPiece p{mpo_ + size_t(in_.rank) * (kHidden / kWorld), mpo_, rb, rb, 0, hb, int(hb)};
  return pc.gather_rows(&p, 1, n, s, async);
}

void DsvDraft::ctx_rest(int n, const int* pos, const int* slot, cudaStream_t s) {
  // main_x = main_norm(main_proj(x / 2^k) · 2^k) (main_proj's output read as bf16)
  dsp_rms_f32(mpo_, kHidden, n, kHidden, main_norm_, mx_, kHidden, s, mrs_);
  for (const Stage& st : st_) {
    lin(st.wkv, mx_, n, kHidden, ckv_, kHeadDim, s);
    dsp_rms(ckv_, kHeadDim, n, kHeadDim, st.kv_norm, ckvn_, kHeadDim, s);
    dsp_kv_ring(ckvn_, kHeadDim, n, pos, slot, inv_, st.ring, s);
  }
}

// P4994: the ranges into L2 on pfs_ after s's work so far (paced: P350's defaults 16 MiB, 3 µs, 230 GB/s)
void DsvDraft::pf(const L2Range* r, int n, cudaStream_t s) {
  if (!pf_on_ || !pfs_ || n <= 0) return;
  CUDA_CHECK(cudaEventRecord(pfe_[0], s));
  CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe_[0], 0));
  l2_prefetch(r, n, size_t(16) << 20, 3000, 230.0, pfs_);
  pf_open_ = true;
}
void DsvDraft::pf_join(cudaStream_t s) {
  if (!pf_open_) return;
  CUDA_CHECK(cudaEventRecord(pfe_[1], pfs_));
  CUDA_CHECK(cudaStreamWaitEvent(s, pfe_[1], 0));
  pf_open_ = false;
}

void DsvDraft::ctx(const bf16* mh, long ld, const std::vector<int>& pos, const std::vector<int>& slot, cudaStream_t s) {
  const int K = int(pos.size()), P = std::max(1, in_.ctx_rows);
  if (slot.size() != pos.size()) qlog::fail("dspark", "ctx: %zu positions, %zu slots", pos.size(), slot.size());
  for (int k0 = 0; k0 < K; k0 += P) {
    const int n = std::min(P, K - k0);
    const StepInputs::Up up[] = {{cpos_, pos.data() + k0, size_t(n) * 4}, {cslot_, slot.data() + k0, size_t(n) * 4}};
    cin_.send(up, 2, s);
    ctx_dev(mh + size_t(k0) * ld, ld, n, cpos_, cslot_, s);
  }
}

// ---- the draft forward ------------------------------------------------------------------------------------------------
void DsvDraft::attention(Stage& st, int M, cudaStream_t s) {
  // P1320: wq_a and wkv (both on inp) as one call (same bits)
  const Exl3Call qk[2] = {{&st.wq_a, inp_, kHidden, qa_, kQLora}, {&st.wkv, inp_, kHidden, kv_, kHeadDim}};
  const bool qk1 = exl3_linear_n(qk, 2, kExl3Dec, M, s, ws_);
  if (!qk1) lin(st.wq_a, inp_, M, kHidden, qa_, kQLora, s);
  dsp_rms(qa_, kQLora, M, kQLora, st.q_norm, qn_, kQLora, s);
  lin(st.wq_b, qn_, M, kQLora, q_, kQR, s);
  dsp_q_rope(q_, M, rows_, inv_, s);
  if (!qk1) lin(st.wkv, inp_, M, kHidden, kv_, kHeadDim, s);
  dsp_rms(kv_, kHeadDim, M, kHeadDim, st.kv_norm, kvn_, kHeadDim, s);
  dsp_kv_block(kvn_, M, rows_, inv_, kb_, s);
  chk(s, "draft.attn.q", __LINE__);
  if (pf_on_) {  // P4994: wo_a + wo_b while the core runs
    L2Range r[kOGroupsR + 1];
    for (int g = 0; g < kOGroupsR; g++) r[g] = {st.wo_a[g].trellis, size_t(st.wo_a[g].in) * st.wo_a[g].out * st.wo_a[g].bits / 8};
    r[kOGroupsR] = {st.wo_b.trellis, size_t(st.wo_b.in) * st.wo_b.out * st.wo_b.bits / 8};
    pf(r, kOGroupsR + 1, s);
  }
  dsp_attn(q_, kb_, rows_, M, st.ring, st.sink, inv_, o_, s);
  chk(s, "draft.attn.core", __LINE__);
  Exl3Call oc[kOGroupsR];  // wo_a per group: o's 8 heads of group g → 1024 (bf16, model.py's einsum); P1320 one call
  for (int g = 0; g < kOGroupsR; g++)
    oc[g] = Exl3Call{&st.wo_a[g], o_ + size_t(g) * kOGroupIn, kQR, oa_ + size_t(g) * kOLora, kOLoraR};
  if (!exl3_linear_n(oc, kOGroupsR, kExl3Dec, M, s, ws_))
    for (const Exl3Call& e : oc) lin(*e.w, e.x, M, kQR, e.y, kOLoraR, s);
  lin(st.wo_b, oa_, M, kOLoraR, acc_, s);  // this rank's partial (its 4 groups)
  chk(s, "draft.attn.o", __LINE__);
  if (pf_on_) {  // P4994: under the all-reduce — the FFN mixer's fn, the shared expert, the router
    const L2Range r[5] = {{st.mf.fnq, size_t(kHcMix) * kHcDim * 4},
                          {st.sh1.trellis, size_t(st.sh1.in) * st.sh1.out * st.sh1.bits / 8},
                          {st.sh3.trellis, size_t(st.sh3.in) * st.sh3.out * st.sh3.bits / 8},
                          {st.sh2.trellis, size_t(st.sh2.in) * st.sh2.out * st.sh2.bits / 8},
                          {st.moe.router, size_t(kDrExperts) * kHidden * 2}};
    pf(r, 5, s);
  }
  ar(acc_, size_t(M) * kHidden, s);
  chk(s, "draft.coll", __LINE__);
  dsp_to_bf16(acc_, size_t(M) * kHidden, ao_, s);
}

void DsvDraft::ffn(Stage& st, const Stage* next, int M, cudaStream_t s) {
  const Exl3Call gc[2] = {{&st.sh1, inp_, kHidden, g_, kSharedInterR}, {&st.sh3, inp_, kHidden, u_, kSharedInterR}};
  if (!exl3_linear_n(gc, 2, kExl3Dec, M, s, ws_))  // P1320: w1 + w3 as one call (same bits)
    for (const Exl3Call& e : gc) lin(*e.w, e.x, M, kHidden, e.y, kSharedInterR, s);
  dsp_swiglu(g_, u_, M, kSharedInterR, act_, s);
  lin(st.sh2, act_, M, kSharedInterR, sh_, s);  // the shared expert's partial (its intermediate half)
  chk(s, "draft.shared", __LINE__);
  moe_forward(st.moe, msc_, inp_, nullptr, M, true, sh_, true, kHidden, acc_, true, kHidden, s);
  chk(s, "draft.moe", __LINE__);
  if (pf_on_) {  // P4994: under the all-reduce — the next stage's mixer fn, wq_a, wkv, wq_b; after the last the head
    if (next) {
      const L2Range r[4] = {{next->ma.fnq, size_t(kHcMix) * kHcDim * 4},
                            {next->wq_a.trellis, size_t(next->wq_a.in) * next->wq_a.out * next->wq_a.bits / 8},
                            {next->wkv.trellis, size_t(next->wkv.in) * next->wkv.out * next->wkv.bits / 8},
                            {next->wq_b.trellis, size_t(next->wq_b.in) * next->wq_b.out * next->wq_b.bits / 8}};
      pf(r, 4, s);
    } else if (h2_ok_ && h2_.code) {
      const L2Range r{h2_.code, dsp_h2_code_bytes(kVocabR)};
      pf(&r, 1, s);
    } else if (in_.head_w) {
      const L2Range r{in_.head_w->trellis, size_t(in_.head_w->in) * in_.head_w->out * in_.head_w->bits / 8};
      pf(&r, 1, s);
    }
  }
  ar(acc_, size_t(M) * kHidden, s);
  chk(s, "draft.coll", __LINE__);
  dsp_to_bf16(acc_, size_t(M) * kHidden, ao_, s);
}

// P811 on (Spec::gumbel): each chain step's draws by gumbel_part_rows on the vocabulary halves with the target's noise
// f(seed ^ xr_first, position, id) — the accept is "the target's draw equals the draft", no q rows. P811 off: the
// step's rows gathered whole (zf_), the drafts drawn from them by sample_rows (temperature only; seed q.seed, counter
// 2^63 | anchor · 16 | draft — the common drafter's: a round's draws apart from every target draw and from the next
// round's) and a sampled sequence's rows kept in Spec::qs for spec_accept (standard speculative sampling, P016 block
// verification): acceptance Σ_v min(p, q) a draft — the most any lossless rule accepts — against the coupling's less.
// Greedy sequences: the argmax either way.
void DsvDraft::draft(const std::vector<SpecSeq*>& all, Spec* sp, long max_pos, cudaStream_t s) {
  std::vector<SpecSeq*> seqs;
  const bool qrows = sp && !sp->gumbel && sp->qs;
  for (SpecSeq* q : all) {
    q->drafts.clear(), q->conf.clear(), q->qp.clear();
    if (sp) sp->qd.at(q->slot) = Spec::QDraw{};  // (P811: no q rows; off: set below for the sampled ones)
    if (long(q->pos) + kDspBlock <= max_pos && q->pos >= 1) seqs.push_back(q);
  }
  const int B = int(seqs.size()), M = B * kDspBlock;
  last_m_ = M;
  if (!B) return;
  if (B > in_.slots) qlog::fail("dspark", "draft: %d sequences > %d", B, in_.slots);
  // the call's arrays (one pinned copy): ids, rows, the chain's first inputs, temp / seed, the draws' positions
  std::vector<int> ids(M), prev(M, 0);
  std::vector<DspRow> rows(M);
  std::vector<float> temp(B);
  std::vector<uint64_t> seed(B), ctr(size_t(kDspBlock) * B);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    for (int j = 0; j < kDspBlock; j++) {
      const int m = b * kDspBlock + j;
      ids[m] = j ? kDrNoise : q.last;
      rows[m] = DspRow{q.slot, q.pos + j, q.pos, b * kDspBlock};
      // P811: draft j + 1 is the draw of position q.pos + 1 + j; off: the round's own counter
      ctr[size_t(j) * B + b] = qrows ? (1ull << 63 | uint64_t(q.pos) << 4 | uint64_t(j)) : uint64_t(q.pos) + 1 + j;
    }
    prev[b * kDspBlock] = q.last;
    temp[b] = q.temp > 0.f ? q.temp : 0.f;
    seed[b] = qrows ? q.seed : q.seed ^ (sp ? sp->xr_first : 0);
  }
  const StepInputs::Up up[] = {{ids_, ids.data(), size_t(M) * 4},
                               {rows_, rows.data(), size_t(M) * sizeof(DspRow)},
                               {din_.at(2), prev.data(), size_t(M) * 4},
                               {temp_, temp.data(), size_t(B) * 4},
                               {seed_, seed.data(), size_t(B) * 8},
                               {ctr_, ctr.data(), ctr.size() * 8}};
  din_.send(up, int(sizeof up / sizeof up[0]), s);
  CUDA_CHECK(cudaMemcpyAsync(prevs_, din_.at(2), size_t(M) * 4, cudaMemcpyDeviceToDevice, s));
  chk(s, "draft.in", __LINE__);
  // stages
  pf_on_ = patch::on(patch::dsp_l2pf);  // P4994 (this call)
  dsp_embed(ids_, M, embed_, kHidden, x_, s);
  dsp_mhc_first(st_[0].ma, x_, R_, M, post_, comb_, inp_, pre_, s);
  chk(s, "draft.hc", __LINE__);
  for (int i = 0; i < kDrStages; i++) {
    Stage& st = st_[i];
    attention(st, M, s);
    dsp_mhc_mid(st.mf, ao_, R_, M, post_, comb_, inp_, pre_, s);
    chk(s, "draft.hc", __LINE__);
    ffn(st, i + 1 < kDrStages ? &st_[i + 1] : nullptr, M, s);
    if (i + 1 < kDrStages) dsp_mhc_mid(st_[i + 1].ma, ao_, R_, M, post_, comb_, inp_, pre_, s);
    else dsp_mhc_tail(R_, ao_, post_, comb_, pre_, norm_, inp_, ol_, M, s);
    chk(s, "draft.hc", __LINE__);
  }
  // P3350 (P811's path, ≤ kH2MaxB sequences): the 2-bit scan of the head's copy (k parts summed by the chain step)
  const bool h2 = h2_ok_ && !qrows && B <= kH2MaxB && patch::on(patch::dsp_head2);
  const bool w8 = mk8_ && !qrows && patch::on(patch::dsp_mk8);
  const bool r8 = h2_.t8 && (patch::on(patch::dsp_h2r8) || !h2_.rest);  // P3353's int8 rows (else the 2 + 4-bit rest)
  const int ks = h2 ? dsp_h2_parts(M) : 1;
  const long pst = long(maxM_) * kVocabR;
  float* parts = ks > 1 ? h2p_ : base_;
  if (h2) {
    exl3_rotate(*in_.head_w, inp_, M, kHidden, xh_, s);
    dsp_h2_quant(xh_, M, xq_, xs_, s);
    dsp_h2_scan(h2_, xq_, xs_, M, parts, pst, s);
  } else {
    hk_.head(inp_, M, base_, s);  // this rank's half [M][kVocabR]
  }
  pf_join(s);  // (P4994: nothing past the head is prefetched)
  chk(s, "draft.head", __LINE__);
  // the Markov chain: step i over every sequence's row i (rows b·5 + i of base_). P3311: odd steps read the Markov rows
  // from the last down (L2 keeps what the step before read last); P3312: the bias and the draw's part rec in one pass
  const long ldz = long(kDspBlock) * kVocabR;
  const bool alt = patch::on(patch::dsp_mk_alt), fused = patch::on(patch::dsp_mk_draw);
  for (int i = 0; i < kDspBlock; i++) {
    float* z = base_ + size_t(i) * kVocabR;
    const bool rev = alt && (i & 1);
    if (qrows) {  // P811 off: the rows whole, drawn from q, kept for the accept
      dsp_markov(z, ldz, B, prevs_ + i, kDspBlock, mk_e_, mk_w_, kVocabR, s, rev);
      if (in_.world > 1) {
        const long long w = 4LL * kVocabR;
        const AgPiece pc{z, zf_, 4LL * ldz, 4LL * kVocab, 0, w, int(w)};
        comm_->gather_rows(&pc, 1, B, s, false);
      } else {
        CUDA_CHECK(cudaMemcpy2DAsync(zf_, size_t(kVocab) * 4, z, size_t(ldz) * 4, size_t(kVocabR) * 4, B,
                                     cudaMemcpyDeviceToDevice, s));
      }
      sample_rows(zf_, B, kVocab, temp_, stk_, stp_, seed_, ctr_ + size_t(i) * B, tok_, sprob_, s);
      for (int b = 0; b < B; b++)
        if (seqs[b]->temp > 0.f)
          CUDA_CHECK(cudaMemcpyAsync(sp->qs + (size_t(seqs[b]->slot) * sp->ndraft() + i) * kVocab,
                                     zf_ + size_t(b) * kVocab, size_t(kVocab) * 4, cudaMemcpyDeviceToDevice, s));
    } else {
      if (h2) {  // P3350: z' and each CTA's best, then the 32 best refined → rec_ (P3351: the int8 rows)
        const bool keep = i + 1 < kDspBlock;  // (P3351's L2 policy: evict_first on the last step)
        dsp_h2_step(parts + size_t(i) * kVocabR, ks, pst, z, ldz, B, prevs_ + i, kDspBlock, mk_e_, mk_w_,
                    w8 ? mk8_ : nullptr, mk8s_, kVocabR, rev, in_.rank * kVocabR, temp_, seed_, ctr_ + size_t(i) * B,
                    h2ws_, s, keep);
        dsp_h2_refine(h2_, xh_ + size_t(i) * kHidden, long(kDspBlock) * kHidden, B, prevs_ + i, kDspBlock, mk_e_, mk_w_,
                      w8 ? mk8_ : nullptr, mk8s_, in_.rank * kVocabR, temp_, seed_, ctr_ + size_t(i) * B, h2ws_, rec_, s,
                      r8, keep);
      } else if (fused && w8 && B <= kH2MaxB) {  // P3351 alone: P3312's pass on the int8 rows
        dsp_markov_draw8(z, ldz, B, prevs_ + i, kDspBlock, mk_e_, mk8_, mk8s_, kVocabR, in_.rank * kVocabR, temp_,
                         seed_, ctr_ + size_t(i) * B, rec_, mkws_, s, i + 1 < kDspBlock);
      } else if (fused) {
        dsp_markov_draw(z, ldz, B, prevs_ + i, kDspBlock, mk_e_, mk_w_, kVocabR, rev, in_.rank * kVocabR, temp_, seed_,
                        ctr_ + size_t(i) * B, rec_, mkws_, s);
      } else {
        dsp_markov(z, ldz, B, prevs_ + i, kDspBlock, mk_e_, mk_w_, kVocabR, s, rev);
        gumbel_part_rows(z, ldz, B, kVocabR, in_.rank * kVocabR, temp_, seed_, ctr_ + size_t(i) * B, rec_, gws_, s);
      }
      if (in_.world > 1) {
        const AgPiece pc{rec_, recs_, 16, 16, 0, 16LL * B, 16};
        comm_->gather_rows(&pc, 1, B, s, false);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(recs_, rec_, size_t(B) * 16, cudaMemcpyDeviceToDevice, s));
      }
      gumbel_pick(recs_, in_.world, long(B), B, tok_, s);
    }
    dsp_put(tok_, B, i, drafts_, prevs_, s);
  }
  chk(s, "draft.markov", __LINE__);
  dsp_conf(ol_, M, prevs_, mk_e_, cw_, conf_, s);
  chk(s, "draft.conf", __LINE__);
  std::vector<int> dt(M);
  std::vector<float> cf(M);
  CUDA_CHECK(cudaMemcpyAsync(dt.data(), drafts_, size_t(M) * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(cf.data(), conf_, size_t(M) * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    q.drafts.assign(dt.begin() + b * kDspBlock, dt.begin() + (b + 1) * kDspBlock);
    q.conf.assign(cf.begin() + b * kDspBlock, cf.begin() + (b + 1) * kDspBlock);
    q.src_ok = true;
    if (qrows && q.temp > 0.f) sp->qd.at(q.slot) = Spec::QDraw{true, q.temp, 1.f, 0.f, 0};  // (their q rows: Spec::qs)
  }
}

// ---- verify lengths (P803 / P804 / P805) ------------------------------------------------------------------------------
std::vector<int> DsvDraft::lengths(const std::vector<SpecSeq*>& seqs) const {
  std::vector<SpecLenSeq> v(seqs.size());
  for (size_t b = 0; b < seqs.size(); b++) {
    const SpecSeq& q = *seqs[b];
    v[b] = SpecLenSeq{q.conf.data(), int(q.conf.size()), int(q.drafts.size()), q.cap};
    v[b].copy = q.conf.empty() && !q.drafts.empty();  // (spec_round_copy: copied tokens; DSpark drafts carry conf)
  }
  return spec_lengths(v, patch::on(patch::conf_gate), gate_, patch::on(patch::cap_verify), patch::on(patch::verify_joint),
                      rcost_, rcost_rmax_);
}

void DsvDraft::round_cost(const std::vector<float>& ms, int rmax, cudaStream_t s) {
  if (ms.empty()) {
    rcost_.clear(), rcost_rmax_ = 0;
    return;
  }
  if (rmax < 1 || ms.size() % size_t(rmax + 1))
    qlog::fail("dspark", "round_cost: %zu entries is not B × (rmax %d + 1)", ms.size(), rmax);
  // rank 0's numbers on every rank (one row gather): the lengths size the verify step on both ranks
  const size_t n = ms.size(), n4 = (n + 3) / 4 * 4;
  std::vector<float> t(n4 * kWorld, 0.f);
  float* dv = nullptr;
  CUDA_CHECK(cudaMalloc(&dv, (kWorld + 1) * n4 * sizeof(float)));
  CUDA_CHECK(cudaMemsetAsync(dv, 0, (kWorld + 1) * n4 * sizeof(float), s));
  CUDA_CHECK(cudaMemcpyAsync(dv, ms.data(), n * 4, cudaMemcpyHostToDevice, s));
  if (in_.world > 1) {
    const AgPiece pc{dv, dv + n4, 0, 0, 0, (long long)(n4 * 4), int(n4 * 4)};
    comm_->gather_rows(&pc, 1, 1, s, false);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(dv + n4, dv, n4 * 4, cudaMemcpyDeviceToDevice, s));
  }
  CUDA_CHECK(cudaMemcpyAsync(t.data(), dv + n4, n4 * 4, cudaMemcpyDeviceToHost, s));  // rank 0's part
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaFree(dv));
  t.resize(n);
  const int nb = int(n) / (rmax + 1);
  for (int b = 1; b <= nb; b++)
    for (int r = b; r <= rmax; r++)
      if (!(t[size_t(b - 1) * (rmax + 1) + r] > 0.f)) qlog::fail("dspark", "round_cost: ms(B %d, R %d) ≤ 0", b, r);
  rcost_ = t, rcost_rmax_ = rmax;
}

// ---- the engine's seam (model/layer.h DraftIface): DsvDraft on the target's caches, head and steps ----------------------
namespace {

class DsparkSeam final : public DraftIface {
 public:
  explicit DsparkSeam(const DraftInit& di) : max_rows_(di.max_rows) {
    DsvDraft::Init in;
    in.rank = di.rank, in.world = di.world, in.comm = di.pc, in.slots = di.slots, in.embed = di.embed;
    in.head_w = di.head_w;
    // the table's rule for the drafter's experts (tools/tensor_table.py: own:r = EP, d1 = TP), as model.cc's for the
    // target's
    const std::string k = "mtp.0.ffn.experts.0.w1.trellis";
    if (!di.w->has(k)) qlog::fail("dspark", "%s: not in the tensor table", k.c_str());
    in.moe_split = di.w->info(k).tp.rfind("own:", 0) == 0 ? kMoeEP : kMoeTP;
    d_.load(*di.w, in, DsvDraft::Hooks{di.head}, di.s);
    CUDA_CHECK(cudaMalloc(&pos_, size_t(std::max(1, di.max_rows)) * 2 * sizeof(int)));
    slot_ = pos_ + std::max(1, di.max_rows);
  }
  ~DsparkSeam() override { cudaFree(pos_); }
  void kinds(Caches& c) override { kind_ = c.ring_kind("draft ring", kDspRow, kDrStages, kDspRingRows); }
  int ring_kind() const override { return kind_; }
  void views(Caches& c) override {
    RingView v[kDrStages];
    for (int i = 0; i < kDrStages; i++) v[i] = c.ring(kind_, i);
    d_.rings(v);
  }
  void ctx(const bf16* mh, const CsaRow* rows, int n, cudaStream_t s) override {
    if (n <= 0) return;
    if (n > max_rows_) qlog::fail("dspark", "ctx of %d rows (at most %d)", n, max_rows_);
    glue::pos_slot(rows, n, pos_, slot_, s);
    d_.ctx_dev(mh, 3L * kHidden, n, pos_, slot_, s);
  }
  void ctx_mp(const bf16* mh, const CsaRow* rows, int n, cudaStream_t s) override {  // (P4991)
    if (n <= 0) return;
    if (n > max_rows_) qlog::fail("dspark", "ctx_mp of %d rows (at most %d)", n, max_rows_);
    glue::pos_slot(rows, n, pos_, slot_, s);
    d_.ctx_mp(mh, 3L * kHidden, n, s);
  }
  int ctx_gather(PComm& pc, int n, cudaStream_t s, bool async) override { return d_.ctx_gather(pc, n, s, async); }
  void ctx_rest(int n, cudaStream_t s) override {
    if (n > 0) d_.ctx_rest(n, pos_, slot_, s);
  }
  void draft(const std::vector<SpecSeq*>& q, Spec* sp, long max_pos, cudaStream_t s) override {
    d_.draft(q, sp, max_pos, s);
  }
  std::vector<int> lengths(const std::vector<SpecSeq*>& q) const override { return d_.lengths(q); }
  void set_gate(float g) override { d_.set_gate(g); }
  void round_cost(const std::vector<float>& ms, int rmax, cudaStream_t s) override { d_.round_cost(ms, rmax, s); }
  int drafts() const override { return kDspBlock; }
  const float* dbg_base(int* rows) const override {
    *rows = d_.dbg_rows();
    return d_.dbg_base();
  }
  size_t bytes() const override { return size_t(d_.weight_gib() * 1073741824.0); }

 private:
  DsvDraft d_;
  int kind_ = -1, max_rows_ = 0;
  int *pos_ = nullptr, *slot_ = nullptr;  // ctx rows' positions / slots [max_rows] (from the step's CsaRow)
};

}  // namespace

std::unique_ptr<DraftIface> make_dspark(const DraftInit& di) {
  static_assert(kDspBlock == kDrBlock && kDspRow == kWinRowBytes && kDspRingRows == kWinRing,
                "dspark.h shapes = consts.h");
  return std::make_unique<DsparkSeam>(di);
}

}  // namespace PLUS_NS
