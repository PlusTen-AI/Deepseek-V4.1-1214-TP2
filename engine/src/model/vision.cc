// vision.cc — DeepSeek-V4.1-Flash-1214's vision tower on this rank (vision.h has the forward and its source; the ops'
// float operations in kernels/vision/tower.h).
#include "model/vision.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "core/log.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
const std::string V = "vision.", A = "aligner.";
constexpr size_t kAlign = 256;
size_t up(size_t b) { return (b + kAlign - 1) / kAlign * kAlign; }
constexpr int kTileCap = vis::kMaxPatches / vit::kQTile + 1;
}  // namespace

bool Vision::present(const Weights& w) {
  const std::string n = V + "patch_embed.proj.weight";
  return w.has(n) && w.local_bytes(n) > 0;
}

void* Vision::own(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
  allocs_.push_back(p);
  obytes_ += bytes;
  return p;
}

const bf16* Vision::vec(const Weights& W, const std::string& name, size_t elems) {
  if (!W.has(name)) qlog::fail("vision", "%s: not in the tensor table", name.c_str());
  const auto& ti = W.info(name);
  if (ti.dtype != "BF16") qlog::fail("vision", "%s: dtype %s (bf16 expected)", name.c_str(), ti.dtype.c_str());
  const auto b = W.slice(name);
  if (b.size() != elems * 2)
    qlog::fail("vision", "%s: %zu bytes on this rank, expected %zu (replicated)", name.c_str(), b.size(), elems * 2);
  void* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, b.size()));
  allocs_.push_back(d);
  wbytes_ += b.size();
  CUDA_CHECK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
  return static_cast<const bf16*>(d);
}

// <m>.weight [n][k] and <m>.bias [n] (bf16, replicated) → a Lin [n][kp]: row i = the weight's row, its bias at column k,
// zeros to kp (the input rows carry 1.0 at k: tower.h's bias columns)
Lin Vision::lin_bias(const Weights& W, const std::string& m, int n, int k, int kp) {
  std::vector<int64_t> sh, bs;
  const auto w = W.slice(m + ".weight", &sh);
  const auto b = W.slice(m + ".bias", &bs);
  if (W.info(m + ".weight").dtype != "BF16" || W.info(m + ".bias").dtype != "BF16" ||
      sh != std::vector<int64_t>{n, k} || bs != std::vector<int64_t>{n})
    qlog::fail("vision", "%s: shape / dtype (bf16 [%d, %d] + [%d] expected, replicated)", m.c_str(), n, k, n);
  std::vector<uint16_t> host(size_t(n) * kp, 0);
  const uint16_t* wp = reinterpret_cast<const uint16_t*>(w.data());
  const uint16_t* bp = reinterpret_cast<const uint16_t*>(b.data());
  for (int i = 0; i < n; i++) {
    uint16_t* d = host.data() + size_t(i) * kp;
    std::memcpy(d, wp + size_t(i) * k, size_t(k) * 2);
    d[k] = bp[i];
  }
  Lin L = lin_make(WMat::BF16, n, kp, reinterpret_cast<const uint8_t*>(host.data()), nullptr);
  lins_.push_back(L);
  wbytes_ += size_t(L.npad) * L.k * 2;
  return L;
}

Lin Vision::plain(const Weights& W, const std::string& name, int n, int k) {
  if (W.info(name).dtype != "BF16" || W.local_shape(name) != std::vector<int64_t>{n, k})
    qlog::fail("vision", "%s: shape / dtype (bf16 [%d, %d] expected, replicated)", name.c_str(), n, k);
  Lin L = lin_upload(W, {name});
  lins_.push_back(L);
  wbytes_ += size_t(L.npad) * L.k * 2;
  return L;
}

Vision::Vision(const Init& in) : s_(in.s), stage_rows_(in.stage_rows) {
  const Weights& W = *in.w;
  if (!present(W)) qlog::fail("vision", "the tensor table does not place vision.* on this rank");
  if (stage_rows_ <= 0) qlog::fail("vision", "init: stage rows %d", stage_rows_);
  patch_ = lin_bias(W, V + "patch_embed.proj", vis::kDim, vis::kPatchFeat, vis::kPatchLd);
  B_.resize(vis::kDepth);
  for (int i = 0; i < vis::kDepth; i++) {
    const std::string p = V + "blocks." + std::to_string(i) + ".";
    Block& b = B_[i];
    b.qkv = lin_bias(W, p + "attn.wqkv", vis::kQkv, vis::kDim, vis::kNormLd);
    b.o = lin_bias(W, p + "attn.wo", vis::kDim, vis::kDim, vis::kNormLd);
    b.w1 = plain(W, p + "mlp.w1.weight", vis::kGateUp, vis::kDim);
    b.w2 = plain(W, p + "mlp.w2.weight", vis::kDim, vis::kInter);
    b.n1 = vec(W, p + "norm1.weight", vis::kDim);
    b.n2 = vec(W, p + "norm2.weight", vis::kDim);
  }
  if (W.has(V + "blocks." + std::to_string(vis::kDepth) + ".norm1.weight"))
    qlog::fail("vision", "more than %d tower blocks in the table", vis::kDepth);
  norm_ = vec(W, V + "norm.weight", vis::kDim);
  aw1_ = lin_bias(W, A + "w1", vis::kOut, vis::kAlignIn, vis::kAlignLd);
  aw2_ = lin_bias(W, A + "w2", vis::kOut, vis::kOut, vis::kOutLd);
  start_ = vec(W, "image_start", vis::kOut);
  newline_ = vec(W, "image_newline", vis::kOut);
  end_ = vec(W, "image_end", vis::kOut);

  // the call's buffers: donors first (largest first, first fit), the rest of its own. Aliases after the tower: the
  // aligner's input in Q3, its w1 out in G, the GELU rows in H, its w2 out in A.
  const size_t P = vis::kMaxPatches;
  struct Need {
    void** p;
    size_t bytes;
  };
  std::vector<Need> need = {{reinterpret_cast<void**>(&R_), P * vis::kDim * 2},
                            {reinterpret_cast<void**>(&A_), P * vis::kDim * 2},
                            {reinterpret_cast<void**>(&N_), P * vis::kNormLd * 2},
                            {reinterpret_cast<void**>(&Q3_), P * vis::kQkv * 2},
                            {reinterpret_cast<void**>(&O_), P * vis::kNormLd * 2},
                            {reinterpret_cast<void**>(&G_), size_t(kMlpRows) * vis::kGateUp * 2},
                            {reinterpret_cast<void**>(&H_), size_t(kMlpRows) * vis::kInter * 2}};
  static_assert(size_t(vis::kMaxPatches) * vis::kQkv >= size_t(vis::kMaxSpan) * vis::kAlignLd, "aligner input in Q3");
  static_assert(size_t(kMlpRows) * vis::kGateUp >= size_t(vis::kMaxSpan) * vis::kOut, "aligner w1 out in G");
  static_assert(size_t(kMlpRows) * vis::kInter >= size_t(vis::kMaxSpan) * vis::kOutLd, "GELU rows in H");
  static_assert(size_t(vis::kMaxPatches) * vis::kDim >= size_t(vis::kMaxSpan) * vis::kOut, "aligner w2 out in A");
  std::sort(need.begin(), need.end(), [](const Need& a, const Need& b) { return a.bytes > b.bytes; });
  std::vector<std::pair<char*, size_t>> dn;
  for (auto& [p, b] : in.donors) {
    char* a = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + kAlign - 1) / kAlign * kAlign);
    const size_t skip = size_t(a - static_cast<char*>(p));
    if (p && b > skip) dn.push_back({a, b - skip});
  }
  std::sort(dn.begin(), dn.end(), [](auto& a, auto& b) { return a.second > b.second; });
  size_t in_donors = 0, own_calls = 0;
  for (auto& x : need) {
    bool placed = false;
    for (auto& d : dn)
      if (d.second >= x.bytes) {
        *x.p = d.first;
        const size_t u = std::min(d.second, up(x.bytes));
        d.first += u, d.second -= u, in_donors += x.bytes, placed = true;
        break;
      }
    if (!placed) *x.p = own(x.bytes), own_calls += x.bytes;
  }
  // persistent: the pixels, the tiles, the output, the staging rows, the tables
  pix_ = static_cast<uint8_t*>(own(P * vis::kPatchFeat));
  tiles_ = static_cast<int*>(own(size_t(kTileCap) * 16));
  out_ = static_cast<bf16*>(own(size_t(kMaxSpan) * vis::kOut * 2));
  stage_ = static_cast<bf16*>(own(size_t(stage_rows_) * vis::kOut * 2));
  table_ = static_cast<bf16*>(own(256 * 2));
  inv_ = static_cast<float*>(own(16 * 4));
  uint16_t t[256];
  vis::pixel_table(t);
  CUDA_CHECK(cudaMemcpy(table_, t, sizeof t, cudaMemcpyHostToDevice));
  vis::rope_freqs(inv_, s_);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  const double G = 1073741824.0;
  qlog::ok("vision", "tower %d blocks + aligner, replicated · weights %.3f GiB · own buffers %.3f GiB (out, staging %d "
           "rows, pixels%s) · %.3f GiB of the call's buffers in the prefill activations", vis::kDepth, wbytes_ / G,
           obytes_ / G, stage_rows_, own_calls ? (", " + std::to_string(own_calls >> 20) + " MiB of the call's").c_str() : "",
           in_donors / G);
}

Vision::~Vision() {
  cudaDeviceSynchronize();
  for (auto& L : lins_) lin_free(L);
  for (void* p : allocs_) cudaFree(p);
  for (auto& [n, t] : taps_v_)
    if (t.d) cudaFree(t.d);
}

void Vision::lin(const Lin& L, const bf16* x, bf16* y, int M) {
  for (int m0 = 0; m0 < M; m0 += kMaxRows)
    lin_forward(L, x + size_t(m0) * L.k, y + size_t(m0) * L.n, std::min(kMaxRows, M - m0), s_, LinCopy::kBf16);
}

void Vision::tap(const std::string& name, const bf16* src, long rows, long cols) {
  if (!taps_on_) return;
  Tap* t = nullptr;
  for (auto& [n, x] : taps_v_)
    if (n == name) t = &x;
  if (!t) taps_v_.push_back({name, Tap{}}), t = &taps_v_.back().second;
  const size_t bytes = size_t(rows) * cols * 2;
  if (t->cap < bytes) {
    if (t->d) CUDA_CHECK(cudaFree(t->d));
    CUDA_CHECK(cudaMalloc(&t->d, bytes));
    t->cap = bytes;
  }
  t->shape = {rows, cols};
  CUDA_CHECK(cudaMemcpyAsync(t->d, src, bytes, cudaMemcpyDeviceToDevice, s_));
}

std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> Vision::taps() const {
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> v;
  for (auto& [n, t] : taps_v_) v.push_back({n, {t.d, t.shape}});
  return v;
}

void Vision::encode(const uint8_t* rgb, int H, int W) {
  out_n_ = 0;
  if (!rgb || H < vis::kPatch || W < vis::kPatch || H % vis::kPatch || W % vis::kPatch)
    throw std::invalid_argument("vision: image " + std::to_string(W) + "x" + std::to_string(H) +
                                " px (a multiple of 14 each way: server/media.py's padded image)");
  const int nvh = H / vis::kPatch, nvw = W / vis::kPatch, P = nvh * nvw;
  const int nlh = (nvh + vis::kDown - 1) / vis::kDown, nlw = (nvw + vis::kDown - 1) / vis::kDown, L = nlh * nlw;
  const int R = nlh * (nlw + 1) + 2;
  if (P > kMaxPatches || R > kMaxSpan)
    throw std::invalid_argument("vision: image " + std::to_string(W) + "x" + std::to_string(H) + " px is " +
                                std::to_string(P) + " patches / " + std::to_string(R) + " span rows (at most " +
                                std::to_string(kMaxPatches) + " / " + std::to_string(kMaxSpan) + ")");
  int tiles[4 * kTileCap];
  const int nt = vit::attn_tiles(&P, 1, tiles, kTileCap);
  CUDA_CHECK(cudaMemcpyAsync(tiles_, tiles, size_t(nt) * 16, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(pix_, rgb, size_t(P) * vis::kPatchFeat, cudaMemcpyHostToDevice, s_));
  // patches (in N, rows of kPatchLd) → the patch embedding → r
  vis::pixels(pix_, nvh, nvw, table_, N_, s_);
  lin(patch_, N_, R_, P);
  tap("embed", R_, P, vis::kDim);
  vis::bias_col(O_, P, vis::kNormLd, vis::kDim, s_);  // wo's bias column (vit::attn writes the first 1024)
  vit::AttnShape sh{vis::kHeads, vis::kQkv, vis::kDim, 2 * vis::kDim, vis::kNormLd};
  sh.p32 = patch::on(patch::vit_p32);  // P901: P to ~16 bits (the official tower's fp32 math SDPA)
  sh.p16 = patch::on(patch::vit_p16);  // P902: P fp16 and V fp16, one PV MMA (wins over P901)
  vis::rms(R_, nullptr, B_[0].n1, N_, vis::kNormLd, P, s_);
  for (int i = 0; i < vis::kDepth; i++) {
    const Block& b = B_[i];
    const bool last = i + 1 == vis::kDepth;
    lin(b.qkv, N_, Q3_, P);
    vis::rope(Q3_, P, nvw, inv_, s_);
    vit::attn(sh, Q3_, O_, tiles_, nt, s_);
    lin(b.o, O_, A_, P);
    vis::rms(R_, A_, b.n2, N_, vis::kDim, P, s_);
    for (int r0 = 0; r0 < P; r0 += kMlpRows) {  // the MLP in passes (the gate ‖ up buffer)
      const int m = std::min(kMlpRows, P - r0);
      lin(b.w1, N_ + size_t(r0) * vis::kDim, G_, m);
      vis::swiglu(G_, H_, m, s_);
      lin(b.w2, H_, A_ + size_t(r0) * vis::kDim, m);
    }
    // r += the MLP, then the next block's norm1 (rows with the bias column) or the tower's final norm
    vis::rms(R_, A_, last ? norm_ : B_[i + 1].n1, N_, last ? vis::kDim : vis::kNormLd, P, s_);
    if (taps_on_) tap("block" + std::to_string(i), R_, P, vis::kDim);
  }
  tap("norm", N_, P, vis::kDim);
  // the aligner: 3 × 3 cells → w1 → GELU → w2 (buffers of the tower's: vision.h)
  bf16 *U = Q3_, *Y1 = G_, *GL = H_, *Y2 = A_;
  vis::unfold(N_, nvh, nvw, U, s_);
  lin(aw1_, U, Y1, L);
  vis::gelu(Y1, GL, L, s_);
  lin(aw2_, GL, Y2, L);
  tap("aligner", Y2, L, vis::kOut);
  vis::span(Y2, nlh, nlw, start_, newline_, end_, out_, s_);
  tap("span", out_, R, vis::kOut);
  out_n_ = R;
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the caller's pixels, the host tiles above)
}

void Vision::stage(int r0, int n, int d0) {
  if (r0 < 0 || n < 0 || r0 + n > out_n_ || d0 < 0 || d0 + n > stage_rows_)
    throw std::invalid_argument("vision: stage rows [" + std::to_string(r0) + ", +" + std::to_string(n) + ") → " +
                                std::to_string(d0) + " (out " + std::to_string(out_n_) + " rows, staging " +
                                std::to_string(stage_rows_) + ")");
  if (n)
    CUDA_CHECK(cudaMemcpyAsync(stage_ + size_t(d0) * vis::kOut, out_ + size_t(r0) * vis::kOut, size_t(n) * vis::kOut * 2,
                               cudaMemcpyDeviceToDevice, s_));
}

}  // namespace PLUS_NS
