// load.cu — moe.h moe_load (host code): one MoE's router and this rank's experts from the tensor table
// (tools/tensor_table.py's rules: gate.* rep; EP: the rank's experts whole, own:r; TP: w1 / w3 trellis d1 + svh d0 +
// suh rep, w2 trellis d0 + suh d0 + svh rep). Experts are read in batches (Weights::read_many), uploaded as stored
// and packed on the device (moe_pack), each at its own width (the widths from the trellis shapes: 16·K int16 a tile;
// w1 and w3 must agree).
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "core/log.h"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

namespace {
constexpr int32_t kMul1 = int32_t(0x83DCD12Du);  // the mul1 codebook's multiplier (the checkpoint's `mul1` scalar)
constexpr int kBatch = 16;                         // experts a read / upload batch

std::vector<uint8_t> get(const Weights& w, const std::string& n, size_t expect) {
  if (!w.has(n)) qlog::fail("moe", "%s: not in the tensor table", n.c_str());
  auto b = w.slice(n);
  if (expect && b.size() != expect)
    qlog::fail("moe", "%s: %zu bytes on rank %d, expected %zu", n.c_str(), b.size(), w.rank(), expect);
  return b;
}
void need(const Weights& w, const std::string& n, size_t expect) {
  if (!w.has(n)) qlog::fail("moe", "%s: not in the tensor table", n.c_str());
  const size_t b = w.local_bytes(n);
  if (b != expect) qlog::fail("moe", "%s: %zu bytes on rank %d, expected %zu", n.c_str(), b, w.rank(), expect);
}
}  // namespace

void moe_load(const Weights& w, const std::string& prefix, const MoeCfg& c, bool vl, MoeW& W,
              std::vector<void*>& allocs, cudaStream_t s) {
  if (!moe_cfg_ok(c.E, c.K) || (c.split != kMoeEP && c.split != kMoeTP))
    qlog::fail("moe", "%s: config E %d K %d split %d", prefix.c_str(), c.E, c.K, c.split);
  if (w.world() != kMoeWorld || w.rank() != c.rank)
    qlog::fail("moe", "%s: table for rank %d of %d, config rank %d of %d", prefix.c_str(), w.rank(), w.world(), c.rank,
               kMoeWorld);
  const int E = c.E, ne = c.ne(), e0 = c.e0(), ni = c.ni();
  auto dev = [&](size_t n) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 16)));
    allocs.push_back(p);
    return p;
  };
  auto put = [&](const void* h, size_t n) {
    void* d = dev(n);
    CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
    return d;
  };
  CUDA_CHECK(cudaStreamSynchronize(s));
  W = MoeW{};
  W.c = c;
  {  // router: gate.weight bf16 [E, 5120] (already one expert a row)
    const auto g = get(w, prefix + "gate.weight", size_t(E) * kMoeH * 2);
    W.router = static_cast<const bf16*>(put(g.data(), g.size()));
    const auto b = get(w, prefix + "gate.bias", size_t(E) * 4);
    W.bias = static_cast<const float*>(put(b.data(), b.size()));
    if (vl) {
      const auto v = get(w, prefix + "gate.bias_vl", size_t(E) * 4);
      W.bias_vl = static_cast<const float*>(put(v.data(), v.size()));
    }
  }
  auto ex = [&](int e, const char* m, const char* part) {
    return prefix + "experts." + std::to_string(e) + "." + m + "." + part;
  };
  // every local expert's widths from its slices' shapes (w1 / w3 [320, ni/16, 16 K], w2 [ni/16, 320, 16 K] int16;
  // K 2.5 / 3 / 3.5 / 4 → k2 = 2 K = shape[2] / 8; plan-2.8-pe.json says the same — the pack's check)
  std::vector<int> ku(ne), kd(ne);
  for (int le = 0; le < ne; ++le) {
    const int e = e0 + le;
    const auto s1 = w.local_shape(ex(e, "w1", "trellis")), s3 = w.local_shape(ex(e, "w3", "trellis"));
    const auto s2 = w.local_shape(ex(e, "w2", "trellis"));
    auto bad = [&](const std::vector<int64_t>& v, int64_t a, int64_t b) {
      return v.size() != 3 || v[0] != a || v[1] != b || v[2] % 8;
    };
    if (bad(s1, kMoeH / 16, ni / 16) || bad(s3, kMoeH / 16, ni / 16) || bad(s2, ni / 16, kMoeH / 16))
      qlog::fail("moe", "%s expert %d: trellis slices are not w1 / w3 [320, %d, 16 K], w2 [%d, 320, 16 K] (split %s)",
                 prefix.c_str(), e, ni / 16, ni / 16, c.split == kMoeEP ? "EP" : "TP");
    if (s1[2] != s3[2])
      qlog::fail("moe", "%s expert %d: w1 %.2f / w3 %.2f bits — the gate | up kernels take one width", prefix.c_str(),
                 e, s1[2] / 16.0, s3[2] / 16.0);
    ku[le] = int(s1[2] / 8), kd[le] = int(s2[2] / 8);
    if (!moe_k2_any(ku[le]) || !moe_k2_any(kd[le]))
      qlog::fail("moe", "%s expert %d: widths up %.2f / down %.2f bits — the kernels take K 2.5 / 3 / 3.5 / 4",
                 prefix.c_str(), e, ku[le] / 2.0, kd[le] / 2.0);
  }
  // the experts back to back in local id order: gu = w1 | w3 at its width, d = w2
  std::vector<uint2> eu(ne), ed(ne);
  size_t wu = 0, wd = 0;
  for (int le = 0; le < ne; ++le) {
    eu[le] = make_uint2(uint32_t(wu), uint32_t(ku[le]));
    ed[le] = make_uint2(uint32_t(wd), uint32_t(kd[le]));
    wu += 2 * moe_q_words(ni, ku[le]), wd += moe_q_words(ni, kd[le]);
    if (wu > size_t(UINT32_MAX) || wd > size_t(UINT32_MAX)) qlog::fail("moe", "%s: offsets past 32 bits", prefix.c_str());
  }
  uint32_t* gu = static_cast<uint32_t*>(dev(wu * 4));  // stored bytes = packed bytes
  uint32_t* dd = static_cast<uint32_t*>(dev(wd * 4));
  const size_t ub = moe_q_words(ni, *std::max_element(ku.begin(), ku.end())) * 4;  // one matrix's staging slot
  const size_t db = moe_q_words(ni, *std::max_element(kd.begin(), kd.end())) * 4;
  std::vector<uint16_t> suh1(size_t(ne) * kMoeH), suh3(size_t(ne) * kMoeH), svh1(size_t(ne) * ni),
      svh3(size_t(ne) * ni), suh2(size_t(ne) * ni), svh2(size_t(ne) * kMoeH);
  std::vector<uint8_t> h1(kBatch * ub), h3(kBatch * ub), h2(kBatch * db);
  std::vector<int32_t> mul(3 * kBatch);
  int16_t *d1 = nullptr, *d3 = nullptr, *d2 = nullptr;
  CUDA_CHECK(cudaMalloc(&d1, kBatch * ub));
  CUDA_CHECK(cudaMalloc(&d3, kBatch * ub));
  CUDA_CHECK(cudaMalloc(&d2, kBatch * db));
  for (int b0 = 0; b0 < ne; b0 += kBatch) {
    const int nb = std::min(kBatch, ne - b0);
    std::vector<Weights::Job> jobs;
    for (int i = 0; i < nb; ++i) {
      const int le = b0 + i, e = e0 + le;
      need(w, ex(e, "w1", "trellis"), moe_q_words(ni, ku[le]) * 4);
      need(w, ex(e, "w3", "trellis"), moe_q_words(ni, ku[le]) * 4);
      need(w, ex(e, "w2", "trellis"), moe_q_words(ni, kd[le]) * 4);
      need(w, ex(e, "w1", "suh"), kMoeH * 2), need(w, ex(e, "w3", "suh"), kMoeH * 2);
      need(w, ex(e, "w1", "svh"), size_t(ni) * 2), need(w, ex(e, "w3", "svh"), size_t(ni) * 2);
      need(w, ex(e, "w2", "suh"), size_t(ni) * 2), need(w, ex(e, "w2", "svh"), kMoeH * 2);
      for (const char* m : {"w1", "w3", "w2"}) need(w, ex(e, m, "mul1"), 4);
      jobs.push_back({ex(e, "w1", "trellis"), h1.data() + i * ub});
      jobs.push_back({ex(e, "w3", "trellis"), h3.data() + i * ub});
      jobs.push_back({ex(e, "w2", "trellis"), h2.data() + i * db});
      jobs.push_back({ex(e, "w1", "suh"), suh1.data() + size_t(le) * kMoeH});
      jobs.push_back({ex(e, "w3", "suh"), suh3.data() + size_t(le) * kMoeH});
      jobs.push_back({ex(e, "w1", "svh"), svh1.data() + size_t(le) * ni});
      jobs.push_back({ex(e, "w3", "svh"), svh3.data() + size_t(le) * ni});
      jobs.push_back({ex(e, "w2", "suh"), suh2.data() + size_t(le) * ni});
      jobs.push_back({ex(e, "w2", "svh"), svh2.data() + size_t(le) * kMoeH});
      jobs.push_back({ex(e, "w1", "mul1"), &mul[3 * i]});
      jobs.push_back({ex(e, "w3", "mul1"), &mul[3 * i + 1]});
      jobs.push_back({ex(e, "w2", "mul1"), &mul[3 * i + 2]});
    }
    w.read_many(jobs);
    for (int i = 0; i < 3 * nb; ++i)
      if (mul[i] != kMul1)
        qlog::fail("moe", "%s expert %d: mul1 %d is not the mul1 codebook's", prefix.c_str(), e0 + b0 + i / 3, mul[i]);
    // on s, the pack's stream (a legacy-stream pageable copy can land after the pack on a non-blocking s: Ergo's lesson)
    CUDA_CHECK(cudaMemcpyAsync(d1, h1.data(), nb * ub, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d3, h3.data(), nb * ub, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d2, h2.data(), nb * db, cudaMemcpyHostToDevice, s));
    for (int i = 0; i < nb; ++i) {
      const int le = b0 + i;
      moe_pack(ni, ku[le], kd[le], d1 + i * ub / 2, d3 + i * ub / 2, d2 + i * db / 2, gu + eu[le].x, dd + ed[le].x, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));  // the staging is reused
  }
  cudaFree(d1), cudaFree(d3), cudaFree(d2);
  W.gu = gu, W.d = dd;
  W.eu = static_cast<const uint2*>(put(eu.data(), eu.size() * sizeof(uint2)));
  W.ed = static_cast<const uint2*>(put(ed.data(), ed.size() * sizeof(uint2)));
  W.suh1 = static_cast<const half*>(put(suh1.data(), suh1.size() * 2));
  W.suh3 = static_cast<const half*>(put(suh3.data(), suh3.size() * 2));
  W.svh1 = static_cast<const half*>(put(svh1.data(), svh1.size() * 2));
  W.svh3 = static_cast<const half*>(put(svh3.data(), svh3.size() * 2));
  W.suh2 = static_cast<const half*>(put(suh2.data(), suh2.size() * 2));
  W.svh2 = static_cast<const half*>(put(svh2.data(), svh2.size() * 2));
}

}  // namespace PLUS_NS
