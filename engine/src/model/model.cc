// model.cc — the DeepSeek-V4.1-Flash-1214 engine on this rank (contract: model.h): weights, caches (core/cache), the op
// table (core/program: the eager plan is the forward), the step's inputs and scheduling, the Engram store's requests,
// the head, the speculative target.
//
// The op table, per layer in model.py's eager order (Transformer.forward 1245-1276, Block.forward 970-996, Attention
// 766-791, MoE 891-906; every kernel row-wise and deterministic):
//   pre     rope       the step's RoPE tables (window θ 10,000 · compressed θ 160,000 YaRN · a group's first position)
//           embed      embed[ids] (replicated table; the vision rows' given embeddings over theirs)
//   layer   hc.attn    the boundary into the attention: layer 0 MODE 2 (R = [e, e, e, e]); else MODE 3 — the post of the
//                      previous MoE output y and the collapse with its FFN pre → x = attn_norm(…). Layers 1 / 14 (Engram):
//                      hc.post (that post alone) → eng.fetch (wait for the store, this rank's rows H2D) → eng.rows (the
//                      rows' all-gather) → eng.wkv (pack, decode: this rank's half of wkv) → eng.kv (decode: the halves'
//                      all-gather) → eng.gate (prefill: wkv in passes and the gate; decode: the gate) → hc.attn (MODE 0
//                      on the stored R). Layers 37 … 39: the drafter's main_hidden (the mean of R) after it
//           attn.q     qr = q_norm(wq_a x), q = wq_b qr (this rank's 32 heads) + RoPE; kv = wkv x → kv_norm, RoPE, FP8
//                      (the staged window rows)
//           cmp        kv sources (2, 8, 14: ratio 2; 20: ratio 1): the compressor (every row of the step, also under
//                      P4600) → compressed rows + index keys (FP4), the open-group records
//           idx        index sources (2, 8, 14, 20, 24, 28, 32, 36): wq_b_idx(qr), weights_proj(x) → the indexer's picks
//                      (20: candidate blocks; 24 … 36 inside them); the other layers keep the latest picks
//           attn.core  the latent attention over the window + the picked compressed rows, sink → o (inverse RoPE), the
//                      ring takes the step's window rows
//           attn.o     wo_a (this rank's 4 group slices) → wo_b (its input half) → fp32 partial → all-reduce
//           attn.y     y = bf16(the sum)                                    (RowParallelLinear: fp32 AR, then bf16)
//           hc.ffn     MODE 3: post of y, the collapse with this layer's attention pre → x = ffn_norm(…)
//           shared     the shared expert's half (w1, w3 → clamped SwiGLU → w2: an fp32 partial) — a side op (decode)
//           moe        router + routed experts (K1) + the shared partial → fp32 → all-reduce
//           ffn.y      y = bf16(the sum)
//   post    hc.last    post of layer 39's MoE output, the collapse with its FFN pre, norm.weight → the head's rows
//           head       the logit rows → this rank's vocabulary half (EXL3 6, fp32), penalties; the gather follows
// Collectives a layer: the attention's fp32 all-reduce, the MoE's (routed + shared) fp32 all-reduce; layers 1 / 14 one
// row gather of the Engram segments (+ decode: one of the wkv halves); the head's gather.
// Scheduling (each a patch over the eager plan, the same bits): P201 step_graph (decode-kind ≤ 128 rows, no taps), P383
// parts, the Engram fetch / pack + wkv and the shared expert on side streams (decode), P260 pf_lanes (one prompt of ≥
// 2048 rows: two lanes; the experts and the Engram one call over the chunk), P4600 pf_replay (layers 20 … 39 on the
// step's tail rows: model.h), P4617 pf_ffn_ab (lanes: the MoE combine lane by lane, lane 1's shared expert after the
// experts), P4618 pf_tail_ab (lanes: layers 20 … 39's rows in lanes of their own — rows_of).
#include "model/model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <malloc.h>
#include <map>
#include <stdexcept>
#include <thread>
#include <unistd.h>

#include "core/iface.h"
#include "core/log.h"
#include "core/mem.h"
#include "core/stage.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "kernels/vision/tower.h"
#include "model/patches.h"
#include "model/vision.h"

namespace PLUS_NS {

namespace {
constexpr int kCall = 8192;      // rows a step at most (a prefill chunk: the MoE / mHC / EXL3 calls' limit)
constexpr int kGraphRows = 128;  // decode-path steps (P201's graphs, P530) — the decode-kind MoE's call limit
constexpr long kSlack = 64;      // positions mapped past a reservation
constexpr int kEngPass = 2048;   // prefill: the Engram's wkv + gate in passes of this many rows (kv [2048][25600])
constexpr int kReplayL0 = 20;    // P4600: the first layer that runs the step's tail only
constexpr int kTailLane = 640;   // P4618: the tail's last lane (rows; lane 0 the replay rows before it)
// P4630: the rows a prompt step reads after a marked fill — at this many its layer 20's first replay row (end − 128 −
// 19 · 127) is its own first row: no layer ≥ 20 of it reads a ring row below it (2,541)
constexpr int kOpenRows = kWindow + (kLayers - 1 - kReplayL0) * (kWindow - 1);
constexpr int kSides = 3;        // side streams the decode plans use (the Engram fetch / wkv, the shared expert)
constexpr int kEngSets = Engine::kEngHostSets;  // the Engram's host sets (model.h: the arrays' size)
constexpr int kSeg = engram::kCols / kWorld * engram::kRowBytes;  // 3,168 B: one row's segment on one rank
constexpr size_t kH2 = size_t(kHidden) * 2, kR2 = size_t(kHc) * kHidden * 2;  // a bf16 row · an R row
constexpr size_t kRingB = size_t(kWinRing) * kWinRowBytes;  // one slot's ring of one layer (the drafter's alike)
constexpr size_t kRecB = size_t(kCsaStateFloats) * 4;      // one slot's open-group record page of one ratio-2 source

POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  o.sp = false;  // P261 sequence parallel: only where the layer loop names it (layers 0 … 19 — bounded replay clips
                 // the rows of 20 … 39 inside the calls)
  return o;
}
LoadMem g_mem;
void mark(const char* what) { g_mem.mark(what); }
// the gate's tap stages (tools/ref/dsv41_ref.py's dump names), in Engine::tap() order: (name, bytes a row)
const std::vector<std::pair<std::string, int>> kTapStages = {
    {"engram", int(kR2)}, {"attn", int(kR2)}, {"ffn", int(kR2)}, {"pre_attn", 16}, {"pre_ffn", 16},
    {"topk", kIdxTop * 4}};
enum TapStage { kTEngram, kTAttn, kTFfn, kTPreA, kTPreF, kTTopk, kTStages };
std::string L(int i) { return "layers." + std::to_string(i) + "."; }
// the indexer's max_pos of a decode-kind step (its score grid, passes and dense-or-select path — host values a graph
// keeps): rounded up to 16K positions and part of the graph key, so a graph captured at one length is never replayed
// at another past its bucket (the lists stay exact: each row's own position bounds its entries) — GLM-5.3-Flash's rule
int pos_bucket(long p, long cap) { return int(std::min<long>(((p >> 14) + 1) << 14, cap)); }

// P760 ar_zc: the program's PComm (and the drafter's) — CommP's calls, but a decode all-reduce of the rows whose
// producer op wrote its partial into the zero-copy slot (ZarState stage 1, the same rows) issues nothing: its reader
// (attn.y / ffn.y) rings the call's chunks, waits for the peer's and writes y (Comm::zar_take). The plans are the base's
// (the same collective items, prefetch windows and stages); only this call is turned into nothing.
class ZarComm final : public PComm {
 public:
  ZarComm(Comm& c, ZarState& z) : p_(c), z_(z) {}
  int rank() const override { return p_.rank(); }
  int world() const override { return p_.world(); }
  int all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool async) override {
    if (z_.stage == 1 && buf == z_.buf) {
      if (!f32 || async || n != size_t(z_.M) * kHidden)
        qlog::fail("zar", "layer %d: the zero-copy rows' all-reduce of %zu elements (%d rows), f32 %d, async %d", z_.layer,
                   n, z_.M, int(f32), int(async));
      z_.stage = 2;
      return -1;
    }
    if (z_.stage) qlog::fail("zar", "an all-reduce while layer %d's zero-copy call is open", z_.layer);
    return p_.all_reduce(buf, n, f32, s, async);
  }
  int reduce_scatter(bf16* buf, size_t n, cudaStream_t s, bool async) override {
    return p_.reduce_scatter(buf, n, s, async);
  }
  int reduce_scatter_f32(float* buf, size_t n, cudaStream_t s, bool async) override {
    return p_.reduce_scatter_f32(buf, n, s, async);
  }
  int gather_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool async) override {
    return p_.gather_rows(p, np, M, s, async);
  }
  int exchange_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool async) override {
    return p_.exchange_rows(p, np, M, s, async);
  }
  void join(int t, cudaStream_t s) override { p_.join(t, s); }
  void async_cut(bool on) override { p_.async_cut(on); }
  void mark(const char* what, int i, cudaStream_t s) override { p_.mark(what, i, s); }

 private:
  CommP p_;
  ZarState& z_;
};
}  // namespace

std::vector<std::pair<std::string, int>> Engine::tap_names() {
  auto v = kTapStages;
  v.push_back({"hidden", int(kH2)});  // [n] rows (one "layer"): the final norm's output
  return v;
}

// ---- weights --------------------------------------------------------------------------------------------------------
void* Engine::dev_alloc(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
  dev_.push_back(p);
  return p;
}
template <class T>
T* Engine::dev_upload(const std::string& name, size_t expect, const Weights* w) {
  const Weights& W = w ? *w : *w_;
  if (!W.has(name)) qlog::fail("load", "%s: not in the tensor table", name.c_str());
  const auto b = W.slice(name);
  if (expect && b.size() != expect)
    qlog::fail("load", "%s: %zu bytes on rank %d, expected %zu", name.c_str(), b.size(), W.rank(), expect);
  T* d = static_cast<T*>(dev_alloc(b.size()));
  CUDA_CHECK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
  return d;
}
// an EXL3 linear's slice on this rank (the table's split: out → trellis d1 / svh d0, in → trellis d0 / suh d0, own: whole)
Exl3Lin Engine::load_exl3(const std::string& k, int in, int out, const Weights* w) {
  const Weights& W = w ? *w : *w_;
  for (const char* p : {".trellis", ".suh", ".svh", ".mul1"})
    if (!W.has(k + p)) qlog::fail("load", "%s%s: not in the tensor table", k.c_str(), p);
  const auto ts = W.local_shape(k + ".trellis");
  if (ts.size() != 3 || ts[2] % 16 || ts[2] / 16 < 4 || ts[2] / 16 > 8)
    qlog::fail("load", "%s.trellis: local shape is not [in/16, out/16, 16·bits], bits 4 … 8", k.c_str());
  Exl3Lin x;
  x.in = int(ts[0] * 16), x.out = int(ts[1] * 16), x.bits = int(ts[2] / 16), x.cb = kExl3Mul1;
  if (x.in != in || x.out != out)
    qlog::fail("load", "%s: %d × %d on rank %d, expected %d × %d", k.c_str(), x.in, x.out, W.rank(), in, out);
  x.trellis = dev_upload<uint16_t>(k + ".trellis", size_t(x.in) * x.out * x.bits / 8, w);
  x.suh = dev_upload<half>(k + ".suh", size_t(x.in) * 2, w);
  x.svh = dev_upload<half>(k + ".svh", size_t(x.out) * 2, w);
  return x;
}

void Engine::load_layer(int i) {
  Layer& l = L_[i];
  l.i = i, l.ratio = cmp_ratio(i), l.src = is_kv_source(i), l.isrc = is_index_source(i), l.cand = uses_candidates(i);
  l.eng = engram_index(i);
  const std::string p = L(i), a = p + "attn.";
  l.hca = mhc_upload(*w_, p, "attn", i == 0);
  l.hcf = mhc_upload(*w_, p, "ffn", false);
  l.wq_a = load_exl3(a + "wq_a", kHidden, kQLora);
  l.wq_b = load_exl3(a + "wq_b", kQLora, kQR);
  l.wkv = load_exl3(a + "wkv", kHidden, kHeadDim);
  for (int j = 0; j < kOGroupsR; j++)
    l.wo_a[j] = load_exl3(a + "wo_a.slice." + std::to_string(kOGroupsR * c_.rank + j), kOGroupIn, kOLora);
  l.wo_b = load_exl3(a + "wo_b", kOLoraR, kHidden);
  l.q_norm = dev_upload<bf16>(a + "q_norm.weight", size_t(kQLora) * 2);
  l.kv_norm = dev_upload<bf16>(a + "kv_norm.weight", size_t(kHeadDim) * 2);
  l.sink = dev_upload<float>(a + "attn_sink", size_t(kHeadsR) * 4);
  if (i < kReplayL0 && patch::on(patch::enc_cqsp)) {  // P4960: the peer rank's slices (its table's bytes)
    if (!peer_) peer_ = std::make_unique<Weights>(c_.model_dir, c_.table, 1 - c_.rank, c_.world);
    const int pr = 1 - c_.rank;
    l.cq_wq_b = load_exl3(a + "wq_b", kQLora, kQR, peer_.get());
    for (int j = 0; j < kOGroupsR; j++)
      l.cq_wo_a[j] = load_exl3(a + "wo_a.slice." + std::to_string(kOGroupsR * pr + j), kOGroupIn, kOLora, peer_.get());
    l.cq_wo_b = load_exl3(a + "wo_b", kOLoraR, kHidden, peer_.get());
    l.cq_sink = dev_upload<float>(a + "attn_sink", size_t(kHeadsR) * 4, peer_.get());
    l.cq = true;
  }
  if (l.src) {  // the compressor (bf16 as stored) and the index keys it owns
    const std::string c = a + "compressor.";
    l.cmp_kv = l.ratio == 2 ? lin_upload(*w_, {c + "wkv.weight", c + "wgate.weight"}) : lin_upload(*w_, {c + "wkv.weight"});
    if (l.cmp_kv.n != kHeadDim * l.ratio || l.cmp_kv.k != kHidden)
      qlog::fail("load", "%swkv: %d × %d", c.c_str(), l.cmp_kv.n, l.cmp_kv.k);
    l.cmp.norm = dev_upload<bf16>(c + "norm.weight", size_t(kHeadDim) * 2);
    l.cmp.wk = dev_upload<bf16>(a + "indexer.wk.weight", size_t(kIdxDim) * kHeadDim * 2);
    l.cmp.knorm = dev_upload<bf16>(a + "indexer.k_norm.weight", size_t(kIdxDim) * 2);
  }
  if (l.isrc) {
    l.iq_b = load_exl3(a + "indexer.wq_b", kQLora, kIdxHeads * kIdxDim);
    l.iwp = lin_upload(*w_, {a + "indexer.weights_proj.weight"});
    if (l.iwp.n != kIdxHeads || l.iwp.k != kHidden) qlog::fail("load", "%sindexer.weights_proj shape", a.c_str());
  }
  moe_load(*w_, p + "ffn.", MoeCfg{kExperts, kTopK, split_, c_.rank}, true, l.moe, dev_, s_);
  const std::string sh = p + "ffn.shared_experts.";
  l.sh_w1 = load_exl3(sh + "w1", kHidden, kSharedInterR);
  l.sh_w3 = load_exl3(sh + "w3", kHidden, kSharedInterR);
  l.sh_w2 = load_exl3(sh + "w2", kSharedInterR, kHidden);
}

void Engine::load() {
  {  // config against consts.h
    const auto& e = w_->info("embed.weight");
    if (e.shape != std::vector<int64_t>{kVocab, kHidden} || e.dtype != "BF16")
      qlog::fail("load", "the checkpoint is not DeepSeek-V4.1-Flash's shape (embed.weight)");
    for (int i = 0; i < kLayers; i++)
      if (w_->has(L(i) + "attn.compressor.wkv.weight") != is_kv_source(i))
        qlog::fail("load", "layer %d: a compressor where config.json has none (or none where it has one)", i);
  }
  {  // the routed experts' placement: the table's (tools/tensor_table.py MOE_SPLIT / --moe)
    const std::string& tp = w_->info(L(0) + "ffn.experts.0.w1.trellis").tp;
    split_ = tp.rfind("own:", 0) == 0 ? kMoeEP : kMoeTP;
  }
  embed_ = dev_upload<bf16>("embed.weight", size_t(kVocab) * kH2);
  final_norm_ = dev_upload<bf16>("norm.weight", kH2);
  head_ = load_exl3("head", kHidden, kVocabR);
  mhc_reserve(c_.max_rows);
  mark("embed, head");
  L_.resize(kLayers);
  for (int i = 0; i < kLayers; i++) load_layer(i);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  mark("layers");
  if (peer_) {  // P4960
    size_t b = 0;
    for (const Layer& l : L_)
      if (l.cq) {
        auto eb = [](const Exl3Lin& x) { return size_t(x.in) * x.out * x.bits / 8 + size_t(x.in + x.out) * 2; };
        b += eb(l.cq_wq_b) + eb(l.cq_wo_b) + size_t(kHeadsR) * 4;
        for (const Exl3Lin& x : l.cq_wo_a) b += eb(x);
      }
    qlog::ok("engine", "rank%d · P4960 enc_cqsp · the peer's attention slices of layers 0 … %d: %.2f GiB", c_.rank,
             kReplayL0 - 1, double(b) / 1073741824.0);
    peer_.reset();
  }
}

// ---- Engram: the hash map, the NVMe row store, wkv from the original shards ----------------------------------------
namespace {
std::vector<uint8_t> st_read(const std::string& file, const std::string& name, size_t want) {
  const auto t = engram::st_find(file, name);
  if (want && t.bytes != want) qlog::fail("engram", "%s: %s %llu bytes, expected %zu", file.c_str(), name.c_str(),
                                          (unsigned long long)t.bytes, want);
  std::vector<uint8_t> v(t.bytes);
  if (weights_from_link()) {
    weights_read(file, v.data(), t.bytes, t.offset);
    return v;
  }
  const int fd = ::open(file.c_str(), O_RDONLY);
  if (fd < 0) qlog::fail("engram", "%s: cannot open", file.c_str());
  for (size_t o = 0; o < v.size();) {
    const ssize_t r = ::pread(fd, v.data() + o, v.size() - o, off_t(t.offset + o));
    if (r <= 0) qlog::fail("engram", "%s: read of %s failed", file.c_str(), name.c_str());
    o += size_t(r);
  }
  ::close(fd);
  return v;
}
}  // namespace

void Engine::engram_init() {
  if (!patch::on(patch::engram_store))
    qlog::fail("engram", "patch engram_store off (the original shards 47 / 48 missing?): the Engram is part of the "
                         "model — no path without it");
  if (c_.engram_map.empty() || c_.engram_shard[0].empty() || c_.engram_shard[1].empty())
    qlog::fail("engram", "cfg.extra engram_map / the shards (DSV41_ENGRAM_L1 / _L14) not given");
  emap_ = engram::HashMap::load(c_.engram_map);
  engram::StoreConfig sc;
  sc.rank = c_.rank, sc.world = c_.world, sc.shard[0] = c_.engram_shard[0], sc.shard[1] = c_.engram_shard[1];
  sc.cache_bytes = size_t(c_.engram_cache_gib * 1073741824.0), sc.queue_depth = c_.engram_qd, sc.cpu = c_.engram_cpu;
  try {
    store_ = std::make_unique<engram::Store>(sc, emap_);
  } catch (const std::exception& e) {
    qlog::fail("engram", "row store: %s", e.what());
  }
  for (int e = 0; e < engram::kLayers; e++) {  // wkv: the full weight (prefill) + this rank's half as views (decode)
    const int li = e ? 14 : 1;
    const std::string f = c_.engram_shard[e], p = L(li) + "engram.";
    const auto w = st_read(f, p + "wkv.weight", size_t(engram::kKvN) * engram::kK);
    const auto sc8 = st_read(f, p + "wkv.scale", size_t(engram::kKvN / 32) * engram::kKB);
    const auto qw = st_read(f, p + "q_weight", size_t(kHc) * kH2), kw = st_read(f, p + "k_weight", size_t(kHc) * kH2);
    L_[li].ew = engram::wkv_make(w.data(), sc8.data(), reinterpret_cast<const uint16_t*>(qw.data()),
                                 reinterpret_cast<const uint16_t*>(kw.data()), true, c_.rank);
  }
  const size_t R = c_.max_rows;
  for (int k = 0; k < kEngSets; k++) {  // set 0 serves only decode-kind steps (engram_submit; M ≤ dec_rows_): their rows
    const size_t Rk = k ? R : size_t(dec_rows_);
    CUDA_CHECK(cudaHostAlloc(&eids_[k], Rk * engram::kLayers * engram::kCols * 4, cudaHostAllocDefault));
    for (int e = 0; e < engram::kLayers; e++) CUDA_CHECK(cudaHostAlloc(&eseg_[k][e], Rk * kSeg, cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_eng_[k], cudaEventDisableTiming));
  }
  void* d = nullptr;
  CUDA_CHECK(cudaHostAlloc(&d, 2 * sizeof(uint64_t), cudaHostAllocMapped));
  edone_ = static_cast<std::atomic<uint64_t>*>(d);
  new (&edone_[0]) std::atomic<uint64_t>(0);
  new (&edone_[1]) std::atomic<uint64_t>(0);
  CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&edone_dev_), d, 0));
  erows_ = static_cast<uint8_t*>(dev_alloc(size_t(kWorld) * R * kSeg));
  eq_ = static_cast<uint8_t*>(dev_alloc(R * engram::kK));
  eqs_ = static_cast<uint8_t*>(dev_alloc(R * engram::kKB));
  ekv_ = static_cast<bf16*>(dev_alloc(std::max(size_t(kEngPass) * engram::kKvN, size_t(kWorld) * dec_rows_ * engram::kHalfN) * 2));
  egws_ = gemm_ws_alloc(kEngPass, engram::kK, 0, 0);
  qlog::ok("engram", "rank%d · %s", c_.rank, store_->describe().c_str());
}

// the step's Engram requests (host, before the step's GPU work): each row's 48 ids from its sequence's last 3 tokens
// (image positions dead), then layer 1's and layer 14's request; the GPU waits for their done flags (eng.fetch)
void Engine::engram_submit(const std::vector<int>& ids, const std::vector<int>& slot, const std::vector<int>& ss) {
  const int set = pf_ ? 1 + (eset_ ^= 1) : 0;  // decode-kind steps: set 0 (a graph's copy reads fixed addresses)
  CUDA_CHECK(cudaEventSynchronize(ev_eng_[set]));  // the last step that used this set is done with it
  uint32_t* out = eids_[set];
  std::vector<int32_t> t;
  std::vector<uint8_t> lv;
  for (size_t b = 0; b + 1 < ss.size(); b++) {
    const int sl = slot[b], r0 = ss[b], n = ss[b + 1] - ss[b];
    const long p0 = pos_[r0], h = std::min<long>(3, p0);
    t.assign(tok_[sl].begin() + (p0 - h), tok_[sl].begin() + p0);
    lv.assign(live_[sl].begin() + (p0 - h), live_[sl].begin() + p0);
    for (int j = 0; j < n; j++) t.push_back(ids[r0 + j]), lv.push_back(live_step_[r0 + j]);
    engram::hash_rows(emap_, t.data() + h, lv.data() + h, p0, n, out + size_t(r0) * engram::kLayers * engram::kCols);
  }
  for (int e = 0; e < engram::kLayers; e++) {
    engram::Request q;
    q.layer = e, q.ids = out, q.n = M_, q.out = eseg_[set][e], q.done = &edone_[e], q.seq = ++eseq_[e];
    store_->submit(q);
  }
  eset_cur_ = set;
}

// ---- the engine -----------------------------------------------------------------------------------------------------
Engine::Engine(const EngineCfg& c) : c_(c) {
  const auto t0 = std::chrono::steady_clock::now();
  if (c_.world != kWorld) qlog::fail("engine", "world %d: this engine runs on %d ranks", c_.world, kWorld);
  if (c_.max_rows > kCall) qlog::fail("engine", "max_rows %d > %d (a prefill chunk is one call)", c_.max_rows, kCall);
  c_.logit_rows = std::max(c_.logit_rows, c_.slots);
  {
    int lo = 0, hi = 0;  // compute one priority below the comm stream's
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_, cudaStreamNonBlocking, hi < lo ? hi + 1 : lo));
  }
  g_mem.clear();
  mark("start");
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank, c_.world);
  mark("index");
  comm_ = std::make_unique<Comm>(c_.rank, c_.head_ip, c_.port, size_t(std::max(c_.max_rows, 4096)) * kHidden * 2);
  pc_ = std::make_unique<ZarComm>(*comm_, zar_);  // (CommP's calls; P760's decode all-reduces of the zero-copy rows)
  mark("comm");
  dec_rows_ = std::min(c_.max_rows, kGraphRows);
  if (patch::on(patch::ar_zc))  // P760: the zero-copy slots (both ranks, here in the same order; null: the base calls)
    arz_ = static_cast<float*>(comm_->zc_alloc(size_t(2) * dec_rows_ * kHidden * sizeof(float)));
  load();
  engram_init();
  mark("engram");
  if (c_.draft) {  // the DSpark drafter (model/dspark.cc): its head calls are the target head's (main stream, ews(0))
    DraftInit di;
    di.w = w_.get(), di.pc = pc_.get(), di.rank = c_.rank, di.world = c_.world;
    di.slots = c_.slots, di.max_rows = c_.max_rows, di.s = s_, di.embed = embed_;
    di.head = [this](const bf16* x, int M, float* out, cudaStream_t s) {
      exl3_linear(head_, kExl3Dec, x, M, kHidden, out, s, ews(0));
    };
    di.head_w = &head_;
    dr_ = make_dspark(di);
  }
  mark("drafter");

  // ---- caches (core/cache.h; replicated): window rings, compressed rows / index keys by position (ratio 2: one entry
  // a 2 positions), the ratio-2 compressors' open-group records (state, no spec pages: records by position)
  if (c_.kv_pool && patch::on(patch::kv_pool)) pool_ = std::make_unique<KvPool>(1);
  cache_ = std::make_unique<Caches>(c_.slots, c_.ctx, kSlack, pool_.get(), c_.rank, c_.world);
  k_win_ = cache_->ring_kind("win", kWinRowBytes, kLayers, kWinRing);
  k_cmp2_ = cache_->pos_kind("cmp2", kCmpRowBytes, 3, 2);
  k_key2_ = cache_->pos_kind("key2", kIdxRowBytes, 3, 2);
  k_cmp1_ = cache_->pos_kind("cmp1", kCmpRowBytes, 1, 1);
  k_key1_ = cache_->pos_kind("key1", kIdxRowBytes, 1, 1);
  k_st_ = cache_->state_kind("cmpst", size_t(kCsaStateFloats) * 4, 3);
  if (dr_) dr_->kinds(*cache_);
  ws_attn_ = cache_->workspace("attn.dec", csa_attn_ws_bytes(dec_rows_), 1, 1);
  idx_ws_ = std::max({c_.idx_ws_mib << 20, idx_ws_bytes(1, true, false, dec_rows_, int(c_.ctx), dec_rows_),
                      idx_ws_bytes(2, false, false, dec_rows_, int(c_.ctx), dec_rows_),
                      idx_ws_bytes(1, false, true, dec_rows_, int(c_.ctx), dec_rows_),
                      idx_ws_bytes(1, true, false, c_.max_rows, int(c_.ctx), 1),
                      idx_ws_bytes(2, false, false, c_.max_rows, int(c_.ctx), 1),
                      idx_ws_bytes(1, false, true, c_.max_rows, int(c_.ctx), 1)});
  ws_idx_ = cache_->workspace("idx", idx_ws_, 1, 1);
  if (pool_) {  // the slots' whole contexts when they fit (tests), else a warm-up's room — the same on every rank
    const auto f = all_ranks(*comm_, float(mem_available_gib()), s_);
    size_t want = cache_->need(c_.ctx) * c_.slots + 64;
    if (double(want) * 2 / 1024 > *std::min_element(f.begin(), f.end()) - 20.0)
      want = cache_->need(std::min<long>(c_.ctx, c_.max_rows + 2L * c_.logit_rows + 128)) * c_.slots + 64;
    if (!pool_->resize(want)) qlog::fail("kv pool", "%zu chunks", want);
  }
  cache_->ready(s_);
  if (dr_) dr_->views(*cache_);
  if (pool_) {  // server.checkpoint_inside (ckpt_inside): the state at d kept during a step, the live state's place during
                // its save — fixed, ~10 MB a rank
    const size_t nr = kLayers + (dr_ ? kDrStages : 0);
    ck_win_ = dzero<uint8_t>(kLayers * kRingB), ck_rec_ = dzero<uint8_t>(3 * kRecB);
    if (dr_) ck_dr_ = dzero<uint8_t>(kDrStages * kRingB);
    ck_bak_ = dzero<uint8_t>(nr * kRingB + 3 * kRecB);
  }
  mark("caches");
  moe_sc_ = moe_scratch(MoeCfg{kExperts, kTopK, split_, c_.rank}, c_.max_rows);
  {  // EXL3 workspaces: one a stream (main + sides) at the largest call on it. The sides run only the decode plans'
     // side ops (core/program: a graphed decode-kind step, M ≤ dec_rows_) — sized at dec_rows_, not at the chunk
     // (−3 × ~79 MiB a rank; a workspace is scratch: its size changes no call)
    auto ws_at = [&](int R) {
      size_t b = exl3_ws_bytes(head_, std::max(c_.logit_rows, dr_ ? kDrBlock * c_.slots : 0));  // (+ the drafts' head rows)
      for (const Layer& l : L_) {
        for (const Exl3Lin* x : {&l.wq_a, &l.wq_b, &l.wkv, &l.wo_a[0], &l.wo_b, &l.sh_w1, &l.sh_w2})
          b = std::max(b, exl3_ws_bytes(*x, R));
        if (l.isrc) b = std::max(b, exl3_ws_bytes(l.iq_b, R));
        // P1320: the wo_a group slices, the shared w1 + w3, wq_a + wkv as one exl3_linear_n call each (decode kinds)
        const Exl3Lin* oa[kOGroupsR];
        for (int j = 0; j < kOGroupsR; j++) oa[j] = &l.wo_a[j];
        const Exl3Lin* sh[2] = {&l.sh_w1, &l.sh_w3}, *qk[2] = {&l.wq_a, &l.wkv};
        b = std::max({b, exl3_ws_bytes_n(oa, kOGroupsR, R), exl3_ws_bytes_n(sh, 2, R), exl3_ws_bytes_n(qk, 2, R)});
        // P1403 (prompt chunks): w1 + w3 rotated as one call (wo_a only on P4760's given operands: none; wq_a + wkv not)
        b = std::max(b, exl3_ws_bytes_pfn(sh, 2, R));
      }
      return b;
    };
    exl3_ws_bytes_ = ws_at(c_.max_rows);
    const size_t side = ws_at(dec_rows_);
    for (int k = 0; k <= kSides; k++) exl3_ws_.push_back(dev_alloc(k ? side : exl3_ws_bytes_));
    exl3_init();
  }
  hist_.assign(c_.slots, 0);
  open_.assign(c_.slots, -1);
  tok_.assign(c_.slots, {});
  live_.assign(c_.slots, {});
  mark("scratch");

  // ---- activations [max_rows, …] and the step's inputs
  const size_t R = c_.max_rows, LR = c_.logit_rows, S = c_.slots, D = std::min<size_t>(kGraphRows, R);
  e_ = dzero<bf16>(R * kHidden), hs_ = dzero<bf16>(R * kHc * kHidden), x_ = dzero<bf16>(R * kHidden);
  y_ = dzero<bf16>(R * kHidden);
  post_ = dzero<float>(R * 4), comb_ = dzero<float>(R * 16), pre_ = dzero<float>(R * 4);
  qa_ = dzero<bf16>(R * kQLora), q_ = dzero<bf16>(R * kQR), kv_ = dzero<bf16>(R * kHeadDim);
  o_ = dzero<bf16>(R * kQR), oa_ = dzero<bf16>(R * kOLoraR);
  stg_ = dzero<uint8_t>(R * kWinRowBytes);
  kvs_ = dzero<float>(R * 2 * kHeadDim);
  qi_ = dzero<bf16>(R * kIdxHeads * kIdxDim), wp_ = dzero<bf16>(R * kIdxHeads);
  iq_.q = dzero<uint8_t>(R * kIdxHeads * kIdxRowBytes), iq_.w = dzero<float>(R * kIdxHeads);
  idx_ = dzero<int>(R * kIdxTop), cnt_ = dzero<int>(R), cnt16_ = dzero<int>(R * 4);
  rt_ = dzero<uint8_t>(R * 64), rid_ = dzero<int>(R * kTopK), rwt_ = dzero<float>(R * kTopK);  // P4741
  blk_ = dzero<idxsel::Cand>(R * kCandBlocks);
  cs_win_ = dzero<float2>(R * 32), cs_cmp_ = dzero<float2>(R * 32), cs_grp_ = dzero<float2>(R * 32);
  ar_ = dzero<float>(R * kHidden), sd_ = dzero<float>(R * kHidden);
  sg_ = dzero<bf16>(R * kSharedInterR), su_ = dzero<bf16>(R * kSharedInterR), sa_ = dzero<bf16>(R * kSharedInterR);
  hl_ = dzero<bf16>(LR * kHidden);
  if (dr_) mh_ = dzero<bf16>(R * 3 * kHidden);
  vrows_ = dzero<CsaRow>((kSides + 1) * R), vseq_ = dzero<idxsel::Seq>(kSides + 1);
  lg_half_ = dzero<float>(LR * kVocab), lg_ = dzero<float>(LR * kVocab);
  // decode-size arrays first (P201: one pinned copy of [0, at(7))), then the prefill-size ones: ids, rows, sequences,
  // logit rows, wants, live, image | ids, rows, live, image, given rows
  si_.init({D * 4, D * sizeof(CsaRow), S * sizeof(idxsel::Seq), LR * 4, 2 * 8, D, D, R * 4, R * sizeof(CsaRow), R, R,
            R * 4});
  d_iseq_ = reinterpret_cast<idxsel::Seq*>(si_.at(2));
  d_lrow_ = reinterpret_cast<int*>(si_.at(3));
  d_want_ = reinterpret_cast<uint64_t*>(si_.at(4));
  d_given_ = reinterpret_cast<int*>(si_.at(11));
  mark("activations");
  if (c_.vision && Vision::present(*w_)) {  // the tower's call buffers in the prefill activations (it runs between steps)
    Vision::Init vi;
    vi.w = w_.get(), vi.s = s_, vi.stage_rows = c_.max_rows;
    vi.donors = {{q_, R * kQR * 2}, {o_, R * kQR * 2}, {ar_, R * kHidden * 4}, {sd_, R * kHidden * 4}};
    vis_ = std::make_unique<Vision>(vi);
  }
  mark("vision");
  build_program();
  // P350's windows (MiB): 0 every collective's, 1 none, 2 P4996's attention-core point (6: it ends inside the core at
  // one sequence, before attn.o's grids launch); then delay µs, GB/s — the common defaults but window 2 (unused by the
  // base); XX_L2PF overrides
  prog_.init(pc_.get(), s_, {16, 16, 6, 3, 230});
  cache_->streams({s_});
  CUDA_CHECK(cudaDeviceSynchronize());
  mark("program");
  weights_done(w_);
  mark("index, trim");
  g_mem.line(c_.rank);
  size_t fr, tot;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  qlog::ok("engine", "rank%d · weights and caches loaded · %d slots × %ldK · experts %s · %.0f s · GPU free %.1f GiB · "
           "patches %s", c_.rank, c_.slots, c_.ctx / 1024, split_ == kMoeEP ? "EP" : "TP", sec, fr / 1073741824.0,
           patch::active().c_str());
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  graphs_.clear();
  prog_.destroy();
  si_.destroy();
  store_.reset();  // (the worker stops before its buffers go)
  if (moe_sc_) moe_scratch_free(moe_sc_);
  if (ecnt_) cudaFree(ecnt_);
  for (int k = 0; k < kEngSets; k++) {
    if (eids_[k]) cudaFreeHost(eids_[k]);
    for (int e = 0; e < engram::kLayers; e++)
      if (eseg_[k][e]) cudaFreeHost(eseg_[k][e]);
    if (ev_eng_[k]) cudaEventDestroy(ev_eng_[k]);
  }
  if (edone_) cudaFreeHost(edone_);
  gemm_ws_free(egws_);
  dr_.reset();
  vis_.reset();
  cache_.reset();
  pool_.reset();
  pc_.reset();
  comm_.reset();
  if (s_) cudaStreamDestroy(s_);
}

// ---- the op table ---------------------------------------------------------------------------------------------------
// A call covers rows [r0, r0 + n) of the step: the whole step (eager / decode path), or one prefill lane (one sequence);
// P4600 clips a layer ≥ 20's calls to its rows [rlo_, M) and floors each row's window at the layer's first position.
struct Engine::Call {
  int a = 0, n = 0;            // absolute first row, rows (n ≤ 0: nothing to do)
  const CsaRow* rows = nullptr;
  const idxsel::Seq* seq = nullptr;
  int B = 0, maxp = 0;
};
// a call's step rows [a, e): the plan's (c.r0, c.n); a layer ≥ 20's clipped call (P4600) from its first row rlo_ — under
// P4618 (tlb_ set) a lane of it takes the tail's lane bounds instead of the step's halves (the same rows in the same
// lane order: lane 0 = [rlo, M − kTailLane), lane 1 the rest)
void Engine::rows_of(const PCtx& c, int layer, int& a, int& e) const {
  a = c.r0, e = c.r0 + c.n;
  if (layer < kReplayL0 || plo_[layer] < 0) return;
  if (c.lane >= 0 && c.lane + 1 < int(tlb_.size())) a = tlb_[c.lane], e = tlb_[c.lane + 1];
  a = std::max(a, rlo_[layer]);
}
Engine::Call Engine::call(const PCtx& c, int layer, bool clip) {
  Call v;
  int e = c.r0 + c.n;
  int lo = -1;
  v.a = c.r0;
  if (clip && layer >= kReplayL0 && plo_[layer] >= 0) rows_of(c, layer, v.a, e), lo = plo_[layer];
  v.n = e - v.a;
  if (v.n <= 0) return v;
  if (c.lane < 0 && v.a == 0 && v.n == M_ && lo < 0) {  // the whole step: the host's arrays
    v.rows = d_rows_, v.seq = d_iseq_, v.B = B_, v.maxp = maxp_;
    return v;
  }
  if (B_ != 1) qlog::fail("step", "a row view of a %d-sequence step", B_);
  CsaRow* r = vrows_ + size_t(c.sid) * c_.max_rows;
  glue::call_view(d_rows_, v.a, v.n, lo, r, vseq_ + c.sid, c.s);
  // (P4998: rank 1's part of an odd last lane ends at the scratch row M — its position is row M − 1's)
  v.rows = r, v.seq = vseq_ + c.sid, v.B = 1, v.maxp = pos_[std::min(e, M_) - 1];
  return v;
}
int Engine::ek() const { return !pf_ ? kExl3Dec : pf8_ ? kExl3PrefillF8U : kExl3Prefill; }

void Engine::build_program() {
  Program& p = prog_;
  const long H2 = long(kH2);
  // row buffers
  const int bE = p.buf("e", e_, H2), bHS = p.buf("hs", hs_, long(kR2)), bX = p.buf("x", x_, H2), bY = p.buf("y", y_, H2);
  const int bPO = p.buf("post", post_, 16), bCO = p.buf("comb", comb_, 64), bPR = p.buf("pre", pre_, 16);
  const int bQA = p.buf("qr", qa_, kQLora * 2), bQ = p.buf("q", q_, long(kQR) * 2), bKV = p.buf("kv", kv_, kHeadDim * 2);
  const int bSTG = p.buf("staged", stg_, kWinRowBytes), bKVS = p.buf("cmp.in", kvs_, 2 * kHeadDim * 4);
  const int bQI = p.buf("idx.q", qi_, kIdxHeads * kIdxDim * 2), bWP = p.buf("idx.w", wp_, kIdxHeads * 2);
  const int bIQ = p.buf("idx.qf", iq_.q, kIdxHeads * kIdxRowBytes), bIW = p.buf("idx.wf", iq_.w, kIdxHeads * 4);
  const int bIDX = p.buf("picks", idx_, kIdxTop * 4), bCNT = p.buf("picks.n", cnt_, 4);
  const int bCN16 = p.buf("picks.n16", cnt16_, 16);  // P4740: the counts in 16-byte rows (the SP gather's)
  const int bRT = p.buf("route", rt_, 64);  // P4741: a row's ids [6] at 0 and weights [6] at 32 (the SP gather's)
  const int bBLK = p.buf("blocks", blk_, long(kCandBlocks) * sizeof(idxsel::Cand));
  const int bCS = p.buf("rope", cs_cmp_, 32 * 8), bCSW = p.buf("rope.win", cs_win_, 32 * 8);
  const int bCSG = p.buf("rope.grp", cs_grp_, 32 * 8);
  const int bO = p.buf("o", o_, long(kQR) * 2), bOA = p.buf("oa", oa_, kOLoraR * 2), bAR = p.buf("ar", ar_, kHidden * 4);
  const int bSG = p.buf("sh.gu", sg_, kSharedInterR * 4), bSA = p.buf("sh.a", sa_, kSharedInterR * 2);
  const int bSD = p.buf("sh.d", sd_, kHidden * 4);
  const int bMH = p.buf("main_hidden", mh_, 3 * H2);
  const int bHEAD = p.buf("head", lg_half_, 0);
  // caches and states (whole), the Engram's buffers (whole: their rows are laid out by the step's M)
  const int bWIN = p.buf("win", nullptr, 0, true, true), bCMP = p.buf("cmp", nullptr, 0, true, true);
  const int bKEY = p.buf("keys", nullptr, 0, true, true), bST = p.buf("cmp.state", nullptr, 0, true, true);
  const int bER = p.buf("eng.rows", erows_, 0), bEQ = p.buf("eng.q", eq_, 0), bEKV = p.buf("eng.kv", ekv_, 0);
  (void)bSG, (void)bSTG;

  auto at = [](auto* b, int r, size_t w) { return b + size_t(r) * w; };
  auto dec = [this] { return !pf_; };
  // P4742 mhc_y32 (prompt chunks, layers 0 … 19): the MODE 3 boundaries read the fp32 sum (ar_) themselves — hc.ffn
  // always, a plain layer's hc.attn (2 … 19 but 14: after an Engram layer's FFN the post reads y) — and the y = bf16(sum)
  // ops they replace do nothing. y32(L): layer L's hc.attn reads ar_ (and layer L − 1's ffn.y is skipped)
  auto y32 = [this] { return pf_ && patch::on(patch::mhc_y32); };
  auto y32_attn = [this](int L) { return L >= 1 && L < kReplayL0 && L_[L].eng < 0 && pf_ && patch::on(patch::mhc_y32); };
  auto w_exl3 = [](const Exl3Lin& x, std::vector<L2Range>& w) {
    w.push_back({x.trellis, size_t(x.in) * x.out * x.bits / 8});
  };
  // P4910 hc_l2pf: a boundary's mixer fn (fp32 [5120][24][4]) for the decode plans' prefetch before the collective ahead
  auto w_hc = [](const MhcW& m, std::vector<L2Range>& w) {
    if (patch::on(patch::hc_l2pf) && m.fnq) w.push_back({m.fnq, size_t(kHidden) * 24 * 4 * 4});
  };
  // the fp32 all-reduce of a layer's ar_ rows: kAllReduce below layer 20; above, a custom call over the clipped rows
  auto ar = [this, bAR](POp& o, bool clip) {
    o.coll.f32 = true;
    if (!clip) {
      o.coll.kind = PColl::kAllReduce, o.coll.buf = bAR;
      o.coll.rs32 = patch::sp_rs32;  // P905: under P261 an fp32 reduce-scatter (its readers attn.y / ffn.y are SP)
      return;
    }
    // (the op's own call writes those ar_ rows before its collective reads them: the collective names it written only —
    // a read named here would be a read of the previous sum, which keeps layer 19's MoE sum from P4918's reduce-scatter)
    o.coll.kind = PColl::kCustom, o.coll.writes = {bAR};
    o.coll.custom = [this](const PCtx& c, PComm& pc, bool async) -> int {
      int a, e;
      rows_of(c, c.layer, a, e);  // (the rows its op's call ran: call(c, layer, true))
      if (e <= a) return -1;
      return pc.all_reduce(ar_ + size_t(a) * kHidden, size_t(e - a) * kHidden, true, c.s, async);
    };
  };

  // P760 ar_zc (decode kinds): a call's fp32 partial rows into zero-copy slot `slot` (0 the attention's, 1 the MoE's:
  // the calls alternate) — the slot, the call recorded (ZarState: the plan's all-reduce of these rows then issues
  // nothing, the reader takes the sum); null: not taken (prompt kinds, lanes, the patch off, no slots, or rows zar_ok
  // refuses) — the base: ar_ and the plan's all-reduce
  auto zar_slot = [this](const PCtx& c, int slot, int a, int n) -> float* {
    if (pf_ || !arz_ || c.lane >= 0 || n <= 0 || n > dec_rows_ || !patch::on(patch::ar_zc)) return nullptr;
    float* own = arz_ + size_t(slot) * dec_rows_ * kHidden;
    if (!comm_->zar_ok(own, n, kHidden, 1)) return nullptr;
    if (zar_.stage) qlog::fail("zar", "layer %d: a zero-copy call while layer %d's is open", c.layer, zar_.layer);
    zar_ = ZarState{1, n, c.layer, ar_ + size_t(a) * kHidden, own};
    return own;
  };

  // P4960 enc_cqsp: a call of layers 0 … 19's row-owned attention — the lanes plan runs attn.qb / attn.core / attn.o
  // sequence parallel (core/program sp_own / sp_causal: PCtx = this rank's part of a lane) while the patch is on. Their
  // q / o (or the wo_a operands) / oa rows are packed by SP row: lane k's part at rows off(k) / 2 … (both ranks alike),
  // every row 64 heads — the same bytes a step's rows hold (q_ / o_ / oa_ are [R] rows of 32 heads)
  auto cq = [this](const PCtx& c) {
    if (!pf_ || c.lane < 0 || c.layer >= kReplayL0 || lanes_.empty() || !patch::on(patch::enc_cqsp)) return false;
    if (c.n != lanes_.part(c.lane) || c.n >= lanes_.rows(c.lane) || size_t(c.r0) != lanes_.own(c.lane, c_.rank))
      return false;
    if (!L_[c.layer].cq) qlog::fail("attn", "P4960 enc_cqsp on without the peer's slices (switch it on at load)");
    if (!patch::on(patch::csa_pf)) qlog::fail("attn", "P4960 enc_cqsp needs P4612 csa_pf");
    return true;
  };
  auto cq_row = [this](const PCtx& c) { return size_t(lanes_.off(c.lane) / 2); };  // the call's first packed row
  const long kQR2 = 2 * long(kQR), kOL2 = 2 * long(kOLoraR);  // a packed row: 64 heads × 512 · 8 groups × 1024
  auto cq_xh = [this](int j, size_t u) {  // group j (0 … 7) of packed row u: [8][R / 2][4096] fp16 in o's buffer
    return reinterpret_cast<half*>(o_) + (size_t(j) * size_t(c_.max_rows / 2) + u) * kOGroupIn;
  };

  // ---- pre: RoPE tables, the embedding
  POp rope = op("rope", {}, {bCS, bCSW, bCSG}, Rows::kRep);
  rope.run = [=](const PCtx& c) {
    csa_rope_tables(d_rows_ + c.r0, c.n, cs_win_ + size_t(c.r0) * 32, cs_cmp_ + size_t(c.r0) * 32,
                    cs_grp_ + size_t(c.r0) * 32, c.s);
  };
  POp embed = op("embed", {}, {bE}, Rows::kWhole);
  embed.run = [=](const PCtx& c) {
    gather_rows(embed_, H2, d_ids_, M_, e_, H2, int(H2), c.s);
    if (ngiven_) vis::put_rows(e_, kHidden, d_given_, ngiven_, vis_->staging(), false, c.s);  // (prefill-kind only)
  };
  p.pre({rope, embed});

  // ---- the boundary into a layer's attention
  POp hc0 = op("hc.attn", {bE}, {bHS, bPO, bCO, bPR, bX}, Rows::kRep);
  hc0.run = [=](const PCtx& c) {
    mhc_first(L_[0].hca, e_, hs_, c.r0, c.n, post_, comb_, pre_, x_, dec(), c.s);
    if (!taps_.empty()) keep_taps(kTPreA, 0, pre_, 16, c.s);
  };
  auto hc_attn = [&](bool mh, bool lo) {  // lo: a layer below 20 (P4742 may read ar_: named; above, not — so layer 19's
                                           // MoE sum stays a reduce-scatter: layer 20's boundary reads y alone)
    POp o = op("hc.attn", lo ? std::vector<int>{bY, bAR, bHS, bPO, bCO, bPR} : std::vector<int>{bY, bHS, bPO, bCO, bPR},
               mh ? std::vector<int>{bHS, bPO, bCO, bPR, bX, bMH} : std::vector<int>{bHS, bPO, bCO, bPR, bX}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      // a layer ≥ 21's rows (P4600); layer 20's boundary runs every row: its compressor reads x of every row
      const Call v = call(c, c.layer, c.layer > kReplayL0);
      if (v.n <= 0) return;
      const Layer& l = L_[c.layer];
      if (y32_attn(c.layer)) mhc_boundary32(l.hca, ar_, hs_, v.a, v.n, post_, comb_, pre_, x_, c.s);  // P4742
      else mhc_boundary(l.hca, y_, hs_, v.a, v.n, post_, comb_, pre_, x_, dec(), c.s);
      if (!taps_.empty()) keep_taps(kTFfn, c.layer - 1, hs_, int(kR2), c.s), keep_taps(kTPreA, c.layer, pre_, 16, c.s);
      if (mh && mh_)
        mhc_mean(at(hs_, v.a, size_t(kHc) * kHidden), v.n, at(mh_, v.a, 3 * size_t(kHidden)) + size_t(c.layer - kDrTargets[0]) * kHidden,
                 3 * kHidden, c.s);
    };
    o.weights = [this, w_hc](int Li, std::vector<L2Range>& w) { w_hc(L_[Li].hca, w); };  // (P4910)
    return o;
  };
  // Engram layers (1, 14): the post alone, the store's rows, wkv, the gate, then the attention's mixer on the stored R
  POp hc_post = op("hc.post", {bY, bHS, bPO, bCO}, {bHS}, Rows::kRep);
  hc_post.run = [=](const PCtx& c) {
    mhc_post(at(y_, c.r0, kHidden), at(hs_, c.r0, size_t(kHc) * kHidden), at(post_, c.r0, 4), at(comb_, c.r0, 16), c.n, c.s);
    if (!taps_.empty()) keep_taps(kTFfn, c.layer - 1, hs_, int(kR2), c.s);
  };
  POp efetch = op("eng.fetch", {}, {bER}, Rows::kWhole);
  efetch.side = true, efetch.early = true, efetch.stream = 1;
  efetch.run = [=](const PCtx& c) {
    const int e = L_[c.layer].eng;
    engram::wait(edone_dev_ + e, d_want_ + e, c.s);
    CUDA_CHECK(cudaMemcpyAsync(erows_ + size_t(c_.rank) * M_ * kSeg, eseg_[eset_cur_][e], size_t(M_) * kSeg,
                               cudaMemcpyHostToDevice, c.s));
  };
  POp erows = op("eng.rows", {}, {}, Rows::kWhole);
  erows.coll.kind = PColl::kCustom, erows.coll.reads = {bER}, erows.coll.writes = {bER};
  erows.coll.custom = [this](const PCtx& c, PComm& pc, bool async) -> int {
    AgPiece pc1{erows_ + size_t(c_.rank) * M_ * kSeg, erows_, kSeg, kSeg, 0, (long long)M_ * kSeg, kSeg};
    return pc.gather_rows(&pc1, 1, M_, c.s, async);
  };
  POp ewkv = op("eng.wkv", {bER}, {bEQ, bEKV}, Rows::kWhole);
  ewkv.side = true, ewkv.stream = 1;
  ewkv.run = [=](const PCtx& c) {
    engram::pack(erows_, kWorld, M_, d_live_, eq_, eqs_, c.s);
    if (!pf_)  // decode: this rank's half of wkv → its place in [2][M][12800]
      engram::wkv_decode(L_[c.layer].ew, c_.rank, eq_, eqs_, M_, ekv_ + size_t(c_.rank) * M_ * engram::kHalfN, egws_, c.s);
  };
  POp ekv = op("eng.kv", {}, {}, Rows::kWhole);
  ekv.coll.kind = PColl::kCustom, ekv.coll.reads = {bEKV}, ekv.coll.writes = {bEKV};
  ekv.coll.custom = [this](const PCtx& c, PComm& pc, bool async) -> int {
    if (pf_) return -1;  // (prefill: the full weight on every rank, no halves; both ranks alike)
    const long long rb = (long long)engram::kHalfN * 2;
    AgPiece pc1{ekv_ + size_t(c_.rank) * M_ * engram::kHalfN, ekv_, rb, rb, 0, (long long)M_ * rb, int(rb)};
    return pc.gather_rows(&pc1, 1, M_, c.s, async);
  };
  // row-wise (a row's gate from its own q row and R row): kRep — under P261 each rank its part of every lane (prefill:
  // wkv in passes over those rows only). eng.kv is its scratch in prefill (not named as written: the buffer has no rows;
  // the calls that write it — eng.wkv's decode halves, this op's passes — are ordered on the one stream they share)
  POp egate = op("eng.gate", {bEQ, bEKV, bHS}, {bHS}, Rows::kRep);
  egate.run = [=](const PCtx& c) {
    const Layer& l = L_[c.layer];
    if (!pf_) {
      engram::gate(hs_, 0, engram::kv_gathered(ekv_, M_), l.ew.wqk, d_live_, M_, c.s);
    } else {
      for (int r = c.r0; r < c.r0 + c.n; r += kEngPass) {  // wkv (the full weight) and the gate in passes (the kv buffer)
        const int n = std::min(kEngPass, c.r0 + c.n - r);
        engram::wkv_prefill(l.ew, eq_ + size_t(r) * engram::kK, eqs_ + size_t(r) * engram::kKB, n, ekv_, egws_, c.s);
        engram::gate(at(hs_, r, size_t(kHc) * kHidden), 0, engram::kv_full(ekv_), l.ew.wqk, d_live_ + r, n, c.s);
      }
    }
    if (!taps_.empty()) keep_taps(kTEngram, c.layer, hs_, int(kR2), c.s);
  };
  POp hc_stored = op("hc.attn", {bHS, bPR}, {bHS, bPO, bCO, bPR, bX}, Rows::kRep);
  hc_stored.run = [=](const PCtx& c) {
    mhc_stored(L_[c.layer].hca, hs_, c.r0, c.n, post_, comb_, pre_, x_, dec(), c.s);
    if (!taps_.empty()) keep_taps(kTPreA, c.layer, pre_, 16, c.s);
  };
  hc_stored.weights = [this, w_hc](int Li, std::vector<L2Range>& w) { w_hc(L_[Li].hca, w); };  // (P4910)

  // ---- attention
  POp aq = op("attn.q", {bX, bCS, bCSW}, {bQA, bQ, bKV, bSTG}, Rows::kHeads);
  aq.run = [=](const PCtx& c) {
    const Call v = call(c, c.layer, true);
    if (v.n <= 0) return;
    const Layer& l = L_[c.layer];
    void* ws = ews(c.sid);
    const float2* cs = l.ratio ? cs_cmp_ : cs_win_;
    // P1320: wq_a and wkv (both on x) as one call (same bits; layers whose two differ in bits: two calls)
    const Exl3Call qk[2] = {{&l.wq_a, at(x_, v.a, kHidden), kHidden, at(qa_, v.a, kQLora), 0},
                            {&l.wkv, at(x_, v.a, kHidden), kHidden, at(kv_, v.a, kHeadDim), 0}};
    // (prompt chunks: two calls — P1403's grouped call measured slower here, 12-25 dense t1: attn.q +7 ms a chunk)
    const bool qk1 = ek() == kExl3Dec && exl3_linear_n(qk, 2, ek(), v.n, c.s, ws);
    if (!qk1) exl3_linear(l.wq_a, ek(), at(x_, v.a, kHidden), v.n, kHidden, at(qa_, v.a, kQLora), c.s, ws);
    glue::rms_norm(at(qa_, v.a, kQLora), kQLora, l.q_norm, v.n, kQLora, kEps, at(qa_, v.a, kQLora), kQLora, c.s);
    exl3_linear(l.wq_b, ek(), at(qa_, v.a, kQLora), v.n, kQLora, at(q_, v.a, kQR), c.s, ws);
    if (pf_ || !patch::on(patch::dec_qrope))  // (P4907: a decode-kind step's attention rotates q itself)
      csa_q_rope(at(q_, v.a, kQR), kQR, kHeadsR, v.rows, at(cs, v.a, 32), v.n, c.s);
    if (!qk1) exl3_linear(l.wkv, ek(), at(x_, v.a, kHidden), v.n, kHidden, at(kv_, v.a, kHeadDim), c.s, ws);
    csa_kv_rows(at(kv_, v.a, kHeadDim), kHeadDim, l.kv_norm, v.rows, at(cs, v.a, 32), v.n, at(stg_, v.a, kWinRowBytes), c.s);
  };
  aq.weights = [this, w_exl3](int Li, std::vector<L2Range>& w) {
    const Layer& l = L_[Li];
    w_exl3(l.wq_a, w), w_exl3(l.wq_b, w), w_exl3(l.wkv, w);
  };
  // P4743 sp_qa (layers 0 … 19): attn.q in two — attn.qa (kRep: wq_a + wkv on x, q_norm, the window rows' kv → the
  // staged FP8 rows; replicated and row-wise: under P261 each rank its part of every lane, qr and the staged rows
  // gathered — not x, which only the kv sources' compressor and the FFN front read whole) and attn.qb (kHeads: wq_b on
  // qr for this rank's heads, q RoPE). attn.q's calls on the same rows: same bits
  POp aqa = op("attn.qa", {bX, bCS, bCSW}, {bQA, bKV, bSTG}, Rows::kRep);
  aqa.sp_gate = patch::sp_qa;
  aqa.run = [=](const PCtx& c) {
    const Call v = call(c, c.layer, true);
    if (v.n <= 0) return;
    const Layer& l = L_[c.layer];
    void* ws = ews(c.sid);
    const float2* cs = l.ratio ? cs_cmp_ : cs_win_;
    const Exl3Call qk[2] = {{&l.wq_a, at(x_, v.a, kHidden), kHidden, at(qa_, v.a, kQLora), 0},
                            {&l.wkv, at(x_, v.a, kHidden), kHidden, at(kv_, v.a, kHeadDim), 0}};
    if (!exl3_linear_n(qk, 2, ek(), v.n, c.s, ws)) {  // (P1320)
      exl3_linear(l.wq_a, ek(), at(x_, v.a, kHidden), v.n, kHidden, at(qa_, v.a, kQLora), c.s, ws);
      exl3_linear(l.wkv, ek(), at(x_, v.a, kHidden), v.n, kHidden, at(kv_, v.a, kHeadDim), c.s, ws);
    }
    glue::rms_norm(at(qa_, v.a, kQLora), kQLora, l.q_norm, v.n, kQLora, kEps, at(qa_, v.a, kQLora), kQLora, c.s);
    csa_kv_rows(at(kv_, v.a, kHeadDim), kHeadDim, l.kv_norm, v.rows, at(cs, v.a, 32), v.n, at(stg_, v.a, kWinRowBytes), c.s);
  };
  aqa.weights = [this, w_exl3](int Li, std::vector<L2Range>& w) { w_exl3(L_[Li].wq_a, w), w_exl3(L_[Li].wkv, w); };
  POp aqb = op("attn.qb", {bQA, bCS, bCSW}, {bQ}, Rows::kHeads);
  aqb.sp_own = patch::enc_cqsp;  // (P4960: sp set in the layer loop below 20)
  aqb.run = [=](const PCtx& c) {
    const Call v = call(c, c.layer, true);
    if (v.n <= 0) return;
    const Layer& l = L_[c.layer];
    if (cq(c)) {  // P4960: both head halves' wq_b (rank h's slice → heads 32h …) into the packed rows, RoPE on 64 heads
      bf16* q = q_ + cq_row(c) * kQR2;
      for (int h = 0; h < kWorld; h++)
        exl3_linear(h == c_.rank ? l.wq_b : l.cq_wq_b, ek(), at(qa_, v.a, kQLora), v.n, kQLora, q + size_t(h) * kQR, c.s,
                    ews(c.sid), int(kQR2));
      csa_q_rope(q, kQR2, kWorld * kHeadsR, v.rows, at(l.ratio ? cs_cmp_ : cs_win_, v.a, 32), v.n, c.s);
      return;
    }
    exl3_linear(l.wq_b, ek(), at(qa_, v.a, kQLora), v.n, kQLora, at(q_, v.a, kQR), c.s, ews(c.sid));
    if (pf_ || !patch::on(patch::dec_qrope))  // (P4907)
      csa_q_rope(at(q_, v.a, kQR), kQR, kHeadsR, v.rows, at(l.ratio ? cs_cmp_ : cs_win_, v.a, 32), v.n, c.s);
  };
  aqb.weights = [this, w_exl3](int Li, std::vector<L2Range>& w) { w_exl3(L_[Li].wq_b, w); };
  // the compressor of a kv source: every row of the step (layer 20 too: its compressed rows and keys are every
  // position's), causal (a ratio-2 group's first row may be an earlier row of the step)
  POp cmp = op("cmp", {bX, bCS, bCSG, bCMP, bKEY, bST}, {bKVS, bCMP, bKEY, bST}, Rows::kRep);
  cmp.causal = true;
  cmp.run = [=](const PCtx& c) {
    const Call v = call(c, c.layer, false);
    if (v.n <= 0) return;
    const Layer& l = L_[c.layer];
    CmpCache cc;
    const int k = l.ratio == 2 ? c.layer / 6 : 0;  // 2 → 0, 8 → 1, 14 → 2 (the ratio-2 kinds' layer index)
    const PosView pv = cache_->pos(l.ratio == 2 ? k_cmp2_ : k_cmp1_, k), kv = cache_->pos(l.ratio == 2 ? k_key2_ : k_key1_, k);
    cc.comp = pv.base, cc.comp_stride = pv.stride, cc.keys = kv.base, cc.key_stride = kv.stride;
    if (l.ratio == 2) {
      const StateView sv = cache_->state(k_st_, k);
      cc.state = reinterpret_cast<float*>(sv.base), cc.state_stride = sv.stride / 4;
      lin_forward_f32(l.cmp_kv, at(x_, v.a, kHidden), at(kvs_, v.a, 2 * kHeadDim), v.n, c.s);
      csa_compress(2, at(kvs_, v.a, 2 * kHeadDim), nullptr, 2 * kHeadDim, l.cmp, v.rows, at(cs_cmp_, v.a, 32),
                   at(cs_grp_, v.a, 32), v.n, cc, c.s);
      if (ci_id_ >= 0) ci_rec(k, v.a, v.n, v.rows, c.s);  // server.checkpoint_inside: the records of a fill ending at d
    } else {
      bf16* kv1 = reinterpret_cast<bf16*>(kvs_);
      lin_forward(l.cmp_kv, at(x_, v.a, kHidden), at(kv1, v.a, kHeadDim), v.n, c.s);
      csa_compress(1, nullptr, at(kv1, v.a, kHeadDim), kHeadDim, l.cmp, v.rows, at(cs_cmp_, v.a, 32),
                   at(cs_grp_, v.a, 32), v.n, cc, c.s);
    }
  };
  // the indexer of an index source (its keys: its kv source's), causal
  // P4917 idx_tail_sp: a prompt step's layers ≥ 20 (one sequence) — each rank its part of the call's rows (rank 0 the
  // first ⌈n / 2⌉, rank 1 the last ⌈n / 2⌉: one shared row when n is odd, the same bits from both), then the picks,
  // the counts (16-byte rows) and layer 20's blocks gathered (the op's collective) — row-wise passes: same bits
  auto tsp = [this](int L) { return pf_ && B_ == 1 && L >= kReplayL0 && patch::on(patch::idx_tail_sp); };
  POp idx = op("idx", {bQA, bX, bCS, bKEY, bBLK}, {bQI, bWP, bIQ, bIW, bIDX, bCNT, bCN16, bBLK}, Rows::kRep);
  idx.causal = true;
  idx.run = [=](const PCtx& c) {
    Call v = call(c, c.layer, true);
    if (v.n <= 0) return;
    if (tsp(c.layer)) {  // P4917: this rank's part of the call
      const int h = (v.n + 1) / 2, a = v.a + c_.rank * (v.n - h);
      CsaRow* rv = vrows_ + size_t(c.sid) * c_.max_rows;
      glue::call_view(d_rows_, a, h, plo_[c.layer] >= 0 ? plo_[c.layer] : -1, rv, vseq_ + c.sid, c.s);
      v.a = a, v.n = h, v.rows = rv, v.seq = vseq_ + c.sid, v.B = 1, v.maxp = pos_[a + h - 1];
    }
    const Layer& l = L_[c.layer];
    exl3_linear(l.iq_b, ek(), at(qa_, v.a, kQLora), v.n, kQLora, at(qi_, v.a, kIdxHeads * kIdxDim), c.s, ews(c.sid));
    lin_forward(l.iwp, at(x_, v.a, kHidden), at(wp_, v.a, kIdxHeads), v.n, c.s);
    IdxQ q{at(iq_.q, v.a, kIdxHeads * kIdxRowBytes), at(iq_.w, v.a, kIdxHeads)};
    const bool raw = !pf_ && patch::on(patch::idx_fuse);  // P4950: the pass prepares the queries (one launch)
    if (!raw)
      idx_q_prep(at(qi_, v.a, kIdxHeads * kIdxDim), kIdxHeads * kIdxDim, at(wp_, v.a, kIdxHeads), kIdxHeads, v.rows,
                 at(cs_cmp_, v.a, 32), v.n, q, c.s);
    const int own = kv_owner(c.layer);
    const bool r2 = l.ratio == 2;
    IdxRun r;
    if (raw) {
      r.qi = at(qi_, v.a, kIdxHeads * kIdxDim), r.ldqi = kIdxHeads * kIdxDim, r.wp = at(wp_, v.a, kIdxHeads);
      r.ldwp = kIdxHeads, r.cs = at(cs_cmp_, v.a, 32);
    }
    r.ratio = l.ratio;
    const PosView kv = cache_->pos(r2 ? k_key2_ : k_key1_, r2 ? own / 6 : 0);
    r.keys = kv.base, r.key_stride = kv.stride, r.q = q, r.rows = v.rows, r.seqs = v.seq, r.B = v.B, r.max_pos = v.maxp;
    if (c.layer == kCandSource) r.blocks = at(blk_, v.a, kCandBlocks);
    if (l.cand) r.cand = at(blk_, v.a, kCandBlocks), r.ldc = kCandBlocks;
    r.idx = at(idx_, v.a, kIdxTop), r.cnt = cnt_ + v.a, r.prefill = pf_;
    idx_run(r, v.n, cache_->ws(ws_idx_), idx_ws_, c.s);
    if (pf_ && (c.layer < kReplayL0 || tsp(c.layer)))  // P4740 / P4917: the counts also in 16-byte rows — what the
      // gather moves (attn.core reads them back)
      CUDA_CHECK(cudaMemcpy2DAsync(cnt16_ + size_t(v.a) * 4, 16, cnt_ + v.a, 4, 4, v.n, cudaMemcpyDeviceToDevice, c.s));
    if (!taps_.empty()) keep_taps(kTTopk, c.layer, idx_, kIdxTop * 4, c.s);
  };
  // P4740 sp_idx: the index sources below layer 20 (2, 8, 14) — every row's picks from its own query row and the cache's
  // keys (written for every row by cmp before it), sorted by entry: row-wise, so not causal among the step's rows; under
  // P261 each rank its part of every lane, the picks + counts (16-byte rows) gathered for attn.core
  POp idx_sp = idx;
  idx_sp.causal = false, idx_sp.sp = true, idx_sp.sp_gate = patch::sp_idx;
  idx_sp.reads = {bQA, bX, bCS, bKEY}, idx_sp.writes = {bQI, bWP, bIQ, bIW, bIDX, bCN16};
  // P4917: the tail's gather — planned only in prompt steps with the patch on (P4601 idx_tail_step, set by step(): the
  // plan key holds the patch state, not pf_, so a decode-kind plan of M rows is never a prompt step's); decode plans
  // never issue it
  idx.coll.kind = PColl::kCustom, idx.coll.need = patch::idx_tail_step;
  idx.coll.reads = {bIDX, bCN16, bBLK}, idx.coll.writes = {bIDX, bCN16, bBLK};
  idx.coll.custom = [=](const PCtx& c, PComm& pc, bool async) -> int {
    if (!tsp(c.layer)) return -1;
    Call v;  // the call's rows as call(c, layer, true) takes them (host only: no view)
    int e = c.r0 + c.n;
    v.a = c.r0;
    if (plo_[c.layer] >= 0) rows_of(c, c.layer, v.a, e);
    v.n = e - v.a;
    if (v.n <= 0) return -1;
    const int h = (v.n + 1) / 2;
    const long long st = v.n - h;  // rank 1's part starts st rows after rank 0's
    const size_t a = size_t(v.a) + size_t(c_.rank) * size_t(st);
    AgPiece pc3[3];
    int np = 0;
    pc3[np++] = AgPiece{idx_ + a * kIdxTop, idx_ + size_t(v.a) * kIdxTop, kIdxTop * 4, kIdxTop * 4, 0, st * kIdxTop * 4, kIdxTop * 4};
    pc3[np++] = AgPiece{cnt16_ + a * 4, cnt16_ + size_t(v.a) * 4, 16, 16, 0, st * 16, 16};
    // layer 20's blocks — not when every later candidate pass takes the plain form (P4916: ≤ 16,384 entries)
    if (c.layer == kCandSource && !(pos_[v.a + v.n - 1] + 1 <= long(kCandBlocks) * kCandBlock && patch::on(patch::idx_cand_all))) {
      const long long rb = (long long)kCandBlocks * sizeof(idxsel::Cand);
      pc3[np++] = AgPiece{blk_ + a * kCandBlocks, blk_ + size_t(v.a) * kCandBlocks, rb, rb, 0, st * rb, int(rb)};
    }
    return pc.gather_rows(pc3, np, h, c.s, async);
  };
  // P4760 attn_xh: a prompt step's attention writes the wo_a slices' operands into o's buffer ([4][max_rows][4096] fp16,
  // group j at xh_of(j, row)) and attn.o takes them as given (P1403); the same predicate in both ops of a step
  auto xh_fold = [this] {
    return pf_ && !pf8_ && patch::on(patch::attn_xh) && patch::on(patch::exl3_pfn) && patch::on(patch::csa_pf) &&
           (patch::on(patch::csa_pf32) || patch::on(patch::csa_pf32x));
  };
  auto xh_of = [this](int j, int row) {
    return reinterpret_cast<half*>(o_) + (size_t(j) * c_.max_rows + row) * kOGroupIn;
  };
  // (the window ring takes the step's rows in attn.ring, after the attention: P4960's SP attention runs a lane's part)
  POp core = op("attn.core", {bQ, bSTG, bIDX, bCNT, bCN16, bCS, bCSW, bWIN, bCMP}, {bO, bCNT}, Rows::kHeads);
  core.causal = true;
  // P4996 core_pf6: the attention core a P350 prefetch point at window 2 (6 MiB: done inside the core; P4990's 16 MiB
  // ran into attn.o's grids) — a no-call op right before attn.core
  POp core_pf6 = op("core.pf", {}, {}, Rows::kRep);  // (sp below 20: inside the indexer's SP run, as no op)
  core_pf6.pf_at = 2, core_pf6.pf_gate = patch::core_pf6;
  core_pf6.run = [](const PCtx&) {};  // (a run: SP-eligible below 20, so the indexer's SP run is not cut)
  core.sp_own = core.sp_causal = patch::enc_cqsp, core.causal_reads = {bSTG};  // (P4960: the window rows before its own)
  core.run = [=](const PCtx& c) {
    const Call v = call(c, c.layer, true);
    if (v.n <= 0) return;
    const Layer& l = L_[c.layer];
    if (pf_ && l.isrc && (c.layer < kReplayL0 || tsp(c.layer)))  // P4740 / P4917: the call's counts back from the
      // 16-byte rows (the peer's gathered)
      CUDA_CHECK(cudaMemcpy2DAsync(cnt_ + v.a, 4, cnt16_ + size_t(v.a) * 4, 16, 4, v.n, cudaMemcpyDeviceToDevice, c.s));
    if (cq(c)) {  // P4960: the prefill attention of each head half h — rank h's call on these rows (its q, sink, groups)
      const size_t u = cq_row(c);
      CsaAttn ah[kWorld];
      for (int h = 0; h < kWorld; h++) {
        CsaAttn& a = ah[h];
        a.q = q_ + u * kQR2 + size_t(h) * kQR, a.ldq = kQR2;
        a.staged = at(stg_, v.a, kWinRowBytes), a.ring = cache_->ring(k_win_, c.layer);
        if (l.ratio) {
          const int own = kv_owner(c.layer);
          const PosView pv = cache_->pos(l.ratio == 2 ? k_cmp2_ : k_cmp1_, l.ratio == 2 ? own / 6 : 0);
          a.comp = pv.base, a.comp_stride = pv.stride, a.idx = at(idx_, v.a, kIdxTop), a.cnt = cnt_ + v.a;
        }
        a.sink = h == c_.rank ? l.sink : l.cq_sink, a.cs = at(l.ratio ? cs_cmp_ : cs_win_, v.a, 32);
        if (xh_fold()) {  // P4760: groups 4h … 4h + 3's operands (their slices' suh)
          a.xh = cq_xh(kOGroupsR * h, u), a.xh_gs = long(c_.max_rows / 2) * kOGroupIn;
          for (int j = 0; j < kOGroupsR; j++) a.suh[j] = (h == c_.rank ? l.wo_a[j] : l.cq_wo_a[j]).suh;
        } else {
          a.o = o_ + u * kQR2 + size_t(h) * kQR, a.ldo = kQR2;
        }
      }
      if (patch::on(patch::cq_pair) && (patch::on(patch::csa_pf32) || patch::on(patch::csa_pf32x)))
        csa_attn_p4619_pair(ah[0], ah[1], v.rows, v.n, c.s);  // P4962: both halves in one call
      else
        for (int h = 0; h < kWorld; h++) csa_attn(ah[h], v.rows, v.n, true, nullptr, 0, c.s);
      return;
    }
    CsaAttn a;
    a.q = at(q_, v.a, kQR), a.staged = at(stg_, v.a, kWinRowBytes), a.ring = cache_->ring(k_win_, c.layer);
    if (l.ratio) {
      const int own = kv_owner(c.layer);
      const PosView pv = cache_->pos(l.ratio == 2 ? k_cmp2_ : k_cmp1_, l.ratio == 2 ? own / 6 : 0);
      a.comp = pv.base, a.comp_stride = pv.stride, a.idx = at(idx_, v.a, kIdxTop), a.cnt = cnt_ + v.a;
    }
    a.sink = l.sink, a.cs = at(l.ratio ? cs_cmp_ : cs_win_, v.a, 32), a.o = at(o_, v.a, kQR);
    a.q_raw = !pf_ && patch::on(patch::dec_qrope);  // P4907: attn.q / attn.qb left q unrotated
    if (xh_fold()) {  // P4760
      a.xh = xh_of(0, v.a), a.xh_gs = long(c_.max_rows) * kOGroupIn;
      for (int j = 0; j < kOGroupsR; j++) a.suh[j] = l.wo_a[j].suh;
    }
    if (!pf_ && v.n > dec_rows_) qlog::fail("attn", "a decode-kind call of %d rows (workspace %d)", v.n, dec_rows_);
    csa_attn(a, v.rows, v.n, pf_, reinterpret_cast<float*>(cache_->ws(ws_attn_)), csa_attn_ws_bytes(dec_rows_), c.s);
  };
  // the window ring takes the call's rows within kWinRing of the step's end (after the attention that read the ring):
  // every row of the call (a lane's: also under P4960) — k_ring_store reads the rows' slot / pos / pend only (no view)
  POp ring = op("attn.ring", {bSTG}, {bWIN}, Rows::kRep);
  ring.run = [=](const PCtx& c) {
    int a = c.r0, e = c.r0 + c.n;
    if (c.layer >= kReplayL0 && plo_[c.layer] >= 0) rows_of(c, c.layer, a, e);  // (call(c, layer, true)'s rows)
    if (e <= a) return;
    const RingView rg = cache_->ring(k_win_, c.layer);
    if (ci_id_ >= 0) ci_ring(c.layer, a, e - a, d_rows_ + a, rg, c.s);  // server.checkpoint_inside: the ring at d kept
    else csa_ring_store(at(stg_, a, kWinRowBytes), d_rows_ + a, e - a, rg, c.s);
  };
  auto ao = [&](bool clip) {
    POp o = op("attn.o", {bO}, {bOA, bAR}, Rows::kCols);
    if (!clip) o.sp_own = patch::enc_cqsp;  // (P4960: sp set in the layer loop)
    o.run = [=](const PCtx& c) {
      const Call v = call(c, c.layer, clip);
      if (v.n <= 0) return;
      const Layer& l = L_[c.layer];
      void* ws = ews(c.sid);
      if (cq(c)) {  // P4960: the 8 group slices into the packed rows' oa [8192], then wo_b as the two ranks' K halves —
                    // this rank's (the partial its reduce-scatter adds to), then the peer's added (one fp32 add a value)
        const size_t u = cq_row(c);
        bf16* oa = oa_ + u * kOL2;
        for (int h = 0; h < kWorld; h++) {
          Exl3Call g[kOGroupsR];
          for (int j = 0; j < kOGroupsR; j++) {
            const int gi = kOGroupsR * h + j;
            g[j] = Exl3Call{h == c_.rank ? &l.wo_a[j] : &l.cq_wo_a[j], o_ + u * kQR2 + size_t(gi) * kOGroupIn, int(kQR2),
                            oa + size_t(gi) * kOLora, int(kOL2)};
            if (xh_fold()) g[j].x = nullptr, g[j].ldx = 0, g[j].xh = cq_xh(gi, u);
          }
          if (xh_fold()) {
            if (!exl3_linear_n(g, kOGroupsR, ek(), v.n, c.s, ws)) qlog::fail("attn.o", "P4760: exl3_linear_n not taken");
          } else {
            for (int j = 0; j < kOGroupsR; j++) exl3_linear(*g[j].w, ek(), g[j].x, v.n, int(kQR2), g[j].y, c.s, ws, int(kOL2));
          }
        }
        exl3_linear(l.wo_b, ek(), oa + size_t(c_.rank) * kOLoraR, v.n, int(kOL2), at(ar_, v.a, kHidden), c.s, ws);
        exl3_linear_acc(l.cq_wo_b, ek(), oa + size_t(1 - c_.rank) * kOLoraR, v.n, int(kOL2), at(ar_, v.a, kHidden), c.s,
                        ws);
        return;
      }
      // group j's 8 heads (4096 of o) → its 1024 (o_lora) — model.py's einsum; P1320: the 4 as one call (same bits)
      Exl3Call g[kOGroupsR];
      for (int j = 0; j < kOGroupsR; j++)
        g[j] = Exl3Call{&l.wo_a[j], at(o_, v.a, kQR) + size_t(j) * kOGroupIn, kQR, at(oa_, v.a, kOLoraR) + size_t(j) * kOLora,
                        kOLoraR};
      if (xh_fold()) {  // P4760: the operands the attention wrote (P1403 takes them; nothing else reads o)
        for (int j = 0; j < kOGroupsR; j++) g[j].x = nullptr, g[j].ldx = 0, g[j].xh = xh_of(j, v.a);
        if (!exl3_linear_n(g, kOGroupsR, ek(), v.n, c.s, ws)) qlog::fail("attn.o", "P4760: exl3_linear_n not taken");
      } else if (ek() != kExl3Dec || !exl3_linear_n(g, kOGroupsR, ek(), v.n, c.s, ws))  // (prompt: no P1403 here)
        for (int j = 0; j < kOGroupsR; j++) exl3_linear(*g[j].w, ek(), g[j].x, v.n, kQR, g[j].y, c.s, ws, kOLoraR);
      float* y = zar_slot(c, 0, v.a, v.n);  // P760 (null: the base, ar_)
      exl3_linear(l.wo_b, ek(), at(oa_, v.a, kOLoraR), v.n, kOLoraR, y ? y : at(ar_, v.a, kHidden), c.s, ws);
    };
    o.weights = [this, w_exl3](int Li, std::vector<L2Range>& w) {
      const Layer& l = L_[Li];
      for (const Exl3Lin& x : l.wo_a) w_exl3(x, w);
      w_exl3(l.wo_b, w);
    };
    ar(o, clip);
    return o;
  };
  auto to_y = [&](const char* name, bool attn) {  // y = bf16(the all-reduced fp32 rows)
    POp o = op(name, {bAR}, {bY}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      if (c.layer < kReplayL0 && (attn ? y32() : y32_attn(c.layer + 1))) return;  // P4742: its reader takes ar_
      const Call v = call(c, c.layer, true);
      if (v.n <= 0) return;
      if (zar_.stage) {  // P760: the zero-copy call's sum (its all-reduce issued nothing: the chunks rung here)
        if (zar_.stage != 2 || zar_.layer != c.layer || zar_.M != v.n || zar_.buf != at(ar_, v.a, kHidden))
          qlog::fail("zar", "%s layer %d: the zero-copy call of layer %d (stage %d, %d rows) is not this one's",
                     attn ? "attn.y" : "ffn.y", c.layer, zar_.layer, zar_.stage, zar_.M);
        comm_->zar_take(zar_.own, v.n, kHidden, 1, at(y_, v.a, kHidden), kHidden, nullptr, 0, c.s);
        zar_ = ZarState{};
        return;
      }
      f32_to_bf16(at(ar_, v.a, kHidden), size_t(v.n) * kHidden, at(y_, v.a, kHidden), c.s);
    };
    return o;
  };
  POp hcf = op("hc.ffn", {bY, bAR, bHS, bPO, bCO, bPR}, {bHS, bPO, bCO, bPR, bX}, Rows::kRep);
  hcf.run = [=](const PCtx& c) {
    const Call v = call(c, c.layer, true);
    if (v.n <= 0) return;
    if (c.layer < kReplayL0 && y32()) mhc_boundary32(L_[c.layer].hcf, ar_, hs_, v.a, v.n, post_, comb_, pre_, x_, c.s);  // P4742
    else mhc_boundary(L_[c.layer].hcf, y_, hs_, v.a, v.n, post_, comb_, pre_, x_, dec(), c.s);
    if (!taps_.empty()) keep_taps(kTAttn, c.layer, hs_, int(kR2), c.s), keep_taps(kTPreF, c.layer, pre_, 16, c.s);
  };
  hcf.weights = [this, w_hc](int Li, std::vector<L2Range>& w) { w_hc(L_[Li].hcf, w); };  // (P4910)
  POp hcf_t = hcf;  // layers ≥ 20: y alone (P4742 reads ar_ only below 20)
  hcf_t.reads = {bY, bHS, bPO, bCO, bPR};
  // the shared expert's half: an fp32 partial the MoE's combine adds before the all-reduce (decode: a side op)
  // P4610 shared_side: on a side stream beside the router and the routed experts (decode plans), joined before moe.comb
  // P4617 pf_ffn_ab (prefill lanes): lane 0's half here, lane ≥ 1's in shared.b after the routed experts (below)
  auto shared_rows = [=](const PCtx& c) {
    const Call v = call(c, c.layer, true);
    if (v.n <= 0) return;
    const Layer& l = L_[c.layer];
    void* ws = ews(c.sid);
    const Exl3Call g[2] = {{&l.sh_w1, at(x_, v.a, kHidden), kHidden, at(sg_, v.a, kSharedInterR), 0},
                           {&l.sh_w3, at(x_, v.a, kHidden), kHidden, at(su_, v.a, kSharedInterR), 0}};
    if (!exl3_linear_n(g, 2, ek(), v.n, c.s, ws))  // P1320: w1 + w3 as one call (same bits)
      for (const Exl3Call& e : g) exl3_linear(*e.w, ek(), e.x, v.n, kHidden, e.y, c.s, ws);
    glue::swiglu_clamp(at(sg_, v.a, kSharedInterR), at(su_, v.a, kSharedInterR), v.n, kSharedInterR,
                       at(sa_, v.a, kSharedInterR), c.s);
    exl3_linear(l.sh_w2, ek(), at(sa_, v.a, kSharedInterR), v.n, kSharedInterR, at(sd_, v.a, kHidden), c.s, ws);
  };
  POp shared = op("shared", {bX}, {bSG, bSA, bSD}, Rows::kHeads);
  shared.side = true, shared.stream = 2, shared.gate = patch::shared_side;
  shared.run = [=](const PCtx& c) {
    if (c.lane >= 1 && patch::on(patch::pf_ffn_ab)) return;  // (its rows: shared.b's)
    shared_rows(c);
  };
  POp shared_b = op("shared.b", {bX}, {bSG, bSA, bSD}, Rows::kHeads);
  shared_b.run = [=](const PCtx& c) {
    if (c.lane < 1 || !patch::on(patch::pf_ffn_ab)) return;  // (decode, eager, P4617 off: shared ran them)
    shared_rows(c);
  };
  shared.weights = [this, w_exl3](int Li, std::vector<L2Range>& w) {
    const Layer& l = L_[Li];
    w_exl3(l.sh_w1, w), w_exl3(l.sh_w3, w), w_exl3(l.sh_w2, w);
  };
  // the experts read their weights once a chunk: one call over the step's rows — the router + the routed experts (moe,
  // into the MoE scratch), then their combine with the shared partial (moe.comb) → all-reduce; moe_forward's calls in
  // its order, split so that the shared expert (a side op) joins at the combine, not before the router
  const int bMS = p.buf("moe.scratch", nullptr, 0, true, false);
  // P4741 sp_route (prompt chunks, layers 0 … 19): the router as its own row-wise op before the experts — moe_route over
  // the call's rows → their ids / weights [n][6] (rid_ / rwt_ at the rows), copied into 64-byte rows of rt_ (ids at 0,
  // weights at 32: what the SP gather moves); under P261 each rank its part of every lane. moe then copies every row
  // back and plans from them (moe_plan_ids: the plan moe_route's top-K makes from the same ids), the experts and the
  // combine read them. The router call's own plan in the scratch (its rows only) is overwritten by that plan before
  // anything reads it: the scratch, rid_ and rwt_ are not named (the ops that touch them run on the one stream, in
  // this order, the previous layer's combine before)
  auto rsplit = [this](int L) { return pf_ && L < kReplayL0 && patch::on(patch::sp_route); };
  constexpr size_t kRtRow = 64, kRtWts = 32, kIdRow = size_t(kTopK) * 4;
  POp route = op("moe.route", {bX}, {bRT}, Rows::kRep);
  route.sp_gate = patch::sp_route;
  route.run = [=](const PCtx& c) {
    if (!rsplit(c.layer)) return;
    const Call v = call(c, c.layer, false);
    if (v.n <= 0) return;
    int* ids = rid_ + size_t(v.a) * kTopK;
    float* wts = rwt_ + size_t(v.a) * kTopK;
    moe_route(L_[c.layer].moe, moe_sc_, at(x_, v.a, kHidden), img_ ? d_img_ + v.a : nullptr, v.n, false, ids, wts, c.s);
    uint8_t* r = rt_ + size_t(v.a) * kRtRow;
    CUDA_CHECK(cudaMemcpy2DAsync(r, kRtRow, ids, kIdRow, kIdRow, v.n, cudaMemcpyDeviceToDevice, c.s));
    CUDA_CHECK(cudaMemcpy2DAsync(r + kRtWts, kRtRow, wts, kIdRow, kIdRow, v.n, cudaMemcpyDeviceToDevice, c.s));
  };
  // P4944 moe_q_comb: a decode-kind call the experts' queue runs does moe.comb's combine inside it (the shared partial
  // is written before the moe op: P4610's side stream off), moe.comb then only all-reduces — both ops ask this
  auto cfold = [this, rsplit](const PCtx& c, const Call& v, bool clip) {
    return !pf_ && v.a == 0 && !(clip && plo_[c.layer] >= 0) && !rsplit(c.layer) && !patch::on(patch::shared_side) &&
           moe_comb_folds(L_[c.layer].moe, v.n, true);
  };
  // (no weights named: the decode plans' prefetch keeps the router with moe, which runs it there)
  auto moe = [&](bool clip) {
    POp o = op("moe", {bX, bRT}, {bMS}, Rows::kWhole);
    o.whole_rows = kCall;
    o.run = [=](const PCtx& c) {
      const Call v = call(c, c.layer, clip);
      if (v.n <= 0) return;
      const MoeW& W = L_[c.layer].moe;
      const int q8 = pf8_ ? kMoeQ8Fp8U : -1;  // prompt chunks at the official precision when prefill_8bit = "fp8" (model.py linear 181-198)
      if (rsplit(c.layer)) {  // P4741: the rows' ids / weights from moe.route (gathered)
        int* ids = rid_ + size_t(v.a) * kTopK;
        float* wts = rwt_ + size_t(v.a) * kTopK;
        const uint8_t* r = rt_ + size_t(v.a) * kRtRow;
        CUDA_CHECK(cudaMemcpy2DAsync(ids, kIdRow, r, kRtRow, kIdRow, v.n, cudaMemcpyDeviceToDevice, c.s));
        CUDA_CHECK(cudaMemcpy2DAsync(wts, kIdRow, r + kRtWts, kRtRow, kIdRow, v.n, cudaMemcpyDeviceToDevice, c.s));
        moe_plan_ids(W, moe_sc_, ids, wts, v.n, false, c.s);
        moe_experts(W, moe_sc_, at(x_, v.a, kHidden), ids, wts, v.n, false, c.s, q8);
      } else {
        moe_route(W, moe_sc_, at(x_, v.a, kHidden), img_ ? d_img_ + v.a : nullptr, v.n, !pf_, nullptr, nullptr, c.s);
        if (cfold(c, v, clip))  // P4944
          moe_experts_comb(W, moe_sc_, at(x_, v.a, kHidden), nullptr, nullptr, v.n, true, at(sd_, v.a, kHidden), true,
                           kHidden, at(ar_, v.a, kHidden), true, kHidden, c.s, q8);
        else
          moe_experts(W, moe_sc_, at(x_, v.a, kHidden), nullptr, nullptr, v.n, !pf_, c.s, q8);
      }
      if (ecount_) moe_count_used(W, moe_sc_, ecnt_ + 2 * c.layer, c.s);  // (tests: expert_count; eager steps only)
    };
    o.weights = [this](int Li, std::vector<L2Range>& w) {
      w.push_back({L_[Li].moe.router, size_t(kExperts) * kH2});
    };
    return o;
  };
  // P4617 pf_ffn_ab: lane by lane (row-wise: a lane's rows from their scratch row — the moe call's rows start at its
  // first row, rlo_ on a clipped layer), each lane's all-reduce right after its call
  auto comb = [&](bool clip) {
    POp o = op("moe.comb", {bMS, bSD}, {bAR}, Rows::kWhole);
    o.whole_rows = kCall;
    o.by_lane = patch::pf_ffn_ab;
    o.run = [=](const PCtx& c) {
      const Call v = call(c, c.layer, clip);
      if (v.n <= 0 || cfold(c, v, clip)) return;  // (P4944: the moe op combined)
      const int t0 = v.a - (clip && plo_[c.layer] >= 0 ? rlo_[c.layer] : 0);
      const int* ids = rsplit(c.layer) ? rid_ + size_t(v.a) * kTopK : nullptr;  // (P4741: given at row t0 = v.a)
      float* y = t0 == 0 ? zar_slot(c, 1, v.a, v.n) : nullptr;  // P760 (null: the base, ar_)
      moe_combine(L_[c.layer].moe, moe_sc_, ids, v.n, at(sd_, v.a, kHidden), true, kHidden, y ? y : at(ar_, v.a, kHidden),
                  true, kHidden, c.s, t0);
    };
    ar(o, clip);
    return o;
  };

  // P4918 sp_end19: layer 19 → 20 under P261. (a) layer 20's boundary reads R and the coefficients of every row: an
  // SP op that does nothing (hc.keep: named as rewriting them, SP only while the patch is on) makes their gather a
  // call of its own after x's (layer 19's shared expert and experts waited for one call of both), under the experts; (b) layer 19's MoE sum as an fp32 reduce-scatter (its only reader, ffn.y, is SP) under this patch's id
  // instead of P905's — the same rows, the same fp32 adds: same bits. (12-29 t1: hc.keep after the experts put R's
  // 82 MB a lane on the link under the reduce-scatter — layer 19's comb waited 12 ms on it)
  POp hc_keep = op("hc.keep", {bHS, bPO, bCO, bPR}, {bHS, bPO, bCO, bPR}, Rows::kRep);
  hc_keep.sp_gate = patch::sp_end19;
  hc_keep.run = [](const PCtx&) {};
  // … right after the router, behind a non-SP op that does nothing (sp.cut: it ends hc.ffn's SP run, so x's and the
  // router rows' gather is its own call, issued before R's — the shared expert and the experts wait for that one only)
  POp sp_cut = op("sp.cut", {}, {}, Rows::kRep);
  sp_cut.sp = false;
  sp_cut.run = [](const PCtx&) {};
  POp comb19 = comb(false);
  comb19.coll.rs32 = patch::sp_end19;

  // P4618 pf_tail_ab: a barrier (no call: lanes plans only, kWhole while the patch is on) between the step's halves'
  // lanes and the tail's (rows_of) in layer 20 — every lane of the ops before it runs before any lane after it
  POp tail_cut = op("tail.cut", {}, {}, Rows::kWhole);
  tail_cut.whole_rows_at = [] { return patch::on(patch::pf_tail_ab) ? 0 : 1; };

  // ---- the layer kinds: (Engram, first, ratio / source / index kind, ≥ 20, a drafter tap layer)
  std::map<std::string, int> kinds;
  std::vector<int> lk(kLayers);
  for (int i = 0; i < kLayers; i++) {
    const Layer& l = L_[i];
    const bool clip = i >= kReplayL0, mh = i >= kDrTargets[0] && i <= kDrTargets[2];
    // P261 (pf_sp): below layer 20 (rows not clipped by P4600) the row-wise replicated ops — the mHC boundaries, the
    // Engram gate, y = bf16(the sum) — on this rank's part of every lane; their outputs gathered where a non-SP op reads
    // them (x for the attention / FFN fronts; layer 20's boundary reads R, the coefficients and y), the fp32 all-reduces
    // whose sums only SP ops read as fp32 reduce-scatters (P905)
    auto sp = [clip](POp o) {
      o.sp = !clip;
      return o;
    };
    std::vector<POp> ops;
    if (i == 0) ops.push_back(sp(hc0));
    else if (l.eng >= 0) ops.insert(ops.end(), {sp(hc_post), efetch, erows, ewkv, ekv, sp(egate), sp(hc_stored)});
    else ops.push_back(sp(hc_attn(mh, !clip)));
    if (i == kReplayL0) ops.push_back(tail_cut);  // (P4618: hc.attn ran every row of both halves)
    if (clip) ops.push_back(aq);
    else ops.insert(ops.end(), {sp(aqa), sp(aqb)});  // (P4743; aqb SP only row-owned: P4960)
    if (l.src) ops.push_back(cmp);
    if (i == kReplayL0) ops.push_back(tail_cut);  // (… and the compressor: layer 20's index pass reads its keys)
    if (l.isrc) ops.push_back(clip ? idx : idx_sp);
    ops.insert(ops.end(), {sp(core_pf6), sp(core), ring, sp(ao(clip)), sp(to_y("attn.y", true)), sp(clip ? hcf_t : hcf)});  // (P4996: core.pf; P4960)
    if (!clip) ops.push_back(sp(route));  // (P4741: in hc.ffn's SP run — its rows go with x's gather)
    if (i == kReplayL0 - 1) ops.insert(ops.end(), {sp_cut, sp(hc_keep)});  // (P4918)
    if (i == kReplayL0 - 1) ops.insert(ops.end(), {shared, moe(clip), shared_b, comb19, sp(to_y("ffn.y", false))});
    else ops.insert(ops.end(), {shared, moe(clip), shared_b, comb(clip), sp(to_y("ffn.y", false))});
    const std::string key = std::string(i == 0 ? "first" : l.eng >= 0 ? "engram" : "plain") + ".r" +
                            std::to_string(l.ratio) + (l.src ? ".src" : "") + (l.isrc ? ".idx" : "") +
                            (l.cand ? ".cand" : "") + (i == kCandSource ? ".blocks" : "") + (clip ? ".tail" : "") +
                            (mh ? ".tap" : "") + (i == kReplayL0 - 1 ? ".end" : "");
    auto it = kinds.find(key);
    lk[i] = it != kinds.end() ? it->second : (kinds[key] = p.kind(key, ops));
  }
  p.layers(lk);

  // ---- post: the last boundary, the head (kWhole: the logit rows)
  POp last = op("hc.last", {bY, bHS, bPO, bCO, bPR}, {bHS, bX}, Rows::kRep);
  last.run = [=](const PCtx& c) {
    const Call v = call(c, kLayers - 1, true);
    if (v.n <= 0) return;
    mhc_last(at(y_, v.a, kHidden), at(hs_, v.a, size_t(kHc) * kHidden), at(post_, v.a, 4), at(comb_, v.a, 16),
             at(pre_, v.a, 4), final_norm_, at(x_, v.a, kHidden), nullptr, v.n, c.s);
    if (!taps_.empty()) keep_taps(kTFfn, kLayers - 1, hs_, int(kR2), c.s), keep_taps(kTStages, 0, x_, int(kH2), c.s);
  };
  POp hd = op("head", {bX}, {bHEAD}, Rows::kWhole);
  hd.run = [=](const PCtx& c) { head(c.s); };
  hd.weights = [this, w_exl3](int, std::vector<L2Range>& w) { w_exl3(head_, w); };
  // P4991 ctx_side (decode-kind steps with the drafter): its context rows as plan ops — draft.mp (main_proj; P4992: this
  // rank's columns) on side stream 3 forked right after layer 39's hc.attn (the last writer of main_hidden), P4992's
  // gather (draft.mp.g, a main collective before the head: draft.mp is long done by then), draft.kv (main_norm, the
  // stages' wkv / rings) on stream 3 under the head, joined at the graph's end — instead of DraftIface::ctx after the
  // plan (step()). Off (or a prompt step): nothing here, step() calls ctx as before. The same calls: same bits
  const int bDMP = p.buf("draft.mp", nullptr, 0, true), bDRG = p.buf("draft.ring", nullptr, 0, true);
  auto ctxp = [this] { return dr_ && !pf_ && !skip_ && patch::on(patch::ctx_side); };
  POp dmp = op("draft.mp", {bMH}, {bDMP}, Rows::kRep);  // (kRep: no lane barrier in prompt plans)
  dmp.side = true, dmp.early = true, dmp.stream = 3, dmp.gate = patch::ctx_side;
  dmp.run = [=](const PCtx& c) {
    if (ctxp()) dr_->ctx_mp(mh_, d_rows_, M_, c.s);
  };
  POp dmpg = op("draft.mp.g", {}, {}, Rows::kRep);
  dmpg.coll.kind = PColl::kCustom, dmpg.coll.reads = {bDMP}, dmpg.coll.writes = {bDMP};
  dmpg.coll.need = patch::mp_split, dmpg.coll.dec_only = true;
  dmpg.pdl = [](int) { return true; };  // (its gather launches as a programmatic dependent, P077: draft.mp's join cut)
  dmpg.coll.custom = [this, ctxp](const PCtx& c, PComm& pc, bool async) -> int {
    return ctxp() ? dr_->ctx_gather(pc, M_, c.s, async) : -1;
  };
  POp dkv = op("draft.kv", {bDMP}, {bDRG}, Rows::kRep);
  dkv.side = true, dkv.stream = 3, dkv.gate = patch::ctx_side;
  dkv.run = [=](const PCtx& c) {
    if (ctxp()) dr_->ctx_rest(M_, c.s);
  };
  p.post({last, dmp, dmpg, dkv, hd});
  (void)bWIN, (void)bQI, (void)bWP, (void)bIQ, (void)bIW, (void)bCN16;
}

// ---- the step -------------------------------------------------------------------------------------------------------
void Engine::hist_push(int sl, long p0, const int* ids, const uint8_t* live, int n) {
  auto& t = tok_[sl];
  auto& lv = live_[sl];
  t.resize(size_t(p0)), lv.resize(size_t(p0));
  t.insert(t.end(), ids, ids + n), lv.insert(lv.end(), live, live + n);
}

const float* Engine::step(int kind, const std::vector<int>& ids, const std::vector<int>& pos,
                          const std::vector<int>& slot, const std::vector<int>& ss, bool all_logits,
                          const std::vector<int>& rows) {
  const int M = int(ids.size()), B = int(slot.size()), S = c_.slots;
  const CiReq ciq = ci_req_;  // server.checkpoint_inside: this step's only (a throw below leaves none pending — the
  ci_req_ = CiReq{}, ci_done_ = -1, ci_id_ = -1;  // binding empties its buffer)
  std::vector<int> given;  // set_input_embeds' rows: this step's only (dropped if the step fails)
  given.swap(vgiven_);
  lslot_.clear();  // (server.checkpoint_resend: set again below when this is a LAST step that ends)
  if (!kind_ok(kind) || M == 0 || M > c_.max_rows || int(pos.size()) != M || int(ss.size()) != B + 1 || ss[0] != 0 ||
      ss[B] != M || B > S)
    qlog::fail("step", "bad input · kind %d · M %d · B %d", kind, M, B);
  const bool pf = kind == kPrompt || kind == kLast;  // prefill-kind (iface §1.3 table: engine.cpp)
  if (!pf && M > dec_rows_) qlog::fail("step", "a decode-kind step of %d rows (at most %d)", M, dec_rows_);
  const int R = !rows.empty() ? int(rows.size()) : all_logits ? M : B;
  if (R > c_.logit_rows) qlog::fail("step", "logit rows %d > %d (prefill chunks: the last rows)", R, c_.logit_rows);
  std::vector<long> end(B);
  std::vector<char> seen(S, 0);
  std::vector<CsaRow> crow(M);
  std::vector<idxsel::Seq> iseq(B);
  std::vector<int> lrow(R);
  int mp = 0;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b], n = ss[b + 1] - ss[b];
    if (sl < 0 || sl >= S || seen[sl] || n < 1 || (!pf && n > kSpecRows))
      qlog::fail("step", "sequence %d: slot %d, %d rows (%s)", b, sl, n, kind_name(kind));
    seen[sl] = 1;
    for (int j = 0; j < n; j++)
      if (pos[ss[b] + j] != hist_[sl] + j)
        qlog::fail("step", "slot %d position %d ≠ history %ld + %d", sl, pos[ss[b] + j], hist_[sl], j);
    end[b] = pos[ss[b + 1] - 1] + 1;
    if (end[b] > c_.ctx) qlog::fail("step", "slot %d position %ld ≥ context %ld", sl, end[b] - 1, c_.ctx);
    mp = std::max(mp, int(end[b]) - 1);
    for (int j = 0; j < n; j++) {
      const int r = ss[b] + j, p = pos[r];
      crow[r] = CsaRow{p, sl, ss[b], pos[ss[b]], int(end[b]) - 1, std::max(0, p - (kWindow - 1))};
    }
    iseq[b] = idxsel::Seq{sl, pos[ss[b]], ss[b], n};
  }
  if (!rows.empty())
    for (int r = 0; r < R; r++) {
      if (rows[r] < 0 || rows[r] >= M) qlog::fail("step", "logit row %d of %d", rows[r], M);
      lrow[r] = rows[r];
    }
  else if (all_logits)
    for (int r = 0; r < M; r++) lrow[r] = r;
  else
    for (int b = 0; b < B; b++) lrow[b] = ss[b + 1] - 1;
  // the vision hook: the given rows are image-span rows — bias_vl in the router, dead to Engram
  std::vector<uint8_t> img(M, 0);
  live_step_.assign(M, 1);
  if (!given.empty()) {
    if (!pf) qlog::fail("step", "given embedding rows in a %s step (prompt steps only)", kind_name(kind));
    for (int r : given) {
      if (r < 0 || r >= M || img[r]) qlog::fail("step", "given embedding row %d (M %d)", r, M);
      img[r] = 1, live_step_[r] = 0;
    }
  }
  // P4600 bounded replay (below) and P4630 pf_open: this step's mark (fill_more) — a prompt fill of one sequence under
  // the replay leaves layers 20 … 39 out; a slot a marked fill left open takes only its next prompt step alone from that
  // end, ≥ kOpenRows rows under the replay (none of its layers ≥ 20 reads below its first row), or another marked fill —
  // anything else is refused as a request error before anything changed (the server never sends it: docs/iface.md)
  const int more = more_;
  more_ = 0;  // (fill_more: this step only, also when it throws)
  const bool replay = pf && B == 1 && taps_.empty() && !all_logits && rows.empty() && !lp_next_ &&
                      patch::on(patch::pf_replay);
  const bool skip = replay && kind == kPrompt && more >= kOpenRows && patch::on(patch::pf_open);
  for (int b = 0; b < B; b++) {
    const long o = open_[slot[b]];
    if (o >= 0 && !(replay && pos[0] == o && (skip || M >= kOpenRows))) {
      char e[320];
      std::snprintf(e, sizeof e, "request error · slot %d: a %s step of %d rows (%d sequences) from position %d on a slot "
                    "a marked fill left open at %ld (P4630: only its next prompt step alone, %d rows or more)", slot[b],
                    kind_name(kind), M, B, pos[ss[b]], o, kOpenRows);
      throw std::runtime_error(e);
    }
  }
  cache_->reserve(slot, end, s_);  // KvFull before anything changed
  if (ciq.id >= 0) ci_begin(ciq, pos, slot, pf, skip, replay, end[0]);  // (server.checkpoint_inside; refused: buffer empty)
  M_ = M, B_ = B, R_ = R, maxp_ = pf ? mp : pos_bucket(mp, c_.ctx), pf_ = pf, all_ = all_logits, ngiven_ = int(given.size()), img_ = !given.empty();
  patch::set(patch::idx_tail_step, pf && patch::on(patch::idx_tail_sp));  // P4601: the plans' gate of P4917's gather
  {  // the official FP8 precision of the prompt's linears (EngineCfg::pf_fp8; DSV41_PREFILL_8BIT overrides it here)
    const char* e = std::getenv("DSV41_PREFILL_8BIT");
    pf8_ = pf && (e && *e ? std::string(e) == "fp8" : c_.pf_fp8);
  }
  pos_ = pos, slot_ = slot, ss_ = ss;
  // P4600 bounded replay: layer 20 + k on the rows at positions ≥ end − 128 − (19 − k) · 127 (one sequence, no taps,
  // the last row's logits only)
  const bool taps = !taps_.empty(), sync = sync_mode() != 0;
  lp_next_ = false;  // (prompt_lp_next: this step only)
  skip_ = skip;
  for (int Lr = 0; Lr < kLayers; Lr++) {
    rlo_[Lr] = 0, plo_[Lr] = -1;
    if (!replay || Lr < kReplayL0) continue;
    if (skip) {  // P4630: none of the step's rows (layer 20's boundary and compressor still every row: not clipped)
      rlo_[Lr] = M, plo_[Lr] = int(end[0]);
      continue;
    }
    // (server.checkpoint_inside: from d's replay row — the union of d's triangle and the step's as one range)
    const long lo = (ci_id_ >= 0 ? ci_d_ : end[0]) - kWindow - long(kLayers - 1 - Lr) * (kWindow - 1);
    rlo_[Lr] = int(std::clamp<long>(lo - pos[0], 0, M - 1)), plo_[Lr] = int(std::max<long>(lo, 0));
  }
  // the stall watch's record of this step (plain stores into the ring, the seq last: stall_info reads them racily)
  const long sq = sseq_.load(std::memory_order_relaxed) + 1;
  StepRec& sr = srec_[sq & 3];
  sr.kind = kind, sr.M = M, sr.B = B, sr.R = R, sr.lanes = sr.graph = sr.launched = 0;
  for (int b = 0; b < 4; b++)
    sr.slot[b] = b < B ? slot[b] : -1, sr.pos0[b] = b < B ? pos[ss[b]] : 0, sr.n[b] = b < B ? ss[b + 1] - ss[b] : 0;
  sr.t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  sr.seq = sq;
  sseq_.store(sq, std::memory_order_release);
  // the Engram's requests (host: ids, then the store's reads; the GPU waits for them at layers 1 / 14)
  engram_submit(ids, slot, ss);
  // the scheduling: lanes (one prefill sequence, P260), the decode path's graph (P201 / P530), else eager
  const bool lanes = pf && B == 1 && M >= 2048 && !sync && !taps && patch::on(patch::pf_lanes);
  const bool graph = !pf && !taps && !ecount_ && decode_path(M, true, 64, patch::on(patch::conc_rows), kGraphRows) &&
                     patch::on(patch::step_graph);
  if (ecount_) esteps_++;
  lmax_.clear();
  if (lanes) lanes_.b = {0, (M / 2 + 63) / 64 * 64, M};
  else lanes_.clear();
  // P4998 pf_odd_sp: an odd M's last lane is odd (lane 0 is a multiple of 64) — Lanes::odd_last keeps P261 SP: each
  // rank ⌈rows / 2⌉ rows of it, rank 1's part running one scratch row M past the step (M < max_rows: every row buffer
  // holds it). Row M gets row M − 1's CsaRow (the same position, slot, step start and window floor), so every index an
  // SP op derives from its row (the indexer's keys, the attention's window / ring / compressed entries, the packed
  // rows of P4960) is one row M − 1 reads; its values (computed from whatever the step's buffers hold there) are never
  // read by a real row: SP ops are row-wise, the gathers / reduce-scatters move it only into the peer's row M, no SP op
  // writes a cache (cmp / attn.ring run [0, M)), and the kWhole ops / layers ≥ 20 / the head take rows [0, M). Off (or
  // M even): no SP for the whole chunk when M is odd (core/program: Lanes::even) — the same calls per real row: same bits
  lanes_.odd_last = lanes && M % 2 && M < c_.max_rows && patch::on(patch::pf_sp) && patch::on(patch::pf_odd_sp);
  if (lanes_.odd_last) crow.push_back(crow[size_t(M) - 1]);
  tlb_.clear();  // P4618: the tail's lane bounds (rows_of)
  if (lanes && replay && patch::on(patch::pf_tail_ab)) tlb_ = {0, M - kTailLane, M};
  sr.lanes = lanes, sr.graph = graph;
  const bool small = M <= kGraphRows;
  d_ids_ = reinterpret_cast<int*>(si_.at(small ? 0 : 7));
  d_rows_ = reinterpret_cast<CsaRow*>(si_.at(small ? 1 : 8));
  d_live_ = si_.at(small ? 5 : 9);
  d_img_ = si_.at(small ? 6 : 10);
  const uint64_t want[2] = {eseq_[0], eseq_[1]};
  const StepInputs::Up up[] = {{d_ids_, ids.data(), size_t(M) * 4},
                               {d_rows_, crow.data(), crow.size() * sizeof(CsaRow)},  // (P4998: M + 1 rows)
                               {d_iseq_, iseq.data(), size_t(B) * sizeof(idxsel::Seq)},
                               {d_lrow_, lrow.data(), size_t(R) * 4},
                               {d_want_, want, sizeof want},
                               {d_live_, live_step_.data(), size_t(M)},
                               {d_img_, img.data(), size_t(M)},
                               {d_given_, given.data(), given.size() * 4}};
  if (graph) si_.send_pinned(up, 7, size_t(si_.at(7) - si_.at(0)), s_);
  else si_.send(up, int(sizeof up / sizeof up[0]), s_);
  chk_begin(s_);
  PMode pm;
  if (lanes) pm.lanes = &lanes_, pm.sp = patch::on(patch::pf_sp);  // P261: layers 0 … 19 (build_program)
  if (graph) {
    pm.sides = true, pm.nside = kSides, pm.l2pf = patch::on(patch::l2pf);
    if (patch::on(patch::graph_split)) {  // P383: parts cut before DSV41_GRAPH_SPLIT's layers (default 4)
      const char* e = std::getenv("DSV41_GRAPH_SPLIT");
      pm.cuts = parse_cuts(e && *e ? e : "4", kLayers);
    }
  }
  const auto& P = prog_.plan(M, pm);
  if (graph) prog_.run(P, &graphs_, {M, B, R, long(maxp_)}, patch::on(patch::graph_cache) ? c_.graph_cap : 32);
  else prog_.exec(P);
  sr.launched = 1;
  CUDA_CHECK(cudaEventRecord(ev_eng_[eset_cur_], s_));  // the Engram set this step used: free again after this point
  ngiven_ = 0, img_ = false;
  // histories: tokens and Engram liveness by position (a decode-kind step's rejected rows are cut by commit)
  for (int b = 0; b < B; b++) {
    hist_push(slot[b], pos[ss[b]], ids.data() + ss[b], live_step_.data() + ss[b], ss[b + 1] - ss[b]);
    hist_[slot[b]] = end[b];
    open_[slot[b]] = -1;
  }
  if (skip) open_[slot[0]] = end[0];  // P4630: open until its next step (nothing of 37 … 39 for the drafter either)
  if (ci_id_ >= 0) {  // server.checkpoint_inside: the drafter's rows of a fill ending at d, then of the fill from d; the save
    ci_end(replay, end[0]);
  } else if (dr_ && !skip && (pf || !patch::on(patch::ctx_side))) {  // the drafter's context rows (its rings): every row
    // the step ran at 37 … 39 (DSpark drafts from q.last / q.pos and its rings: no per-sequence source row) — P4991: a
    // decode-kind step's are the plan's ops (draft.mp / draft.mp.g / draft.kv)
    const int r0 = replay ? rlo_[kLayers - 1] : 0;  // (P4600: rows ≥ rlo_[39] ran 37, 38 and 39 — the last ≥ 128)
    // a ring row is pos mod kWinRing: a sequence's rows of one call more than kWinRing apart would share a ring row
    // (written by one launch: either survives) — each sequence's last kWinRing rows only (all the next draft reads)
    bool wide = false;
    for (int b = 0; b < B; b++) wide |= ss[b + 1] - std::max(ss[b], r0) > kWinRing;
    if (!wide) {
      dr_->ctx(mh_ + size_t(r0) * 3 * kHidden, d_rows_ + r0, M - r0, s_);
    } else {
      for (int b = 0; b < B; b++) {
        const int a = std::max({ss[b], r0, ss[b + 1] - kWinRing});
        if (ss[b + 1] > a) dr_->ctx(mh_ + size_t(a) * 3 * kHidden, d_rows_ + a, ss[b + 1] - a, s_);
      }
    }
  }
  // P812 dist_sample: a round's verify that the parts decide (Spec::part_only, target() part) keeps this rank's part
  const bool part = kind == kVerify && spec && spec->part_only;
  if (!skip && !part) head_gather(R);  // (P4630: no logits — a fill's are never read)
  if (!skip && part) lg_part_ = true;  // (step_logits_full: the gather a part-only verify skipped)
  if (!skip && tl_ && !tl_->idle()) {  // *opt* logit_bias / tok_lp (kernels/lp/tok_lp.h): before anything draws from them
    std::vector<int> rs(static_cast<size_t>(R));  // (logit row r: step row lrow[r], of the sequence whose rows hold it)
    for (int r = 0; r < R; r++)
      rs[size_t(r)] = slot[size_t(std::upper_bound(ss.begin(), ss.end(), lrow[size_t(r)]) - ss.begin() - 1)];
    tl_->tail(part ? lg_half_ + size_t(c_.rank) * R * kVocabR : lg_, part ? kVocabR : kVocab, R, rs.data(), part, s_);
  }
  if (!pf) {  // a decode-kind step: commit() may keep a prefix of each sequence's rows
    vslots_ = slot, vp0_.assign(B, 0), vn_.assign(B, 0), vr0_.assign(B, 0);
    for (int b = 0; b < B; b++) vp0_[b] = pos[ss[b]], vn_[b] = ss[b + 1] - ss[b], vr0_[b] = ss[b];
  } else {
    vslots_.clear();
  }
  if (kind == kLast && !all_logits && rows.empty() && !skip) lslot_ = slot;  // (last_save: logit row b = slot[b]'s)
  return lg_;
}

// the logit rows (d_lrow_: given rows, all, or each sequence's last) of the final norm's output → this rank's
// vocabulary half, fp32 (the dec chain at every step kind: the same bits for a row whatever the step), penalties
void Engine::head(cudaStream_t s) {
  if (skip_) return;  // (P4630: a marked fill — the last row's final norm was not run)
  gather_rows(x_, long(kH2), d_lrow_, R_, hl_, long(kH2), int(kH2), s);
  float* mine = lg_half_ + size_t(c_.rank) * R_ * kVocabR;
  exl3_linear(head_, kExl3Dec, hl_, R_, kHidden, mine, s, ews(0));
  if (spec && spec->pen_on) spec->pen_rows(mine, kVocabR, c_.rank * kVocabR, kVocabR, R_, s);
}

const float* Engine::step_logits_full() {
  if (lg_part_) head_gather(R_);
  return lg_;
}

void Engine::head_gather(int R) {
  lg_part_ = false;  // (lg_ = these rows: SpecTarget::full inside a round, last_load's row)
  float* mine = lg_half_ + size_t(c_.rank) * R * kVocabR;
  comm_->all_gather_f32(mine, lg_half_, size_t(R) * kVocabR, s_);
  for (int r = 0; r < kWorld; r++)
    CUDA_CHECK(cudaMemcpy2DAsync(lg_ + size_t(r) * kVocabR, kVocab * 4, lg_half_ + size_t(r) * R * kVocabR,
                                 kVocabR * 4, kVocabR * 4, R, cudaMemcpyDeviceToDevice, s_));
}

// ---- the vision hook, taps, caches for tests --------------------------------------------------------------------------
void Engine::set_input_embeds(const std::vector<int>& rows) {
  if (!rows.empty() && !vis_) qlog::fail("vision", "given embedding rows without a vision tower (tensor table)");
  if (vis_ && int(rows.size()) > vis_->stage_rows())
    qlog::fail("vision", "%zu given embedding rows > %d staging rows", rows.size(), vis_->stage_rows());
  vgiven_ = rows;
}

void Engine::set_taps(const std::vector<int>& rows) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  for (void* p : tap_buf_) cudaFree(p);
  tap_buf_.clear();
  if (d_taps_) cudaFree(d_taps_), d_taps_ = nullptr;
  taps_ = rows;
  if (rows.empty()) return;
  const size_t n = rows.size();
  for (const auto& [name, w] : tap_names()) tap_buf_.push_back(dzero<uint8_t>((name == "hidden" ? 1 : kLayers) * n * w));
  d_taps_ = dzero<int>(n);
  CUDA_CHECK(cudaMemcpy(d_taps_, rows.data(), n * 4, cudaMemcpyHostToDevice));
}
void Engine::keep_taps(int stage, int layer, const void* src, int ld, cudaStream_t s) {
  const int w = tap_names().at(stage).second, n = int(taps_.size());
  for (int r : taps_)
    if (r >= M_) qlog::fail("taps", "row %d of a %d-row step", r, M_);
  gather_rows(src, ld, d_taps_, n, static_cast<uint8_t*>(tap_buf_.at(stage)) + size_t(layer) * n * w, w, w, s);
}

void Engine::expert_count(bool on) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (!ecnt_) CUDA_CHECK(cudaMalloc(&ecnt_, size_t(kLayers) * 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemsetAsync(ecnt_, 0, size_t(kLayers) * 2 * sizeof(unsigned long long), s_));
  ecount_ = on, esteps_ = 0;
}
std::vector<double> Engine::expert_take(long* steps) {
  std::vector<unsigned long long> c(size_t(kLayers) * 2, 0);
  if (ecnt_) CUDA_CHECK(cudaMemcpyAsync(c.data(), ecnt_, c.size() * sizeof(c[0]), cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (steps) *steps = esteps_;
  std::vector<double> out(kLayers, 0.0);
  ebytes_.assign(kLayers, 0.0);
  for (int i = 0; i < kLayers && esteps_; i++)
    out[i] = double(c[2 * i]) / esteps_, ebytes_[i] = double(c[2 * i + 1]) / esteps_;
  if (ecnt_) CUDA_CHECK(cudaMemsetAsync(ecnt_, 0, c.size() * sizeof(c[0]), s_));
  esteps_ = 0;
  return out;
}

void Engine::cache_rows(const std::string& what, int layer, int sl, long p0, int n, void* host) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (sl < 0 || sl >= c_.slots || n <= 0) qlog::fail("cache_rows", "slot %d, %d rows", sl, n);
  if (what == "win") {
    const RingView r = cache_->ring(k_win_, layer);
    for (int j = 0; j < n; j++)
      CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(host) + size_t(j) * kWinRowBytes, r.at(sl, p0 + j), kWinRowBytes,
                            cudaMemcpyDeviceToHost));
    return;
  }
  if (!is_kv_source(layer) || (what != "cmp" && what != "idxk")) qlog::fail("cache_rows", "%s of layer %d", what.c_str(), layer);
  const bool r2 = cmp_ratio(layer) == 2, c = what == "cmp";
  const PosView v = cache_->pos(c ? (r2 ? k_cmp2_ : k_cmp1_) : (r2 ? k_key2_ : k_key1_), r2 ? layer / 6 : 0);
  const int row = c ? kCmpRowBytes : kIdxRowBytes;
  CUDA_CHECK(cudaMemcpy(host, v.base + sl * v.stride + p0 * row, size_t(n) * row, cudaMemcpyDeviceToHost));
}

std::string Engine::hidden_hash(const std::vector<int>& rows) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  std::vector<uint8_t> h(kH2);
  uint64_t f = 1469598103934665603ull;
  for (int r : rows) {
    if (r < 0 || r >= M_) qlog::fail("hidden_hash", "row %d of %d", r, M_);
    CUDA_CHECK(cudaMemcpy(h.data(), x_ + size_t(r) * kHidden, kH2, cudaMemcpyDeviceToHost));
    for (uint8_t b : h) f = (f ^ b) * 1099511628211ull;
  }
  char s[17];
  std::snprintf(s, sizeof s, "%016llx", (unsigned long long)f);
  return s;
}

std::string Engine::engram_stats() const {
  const auto t = store_->stats();
  char s[256];
  std::snprintf(s, sizeof s, "requests %llu · lookups %llu · hits %llu (%.1f %%) · joined %llu · reads %llu · evictions %llu",
                (unsigned long long)t.requests, (unsigned long long)t.lookups, (unsigned long long)t.hits,
                t.lookups ? 100.0 * double(t.hits) / double(t.lookups) : 0.0, (unsigned long long)t.joined,
                (unsigned long long)t.reads, (unsigned long long)t.evictions);
  return s;
}

// ---- speculative rows, slots ----------------------------------------------------------------------------------------
void Engine::commit(const std::vector<int>& slots, const std::vector<int>& keep) {
  if (slots.size() != keep.size()) qlog::fail("commit", "%zu slots, %zu counts", slots.size(), keep.size());
  for (size_t i = 0; i < slots.size(); i++) {
    const auto it = std::find(vslots_.begin(), vslots_.end(), slots[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last decode-kind step", slots[i]);
    const size_t b = size_t(it - vslots_.begin());
    if (keep[i] < 0 || keep[i] > vn_[b]) qlog::fail("commit", "slot %d keeps %d of %d rows", slots[i], keep[i], vn_[b]);
    hist_[slots[i]] = vp0_[b] + keep[i];  // every cache row is positional: the rejected rows are rewritten later
    tok_[slots[i]].resize(size_t(hist_[slots[i]])), live_[slots[i]].resize(size_t(hist_[slots[i]]));
  }
  vslots_.clear();
}

void Engine::reset(int s) {
  if (s < 0 || s >= c_.slots) qlog::fail("reset", "slot %d", s);
  cache_->reset(s, s_);
  hist_[s] = 0;
  open_[s] = -1;
  tok_[s].clear(), live_[s].clear();
  vslots_.clear();
  if (tl_) tl_->clear(s);  // (logit_bias / tok_lp: reset clears them)
  CUDA_CHECK(cudaStreamSynchronize(s_));
}

void Engine::set_history(int s, long n) {
  if (s < 0 || s >= c_.slots || n < 0 || n > hist_[s]) qlog::fail("history", "slot %d to %ld of %ld", s, n, hist_[s]);
  hist_[s] = n;
  if (n != open_[s]) open_[s] = -1;  // (tests: the caller vouches for the rows below n)
  tok_[s].resize(size_t(n)), live_[s].resize(size_t(n));
  vslots_.clear();
}

SpecTarget Engine::target() {
  SpecTarget t;
  t.reserve = [this](const std::vector<int>& sl, const std::vector<long>& end) { cache_->reserve(sl, end, s_); };
  t.verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                    const std::vector<int>& ss, bool) { return step(kVerify, ids, pos, sl, ss, true); };
  t.commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>&, const std::vector<int>&,
                    const std::vector<int>& keep) {
    std::vector<int> sl(q.size());
    for (size_t b = 0; b < q.size(); b++) sl[b] = q[b]->slot;
    commit(sl, keep);
  };
  if (dr_) {
    t.draft = [this](const std::vector<SpecSeq*>& q) { dr_->draft(q, spec, c_.ctx, s_); };
    t.lengths = [this](const std::vector<SpecSeq*>& q) { return dr_->lengths(q); };
  }
  if (c_.world > 1) {  // P816 spec_agree (core/spec round): rank 0's verify counts and verified drafts on every rank —
    // the round's n ints all-gathered (4 bytes a value, the rank order) on the main stream, rank 0's part back
    if (!agree_buf_) agree_buf_ = static_cast<int*>(dev_alloc(size_t(c_.world + 1) * c_.slots * c_.logit_rows * 4));
    t.agree = [this](int* v, int n) {
      if (n < 0 || size_t(n) > size_t(c_.slots) * c_.logit_rows || n % 4) qlog::fail("spec", "agree: %d values", n);
      int* send = agree_buf_ + size_t(c_.world) * n;
      CUDA_CHECK(cudaMemcpyAsync(send, v, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
      comm_->all_gather_f32(reinterpret_cast<const float*>(send), reinterpret_cast<float*>(agree_buf_), size_t(n), s_);
      std::vector<int> all(size_t(c_.world) * n);
      CUDA_CHECK(cudaMemcpyAsync(all.data(), agree_buf_, all.size() * 4, cudaMemcpyDeviceToHost, s_));
      CUDA_CHECK(cudaStreamSynchronize(s_));
      // the ranks' values apart (each rank sees all of them: every rank writes the same line) — a bit difference in the
      // drafter between the ranks; logged the first 16 times, then every 256th
      for (int r = 1; r < c_.world; r++)
        if (std::memcmp(all.data(), all.data() + size_t(r) * n, size_t(n) * 4)) {
          if (agree_warn_++ < 16 || agree_warn_ % 256 == 0) {
            const int W = c_.logit_rows;
            std::string d;
            for (int b = 0; b * W < n; b++)
              if (std::memcmp(all.data() + size_t(b) * W, all.data() + size_t(r) * n + size_t(b) * W, size_t(W) * 4)) {
                char t[96];
                std::snprintf(t, sizeof t, " · sequence %d: rank 0 verifies %d, rank %d %d", b, all[size_t(b) * W], r,
                              all[size_t(r) * n + size_t(b) * W]);
                d += t;
              }
            qlog::warn("spec", "P816 · rank%d · round %ld: the ranks' verify rows differed (rank 0's taken)%s",
                       c_.rank, agree_warn_, d.c_str());
          }
          break;
        }
      std::memcpy(v, all.data(), size_t(n) * 4);  // (rank 0's part)
    };
  }
  if (patch::on(patch::dist_sample)) {  // P812: the accept from this rank's vocabulary part (lg_half_'s, as head())
    t.part = [this]() {
      return SpecTarget::Part{lg_half_ + size_t(c_.rank) * R_ * kVocabR, kVocabR, c_.rank * kVocabR, kVocabR};
    };
    t.full = [this]() -> const float* {
      head_gather(R_);
      return lg_;
    };
    t.xchg = [this](const void* a, void* b, size_t n) {
      comm_->all_gather_f32(static_cast<const float*>(a), static_cast<float*>(b), n / 4, s_);
    };
  }
  return t;
}

void Engine::set_gate(float g) {
  if (!dr_) qlog::fail("spec", "set_gate without the drafter");
  dr_->set_gate(g);
}
void Engine::spec_round_cost(const std::vector<float>& ms, int rmax) {
  if (!dr_) qlog::fail("spec", "spec_round_cost without the drafter");
  dr_->round_cost(ms, rmax, s_);
}

const float* Engine::draft_logits(int* rows) {
  if (!dr_) qlog::fail("spec", "draft_logits without the drafter");
  int n = 0;
  const float* mine = dr_->dbg_base(&n);
  *rows = n;
  if (n <= 0) return nullptr;
  const size_t cap = size_t(kDrBlock) * c_.slots;
  if (!dlg_) dlg_half_ = dzero<float>(cap * kVocab), dlg_ = dzero<float>(cap * kVocab);
  CUDA_CHECK(cudaMemcpyAsync(dlg_half_ + size_t(c_.rank) * n * kVocabR, mine, size_t(n) * kVocabR * 4,
                             cudaMemcpyDeviceToDevice, s_));
  comm_->all_gather_f32(dlg_half_ + size_t(c_.rank) * n * kVocabR, dlg_half_, size_t(n) * kVocabR, s_);
  for (int r = 0; r < kWorld; r++)
    CUDA_CHECK(cudaMemcpy2DAsync(dlg_ + size_t(r) * kVocabR, kVocab * 4, dlg_half_ + size_t(r) * n * kVocabR,
                                 kVocabR * 4, kVocabR * 4, n, cudaMemcpyDeviceToDevice, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  return dlg_;
}

// ---- prefix checkpoints, the KV pool --------------------------------------------------------------------------------
long Engine::ckpt_restore(int s, int id) {
  const long q = cache_->ckpt_restore(s, id, history(s), s_);
  if (q < 0) return q;
  hist_[s] = q;
  open_[s] = -1;  // (P4630: a checkpoint is never taken at an open end)
  tok_[s].resize(size_t(q)), live_[s].resize(size_t(q));  // (q ≤ the history: the slot's own tokens below it)
  vslots_.clear();
  return q;
}

bool Engine::ckpt_save(int slot, int id) {
  last_.erase(id);
  if (slot >= 0 && slot < c_.slots && open_[slot] >= 0) {  // P4630: an open end's rings 20 … 39 were never written
    cache_->ckpt_drop(id);
    return false;
  }
  return cache_->ckpt_save(slot, id, history(slot), s_);
}

bool Engine::ckpt_save_at(int slot, int id, long q) {
  last_.erase(id);
  const long h = slot >= 0 && slot < c_.slots ? hist_[slot] : -1;
  if (h < 0 || open_[slot] >= 0 || q < 1 || q > h || h - q > kWinRing - kWindow || q % 2) {
    cache_->ckpt_drop(id);
    return false;
  }
  return cache_->ckpt_save(slot, id, q, s_);
}

// server.checkpoint_resend (model.h): the state after a prompt's LAST step + its logit row's head input
bool Engine::last_save(int slot, int id) {
  last_.erase(id);
  if (slot < 0 || slot >= c_.slots) qlog::fail("ckpt", "last_save: slot %d", slot);
  const int b = int(std::find(lslot_.begin(), lslot_.end(), slot) - lslot_.begin());
  if (b == int(lslot_.size()) || open_[slot] >= 0 || hist_[slot] < 1) {  // (not right after a LAST step that ended it)
    cache_->ckpt_drop(id);
    return false;
  }
  const long L = hist_[slot];
  if (!cache_->ckpt_save(slot, id, L, s_)) return false;
  std::vector<bf16> h(kHidden);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), hl_ + size_t(b) * kHidden, kHidden * 2, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  last_[id] = {L, std::move(h)};
  return true;
}

long Engine::last_load(int slot, int id) {
  const auto it = last_.find(id);
  if (slot < 0 || slot >= c_.slots || it == last_.end() || cache_->ckpt_pos(id) != it->second.first ||
      cache_->ckpt_slot(id) != slot)
    return -1;
  const long L = it->second.first;
  const long q = ckpt_restore(slot, id);
  if (q < 0) return q;
  if (q != L) qlog::fail("ckpt", "last_load: buffer %d restored at %ld, saved at %ld", id, q, L);
  // logit row 0: head()'s op on the kept row (the dec chain: a row's bits whatever the step's rows), head_gather, the
  // step's logit_bias / tok_lp tail — what the LAST step left for spec_begin
  CUDA_CHECK(cudaMemcpyAsync(hl_, it->second.second.data(), kHidden * 2, cudaMemcpyHostToDevice, s_));
  R_ = 1;
  float* mine = lg_half_ + size_t(c_.rank) * kVocabR;
  exl3_linear(head_, kExl3Dec, hl_, 1, kHidden, mine, s_, ews(0));
  if (spec && spec->pen_on) spec->pen_rows(mine, kVocabR, c_.rank * kVocabR, kVocabR, 1, s_);
  head_gather(1);
  if (tl_ && !tl_->idle()) {
    const int rs[1] = {slot};
    tl_->tail(lg_, kVocab, 1, rs, false, s_);
  }
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the host row: pageable)
  lslot_.clear();
  return L;
}

uint8_t* Engine::ring_at(int kind, int layer, int slot) const {
  const RingView r = cache_->ring(kind, layer);
  return r.base + size_t(r.stride) * slot;
}
uint8_t* Engine::rec_at(int k, int slot) const { return cache_->state(k_st_, k).page(slot, cache_->live(k_st_, slot)); }

// server.checkpoint_inside: this step's save (model.h ckpt_inside) — refused (false, buffer q.id emptied) unless the step
// is a prompt step of q.slot's sequence alone that is not a marked fill, with P146, d (q.at at CKPT_ALIGN 2) inside its
// rows (p0 < d < end) and, on a slot a marked fill left open, d's replay not below p0 (d ≥ p0 + kOpenRows)
bool Engine::ci_begin(const CiReq& q, const std::vector<int>& pos, const std::vector<int>& slot, bool pf, bool skip,
                      bool replay, long end) {
  const long d = q.at - q.at % 2;
  const bool one = slot.size() == 1 && slot[0] == q.slot;
  const long p0 = one ? pos.front() : 0;
  const bool open = one && open_[q.slot] >= 0;
  last_.erase(q.id);
  if (!(one && pf && !skip && taps_.empty() && cache_->ckpt_on() && ck_win_ && d > p0 && d < end &&
        !(open && replay && d - p0 < kOpenRows))) {
    cache_->ckpt_drop(q.id);
    return false;
  }
  ci_id_ = q.id, ci_slot_ = q.slot, ci_d_ = d;
  for (int L = 0; L < kLayers; L++)  // (the fill from d: layer 20 + k from its own replay row; below 20 every row)
    ci_f2_[L] = replay && L >= kReplayL0 ? std::max<long>(d, end - kWindow - long(kLayers - 1 - L) * (kWindow - 1)) : d;
  for (int k = 0; k < 3; k++)  // (the records as the step finds them: a fill ending at d rewrites some below)
    CUDA_CHECK(cudaMemcpyAsync(ck_rec_ + k * kRecB, rec_at(k, q.slot), kRecB, cudaMemcpyDeviceToDevice, s_));
  return true;
}

// attn.core of layer L over step rows [a, a + n) (views `rows`), after its attention: the rows a fill ending at d stores
// into the ring (positions [d − kWinRing, d) — the computed rows among them), the ring kept by the call that holds
// position d − 1 (every row below d stored by then: an earlier lane's call or this one), then the rows the fill from d
// stores (from its first row at this layer, csa_ring_store's rule within kWinRing of the step's end)
void Engine::ci_ring(int L, int a, int n, const CsaRow* rows, const RingView& ring, cudaStream_t s) {
  const long p0 = pos_[0], d = ci_d_;
  int lo = int(std::max<long>(a, d - kWinRing - p0)), hi = int(std::min<long>(a + n, d - p0));
  if (hi > lo) csa_ring_put(stg_ + size_t(lo) * kWinRowBytes, rows + (lo - a), hi - lo, ring, s);
  if (d - 1 - p0 >= a && d - 1 - p0 < a + n)
    CUDA_CHECK(cudaMemcpyAsync(ck_win_ + size_t(L) * kRingB, ring_at(k_win_, L, ci_slot_), kRingB,
                               cudaMemcpyDeviceToDevice, s));
  lo = int(std::max<long>(a, ci_f2_[L] - p0));
  if (a + n > lo) csa_ring_store(stg_ + size_t(lo) * kWinRowBytes, rows + (lo - a), a + n - lo, ring, s);
}

// cmp of ratio-2 source k over step rows [a, a + n): the records a fill ending at d writes (even positions
// [d − 2 · kCsaStateRows, d)) into the kept copy
void Engine::ci_rec(int k, int a, int n, const CsaRow* rows, cudaStream_t s) {
  const long p0 = pos_[0], d = ci_d_;
  const int lo = int(std::max<long>(a, d - 2 * kCsaStateRows - p0)), hi = int(std::min<long>(a + n, d - p0));
  if (hi > lo)
    csa_cmp_state_put(kvs_ + size_t(lo) * 2 * kHeadDim, 2 * kHeadDim, rows + (lo - a), hi - lo,
                      reinterpret_cast<float*>(ck_rec_ + k * kRecB), s);
}

// after the step's plan: the drafter's context rows — a fill ending at d's (its rows from its layer-39 replay row, the
// last kWinRing: step()'s rule), kept, then the fill from d's — and the save: the kept state in the slot's place, one
// ckpt_save at d (the same copies as after a fill ending at d), the live state back
void Engine::ci_end(bool replay, long end) {
  const long p0 = pos_[0], d = ci_d_;
  const int sl = ci_slot_;
  const int kdr = dr_ ? dr_->ring_kind() : -1;
  if (dr_) {
    const long f1 = replay ? std::max<long>(p0, d - kWindow) : p0;
    const int r1 = int(std::max<long>(f1, d - kWinRing) - p0), n1 = int(d - p0) - r1;
    dr_->ctx(mh_ + size_t(r1) * 3 * kHidden, d_rows_ + r1, n1, s_);
    for (int i = 0; i < kDrStages; i++)
      CUDA_CHECK(cudaMemcpyAsync(ck_dr_ + i * kRingB, ring_at(kdr, i, sl), kRingB, cudaMemcpyDeviceToDevice, s_));
    const int r2 = int(std::max<long>(ci_f2_[kLayers - 1], end - kWinRing) - p0);
    dr_->ctx(mh_ + size_t(r2) * 3 * kHidden, d_rows_ + r2, M_ - r2, s_);
  }
  // (live ↔ kept: rings 40, the drafter's 3, records 3 — ck_bak_ in that order)
  auto swap = [&](bool in) {
    auto cp = [&](uint8_t* live, uint8_t* kept, uint8_t* bak, size_t n) {
      if (in) {
        CUDA_CHECK(cudaMemcpyAsync(bak, live, n, cudaMemcpyDeviceToDevice, s_));
        CUDA_CHECK(cudaMemcpyAsync(live, kept, n, cudaMemcpyDeviceToDevice, s_));
      } else {
        CUDA_CHECK(cudaMemcpyAsync(live, bak, n, cudaMemcpyDeviceToDevice, s_));
      }
    };
    uint8_t* b = ck_bak_;
    for (int L = 0; L < kLayers; L++, b += kRingB) cp(ring_at(k_win_, L, sl), ck_win_ + L * kRingB, b, kRingB);
    for (int i = 0; dr_ && i < kDrStages; i++, b += kRingB) cp(ring_at(kdr, i, sl), ck_dr_ + i * kRingB, b, kRingB);
    for (int k = 0; k < 3; k++, b += kRecB) cp(rec_at(k, sl), ck_rec_ + k * kRecB, b, kRecB);
  };
  swap(true);
  const bool ok = cache_->ckpt_save(sl, ci_id_, d, s_);
  swap(false);
  ci_done_ = ok ? d : -1;
  ci_id_ = -1;
}

std::string Engine::slot_hash(int sl) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (sl < 0 || sl >= c_.slots) qlog::fail("slot_hash", "slot %d", sl);
  std::vector<uint8_t> h;
  uint64_t f = 1469598103934665603ull;
  auto add = [&](const uint8_t* dev, size_t n) {
    h.resize(n);
    CUDA_CHECK(cudaMemcpy(h.data(), dev, n, cudaMemcpyDeviceToHost));
    for (uint8_t b : h) f = (f ^ b) * 1099511628211ull;
  };
  for (int L = 0; L < kLayers; L++) add(ring_at(k_win_, L, sl), kRingB);
  for (int i = 0; dr_ && i < kDrStages; i++) add(ring_at(dr_->ring_kind(), i, sl), kRingB);
  for (int k = 0; k < 3; k++) add(rec_at(k, sl), kRecB);
  char s[17];
  std::snprintf(s, sizeof s, "%016llx", (unsigned long long)f);
  return s;
}

int Engine::fill_more_rows() const {
  return patch::on(patch::pf_open) && patch::on(patch::pf_replay) ? kOpenRows : 0;
}

void Engine::disk_placed(int dst, long q, const std::vector<int>& ids) {
  if (dst < 0 || dst >= c_.slots || history(dst) || long(ids.size()) < q)
    qlog::fail("prefix", "placed: slot %d holds %ld positions, %zu ids for %ld", dst, history(dst), ids.size(), q);
  hist_[dst] = q;
  open_[dst] = -1;
  tok_[dst].assign(ids.begin(), ids.begin() + q), live_[dst].assign(size_t(q), 1);
}

long Engine::ckpt_share(int dst, int id) {
  const int src = cache_->ckpt_slot(id);
  if (src < 0 || src >= c_.slots || src == dst) qlog::fail("ckpt", "share to slot %d from buffer %d (slot %d)", dst, id, src);
  if (history(dst)) qlog::fail("ckpt", "share: slot %d holds %ld positions (reset it first)", dst, history(dst));
  const long q = cache_->ckpt_share(dst, id, history(src), s_);
  if (q >= 0) {
    if (long(tok_[src].size()) < q) qlog::fail("ckpt", "share: slot %d's token history %zu < %ld", src, tok_[src].size(), q);
    hist_[dst] = q;
    open_[dst] = -1;
    tok_[dst].assign(tok_[src].begin(), tok_[src].begin() + q), live_[dst].assign(live_[src].begin(), live_[src].begin() + q);
  }
  return q;
}

std::vector<double> Engine::mem_free() {
  auto f = PLUS_NS::mem_free(*comm_, s_);
  if (c_.mem_hard_gib > 0) {  // below the hard floor on any rank: no new step graphs (every rank: the same gathered values)
    const bool hold = *std::min_element(f.begin(), f.end()) < c_.mem_hard_gib;
    if (hold != graphs_.holding())
      qlog::warn("graphs", "rank%d · %s (server.memory_hard_floor_gib %.1f)", c_.rank,
                 hold ? "below the hard floor: no new step graphs, new shapes run eagerly" : "above the hard floor: "
                 "step graphs captured again", c_.mem_hard_gib);
    graphs_.hold(hold);
  }
  if (graphs_.made() >= graphs_said_ + 16) {  // every 16 captures: the cache's count against its cap (the memory bound)
    graphs_said_ = graphs_.made();
    qlog::info("graphs", "rank%d · %zu step graphs kept (cap %d) · %ld captured · %ld let go", c_.rank, graphs_.held(),
               patch::on(patch::graph_cache) ? c_.graph_cap : 32, graphs_.made(), graphs_.made() - long(graphs_.held()));
  }
  return f;
}

double Engine::mem_reclaim(const std::function<void()>& also) {
  return PLUS_NS::mem_reclaim([this] {
    if (warm_pinned_) graphs_.drop_unpinned();
    else graphs_.clear();
  }, [&] {
    if (also) also();
    malloc_trim(0);
  });
}

// ---- the stall watch (server/stall.py: another thread, while a call made no progress for long) -----------------------
std::string Engine::stall_info() const {
  std::string o;
  char b[512];
  const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const long last = sseq_.load(std::memory_order_acquire);
  for (long q = std::max(1L, last - 3); q <= last; q++) {
    const StepRec& r = srec_[q & 3];
    std::string sq;
    for (int i = 0; i < std::min(r.B, 4); i++)
      sq += " " + std::to_string(r.slot[i]) + "@" + std::to_string(r.pos0[i]) + "+" + std::to_string(r.n[i]);
    if (r.B > 4) sq += " …";
    std::snprintf(b, sizeof b, "rank%d · step %ld · %s · %d rows · %d sequence(s) (slot@position+rows:%s) · %d logit rows · "
                  "%s · %s · started %.1f s ago\n", c_.rank, r.seq, kind_name(r.kind), r.M, r.B, sq.c_str(), r.R,
                  r.graph ? "graph" : r.lanes ? "lanes" : "eager", r.launched ? "launched" : "NOT launched yet (the host is inside it)",
                  now - r.t);
    o += b;
  }
  int layer, op, coll;
  const char* name;
  stall_crumbs(&layer, &op, &name, &coll);
  std::snprintf(b, sizeof b, "rank%d · last op a plan launched: %s%s (table %d, layer %d)\n", c_.rank, name ? name : "none",
                coll ? " — its collective" : "", op, layer);
  o += b;
  if (store_) {
    std::snprintf(b, sizeof b, "rank%d · Engram · requests wanted %llu / %llu, done %llu / %llu (layers 1 / 14) · %s\n",
                  c_.rank, (unsigned long long)eseq_[0], (unsigned long long)eseq_[1],
                  (unsigned long long)(edone_ ? edone_[0].load(std::memory_order_relaxed) : 0),
                  (unsigned long long)(edone_ ? edone_[1].load(std::memory_order_relaxed) : 0), store_->progress().c_str());
    o += b;
  }
  const std::string cs = comm_ ? comm_->stall_state() : std::string();
  o += "rank" + std::to_string(c_.rank) + " · transport · " + (cs.empty() ? "NCCL only" : cs) + "\n";
  if (pool_) {
    std::snprintf(b, sizeof b, "rank%d · KV pool %zu of %zu chunks free\n", c_.rank, cache_->free_chunks(),
                  cache_->total_chunks());
    o += b;
  }
  return o;
}

std::string Engine::stall_streams() const {
  std::string o = "rank" + std::to_string(c_.rank) + " · streams (cudaStreamQuery):";
  auto q = [&](const char* n, cudaStream_t s) {
    const cudaError_t e = cudaStreamQuery(s);
    o += std::string(" ") + n + (e == cudaSuccess ? " idle" : e == cudaErrorNotReady ? " BUSY" : " error");
  };
  q("main", s_);
  for (int i = 1; i <= kSides; i++) q(("side" + std::to_string(i)).c_str(), prog_.side(i));
  return o;
}

void Engine::warm() {
  const auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaDeviceSynchronize());
  const double m0 = mem_available_gib();
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabR, c_.rank * kVocabR);
  int steps = 0;
  double took[2] = {0, 0};  // MemAvailable the eager runs / the graph captures took (the line's split)
  for (int B = 1; B <= c_.slots; B++)
    for (int n = 0; n <= kDrBlock + 1; n++) {  // n 0: a plain decode step (one row a sequence), else a verify of n rows
      const int rows = n ? n : 1;
      if (B * rows > c_.logit_rows || B * rows > dec_rows_) continue;
      for (int rep = 0; rep < 2; rep++) {  // (eager, then the graph captured and launched)
        std::vector<int> ids, pos, slot, ss{0};
        for (int b = 0; b < B; b++) {
          for (int j = 0; j < rows; j++) ids.push_back(1000 + 7 * b + j), pos.push_back(j);
          slot.push_back(b), ss.push_back(ss.back() + rows);
        }
        const double a = mem_available_gib();
        step(n ? kVerify : kDecode, ids, pos, slot, ss, n != 0);
        for (int b = 0; b < B; b++) reset(b);
        took[rep] += a - mem_available_gib();
        steps++;
      }
    }
  CUDA_CHECK(cudaDeviceSynchronize());
  graphs_.pin();  // (the kept set: an idle mem_reclaim gives back only what serving captured beyond it)
  warm_pinned_ = true;
  warm_graphs_ = graphs_.held(), warm_graph_gib_ = std::max(0.0, took[1]), graphs_said_ = graphs_.made();
  qlog::ok("engine", "rank%d · warm-up · %d decode / verify steps · %.1f s · MemAvailable %.1f → %.1f GiB (eager runs "
           "%.2f · %zu graphs, %zu nodes %.2f)", c_.rank, steps,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m0, mem_available_gib(), took[0],
           graphs_.held(), graphs_.nodes(), took[1]);
}

double Engine::graph_budget_gib() const {  // (core/post_load.h; no graphs or no warm-up: 0)
  return PLUS_NS::graph_budget_gib(patch::on(patch::step_graph), patch::on(patch::graph_cache) ? c_.graph_cap : 32,
                                   long(warm_graphs_), warm_graph_gib_);
}

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  // the step graphs' size for the check below: every rank captured the same graphs in the warm-up (the same plans and
  // nodes), so the smallest MemAvailable drop of the captures over the ranks is theirs — a larger one on a rank is that
  // node's other use during those seconds (12-30 C–D, 1.0.28: rank 0 1.04, rank 1 0.65 GiB for the same 48 graphs;
  // ops 1.0.27 0.75 / 0.71; C's watermark boost reads MemAvailable low, 12-18 r0mem), already in its MemAvailable:
  // projected to the cap (× 80 / 48) it would be counted again
  if (warm_graphs_ > 0) {
    const auto g = all_ranks(*comm_, float(warm_graph_gib_), s_);
    warm_graph_gib_ = *std::min_element(g.begin(), g.end());
  }
  // the post-load check (the server's hard floor): what this rank still takes after start — its step graphs up to the
  // cap at the warm-up's measured size each (the warm-up's own are in MemAvailable already), and the server's (rank 0's
  // HTTP process; a dip: cfg.extra). The Engram row cache is not among them: the store fills it at load (engram/cache.h
  // prefault), so MemAvailable holds it already
  const std::vector<std::pair<std::string, double>> takes{
      {"step graphs " + std::to_string(warm_graphs_) + " → " +
           std::to_string(patch::on(patch::graph_cache) ? c_.graph_cap : 32), graph_budget_gib()},
      {"rank 0 server", c_.rank == 0 ? c_.mem_rank0_gib : 0.0}, {"dip", c_.mem_dip_gib}};
  // the pool leaves at least what that check takes and its floor (+ 0.1 GiB: the pool's own pages, a read between): on a
  // node where server.memory_free_gib leaves less (C–D, MemTotal 1.56 GiB below A–B, the reserve sizing the pool there)
  // the pool is that much smaller instead of the start refused; where the pool stops at its cap first (A–B) nothing
  // changes. Each rank its own (rank 0's server take): kv_pool_init takes the ranks' smallest room
  double need = 0;
  if (c_.mem_hard_gib > 0) {
    need = c_.mem_hard_gib + 0.1;
    for (const auto& t : takes) need += t.second;
  }
  const size_t n = PLUS_NS::kv_pool_init(*comm_, *cache_, pool_.get(), std::max(reserve_gib, need), max_gib, c_.ctx, s_);
  post_load_check(*comm_, c_.mem_hard_gib, takes, s_);
  return n;
}

}  // namespace PLUS_NS
