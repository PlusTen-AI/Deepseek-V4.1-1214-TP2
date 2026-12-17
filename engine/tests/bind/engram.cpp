// Test binding for kernels/engram (engram_host.h: map, hash, row store; engram.h: pack, wkv, gate, wait) on torch
// tensors (tests/test_engram.py).
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "kernels/engram/engram.h"

namespace {
using namespace PLUS_NS;
std::vector<std::unique_ptr<engram::HashMap>> g_map;
std::vector<std::unique_ptr<engram::Store>> g_store;
std::vector<engram::Wkv> g_wkv;
GemmWs g_ws;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
GemmWs& ws() {
  if (!g_ws.q) g_ws = gemm_ws_alloc(8192, engram::kK, 0, 0);
  return g_ws;
}

int map_load(const std::string& path) {
  g_map.emplace_back(new engram::HashMap(engram::HashMap::load(path)));
  return int(g_map.size()) - 1;
}
// ids int32 cpu [n] (t[-3 … -1] = the 3 ids before, when pos0 > 0: pass them in front and give `front`); → int64 [n, 2, 24]
torch::Tensor hash_rows(int h, torch::Tensor ids, int64_t front, int64_t pos0) {
  ids = ids.to(torch::kInt32).contiguous().cpu();
  const int n = int(ids.numel() - front);
  std::vector<uint32_t> out(size_t(n) * 48);
  engram::hash_rows(*g_map.at(size_t(h)), ids.data_ptr<int32_t>() + front, nullptr, pos0, n, out.data());
  auto t = torch::empty({n, 2, 24}, torch::kInt64);
  for (size_t i = 0; i < out.size(); i++) t.data_ptr<int64_t>()[i] = out[i] == engram::kDead ? -1 : int64_t(out[i]);
  return t;
}

int store_open(int h, const std::string& s47, const std::string& s48, int rank, int world, int64_t cache_mib,
               bool scales_ram, int backend) {
  engram::StoreConfig c;
  c.shard[0] = s47, c.shard[1] = s48, c.rank = rank, c.world = world, c.cache_bytes = size_t(cache_mib) << 20;
  c.scales_in_ram = scales_ram, c.backend = backend, c.spin_us = 1000;
  g_store.emplace_back(new engram::Store(c, *g_map.at(size_t(h))));
  return int(g_store.size()) - 1;
}
std::string store_describe(int s) { return g_store.at(size_t(s))->describe(); }
// ids int64 [n, 2, 24] (−1: dead) → this rank's segment uint8 cpu [n, 24 / W, 264] (blocking)
torch::Tensor store_rows(int s, int layer, torch::Tensor ids, int world) {
  ids = ids.contiguous().cpu();
  const int n = int(ids.size(0));
  std::vector<uint32_t> id(size_t(n) * 48);
  for (size_t i = 0; i < id.size(); i++) {
    const int64_t v = ids.data_ptr<int64_t>()[i];
    id[i] = v < 0 ? engram::kDead : uint32_t(v);
  }
  auto out = torch::zeros({n, engram::cols_of(world), engram::kRowBytes}, torch::kUInt8);
  std::atomic<uint64_t> done{0};
  engram::Request r{layer, id.data(), n, out.data_ptr<uint8_t>(), &done, 1};
  g_store.at(size_t(s))->submit(r);
  engram::Store::wait(r);
  return out;
}

// rows uint8 cuda [W·n·(24/W)·264]; live uint8 cuda [n] or empty → (q [n, 6144], qs [n, 192])
std::vector<torch::Tensor> pack(torch::Tensor rows, int world, int n, torch::Tensor live) {
  auto o = rows.options().dtype(torch::kUInt8);
  auto q = torch::empty({n, engram::kK}, o), qs = torch::empty({n, engram::kKB}, o);
  engram::pack(rows.data_ptr<uint8_t>(), world, n, live.numel() ? live.data_ptr<uint8_t>() : nullptr,
               q.data_ptr<uint8_t>(), qs.data_ptr<uint8_t>(), cur());
  return {q, qs};
}

// w uint8 cpu [25600, 6144], s uint8 cpu [800, 192], qw / kw int16 cpu [4, 5120] (bf16 bits)
int wkv_make(torch::Tensor w, torch::Tensor s, torch::Tensor qw, torch::Tensor kw, bool full, int rank) {
  w = w.contiguous(), s = s.contiguous(), qw = qw.contiguous(), kw = kw.contiguous();
  g_wkv.push_back(engram::wkv_make(w.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(),
                                   reinterpret_cast<const uint16_t*>(qw.data_ptr<int16_t>()),
                                   reinterpret_cast<const uint16_t*>(kw.data_ptr<int16_t>()), full, rank));
  return int(g_wkv.size()) - 1;
}
torch::Tensor wqk(int h) {
  auto t = torch::empty({engram::kHc, engram::kDim}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  cudaMemcpy(t.data_ptr<float>(), g_wkv.at(size_t(h)).wqk, t.numel() * 4, cudaMemcpyDeviceToDevice);
  return t;
}
torch::Tensor wkv_prefill(int h, torch::Tensor q, torch::Tensor qs) {
  const int n = int(q.size(0));
  auto kv = torch::empty({n, engram::kKvN}, q.options().dtype(torch::kBFloat16));
  engram::wkv_prefill(g_wkv.at(size_t(h)), q.data_ptr<uint8_t>(), qs.data_ptr<uint8_t>(), n,
                      reinterpret_cast<bf16*>(kv.data_ptr()), ws(), cur());
  return kv;
}
torch::Tensor wkv_decode(int h, int rank, torch::Tensor q, torch::Tensor qs) {
  const int n = int(q.size(0));
  auto kv = torch::empty({n, engram::kHalfN}, q.options().dtype(torch::kBFloat16));
  engram::wkv_decode(g_wkv.at(size_t(h)), rank, q.data_ptr<uint8_t>(), qs.data_ptr<uint8_t>(), n,
                     reinterpret_cast<bf16*>(kv.data_ptr()), ws(), cur());
  return kv;
}
// h bf16 cuda [n, 4, 5120] in place; kv: [n, 25600] (gathered false) or [2, n, 12800] (true)
void gate(torch::Tensor h, torch::Tensor kv, bool gathered, int wh, torch::Tensor live) {
  const int n = int(h.size(0));
  const bf16* p = reinterpret_cast<const bf16*>(kv.data_ptr());
  engram::gate(reinterpret_cast<bf16*>(h.data_ptr()), 0, gathered ? engram::kv_gathered(p, n) : engram::kv_full(p),
               g_wkv.at(size_t(wh)).wqk, live.numel() ? live.data_ptr<uint8_t>() : nullptr, n, cur());
}
// the wait kernel against a host flag set by a thread after `delay_us`: → µs from the set to the kernel's end
double wait_check(int64_t delay_us) {
  uint64_t* done = nullptr;
  cudaHostAlloc(&done, 8, cudaHostAllocMapped);
  *done = 0;
  uint64_t* want = nullptr;
  cudaMalloc(&want, 8);
  const uint64_t one = 1;
  cudaMemcpy(want, &one, 8, cudaMemcpyHostToDevice);
  cudaEvent_t e;
  cudaEventCreate(&e);
  engram::wait(done, want, cur());
  cudaEventRecord(e, cur());
  std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
  const auto t0 = std::chrono::steady_clock::now();
  __atomic_store_n(done, uint64_t(1), __ATOMIC_RELEASE);
  while (cudaEventQuery(e) == cudaErrorNotReady) {
  }
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  cudaEventDestroy(e);
  cudaFree(want);
  cudaFreeHost(done);
  return us;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("map_load", &map_load);
  m.def("hash_rows", &hash_rows);
  m.def("store_open", &store_open);
  m.def("store_describe", &store_describe);
  m.def("store_rows", &store_rows);
  m.def("pack", &pack);
  m.def("wkv_make", &wkv_make);
  m.def("wqk", &wqk);
  m.def("wkv_prefill", &wkv_prefill);
  m.def("wkv_decode", &wkv_decode);
  m.def("gate", &gate);
  m.def("wait_check", &wait_check);
}
