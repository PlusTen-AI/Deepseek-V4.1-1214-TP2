// mem.h — the engines' memory helpers behind iface 1's kv_pool_init / mem_free / mem_reclaim (docs/iface.md §1.2), one
// copy for every engine (12-14 C2: Ergo, Inkling, GLM-5.3, Qwen, ERNIE and GLM-5.3-Flash each held their own):
//   mem_available_gib  the node's /proc/meminfo MemAvailable (the pool is sized by it: GB10 CUDA reclaims page cache, so
//                      MemFree under-counts)
//   all_ranks          every rank's value through a 4-byte all-gather (the pool = the minimum over the ranks: every rank
//                      the same chunk count, unequal pools pair the collectives wrongly)
//   mem_free           iface mem_free: MemAvailable GiB of every rank
//   kv_pool_init       iface kv_pool_init's sizing (P125) for an engine with the plain rule (an engine with its own rule —
//                      Qwen's rank-0 room, ERNIE's chunk-overhead drop, Flash's — keeps its own and uses the two above)
//   post_load_check    after the pool (an engine with server.memory_hard_floor_gib, cfg.extra): every rank's MemAvailable
//                      less what it still takes after start must stay at or above the hard floor, else the start stops
//   mem_reclaim        iface mem_reclaim's frame (the model's drop + the binding's also, the device synchronized around)
//   dzero              a zeroed device allocation (load time)
// Header only (the engines' model code includes it; nothing to add to a source list).
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/kv_pool.h"
#include "core/log.h"
#include "core/post_load.h"

namespace PLUS_NS {

// this node's MemAvailable, GiB. must: stop without /proc/meminfo or its MemAvailable line; !must: 0 then (GLM-5.3-Flash's
// rule)
inline double mem_available_gib(bool must = true) {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) {
    if (must) qlog::fail("kv pool", "cannot read /proc/meminfo");
    return 0.0;
  }
  char k[64], u[16];
  long v = -1, x;
  while (std::fscanf(f, "%63s %ld %15s", k, &x, u) == 3)
    if (!std::strcmp(k, "MemAvailable:")) v = x;
  std::fclose(f);
  if (v < 0) {
    if (must) qlog::fail("kv pool", "no MemAvailable in /proc/meminfo");
    return 0.0;
  }
  return v / 1048576.0;
}

// [rank 0's v, rank 1's v, …] — an all-gather of 8 bytes a rank (v, 0) on s, then s synchronized (every rank calls it,
// the same order; the copies on s too: a legacy-stream copy does not order with a non-blocking stream). 8 bytes, not 4:
// the transport's small gather takes 8-byte multiples (Comm::ag_flat) — a 4-byte part went to NCCL, the only NCCL
// call of an engine whose other collectives are all RDMA (P001 + P076); the same values
inline std::vector<double> all_ranks(Comm& c, float v, cudaStream_t s) {
  const int W = c.world();
  float* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, (3 * W + 4) * sizeof(float)));  // [W][2] gathered, then this rank's (v, 0) at d + 2W
  const float mine[2] = {v, 0.f};
  CUDA_CHECK(cudaMemcpyAsync(d + 2 * W, mine, 8, cudaMemcpyHostToDevice, s));
  c.all_gather_f32(d + 2 * W, d, 2, s);
  std::vector<float> h(2 * W);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), d, 2 * W * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaFree(d));
  std::vector<double> r(W);
  for (int i = 0; i < W; i++) r[i] = h[2 * i];
  return r;
}

// iface mem_free (M, collective): MemAvailable GiB of every rank
inline std::vector<double> mem_free(Comm& c, cudaStream_t s) { return all_ranks(c, float(mem_available_gib()), s); }

// iface kv_pool_init's sizing (P125; M, collective), after the warm-up (graph set, workspaces): the pool takes
// min over the ranks of (MemAvailable + the pool it holds now) − reserve_gib, at most max_gib (0: no cap), in
// KvPool::kChunk chunks; never below the chunks in use. Stops when the room is below min_tokens of one sequence.
// ctx: the positions a slot holds (only for the log's token estimate). → the pool's chunks (0 without a pool)
inline size_t kv_pool_init(Comm& c, Caches& cache, KvPool* pool, double reserve_gib, double max_gib, long ctx,
                           cudaStream_t s, long min_tokens = 16384) {
  if (!pool) return 0;
  const double held = double(cache.total_chunks()) * KvPool::kChunk / 1073741824.0;
  const auto f = all_ranks(c, float(mem_available_gib() + held - reserve_gib), s);
  double gib = *std::min_element(f.begin(), f.end());
  if (max_gib > 0) gib = std::min(gib, max_gib);
  const size_t want = gib > 0 ? size_t(gib * 1073741824.0 / KvPool::kChunk) : 0;
  if (want < cache.need(min_tokens)) {
    char t[32];  // 16384 → "16K"
    if (min_tokens % 1024) std::snprintf(t, sizeof t, "%ld", min_tokens);
    else std::snprintf(t, sizeof t, "%ldK", min_tokens / 1024);
    qlog::fail("kv pool", "room for %.1f GiB of caches (after keeping %.1f GiB free) — not even one %s-token sequence",
               gib, reserve_gib, t);
  }
  if (!pool->resize(std::max(want, cache.total_chunks() - cache.free_chunks())))
    qlog::warn("kv pool", "resize to %zu chunks refused", want);
  const size_t n = cache.total_chunks();
  qlog::ok("kv pool", "rank%d · %zu chunks · %.1f GiB · ≈ %.2fM tokens · MemAvailable now %.1f GiB", c.rank(), n,
           n * double(KvPool::kChunk) / 1073741824.0, ctx > 0 ? double(n) / double(cache.need(ctx)) * ctx / 1e6 : 0.0,
           mem_available_gib());
  return n;
}

// the post-load check (M, collective; the engine's kv_pool_init after the pool, an engine with a hard floor — the server's
// memory_hard_floor_gib, cfg.extra — none: hard_gib ≤ 0, nothing): this rank's MemAvailable now less `takes` — what it
// still takes after start, by name (the model's: e.g. its step graphs up to their cap; the server's: the rank 0 HTTP
// process, a dip) — must stay at or above hard_gib on every rank, else every rank stops with the numbers (Mia's
// PoolDoesNotFit). One line a rank either way.
inline void post_load_check(Comm& c, double hard_gib, const std::vector<std::pair<std::string, double>>& takes,
                            cudaStream_t s) {
  if (hard_gib <= 0) return;
  const double avail = mem_available_gib();
  const PostLoad p = post_load(avail, takes);  // (core/post_load.h)
  const auto left = all_ranks(c, float(p.left), s);
  const auto lo = std::min_element(left.begin(), left.end());
  if (*lo >= hard_gib) {
    qlog::ok("mem", "rank%d · after the pool MemAvailable %.2f − (%s) = %.2f GiB ≥ the hard floor %.1f "
             "(server.memory_hard_floor_gib)", c.rank(), avail, p.what.c_str(), p.left, hard_gib);
    return;
  }
  qlog::fail("mem", "rank%d · after the pool MemAvailable %.2f − (%s) = %.2f GiB; rank %d leaves %.2f, below the hard "
             "floor %.1f (server.memory_hard_floor_gib) — a smaller server.kv_pool_gib or model.graph_cap, or less "
             "else on the node", c.rank(), avail, p.what.c_str(), p.left, int(lo - left.begin()), *lo, hard_gib);
}

// iface mem_reclaim (*opt*; M: every rank at the same call, so the ranks' graph caches stay alike): the device
// synchronized, drop() (the model's: its step / drafter graphs outside a frozen serving set — they are captured again on
// their next use, the same kernels, the same bits), then also() (the binding's allocator, e.g. emptyCache) → GiB this
// rank's MemAvailable rose
inline double mem_reclaim(const std::function<void()>& drop, const std::function<void()>& also = {}) {
  const double before = mem_available_gib();
  CUDA_CHECK(cudaDeviceSynchronize());  // (no graph launch in flight)
  if (drop) drop();
  if (also) also();
  CUDA_CHECK(cudaDeviceSynchronize());
  return mem_available_gib() - before;
}

// n zeroed T on the device (at least one); sync: wait for the (legacy-stream) memset before returning (Ergo, Inkling) —
// GLM-5.3's copies never waited and pass false
template <class T>
T* dzero(size_t n, bool sync = true) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  if (sync) CUDA_CHECK(cudaStreamSynchronize(nullptr));
  return p;
}

}  // namespace PLUS_NS
