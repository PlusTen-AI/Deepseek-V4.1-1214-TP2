// engram_host.h — the host half of Engram (layers 1 and 14; docs/model.md "Engram"): the n-gram hash of the official
// inference/engram.py (NgramHashState) and the row store that reads the tables from the original checkpoint's shards
// (model-00047 / 00048: layers.{1,14}.engram.embed.weight e4m3 [rows, 256] + .scale ue8m0 [rows, 8]) on this node's
// NVMe — O_DIRECT reads through io_uring (or Linux AIO where the container's seccomp refuses io_uring), behind a CLOCK
// row cache in RAM. Plain C++17, no CUDA: hash.cu / store.cu are host code (the engine's build compiles kernels/*/*.cu);
// the host tools (tests/engram/) build them with c++ alone. The device half (pack, wkv, gate): engram.h.
//
// Hash (bitwise engram.py): per position p, t_s = token_map[id(p − s)] for s = 0 … 3, pad = token_map[engram_pad_id]
//   once p < s or a position in p − s … p is dead (an image span: live 0, or a negative id); per layer l the rolling
//   XOR h = t_0·m[l][0] ^ t_1·m[l][1] (^ t_2·m[l][2] ^ t_3·m[l][3]) of int64 products (bounded: no overflow), and for
//   n-gram size k + 1 (k = 1 … 3) and head hd: row = h_k mod prime[l][k−1][hd] + offset[l][c], c = (k − 1)·8 + hd.
//   A dead position's 48 ids are kDead (the gate leaves its residual as it is; no row is read for it).
// Split (TP W): rank r owns heads [r·8/W, (r + 1)·8/W) of every n-gram size (S0's engram_layout-tp2.json: heads 0–3 /
//   4–7 at W 2) — every rank the same mix of bigrams and 4-grams, so the same hit rate (Pico measured this column split
//   against a row-range split: the worst rank's misses a third lower). Its j-th column: col_of(r, j, W) (n-gram size
//   major, then head). Its segment of a layer's n positions: [n][kCols / W][kRowBytes] in (position, j) order — the
//   all-gather of the W segments is the fixed layout [W][n][kCols / W][264]: cell (p, c) at record cell_rec (no map).
// Ported from / written after DeepSeekV4.1-Flash-Pico (MIT, Copyright (c) 2026 Andy Shu): engine/engram/{engram.h,
// hash.cpp, store.cpp, uring.h, cache.h} — the store's worker (request ring, joins of reads in flight, CLOCK cache,
// spin / keep-alive / read batching) and the minimal io_uring; here the original shards (two reads a miss), the column
// split, a scale table in RAM as an option and a Linux AIO backend are new.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifndef PLUS_NS
#define PLUS_NS dsv41
#endif

namespace PLUS_NS {
namespace engram {

constexpr int kLayers = 2;               // Engram layers: model layers 1 and 14 (config engram_layer_ids)
constexpr int kMaxNgram = 4;             // engram_max_ngram_size: n-grams of size 2 … 4
constexpr int kOrders = kMaxNgram - 1;
constexpr int kHeads = 8;                // engram_n_heads
constexpr int kCols = kOrders * kHeads;  // 24 rows a position a layer: n-gram-size-major, then head
constexpr int kHeadDim = 256;            // engram_head_dim
constexpr int kWBytes = 256;             // e4m3 a row
constexpr int kSBytes = 8;               // ue8m0 a row (one a 32)
constexpr int kRowBytes = kWBytes + kSBytes;  // a record: weight then scales
constexpr uint32_t kDead = 0xffffffffu;  // the id of a dead position's cells
constexpr int kMaxWorld = 4;

// ---- hashing -------------------------------------------------------------------------------------------------------
// The constants of engram.py for this checkpoint, from engram_map.bin (tools/engram_map.py: the checkpoint's tokenizer
// and config through the official engram.py). load() recomputes the primes and offsets and refuses a file that
// disagrees.
struct HashMap {
  int64_t n_tokens = 0, vocab = 0;  // token_map entries; the compressed vocabulary (99,092)
  int64_t pad = 0;                  // token_map[engram_pad_id]
  int64_t bucket_start = 0;         // engram_vocab_size (16,000,000): the primes are the next ones above it − 1
  int64_t layer_ids[kLayers] = {}, num_embeddings[kLayers] = {};
  int64_t mult[kLayers][kMaxNgram] = {};
  int64_t prime[kLayers][kCols] = {};   // [layer][(n − 2)·8 + head]
  int64_t offset[kLayers][kCols] = {};
  std::vector<int32_t> token_map;       // token id → compressed id
  static HashMap load(const std::string& path);
};

// Row ids of positions pos0 … pos0 + n − 1 of one sequence. t[i] = the token id at pos0 + i; t[−3 … −1] are read for
// the positions ≥ 0 before pos0 (the caller's history). live (optional, same indexing as t) 0 = dead (image span).
// out [n][kLayers][kCols].
void hash_rows(const HashMap& m, const int32_t* t, const uint8_t* live, int64_t pos0, int n, uint32_t* out);

// ---- split ---------------------------------------------------------------------------------------------------------
inline int cols_of(int world) { return kCols / world; }
inline int col_owner(int c, int world) { return (c % kHeads) / (kHeads / world); }
inline int col_index(int c, int world) {  // c's place among its owner's columns
  const int hw = kHeads / world;
  return (c / kHeads) * hw + (c % kHeads) % hw;
}
inline int col_of(int rank, int j, int world) {  // rank's j-th column
  const int hw = kHeads / world;
  return (j / hw) * kHeads + rank * hw + j % hw;
}
inline size_t seg_bytes(int n, int world) { return size_t(n) * size_t(cols_of(world)) * kRowBytes; }
// record index of cell (p, c) in the gathered [W][n][kCols / W] layout
inline size_t cell_rec(int p, int c, int n, int world) {
  return (size_t(col_owner(c, world)) * n + p) * size_t(cols_of(world)) + size_t(col_index(c, world));
}

// ---- the row store -------------------------------------------------------------------------------------------------
enum IoBackend : int { kIoAuto = 0, kIoUring = 1, kIoAio = 2 };

struct StoreConfig {
  int rank = 0, world = 2;          // heads [rank·8/world, (rank + 1)·8/world) of every n-gram size; world 1: all
  std::string shard[kLayers];       // the original shards holding layers.{1,14}.engram.embed.{weight,scale}
  size_t cache_bytes = size_t(1) << 30;  // the row cache (264-byte records; + ~17 B a slot of index); 0: none.
                                    // 1 GiB: tests/engram/cachesim on the KL / calibration streams (2.17 M tokens of
                                    // the model's own replies): 43.8 % hits a rank, 4 GiB 47.7 %, 8 GiB 48.4 %
  int queue_depth = 128;            // misses in flight (two reads each, one with scales_in_ram)
  bool scales_in_ram = true;        // this rank's columns' scales read once at start (3.07 GB a rank at world 2): one
                                    // read a miss instead of two — at the same memory as 3 GiB more cache, ~46 % fewer
                                    // reads (cachesim: 13.5 misses a token at 1 GiB vs 12.6 at 4 GiB)
  int backend = kIoAuto;            // auto: io_uring, else Linux AIO (Docker's default seccomp refuses io_uring)
  int spin_us = 1000000;            // the worker busy-polls this long after its last work before it sleeps on a futex
                                    // (waking a sleeping core costs its idle-exit latency, up to ~430 µs on GB10)
  int keepalive_ms = 5;             // with no read for this long, read one record (the SSD's power states: Pico
                                    // measured +0.05–20 ms on the first read after an idle gap); 0: off
  int read_batch = 1;               // round the reads outstanding up to a multiple of this with discarded reads (an
                                    // SSD that coalesces completion interrupts — Pico: PM9C1a 8); 1: off
  int cpu = -1;                     // pin the worker (an otherwise idle core, not the comm proxy's); −1: not pinned
  int io_wait_s = 30;               // reads in flight and none completes for this long (the worker's blocking wait):
                                    // one [engram] fatal line and the rank stops (no endless wait); a healthy NVMe read
                                    // takes < 1 ms
};

// One layer's rows for positions [0, n) of a hash_rows output: the store writes this rank's cells to `out` (its
// segment [n][kCols / W][264], its columns in col_of order; a dead position's cells left as they are; out null: a
// prefetch — the rows only enter the cache) and
// stores `seq` to *done (release) when the last landed. ids / out stay valid until then.
struct Request {
  int layer = 0;                    // 0: model layer 1, 1: layer 14
  const uint32_t* ids = nullptr;    // [n][kLayers][kCols]
  int n = 0;
  uint8_t* out = nullptr;
  std::atomic<uint64_t>* done = nullptr;
  uint64_t seq = 0;
};

struct StoreStats {
  uint64_t requests = 0, lookups = 0, hits = 0, joined = 0;  // joined: a miss on a row already being read
  uint64_t reads = 0, read_bytes = 0, evictions = 0, pad_reads = 0, keepalives = 0;
};

class Store {
 public:
  Store(const StoreConfig& cfg, const HashMap& map);  // throws std::runtime_error (file, shape, I/O setup)
  ~Store();
  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;
  void submit(const Request& r);  // non-blocking; one control thread
  static void wait(const Request& r) {
    while (r.done->load(std::memory_order_acquire) != r.seq) {
    }
  }
  StoreStats stats() const;       // approximate while requests are in flight
  void clear_cache();             // between measurements; call when idle
  std::string describe() const;   // one line: backend, alignment, cache slots, scales, cpu
  // the stall watch (another thread, racy reads): requests submitted / scanned / retired, reads in flight, asleep
  std::string progress() const;
  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

// ---- safetensors (the two tensors a layer; also the tools) ----------------------------------------------------------
struct StTensor {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t offset = 0, bytes = 0;  // absolute file offset of the data
};
// the named tensor of a safetensors file (throws when absent)
StTensor st_find(const std::string& file, const std::string& name);

}  // namespace engram
}  // namespace PLUS_NS
