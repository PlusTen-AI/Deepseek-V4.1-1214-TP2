// store.cu — host code (no CUDA; Linux): the Engram row store (engram_host.h). One worker thread owns the reads
// (io.h: io_uring, else Linux AIO), the row cache (cache.h) and the bookkeeping of misses in flight. The control thread
// hands it Requests through a ring; the worker resolves each of this rank's cells from the cache, by joining a read
// already in flight, or with new O_DIRECT reads of the smallest aligned windows around the row's 256 weight bytes and
// its 8 scale bytes (the scales from RAM with scales_in_ram). The worker's loop — request ring, joins, CLOCK cache,
// spin, keep-alive reads, read batching — is ported from DeepSeekV4.1-Flash-Pico engine/engram/store.cpp (MIT,
// Copyright (c) 2026 Andy Shu).
#include "kernels/engram/engram_host.h"

#ifdef __linux__
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "kernels/engram/cache.h"
#include "kernels/engram/io.h"

namespace PLUS_NS {
namespace engram {

namespace {

constexpr uint32_t kNone = kNoSlot;
constexpr uint64_t kDiscard = uint64_t(1) << 63;  // user_data of reads whose data is not wanted:
constexpr uint64_t kKeepAlive = kDiscard | 1;       //   keeping the SSD awake
constexpr uint64_t kPad = kDiscard | 2;             //   rounding a batch up to read_batch

inline uint64_t key_of(int layer, uint32_t row) { return (uint64_t(layer) << 32) | row; }
inline uint64_t now_ns() {
  return uint64_t(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

[[noreturn]] void fatal(const std::string& what) {
  std::fprintf(stderr, "[engram] fatal: %s\n", what.c_str());
  std::fflush(stderr);
  std::abort();
}

// O_DIRECT offset alignment of the file (statx STATX_DIOALIGN where the headers have it; else 4096, valid on any
// device whose logical block is ≤ 4096)
unsigned dio_align(int fd) {
#ifdef STATX_DIOALIGN
  struct statx sx;
  std::memset(&sx, 0, sizeof(sx));
  if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) &&
      sx.stx_dio_offset_align >= 512 && sx.stx_dio_offset_align <= 4096 && sx.stx_dio_mem_align <= 4096)
    return sx.stx_dio_offset_align;
#else
  (void)fd;
#endif
  return 4096;
}

// The hot-row cache: a CLOCK index over slots of kRowBytes.
struct RowCache {
  ClockIndex idx;
  uint8_t* data = nullptr;
  size_t bytes = 0;
  void init(size_t b) {
    const size_t slots = b / kRowBytes;
    if (!slots) return;
    bytes = slots * kRowBytes;
    data = static_cast<uint8_t*>(big_alloc(bytes));
    prefault(data, bytes);  // (resident from load: the start counts it — cache.h)
    idx.init(slots);
  }
  ~RowCache() { big_free(data, bytes); }
  void clear() { idx.clear(); }
  const uint8_t* find(uint64_t key) {
    const uint32_t s = idx.find(key);
    return s == kNoSlot ? nullptr : data + size_t(s) * kRowBytes;
  }
  bool insert(uint64_t key, const uint8_t* rec) {  // true: a row was evicted
    bool evicted;
    const uint32_t s = idx.insert(key, &evicted);
    if (s != kNoSlot) std::memcpy(data + size_t(s) * kRowBytes, rec, kRowBytes);
    return evicted;
  }
};

}  // namespace

struct Store::Impl {
  StoreConfig cfg;
  int W = 1, cols = kCols;
  unsigned align = 512, win = 1024;  // O_DIRECT alignment (the files' largest); a part's window (2 · align: a record
                                     // that straddles an aligned boundary)

  struct Src {
    int file = -1;                 // the shard (engine file index)
    uint64_t wbase = 0, sbase = 0;  // absolute offsets of the weight / scale tensors
    uint64_t rows = 0;
    int64_t col_lo[kCols] = {}, col_n[kCols] = {};  // the rows of column c: [lo, lo + n)
    uint8_t* sram = nullptr;      // scales_in_ram: this rank's columns, back to back
    size_t sram_bytes = 0;
    size_t sram_off[kCols] = {};  // byte offset of column c's scales in sram
  } src[kLayers];
  std::vector<int> fds;
  std::unique_ptr<IoEngine> io;
  int qd = 0, parts = 2;
  uint8_t* bounce = nullptr;
  size_t bounce_bytes = 0;
  uint64_t last_io = 0;
  bool ka_inflight = false;
  uint32_t unseen = 0;  // reads submitted whose completions have not been reaped
  uint64_t ka_rnd = 0x9E3779B97F4A7C15ull;

  struct Slot {
    uint32_t miss = kNone;
    uint8_t parts_left = 0;
    uint16_t rec_off[2] = {0, 0};
    uint16_t need[2] = {0, 0};  // bytes the read must return
  };
  std::vector<Slot> slots;
  std::vector<uint32_t> free_slots;

  struct Miss {
    uint64_t key = kNoKey;
    int col = 0;
    uint32_t waiters = kNone;
    uint32_t next = kNone;  // pending FIFO link
  };
  std::vector<Miss> misses;
  std::vector<uint32_t> free_misses;
  uint32_t pend_head = kNone, pend_tail = kNone;
  SlotTable inflight;  // key → miss
  uint32_t n_inflight = 0;

  struct Waiter {
    uint8_t* dest;  // null: a prefetch (the row only enters the cache)
    uint32_t req;
    uint32_t next;
  };
  std::vector<Waiter> waiters;
  std::vector<uint32_t> free_waiters;

  RowCache cache;

  static constexpr uint32_t kQ = 256;
  struct Active {
    Request r;
    int p = 0, j = 0;  // the next cell: position p, this rank's column j
    uint32_t pending = 0;
    bool scanned = false, complete = false;
  };
  Active q[kQ];
  std::atomic<uint32_t> q_tail{0}, q_head{0};
  uint32_t q_scan = 0;

  std::atomic<uint32_t> futex_word{0};
  std::atomic<bool> sleeping{false}, stop{false};
  std::atomic<int> clear_state{0};
  std::thread worker;

  std::atomic<uint64_t> st_requests{0}, st_lookups{0}, st_hits{0}, st_joined{0}, st_reads{0}, st_bytes{0},
      st_evictions{0}, st_pads{0}, st_ka{0};

  Impl(const StoreConfig& c, const HashMap& m) : cfg(c) {
    W = cfg.world;
    if (W < 1 || W > kMaxWorld || kHeads % W || cfg.rank < 0 || cfg.rank >= W)
      throw std::runtime_error("engram: rank " + std::to_string(cfg.rank) + " of world " + std::to_string(W));
    cols = cols_of(W);
    open_sources(m);
    qd = cfg.queue_depth < 1 ? 1 : cfg.queue_depth;
    parts = cfg.scales_in_ram ? 1 : 2;
    bounce_bytes = (size_t(qd) * 2 + 1) * win;
    bounce = static_cast<uint8_t*>(big_alloc(bounce_bytes));
    std::memset(bounce, 0, bounce_bytes);
    const unsigned entries = unsigned(2 * qd + 64);
    if (cfg.backend != kIoAio) {
      try {
        io.reset(new Uring(entries, fds, bounce, bounce_bytes));
      } catch (const std::exception& e) {
        if (cfg.backend == kIoUring) throw;
      }
    }
    if (!io) io.reset(new Aio(entries, fds));
    slots.resize(size_t(qd));
    for (int i = qd - 1; i >= 0; i--) free_slots.push_back(uint32_t(i));
    const size_t max_miss = size_t(1) << 18, max_wait = size_t(1) << 20;
    misses.resize(max_miss);
    for (size_t i = max_miss; i-- > 0;) free_misses.push_back(uint32_t(i));
    inflight.init(max_miss * 2);
    waiters.resize(max_wait);
    for (size_t i = max_wait; i-- > 0;) free_waiters.push_back(uint32_t(i));
    cache.init(cfg.cache_bytes);
    worker = std::thread([this] { run(); });
  }

  ~Impl() {
    stop.store(true, std::memory_order_seq_cst);
    wake();
    if (worker.joinable()) worker.join();
    io.reset();
    big_free(bounce, bounce_bytes);
    for (auto& s : src) big_free(s.sram, s.sram_bytes);
    for (int fd : fds) close(fd);
  }

  void open_sources(const HashMap& m) {
    for (int l = 0; l < kLayers; l++) {
      const std::string& f = cfg.shard[l];
      const std::string pre = "layers." + std::to_string(m.layer_ids[l]) + ".engram.embed.";
      const StTensor w = st_find(f, pre + "weight"), s = st_find(f, pre + "scale");
      if (w.dtype != "F8_E4M3" || w.shape.size() != 2 || w.shape[0] != m.num_embeddings[l] || w.shape[1] != kWBytes ||
          s.dtype != "F8_E8M0" || s.shape.size() != 2 || s.shape[0] != m.num_embeddings[l] || s.shape[1] != kSBytes)
        throw std::runtime_error("engram: " + f + ": the layer " + std::to_string(m.layer_ids[l]) +
                                 " table is not [" + std::to_string(m.num_embeddings[l]) + ", 256] e4m3 + [·, 8] e8m0");
      const int fd = open(f.c_str(), O_RDONLY | O_DIRECT);
      if (fd < 0) throw std::runtime_error(sys_err(("open " + f).c_str()));
      align = std::max(align, dio_align(fd));
      Src& sr = src[l];
      sr.file = int(fds.size());
      fds.push_back(fd);
      sr.wbase = w.offset, sr.sbase = s.offset, sr.rows = uint64_t(w.shape[0]);
      for (int c = 0; c < kCols; c++) sr.col_lo[c] = m.offset[l][c], sr.col_n[c] = m.prime[l][c];
    }
    win = 2 * align;
    if (cfg.scales_in_ram) load_scales();
  }

  // this rank's columns' scales into RAM: each column's rows are one contiguous range of the scale tensor
  void load_scales() {
    for (int l = 0; l < kLayers; l++) {
      Src& sr = src[l];
      size_t total = 0;
      for (int j = 0; j < cols; j++) {
        const int c = col_of(cfg.rank, j, W);
        sr.sram_off[c] = total, total += size_t(sr.col_n[c]) * kSBytes;
      }
      sr.sram_bytes = total;
      sr.sram = static_cast<uint8_t*>(big_alloc(total));
      const size_t chunk = size_t(8) << 20;
      uint8_t* buf = static_cast<uint8_t*>(big_alloc(chunk + 2 * size_t(align)));
      for (int j = 0; j < cols; j++) {
        const int c = col_of(cfg.rank, j, W);
        const uint64_t b = sr.sbase + uint64_t(sr.col_lo[c]) * kSBytes, e = b + uint64_t(sr.col_n[c]) * kSBytes;
        for (uint64_t o = b; o < e;) {
          const uint64_t a = o & ~uint64_t(align - 1), n = std::min<uint64_t>(e - o, chunk);
          const uint64_t z = (o + n + align - 1) & ~uint64_t(align - 1);
          ssize_t got = 0;
          while (uint64_t(got) < z - a) {
            const ssize_t r = pread(fds[size_t(sr.file)], buf + got, size_t(z - a) - size_t(got), off_t(a + uint64_t(got)));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got += r;
          }
          if (uint64_t(got) < o + n - a) throw std::runtime_error(sys_err("scale read"));
          std::memcpy(sr.sram + sr.sram_off[c] + (o - b), buf + (o - a), size_t(n));
          o += n;
        }
      }
      big_free(buf, chunk + 2 * size_t(align));
    }
  }

  // ---- control thread side ----
  void submit(const Request& r) {
    const uint32_t t = q_tail.load(std::memory_order_relaxed);
    while (t - q_head.load(std::memory_order_acquire) >= kQ) {
    }
    Active& a = q[t % kQ];
    a.r = r;
    a.p = a.j = 0;
    a.pending = 0;
    a.scanned = a.complete = false;
    q_tail.store(t + 1, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst)) wake();
  }
  void wake() {
    futex_word.fetch_add(1, std::memory_order_seq_cst);
    syscall(SYS_futex, &futex_word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
  }

  // ---- worker ----
  void complete(Active& a) {
    a.complete = true;
    st_requests.fetch_add(1, std::memory_order_relaxed);
  }

  // Resolves the cells of requests in order until resources run out. Returns true on progress.
  bool scan() {
    bool did = false;
    const uint32_t tail = q_tail.load(std::memory_order_acquire);
    uint64_t lookups = 0, hits = 0, joined = 0;
    while (q_scan != tail) {
      Active& a = q[q_scan % kQ];
      const Request& r = a.r;
      bool blocked = false;
      for (; a.p < r.n && !blocked; a.p++, a.j = 0) {
        const uint32_t* ids = r.ids + (size_t(a.p) * kLayers + size_t(r.layer)) * kCols;
        for (; a.j < cols; a.j++) {
          const int col = col_of(cfg.rank, a.j, W);
          const uint32_t row = ids[col];
          if (row == kDead) continue;
          uint8_t* dest = r.out ? r.out + (size_t(a.p) * size_t(cols) + size_t(a.j)) * kRowBytes : nullptr;
          const uint64_t key = key_of(r.layer, row);
          if (const uint8_t* hit = cache.find(key)) {
            if (dest) std::memcpy(dest, hit, kRowBytes);
            hits++;
          } else {
            if (free_waiters.empty()) {
              blocked = true;
              break;
            }
            uint32_t mi = inflight.find(key, [this](uint32_t i) { return misses[i].key; });
            if (mi == kNone) {
              if (free_misses.empty()) {
                blocked = true;
                break;
              }
              mi = free_misses.back();
              free_misses.pop_back();
              Miss& m = misses[mi];
              m.key = key, m.col = col, m.waiters = kNone, m.next = kNone;
              inflight.insert(key, mi);
              if (pend_tail == kNone) pend_head = mi;
              else misses[pend_tail].next = mi;
              pend_tail = mi;
            } else {
              joined++;
            }
            const uint32_t wi = free_waiters.back();
            free_waiters.pop_back();
            waiters[wi] = {dest, q_scan, misses[mi].waiters};
            misses[mi].waiters = wi;
            a.pending++;
          }
          lookups++;
          did = true;
        }
        if (blocked) break;
      }
      if (blocked) break;
      a.scanned = true;
      did = true;
      if (a.pending == 0) complete(a);
      q_scan++;
    }
    st_lookups.fetch_add(lookups, std::memory_order_relaxed);
    st_hits.fetch_add(hits, std::memory_order_relaxed);
    st_joined.fetch_add(joined, std::memory_order_relaxed);
    retire();
    return did;
  }

  // The done flags are published here, in submit order: a request's flag only when every earlier request is complete
  // too — a later request that is all cache hits (e.g. a verify step's) completes at its scan, before an earlier
  // prompt chunk's reads land; publishing it then would let the GPU wait of the chunk (want ≤ that seq) pass early and
  // move the flag backwards when the chunk completed. In order, each layer's flag only grows.
  void retire() {
    uint32_t h = q_head.load(std::memory_order_relaxed);
    while (h != q_scan && q[h % kQ].complete) {
      const Request& r = q[h % kQ].r;
      if (r.done) r.done->store(r.seq, std::memory_order_release);
      h++;
    }
    q_head.store(h, std::memory_order_release);
  }

  void part(uint32_t si, int idx, int file, uint64_t off, unsigned len) {
    Slot& s = slots[si];
    const uint64_t a = off & ~uint64_t(align - 1), e = (off + len + align - 1) & ~uint64_t(align - 1);
    uint8_t* buf = bounce + (size_t(si) * 2 + size_t(idx)) * win;
    if (!io->read(file, buf, unsigned(e - a), a, (uint64_t(si) << 1) | unsigned(idx))) fatal("submission queue full");
    unseen++;
    s.rec_off[idx] = uint16_t(off - a);
    s.need[idx] = uint16_t(off - a + len);
    st_bytes.fetch_add(e - a, std::memory_order_relaxed);
  }

  // Starts reads for pending misses while slots are free. Returns true if any were queued.
  bool issue() {
    bool did = false;
    while (pend_head != kNone && !free_slots.empty()) {
      const uint32_t mi = pend_head;
      pend_head = misses[mi].next;
      if (pend_head == kNone) pend_tail = kNone;
      const uint32_t si = free_slots.back();
      free_slots.pop_back();
      Slot& s = slots[si];
      s.miss = mi;
      const int layer = int(misses[mi].key >> 32);
      const uint64_t row = misses[mi].key & 0xffffffffu;
      const Src& sr = src[layer];
      part(si, 0, sr.file, sr.wbase + row * kWBytes, kWBytes);
      if (parts == 2) part(si, 1, sr.file, sr.sbase + row * kSBytes, kSBytes);
      s.parts_left = uint8_t(parts);
      n_inflight++;
      st_reads.fetch_add(uint64_t(parts), std::memory_order_relaxed);
      did = true;
    }
    if (!did) return false;
    // nothing more to issue: round the reads outstanding up to a multiple of read_batch, so the last completion trips
    // the SSD's interrupt threshold instead of its timer (deep prefill queues need no padding)
    if (cfg.read_batch > 1 && pend_head == kNone)
      while (unseen % unsigned(cfg.read_batch) && discard_read(kPad)) st_pads.fetch_add(1, std::memory_order_relaxed);
    last_io = now_ns();
    return true;
  }

  // One aligned read of a random row window of layer 1's weights into the spare window, discarded on completion.
  bool discard_read(uint64_t tag) {
    ka_rnd ^= ka_rnd << 13;
    ka_rnd ^= ka_rnd >> 7;
    ka_rnd ^= ka_rnd << 17;
    const Src& sr = src[0];
    const uint64_t off = (sr.wbase + (ka_rnd % (sr.rows - 2)) * kWBytes) & ~uint64_t(align - 1);
    if (!io->read(sr.file, bounce + size_t(qd) * 2 * win, align, off, tag)) return false;
    unseen++;
    return true;
  }
  void keepalive() {
    if (!discard_read(kKeepAlive)) return;
    ka_inflight = true;
    st_ka.fetch_add(1, std::memory_order_relaxed);
    last_io = now_ns();
  }

  // Handles completed reads. Returns true if any of the store's own reads completed.
  bool reap() {
    IoDone d[256];
    bool did = false;
    for (;;) {
      const int n = io->reap(d, 256);
      if (n <= 0) break;
      unseen -= unsigned(n);
      for (int i = 0; i < n; i++) {
        if (d[i].tag & kDiscard) {
          if (d[i].tag == kKeepAlive) ka_inflight = false;
          continue;
        }
        did = true;
        const uint32_t si = uint32_t(d[i].tag >> 1);
        const unsigned idx = unsigned(d[i].tag & 1);
        Slot& s = slots[si];
        if (d[i].res < int(s.need[idx]))
          fatal("read returned " + std::to_string(d[i].res) + ", needed " + std::to_string(s.need[idx]));
        if (--s.parts_left == 0) finish(si);
      }
      if (n < 256) break;
    }
    return did;
  }

  void finish(uint32_t si) {
    Slot& s = slots[si];
    const uint8_t* buf = bounce + size_t(si) * 2 * win;
    Miss& m = misses[s.miss];
    uint8_t rec[kRowBytes];
    std::memcpy(rec, buf + s.rec_off[0], kWBytes);
    if (parts == 2) {
      std::memcpy(rec + kWBytes, buf + win + s.rec_off[1], kSBytes);
    } else {
      const Src& sr = src[int(m.key >> 32)];
      const uint64_t row = m.key & 0xffffffffu;
      std::memcpy(rec + kWBytes, sr.sram + sr.sram_off[m.col] + (row - uint64_t(sr.col_lo[m.col])) * kSBytes, kSBytes);
    }
    if (cache.insert(m.key, rec)) st_evictions.fetch_add(1, std::memory_order_relaxed);
    for (uint32_t wi = m.waiters; wi != kNone;) {
      const Waiter w = waiters[wi];
      if (w.dest) std::memcpy(w.dest, rec, kRowBytes);
      Active& a = q[w.req % kQ];
      if (--a.pending == 0 && a.scanned) complete(a);
      free_waiters.push_back(wi);
      wi = w.next;
    }
    inflight.erase(m.key, [this](uint32_t i) { return misses[i].key; });
    m.key = kNoKey;
    free_misses.push_back(s.miss);
    s.miss = kNone;
    free_slots.push_back(si);
    n_inflight--;
    retire();
  }

  void run() {
    if (cfg.cpu >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cfg.cpu, &set);
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    try {
      loop();
    } catch (const std::exception& e) {
      fatal(e.what());
    }
  }

  void loop() {
    const uint64_t spin_ns = cfg.spin_us < 0 ? ~uint64_t(0) : uint64_t(cfg.spin_us) * 1000;
    const uint64_t ka_ns = uint64_t(cfg.keepalive_ms < 0 ? 0 : cfg.keepalive_ms) * 1000000;
    const uint64_t io_wait_ns = uint64_t(cfg.io_wait_s < 1 ? 1 : cfg.io_wait_s) * 1000000000;
    uint64_t last = now_ns();
    last_io = last;
    for (;;) {
      bool did = scan();
      if (issue()) {
        io->submit();
        did = true;
      } else if (io->unsent()) {
        io->submit();  // what the kernel did not take before (a partial submission, EAGAIN)
      }
      did |= reap();
      if (did) {
        last = now_ns();
        continue;
      }
      if (stop.load(std::memory_order_relaxed)) break;
      if (clear_state.load(std::memory_order_acquire) == 1 && n_inflight == 0 &&
          q_head.load(std::memory_order_relaxed) == q_tail.load(std::memory_order_acquire)) {
        cache.clear();
        clear_state.store(2, std::memory_order_release);
        continue;
      }
      const uint64_t t = now_ns();
      if (ka_ns && !ka_inflight && !n_inflight && t - last_io >= ka_ns) {
        keepalive();
        io->submit();
        continue;
      }
      if (t - last < spin_ns) continue;  // spin: lowest latency for the next request or completion
      if (n_inflight) {  // block until a read completes, at most io_wait_s
        if (!io->wait_one(io_wait_ns))
          fatal("no read completed in " + std::to_string(cfg.io_wait_s) + " s (" + io->name() + ") · reads in flight " +
                std::to_string(n_inflight) + " · not taken by the kernel " + std::to_string(io->unsent()));
        continue;
      }
      // idle: sleep until submit() wakes us or the next keep-alive read is due
      timespec to, *top = nullptr;
      if (ka_ns) {
        const uint64_t due = last_io + ka_ns;
        const uint64_t rem = ka_inflight || due <= t ? 1000000 : due - t;
        to = {time_t(rem / 1000000000), long(rem % 1000000000)};
        top = &to;
      }
      const uint32_t v = futex_word.load(std::memory_order_seq_cst);
      sleeping.store(true, std::memory_order_seq_cst);
      if (q_tail.load(std::memory_order_seq_cst) == q_scan && !stop.load(std::memory_order_seq_cst) &&
          clear_state.load(std::memory_order_seq_cst) != 1)
        syscall(SYS_futex, &futex_word, FUTEX_WAIT_PRIVATE, v, top, nullptr, 0);
      sleeping.store(false, std::memory_order_seq_cst);
      if (ka_inflight) reap();  // a keep-alive that completed while asleep
    }
  }
};

Store::Store(const StoreConfig& cfg, const HashMap& map) : impl_(new Impl(cfg, map)) {}
Store::~Store() = default;
void Store::submit(const Request& r) { impl_->submit(r); }
std::string Store::progress() const {
  const Impl& I = *impl_;
  char b[200];
  std::snprintf(b, sizeof b, "Engram store · requests submitted %u · scanned %u · retired %u · reads in flight %u · %s",
                I.q_tail.load(std::memory_order_relaxed), *reinterpret_cast<const volatile uint32_t*>(&I.q_scan),
                I.q_head.load(std::memory_order_relaxed), *reinterpret_cast<const volatile uint32_t*>(&I.n_inflight),
                I.sleeping.load(std::memory_order_relaxed) ? "worker asleep" : "worker awake");
  return b;
}

StoreStats Store::stats() const {
  StoreStats s;
  const Impl& I = *impl_;
  s.requests = I.st_requests.load(std::memory_order_relaxed);
  s.lookups = I.st_lookups.load(std::memory_order_relaxed);
  s.hits = I.st_hits.load(std::memory_order_relaxed);
  s.joined = I.st_joined.load(std::memory_order_relaxed);
  s.reads = I.st_reads.load(std::memory_order_relaxed);
  s.read_bytes = I.st_bytes.load(std::memory_order_relaxed);
  s.evictions = I.st_evictions.load(std::memory_order_relaxed);
  s.pad_reads = I.st_pads.load(std::memory_order_relaxed);
  s.keepalives = I.st_ka.load(std::memory_order_relaxed);
  return s;
}

void Store::clear_cache() {
  impl_->clear_state.store(1, std::memory_order_seq_cst);
  impl_->wake();
  while (impl_->clear_state.load(std::memory_order_acquire) != 2) {
  }
  impl_->clear_state.store(0, std::memory_order_release);
}

std::string Store::describe() const {
  const Impl& I = *impl_;
  char b[320];
  std::snprintf(b, sizeof b,
                "rank %d of %d · %d columns · %s · O_DIRECT %u-byte windows · QD %d · cache %.2f GiB (%zu rows) · "
                "scales %s (%.2f GB) · cpu %d · spin %d µs · keep-alive %d ms · read batch %d",
                I.cfg.rank, I.W, I.cols, I.io->name(), I.align, I.qd,
                double(I.cache.idx.slots() * kRowBytes) / double(1ull << 30), I.cache.idx.slots(),
                I.parts == 1 ? "in RAM" : "read", double(I.src[0].sram_bytes + I.src[1].sram_bytes) / 1e9, I.cfg.cpu,
                I.cfg.spin_us, I.cfg.keepalive_ms, I.cfg.read_batch);
  return b;
}

}  // namespace engram
}  // namespace PLUS_NS
#endif  // __linux__
