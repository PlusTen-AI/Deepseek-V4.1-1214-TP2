// storecheck.cc — the Engram row store (kernels/engram store.cu) on a node's original shards, no GPU. Linux, host only.
//   storecheck check <map> <shard47> <shard48> <stream> [opts]   every record the store returns == pread of the
//       checkpoint (weight row + scale row), over random requests of 1 … 2048 positions of the stream's rows, both
//       layers, several in flight at once (joins), prefetch-only requests among them, a small cache (evictions)
//   storecheck e2e <map> <shard47> <shard48> <stream> [opts]     timings: the cache warmed with 8192-position prompt
//       chunks of the stream's first part, then decode steps 15 ms apart (1 and 6 positions: hash → layer 1's and
//       layer 14's rows done), then 8192-position chunks warm and cold (layer 1 then 14 submitted at once: ms, tok/s)
// opts: --rank r --world W (2) --cache-mib M --scales-ram | --scales-read (default: the store's, in RAM)
//       --backend auto|uring|aio --qd N --cpu c --spin-us u
//       --keepalive-ms k --read-batch b --requests n (check: 200)
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "kernels/engram/engram_host.h"
#include "streams.h"

using namespace PLUS_NS::engram;
using Clock = std::chrono::steady_clock;

static double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }
static double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(p * double(v.size())))];
}

struct Ref {  // plain pread of a layer's table
  int fd = -1;
  uint64_t wbase = 0, sbase = 0;
  void open_(const std::string& f, int layer_id) {
    fd = open(f.c_str(), O_RDONLY);
    if (fd < 0) {
      std::perror(f.c_str());
      std::exit(1);
    }
    const std::string pre = "layers." + std::to_string(layer_id) + ".engram.embed.";
    wbase = st_find(f, pre + "weight").offset, sbase = st_find(f, pre + "scale").offset;
  }
  void row(uint32_t r, uint8_t* out) const {
    if (pread(fd, out, kWBytes, off_t(wbase + uint64_t(r) * kWBytes)) != kWBytes ||
        pread(fd, out + kWBytes, kSBytes, off_t(sbase + uint64_t(r) * kSBytes)) != kSBytes) {
      std::perror("pread");
      std::exit(1);
    }
  }
};

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: storecheck check|e2e <map> <shard47> <shard48> <stream> [opts]\n");
    return 2;
  }
  const std::string mode = argv[1];
  const HashMap m = HashMap::load(argv[2]);
  StoreConfig cfg;
  cfg.shard[0] = argv[3], cfg.shard[1] = argv[4];
  const auto rows = read_stream(argv[5]);
  int requests = 200;
  cfg.cache_bytes = mode == "check" ? size_t(64) << 20 : size_t(1) << 30;
  for (int a = 6; a < argc; a++) {
    const std::string s = argv[a];
    auto nx = [&] { return a + 1 < argc ? std::atoi(argv[++a]) : 0; };
    if (s == "--rank") cfg.rank = nx();
    else if (s == "--world") cfg.world = nx();
    else if (s == "--cache-mib") cfg.cache_bytes = size_t(nx()) << 20;
    else if (s == "--scales-ram") cfg.scales_in_ram = true;
    else if (s == "--scales-read") cfg.scales_in_ram = false;
    else if (s == "--backend") {
      const std::string b = a + 1 < argc ? argv[++a] : "";
      cfg.backend = b == "uring" ? kIoUring : b == "aio" ? kIoAio : kIoAuto;
    } else if (s == "--qd") cfg.queue_depth = nx();
    else if (s == "--cpu") cfg.cpu = nx();
    else if (s == "--spin-us") cfg.spin_us = nx();
    else if (s == "--keepalive-ms") cfg.keepalive_ms = nx();
    else if (s == "--read-batch") cfg.read_batch = nx();
    else if (s == "--requests") requests = nx();
  }
  const int W = cfg.world, C = cols_of(W);
  const auto t_open = Clock::now();
  Store store(cfg, m);
  std::printf("store: %s · opened in %.1f s\n", store.describe().c_str(), us_since(t_open) / 1e6);
  std::mt19937_64 rng(1214);
  std::vector<uint32_t> ids;
  std::atomic<uint64_t> done[2];
  done[0] = done[1] = 0;
  uint64_t seq = 0;

  if (mode == "check") {
    Ref ref[kLayers];
    ref[0].open_(argv[3], int(m.layer_ids[0]));
    ref[1].open_(argv[4], int(m.layer_ids[1]));
    long recs = 0, bad = 0, prefetch = 0;
    uint8_t want[kRowBytes];
    for (int q = 0; q < requests; q += 4) {
      // four requests in flight at once (two positions ranges × two layers) — their shared rows join
      struct R {
        std::vector<uint32_t> ids;
        std::vector<uint8_t> out;
        Request r;
        std::atomic<uint64_t> d{0};
      };
      std::vector<std::unique_ptr<R>> rs;
      for (int k = 0; k < 2; k++) {
        const StreamRow& row = rows[rng() % rows.size()];
        const int n = int(row.ids.size()), len = std::min(n, 1 + int(rng() % 2048)), p0 = int(rng() % uint64_t(n - len + 1));
        std::vector<uint32_t> h(size_t(len) * kLayers * kCols);
        hash_rows(m, row.ids.data() + p0, nullptr, p0, len, h.data());
        for (int l = 0; l < kLayers; l++) {
          auto x = std::make_unique<R>();
          x->ids = h;
          const bool pf = rng() % 8 == 0;  // prefetch-only: rows into the cache, nothing written
          if (!pf) x->out.assign(seg_bytes(len, W), 0xAB);
          x->r = Request{l, x->ids.data(), len, pf ? nullptr : x->out.data(), &x->d, ++seq};
          prefetch += pf;
          rs.push_back(std::move(x));
        }
      }
      for (auto& x : rs) store.submit(x->r);
      for (auto& x : rs) {
        Store::wait(x->r);
        if (x->out.empty()) continue;
        for (int p = 0; p < x->r.n; p++)
          for (int j = 0; j < C; j++) {
            const int col = col_of(cfg.rank, j, W);
            const uint32_t row = x->ids[(size_t(p) * kLayers + size_t(x->r.layer)) * kCols + size_t(col)];
            ref[x->r.layer].row(row, want);
            recs++;
            if (std::memcmp(want, x->out.data() + (size_t(p) * C + size_t(j)) * kRowBytes, kRowBytes)) {
              if (bad < 5) std::fprintf(stderr, "  layer %d pos %d column %d row %u differs\n", x->r.layer, p, col, row);
              bad++;
            }
          }
      }
    }
    const StoreStats s = store.stats();
    std::printf("check rank %d of %d: %ld records compared, %ld differ (%ld prefetch-only requests); lookups %llu, hits "
                "%.1f%%, joined %llu, reads %llu, evictions %llu → %s\n",
                cfg.rank, W, recs, bad, prefetch, (unsigned long long)s.lookups,
                100.0 * double(s.hits) / double(std::max<uint64_t>(1, s.lookups)), (unsigned long long)s.joined,
                (unsigned long long)s.reads, (unsigned long long)s.evictions, bad ? "MISMATCH" : "all equal");
    return bad ? 1 : 0;
  }

  // ---- e2e ----
  std::vector<int32_t> tok;  // the stream's rows back to back
  for (auto& r : rows) tok.insert(tok.end(), r.ids.begin(), r.ids.end());
  const int64_t N = int64_t(tok.size());
  const int chunk = 8192;
  std::vector<uint8_t> seg[2];
  auto run = [&](int64_t p0, int n, double* t1, double* t14) {
    ids.resize(size_t(n) * kLayers * kCols);
    for (auto& s : seg) s.resize(seg_bytes(n, W));
    const auto t = Clock::now();
    hash_rows(m, tok.data() + p0, nullptr, p0, n, ids.data());
    Request r1{0, ids.data(), n, seg[0].data(), &done[0], ++seq}, r14{1, ids.data(), n, seg[1].data(), &done[1], ++seq};
    store.submit(r1);
    store.submit(r14);
    Store::wait(r1);
    *t1 = us_since(t);
    Store::wait(r14);
    *t14 = us_since(t);
  };
  // warm: prompt chunks over the first 60 % of the stream
  const int64_t warm_end = N * 6 / 10;
  double a, b;
  const auto tw = Clock::now();
  for (int64_t p = 0; p + chunk <= warm_end; p += chunk) run(p, chunk, &a, &b);
  const StoreStats s0 = store.stats();
  std::printf("warm-up: %lld positions in %.1f s · hits %.1f%%\n", (long long)warm_end, us_since(tw) / 1e6,
              100.0 * double(s0.hits) / double(std::max<uint64_t>(1, s0.lookups)));
  int64_t p = warm_end;
  for (int k : {1, 6}) {
    std::vector<double> l1, l14, rd;
    const StoreStats sa = store.stats();
    for (int i = 0; i < 300 && p + k < N; i++, p += k) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      const uint64_t r0 = store.stats().reads;
      run(p, k, &a, &b);
      l1.push_back(a), l14.push_back(b);
      if (store.stats().reads != r0) rd.push_back(b);
    }
    const StoreStats sb = store.stats();
    std::printf("decode %d position%s a step, 15 ms apart: layer 1 ready p50 %.0f / p99 %.0f / max %.0f µs · layer 14 "
                "p50 %.0f / p99 %.0f µs · steps that read %zu: p50 %.0f / p99 %.0f µs · hits %.1f%%\n",
                k, k > 1 ? "s" : "", pct(l1, .5), pct(l1, .99), pct(l1, 1), pct(l14, .5), pct(l14, .99), rd.size(),
                pct(rd, .5), pct(rd, .99),
                100.0 * double(sb.hits - sa.hits) / double(std::max<uint64_t>(1, sb.lookups - sa.lookups)));
  }
  for (int cold = 0; cold < 2; cold++) {
    if (cold) store.clear_cache();
    std::vector<double> t1, t14;
    const StoreStats sa = store.stats();
    for (int i = 0; i < 8 && p + chunk <= N; i++, p += chunk) {
      run(p, chunk, &a, &b);
      t1.push_back(a), t14.push_back(b);
    }
    const StoreStats sb = store.stats();
    const double reads = double(sb.reads - sa.reads) / double(std::max<size_t>(1, t1.size()));
    std::printf("prompt chunk of %d, %s cache: layer 1 rows %.1f ms (median), both layers %.1f ms (median, max %.1f) "
                "→ %.0f tok/s · %.0f reads a chunk · hits %.1f%%\n",
                chunk, cold ? "cold" : "warm", pct(t1, .5) / 1e3, pct(t14, .5) / 1e3, pct(t14, 1) / 1e3,
                chunk / (pct(t14, .5) / 1e6), reads,
                100.0 * double(sb.hits - sa.hits) / double(std::max<uint64_t>(1, sb.lookups - sa.lookups)));
  }
  return 0;
}
