// iobench.cc — the node's random O_DIRECT read rate and latency through the row store's own I/O engines (kernels/engram
// io.h), no GPU: what Engram's prefill can read (reads/s at a queue depth) and what a decode step waits (one read after
// an idle gap: the SSD's power states). Linux, host only (tests/engram/build.sh).
//   iobench [--backend auto|uring|aio] [--bytes B] [--secs 5] [--depths 1,8,32,64,128,256] [--gaps] <file>…
// Reads land at random `bytes`-aligned offsets over all the files (weighted by size), each a `bytes` window; bytes
// defaults to the files' O_DIRECT alignment (statx; the store's window for a record that does not straddle it).
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "kernels/engram/cache.h"
#include "kernels/engram/io.h"

using namespace PLUS_NS::engram;
using Clock = std::chrono::steady_clock;

static double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }
static void wait1(IoEngine& io) {  // a read in flight that does not complete in 30 s: fail
  if (!io.wait_one(30000000000ull)) {
    std::fprintf(stderr, "no read completed in 30 s\n");
    std::exit(1);
  }
}
static double pct(std::vector<double>& v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(p * double(v.size())))];
}

int main(int argc, char** argv) {
  std::string backend = "auto";
  unsigned bytes = 0;
  double secs = 5;
  std::vector<int> depths = {1, 8, 32, 64, 128, 256};
  bool gaps = false;
  std::vector<std::string> files;
  for (int a = 1; a < argc; a++) {
    const std::string s = argv[a];
    if (s == "--backend" && a + 1 < argc) backend = argv[++a];
    else if (s == "--bytes" && a + 1 < argc) bytes = unsigned(std::atoi(argv[++a]));
    else if (s == "--secs" && a + 1 < argc) secs = std::atof(argv[++a]);
    else if (s == "--depths" && a + 1 < argc) {
      depths.clear();
      for (std::string v = argv[++a]; !v.empty();) {
        const size_t j = v.find(',');
        depths.push_back(std::atoi(v.substr(0, j).c_str()));
        v = j == std::string::npos ? "" : v.substr(j + 1);
      }
    } else if (s == "--gaps") gaps = true;
    else files.push_back(s);
  }
  if (files.empty()) {
    std::fprintf(stderr, "usage: iobench [--backend auto|uring|aio] [--bytes B] [--secs 5] [--depths …] [--gaps] <file>…\n");
    return 2;
  }
  std::vector<int> fds;
  std::vector<uint64_t> sizes;
  uint64_t total = 0;
  for (auto& f : files) {
    const int fd = open(f.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
      std::perror(f.c_str());
      return 1;
    }
    struct stat st;
    fstat(fd, &st);
    unsigned al = 4096;
#ifdef STATX_DIOALIGN
    struct statx sx;
    std::memset(&sx, 0, sizeof(sx));
    if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) &&
        sx.stx_dio_offset_align >= 512)
      al = sx.stx_dio_offset_align;
#endif
    if (!bytes) bytes = al;
    if (bytes < al) {
      std::fprintf(stderr, "%s: O_DIRECT needs %u-byte alignment\n", f.c_str(), al);
      return 1;
    }
    fds.push_back(fd);
    sizes.push_back(uint64_t(st.st_size));
    total += uint64_t(st.st_size);
  }
  const int maxd = *std::max_element(depths.begin(), depths.end());
  const size_t buf_bytes = size_t(maxd + 1) * bytes;
  uint8_t* buf = static_cast<uint8_t*>(big_alloc(buf_bytes));
  std::unique_ptr<IoEngine> io;
  if (backend != "aio") {
    try {
      io.reset(new Uring(unsigned(2 * maxd + 8), fds, buf, buf_bytes));
    } catch (const std::exception& e) {
      std::printf("io_uring: %s\n", e.what());
      if (backend == "uring") return 1;
    }
  }
  if (!io) io.reset(new Aio(unsigned(2 * maxd + 8), fds));
  std::printf("%zu files, %.1f GB, %u-byte reads, engine %s\n", files.size(), double(total) / 1e9, bytes, io->name());
  std::mt19937_64 rng(1214);
  auto pick = [&](int& file, uint64_t& off) {
    uint64_t x = rng() % (total - uint64_t(bytes) * files.size());
    for (size_t i = 0; i < sizes.size(); i++) {
      const uint64_t usable = sizes[i] - bytes;
      if (x < usable) {
        file = int(i), off = x & ~uint64_t(bytes - 1);
        return;
      }
      x -= usable;
    }
    file = 0, off = 0;
  };
  IoDone d[512];
  std::printf("%6s %10s %9s %9s %9s\n", "QD", "reads/s", "p50 µs", "p99 µs", "MB/s");
  for (int qd : depths) {
    std::vector<Clock::time_point> t0(static_cast<size_t>(qd));
    std::vector<double> lat;
    lat.reserve(4 << 20);
    auto issue = [&](int slot) {
      int f;
      uint64_t off;
      pick(f, off);
      if (!io->read(f, buf + size_t(slot) * bytes, bytes, off, uint64_t(slot))) {
        std::fprintf(stderr, "queue full\n");
        std::exit(1);
      }
      t0[size_t(slot)] = Clock::now();
    };
    for (int i = 0; i < qd; i++) issue(i);
    io->submit();
    const auto start = Clock::now();
    uint64_t n = 0;
    while (us_since(start) < secs * 1e6) {
      int k = io->reap(d, 512);
      if (!k) {
        wait1(*io);
        k = io->reap(d, 512);
      }
      for (int i = 0; i < k; i++) {
        if (d[i].res != int(bytes)) {
          std::fprintf(stderr, "read returned %d\n", d[i].res);
          return 1;
        }
        lat.push_back(us_since(t0[size_t(d[i].tag)]));
        issue(int(d[i].tag));
        n++;
      }
      io->submit();
    }
    const double el = us_since(start) / 1e6;
    for (int left = qd; left > 0;) {  // drain
      int k = io->reap(d, 512);
      if (!k) {
        wait1(*io);
        k = io->reap(d, 512);
      }
      left -= k;
    }
    std::printf("%6d %10.0f %9.0f %9.0f %9.0f\n", qd, double(n) / el, pct(lat, 0.5), pct(lat, 0.99),
                double(n) * bytes / el / 1e6);
  }
  if (gaps) {
    std::printf("\none read after an idle gap (QD 1, 40 reads each):\n%9s %9s %9s %9s\n", "gap ms", "p50 µs", "p90 µs",
                "max µs");
    for (double g : {0.1, 1.0, 5.0, 10.0, 15.0, 50.0, 120.0, 1000.0}) {
      std::vector<double> lat;
      for (int r = 0; r < 40; r++) {
        std::this_thread::sleep_for(std::chrono::microseconds(long(g * 1000)));
        int f;
        uint64_t off;
        pick(f, off);
        const auto t = Clock::now();
        io->read(f, buf, bytes, off, 0);
        io->submit();
        int k = 0;
        while (!(k = io->reap(d, 4))) wait1(*io);
        lat.push_back(us_since(t));
      }
      std::vector<double> c = lat;
      std::printf("%9.1f %9.0f %9.0f %9.0f\n", g, pct(c, 0.5), pct(c, 0.9), pct(c, 1.0));
    }
  }
  io.reset();
  big_free(buf, buf_bytes);
  for (int fd : fds) close(fd);
  return 0;
}
