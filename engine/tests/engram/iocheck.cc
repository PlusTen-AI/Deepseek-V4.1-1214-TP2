// iocheck.cc — the row store's I/O engines (kernels/engram io.h) on a small temporary file, no GPU, no checkpoint.
// Linux, host only. What it covers:
//   uring partial: four READ_FIXED reads in one submit, the second pointing outside the registered buffer — the kernel
//       fails that one at prep and stops the submission there (r < n; on a kernel that checks the buffer at issue
//       instead, nothing is left over and the line says so). Passes when every read completes (3 data == pread, the
//       bad one < 0) and nothing stays unsent — the reads after the bad one went with a later enter.
//   uring / aio deadline: wait_one with nothing in flight returns false after its timeout (not an endless wait).
//   aio: three reads complete with the file's bytes.
// Not covered here (no fault injection): an EAGAIN / EBUSY from io_uring_enter or io_submit — the same code path as
// the partial submission (the rest stays queued, unsent() > 0, the next submit / wait_one hands it).
// Usage: iocheck [dir] (default /tmp) — io_uring needs a container whose seccomp profile allows it; else that part
// prints "skipped".
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "kernels/engram/engram_host.h"
#include "kernels/engram/io.h"

using namespace PLUS_NS::engram;
using Clock = std::chrono::steady_clock;

static int fails = 0;
static void check(bool ok, const std::string& what) {
  std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) fails++;
}

static constexpr unsigned kLen = 512;

// collects n completions (tags < n) with a 5 s bound a wait; false when one did not come
static bool collect(IoEngine& io, int n, std::vector<int>& res) {
  res.assign(size_t(n), 1);
  IoDone d[16];
  for (int got = 0; got < n;) {
    int k = io.reap(d, 16);
    if (!k) {
      if (!io.wait_one(5000000000ull)) return false;
      continue;
    }
    for (int i = 0; i < k; i++) res[size_t(d[i].tag)] = d[i].res, got++;
  }
  return true;
}

static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "/tmp";
  const std::string path = dir + "/iocheck." + std::to_string(getpid());
  std::vector<uint8_t> data(16 * kLen);
  for (size_t i = 0; i < data.size(); i++) data[i] = uint8_t(i * 131 + 7);
  {
    const int w = open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (w < 0 || write(w, data.data(), data.size()) != ssize_t(data.size())) {
      std::perror(path.c_str());
      return 1;
    }
    close(w);
  }
  const int fd = open(path.c_str(), O_RDONLY);
  unlink(path.c_str());
  if (fd < 0) {
    std::perror(path.c_str());
    return 1;
  }
  const std::vector<int> fds{fd};
  const size_t buf_bytes = 4 * kLen;
  auto* buf = static_cast<uint8_t*>(aligned_alloc(4096, 8192));
  std::memset(buf, 0, 8192);
  const uint64_t off[4] = {0, kLen, 5 * kLen, 9 * kLen};

  std::printf("io_uring\n");
  std::unique_ptr<Uring> u;
  try {
    u.reset(new Uring(16, fds, buf, buf_bytes));
  } catch (const std::exception& e) {
    std::printf("  skipped (%s)\n", e.what());
  }
  if (u) {
    for (int i = 0; i < 4; i++) {
      uint8_t* b = i == 1 ? buf + buf_bytes : buf + size_t(i) * kLen;  // read 1: outside the registered buffer
      if (!u->read(0, b, kLen, off[i], uint64_t(i))) check(false, "queue full");
    }
    u->submit();
    const unsigned left = u->unsent();
    std::printf("  after the first submit: %u of 4 not taken by the kernel (%s)\n", left,
                left ? "a partial submission — the case under test" : "this kernel took all four; no partial case");
    std::vector<int> res;
    const bool all = collect(*u, 4, res);
    check(all, "every read completed (none stranded in the ring)");
    check(u->unsent() == 0, "nothing left unsent");
    if (all) {
      check(res[1] < 0, "the read outside the buffer failed (" + std::to_string(res[1]) + ")");
      bool same = true;
      for (int i : {0, 2, 3}) same &= res[size_t(i)] == int(kLen) && !std::memcmp(buf + size_t(i) * kLen, &data[off[i]], kLen);
      check(same, "reads 0, 2, 3 == the file's bytes");
    }
    const auto t = Clock::now();
    const bool w = u->wait_one(200000000ull);
    const double ms = ms_since(t);
    char m[96];
    std::snprintf(m, sizeof m, "wait_one with nothing in flight: false after %.0f ms (timeout 200)", ms);
    check(!w && ms >= 190 && ms < 2000, m);
    u.reset();
  }

  std::printf("aio\n");
  {
    std::memset(buf, 0, 8192);
    Aio a(16, fds);
    for (int i = 0; i < 3; i++)
      if (!a.read(0, buf + size_t(i) * kLen, kLen, off[i + 1], uint64_t(i))) check(false, "queue full");
    a.submit();
    std::vector<int> res;
    const bool all = collect(a, 3, res);
    check(all && a.unsent() == 0, "three reads completed, nothing left unsent");
    bool same = all;
    for (int i = 0; all && i < 3; i++)
      same &= res[size_t(i)] == int(kLen) && !std::memcmp(buf + size_t(i) * kLen, &data[off[i + 1]], kLen);
    check(same, "== the file's bytes");
    const auto t = Clock::now();
    const bool w = a.wait_one(200000000ull);
    const double ms = ms_since(t);
    char m[96];
    std::snprintf(m, sizeof m, "wait_one with nothing in flight: false after %.0f ms (timeout 200)", ms);
    check(!w && ms >= 190 && ms < 2000, m);
  }
  close(fd);
  std::free(buf);
  std::printf(fails ? "iocheck: %d FAILED\n" : "iocheck: all ok\n", fails);
  return fails ? 1 : 0;
}
