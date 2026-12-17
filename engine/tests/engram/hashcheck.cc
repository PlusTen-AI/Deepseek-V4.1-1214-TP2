// hashcheck.cc — kernels/engram hash_rows against the official engram.py's ids (export_streams.py / mask_cases.py
// streams): every row whole, in random chunks (the history read through t[−3 … −1]) and one position at a time; dead
// positions (EGM1) must give kDead. Host only (Mac or node): tests/engram/build.sh, then
//   hashcheck <engram_map.bin> <stream>…   → one line a stream, exit 1 on any mismatch
#include <chrono>
#include <cstdio>
#include <random>

#include "kernels/engram/engram_host.h"
#include "streams.h"

using namespace PLUS_NS::engram;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: hashcheck <engram_map.bin> <stream>…\n");
    return 2;
  }
  const HashMap m = HashMap::load(argv[1]);
  std::mt19937_64 rng(1214);
  long bad = 0;
  for (int a = 2; a < argc; a++) {
    const auto rows = read_stream(argv[a]);
    long pos = 0, ids = 0, wrong = 0, dead = 0;
    double ns = 0;
    std::vector<uint32_t> out;
    for (size_t ri = 0; ri < rows.size(); ri++) {
      const StreamRow& r = rows[ri];
      const int n = int(r.ids.size());
      const uint8_t* live = r.live.empty() ? nullptr : r.live.data();
      out.assign(size_t(n) * 48, 0);
      auto cmp = [&](int p0, int k) {  // positions p0 … p0 + k − 1 of out
        for (int p = p0; p < p0 + k; p++) {
          const bool d = live && !live[p];
          dead += d && p0 == 0 && k == n;
          for (int c = 0; c < 48; c++) {
            const uint32_t want = d ? kDead : r.hash[size_t(p) * 48 + c];
            if (out[size_t(p) * 48 + c] != want) {
              if (wrong < 5)
                std::fprintf(stderr, "  row %zu pos %d col %d: %u, want %u\n", ri, p, c, out[size_t(p) * 48 + c], want);
              wrong++;
            }
          }
        }
      };
      // 1. whole
      const auto t0 = std::chrono::steady_clock::now();
      hash_rows(m, r.ids.data(), live, 0, n, out.data());
      ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
      cmp(0, n);
      pos += n;
      ids += long(n) * 48;
      // 2. random chunks
      std::fill(out.begin(), out.end(), 0u);
      for (int p = 0; p < n;) {
        const int k = std::min<int>(n - p, 1 + int(rng() % 600));
        hash_rows(m, r.ids.data() + p, live ? live + p : nullptr, p, k, out.data() + size_t(p) * 48);
        p += k;
      }
      cmp(0, n);
      // 3. one position at a time (the first 32 rows; else a sample)
      for (int p = 0; p < n; p += (ri < 32 ? 1 : 97)) {
        hash_rows(m, r.ids.data() + p, live ? live + p : nullptr, p, 1, out.data() + size_t(p) * 48);
        cmp(p, 1);
      }
    }
    std::printf("%s: %zu rows, %ld positions (%ld dead), %ld ids × 3 ways: %s (%ld wrong); %.0f ns a position\n", argv[a],
                rows.size(), pos, dead, ids, wrong ? "MISMATCH" : "all equal", wrong, ns / double(pos));
    bad += wrong;
  }
  return bad ? 1 : 0;
}
