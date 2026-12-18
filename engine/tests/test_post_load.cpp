// test_post_load.cpp — core/post_load.h on the host (no GPU, no CUDA toolkit needed):
//   c++ -std=c++17 -O2 -DPLUS_NS=plus -I engine/src engine/tests/test_post_load.cpp -o /tmp/tp && /tmp/tp
// The post-load check's arithmetic with DeepSeek-V4.1's numbers (serve.model.toml, 12-18): the step graphs' budget from
// the warm-up (24 graphs, 0.36 GiB: the logged 0.34–0.38) at caps 128 / 256 / below the warm-up's count / without graphs,
// and MemAvailable after the pool less (graphs + rank 0's 0.2 + dip 0.5) on A–B (7.80 / 7.87 measured with the Engram
// cache empty → 6.80 / 6.87 with it filled at load) and C–D (1.56 GiB less MemTotal) against the hard floor 2.
// Exit 0 = all passed.
#include "core/post_load.h"

#include <cmath>
#include <cstdio>

using namespace PLUS_NS;

static int bad = 0;
#define CHECK(c, ...)                                    \
  do {                                                   \
    if (!(c)) {                                          \
      if (bad++ < 20) {                                  \
        std::printf("FAIL %s:%d  ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__);                        \
        std::printf("\n");                               \
      }                                                  \
    }                                                    \
  } while (0)

static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

int main() {
  const double g128 = graph_budget_gib(true, 128, 24, 0.36), g256 = graph_budget_gib(true, 256, 24, 0.36);
  CHECK(near(g128, 104 * 0.015) && near(g256, 232 * 0.015), "budget 128 %.4f, 256 %.4f", g128, g256);
  CHECK(graph_budget_gib(true, 16, 24, 0.36) == 0.0, "cap below the warm-up's graphs: 0");
  CHECK(graph_budget_gib(false, 128, 24, 0.36) == 0.0 && graph_budget_gib(true, 128, 0, 0.0) == 0.0 &&
            graph_budget_gib(true, 128, 24, -0.1) == 0.0, "no graphs / no warm-up / a negative reading: 0");
  std::printf("graphs  cap 128: %.2f GiB · cap 256: %.2f GiB (24 warm-up graphs, 0.36 GiB)\n", g128, g256);
  struct Node {
    const char* name;
    double after_pool[2];
  } nodes[] = {{"A–B", {6.80, 6.87}}, {"C–D", {6.80 - 1.56, 6.87 - 1.56}}};
  for (const Node& n : nodes)
    for (int r = 0; r < 2; r++) {
      const PostLoad p = post_load(n.after_pool[r], {{"step graphs 24 → 128", g128},
                                                     {"rank 0 server", r == 0 ? 0.2 : 0.0}, {"dip", 0.5}});
      CHECK(p.left >= 2.0, "%s rank %d: %.2f below the hard floor", n.name, r, p.left);
      std::printf("start   %s rank%d · %.2f − (%s) = %.2f ≥ 2.0 · steady (graphs at the cap, no dip) %.2f ≥ 3.0\n",
                  n.name, r, n.after_pool[r], p.what.c_str(), p.left, p.left + 0.5);
      CHECK(p.left + 0.5 >= 3.0, "%s rank %d: steady %.2f below the admission floor", n.name, r, p.left + 0.5);
    }
  const PostLoad p256 = post_load(6.80 - 1.56, {{"g", g256}, {"r0", 0.2}, {"dip", 0.5}});
  CHECK(p256.left < 2.0, "C–D rank 0 at cap 256 should not pass: %.2f", p256.left);
  CHECK(post_load(5.0, {}).left == 5.0 && post_load(5.0, {}).what.empty(), "no takes");
  std::printf("refuses C–D rank0 at cap 256 (%.2f < 2.0)\n", p256.left);
  std::printf(bad ? "%d FAILED\n" : "all passed\n", bad);
  return bad ? 1 : 0;
}
