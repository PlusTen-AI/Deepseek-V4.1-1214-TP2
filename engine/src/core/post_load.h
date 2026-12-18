// post_load.h — the post-load check's arithmetic (core/mem.h post_load_check, after the KV pool; an engine with the server's
// hard floor, server.memory_hard_floor_gib). Host-only (no CUDA): tests/test_post_load.cpp.
//   graph_budget_gib  what a rank's step graphs may still take after start: (cap − the warm-up's graphs) × the warm-up's
//                     measured size of one (its graphs' MemAvailable ÷ their count); 0 without graphs or a warm-up
//   post_load         MemAvailable after the pool less what the rank still takes (by name) → what is left, and the
//                     takes in words for the [mem] line
#pragma once
#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace PLUS_NS {

inline double graph_budget_gib(bool graphs, long cap, long warm_graphs, double warm_gib) {
  if (!graphs || warm_graphs <= 0 || warm_gib <= 0) return 0.0;
  return double(std::max(0L, cap - warm_graphs)) * warm_gib / double(warm_graphs);
}

struct PostLoad {
  double left = 0;   // MemAvailable less the takes, GiB
  std::string what;  // "name a + name b + …" with two decimals each
};

inline PostLoad post_load(double avail_gib, const std::vector<std::pair<std::string, double>>& takes) {
  PostLoad p;
  double take = 0;
  for (const auto& t : takes) {
    char b[128];
    std::snprintf(b, sizeof b, "%s%s %.2f", p.what.empty() ? "" : " + ", t.first.c_str(), t.second);
    p.what += b, take += t.second;
  }
  p.left = avail_gib - take;
  return p;
}

}  // namespace PLUS_NS
