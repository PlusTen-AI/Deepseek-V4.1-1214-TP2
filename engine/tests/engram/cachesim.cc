// cachesim.cc — the row cache's hit rates on real token streams (the official hash ids of export_streams.py), per rank
// of the column split, by cache size: the store's own index (kernels/engram/cache.h, CLOCK, rows seen once leave
// first) fed the rank's cells in the store's order (position, layer 1 then 14, its columns). Host only:
//   cachesim [--world W] [--caps GiB,…] <stream>…   (streams in serving order; each is reported on its own too)
// A cap is the records' bytes (264 a row); the index adds ~17 B a slot.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "kernels/engram/cache.h"
#include "streams.h"

using namespace PLUS_NS::engram;

struct Count {
  uint64_t look = 0, hit = 0;
  double rate() const { return look ? 100.0 * double(hit) / double(look) : 0; }
};
struct Res {
  Count all, prompt, reply, layer[kLayers];
  std::vector<Count> per_stream;
};

int main(int argc, char** argv) {
  int W = 2;
  std::vector<double> caps = {0.25, 0.5, 1, 2, 4, 6, 8};
  std::vector<std::string> files;
  for (int a = 1; a < argc; a++) {
    const std::string s = argv[a];
    if (s == "--world" && a + 1 < argc) W = std::atoi(argv[++a]);
    else if (s == "--caps" && a + 1 < argc) {
      caps.clear();
      std::string v = argv[++a];
      for (size_t i = 0; i < v.size();) {
        size_t j = v.find(',', i);
        if (j == std::string::npos) j = v.size();
        caps.push_back(std::atof(v.substr(i, j - i).c_str()));
        i = j + 1;
      }
    } else files.push_back(s);
  }
  if (files.empty() || W < 1 || kHeads % W) {
    std::fprintf(stderr, "usage: cachesim [--world W] [--caps GiB,…] <stream>…\n");
    return 2;
  }
  std::vector<std::vector<StreamRow>> st;
  uint64_t tokens = 0, prompt = 0;
  for (auto& f : files) {
    st.push_back(read_stream(f));
    for (auto& r : st.back()) tokens += r.ids.size(), prompt += size_t(r.n_prompt);
  }
  std::printf("streams: %zu files, %llu tokens (%llu prompt, %llu reply), world %d: %d lookups a token a rank\n",
              files.size(), (unsigned long long)tokens, (unsigned long long)prompt,
              (unsigned long long)(tokens - prompt), W, kLayers * cols_of(W));
  // distinct rows a rank (the working set)
  for (int r = 0; r < W; r++) {
    std::unordered_set<uint64_t> seen;
    seen.reserve(size_t(tokens) * 8);
    for (auto& s : st)
      for (auto& row : s)
        for (size_t p = 0; p < row.ids.size(); p++)
          for (int l = 0; l < kLayers; l++)
            for (int j = 0; j < cols_of(W); j++)
              seen.insert((uint64_t(l) << 32) | row.hash[p * 48 + l * kCols + col_of(r, j, W)]);
    std::printf("rank %d: %zu distinct rows = %.2f GiB of records\n", r, seen.size(),
                double(seen.size()) * kRowBytes / double(1ull << 30));
  }
  std::vector<Res> res(caps.size() * size_t(W));
  std::vector<std::thread> th;
  for (size_t ci = 0; ci < caps.size(); ci++)
    for (int r = 0; r < W; r++)
      th.emplace_back([&, ci, r] {
        ClockIndex idx(size_t(caps[ci] * double(1ull << 30) / kRowBytes));
        Res& R = res[ci * size_t(W) + size_t(r)];
        R.per_stream.resize(st.size());
        bool ev;
        for (size_t si = 0; si < st.size(); si++)
          for (auto& row : st[si])
            for (size_t p = 0; p < row.ids.size(); p++)
              for (int l = 0; l < kLayers; l++)
                for (int j = 0; j < cols_of(W); j++) {
                  const uint64_t key = (uint64_t(l) << 32) | row.hash[p * 48 + l * kCols + col_of(r, j, W)];
                  const bool h = idx.find(key) != kNoSlot;
                  if (!h) idx.insert(key, &ev);
                  for (Count* k : {&R.all, int(p) < row.n_prompt ? &R.prompt : &R.reply, &R.layer[l], &R.per_stream[si]})
                    k->look++, k->hit += h;
                }
      });
  for (auto& t : th) t.join();
  std::printf("\n%-7s %-4s %7s %7s %7s %7s %7s", "GiB", "rank", "all", "prompt", "reply", "L1", "L14");
  for (size_t si = 0; si < st.size(); si++) std::printf("  file%zu", si);
  std::printf("   misses/token (all ranks' mean)\n");
  for (size_t ci = 0; ci < caps.size(); ci++) {
    double miss = 0;
    for (int r = 0; r < W; r++) {
      const Res& R = res[ci * size_t(W) + size_t(r)];
      std::printf("%-7.2f %-4d %6.1f%% %6.1f%% %6.1f%% %6.1f%% %6.1f%%", caps[ci], r, R.all.rate(), R.prompt.rate(),
                  R.reply.rate(), R.layer[0].rate(), R.layer[1].rate());
      for (auto& k : R.per_stream) std::printf(" %6.1f%%", k.rate());
      miss += double(R.all.look - R.all.hit) / double(tokens) / W;
      std::printf("\n");
    }
    std::printf("%-7s %-4s %50s %.2f\n", "", "", "", miss);
  }
  return 0;
}
