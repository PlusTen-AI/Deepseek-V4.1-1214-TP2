// streams.h — the host tools' token streams (export_streams.py "EGS2", mask_cases.py "EGM1"): rows of token ids with
// the official hash ids [n][2][24] (EGS2: the prompt's length; EGM1: live flags).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

struct StreamRow {
  std::vector<int32_t> ids;
  int n_prompt = 0;            // positions of the prompt (the rest: the reply); EGM1: n
  std::vector<uint8_t> live;   // empty: all live
  std::vector<uint32_t> hash;  // [n][2][24]
};

inline std::vector<StreamRow> read_stream(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[4];
  int64_t rows = 0;
  if (std::fread(magic, 1, 4, f) != 4 || std::fread(&rows, 8, 1, f) != 1) throw std::runtime_error(path + ": header");
  const bool masks = std::memcmp(magic, "EGM1", 4) == 0;
  if (!masks && std::memcmp(magic, "EGS2", 4) != 0) throw std::runtime_error(path + ": not a stream file");
  std::vector<StreamRow> out(static_cast<size_t>(rows));
  for (auto& r : out) {
    int32_t n = 0;
    if (std::fread(&n, 4, 1, f) != 1 || n <= 0) throw std::runtime_error(path + ": row length");
    r.n_prompt = n;
    if (!masks && std::fread(&r.n_prompt, 4, 1, f) != 1) throw std::runtime_error(path + ": row prompt");
    r.ids.resize(size_t(n));
    r.hash.resize(size_t(n) * 48);
    bool ok = std::fread(r.ids.data(), 4, size_t(n), f) == size_t(n);
    if (masks) {
      r.live.resize(size_t(n));
      ok = ok && std::fread(r.live.data(), 1, size_t(n), f) == size_t(n);
    }
    ok = ok && std::fread(r.hash.data(), 4, size_t(n) * 48, f) == size_t(n) * 48;
    if (!ok) throw std::runtime_error(path + ": short file");
  }
  std::fclose(f);
  return out;
}
