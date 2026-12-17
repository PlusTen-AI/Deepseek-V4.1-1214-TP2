// hash.cu — host code (no CUDA): engram_map.bin, the n-gram hash (engram_host.h) and the safetensors lookup.
// The hash is a port of the official inference/engram.py NgramHashState (DeepSeek, MIT), after Pico's
// engine/engram/hash.cpp (MIT, Copyright (c) 2026 Andy Shu).
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels/engram/engram_host.h"

namespace PLUS_NS {
namespace engram {

namespace {

constexpr char kMagic[8] = {'D', 'S', 'V', '4', 'E', 'G', 'M', '1'};

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("engram: " + what); }

bool is_prime(int64_t n) {
  if (n < 2) return false;
  for (int64_t d = 2; d * d <= n; d++)
    if (n % d == 0) return false;
  return true;
}

}  // namespace

// engram_map.bin (tools/engram_map.py): magic "DSV4EGM1"; int64 version 1, n_tokens, vocab, pad, bucket_start, layers 2,
// max n-gram 4, heads 8; int64 layer_ids [2], num_embeddings [2], mult [2][4], prime [2][24], offset [2][24]; int32
// token_map [n_tokens].
HashMap HashMap::load(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) fail("cannot open " + path);
  HashMap m;
  char magic[8];
  int64_t h[8];
  bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, kMagic, 8) == 0 && std::fread(h, 8, 8, f) == 8;
  if (!ok) {
    std::fclose(f);
    fail(path + ": not an engram map");
  }
  if (h[0] != 1 || h[5] != kLayers || h[6] != kMaxNgram || h[7] != kHeads) {
    std::fclose(f);
    fail(path + ": version / layout not supported");
  }
  m.n_tokens = h[1], m.vocab = h[2], m.pad = h[3], m.bucket_start = h[4];
  ok = std::fread(m.layer_ids, 8, kLayers, f) == kLayers && std::fread(m.num_embeddings, 8, kLayers, f) == kLayers &&
       std::fread(m.mult, 8, kLayers * kMaxNgram, f) == size_t(kLayers * kMaxNgram) &&
       std::fread(m.prime, 8, kLayers * kCols, f) == size_t(kLayers * kCols) &&
       std::fread(m.offset, 8, kLayers * kCols, f) == size_t(kLayers * kCols);
  if (ok && (m.n_tokens <= 0 || m.n_tokens > (int64_t(1) << 24))) ok = false;
  if (ok) {
    m.token_map.resize(size_t(m.n_tokens));
    ok = std::fread(m.token_map.data(), 4, size_t(m.n_tokens), f) == size_t(m.n_tokens);
  }
  std::fclose(f);
  if (!ok) fail(path + ": short file");
  // the primes: the next unused primes above bucket_start − 1, layer by layer, n-gram size by n-gram size, head by
  // head (engram.py EngramLayout.from_args); the offsets their running sum within a layer
  int64_t p = m.bucket_start - 1;
  for (int l = 0; l < kLayers; l++) {
    int64_t sum = 0;
    for (int c = 0; c < kCols; c++) {
      do p++;
      while (!is_prime(p));
      if (m.prime[l][c] != p) fail(path + ": prime of layer " + std::to_string(l) + " column " + std::to_string(c));
      if (m.offset[l][c] != sum) fail(path + ": offset of layer " + std::to_string(l) + " column " + std::to_string(c));
      sum += p;
    }
    if (sum != m.num_embeddings[l]) fail(path + ": the buckets of layer " + std::to_string(l) + " do not sum to its rows");
  }
  // compute_hash_multipliers: odd, below (INT64_MAX / vocab) / 2 · 2 + 1 — token · mult never overflows
  for (int l = 0; l < kLayers; l++)
    for (int s = 0; s < kMaxNgram; s++)
      if (m.mult[l][s] <= 0 || (m.mult[l][s] & 1) == 0 || m.mult[l][s] > INT64_MAX / m.vocab)
        fail(path + ": bad multiplier");
  for (int32_t v : m.token_map)
    if (v < 0 || v >= m.vocab) fail(path + ": token map entry out of range");
  if (m.pad < 0 || m.pad >= m.vocab) fail(path + ": bad pad id");
  return m;
}

void hash_rows(const HashMap& m, const int32_t* t, const uint8_t* live, int64_t pos0, int n, uint32_t* out) {
  for (int i = 0; i < n; i++) {
    const int64_t pos = pos0 + i;
    uint32_t* o = out + size_t(i) * kLayers * kCols;
    const int32_t own = t[i];
    if ((live && !live[i]) || own < 0 || own >= m.n_tokens) {  // dead: no row, the gate shut
      for (int k = 0; k < kLayers * kCols; k++) o[k] = kDead;
      continue;
    }
    // t_s: the token s places back, or pad once the look-back is blocked (sequence start, a dead position) — and it
    // stays blocked further back (engram.py: blocked |= …)
    int64_t c[kMaxNgram];
    bool blocked = false;
    for (int s = 0; s < kMaxNgram; s++) {
      if (!blocked) {
        if (pos < s) blocked = true;
        else {
          const int32_t id = t[i - s];
          if ((live && !live[i - s]) || id < 0 || id >= m.n_tokens) blocked = true;
          else c[s] = m.token_map[size_t(id)];
        }
      }
      if (blocked) c[s] = m.pad;
    }
    for (int l = 0; l < kLayers; l++) {
      // XOR the products one look-back at a time: after step k the value hashes the (k + 1)-gram (all non-negative,
      // so torch's floor modulo is the plain remainder)
      uint64_t rolling = uint64_t(c[0] * m.mult[l][0]);
      for (int k = 1; k < kMaxNgram; k++) {
        rolling ^= uint64_t(c[k] * m.mult[l][k]);
        for (int hd = 0; hd < kHeads; hd++) {
          const int col = (k - 1) * kHeads + hd;
          o[l * kCols + col] = uint32_t(rolling % uint64_t(m.prime[l][col]) + uint64_t(m.offset[l][col]));
        }
      }
    }
  }
}

// ---- safetensors ---------------------------------------------------------------------------------------------------
StTensor st_find(const std::string& file, const std::string& name) {
  FILE* f = std::fopen(file.c_str(), "rb");
  if (!f) fail("cannot open " + file);
  uint64_t hl = 0;
  std::string hdr;
  bool ok = std::fread(&hl, 8, 1, f) == 1 && hl > 0 && hl < (uint64_t(1) << 30);
  if (ok) {
    hdr.resize(size_t(hl));
    ok = std::fread(&hdr[0], 1, size_t(hl), f) == size_t(hl);
  }
  std::fclose(f);
  if (!ok) fail(file + ": bad safetensors header");
  const std::string key = "\"" + name + "\"";
  const size_t k = hdr.find(key);
  if (k == std::string::npos) fail(file + ": no tensor " + name);
  const size_t b = hdr.find('{', k), e = hdr.find('}', k);
  if (b == std::string::npos || e == std::string::npos || e < b) fail(file + ": " + name + ": bad entry");
  const std::string obj = hdr.substr(b, e - b + 1);
  StTensor t;
  auto field = [&](const char* f) {
    const size_t i = obj.find(std::string("\"") + f + "\"");
    if (i == std::string::npos) fail(file + ": " + name + ": no " + f);
    return obj.substr(obj.find(':', i) + 1);
  };
  {
    const std::string s = field("dtype");
    const size_t q0 = s.find('"'), q1 = s.find('"', q0 + 1);
    t.dtype = s.substr(q0 + 1, q1 - q0 - 1);
  }
  auto nums = [&](const std::string& s) {
    std::vector<int64_t> v;
    const size_t a = s.find('['), z = s.find(']');
    std::string in = s.substr(a + 1, z - a - 1);
    size_t i = 0;
    while (i < in.size()) {
      while (i < in.size() && (in[i] == ' ' || in[i] == ',')) i++;
      if (i >= in.size()) break;
      size_t used = 0;
      v.push_back(std::stoll(in.substr(i), &used));
      i += used;
    }
    return v;
  };
  t.shape = nums(field("shape"));
  const std::vector<int64_t> off = nums(field("data_offsets"));
  if (off.size() != 2 || off[1] < off[0]) fail(file + ": " + name + ": bad data_offsets");
  t.offset = 8 + hl + uint64_t(off[0]);
  t.bytes = uint64_t(off[1] - off[0]);
  return t;
}

}  // namespace engram
}  // namespace PLUS_NS
