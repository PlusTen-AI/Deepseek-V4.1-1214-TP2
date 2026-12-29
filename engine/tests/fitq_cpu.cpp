// fitq_cpu.cpp — the FITQ 2.0 decode policy on the CPU (kernels/expert/fitq_codec.h, the functions the kernels call
// after their shuffles) for test_fitq_cpu.py (and test_fitqd.py's q of the codes fitq2.py lacks): stdin = int32 code
// (0x84 fq2, 0x85 fq2p5 … 0x8C fq6), int32 tiles, then tiles × W uint32 (0 tiles: stdout = the code's int32 W, float32 centre,
// int32 A8 wide); stdout per tile 768 bytes: q[256] in tile value order (tile_step), the A16 fragments (lane 0 … 31 ×
// n8 block 0 / 1 × the 4 q bytes of k rows 2t4, 2t4 + 1, 2t4 + 8, 2t4 + 9 of column g + 8·block: lane_words / lane_q /
// a16_merge with the partner lane), the A8 fragments (lane × block × the 4 q bytes of step lane / lane + 32).
// Build: c++ -std=c++17 -O2 -DPLUS_NS=fq -I engine/src
#include <cstdio>
#include <cstring>
#include <vector>

#include "kernels/expert/fitq_codec.h"

using namespace PLUS_NS::fitq;

template <int CODE>
void run(const uint32_t* t, uint8_t* o) {
  for (int s = 0; s < 64; ++s) {
    const uint32_t r = tile_step<CODE>(t, s);
    for (int v = 0; v < 4; ++v) o[4 * s + v] = uint8_t(r >> (8 * v));
  }
  auto two = [&](int lane, int st, uint32_t& q0, uint32_t& q1) {
    int cw[4], fw[4], off;
    lane_words<CODE>(st, cw, fw, off);
    const uint32_t c[4] = {t[cw[0]], t[cw[1]], t[cw[2]], t[cw[3]]}, f[4] = {t[fw[0]], t[fw[1]], t[fw[2]], t[fw[3]]};
    lane_q<CODE>(st, off, c, f, q0, q1);
  };
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t a0, a1, p0, p1;
    two(lane, a16_step(lane), a0, a1);
    two(lane ^ 1, a16_step(lane ^ 1), p0, p1);
    const uint32_t m[2] = {a16_merge(lane, a0, p0), a16_merge(lane, a1, p1)};
    uint32_t e0, e1;
    two(lane, lane, e0, e1);
    const uint32_t m8[2] = {e0, e1};
    for (int b = 0; b < 2; ++b)
      for (int v = 0; v < 4; ++v) {
        o[256 + 8 * lane + 4 * b + v] = uint8_t(m[b] >> (8 * v));
        o[512 + 8 * lane + 4 * b + v] = uint8_t(m8[b] >> (8 * v));
      }
  }
}

template <int CODE>
void all(const std::vector<uint32_t>& t, int n, std::vector<uint8_t>& o) {
  if (n == 0) {  // the code's constants instead: int32 W, float32 centre, int32 A8 wide (q ^ 0x80)
    const int32_t w = Code<CODE>::W, wide = Code<CODE>::kWide;
    const float c = Code<CODE>::C;
    o.resize(12);
    memcpy(o.data(), &w, 4), memcpy(o.data() + 4, &c, 4), memcpy(o.data() + 8, &wide, 4);
  }
  for (int i = 0; i < n; ++i) run<CODE>(t.data() + size_t(i) * Code<CODE>::W, o.data() + size_t(i) * 768);
}

int main() {
  int32_t code, n;
  if (fread(&code, 4, 1, stdin) != 1 || fread(&n, 4, 1, stdin) != 1) return 1;
  const int W = code == 0x84 ? 16 : code == 0x85 ? 20 : code == 0x86 ? 24 : code == 0x87 ? 28 : code == 0x88 ? 32 : code == 0x89 ? 36
              : code == 0x8A ? 40 : code == 0x8B ? 44 : code == 0x8C ? 48 : 0;
  if (!W) return 2;
  std::vector<uint32_t> t(size_t(n) * W);
  if (fread(t.data(), 4, t.size(), stdin) != t.size()) return 3;
  std::vector<uint8_t> o(size_t(n) * 768);
  switch (code) {
    case 0x84: all<0x84>(t, n, o); break;
    case 0x85: all<0x85>(t, n, o); break;
    case 0x86: all<0x86>(t, n, o); break;
    case 0x87: all<0x87>(t, n, o); break;
    case 0x88: all<0x88>(t, n, o); break;
    case 0x89: all<0x89>(t, n, o); break;
    case 0x8A: all<0x8A>(t, n, o); break;
    case 0x8B: all<0x8B>(t, n, o); break;
    default: all<0x8C>(t, n, o); break;
  }
  fwrite(o.data(), 1, o.size(), stdout);
  return 0;
}
