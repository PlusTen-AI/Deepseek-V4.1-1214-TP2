// packcheck.cc — the host side of pack_math.h as a C library for packcheck.py (ctypes): records [n][264] (256 e4m3 +
// 8 ue8m0) → the wkv activation q [n][256] e4m3 + qs [n][8] ue8m0, the code engram_pack's kernel runs.
//   c++ -std=c++17 -O2 -shared -fPIC -I engine/src packcheck.cc -o libpackcheck.{so,dylib}
#include <cstdint>

#include "kernels/engram/pack_math.h"

extern "C" void pack_rows(const uint8_t* rec, int n, uint8_t* q, uint8_t* qs) {
  for (int r = 0; r < n; r++)
    for (int b = 0; b < 8; b++)
      qs[r * 8 + b] = PLUS_NS::engram::pack_block(rec + size_t(r) * 264 + b * 32, rec[size_t(r) * 264 + 256 + b],
                                                   q + size_t(r) * 256 + b * 32);
}
