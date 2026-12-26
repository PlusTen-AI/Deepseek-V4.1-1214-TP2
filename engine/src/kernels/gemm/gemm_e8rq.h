// gemm_e8rq.h — host, the format GEMM library's load-time UE8M0 re-rounding of an FP8 block 128 × 128 weight whose
// block scales are not powers of two (bf16 / fp32), as the official DeepGEMM path loads it — vLLM c5b74da
// layers/quantization/utils/fp8_utils.py:1142 requant_weight_ue8m0_inplace (dequant_block_fp8 :1629, then
// vllm/utils/deep_gemm.py:1162 per_block_cast_to_fp8 with use_ue8m0 = True; on by default: VLLM_USE_DEEP_GEMM_E8M0):
//   v      = fl(e4m3(w) · s)                       fp32 (dequant_block_fp8: weight.to(f32) * scale.to(f32))
//   amax   = max |v| over the block, at least 1e-4 (exact; a partial block is padded with zeros)
//   sf     = 2^ceil(log2(amax / 448))              amax / 448 an IEEE division; the ceil from the bits (exact)
//   q      = e4m3_rne(v · 2^-e)                    (v · (1 / sf): exact, |·| ≤ 448), torch's fp8 conversion
// → q e4m3 [n, k] and sf fp32 [cdiv(n, 128), k / 128] (powers of two) — kGemmFp8e8's bytes (gemm_upload's
// kGemmFp8e8Rq, gemm.h). MODEL: Hy4.1-flash's attention q_b / linear_gate / o_proj (compressed-tensors FP8 block, bf16
// scales; design table ③).
// Rounding notes: torch takes ceil(torch.log2(sf)) in fp32; the bits give the exact ceil. They differ only when sf is
// within ~2 ulp above a power of two (log2 rounds to the integer there): never for a block whose largest code is 448
// (sf = the block's bf16 scale exactly — a power of two, or ≥ 2^-7 above one); possible, and not seen, otherwise.
// Header only (no CUDA): the unit test (tests/test_int4lib.py) compares it with vLLM's functions in torch, bitwise.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace PLUS_NS::gk::e8rq {

// fp32 (|x| ≤ 448 or NaN) → e4m3fn, round to nearest even (c10 fp8e4m3fn_from_fp32_value): subnormals k · 2^-9, k 8 =
// the first normal 2^-6 (code 8); normals (e + 7) << 3 | rint(m · 8)
inline uint8_t e4m3_rne(float x) {
  if (x != x) return 0x7F;
  const uint8_t sg = std::signbit(x) ? 0x80 : 0;
  const float a = std::fabs(x);
  if (a < 0.015625f) return uint8_t(sg | int(std::nearbyint(a * 512.f)));
  int ex;
  const float f = std::frexp(a, &ex);  // a = f · 2^ex, f in [0.5, 1)
  int e = ex - 1, mt = int(std::nearbyint((f * 2.f - 1.f) * 8.f));
  if (mt == 8) e++, mt = 0;
  return uint8_t(sg | ((e + 7) << 3) | mt);
}
inline float e4m3_f(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return std::nanf("");
  const float v = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(float(8 + m), e - 10);
  return s ? -v : v;
}
// w e4m3 [n, k] row-major (k % 128 == 0), s fp32 [cdiv(n, 128), k / 128] → q e4m3 [n, k] (may be w), so fp32 (may be s)
inline void requant(const uint8_t* w, const float* s, int n, int k, uint8_t* q, float* so) {
  const int NB = (n + 127) / 128, KB = k / 128;
  auto block = [&](int bn, int bk) {
    const float sc = s[size_t(bn) * KB + bk];
    const int r1 = std::min(n, 128 * bn + 128);
    float amax = 0.f;
    for (int r = 128 * bn; r < r1; r++)
      for (int c = 128 * bk; c < 128 * bk + 128; c++) amax = std::max(amax, std::fabs(e4m3_f(w[size_t(r) * k + c]) * sc));
    amax = std::max(amax, 1e-4f);
    const float v = amax / 448.f;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    const int e = int((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0);  // ceil(log2 v), v a normal float (≥ 2.2e-7)
    const float inv = std::ldexp(1.f, -e), sf = std::ldexp(1.f, e);
    for (int r = 128 * bn; r < r1; r++)
      for (int c = 128 * bk; c < 128 * bk + 128; c++) {
        const size_t i = size_t(r) * k + c;
        q[i] = e4m3_rne(e4m3_f(w[i]) * sc * inv);
      }
    so[size_t(bn) * KB + bk] = sf;
  };
  const int nt = std::max(1, std::min<int>(int(std::thread::hardware_concurrency()), NB));
  std::vector<std::thread> th;
  for (int i = 0; i < nt; i++)
    th.emplace_back([&, i] {
      for (int bn = i; bn < NB; bn += nt)
        for (int bk = 0; bk < KB; bk++) block(bn, bk);
    });
  for (auto& x : th) x.join();
}

}  // namespace PLUS_NS::gk::e8rq
