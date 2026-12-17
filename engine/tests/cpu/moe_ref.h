// moe_ref.h — CPU reference of kernels/moe (moe.h), header only, plain C++17 (no CUDA, no torch): the Mac self-test
// (tests/cpu/test_moe_ref.cpp) and the GPU test's binding (tests/bind/moe.cpp ref_*) use the same functions.
// Compile with -ffp-contract=off (every product / sum rounds where written; fmaf only where the kernels use fmaf).
//
// What is exact here (the kernels must give the same bits):
//   - wprime(): an EXL3 trellis (mul1 codebook, K = k2 / 2 for k2 5 … 8: 2.5 / 3 / 3.5 / 4) → W' (fp16 values)
//   - rotate128(): fp16(H128(x · suh) · kHad) (ascending-stride butterflies, fp32)
//   - router_logits(): the fixed fmaf chain + xor tree of moe.h (halves of the hidden, 256-wide steps)
//   - route(): top-K by order-preserving keys (ties → the lower id), Σ in slot order, w = (s / (Σ + 1e-20)) · 1.5
//     — exact given the logits up to expf / log1pf / sqrtf (the CPU's libm vs CUDA's: last-ulp differences possible)
//   - up_epilogue() (up to expf in silu), dn_epilogue(), combine(): given the MMA sums
// Not exact: the GEMM (the tensor cores' sum order) — gemm() sums in double (a tolerance reference).
// EXL3 after ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp): quant/codebook.cuh mul1, quant/exl3_dq.cuh, quant/frac.cu
// (half-integer rates), modules/quant/exl3_lib/quantize.py tensor_core_perm — the same rules as fmt_exl3.cuh.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace moeref {

// ---- number formats -------------------------------------------------------------------------------------------------
inline uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
inline float bitsf(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float h2f(uint16_t h) {  // fp16 bits → value (exact)
  const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0) v = std::ldexp(float(m), -24);
  else if (e == 31) v = m ? NAN : INFINITY;
  else v = std::ldexp(float(1024 + m), e - 25);
  return s ? -v : v;
}
inline uint16_t f2h(float f) {  // round to nearest even (as __float2half_rn)
  uint32_t x = fbits(f);
  const uint16_t sign = uint16_t((x >> 16) & 0x8000u);
  x &= 0x7fffffffu;
  if (x >= 0x7f800000u) return uint16_t(sign | (x > 0x7f800000u ? 0x7e00u : 0x7c00u));
  if (x >= 0x477ff000u) return uint16_t(sign | 0x7c00u);  // ≥ 65520 → inf
  if (x < 0x38800000u) {                                     // below 2^-14: a multiple of 2^-24 (subnormal / zero)
    const double q = std::nearbyint(double(bitsf(x)) * 16777216.0);  // exact scaling, round half even
    return uint16_t(sign | uint16_t(q));
  }
  const uint32_t e = (x >> 23) - 112, m = x & 0x7fffffu;
  uint32_t h = (e << 10) | (m >> 13);
  const uint32_t rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h += 1;
  return uint16_t(sign | h);
}
inline float f16r(float f) { return h2f(f2h(f)); }
inline float bf2f(uint16_t b) { return bitsf(uint32_t(b) << 16); }
inline uint16_t f2bf(float f) {  // round to nearest even (as __float2bfloat16_rn)
  const uint32_t x = fbits(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
  return uint16_t((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}
inline float bf16r(float f) { return bf2f(f2bf(f)); }
// order-preserving key of a float (moe_common okey)
inline uint32_t okey(float v) {
  const uint32_t b = fbits(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ---- EXL3 (mul1) ----------------------------------------------------------------------------------------------------
constexpr float kHad = 0.088388347648f;  // 1/√128 as the kernels write it

// fp16 value of a 16-bit trellis state: h = 1024 + bytesum(s · 0x83DCD12D) (fp16 0x6400 + sum), v = fp16(h · k_inv +
// k_bias) with one rounding (__hfma; the exact value fits in fp32: h ≤ 2044, k_inv / k_bias fp16)
inline float mul1_value(uint32_t state) {
  const uint32_t x = (state & 0xffffu) * 0x83DCD12Du;
  const uint32_t bs = (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
  const double h = h2f(uint16_t(0x6400u + bs));
  const double v = h * double(h2f(0x1eee)) + double(h2f(0xc931));
  return f16r(float(v));  // float(v) exact (≤ 22 significant bits), then the one rounding to fp16
}
// state of ring position p of one tile (16·K int16 = 4·k2 uint32, little-endian pairs, MSB-first bit stream of 128·k2
// bits): the 16 bits ending at bit ⌊(p + 1)·k2 / 2⌋ (integer K: (p + 1)·K; half-integer: positions alternate KA / KA + 1
// new bits, even positions KA), mod the ring
inline uint32_t tile_state(const uint16_t* t16, int k2, int p) {
  const int nb = 128 * k2, nw = 4 * k2;
  const int end = ((p + 1) * k2) / 2;
  const int b0 = ((end - 16) % nb + nb) % nb;
  auto word = [&](int i) { return uint64_t(t16[2 * i]) | (uint64_t(t16[2 * i + 1]) << 16); };
  const int i0 = b0 / 32, off = b0 % 32;
  const uint64_t cat = (word(i0) << 32) | word((i0 + 1) % nw);
  return uint32_t(cat >> (48 - off)) & 0xffffu;
}
// the same, slowly: walk the bit stream position by position (the definition, for the self-test)
inline uint32_t tile_state_slow(const uint16_t* t16, int k2, int p) {
  const int nb = 128 * k2, ka = k2 / 2;
  int end = 0;
  for (int q = 0; q <= p; ++q) end += (k2 & 1) ? (q & 1 ? ka + 1 : ka) : ka;
  uint32_t s = 0;
  for (int b = end - 16; b < end; ++b) {
    const int bb = ((b % nb) + nb) % nb, w = bb / 32, bit = 31 - bb % 32;
    const uint32_t u = uint32_t(t16[2 * w]) | (uint32_t(t16[2 * w + 1]) << 16);
    s = (s << 1) | ((u >> bit) & 1u);
  }
  return s;
}
// ring position p → (row, column) of the 16×16 tile (tensor_core_perm)
inline void perm_rc(int p, int& r, int& c) {
  const int t = p >> 3, j = p & 7, r0 = (t & 3) * 2;
  static const int dr[4] = {0, 1, 8, 9};
  r = r0 + dr[j & 3];
  c = (t >> 2) + ((j & 4) ? 8 : 0);
}
// trellis int16 [Kt][Nt][8·k2] → W' [16 Kt][16 Nt] (fp16 values as float), row = input k, column = output n
inline void wprime(const int16_t* tr, int Kt, int Nt, int k2, float* out) {
  std::vector<float> lut(65536);
  for (uint32_t s = 0; s < 65536; ++s) lut[s] = mul1_value(s);
  const int tw = 8 * k2, ld = 16 * Nt;
  for (int kt = 0; kt < Kt; ++kt)
    for (int nt = 0; nt < Nt; ++nt) {
      const uint16_t* t16 = reinterpret_cast<const uint16_t*>(tr) + (size_t(kt) * Nt + nt) * tw;
      for (int p = 0; p < 256; ++p) {
        int r, c;
        perm_rc(p, r, c);
        out[size_t(16 * kt + r) * ld + 16 * nt + c] = lut[tile_state(t16, k2, p)];
      }
    }
}

// unnormalized Walsh–Hadamard of 128 fp32 values in place: strides 1, 2, 4 … 64, pair (lo, hi) → (lo + hi, lo − hi)
inline void fwht128(float* v) {
  for (int s = 1; s < 128; s <<= 1)
    for (int i = 0; i < 128; ++i)
      if (!(i & s)) {
        const float lo = v[i], hi = v[i + s];
        v[i] = lo + hi;
        v[i + s] = lo - hi;
      }
}
// fp16(H128(x · suh) · kHad) of n values (n a multiple of 128; x, suh as float values)
inline void rotate128(const float* x, const float* suh, int n, float* out) {
  float v[128];
  for (int b = 0; b < n; b += 128) {
    for (int i = 0; i < 128; ++i) v[i] = x[b + i] * suh[b + i];
    fwht128(v);
    for (int i = 0; i < 128; ++i) out[b + i] = f16r(v[i] * kHad);
  }
}
// a [m][k] · b [k][n] summed in double, rounded to fp32 (the tolerance reference of the MMA chains)
inline void gemm(const float* a, const float* b, int m, int k, int n, float* c) {
  std::vector<double> acc(static_cast<size_t>(n));
  for (int i = 0; i < m; ++i) {
    std::fill(acc.begin(), acc.end(), 0.0);
    for (int q = 0; q < k; ++q) {
      const double av = a[size_t(i) * k + q];
      if (av == 0.0) continue;
      const float* br = b + size_t(q) * n;
      for (int j = 0; j < n; ++j) acc[size_t(j)] += av * double(br[j]);
    }
    for (int j = 0; j < n; ++j) c[size_t(i) * n + j] = float(acc[size_t(j)]);
  }
}

// ---- router (moe.h) ---------------------------------------------------------------------------------------------------
// y bf16 [T][Hd], w bf16 [E][Hd] → lp [T][2][E]: L_h by lane partials (lane c: k = h·Hd/2 + 256 i + 8 c + j, fmaf from
// 0), the xor tree 16 … 1 (out = own + other), lane 0's value. Hd/2 a multiple of 256.
inline void router_logits(const uint16_t* y, const uint16_t* w, int T, int E, int Hd, float* lp) {
  const int half = Hd / 2, steps = half / 256;
  for (int t = 0; t < T; ++t)
    for (int e = 0; e < E; ++e)
      for (int h = 0; h < 2; ++h) {
        float P[32];
        for (int c = 0; c < 32; ++c) {
          float acc = 0.f;
          for (int i = 0; i < steps; ++i)
            for (int j = 0; j < 8; ++j) {
              const int k = h * half + 256 * i + 8 * c + j;
              acc = std::fma(bf2f(y[size_t(t) * Hd + k]), bf2f(w[size_t(e) * Hd + k]), acc);
            }
          P[c] = acc;
        }
        for (int m = 16; m > 0; m >>= 1) {
          float Q[32];
          for (int c = 0; c < 32; ++c) Q[c] = P[c] + P[c ^ m];
          std::memcpy(P, Q, sizeof(P));
        }
        lp[(size_t(t) * 2 + h) * E + e] = P[0];
      }
}
// sqrtsoftplus score of a logit (F.softplus beta 1 threshold 20, then sqrt; fp32)
inline float score(float l) { return std::sqrt(l > 20.f ? l : std::log1p(std::exp(l))); }
// lp [T][2][E] → ids [T][K] (slot order), w [T][K]; b = bias_vl for image rows (img[t] ≠ 0, bias_vl non-null)
inline void route(const float* lp, const float* bias, const float* bias_vl, const uint8_t* img, int T, int E, int K,
                  int* ids, float* w) {
  std::vector<float> s(static_cast<size_t>(E)), c(static_cast<size_t>(E));
  std::vector<char> taken(static_cast<size_t>(E));
  for (int t = 0; t < T; ++t) {
    const float* b = (img && bias_vl && img[t]) ? bias_vl : bias;
    for (int e = 0; e < E; ++e) {
      const float l = lp[(size_t(t) * 2) * E + e] + lp[(size_t(t) * 2 + 1) * E + e];
      s[size_t(e)] = score(l);
      c[size_t(e)] = s[size_t(e)] + b[e];
      taken[size_t(e)] = 0;
    }
    float sum = 0.f;
    std::vector<float> sv(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
      int best = -1;
      for (int e = 0; e < E; ++e)
        if (!taken[size_t(e)] && (best < 0 || okey(c[size_t(e)]) > okey(c[size_t(best)]))) best = e;  // ties: lower id
      taken[size_t(best)] = 1;
      ids[size_t(t) * K + k] = best;
      sv[size_t(k)] = s[size_t(best)];
      sum = sum + s[size_t(best)];
    }
    for (int k = 0; k < K; ++k) w[size_t(t) * K + k] = (sv[size_t(k)] / (sum + 1e-20f)) * 1.5f;
  }
}

// ---- expert epilogues (moe.h) -----------------------------------------------------------------------------------------
// one 128-column block of a pair: acc_g / acc_u (the MMA sums), the expert's svh1 / svh3 / suh2 at the block, w → xd
// (fp16 values)
inline void up_epilogue(const float* acc_g, const float* acc_u, const float* sv1, const float* sv3, const float* su2,
                        float w, float* xd) {
  float g[128], u[128], o[128];
  std::memcpy(g, acc_g, sizeof(g));
  std::memcpy(u, acc_u, sizeof(u));
  fwht128(g);
  fwht128(u);
  for (int i = 0; i < 128; ++i) {
    float gv = bf16r((g[i] * kHad) * sv1[i]);
    float uv = bf16r((u[i] * kHad) * sv3[i]);
    uv = std::fmin(std::fmax(uv, -10.f), 10.f);
    gv = std::fmin(gv, 10.f);
    const float sg = gv / (1.f + std::exp(-gv));
    const float av = bf16r(w * (sg * uv));
    o[i] = av * su2[i];
  }
  fwht128(o);
  for (int i = 0; i < 128; ++i) xd[i] = f16r(o[i] * kHad);
}
// one 128-column block of the down: d = bf16(H128(acc) · kHad · svh2)
inline void dn_epilogue(const float* acc, const float* sv2, float* d) {
  float v[128];
  std::memcpy(v, acc, sizeof(v));
  fwht128(v);
  for (int i = 0; i < 128; ++i) d[i] = bf16r((v[i] * kHad) * sv2[i]);
}
// a row's combine: the pairs (slot k, expert ids[k], output dq[k] [Hd]) with e ∈ [e0, e0 + ne) in ascending expert id,
// acc = 0 then + d (fp32), then + add (null: none) → out [Hd] fp32
inline void combine(const int* ids, int K, int e0, int ne, const float* const* dq, const float* add, int Hd, float* out) {
  int order[16], n = 0;
  for (int k = 0; k < K; ++k)
    if (ids[k] >= e0 && ids[k] < e0 + ne) {
      int i = n++;
      for (; i > 0 && ids[order[i - 1]] > ids[k]; --i) order[i] = order[i - 1];
      order[i] = k;
    }
  for (int c = 0; c < Hd; ++c) {
    float acc = 0.f;
    for (int i = 0; i < n; ++i) acc = acc + dq[order[i]][c];
    if (add) acc = acc + add[c];
    out[c] = acc;
  }
}

// ---- one expert through the kernels' formula (GEMM in double), for small shapes ------------------------------------
// x [Hd] (bf16 values), W1' / W3' [Hd][ni], W2' [ni][Hd] (fp16 values, this rank's slice), the vectors at the slice
// (suh1 / suh3 [Hd], svh1 / svh3 / suh2 [ni], svh2 [Hd]), w → d [Hd] (bf16 values); xd_out [ni] optional
inline void expert(const float* x, int Hd, int ni, const float* W1, const float* W3, const float* W2, const float* suh1,
                   const float* suh3, const float* svh1, const float* svh3, const float* suh2, const float* svh2,
                   float w, float* d, float* xd_out = nullptr) {
  std::vector<float> xg(static_cast<size_t>(Hd)), xu(static_cast<size_t>(Hd)), ag(static_cast<size_t>(ni)), au(static_cast<size_t>(ni)), xd(static_cast<size_t>(ni)), ad(static_cast<size_t>(Hd));
  rotate128(x, suh1, Hd, xg.data());
  rotate128(x, suh3, Hd, xu.data());
  gemm(xg.data(), W1, 1, Hd, ni, ag.data());
  gemm(xu.data(), W3, 1, Hd, ni, au.data());
  for (int b = 0; b < ni; b += 128)
    up_epilogue(ag.data() + b, au.data() + b, svh1 + b, svh3 + b, suh2 + b, w, xd.data() + b);
  gemm(xd.data(), W2, 1, ni, Hd, ad.data());
  for (int b = 0; b < Hd; b += 128) dn_epilogue(ad.data() + b, svh2 + b, d + b);
  if (xd_out) std::memcpy(xd_out, xd.data(), sizeof(float) * size_t(ni));
}

}  // namespace moeref
