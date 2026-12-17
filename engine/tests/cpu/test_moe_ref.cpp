// test_moe_ref.cpp — CPU self-test of tests/cpu/moe_ref.h (the kernels' reference) on small shapes; no GPU, no torch.
//   c++ -std=c++17 -O2 -ffp-contract=off -o /tmp/t test_moe_ref.cpp && /tmp/t
// 1. trellis states: the window formula == the bit-by-bit definition (K 2.5 / 3 / 3.5 / 4, every position)
// 2. mul1 values: one rounding of the exact value == the fp32 two-step form (exl3_ref.py), all 65,536 states
// 3. fwht128 == the Hadamard matrix (double)
// 4. the EXL3 linear in the rotated basis (fp16 operand, the kernels' path) vs the dequantized weight W_eff =
//    diag(suh) H W' H diag(svh) / 128 in the original basis (double): the operand's fp16 rounding only
// 5. TP slices: the trellis cut at tile columns (w1 / w3) and tile rows (w2) decodes to the matching block of W'
// 6. router: the fixed chain vs a double dot product; ties → the lower expert id; Σ w = 1.5
// 7. a small MoE (hidden 512, intermediate 256, 32 experts, top-4, widths mixed per expert, image rows with bias_vl):
//    EP (two ranks, each its experts in id order, then the fp32 all-reduce) == the official world-1 loop (fp32
//    reassociation only); TP (two ranks, intermediate halves) vs EP (bf16 partials); the kernels' formula vs the
//    official formula on W_eff (bf16 at the official rounding places, double GEMMs)
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "moe_ref.h"

using namespace moeref;

static int g_fail = 0;
static void ok(bool c, const char* what, double v = 0) {
  std::printf("[moe-ref] %s %s (%.3g)\n", c ? "ok  " : "FAIL", what, v);
  if (!c) ++g_fail;
}

struct Rng {
  std::mt19937_64 g{12345};
  uint32_t u32() { return uint32_t(g()); }
  double uni(double a, double b) { return std::uniform_real_distribution<double>(a, b)(g); }
  double nrm() { return std::normal_distribution<double>(0.0, 1.0)(g); }
};

static double rel_rms(const std::vector<float>& a, const std::vector<double>& b) {
  double n = 0, d = 0;
  for (size_t i = 0; i < a.size(); ++i) n += (a[i] - b[i]) * (a[i] - b[i]), d += b[i] * b[i];
  return std::sqrt(n / (d > 0 ? d : 1));
}
static double rel_rms_f(const std::vector<float>& a, const std::vector<float>& b) {
  std::vector<double> bd(b.begin(), b.end());
  return rel_rms(a, bd);
}

// random trellis int16 [Kt][Nt][8 k2]
static std::vector<int16_t> rand_trellis(Rng& r, int Kt, int Nt, int k2) {
  std::vector<int16_t> t(static_cast<size_t>(Kt) * Nt * 8 * k2);
  for (auto& v : t) v = int16_t(r.u32() & 0xffff);
  return t;
}
// fp16 sign / scale vector: ±U(lo, hi) rounded to fp16
static std::vector<float> rand_vec(Rng& r, int n, double lo, double hi) {
  std::vector<float> v(static_cast<size_t>(n));
  for (auto& x : v) x = f16r(float((r.u32() & 1 ? 1 : -1) * r.uni(lo, hi)));
  return v;
}
// the 128-block Hadamard (unnormalized) applied to the rows (side 0) or columns (side 1) of m [R][C] in double
static void had_blocks(std::vector<double>& m, int R, int C, int side) {
  if (side == 0) {
    for (int c = 0; c < C; ++c)
      for (int b = 0; b < R; b += 128)
        for (int s = 1; s < 128; s <<= 1)
          for (int i = 0; i < 128; ++i)
            if (!(i & s)) {
              double& lo = m[size_t(b + i) * C + c];
              double& hi = m[size_t(b + i + s) * C + c];
              const double a = lo + hi, d = lo - hi;
              lo = a, hi = d;
            }
  } else {
    for (int rr = 0; rr < R; ++rr)
      for (int b = 0; b < C; b += 128)
        for (int s = 1; s < 128; s <<= 1)
          for (int i = 0; i < 128; ++i)
            if (!(i & s)) {
              double& lo = m[size_t(rr) * C + b + i];
              double& hi = m[size_t(rr) * C + b + i + s];
              const double a = lo + hi, d = lo - hi;
              lo = a, hi = d;
            }
  }
}
// W_eff = diag(suh) · H · W' · H · diag(svh) / 128 [K][N] (double)
static std::vector<double> w_eff(const std::vector<float>& wp, int K, int N, const std::vector<float>& suh,
                                 const std::vector<float>& svh) {
  std::vector<double> m(wp.begin(), wp.end());
  had_blocks(m, K, N, 0);
  had_blocks(m, K, N, 1);
  for (int k = 0; k < K; ++k)
    for (int n = 0; n < N; ++n) m[size_t(k) * N + n] *= double(suh[size_t(k)]) * double(svh[size_t(n)]) / 128.0;
  return m;
}

struct Ex {  // one expert, whole (the world-1 view)
  int k2u, k2d;
  std::vector<int16_t> t1, t3, t2;          // trellis [Hd/16][I/16][8 k2u] (w1, w3), [I/16][Hd/16][8 k2d] (w2)
  std::vector<float> W1, W3, W2;            // W' (fp16 values)
  std::vector<float> suh1, suh3, svh1, svh3, suh2, svh2;
};

int main() {
  Rng R;
  // ---- 1. states --------------------------------------------------------------------------------------------------
  {
    int bad = 0;
    for (int k2 = 5; k2 <= 8; ++k2)
      for (int n = 0; n < 200; ++n) {
        std::vector<uint16_t> t(size_t(8 * k2));
        for (auto& v : t) v = uint16_t(R.u32());
        for (int p = 0; p < 256; ++p) bad += tile_state(t.data(), k2, p) != tile_state_slow(t.data(), k2, p);
      }
    ok(bad == 0, "trellis states (K 2.5 / 3 / 3.5 / 4): window formula == bit-by-bit definition", bad);
  }
  // ---- 2. mul1 ----------------------------------------------------------------------------------------------------
  {
    int bad = 0;
    for (uint32_t s = 0; s < 65536; ++s) {
      const uint32_t x = s * 0x83DCD12Du;
      const uint32_t bs = (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
      const float h = h2f(uint16_t(0x6400u + bs));
      const float two = f16r(h * h2f(0x1eee) + h2f(0xc931));  // fp32 product, fp32 sum (both exact), fp16
      bad += fbits(two) != fbits(mul1_value(s));
    }
    ok(bad == 0, "mul1 values: single rounding == fp32 two-step (65,536 states)", bad);
  }
  // ---- 3. fwht ----------------------------------------------------------------------------------------------------
  {
    double worst = 0;
    for (int n = 0; n < 20; ++n) {
      float v[128];
      double ref[128];
      for (int i = 0; i < 128; ++i) v[i] = float(R.nrm());
      for (int i = 0; i < 128; ++i) {
        double a = 0;
        for (int j = 0; j < 128; ++j) a += (__builtin_popcount(i & j) & 1 ? -1.0 : 1.0) * double(v[j]);
        ref[i] = a;
      }
      fwht128(v);
      for (int i = 0; i < 128; ++i) worst = std::max(worst, std::fabs(v[i] - ref[i]) / (std::fabs(ref[i]) + 1.0));
    }
    ok(worst < 1e-5, "fwht128 == Hadamard matrix (double)", worst);
  }
  // ---- 4. EXL3 linear: rotated basis vs W_eff ----------------------------------------------------------------------
  {
    const int K = 512, N = 256;
    double worst = 0;
    for (int k2 = 5; k2 <= 8; ++k2) {
      auto tr = rand_trellis(R, K / 16, N / 16, k2);
      std::vector<float> wp(static_cast<size_t>(K) * N);
      wprime(tr.data(), K / 16, N / 16, k2, wp.data());
      auto suh = rand_vec(R, K, 0.02, 0.06), svh = rand_vec(R, N, 0.5, 1.5);
      const auto we = w_eff(wp, K, N, suh, svh);
      std::vector<float> x(static_cast<size_t>(K)), xh(static_cast<size_t>(K)), acc(static_cast<size_t>(N)), y(static_cast<size_t>(N));
      for (auto& v : x) v = bf16r(float(R.nrm()));
      rotate128(x.data(), suh.data(), K, xh.data());
      gemm(xh.data(), wp.data(), 1, K, N, acc.data());
      for (int b = 0; b < N; b += 128) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = acc[size_t(b + i)];
        fwht128(v);
        for (int i = 0; i < 128; ++i) y[size_t(b + i)] = (v[i] * kHad) * svh[size_t(b + i)];
      }
      std::vector<double> yr(static_cast<size_t>(N), 0.0);
      for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) yr[size_t(n)] += double(x[size_t(k)]) * we[size_t(k) * N + n];
      worst = std::max(worst, rel_rms(y, yr));
    }
    ok(worst < 2e-3, "EXL3 linear in the rotated basis (fp16 operand) == W_eff in the original basis, rel rms", worst);
  }
  // ---- 5. TP slices of a trellis ------------------------------------------------------------------------------------
  {
    const int K = 512, N = 256;
    int bad = 0;
    for (int k2 = 5; k2 <= 8; ++k2) {
      auto tr = rand_trellis(R, K / 16, N / 16, k2);  // [Kt][Nt][8 k2]
      std::vector<float> wp(static_cast<size_t>(K) * N);
      wprime(tr.data(), K / 16, N / 16, k2, wp.data());
      const int tw = 8 * k2;
      for (int r = 0; r < 2; ++r) {
        // columns (w1 / w3 rule d1): tile columns [Nt/2 r, +Nt/2)
        const int nh = N / 32;
        std::vector<int16_t> tc(size_t(K / 16) * nh * tw);
        for (int kt = 0; kt < K / 16; ++kt)
          for (int j = 0; j < nh; ++j)
            for (int q = 0; q < tw; ++q)
              tc[(size_t(kt) * nh + j) * tw + q] = tr[(size_t(kt) * (N / 16) + nh * r + j) * tw + q];
        std::vector<float> wc(static_cast<size_t>(K) * N / 2);
        wprime(tc.data(), K / 16, nh, k2, wc.data());
        for (int k = 0; k < K; ++k)
          for (int n = 0; n < N / 2; ++n) bad += fbits(wc[size_t(k) * (N / 2) + n]) != fbits(wp[size_t(k) * N + N / 2 * r + n]);
        // rows (w2 rule d0): tile rows [Kt/2 r, +Kt/2)
        const int kh = K / 32;
        std::vector<int16_t> trr(tr.begin() + size_t(kh) * r * (N / 16) * tw, tr.begin() + size_t(kh) * (r + 1) * (N / 16) * tw);
        std::vector<float> wr(size_t(K / 2) * N);
        wprime(trr.data(), kh, N / 16, k2, wr.data());
        for (int k = 0; k < K / 2; ++k)
          for (int n = 0; n < N; ++n) bad += fbits(wr[size_t(k) * N + n]) != fbits(wp[size_t(K / 2 * r + k) * N + n]);
      }
    }
    ok(bad == 0, "TP slices: trellis tile columns / rows decode to the matching W' blocks", bad);
  }
  // ---- 6. router ----------------------------------------------------------------------------------------------------
  const int Hd = 512, I = 256, E = 32, K = 4, T = 16;
  std::vector<uint16_t> y(static_cast<size_t>(T) * Hd), gw(static_cast<size_t>(E) * Hd);
  for (auto& v : y) v = f2bf(float(R.nrm()));
  for (auto& v : gw) v = f2bf(float(R.nrm() * 0.05));
  std::vector<float> bias(static_cast<size_t>(E)), bias_vl(static_cast<size_t>(E));
  for (auto& v : bias) v = float(R.uni(-0.05, 0.05));
  for (auto& v : bias_vl) v = float(R.uni(-0.05, 0.05));
  std::vector<uint8_t> img(static_cast<size_t>(T));
  for (int t = 0; t < T; ++t) img[size_t(t)] = t % 3 == 1;
  std::vector<float> lp(static_cast<size_t>(T) * 2 * E);
  router_logits(y.data(), gw.data(), T, E, Hd, lp.data());
  {
    double worst = 0;
    for (int t = 0; t < T; ++t)
      for (int e = 0; e < E; ++e) {
        double d = 0, a = 0;  // the dot product and Σ |terms| (the fp32 sum's error scale)
        for (int k = 0; k < Hd; ++k) {
          const double p = double(bf2f(y[size_t(t) * Hd + k])) * double(bf2f(gw[size_t(e) * Hd + k]));
          d += p, a += std::fabs(p);
        }
        const double l = double(lp[size_t(t) * 2 * E + e]) + double(lp[(size_t(t) * 2 + 1) * E + e]);
        worst = std::max(worst, std::fabs(l - d) / a);
      }
    ok(worst < 3e-6, "router logits (fixed fmaf chain + xor tree) vs double dot product, |Δ| / Σ|terms|", worst);
  }
  std::vector<int> ids(static_cast<size_t>(T) * K);
  std::vector<float> wts(static_cast<size_t>(T) * K);
  route(lp.data(), bias.data(), bias_vl.data(), img.data(), T, E, K, ids.data(), wts.data());
  {
    double worst = 0;
    for (int t = 0; t < T; ++t) {
      double s = 0;
      for (int k = 0; k < K; ++k) s += wts[size_t(t) * K + k];
      worst = std::max(worst, std::fabs(s - 1.5));
    }
    ok(worst < 1e-6, "route: Σ w = 1.5 a row", worst);
    // ties: two experts with the same choice value → the lower id first
    std::vector<float> l2(static_cast<size_t>(2) * E, 0.f), b0(static_cast<size_t>(E), 0.f);
    for (int e = 0; e < E; ++e) l2[size_t(e)] = -1.f - 0.01f * float(e);
    l2[size_t(7)] = l2[size_t(21)] = 3.f;  // equal logits → equal scores and choices
    int i2[4];
    float w2[4];
    route(l2.data(), b0.data(), nullptr, nullptr, 1, E, K, i2, w2);
    ok(i2[0] == 7 && i2[1] == 21 && i2[2] == 0 && i2[3] == 1, "route: equal choices → the lower expert id first", i2[0]);
    // bias picks, the raw score weighs
    std::vector<float> b1(static_cast<size_t>(E), 0.f);
    b1[size_t(30)] = 100.f;
    route(l2.data(), b1.data(), nullptr, nullptr, 1, E, K, i2, w2);
    const double s30 = score(l2[size_t(30)]), s7 = score(3.f), s0 = score(l2[0]);
    const double sum = s30 + 2 * s7 + s0;
    ok(i2[0] == 30 && std::fabs(w2[0] - 1.5 * s30 / sum) < 1e-6, "route: the bias picks, the unbiased score weighs",
       w2[0]);
  }
  // ---- 7. a small MoE ----------------------------------------------------------------------------------------------
  std::vector<Ex> X(static_cast<size_t>(E));
  int clamped = 0;
  for (int e = 0; e < E; ++e) {
    Ex& x = X[size_t(e)];
    x.k2u = 5 + int(R.u32() % 4), x.k2d = 6 + int(R.u32() % 3);
    x.t1 = rand_trellis(R, Hd / 16, I / 16, x.k2u), x.t3 = rand_trellis(R, Hd / 16, I / 16, x.k2u);
    x.t2 = rand_trellis(R, I / 16, Hd / 16, x.k2d);
    x.W1.resize(size_t(Hd) * I), x.W3.resize(size_t(Hd) * I), x.W2.resize(size_t(I) * Hd);
    wprime(x.t1.data(), Hd / 16, I / 16, x.k2u, x.W1.data());
    wprime(x.t3.data(), Hd / 16, I / 16, x.k2u, x.W3.data());
    wprime(x.t2.data(), I / 16, Hd / 16, x.k2d, x.W2.data());
    x.suh1 = rand_vec(R, Hd, 0.02, 0.06), x.suh3 = rand_vec(R, Hd, 0.02, 0.06);
    x.svh1 = rand_vec(R, I, 0.5, 1.5), x.svh3 = rand_vec(R, I, 0.5, 12.0);  // some |u| past the clamp
    x.suh2 = rand_vec(R, I, 0.02, 0.06), x.svh2 = rand_vec(R, Hd, 0.5, 1.5);
  }
  // world 1 / EP / TP through the kernels' formula; the official formula on W_eff
  std::vector<float> outW1(static_cast<size_t>(T) * Hd), outEP(static_cast<size_t>(T) * Hd), outTP(static_cast<size_t>(T) * Hd);
  std::vector<double> outOFF(static_cast<size_t>(T) * Hd);
  for (int t = 0; t < T; ++t) {
    std::vector<float> x(static_cast<size_t>(Hd));
    for (int k = 0; k < Hd; ++k) x[size_t(k)] = bf2f(y[size_t(t) * Hd + k]);
    const int* id = ids.data() + size_t(t) * K;
    // whole experts (EP and world 1): d per slot
    std::vector<std::vector<float>> d(static_cast<size_t>(K), std::vector<float>(size_t(Hd)));
    for (int k = 0; k < K; ++k) {
      const Ex& e = X[size_t(id[k])];
      expert(x.data(), Hd, I, e.W1.data(), e.W3.data(), e.W2.data(), e.suh1.data(), e.suh3.data(), e.svh1.data(),
             e.svh3.data(), e.suh2.data(), e.svh2.data(), wts[size_t(t) * K + k], d[size_t(k)].data());
    }
    std::vector<const float*> dp(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) dp[size_t(k)] = d[size_t(k)].data();
    combine(id, K, 0, E, dp.data(), nullptr, Hd, outW1.data() + size_t(t) * Hd);
    std::vector<float> o0(static_cast<size_t>(Hd)), o1(static_cast<size_t>(Hd));
    combine(id, K, 0, E / 2, dp.data(), nullptr, Hd, o0.data());
    combine(id, K, E / 2, E / 2, dp.data(), nullptr, Hd, o1.data());
    for (int c = 0; c < Hd; ++c) outEP[size_t(t) * Hd + c] = o0[size_t(c)] + o1[size_t(c)];
    // TP: rank r = intermediate columns [128 r, +128) of w1 / w3, rows of w2
    const int ih = I / 2;
    std::vector<float> tp(static_cast<size_t>(Hd), 0.f);
    for (int r = 0; r < 2; ++r) {
      std::vector<std::vector<float>> dr(static_cast<size_t>(K), std::vector<float>(size_t(Hd)));
      for (int k = 0; k < K; ++k) {
        const Ex& e = X[size_t(id[k])];
        std::vector<float> w1(static_cast<size_t>(Hd) * ih), w3(static_cast<size_t>(Hd) * ih), w2(e.W2.begin() + size_t(ih) * r * Hd,
                                                                        e.W2.begin() + size_t(ih) * (r + 1) * Hd);
        for (int q = 0; q < Hd; ++q)
          for (int n = 0; n < ih; ++n)
            w1[size_t(q) * ih + n] = e.W1[size_t(q) * I + ih * r + n], w3[size_t(q) * ih + n] = e.W3[size_t(q) * I + ih * r + n];
        expert(x.data(), Hd, ih, w1.data(), w3.data(), w2.data(), e.suh1.data(), e.suh3.data(), e.svh1.data() + ih * r,
               e.svh3.data() + ih * r, e.suh2.data() + ih * r, e.svh2.data(), wts[size_t(t) * K + k], dr[size_t(k)].data());
      }
      std::vector<const float*> drp(static_cast<size_t>(K));
      for (int k = 0; k < K; ++k) drp[size_t(k)] = dr[size_t(k)].data();
      std::vector<float> orr(static_cast<size_t>(Hd));
      combine(id, K, 0, E, drp.data(), nullptr, Hd, orr.data());
      for (int c = 0; c < Hd; ++c) tp[size_t(c)] = r == 0 ? orr[size_t(c)] : tp[size_t(c)] + orr[size_t(c)];
    }
    std::copy(tp.begin(), tp.end(), outTP.begin() + size_t(t) * Hd);
    // official: g = bf16(x W1eff), u = bf16(x W3eff), clamps, a = bf16(w · silu(g) · u), d = bf16(a W2eff), y += d in
    // expert id order (fp32)
    std::vector<int> ord(id, id + K);
    std::sort(ord.begin(), ord.end());
    std::vector<float> yo(static_cast<size_t>(Hd), 0.f);
    for (int e : ord) {
      int k = 0;
      while (id[k] != e) ++k;
      const Ex& ex = X[size_t(e)];
      const auto W1e = w_eff(ex.W1, Hd, I, ex.suh1, ex.svh1), W3e = w_eff(ex.W3, Hd, I, ex.suh3, ex.svh3);
      const auto W2e = w_eff(ex.W2, I, Hd, ex.suh2, ex.svh2);
      std::vector<float> a(static_cast<size_t>(I));
      for (int n = 0; n < I; ++n) {
        double g = 0, u = 0;
        for (int q = 0; q < Hd; ++q) g += double(x[size_t(q)]) * W1e[size_t(q) * I + n], u += double(x[size_t(q)]) * W3e[size_t(q) * I + n];
        float gv = bf16r(float(g)), uv = bf16r(float(u));
        if (std::fabs(uv) > 10.f) ++clamped;
        uv = std::fmin(std::fmax(uv, -10.f), 10.f);
        gv = std::fmin(gv, 10.f);
        a[size_t(n)] = bf16r(wts[size_t(t) * K + k] * ((gv / (1.f + std::exp(-gv))) * uv));
      }
      for (int c = 0; c < Hd; ++c) {
        double s = 0;
        for (int n = 0; n < I; ++n) s += double(a[size_t(n)]) * W2e[size_t(n) * Hd + c];
        yo[size_t(c)] = yo[size_t(c)] + bf16r(float(s));
      }
    }
    for (int c = 0; c < Hd; ++c) outOFF[size_t(t) * Hd + c] = yo[size_t(c)];
  }
  {
    double worst = 0;
    for (size_t i = 0; i < outEP.size(); ++i)
      worst = std::max(worst, double(std::fabs(outEP[i] - outW1[i])) / (std::fabs(outW1[i]) + 1e-3));
    ok(worst < 1e-5, "EP (two ranks + fp32 all-reduce) == world-1 expert-order sum up to fp32 reassociation", worst);
    ok(rel_rms_f(outTP, outEP) < 1e-2, "TP (intermediate halves, bf16 partials) vs EP, rel rms", rel_rms_f(outTP, outEP));
    ok(rel_rms(outEP, outOFF) < 2e-2, "the kernels' formula (rotated basis) vs the official formula on W_eff, rel rms",
       rel_rms(outEP, outOFF));
    ok(clamped > 0, "the up clamp was exercised (|u| > 10 count)", clamped);
    int imgrows = 0;
    for (int t = 0; t < T; ++t) imgrows += img[size_t(t)];
    ok(imgrows > 0, "image rows routed with bias_vl", imgrows);
  }
  std::printf("[moe-ref] %s\n", g_fail ? "FAILED" : "all passed");
  return g_fail ? 1 : 0;
}
