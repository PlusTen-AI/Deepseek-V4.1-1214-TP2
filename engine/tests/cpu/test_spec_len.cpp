// test_spec_len.cpp — model/spec_len.h (P803 / P804 / P805 verify lengths) on the host:
//   c++ -std=c++17 -O2 -DPLUS_NS=dsv41 -I engine/src engine/tests/cpu/test_spec_len.cpp -o /tmp/tsl && /tmp/tsl
// Cases: P803 off (every draft) · the gate (Π σ ≥ gate) · P804's cap · P805: free rows → every draft, dear rows → none,
// rows a ms → the stopping point of tokens / ms (brute force over the prefix lengths of one sequence), two sequences
// (the larger next product first; a sequence's picks a prefix), a table too small (every draft).
#include "model/spec_len.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace PLUS_NS;
static int bad = 0;
#define CHECK(c, ...)                                   \
  do {                                                  \
    if (!(c)) {                                         \
      bad++;                                            \
      std::printf("FAIL %s:%d  ", __FILE__, __LINE__);  \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

static float logit(float p) { return std::log(p / (1 - p)); }

int main() {
  const std::vector<float> c1 = {logit(.9f), logit(.8f), logit(.7f), logit(.6f), logit(.5f)};
  const std::vector<float> c2 = {logit(.95f), logit(.95f), logit(.3f), logit(.9f), logit(.9f)};
  auto seq = [](const std::vector<float>& c, int cap = 0) { return SpecLenSeq{c.data(), int(c.size()), 5, cap}; };
  auto table = [](int B, int rmax, float base, float row) {
    std::vector<float> t;
    for (int b = 1; b <= B; b++)
      for (int r = 0; r <= rmax; r++) t.push_back(base * b + row * r);
    return t;
  };
  // P803 off / gate
  CHECK(spec_lengths({seq(c1)}, false, 0.f, true, true, {}, 0)[0] == 5, "off: every draft");
  CHECK(spec_lengths({seq(c1)}, true, 0.5f, true, true, {}, 0)[0] == 3, "gate 0.5: .9 .72 .504 (.30 stops)");
  CHECK(spec_lengths({seq(c1, 3)}, false, 0.f, true, true, {}, 0)[0] == 2, "cap 3: 2 drafts");
  CHECK(spec_lengths({seq(c1, 3)}, false, 0.f, false, true, {}, 0)[0] == 5, "P804 off: the cap not applied here");
  // P805
  const int rmax = 12;
  CHECK(spec_lengths({seq(c1)}, true, -1.f, true, true, table(2, rmax, 40.f, 0.f), rmax)[0] == 5, "free rows: all");
  CHECK(spec_lengths({seq(c1)}, true, -1.f, true, true, table(2, rmax, 1.f, 1000.f), rmax)[0] == 0, "dear rows: none");
  for (float row : {0.5f, 2.f, 4.f, 8.f, 16.f, 30.f}) {  // one sequence: the first k whose next row lowers tokens / ms
    const auto t = table(2, rmax, 35.f, row);
    int want = 0;
    float E = 1.f, p = 1.f;
    for (int j = 0; j < 5; j++) {
      const float g = p * spec_sigm(c1[j]);
      if (!((E + g) / t[size_t(j + 2)] > E / t[size_t(j + 1)])) break;
      p = g, E += g, want = j + 1;
    }
    const int got = spec_lengths({seq(c1)}, true, -1.f, true, true, t, rmax)[0];
    CHECK(got == want, "row %.1f ms: %d drafts, want %d", row, got, want);
  }
  {  // two sequences: c2's two 0.95s first, then c1's .9, c2's third (.95² · .3 = .27) after c1's .72 …
    const auto t = table(2, rmax, 35.f, 4.f);
    const auto k = spec_lengths({seq(c1), seq(c2)}, true, -1.f, true, true, t, rmax);
    CHECK(k[0] >= 1 && k[1] >= 2, "two sequences: %d / %d", k[0], k[1]);
    CHECK(k[1] <= 2 || k[0] >= 2, "c2's third (.27) only after c1's second (.72): %d / %d", k[0], k[1]);
  }
  CHECK(spec_lengths({seq(c1)}, true, -1.f, true, true, table(1, 2, 35.f, 4.f), 2)[0] <= 1, "table rows: R ≤ rmax");
  CHECK(spec_lengths({seq(c1), seq(c1)}, true, -1.f, true, true, table(1, rmax, 35.f, 4.f), rmax)[0] == 5,
        "table without B 2: every draft");
  {  // a copy in a shared round (spec_round_copy): copied tokens, no confidences — whole (≤ cap − 1), counted in R
    SpecLenSeq cp{nullptr, 0, 20, 0};
    cp.copy = true;
    SpecLenSeq cc = cp;
    cc.cap = 9;
    const int rm = 40;
    const auto t = table(2, rm, 35.f, 4.f);
    const auto k = spec_lengths({seq(c1), cp}, true, -1.f, true, true, t, rm);
    const auto k1 = spec_lengths({seq(c1), seq(c1)}, true, -1.f, true, true, t, rm);
    CHECK(k[1] == 20, "copy: every copied token (%d)", k[1]);
    CHECK(k[0] <= k1[0], "copy rows count in the round: %d (without the copy %d)", k[0], k1[0]);
    CHECK(spec_lengths({seq(c1), cc}, true, -1.f, true, true, t, rm)[1] == 8, "copy at cap 9: 8");
    CHECK(spec_lengths({seq(c1), cc}, true, 0.5f, true, true, {}, 0)[1] == 8, "copy, gate > 0: whole (cap 9: 8)");
    const auto ks = spec_lengths({seq(c1), cp}, true, -1.f, true, true, table(2, 12, 35.f, 4.f), 12);
    CHECK(ks[0] == 5 && ks[1] == 20, "rows past the table: every draft (%d / %d)", ks[0], ks[1]);
  }
  std::printf("[spec_len] %s\n", bad ? "FAILED" : "all passed");
  return bad != 0;
}
