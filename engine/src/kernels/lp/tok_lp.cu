// tok_lp.cu — kernels/lp/tok_lp.h: logit_bias entries and tok_lp's kept rows on a step's logit rows, the records of the
// drawn tokens over the kept rows (Lp::run).
#include <algorithm>

#include "core/log.h"
#include "kernels/lp/tok_lp.h"

namespace PLUS_NS {

namespace {
constexpr int kT = 256;

__global__ void __launch_bounds__(kT) k_add_at(float* __restrict__ x, const long long* __restrict__ off,
                                               const float* __restrict__ v, int n) {
  const int i = blockIdx.x * kT + threadIdx.x;
  if (i < n) x[off[i]] = __fadd_rn(x[off[i]], v[i]);
}
}  // namespace

void add_at(float* x, const long long* off, const float* v, int n, cudaStream_t s) {
  if (n <= 0) return;
  k_add_at<<<(n + kT - 1) / kT, kT, 0, s>>>(x, off, v, n);
  CUDA_CHECK(cudaGetLastError());
}

TokLp::TokLp(int slots, int rows, int vocab, int part, int off)
    : S_(slots), LR_(rows), V_(vocab), P_(part), off_(off), b_(size_t(slots)), k_(size_t(slots), 0),
      have_(size_t(rows), 0) {
  if (slots < 1 || rows < 1 || part < 1 || off < 0 || off + part > vocab)
    qlog::fail("tok_lp", "%d slots, %d rows, vocabulary %d: part [%d, %d)", slots, rows, vocab, off, off + part);
}

TokLp::~TokLp() {
  for (void* p : {(void*)raw_, (void*)d_off_, (void*)d_val_})
    if (p) cudaFree(p);
}

void TokLp::bias(int slot, const std::vector<int>& ids, const std::vector<double>& vals) {
  if (slot < 0 || slot >= S_ || ids.size() != vals.size())
    qlog::fail("logit_bias", "slot %d · %zu ids, %zu values", slot, ids.size(), vals.size());
  std::vector<std::pair<int, float>> e;
  for (size_t i = 0; i < ids.size(); i++) {
    if (ids[i] < 0 || ids[i] >= V_) qlog::fail("logit_bias", "slot %d: id %d of vocabulary %d", slot, ids[i], V_);
    e.emplace_back(ids[i], float(vals[i]));
  }
  std::stable_sort(e.begin(), e.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<std::pair<int, float>> m;  // (an id given twice: its values summed in the given order)
  for (const auto& x : e)
    if (!m.empty() && m.back().first == x.first) m.back().second += x.second;
    else m.push_back(x);
  nb_ += int(!m.empty()) - int(!b_[size_t(slot)].empty());
  b_[size_t(slot)] = std::move(m);
}

void TokLp::keep(int slot, bool on) {
  if (slot < 0 || slot >= S_) qlog::fail("tok_lp", "slot %d of %d", slot, S_);
  if (on && !raw_) CUDA_CHECK(cudaMalloc(&raw_, size_t(LR_) * P_ * 4));
  nk_ += int(on) - int(k_[size_t(slot)] != 0);
  k_[size_t(slot)] = on;
}

void TokLp::clear(int slot) {
  if (slot < 0 || slot >= S_) return;
  bias(slot, {}, {});
  keep(slot, false);
}

void TokLp::tail(float* x, long ld, int R, const int* rslot, bool part, cudaStream_t s) {
  if (R <= 0 || idle()) return;
  if (R > LR_) qlog::fail("tok_lp", "%d logit rows > %d", R, LR_);
  const auto on = [&](const std::vector<char>& v, int sl) { return sl >= 0 && sl < S_ && v[size_t(sl)]; };
  // the raw rows first (runs of consecutive kept rows: one copy each)
  const long c0 = part ? 0 : off_;
  std::fill(have_.begin(), have_.end(), 0);
  for (int r = 0; r < R && raw_;) {
    if (!on(k_, rslot[r])) {
      r++;
      continue;
    }
    int e = r;
    while (e < R && on(k_, rslot[e])) have_[size_t(e++)] = 1;
    CUDA_CHECK(cudaMemcpy2DAsync(raw_ + size_t(r) * P_, size_t(P_) * 4, x + size_t(r) * ld + c0, size_t(ld) * 4,
                                 size_t(P_) * 4, size_t(e - r), cudaMemcpyDeviceToDevice, s));
    r = e;
  }
  // then the entries
  std::vector<long long> off;
  std::vector<float> val;
  for (int r = 0; r < R; r++) {
    const int sl = rslot[r];
    if (sl < 0 || sl >= S_) continue;
    for (const auto& [id, v] : b_[size_t(sl)]) {
      if (part && (id < off_ || id >= off_ + P_)) continue;
      off.push_back(static_cast<long long>(r) * ld + (part ? id - off_ : id));
      val.push_back(v);
    }
  }
  if (off.empty()) return;
  if (off.size() > cap_) {  // (the earlier staging may still be read: wait before it goes)
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (d_off_) cudaFree(d_off_), cudaFree(d_val_);
    cap_ = std::max<size_t>(off.size(), 4096);
    CUDA_CHECK(cudaMalloc(&d_off_, cap_ * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&d_val_, cap_ * sizeof(float)));
  }
  // (pageable sources: staged by the copy calls, the host vectors may go)
  CUDA_CHECK(cudaMemcpyAsync(d_off_, off.data(), off.size() * sizeof(long long), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(d_val_, val.data(), val.size() * sizeof(float), cudaMemcpyHostToDevice, s));
  add_at(x, d_off_, d_val_, int(off.size()), s);
}

LpOut TokLp::records(Lp& lp, const std::vector<int>& rows, const std::vector<int>& targets, int top, cudaStream_t s) {
  const int n = int(rows.size());
  if (n == 0) return LpOut{};
  if (targets.size() != rows.size() || top < 0 || top > kLpTop)
    qlog::fail("tok_lp", "%d rows, %zu targets, top %d", n, targets.size(), top);
  for (int r : rows)
    if (r < 0 || r >= LR_ || !have_[size_t(r)]) qlog::fail("tok_lp", "logit row %d not kept by the last step", r);
  return lp.run([&](int r0, int m, float* y, cudaStream_t st) {
    for (int i = 0; i < m; i++)
      CUDA_CHECK(cudaMemcpyAsync(y + size_t(i) * P_, raw_ + size_t(rows[size_t(r0 + i)]) * P_, size_t(P_) * 4,
                                 cudaMemcpyDeviceToDevice, st));
  }, 0, targets, top, s);
}

}  // namespace PLUS_NS
