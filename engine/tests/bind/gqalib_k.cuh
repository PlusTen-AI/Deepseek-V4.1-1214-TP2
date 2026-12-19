// gqalib_k.cuh — the shared part of the gqa family's test kernels (tests/bind/gqalib_k.cu + gqalib_{ergo,ink,glim}.cu,
// for engine/tests/lib_check.py): the arguments every policy shape reads (core_k / fold_k's Args — rows, q, the caches,
// the decode-kind partials, pv — and each policy's own pieces: gate, sink, relative bias) and the dispatcher that runs
// the library's core_k (kernels/gqa/core.cuh) with explicit template choices and pv bits: decode-kind core_k<Pol, NW,
// 32, KF, false, PDL, REL> then fold_k<Pol, PDL, PRE>, or prefill-kind core_k<Pol, 8, 64, KF, true, false, REL>. No
// patch switch is read here (the caller passes pv): both lib_check patch states run the same calls.
#pragma once
#include "core/cache.h"
#include "core/common.h"
#include "kernels/gqa/core.cuh"

namespace gqat {
namespace Q = PLUS_NS::gqa;
namespace gk = PLUS_NS::gk;
using bf16 = __nv_bfloat16;

struct Rows {  // core_k / fold_k read pos, slot, seq [B + 1], M, B
  const int *pos = nullptr, *slot = nullptr, *seq = nullptr;
  int M = 0, B = 0;
};
struct Kv {
  PLUS_NS::PageView pages;
  uint8_t* ring = nullptr;
  long long ring_stride = 0;  // bytes
  int rb = 0;                 // row bytes (Inkling's policy reads them here: its AttnKv::row_bytes())
};
struct Args {
  Rows R;
  const bf16 *q = nullptr, *g = nullptr, *rc = nullptr, *sk = nullptr, *rel_t = nullptr;
  long ldq = 0, ldg = 0, ldrc = 0, lds = 0, ldy = 0;
  Kv kv;
  const uint8_t* kvw = nullptr;
  int local = 0;
  float *po = nullptr, *pml = nullptr;
  bf16* y = nullptr;
  int pv = 0;
  int kf = 0;  // the rows' format code (Inkling's fold: INT4 → o multiplied by H)
};

__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// kind 0 decode-kind (+ the fold), 1 prefill-kind; decode NW 4 / 5 / 8 (NW458 false: 4 only — the engine's own set),
// PDL with NW 4 / 8; pre: the fold's PRE form (with PDL)
template <class Pol, int KF, bool REL, bool NW458>
void run_kf(const Args& a, int kind, int nw, bool pdl, bool pre, int grid, cudaStream_t s) {
  constexpr int QH = Pol::kG * Pol::kKvH;
  static_assert(QH % 8 == 0, "the fold: 8 heads a CTA");
  if (kind == 1) {
    Q::launch_core<Pol, 8, 64, KF, true, false, REL>(a, grid, s);
    return;
  }
  if constexpr (NW458) {
    if (pdl) nw == 8 ? Q::launch_core<Pol, 8, 32, KF, false, true, REL>(a, grid, s)
                     : Q::launch_core<Pol, 4, 32, KF, false, true, REL>(a, grid, s);
    else if (nw == 8) Q::launch_core<Pol, 8, 32, KF, false, false, REL>(a, grid, s);
    else if (nw == 5) Q::launch_core<Pol, 5, 32, KF, false, false, REL>(a, grid, s);
    else Q::launch_core<Pol, 4, 32, KF, false, false, REL>(a, grid, s);
  } else {
    pdl ? Q::launch_core<Pol, 4, 32, KF, false, true, REL>(a, grid, s)
        : Q::launch_core<Pol, 4, 32, KF, false, false, REL>(a, grid, s);
  }
  const dim3 fg(a.R.M, QH / 8);
  if (pdl && pre) PLUS_NS::p380::launch(Q::fold_k<Pol, true, true>, fg, dim3(256), 0, s, a);
  else if (pdl) PLUS_NS::p380::launch(Q::fold_k<Pol, true>, fg, dim3(256), 0, s, a);
  else Q::fold_k<Pol, false><<<fg, 256, 0, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

// the policy shapes' entries (gqalib_ergo.cu, gqalib_ink.cu, gqalib_glim.cu)
void run_ergo(const Args& a, int kind, int kf, int nw, bool pdl, bool pre, int grid, cudaStream_t s);
void run_ink(const Args& a, int kind, int kf, int nw, bool pdl, bool rel, bool pre, int grid, cudaStream_t s);
void run_glim(int kvh, const Args& a, int kind, int kf, int nw, bool pdl, bool pre, int grid, cudaStream_t s);

}  // namespace gqat
