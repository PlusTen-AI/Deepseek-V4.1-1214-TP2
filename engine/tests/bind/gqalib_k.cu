// gqa family (lib_check.py): the entry the binding (tests/bind/gqalib.cpp) calls — one library call on raw pointers,
// the Args of the policy shape built here (gqalib_k.cuh), dispatched to gqalib_{ergo,ink,glim}.cu.
#include "gqalib_k.cuh"

namespace gqat {
// pol 0 Ergo, 1 Inkling, 2 Glimmer kvh 1, 3 Glimmer kvh 2; kind 0 decode-kind (+ fold), 1 prefill-kind; kf the rows'
// format (library codes); table: device [slots][pages] page addresses (int64)
void gqa_run(int pol, int kind, int kf, int nw, bool pdl, bool rel, bool pre, int pv, int grid, const int* pos,
             const int* slot, const int* seq, int M, int B, const void* q, long ldq, const void* g, long ldg,
             const void* rc, long ldrc, const void* sk, long lds, const void* rel_t, const void* table, int pages,
             int page_rows, int rb, void* ring, long long ring_stride, const void* kvw, bool local, float* po,
             float* pml, void* y, long ldy, cudaStream_t s) {
  Args a;
  a.R.pos = pos, a.R.slot = slot, a.R.seq = seq, a.R.M = M, a.R.B = B;
  a.q = static_cast<const bf16*>(q), a.ldq = ldq;
  a.g = static_cast<const bf16*>(g), a.ldg = ldg;
  a.rc = static_cast<const bf16*>(rc), a.ldrc = ldrc;
  a.sk = static_cast<const bf16*>(sk), a.lds = lds;
  a.rel_t = static_cast<const bf16*>(rel_t);
  a.kv.pages.table = static_cast<const uint8_t* const*>(table);
  a.kv.pages.pages = pages, a.kv.pages.page_rows = page_rows, a.kv.pages.row = rb;
  a.kv.pages.page_bytes = (long long)page_rows * rb;
  a.kv.ring = static_cast<uint8_t*>(ring), a.kv.ring_stride = ring_stride, a.kv.rb = rb;
  a.kvw = static_cast<const uint8_t*>(kvw);
  a.local = local ? 1 : 0;
  a.po = po, a.pml = pml;
  a.y = static_cast<bf16*>(y), a.ldy = ldy;
  a.pv = pv, a.kf = kf;
  if (pol == 0) run_ergo(a, kind, kf, nw, pdl, pre, grid, s);
  else if (pol == 1) run_ink(a, kind, kf, nw, pdl, rel, pre, grid, s);
  else run_glim(pol == 2 ? 1 : 2, a, kind, kf, nw, pdl, pre, grid, s);
}
}  // namespace gqat
