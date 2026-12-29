// rows.cuh — the in-kernel-exchange worker of kernels/persist (persist.h has the contract): one launch that runs a
// chain of a decode / verify step's ops ACROSS a collective — the ops before it, the exchange with the peer (the pair
// transport's fused path, kernels/comm/rdma_ar_dev.cuh RowsCall: one CTA a row), the ops after it — instead of a
// launch an op plus the collective's own kernels. The ops' arithmetic is the policy's (Pol): the library adds only
// the protocol steps. Device code, header-only (internal linkage): a model's .cu includes it with its policies.
//
// The policy Pol (a struct; its functions static __device__ __forceinline__ unless said):
//   using Args = …                        the kernel's argument (by value, with the call's descriptor ≤ 4 KiB)
//   static constexpr int kThreads         threads a CTA (a multiple of 32, ≤ 1024)
//   static constexpr size_t kSmemMax      the most dynamic shared memory a launch asks (cudaFuncSetAttribute once;
//                                         ≤ 101,376 B less the static on GB10)
//   static __host__ size_t smem(const Args&)                       this launch's dynamic shared memory bytes
//   void send(const Args&, int row, char* wire, uint8_t* sm)        this rank's wire row (the call's wl bf16 elements,
//                                         16-byte aligned) — every thread; earlier kernels' outputs are readable
//   void recv(const Args&, int row, const char* own, const char* peer, uint8_t* sm)    after the exchange: the
//                                         peer's wire row (own: this rank's as sent, still readable) → the outputs
// The kernel a CTA (row = blockIdx.x): griddepcontrol.wait + launch_dependents (rdma_dev::pdl_enter; launched as a
// programmatic dependent when the descriptor says so) → rows_begin → send → rows_wait (the row's chunk rung by its
// last CTA, the peer's flag) → recv → rows_end. Every thread calls every step (the barriers inside rows_wait /
// rows_end); send / recv end with their writes issued (rows_wait's barrier orders send's before the doorbell).
#pragma once
#include <cuda_runtime.h>

#include "core/log.h"
#include "kernels/comm/rdma_ar_dev.cuh"

namespace PLUS_NS {
namespace persist {
namespace {

template <class Pol>
__global__ void __launch_bounds__(Pol::kThreads) k_rows(rdma_dev::RowsCall d, typename Pol::Args a) {
  extern __shared__ __align__(16) uint8_t sm[];
  rdma_dev::pdl_enter();
  const int row = blockIdx.x;
  const unsigned long long seq = rdma_dev::rows_begin(d);
  char* snd = rdma_dev::rows_send(d, seq, size_t(row));
  Pol::send(a, row, snd, sm);
  rdma_dev::rows_wait(d, seq, row);
  Pol::recv(a, row, snd, rdma_dev::rows_recv(d, seq, size_t(row)), sm);
  rdma_dev::rows_end(d, seq);
}

// the worker of one call: grid = the call's rows (d.c.rows), Pol::kThreads a CTA, Pol::smem(a) bytes, programmatic
// when d.pdl (P077 ar_pdl's choice for the transport's kernels). The shared memory limit is set at the first launch
// (eager: the engines warm up before any capture).
template <class Pol>
void launch(const ArRowsDesc& d, const typename Pol::Args& a, cudaStream_t s) {
  static_assert(Pol::kThreads % 32 == 0 && Pol::kThreads <= 1024, "persist: whole warps, ≤ 1024 threads");
  static const bool attr = [] {
    if (Pol::kSmemMax > 48 * 1024)
      CUDA_CHECK(cudaFuncSetAttribute(k_rows<Pol>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Pol::kSmemMax)));
    return true;
  }();
  (void)attr;
  const size_t sm = Pol::smem(a);
  if (sm > Pol::kSmemMax) qlog::fail("persist", "%zu B of shared memory > the policy's %zu", sm, size_t(Pol::kSmemMax));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(d.c.rows)), cfg.blockDim = dim3(Pol::kThreads), cfg.dynamicSmemBytes = sm, cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = d.pdl ? 1 : 0;
  rdma_dev::RowsCall c = d.c;
  typename Pol::Args aa = a;
  void* args[] = {&c, &aa};
  CUDA_CHECK(cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(k_rows<Pol>), args));
}

// ---- block helpers (NT threads, whole warps) --------------------------------------------------------------------
// exclusive scan of one int a thread → this thread's offset; *total the block's sum. ws: NT / 32 ints of shared
// memory (free again on return)
template <int NT>
__device__ __forceinline__ int block_excl(int v, int* ws, int* total) {
  constexpr int W = NT / 32;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += u;
  }
  if (lane == 31) ws[w] = x;
  __syncthreads();
  if (w == 0) {
    int y = lane < W ? ws[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, y, o);
      if (lane >= o) y += u;
    }
    if (lane < W) ws[lane] = y;
  }
  __syncthreads();
  const int base = w ? ws[w - 1] : 0;
  *total = ws[W - 1];
  __syncthreads();
  return base + x - v;
}

}  // namespace
}  // namespace persist
}  // namespace PLUS_NS
