// rdma_ar_dev.cuh — the pair transport's (P001 rdma_ar, rdma_ar.h) staging layout, call descriptor and device-side
// protocol steps: rdma_ar.cu's kernels are written with them, and a caller's own kernel may run a call of the fused
// path with them (RdmaAR::rows_call → ArRowsDesc below: one CTA a row, the caller's work after the sum — e.g. common
// kernels/wres wres_ar_step). Included by .cu files only (device code). The protocol is rdma_ar.h's: parity buffers,
// per-chunk doorbells read by the proxy in chunk order, the peer's flag WRITE after each chunk's data, one call in
// flight at a time; sums bf16(float(a) + float(b)) (add2).
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "core/common.h"

namespace PLUS_NS {
namespace rdma_dev {

constexpr int kMaxRails = 4;
constexpr int kMaxChunks = 64;
constexpr size_t kLLMaxCap = size_t(512) << 10;  // largest LL call (data bytes); LL lines take twice that
constexpr size_t kLLRegion = 2 * kLLMaxCap;     // per parity, send and recv
constexpr size_t kFusedMax = size_t(1) << 20;   // data bytes ≤: one fused kernel (copy · signal · spin · add)
constexpr size_t kFusedMax2 = size_t(2) << 20;  // P133 ar_fused2: the all-reduce's fused path up to this
constexpr size_t kAgLL8 = size_t(16) << 10;     // 8-byte aligned all-gathers: LL up to this (Comm::ag_flat's limit)
constexpr size_t kAuto = ~size_t(0);           // a small-call plan setting left to P120
constexpr size_t kBigChunk = size_t(1) << 20;
constexpr size_t kHdrBytes = size_t(64) << 10;  // flags + doorbells
constexpr size_t kBulk = kHdrBytes + 4 * kLLRegion;  // bulk staging send[2], recv[2] from here (page aligned)
constexpr int kThreads = 512;
constexpr int kSqDepth = 512;
constexpr uint32_t kMagic = 0x51385242;          // "Q8RB"
constexpr int kMaxZc = 4;                        // P707: zc_alloc regions
constexpr unsigned long long kDbZc = 2;          // P707 doorbell mode: a put's chunk (region in bits 8– / 16–)
constexpr int kDbZcSrc = 8, kDbZcDst = 16;
constexpr int kZcStaged = 255;                   // P707 source "region": the staging (send[p] offsets)

struct alignas(64) Flag {  // written by the peer's NIC (inline RDMA WRITE after the chunk's data, same QP)
  unsigned long long seq;
  unsigned long long pad[7];
};
struct alignas(64) Db {    // written by our GPU (seq last, release), read by our proxy
  unsigned long long seq;
  unsigned long long src, dst, bytes;  // byte offsets in the (same-layout) regions of both ranks
  long long flag;                      // peer flag slot to write after the data, -1 = none (LL)
  unsigned long long last;
  unsigned long long mode;             // P118 ar_bf_post: data and flag as two single-WQE posts (BlueFlame each);
                                       // P707: kDbZc, src / dst as offsets in zc regions (kDbZcSrc / kDbZcDst)
  unsigned long long pad[1];
};
struct Hdr {
  Flag flag[2][kMaxChunks];
  Db db[2][kMaxChunks];
  Flag zc_ready;  // P707: the last put the peer reached (written by the peer's proxy)
  Flag zc_sent;   // P707: the last put whose WRITEs completed here (written by this rank's proxy; the stream waits)
};
static_assert(sizeof(Hdr) <= kHdrBytes, "header");

__host__ __device__ constexpr size_t ll_send_off(int p) { return kHdrBytes + size_t(p) * kLLRegion; }
__host__ __device__ constexpr size_t ll_recv_off(int p) { return kHdrBytes + size_t(2 + p) * kLLRegion; }

struct Ctl {                      // device memory, zeroed once
  unsigned long long seq;         // last call issued on the GPU (1, 2, …); parity = seq & 1
  unsigned int cnt[kMaxChunks];   // blocks that finished copying their part of a chunk
  unsigned int done;              // blocks that finished the kernel
  unsigned long long ll_swept[2]; // last LL call per parity that cleared stale lines
};

struct Args {
  bf16* buf;         // the add's destination (and own operand)
  const bf16* src;   // what is sent: buf (all-reduce), or the peer's half (P261 reduce-scatter)
  size_t n;          // elements of this call
  size_t chunk;      // elements per chunk (bulk) or LL lines per chunk
  int C;             // chunks
  char* base;        // host-pinned region, GPU view
  size_t stride;     // bulk bytes per parity buffer
  Ctl* ctl;
  long long timeout_ns;
  int skip;          // tests (RdmaAR::tune xfer_only): large calls move the bytes but skip the copy / add
  unsigned long long* stamp;  // tests (RdmaAR::probe): block 0's phase times, else null
  int mode;          // Db::mode of this call's doorbells
  int bpc;           // fused path: blocks per chunk (the chunk's last block to finish its copy rings)
  unsigned long long seq;  // P119 ar_host_seq: the call's sequence number from the host (0: read from ctl)
  int sweep;         // P119, LL: clear the stale lines this call (the host's count of calls per parity)
  __device__ size_t send_off(int p) const { return kBulk + size_t(p) * stride; }
  __device__ size_t recv_off(int p) const { return kBulk + size_t(2 + p) * stride; }
  __device__ Hdr* hdr() const { return reinterpret_cast<Hdr*>(base); }
};

// ---- device ------------------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long ld_relaxed_sys(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_sys(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// tests (RdmaAR::probe): block 0's thread 0 sums its phase times (globaltimer ns): [0] start (after the PDL wait) →
// doorbell rung, [1] rung → the peer's data in (LL: + the add), [2] → the end; [3] calls; [4] gaps end → next start
// ([5] the last end). One call in flight at a time, so plain adds.
__device__ __forceinline__ void stamp(const Args& a, int i, unsigned long long& t) {
  if (!a.stamp || blockIdx.x || threadIdx.x) return;
  const unsigned long long n = gtimer();
  if (i == 0) {
    if (a.stamp[5]) a.stamp[4] += n - a.stamp[5];
    a.stamp[3]++;
  } else {
    a.stamp[i - 1] += n - t;
  }
  if (i == 3) a.stamp[5] = n;
  t = n;
}

static __device__ void wait_flag(const Args& a, int p, int k, unsigned long long seq, bool nap) {
  const unsigned long long* f = &a.hdr()->flag[p][k].seq;
  if ((long long)(ld_relaxed_sys(f) - seq) < 0) {
    const unsigned long long t0 = gtimer();
    unsigned it = 0;
    while ((long long)(ld_relaxed_sys(f) - seq) < 0) {
      if (nap) __nanosleep(200);
      if (a.timeout_ns && (++it & 1023) == 0 && (long long)(gtimer() - t0) > a.timeout_ns) {
        printf("[rdma_ar] GPU wait timeout · call %llu chunk %d · flag %llu\n", seq, k, ld_relaxed_sys(f));
        __trap();
      }
    }
  }
  __threadfence_system();  // acquire: the data written before the flag is read after this
}

// rows of chunk k handled by this block: [e0, e1), multiples of 64 elements except at n
__device__ __forceinline__ void block_part(const Args& a, size_t c0, size_t c1, size_t& e0, size_t& e1) {
  const size_t per = ((c1 - c0 + gridDim.x - 1) / gridDim.x + 63) & ~size_t(63);
  e0 = min(c1, c0 + size_t(blockIdx.x) * per);
  e1 = min(c1, e0 + per);
}

__device__ __forceinline__ void copy_part(char* dst, const bf16* __restrict__ src, size_t e0, size_t e1, bool vec) {
  if (vec && e1 > e0) {
    const uint4* __restrict__ s = reinterpret_cast<const uint4*>(src + e0);
    uint4* d = reinterpret_cast<uint4*>(dst + 2 * e0);
    const size_t nv = (e1 - e0) >> 3;
    size_t i = threadIdx.x;
    for (; i + 3 * kThreads < nv; i += 4 * kThreads) {  // streaming (evict-first): keep compute's L2 working set
      const uint4 v0 = __ldcs(s + i), v1 = __ldcs(s + i + kThreads), v2 = __ldcs(s + i + 2 * kThreads),
                  v3 = __ldcs(s + i + 3 * kThreads);
      __stcs(d + i, v0), __stcs(d + i + kThreads, v1), __stcs(d + i + 2 * kThreads, v2), __stcs(d + i + 3 * kThreads, v3);
    }
    for (; i < nv; i += kThreads) __stcs(d + i, __ldcs(s + i));
    e0 += nv << 3;
  }
  bf16* d = reinterpret_cast<bf16*>(dst);
  for (size_t e = e0 + threadIdx.x; e < e1; e += kThreads) d[e] = src[e];
}

// One 32-bit word of each side. bf16 (F32 false): two elements, bf16(float(a) + float(b)) — one rounding of the exact
// fp32 sum = correctly rounded bf16 add (= NCCL's sum). fp32 (F32 true): one element, the fp32 add (= NCCL's 2-rank
// fp32 sum; commutative, so both ranks get the same bits). An fp32 call moves its bytes as twice as many bf16 slots:
// every chunk / block / line boundary is a multiple of 64 slots (or n), so no fp32 is ever split.
template <bool F32>
__device__ __forceinline__ uint32_t add2(uint32_t a, uint32_t b) {
  if constexpr (F32) return __float_as_uint(__fadd_rn(__uint_as_float(a), __uint_as_float(b)));
  __nv_bfloat162 x, y;
  memcpy(&x, &a, 4), memcpy(&y, &b, 4);
  const float2 fx = __bfloat1622float2(x), fy = __bfloat1622float2(y);
  const __nv_bfloat162 r = __floats2bfloat162_rn(__fadd_rn(fx.x, fy.x), __fadd_rn(fx.y, fy.y));
  uint32_t u;
  memcpy(&u, &r, 4);
  return u;
}
template <bool F32>
__device__ __forceinline__ uint4 add8(uint4 a, uint4 b) {
  return make_uint4(add2<F32>(a.x, b.x), add2<F32>(a.y, b.y), add2<F32>(a.z, b.z), add2<F32>(a.w, b.w));
}

// buf[e] += recv[e] for e in [e0, e1); recv is written by the NIC — plain loads (no read-only/nc path)
template <bool F32>
__device__ __forceinline__ void add_part(bf16* buf, const char* rcv, size_t e0, size_t e1, bool vec) {
  if (vec && e1 > e0) {
    uint4* b = reinterpret_cast<uint4*>(buf + e0);
    const uint4* r = reinterpret_cast<const uint4*>(rcv + 2 * e0);
    const size_t nv = (e1 - e0) >> 3;
    size_t i = threadIdx.x;
    for (; i + 3 * kThreads < nv; i += 4 * kThreads) {  // streaming (evict-first) like the copy
      const uint4 a0 = __ldcs(b + i), a1 = __ldcs(b + i + kThreads), a2 = __ldcs(b + i + 2 * kThreads),
                  a3 = __ldcs(b + i + 3 * kThreads);
      const uint4 r0 = __ldcs(r + i), r1 = __ldcs(r + i + kThreads), r2 = __ldcs(r + i + 2 * kThreads),
                  r3 = __ldcs(r + i + 3 * kThreads);
      __stcs(b + i, add8<F32>(a0, r0)), __stcs(b + i + kThreads, add8<F32>(a1, r1)),
          __stcs(b + i + 2 * kThreads, add8<F32>(a2, r2)), __stcs(b + i + 3 * kThreads, add8<F32>(a3, r3));
    }
    for (; i < nv; i += kThreads) __stcs(b + i, add8<F32>(__ldcs(b + i), __ldcs(r + i)));
    e0 += nv << 3;
  }
  if constexpr (F32) {  // whole fp32 words (e0, e1 even)
    uint32_t* bw = reinterpret_cast<uint32_t*>(buf);
    const uint32_t* rw = reinterpret_cast<const uint32_t*>(rcv);
    for (size_t w = e0 / 2 + threadIdx.x; w < e1 / 2; w += kThreads) bw[w] = add2<true>(bw[w], rw[w]);
    return;
  }
  const bf16* r = reinterpret_cast<const bf16*>(rcv);
  for (size_t e = e0 + threadIdx.x; e < e1; e += kThreads)
    buf[e] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(buf[e]), __bfloat162float(r[e])));
}

__device__ __forceinline__ void ring(const Args& a, int p, int k, size_t src, size_t dst, size_t bytes, long long flag,
                                     unsigned long long seq) {
  Db* d = &a.hdr()->db[p][k];
  d->src = src, d->dst = dst, d->bytes = bytes, d->flag = flag, d->last = (k == a.C - 1), d->mode = a.mode;
  st_release_sys(&d->seq, seq);  // release (system scope) covers the staging writes this thread has observed
}

// thread 0, after __syncthreads(): the last block to finish its part of chunk k rings the doorbell
static __device__ void publish(const Args& a, int p, int k, unsigned long long seq, unsigned parts) {
  if (parts > 1) {
    __threadfence();
    if (atomicAdd(&a.ctl->cnt[k], 1u) != parts - 1) return;
    a.ctl->cnt[k] = 0;
    __threadfence();
  }
  const size_t c0 = size_t(k) * a.chunk, b = 2 * (min(a.n, c0 + a.chunk) - c0);
  ring(a, p, k, a.send_off(p) + 2 * c0, a.recv_off(p) + 2 * c0, b, p * kMaxChunks + k, seq);
}

// the last block of the kernel records the call as issued (every block read ctl->seq before counting itself done)
__device__ __forceinline__ void finish(const Args& a, unsigned long long seq) {
  if (threadIdx.x == 0) {
    if (gridDim.x == 1) {
      a.ctl->seq = seq;
      return;
    }
    __threadfence();
    if (atomicAdd(&a.ctl->done, 1u) == gridDim.x - 1) a.ctl->done = 0, a.ctl->seq = seq;
  }
}

// P077: launched as a programmatic dependent, the grid waits for the preceding kernel before anything (counters, buf);
// launched normally the wait returns at once.
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // let a programmatic dependent launch now: it waits for this grid's completion (griddepcontrol.wait) before reading
  // the result, but can stream its own weights while this one waits on the network (no effect otherwise)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// the call's sequence number: P119 ar_host_seq — from the host (block 0 stores it for the large path's kernels, which
// read ctl->seq; nothing else reads it, so no grid count at the end); else ctl->seq + 1, advanced by finish()
__device__ __forceinline__ unsigned long long begin_seq(const Args& a) {
  if (a.seq) {
    if (blockIdx.x == 0 && threadIdx.x == 0) a.ctl->seq = a.seq;
    return a.seq;
  }
  __shared__ unsigned long long s_seq;
  if (threadIdx.x == 0) s_seq = a.ctl->seq + 1;
  __syncthreads();
  return s_seq;
}

// ---- a caller's kernel on the fused path (RdmaAR::rows_call): CTA m = row m of `ld` elements (a.buf: the rows), wl
// of them a row on the link (wire rows in the staging: wl = ld for an all-reduce; fewer when the caller sends part of
// a row — e.g. a reduced part and its own slot of a gathered part), rows grouped rpc to a chunk (the chunk's last CTA to finish its copy rings its doorbell —
// publish's count). The kernel: griddepcontrol.wait (pdl) → rows_begin → its row into rows_send → rows_wait → the
// peer's row at rows_recv, the sum add2 / add8 → rows_end. Every thread of the CTA calls rows_begin / rows_wait /
// rows_end.
struct RowsCall {
  Args a;
  int rows, ld, wl, rpc, rank;
};
__device__ __forceinline__ unsigned long long rows_begin(const RowsCall& d) { return begin_seq(d.a); }
__device__ __forceinline__ char* rows_send(const RowsCall& d, unsigned long long seq, size_t row) {
  return d.a.base + d.a.send_off(int(seq & 1)) + 2 * row * size_t(d.wl);
}
__device__ __forceinline__ const char* rows_recv(const RowsCall& d, unsigned long long seq, size_t row) {
  return d.a.base + d.a.recv_off(int(seq & 1)) + 2 * row * size_t(d.wl);
}
// after this CTA's row is in rows_send: the chunk's doorbell (its last CTA), the peer's chunk flag; the peer's row is
// readable after it
__device__ __forceinline__ void rows_wait(const RowsCall& d, unsigned long long seq, int row) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const int p = int(seq & 1), k = row / d.rpc;
    publish(d.a, p, k, seq, unsigned(min(d.rpc, d.rows - k * d.rpc)));
    wait_flag(d.a, p, k, seq, false);
  }
  __syncthreads();
}
__device__ __forceinline__ void rows_end(const RowsCall& d, unsigned long long seq) {
  if (d.a.seq && !d.a.stamp) return;  // (P119: nothing to count)
  __syncthreads();
  if (!d.a.seq) finish(d.a, seq);
}

}  // namespace rdma_dev

// Transport::rows_call's descriptor (core/transport.h; complete here only)
struct ArRowsDesc {
  rdma_dev::RowsCall c;
  bool pdl;  // launch the kernel as a programmatic dependent (P077 ar_pdl)
};

}  // namespace PLUS_NS
