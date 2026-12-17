// engram.cu — Engram's device half (contract: engram.h): pack, wkv (the common format GEMM, MXFP8 W8A8), gate, wait.
#include "kernels/engram/engram.h"

#include <cstdio>
#include <vector>

#include "core/log.h"
#include "kernels/engram/pack_math.h"

namespace PLUS_NS {
namespace engram {
namespace {

// ---- pack: grid n, 192 threads — thread (cell c = t / 8, block b = t % 8) ----
__global__ void __launch_bounds__(192) k_pack(const uint8_t* __restrict__ rows, int world, int n,
                                              const uint8_t* __restrict__ live, uint8_t* __restrict__ q,
                                              uint8_t* __restrict__ qs) {
  const int p = blockIdx.x, c = threadIdx.x >> 3, b = threadIdx.x & 7;
  uint8_t* qd = q + size_t(p) * kK + c * kHeadDim + b * 32;
  uint8_t* sd = qs + size_t(p) * kKB + c * 8 + b;
  if (live && !live[p]) {
    *reinterpret_cast<uint4*>(qd) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(qd + 16) = make_uint4(0, 0, 0, 0);
    *sd = 127;
    return;
  }
  const int hw = kHeads / world, owner = (c % kHeads) / hw, j = (c / kHeads) * hw + (c % kHeads) % hw;  // cell_rec
  const uint8_t* rec = rows + ((size_t(owner) * n + p) * (kCols / world) + j) * kRowBytes;  // 8-byte aligned (264 = 8·33)
  alignas(16) uint8_t w[32];
  alignas(16) uint8_t o[32];
#pragma unroll
  for (int i = 0; i < 4; i++) *reinterpret_cast<uint2*>(w + 8 * i) = *reinterpret_cast<const uint2*>(rec + b * 32 + 8 * i);
  *sd = pack_block(w, rec[kWBytes + b], o);
  *reinterpret_cast<uint4*>(qd) = *reinterpret_cast<const uint4*>(o);
  *reinterpret_cast<uint4*>(qd + 16) = *reinterpret_cast<const uint4*>(o + 16);
}

// ---- gate: grid n, 640 threads — thread t owns dims 8t … 8t + 7 of every copy ----
constexpr int kGateThreads = kDim / 8;  // 640
constexpr int kGateWarps = kGateThreads / 32;  // 20

__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) f[2 * i] = __uint_as_float(w[i] << 16), f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    w[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i]))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i + 1]))) << 16);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ void __launch_bounds__(kGateThreads) k_gate(bf16* __restrict__ h, long ldh, const bf16* __restrict__ kv,
                                                       long kr, long kh, const float* __restrict__ wqk,
                                                       const uint8_t* __restrict__ live) {
  const int t = blockIdx.x, tid = threadIdx.x, d0 = tid * 8, lane = tid & 31, warp = tid >> 5;
  if (live && !live[t]) return;
  const bf16* kt = kv + long(t) * kr + long(d0 / kHalfD) * kh + (d0 % kHalfD);  // part q at + q · 2560
  bf16* ht = h + long(t) * ldh + d0;                                             // copy c at + c · 5120
  float hv[kHc][8], kk[kHc][8], vv[8];
  unpack8(*reinterpret_cast<const uint4*>(kt + kHc * kHalfD), vv);
  // sums: [c] Σh², [4 + c] Σk², [8 + c] Σ(h·w)·k — each a chain over the thread's 8 dims in order
  float acc[12];
#pragma unroll
  for (int c = 0; c < kHc; c++) {
    unpack8(*reinterpret_cast<const uint4*>(ht + c * kDim), hv[c]);
    unpack8(*reinterpret_cast<const uint4*>(kt + c * kHalfD), kk[c]);
    const float4 w0 = *reinterpret_cast<const float4*>(wqk + c * kDim + d0);
    const float4 w1 = *reinterpret_cast<const float4*>(wqk + c * kDim + d0 + 4);
    const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float sh = 0.f, sk = 0.f, sd = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      sh = __fadd_rn(sh, __fmul_rn(hv[c][e], hv[c][e]));
      sk = __fadd_rn(sk, __fmul_rn(kk[c][e], kk[c][e]));
      sd = __fadd_rn(sd, __fmul_rn(__fmul_rn(hv[c][e], w[e]), kk[c][e]));
    }
    acc[c] = sh, acc[4 + c] = sk, acc[8 + c] = sd;
  }
  __shared__ float red[12][kGateWarps];
#pragma unroll
  for (int i = 0; i < 12; i++) {
    float v = acc[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) red[i][warp] = v;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 12; i++) {
    float v = red[i][0];
#pragma unroll
    for (int w = 1; w < kGateWarps; w++) v = __fadd_rn(v, red[i][w]);
    acc[i] = v;
  }
  const float inv_n = 1.0f / float(kDim), c0 = 0.013975424859373685f;  // fl32(1/5120), fl32(5120^−½)
#pragma unroll
  for (int c = 0; c < kHc; c++) {
    const float rstd = __fmul_rn(__frsqrt_rn(__fadd_rn(__fmul_rn(acc[c], inv_n), kNormEps)),
                                 __frsqrt_rn(__fadd_rn(__fmul_rn(acc[4 + c], inv_n), kNormEps)));
    const float dot = __fmul_rn(__fmul_rn(acc[8 + c], rstd), c0);
    const float m = copysignf(__fsqrt_rn(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float g = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-m)));
    float o[8];
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = __fadd_rn(hv[c][e], __fmul_rn(g, vv[e]));
    *reinterpret_cast<uint4*>(ht + c * kDim) = pack8(o);
  }
}

// ---- wait: one thread ----
__device__ __forceinline__ uint64_t ld_acquire_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t gtimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__global__ void k_wait(const uint64_t* done, const uint64_t* want) {
  const uint64_t w = *want;
  if ((long long)(ld_acquire_sys(done) - w) >= 0) return;
  const uint64_t t0 = gtimer();
  unsigned it = 0;
  while ((long long)(ld_acquire_sys(done) - w) < 0) {
    __nanosleep(256);
    if ((++it & 4095) == 0 && gtimer() - t0 > 60000000000ull) {  // 60 s: the store is gone
      printf("[engram] GPU wait timeout: rows %llu, done %llu\n", (unsigned long long)w,
             (unsigned long long)ld_acquire_sys(done));
      __trap();
    }
  }
}

// the wkv row permutation: packed row i ← official row perm(i) (engram.h)
inline int perm_row(int i) {
  const int r = i / kHalfN, q = (i % kHalfN) / kHalfD, j = i % kHalfD;
  return (q < kHc ? q * kDim : kHc * kDim) + r * kHalfD + j;
}

}  // namespace

void pack(const uint8_t* rows, int world, int n, const uint8_t* live, uint8_t* q, uint8_t* qs, cudaStream_t s) {
  if (n <= 0) return;
  if (world < 1 || world > kMaxWorld || kHeads % world) qlog::fail("engram", "pack: world %d", world);
  k_pack<<<n, 192, 0, s>>>(rows, world, n, live, q, qs);
  CUDA_CHECK(cudaGetLastError());
}

Wkv wkv_make(const uint8_t* w, const uint8_t* s, const uint16_t* qw, const uint16_t* kw, bool full, int rank) {
  if (rank < 0 || rank > 1) qlog::fail("engram", "wkv: rank %d", rank);
  Wkv o;
  const int i0 = full ? 0 : rank * kHalfN, n = full ? kKvN : kHalfN;
  std::vector<uint8_t> pw(size_t(n) * kK), ps(size_t(n) * kKB);
  for (int i = 0; i < n; i++) {
    const int src = perm_row(i0 + i);
    std::memcpy(&pw[size_t(i) * kK], w + size_t(src) * kK, kK);
    std::memcpy(&ps[size_t(i) * kKB], s + size_t(src / 32) * kKB, kKB);  // the 32 × 32 block's scale on each of its rows
  }
  GemmLin L = gemm_make(kGemmMxfp8A8, n, kK, pw.data(), {ps.data()}, {n});
  if (L.split != 1) qlog::fail("engram", "wkv: K split %d (the kinds' bits are equal at split 1 only)", L.split);
  if (full) {
    o.full = L;
    for (int r = 0; r < 2; r++) {  // views: 800 16-row tiles a half (w: 192 k32 blocks × 512 B, s: 192 × 16 B a tile)
      GemmLin v = L;
      v.n = v.npad = kHalfN;
      v.w = L.w + size_t(r) * (kHalfN / 16) * kKB * 512;
      v.s = L.s + size_t(r) * (kHalfN / 16) * kKB * 16;
      o.half[r] = v;
    }
  } else {
    o.half[rank] = L;
    o.own_halves = true;
  }
  std::vector<float> p(size_t(kHc) * kDim);
  for (size_t i = 0; i < p.size(); i++) {
    const uint32_t a = uint32_t(qw[i]) << 16, b = uint32_t(kw[i]) << 16;
    float fa, fb;
    std::memcpy(&fa, &a, 4);
    std::memcpy(&fb, &b, 4);
    p[i] = fa * fb;  // exact: two 8-bit significands
  }
  CUDA_CHECK(cudaMalloc(&o.wqk, p.size() * 4));
  CUDA_CHECK(cudaMemcpy(o.wqk, p.data(), p.size() * 4, cudaMemcpyHostToDevice));
  return o;
}

void wkv_free(Wkv& w) {
  gemm_free(w.full);
  if (w.own_halves)
    for (auto& h : w.half) gemm_free(h);
  if (w.wqk) cudaFree(w.wqk);
  w = Wkv{};
}

void wkv_prefill(const Wkv& w, const uint8_t* q, const uint8_t* qs, int n, bf16* kv, GemmWs& ws, cudaStream_t s) {
  if (n <= 0) return;
  if (!w.full.w) qlog::fail("engram", "wkv_prefill: made without the full weight");
  GemmOut o;
  o.L = &w.full, o.y = kv, o.ldy = kKvN, o.epi = kEpiBf16;
  gemm(kGemmPrefill, o, gemm_aq(q, qs, kK), n, ws, s);
}

void wkv_decode(const Wkv& w, int rank, const uint8_t* q, const uint8_t* qs, int n, bf16* kvh, GemmWs& ws,
                cudaStream_t s) {
  if (n <= 0) return;
  if (!w.half[rank].w) qlog::fail("engram", "wkv_decode: no half of rank %d", rank);
  GemmOut o;
  o.L = &w.half[rank], o.y = kvh, o.ldy = kHalfN, o.epi = kEpiBf16;
  gemm(kGemmDec, o, gemm_aq(q, qs, kK), n, ws, s);
}

void gate(bf16* h, long ldh, KvView kv, const float* wqk, const uint8_t* live, int n, cudaStream_t s) {
  if (n <= 0) return;
  k_gate<<<n, kGateThreads, 0, s>>>(h, ldh ? ldh : long(kHc) * kDim, kv.p, kv.row, kv.half, wqk, live);
  CUDA_CHECK(cudaGetLastError());
}

void wait(const uint64_t* done, const uint64_t* want, cudaStream_t s) {
  k_wait<<<1, 1, 0, s>>>(done, want);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace engram
}  // namespace PLUS_NS
