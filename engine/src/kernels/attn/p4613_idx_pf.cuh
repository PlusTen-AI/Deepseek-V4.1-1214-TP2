// p4613_idx_pf.cuh — P4613 idx_pf (included by indexer.cu after ScoreP): the indexer's plain-mode scores of a
// prefill-kind pass (indexer.h idx_run, IdxRun::prefill) in the form of Pico's prefill indexer (DeepSeekV4.1-Flash-Pico
// ds41f engine/kernels/prefill_index.cu, MIT, Copyright (c) 2026 Andy Shu — ported to this engine's 68-byte Fp4x32
// rows, its pass layout and its head-sum tree; NOTICE).
//
// The scores are k_score's, value for value (indexer.h's rule — model.py 556-558's dtypes): per head bf16(q_h · k)
// (e2m1 × e2m1, UE8M0 / 32, fp32 on the tensor cores), relu, × w_h rounded to bf16 (max / mul .bf16x2: the same
// roundings as rbf(fmaxf(rbf(d), 0) · w) — the product of two bf16 is exact before its one rounding), then the heads in
// k_score's fp32 tree: per 16-head half Σ_{g<8} (p_g + p_{g+8}) as ((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7)), half 0 + half 1,
// rounded to bf16; the block maxima of layer 20 alike (fmaxf over a block's entries < n). Only the schedule differs:
// k_score stages 4 rows of q and reloads the keys for every 4 rows; here a CTA keeps 256 entries of keys in registers
// as the MMA's A operand (16 entries a tile, two tiles a warp; mxf4nvf4 m16n8k64, two scales a row) and streams the
// pass's q rows through shared memory (8 rows a stage, two stages, cp.async), so the keys are read once a CTA and the
// queries once an entry block. A CTA's rows of another sequence reload the keys (CTA-uniform), never past the
// highest entry those rows score (the pool maps pages as entries are written).
#pragma once

namespace pf4613 {

constexpr int kT = 256, kW = kT / 32, kTiles = 2, kSPos = kW * kTiles * 16;  // 256 entries a CTA
constexpr int kSR = 8;    // q rows a stage
constexpr int kQS = 80;   // a head's q in shared memory: 64 code bytes, 4 scale bytes, pad (conflict-free B loads)
constexpr int kQW = kIdxRowBytes / 4;  // 17 words a head in the row layout

struct Sm {
  uint8_t q[2][kSR][kIdxHeads][kQS];
  float w[2][kSR][kIdxHeads];
  int n[2][kSR], slot[2][kSR];
  int lim;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
// D += A (16 × 64 e2m1, row) · B (64 × 8 e2m1, col), one UE8M0 scale a 32 of K (two a row: scale_vec::2X)
__device__ __forceinline__ void mma_fp4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
__device__ __forceinline__ uint32_t bf16x2_rn(float lo, float hi) {  // (lo, hi) → bf16x2, round to nearest even
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t relu_mul_bf16x2(uint32_t x, uint32_t w) {  // bf16(max(x, 0) · w), two at once
  uint32_t r, z = 0;
  asm("{.reg .b32 t; max.bf16x2 t, %1, %3; mul.rn.bf16x2 %0, t, %2;}" : "=r"(r) : "r"(x), "r"(w), "r"(z));
  return r;
}
__device__ __forceinline__ float lo_of(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float hi_of(uint32_t x) { return __uint_as_float(x & 0xFFFF0000u); }

// P4915 idx_pf_sel (the sampled bound, after HY4.1 P2114 / P2110): the pass's arguments beyond ScoreP — st the sample's
// page stride (idxsel sample_stride), Lk [rows][ldk] the sample's okeys (MODE 1), T0 [rows] the rows' bounds (k_t0s),
// cnt [rows] and ck / cg [rows][ld] the candidates (MODE 3: appended; cnt holds the sample's appends on entry)
struct SelP {
  int st = 0;
  uint32_t* Lk = nullptr;
  int ldk = 0;
  const uint64_t* T0 = nullptr;
  int* cnt = nullptr;
  uint32_t* ck = nullptr;
  int* cg = nullptr;
  long ld = 0;
};
// a row's index space (U its entries) and index j's entry: MODE 0 every entry (j itself), 1 the sample's (entries of
// pages ≡ 0 mod st: idxsel sample_lg), 3 the rest (idxsel ns_lg) — both monotone in j, so j < n ⇔ entry < U
template <int MODE>
__device__ __forceinline__ int idx_n(int U, int st) {
  if constexpr (MODE == 0) return U;
  else if constexpr (MODE == 1) return idxsel::sample_count(U, st);
  else return idxsel::ns_count(U, st);
}
template <int MODE>
__device__ __forceinline__ int idx_ent(int j, int st) {
  if constexpr (MODE == 0) return j;
  else if constexpr (MODE == 1) return idxsel::sample_lg(j, st);
  else return idxsel::ns_lg(j, st);
}

// grid (entry blocks of 256, row splits of rows_per_cta), 256 threads. Lane (g, t) of warp w, tile j: entries
// i0 + g (MMA row g) and i0 + 8 + g (row g + 8), i0 = base + 16(2w + j); its K bytes 4t + 16i of a row (dims 8t + 32i
// … +7: MMA k = 8t … of step i / 2, half i % 2 — scale group i), the same bytes of q as B (column g = head 8nt + g).
// MODE (P4915): 0 the fp32 scores at the entry (L, and Lb with POOL), 1 the sample's okeys at the sample index (Lk),
// 3 the entries outside the sample whose key64 (okey, entry) ≥ the row's T0 appended to its candidates (one ballot and
// one atomic a warp and row over its 32 entries) — the same scores in every mode.
template <bool POOL, int MODE = 0>
__global__ void __launch_bounds__(kT) k_score_pf(ScoreP p, int rows_per_cta, SelP q) {
  static_assert(MODE == 0 || MODE == 1 || MODE == 3, "modes 0, 1, 3");
  static_assert(!POOL || MODE == 0, "block maxima: mode 0");
  __shared__ __align__(16) Sm S;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int base = blockIdx.x * kSPos;
  const int ra = blockIdx.y * rows_per_cta, rb = min(p.rows_n, ra + rows_per_cta);
  if (ra >= rb) return;
  auto stage = [&](int rc, int st) {  // rows rc … of the pass: q (repacked to kQS a head), w, n, slot
    const int nr = min(kSR, rb - rc);
    const uint8_t* qs = p.q + (size_t)(p.r0 + rc) * (kIdxHeads * kIdxRowBytes);
    for (int i = tid; i < nr * kIdxHeads * kQW; i += kT) {
      const int hr = i / kQW, wd = i - hr * kQW;
      cp4(&S.q[st][0][0][0] + hr * kQS + 4 * wd, qs + 4 * i);
    }
    for (int i = tid; i < nr * kIdxHeads / 4; i += kT) cp16(&S.w[st][0][0] + 4 * i, p.w + (size_t)(p.r0 + rc) * kIdxHeads + 4 * i);
    if (tid < kSR) {
      int n = 0, sl = -1;
      if (tid < nr) {
        const CsaRow rw = p.rows[p.r0 + rc + tid];
        if (rw.slot >= 0) {
          const int U = (rw.pos + 1) / p.ratio;
          sl = rw.slot;
          n = U > kIdxTop ? idx_n<MODE>(U, q.st) : 0;
        }
      }
      S.n[st][tid] = n, S.slot[st][tid] = sl;
    }
  };
  stage(ra, 0);
  cp_commit();

  int kslot = -1;
  uint32_t ka[kTiles][4], kb[kTiles][4], sa[kTiles];
  for (int rc = ra, it = 0; rc < rb; rc += kSR, ++it) {
    const int st = it & 1, nr = min(kSR, rb - rc);
    cp_wait_all();
    __syncthreads();
    if (rc + kSR < rb) stage(rc + kSR, st ^ 1);
    cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int n = S.n[st][rr];
      if (base >= n) continue;  // CTA-uniform
      const int sl = S.slot[st][rr];
      if (sl != kslot) {  // this sequence's keys, entries below the highest n of its rows in [rc + rr, rb)
        if (tid == 0) S.lim = n;
        __syncthreads();
        for (int i = rc + rr + 1 + tid; i < rb; i += kT) {
          const CsaRow rw = p.rows[p.r0 + i];
          if (rw.slot == sl) atomicMax(&S.lim, idx_n<MODE>((rw.pos + 1) / p.ratio, q.st));
        }
        __syncthreads();
        const int lim = S.lim;
        __syncthreads();  // (S.lim read by all before a later reload writes it)
        const uint8_t* kbase = p.keys + sl * p.key_stride;
#pragma unroll
        for (int j = 0; j < kTiles; ++j) {
          const int i0 = base + (warp * kTiles + j) * 16, e0 = i0 + g, e1 = i0 + 8 + g;
          uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
#pragma unroll
          for (int i = 0; i < 4; ++i) ka[j][i] = kb[j][i] = 0u;
          if (e0 < lim) {
            const uint8_t* r = kbase + (size_t)idx_ent<MODE>(e0, q.st) * kIdxRowBytes;
#pragma unroll
            for (int i = 0; i < 4; ++i) ka[j][i] = __ldg(reinterpret_cast<const uint32_t*>(r + 4 * t + 16 * i));
            s0 = __ldg(reinterpret_cast<const uint32_t*>(r + 64));
          }
          if (e1 < lim) {
            const uint8_t* r = kbase + (size_t)idx_ent<MODE>(e1, q.st) * kIdxRowBytes;
#pragma unroll
            for (int i = 0; i < 4; ++i) kb[j][i] = __ldg(reinterpret_cast<const uint32_t*>(r + 4 * t + 16 * i));
            s1 = __ldg(reinterpret_cast<const uint32_t*>(r + 64));
          }
          sa[j] = (t & 1) ? s1 : s0;  // a lane supplies the scales of MMA row g + 8(t & 1)
        }
        kslot = sl;
      }
      float d[kTiles][4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint8_t* qh = &S.q[st][rr][nt * 8 + g][0];
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(qh + 4 * t);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(qh + 16 + 4 * t);
        const uint32_t b2 = *reinterpret_cast<const uint32_t*>(qh + 32 + 4 * t);
        const uint32_t b3 = *reinterpret_cast<const uint32_t*>(qh + 48 + 4 * t);
        const uint32_t qsc = *reinterpret_cast<const uint32_t*>(qh + 64);
#pragma unroll
        for (int j = 0; j < kTiles; ++j) {
          d[j][nt][0] = d[j][nt][1] = d[j][nt][2] = d[j][nt][3] = 0.f;
          mma_fp4(d[j][nt], ka[j][0], kb[j][0], ka[j][1], kb[j][1], b0, b1, sa[j] & 0xffffu, qsc & 0xffffu);
          mma_fp4(d[j][nt], ka[j][2], kb[j][2], ka[j][3], kb[j][3], b2, b3, sa[j] >> 16, qsc >> 16);
        }
      }
      uint32_t wpk[4];  // heads 8nt + 2t, 8nt + 2t + 1 as bf16x2 (w is a bf16 value: its high half)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float2 ww = *reinterpret_cast<const float2*>(&S.w[st][rr][nt * 8 + 2 * t]);
        wpk[nt] = (__float_as_uint(ww.y) & 0xFFFF0000u) | (__float_as_uint(ww.x) >> 16);
      }
      const int pr = rc + rr;
      if constexpr (MODE == 0) {
#pragma unroll
        for (int j = 0; j < kTiles; ++j) {
          const int i0 = base + (warp * kTiles + j) * 16;
          float sc[2];
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {  // hf 0: entry i0 + g (D rows g), 1: entry i0 + 8 + g
            uint32_t x[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) x[nt] = relu_mul_bf16x2(bf16x2_rn(d[j][nt][2 * hf], d[j][nt][2 * hf + 1]), wpk[nt]);
            float hsum[2];
#pragma unroll
            for (int hv = 0; hv < 2; ++hv) {  // half hv: heads 16hv … (nt 2hv, 2hv + 1); s_x = p_x + p_{x+8}
              const float sA = __fadd_rn(lo_of(x[2 * hv]), lo_of(x[2 * hv + 1]));  // s_{2t}
              const float sB = __fadd_rn(hi_of(x[2 * hv]), hi_of(x[2 * hv + 1]));  // s_{2t+1}
              float u = __fadd_rn(sA, sB);
              u = __fadd_rn(u, __shfl_xor_sync(0xffffffffu, u, 1));
              u = __fadd_rn(u, __shfl_xor_sync(0xffffffffu, u, 2));
              hsum[hv] = u;
            }
            sc[hf] = latent::rbf(__fadd_rn(hsum[0], hsum[1]));
          }
          const int e0 = i0 + g, e1 = i0 + 8 + g;
          {
            float* Lr = p.L + (size_t)pr * p.ldl;
            if (t == 0 && e0 < n) Lr[e0] = sc[0];
            if (t == 1 && e1 < n) Lr[e1] = sc[1];
          }
          if constexpr (POOL) {  // block maxima: blocks i0 / 8 (entries i0 + g) and i0 / 8 + 1 (i0 + 8 + g)
            float m0 = e0 < n ? sc[0] : -INFINITY, m1 = e1 < n ? sc[1] : -INFINITY;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
              m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
              m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
            }
            if (lane == 0) {
              float* Lbr = p.Lb + (size_t)pr * p.ldb;
              if (i0 < n) Lbr[i0 / 8] = m0;
              if (i0 + 8 < n) Lbr[i0 / 8 + 1] = m1;
            }
          }
        }
      } else {  // MODE 1 / 3: the same terms and tree, the quad's sums transposed — lane t ends with the entry of tile
        // t >> 1, half t & 1 (each sum (a + b) on one lane is (b + a) on its partner: fp32 adds commute, the same bits)
        uint32_t x[kTiles][2][4];
        float u[kTiles][2][2];  // [tile][entry half][head half]: this lane's s_{2t} + s_{2t+1}
#pragma unroll
        for (int j = 0; j < kTiles; ++j)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
              x[j][hf][nt] = relu_mul_bf16x2(bf16x2_rn(d[j][nt][2 * hf], d[j][nt][2 * hf + 1]), wpk[nt]);
#pragma unroll
            for (int hv = 0; hv < 2; ++hv) {
              const float sA = __fadd_rn(lo_of(x[j][hf][2 * hv]), lo_of(x[j][hf][2 * hv + 1]));
              const float sB = __fadd_rn(hi_of(x[j][hf][2 * hv]), hi_of(x[j][hf][2 * hv + 1]));
              u[j][hf][hv] = __fadd_rn(sA, sB);
            }
          }
        const bool o1 = t & 1, o2 = t & 2;
        float w[kTiles][2];  // xor 1: this lane keeps entry half t & 1 — (u_t + u_{t^1})
#pragma unroll
        for (int j = 0; j < kTiles; ++j)
#pragma unroll
          for (int hv = 0; hv < 2; ++hv) {
            const float mine = o1 ? u[j][1][hv] : u[j][0][hv], send = o1 ? u[j][0][hv] : u[j][1][hv];
            w[j][hv] = __fadd_rn(mine, __shfl_xor_sync(0xffffffffu, send, 1));
          }
        float z[2];  // xor 2: this lane keeps tile t >> 1 — ((u_0 + u_1) + (u_2 + u_3))
#pragma unroll
        for (int hv = 0; hv < 2; ++hv) {
          const float mine = o2 ? w[1][hv] : w[0][hv], send = o2 ? w[0][hv] : w[1][hv];
          z[hv] = __fadd_rn(mine, __shfl_xor_sync(0xffffffffu, send, 2));
        }
        const float v = latent::rbf(__fadd_rn(z[0], z[1]));  // half 0 + half 1, rounded to bf16
        const int ji = base + (warp * kTiles + (t >> 1)) * 16 + 8 * (t & 1) + g;  // this lane's entry index
        const uint32_t k = idxsel::okey(v);
        if constexpr (MODE == 1) {
          if (ji < n) q.Lk[(size_t)pr * q.ldk + ji] = k;
        } else {  // the warp's 32 entries once each: one ballot, one atomic a warp and row
          const int ent = idx_ent<MODE>(ji, q.st);
          const bool keep = ji < n && idxsel::key64(k, ent) >= __ldg(q.T0 + pr);
          const unsigned bal = __ballot_sync(0xffffffffu, keep);
          int at = 0;
          if (lane == 0 && bal) at = atomicAdd(q.cnt + pr, __popc(bal));
          at = __shfl_sync(0xffffffffu, at, 0);
          if (keep) {
            const long o = (size_t)pr * q.ld + at + __popc(bal & ((1u << lane) - 1));
            q.ck[o] = k, q.cg[o] = ent;
          }
        }
      }
    }
  }
}

}  // namespace pf4613

// the pass's plain-mode scores (and Lb when given) by k_score_pf: U = the highest row's entries
template <int MODE = 0>
inline void launch_score_pf(const ScoreP& p, int U, cudaStream_t s, const pf4613::SelP& q = pf4613::SelP{}) {
  using namespace pf4613;
  static const int nsm = [] {
    int d, v;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  if (p.rows_n <= 0 || U <= 0) return;
  const int nidx = MODE == 0 ? U : MODE == 1 ? idxsel::sample_count(U, q.st) : idxsel::ns_count(U, q.st);
  if (nidx <= 0) return;
  const int nblk = cdiv(nidx, kSPos);
  const int rch = cdiv(p.rows_n, kSR);  // ~8 CTAs an SM: split the rows when the entry blocks alone give too few
  const int ys = std::min(rch, std::max(1, cdiv(8 * nsm, nblk)));
  const int rpc = cdiv(rch, ys) * kSR;
  const dim3 grid(nblk, cdiv(p.rows_n, rpc));
  if constexpr (MODE != 0) k_score_pf<false, MODE><<<grid, kT, 0, s>>>(p, rpc, q);
  else if (p.Lb) k_score_pf<true><<<grid, kT, 0, s>>>(p, rpc, q);
  else k_score_pf<false><<<grid, kT, 0, s>>>(p, rpc, q);
  CUDA_CHECK(cudaGetLastError());
}
