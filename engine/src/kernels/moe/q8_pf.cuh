// q8_pf.cuh — the routed experts of a prompt chunk at the official precision (model.py linear 181–198: every quantized
// linear's input through act_quant — e4m3 with a UE8M0 power-of-two scale per 32-block along K, model.py:27
// fp8_block_size = 32; the FP4 experts W4A8): the up / down with e4m3 operands in fmt_exl3.cuh's 8-bit forms
// (Q = exl3::Q8FU: weights e4m3 of the fp16 mul1 value, the block-scale mma.m16n8k32 e4m3 × e4m3 → f32 with the
// activation rows' 32-block bytes as B's scales and 2^0 for the weights, summed in place over every k32 step from +0).
// A row's 4 scale bytes of a 128-block are one uint32 (byte i = k 32i … 32i + 31) in the 4-byte s slot of the
// layouts below. Ergo's form (models/ergo kernels/moe/p2952_q8.cuh: the decoded tile as the MMA's A, 8-row groups of
// members as B, 64-row items of the same plan) with the operands of this MoE. Included by moe.cu inside its anonymous
// namespace (G, ExpArgs, ldsm4, cp16, cp_*, pdl_*, fwht128, dn_finish, …).
//   rot8   xh8 row m − m0 (kRX8 bytes) = for w1 | w3: x = H128(y · suh) · 2^-3.5 in fp32 (rot4's operations, no fp16
//          step) → per 128-block the e4m3 bytes in q8_slot order + its scale word — once a member (k_rot's place: the up's CTAs of
//          one item would otherwise each redo two 5120-wide rotations)
//   up     CTA = (item, 128 of ni), warps 0–3 w1, 4–7 w3 of the same columns (the A16 pairing), 128-k chunks of both
//          operands' bytes and their s staged (2 stages); epilogue: g / u = F, up_finish's math in fp32 to
//          x = H128(a · suh2) · 2^-3.5 → xd8 row m (ni + 128 bytes): e4m3 bytes + a scale word per 128-block
//   down   CTA = (item, 256 of 5120), 128-k chunks of xd8 (4 stages), the rows' s table once; epilogue dn_finish (→ dq)
// Rows outside the item / the member range: staged as zeros (scale word 0), never stored. Operand copies by cp16 (no L2 hint:
// ptxas folded an L2-hinted cp.async's address into an LDGSTS with unset uniform registers — an illegal instruction on
// GB10, Ergo's compute-sanitizer 12-09). The raw probe (a.raw_up / raw_dn) stores F before the epilogue.
#pragma once

constexpr int kRX8 = 2 * H + 512;  // xh8 row: w1 | w3 operand bytes, then the scale words uint32 [2][40]
__host__ __device__ constexpr int q8_rd(int ni) { return ni + 128; }  // xd8 row: ni bytes, then scale words [ni / 128]

// the weight loads with an explicit L2 evict_normal policy (Ergo P2950 / p2952_q8.cuh)
__device__ __forceinline__ uint64_t q8_pol() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint4 q8_ldw(const uint32_t* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
  return v;
}
// byte offset of (row, 16-B piece) in an 8-bit stage [64][128 B]: piece XOR (row & 7) (ldmatrix of 8 rows: no conflict)
__device__ __forceinline__ int q8_at(int row, int piece) { return row * 128 + ((piece ^ (row & 7)) << 4); }
__device__ __forceinline__ void cp4(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 4 : 0));
}
// one 128-block of fp32 x (lane: k = 4·lane + j) → 128 bytes in q8_slot order at b (lanes l and l ^ 2 merge their bytes
// into the storage words: word t of a 16-group holds k 2t, 2t + 1, 2t + 8, 2t + 9) and its scale word at *sp: Q::scale
// per 32-block (lanes 8i … 8i + 7, amax over the 8), byte i the UE8M0 e of block i
template <class Q>
__device__ __forceinline__ void q8_store(const float (&x)[4], int lane, unsigned char* b, uint32_t* sp) {
  static_assert(Q::kB == 32, "act_quant's 32-block");
  float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
  for (int m = 4; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
  float inv, s;
  Q::scale(amax, inv, s);
  const uint32_t e = __float_as_uint(s) >> 23;
  const uint32_t sw = __shfl_sync(0xffffffffu, e, 0) | __shfl_sync(0xffffffffu, e, 8) << 8 |
                      __shfl_sync(0xffffffffu, e, 16) << 16 | __shfl_sync(0xffffffffu, e, 24) << 24;
  int sum = 0;
  const uint32_t P = Q::pack4(x, inv, sum);  // bytes = k 4·lane + 0 … 3
  const uint32_t O = __shfl_xor_sync(0xffffffffu, P, 2);
  const int u = lane & 3;
  const uint32_t wd = u < 2 ? __byte_perm(P, O, 0x5410) : __byte_perm(O, P, 0x7632);
  *reinterpret_cast<uint32_t*>(b + 16 * (lane >> 2) + 4 * (((u & 1) << 1) | (u >> 1))) = wd;
  if (lane == 0) *sp = sw;
}

// xh8 rows of members [m0, m1) (CTA = a member, warp = 10 of the 80 128-blocks)
template <class Q>
__global__ void __launch_bounds__(256) k_rot8(const bf16* __restrict__ y, const ExpArgs a, int m0, int m1) {
  pdl_wait();
  pdl_trigger();
  const int m = m0 + blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (m >= m1 || m >= a.info[2]) return;
  const int p = a.members[m], t = p / a.K, le = a.lid[p];
  const bf16* yr = y + size_t(t) * H;
  unsigned char* o = reinterpret_cast<unsigned char*>(a.xh) + size_t(m - m0) * kRX8;
  uint32_t* so = reinterpret_cast<uint32_t*>(o + 2 * H);
  for (int b = warp; b < 2 * (H / 128); b += 8) {
    const int mat = b >= H / 128, blk = b - mat * (H / 128);
    const half* su = (mat ? a.W.suh3 : a.W.suh1) + size_t(le) * H + blk * 128;
    float v[4], s[4];
    load4(yr + blk * 128 + 4 * lane, v);
    load4(su + 4 * lane, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kHad);
    q8_store<Q>(v, lane, o + mat * H + blk * 128, so + mat * (H / 128) + blk);
  }
}

// up_finish's math in fp32 (g, u: F of one row's 128 columns) → x = H128(a · suh2) · 2^-3.5 → xd8's block
template <class Q>
__device__ __forceinline__ void q8_up_finish(float (&g)[4], float (&u)[4], int lane, const half* sv1, const half* sv3,
                                             const half* su2, float w, unsigned char* xb, uint32_t* sp) {
  fwht128(g, lane);
  fwht128(u, lane);
  float s1[4], s3[4], s2[4], o[4];
  load4(sv1 + 4 * lane, s1);
  load4(sv3 + 4 * lane, s3);
  load4(su2 + 4 * lane, s2);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float gv = bf16r(__fmul_rn(__fmul_rn(g[j], kHad), s1[j]));
    float uv = bf16r(__fmul_rn(__fmul_rn(u[j], kHad), s3[j]));
    uv = fminf(fmaxf(uv, -kMoeSwiglu), kMoeSwiglu);
    gv = fminf(gv, kMoeSwiglu);
    const float sg = __fdiv_rn(gv, __fadd_rn(1.f, expf(-gv)));
    const float av = bf16r(__fmul_rn(w, __fmul_rn(sg, uv)));
    o[j] = __fmul_rn(av, s2[j]);
  }
  fwht128(o, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) o[j] = __fmul_rn(o[j], kHad);
  q8_store<Q>(o, lane, xb, sp);
}

template <bool UP>
struct Q8Shape {
  static constexpr int NOP = UP ? 2 : 1;                       // operands a stage (the up: w1 | w3)
  static constexpr int ST = UP ? 2 : 4;                        // stages (2 CTAs an SM)
  static constexpr int kStageB = NOP * 64 * 128;               // operand bytes a stage
  static constexpr int kStage = kStageB + (UP ? NOP * 64 * 4 : 0);  // + the up's scale words [2][64]
  static constexpr int kTab = UP ? 0 : (kMoeI / 128) * 64 * 4;  // the down's scale words [≤ 18 blocks][64 rows]
  static constexpr int kSmem = ST * kStage + kTab;              // up 33,792 B, down 37,376 B
  static constexpr int NC = UP ? 128 : 256;                     // a matrix's columns a CTA (8 warps)
  static constexpr int ES = NOP * NC + 4;                       // epilogue row stride (fp32), over the stages
  static constexpr int RP = 32, NB = NC / 128;
  static_assert(RP * ES * 4 <= kSmem && kSmem <= kSmemDefault, "q8 smem");
};
struct Q8Sm {
  int rm[64], rp[64], ra[64];
};
template <class Q, int K2, bool UP, int NI>
__device__ __forceinline__ void q8_run(const ExpArgs& a, const int2 mr, const int4 it, const uint32_t* wb,
                                       unsigned char* smem, Q8Sm& sm) {
  using GG = G<K2>;
  using SH = Q8Shape<UP>;
  constexpr int KT = GG::KT, GPC = 8 / KT, ST = SH::ST, NT = 256, kC = (UP ? H : NI) / 128;
  constexpr size_t kStride = size_t((UP ? NI : H) / 32) * GG::kGW;
  constexpr size_t kQ = UP ? moe_q_words(NI, K2) : 0;
  constexpr int RX = UP ? kRX8 : q8_rd(NI);
  constexpr int NPC = SH::NOP * 64 * 8;  // 16-B pieces a stage
  static_assert(NPC % NT == 0 && (UP ? H : NI) % 128 == 0 && (UP || kC <= kMoeI / 128), "chunks");
  unsigned char* Ys = smem;
  uint32_t* tab = reinterpret_cast<uint32_t*>(smem + ST * SH::kStage);
  float* ey = reinterpret_cast<float*>(smem);
  int* rm = sm.rm;
  int* rp = sm.rp;
  int* ra = sm.ra;
  const int le = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const int mat = UP ? warp >> 2 : 0, j = UP ? warp & 3 : warp, WM = UP ? 4 : 8;
  const uint64_t pol = q8_pol();
  const uint32_t* wg = wb + size_t(mat) * kQ + size_t(nb * WM + j) * GG::kGW + 4 * GG::hold(lane);
  uint4 wr[GPC];  // the chunk's weight words (chunk c + 1's loaded once tile 1 of chunk c is decoded)
#pragma unroll
  for (int q = 0; q < GPC; ++q) wr[q] = q8_ldw(wg + size_t(q) * kStride, pol);
  if (threadIdx.x < 64) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if (UP && (m < mr.x || m >= mr.y)) m = -1;
    rm[threadIdx.x] = m, rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    ra[threadIdx.x] = m >= 0 ? (UP ? (m - mr.x) : m) * RX : 0;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int ng = (it.z + 7) >> 3, nr = 8 * ng;  // 8-row groups, staged rows
  const unsigned char* A0 = UP ? reinterpret_cast<const unsigned char*>(a.xh) : reinterpret_cast<const unsigned char*>(a.xd);
  auto stage = [&](int c, int buf) {  // nr rows × 8 pieces of each operand (+ the up's s); rows without a member: 0
    unsigned char* S = Ys + buf * SH::kStage;
#pragma unroll
    for (int q = 0; q < NPC / NT; ++q) {
      const int s = q * NT + threadIdx.x, op = s >> 9, r = (s >> 3) & 63, seg = s & 7;
      if (r < nr) cp16(S + op * 8192 + q8_at(r, seg), A0 + size_t(ra[r]) + op * H + c * 128 + seg * 16, rm[r] >= 0);
    }
    if constexpr (UP) {
      if (threadIdx.x < 128) {
        const int op = threadIdx.x >> 6, r = threadIdx.x & 63;
        if (r < nr)
          cp4(S + SH::kStageB + 4 * threadIdx.x, A0 + size_t(ra[r]) + 2 * H + 4 * (op * (H / 128) + c), rm[r] >= 0);
      }
    }
    cp_commit();
  };
  if constexpr (!UP) {  // the rows' scale words of every block → tab [block][row] (read after the loop's first barrier)
    for (int i = threadIdx.x; i < nr * kC; i += NT) {
      const int r = i / kC, b = i - r * kC;
      tab[b * 64 + r] = rm[r] >= 0 ? *reinterpret_cast<const uint32_t*>(A0 + size_t(ra[r]) + NI + 4 * b) : 0u;
    }
  }
  float F[8][2][4] = {};  // [row group][column tile][4]
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kC) stage(s, s);
    else cp_commit();
  }
  for (int c = 0; c < kC; ++c) {
    cp_wait<ST - 2>();  // chunk c landed
    __syncthreads();    // visible to all; every warp done with chunk c − 1's buffer
    if (c + ST - 1 < kC) stage(c + ST - 1, (c + ST - 1) % ST);
    else cp_commit();
    const unsigned char* Sq = Ys + (c % ST) * SH::kStage + mat * 8192;
    const uint32_t* scl = UP ? reinterpret_cast<const uint32_t*>(Ys + (c % ST) * SH::kStage + SH::kStageB) + mat * 64
                             : tab + c * 64;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      uint32_t A[4][4];  // tile n's A fragments by k32 step: {T0.c0, T0.c1, T1.c0, T1.c1}
#pragma unroll
      for (int q = 0; q < GPC; ++q) {
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
          const int i = q * KT + kk, jj = i >> 1, h = i & 1;  // k tile i of the chunk: k32 step jj, T0 / T1
          Q::template grp<K2>(wr[q], kk, n, lane, A[jj][2 * h], A[jj][2 * h + 1]);
        }
        if (n == 1 && c + 1 < kC) wr[q] = q8_ldw(wg + size_t((c + 1) * GPC + q) * kStride, pol);
      }
#pragma unroll
      for (int gp = 0; gp < 4; ++gp) {
        if (2 * gp >= ng) break;
        const bool two = 2 * gp + 1 < ng;
        const int row = 16 * gp + (lane & 7) + ((lane >> 4) << 3);
        // B column g of group rg = activation row 8·rg + g: its scale word (mma_f8s's sfb), byte jj for k32 step jj
        const uint32_t w0 = scl[16 * gp + g], w1 = two ? scl[16 * gp + 8 + g] : 0u;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          uint32_t bx[4];
          ldsm4(bx, reinterpret_cast<const half*>(Sq + q8_at(row, 2 * jj + ((lane >> 3) & 1))));
          const uint32_t b0[2] = {bx[0], bx[1]}, b1[2] = {bx[2], bx[3]};
          Q::mma_s(F[2 * gp][n], A[jj], b0, exl3::kUe8m0One, w0 >> (8 * jj));
          if (two) Q::mma_s(F[2 * gp + 1][n], A[jj], b1, exl3::kUe8m0One, w1 >> (8 * jj));
        }
      }
    }
  }
  cp_wait<0>();
  // epilogue: passes of RP rows through ey [RP][ES] fp32 (the stages' memory; the up: w1 columns [0, NC), w3 [NC, 2 NC))
  constexpr int RP = SH::RP, ES = SH::ES, NC = SH::NC;
#pragma unroll
  for (int hf = 0; hf < 64 / RP; ++hf) {
    if (hf * RP >= nr) break;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < RP / 8; ++q)
#pragma unroll
      for (int n = 0; n < 2; ++n) {  // D[column][row]: column 16 n + g (+ 8), rows 2t, 2t + 1 of group hf·RP/8 + q
        const int col = mat * NC + j * 32 + n * 16 + g, row = 8 * q + 2 * t;
        const float(&d)[4] = F[hf * (RP / 8) + q][n];
        ey[row * ES + col] = d[0], ey[(row + 1) * ES + col] = d[1];
        ey[row * ES + col + 8] = d[2], ey[(row + 1) * ES + col + 8] = d[3];
      }
    __syncthreads();
    for (int x = warp; x < RP * SH::NB; x += 8) {
      const int r = x / SH::NB, b = x % SH::NB, row = hf * RP + r;
      if (row >= it.z) continue;
      const int m = rm[row];
      if (m < 0) continue;
      const int col = nb * NC + b * 128;
      if constexpr (UP) {
        float vg[4], vu[4];
#pragma unroll
        for (int z = 0; z < 4; ++z)
          vg[z] = Q::out(ey[r * ES + b * 128 + 4 * lane + z], 0.f),
          vu[z] = Q::out(ey[r * ES + NC + b * 128 + 4 * lane + z], 0.f);
        if (a.raw_up) {
          st4(a.raw_up + (size_t(m) * 2 + 0) * NI + col + 4 * lane, vg);
          st4(a.raw_up + (size_t(m) * 2 + 1) * NI + col + 4 * lane, vu);
        }
        unsigned char* xr = reinterpret_cast<unsigned char*>(a.xd) + size_t(m) * q8_rd(NI);
        q8_up_finish<Q>(vg, vu, lane, a.W.svh1 + size_t(le) * NI + col, a.W.svh3 + size_t(le) * NI + col,
                        a.W.suh2 + size_t(le) * NI + col, a.wts[rp[row]], xr + col,
                        reinterpret_cast<uint32_t*>(xr + NI) + col / 128);
      } else {
        float v[4];
#pragma unroll
        for (int z = 0; z < 4; ++z) v[z] = Q::out(ey[r * ES + b * 128 + 4 * lane + z], 0.f);
        if (a.raw_dn) st4(a.raw_dn + size_t(m) * H + col + 4 * lane, v);
        dn_finish(v, lane, a.W.svh2 + size_t(le) * H + col, a.dq + size_t(rp[row]) * H + col);
      }
    }
  }
}
template <class Q, bool UP, int NI>
__global__ void __launch_bounds__(256, 2) k_q8(const ExpArgs a, const int2 mr) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ Q8Sm sm;
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if (UP && (it.y + it.z <= mr.x || it.y >= mr.y)) return;
  const uint2 x = UP ? a.W.eu[it.x] : a.W.ed[it.x];
  const uint32_t* wb = (UP ? a.W.gu : a.W.d) + x.x;
  with_k2(int(x.y), [&](auto k) { q8_run<Q, decltype(k)::value, UP, NI>(a, mr, it, wb, smem, sm); });
}
