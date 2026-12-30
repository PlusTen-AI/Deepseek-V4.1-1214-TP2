// p781_lin12_ws.cuh — P781 lin12_ws: P098's large-M work over P013's 12-bit copy — lin_forward of a Lin without a K
// split (bf16 out) and P778's GLU of a split gate / up pair (lin_forward_glu) — on 256 × 128 tiles with the copies and
// the MMAs decoupled: the format library's warp-specialized form (gemm_pfmx4.cuh k_pfmx4: a producer warpgroup, full /
// empty mbarrier rings, setmaxnreg) with P098's operand forms. Included by linear.cu inside its anonymous namespace
// (after linear_prefill.cuh: big::cpz; mma, p013::).
//
// Bitwise contract (P098's): every MMA is the decode kernel's instruction with identical operands — the 12-bit copy
// unpacked in registers to the exact bf16 bits (P098's half4: p013::unpack8's integer operations a k16 half at a time,
// then the tile's exception entries put back by p013::Exc in ascending k32 blocks), swap-AB (weight rows on the MMA M
// side), the same k → slot permutation (lane (g, t) holds k 8t … 8t + 7 of a k32 block: values 0–3 step 0, 4–7 step 1),
// the same chain (a split's k32 blocks ascending, k16 step 0 then 1, into one fp32 accumulator from 0), a K split's
// chains summed as the decode cluster does (v = P0, v += P1, …: P780's tot = P0, tot += Pz, v = tot + P(S−1)), the
// same output rounding (bf16 RN of v; P778: silu_mul's bf16(bf16(x / (1 + e^-x)) · u) on x = bf16(gate), u = bf16(up)).
// Only the schedule differs:
//   · CTA = 256 weight rows (16 tiles; the GLU: 128 gate rows + the same 128 of the up Lin) × 128 activation rows: 8
//     consumer warps (warp w: tiles 4·(w >> 1) …, activation rows 64·(w & 1) … — a 64 × 64 warp tile: 4 m16 × 8 n8 MMA
//     tiles, each tile's unpacked A used 8 times) + a producer warpgroup; setmaxnreg 224 / 56; ring stages of one k32
//     block (weights 16 tiles × 768 B as packed, activation rows [128][64 B] as P098 stages them; 4 stages, the GLU 3
//     beside its hand-over slots), a full and an empty mbarrier each; 1 CTA an SM; 40 B staged an MMA (P098's Small
//     tile: 80, Row: 56);
//   · persistent CTAs over the tiles (b, b + grid, …; the rings run on across tiles, so the next tile's stages land
//     under this tile's last ones and its store);
//   · the GLU's K split: the chains one after the other in the same warps, the running sum in local memory (indexed
//     through a runtime 0, P780's form: in registers beside the loop's it spilled 300+ B a thread inside the loop);
//   · the store straight from the accumulators: a fragment pair (rows g / g + 8, 8 activation rows) rounded to bf16,
//     transposed with movmatrix, one shuffle, 8-byte stores (4 weight rows of an activation row a lane); the GLU's up
//     warps hand their bf16 rows to the gate warp of the same columns through shared memory (lane-owned slots, two
//     named barriers a warp pair), the gate warp forms silu_mul and stores it the same way.
// KO (tests only, PLUS_LIN_TEST_FORMS): 1 = no MMA (operands folded into a word), 2 = no copies, 4 = no store.
// Not launched — retired with their measurements (12-30, results/runs/2026-12-30-hy41-r3/pflin; the kernel template
// keeps their branches, every launched instance is the measured code): P776's add in this store (lup add 3072 × 1536
// at 2048 / 8192 rows P098 0.305 / 1.144 → 0.359–0.363 / 1.266–1.429 ms — the rounds' stores and addend reads in lock
// step), fp32 outputs and the non-GLU K splits (router 512 × 3072 split 4 at 1024 rows 0.094 → 0.336, idx.proj 144 ×
// 3072 split 8 at 2048 0.109 → 0.337: 12–32 tiles), BM 64 tiles and a CTA a tile (slower on every shape: u1). (A
// rewrite without those branches — Args without the addend, y as bf16* — spilled 16 / 2008 B and ran slower, u5 / u6.)
#pragma once

namespace p781 {

using big::cpz;

constexpr int BN = 256, NC = 256, NP = 128, NTH = NC + NP, RC = 224, RP = 56;
constexpr int TB = p013::TB, WST = 16 * TB;
template <int BM, bool GLU>
struct Geo {  // ST ring stages (P778 at BM 128: 3 — the hand-over slots beside the ring)
  static constexpr int ST = GLU && BM == 128 ? 3 : 4;
  static constexpr int NJ = BM / 16, XST = BM * 64, STAGE = WST + XST, RING = ST * STAGE;  // 12 + BM / 16 KB a stage
  static constexpr int OX = RING, XCH = GLU ? 4 * 32 * 8 * NJ * 4 : 0;  // P778: 4 warp pairs × 32 lanes × 8·NJ words
  static constexpr int OBAR = OX + XCH, SMEM = OBAR + 2 * ST * 8;
  static_assert(SMEM <= kSmemBlock && STAGE % 128 == 0 && (BM == 64 || BM == 128), "p781 tile");
};
static_assert(2 * RC + RP == 3 * ((65536 / NTH) / 8 * 8), "p781 registers");

struct Args {
  const uint8_t* w;         // 12-bit copy: 768 B per (16-row tile, k32 block)
  const uint8_t* pb;        // row bases [npad]
  const uint32_t *xo, *xe;  // per tile first exception [tiles + 1], entries
  const bf16* x;            // [M, K]
  void* y;                  // [M, N]
  const bf16* add;          // P776: [M, N] (add_ld −1) or one row (0)
  long add_ld;
  int M, N, K, KB, tiles, NT, MT, gm, ntile;
  int kbs;       // k32 blocks a K split (KB: none)
  int zero = 0;  // a runtime 0: the running sum's local-memory index base (P780's: never given registers)
  // P778: the up Lin (same n, k, split) — the CTA's tiles 8 … 15 are its tiles of the gate's 8 … 15 columns' rows
  const uint8_t* w2 = nullptr;
  const uint8_t* pb2 = nullptr;
  const uint32_t *xo2 = nullptr, *xe2 = nullptr;
};

__device__ __forceinline__ void tile_of(const Args& a, int q, int& mt, int& nt) {  // P098's grouped raster
  const int per = a.gm * a.NT, grp = q / per, fm = grp * a.gm, gm = min(a.MT - fm, a.gm), rem = q - grp * per;
  mt = fm + rem % gm, nt = rem / gm;
}
// P098's half4: values 0–3 (or 4–7) of one row → bf16 pairs (v0, v1), (v2, v3)
__device__ __forceinline__ void half4(uint32_t lo, uint32_t x, uint32_t bb, uint32_t& p0, uint32_t& p1) {
  const uint32_t h = (x & 0x08080808u) * 15u + x + bb;
  p0 = __byte_perm(lo, h, 0x5140), p1 = __byte_perm(lo, h, 0x7362);
}
__device__ __forceinline__ uint32_t movt(uint32_t v) {  // 8 × 8 b16 transpose across the warp
  uint32_t r;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t pk2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t sa(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint64_t* b, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(sa(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(sa(b)) : "memory");
}
__device__ __forceinline__ void cp_arrive(uint64_t* b) {  // when this thread's earlier cp.async copies land
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra "
      "LAB_WAIT;\nDONE:\n}\n" ::"r"(sa(b)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bsync(int id) { asm volatile("bar.sync %0, 64;\n" ::"r"(id) : "memory"); }
__device__ __forceinline__ void barrive(int id) { asm volatile("bar.arrive %0, 64;\n" ::"r"(id) : "memory"); }

template <int BM, bool F32, bool ADD, bool GLU, bool SEQ, bool PER, int KO>
__global__ void __launch_bounds__(NTH, 1) kernel(Args a) {
  using G = Geo<BM, GLU>;
  constexpr int NJ = G::NJ, STAGE = G::STAGE;
  static_assert(!(GLU && (F32 || ADD)), "p781 forms");
  constexpr int ST = G::ST;
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + G::OBAR);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int KB = a.KB, step = PER ? int(gridDim.x) : a.ntile;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; b++) mb_init(&full[b], NP), mb_init(&empty[b], NC / 32);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (warp >= NC / 32) {  // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC;
    int b = 0, n = 0;
    uint32_t ph = 0;  // issue n ≥ ST waits for the consumers' release of issue n − ST
    for (int q = blockIdx.x; q < a.ntile; q += step) {
      int mt, nt;
      tile_of(a, q, mt, nt);
      const int m0 = mt * BM;
      if constexpr (ADD) {  // P776: this tile's addend rows asked of L2 now, read by the store ~a tile later
        const int m = m0 + pt, n0 = nt * BN;
        const long ald = a.add_ld < 0 ? long(a.N) : a.add_ld;
        const bf16* ap = a.add + size_t(m) * ald + n0;
        if (pt < BM && m < a.M && n0 < a.N && (ald || pt == 0) && reinterpret_cast<uintptr_t>(ap) % 16 == 0) {
          const uint32_t bytes = uint32_t(min(BN, a.N - n0) * 2);  // (n % 8: a multiple of 16)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(ap), "r"(bytes) : "memory");
        }
      }
      for (int kb = 0; kb < KB; kb++, n++) {
        if (n >= ST) mb_wait(&empty[b], ph);
        uint8_t* d = sm + b * STAGE;
        if constexpr (KO & 2) {
          mb_arrive(&full[b]);
        } else {
#pragma unroll
          for (int i = 0; i < WST / 16 / NP; i++) {  // weight chunk p: local tile l = p / 48, 16 B (p % 48) of its 768
            const int p = pt + NP * i, l = p / (TB / 16);
            const int T = GLU ? nt * 8 + (l & 7) : nt * 16 + l;
            const bool ok = T < a.tiles;
            const uint8_t* w = GLU && l >= 8 ? a.w2 : a.w;
            cpz(d + p * 16, w + (size_t(ok ? T : 0) * KB + kb) * TB + (p - l * (TB / 16)) * 16, ok);
          }
#pragma unroll
          for (int i = 0; i < G::XST / 16 / NP; i++) {  // activation chunk p: row p >> 2, 16 B (p & 3) of its block
            const int p = pt + NP * i, m = m0 + (p >> 2);
            cpz(d + WST + p * 16, a.x + size_t(min(m, a.M - 1)) * a.K + kb * 32 + (p & 3) * 8, m < a.M);
          }
          cp_arrive(&full[b]);
        }
        if (++b == ST) {
          b = 0;
          if (n >= 2 * ST - 1) ph ^= 1u;
        }
      }
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }

  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t = lane & 3, wr = warp >> 1, wt = warp & 1;
  const bool up2 = GLU && wr >= 2;  // P778: this warp's tiles are the up Lin's
  const uint8_t* pbw = up2 ? a.pb2 : a.pb;
  const uint32_t *xow = up2 ? a.xo2 : a.xo, *xew = up2 ? a.xe2 : a.xe;
  const int aoff = wr * 4 * TB;                                   // + i·TB: local tile 4wr + i
  const int boff = WST + (wt * (BM / 2) + g) * 64 + t * 16;      // + j·512: activation row wt·BM/2 + 8j + g
  uint32_t kf = 0;
  int b = 0;
  uint32_t ph = 0;
  bool first = true;  // P778: no hand-over pending yet
  float acc[4][NJ][4];
  // SEQ: the running sum in local memory (indexed through a.zero, a runtime 0: in registers beside the loop's it
  // spilled 300+ B a thread inside the loop, 12-30 u1 / u2) — written at a split's end, read at the next
  [[maybe_unused]] float4 tot[SEQ ? 4 * NJ : 1];
  [[maybe_unused]] const int z0i = SEQ ? a.zero : 0;
  for (int q = blockIdx.x; q < a.ntile; q += step) {
    int mt, nt;
    tile_of(a, q, mt, nt);
    const int T0 = GLU ? nt * 8 + (wr & 1) * 4 : nt * 16 + wr * 4, m0 = mt * BM;
    // this warp's tiles: row bases of rows g, g+8 and the exception cursors (tiles past the weight: none)
    uint32_t bb[4][2];
    p013::Exc ex[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int T = T0 + i;
      if (T < a.tiles) {
        bb[i][0] = pbw[16 * T + g] * 0x01010101u, bb[i][1] = pbw[16 * T + g + 8] * 0x01010101u;
        ex[i].init(xow, xew, T, 0, lane);
      } else {
        bb[i][0] = bb[i][1] = 0;
        ex[i].e = p013::kEnd, ex[i].nk = p013::kMaxKb, ex[i].w0 = ex[i].end = ex[i].i = 0;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    [[maybe_unused]] int kend = a.kbs;  // SEQ: the current split's end block
    for (int kb = 0; kb < KB; kb++) {
      mb_wait(&full[b], ph);
      const uint8_t* st = sm + b * STAGE;
      // tile i's block kb → its operands (lin_kernel's kPack12: A0 = {w0, w4, w1, w5}, A1 = {w2, w6, w3, w7}), the
      // block's exception entries put back (warp-uniform test), as lin_kernel's ex.apply on w[8]
      auto unpack = [&](int i, uint32_t (&A0)[4], uint32_t (&A1)[4]) {
        const uint4 RL = *reinterpret_cast<const uint4*>(st + aoff + i * TB + lane * 16);
        const uint2 RN = *reinterpret_cast<const uint2*>(st + aoff + i * TB + 512 + lane * 8);
        half4(RL.x, RN.x & 0x0F0F0F0Fu, bb[i][0], A0[0], A0[2]);
        half4(RL.z, RN.y & 0x0F0F0F0Fu, bb[i][1], A0[1], A0[3]);
        half4(RL.y, (RN.x >> 4) & 0x0F0F0F0Fu, bb[i][0], A1[0], A1[2]);
        half4(RL.w, (RN.y >> 4) & 0x0F0F0F0Fu, bb[i][1], A1[1], A1[3]);
        if (kb == int(ex[i].nk)) {
          uint32_t w[8] = {A0[0], A0[2], A1[0], A1[2], A0[1], A0[3], A1[1], A1[3]};
          ex[i].apply(xew, kb, lane, w);
          A0[0] = w[0], A0[2] = w[1], A1[0] = w[2], A1[2] = w[3];
          A0[1] = w[4], A0[3] = w[5], A1[1] = w[6], A1[3] = w[7];
        }
      };
      if constexpr (SEQ && BM == 64) {  // (the B fragments held, one tile's A at a time)
        uint4 B[NJ];
#pragma unroll
        for (int j = 0; j < NJ; j++) B[j] = *reinterpret_cast<const uint4*>(st + boff + j * 512);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          uint32_t A0[4], A1[4];
          unpack(i, A0, A1);
#pragma unroll
          for (int j = 0; j < NJ; j++) mma(acc[i][j], A0, B[j].x, B[j].y);  // k16 step 0
#pragma unroll
          for (int j = 0; j < NJ; j++) mma(acc[i][j], A1, B[j].z, B[j].w);  // then step 1
        }
      } else {
        uint32_t A0[4][4], A1[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++) unpack(i, A0[i], A1[i]);
#pragma unroll
        for (int jp = 0; jp < NJ / 2; jp++) {  // n8 tiles 2jp, 2jp + 1: step 0 of both, then step 1
          const uint4 B0 = *reinterpret_cast<const uint4*>(st + boff + (2 * jp) * 512);
          const uint4 B1 = *reinterpret_cast<const uint4*>(st + boff + (2 * jp + 1) * 512);
          if constexpr (KO & 1) {
            kf ^= B0.x ^ B0.y ^ B0.z ^ B0.w ^ B1.x ^ B1.y ^ B1.z ^ B1.w;
#pragma unroll
            for (int i = 0; i < 4; i++) kf ^= A0[i][0] ^ A0[i][1] ^ A0[i][2] ^ A0[i][3] ^ A1[i][0] ^ A1[i][3];
          } else {
#pragma unroll
            for (int i = 0; i < 4; i++) mma(acc[i][2 * jp], A0[i], B0.x, B0.y), mma(acc[i][2 * jp + 1], A0[i], B1.x, B1.y);
#pragma unroll
            for (int i = 0; i < 4; i++) mma(acc[i][2 * jp], A1[i], B0.z, B0.w), mma(acc[i][2 * jp + 1], A1[i], B1.z, B1.w);
          }
        }
      }
      __syncwarp();
      if (lane == 0) mb_arrive(&empty[b]);
      if (++b == ST) b = 0, ph ^= 1u;
      if constexpr (SEQ) {
        if (kb + 1 == kend && kb + 1 < KB) {  // split z = (kb + 1) / kbs − 1 ends: tot = P0, tot += Pz
          const bool z0 = kb + 1 == a.kbs;
          kend += a.kbs;
#pragma unroll
          for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++) {
              float4& q = tot[z0i + i * NJ + j];
              const float4 o = z0 ? make_float4(0.f, 0.f, 0.f, 0.f) : q;
              q = z0 ? make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3])
                     : make_float4(o.x + acc[i][j][0], o.y + acc[i][j][1], o.z + acc[i][j][2], o.w + acc[i][j][3]);
#pragma unroll
              for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
            }
        }
      }
    }
    if constexpr (SEQ) {  // the last split: v = tot + P(S−1)
      if (a.kbs < KB)
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
          for (int j = 0; j < NJ; j++) {
            const float4 q = tot[z0i + i * NJ + j];
            acc[i][j][0] = q.x + acc[i][j][0], acc[i][j][1] = q.y + acc[i][j][1];
            acc[i][j][2] = q.z + acc[i][j][2], acc[i][j][3] = q.w + acc[i][j][3];
          }
    }
    if constexpr (KO & 4) {  // knockout: no store
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) sum += acc[i][j][0] + acc[i][j][1] + acc[i][j][2] + acc[i][j][3];
      if (sum == 1.25e-37f) static_cast<float*>(a.y)[0] = sum;
      continue;
    }
    if constexpr (KO & 1) acc[0][0][0] += __uint_as_float(kf & 0x3F000000u);
    const bool odd = t & 1;
    const int mr = m0 + wt * (BM / 2) + g;  // + 8j: after the transpose, this lane's activation row
    if constexpr (GLU) {
      // up warp (wr 2, 3) → the gate warp wr − 2 of the same wt: pair pr's lane-owned slots [(i·NJ + j)·2 + h][lane]
      const int pr = (wr & 1) * 2 + wt;
      uint32_t* X = reinterpret_cast<uint32_t*>(sm + G::OX) + pr * (8 * NJ * 32) + lane;
      if (up2) {
        if (!first) bsync(5 + pr);  // the gate warp has read the previous tile's rows
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
          for (int j = 0; j < NJ; j++) {
            X[((i * NJ + j) * 2) * 32] = pk2(acc[i][j][0], acc[i][j][1]);  // u = bf16(up row), as silu_mul reads it
            X[((i * NJ + j) * 2 + 1) * 32] = pk2(acc[i][j][2], acc[i][j][3]);
          }
        barrive(1 + pr);
        first = false;
        continue;
      }
      bsync(1 + pr);  // the up rows of this tile are in X
      bf16* y = static_cast<bf16*>(a.y);
      const int nr = nt * 128 + (wr & 1) * 64 + (odd ? 2 * t + 6 : 2 * t);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          const uint32_t u01 = X[((i * NJ + j) * 2) * 32], u23 = X[((i * NJ + j) * 2 + 1) * 32];
          const float u[4] = {__uint_as_float(u01 << 16), __uint_as_float(u01 & 0xFFFF0000u), __uint_as_float(u23 << 16),
                              __uint_as_float(u23 & 0xFFFF0000u)};
          float o[4];
#pragma unroll
          for (int e = 0; e < 4; e++) {  // misc.cu k_silu_mul on the bf16-rounded rows (P098's epilogue)
            const float x = __bfloat162float(__float2bfloat16_rn(acc[i][j][e]));
            const float sl = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(x, __fadd_rn(1.f, expf(-x)))));
            o[e] = __fmul_rn(sl, u[e]);
          }
          const uint32_t lo = movt(pk2(o[0], o[1])), hi = movt(pk2(o[2], o[3]));
          const uint32_t r = __shfl_xor_sync(0xffffffffu, odd ? lo : hi, 1);
          const int m = mr + 8 * j, n = nr + 16 * i;
          if (m < a.M && n < a.N) *reinterpret_cast<uint2*>(y + size_t(m) * a.N + n) = odd ? make_uint2(r, hi) : make_uint2(lo, r);
        }
      barrive(5 + pr);  // X read: the up warp may write the next tile's
      continue;
    }
    const int n0 = nt * BN + wr * 64;  // + 16i + …: this warp's weight rows
    if constexpr (F32) {  // P098's store: c0 (row g, act 2t) c1 (g, 2t + 1) c2 (g + 8, 2t) c3 (g + 8, 2t + 1)
      float* y = static_cast<float*>(a.y);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const int n = n0 + i * 16 + g + (e & 2) * 4, m = m0 + wt * (BM / 2) + j * 8 + 2 * t + (e & 1);
            if (m < a.M && n < a.N) y[size_t(m) * a.N + n] = acc[i][j][e];
          }
    } else {
      // m16 tile i, n8 tile j → bf16 pairs (rows g / g + 8, activation rows 2t, 2t + 1), transposed (activation row g,
      // weight rows 2t, 2t + 1 / 8 + 2t …), lanes t, t ^ 1 swap halves → 4 consecutive weight rows a lane (t even:
      // 2t …, odd: 2t + 6 …); P776's addend the same way back
      bf16* y = static_cast<bf16*>(a.y);
      const int nr = n0 + (odd ? 2 * t + 6 : 2 * t);
      const long ald = a.add_ld < 0 ? long(a.N) : a.add_ld;
      [[maybe_unused]] uint2 avs[ADD ? 4 : 1][ADD ? NJ : 1];  // P776: every fragment's addend requested before any use
      if constexpr (ADD) {
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
          for (int j = 0; j < NJ; j++) {
            const int m = mr + 8 * j, n = nr + 16 * i;
            avs[i][j] = m < a.M && n < a.N ? *reinterpret_cast<const uint2*>(a.add + size_t(m) * ald + n) : make_uint2(0u, 0u);
          }
      }
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          const int m = mr + 8 * j, n = nr + 16 * i;
          const bool in = m < a.M && n < a.N;
          float v[4] = {acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]};
          if constexpr (ADD) {
            const uint2 av = avs[i][j];
            const uint32_t r = __shfl_xor_sync(0xffffffffu, odd ? av.x : av.y, 1);
            const uint32_t lo = movt(odd ? r : av.x), hi = movt(odd ? av.y : r);  // the fragments' addend pairs
            v[0] = __fadd_rn(__uint_as_float(lo << 16), v[0]), v[1] = __fadd_rn(__uint_as_float(lo & 0xFFFF0000u), v[1]);
            v[2] = __fadd_rn(__uint_as_float(hi << 16), v[2]), v[3] = __fadd_rn(__uint_as_float(hi & 0xFFFF0000u), v[3]);
          }
          const uint32_t lo = movt(pk2(v[0], v[1])), hi = movt(pk2(v[2], v[3]));
          const uint32_t o = __shfl_xor_sync(0xffffffffu, odd ? lo : hi, 1);
          if (in) *reinterpret_cast<uint2*>(y + size_t(m) * a.N + n) = odd ? make_uint2(o, hi) : make_uint2(lo, o);
        }
    }
  }
}

int g_ko = 0, g_gm = 0;      // tests: knockouts (PLUS_LIN_TEST_FORMS), the raster group (0: 8)
bool g_force_take = false;  // tests: the split-1 shapes the rule refuses (a partial last tile on few tiles)

inline int sms() {
  static int n = 0;
  if (!n) {
    int d = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
  }
  return n;
}

template <int BM, bool F32, bool ADD, bool GLU, bool SEQ, bool PER, int KO>
void launch(const Args& a, cudaStream_t s) {
  using G = Geo<BM, GLU>;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel<BM, F32, ADD, GLU, SEQ, PER, KO>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    G::SMEM));
    attr = true;
  }
  kernel<BM, F32, ADD, GLU, SEQ, PER, KO><<<std::min(a.ntile, sms()), NTH, G::SMEM, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

// does P781 take lin_forward(L) at M rows (bf16 out)? the patch on, a 12-bit copy without a K split, M > 64, n % 8
// (4-row stores), y 8-byte aligned — and a partial last 256-row tile (some of its warp rows idle: q_a ‖ kv_a's 1600
// rows) only where the tiles fill the SMs four times over (12-30 u1, A: 1600 × 3072 at 1024 / 2048 / 8192 rows P098
// 0.189 / 0.329 / 1.391 → 0.213 / 0.317 / 1.055 ms)
inline bool takes(const Lin& L, int M, const void* y) {
  if (!L.pk || L.split != 1 || M <= kDecodeRows || L.n % 8 || L.k % 32 || !patch::on(patch::lin12_ws)) return false;
  if (reinterpret_cast<uintptr_t>(y) % 8) return false;
  return g_force_take || L.npad % BN == 0 || cdiv(L.npad, BN) * cdiv(M, 128) >= 4 * sms();
}
// P778's GLU of a K-split gate / up pair (the shared expert's 768 × 3072 split 2)
inline bool glu_takes(const Lin& G, const Lin& U, int M, const void* y) {
  if (!G.pk || !U.pk || G.split < 2 || M <= kDecodeRows || G.n % 8 || G.k % 32 || (G.k / 32) % G.split ||
      !patch::on(patch::lin12_ws) || reinterpret_cast<uintptr_t>(y) % 8)
    return false;
  return U.n == G.n && U.k == G.k && U.split == G.split && U.npad == G.npad && G.npad % 64 == 0;
}

inline Args args(const Lin& L, const bf16* x, bf16* y, int M) {
  Args a{L.pk, L.pk_base, L.pk_xo, L.pk_x, x, y, nullptr, -1, M, L.n, L.k, L.k / 32, L.npad / 16};
  a.MT = cdiv(M, 128), a.kbs = L.k / 32 / L.split;
  a.gm = g_gm > 0 ? g_gm : 8;
  return a;
}

void forward(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s) {
  Args a = args(L, x, y, M);
  a.NT = cdiv(L.npad, BN), a.ntile = a.NT * a.MT;
#if PLUS_LIN_TEST_FORMS
  if (g_ko == 1) return launch<128, false, false, false, false, true, 1>(a, s);
  if (g_ko == 2) return launch<128, false, false, false, false, true, 2>(a, s);
  if (g_ko == 4) return launch<128, false, false, false, false, true, 4>(a, s);
#endif
  launch<128, false, false, false, false, true, 0>(a, s);
}

// gate / up → silu_mul rows [M, n] (bf16): 128 output columns a tile (their gate and up rows), the chains in turn
void forward_glu(const Lin& G, const Lin& U, const bf16* x, bf16* y, int M, cudaStream_t s) {
  Args a = args(G, x, y, M);
  a.NT = cdiv(G.npad, 128), a.ntile = a.NT * a.MT;
  a.w2 = U.pk, a.pb2 = U.pk_base, a.xo2 = U.pk_xo, a.xe2 = U.pk_x;
  launch<128, false, false, true, true, true, 0>(a, s);
}

}  // namespace p781
