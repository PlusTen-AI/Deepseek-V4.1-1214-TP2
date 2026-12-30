// gemm_e8_ws2.cuh — P1030 e8_ws (gemm_model().e8_ws, default off): the e8b prefill GEMM (gemm.h kGemmFp8e8, M ≥ 256,
// bf16 out without an epilogue op, ungrouped) on 256 × 128 tiles with the copies and the MMAs decoupled — the library's
// warp-specialized form (gemm_pfmx4.cuh k_pfmx4: a producer warpgroup, full / empty mbarrier rings) with P1007 tile's
// operand forms. Included by gemm_e8.cuh after gemm_e8_pf.cuh.
//
// Bitwise contract — every output element is the base kernel's: the same packed weights and 16-row tiles, the same MMA
// instruction with the same operands (swap-AB: weight tile = A, 8 tokens = B, the 128-block scale and the token's group
// scale as UE8M0), the k32 blocks of each K split chained in ascending order into one fp32 accumulator from 0, the
// fixed splits of the upload (L.split) summed v = p0, v += p1, … in split order (P1010 seq's order: tot = p0 when chain
// 0 ends, tot += p_z — here tot lives in the caller's workspace, each consumer thread's own slots, written and read by
// that thread: L2, dropped after the tile), bf16(v) RN at the store. Only the schedule differs:
//   · CTA = 256 weight rows × 128 tokens: 8 consumer warps (warp w: rows 64·(w >> 1), tokens 64·(w & 1) — P1007's
//     64 × 64 warp tile: 4 m16 × 8 n8 MMA tiles) + a producer warpgroup; setmaxnreg 224 / 56; ST ring stages of 64 k
//     (weights 16 tiles × 2 k32 blocks as packed, tokens [128][64 B] with P1007's XOR swizzle), a full and an empty
//     mbarrier each; 1 CTA an SM; 48 B staged a QMMA (P1007: 64);
//   · the scale words (4 k128 groups a word) read by each consumer lane from global memory one 512-k block ahead;
//   · persistent CTAs over the tiles (b, b + grid, …; the rings run on across tiles, so the producers fill the next
//     tile's stages under this tile's last stages and its store; one CTA a tile was slower but on o.swa at 2048 rows:
//     12-30 u2);
//   · the store straight from the accumulators: a fragment pair (rows g / g + 8 of an m16 tile, 8 tokens) rounded to
//     bf16, transposed with movmatrix, one shuffle, 8-byte stores (4 rows of a token a lane) — no shared memory.
// KO (tests only, PLUS_GEMM_E8WS_TEST_FORMS): 1 = no MMA (operand loads folded into a word), 2 = no copies (the
// producers arrive without copies), 4 = no store (the accumulators summed) — timing knockouts, outputs meaningless.
#pragma once
#include "kernels/latent/dev.cuh"

namespace PLUS_NS {
namespace ge8 {
namespace ws2 {

constexpr int BN = 256, BM = 128, KS = 64, ST = 4, NC = 256, NP = 128, NTH = NC + NP, RC = 224, RP = 56;
constexpr int AST = BN * KS, BST = BM * KS, STAGE = AST + BST, RING = ST * STAGE;  // 16 + 8 KB a stage
constexpr int OBAR = RING, SMEM = OBAR + 2 * ST * 8;
constexpr int kPart = BN * BM;  // floats of a CTA's running sum (split > 1)
static_assert(SMEM <= kSmemBlock && 2 * RC + RP == 3 * ((65536 / NTH) / 8 * 8) && STAGE % 128 == 0, "ws2 tile");

struct Args {
  const uint8_t* w;   // packed [npad/16][k/32][512 B]
  const uint8_t* ws;  // UE8M0 [npad/16][k/128]
  int n, k, split, tiles;  // tiles = npad / 16
  const uint8_t* xq;  // e4m3 [M][ld] (the predecessor's output: read after griddepcontrol.wait)
  const uint8_t* xs;  // UE8M0 [M][ld / 128]
  int ld, M, NT, MT, gm, ntile;
  bf16* y;
  int ldy;
  float* part;  // split > 1: [grid][kPart] running sums
};

// tile q → (token tile mt, weight tile nt): groups of gm token tiles sweep the weight tiles (P1007's raster)
__device__ __forceinline__ void tile_of(const Args& a, int q, int& mt, int& nt) {
  const int per = a.gm * a.NT, grp = q / per, fm = grp * a.gm, gm = min(a.MT - fm, a.gm), rem = q - grp * per;
  mt = fm + rem % gm, nt = rem / gm;
}
__device__ __forceinline__ uint32_t movt(uint32_t v) {  // 8 × 8 b16 transpose across the warp
  uint32_t r;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(v));
  return r;
}

template <int KO>
__global__ void __launch_bounds__(NTH, 1) k_ws2(Args a) {
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + OBAR);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int KB = a.k >> 5, KG = a.k >> 7, sld = a.ld >> 7, nst = KB >> 1;  // stages a tile (every chain)
  const int nsc = nst / a.split;                                           // stages a chain
  const int step = int(gridDim.x);
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; b++) latent::mb_init(&full[b], NP), latent::mb_init(&empty[b], NC / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  pdl_launch();

  if (warp >= NC / 32) {  // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC;
    // weight chunk p = pt + 128 i: tile (pt >> 6) + 2i, 16 B (pt & 63) of its stage's 1 KB; token chunk p = pt + 128 i:
    // token (pt >> 2) + 32 i, chunk pt & 3 (its swizzled slot the same for every i)
    const int wtl = pt >> 6, xr = pt >> 2, xc = pt & 3;
    const int xdst = AST + xr * KS + ((xc ^ ((xr >> 1) & 3)) << 4);
    const size_t wstep = (size_t)2 * KB * 512;
    int b = 0, n = 0;
    uint32_t ph = 0;  // issue n ≥ ST waits for the consumers' release of issue n − ST: parity (n / ST − 1) & 1
    bool waited = false;
    for (int q = blockIdx.x; q < a.ntile; q += step) {
      int mt, nt;
      tile_of(a, q, mt, nt);
      const int T0 = nt * (BN / 16), t0 = mt * BM;
      const uint8_t* wsrc = a.w + (size_t)(T0 + wtl) * KB * 512 + (pt & 63) * 16;
      const uint8_t* xsrc = a.xq + (size_t)(t0 + xr) * a.ld + xc * 16;
      for (int s = 0; s < nst; s++, n++) {
        if (n >= ST) latent::mb_wait(&empty[b], ph);
        uint8_t* d = sm + b * STAGE;
        if constexpr (KO & 2) {
          latent::mb_arrive(&full[b]);
        } else {
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const bool ok = T0 + wtl + 2 * i < a.tiles;
            cp16(d + pt * 16 + i * 2048, ok ? wsrc + i * wstep + (size_t)s * 1024 : a.w, ok);
          }
          if (!waited) pdl_wait(), waited = true;  // the first weights requested under the predecessor's tail
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const bool ok = t0 + xr + 32 * i < a.M;
            cp16(d + xdst + i * 32 * KS, ok ? xsrc + (size_t)i * 32 * a.ld + (size_t)s * KS : a.xq, ok);
          }
          latent::cp_arrive(&full[b]);
        }
        if (++b == ST) {
          b = 0;
          if (n >= 2 * ST - 1) ph ^= 1u;
        }
      }
    }
    cp_wait<0>();
    return;
  }

  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t = lane & 3, wr = warp >> 1, wt = warp & 1;
  const int aoff = wr * 4 * 1024 + lane * 16;  // + i·1024 + kk·512
  // ldmatrix: lane → matrix lane >> 3 (0: tile j lo, 1: tile j hi, 2: tile j+1 lo, 3: tile j+1 hi), row lane & 7
  const int lrow = wt * 64 + ((lane >> 4) << 3) + (lane & 7), lhi = (lane >> 3) & 1;
  const int nw = KB >> 4;  // 512-k scale words a tile
  pdl_wait();  // the activation scales (and the store after the predecessor)
  // this lane's scale words of tile q, word w: its 4 weight tiles' and its token g of each of its 8 n8 tiles
  auto ldw = [&](int q, int w, uint32_t (&wa)[4], uint32_t (&wb)[8]) {
    int mt, nt;
    tile_of(a, q, mt, nt);
    const int T = nt * (BN / 16) + wr * 4, tk = mt * BM + wt * 64 + g;
#pragma unroll
    for (int i = 0; i < 4; i++)
      wa[i] = T + i < a.tiles ? *reinterpret_cast<const uint32_t*>(a.ws + (size_t)(T + i) * KG + 4 * w) : 0u;
#pragma unroll
    for (int j = 0; j < 8; j++)
      wb[j] = tk + 8 * j < a.M ? *reinterpret_cast<const uint32_t*>(a.xs + (size_t)(tk + 8 * j) * sld + 4 * w) : 0u;
  };
  uint32_t wa[4], wb[8], na[4], nb[8];
  if (int(blockIdx.x) < a.ntile) ldw(blockIdx.x, 0, na, nb);
  float4* part = reinterpret_cast<float4*>(a.part) + (size_t)blockIdx.x * (kPart / 4) + warp * 32 * 32 + lane;  // + o·32
  uint32_t kf = 0;
  int b = 0;
  uint32_t ph = 0;  // full parity of buffer b
  float acc[4][8][4];
  for (int q = blockIdx.x; q < a.ntile; q += step) {
    int mt, nt;
    tile_of(a, q, mt, nt);
    const int r0 = nt * BN, t0 = mt * BM;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    for (int s = 0; s < nst; s++) {
      if ((s & 7) == 0) {  // a new 512-k block: its words (requested a block ahead), the next block's requested
#pragma unroll
        for (int i = 0; i < 4; i++) wa[i] = na[i];
#pragma unroll
        for (int j = 0; j < 8; j++) wb[j] = nb[j];
        const int w = (s >> 3) + 1;
        if (w < nw) ldw(q, w, na, nb);
        else if (q + step < a.ntile) ldw(q + step, 0, na, nb);
      }
      latent::mb_wait(&full[b], ph);
      const uint8_t* sa = sm + b * STAGE;
      const uint8_t* sb = sa + AST;
      const int sh = 8 * ((s >> 1) & 3);  // this stage's k128 group within the word
      uint32_t sfa[4], sfb[8];
#pragma unroll
      for (int i = 0; i < 4; i++) sfa[i] = (wa[i] >> sh) & 0xFFu;
#pragma unroll
      for (int j = 0; j < 8; j++) sfb[j] = (wb[j] >> sh) & 0xFFu;
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        uint4 A[4];
#pragma unroll
        for (int i = 0; i < 4; i++) A[i] = *reinterpret_cast<const uint4*>(sa + aoff + i * 1024 + kk * 512);
        uint32_t B[8][2];
#pragma unroll
        for (int jj = 0; jj < 8; jj += 2) {
          const int r = lrow + jj * 8, c = kk * 2 + lhi;
          ldsm_x4(B[jj][0], B[jj][1], B[jj + 1][0], B[jj + 1][1], sb + r * KS + ((c ^ ((r >> 1) & 3)) << 4));
        }
        if constexpr (KO & 1) {
#pragma unroll
          for (int i = 0; i < 4; i++) kf ^= A[i].x ^ A[i].y ^ A[i].z ^ A[i].w ^ sfa[i];
#pragma unroll
          for (int j = 0; j < 8; j++) kf ^= B[j][0] ^ B[j][1] ^ sfb[j];
        } else {
#pragma unroll
          for (int j = 0; j < 8; j++)
#pragma unroll
            for (int i = 0; i < 4; i++)
              mma_mx(acc[i][j], A[i].x, A[i].y, A[i].z, A[i].w, B[j][0], B[j][1], sfa[i], sfb[j]);
        }
      }
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&empty[b]);
      if (++b == ST) b = 0, ph ^= 1u;
      if (a.split > 1 && (s + 1) % nsc == 0 && s + 1 < nst) {  // chain z = (s + 1) / nsc − 1 ends: tot (= p0, += p_z)
        const bool first = s + 1 == nsc;
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
          for (int j = 0; j < 8; j++) {
            float4* p = part + (i * 8 + j) * 32;
            float4 v = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
            if (!first) {
              const float4 o = __ldcg(p);
              v = make_float4(o.x + v.x, o.y + v.y, o.z + v.z, o.w + v.w);
            }
            __stcg(p, v);
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
          }
      }
    }
    if (a.split > 1) {  // the last chain: v = tot + p_{S−1}; tot's lines dropped from L2 (no write-back)
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float4 o = __ldcg(part + (i * 8 + j) * 32);
          acc[i][j][0] = o.x + acc[i][j][0], acc[i][j][1] = o.y + acc[i][j][1];
          acc[i][j][2] = o.z + acc[i][j][2], acc[i][j][3] = o.w + acc[i][j][3];
        }
      __syncwarp();
      const char* base = reinterpret_cast<const char*>(part - lane);  // the warp's 16 KB: 128 lines, 4 a lane
#pragma unroll
      for (int l = 0; l < 4; l++) asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(base + (lane * 4 + l) * 128) : "memory");
    }
    if constexpr (KO & 4) {  // knockout: no store — one sum of the accumulators keeps the MMAs (a never-taken store)
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) sum += acc[i][j][0] + acc[i][j][1] + acc[i][j][2] + acc[i][j][3];
      if (sum == 1.25e-37f) a.y[0] = __float2bfloat16_rn(sum);
      continue;
    }
    if constexpr (KO & 1) acc[0][0][0] += __uint_as_float(kf & 0x3F000000u);
    // ---- the store: m16 tile i, n8 tile j → bf16 pairs (rows g / g + 8, tokens 2t, 2t + 1), transposed (token g,
    // rows 2t, 2t + 1 / 8 + 2t …), lanes t, t ^ 1 swap halves → 4 consecutive rows a lane: t even rows 2t … 2t + 3,
    // odd 2t + 6 … 2t + 9 ----
    const bool odd = t & 1;
    const int roff = odd ? 2 * t + 6 : 2 * t;
    const int rw = r0 + wr * 64 + roff, tw = t0 + wt * 64 + g;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t lo = movt(pack_bf16x2(acc[i][j][0], acc[i][j][1]));
        const uint32_t hi = movt(pack_bf16x2(acc[i][j][2], acc[i][j][3]));
        const uint32_t o = __shfl_xor_sync(0xffffffffu, odd ? lo : hi, 1);
        const int m = tw + 8 * j, r = rw + 16 * i;
        if (m < a.M && r < a.n)
          *reinterpret_cast<uint2*>(a.y + (size_t)m * a.ldy + r) = odd ? make_uint2(o, hi) : make_uint2(lo, o);
      }
  }
}

inline int g_gm = 0;  // tests: the raster group (0: the rule — 8 token tiles, P1007's GM)

template <int KO>
void launch(const Args& a, int grid, cudaStream_t s, bool pdl) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_ws2<KO>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(grid));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  int na = 0;
  if (pdl) {  // P1003: may start while the previous kernel runs (waits in the kernel)
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_ws2<KO>, a));
}

inline int g_all = 0;  // tests: take shapes the round rule below refuses
// can this path run (L, M, activation, workspace)? M ≥ 256, an ungrouped weight, n % 4 (4-row stores), chains of whole
// 512-k words (k % 512, (k / split) % 512), 512-byte activation rows (4-byte scale words), split > 1: the workspace —
// and is it the faster form? the persistent CTAs' last round of tiles ≥ 90 % full (12-30 test_gemmlib e8ws, A: the
// DSA gate 4096 × 3072 at 2048 rows, 256 tiles = 5.33 rounds on 48 SMs, P1007 0.366 → 0.399 ms; 10.67 / 4.0 / 21.3
// rounds faster)
inline bool ok(const GemmLin& L, int M, const XAct& x, long gx, long gs, const float* ws) {
  if (M < 256 || L.groups != 1 || gx || gs || L.n % 4 || L.k % 512 || L.split < 1 || (L.k / L.split) % 512) return false;
  if (x.ld % 512 || reinterpret_cast<uintptr_t>(x.q) % 16 || reinterpret_cast<uintptr_t>(x.s) % 4) return false;
  if (L.split > 1 && (!ws || reinterpret_cast<uintptr_t>(ws) % 16)) return false;
  const int nt = cdiv(L.n, BN) * cdiv(M, BM), g = std::min(nt, seq::sm_count()), r = cdiv(nt, g);
  return g_all || nt * 10 >= 9 * g * r;
}

// runs the call (false: it cannot — y's alignment, the workspace — and nothing was launched)
inline bool forward(const GemmLin& L, const XAct& x, int M, void* y, int ldy, float* ws, cudaStream_t s, bool pdl,
                    int ko) {
  if (ldy % 4 || reinterpret_cast<uintptr_t>(y) % 8) return false;
  Args a{};
  a.w = L.w, a.ws = L.s, a.n = L.n, a.k = L.k, a.split = L.split, a.tiles = L.npad / 16;
  a.xq = x.q, a.xs = x.s, a.ld = x.ld, a.M = M;
  a.NT = cdiv(L.n, BN), a.MT = cdiv(M, BM), a.ntile = a.NT * a.MT;
  a.gm = g_gm > 0 ? g_gm : 8;  // (12-30 u2: gate.swa M 2048 / 8192 gm 8 0.6285 / 2.4198, 16 0.6375 / 2.4594, all 0.6393 / 2.9858 ms)
  a.y = static_cast<bf16*>(y), a.ldy = ldy, a.part = ws;
  const int grid = std::min(a.ntile, seq::sm_count());
  if (L.split > 1 && (size_t)grid * kPart > (size_t)L.split * M * L.n) return false;  // within ws_part(L, M)
#if PLUS_GEMM_E8WS_TEST_FORMS
  if (ko) {
    if (ko == 1) launch<1>(a, grid, s, pdl);
    else if (ko == 2) launch<2>(a, grid, s, pdl);
    else launch<4>(a, grid, s, pdl);
    return true;
  }
#else
  (void)ko;
#endif
  launch<0>(a, grid, s, pdl);
  return true;
}

}  // namespace ws2
}  // namespace ge8
}  // namespace PLUS_NS
