// linear_mx8.cu — lin_forward_mx8 (linear.h): Meta muse-inference's MXFP8 prefill GEMM (nvfp4_mxfp8, act_dtype
// "mxfp8") on an NVFP4 Lin in form 2 — the activation quantized to MXFP8 per row and 32-k group and the NVFP4 weights
// converted to MXFP8 per 32-k group inside the kernel from the bytes the W4A16 kernels read (no copy), m16n8k32
// kind::mxf8f6f4.block_scale (e4m3 × e4m3, both ue8m0 scales in hardware), fp32 accumulate, y = bf16(acc) once (the
// weights carry the global scale: nothing scales the sums). The arithmetic of a (row, k32 block): linear_mx8.cuh.
//
// Order (fixed; muse's split-K order differs — free): every output is one chain over all K, the k32 blocks in ascending
// k straight into one fp32 accumulator from 0 (L.split, the W4A16 kernels' K split, is not read). MMA columns are
// independent and a row's operands come from its own x only, so a row's bits never depend on M, the tile or the other
// rows: batch- and chunk-invariant.
//
// Schedule — the GEMM library's verified MXFP8 prefill tile (gemm_pf.cuh P1101 k_pfmx: warp tiles of 4 m16 × 8 n8
// MMAs = 64 weight rows × 64 tokens, A as one 16-B shared load and B as one 8-B load a lane, grouped raster of 8 token
// tiles) with its operands made in the CTA: a CTA of BN = 64·WR weight rows × BM = 64·WC tokens runs R cp.async stages
// of one k32 block each (raw: the Lin's NVFP4 bytes as uploaded — 256 code + 32 scale bytes a 16-row tile — and the
// bf16 activation rows, 64 B a token, 16-B chunks swizzled) and two converted buffers (A fragments 512 B a tile + 16
// ue8m0; e4m3 rows 32 B a token, 8-B words swizzled, + ue8m0). Iteration s: wait for block s + 1, one barrier, issue
// block s + R, block s's MMAs from one converted buffer, then every thread converts block s + 1 into the other (a
// weight item = a row pair's 16-block, an activation item = half a token's block: mx8::wcvt / xcvt). The activation is
// quantized by each CTA of its token tile (linear.h: no workspace), so BN 256 halves that work per MMA against a
// 128-row tile. Tiles: 256 × 128 (8 warps, 90,368 B: one CTA an SM) when it makes a wave of GB10's 48 SMs, else
// 128 × 64 (2 warps). Same bits either way.
#include <cstdint>

#include "core/log.h"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_mx8.cuh"
#include "kernels/linear/linear_mx8.h"

namespace PLUS_NS {
namespace {
namespace mx8k {

constexpr int GM = 8;      // token tiles a raster group (gemm_pf.cuh)
constexpr int R = 5;       // cp.async stages of one k32 block: 4 in flight beside the one being converted
constexpr int kSms = 48;   // GB10
int g_force = -1;          // lin_mx8_force

template <int WR, int WC>
struct Cfg {
  static constexpr int BN = 64 * WR, BM = 64 * WC, NTH = 32 * WR * WC, TL = BN / 16;
  static constexpr int RW = TL * 256, RS = TL * 32, RX = BM * 64, RAW = RW + RS + RX;      // raw stage
  static constexpr int CW = TL * 512, CA = BN, CX = BM * 32, CB = BM, CONV = CW + CA + CX + CB;  // converted buffer
  static constexpr int LUT = 2 * 128 * 4, PIPE = R * RAW + 2 * CONV + LUT;
  static constexpr int YP = BN + 8, EPI = BM * YP * 2;  // epilogue tile [BM][BN + 8] bf16 (aliases the pipeline)
  static constexpr int SMEM = PIPE > EPI ? PIPE : EPI;
  static_assert(SMEM <= kSmemBlock && RAW % 16 == 0 && CONV % 16 == 0, "tile");
  static_assert(TL * 16 % NTH == 0 && BM * 2 % NTH == 0, "items in whole rounds (an activation pair's shuffle)");
};

struct Args {
  const uint8_t* w;  // L.w: codes [npad / 16][KB][256 B] (linear.cu nvfp4_upload)
  const uint8_t* s;  // L.s: scales [npad / 16][KB][32 B]
  const bf16* x;     // [M, K]
  bf16* y;           // [M, N]
  int M, N, K, KB, tiles, ntiles, mtiles;  // tiles = npad / 16
  int vec;           // y rows in 16-B stores
  float gs;          // L.mscale
};

template <int WR, int WC>
__global__ void __launch_bounds__(32 * WR * WC, 1) k_mx8(Args a) {
  using C = Cfg<WR, WC>;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wrow = warp / WC, wcol = warp - wrow * WC;
  // grouped raster: GM token tiles × every weight tile, weight tiles slow, token tiles fast inside a group
  const int per = GM * a.ntiles, grp = blockIdx.x / per, rem = blockIdx.x - grp * per;
  const int gm0 = grp * GM, gsz = min(GM, a.mtiles - gm0);
  const int mt = gm0 + rem % gsz, nt = rem / gsz;
  const int T0 = nt * C::TL, tok0 = mt * C::BM, KB = a.KB;

  float* ct = reinterpret_cast<float*>(sm + R * C::RAW + 2 * C::CONV);
  float* qt = ct + 128;
  mx8::lut(a.gs, ct, qt, tid, C::NTH);

  auto raw = [&](int slot) { return sm + slot * C::RAW; };
  auto conv = [&](int b) { return sm + R * C::RAW + b * C::CONV; };
  auto load = [&](int kb, int slot) {
    uint8_t* d = raw(slot);
    for (int p = tid; p < C::TL * 18; p += C::NTH) {  // 16 code pieces a tile, then 2 scale pieces a tile
      const bool sc = p >= C::TL * 16;
      const int q = sc ? p - C::TL * 16 : p, tl = sc ? q >> 1 : q >> 4, c = sc ? q & 1 : q & 15, T = T0 + tl;
      const bool ok = T < a.tiles;
      const size_t blk = (size_t)T * KB + kb;
      if (sc) gk::cp16(d + C::RW + tl * 32 + c * 16, ok ? a.s + blk * 32 + c * 16 : a.s, ok);
      else gk::cp16(d + tl * 256 + c * 16, ok ? a.w + blk * 256 + c * 16 : a.w, ok);
    }
    for (int p = tid; p < C::BM * 4; p += C::NTH) {  // a token's 4 chunks of 8 bf16 (zeros past M)
      const int r = p >> 2, c = p & 3, tok = tok0 + r;
      const bool ok = tok < a.M;
      gk::cp16(d + C::RW + C::RS + r * 64 + ((c ^ (r & 2)) << 4),
               ok ? a.x + (size_t)tok * a.K + kb * 32 + c * 8 : a.x, ok);
    }
  };
  auto convert = [&](int slot, int b) {
    const uint8_t* rw = raw(slot);
    uint8_t* cv = conv(b);
    for (int i = tid; i < C::TL * 16; i += C::NTH) {
      const int tl = i >> 4;
      mx8::wcvt(rw + tl * 256, rw + C::RW + tl * 32, cv + tl * 512, cv + C::CW + tl * 16, i & 15, ct, qt);
    }
    for (int i = tid; i < C::BM * 2; i += C::NTH)
      mx8::xcvt(rw + C::RW + C::RS, cv + C::CW + C::CA, cv + C::CW + C::CA + C::CX, i);
  };

  float acc[4][8][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  // a lane's word t of its token g + 8·(…) in the e4m3 rows (their swizzle (c ^ ((r >> 1) & 2)): r ≡ g mod 8)
  const int xo = (t ^ ((g >> 1) & 2)) << 3;
  auto mmas = [&](int b) {
    const uint8_t* cv = conv(b);
    const uint8_t* X = cv + C::CW + C::CA;
    uint32_t B0[8], B1[8], sb[8];
#pragma unroll
    for (int nj = 0; nj < 8; nj++) {
      const int r = wcol * 64 + nj * 8 + g;
      const uint2 v = *reinterpret_cast<const uint2*>(X + r * 32 + xo);
      B0[nj] = v.x, B1[nj] = v.y, sb[nj] = X[C::CX + r];
    }
#pragma unroll
    for (int mi = 0; mi < 4; mi++) {
      const int tl = wrow * 4 + mi;
      const uint4 A = *reinterpret_cast<const uint4*>(cv + tl * 512 + lane * 16);
      const uint32_t sa = cv[C::CW + tl * 16 + g + 8 * (lane & 1)];  // row g + 8·(lane & 1): scale_vec::1X's A scale
#pragma unroll
      for (int nj = 0; nj < 8; nj++) gk::mma_mx(acc[mi][nj], A.x, A.y, A.z, A.w, B0[nj], B1[nj], sa, sb[nj]);
    }
  };

  // block j is the j-th commit group (the prologue's R, then one an iteration, empty past the last block)
#pragma unroll 1
  for (int i = 0; i < R; i++) {
    if (i < KB) load(i, i);
    gk::cp_commit();
  }
  gk::cp_wait<R - 1>();
  __syncthreads();  // block 0 and the tables visible
  convert(0, 0);
#pragma unroll 1
  for (int s = 0; s < KB; s++) {
    gk::cp_wait<R - 2>();  // block s + 1 (this thread's copies)
    __syncthreads();       // … everyone's; block s converted; block s − 1's buffers and raw slot s % R free
    if (s + R < KB) load(s + R, s % R);
    gk::cp_commit();
    mmas(s & 1);
    if (s + 1 < KB) convert((s + 1) % R, (s + 1) & 1);
  }
  gk::cp_wait<0>();
  __syncthreads();

  // epilogue: C fragment c0 (w-row g, token 2t) c1 (g, 2t+1) c2 (g+8, 2t) c3 (g+8, 2t+1) → bf16 [token][w-row], then
  // 16-B rows of y
  bf16* Ys = reinterpret_cast<bf16*>(sm);
#pragma unroll
  for (int mi = 0; mi < 4; mi++)
#pragma unroll
    for (int nj = 0; nj < 8; nj++) {
      const int wr = wrow * 64 + mi * 16 + g, ar = wcol * 64 + nj * 8 + 2 * t;
      Ys[ar * C::YP + wr] = __float2bfloat16_rn(acc[mi][nj][0]);
      Ys[(ar + 1) * C::YP + wr] = __float2bfloat16_rn(acc[mi][nj][1]);
      Ys[ar * C::YP + wr + 8] = __float2bfloat16_rn(acc[mi][nj][2]);
      Ys[(ar + 1) * C::YP + wr + 8] = __float2bfloat16_rn(acc[mi][nj][3]);
    }
  __syncthreads();
  const int n0 = nt * C::BN;
  for (int p = tid; p < C::BM * (C::BN / 8); p += C::NTH) {
    const int r = p / (C::BN / 8), q = p - r * (C::BN / 8), m = tok0 + r, n = n0 + q * 8;
    if (m >= a.M || n >= a.N) continue;
    const bf16* src = Ys + r * C::YP + q * 8;
    bf16* dst = a.y + (size_t)m * a.N + n;
    if (a.vec) {
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else {
      for (int e = 0; e < 8 && n + e < a.N; e++) dst[e] = src[e];
    }
  }
}

template <int WR, int WC>
void launch(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s) {
  using C = Cfg<WR, WC>;
  static const bool init = [] {  // the shared-memory opt-in, once (as the GEMM library's launches)
    CUDA_CHECK(cudaFuncSetAttribute(k_mx8<WR, WC>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    return true;
  }();
  (void)init;
  Args a;
  a.w = static_cast<const uint8_t*>(L.w), a.s = L.s, a.x = x, a.y = y;
  a.M = M, a.N = L.n, a.K = L.k, a.KB = L.k / 32, a.tiles = L.npad / 16;
  a.ntiles = cdiv(L.npad, C::BN), a.mtiles = cdiv(M, C::BM);
  a.vec = L.n % 8 == 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0;
  a.gs = L.mscale;
  k_mx8<WR, WC><<<a.mtiles * a.ntiles, C::NTH, C::SMEM, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace mx8k
}  // namespace

void lin_forward_mx8(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s) {
  if (M <= 0) return;
  if (M > kMaxRows) qlog::fail("linear", "lin_forward_mx8: M %d > %d", M, kMaxRows);
  if (L.fmt != WMat::NVFP4 || L.nv_dec != 2 || !L.w || !L.s)
    qlog::fail("linear", "lin_forward_mx8: an NVFP4 Lin in muse's form 2 (lin_nvfp4_muse div) — format %d, form %d",
               L.fmt, L.nv_dec);
  // the range where linear_mx8.cuh's weight form is muse's bit for bit (a checkpoint's gs = 2688 / amax is far inside)
  if (!(L.mscale >= 0x1p-100f && L.mscale <= 0x1p100f))
    qlog::fail("linear", "lin_forward_mx8: global scale %g outside [2^-100, 2^100]", double(L.mscale));
  if (L.k % 32 || reinterpret_cast<uintptr_t>(x) & 15)
    qlog::fail("linear", "lin_forward_mx8: k %d not a multiple of 32 or x not 16-byte aligned", L.k);
  using namespace mx8k;
  const bool big = g_force >= 0 ? g_force == 1 : cdiv(M, Cfg<4, 2>::BM) * cdiv(L.npad, Cfg<4, 2>::BN) >= kSms;
  if (big) launch<4, 2>(L, x, y, M, s);
  else launch<2, 1>(L, x, y, M, s);
}

void lin_mx8_force(int cfg) { mx8k::g_force = cfg; }

}  // namespace PLUS_NS
