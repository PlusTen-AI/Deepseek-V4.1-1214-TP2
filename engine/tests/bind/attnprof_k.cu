// attnprof_k.cu — diagnostic for test_attn.py decprof (not engine code): the latent library's decode
// kernel (kernels/latent/dec.cuh k_dec, copied line for line) on DSV4.1's policy (csa.cu CsaPol: this file includes
// csa.cu, the module "attnprof" builds it in place of csa.cu) with
//   ST  clock stamps: lane 0 of every warp writes (id, %clock) at each phase boundary; thread 0 writes the CTA's
//       globaltimer and clock64 at its start and its end (the SM clock), and its SM id
//   KO  knock-outs (timing only — outputs wrong): 1 no key reads (zero-filled cp.async, no address math), 2 no
//       expansion, 4 the ring row's address with an int % of the constant kWinRing (RingView::at's is a 64-bit %),
//       16 no __threadfence_block before the expansion's group barrier
#include "kernels/attn/csa.cu"

namespace PLUS_NS {
namespace {
using namespace latent;
constexpr int kStW = 1024;  // stamps a warp

__device__ __forceinline__ uint32_t pclk() {
  uint32_t c;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(c)::"memory");
  return c;
}
__device__ __forceinline__ unsigned long long pclk64() {
  unsigned long long c;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)::"memory");
  return c;
}
__device__ __forceinline__ unsigned long long pgt() {
  unsigned long long c;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(c)::"memory");
  return c;
}

#define STAMP(id)                                                           \
  do {                                                                      \
    if constexpr (ST) {                                                     \
      const uint32_t c_ = pclk();                                           \
      if (lane == 0 && ns < kStW) sp[2 * ns] = (id), sp[2 * ns + 1] = c_;   \
      ns++;                                                                 \
    }                                                                       \
  } while (0)

template <class Pol, bool ST, int KO>
__global__ void __launch_bounds__(256, 1) k_dec_prof(AttnP P, int G, float* ws, unsigned long long* hdr, uint32_t* stp) {
  using namespace dec;
  constexpr bool XP = false;
  using E = typename Pol::Exp;
  constexpr int QH = Pol::kQk / 2, KS = QH / 16, kRS = row_stride<Pol>();
  extern __shared__ __align__(16) uint8_t smraw[];
  Smem<Pol, XP>& S = *reinterpret_cast<Smem<Pol, XP>*>(smraw);
  pdl_launch();
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  uint32_t* const sp = stp + ((size_t)blockIdx.x * 8 + warp) * kStW * 2;
  int ns = 0;
  if constexpr (ST)
    if (tid == 0) {
      uint32_t smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      hdr[blockIdx.x * 8 + 0] = pgt(), hdr[blockIdx.x * 8 + 1] = pclk64(), hdr[blockIdx.x * 8 + 4] = smid;
    }
  STAMP(1);
  auto finish = [&]() {
    if constexpr (ST) {
      if (lane == 0 && ns < kStW) sp[2 * ns] = 0u;
      if (tid == 0) hdr[blockIdx.x * 8 + 2] = pgt(), hdr[blockIdx.x * 8 + 3] = pclk64();
    }
  };
  const int grp = warp >> 2, wg = warp & 3, gt = tid & 127;
  const int npr = Pol::pairs(P), pc = blockIdx.x % G, rp = blockIdx.x / G, pr = rp % npr, r = rp / npr;
  const int nch = Pol::chunks(P);
  const typename Pol::Row rw = Pol::row(P, r);
  const int hb = 32 * pr + 16 * grp, hs = 2 * pr + grp;
  float* const wrow = ws + (size_t)rp * (nch + 1) * kSlot;

  const int nt = wg >> 1, kh = wg & 1;
  uint32_t qb[KS][2];
  {
    const bf16* qr = Pol::q(P, r, hb + 8 * nt + g) + QH * kh + 2 * t;
#pragma unroll
    for (int kk = 0; kk < KS; kk++)
      qb[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk)),
      qb[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk + 8));
  }

  {
    const int e1 = Pol::width(P, rw);
    constexpr int kR = (Pol::kMaxList + 255) / 256;
    int codes[kR];
#pragma unroll
    for (int k = 0; k < kR; k++) codes[k] = k * 256 + tid < e1 ? Pol::code(P, rw, r, k * 256 + tid) : -1;
    int base = 0;
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int bb = k * 256;
      if (bb >= e1) break;
      const int i = bb + tid;
      const int code = codes[k];
      const unsigned bal = __ballot_sync(0xffffffffu, code >= 0);
      if (lane == 0) S.wcnt[warp] = __popc(bal);
      __syncthreads();
      int pre = base, tot = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pre += w < warp ? S.wcnt[w] : 0, tot += S.wcnt[w];
      pre += __popc(bal & ((1u << lane) - 1));
      if (code >= 0) S.key[pre] = code;
      if (i < e1 && i % Pol::kChunk == 0) S.cs[i / Pol::kChunk] = pre;
      __syncthreads();
      base += tot;
    }
    if (tid == 0) {
      for (int c = (e1 + Pol::kChunk - 1) / Pol::kChunk; c < nch; c++) S.cs[c] = base;
      S.cs[nch] = base;
      mb_init(&S.full[0], 128), mb_init(&S.full[1], 128);
      mb_fence_init();
    }
    __syncthreads();
  }
  STAMP(2);
  const int total = S.cs[nch];
  auto start = [&](int j) {
    if (j == 0) return 0;
    if (j >= G) return nch;
    const int k = (j * total + G - 1) / G;
    int c = 0;
    while (c < nch && S.cs[c] < k) c++;
    return c;
  };
  const int cb = start(pc), ce = start(pc + 1);
  if (pc > 0 && tid < 32)
    for (int c = cb; c < ce; c++)
      if (S.cs[c] == S.cs[c + 1]) wrow[(size_t)(1 + c) * kSlot + (tid >> 4) * kSlab + 16 * kV + (tid & 15)] = -INFINITY;

  int cc = cb;
  while (cc < ce && S.cs[cc] == S.cs[cc + 1]) cc++;
  int off = cc < ce ? S.cs[cc] : 0;
  auto keyp = [&](int code) -> const void* {
    if constexpr ((KO & 4) != 0)
      if (!(code & kCmpBit) && code < rw.p0)
        return P.a.ring.base + rw.slot * P.a.ring.stride + (size_t)(code % kWinRing) * kWinRowBytes;
    return Pol::key(P, rw, code);
  };
  auto issue = [&](int o, int n, int buf) {
    constexpr int RB = row_bytes_max<Pol>(), OFF = kRS * 2 - RB, NP = RB / 16;
    for (int i = gt; i < kKT * NP; i += 128) {
      const int kk = i / NP, p = i - kk * NP;
      const int code = kk < n ? S.key[o + kk] : -1;
      if (16 * p >= (code < 0 ? Pol::kRowBytes : row_bytes_of<Pol>(code))) continue;
      if constexpr ((KO & 1) != 0) {
        cp_async16(reinterpret_cast<uint8_t*>(&S.k[buf][kk][0]) + OFF + 16 * p, Pol::dummy(P), false);
      } else {
        const uint8_t* src = code >= 0 ? static_cast<const uint8_t*>(keyp(code)) + 16 * p
                                       : static_cast<const uint8_t*>(Pol::dummy(P));
        cp_async16(reinterpret_cast<uint8_t*>(&S.k[buf][kk][0]) + OFF + 16 * p, src, code >= 0);
      }
    }
    cp_arrive(&S.full[buf]);
  };
  auto expand = [&](int buf, int use, int o, int n) {
    mb_wait(&S.full[buf], use & 1);
    STAMP(20);
    if constexpr ((KO & 2) == 0)
      for (int kk = wg; kk < kKT; kk += 4) {
        if (kk < n && Pol::kind(S.key[o + kk])) Pol::expand2(&S.k[buf][kk][0], lane);
        else Pol::expand(&S.k[buf][kk][0], lane);
      }
    STAMP(22);
    if constexpr ((KO & 16) == 0) __threadfence_block();
    STAMP(23);
    bar_sync(3, 128);
    STAMP(21);
  };
  if (cc < ce && grp == 1) issue(off, min(kKT, S.cs[cc + 1] - off), 0);
  if (cc < ce && grp == 0) expand(0, 0, off, min(kKT, S.cs[cc + 1] - off));
  STAMP(3);

  float o[16][4], ac[16][4];
#pragma unroll
  for (int j = 0; j < 16; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f, ac[j][e] = 0.f;
  const int sh = wg + 4 * (lane >> 3), sl = lane & 7;
  float m = -INFINITY, l = 0.f, am = -INFINITY, al = 0.f;
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;
  if (cc < ce && grp == 1) bar_arrive(1, 256);

  for (int ti = 0; cc < ce; ti++) {
    STAMP(10);
    const int buf = ti & 1, n = min(kKT, S.cs[cc + 1] - off);
    const bool lastt = off + kKT >= S.cs[cc + 1];
    int ncc = cc, noff = off + kKT;
    if (lastt) {
      ncc = cc + 1;
      while (ncc < ce && S.cs[ncc] == S.cs[ncc + 1]) ncc++;
      noff = ncc < ce ? S.cs[ncc] : 0;
    }
    if (grp == 1 && ncc < ce) {
      if (ti > 0) bar_sync(bg, 128);
      STAMP(12);
      issue(noff, min(kKT, S.cs[ncc + 1] - noff), buf ^ 1);
      STAMP(11);
    }
    bar_sync(bt, 256);
    STAMP(13);
    {
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      if (n > 16) {
#pragma unroll
        for (int kk = 0; kk < KS; kk++)
#pragma unroll
          for (int mt = 0; mt < 2; mt++) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &S.k[buf][16 * mt + (lane & 15)][QH * kh + 16 * kk + (lane >> 4) * 8]);
            mma_bf16(acc[mt], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
          }
      } else {
#pragma unroll
        for (int kk = 0; kk < KS; kk++) {
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, &S.k[buf][(lane & 15)][QH * kh + 16 * kk + (lane >> 4) * 8]);
          mma_bf16(acc[0], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
        }
      }
      STAMP(25);
      const int hh = 8 * nt + 2 * t;
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int key = 16 * mt + g;
        S.s[grp][kh][hh][key] = acc[mt][0], S.s[grp][kh][hh + 1][key] = acc[mt][1];
        S.s[grp][kh][hh][key + 8] = acc[mt][2], S.s[grp][kh][hh + 1][key + 8] = acc[mt][3];
      }
    }
    STAMP(14);
    bar_arrive(bo, 256);
    bar_sync(bg, 128);
    STAMP(15);
    {
      float sc[4], p[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int j = sl + 8 * i;
        sc[i] = j < n ? __fmul_rn(__fadd_rn(S.s[grp][0][sh][j], S.s[grp][1][sh][j]), Pol::kScale) : -INFINITY;
      }
      float mx = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
      const float mn = fmaxf(m, mx);
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = E::ex(__fsub_rn(sc[i], mn));
      const float fac = E::ex(__fsub_rn(m, mn));
      float sum = __fadd_rn(__fadd_rn(p[0], p[2]), __fadd_rn(p[1], p[3]));
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, x));
      l = __fadd_rn(__fmul_rn(l, fac), sum);
      m = mn;
#pragma unroll
      for (int i = 0; i < 4; i++) S.p[grp][sh][sl + 8 * i] = __float2bfloat16_rn(p[i]);
      if (sl == 0) S.f[grp][sh] = fac;
      if (lastt) {
        if (pc == 0) {
          const Fold fd = fold_ml<E>(am, al, m, l);
          if (sl == 0) S.fa[grp][sh] = fd.fa, S.fb[grp][sh] = fd.fb, S.fm[grp][sh] = fd.mode;
        } else if (sl == 0) {
          float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
          w[16 * kV + sh] = m, w[16 * kV + 16 + sh] = l;
        }
        m = -INFINITY, l = 0.f;
      }
    }
    STAMP(16);
    bar_sync(bt, 256);
    STAMP(17);
    {
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < 16; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
      uint32_t pa[2][4];
#pragma unroll
      for (int ks = 0; ks < kKT / 16; ks++)
        ldsm_x4(pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], &S.p[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
#pragma unroll
      for (int jh = 0; jh < 2; jh++)
#pragma unroll
        for (int ks = 0; ks < kKT / 16; ks++)
#pragma unroll
          for (int j = 8 * jh; j < 8 * jh + 8; j++) {
            uint32_t b0, b1;
            ldsm_x2_t(b0, b1, &S.k[buf][16 * ks + (lane & 15)][128 * wg + 8 * j]);
            mma_bf16(o[j], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
          }
    }
    if constexpr (ST)  // the stamp after the P·V's results (a read of the last MMA's output waits for it)
      if (__float_as_uint(o[15][3]) == 0x7fc00001u && __float_as_uint(o[15][0]) == 0x7fc00003u) sp[0] = 0xFFFFFFFFu;
    STAMP(18);
    if (!(grp == 1 && ncc >= ce)) bar_arrive(bo, 256);
    if (lastt) {
      if (pc == 0) {
        const Fold f0 = {S.fa[grp][g], S.fb[grp][g], S.fm[grp][g]};
        const Fold f1 = {S.fa[grp][g + 8], S.fb[grp][g + 8], S.fm[grp][g + 8]};
#pragma unroll
        for (int j = 0; j < 16; j++) {
          ac[j][0] = fold_o(ac[j][0], o[j][0], f0), ac[j][1] = fold_o(ac[j][1], o[j][1], f0);
          ac[j][2] = fold_o(ac[j][2], o[j][2], f1), ac[j][3] = fold_o(ac[j][3], o[j][3], f1);
        }
      } else {
        float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
#pragma unroll
        for (int j = 0; j < 16; j++) {
          const int d = 128 * wg + 8 * j + 2 * t;
          __stcg(reinterpret_cast<float2*>(w + g * kV + d), make_float2(o[j][0], o[j][1]));
          __stcg(reinterpret_cast<float2*>(w + (g + 8) * kV + d), make_float2(o[j][2], o[j][3]));
        }
      }
#pragma unroll
      for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
      STAMP(19);
    }
    if (grp == 0 && ncc < ce) expand(buf ^ 1, (ti + 1) >> 1, noff, min(kKT, S.cs[ncc + 1] - noff));
    cc = ncc, off = noff;
  }
  STAMP(4);
  if (pc > 0) {
    finish();
    return;
  }
  if (G == 1) {
    bar_sync(bg, 128);
    if (sl == 0) Pol::dec_head(P, r, hs, sh, am, al, S.fa[grp][sh], S.fb[grp][sh], S.fm[grp][sh]);
    bar_sync(bg, 128);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int d = 128 * wg + 8 * j + 2 * t;
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const int h = g + 8 * hf;
        Pol::dec_out2(P, r, hs, h, d, ac[j][2 * hf], ac[j][2 * hf + 1], S.fa[grp][h], S.fb[grp][h], S.fm[grp][h]);
      }
    }
    STAMP(5);
    finish();
    return;
  }
  float* w = wrow + grp * kSlab;
  if (sl == 0) w[16 * kV + sh] = am, w[16 * kV + 16 + sh] = al;
  if (tid == 0) reinterpret_cast<int*>(wrow)[2 * kSlab] = ce;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = 128 * wg + 8 * j + 2 * t;
    __stcg(reinterpret_cast<float2*>(w + g * kV + d), make_float2(ac[j][0], ac[j][1]));
    __stcg(reinterpret_cast<float2*>(w + (g + 8) * kV + d), make_float2(ac[j][2], ac[j][3]));
  }
  STAMP(5);
  finish();
}
#undef STAMP

__global__ void __launch_bounds__(256, 1) k_dec_empty(AttnP P) {  // the launch of an 80 KB, 256-thread grid alone
  extern __shared__ __align__(16) uint8_t smraw[];
  if (threadIdx.x == 0 && P.M < 0) smraw[0] = 1;
}

template <bool ST, int KO, class Pol = CsaPol>
void launch(const AttnP& P, int M, int G, float* ws, unsigned long long* hdr, uint32_t* stp, cudaStream_t s) {
  constexpr int smem = int(sizeof(latent::dec::Smem<Pol, false>));
  static const bool init = [] {
    CUDA_CHECK(cudaFuncSetAttribute(k_dec_prof<Pol, ST, KO>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)init;
  k_dec_prof<Pol, ST, KO><<<M * G, 256, smem, s>>>(P, G, ws, hdr, stp);
  CUDA_CHECK(cudaGetLastError());
}

void fold(const AttnP& P, int M, float* ws, cudaStream_t s) {
  cudaLaunchConfig_t f = {};
  f.gridDim = dim3(M * 32);
  f.blockDim = dim3(128);
  f.stream = s;
  cudaLaunchAttribute fa[1];
  fa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  fa[0].val.programmaticStreamSerializationAllowed = 1;
  f.attrs = fa;
  f.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&f, latent::k_dec_fold<CsaPol>, P, ws));
}
}  // namespace

int dec_prof_pieces(int M, bool comp) { return pieces(M, comp ? kList / kWinList : 1); }

// var: 0 copy, 1 copy + stamps, 2 KO 1, 3 KO 2, 4 KO 4, 5 KO 1|2, 6 KO 16, 7 the fold alone (ws of an earlier call),
// 8 the empty grid alone (k_dec's launch shape), 10 the copy + stamps on P4616's policy (CsaPolD), 11 / 12 k_dec on
// P4616's part 1 / part 2 alone (G: csa_attn's pieces); G ≤ 0: csa_attn's pieces
void dec_prof(const CsaAttn& a, const CsaRow* rows, int M, int G, int var, float* ws, unsigned long long* hdr,
              uint32_t* stp, cudaStream_t s) {
  const AttnP P{a, rows, M, a.comp ? kList / kWinList : 1};
  if (G <= 0) G = pieces(M, P.nch);
  switch (var) {
    case 0: launch<false, 0>(P, M, G, ws, hdr, stp, s); break;
    case 1: launch<true, 0>(P, M, G, ws, hdr, stp, s); break;
    case 2: launch<false, 1>(P, M, G, ws, hdr, stp, s); break;
    case 3: launch<false, 2>(P, M, G, ws, hdr, stp, s); break;
    case 4: launch<false, 4>(P, M, G, ws, hdr, stp, s); break;
    case 5: launch<false, 3>(P, M, G, ws, hdr, stp, s); break;
    case 6: launch<false, 16>(P, M, G, ws, hdr, stp, s); break;
    case 7: if (G > 1) fold(P, M, ws, s); return;
    case 10: launch<true, 0, CsaPolD>(P, M, G, ws, hdr, stp, s); if (G > 1) fold(P, M, ws, s); return;  // P4616, stamped
    case 11: dec_launch<CsaPolK<1>>(P, M, ws, ~size_t(0), s); return;  // P4616 part 1 alone (resolved rows)
    case 12: dec_launch<CsaPolK<2>>(P, M, ws, ~size_t(0), s); return;  // P4616 part 2 alone (e2m1x2 widening)
    case 8: {
      constexpr int smem = int(sizeof(latent::dec::Smem<CsaPol, false>));
      static const bool init = [] {
        CUDA_CHECK(cudaFuncSetAttribute(k_dec_empty, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        return true;
      }();
      (void)init;
      k_dec_empty<<<M * G, 256, smem, s>>>(P);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    default: qlog::fail("attnprof", "var %d", var);
  }
  if (G > 1) fold(P, M, ws, s);
}

}  // namespace PLUS_NS
