// delta_pf.cuh — the delta-rule library's long-T prefill for product-form policies (delta.cuh: kUpd > 1, one k-head a
// v-head, a per-head gate, NC = 2): the plain dec_kernel's arithmetic value for value — the same conv, gate, β, l2norm
// and Gram expressions, the same per-token function (prod_token), the same norm sums in the same order — so core, o,
// S and the conv state are bitwise dec_kernel's for any rows (and a call split anywhere == one call: the state passes
// in fp32, the conv tail as the raw rows). Only the schedule differs (Qwen P2503's warp specialisation):
//   grid (H × 2, B), cluster 2 = the two V-slices of R = DV / 2 rows of one head, 512 threads:
//   • recurrence warps 0–7 hold the CTA's S slice [R, 128] fp32 in registers (dec_kernel's lane layout: warp wp rows
//     wp·RW + g + 4m, lane p the float4 columns p + 8j) and run the tokens of a chunk on a staged chunk; they meet the
//     producers only at chunk boundaries (named barriers), never the cluster;
//   • producer warps 8–15 run a chunk ahead: cp.async of the raw rows two chunks ahead (ring of 3), conv + silu, e^g,
//     β, the l2norm and Gram scalars of the next chunk into a double-buffered stage; one chunk behind, the gated
//     RMSNorm: this slice's Σx² goes to the peer CTA by st.async (DSMEM, an mbarrier with a tx count — no cluster
//     barrier a chunk), the sums are added in slice order, then the core stores.
//   • One cluster barrier at the start: the mbarrier inits are visible to the peer, and both CTAs hold the old q|k conv
//     state before cluster rank 0 overwrites it at the end.
// Chunk rows kPfTC (policy, default 8). Pending verify rows must be committed first (as for dec_kernel's plain form).
#pragma once
#include "kernels/delta/delta.cuh"

namespace PLUS_NS {
namespace delta {

constexpr int kPfRec = 256, kPfProd = 256, kPfThreads = kPfRec + kPfProd;  // recurrence | producer threads
constexpr int kPfBarFull = 1;  // +stage: producers → recurrence (stage ready, os[stage] free)
constexpr int kPfBarDone = 3;  // +stage: recurrence → producers (chunk done: os[stage] filled, stage consumed)
constexpr int kPfBarProd = 5;  // producer warps only

template <class P>
struct __align__(16) PfSmem {
  using K = Shape<P>;
  static constexpr int TC = OptPfTC<P>::v, U = K::U, R = K::R, CH = K::CH;
  alignas(16) bf16 xs[3][TC + 3][CH];   // raw rows t0−3 … t0+n−1 of the CTA's channels, ring of 3 (chunk j % 3)
  alignas(16) bf16 zs[4][TC][R];        // z of own rows, ring of 4 (the epilogue reads them a chunk after the conv)
  alignas(16) float qs[2][TC][kD], ks[2][TC][U * kD], vs[2][TC][U * R];  // stage: conv + silu (+ l2norm) outputs
  alignas(16) float eg[2][TC], sc[2][TC][K::NSC];                        // stage: e^g, β | Gram scalars
  alignas(16) bf16 os[2][TC][R];        // stage: bf16 o of the recurrence
  alignas(16) typename P::ConvW cws[CH][4];
  alignas(16) bf16 nw[R];
  uint32_t bws[3][TC][U], aws[3][TC];   // raw β / gate words, ring of 3 (with xs)
  float part[TC], rstd[TC], pin[2][TC];  // own Σx², 1/rms, the peer slice's Σx² (st.async), ring of 2
  alignas(8) unsigned long long pbar[2];  // pin[s] landed (tx bytes)
};

__device__ __forceinline__ void pf_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void pf_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ uint32_t pf_mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void pf_expect(unsigned long long* b, uint32_t bytes) {  // arrive + expect tx bytes
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pf_wait(const unsigned long long* b, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(smem_u32(b)), "r"(parity)
        : "memory");
  } while (!done);
}
__device__ __forceinline__ void pf_st_async(uint32_t raddr, float v, uint32_t rbar) {  // remote store + tx on its bar
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(raddr),
               "r"(__float_as_uint(v)), "r"(rbar)
               : "memory");
}

template <class P>
__global__ void __launch_bounds__(kPfThreads, 1)
    pf_kernel(Consts<P> w, In in, bf16* __restrict__ core, bf16* __restrict__ o_tap, State* const* __restrict__ states,
              const int* __restrict__ seq_start) {
  using K = Shape<P>;
  using Sm = PfSmem<P>;
  constexpr int TC = Sm::TC, U = K::U, R = K::R, CH = K::CH, RW = K::RW, RM = K::RM, DV = K::DV, QK = (1 + U) * kD;
  static_assert(U > 1 && K::HPK == 1 && K::NC == 2 && !P::kGateCh && TC <= kPfProd / 32,
                "delta_pf: product form, one k-head a v-head, two V-slices, a per-head gate, a row a producer warp");
  extern __shared__ __align__(16) unsigned char pf_raw[];
  Sm& sm = *reinterpret_cast<Sm*>(pf_raw);
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  const int cr = int(cl.block_rank()), h = blockIdx.x / 2, v0 = cr * R, b = blockIdx.y, tid = threadIdx.x;
  const int row0 = seq_start[b], T = seq_start[b + 1] - row0;
  if (T <= 0) return;  // uniform over the cluster: no barrier is reached
  const int nch = (T + TC - 1) / TC;
  auto nrows = [&](int j) { return min(TC, T - j * TC); };
  const State st = *states[b];
  auto chan = [&](int c) {  // local conv channel → channel of the rank's q|k|v (dec_kernel's, k-head = v-head)
    if (c < kD) return h * kD + c;
    if (c < QK) return K::KQ + h * U * kD + (c - kD);
    const int cv = c - QK;
    return K::KQ + K::KK + h * U * DV + (cv / R) * DV + v0 + cv % R;
  };
  const int pt = tid - kPfRec, pw = pt >> 5;  // producer thread / warp (valid if tid ≥ kPfRec)
  auto fetch = [&](int j) {  // producers: cp.async of chunk j's raw rows (x, β, gate: slot j % 3; z: j % 4)
    constexpr int XC = CH / 8, ZC = R / 8;
    const int t0 = j * TC, n = nrows(j), bx = j % 3, bz = j % 4, nx = (n + 3) * XC, nz = n * ZC;
    for (int i = pt; i < nx + nz + n * (U + 1); i += kPfProd) {
      if (i < nx) {
        const int r = i / XC, c = (i % XC) * 8, t = t0 - 3 + r;
        const bf16* x = t < 0 ? st.conv + size_t(3 + t) * K::QKV : in.qkv + size_t(row0 + t) * in.ld_qkv;
        cp16(&sm.xs[bx][r][c], x + chan(c));
      } else if (i < nx + nz) {
        const int r = (i - nx) / ZC, c = ((i - nx) % ZC) * 8;
        cp16(&sm.zs[bz][r][c], in.z + size_t(row0 + t0 + r) * in.ld_z + h * DV + v0 + c);
      } else {
        const int j2 = i - nx - nz;
        if (j2 < n * U) {
          const int r = j2 / U, u = j2 % U;
          cp4(&sm.bws[bx][r][u], in.beta + size_t(row0 + t0 + r) * in.ld_beta + ((h * U + u) & ~1));
        } else {
          const int r = j2 - n * U;
          cp4(&sm.aws[bx][r], in.g + size_t(row0 + t0 + r) * in.ld_g + (h & ~1));
        }
      }
    }
  };

  if (tid == 0) {
    for (int s = 0; s < 2; s++)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_u32(&sm.pbar[s])) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int s = 0; s < 2 && s < nch; s++) pf_expect(&sm.pbar[s], uint32_t(nrows(s) * 4));  // peer sums of 0, 1
  }
  __syncthreads();
  if (tid >= kPfRec) {
    constexpr int CPC = 16 / (4 * int(sizeof(typename P::ConvW))), NCW = CH / CPC;  // channels a 16-B copy
    const bf16* nwh = w.norm_w + (K::NWH ? h * DV : 0) + v0;
    for (int i = pt; i < NCW + R / 8; i += kPfProd) {
      if (i < NCW) cp16(&sm.cws[i * CPC][0], w.conv_w + size_t(chan(i * CPC)) * 4);
      else cp16(&sm.nw[(i - NCW) * 8], nwh + (i - NCW) * 8);
    }
    fetch(0);
    cp_commit();
    if (nch > 1) fetch(1);
    cp_commit();
    cp_wait<0>();  // chunk 0 (with the old conv state rows) has landed before the cluster barrier
  }
  __syncthreads();
  cl_arrive(), cl_wait();  // mbarrier inits visible cluster-wide; all old q|k conv state reads done

  if (tid < kPfRec) {
    // ---------------- recurrence warps: dec_kernel's S slice and per-token function ----------------
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 3, p = lane & 7, rb = wp * RW + g;
    float* Sg = st.S + (size_t(h) * DV + v0 + rb) * kD + p * 4;
    float4 S[RM][4];
#pragma unroll
    for (int m = 0; m < RM; m++)
#pragma unroll
      for (int j = 0; j < 4; j++) S[m][j] = __ldcs(reinterpret_cast<const float4*>(Sg + m * 512 + j * 32));
    for (int c = 0; c < nch; c++) {
      const int s = c & 1, n = nrows(c);
      pf_sync(kPfBarFull + s, kPfThreads);
      for (int i = 0; i < n; i++) {
        const float e = sm.eg[s][i];
        const float4 ee[4] = {make_float4(e, e, e, e), make_float4(e, e, e, e), make_float4(e, e, e, e),
                              make_float4(e, e, e, e)};
        float o[RM];
        prod_token<P, false>(S, sm.qs[s][i], sm.ks[s][i], ee, sm.sc[s][i], sm.vs[s][i], rb, p, nullptr, o);
        if (p == 0) {
#pragma unroll
          for (int m = 0; m < RM; m++) sm.os[s][i][rb + 4 * m] = __float2bfloat16_rn(o[m]);
        }
      }
      pf_arrive(kPfBarDone + s, kPfThreads);
    }
#pragma unroll
    for (int m = 0; m < RM; m++)
#pragma unroll
      for (int j = 0; j < 4; j++) __stcs(reinterpret_cast<float4*>(Sg + m * 512 + j * 32), S[m][j]);
    return;
  }

  // ---------------- producer warps ----------------
  const int lane = pt & 31;
  const float ga = __ldg(w.a + h), gdt = __ldg(w.dt_bias + h);
  const uint32_t peer_pin = pf_mapa(smem_u32(&sm.pin[0][0]), cr ^ 1), peer_bar = pf_mapa(smem_u32(&sm.pbar[0]), cr ^ 1);
  auto epilogue = [&](int e) {  // chunk e: Σx² exchange, gated RMSNorm, core stores (dec_kernel's expressions)
    const int s = e & 1, n = nrows(e), t0 = e * TC, bz = e % 4;
    pf_sync(kPfBarDone + s, kPfThreads);
    for (int i = pw; i < n; i += kPfProd / 32) {
      float a = 0.f;
      for (int r = lane; r < R; r += 32) {
        const float x = gate_in<P>(bf(sm.os[s][i][r]), bf(sm.zs[bz][i][r]));
        a = fmaf(x, x, a);
      }
      a = warp_sum(a);
      if (lane == 0) {
        sm.part[i] = a;
        pf_st_async(peer_pin + uint32_t((s * TC + i) * 4), a, peer_bar + uint32_t(s * 8));
      }
    }
    pf_sync(kPfBarProd, kPfProd);
    if (pt < n) {
      pf_wait(&sm.pbar[s], uint32_t(e >> 1) & 1u);
      const float mine = sm.part[pt], other = sm.pin[s][pt];
      float tot = 0.f;  // slice 0 first, as dec_kernel's loop over the cluster ranks
      tot += cr == 0 ? mine : other;
      tot += cr == 0 ? other : mine;
      sm.rstd[pt] = rsqrtf(tot / float(DV) + P::kNormEps);
    }
    pf_sync(kPfBarProd, kPfProd);  // pin[s] read: re-arm it for chunk e + 2 (the peer sends that after our e + 1)
    if (pt == 0 && e + 2 < nch) pf_expect(&sm.pbar[s], uint32_t(nrows(e + 2) * 4));
    for (int el = pt; el < n * R; el += kPfProd) {
      const int i = el / R, r = el % R;
      const size_t at = size_t(row0 + t0 + i) * (K::H * DV) + h * DV + v0 + r;
      const float o = bf(sm.os[s][i][r]);
      core[at] = __float2bfloat16_rn(gate_out<P>(o, bf(sm.zs[bz][i][r]), sm.rstd[i], bf(sm.nw[r])));
      if (o_tap) o_tap[at] = sm.os[s][i][r];
    }
  };

  for (int j = 0; j < nch; j++) {
    const int s = j & 1, bx = j % 3, n = nrows(j);
    pf_sync(kPfBarProd, kPfProd);  // slots of chunk j−1 (x, β, gate) / j−2 (z) no longer read by any producer thread
    if (j + 2 < nch) fetch(j + 2);
    cp_commit();  // one group an iteration (maybe empty): chunk j's group is the third newest
    cp_wait<2>();
    pf_sync(kPfBarProd, kPfProd);  // chunk j's raw rows visible to every producer thread
    for (int c = pt; c < CH; c += kPfProd) {  // conv1d + silu (dec_kernel's loop)
      float4 wc;
      if constexpr (std::is_same_v<typename P::ConvW, float>) {
        wc = *reinterpret_cast<const float4*>(sm.cws[c]);
      } else {
        wc = make_float4(bf(sm.cws[c][0]), bf(sm.cws[c][1]), bf(sm.cws[c][2]), bf(sm.cws[c][3]));
      }
      float x0 = bf(sm.xs[bx][0][c]), x1 = bf(sm.xs[bx][1][c]), x2 = bf(sm.xs[bx][2][c]);
      for (int i = 0; i < n; i++) {
        const float x3 = bf(sm.xs[bx][3 + i][c]);
        float y;
        if constexpr (P::kConv == Conv::fma) y = conv_silu_fma(x0, x1, x2, x3, wc);
        else y = conv_silu_bfp(x0, x1, x2, x3, wc);
        if (c < kD) sm.qs[s][i][c] = y;
        else if (c < QK) sm.ks[s][i][c - kD] = y;
        else sm.vs[s][i][c - QK] = y;
        x0 = x1, x1 = x2, x2 = x3;
      }
    }
    if (pt < n) sm.eg[s][pt] = decay<P>(word_bf(sm.aws[bx][pt], h), gdt, ga);
    for (int e = pt; e < n * U; e += kPfProd) {
      const int i = e / U, u = e % U;
      sm.sc[s][i][u] = beta_of<P>(word_bf(sm.bws[bx][i][u], h * U + u));
    }
    pf_sync(kPfBarProd, kPfProd);
    for (int i = pw; i < n; i += kPfProd / 32) l2_gram<P>(sm.qs[s][i], sm.ks[s][i], sm.sc[s][i], lane);
    pf_arrive(kPfBarFull + s, kPfThreads);
    if (j) epilogue(j - 1);
  }
  epilogue(nch - 1);
  {  // new conv state = x(T−3 … T−1) = rows n … n+2 of the last chunk (q|k by cluster rank 0, v rows by their owner)
    const int bx = (nch - 1) % 3, n = nrows(nch - 1);
    for (int i = pt; i < 3 * (CH / 8); i += kPfProd) {
      const int s = i / (CH / 8), c = (i % (CH / 8)) * 8;
      if (c >= QK || cr == 0)
        *reinterpret_cast<uint4*>(st.conv + size_t(s) * K::QKV + chan(c)) =
            *reinterpret_cast<const uint4*>(&sm.xs[bx][n + s][c]);
    }
  }
}

// One layer, B sequences (seq_start [B+1], states [B] device). Opts in to its shared memory on the first call (make
// that call outside a graph capture, e.g. at warm-up).
template <class P>
void launch_pf(const Consts<P>& w, const In& in, bf16* core, bf16* o_tap, State* const* states, const int* seq_start,
               int B, cudaStream_t s) {
  if (B <= 0) return;
  constexpr int smem = int(sizeof(PfSmem<P>));
  static_assert(smem <= kSmemBlock, "delta_pf: shared memory");
  static const bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(pf_kernel<P>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)attr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(P::kH * 2, B);
  cfg.blockDim = dim3(kPfThreads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, pf_kernel<P>, w, in, core, o_tap, states, seq_start));
}

}  // namespace delta
}  // namespace PLUS_NS
