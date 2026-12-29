// p4907_dec.cuh — P4907 dec_qrope: the decode kind of csa_attn takes q as wq_b wrote it (CsaAttn::q_raw; model.cc
// skips csa_q_rope on decode-kind steps). k_dec7 = latent dec.cuh k_dec copied line for line, its q fragments' dims 448 …
// rotated at the load with k_q_rope's arithmetic (bf16 values, rope2 at the row's table, bf16 RN) — one launch less a
// layer, the base's bits (test_attn p4907: q_rope + attn == attn on the unrotated q). Included by csa.cu inside its
// anonymous namespace (after CsaPolD and pieces()).
// (P4906 dec_fold — k_dec_fold with every load in one round — was here: same bits, not faster; retired, patches.tsv.)
#pragma once

namespace p4907 {
using namespace latent;

template <class Pol, bool QR>
__global__ void __launch_bounds__(dec::threads<Pol>(), 1) k_dec7(typename Pol::Params P, int G, float* ws) {
  constexpr bool XP = false;
  using namespace dec;
  using E = typename Pol::Exp;
  constexpr int QH = Pol::kQk / 2, KS = QH / 16, kRS = row_stride<Pol>();
  using K = Sh<Pol>;  // the shape constants (static members: function-local constants perturb NVVM's code order)
  extern __shared__ __align__(16) uint8_t smraw[];
  Smem<Pol, XP>& S = *reinterpret_cast<Smem<Pol, XP>*>(smraw);
  pdl_launch();  // the fold kernel may become resident; it waits for this grid's completion
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 2, wg = warp & 3, gt = tid & 127;
  const int npr = Pol::pairs(P), pc = blockIdx.x % G, rp = blockIdx.x / G, pr = rp % npr, r = rp / npr;
  const int nch = Pol::chunks(P);
  const typename Pol::Row rw = Pol::row(P, r);
  const int hb = K::HC * pr + 16 * grp, hs = K::NG * pr + grp;  // the group's first head, its 16-head set
  float* const wrow = ws + (size_t)rp * (nch + 1) * kSlot;

  const int nt = wg >> 1, kh = wg & 1;  // QK: heads 8nt … of the group, dims QH·kh …
  uint32_t qb[KS][2];
  {
    const bf16* qr = Pol::q(P, r, hb + 8 * nt + g) + QH * kh + 2 * t;
#pragma unroll
    for (int kk = 0; kk < KS; kk++)
      qb[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk)),
      qb[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk + 8));
    if constexpr (QR) {  // P4907: q as wq_b wrote it — k_q_rope's rotation of dims 448 … here (pair (d, d + 1), row r's table)
      if (kh == 1 && P.rows[r].slot >= 0) {
        const float2* cs = P.a.cs + (size_t)r * kPairs;
#pragma unroll
        for (int kk = (kNopeD - QH) / 16; kk < KS; kk++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const float2 c = __ldg(cs + (16 * kk + 8 * e + 2 * t + QH - kNopeD) / 2);
            float x0 = bf_lo(qb[kk][e]), x1 = bf_hi(qb[kk][e]);
            rope2(x0, x1, c.x, c.y);
            qb[kk][e] = pack2(x0, x1);
          }
      }
    }
  }

  {  // compaction of the list in order (every round's entries requested at once); cs[c] = valid entries before chunk c
    const int e1 = Pol::width(P, rw);
    constexpr int kR = (Pol::kMaxList + K::NT - 1) / K::NT;
    int codes[kR];
#pragma unroll
    for (int k = 0; k < kR; k++) codes[k] = k * K::NT + tid < e1 ? Pol::code(P, rw, r, k * K::NT + tid) : -1;
    int base = 0;
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int bb = k * K::NT;
      if (bb >= e1) break;
      const int i = bb + tid;
      const int code = codes[k];
      const unsigned bal = __ballot_sync(0xffffffffu, code >= 0);
      if (lane == 0) S.wcnt[warp] = __popc(bal);
      __syncthreads();
      int pre = base, tot = 0;
#pragma unroll
      for (int w = 0; w < K::NW; w++) pre += w < warp ? S.wcnt[w] : 0, tot += S.wcnt[w];
      pre += __popc(bal & ((1u << lane) - 1));
      if (code >= 0) S.key[pre] = code;
      if (i < e1 && i % Pol::kChunk == 0) S.cs[i / Pol::kChunk] = pre;
      __syncthreads();
      base += tot;
    }
    if (tid == 0) {
      for (int c = (e1 + Pol::kChunk - 1) / Pol::kChunk; c < nch; c++) S.cs[c] = base;  // chunks past the list
      S.cs[nch] = base;
      mb_init(&S.full[0], 128), mb_init(&S.full[1], 128);
      mb_fence_init();
    }
    __syncthreads();
  }
  // the piece: chunks [cb, ce) — piece j starts at the first chunk whose keys start at ≥ ⌈j · total / G⌉; the last
  // piece ends at nch (so every chunk, empty ones too, is in exactly one piece)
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
  if (pc > 0 && tid < 16 * K::NG)  // the piece's empty chunks: m = −inf (the fold skips them)
    for (int c = cb; c < ce; c++)
      if (S.cs[c] == S.cs[c + 1]) wrow[(size_t)(1 + c) * kSlot + (tid >> 4) * kSlab + 16 * kV + (tid & 15)] = -INFINITY;

  int cc = cb;
  while (cc < ce && S.cs[cc] == S.cs[cc + 1]) cc++;
  int off = cc < ce ? S.cs[cc] : 0;
  auto issue = [&](int o, int n, int buf) {  // group K::NG − 1: the tile's 32 rows (rows ≥ n zero-filled)
    if constexpr (Pol::kFp8 && Kinds2<Pol>::value) {  // two kinds: each row's own bytes at the longer kind's offset
      constexpr int RB = row_bytes_max<Pol>(), OFF = kRS * 2 - RB, NP = RB / 16;
      static_assert(Pol::kRowBytes % 16 == 0 && Pol::kRowBytes2 % 16 == 0, "key rows in 16-byte pieces");
      for (int i = gt; i < kKT * NP; i += 128) {
        const int kk = i / NP, p = i - kk * NP;
        const int code = kk < n ? S.key[o + kk] : -1;
        if (16 * p >= (code < 0 ? Pol::kRowBytes : row_bytes_of<Pol>(code))) continue;  // past this row's bytes
        const uint8_t* src = code >= 0 ? static_cast<const uint8_t*>(Pol::key(P, rw, code)) + 16 * p
                                       : static_cast<const uint8_t*>(Pol::dummy(P));
        cp_async16(reinterpret_cast<uint8_t*>(&S.k[buf][kk][0]) + OFF + 16 * p, src, code >= 0);
      }
    } else if constexpr (Pol::kFp8) {  // the row's bytes into the slot's upper part, 16 B a piece
      constexpr int RB = Pol::kRowBytes, OFF = kRS * 2 - RB;
      for (int i = gt; i < kKT * (RB / 16); i += 128) {
        const int kk = i / (RB / 16), p = i - kk * (RB / 16);
        const bool ok = kk < n;
        const uint8_t* src = ok ? static_cast<const uint8_t*>(Pol::key(P, rw, S.key[o + kk])) + 16 * p
                                : static_cast<const uint8_t*>(Pol::dummy(P));
        cp_async16(reinterpret_cast<uint8_t*>(&S.k[buf][kk][0]) + OFF + 16 * p, src, ok);
      }
    } else {
      const int p0 = (gt & 7) * 8;
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int kk = (gt >> 3) + 16 * hh;
        const bool ok = kk < n;
        const bf16* src = ok ? static_cast<const bf16*>(Pol::key(P, rw, S.key[o + kk])) + p0
                             : static_cast<const bf16*>(Pol::dummy(P));
        bf16* dst = &S.k[buf][kk][p0];
#pragma unroll
        for (int j = 0; j < row_vals<Pol>() / 64; j++) cp_async16(dst + 64 * j, ok ? src + 64 * j : src, ok);
      }
    }
    cp_arrive(&S.full[buf]);
  };
  // FP8, group 0: wait for the tile (list entries o …, n valid), expand its 32 rows (zero rows → 0)
  auto expand = [&](int buf, int use, int o, int n) {
    if constexpr (Pol::kFp8) {
      mb_wait(&S.full[buf], use & 1);
      for (int kk = wg; kk < kKT; kk += 4) {
        if constexpr (Kinds2<Pol>::value) {  // the row's kind (warp-uniform)
          if (kk < n && Pol::kind(S.key[o + kk])) Pol::expand2(&S.k[buf][kk][0], lane);
          else Pol::expand(&S.k[buf][kk][0], lane);
        } else {
          (void)o, (void)n;
          Pol::expand(&S.k[buf][kk][0], lane);
        }
      }
      __threadfence_block();
      bar_sync(3, 128);
    }
  };
  if (cc < ce && grp == K::NG - 1) issue(off, min(kKT, S.cs[cc + 1] - off), 0);
  if constexpr (Pol::kFp8)
    if (cc < ce && grp == 0) expand(0, 0, off, min(kKT, S.cs[cc + 1] - off));

  float o[K::NJ][4], ac[K::NJ][4];  // P·V: dims K::VO + K::VW·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < K::NJ; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f, ac[j][e] = 0.f;
  const int sh = wg + 4 * (lane >> 3), sl = lane & 7;  // softmax: head sh, keys sl + 8i
  float m = -INFINITY, l = 0.f, am = -INFINITY, al = 0.f;
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;  // my turn, the other group's turn, my group
  if constexpr (K::NG == 2)
    if (cc < ce && grp == 1) bar_arrive(1, 256);  // G0 starts

  for (int ti = 0; cc < ce; ti++) {
    const int buf = ti & 1, n = min(kKT, S.cs[cc + 1] - off);
    const bool lastt = off + kKT >= S.cs[cc + 1];
    int ncc = cc, noff = off + kKT;
    if (lastt) {
      ncc = cc + 1;
      while (ncc < ce && S.cs[ncc] == S.cs[ncc + 1]) ncc++;
      noff = ncc < ce ? S.cs[ncc] : 0;
    }
    if (grp == K::NG - 1 && ncc < ce) {
      if (ti > 0) bar_sync(bg, 128);  // the group's P·V of tile ti − 1 done (two groups: G0's came before it)
      issue(noff, min(kKT, S.cs[ncc + 1] - noff), buf ^ 1);
    }
    if constexpr (K::NG == 2) bar_sync(bt, 256);  // my turn (QK)
    if constexpr (!Pol::kFp8) mb_wait(&S.full[buf], (ti >> 1) & 1);  // (FP8: group 0 expanded it, ordered by the turns)
    {  // Sᵀ partials (dims QH·kh …) of keys 0…31 (two m16 tiles) × heads 8nt …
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
      } else {  // keys 16…31 are padding: their scores are never read
#pragma unroll
        for (int kk = 0; kk < KS; kk++) {
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, &S.k[buf][(lane & 15)][QH * kh + 16 * kk + (lane >> 4) * 8]);
          mma_bf16(acc[0], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
        }
      }
      const int hh = 8 * nt + 2 * t;
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int key = 16 * mt + g;
        S.s[grp][kh][hh][key] = acc[mt][0], S.s[grp][kh][hh + 1][key] = acc[mt][1];
        S.s[grp][kh][hh][key + 8] = acc[mt][2], S.s[grp][kh][hh + 1][key + 8] = acc[mt][3];
      }
    }
    if constexpr (K::NG == 2) bar_arrive(bo, 256);
    bar_sync(bg, 128);
    {  // online softmax of head sh over the tile (8 lanes a head)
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
      for (int i = 0; i < 4; i++) {
        S.p[grp][sh][sl + 8 * i] = __float2bfloat16_rn(p[i]);
        if constexpr (XP) S.pl[grp][sh][sl + 8 * i] = __float2bfloat16_rn(__fsub_rn(p[i], rbf(p[i])));
      }
      if (sl == 0) S.f[grp][sh] = fac;
      if (lastt) {
        if (pc == 0) {
          const Fold fd = fold_ml<E>(am, al, m, l);
          if (sl == 0) S.fa[grp][sh] = fd.fa, S.fb[grp][sh] = fd.fb, S.fm[grp][sh] = fd.mode;
        } else if (sl == 0) {  // the chunk's partial m, l
          float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
          w[16 * kV + sh] = m, w[16 * kV + 16 + sh] = l;
        }
        m = -INFINITY, l = 0.f;
      }
    }
    if constexpr (K::NG == 2) bar_sync(bt, 256);  // my turn again (and the group's P complete)
    else bar_sync(bg, 128);                    // the group's P complete
    {  // o = o·f + P·V: warp → dims K::VO + K::VW·wg …, the group's 16 heads
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < K::NJ; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
      uint32_t pa[2][4], pq[2][4];
#pragma unroll
      for (int ks = 0; ks < kKT / 16; ks++) {
        ldsm_x4(pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], &S.p[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
        if constexpr (XP)
          ldsm_x4(pq[ks][0], pq[ks][1], pq[ks][2], pq[ks][3], &S.pl[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
      }
#pragma unroll
      for (int jh = 0; jh < K::NJ / 8; jh++)
#pragma unroll
        for (int ks = 0; ks < kKT / 16; ks++)
#pragma unroll
          for (int j = 8 * jh; j < 8 * jh + 8; j++) {
            uint32_t b0, b1;
            ldsm_x2_t(b0, b1, &S.k[buf][16 * ks + (lane & 15)][K::VO + K::VW * wg + 8 * j]);
            mma_bf16(o[j], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
            if constexpr (XP) mma_bf16(o[j], pq[ks][0], pq[ks][1], pq[ks][2], pq[ks][3], b0, b1);
          }
    }
    if constexpr (K::NG == 2)
      if (!(grp == 1 && ncc >= ce)) bar_arrive(bo, 256);
    if (lastt) {
      if (pc == 0) {  // fold_o per head (mode 1 for the first chunk, else 0)
        const Fold f0 = {S.fa[grp][g], S.fb[grp][g], S.fm[grp][g]};
        const Fold f1 = {S.fa[grp][g + 8], S.fb[grp][g + 8], S.fm[grp][g + 8]};
#pragma unroll
        for (int j = 0; j < K::NJ; j++) {
          ac[j][0] = fold_o(ac[j][0], o[j][0], f0), ac[j][1] = fold_o(ac[j][1], o[j][1], f0);
          ac[j][2] = fold_o(ac[j][2], o[j][2], f1), ac[j][3] = fold_o(ac[j][3], o[j][3], f1);
        }
      } else {  // the chunk's partial o
        float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
#pragma unroll
        for (int j = 0; j < K::NJ; j++) {
          const int d = K::VW * wg + 8 * j + 2 * t;
          __stcg(reinterpret_cast<float2*>(w + g * kV + d), make_float2(o[j][0], o[j][1]));
          __stcg(reinterpret_cast<float2*>(w + (g + 8) * kV + d), make_float2(o[j][2], o[j][3]));
        }
      }
#pragma unroll
      for (int j = 0; j < K::NJ; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    }
    // FP8: group 0 expands the next tile while group 1 runs this tile's P·V (other buffer)
    if constexpr (Pol::kFp8)
      if (grp == 0 && ncc < ce) expand(buf ^ 1, (ti + 1) >> 1, noff, min(kKT, S.cs[ncc + 1] - noff));
    cc = ncc, off = noff;
  }
  if (pc > 0) return;
  if (G == 1) {  // the whole row: the model's output
    bar_sync(bg, 128);  // the group's last fold factors read
    if (sl == 0) Pol::dec_head(P, r, hs, sh, am, al, S.fa[grp][sh], S.fb[grp][sh], S.fm[grp][sh]);
    bar_sync(bg, 128);
#pragma unroll
    for (int j = 0; j < K::NJ; j++) {
      const int d = K::VW * wg + 8 * j + 2 * t;
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const int h = g + 8 * hf;
        Pol::dec_out2(P, r, hs, h, d, ac[j][2 * hf], ac[j][2 * hf + 1], S.fa[grp][h], S.fb[grp][h], S.fm[grp][h]);
      }
    }
    return;
  }
  // piece 0: its state (the fold's prefix over chunks 0 … ce − 1) and ce
  float* w = wrow + grp * kSlab;
  if (sl == 0) w[16 * kV + sh] = am, w[16 * kV + 16 + sh] = al;
  if (tid == 0) reinterpret_cast<int*>(wrow)[2 * kSlab] = ce;
#pragma unroll
  for (int j = 0; j < K::NJ; j++) {
    const int d = K::VW * wg + 8 * j + 2 * t;
    __stcg(reinterpret_cast<float2*>(w + g * kV + d), make_float2(ac[j][0], ac[j][1]));
    __stcg(reinterpret_cast<float2*>(w + (g + 8) * kV + d), make_float2(ac[j][2], ac[j][3]));
  }
}

// the decode kind with P4907: k_dec7, then for G > 1 the library's k_dec_fold (a programmatic dependent, as dec_launch)
template <class Pol>
void launch(const AttnP& P, int M, float* ws, size_t ws_bytes, cudaStream_t s) {
  constexpr int smem = int(sizeof(dec::Smem<Pol, false>));
  auto kd = k_dec7<Pol, true>;
  static const bool init = [&] {
    CUDA_CHECK(cudaFuncSetAttribute(kd, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)init;
  int G = pieces(M, P.nch);
  if (G > 1 && (!ws || ws_bytes < dec::ws_bytes(M, P.nch))) G = 1;
  kd<<<M * G, 256, smem, s>>>(P, G, ws);
  CUDA_CHECK(cudaGetLastError());
  if (G == 1) return;
  cudaLaunchConfig_t f = {};
  f.gridDim = dim3(M * 32);
  f.blockDim = dim3(128);
  f.stream = s;
  cudaLaunchAttribute fa[1];
  fa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  fa[0].val.programmaticStreamSerializationAllowed = 1;
  f.attrs = fa;
  f.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&f, k_dec_fold<Pol>, P, ws));
}
}  // namespace p4907
