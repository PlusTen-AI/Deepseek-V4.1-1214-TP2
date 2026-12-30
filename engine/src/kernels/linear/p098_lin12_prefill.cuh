// p098_lin12_prefill.cuh — P098 lin12_prefill: the large-M path of lin_forward (M > 64) over P013's 12-bit copy, so a
// bf16 Lin needs no bf16 copy (P771 lm12_only: lm_head; P098: the router and the compressor, P770's copies).
// Included by linear.cu inside its anonymous namespace (mma, cp_commit / cp_wait, p013::, big::cpz).
//
// Bitwise contract (as linear_prefill.cuh / p004_gemm_tune.cuh): every MMA is the decode kernel's instruction with
// identical operands — the 12-bit copy unpacked in registers to the exact bf16 bits (p013::unpack8's integer operations
// split into its two k16 halves, then the tile's exception entries put back, as lin_kernel does), swap-AB (weight rows on
// the MMA M side), the same k → slot permutation, the same chain (a split's k32 blocks ascending, k16 step 0 then 1, into
// one fp32 accumulator from 0) — and K-split shapes (router / compressor: S = 2) sum their splits in the decode
// cluster's order v = P0, v += P1, …: all k32 blocks run in ascending order through one pipeline; when split s ends,
// each thread writes its accumulators to its own outputs (s = 0: y = P0; s > 0: y = y + Ps in fp32, read back by the
// same thread) and restarts them from 0. So S > 1 needs fp32 outputs (the partial sums live in y).
// Schedule (p004's): a CTA = 4 warps × 32 weight rows (2 m16 tiles each) × all BM activation rows; one k32 block per
// stage (weights 6 KB, activations BM × 64 B), all stages in flight; the next block's raw words are read at the start
// of the current one, its step-0 half unpacked after the current step 0, its step-1 half after step 1, B fragment j
// reloaded right after its last use. Each warp walks its two tiles' exception lists with p013::Exc (one cursor per
// tile: the blocks come in ascending order across the splits).
// P775 lin12_split_pf: K-split Lins with bf16 outputs (before: 64-row passes of the decode kernel, e.g. a shared expert's
// 768 × 3072 gate / up at split 2 — ~3 ms a call at 8192 rows) as the Small tile in a cluster of S CTAs along x, CTA s
// running split s's k32 blocks only (its own exception cursors from that block): each CTA leaves its fp32 chain in its
// own shared memory (thread-owned slots), and after a cluster barrier CTA r rounds every S-th of its tile's outputs,
// v = P0 + P1 + … + P(S−1) read through distributed shared memory in that order — the decode cluster's sum, then the one
// bf16 rounding: the same bits as the 64-row passes. fp32 outputs of a K split take it too (y written once, not read
// back a split). CTA r rounds the n8 row tiles j ≡ r (mod S) and stores them through the staged epilogue. Tile: Row at
// split 2 with bf16 outputs (GB10 keeps 48 clusters of 2 resident — 2 CTAs an SM, Row's own residency), else Small.
// 768 × 3072 split 2 at 8192 rows (test_lin12lib): passes 2.88 ms → Small 0.95 (slot-interleaved shares, fragment stores)
// → Row 0.74 ms; 144 × 3072 split 8 fp32 at 2048 rows: through y 0.168 → 0.151–0.172 ms. Not kept: a register fold
// (v = P0, v += P1 in a second accumulator set, Small at 2 CTAs / SM: spills 360 B, 3.51 ms).
// P776 lin12_add (lin_forward_add): bf16 outputs y = bf16(fp32(add) + v) — the bf16 rounding of add_round(add,
// lin_forward_f32's output): one IEEE fp32 sum, commutative — with add read in the store (split 1, or P775's epilogue).
// P775 / P776 store through shared memory as P004's epilogue (C fragments → [activation row][weight row], then 16-B
// coalesced stores; the addend read 16 B at a time): latent up + addend at 2048 rows 0.377 → 0.319 ms. Tried on the
// split-1 outputs and not kept: that epilogue (slower than the stores from the fragments, 12-26 test_lin12lib: dense gate
// 6912 × 3072 at 8192 rows Row 4.32 → 4.57 ms, latent down at 2048 0.254 → 0.269), and the first stages requested before
// the row bases / exception cursors with 3-register cursors (within ±2 % except shared down Row −5 %).
// P779 lin12_cl_sum: P775's split-2 sum with every partner value read at once (float4 slots, independent DSMEM loads)
// — the S loop's scalar reads went one round trip after another; P780 lin12_seq: 8 splits as Row8's chains in turn
// (no cluster). Measured (12-28 test_lin12lib s2, A, 2048 rows): Hy4.1's shared gate ‖ up GLU split 2 0.406 → 0.315–
// 0.330 ms (P780's form there 0.375), idx.proj 144 × 3072 split 8 fp32 0.180 → 0.111 (P779's form there 0.201).
#pragma once

namespace p098 {

using big::cpz;

struct Args {
  const uint8_t* w;          // 12-bit copy: 768 B per (16-row tile, k32 block)
  const uint8_t* pb;         // row bases [npad]
  const uint32_t *xo, *xe;   // per tile first exception [tiles + 1], entries
  const bf16* x;             // [M, K]
  void* y;                   // [M, N]
  int M, N, K, KB, kb_split, tiles;  // tiles = npad / 16
  int MT, NT;                        // CTA tiles along activation rows / weight rows
  const bf16* add = nullptr;         // P776: [M, N] added before the bf16 rounding (bf16 outputs; may be y itself)
  // P778 GLU: the up Lin beside the gate (w / pb / xo / xe), same shape and split; N = their rows, NT = ⌈npad / 64⌉
  const uint8_t* w2 = nullptr;
  const uint8_t* pb2 = nullptr;
  const uint32_t *xo2 = nullptr, *xe2 = nullptr;
  long add_ld = -1;  // the addend's row stride: −1 = N (lin_forward_add), 0 = one row for every output row (a bias)
  int zero = 0;      // P780: always 0 (the running sum's local-memory index base)
};

// WT_ (P780): warps along the activation rows — each warp's 32 weight rows × BM / WT of them (WT 1: all BM)
template <int BM_, int ST_, int MINB_, int WT_ = 1>
struct Cfg {
  static constexpr int BN = 128, BM = BM_, ST = ST_, MINB = MINB_, WN = 4, WT = WT_;
  static constexpr int TB = p013::TB, MI = 2, NJ = BM / WT / 8, NTH = WN * WT * 32, TILES = BN / 16;
  static constexpr int WST = TILES * TB, XST = BM * 64, STAGE = WST + XST, SMEM = ST * STAGE;
  // P775: the chains a CTA hands to the others (slots i ≢ its rank mod S, thread-owned) — shared memory of a launch at
  // S (Small: ≤ 60 slots = 30 KB = SMEM, so 3 CTAs an SM stay), and its maximum
  static constexpr int cl_pos(int S) {  // n8 row tiles a CTA hands over at most (positions; see the kernel)
    int mx = 0;
    for (int q = 0; q < S; q++)
      for (int j = 0; j < NJ; j++)
        if (j % S != q) {
          const int c = j % S, pos = j / S * (S - 1) + c - (c > q ? 1 : 0);
          mx = pos + 1 > mx ? pos + 1 : mx;
        }
    return mx;
  }
  static constexpr int smem_cl(int S) {
    const int part = cl_pos(S) * MI * 4 * NTH * 4;
    return SMEM > part ? SMEM : part;
  }
  // P775 / P776 epilogue: activation-row passes so a pass's staged rows fit the stage buffers (W: fp32 staging)
  template <bool W> static constexpr int epi_passes() {
    int np = 1;
    while (BM / np > 8 && (BM / np) * (W ? BN + 4 : BN + 8) * (W ? 4 : 2) > SMEM) np *= 2;
    return np;
  }
  static constexpr int max_smem_cl() {
    int mx = 0;
    for (int S = 2; S <= 8; S++) mx = smem_cl(S) > mx ? smem_cl(S) : mx;
    return mx;
  }
  static constexpr int SMEM_CL = max_smem_cl();
};
// Small: 128 × 64 activation rows, 3 stages (30 KB), 3 CTAs / SM (168 registers) — the rule's tile (pick() without a
// P900 row); Row: 128 × 128, 3 stages (42 KB), 2 CTAs / SM (255 registers + 8 B stack), slower on GB10 by the rule's
// measurement but served where a model's P900 table picks it (GLM-5.3-Flash tune_table.h) — both stay
using Row = Cfg<128, 3, 2>;
using Small = Cfg<64, 3, 3>;
// Row8 (P780 lin12_seq): 128 × 128 with 8 warps (4 along the weight rows × 2 along the activation rows: each warp
// Small's 32 × 64), 6 stages (84 KB), 1 CTA an SM, the running sum of a K split in local memory — no cluster. As a
// split-1 tile it was slower than Row / Small on every Hy4.1 lane shape at 2048 rows (12-28 test_lin12lib s2: shared
// down 3072 × 768 0.171 → 0.228 ms, latent up add 0.305 → 0.445, qkva 0.333 → 0.453, latent down 0.299 → 0.370, idx.iq
// 0.148 → 0.202: every barrier stalls the SM's only CTA), so it serves the K splits only
using Row8 = Cfg<128, 6, 1, 2>;
static_assert(Row8::SMEM <= kSmemBlock && Row::SMEM <= kSmemHalf, "shared memory");

// values 0–3 (or 4–7) of one row: low bytes lo, nibbles x (byte j: value j, masked 0x0F0F0F0F), bb = base · 0x01010101 →
// bf16 pairs (v0, v1), (v2, v3) — p013::unpack8's operations for one half
__device__ __forceinline__ void half4(uint32_t lo, uint32_t x, uint32_t bb, uint32_t& p0, uint32_t& p1) {
  const uint32_t h = (x & 0x08080808u) * 15u + x + bb;
  p0 = __byte_perm(lo, h, 0x5140), p1 = __byte_perm(lo, h, 0x7362);
}

// CL (P775): a cluster of S = KB / kb_split CTAs along x — CTA s runs split s, the sums meet in shared memory.
// ADD (P776): bf16 outputs bf16(fadd(float(a.add), v)) through the staged coalesced epilogue (as CL). GLU (P778): a
// CTA's 128 weight rows are 64 of the gate (tiles 0–3: warps 0, 1) and the same 64 of the up Lin (tiles 4–7: warps 2,
// 3); the staged epilogue writes silu_mul's out = bf16(bf16(x / (1 + e^-x)) · u), x = bf16(gate row), u = bf16(up row).
// The base instances (all false) are the kernel as before.
// SEQ (P780 lin12_seq): a K split in one CTA — the splits' chains one after the other over the ascending k32 blocks
// (one pipeline, the exception cursors walking on), the running sum beside them: tot = P0 when chain 0 ends, tot += Pz
// when chain z ends, the last v = tot + P(S−1) — the decode cluster's additions v = P0, v += P1, … — then the store or
// the staged epilogue as split 1's; no cluster, no partial tiles through y.
// CS (P779 lin12_cl_sum; with CL, CS = S at compile time — instantiated for S = 2): the cluster's sum with each CTA's
// handed-over chains as one float4 a (position, m16 tile) and thread, every partner value this CTA needs read at once
// (independent DSMEM loads) and summed v = P0 + P1 + … in split order — instead of the S loop's scalar reads one after
// another (CS 0), each a full DSMEM round trip.
template <class C, bool F32, bool CL = false, bool ADD = false, bool GLU = false, bool SEQ = false, int CS = 0>
__global__ void __launch_bounds__(C::NTH, C::MINB) kernel(Args a) {
  constexpr int TB = C::TB, MI = C::MI, NJ = C::NJ, ST = C::ST;
  constexpr bool EP = CL || ADD || GLU;  // the staged epilogue
  static_assert(!GLU || (!F32 && !ADD && C::TILES == 8 && MI == 2), "GLU: bf16 out, 4 warps × 2 tiles");
  static_assert((C::WT == 1 || !CL) && !(SEQ && CL) && (!CS || CL), "cluster forms: 4 warps; SEQ without a cluster");
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, wn = (tid >> 5) % C::WN, wt = (tid >> 5) / C::WN, lane = tid & 31, g = lane >> 2,
            t = lane & 3;
  // grouped raster: GM activation tiles share the sweep over all weight tiles (their activations stay in L2)
  constexpr int GM = 8;
  const int S = CL ? a.KB / a.kb_split : 1, sp = CL ? int(blockIdx.x) % S : 0, q = CL ? int(blockIdx.x) / S : blockIdx.x;
  const int per = GM * a.NT, grp = q / per, fm = grp * GM, gm = min(a.MT - fm, GM);
  const int rem = q - grp * per, mt = fm + rem % gm, nt = rem / gm;
  const int T0 = nt * (GLU ? C::TILES / 2 : C::TILES), m0 = mt * C::BM, KB = a.KB;
  // GLU: local tile l (0–7) → the gate's (l < 4) or the up Lin's tile T0 + l % 4
  auto wsrc = [&](int l) -> const uint8_t* { return GLU && l >= C::TILES / 2 ? a.w2 : a.w; };
  auto tile_of = [&](int l) { return GLU ? T0 + (l & (C::TILES / 2 - 1)) : T0 + l; };
  // this CTA's k32 blocks [kb0, kb1): all of them, or (CL) split sp's
  const int kb0 = CL ? sp * a.kb_split : 0, kb1 = CL ? kb0 + a.kb_split : KB;

  auto load = [&](int kb, int buf) {  // k32 block kb → stage buffer buf: weights [tile][768 B], x [row][64 B]
    uint8_t* st = sm + buf * C::STAGE;
    constexpr int PT = TB / 16;
#pragma unroll
    for (int p = tid; p < C::WST / 16; p += C::NTH) {
      const int T = tile_of(p / PT);
      const bool ok = T < a.tiles;
      cpz(st + p * 16, wsrc(p / PT) + (size_t(ok ? T : 0) * KB + kb) * TB + (p % PT) * 16, ok);
    }
#pragma unroll
    for (int p = tid; p < C::BM * 4; p += C::NTH) {
      const int r = p >> 2, ch = p & 3, m = m0 + r;
      const bf16* src = a.x + size_t(min(m, a.M - 1)) * a.K + kb * 32 + ch * 8;
      cpz(st + C::WST + p * 16, src, m < a.M);
    }
  };

  // this warp's tiles: row bases of rows g, g+8 and the exception cursors (tiles past the weight: none); GLU: warps
  // 2, 3 read the up Lin's
  uint32_t bb[MI][2];
  p013::Exc ex[MI];
  const bool up2 = GLU && wn * MI >= C::TILES / 2;
  const uint8_t* pbw = up2 ? a.pb2 : a.pb;
  const uint32_t *xow = up2 ? a.xo2 : a.xo, *xew = up2 ? a.xe2 : a.xe;
#pragma unroll
  for (int i = 0; i < MI; i++) {
    const int T = tile_of(wn * MI + i);
    if (T < a.tiles) {
      bb[i][0] = pbw[16 * T + g] * 0x01010101u, bb[i][1] = pbw[16 * T + g + 8] * 0x01010101u;
      ex[i].init(xow, xew, T, kb0, lane);
    } else {
      bb[i][0] = bb[i][1] = 0;
      ex[i].e = p013::kEnd, ex[i].nk = p013::kMaxKb, ex[i].w0 = ex[i].end = ex[i].i = 0;
    }
  }

  const int aoff = (wn * MI) * TB;                 // + i·TB: tile wn·MI + i (lo at lane·16, nibbles at 512 + lane·8)
  const int boff = C::WST + wt * NJ * 512 + (g * 4 + t) * 16;  // + j·512: activation row (wt·NJ + j)·8 + g, k 8t..8t+7

  float acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

  uint32_t A0[MI][4], A1[MI][4];  // lin_kernel's kPack12 operands: A0 = {w0, w4, w1, w5}, A1 = {w2, w6, w3, w7}
  uint4 B[NJ];                    // B fragments: .x .y step 0, .z .w step 1
  uint4 RL[MI];                   // raw low bytes of the next block (values 0–7 row g: .x .y; row g+8: .z .w)
  uint2 RN[MI];                   // raw nibbles of the next block (row g: .x; row g+8: .y)

  auto lds_raw = [&](const uint8_t* st) {
#pragma unroll
    for (int i = 0; i < MI; i++) {
      RL[i] = *reinterpret_cast<const uint4*>(st + aoff + i * TB + lane * 16);
      RN[i] = *reinterpret_cast<const uint2*>(st + aoff + i * TB + 512 + lane * 8);
    }
  };
  auto deq0 = [&] {  // values 0–3 of rows g / g+8 → w0 w1 / w4 w5
#pragma unroll
    for (int i = 0; i < MI; i++) {
      half4(RL[i].x, RN[i].x & 0x0F0F0F0Fu, bb[i][0], A0[i][0], A0[i][2]);
      half4(RL[i].z, RN[i].y & 0x0F0F0F0Fu, bb[i][1], A0[i][1], A0[i][3]);
    }
  };
  auto deq1 = [&] {  // values 4–7 → w2 w3 / w6 w7
#pragma unroll
    for (int i = 0; i < MI; i++) {
      half4(RL[i].y, (RN[i].x >> 4) & 0x0F0F0F0Fu, bb[i][0], A1[i][0], A1[i][2]);
      half4(RL[i].w, (RN[i].y >> 4) & 0x0F0F0F0Fu, bb[i][1], A1[i][1], A1[i][3]);
    }
  };
  auto fix = [&](int kb) {  // block kb's exception entries (warp-uniform test), as lin_kernel's ex.apply on w[8]
#pragma unroll
    for (int i = 0; i < MI; i++)
      if (kb == int(ex[i].nk)) {
        uint32_t w[8] = {A0[i][0], A0[i][2], A1[i][0], A1[i][2], A0[i][1], A0[i][3], A1[i][1], A1[i][3]};
        ex[i].apply(xew, kb, lane, w);
        A0[i][0] = w[0], A0[i][2] = w[1], A1[i][0] = w[2], A1[i][2] = w[3];
        A0[i][1] = w[4], A0[i][3] = w[5], A1[i][1] = w[6], A1[i][3] = w[7];
      }
  };
  // split pass s ends: y = acc (s = 0) or y + acc (fp32, this thread's own earlier store), then acc from 0 again.
  // C fragment: c0 (w-row g, act-row 2t) c1 (g, 2t+1) c2 (g+8, 2t) c3 (g+8, 2t+1); a store instruction writes 8
  // consecutive outputs (one 32-B sector in fp32) of each of 4 activation rows.
  using E = typename std::conditional<F32, float, bf16>::type;
  auto store = [&](int s) {
    E* y = static_cast<E*>(a.y);
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int n = nt * C::BN + (wn * MI + i) * 16 + g + (e & 2) * 4, m = m0 + (wt * NJ + j) * 8 + 2 * t + (e & 1);
          if (m < a.M && n < a.N) {
            E* p = y + size_t(m) * a.N + n;
            if constexpr (F32) *p = s ? *p + acc[i][j][e] : acc[i][j][e];
            else *p = __float2bfloat16_rn(acc[i][j][e]);  // S = 1 only (EP / CL / ADD: never called)
          }
          acc[i][j][e] = 0.f;
        }
  };

  // EP: the tile's outputs through shared memory (P004's epilogue form) — C fragments → [activation row][weight row]
  // (fp32 for fp32 outputs and for the addend, else the output rounding to bf16 here), then 16-B coalesced stores (ADD:
  // the addend read 16 B at a time, added in fp32, the one rounding); rows of the n8 tiles in jmask only (P775: this
  // CTA's share). Call after a barrier past every warp's last stage read.
  using SE = typename std::conditional<F32 || ADD || GLU, float, bf16>::type;
  [[maybe_unused]] auto epi = [&](uint32_t jmask) {
    constexpr bool W = F32 || ADD || GLU;
    constexpr int P = W ? C::BN + 4 : C::BN + 8, NP = C::template epi_passes<W>(), RP = C::BM / NP;
    constexpr int V = ADD ? 8 : 16 / int(sizeof(E));  // outputs a thread moves at a time (16 B of them)
    SE* Ps = reinterpret_cast<SE*>(sm);
    E* y = static_cast<E*>(a.y);
    const int n0 = nt * C::BN;
    const bool vec = a.N % V == 0;
#pragma unroll
    for (int pass = 0; pass < NP; pass++) {
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        const int jg = wt * NJ + j;  // the tile's n8 row tile
        if (!((jmask >> jg) & 1u) || jg * 8 / RP != pass) continue;
#pragma unroll
        for (int i = 0; i < MI; i++) {
          const int wr = (wn * MI + i) * 16 + g, ar = jg * 8 - pass * RP + 2 * t;
          if constexpr (W) {
            Ps[ar * P + wr] = acc[i][j][0], Ps[(ar + 1) * P + wr] = acc[i][j][1];
            Ps[ar * P + wr + 8] = acc[i][j][2], Ps[(ar + 1) * P + wr + 8] = acc[i][j][3];
          } else {
            Ps[ar * P + wr] = __float2bfloat16_rn(acc[i][j][0]), Ps[(ar + 1) * P + wr] = __float2bfloat16_rn(acc[i][j][1]);
            Ps[ar * P + wr + 8] = __float2bfloat16_rn(acc[i][j][2]);
            Ps[(ar + 1) * P + wr + 8] = __float2bfloat16_rn(acc[i][j][3]);
          }
        }
      }
      __syncthreads();
      if constexpr (GLU) {  // 64 output columns: gate rows 0–63 and up rows 64–127 of the staged tile, 8 a thread
        constexpr int OC = C::BN / 2;
        bf16* yg = static_cast<bf16*>(a.y);
        for (int p = tid; p < RP * (OC / 8); p += C::NTH) {
          const int r = p / (OC / 8), qv = p % (OC / 8), rr = pass * RP + r, m = m0 + rr, n = nt * OC + qv * 8;
          if (!((jmask >> (rr >> 3)) & 1u) || m >= a.M || n >= a.N) continue;
          const float* gp = reinterpret_cast<const float*>(Ps) + r * P + qv * 8;
          uint4 ov;
          bf16* ob = reinterpret_cast<bf16*>(&ov);
#pragma unroll
          for (int e = 0; e < 8; e++) {  // misc.cu k_silu_mul on the bf16-rounded rows
            const float x = __bfloat162float(__float2bfloat16_rn(gp[e]));
            const float sl = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(x, __fadd_rn(1.f, expf(-x)))));
            ob[e] = __float2bfloat16_rn(__fmul_rn(sl, __bfloat162float(__float2bfloat16_rn(gp[OC + e]))));
          }
          bf16* dst = yg + size_t(m) * a.N + n;
          if (a.N % 8 == 0) *reinterpret_cast<uint4*>(dst) = ov;
          else
            for (int e = 0; e < 8 && n + e < a.N; e++) dst[e] = ob[e];
        }
      } else {
      for (int p = tid; p < RP * (C::BN / V); p += C::NTH) {
        const int r = p / (C::BN / V), qv = p % (C::BN / V), rr = pass * RP + r, m = m0 + rr, n = n0 + qv * V;
        if (!((jmask >> (rr >> 3)) & 1u) || m >= a.M || n >= a.N) continue;
        const SE* src = Ps + r * P + qv * V;
        E* dst = y + size_t(m) * a.N + n;
        if constexpr (ADD) {
          const bf16* ad = a.add + size_t(m) * size_t(a.add_ld < 0 ? a.N : a.add_ld) + n;
          if (vec) {
            const float4 f0 = *reinterpret_cast<const float4*>(src), f1 = *reinterpret_cast<const float4*>(src + 4);
            const uint4 av = *reinterpret_cast<const uint4*>(ad);
            const bf16* ab = reinterpret_cast<const bf16*>(&av);
            const float f[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            uint4 ov;
            bf16* ob = reinterpret_cast<bf16*>(&ov);
#pragma unroll
            for (int e = 0; e < 8; e++) ob[e] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(ab[e]), f[e]));
            *reinterpret_cast<uint4*>(dst) = ov;
          } else {
            for (int e = 0; e < V && n + e < a.N; e++) dst[e] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(ad[e]), src[e]));
          }
        } else if (vec) {
          *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        } else {
          for (int e = 0; e < V && n + e < a.N; e++) dst[e] = src[e];
        }
      }
      }
      if (pass + 1 < NP) __syncthreads();
    }
  };

  // SEQ: split z's chain ends — tot = P0 (z = 0) or tot + Pz, acc from 0 again. tot in local memory (indexed through
  // a.zero, a runtime 0, so it is never given registers: in registers beside the loop's the kernel spilled 352 B a thread
  // inside the loop) — written at a split's end, read at the next
  [[maybe_unused]] float4 tot[SEQ ? MI * NJ : 1];
  [[maybe_unused]] const int z0 = SEQ ? a.zero : 0;
  [[maybe_unused]] auto fold = [&](int z) {
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        float4& q = tot[z0 + i * NJ + j];
        const float4 o = z ? q : make_float4(0.f, 0.f, 0.f, 0.f);
        q = z ? make_float4(o.x + acc[i][j][0], o.y + acc[i][j][1], o.z + acc[i][j][2], o.w + acc[i][j][3])
              : make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
#pragma unroll
        for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
      }
  };

  // prologue: all ST stages in flight, then the fragments of block 0
#pragma unroll
  for (int s = 0; s < ST; s++) {
    if (kb0 + s < kb1) load(kb0 + s, s);
    cp_commit();
  }
  cp_wait<ST - 1>();
  __syncthreads();
  lds_raw(sm);
  deq0();
  deq1();
  fix(kb0);
#pragma unroll
  for (int j = 0; j < NJ; j++) B[j] = *reinterpret_cast<const uint4*>(sm + boff + j * 512);

  int buf = 0;  // stage buffer of block kb
  for (int kb = kb0; kb < kb1; kb++) {
    // block kb's fragments are in registers: once every warp is here its buffer is free for block kb + ST
    cp_wait<ST - 2>();  // block kb + 1 has landed
    __syncthreads();
    if (kb + ST < kb1) load(kb + ST, buf);
    cp_commit();
    buf = buf + 1 == ST ? 0 : buf + 1;
    const uint8_t* nx = sm + buf * C::STAGE;  // block kb + 1 (after the last block: stale data, never used)
    lds_raw(nx);
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int i = 0; i < MI; i++) mma(acc[i][j], A0[i], B[j].x, B[j].y);  // k16 step 0
    deq0();
#pragma unroll
    for (int j = 0; j < NJ; j++) {
#pragma unroll
      for (int i = 0; i < MI; i++) mma(acc[i][j], A1[i], B[j].z, B[j].w);  // then step 1
      B[j] = *reinterpret_cast<const uint4*>(nx + boff + j * 512);
    }
    deq1();
    if (kb + 1 < kb1) {
      fix(kb + 1);
      if (!CL && (kb + 1) % a.kb_split == 0) {  // split boundary (S > 1)
        if constexpr (SEQ) fold(kb / a.kb_split);
        else store(kb / a.kb_split);
      }
    }
  }
  cp_wait<0>();
  if constexpr (SEQ) {  // the last chain: v = tot + P(S−1)
    if (KB / a.kb_split > 1)
#pragma unroll
      for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          const float4 q = tot[z0 + i * NJ + j];
          acc[i][j][0] = q.x + acc[i][j][0], acc[i][j][1] = q.y + acc[i][j][1];
          acc[i][j][2] = q.z + acc[i][j][2], acc[i][j][3] = q.w + acc[i][j][3];
        }
  }
  if constexpr (!CL && !EP) {
    store(SEQ ? 0 : KB / a.kb_split - 1);  // SEQ: acc is v (written once)
  } else if constexpr (!CL) {  // P776 (split 1; SEQ: any split)
    __syncthreads();  // every warp's last stage reads are done: the stage buffers stage the outputs
    epi(~0u);
  } else {  // P775: the chains meet in shared memory; CTA r rounds the n8 row tiles j ≡ r (mod S), v = P0 + … + P(S−1)
    // CTA q hands over its row tiles j ≢ q (mod S): tile j at position (j / S) · (S − 1) + c − (c > q), c = j mod S, its
    // MI × 4 chains a thread at slots (pos · MI + i) · 4 + e (thread-owned: slot · NTH + tid); its own stay in registers
    cg::cluster_group cl = cg::this_cluster();
    __syncthreads();  // every warp's last stage reads are done: the stage buffers become the partial slots
    if constexpr (CS > 0) {  // CTA q hands tile j ≢ q (mod S) at position (j / S)·(S − 1) + c − (c > q), c = j mod S
      constexpr int NQ = (NJ + CS - 1) / CS;  // own tiles at most: j = qd·S + sp, qd < NQ, j < NJ
      float4* P4 = reinterpret_cast<float4*>(sm);
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        const int c = j % CS, qd = j / CS;
        if (c != sp) {
          const int pos = qd * (CS - 1) + c - (c > sp);
#pragma unroll
          for (int i = 0; i < MI; i++)
            P4[(pos * MI + i) * C::NTH + tid] = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
        }
      }
      cl.sync();
      // every partner value of this CTA's tiles j = qd·S + sp (o-th other rank r = o + (o ≥ sp): its position
      // qd·(S − 1) + sp − (sp > r)), all loaded before any add
      float4 rv[NQ][CS - 1][MI];
#pragma unroll
      for (int qd = 0; qd < NQ; qd++)
#pragma unroll
        for (int o = 0; o < CS - 1; o++) {
          const int r = o + (o >= sp), pos = qd * (CS - 1) + sp - (sp > r);
          const float4* R4 = cl.map_shared_rank(P4, r);
#pragma unroll
          for (int i = 0; i < MI; i++)
            rv[qd][o][i] = qd * CS + sp < NJ ? R4[(pos * MI + i) * C::NTH + tid] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
      uint32_t mine = 0;
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        if (j % CS != sp) continue;
        mine |= 1u << j;
#pragma unroll
        for (int i = 0; i < MI; i++) {
          float v[4];
#pragma unroll
          for (int r = 0; r < CS; r++) {  // the decode cluster's order: v = P0, v += P1, … (rank r's value: own or rv)
            const float4 qa = rv[j / CS][r > 0 ? r - 1 : 0][i], qb = rv[j / CS][r < CS - 1 ? r : CS - 2][i];
            const float4 q = r > sp ? qa : qb;  // rank r ≠ sp is other rank r − (r > sp)
            const float pr[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
              const float p_ = r == sp ? acc[i][j][e] : pr[e];
              v[e] = r ? v[e] + p_ : p_;
            }
          }
#pragma unroll
          for (int e = 0; e < 4; e++) acc[i][j][e] = v[e];
        }
      }
      cl.sync();  // every rank has read the slots: the buffers stage this CTA's outputs
      epi(mine);
      return;
    }
    float* Pp = reinterpret_cast<float*>(sm);
    {
      int c = 0, qd = 0;  // j = qd · S + c, counted along
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        if (c != sp) {
          const int pos = qd * (S - 1) + c - (c > sp);
#pragma unroll
          for (int i = 0; i < MI; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) Pp[((pos * MI + i) * 4 + e) * C::NTH + tid] = acc[i][j][e];
        }
        if (++c == S) c = 0, qd++;
      }
    }
    cl.sync();
    uint32_t mine = 0;
    {
      int c = 0, qd = 0;
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        if (c == sp) {
          mine |= 1u << j;
#pragma unroll
          for (int i = 0; i < MI; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
              float v = 0.f;
              for (int r = 0; r < S; r++) {  // the decode cluster's order: v = P0, v += P1, …
                const float pr = r == sp ? acc[i][j][e]
                                         : cl.map_shared_rank(Pp, r)[(((qd * (S - 1) + sp - (sp > r)) * MI + i) * 4 + e) * C::NTH + tid];
                v = r ? v + pr : pr;
              }
              acc[i][j][e] = v;
            }
        }
        if (++c == S) c = 0, qd++;
      }
    }
    cl.sync();  // every rank has read the slots: the buffers stage this CTA's outputs
    epi(mine);
  }
}

int g_force = -1;  // tests: -1 = pick(), 0 = Row, 1 = Small

void init() {
  CUDA_CHECK(cudaFuncSetAttribute(kernel<Row, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Row::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<Row, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, Row::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<Small, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Small::SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(kernel<Small, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, Small::SMEM));
  // P775 / P776
  auto set = [](auto k, int b) { CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, b)); };
  set(kernel<Small, false, false, true>, Small::SMEM), set(kernel<Row, false, false, true>, Row::SMEM);
  set(kernel<Small, false, true, false>, Small::SMEM_CL), set(kernel<Small, true, true, false>, Small::SMEM_CL);
  set(kernel<Small, false, true, true>, Small::SMEM_CL), set(kernel<Row, false, true, false>, Row::SMEM_CL);
  set(kernel<Small, false, false, false, true>, Small::SMEM);  // P778
  set(kernel<Small, false, true, false, true>, Small::SMEM_CL), set(kernel<Row, false, true, false, true>, Row::SMEM_CL);
  // P779: the S = 2 cluster sums batched
  set(kernel<Row, false, true, false, false, false, 2>, Row::SMEM_CL);
  set(kernel<Small, false, true, false, false, false, 2>, Small::SMEM_CL);
  set(kernel<Small, true, true, false, false, false, 2>, Small::SMEM_CL);
  set(kernel<Small, false, true, true, false, false, 2>, Small::SMEM_CL);
  set(kernel<Row, false, true, false, true, false, 2>, Row::SMEM_CL);
  set(kernel<Small, false, true, false, true, false, 2>, Small::SMEM_CL);
  // P780: Row8's chains in turn (bf16 / fp32 / add / GLU)
  set(kernel<Row8, false, false, false, false, true>, Row8::SMEM), set(kernel<Row8, true, false, false, false, true>, Row8::SMEM);
  set(kernel<Row8, false, false, true, false, true>, Row8::SMEM), set(kernel<Row8, false, false, false, true, true>, Row8::SMEM);
}

// a 12-bit copy, and fp32 outputs when the K splits meet in y — or (P775) bf16 outputs of a K split through a cluster
inline bool split_cl(const Lin& L) { return L.split > 1 && L.split <= kMaxSplit && patch::on(patch::lin12_split_pf); }
template <bool F32>
inline bool takes(const Lin& L) { return L.pk && (F32 || L.split == 1 || split_cl(L)); }
// P780 lin12_seq: a K split of 8 that the calls above take (P775's cluster, or fp32 splits through y) as Row8's chains in
// turn — no cluster (12-28 test_lin12lib s2: 144 × 3072 split 8 fp32 at 2048 rows 0.180 → 0.111 ms; 512 × 3072 split 4
// fp32 at 1024 0.097 → 0.101 and the split-2 GLU 0.405 → 0.375 (P779: 0.315) slower or behind, so splits < 8 keep the
// cluster; the kernel takes any split — test s2 checks 3, 4, 5 and 8 bitwise)
inline bool seq(const Lin& L) { return L.split >= 8 && patch::on(patch::lin12_seq); }
// P779 lin12_cl_sum: the cluster's sum of a split 2 batched (CS = 2)
inline bool cl_sum(const Lin& L) { return L.split == 2 && patch::on(patch::lin12_cl_sum); }

// CTAs of the Small tile (the M ≤ 128 test of forward(): fewer than one per SM → 64-row decode passes instead)
inline int ctas(const Lin& L, int M) { return cdiv(M, Small::BM) * cdiv(L.npad, Small::BN); }

// Row or Small — scheduling only, the tile never changes a value. Router / compressor (1024 × 4096, 2 K splits), ms per
// call at M = 1024 / 4096: Small 0.156 / 0.542 · Row 0.184 / 0.572 (bf16 copy, linear_prefill.cuh: 0.211 / 0.756).
// P900 tune: the model's table first.
inline int pick(const Lin& L, int M) {
  if (g_force >= 0) return g_force;
  const int t = tune::pick(tune::kLinPf, kPack12, L.n, L.k, 0, M, patch::on(patch::tune));
  return t >= 0 ? t : 1;
}

template <class C, bool F32, bool ADD = false, bool SEQ = false>
void launch(const Lin& L, const bf16* x, void* y, int M, cudaStream_t s, const bf16* add = nullptr, long add_ld = -1) {
  Args a{L.pk, L.pk_base, L.pk_xo, L.pk_x, x, y, M, L.n, L.k, L.k / 32, L.k / 32 / L.split, L.npad / 16,
         cdiv(M, C::BM), cdiv(L.npad, C::BN), add};
  a.add_ld = add_ld;
  kernel<C, F32, false, ADD, false, SEQ><<<a.MT * a.NT, C::NTH, C::SMEM, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

// P775: S = L.split CTAs a cluster along x (add: P776, bf16 outputs; P779: the S = 2 sum batched)
template <class C, bool F32, bool ADD = false, int CS = 0>
void launch_cl1(const Lin& L, const bf16* x, void* y, int M, cudaStream_t s, const bf16* add, long add_ld) {
  Args a{L.pk, L.pk_base, L.pk_xo, L.pk_x, x, y, M, L.n, L.k, L.k / 32, L.k / 32 / L.split, L.npad / 16,
         cdiv(M, C::BM), cdiv(L.npad, C::BN), add};
  a.add_ld = add_ld;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.MT * a.NT * L.split);
  cfg.blockDim = dim3(C::NTH);
  cfg.dynamicSmemBytes = C::smem_cl(L.split);
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = L.split, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<C, F32, true, ADD, false, false, CS>, a));
}
template <class C, bool F32, bool ADD = false>
void launch_cl(const Lin& L, const bf16* x, void* y, int M, cudaStream_t s, const bf16* add = nullptr,
               long add_ld = -1) {
  if (cl_sum(L)) return launch_cl1<C, F32, ADD, 2>(L, x, y, M, s, add, add_ld);  // P779
  launch_cl1<C, F32, ADD>(L, x, y, M, s, add, add_ld);
}

// P778: gate / up (12-bit, same n, k, split ≤ kMaxSplit) → out = silu_mul(x · gateᵀ, x · upᵀ) [M, n] in one launch: the
// Small tile (split 1) or the cluster (split > 1; Row at split 2 as P775's rule, else Small; P779 / P780 as above)
inline bool glu_takes(const Lin& G, const Lin& U) {
  return G.pk && U.pk && G.n == U.n && G.k == U.k && G.split == U.split && G.npad == U.npad && G.npad % 64 == 0 &&
         (G.split == 1 || (G.split <= kMaxSplit && patch::on(patch::lin12_split_pf)));
}
template <class C, bool CLU, bool SEQ = false, int CS = 0>
void launch_glu(const Lin& G, const Lin& U, const bf16* x, bf16* y, int M, cudaStream_t s) {
  Args a{G.pk, G.pk_base, G.pk_xo, G.pk_x, x, y, M, G.n, G.k, G.k / 32, G.k / 32 / G.split, G.npad / 16,
         cdiv(M, C::BM), G.npad / 64, nullptr, U.pk, U.pk_base, U.pk_xo, U.pk_x};
  const int S = CLU ? G.split : 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.MT * a.NT * S);
  cfg.blockDim = dim3(C::NTH);
  cfg.dynamicSmemBytes = CLU ? C::smem_cl(S) : C::SMEM;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = CLU ? 1 : 0;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<C, false, CLU, false, true, SEQ, CS>, a));
}
void forward_glu(const Lin& G, const Lin& U, const bf16* x, bf16* y, int M, cudaStream_t s) {
  if (p781::glu_takes(G, U, M, y)) return p781::forward_glu(G, U, x, y, M, s);  // P781 (a K-split pair)
  if (G.split == 1) return launch_glu<Small, false>(G, U, x, y, M, s);
  if (seq(G)) return launch_glu<Row8, false, true>(G, U, x, y, M, s);  // P780
  const int tp = g_force >= 0 ? g_force : tune::pick(tune::kLinPf, kPack12, G.n, G.k, 0, M, patch::on(patch::tune));
  const bool c2 = cl_sum(G);  // P779
  if (G.split == 2 && tp <= 0)
    return c2 ? launch_glu<Row, true, false, 2>(G, U, x, y, M, s) : launch_glu<Row, true>(G, U, x, y, M, s);
  if (c2) return launch_glu<Small, true, false, 2>(G, U, x, y, M, s);
  launch_glu<Small, true>(G, U, x, y, M, s);
}

template <bool F32>
void forward(const Lin& L, const bf16* x, void* y, int M, cudaStream_t s) {
  if constexpr (!F32)
    if (p781::takes(L, M, y)) return p781::forward(L, x, static_cast<bf16*>(y), M, s);  // P781 (split 1, bf16 out)
  if (seq(L)) return launch<Row8, F32, false, true>(L, x, y, M, s);  // P780 (takes(): P775 on or fp32)
  if (L.split > 1 && split_cl(L)) {  // P775 (fp32 outputs too: y not read back)
    // the tile: a P900 row, else Row at split 2 (bf16 outputs; the cluster caps residency at 2 CTAs an SM: 48 clusters of
    // 2 on GB10 — 768 × 3072 at 8192 rows Row 0.743 ms, Small 0.817), else Small
    const int tp = g_force >= 0 ? g_force : tune::pick(tune::kLinPf, kPack12, L.n, L.k, 0, M, patch::on(patch::tune));
    if constexpr (!F32)
      if (L.split == 2 && tp <= 0)
        return launch_cl<Row, false>(L, x, y, M, s);
    return launch_cl<Small, F32>(L, x, y, M, s);
  }
  if (pick(L, M) == 0) launch<Row, F32>(L, x, y, M, s);
  else launch<Small, F32>(L, x, y, M, s);
}

// P776: y = bf16(fp32(add) + x · Wᵀ) — split 1 the Small tile, a K split P775's cluster (add_takes; P779 / P780 as above)
inline bool add_takes(const Lin& L) { return L.pk && (L.split == 1 || split_cl(L)); }
// add_ld: the addend's row stride (−1 = N; 0 = a bias row, lin_forward_bias)
void forward_add(const Lin& L, const bf16* x, const bf16* add, bf16* y, int M, cudaStream_t s, long add_ld = -1) {
  if (seq(L)) return launch<Row8, false, true, true>(L, x, y, M, s, add, add_ld);  // P780
  if (L.split > 1) return launch_cl<Small, false, true>(L, x, y, M, s, add, add_ld);
  if (g_force == 0) return launch<Row, false, true>(L, x, y, M, s, add, add_ld);  // (tests: the Row tile, staged store)
  launch<Small, false, true>(L, x, y, M, s, add, add_ld);  // the Small tile (the rule)
}

}  // namespace p098
