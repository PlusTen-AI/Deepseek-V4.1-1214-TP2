// p2924_lin_mid.cuh — P2924 lin_mid: NVFP4 W4A16 Lins (split 1, ≥ 2 tiles an SM) at 17 … 256 rows — the verify / draft
// rows of decode steps (c4 4 × 16 = 64, c8 / c16 128 / 256) — as ONE wave of CTAs, each a balanced run of 16-row weight
// tiles × one group of ≤ 64 activation rows. Included by linear.cu inside its anonymous namespace (Fmt, cp16, cp16z,
// cp_commit, cp_wait, mma, big::dq_nvfp4). The decode kernel (M ≤ 64) and P004 / big:: (M > 64) stay and run where the
// patch is off or a shape is not covered here.
//
// Why (glim-s2b ms, node A 12-19): at 33 … 64 rows the decode kernel's NVFP4 stage (64 weight rows: 8 KB of codes, 32 KB
// of x) leaves 1 CTA an SM — q‖k‖v‖gate TP2 (68 CTAs) runs 2 waves, o (104 CTAs) and q‖k‖v‖gate TP1 (136) a second wave
// past 96 slots: 1.27–1.60× the bytes floor; at 65 … 256 P004's Small tile (MXFP8's stages: 2 KB of codes a stage in
// flight) and x staged once per 128 weight rows: 1.29–1.73×. Here a CTA's x (its row group) is staged once for all its
// tiles (cp.async into shared memory is the bound of a staged tile on GB10: ≈ 33 GB/s an SM, glm53-s1 gemm/ko.md), every
// SM holds the same work (⌊T / nc⌋ or ⌈T / nc⌉ tiles), and 3 stages of codes are in flight.
//
// Launch shape (scheduling only): G row groups of 8·NT rows (NT ≤ 8), nc = 48·q / G column parts (q = 1 or 2 CTAs an SM),
// a CTA = W warps of one tile each (W = ⌈T / nc⌉ ≤ 24 at NT ≤ 4, else 16), ST stages (3 or 4) of CK k32 blocks (4 or 2)
// in the CTA's shared memory. The choice (choose(), forward()): 25 … 128 rows, a shape with a CK 4 candidate (and ≥ 4
// tiles an SM below 64 rows), the rule measured in glim-u4 (≥ 12 warps an SM, the larger NT, q 1); with P900 tune a
// model's table (core/tune.h kLinMid, tools/tune.py) picks per (form, shape, rows) first — a launch shape here, or none
// (the decode kernel / P004) — at any 1 … 256 rows; tests force each candidate at any M (lin_mid_force).
//
// Bitwise: per warp the decode kernel's work at split 1 — its tile × NT n8 tiles of rows from the same staged code /
// scale / x pieces (byte copies), the same dequant (big::dq_nvfp4 = lin_kernel's sc_fp4_cvt + dq_fp4), the same MMAs (k32
// blocks ascending, k16 step 0 then step 1, one fp32 accumulator from 0), then lin_kernel's epilogue arithmetic at S = 1
// (v = acc, v *= gs, one rounding to bf16 — or the fp32). An MMA column is one row's chain, so which rows and tiles a CTA
// holds never changes a value. NVFP4 forms 1 / 2 (L.nv_dec, lin_nvfp4_muse): the MU instances — big::dq_nvfp4_mu (the
// decode kernel's kNvMu operands) and v = acc (no scale); ≤ 16 warps a CTA (registers ≤ 128 a thread: the muse decode's
// byte tables and B15 broadcasts), so a shape of 17 … 24 warps keeps the decode kernel / P004 there.
#pragma once

namespace mid {

constexpr int kMinRows = 25;     // below: the decode kernel (glim-u4 run 1, C: M ≤ 24 the decode kernel ≈ or < every shape here)
constexpr int kMaxRowsMid = 256; // shapes (tests force any): up to 4 row groups of 64
constexpr int kMaxRowsTake = 128;  // the choice: above, P004 (run 2: at 192 / 256 rows P004 faster on every shape)
constexpr int kSmallTiles = 4;     // a Lin of < 4 tiles an SM takes the choice only from 64 rows (run 2: drafter q TP2,
                                   // T 128, at 32 / 48 rows the decode kernel 39.3 / 46.7 µs, here ≥ 43.3 / 50.3)
constexpr int kMinTilesSm = 2;   // a Lin of fewer than 2 tiles an SM (T < 96) keeps the decode kernel / P004
template <int NT, bool MU = false> constexpr int max_warps() { return NT <= 4 && !MU ? 24 : 16; }  // registers: ≤ 85 / ≤ 128 a thread

struct Args {
  const uint8_t* w;  // packed codes [tile][k32 block][256 B]
  const uint8_t* s;  // packed scales [tile][k32 block][32 B]
  const bf16* x;     // [M, K]
  void* y;           // [M, N]
  int M, N, K, KB, T;        // T = npad / 16 tiles
  int nc, rows;              // column parts (gridDim.x), rows a group (8·NT; gridDim.y groups)
  int ST, WST, SST, STAGE;   // stages (3 or 4); a stage: codes [W][CK][256], scales [W][CK][32], x pieces
  float gs;                  // global scale · 2^8, applied to the fp32 sums (not MU's)
  float mr, mg;              // MU: the block factor's multiplier / divisor (nv_mr, nv_mg)
};

// PDL (P061 lin_pdl): launched as a programmatic dependent — the first ST − 1 stages' codes and scales requested before
// griddepcontrol.wait, the activation after it (plain loads into the same stage slots: the cp.async groups stay one a
// stage), each warp's next chunks into L2 right after the wait (lin_kernel's PDL = 1 order). CK (k32 blocks a stage) is
// a template argument so the block loop unrolls and the next block's loads / dequant overlap this block's MMAs.
template <int NT, int CK, bool F32, bool PDL, bool MU>
__global__ void __launch_bounds__(32 * max_warps<NT, MU>()) kernel(Args a) {
  constexpr int TB = Fmt<WMat::NVFP4>::TB, SB = Fmt<WMat::NVFP4>::SB, PT = CK * (TB / 16);  // 256, 32, pieces a tile
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int NTH = int(blockDim.x), ST = a.ST, nch = a.KB / CK;
  const int tb = int(blockIdx.x) * a.T / a.nc, R = (int(blockIdx.x) + 1) * a.T / a.nc - tb;  // this CTA's tiles
  const int m0 = int(blockIdx.y) * a.rows;                                                  // its first row
  const bool act = warp < R;  // (warp-uniform) warp w owns tile tb + w; past R it only helps the copies

  auto load_w = [&](int c, int buf) {  // tile li's CK·256 code bytes are contiguous in global
    uint8_t* st = sm + buf * a.STAGE;
    const int kb = c * CK;
    for (int p = tid; p < R * PT; p += NTH) {
      const int li = p / PT;
      cp16(st + p * 16, a.w + (size_t(tb + li) * a.KB + kb) * TB + (p - li * PT) * 16);
    }
    for (int p = tid; p < R * CK * 2; p += NTH) {  // scale pieces (tile, block, 16-B half)
      const int li = p / (CK * 2), r = p - li * CK * 2;
      cp16(st + a.WST + p * 16, a.s + (size_t(tb + li) * a.KB + kb + (r >> 1)) * SB + (r & 1) * 16);
    }
  };
  // activation pieces of a stage, piece p = (kbl·NT + nt)·32 + lane' (lin_kernel's): cp.async zero-filled past M, or
  // (SYNC) plain loads / stores of the same bytes
  auto load_x = [&](int c, int buf, auto sync) {
    uint8_t* st = sm + buf * a.STAGE + a.WST + a.SST;
    const int kb = c * CK;
    for (int p = tid; p < NT * CK * 32; p += NTH) {
      const int ln = p & 31, nt = (p >> 5) % NT, kbl = (p >> 5) / NT, m = m0 + nt * 8 + (ln >> 2);
      const bf16* src = a.x + size_t(min(m, a.M - 1)) * a.K + (kb + kbl) * 32 + (ln & 3) * 8;
      if constexpr (decltype(sync)::value)
        *reinterpret_cast<uint4*>(st + p * 16) = m < a.M ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
      else
        cp16z(st + p * 16, src, m < a.M);
    }
  };

  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

  if constexpr (PDL) {
    for (int i = 0; i < ST - 1; i++) {
      if (i < nch) load_w(i, i);
      cp_commit();
    }
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" :::);
    if (act && lane == 0 && nch > ST - 1) {  // this warp's tile, chunks ST − 1 … 2(ST − 1) − 1
      const int c0 = ST - 1, nc2 = min(nch - c0, ST - 1);
      const uint8_t* p = a.w + (size_t(tb + warp) * a.KB + c0 * CK) * TB;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(uint32_t(nc2 * CK * TB)) : "memory");
    }
    for (int i = 0; i < ST - 1; i++)
      if (i < nch) load_x(i, i, std::true_type{});
  } else {
    for (int i = 0; i < ST - 1; i++) {
      if (i < nch) {
        load_w(i, i);
        load_x(i, i, std::false_type{});
      }
      cp_commit();
    }
  }

  int buf = 0;  // stage buffer of chunk c
  for (int c = 0; c < nch; c++) {
    if (ST == 4) cp_wait<2>();  // chunk c has landed (ST − 2 groups may stay in flight)
    else cp_wait<1>();
    __syncthreads();
    if (c + ST - 1 < nch) {
      const int nb = buf == 0 ? ST - 1 : buf - 1;  // = (c + ST − 1) % ST, the buffer chunk c − 1 freed
      load_w(c + ST - 1, nb);
      load_x(c + ST - 1, nb, std::false_type{});
    }
    cp_commit();
    if (act) {
      const uint8_t* st = sm + buf * a.STAGE;
#pragma unroll
      for (int kbl = 0; kbl < CK; kbl++) {
        uint32_t A0[4], A1[4];
        if constexpr (MU) big::dq_nvfp4_mu(st + (warp * CK + kbl) * TB, st + a.WST + (warp * CK + kbl) * SB, lane, a.mr, a.mg, A0, A1);
        else big::dq_nvfp4(st + (warp * CK + kbl) * TB, st + a.WST + (warp * CK + kbl) * SB, lane, A0, A1);
        uint4 xv[NT];
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
          xv[nt] = *reinterpret_cast<const uint4*>(st + a.WST + a.SST + ((kbl * NT + nt) * 32 + lane) * 16);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) mma(acc[nt], A0, xv[nt].x, xv[nt].y);  // k16 step 0
#pragma unroll
        for (int nt = 0; nt < NT; nt++) mma(acc[nt], A1, xv[nt].z, xv[nt].w);  // then step 1
      }
    }
    buf = buf + 1 == ST ? 0 : buf + 1;
  }
  cp_wait<0>();
  if (!act) return;

  // stores from registers: C fragment c0 (w-row g, act-row 2t) c1 (g, 2t+1) c2 (g+8, 2t) c3 (g+8, 2t+1); v = acc · gs,
  // one rounding (lin_kernel's S = 1 epilogue)
  const int n = (tb + warp) * 16 + g;
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const int m = m0 + nt * 8 + 2 * t;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int mm = m + (e & 1), nn = n + (e >> 1) * 8;
      if (mm >= a.M || nn >= a.N) continue;
      float v = acc[nt][e];
      if constexpr (!MU) v *= a.gs;
      if constexpr (F32) static_cast<float*>(a.y)[size_t(mm) * a.N + nn] = v;
      else static_cast<bf16*>(a.y)[size_t(mm) * a.N + nn] = __float2bfloat16_rn(v);
    }
  }
}

// ---- host: candidates, choice, launch ----------------------------------------------------------------------------------
struct Cfg {
  int nt, ck, st, q, groups, nc, w;  // NT, k32 blocks a stage, stages, CTAs an SM, row groups (gridDim.y), column parts,
                                     // warps a CTA (one tile each)
  int mul = 1;                       // the row groups' multiple of ⌈M / 64⌉ it was made from (P900 tune's key: 10·mul + q)
};

int g_sms = 48, g_thr_sm = 1536;
int g_regs[2][8][2][2][2] = {};  // [MU][NT − 1][CK 2 / 4][F32][PDL] registers a thread
int g_force = -1;             // tests (lin_mid_force): −1 the rule's choice, ≥ 0 candidate index of cands()

template <int NT, int CK, bool F32, bool PDL, bool MU>
void set1() {
  CUDA_CHECK(cudaFuncSetAttribute(kernel<NT, CK, F32, PDL, MU>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBlock));
  cudaFuncAttributes fa{};
  CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel<NT, CK, F32, PDL, MU>));
  g_regs[MU][NT - 1][CK == 4][F32][PDL] = fa.numRegs;
}
template <bool MU, int... I>
void set_all(std::integer_sequence<int, I...>) {
  (set1<I + 1, 2, false, false, MU>(), ...), (set1<I + 1, 2, false, true, MU>(), ...);
  (set1<I + 1, 2, true, false, MU>(), ...), (set1<I + 1, 2, true, true, MU>(), ...);
  (set1<I + 1, 4, false, false, MU>(), ...), (set1<I + 1, 4, false, true, MU>(), ...);
  (set1<I + 1, 4, true, false, MU>(), ...), (set1<I + 1, 4, true, true, MU>(), ...);
}
void init() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&g_thr_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
  set_all<false>(std::make_integer_sequence<int, 8>{});
  set_all<true>(std::make_integer_sequence<int, 8>{});
}

inline bool shape_ok(const Lin& L, int M) {
  return L.fmt == WMat::NVFP4 && L.split == 1 && M >= 1 && M <= kMaxRowsMid && L.npad / 16 >= kMinTilesSm * g_sms;
}
inline int stage_bytes(int w, int nt, int ck) { return w * ck * (Fmt<WMat::NVFP4>::TB + 32) + nt * ck * 512; }

// every launch shape of (L, M) that fits: row groups ⌈M/64⌉, twice, four times (≤ 8 groups, ≥ 8 rows each); q 1 or 2
// CTAs an SM; one tile a warp (W = ⌈T / nc⌉ ≤ 24 / 16 warps); the first of (ST, CK) = (4, 4), (3, 4), (4, 2), (3, 2)
// whose stages fit the CTA's shared memory; registers (the instantiation's numRegs) for q CTAs an SM
inline std::vector<Cfg> cands(const Lin& L, int M, bool f32, bool pdl) {
  std::vector<Cfg> out;
  if (!shape_ok(L, M)) return out;
  const int T = L.npad / 16, KB = L.k / 32, g0 = cdiv(M, 64), mu = L.nv_dec != 0;
  for (int mul : {1, 2, 4}) {
    const int groups = g0 * mul;
    if (groups > 8 || cdiv(M, groups) < 8 || (mul > 1 && cdiv(cdiv(M, groups), 8) == cdiv(cdiv(M, groups / 2), 8))) continue;
    const int nt = cdiv(cdiv(M, groups), 8), gr = cdiv(M, 8 * nt);
    for (int q = 1; q <= 2; q++) {
      if ((g_sms * q) % groups) continue;
      const int nc = std::min(T, g_sms * q / groups), w = cdiv(T, nc);
      if (w > (nt <= 4 && !mu ? 24 : 16)) continue;  // max_warps
      const int budget = q == 1 ? kSmemBlock : 102400 / 2 - 1024;
      static constexpr int kStCk[4][2] = {{4, 4}, {3, 4}, {4, 2}, {3, 2}};
      int st = 0, ck = 0;
      for (const auto& sc : kStCk)
        if (KB % sc[1] == 0 && sc[0] * stage_bytes(w, nt, sc[1]) <= budget) {
          st = sc[0], ck = sc[1];
          break;
        }
      if (!ck) continue;
      const int regs = (g_regs[mu][nt - 1][ck == 4][f32][pdl] + 7) / 8 * 8;
      if (q * w * 32 * regs > 65536 || q * w * 32 > g_thr_sm) continue;
      out.push_back(Cfg{nt, ck, st, q, gr, nc, w, mul});
    }
  }
  return out;
}

// the choice (scheduling only; glim-u4 runs 1–2 on C, 12 shapes × M 32 … 256): CK 4 only — a shape whose stages fit only
// 2 k32 blocks runs slower than the decode kernel / P004 (o, drafter down / fc at 96 / 128 rows: 1.9–2.3× vs 1.6–1.7×;
// −1: not taken); then the most warps an SM up to 12 (fewer leave the sub-cores idle), then the larger NT (each tile's
// dequant over more MMAs), then q 1 (x staged once an SM) — within 0–10 % of the fastest candidate where taken
inline int choose(const std::vector<Cfg>& cs) {
  auto key = [](const Cfg& c) { return std::make_tuple(std::min(c.q * c.w, 12), c.nt, -c.q); };
  int b = -1;
  for (int i = 0; i < int(cs.size()); i++)
    if (cs[i].ck == 4 && (b < 0 || key(cs[i]) > key(cs[b]))) b = i;
  return b;
}

template <int NT, int CK, bool F32>
void launch(const Lin& L, const bf16* x, void* y, int M, const Cfg& c, cudaStream_t s) {
  const int WST = c.w * CK * Fmt<WMat::NVFP4>::TB, SST = c.w * CK * Fmt<WMat::NVFP4>::SB;
  Args a{static_cast<const uint8_t*>(L.w), L.s, x, y, M, L.n, L.k, L.k / 32, L.npad / 16, c.nc, 8 * NT,
         c.st, WST, SST, stage_bytes(c.w, NT, CK), L.gs, nv_mr(L), nv_mg(L)};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(c.nc, c.groups);
  cfg.blockDim = dim3(32 * c.w);
  // at least half an SM's shared memory (q 1) / a third (q 2), so the one wave lands q CTAs on every SM — never two
  // stacked on one SM while another idles
  cfg.dynamicSmemBytes = std::max(c.st * a.STAGE, c.q == 1 ? 51200 : 34816);
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  const bool pdl = patch::on(patch::lin_pdl);  // P061, as the decode kernel / P114's
  if (pdl) {
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
  }
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  if (L.nv_dec) {  // forms 1 / 2: the MU instances
    if (pdl) CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<NT, CK, F32, true, true>, a));
    else CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<NT, CK, F32, false, true>, a));
    return;
  }
  if (pdl) CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<NT, CK, F32, true, false>, a));
  else CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel<NT, CK, F32, false, false>, a));
}

// the rule's choice for (L, M): −1 = not here (the caller's paths)
inline int rule(const Lin& L, int M, const std::vector<Cfg>& cs) {
  if (M < kMinRows || M > kMaxRowsTake || (L.npad / 16 < kSmallTiles * g_sms && M < 64)) return -1;
  return choose(cs);
}

// lin_forward's NVFP4 branch (P2924 on): false = not covered here (the caller's paths run). tp: P900 tune's pick, looked
// up by the caller (core/tune.h kLinMid, per form: forms 1 / 2 key their kNvMu kernels) — 0 / 1 not here, 10·m + q
// that launch shape (absent at this M: the rule); −1 (no row): the rule
template <bool F32>
bool forward(const Lin& L, const bf16* x, void* y, int M, cudaStream_t s, int tp = -1) {
  if (!shape_ok(L, M)) return false;
  if (g_force >= 0) tp = -1;
  if (tp == 0 || tp == 1) return false;
  const auto cs = cands(L, M, F32, patch::on(patch::lin_pdl));
  if (cs.empty()) return false;
  int b = -1;
  if (g_force >= 0) {
    if (g_force >= int(cs.size())) qlog::fail("linear", "lin_mid candidate %d of %zu (M %d)", g_force, cs.size(), M);
    b = g_force;
  } else {
    for (int i = 0; i < int(cs.size()) && tp > 0; i++)
      if (10 * cs[i].mul + cs[i].q == tp) b = i;
    if (b < 0) b = rule(L, M, cs);
    if (b < 0) return false;
  }
  const Cfg& c = cs[b];
  auto go = [&](auto ntc) {
    constexpr int NT = decltype(ntc)::value;
    if (c.ck == 4) launch<NT, 4, F32>(L, x, y, M, c, s);
    else launch<NT, 2, F32>(L, x, y, M, c, s);
  };
  switch (c.nt) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 5: go(std::integral_constant<int, 5>{}); break;
    case 6: go(std::integral_constant<int, 6>{}); break;
    case 7: go(std::integral_constant<int, 7>{}); break;
    default: go(std::integral_constant<int, 8>{}); break;
  }
  return true;
}

}  // namespace mid
