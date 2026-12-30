// moe.h — DeepSeek-V4.1-Flash-1214 routed MoE on this rank (TP2): the router (sqrtsoftplus scores, the bias for the
// choice only, top-K, ×1.5), the routed EXL3 experts (w1 gate, w3 up, w2 down: SwiGLU with clamp 10, the routing weight
// applied before w2) and their sum in expert-id order (fp32). One code for the 40 main layers (384 experts, top-6) and
// the DSpark drafter's three MoE stages (128 experts, top-3). The shared expert is not here (dense EXL3, the model's):
// moe_combine can add its output to the routed sum before the model's all-reduce.
// Behaviour: the official inference/model.py (HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa) Gate.forward,
// Expert.forward, MoE.forward; weights: the EXL3 2.8 pack (exllamav3 mul1 codebook, every expert its own width:
// the pack's config.json quantization_config.widths — w1 / w3 K 2.5 / 3 / 3.5 / 4 together, w2 K 3 / 3.5 / 4; the drafter K 4).
//
// Placement (MoeCfg::split; the rank's tensors as the tensor table gives them):
//   kMoeEP  rank r holds experts [r E/2, (r + 1) E/2) whole and computes only the pairs routed to them — the official
//           MoE on world_size 2 (each rank's y over its experts in id order, then the fp32 all-reduce). The default.
//   kMoeTP  every rank holds every expert's intermediate half: w1 / w3 output columns and w2 input rows [1152 r, +1152);
//           it computes every pair, its w2 output a partial over its half (then the all-reduce). The busiest rank of EP
//           reads ~1.16× (c1 verify) / 1.08× (c4) the even split's expert bytes and does ~1.10× its prefill pairs (the
//           1214 routing records) — TP has no such wait; the same kernels at ni = 1152.
//
// Numerics, per pair (row t, slot k) → expert e, weight w (every op fp32 round-to-nearest, never contracted):
//   router  ℓ[t][e] = L0 + L1, L_h = Σ_{k ∈ [2560 h, +2560)} fp32(y[t][k]) · fp32(gate.weight[e][k]) (bf16 × bf16: each
//           product exact): lane c of a warp sums k = 2560 h + 256 i + 8 c + j (i = 0..9, j = 0..7 ascending) by fmaf
//           from 0, the 32 lane partials by the xor tree 16, 8, 4, 2, 1 (out = own + other) — the same chain in the
//           decode and prefill kernels, at any T (Linear on x.float(), weight.float(); gate_temp 1).
//           s = sqrt_rn(ℓ > 20 ? ℓ : log1pf(expf(ℓ)))         (F.softplus beta 1 threshold 20, then .sqrt())
//           c = s + b[e], b = bias_vl when the row is an image-span token (img[t] ≠ 0 and the layer has bias_vl), else
//           bias; slots = the K largest c, descending, equal c → the lower expert id (moe_common topk_strided<E/32, K>)
//           Σ = the K slots' s added in slot order from 0;  w_k = (s_k / (Σ + 1e-20)) · 1.5   (norm_topk_prob, route_scale)
//   expert  xg = fp16(H128(y · suh1[e]) · 2^-3.5), xu = fp16(H128(y · suh3[e]) · 2^-3.5)           (5120 each; the two
//           sign/scale vectors differ: exllamav3 folds each matrix's own input-channel scales into its suh)
//           g = bf16(H128(xg @ W1'[e]) · 2^-3.5 · svh1[e]), u = bf16(H128(xu @ W3'[e]) · 2^-3.5 · svh3[e])   [ni]
//           g = min(g, 10), u = min(max(u, −10), 10)                         (swiglu_limit 10: up both sides, gate above)
//           a = bf16(w · (silu(g) · u)), silu(g) = g / (1 + expf(−g))
//           xd = fp16(H128(a · suh2[e]) · 2^-3.5)                                                      [ni]
//           d = bf16(H128(xd @ W2'[e]) · 2^-3.5 · svh2[e])                                             [5120]
//   combine out[t] = acc (+ add[t]): acc = 0, then acc = acc + fp32(d) over the row's pairs on this rank in ascending
//           expert id (MoE.forward's y[idx] += expert(...) loop), then + add (the shared expert, the caller's); stored
//           fp32 or bf16 — the model all-reduces it (rdma_ar) and rounds to bf16 where the official does.
// Every (pair, 16×16 output tile) is one MMA chain: acc = 0; for kt = 0 … K/16 − 1 ascending: acc = mma(A_kt, B_kt, acc)
// — the same in the decode and prefill kernels, whatever T, the other rows or the item grouping: rows are bitwise
// batch invariant and a prefill row == the same row decoded (xd, d, out). Grouping by expert is an integer counting sort.
//
// Kernel ladder (common/docs/ladder.md) — Family: MoE experts + routing  Format: EXL3 mul1 A16, a width an expert
// (K2 = 2K 5 … 8; a CTA's item is one expert: with_k2 picks the templated body, registers / smem = the widest)
// Regimes: decode / mid ≤ 128 rows (16-row items, operands from L2) | prefill > 128 (64-row items, operands staged by
// cp.async in 64-k chunks) | long ctx n/a.
//   - step kind from the model (dec: decode / verify / draft, T ≤ 128; prompt chunk: false) — it picks kernels, not bits
//   - PDL entry everywhere: the router requests its weights before griddepcontrol.wait, the experts their item and first
//     weight groups (the plan finished ≥ 2 launches back); activations read after it
//   - workspaces (MoeScratch) reserved at load per concurrent stream, sized by rows only (never by patch state)
//   - graph-capturable: no host sync, no allocation; the plan and the counts are device-side (grids sized by host bounds,
//     CTAs past the plan's items return)
//   v1 = the ladder's base step (these bits); later steps keep them: the combine in the down epilogue by moe_common
//   chain16 (no dq); one persistent decode launch = P2711 moe_dec_q (p2711_moe_dec_q.cuh: 8 ≤ T ≤ 48 rows); below it
//   (T ≤ 8: items ≤ 8 members) the MMA turned over = P4900 moe_t8 (moe.cu chain_dec_t8: the decoded tile as A, the
//   rows as B — one m16n8k16 a tile; 127 registers, two CTAs an SM), the rotation's loads first = P4902 moe_rot_ld;
//   P2711's units of ≤ 8 members turned over the same way and the main layers' queue from 4 rows = P4904 moe_q_t8;
//   the main layers' router at ≥ 12 rows two experts a warp = P4925 moe_router2 (k_router2).
//   Tried 12-29 for the decode kind, not faster (test_moe --dec / --fold, the same bits): L2 read-ahead of the weight
//   groups (P4901, +3 … +6 µs), the router + plan as one launch of 16-expert CTAs (P4903, +3 µs at T 1 / 6, ± 0 at 24),
//   the combine in the down's last CTA of each block (P4926, +2.5 … +11.4 µs).
//   Tried, not faster (12-17, test_moe prefill 8192 rank 0, the same
//   bits): Ergo's P2950 form (the decoded tile as the MMA's A, 8-row groups of members as B, 3–4 stages, L2-hinted
//   loads; k_rot kept — its in-kernel rotation would be redone by each of an item's 9 (TP) / 18 (EP) column CTAs, two
//   operands) — experts TP 39.59 → 39.44 ms, EP 33.84 → 34.05 (8 warps); up / down 16-warp forms within ±1 %. 12-25
//   (TP 8192, the same bits, retired P4750 / P4751 / P4753): each range's up over its item window (Mistral 5 Flash
//   P2985) 38.85 → 39.31 ms, the down alone in the P2950 form (P2987) 38.85 → 38.51, L2 bulk prefetch of the down's
//   weights 4 chunks ahead: the down 10.23 → 10.22 ms. Stages then: rot 7.0 (≈ its byte floor), up 21.5, down 11.0 ms.
//   Not tried again: 128-row items (Inkling P2715, Ergo P2950's notes, Mistral 5 Flash P2986: slower each time).
//   12-25 (pf2, retired P4770 / P4771, the same bits): the up / down warp-specialized and persistent (two items of an
//   expert as a 128-row supertile, a producer warpgroup + mbarrier ring, 8 consumer warps, one CTA an SM) — experts at
//   best 39.18 → 38.64 ms (consumer decode, pipelined; noise ~0.25), the producers decoding (4 or 8 warps, words 1 or 3 blocks
//   ahead) no faster than the base; the down slower. Knockouts (consumer-decode form): no MMA −6.8, no decode −3.5, no
//   epilogue −3.6 (one CTA an SM: nothing beside it), no copies −1.2 ms (results/runs/2026-12-25-dsv41-pf2/result.md).
//   12-29 (pfm, TP 8192, the same bits, retired P4920–P4924; knockouts of these kernels: test_moe --ko, PLUS_MOE_KO
//   builds): the next range's rotation in the up CTAs 38.9 → +0.98 ms, beside them on a side stream +1.64, 32-k stages
//   4 deep +2.79, the down epilogue's H128 on the fragments −0.37 (noise), group barriers + hoisted staging +1.56.
//   Knockouts (the up alone 21.2 ms): MMA-only form 13.3, no decode −2.0, no copies −3.2, no epilogue −1.0, no barriers
//   −1.7, operands from L2 −0.4 — the parts add up (results/runs/2026-12-29-dsv41-spd/pfm/cause.md).
//   12-29 wave 2 (pfm2, test_moe TP 8192 / the final chunk's row counts, the same bits): P4970 moe_pf_tok — the ranges'
//   xh in the dq region (2 ranges at 8,192 rows, 1 at ≤ 4,096) rotated by row (y read once a row a range): experts
//   38.99 → 38.15 ms (a full-size xh of its own, +0.94 GiB, one range: −0.92 — the bounded form kept); the up on
//   mbarrier rings fed by one 128-byte bulk copy a row (P4971, retired: up 21 → 42 ms — the copies' issue), the
//   prompt-kind router on k_router2 (P4973, retired: route 4.14 → 5.16 ms). The base at the tail layers' row counts:
//   128 / 509 / 1144 / 1779 / 2414 rows 0.98 / 1.01 / 1.07 / 1.10 / 1.15× the all-bytes floor
//   (results/runs/2026-12-29-dsv41-spd/pfm2/NOTES.md).
//   12-30 (pfm2 r2, same bits, on from 1,024 rows): P4970 + P4975 moe_pf_tma (the up / down operands by tensor TMA into
//   two-stage mbarrier rings, no block barrier in the k loop) 39.36 → 36.48 ms, + P4974 (weights asked of L2 four chunks
//   ahead) 36.39 → 35.91. Retired: persistent units (P4972 +0.25), 32-k stages four deep (P4978 +2.46), a full-size xh
//   (one range, +0.94 GiB: +0.90), k_rot_tok's suh loads ahead (P4977, noise). The tail rows after: 1.03–1.11× the
//   all-bytes floor.
#pragma once
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"

namespace PLUS_NS {

constexpr int kMoeH = 5120;                    // hidden (dim)
constexpr int kMoeI = 2304;                    // expert intermediate (moe_inter_dim)
constexpr int kMoeEMain = 384, kMoeKMain = 6;  // main layers: n_routed_experts, n_activated_experts
constexpr int kMoeEDraft = 128, kMoeKDraft = 3;  // DSpark stages: dspark_n_routed_experts, dspark_n_activated_experts
constexpr int kMoeWorld = 2;
constexpr int kMoeDecMax = 128;                // dec kind: rows a call (T · K ≤ 1024 pairs in the one-block plan)
constexpr float kMoeRouteScale = 1.5f;         // route_scale
constexpr float kMoeSwiglu = 10.f;             // swiglu_limit
constexpr float kMoeNormEps = 1e-20f;          // the top-k renormalisation's epsilon (model.py: "not norm_eps")
constexpr float kMoeSoftplusTh = 20.f;         // F.softplus threshold (beta 1)

enum MoeSplit : int { kMoeEP = 0, kMoeTP = 1 };
// One MoE's shape on this rank. E / K: 384 / 6 (main) or 128 / 3 (drafter); split and rank as above.
struct MoeCfg {
  int E = kMoeEMain, K = kMoeKMain, split = kMoeEP, rank = 0;
  int ne() const { return split == kMoeEP ? E / kMoeWorld : E; }             // experts held (local ids 0 … ne − 1)
  int e0() const { return split == kMoeEP ? rank * (E / kMoeWorld) : 0; }    // global id of local expert 0
  int ni() const { return split == kMoeEP ? kMoeI : kMoeI / kMoeWorld; }     // intermediate columns held
  int i0() const { return split == kMoeEP ? 0 : rank * (kMoeI / kMoeWorld); }  // their first (TP: w1 / w3 columns, w2 rows)
};
constexpr bool moe_cfg_ok(int E, int K) {
  return (E == kMoeEMain && K == kMoeKMain) || (E == kMoeEDraft && K == kMoeKDraft);
}
constexpr bool moe_k2_any(int k2) { return k2 >= 5 && k2 <= 8; }  // K 2.5 / 3 / 3.5 / 4 (2·K; mul1; K 2 not built)
// uint32 of one packed matrix slice (w1, w3: [5120 → ni], w2: [ni → 5120]) at k2: (5120/16)·(ni/16) tiles of 4·k2 words
constexpr size_t moe_q_words(int ni, int k2) { return size_t(kMoeH / 16) * size_t(ni / 16) * size_t(4 * k2); }

// One MoE on this rank (device memory). Local expert le (global e0 + le):
//   gu  at gu + eu[le].x: w1 (moe_q_words(ni, k2u) words) then w3 (the same count), k2u = eu[le].y — each packed by
//       moe_pack as fmt_exl3.cuh Grp<k2, mul1> groups [320/KT kg][ni/32 np][kGW] (KT k tiles × column tiles 2 np,
//       2 np + 1)
//   d   at d + ed[le].x: w2, k2d = ed[le].y, groups [(ni/16)/KT kg][160 np][kGW]
// The experts lie back to back in local id order (moe_load; any order works: the tables say where).
struct MoeW {
  MoeCfg c;
  const bf16* router = nullptr;   // gate.weight bf16 [E][5120] (replicated)
  const float* bias = nullptr;    // gate.bias fp32 [E]
  const float* bias_vl = nullptr; // gate.bias_vl fp32 [E] (main layers; null: no image rows — the drafter)
  const uint32_t* gu = nullptr;
  const uint32_t* d = nullptr;
  const uint2* eu = nullptr;      // [ne] (word offset of w1 in gu, k2 of w1 / w3)
  const uint2* ed = nullptr;      // [ne] (word offset of w2 in d, k2 of w2)
  const half* suh1 = nullptr;     // w1.suh fp16 [ne][5120]
  const half* suh3 = nullptr;     // w3.suh fp16 [ne][5120]
  const half* svh1 = nullptr;     // w1.svh fp16 [ne][ni] (this rank's columns)
  const half* svh3 = nullptr;     // w3.svh fp16 [ne][ni]
  const half* suh2 = nullptr;     // w2.suh fp16 [ne][ni] (this rank's rows)
  const half* svh2 = nullptr;     // w2.svh fp16 [ne][5120]
};
// One expert's stored slices (int16 device memory, the tensor table's rank slice: w1 / w3 [320][ni/16][8·k2u],
// w2 [ni/16][320][8·k2d]) → its packed gu (2 · moe_q_words(ni, k2u) uint32: w1 then w3) and d (moe_q_words(ni, k2d)).
void moe_pack(int ni, int k2u, int k2d, const int16_t* w1, const int16_t* w3, const int16_t* w2, uint32_t* gu,
              uint32_t* d, cudaStream_t s);

// Load (host + device on s): prefix "layers.<L>.ffn." or "mtp.<S>.ffn."; gate.weight / gate.bias (rep), gate.bias_vl
// when vl (main layers: rep), and this rank's experts — EP: experts.<e>.{w1,w3,w2}.{trellis,suh,svh,mul1} of
// e ∈ [e0, e0 + ne) whole (the table's own:r rows); TP: of every e, w1 / w3 trellis d1 + svh d0 + suh rep, w2 trellis
// d0 + suh d0 + svh rep (tools/tensor_table.py). Checks shapes, widths (w1 == w3, moe_k2_any) and the mul1 constant.
// Device memory goes to allocs (the caller frees it).
void moe_load(const Weights& w, const std::string& prefix, const MoeCfg& c, bool vl, MoeW& W,
              std::vector<void*>& allocs, cudaStream_t s);

// Scratch of one call chain (route … combine) for up to max_rows rows (stream-ordered: one per concurrent stream,
// reserved at load): logits [T][2][E], ids / wts / local ids [T·K], the plan, the up operand xh (one member range,
// ≤ 4096 members × 2 × 5120 fp16), xd [T·K][ni] fp16 by member, dq [T·K][5120] bf16 by pair. ≈ 92 KB a row at K 6
// (EP) + the up operand: 8192 rows ≈ 0.78 GiB, 128 rows ≈ 26 MiB (moe_scratch_bytes).
struct MoeScratch;
size_t moe_scratch_bytes(const MoeCfg& c, int max_rows);
MoeScratch* moe_scratch(const MoeCfg& c, int max_rows);
void moe_scratch_free(MoeScratch* s);

// 1. Routing (every rank, the same bits): y bf16 [T, 5120] (the MoE input: ffn_norm's output, contiguous), img uint8 [T]
// (≠ 0: an image-span row → bias_vl; null: all text) → ids int32 [T, K] (global expert ids, slot order), wts fp32 [T, K]
// (null: the scratch's own) and the plan of this rank's pairs in the scratch (pairs grouped by local expert in id order,
// pairs ascending; items of ≤ 16 (dec) / 64 (prefill) pairs). dec = the step kind (decode / verify / draft: true,
// T ≤ 128; prompt chunk: false) — it picks the kernels, never the bits.
void moe_route(const MoeW& W, MoeScratch* sc, const bf16* y, const uint8_t* img, int T, bool dec, int* ids,
               float* wts, cudaStream_t s);
// The plan from given ids / wts (int32 / fp32 [T, K], slot order — tests, or a caller's own routing) into the scratch,
// without the router: the same plan kernels as moe_route's on the same kind.
void moe_plan_ids(const MoeW& W, MoeScratch* sc, const int* ids, const float* wts, int T, bool dec, cudaStream_t s);
// 2. Experts: y (the route's input), ids / wts (the route's outputs; null: the scratch's) → dq (by pair) in the scratch:
// the up (the operand rotations, gate | up, the activation, the down's operand rotation → xd) and the down (→ dq).
// q8 (prompt chunks only; the decode kind ignores it): −1 the A16 kernels above; kMoeQ8Fp8U the official precision
// (model.py linear 181–198) — see "official precision" below.
constexpr int kMoeQ8Fp8U = 2;  // = fmt_exl3.cuh exl3::kQ8Fp8U
void moe_experts(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, const float* wts, int T, bool dec,
                 cudaStream_t s, int q8 = -1);
// 3. Combine: out [T, ldo] (fp32 if out_f32, else bf16; columns 0 … 5119) = the routed sum in expert-id order of the
// row's pairs on this rank (+ add [T, lda]: fp32 if add_f32, else bf16; null: none). ids: as moe_experts'. Row-wise:
// t0 / T may cut the rows anywhere (rows [t0, t0 + T) of the chain: ids, add and out given at row t0).
void moe_combine(const MoeW& W, MoeScratch* sc, const int* ids, int T, const void* add, bool add_f32, long lda,
                 void* out, bool out_f32, long ldo, cudaStream_t s, int t0 = 0);
// P4944 moe_q_comb: experts then combine as one call — under P2711 (moe_comb_folds: a decode-kind call the queue runs,
// the patch on) the combine runs inside the queue's down epilogue (a row's 128-column block summed in expert-id order +
// add by the last of its local pairs to finish it, integer tickets; EP rows with no local pair by a unit of their own:
// moe_combine's values); otherwise moe_experts + moe_combine. The model skips its moe_combine when it folds.
bool moe_comb_folds(const MoeW& W, int T, bool dec);
void moe_experts_comb(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, const float* wts, int T, bool dec,
                      const void* add, bool add_f32, long lda, void* out, bool out_f32, long ldo, cudaStream_t s,
                      int q8 = -1);
// route + experts + combine (ids / wts the scratch's; P4944's fold when it applies)
void moe_forward(const MoeW& W, MoeScratch* sc, const bf16* y, const uint8_t* img, int T, bool dec, const void* add,
                 bool add_f32, long lda, void* out, bool out_f32, long ldo, cudaStream_t s, int q8 = -1);
// Official precision (q8 = kMoeQ8Fp8U; kernels/moe/q8_pf.cuh): DeepSeek's model.py linear (181–198) passes every
// quantized linear's input through act_quant — per row and 32-block along K (model.py:27 fp8_block_size = 32),
// s = 2^ceil(log2(max(amax, 1e-4) / 448)) (UE8M0), q = e4m3(x / s) — and the FP4 experts run W4A8. Here, in the EXL3
// basis (the activation after H128 · suh, as the weights): fmt_exl3.cuh Q8FU — w1 / w3 operands x = H128(y · suh) ·
// 2^-3.5 in fp32 → e4m3 + a UE8M0 byte per 32-block (once a member, k_rot's place), the down's operand x = H128(a · suh2)
// · 2^-3.5 in fp32 (the up epilogue, a as before) → the same; weights e4m3 of the fp16 mul1 values; the block-scale
// mma.m16n8k32 (the row's 32-block byte as B's scale, 2^0 for the weights) summed in place over k from +0; g / u / d =
// F, then the A16 epilogues' math. (Until 12-17 the scale was a 128-block — coarser than the official 32.) Row-wise (per row and block; sums per row): batch invariant,
// deterministic; not the A16 bits. The scratch's xh / xd hold the 8-bit rows (xh8 2·5120 + 512 B a member of the range,
// xd8 ni + 128 B a member): no extra memory. Measured 12-17 (test_moe --q8, prefill 8192, rank 0, synthetic 2.8-pack
// widths; the 128-block form): TP experts 38.79 → 30.48 ms, route + experts + combine 46.07 → 37.89; EP 34.37 → 26.70,
// 39.97 → 32.49; the output vs A16's rel 6.9e-2 (the precision, not an error: operands bitwise act_quant's, the sums vs
// fp64 7e-7).

// ---- tests ---------------------------------------------------------------------------------------------------------
// Device views of the last route / plan / experts: logit halves fp32 [T][2][E] (ℓ = L0 + L1), info int32 [4] (items,
// used local experts, local pairs = members), items int4 [info[0]] (local expert, first member, count, 0), members int32
// [info[2]] (pair index t·K + k of each member), lid int32 [T·K] (local expert of each pair, −1: another rank's),
// xd fp16 [members][ni] (by member), dq bf16 [T·K][5120] (by pair; only this rank's pairs written)
const float* moe_logits(const MoeScratch* sc);
const int* moe_info(const MoeScratch* sc);
const int4* moe_items(const MoeScratch* sc);
const int* moe_members(const MoeScratch* sc);
const int* moe_lid(const MoeScratch* sc);
const half* moe_xd(const MoeScratch* sc);
const bf16* moe_dq(const MoeScratch* sc);
// One packed matrix (gu + eu[le].x for w1, + moe_q_words(ni, k2) for w3; d + ed[le].x for w2) → W' fp16 row-major as
// the kernels decode it: w1 / w3 [5120][ni], w2 [ni][5120]
void moe_wprime(const uint32_t* packed, int ni, int k2, bool down, half* out, cudaStream_t s);
// The intermediates (xh, xd, dq) filled with a NaN pattern, so a kernel that skips a store shows
void moe_scratch_poison(MoeScratch* sc, cudaStream_t s);
// Raw probe (null: off): the MMA sums before the epilogues, fp32 — up [members][2][ni] (gate | up, by member), down
// [members][5120] (by member). Timing never runs with it on.
void moe_test_raw(float* raw_up, float* raw_dn);
// Tests only (stage ms): the A16 launches a moe_experts call issues (prompt kind, and the decode kind's base below
// P2711's rows) — 2 rot, 4 up, 8 down; default all
void moe_test_stages(int mask);
// Tests only: the decode kind's base kernels in a test form — ko 0 the patches decide, 1 no MMA, 2 no decode
// (knockouts), 4 the transposed chain (P4900's form); qmin: P2711's first row count (−1: the patches') — and the decode
// route's launches (mask: 1 the router, 2 the plan; default 3), r2min: P4925's first row count (−1: its own, 12)
void moe_test_ko(int ko, int qmin);
void moe_test_route(int mask, int r2min);
// Tests only (PLUS_MOE_KO builds, TP NI 1152): the base prompt-kind up / down timed as a knockout form (moe.cu ko_up /
// ko_dn: outputs meaningless); 0 = the kernels
void moe_test_ko_pf(int up, int dn);
// the scratch's xh (the last range's up operand rows: fp16 A16 / xh8 under q8) — tests
const void* moe_xh(const MoeScratch* sc);
// Tests only: P4970's up operand rows in buf (fp16 [rows][2][5120], device; null: the dq region) — rows ≥ the call's
// pairs: one range
void moe_test_xh(void* buf, long rows);
// A plain read of n local experts' packed words (device int32 [n] local ids: w1, w3, w2 at their widths; 16-byte
// streaming loads over the GPU) — the bytes the expert kernels read, for the plain-read ratio
void moe_read_experts(const MoeW& W, const int* le, int n, cudaStream_t s);
// The decode kernels' weight loads alone (the last plan's items, T rows: k_up_dec's grid and addresses if up, else
// k_dn_dec's; 8 groups in flight a warp, no decode / MMA / operands) — test_moe's access-pattern floor
void moe_read_pattern(const MoeW& W, const MoeScratch* sc, int T, bool up, cudaStream_t s);
// The last route / plan's used local experts (an expert's first item) → acc[0] += their count, acc[1] += their bytes
// (packed w1 + w3 + w2 at their widths + the fp16 suh / svh: test_moe's floor bytes); acc device uint64 [2]. One CTA,
// stream-ordered (a plain launch: waits for the plan), reads nothing the kernels write — the engine's expert-count probe
// (Engine::expert_count: step_prof --experts, the verify step's byte floor)
void moe_count_used(const MoeW& W, const MoeScratch* sc, unsigned long long* acc, cudaStream_t s);

}  // namespace PLUS_NS
