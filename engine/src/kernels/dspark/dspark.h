// dspark.h — the DSpark drafter's own kernels (DeepSeek-V4.1-Flash-1214, the checkpoint's mtp.0–2: model/dspark.h is
// the drafter, this is its kernel contract). Behaviour: the official inference/model.py (HF deepseek-ai/DeepSeek-V4.1-
// Flash-1214 @1589ebaa) DSparkAttention.forward (1034–1077), RMSNorm (281–293), apply_rotary_emb (392–406), act_quant
// in place (kernel.py: FP8 E4M3 with a UE8M0 scale per 32, round_scale), sparse_attn (kernel.py 311–405: 64-key blocks,
// running max from −1e30, P → bf16 for P·V, the sink in the denominator), DSparkMarkovHead / DSparkConfidenceHead
// (1080–1100). The linears (EXL3 4 bits, A16), the MoE (kernels/moe), the mHC boundaries (common mhc_lib, dsp_mhc.cu)
// and the draws (common kernels/sample P811 Gumbel) are not here.
//
// Rows of a draft call: B sequences × kDrBlock (5) block rows, call row m = 5 b + j (j = 0 … 4) at position
// anchor + j (anchor = the sequence's q.pos: the position of `last`, row 0's token; rows 1 … 4 the noise token).
// A row's attention: the window — the drafter's context KV of positions [anchor − n, anchor − 1], n = min(128, anchor)
// (the stage's ring rows, written from the target's rows: dsp_kv_ring) — and the block's 5 rows, no causal mask inside
// the block (model.py get_dspark_topk_idxs: every block row sees all block_size keys). Key order of the softmax (the
// official kernel's index order): the window by ring slot s = 0 … n − 1 (position p ≡ s mod 128 — the official ring of
// 128), then the block rows 0 … 4; blocks of 64 keys in that order.
//
// Numerics (every op fp32 round-to-nearest where written, never contracted; per row a fixed chain whatever M is: batch
// invariant, deterministic):
//   rms     y = bf16(fp32(w) · (x · rsqrt(Σx² / n + 1e-20)))  (x the bf16 input — an fp32 input rounded to bf16 first);
//           Σx² per thread over its dims in order, then the warp xor tree 16 … 1, the warps' sums in order
//   rope    pairs (2i, 2i + 1) of the last 64 dims: θ_i = fl(p · inv_i), inv_i = fp32(1 / 10000^(2i / 64));
//           (a, b) → bf16(a·cos − b·sin), bf16(a·sin + b·cos); inverse (the output): bf16(a·cos + b·sin), bf16(b·cos − a·sin)
//           (sincosf; a, b the bf16 values)
//   fp8     per 32 dims: amax = max(max|x|, 1e-4), e = the exponent of fl(amax · fl(1/448)) rounded up (+1 unless a power
//           of two), q = e4m3_rn(clamp(x / 2^e, ±448)); the row = 512 q ‖ 16 (e + 127) (528 B, consts.h kWinRowBytes);
//           its value q · 2^e (exact in bf16)
//   attn    per (row, head): s_k = fl(Σ_d q_d k_d) · 512^-0.5 (thread t: dims 4t … 4t + 3 by fmaf from 0, the xor tree,
//           the 4 warps' sums in order); per 64-key block: m' = max(m, block max), P_k = expf(s_k − m'),
//           l = l · expf(m − m') + Σ P_k (tree in a fixed order), acc_d = acc_d · expf(m − m') + Σ_k fp32(bf16(P_k)) · v_kd
//           (keys in order); end: l += expf(sink_h − m); o = bf16(acc / l), its last 64 dims rotated back at the row's pos
//   markov  z[v] += Σ_r fp32(E[prev][r]) · fp32(W[v][r]) (r = 8 lane + j: lane sums by fmaf, then the xor tree)
//   conf    c = Σ_k w_k · x_k over [ol (5120) ; E[prev] (256)] fp32 (thread t: k = t, t + 256, … by fmaf, then the tree)
// Every launcher: graph-capturable (no host sync, no allocation); rows / meta are device arrays.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

#include "core/cache.h"  // RingView
#include "core/common.h"
#include "kernels/exl3/exl3_dense.h"  // Exl3Lin (P3350: the target head's slice)
#include "kernels/sample/gumbel.cuh"  // GumbelRec (P3312)

namespace PLUS_NS {

constexpr int kDspHeadsR = 32;            // query heads of this rank (kHeadsR)
constexpr int kDspHd = 512;               // head dim = the latent KV row
constexpr int kDspRope = 64;              // RoPE dims (the last 64)
constexpr int kDspWin = 128;              // the drafter's window (model.py window_size)
constexpr int kDspRow = 528;              // a ring row: 512 e4m3 ‖ 16 ue8m0
constexpr int kDspRingRows = 128 + 64;    // ring rows a stage a slot (row = pos mod 192: a verify's rows past the kept
                                          // ones never land on a window row a later draft reads — consts.h kWinRing)
constexpr int kDspBlock = 5;              // block rows a sequence (dspark_block_size)
constexpr int kDspMarkov = 256;           // dspark_markov_rank

// one block row of a draft call
struct DspRow {
  int slot;    // the sequence's cache slot
  int pos;     // this row's position (anchor + j)
  int anchor;  // the block's row 0 position (q.pos): window = [anchor − n, anchor − 1], n = min(128, anchor)
  int b0;      // the call row of the block's row 0 (its rows b0 … b0 + 4)
};

// the drafter's RoPE (plain θ 10,000, no YaRN: compress ratio 0) — inv [32] fp32 on the host
void dsp_rope_inv(float* inv32);
// shared-memory opt-ins (once at load, before any graph capture)
void dsp_init();

// RMSNorm rows: x bf16 [M][n] (ldx) → y bf16 [M][n] (ldy) (n: 5120, 1280, 512)
void dsp_rms(const bf16* x, long ldx, int M, int n, const bf16* w, bf16* y, long ldy, cudaStream_t s);
// the same from fp32 rows (each value rounded to bf16 first: an EXL3 linear's fp32 output read as the official bf16);
// rs (or nullptr = 1): a power of two a row, multiplied into that row's bf16 values first (exact) — main_proj's range rule
void dsp_rms_f32(const float* x, long ldx, int M, int n, const bf16* w, bf16* y, long ldy, cudaStream_t s,
                 const float* rs = nullptr);
// main_proj's input range (the pack's EXL3 main_proj takes fp16 activations; the main hidden, the raw stream mean of
// layers 37-39, reaches ~2.1e5): per row k = max(0, ceil(log2(max|x| / 65504))) — for bf16 x exactly max(0, e − 15),
// e the row max's exponent — xs = x / 2^k (exact in bf16), rs = 2^k; rows in range are copied bit for bit (k 0). The
// conversion (quant.py main_x_of) and the reference (dsv41_ref.py) run the same rule: main_norm(main_proj(x / 2^k) · 2^k)
void dsp_main_in(const bf16* x, long ldx, int M, int n, bf16* xs, long ldxs, float* rs, cudaStream_t s);
// embedding rows: out[m] = table[ids[m]] (bf16 [V][n], the whole table on this rank)
void dsp_embed(const int* ids, int M, const bf16* table, int n, bf16* out, cudaStream_t s);
// q [M][32][512] bf16 in place: RoPE of each head's last 64 dims at rows[m].pos
void dsp_q_rope(bf16* q, int M, const DspRow* rows, const float* inv, cudaStream_t s);
// the block's KV rows: kv [M][512] bf16 (kv_norm's output) → RoPE at rows[m].pos → FP8 → out [M][512] bf16 (dequantized)
void dsp_kv_block(const bf16* kv, int M, const DspRow* rows, const float* inv, bf16* out, cudaStream_t s);
// context rows: kv [K][512] bf16 (ldkv) at pos[k] of slot[k] → RoPE → FP8 → ring.at(slot, pos) (528 B)
void dsp_kv_ring(const bf16* kv, long ldkv, int K, const int* pos, const int* slot, const float* inv, RingView ring,
                 cudaStream_t s);
// the stage's attention: q [M][32][512] (RoPE'd), kblk [M][512] (dsp_kv_block), the ring, sink [32] fp32 (this rank's
// heads) → o [M][32][512] bf16 (the output's RoPE undone). P3115 dsp_attn_blk (M a multiple of 5: call rows 5 b … 5 b + 4
// one block — the same slot, anchor and b0): a CTA a (block, head), the keys read once for the block's 5 rows — same bits
void dsp_attn(const bf16* q, const bf16* kblk, const DspRow* rows, int M, RingView ring, const float* sink,
              const float* inv, bf16* o, cudaStream_t s);
// the shared expert's activation: act [M][n] = bf16(silu(min(g, 10)) · clamp(u, ±10)) (g, u bf16 [M][n]; silu(x) =
// x / (1 + expf(−x)))
void dsp_swiglu(const bf16* g, const bf16* u, int M, int n, bf16* act, cudaStream_t s);
// y = bf16(x), n elements
void dsp_to_bf16(const float* x, size_t n, bf16* y, cudaStream_t s);
// Markov bias of chain step i: rows b < B (≤ 16) of z (fp32, row b at z + b·ldz, this rank's vocabulary part of Vp
// ids) += W · E[prev[b · ps]] (E bf16 [V][256] whole, W bf16 [Vp][256] this rank's rows). rev (P3311 dsp_mk_alt, odd
// chain steps): W's rows read from the last down — the rows the step before read last are still in L2 (24 MiB of the
// 31.6 MiB part); each row's value is the same chain: same bits
void dsp_markov(float* z, long ldz, int B, const int* prev, int ps, const bf16* E, const bf16* W, int Vp, cudaStream_t s,
                bool rev = false);
// P3312 dsp_mk_draw: dsp_markov and the common gumbel_part_rows (kernels/sample: P811's part rec of the vocabulary part,
// ids off … off + Vp − 1, untruncated, temperature temp[b] / seed[b] / ctr[b]) in one pass — z and rec[b] bit for bit
// theirs (the noise and order: gumbel.cuh). ws: dsp_markov_draw_ws(B, Vp) bytes
size_t dsp_markov_draw_ws(int B, int Vp);
void dsp_markov_draw(float* z, long ldz, int B, const int* prev, int ps, const bf16* E, const bf16* W, int Vp, bool rev,
                     int off, const float* temp, const uint64_t* seed, const uint64_t* ctr, GumbelRec* rec, void* ws,
                     cudaStream_t s);
// P3351 dsp_mk8: the Markov head's rows as int8 (a scale a row: s_v = fl(max_r |W[v][r]| / 127), q = rn(W / s_v) in
// ±127) — 16.5 MB a rank instead of 33.1, so the 5 chain steps after the first read it from L2 (24 MiB); a row's bias
// = s_v · (the same lane chain over fp32(q)). Drafts only (the qrows path of P811 off keeps the bf16 rows).
// dsp_mk8_build: W bf16 [Vp][256] → W8 [Vp][256], ws [Vp]; dsp_markov_draw8 (B ≤ 8): dsp_markov_draw on them (no
// reversed order), the rows read with L2 evict_last (keep: the chain's steps before its last) or evict_first (its last)
// and P3352's registers (dsp_mk.cuh)
// P3352 dsp_mk_reg (dsp_markov_draw, B ≤ 8): the lane's 8 E[prev] values in registers — the same chain, the same bits
void dsp_mk8_build(const bf16* W, int Vp, int8_t* W8, float* ws, cudaStream_t s);
void dsp_markov_draw8(float* z, long ldz, int B, const int* prev, int ps, const bf16* E, const int8_t* W8,
                      const float* ws, int Vp, int off, const float* temp, const uint64_t* seed, const uint64_t* ctr,
                      GumbelRec* rec, void* ws_rec, cudaStream_t s, bool keep);

// ---- P3350 dsp_head2 (dsp_head2.cu): the draft head in two steps (ArcFlash 0218 / PLI 0245's technique) ------------
// At load the target head's slice (EXL3 6 bits, 5120 × Vp) is decoded (exl3_reconstruct) and turned into the operand
// basis: T[v][k] = fl(H128(W'[k][blk(v) …]) · 2^-3.5 · svh_v), so logit_v ≈ Σ_k xh_k T[v][k] with xh = exl3_rotate(x).
// Per word v and group g of 64 k: a 2-bit code c (value (c − 1.5) · sc_g, sc fp16 the best of 7 cuts of the group's
// max) and a 4-bit rest r of what is left (value (r − 7.5) · sf_g, sf fp16 = that max / 7.5 rounded up).
//   scan    every word, every row: the code only, rows rounded to int8 a group (st = max|xh| / 127), u8 × s8 MMA
//           m16n8k32, per group acc += sc · fl(fl(dot · st) + fl(−1.5 · Σq · st)) — quarters of 20 groups each from 0,
//           the row's value (Q0 + Q1) + (Q2 + Q3) whatever M is (KS parts of the k range, summed by the step: the same
//           bits at every M — batch invariant)
//   step    chain step i: z' = scan + Markov bias (written to z as the base writes z), the draw's score (P811 noise)
//           or z' (greedy row); each of the step's CTAs keeps its best kH2KC (score, id) a row
//   refine  a CTA a row: the kH2KR best of those by score; each refined from code + rest on the unrounded xh (fp32,
//           a warp a word), z = that + its Markov bias, the score again → the row's GumbelRec (gs / gid over the
//           refined, ax / aid over the refined) — the draft = the base's draw whenever the base's winner is among them
// Drafts only: P811's accept keeps the target's own draws (exact for any draft); the qrows path never takes it.
// Sizes: code [Vp/16][20][1152 B] (a tile of 16 words, a chunk of 256 k: [16 words][4 lanes][4 groups] u32 codes ‖
// [16][4] fp16 sc), rest [Vp][320] u64, fine [Vp][80] fp16 — 4,160 B a word (268.9 MB at Vp 64,640).
constexpr int kH2MaxB = 8;   // sequences a call (rows 5 B ≤ 40: 5 n-tiles of 8)
constexpr int kH2KC = 4;     // candidates a step CTA keeps a row
constexpr int kH2KR = 32;    // candidates refined a row
// P3353 dsp_h2r8: the refinement from int8 rows instead of code + rest — t8 [Vp][5120] (per word and group of 64: s8 =
// fp16(max |T| / 127) rounded up, q = rn(T / s8) in ±127), s8 [Vp][80] — 5,280 B a word (341.3 MB at 64,640); then the
// rest / fine arrays are not needed (either form or both may be built)
struct DspHead2 {
  uint8_t* code = nullptr;
  uint64_t* rest = nullptr;
  half* fine = nullptr;
  int8_t* t8 = nullptr;
  half* s8 = nullptr;
  int Vp = 0;
};
size_t dsp_h2_bytes(int Vp);       // code + rest + fine
size_t dsp_h2_code_bytes(int Vp);  // code alone (the scan's)
size_t dsp_h2_r8_bytes(int Vp);    // t8 + s8 (P3353)
void dsp_h2_init();  // shared-memory opt-ins and the scan's grids (once, before any graph capture)
// h's arrays allocated by the caller (dsp_h2_bytes); temporary device memory ~70 MB inside (freed before return)
void dsp_h2_build(const Exl3Lin& head, DspHead2& h, cudaStream_t s);
// the scan's k parts at M rows (1, 2 or 4) and the operand buffers: xq u32 [8P][80][16], xs float2 [80][8P] (P = ⌈M/8⌉)
int dsp_h2_parts(int M);
size_t dsp_h2_xq_bytes(int M);
size_t dsp_h2_xs_bytes(int M);
// xh fp16 [M][5120] (exl3_rotate's) → xq / xs (rows ≥ M zero)
void dsp_h2_quant(const half* xh, int M, uint32_t* xq, float2* xs, cudaStream_t s);
// out [KS][M][Vp] fp32 (part k at out + k · pstride; row m at + m · Vp)
void dsp_h2_scan(const DspHead2& h, const uint32_t* xq, const float2* xs, int M, float* out, long pstride,
                 cudaStream_t s);
// chain step: rows b < B (≤ kH2MaxB) of parts (+ i · Vp, row stride ldz) → z (same rows) and the candidates in ws;
// Markov rows W (bf16) or W8 / w8s (P3351, W8 non-null). ws: dsp_h2_ws(B, Vp) bytes
size_t dsp_h2_ws(int B, int Vp);
// keep: P3351's L2 policy of the int8 rows (evict_last; false on the chain's last step: evict_first)
void dsp_h2_step(const float* parts, int KS, long pstride, float* z, long ldz, int B, const int* prev, int ps,
                 const bf16* E, const bf16* W, const int8_t* W8, const float* w8s, int Vp, bool rev, int off,
                 const float* temp, const uint64_t* seed, const uint64_t* ctr, void* ws, cudaStream_t s, bool keep);
// refine: xh rows b (xh + b · ldxh), the step's candidates in ws → rec[b]; r8: from P3353's int8 rows
void dsp_h2_refine(const DspHead2& h, const half* xh, long ldxh, int B, const int* prev, int ps, const bf16* E,
                   const bf16* W, const int8_t* W8, const float* w8s, int off, const float* temp, const uint64_t* seed,
                   const uint64_t* ctr, const void* ws, GumbelRec* rec, cudaStream_t s, bool r8, bool keep);

// confidence logits: conf[m] = w · [ol[m] (5120) ; E[prev[m]] (256)] (w fp32 [5376])
void dsp_conf(const bf16* ol, int M, const int* prev, const bf16* E, const float* w, float* conf, cudaStream_t s);
// the chain's bookkeeping after step i's draws tok [B]: drafts[b·5 + i] = tok[b]; prevs[b·5 + i + 1] = tok[b] (i < 4)
void dsp_put(const int* tok, int B, int i, int* drafts, int* prevs, cudaStream_t s);

// ---- mHC boundaries of the drafter (dsp_mhc.cu: common mhc_lib with the model's MhcPolicy, decode-kind schedules) ---
struct DspMixer {
  void* fnq = nullptr;
  float* fnb = nullptr;
  float* sb = nullptr;
  bf16* nw = nullptr;
};
// fn host fp32 [24][20480] (hc_*_fn as stored), base [24], scale [3], nw the norm weight's bf16 bits [5120]; broadcast:
// stage 0's attention mixer (MODE 2)
DspMixer dsp_mhc_upload(const float* fn, const float* base, const float* scale, const uint16_t* nw, bool broadcast);
void dsp_mhc_free(DspMixer& m);
void dsp_mhc_reserve(int rows);
// stage 0's attention boundary (MODE 2): R = [e, e, e, e], inp = attn_norm(e), post / comb / pre of the mixer
void dsp_mhc_first(const DspMixer& x, const bf16* emb, bf16* R, int M, float* post, float* comb, bf16* inp, float* pre,
                   cudaStream_t s);
// a later boundary (MODE 3): R ← post · in + comb · R, the mixer, inp = norm(collapse with the previous pre); pre
// in / out the same buffer
void dsp_mhc_mid(const DspMixer& x, const bf16* in, bf16* R, int M, float* post, float* comb, bf16* inp, float* pre,
                 cudaStream_t s);
// the head (forward_head): R ← post · in + comb · R, ol = bf16(collapse with pre), inp = norm(ol) by nw
void dsp_mhc_tail(bf16* R, const bf16* in, const float* post, const float* comb, const float* pre, const bf16* nw,
                  bf16* inp, bf16* ol, int M, cudaStream_t s);

}  // namespace PLUS_NS
