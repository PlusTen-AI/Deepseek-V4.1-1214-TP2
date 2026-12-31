// model.h — DeepSeek-V4.1-Flash-1214 on this rank (TP2), the target model on the frame (core/program + core/cache +
// core/spec). Kernels: kernels/exl3 (common dense EXL3: attention, shared expert, indexer wq_b, head), kernels/attn
// (K3: RoPE, window rows + ring, compressors, latent attention; K4: indexer), kernels/moe (K1: router + routed EXL3
// experts, EP or TP by the tensor table), kernels/mhc (K2: the 4-copy residual's boundaries), kernels/engram (K5: the
// NVMe row store, pack, wkv, gate), kernels/vision (K7), kernels/glue (norms, the shared SwiGLU, call views). The
// forward (model.cc) is an op table per layer kind in model.py's eager order; the scheduling (decode graphs by parts,
// side streams for the Engram fetch, prefill lanes) is the frame's (docs/frame.md). Math: docs/model.md; per layer:
// model/layer.h.
//
// A step takes M = Σ_b T_b rows: rows of sequence b are consecutive positions from the slot's history (seq_start), each
// sequence owns a slot. Caches (replicated on both ranks): window rings (row = pos mod kWinRing), the kv
// sources' compressed rows and index keys (positional), the ratio-2 compressors' open-group records (state) — every row
// addressed by position: a rejected verify row is rewritten by the next round, nothing rolls back (commit only moves the
// history). Output: fp32 logits [R, 129280] on both ranks (each rank its vocabulary half of the head, all-gathered).
//
// Step kind (iface §1.3, the binding's table): prefill-kind (PROMPT, LAST) runs the prefill kernels; decode-kind
// (INJECT, DECODE, VERIFY) the decode / verify kernels — chosen by kind, never by M (a row's bits never depend on its
// batch inside a kind).
//
// P4600 pf_replay (bounded replay, docs/model.md): a prefill-kind step of one sequence (no taps, logits of its last row
// only) runs layer 20 + k (k ≥ 0) on the step's rows at positions ≥ lo_k = end − 128 − (19 − k) · 127 (end = the step's
// last position + 1), each row's window clipped at lo_k; layer 20's compressor / index keys on every row. The rings,
// compressed rows, index keys and the last row's logits are the bits of every row of every layer (row-wise,
// batch-invariant kernels); any chunking keeps that (a chunk's triangle reads only the last 127 ring rows of the chunk
// before it, which that chunk's own triangle made exactly).
#pragma once
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/common.h"
#include "core/kv_pool.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/step.h"
#include "core/weights.h"
#include "kernels/engram/engram_host.h"
#include "kernels/gemm/gemm.h"
#include "kernels/lp/lp.h"
#include "kernels/lp/tok_lp.h"
#include "kernels/sample/sample.h"
#include "model/layer.h"

namespace PLUS_NS {

class Vision;  // model/vision.h

struct EngineCfg {
  std::string model_dir, table;
  int rank = 0, world = kWorld;
  std::string head_ip;   // the head's CX7 address (bootstrap; the RDMA transport uses port + 1)
  int port = 29611;
  int slots = 4;         // sequences with resident caches
  long ctx = 32768;      // positions a slot holds
  int max_rows = 8192;   // M per step (a prefill chunk)
  int logit_rows = 64;   // rows that can get logits in one step (decode / verify)
  bool kv_pool = false;  // P125: the caches come from a pool sized by kv_pool_init (else ctx positions a slot)
  bool draft = false;    // the DSpark drafter (K6; iface cfg.draft)
  bool vision = true;    // the vision tower (model/vision.h) when the tensor table places vision.*
  // Engram (cfg.extra; server/model.py init_extra): the map file (tools/engram_map.py), the two original shards as the
  // container sees them (env DSV41_ENGRAM_L1 / _L14, EXTRA_FILES), the row cache GiB, the I/O queue depth
  std::string engram_map, engram_shard[2];
  double engram_cache_gib = 1.0;  // (serve.model.toml [engram] cache_gib)
  int engram_qd = 128, engram_cpu = -1;
  size_t idx_ws_mib = 512;  // the indexer's workspace (a prefill chunk's score passes take what it allows)
  // step graphs kept with P531 graph_cache (least recently used out; serve.model.toml [model] graph_cap): each one
  // ~15 MiB of a rank's memory (the warm-up's 24 graphs took 0.34–0.38 GiB), kept until evicted — the bound on
  // graph memory after start (a key per rows, sequences, logit rows and 16K position bucket: model.cc pos_bucket)
  int graph_cap = 128;
  // the server's memory floors (cfg.extra, server/main.py): the hard floor (server.memory_hard_floor_gib; 0 = none) —
  // below it on any rank no new step graphs (mem_free: GraphCache::hold), and kv_pool_init's post-load check against it
  // with the rank 0 HTTP process's growth and a dip
  double mem_hard_gib = 0, mem_rank0_gib = 0, mem_dip_gib = 0;
  // prompt chunks' EXL3 linears at the official precision (model.py linear 181-198: every quantized linear takes its
  // activation as FP8 — act_quant, block 32, ue8m0): kExl3PrefillF8U (cfg.extra prefill_8bit "fp8", the common key's
  // name; serve.model.toml, default "off"). Development override for one process: env DSV41_PREFILL_8BIT=fp8 | off, read each step
  bool pf_fp8 = false;
};

// P760 ar_zc: a decode all-reduce of ar_'s rows whose partial its producer op wrote into the zero-copy slot `own` as
// [M][5120] (one part; model.cc ZarComm, the program's PComm: the plan's all-reduce of `buf` then issues nothing; the
// reader — attn.y / ffn.y — takes the sum). stage 0 none, 1 produced, 2 its all-reduce reached
struct ZarState {
  int stage = 0, M = 0, layer = -1;
  const float* buf = nullptr;
  float* own = nullptr;
};

class Engine {
 public:
  static constexpr int kEngHostSets = 3;  // the Engram's host id / segment sets (see emap_ below)
  explicit Engine(const EngineCfg& c);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // ids / pos [M], slot [B], seq_start [B + 1] (host); kind (core/iface.h) picks prefill- or decode-kind kernels.
  // Logits: `rows` (step rows, any order) when given, else every row (all_logits), else the last row of each sequence
  // (≤ logit_rows). Returns device fp32 [R][kVocab] on both ranks (valid until the next step).
  const float* step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows = {});
  int logit_rows_last() const { return R_; }
  const float* step_logits() const { return lg_; }
  // tests (binding spec_logits): the last step's full logit rows [R][kVocab] — after a P812 part-only verify (its rows
  // were never gathered: lg_ holds an older step's) the gather it skipped, now (SpecTarget::full; every rank calls it)
  const float* step_logits_full();
  // the last decode-kind step: keep[b] of its rows of sequence b (histories only: every cache row is positional)
  void commit(const std::vector<int>& slots, const std::vector<int>& keep);
  void reset(int slot);
  long history(int slot) const { return hist_.at(slot); }
  void set_history(int slot, long n);  // tests: back to n positions (rows past n are rewritten by the next steps)
  SpecTarget target();                 // the round loop's target (core/spec.h): verify, commit, the DSpark drafts and
                                       // their verify lengths (P803 / P804 / P805)
  bool drafter() const { return dr_ != nullptr; }
  int drafts() const { return dr_ ? dr_->drafts() : 0; }
  // the drafter's verify rule (server/model.py draft_args via the binding's draft_init): P803's gate (> 0), P805 (< 0,
  // with the round-cost table: ms [B][rmax + 1], a collective — both ranks at the same call), 0 every draft
  void set_gate(float g);
  void spec_round_cost(const std::vector<float>& ms, int rmax);
  // tests (gate C): the last draft call's logits [rows][kVocab] fp32 (both halves gathered — a collective; device, valid
  // until the next call) and its rows; the last step's main_hidden rows (device [max_rows][15360] bf16, null: no drafter)
  const float* draft_logits(int* rows);
  const bf16* main_hidden() const { return mh_; }

  // P146 prefix checkpoints (core/cache.h: window rings copied below min(q, ring rows); CKPT_ALIGN 2 → no open
  // compressor group at q). The Engram's n-gram history (the last 3 tokens and their image flags) follows the slot's
  // token history kept on the host (restore: the slot's own; share: the holder's)
  bool ckpt_on() const { return cache_->ckpt_on(); }
  void ckpt_init(int n) { cache_->ckpt_init(n, s_); }
  bool ckpt_save(int slot, int id);  // (P4630: a slot left open saves nothing — false, the buffer emptied)
  long ckpt_restore(int slot, int id);
  long ckpt_share(int dst, int id);
  void ckpt_drop(int id) { last_.erase(id), cache_->ckpt_drop(id); }
  // server.checkpoint_resend (the binding's *opt* last_save / last_load): right after a LAST step that ended slot's
  // prompt at L (its logit row the step's default one, no step since), the slot's state at L — every cache and state
  // as the step left them, ckpt_save at the history (an odd L too: the open group's record is in the state page it
  // copies) — into buffer id, and that row's head input (the final norm's output, [5120] bf16) on the host beside it →
  // false: buffer id empty. last_load: buffer id restored into slot (ckpt_restore) and logit row 0 made again by the
  // step's head op on that row (head(): the dec chain, a row's bits whatever the step's rows; then head_gather and
  // the logit_bias / tok_lp tail) — so spec_begin(slot, …, lrow 0) draws the first token and drafts (DSpark: q.last
  // and the rings, restored) as after the cold read's LAST step → L, or −1 (nothing changed)
  bool last_save(int slot, int id);
  long last_load(int slot, int id);
  long ckpt_pos(int id) const { return cache_->ckpt_pos(id); }
  int ckpt_slot(int id) const { return cache_->ckpt_slot(id); }
  size_t ckpt_need(long q) const { return cache_->ckpt_need(q); }
  size_t ckpt_chunks(int id) const { return cache_->ckpt_chunks(id); }
  // server.checkpoint_inside (the binding's fill_ckpt): the next step — a prompt step of slot's sequence alone (prefill
  // kind, not a marked fill, no taps) — also saves the slot's state at d = at rounded down to CKPT_ALIGN 2 into buffer
  // id, when p0 < d < end (a slot a marked fill left open: d ≥ p0 + kOpenRows, so no layer ≥ 20 of d's replay reads
  // below p0); ckpt_inside_done() after it: d, or −1 (buffer id empty). Every byte the buffer gets is the one the split
  // path's ckpt_save stores (fill [p0, d), ckpt_save, fill [d, end)), and the slot's state after the step is that path's
  // too: under P4600 layer 20 + k runs from d's replay row lo_k(d) = d − 128 − (19 − k) · 127 on (the two triangles'
  // union as one range: rows between them run too and feed only rows no later step reads, their window floor d's), each
  // ring takes the rows a fill ending at d stores ([d − 192, d), csa_ring_put) and is kept (ck_win_) before the rows the
  // fill from d stores (from its own first row at that layer, max(d, lo_k(end))); the ratio-2 compressors' records of
  // even positions [d − 128, d) go into a copy of the slot's records (ck_rec_); the drafter's context rows of a fill
  // ending at d into its rings, kept (ck_dr_), then the fill from d's. After the step the kept state stands in for the
  // slot's live state for one ckpt_save at d (the live state copied aside and back: ck_bak_)
  void ckpt_inside(int slot, long at, int id) { ci_req_ = CiReq{slot, at, id}, ci_done_ = -1; }
  long ckpt_inside_done() const { return ci_done_; }
  // server.checkpoint_last (the binding's ckpt_save_at): right after a prompt's last step that read past q (even), the
  // slot's state at q — the rings' rows a later step from q reads are the ones a step ending at q leaves (each ring, the
  // drafter's too, keeps kWinRing − kWindow = 64 rows beyond its window: a row past q lands in the slot of position
  // q − 192, outside every later window; the open-group record of q's group is rewritten before any step reads it).
  // More rows past q than that, an odd q, an open slot: false, the buffer emptied
  bool ckpt_save_at(int slot, int id, long q);
  // tests: FNV-1a 64 of slot's non-positional state — the 40 window rings, the drafter's 3, the 3 open-group record
  // pages: what a checkpoint copies (a stream sync + D2H copies)
  std::string slot_hash(int slot);
  // P125: the pool after the warm-up — min over the ranks of (MemAvailable + the pool it holds) − reserve, ≤ max_gib
  size_t kv_pool_init(double reserve_gib, double max_gib);
  // iface kv_pool_init's warm-up (before the pool is sized): prompt_lp's buffer and the decode / verify step graphs of
  // B = 1 … slots sequences × 1 … DRAFTS + 1 rows (bucket 0 of the indexer's max_pos) — taken now, not out of the
  // memory_free_gib reserve later; every slot reset after
  void warm();
  bool kv_on() const { return cache_->pooled(); }
  size_t kv_free() const { return cache_->free_chunks(); }
  size_t kv_total() const { return cache_->total_chunks(); }
  size_t kv_held(int slot) const { return cache_->held(slot); }
  size_t kv_need(long tokens) const { return cache_->need(tokens); }
  size_t kv_sole(int slot) const { return cache_->sole(slot); }
  size_t kv_shared(long q) const { return cache_->share_maps(q); }
  size_t kv_copies(long q) const { return cache_->share_copies(q); }
  // the optional iface call prompt_lp (model/lp.cc on kernels/lp): the last step's rows row0 … under the head
  LpOut prompt_lp(int row0, const std::vector<int>& targets, int top);
  // *opt* logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2; kernels/lp/tok_lp.h, model/lp.cc): the slots' bias
  // entries and kept raw rows on every step's logit rows (step(), after head_gather — P812's verify part when it kept
  // it), the drawn tokens' records over the kept rows of the last step (a collective)
  TokLp& tok_lp();
  LpOut tok_lp_rows(const std::vector<int>& rows, const std::vector<int>& targets, int top);
  // the optional iface call prompt_lp_next: the next step runs every row of every layer (no P4600 bounded replay) — a
  // prompt step whose rows prompt_lp will read (the scheduler calls it only for a request that asks)
  void prompt_lp_next() { lp_next_ = true; }
  // the optional iface calls fill_more_rows / fill_more (P4630 pf_open, docs/iface.md): fill_more(n ≥ fill_more_rows())
  // marks the next step — a fill of one prompt under P4600 — which then runs layers 0 … 19 and layer 20's boundary +
  // compressor (its compressed rows, index keys) on every row and nothing of layers 20 … 39 / the head: the slot's next
  // step, a bounded replay of ≥ kOpenRows rows from that end, reads nothing of them (its layer 20 + k starts at or
  // past its own first row, each row's window floored there). Until that step the slot is open (open_): it takes only
  // that step (or another marked fill), reset, ckpt_restore — ckpt_save saves nothing (false), any other step is
  // refused as a request error. fill_more_rows: kOpenRows while P4630 and P4600 are on, else 0
  int fill_more_rows() const;
  void fill_more(int n) { more_ = n; }
  std::vector<double> mem_free();  // MemAvailable GiB of every rank (a collective)
  // iface mem_reclaim (*opt*; every rank at the same call, so the ranks' graph caches stay alike): the step graphs
  // outside the warm-up set let go (captured again at their next use: the same kernels, the same bits; without a
  // warm-up every one), then also (the binding's: torch's cached blocks), then the heap's free pages back to the system
  // (malloc_trim — rank 0: the server's Python heap too). The DSpark drafter keeps no graphs
  double mem_reclaim(const std::function<void()>& also = {});
  // the stall watch (server/stall.py, another thread while a call made no progress for long): stall_info — the last
  // steps (kind, rows, sequences, slots and positions, lanes / graph, launched or not, how long ago), the last op a plan
  // launched, the Engram's wanted / done requests and its store, the transport's call counts: no CUDA call, no lock,
  // racy reads (a log). stall_streams — cudaStreamQuery of the main and side streams (a CUDA call: last; it may wait
  // where the stuck call holds the driver)
  std::string stall_info() const;
  std::string stall_streams() const;

  // Gate taps (engine/tests/gate.py, tools/ref/dsv41_ref.py dump names): rows (step-local) whose per-layer stages are
  // kept, device copies [stage][layer][n][bytes] after each step — tap_names(). A step with taps runs every row of every
  // layer (no bounded replay, no lanes, no graph).
  void set_taps(const std::vector<int>& rows);
  int ntaps() const { return int(taps_.size()); }
  const void* tap(int stage) const { return tap_buf_.at(stage); }
  static std::vector<std::pair<std::string, int>> tap_names();  // (stage, bytes a row) in tap() order
  // tests: a cache's rows → host. what: "win" (layer L's ring, positions p0 … p0 + n − 1, 528 B each), "cmp" / "idxk"
  // (kv source L's compressed rows / index keys, entries p0 … p0 + n − 1: 288 / 68 B each)
  void cache_rows(const std::string& what, int layer, int slot, long p0, int n, void* host);
  // iface test call hidden_hash: FNV-1a 64 of the last step's head-input rows (the final norm's output) [rows][5120]
  std::string hidden_hash(const std::vector<int>& rows);
  // tests (step_prof --experts, the verify step's byte floor): while on, every main-layer MoE call adds its used local
  // experts and their bytes (moe_count_used) to the layer's counters and the step runs eager (no graph: a captured step
  // has no count launch; the same kernels otherwise). expert_take: per layer the mean distinct local experts a step
  // since the last take (then reset); expert_bytes: that take's mean bytes a step per layer
  void expert_count(bool on);
  std::vector<double> expert_take(long* steps);
  const std::vector<double>& expert_bytes() const { return ebytes_; }

  // the vision tower (model/vision.h; null: the table does not place it) and its hook: the next step's rows whose input
  // embedding is given — staging row i for step row rows[i] (a prefill-kind step only). The given rows are the image
  // spans' rows: they route with ffn.gate.bias_vl (40 layers) and are dead to Engram (gate 0; DEAD in the n-gram
  // history kept for the slot)
  Vision* vision() const { return vis_.get(); }
  void set_input_embeds(const std::vector<int>& rows);
  // the Engram store's counters (requests, lookups, hits, reads …) — one line
  std::string engram_stats() const;

  cudaStream_t stream() const { return s_; }
  const EngineCfg& cfg() const { return c_; }
  Caches& caches() { return *cache_; }  // ([prefix]: tests/bind/disk_bind.h)
  Comm& comm() { return *comm_; }
  // [prefix]: a reset slot whose caches a disk load filled up to q — what ckpt_share sets beyond the caches (the
  // history, no open end, the Engram n-gram history: the prompt's tokens, every one live — text only)
  void disk_placed(int dst, long q, const std::vector<int>& ids);
  std::string table() const { return prog_.table(); }
  Spec* spec = nullptr;  // the binding's round loop (penalties)

 private:
  EngineCfg c_;
  std::unique_ptr<Weights> w_;
  std::unique_ptr<Weights> peer_;  // P4960: the peer rank's table while the layers load (null after)
  std::unique_ptr<Comm> comm_;
  std::unique_ptr<PComm> pc_;
  cudaStream_t s_ = nullptr;
  std::unique_ptr<Lp> lp_;       // prompt_lp's pass (made at its first call)
  std::unique_ptr<TokLp> tl_;   // logit_bias / tok_lp (made at the first call: nothing on the device until a slot asks)
  std::unique_ptr<KvPool> pool_;
  std::unique_ptr<Caches> cache_;
  std::vector<void*> dev_;       // the loader's device memory (freed with the engine)
  int split_ = kMoeEP;           // the routed experts' placement (read from the table: own:r = EP, d1 = TP)
  // cache kinds: window rings (40 layers), compressed rows (ratio 2: layers 2, 8, 14; ratio 1: 20), index keys (the
  // same), the ratio-2 compressors' open-group records; workspaces: decode attention partials, the indexer
  int k_win_ = -1, k_cmp2_ = -1, k_cmp1_ = -1, k_key2_ = -1, k_key1_ = -1, k_st_ = -1;
  int ws_attn_ = -1, ws_idx_ = -1, dec_rows_ = 0;
  size_t idx_ws_ = 0;
  Program prog_;
  // the stall watch's step records (step(): plain stores into a ring of 4, the seq last; stall_info reads them)
  struct StepRec {
    long seq = 0;
    int kind = 0, M = 0, B = 0, R = 0, lanes = 0, graph = 0, launched = 0;
    int slot[4] = {-1, -1, -1, -1}, pos0[4] = {0, 0, 0, 0}, n[4] = {0, 0, 0, 0};
    double t = 0;  // steady seconds at its start
  };
  StepRec srec_[4];
  std::atomic<long> sseq_{0};
  GraphCache graphs_;
  size_t warm_graphs_ = 0;    // graphs the warm-up captured, and the MemAvailable GiB they took (the post-load check's
  double warm_graph_gib_ = 0;  // size of a graph); the graphs captured when mem_free last wrote its [graphs] line
  long graphs_said_ = 0;
  bool warm_pinned_ = false;  // warm() ran: its graphs are the kept set (mem_reclaim drops only the others)
  double graph_budget_gib() const;  // what the step graphs may still take: (cap − the warm-up's) × the warm-up's size each
  StepInputs si_;
  Lanes lanes_;
  std::vector<Layer> L_;
  bf16* embed_ = nullptr;        // [kVocab][5120] replicated
  const bf16* final_norm_ = nullptr;
  Exl3Lin head_;                 // this rank's 64,640 vocabulary columns (EXL3 6)
  MoeScratch* moe_sc_ = nullptr;
  std::vector<void*> exl3_ws_;   // EXL3 workspaces by stream id (main, sides)
  size_t exl3_ws_bytes_ = 0;
  // activations [max_rows, …] (model.cc build_program names them)
  bf16 *e_ = nullptr, *hs_ = nullptr, *x_ = nullptr, *y_ = nullptr;   // embedding · residual [R][4][5120] · sublayer
                                                                       // input · sublayer output (after its AR, bf16)
  float *post_ = nullptr, *comb_ = nullptr, *pre_ = nullptr;           // mHC coefficients [R][4] / [R][16] / [R][4]
  bf16 *qa_ = nullptr, *q_ = nullptr, *kv_ = nullptr, *o_ = nullptr, *oa_ = nullptr;  // qr [R][1280] · q [R][16384]
                                                                       // · wkv [R][512] · o [R][16384] · wo_a [R][4096]
  uint8_t* stg_ = nullptr;       // the step's window rows [R][528] (staged; one buffer every layer)
  float* kvs_ = nullptr;         // compressor input: ratio 2 fp32 [R][1024]; ratio 1 bf16 [R][512] (the same buffer)
  bf16 *qi_ = nullptr, *wp_ = nullptr;   // indexer: wq_b(qr) [R][4096] · weights_proj(x) [R][32]
  IdxQ iq_;                      // its queries [R][32][68] + weights [R][32]
  int *idx_ = nullptr, *cnt_ = nullptr;  // the latest index source's picks [R][512] / [R]
  int* cnt16_ = nullptr;         // P4740: the index layers' counts below layer 20 in 16-byte rows [R][4] (the SP gather's)
  uint8_t* rt_ = nullptr;        // P4741: the router's rows [R][64] (ids [6] at 0, weights [6] at 32: the SP gather's)
  int* rid_ = nullptr;           // … the ids / weights as moe_route writes them and the experts read them [R][6]
  float* rwt_ = nullptr;
  idxsel::Cand* blk_ = nullptr;  // layer 20's candidate blocks [R][2048] (read by 24 … 36)
  float2 *cs_win_ = nullptr, *cs_cmp_ = nullptr, *cs_grp_ = nullptr;  // the step's RoPE tables [R][32]
  float *ar_ = nullptr, *sd_ = nullptr;  // fp32 partials [R][5120]: attention out / MoE out (+ shared), the shared w2
  // P760 ar_zc (decode kinds): the attention's / the MoE's partial rows in zero-copy memory (Comm::zar_*: no staging copy;
  // the sum taken by attn.y / ffn.y) — two slots [2][dec_rows_][5120] fp32 (consecutive calls alternate: a partial is
  // rewritten only after a later call); null: not allocated (the patch off at start, or no region)
  float* arz_ = nullptr;
  ZarState zar_;                 // the open call (model.cc ZarComm: the plan's all-reduce of ar_ becomes nothing)
  bf16 *sg_ = nullptr, *su_ = nullptr, *sa_ = nullptr;  // the shared expert's g / u / activation [R][1152]
  bf16* hl_ = nullptr;           // the head's rows [LR][5120]
  bf16* mh_ = nullptr;           // the drafter's main_hidden [R][15360] (null: no drafter)
  CsaRow* vrows_ = nullptr;      // per-call row views [kMaxSides + 1][R] (lanes, bounded replay: model.cc call_view)
  idxsel::Seq* vseq_ = nullptr;  // … their one sequence [kMaxSides + 1]
  float *lg_half_ = nullptr, *lg_ = nullptr;
  bool lg_part_ = false;  // P812: the last step was a part-only verify (lg_half_ holds its rows, lg_ does not)
  float *dlg_half_ = nullptr, *dlg_ = nullptr;  // draft_logits (tests; made at its first call)
  // the step's device inputs (StepInputs: decode-size arrays first, then prefill-size)
  int *d_ids_ = nullptr, *d_seq_ = nullptr, *d_lrow_ = nullptr;
  CsaRow* d_rows_ = nullptr;
  idxsel::Seq* d_iseq_ = nullptr;
  uint8_t *d_img_ = nullptr, *d_live_ = nullptr;
  uint64_t* d_want_ = nullptr;   // the Engram requests' sequence numbers this step waits for [2]
  int* d_given_ = nullptr;       // the vision rows (step rows of staging rows 0 … n − 1)
  // the step (host)
  int M_ = 0, B_ = 0, R_ = 0, maxp_ = 0, ngiven_ = 0;
  bool pf_ = false, all_ = false, img_ = false;
  bool pf8_ = false;  // this step: a prompt chunk at the official FP8 precision (EngineCfg::pf_fp8)
  bool lp_next_ = false;         // prompt_lp_next: the next step without bounded replay (consumed by it)
  int more_ = 0;                 // fill_more: the next step's mark (rows promised after it; consumed by that step)
  bool skip_ = false;            // P4630: this step leaves layers 20 … 39 and the head out
  std::vector<long> open_;       // P4630: a slot's open end (its last step was a marked fill), −1: none
  std::vector<uint8_t> live_step_;  // the step's rows' Engram liveness (0: a given image row)
  int eset_cur_ = 0;             // the Engram host set of this step
  int rlo_[kLayers] = {};        // P4600: the first step row layer L runs (0: every row)
  int plo_[kLayers] = {};        // … and its window floor (position; −1: none)
  // server.checkpoint_inside (ckpt_inside): the request for the next step; this step's save — buffer ci_id_ (−1: none)
  // of slot ci_slot_ at position ci_d_; ci_f2_[L]: the first position the fill from d computes at layer L (its rows the
  // ring takes); the kept state at d and the live state's place during the save (fixed buffers, made with the pool)
  struct CiReq {
    int slot = -1;
    long at = 0;
    int id = -1;
  };
  CiReq ci_req_;
  long ci_done_ = -1;
  int ci_id_ = -1, ci_slot_ = -1;
  long ci_d_ = 0;
  long ci_f2_[kLayers] = {};
  uint8_t* ck_win_ = nullptr;  // [kLayers][kWinRing][kWinRowBytes] the window rings at d
  uint8_t* ck_dr_ = nullptr;   // [kDrStages][kWinRing][kWinRowBytes] the drafter's rings at d
  uint8_t* ck_rec_ = nullptr;  // [3][kCsaStateFloats · 4] the open-group records at d
  uint8_t* ck_bak_ = nullptr;  // the live state during the save: rings 40 + 3, then records 3 (ck_win_'s layout)
  bool ci_begin(const CiReq& q, const std::vector<int>& pos, const std::vector<int>& slot, bool pf, bool skip,
                bool replay, long end);
  void ci_ring(int layer, int a, int n, const CsaRow* rows, const RingView& ring, cudaStream_t s);
  void ci_rec(int k, int a, int n, const CsaRow* rows, cudaStream_t s);
  void ci_end(bool replay, long end);
  uint8_t* ring_at(int kind, int layer, int slot) const;  // slot's ring rows of (kind, layer): kWinRing × 528 B
  uint8_t* rec_at(int k, int slot) const;                 // slot's live open-group record page of ratio-2 source k
  std::vector<int> tlb_;         // P4618: the tail's lane bounds this step ({0, M − 640, M}; empty: the step's lanes)
  std::vector<int> pos_, slot_, ss_, lmax_;
  std::vector<long> hist_;
  // server.checkpoint_resend: the last step's slots by logit row when it was a LAST step with the default rows (each
  // sequence's last; empty otherwise) — hl_ row b is slot lslot_[b]'s; buffer id → (its position L, that row's head
  // input on the host), gone when the buffer is saved over or dropped through this class
  std::vector<int> lslot_;
  int* agree_buf_ = nullptr;  // P816 (target().agree): [world + 1][slots · logit_rows] ints — gathered, then this rank's
  long agree_warn_ = 0;       // P816: rounds whose ranks' values differed (the hook's warn lines)
  std::map<int, std::pair<long, std::vector<bf16>>> last_;
  std::vector<int> vslots_, vp0_, vn_, vr0_;  // the last decode-kind step's sequences (commit)
  std::vector<std::vector<int32_t>> tok_;     // each slot's token history (Engram n-grams; ckpt restore / share)
  std::vector<std::vector<uint8_t>> live_;    // … and its positions' Engram liveness (0: an image position)
  // the Engram (kernels/engram): the hash map, the row store, the step's host ids / segments (kEngHostSets sets: 0 the
  // decode kind's (graph-stable addresses), 1 / 2 prompt steps by parity — a set is reused only after the step that used
  // it ended: ev_eng_), the done flags (host-mapped)
  engram::HashMap emap_;
  std::unique_ptr<engram::Store> store_;
  uint32_t* eids_[kEngHostSets] = {};       // [R][2][24] row ids (set 0: [dec_rows_] — its steps' rows)
  uint8_t* eseg_[kEngHostSets][2] = {};     // [set][layer] pinned this rank's segments [R][12][264] (set 0: dec_rows_)
  std::atomic<uint64_t>* edone_ = nullptr;   // host-mapped [2] (layer)
  uint64_t* edone_dev_ = nullptr;            // its device view
  uint64_t eseq_[2] = {};
  cudaEvent_t ev_eng_[kEngHostSets] = {};
  int eset_ = 0;
  uint8_t* erows_ = nullptr;     // device [2][R][12][264] (the gathered segments)
  uint8_t *eq_ = nullptr, *eqs_ = nullptr;   // pack: q [R][6144] e4m3, qs [R][192]
  bf16* ekv_ = nullptr;          // wkv out: prefill [kEngPass][25600] / decode halves gathered [2][R][12800]
  GemmWs egws_;
  // the vision tower and the given rows of the next step (set_input_embeds)
  std::unique_ptr<Vision> vis_;
  std::vector<int> vgiven_;
  // the drafter (model/dspark.cc: DSpark, its rings in cache_, P803 / P805 state inside)
  std::unique_ptr<DraftIface> dr_;
  // taps
  std::vector<int> taps_;
  int* d_taps_ = nullptr;
  std::vector<void*> tap_buf_;
  // the expert-count probe (expert_count): [kLayers][2] (experts, bytes) on the device, the steps counted, the last take
  bool ecount_ = false;
  unsigned long long* ecnt_ = nullptr;
  long esteps_ = 0;
  std::vector<double> ebytes_;

  void load();
  void load_layer(int i);
  // (w: another rank's table — P4960's peer slices; null: this rank's w_)
  Exl3Lin load_exl3(const std::string& key, int in, int out, const Weights* w = nullptr);
  template <class T>
  T* dev_upload(const std::string& name, size_t expect_bytes, const Weights* w = nullptr);
  void* dev_alloc(size_t bytes);
  void engram_init();
  void engram_submit(const std::vector<int>& ids, const std::vector<int>& slot, const std::vector<int>& ss);

  struct Call;  // one kernel call's rows: views of the step's rows (model.cc)
  Call call(const PCtx& c, int layer, bool clip);
  void rows_of(const PCtx& c, int layer, int& a, int& e) const;  // a clipped call's rows (P4600, P4618)
  void* ews(int sid) const { return exl3_ws_.at(sid); }
  int ek() const;  // the EXL3 kind of the step (kExl3Dec / kExl3Prefill)
  void build_program();
  void head(cudaStream_t s);
  void head_gather(int R);
  void keep_taps(int stage, int layer, const void* src, int ld, cudaStream_t s);
  void hist_push(int slot, long p0, const int* ids, const uint8_t* live, int n);
};

}  // namespace PLUS_NS
