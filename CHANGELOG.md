# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 1.0.25 — 2026-12-28
- decode: copy drafts in rounds of several requests too (`decode.copy_shared`, on; the engine call `spec_round_copy`): each request whose reply repeats its history verifies its copied tokens in the shared round in place of its DSpark drafts, accepted by the same rule (P811: kept while the target's draw equals them — greedy and sampled replies keep plain decoding's tokens). P805's round takes a copy whole and counts its rows (`model/spec_len.h`), its cost table reaching the logit rows (`server/model.py` draft_args); rounds without a copy keep their lengths. Before, copies ran only while one request decoded
- common: copy drafts in shared rounds (the engine call `spec_round_copy`); 12-bit prefill linear split forms (P779 / P780, Hy4.1 only) and a FITQ A8 prompt GEMM with the clamped squared ReLU in its store (`fitq_linear_relu2c`, Mistral 5 Flash only) — off by default, outputs unchanged
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.24 — 2026-12-28
- `./start.sh download --ablit` makes the uncensored variant's folder on every node (Hy4.1-flash's form): `<paths.weights>-ablit` = the pack folder's files hard-linked, the copy's own links of `model.safetensors.index.json` and `SHA256SUMS` removed before the pack repo's `ablit/` files (at `3953ff76`: the shard, its index, `ABLIT.json`, `SHA256SUMS`; sha256 checked) go in — the hand procedure it replaces (`cp -al`, then copying `ablit/` over the copy) wrote through the hard links into the pack's own index and `SHA256SUMS`. README / AGENTS: `ablit/` is at the repo's main, not the pinned pack commit; layers 14–37 (v2)
- common: `./start.sh download`: a variant from its own repository into the folder named after the default weights' repository stops; bench_lite's decode items use a fixed prompt a task (decode numbers comparable across versions); FITQ unit tests at Mistral 5 Flash's shapes — outputs unchanged
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.23 — 2026-12-28
- common: common FITQ: fused SwiGLU prompt GEMM (fitq_glu_n) and FitqModel::pf_res — off by default
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.22 — 2026-12-28
- common: FITQ dense library: codes fq2p5 … fq5p5, any input width, A16 decode and A8 prompt-chunk forms, FitqModel::a8_xr — all off by default, outputs unchanged
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.21 — 2026-12-27
- common: server.slots default 4 → 8 (engines that set their own keep it)
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.20 — 2026-12-26
- prompts: a prompt's last piece holding the planned checkpoint (1,024 tokens before its end) is read as one LAST step that saves that checkpoint inside it and the prompt-end one after it (the engine call `last_ckpt`, `fill_ckpt`'s save in the last step) instead of a `fill_ckpt` step and a 2-row last step — one prompt step less for every cold prompt longer than ~1K; the checkpoints, the slot's state, the logits and drafts are the same bytes as before (`engine/tests/ckpt_inside_check.py`)
- common: the scheduler uses an engine's optional `last_ckpt` with `checkpoint_inside` + `checkpoint_last` and draft rounds; other engines' calls unchanged
- drafting: the round-cost table (P805) from the 12-26 widths at every width 1 … 6 rows a sequence (B 1, B 4), not two-point lines — only how many draft rows a round verifies changes, tokens unchanged
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.19 — 2026-12-26
- common: test_exl3d compares against the EXL3 dense library of the previous common tag (no dependency on a stopped engine); outputs unchanged
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.18 — 2026-12-26
- common: library additions for the Hy4.1 engine (INT4 W4A8 experts, e8 re-round FP8 GEMM, 12-bit linear prefill/glu/bias/f32, vit head_dim 72), all default off; chat template path read at call time
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.17 — 2026-12-25
- common: public text: no references to the project owner in comments and docs; check_public rejects them
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.16 — 2026-12-25
- common: drafter library: DFlash-2 selector top 32 and 128 query rows a kv head (Mistral 5 Nano's second drafter); other engines bit-identical
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.15 — 2026-12-25
- prompts: the checkpoint 1,024 tokens before a prompt's end is saved inside the prefill step that reads past it (`server.checkpoint_inside` on; the engine call `fill_ckpt`: that point's bounded-replay triangle and the step's own in one step) instead of ending the step there — an 8K cold prompt read in two steps (8,190 + 2 rows) instead of three (sparkmodelbench, served: 8K cold first token 2.72 → 2.52 s; four 16K prompts arriving 1 s apart beside their replies, c4 wall 37.4 → 34.1 s); the checkpoint and the slot's state after the step are the same bytes as before (`engine/tests/ckpt_inside_check.py`, bitwise against the split steps)
- prompts: a prompt's last step reads its last rows too and the prompt-end checkpoint is saved right after it (`server.checkpoint_last` on; the engine call `ckpt_save_at`) when no planned checkpoint lies in that last piece — short prompts and next turns run no separate 2-row step
- common: the scheduler takes `checkpoint_last` at the CKPT_ALIGN point below len − 1; with `checkpoint_inside` a last piece holding a planned point is read by `fill_ckpt` and a step of its last rows; a prompt read beside decoding replies ends the piece before a checkpoint point `fill_more_rows` rows early so that piece is marked (the bounded replay's triangle paid once less); other engines' calls unchanged
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.14 — 2026-12-25
- common: 12-25: the latent W4A8 expert library's per-neuron w2 path (P2728, used by Mistral 5 Nano; other engines' kernels unchanged, SASS identical)
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.13 — 2026-12-25
- prefill, layers 0–19 of a prompt chunk: the per-row work both nodes repeated is split between them (the mHC boundaries, the Engram gate, the router, the attention's q_a + kv rows, the indexer of layers 2 / 8 / 14; P261 with P4740–P4743), the attention's and the MoE's fp32 sums reduce-scattered there instead of all-reduced (P905), and the shared expert's w1 + w3 and the four wo_a slices one grouped call each with wo_a's input rotation done at the end of the attention (P1403, P4760): an 8,192-token chunk 2,590 → 2,272 ms at position 0 and 2,825 → 2,426 ms at 131,072; the same bits (outputs unchanged), decode unchanged
- common: the fp32 reduce-scatter (P905), the mHC library's fp32 input, the EXL3 prefill rule at every shape of ≥ 3072 outputs (P1402; off here — it fails the correctness gate's noise floor on short prompts) and grouped prompt calls (P1403), all off by default; other engines' outputs unchanged
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.12 — 2026-12-24
- common: 12-23 speed work: faster common kernels (same bits), DeltaProduct prefill in the official chunk form, decode attention key split; release.sh skips unreleased engines
- image `dsv41-plus:7cf8afc4` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.11 — 2026-12-23
- tool calls, DeepSeek's production parser first (deepseek-recipe, named on the card): unspaced `invoke` / `parameter` tags are read wherever they are (a V3.2 `function_calls` block, mixed spacing, or inside a V4.1 block), the end token after every invoke closed gives the calls (the block's end tag missing), a call to an undeclared tool is passed with a warning; where it would send arguments that are not JSON: an invoke left open at the end gives no call and no text, and a parameter without `string=` makes the block text (the 1.0.9 fill-in is gone); a history call's arguments that are not a JSON object are rendered as the encoder writes them, now with a warning; a call block opened inside the thinking (no `</think>` before it) ends the thinking and gives its calls, as deepseek-recipe does (was: reasoning text)
- tool_choice required / named with a tool schema the call grammar cannot compile (`"type": "int"`, a bad pattern): vLLM's type aliases, else that tool unconstrained with a warning — no 400 (common `tool_std`)

## 1.0.10 — 2026-12-23
- tool calls, only where DeepSeek's parser refuses or writes arguments that are not JSON: a `string="false"` value that is not JSON is taken as text (as vLLM and SGLang), and a V3.2 `<｜DSML｜function_calls>` block with unspaced tags is read as the V4.1 block (parameters all unspaced or all spaced, as Mia 2x); an unspaced parameter inside a V4.1 block stays text (no other server takes it); streaming and not

## 1.0.9 — 2026-12-23
- tool calls: the reply's tags (`</think>`, the end of sentence and every `｜DSML｜` of a call block) count only as the model's own tokens, as DeepSeek's encoder writes them — DSML written inside an argument (a file about DSML, a quoted `</｜DSML｜ calls>`) stays the argument instead of cutting the call short or turning it into text, a `</think>` written in the thinking stays thinking, a DSML block written out in the answer stays text; streaming and not
- tool calls cut by `max_tokens`: a reply that ends (finish `length`) inside the call block gives no calls (the block's closed invokes too) and only the text before the block, finish staying `length`, as Meta's muse-inference does — the same rule in all three new engines (was 1.0.8's: the block back as content once an invoke had begun); streaming and not
- tool calls: a parameter written without `string=` (a slip the model makes) is taken when DeepSeek's parser refuses the block — a strict JSON value as JSON, anything else as text; every other block the parser refuses stays text as before
- tool calls under a grammar (P808 `tool_grammar`, xgrammar 0.2.9 as vLLM): the call block in DeepSeek's own DSML spelling with each tag the DSML token — `tool_choice` required / named from the forced opening on (the tool's schema: its parameters in order, the required ones present, typed values JSON under their schema), `auto` from the block's first DSML token the model writes after its thinking to the end (a declared tool, `string="true|false"` with a JSON value where false; the schema too when the tool says `strict: true`); drafts stay on
- common: `chat.call_trigger` — tool_choice auto may arm at a model's own trigger token, outside the thinking (DeepSeek-V4.1); absent in every other engine, which is unchanged
- memory: the engine now gives back its step graphs beyond the warm-up set (captured again at their next use: the same kernels, the same bits), torch's cached blocks and the heap's free pages when the server's memory reads below `server.memory_floor_gib` (iface `mem_reclaim`; before, requests only waited); `server.memory_idle_reclaim_s` stays 0; outputs unchanged
- image `dsv41-plus:7cf8afc4` (xgrammar added; a new tag — the engine is compiled again at the first start)

## 1.0.8 — 2026-12-20
- Engram reads: a read the kernel did not take at once (a partial submission, EAGAIN / EBUSY) is handed again instead of staying stuck in the queue, and a read that never completes stops the rank after 30 s with one `[engram] fatal` line instead of an endless wait (io_uring and Linux AIO); outputs unchanged
- tool calls: a reply cut by `max_tokens` right at the start of a tool-call block no longer shows the bare `<｜DSML｜ calls>` opening as content (streaming and not); a cut inside a call stays text as before

## 1.0.7 — 2026-12-19
- `./start.sh --ablit`: the uncensored variant from the command line (a llama-swap entry without its own settings file) — `paths.weights` + `-ablit`, the folder the pack's `ablit/` makes (README Settings); `--set` still wins; the start stops with how to make the folder when it is missing, `./start.sh check` and the start say an `[ablit]` line; without the flag nothing changes

## 1.0.6 — 2026-12-19
- common: one Spark too: cluster.world 1 (TP1) with ./start-tp1.sh, the world in the container's name, one ./stop.sh; world 2 output unchanged
- image `dsv41-plus:1314c9ee` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.5 — 2026-12-19
- common: Server: the start wait no longer takes one lost or hung ssh to the worker for a stopped rank (looks again; a missing container must be seen twice).
- image `dsv41-plus:1314c9ee` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.4 — 2026-12-19
- common: the Mistral 5 Nano build's common changes: tool_choice forcing for replies that open their own thinking block, idle memory reclaim and checkpoint_inside settings (off), bench_lite --std, new library shapes and kernels (unused here); output unchanged
- image `dsv41-plus:1314c9ee` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.3 — 2026-12-18
- weights: the pack is read by `model.safetensors.index.json` as HF loaders do — a sidecar shard the index points keys to
  replaces them (was: the layer file's copy kept); without an index a tensor in two files stops the start; the tables
  of the current pack are unchanged byte for byte, so are the outputs
- the uncensored sidecar `ablit/` in the pack's repo (README, Weights)
- image `dsv41-plus:1314c9ee` (the same Dockerfile)

## 1.0.2 — 2026-12-18
- memory: long agent sessions no longer run a node down to the floor and keep it there — at most 128 step graphs are kept (the oldest let go; was 256), the Engram row cache is filled at load, and the start check now also reserves the graphs, the HTTP process and a dip after the KV pool; outputs unchanged, KV pool still 2M tokens
- common: two memory floors — new requests wait below 3 GiB and get HTTP 503 below 2 GiB at once (`server.memory_floor_gib`, `server.memory_hard_floor_gib`)
- common: a stall watch (`server.stall_s`, 120 s here) — an engine call without progress is logged once on each rank with where it stands; nothing is stopped
- image `dsv41-plus:1314c9ee` (the same Dockerfile; the engine is compiled again at the first start)

## 1.0.1 — 2026-12-18
- common: the start check waits while a node's memory comes back after the image was sent to the worker (at most 300 s, only while it rises); a start with room never waits; outputs unchanged
- memory: ~1.2 GiB a node back with the same bits and speed — the mHC chunk loads come in cp.async pieces (P2417, the DSpark drafter's mHC too; the bulk copy raised CUDA's stack limit by 1 GiB), the side streams' workspaces and the Engram decode set sized to the decode rows
- KV pool 2M tokens a node (`kv_pool_gib` 1.74; was 1.5M)
- the start check's engine size measured (109.0 GiB a node; a first start right after the image copy no longer fails)
- image `dsv41-plus:1314c9ee` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.0 — 2026-12-17
- engine: DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214` @ 1589ebaa) in the EXL3 pack `Plus-Ten/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` on two GB10, TP2 — the whole model: mHC, the sparse latent attention with its compressors and indexer, every routed expert and the shared expert, the Engram, the vision tower
- precision: every weight as the pack stores it, each routed expert at its own width; the rest as DeepSeek stores it; the caches in the model's own FP8 / FP4 formats; numerics after DeepSeek's `inference/model.py`
- Engram: the tables read at run time from the original checkpoint's last two shards on NVMe through a row cache; `./start.sh download` fetches them and `./start.sh check` shows them
- prefill: the later layers of a prompt run only on the rows the prompt's end needs — the same bits as running every row
- drafting: DeepSeek's DSpark drafter; how many drafts a round checks follows the drafter's confidence and the load, one rule at every temperature, the reply always plain decoding's; copy drafts and OpenAI predicted outputs
- chat: the checkpoint's own prompt encoder, unchanged; DSML tool calls and reasoning parsed on the stream; six reasoning efforts; images
- FP8 prompt chunks (`server.prefill_8bit = "fp8"`), off by default
- checked: the engine against DeepSeek's `inference/model.py` layer by layer, within the reference's own noise; the encoder against the checkpoint's on thousands of cases, no mismatch; every speed patch against its base kernel bit for bit (prefill kernels that sum in their own order: against the reference)
- serving (`./start.sh`, two nodes): `checks/server_check.py` in full (smoke, api, tools, thinking, media, exact, reuse) without a failing line, needle at 998,935 tokens, the facts at 10 / 50 / 90 % found (first token 363 s); the same outputs alone and four at once; 1M context a request from one shared KV pool; `./stop.sh` leaves nothing on either node
