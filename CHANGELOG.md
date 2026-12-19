# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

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
