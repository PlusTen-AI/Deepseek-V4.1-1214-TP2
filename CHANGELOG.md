# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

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
