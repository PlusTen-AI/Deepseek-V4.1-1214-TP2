# Engine design — DeepSeek-V4.1-Flash-1214 on two GB10 (TP = 2)

The model's math is [model.md](model.md). This page is how the engine computes it, at the level of ideas; the code
and its comments hold the details.

## Precision: the pack's own

The served weights are the EXL3 pack of DeepSeek-V4.1-Flash-1214 ([README](../README.md#weights)). The engine runs
every weight exactly as stored:

| tensors | how they run |
|---|---|
| routed experts, attention, the shared expert, the indexer's query, the head, the drafter | EXL3, decoded inside the kernel and multiplied on the tensor cores with 16-bit activations; each routed expert at its own width, all widths of a layer in one launch |
| router, compressors, indexer keys, mHC, norms, embedding, vision tower | as DeepSeek stores them, at `inference/model.py`'s precision |
| the Engram projection and tables | FP8 as published, with DeepSeek's own activation rule |
| caches | the model's own formats: the window K/V in FP8, the compressed K/V and index keys in FP4 |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever else is in
the step. Decode, verify rows, copy rounds and cache reuse therefore give the same bits for the same token. A few
prefill kernels sum in their own fixed order; they are held to the reference gate instead.

## FP8 prompt chunks (an option, off)

DeepSeek's `inference/model.py` runs every quantized linear on FP8 activations — the original's own precision.
`server.prefill_8bit = "fp8"` reads prompt chunks that way. With an EXL3 pack this also rounds the decoded weights to
FP8 once more, a rounding the original does not have, so the option is off by default. Decode, verify rows and drafts
stay 16-bit either way: decode is bound by reading the weights, and FP8 operands give it nothing.

## TP = 2

- **Attention**: the heads split in halves; the output's all-reduce joins them. The model has one latent K/V row for
  all heads, so the caches are kept **whole on both nodes** — no attention partial crosses the cable.
- **Experts**: every routed and the shared expert split by halves of its intermediate; both ranks route alike and read
  the same bytes a step, so neither waits for the other. One all-reduce a layer for the MoE.
- **Head**: vocabulary halves. **Indexer, compressors, router, mHC, embedding, vision tower**: on both.
- **Engram**: each rank reads its half of the table rows from its own copy of the shards; the rows are gathered.
- **Prompt chunks, layers 0–19**: the per-row work both ranks would repeat (mHC boundaries, Engram gate, router,
  q_a + kv rows, the indexer of layers 2 / 8 / 14) is split by rows between the ranks, and the attention's and the MoE's
  sums are reduce-scattered there instead of all-reduced; the same bits as the whole-chunk form.
- All-reduces and reduce-scatters are fp32 sums in rank order, rounded once.

## Prompt reading: bounded replay

The model's later layers look back only at their own short window and at one earlier layer's caches. So a prompt
step runs the early layers on every row, and the later layers only on the rows the prompt's end needs. The result —
the last logits, the caches, the drafter's context — is bit for bit that of running every row of every layer; the gate
checks it.

## The Engram store

The Engram n-gram tables are far larger than memory. They stay on NVMe in the original shards and are read at run
time: the checkpoint's own hash gives each position its rows, a worker thread reads them with direct I/O through a
row cache in memory (filled at load, so the start check counts it), a prompt chunk's rows are fetched ahead, and the
step waits for them inside its CUDA graph.

## The two ranks and the server

- `./start.sh` runs the same image on both nodes: rank 0 serves HTTP and runs the scheduler, rank 1 replays rank 0's
  engine calls over a command link on the cable. Both check at start that settings and sources match. If either side
  goes away, both go down.
- **Chat**: the checkpoint's own `encoding/encoding.py`, unchanged, renders the conversation and makes the ids; client
  text never becomes a control token. Replies are parsed with the encoder's own parser (reasoning, DSML tool calls).
  Images go through a port of the checkpoint's `image_processor.py` and the vision tower before the prompt.
- **Model hooks** (`server/model.py`): what the server needs from this model; the rest of the server is shared with
  the other engines of this family.

## Scheduler, caches and the KV pool

- Requests run in slots; prompts are read in chunks, shortest first, and short ones share a call. While others
  decode, a prompt is read in smaller pieces between decode rounds.
- The growing caches of all requests come from one KV pool; a request is admitted when the pool holds it. When the
  pool fills, replies wait; if none can go on, the request placed last gives its caches back and is read again later,
  with the same tokens.
- **Prefix checkpoints**: a slot keeps copies of its window state at a few points of each prompt, so a prompt that
  leaves the history part-way (an agent dropping the last reasoning, an edited message) restores the longest one and
  reads only the rest. The point 1,024 tokens before a prompt's end is saved inside the step that reads past it (the
  bounded replay's triangle for that point and the step's own run in one step), and the prompt-end one after the
  prompt's last step when it reads its last rows anyway — the same checkpoint bytes as ending a step at each point, one
  or two steps fewer a prompt. A prompt read beside running replies is cut so that the piece before a checkpoint point
  leaves its deep layers to the next piece.
- Rollback after a verify only shortens the history; every cache row is addressed by its position, nothing is
  recomputed.

## Speculative decoding

- **DSpark**, DeepSeek's own drafter (in the pack), reads the target's hidden states and writes a block of drafts with
  their confidences.
- **The draws**: every target draw and every draft use the same noise, a function of seed, position and token, so a
  round keeps the drafts the target's own draw equals. The emitted tokens are plain decoding's at every temperature.
- **How many a round verifies**: for all decoding sequences together, by the drafts' confidences and the round's
  measured cost. No fixed count, one rule at every temperature.
- **Copy drafts**: a reply that repeats text of its history, or of the request's `prediction`, verifies the tokens
  that followed it there; a wrong copy only costs rows.

## Patches

[engine/src/model/patches.def](../engine/src/model/patches.def) lists the engine's speed patches, one line each. The
base implementation always stays; a patch adds a variant with an off switch (`[patches] name = false`, or
`DSV41_PATCHES="+name,-name"`). A patch that changes arithmetic must give the base's bits, checked kernel by kernel in
its unit test and as a whole against recorded stage hashes ([patch_check.py](../engine/tests/patch_check.py)).

## Communication

The link is found at every start from the route to `cluster.worker_addr`; the other half of the same ConnectX-7 port
is the second rail. Collectives are one-sided RDMA writes over both rails with a CPU proxy, using no GPU cores; in
prefill they run under other compute.

## Numerics against the reference

The reference is DeepSeek's own `inference/model.py` @ `1589ebaa`, run on the served pack
([tools/ref/dsv41_ref.py](../tools/ref/dsv41_ref.py)); the drafter and the vision tower have their own references.
The engine follows its rounding points. Where it differs, on purpose: the EXL3 linears run 16-bit activations, the
pack's format; where model.py leaves a choice open (ties, sum orders), the engine fixes one rule
([model.md](model.md)).

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) runs both ranks on code, reasoning, a tool session and a
long document: layer by layer and by the final logits, through the caches, a drafter round, greedy draft rounds
against plain greedy decoding (the same tokens), and bounded replay against running every row (bitwise). This model's
long chain amplifies rounding — two lossless variants of the reference differ from each other — so the bar is the
reference's own noise, and the engine stays within it.
