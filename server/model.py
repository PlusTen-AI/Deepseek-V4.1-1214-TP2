"""DeepSeek-V4.1-Flash-1214's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent, docs/iface.md §2). Import has no side effects, stdlib only."""
import os

import dspark_cost  # (common server/: P805's round-cost table)
import names  # (common server/: plus.toml)

# the banner's engine name
NAME = "DeepSeek-V4.1-Flash-1214"

# the model's positions (config.json max_position_embeddings 1,048,576); server.context must be within it
MAX_CONTEXT = 1048576

# ranks the engine builds for: TP2 on a pair (heads 32 / 32, every expert's intermediate in halves, the head's vocabulary
# in halves; caches, indexer, compressor, router, mHC and the embedding replicated — tools/tensor_table.py) — init fails
# for any other world
WORLDS = (2,)

# DSpark (the checkpoint's own, mtp.0 … 2, 4 bits in the pack): block 5 — the block's 5 rows each sample one draft
# (model.py DSparkBlock.forward_head: output_ids[1 … 5]); a verify of up to 6 rows a sequence. The length a round is
# not fixed: the confidence head and the round-cost table pick it (draft_args; the drafter rule of new engines)
DRAFTS = 5
DRAFTER = "dspark"

# rows of one sequence in one verify step at most: a copy round's (decode.copy_rows ≤ 64; a DSpark round's 6)
VERIFY_ROWS = 64
# rows of the whole verify step at most: the decode-kind MoE's call limit (K1 kernels/moe kMoeDecMax 128 = the engine's
# decode-kind step limit, model.cc kGraphRows); slots × (drafts + 1) must fit (4 slots × 6 = 24)
STEP_ROWS = 128

# a sampling sequence's drafts are drawn from the drafter's distribution (its Gumbel noise f(seed, position, id) the
# target's own: the accept rule "the target's sample equals the draft" — docs/model.md "Our fixed rules"; K6)
PROB_DRAFTS = True

# no engine calls between init and draft_init
INIT_CALLS = ()

# prompt cuts and checkpoints at even positions (common scheduler: chunk ends, decode_chunk pieces, the prompt-end
# checkpoint, planned points): the ratio-2 compressors (layers 2, 8, 14) pool rows 2k, 2k + 1 into one latent, so at an
# even position no group is open and a checkpoint holds no compressor state (consts.h kCmpStateFloats); a call may still
# start or end inside a group (the open half waits in the slot's state)
CKPT_ALIGN = 2
# the generation prompt ends in "<think>" and a next turn renders it "</think>" (encoding.py drops earlier turns'
# thinking): the prompt-end checkpoint sits AT the common prefix — restorable there, since no cache row holds the
# token at its position (DSpark's ring rows come from main_hidden of their own position; Engram's n-grams look back)
CKPT_AT_LCP = True

# tests (engine/tests: ext.prompts): tools/ref writes the prompts (ext.REF_DIRS); no fallback
PROMPTS_FALLBACK = ""
DRAFT_PREFIXES = ("draft.",)
CHAT_THINKING = True
# tests (engine/tests/patch_screen.py): patches it does not flip in-process — name → why
PATCH_FIXED = {
    "rdma_ar": "init (core/comm: the transport chosen at start)",
    "ar_staging": "init (core/comm: the RDMA staging sized at start)",
    "rdma_ce": "init in effect (kernels/comm/rdma_ar ce_ok: off for the process once a stream is captured)",
    "kv_pool": "init (the pool made at start)",
    "lin12_prefill": "load (no bf16 linears in the pack's EXL3 paths)",
    "copy_draft": "server (scheduler: copy drafts)",
}
# tests (engine/tests/step_prof.py group profile): stage groups by stage name prefix (the op names, model.cc — M)
PROF_GROUPS = [("collectives", ("attn.o coll", "moe coll", "moe.comb coll", "eng.rows coll", "eng.kv coll", "head coll", "comm_")),
               ("Engram", ("eng.",)), ("mHC", ("hc.",)), ("indexer", ("idx",)), ("compressor", ("cmp",)),
               ("attention", ("attn.", "rope")), ("MoE", ("moe", "shared", "ffn.y")), ("head", ("head", "embed")),
               ("drafter", ("draft.",))]

# P805 verify_joint (decode.verify = "cost", the default): ms of a DSpark round by sequences B and verify rows R.
# Measured 12-26 (C–D TP2, 1.0.18 defaults, step_prof --seqs 1,4 --ctx 8192 --distinct, thinking + prose, served
# sampling): the verify step's wall at every rows-a-sequence width 1 … 6 ([width]); the rest = the round's median wall
# with 6 rows a sequence − that width (draft + accept + commit + what the round's verify adds to the bare width). The
# 12-17 F3 table (two points a B: 24.48 / 43.19 · 39.98 / 95.89, rest 4.46 / 6.80) drew B 4 as a line; the widths are
# not one (R 8: 56.93 vs 51.2 on the line). Replayed on 7,200 logged 12-17 rounds against these costs: the rule with
# this table +0.1 … +1.9 % tokens / ms over the old one (B 4 code +0.9 / +1.9), within 1 % of the Dinkelbach optimum
# (results 2026-12-26-dsv41-dfl). Only how many drafts a round verifies depends on them — the tokens are plain
# decoding's either way (P811).
ROUND_VERIFY_MS = {1: ((1, 24.67), (2, 27.56), (3, 31.77), (4, 35.13), (5, 37.58), (6, 40.31)),
                   4: ((4, 42.02), (8, 56.93), (12, 69.16), (16, 77.93), (20, 84.89), (24, 95.01))}
ROUND_REST_MS = ((1, 7.10), (4, 9.45))


def round_cost(slots, rmax, verify=None, rest=None):
    """ms of a DSpark round for B = 1 … slots sequences and R = 0 … rmax verify rows, flattened [B][R] (the engine's
    spec_round_cost; server/dspark_cost.py over this model's tables)"""
    return dspark_cost.round_cost(slots, rmax, verify or ROUND_VERIFY_MS, rest or ROUND_REST_MS)


def draft_args(S):
    """draft_init's args (engine/tests/bind/engine.cpp): gate (P803: > 0 a sequence's drafts while Π σ(conf) ≥ gate;
    < 0 P805 — the round's lengths together by round_cost / rmax; 0 every draft), the block (fixed: DRAFTS).
    decode.verify "cost" (default): gate −1 and the table (ROUND_VERIFY_MS — first values estimated); "gate":
    decode.gate. S None (tests): every draft verified (gate 0)."""
    if S is None:
        return {"gate": 0.0, "fixed": DRAFTS}
    dc, slots = S["decode"], S["server"]["slots"]
    v = dc.get("verify", "cost")
    dspark_cost.check_verify(v)
    if v == "gate":
        return {"gate": float(dc.get("gate", 0.0)), "fixed": DRAFTS}
    # (decode.copy_shared: a shared round's copies reach the logit rows — max(slots × (drafts + 1), copy_rows); the
    # table's values for R ≤ slots × (drafts + 1) are the same either way)
    rmax = dspark_cost.rmax_of(slots, DRAFTS, dc["copy_rows"] if dc.get("copy") and dc.get("copy_shared") else 0)
    return {"gate": -1.0, "fixed": DRAFTS, "round_cost": round_cost(slots, rmax), "rmax": rmax}


def verify_note(S):
    """the start line's words for how a round's drafts are verified"""
    dc = S["decode"]
    return dspark_cost.verify_note(dc.get("verify", "cost"), dc.get("gate", 0.0))


def engram_map(S):
    """The Engram hash map the engine reads (kernels/engram HashMap::load): tools/engram_map.py over the checkpoint's own
    inference/engram.py, tokenizer.json and config.json — made once a checkpoint in the work folder's cache (a few
    seconds; the same checkpoint gives the same bytes). DSV41_ENGRAM_MAP names a file instead (tests)."""
    import subprocess
    import sys
    given = os.environ.get(names.env("ENGRAM_MAP"), "")
    if given:
        return given
    w = ((S or {}).get("paths", {}).get("weights") or names.CKPT).rstrip("/")
    ck = f"/models/{os.path.basename(w)}"
    out = f"/work/cache/engram_map-{os.path.basename(w)}.bin"
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tool = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "engram_map.py")
        r = subprocess.run([sys.executable, tool, ck, out + ".tmp"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"engram_map.py {ck}: {(r.stdout + r.stderr).strip()[-300:]}")
        os.replace(out + ".tmp", out)
    return out


def init_extra(S):
    """init's cfg.extra: the Engram map file (engram_map above), the Engram store's settings ([engram]: the row cache's
    GiB, the I/O queue depth, the store worker's CPU — K5) and the indexer's workspace MiB; the tables themselves come
    from the environment (EXTRA_FILES below mounts each shard at /engram/<file> and names it in DSV41_ENGRAM_L1 /
    DSV41_ENGRAM_L14). S None (tests): serve.model.toml's defaults."""
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults()[0]
    e = S.get("engram", {})
    return {"engram_map": engram_map(S), "engram_cache_gib": float(e.get("cache_gib", 1.0)),
            "engram_qd": int(e.get("queue_depth", 128)), "engram_cpu": int(e.get("cpu", -1)),
            "idx_ws_mib": int(S.get("model", {}).get("idx_ws_mib", 512)),
            "graph_cap": int(S.get("model", {}).get("graph_cap", 128)),
            # (the server passes server.prefill_8bit itself; tests take serve.model.toml's: "off" by default)
            "prefill_8bit": str(S.get("server", {}).get("prefill_8bit", "off"))}


# The Engram tables (layers 1 and 14: 384M rows × 256 FP8 each + their UE8M0 scales, with the layer's wkv / q / k
# weights) are not in the pack: they stay in the original checkpoint's shards 47 / 48 (101.5 GB each), read from NVMe at
# run time by the Engram store (K5: O_DIRECT, each rank its heads' rows — tools/tensor_table.py --engram-layout). Each
# node holds both shards (or its half of the rows, when the store's split files exist — K5). Missing: the engine cannot
# run (the Engram is part of the model) — patch "engram_store" is the store itself, never off in a served start.
ORIG = ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "1589ebaa")
EXTRA_FILES = (
    {"what": "Engram tables (layer 1)", "repo": ORIG[0], "rev": ORIG[1], "file": "model-00047-of-00048.safetensors",
     "bytes": 101535150936, "sha256": "d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf",
     "dir": "dsv41-orig", "path_key": "engram_l1", "mount": "/engram", "env": "ENGRAM_L1", "patch": "engram_store",
     "off": "the engine refuses to start", "tag": "engram", "check": "Engram",
     "note": "layers.1.engram.*: the n-gram table (E4M3 + UE8M0), wkv (FP8 32 × 32), q / k weights"},
    {"what": "Engram tables (layer 14)", "repo": ORIG[0], "rev": ORIG[1], "file": "model-00048-of-00048.safetensors",
     "bytes": 101537926640, "sha256": "56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead",
     "dir": "dsv41-orig", "path_key": "engram_l14", "mount": "/engram", "env": "ENGRAM_L14", "patch": "engram_store",
     "off": "the engine refuses to start", "tag": "engram", "check": "Engram",
     "note": "layers.14.engram.*: as layer 1's"},
)

# server.prefill_8bit (the common key's name): "fp8" = the prompt chunks' EXL3 linears and routed experts with act_quant's
# FP8 activations (model.py linear 181-198: block 32 (model.py:27), ue8m0 scale; common kExl3PrefillF8U, the experts' kMoeQ8Fp8U);
# decode / verify / drafts stay A16. Off by default (serve.model.toml): the activations are the official
# precision, but the EXL3 pack's decoded weights get a second e4m3 rounding the original does not have — an option.
PREFILL_8BIT = ("fp8",)
PREFILL_ATTN_FP8 = False

# ./start.sh --ablit (server/control.py): the uncensored variant — paths.weights = <pack>-ablit: every file of the pack
# folder as a hard link, with the ablit sidecar of ABLIT_RELEASE (the pack repo's ablit/ at the repo's main — not at the
# pinned pack revision: Blackfrost's DERISKED edit v2, layers 14–37 attn.wo_b re-encoded into the pack — the shard
# model-wo_b-ablit.safetensors; its model.safetensors.index.json points those keys at it; ABLIT.json the record;
# SHA256SUMS the folder's) in place of the copy's index and SHA256SUMS; a paths.weights already ending in -ablit stays,
# a --set paths.weights wins as always. ./start.sh download --ablit makes the folder on every node (ablit_make: hard
# links, the four files from Hugging Face, sha256 checked; the original folder only read — the copy's links of the
# replaced names are removed before the new files go in, so the pack's own index and SHA256SUMS are never written).
# The start looks at the folder's MARKER only (no ablit_check). README "Weights".
# → (settings, what to do when that folder is missing)
ABLIT_SUFFIX = "-ablit"
ABLIT_RELEASE = ("Plus-Ten/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw", "3953ff76ef9b44de9ec3006c05ede2810848dfc4", "ablit/",
                 {"model-wo_b-ablit.safetensors": (514450472,
                                                   "ad929b0b25ebc3c87eafe1a90eee65a56047b86ad67d3903133f228b64f66597"),
                  "model.safetensors.index.json": (12235416,
                                                   "c15c5a78ce3ae61e78a4c78db0b5dddfe1b040707a1c7c85e4223dd1a4c4d21d"),
                  "ABLIT.json": (3856, "0c60ec82fe308b372ac876f3afc9b5d3ad9f3fe333dcbefb9db0d24e7d811308"),
                  "SHA256SUMS": (7524, "2f8f0ecb9957af15a5393042c468c4bbe476bfeb2c95bf4f9a9494c886f3a415")})
# (repo, revision, the folder in it, file → (bytes, sha256))
ABLIT_FILES = tuple(ABLIT_RELEASE[3])
ABLIT_MARKER = "config.json"  # the pack's marker (server/control.py MARKER)


def ablit_sets(S):
    w = str(S["paths"]["weights"] or "").rstrip("/")
    if not w:
        raise ValueError("--ablit: set paths.weights (the pack's folder) first")
    src = w[:-len(ABLIT_SUFFIX)] if w.endswith(ABLIT_SUFFIX) else w
    return ([f"paths.weights={src + ABLIT_SUFFIX}"],
            f"make it with `./start.sh download --ablit` (hard links of {src}'s files + the pack repo's "
            f"{ABLIT_RELEASE[2]} @ {ABLIT_RELEASE[1][:7]}, on every node; README \"Weights\")")


def _ablit_fetch(name, dst, size, sha):
    """ABLIT_RELEASE's file `name` into dst (stdlib, streamed; HF_ENDPOINT, HF_TOKEN from the environment — the token
    only as the header), its size and sha256 checked; → "" or what failed (Hy4.1-flash's)"""
    import hashlib
    import time
    import urllib.request
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{ep}/{ABLIT_RELEASE[0]}/resolve/{ABLIT_RELEASE[1]}/{ABLIT_RELEASE[2]}{name}"
    hdr = {"User-Agent": "plus-ablit/1.0"}
    if os.environ.get("HF_TOKEN"):
        hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    err = ""
    for t in range(4):
        try:
            h, n = hashlib.sha256(), 0
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=300) as r, \
                    open(dst, "wb") as f:
                for b in iter(lambda: r.read(8 << 20), b""):
                    h.update(b)
                    f.write(b)
                    n += len(b)
            if n == size and h.hexdigest() == sha:
                return ""
            err = f"{name}: {n} B sha256 {h.hexdigest()[:12]}, want {size} B {sha[:12]}"
        except Exception as e:  # noqa: BLE001 (any network failure: tried again, then said)
            err = f"{url}: {e}"
        time.sleep(3 * (t + 1))
    return err


def ablit_make(ctl, args):
    """./start.sh download --ablit [--dry-run] (control.py; Hy4.1-flash's form): the --ablit folder on every node where
    it is missing — <folder>.part: hard links of every file of the pack folder (cp -al; the original only read), the
    copy's own links of the four sidecar names removed (unlinked: the pack's index and SHA256SUMS keep their inode and
    bytes), the four files (fetched once on the head, copied to the workers) put in, their sha256 checked on that node,
    renamed into place; a node that has the folder keeps it. → exit code"""
    import shlex
    import shutil
    import subprocess
    import tempfile
    import qlog
    q = shlex.quote
    other = [a for a in args if a != "--dry-run"]
    if other:
        qlog.fail("download", f"download --ablit takes only --dry-run (not {other[0]!r}) — the pack itself: "
                              "./start.sh download (without --ablit)")
    w = ctl.S["paths"]["weights"].rstrip("/")
    src = w[:-len(ABLIT_SUFFIX)] if w.endswith(ABLIT_SUFFIX) else ""
    if not src:
        qlog.fail("ablit", f"paths.weights {w} (--set) does not end in {ABLIT_SUFFIX}: download --ablit makes "
                           f"<pack folder>{ABLIT_SUFFIX} from paths.weights — leave paths.weights at the pack folder")
    part = w + ".part"
    st = {}
    for r in ctl.ranks:
        st[r] = ctl.sh(r, f"if [ -f {q(w)}/{ABLIT_MARKER} ]; then echo have; elif [ -e {q(w)} ]; then echo other; "
                          f"elif [ ! -f {q(src)}/{ABLIT_MARKER} ]; then echo nosrc; "
                          f"elif [ -e {q(src)}/{ABLIT_FILES[0]} ]; then echo ablit; else echo make; fi").stdout.strip()
        n = ctl.node(r)
        if st[r] == "nosrc":
            qlog.fail("ablit", f"{n}: {src} holds no pack (no {ABLIT_MARKER}) — ./start.sh download first (without "
                               "--ablit)")
        if st[r] == "other":
            qlog.fail("ablit", f"{n}: {w} exists without the pack's {ABLIT_MARKER} — move it away, then run again")
        if st[r] == "ablit":
            qlog.fail("ablit", f"{n}: {src} has an {ABLIT_FILES[0]} of its own — paths.weights should be the pack "
                               "folder without the sidecar")
        if st[r] not in ("have", "make"):
            qlog.fail("ablit", f"{n}: no answer ({st[r] or 'ssh failed'})")
    todo = [r for r in ctl.ranks if st[r] == "make"]
    rel = f"{ABLIT_RELEASE[0]} {ABLIT_RELEASE[2]} @ {ABLIT_RELEASE[1][:7]}"
    if "--dry-run" in args:
        for r in ctl.ranks:
            qlog.info("download", f"dry run · {ctl.node(r)}: {w} " + (
                "present (kept)" if st[r] == "have" else
                f"would be made: hard links of {src}'s files + {', '.join(ABLIT_FILES)} from {rel}"))
        return 0
    if todo:
        stage = tempfile.mkdtemp(prefix="plus-ablit-")
        try:
            qlog.info("download", f"{rel}: {', '.join(ABLIT_FILES)}")
            for name, (size, sha) in ABLIT_RELEASE[3].items():
                err = _ablit_fetch(name, os.path.join(stage, name), size, sha)
                if err:
                    qlog.fail("download", err)
            want = " ".join(v[1] for v in ABLIT_RELEASE[3].values())
            drop = " ".join(q(os.path.join(part, x)) for x in ABLIT_FILES)
            for r in todo:
                n = ctl.node(r)
                o = ctl.sh(r, f"rm -rf -- {q(part)} && mkdir -p {q(part)} && cp -al -- {q(src)}/. {q(part)}/ && "
                              f"rm -f -- {drop} && echo ok", timeout=600)
                if o.stdout.strip() != "ok":
                    qlog.fail("ablit", f"{n}: hard links of {src} into {part} failed (the same disk?): "
                                       f"{o.stderr.strip()[-200:]}")
                files = [os.path.join(stage, x) for x in ABLIT_FILES]
                if r == 0:
                    for f in files:
                        shutil.copyfile(f, os.path.join(part, os.path.basename(f)))
                else:
                    sa, t = ctl.data_ssh(r, fast=ctl.world > 2)
                    c = subprocess.run(["rsync", "-a", "-e", shlex.join(sa), *files, f"{t}:{part}/"],
                                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
                    if c.returncode:
                        qlog.fail("ablit", f"copy of the sidecar to {n} failed: {c.stderr.strip()[-200:]}")
                sums = " ".join(q(os.path.join(part, x)) for x in ABLIT_FILES)
                o = ctl.sh(r, f"[ \"$(for f in {sums}; do sha256sum < \"$f\" | cut -c1-64; done | xargs)\" = {q(want)} ] "
                              f"&& mv -T -- {q(part)} {q(w)} && echo ok", timeout=300)
                if o.stdout.strip() != "ok":
                    qlog.fail("ablit", f"{n}: the sidecar's sha256 in {part} is not the release's, or the rename "
                                       f"failed: {o.stderr.strip()[-200:]}")
                qlog.info("download", f"{n}: {w} made")
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    qlog.ok("ablit", f"{w} on {ctl.nodes_txt} · sidecar {rel} · sha256 {ABLIT_RELEASE[3][ABLIT_FILES[0]][1][:12]}" +
            ("" if todo else " · present (nothing made)"))
    return 0


# memory: the start check reads MemAvailable (GB10's CUDA reclaims the page cache), kvguard / /health / mem_free too
MEM_FIELD = "MemAvailable"
# memory per rank — what the start check leaves for a rank before its KV pool, measured 12-18 (A–B dev server, served
# defaults, chunk 8192, 4 slots): MemAvailable at the check (an idle node) 118.4 – 118.5 GiB → 9.3 / 9.6 after the
# warm-up (rank 0 / 1), the pool's first chunks held → 109.0. Of it (the [mem] line's stages, both ranks alike): the
# pack's 96.21 GiB a rank (tools/tensor_table.py: experts 88.42, drafter 3.44, embed 1.23, attention 1.29, vision 0.90,
# shared 0.33, head 0.23, router 0.15, mHC 0.15, compressor / indexer 0.07) + the driver's ~1.3 % on device memory →
# ~97.5 over the weight stages; the Engram 3.8 – 4.1 (this rank's scales in RAM 2.86 GiB, wkv, buffers — its row cache
# was filled later, up to engram.cache_gib, out of memory_free_gib — since 12-18 at load: + 1.0 below); comm 1.0 – 1.1 (RDMA staging 4 × 160 MiB, NCCL); caches
# 1.1 (the indexer's 512 MiB workspace, attention, the pool's start); MoE scratch + EXL3 workspaces 0.87; activations
# 2.09; the process (Python, torch, CUDA context) ~1; the warm-up 0.4 (24 graphs). The earlier estimate 105.8 left out
# the warm-up, the process and the driver's share: a start passed the check ~4 GiB short of what the pool then needed.
# 12-18: + 1.0 — the Engram row cache (engram.cache_gib 1.0) is filled at load now (kernels/engram/cache.h prefault), so the
# start takes it before the pool instead of out of memory_free_gib (serve.model.toml: 5 → 4, the same pool)
ENGINE_GIB = 110.0
CHUNK_GIB = 1.0     # per 4096 chunk rows above 8192 (the 4-copy stream, the MoE rows, the indexer scores) — estimate
# a token on one rank (replicated caches): compressed KV 3 × ½ + 1 rows × 288 B, index keys 3 × ½ + 1 × 68 B
TOKEN_BYTES = 890
# a slot on one rank: 40 window rings + 3 drafter rings × (128 + 64 rows) × 528 B, the 3 ratio-2 compressors' open-group
# records (64 × 1024 fp32 each — consts.h kCmpStateFloats)
SLOT_BYTES = (40 + 3) * (128 + 64) * 528 + 3 * 64 * 1024 * 4
MEM_GROUPS = [("experts", ("expert",)), ("drafter", ("draft", "draft_head")), ("attention", ("attn", "attn_small")),
              ("shared", ("shared",)), ("embed + head", ("embed", "head")), ("vision", ("vision",)),
              ("router + mHC", ("router", "hc")), ("indexer + compressor", ("idx", "cmp")), ("norms", ("norm",))]

VARIANTS = {}
SHARED = {}
# MemAvailable a node needs before a start: the rank's engine + 4 slots + one 1M-token request's caches
NEED_MEM_GIB = int(-(-(ENGINE_GIB + 4 * SLOT_BYTES / 2**30 + 1048576 * TOKEN_BYTES / 2**30) // 1))
WEIGHT_GLOBS = ("*.safetensors",)


def engine_gib(chunk):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows."""
    return ENGINE_GIB + max(0, chunk - 8192) * CHUNK_GIB / 4096


# checks/server_check.py: images (a 448 × 224 image: below vision_min_pixels, scaled to 769 × 384 → 770 × 392 px, 55 × 28
# patches → 19 × 10 aligner cells → 10 × (19 + 1) + 2 = 202 rows — image_processor.py plan_image_grid)
MEDIA = ("image",)
IMAGE_ROWS = 202
MAX_MEDIA_TOKENS = 8 * 1024  # server.max_media_tokens' default: 8 images at the processor's most (1024 rows each)
# thinking off: the encoder's chat mode (</think> after <｜Assistant｜>)
THINK_OFF = (("effort none", {"reasoning_effort": "none"}), ("enable_thinking false",
                                                            {"chat_template_kwargs": {"enable_thinking": False}}))
# a next turn re-renders the earlier reply without its reasoning (encoding drops it before the last user turn): the
# first turn's prompt is read again up to the reply's start
REUSE_SHORT = 1
ANSWER_FRAME = 0

# [prefix] (server/diskcache.py): the prefill rate a restore from disk is weighed against before the server measured its
# own (a cold prompt's tok/s, 128K, README 1.0.13)
PREFIX_PREFILL_TPS = 3962
