"""Server entry (./start.sh runs it in the image on the head = rank 0 and on every worker = rank 1 … world − 1).
Settings: serve.toml < serve.model.toml < serve.local.toml < environment < --set (server/settings.py); the link
addresses come from the launcher's probe (XX_HEAD_IP = the head's CX7 address for NCCL / RDMA bootstrap, XX_PEER_IPS =
the workers' in rank order, for the command link; XX_PEER_IP = the one worker's, world 2; world > 2: XX_HEAD_IP = the
head's address this rank reaches (the rendezvous), XX_PEER_IPS = the workers' addresses off the cables, XX_LINKS = this
rank's ring links → init(cfg).links; world 1: none of them — one rank, no bootstrap, no command link).

Start: rank 0's HTTP front answers at once (/health 503 "loading"); every rank opens the command link and compares
settings and sources, loads the engine with the same settings (iface 1 init(cfg), docs/iface.md: the collectives pair
up) and checks the engine's interface version, and rank 0 turns ready (/health 200). The workers replay rank 0's engine
calls (link.py); rank 0 runs the scheduler — every engine call — in the main thread, the thread that initialised the
engine.
Stop (SIGTERM / SIGINT to rank 0, e.g. ./stop.sh → docker stop): new requests get 503, running ones get
server.drain_seconds to finish and are then cut with a normal ending; rank 0 closes the link, every rank destroys the
engine (RDMA proxy and QPs, NCCL) and exits. A second signal leaves at once. A signal while loading leaves at once.
If another rank goes away, a watcher thread fails the running requests (503 / an error event) and leaves at once."""
import os
import argparse
import contextlib
import gc
import glob
import hashlib
import json
import logging
import signal
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "engine", "tests"), os.path.join(ROOT, "tools")]
import qlog  # noqa: E402

import iface  # noqa: E402
import link  # noqa: E402
import model  # noqa: E402  (MODEL: the model's hooks, docs/iface.md §2)
import names  # noqa: E402
import settings  # noqa: E402
import stall  # noqa: E402
import calltrace  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--model", default=f"/models/{names.CKPT}", help="checkpoint folder in the container")
ap.add_argument("--table", default="/work/results/tensor_table.tsv")
ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="override a setting")
a = ap.parse_args()
try:
    S = settings.load(ROOT, a.set)
except settings.SettingsError as e:
    qlog.fail("serve", str(e))
sv, cl, dc = S["server"], S["cluster"], S["decode"]
# Draft rounds (decode.draft): model.DRAFTS drafts a round (MODEL: the drafter's block − 1) — or decode.drafts when the
# model lets it be set (MODEL: its serve.model.toml's [decode] drafts, within server/model.py DRAFTS_RANGE). Every slot
# verifies up to drafts + 1 rows a round, so the engine keeps logits for slots × (drafts + 1) rows; plain decoding: one
# row a slot
# server.prefill_8bit: the 8-bit prompt-chunk forms this model's engine has (MODEL: server/model.py PREFILL_8BIT; none
# by default) — handed to init in cfg.extra["prefill_8bit"]
P8 = str(sv.get("prefill_8bit", "off"))
if P8 != "off" and P8 not in getattr(model, "PREFILL_8BIT", ()):
    qlog.fail("serve", f'server.prefill_8bit "{P8}": this model has '
                       f'{", ".join(getattr(model, "PREFILL_8BIT", ())) or "no 8-bit prompt chunks"} ("off" = none)')
# server.prefill_attn_fp8: FP8 prompt attention, where the model's engine has it (MODEL: PREFILL_ATTN_FP8; False by default)
PA8 = bool(sv.get("prefill_attn_fp8", False))
if PA8 and not getattr(model, "PREFILL_ATTN_FP8", False):
    qlog.fail("serve", "server.prefill_attn_fp8: this model's engine has no FP8 prompt attention (set it false)")
# server.fitq_act: "a16" (default) or a FITQ activation form this model's engine has ("a8", "a8_prefill" — MODEL:
# server/model.py FITQ_ACT; none by default) — handed to init in cfg.extra["fitq_act"]
FA = str(sv.get("fitq_act", "a16"))
if FA != "a16" and FA not in getattr(model, "FITQ_ACT", ()):
    qlog.fail("serve", f'server.fitq_act "{FA}": this model has '
                       f'{", ".join(getattr(model, "FITQ_ACT", ())) or "no FITQ A8 form"} ("a16" = as the pack\'s values)')
ND = dc.get("drafts", model.DRAFTS)
lo, hi = getattr(model, "DRAFTS_RANGE", (model.DRAFTS, model.DRAFTS))
if dc["draft"] and not lo <= ND <= hi:
    qlog.fail("serve", f"decode.drafts must be {lo} … {hi}, got {ND}")
BLOCK = ND if dc["draft"] else 0
# P168 copy drafts (decode.copy, with draft rounds): a copy round verifies up to decode.copy_rows rows of one request,
# within the engine's rows of one sequence in a verify step (MODEL: model.VERIFY_ROWS)
COPY = bool(BLOCK and dc["copy"])
VROWS = min(64, model.VERIFY_ROWS)
if COPY and not 2 <= dc["copy_rows"] <= VROWS:
    qlog.fail("serve", f"decode.copy_rows must be 2 … {VROWS} (the engine's verify rows of one sequence), got "
                       f"{dc['copy_rows']}")
LOGIT_ROWS = max(sv["slots"] * (BLOCK + 1), dc["copy_rows"] if COPY else 0)
# MODEL (server/model.py, optional): STEP_ROWS — the most rows the engine's verify step takes over all its sequences
# (e.g. a decode-kind kernel's cap); the logit rows (slots × (drafts + 1), copy_rows) must fit (none: not checked here)
STEP_ROWS = getattr(model, "STEP_ROWS", None)
if STEP_ROWS and LOGIT_ROWS > STEP_ROWS:
    qlog.fail("serve", f"server.slots {sv['slots']} × (drafts {BLOCK} + 1)" + (f" / decode.copy_rows {dc['copy_rows']}"
              if COPY else "") + f" = {LOGIT_ROWS} rows a verify step; this engine's verify step takes at most "
              f"{STEP_ROWS} (server/model.py STEP_ROWS) — at most {STEP_ROWS // (BLOCK + 1)} slots")
# decode.prediction: a chat request's `prediction` as a copy source (with copy drafts; app.py parses it)
PRED = dc["prediction_max"] if COPY and dc["prediction"] else 0
if COPY and dc["prediction"] and PRED < 1:
    qlog.fail("serve", f"decode.prediction_max must be ≥ 1, got {PRED}")
# decode.copy_shared: copy drafts in shared rounds too — the engine's optional spec_round_copy (checked after init)
COPY_SHARED = COPY and bool(dc.get("copy_shared", False))
# init's cfg.draft (every rank): the drafter an engine declares at init (decode.draft with a drafter: MODEL:
# model.DRAFTER and its drafts a round) — None, so a server without draft rounds holds no drafter
DRAFT = {"kind": model.DRAFTER, "n": BLOCK} if BLOCK else None
# ranks (cluster.world, default 2): the model's engine builds for model.WORLDS only
WORLD = int(cl.get("world", 2))
if WORLD not in model.WORLDS:
    qlog.fail("serve", f"cluster.world {WORLD}: this engine runs on {' / '.join(map(str, model.WORLDS))} ranks "
                       "(server/model.py WORLDS)")
MAX_CONTEXT = model.MAX_CONTEXT  # MODEL: the model's positions
# MODEL (server/model.py, optional): wrap(eng, rank, S) → what every rank's engine calls go to — rank 0's through the
# command link (link.Mirror), the others' replayed (link.replay) — made on each rank after init, in the same order: e.g.
# the engine with a model part that runs on every rank in step with it (a vision tower with its own collectives); it
# forwards every other call to eng. The server's own reads (kvguard, patches, close) stay on eng.
WRAP = hasattr(model, "wrap")
if not 1 <= sv["context"] <= MAX_CONTEXT:
    qlog.fail("serve", f"server.context {sv['context']:,}: 1 … {MAX_CONTEXT:,} tokens (the model's limit)")
# a request's image / video tokens at most (server.max_media_tokens; 0 = MODEL: server/model.py MAX_MEDIA_TOKENS, none
# there = no cap): chat.media_tokens, read by the HTTP front (app.py encode) and passed to the model's media.py
if sv["max_media_tokens"] < 0:
    qlog.fail("serve", f"server.max_media_tokens {sv['max_media_tokens']}: 0 (the model's own) or a token count")
MEDIA_TOKENS = sv["max_media_tokens"] or int(getattr(model, "MAX_MEDIA_TOKENS", 0) or 0)
# server.fetch_urls: http(s) media URLs fetched (public addresses only) or data: URLs only — mediaurl.py, which a
# model's server/media.py fetches through
import mediaurl  # noqa: E402
mediaurl.URLS = bool(sv["fetch_urls"])
# P125 kv_pool (patches.kv_pool; the engine reads the same switch from XX_PATCHES, set from [patches] by the launcher)
KV_POOL = S["patches"].get("kv_pool", settings.patch_names(ROOT).get("kv_pool", False))
for x in os.environ.get(names.env("PATCHES"), "").split(","):
    if x.strip() in ("+kv_pool", "-kv_pool"):
        KV_POOL = x.strip()[0] == "+"
# Refuse what cannot fit instead of allocating until it fails. The check reads MemAvailable: GB10's driver takes page
# cache back for CUDA memory (measured: 82.7 GiB allocated with 29.6 GiB free and 89.5 GiB cached), so cached pages do
# not stand in the way (MODEL: server/model.py MEM_FIELD, an engine whose pool and memory watch go by another
# /proc/meminfo field). A rank takes
# model.engine_gib (MODEL: its weights + workspaces + a chunk's activations) + its slots' fixed state (model.SLOT_BYTES
# each) + the caches (model.TOKEN_BYTES a token) — with the pool at least one chunk's prompt (kv_pool_init takes the
# rest and checks again), else slots × context up front.
# (MODEL: TOKEN_BYTES / SLOT_BYTES one number, or {world: number}, or the hooks token_bytes(S) / slot_bytes(S) when a
# setting decides them — settings.model_bytes; engine_gib takes world= when its signature names it — settings.engine_gib)
try:
    TOKEN_BYTES = settings.model_bytes(model, "TOKEN_BYTES", WORLD, S)
    SLOT_BYTES = settings.model_bytes(model, "SLOT_BYTES", WORLD, S)
except settings.SettingsError as e:
    qlog.fail("serve", str(e))
if model.ENGINE_GIB <= 0 or TOKEN_BYTES <= 0:
    qlog.fail("serve", "MODEL: server/model.py ENGINE_GIB / TOKEN_BYTES (/ SLOT_BYTES) not filled in")
# MODEL: server/model.py CHUNK_LAST (default 0): a prompt's last piece may read this many rows past server.chunk (with
# server.checkpoint_inside and the engine's optional last_ckpts: scheduler.py) — the engine's steps sized for them
CHUNK_LAST = max(0, int(getattr(model, "CHUNK_LAST", 0)))
ENGINE_GIB = settings.engine_gib(model, sv["chunk"] + CHUNK_LAST, 0, WORLD)
if S.get("prefix", {}).get("enabled"):  # [prefix]: its pinned buffers (core/disk_io.h kWorkers × kPiece = 16 MiB, taken
    ENGINE_GIB += 16 / 1024             # before the pool, out of its budget)
MEM_FIELD = getattr(model, "MEM_FIELD", "MemAvailable")
# server.memory_hard_floor_gib (0 = none): below server.memory_floor_gib; with it the engine also checks each rank after
# its KV pool (cfg.extra below: the engine's post-load check) against what the rank still takes after start beside the
# model's own — RANK0_GIB, rank 0's HTTP process (its Python heap: requests, rendering, tokenizing, the slots' token
# histories; DeepSeek-V4.1 on ZGX 12-18: rank 0's RSS above rank 1's by 0.08 GiB at start, 0.18 after a 27-request agent
# run, kept), and DIP_GIB, a dip any rank may take for a moment (the rank 0 side's per-request work, the page cache's
# churn — not measured: a set figure)
HARD = float(sv["memory_hard_floor_gib"])
# (MODEL, optional: server/model.py RANK0_GIB — the model's measured rank 0 growth after start; default DeepSeek-V4.1's)
RANK0_GIB, DIP_GIB = float(getattr(model, "RANK0_GIB", 0.2)), 0.5
if HARD < 0 or (HARD > 0 and HARD >= float(sv["memory_floor_gib"])):
    qlog.fail("serve", f"server.memory_hard_floor_gib {HARD:g}: 0 (none) or below server.memory_floor_gib "
                       f"{sv['memory_floor_gib']:g}")


def mem_now():
    with open("/proc/meminfo") as f:
        return next(int(x.split()[1]) for x in f if x.startswith(MEM_FIELD + ":")) / 1048576


free = mem_now()
toks = (max(sv["chunk"], 8192) if KV_POOL else sv["slots"] * sv["context"])
need = (toks * TOKEN_BYTES + sv["slots"] * SLOT_BYTES) / 2**30
room = free - ENGINE_GIB - sv["memory_free_gib"]
# Short while the node gives memory back: a start right after the image went to the worker (docker save | ssh | docker
# load, ~25 GB) finds a few GiB on both nodes in no /proc/meminfo field (not page cache, no process's, no slab — the
# copy's own kernel memory, measured 12-17 on A–B: −8 GiB on the sender, −7 on the receiver for 24 GB), back at
# ~0.06 GiB/s in about 2–3 min (a first start on a pair failed here, the next one passed). So a short room waits for it:
# MEM_WAIT_S at most, and only while it keeps rising (MEM_RISE_S without a rise: nothing is coming back — fail now).
# A start with room enough never waits.
MEM_WAIT_S, MEM_RISE_S = 300, 30
if need > room:
    t0, top, t_top = time.time(), free, time.time()
    qlog.info("serve", f"{MEM_FIELD} {free:.1f} GiB, the engine and memory_free_gib {sv['memory_free_gib']:g} need about "
                       f"{need - room + free:.1f} — waiting while it rises (up to {MEM_WAIT_S} s)")
    while need > room and time.time() - t0 < MEM_WAIT_S and time.time() - t_top < MEM_RISE_S:
        time.sleep(2)
        free = mem_now()
        room = free - ENGINE_GIB - sv["memory_free_gib"]
        if free > top + 0.05:
            top, t_top = free, time.time()
    if need <= room:
        qlog.ok("serve", f"{MEM_FIELD} {free:.1f} GiB after {time.time() - t0:.0f} s")
if need > room:
    qlog.fail("serve", (f"no room for the KV pool: about {room:.1f} GiB left after the engine and memory_free_gib "
                        f"{sv['memory_free_gib']:g}" if KV_POOL else
                        f"{sv['slots']} slots × {sv['context']:,} tokens need {need:.1f} GiB of caches per machine, "
                        f"about {room:.1f} GiB fit — fewer slots, a smaller context or patches.kv_pool"))
head = os.environ.get(names.env("HEAD_IP"), "")
peers = [x for x in os.environ.get(names.env("PEER_IPS"), os.environ.get(names.env("PEER_IP"), "")).split(",") if x]
if WORLD > 1 and (not head or not peers):  # (world 1: one rank — no bootstrap, no command link)
    qlog.fail("serve", f"{names.env('HEAD_IP')} / {names.env('PEER_IPS')} not set — start the server with ./start.sh")
if len(peers) != WORLD - 1:
    qlog.fail("serve", f"{len(peers)} worker address(es) for cluster.world {WORLD} ({names.env('PEER_IPS')})")
if not 0 <= a.rank < WORLD:
    qlog.fail("serve", f"--rank {a.rank} of world {WORLD}")
LOG = "/work/results/serve"
os.makedirs(LOG, exist_ok=True)
LOG_HOST = os.environ.get(names.env("LOG_HOST"), LOG)  # the same folder as the host sees it (for the screen)
if a.rank == 0:
    commit = os.environ.get(names.env("COMMIT"), "")
    rails = len([x for x in os.environ.get("NCCL_IB_HCA", "").split(",") if x])
    if WORLD > 2:  # the ring: rails a cable from XX_LINKS ("next=a+b;prev=…")
        rails = len(os.environ.get(names.env("LINKS"), "").split(";")[0].split("+"))
    qlog.banner([f"plus {settings.version()}{' · ' + commit if commit else ''} · {model.NAME} engine",
                 f"model    {a.model}",
                 f"image    {os.environ.get(names.env('IMAGE'), '?')}",
                 "cluster  TP1 · one node" if WORLD == 1 else
                 f"cluster  TP{WORLD}{' · ring' if WORLD > 2 else ''} · head {head} ↔ worker{'s' if len(peers) > 1 else ''} "
                 f"{', '.join(peers)}" +
                 (f" · {rails} rail{'s' if rails > 1 else ''}" if rails else "")])


@contextlib.contextmanager
def fds_to(path):
    """fd 1 and 2 into path for a while: ninja and nvcc write to fd 1 themselves (redirect_stdout does not reach them)."""
    sys.stdout.flush()
    sys.stderr.flush()
    keep = os.dup(1), os.dup(2)
    with open(path, "a") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(keep[0], 1)
        os.dup2(keep[1], 2)
        os.close(keep[0])
        os.close(keep[1])


def load_engine(rank):
    """The engine module: built here on the first start (or after its sources change), cached in /work/cache/ext.
    The compiler's lines go to the build log only; a failed build shows its first error lines."""
    import ext
    why = ext.stale("engine", ext.engine_sources())
    if why and rank == 0:
        qlog.info("build", f"engine · compiling ({why}, a few minutes) · log {LOG_HOST}/build0.log")
    t0 = time.time()
    log = f"{LOG}/build{rank}.log"
    try:
        with fds_to(log):
            m = ext.load("engine", ext.engine_sources(), log=log, ldflags=ext.ENGINE_LDFLAGS)
    except Exception as e:
        with open(log, errors="replace") as f:
            errs = [x.rstrip() for x in f if "error" in x.lower() and "warning" not in x.lower()]
        for x in errs[:8]:
            qlog.error("build", x[:200])
        qlog.fail("build", f"engine · rank {rank} · build failed ({type(e).__name__}) · {LOG_HOST}/build{rank}.log")
    if why and rank == 0:
        qlog.ok("build", f"engine · built · {time.time() - t0:.0f} s")
    return m


def digest():
    """What both ranks must agree on: settings, engine switches from the environment, and the sources."""
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(ROOT, "engine", "src", "**", "*"), recursive=True) +
                    glob.glob(os.path.join(HERE, "*.py")) + [os.path.join(ROOT, "engine", "tests", "bind", "engine.cpp")] +
                    glob.glob(os.path.join(ROOT, "engine", "tests", "bind", "*.h"))):
        if os.path.isfile(f):
            h.update(f.encode())
            with open(f, "rb") as fh:
                h.update(fh.read())
    env = {k: os.environ.get(k, "") for k in (names.env("PATCHES"), names.env("RDMA_INIT"))}
    st = {k: v for k, v in S.items() if k != "paths"}
    st["server"] = {k: v for k, v in st["server"].items() if k != "api_key"}  # rank 0 only (HTTP)
    return {"settings": json.dumps(st, sort_keys=True),
            "engine switches": json.dumps(env, sort_keys=True), "sources": h.hexdigest(), "model": a.model}


def init_engine(eng, rank):
    """iface 1 init (D: every rank with its own rank) → the engine's facts, checked against this server's interface."""
    cfg = iface.cfg(a.model, a.table, rank, WORLD, head, cl["nccl_port"], sv["slots"], sv["context"],
                    max(sv["chunk"] + CHUNK_LAST, LOGIT_ROWS), LOGIT_ROWS, KV_POOL, DRAFT, os.environ.get(names.env("LINKS"), ""),
                    {**model.init_extra(S), "prefill_8bit": P8, "prefill_attn_fp8": PA8, "fitq_act": FA, "memory_hard_floor_gib": HARD,
                     "memory_rank0_gib": RANK0_GIB if HARD > 0 else 0.0, "memory_dip_gib": DIP_GIB if HARD > 0 else 0.0})
    facts = eng.init(cfg)
    try:
        iface.check_facts(facts, WORLD)
    except RuntimeError as e:
        qlog.fail("engine", str(e))
    return facts


def freeze_heap(rank):
    """What start made (the imports — torch's —, the tokenizer, the engine's tables) out of the cyclic collector's
    reach, as vLLM and SGLang do after start (gc.freeze): Python's full collection otherwise walks it all — 33–42 ms on
    Mistral 5 Flash's rank 0 —, holding the GIL wherever the allocations trigger it: between two prompt chunks, inside
    a round's bookkeeping (12-30 m5f-intake: the ~36 ms gaps every ~5 s of a long prompt). The collector still runs
    on what serving makes; a start object is freed by its count as before (only a cycle among start objects would
    stay). One line: a full collection's ms before → after."""
    t0 = time.perf_counter()
    gc.collect()
    t1 = time.perf_counter()
    gc.freeze()
    t2 = time.perf_counter()
    gc.collect()
    t3 = time.perf_counter()
    qlog.ok("serve", f"rank{rank} · gc · {gc.get_freeze_count():,} start objects frozen · a full collection "
                     f"{1e3 * (t1 - t0):.1f} → {1e3 * (t3 - t2):.1f} ms")


def close_engine(eng, who):
    """Destroy the engine; if that hangs (a peer stuck mid-collective), leave anyway after 20 s."""
    t = threading.Timer(20, lambda: (qlog.error(who, "engine close hung — leaving"), os._exit(1)))
    t.daemon = True
    t.start()
    eng.close()
    t.cancel()


# ---- the workers (rank 1 … world − 1) -----------------------------------------------------------------------------
if a.rank > 0:
    sock = link.accept(peers[a.rank - 1], cl["link_port"])
    calls = link.reader(link.hello(sock, a.rank, digest()), sock, sv["link_spin_ms"])  # (server.link_spin_ms: SpinReader)
    eng = load_engine(a.rank)
    init_engine(eng, a.rank)
    # (model.INIT_CALLS, draft_init, then kv_pool_init come from rank 0 as its first calls)
    W = stall.start(eng, a.rank, sv["stall_s"])  # server.stall_s: a call without progress logged (0: off)
    freeze_heap(a.rank)
    n = link.replay((W.track if W else (lambda x: x))(calltrace.wrap(model.wrap(eng, a.rank, S) if WRAP else eng,
                                                                     sv["call_trace"], f"{LOG}/calls{a.rank}.log")),
                    calls)
    close_engine(eng, "serve")
    qlog.ok("serve", f"rank {a.rank} stopped · {n:,} engine calls")
    sys.stdout.flush()
    os._exit(0)

# ---- rank 0 ------------------------------------------------------------------------------------------------------
# signals go to one waiting thread, never into the middle of an engine call; threads made later inherit this mask.
# (The workers keep the default: a signal ends them at once.)
signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
import uvicorn  # noqa: E402

from app import Front, build  # noqa: E402

front = Front(sv["api_key"])
# /v1/responses' stored responses: their buffer taken now, before the engine and its KV pool (the pool sizes itself on
# the memory left; the server's memory does not grow with them — server/responses.py Store)
import responses  # noqa: E402

STORE = responses.Store(float(sv["responses_store_mib"]), float(sv["responses_store_seconds"]))
logging.basicConfig(filename=f"{LOG}/http.log", level=logging.INFO)  # uvicorn's lines: log file only
http = uvicorn.Server(uvicorn.Config(front, host=sv["host"], port=sv["port"], log_config=None, access_log=False,
                                     lifespan="off"))
threading.Thread(target=http.run, daemon=True, name="http").start()
t0 = time.time()
while not http.started:
    if time.time() - t0 > 20 or not any(t.name == "http" and t.is_alive() for t in threading.enumerate()):
        qlog.fail("serve", f"HTTP front did not start on {sv['host']}:{sv['port']} (port in use?) — {LOG}/http.log")
    time.sleep(0.05)

sched = None
closing = threading.Event()


def peer_gone(msg):
    front.state = "failed"
    if sched is not None:
        sched.fail_all(f"the server stopped: {msg}")
        time.sleep(1.0)  # let the HTTP thread send the errors
    link.gone(msg + " — stopping")


def on_signal():
    signal.sigwait({signal.SIGTERM, signal.SIGINT})
    if sched is None:
        qlog.warn("serve", "stopped while loading")
        sys.stdout.flush()
        os._exit(0)
    front.state = "stopping"
    run, wait = sched.counts()
    qlog.info("serve", f"stopping · {run + wait} request(s) get up to {sv['drain_seconds']} s to finish")
    sched.drain(time.time() + sv["drain_seconds"])
    signal.sigwait({signal.SIGTERM, signal.SIGINT})
    qlog.warn("serve", "second signal — leaving now")
    sys.stdout.flush()
    os._exit(1)


threading.Thread(target=on_signal, daemon=True, name="signals").start()

socks = link.connect_all(peers, cl["link_port"])
link.hello(socks, 0, digest())
link.watch(socks, closing, peer_gone)

from chat import Chat  # noqa: E402
from scheduler import Scheduler  # noqa: E402

eng = load_engine(0)
facts = init_engine(eng, 0)
chat = Chat(a.model, bool(sv["plain_specials"]))
chat.media_tokens = MEDIA_TOKENS
if hasattr(chat, "settings"):  # MODEL (optional): a Chat that reads settings of its own (e.g. serve.model.toml [sampling])
    chat.settings(S)
W = stall.start(eng, 0, sv["stall_s"], sv["port"])  # server.stall_s: a call without progress logged (0: off)
m = link.Mirror((W.track if W else (lambda x: x))(calltrace.wrap(model.wrap(eng, 0, S) if WRAP else eng,
                                                                 sv["call_trace"], f"{LOG}/calls0.log")), socks)
for f in model.INIT_CALLS:  # MODEL: extra engine calls after init (both ranks)
    t0 = time.time()
    getattr(m, f)()
    qlog.ok("engine", f"{f} · {time.time() - t0:.0f} s")
if BLOCK:
    t0 = time.time()
    m.draft_init(model.DRAFTER, model.draft_args(S))  # the drafter on every rank
    vl = (model.verify_note(S) if hasattr(model, "verify_note")  # MODEL: the drafter's own verify rule, in words
          else "every one verified")
    qlog.ok("engine", f"drafter · {BLOCK} drafts a round, {vl} · {time.time() - t0:.0f} s")
from kvguard import KvGuard  # noqa: E402
if COPY_SHARED and not hasattr(eng, "spec_round_copy"):
    qlog.warn("serve", "decode.copy_shared: this engine has no spec_round_copy — copies stay in rounds of one request")
if sv["checkpoint_inside"] and not hasattr(eng, "fill_ckpt"):
    qlog.warn("serve", "server.checkpoint_inside: this engine has no fill_ckpt — a planned checkpoint ends the fill")
if sv["checkpoint_resend"] and not (hasattr(eng, "last_save") and hasattr(eng, "last_load")):
    qlog.warn("serve", "server.checkpoint_resend: this engine has no last_save / last_load — a resent prompt is read "
                       "from its prompt-end checkpoint")
if sv["checkpoint_last"] and not hasattr(eng, "ckpt_save_at"):
    qlog.warn("serve", "server.checkpoint_last: this engine has no ckpt_save_at — the prompt's last row runs alone")
# [prefix] (diskcache.py): each rank's folder, its worker threads and pinned buffers before the pool sizes around them
PX, DISK, DISK_ROOT = S.get("prefix", {}), None, None
if PX.get("enabled") and hasattr(eng, "disk_init") and KV_POOL and int(sv["checkpoints"]) > 0 and \
        bool(getattr(eng, "ckpt_on", lambda: False)()):
    import diskcache  # noqa: E402
    layout, align = eng.disk_layout()
    pstate = {n: bool(eng.patch_on(n)) for n in sorted(settings.patch_names(ROOT))}
    vparts = {"format": diskcache.diskfmt.FORMAT, "model": names.SHORT, "world": WORLD, "sources": digest()["sources"],
              "weights": diskcache.weights_id(a.model), "layout": layout, "patches": json.dumps(pstate, sort_keys=True),
              "kv": json.dumps({"prefill_8bit": P8, "prefill_attn_fp8": PA8, "fitq_act": FA,
                                "model": S.get("model", {})}, sort_keys=True, default=str)}
    VKEY = diskcache.version_key(vparts)
    base = PX.get("dir") or "/work/prefix"
    DISK_ROOT = f"{base}/{names.SHORT}/w{WORLD}/{VKEY.hex()}"
    if diskcache.SEGMENT % int(align):
        qlog.warn("prefix", f"segment {diskcache.SEGMENT} is not a multiple of the caches' {align} — off")
    else:
        ok, why, free, held, fixed = m.disk_init(DISK_ROOT, VKEY.hex(), float(PX["disk_gib"]) + diskcache.FREE_MARGIN_GIB,
                                                 diskcache.SEGMENT)
        if ok:  # (its pinned memory out of the KV pool's budget: memory_free_gib and the floors stay as they are)
            cap0 = float(sv["kv_pool_gib"])
            if cap0 > 0:
                sv["kv_pool_gib"] = round(max(0.25, cap0 - fixed), 3)
            qlog.ok("prefix", f"on · {base} · cap {float(PX['disk_gib']):g} GiB a node · free {free:.0f} GiB (with "
                              f"{held:.1f} GiB of prefix files) · resident "
                              + (f"{float(PX['resident_gib']):g} GiB" if float(PX["resident_gib"]) >= 0 else "no limit")
                              + f" · {fixed * 1024:.0f} MiB pinned host memory out of the KV pool ("
                              + (f"cap {cap0:g} → {sv['kv_pool_gib']:g} GiB)" if cap0 > 0 else "sized after it)"))
            DISK = True
        else:
            qlog.warn("prefix", f"saving off: {why} (cap {float(PX['disk_gib']):g} + {diskcache.FREE_MARGIN_GIB:g} GiB "
                                f"margin; [prefix] disk_gib / dir)")
elif PX.get("enabled"):
    qlog.warn("prefix", "[prefix] enabled, but " + ("this engine has no disk calls" if not hasattr(eng, "disk_init")
                                                     else "it needs the KV pool and checkpoints (P125, P146)"))
# P125: last thing before serving (after draft_init when the server drafts): every rank runs the serving paths once
# (with draft rounds: logit_rows = slots × (block + 1) ≥ 2 · slots), so their lazy allocations are taken, then the pool
# takes the room left (the same chunk count on all)
if KV_POOL:  # (the binding's kv_pool_init(reserve_gib, max_gib, warm); positional: the link forwards no keywords)
    m.kv_pool_init(float(sv["memory_free_gib"]), float(sv["kv_pool_gib"]), True)
kv = KvGuard(eng, sv["context"], sv["output_reserve"], float(sv["memory_floor_gib"]), WORLD, MEM_FIELD,
             float(sv["memory_wait_seconds"]), str(sv["pool_full"]), HARD, float(sv["memory_idle_reclaim_s"]))
sched = Scheduler(m, chat.eos, sv["slots"], sv["context"], sv["chunk"], think_end=chat.think_end,
                  loop_guard=S["thinking"]["loop_guard"], block=BLOCK, kv=kv,
                  checkpoints=sv["checkpoints"], checkpoint_every=sv["checkpoint_every"],
                  prefill_marks=bool(sv["prefill_marks"]), copy=COPY and settings.patch_on(eng, "copy_draft"),
                  copy_rows=dc["copy_rows"], copy_match=dc["copy_match"], decode_chunk=sv["decode_chunk"],
                  prefill_shortest=int(sv["prefill_shortest"]),
                  copy_shared=LOGIT_ROWS if COPY_SHARED and hasattr(eng, "spec_round_copy") else 0,
                  msg_start=chat.msg_start,
                  think_open=getattr(chat, "think_open", None), think_other=getattr(chat, "think_other", ()),
                  think_answer=getattr(chat, "think_answer", None), ckpt_align=getattr(model, "CKPT_ALIGN", 1),
                  ckpt_at_lcp=getattr(model, "CKPT_AT_LCP", False), cont_align=getattr(model, "CONTINUE_ALIGN", 1),
                  chunk_big=getattr(model, "CHUNK_BIG", 0), pack=bool(sv["prefill_pack"]),
                  ck_inside=bool(sv["checkpoint_inside"]), gather_ms=float(sv["prefill_gather_ms"]),
                  ck_last=bool(sv["checkpoint_last"]), ck_resend=bool(sv["checkpoint_resend"]),
                  pack_pos=getattr(model, "PACK_MAX_POS", 0),
                  pack_rows=int(sv["prefill_pack_rows"]), gather_idle_ms=float(sv["prefill_gather_idle_ms"]),
                  decode_rounds=int(sv["decode_rounds"]), first_first=bool(sv["first_round_first"]), prediction=PRED, vocab=int(facts["vocab"]),
                  chunk_last=CHUNK_LAST, media_rows=getattr(model, "MEDIA_STEP_ROWS", 0))
if DISK:  # [prefix]: rank 0's books of the saved points (every rank's leftovers reconciled with them)
    sched.disk = diskcache.DiskCache(m, eng, DISK_ROOT, VKEY, WORLD, bool(getattr(model, "CKPT_AT_LCP", False)),
                                     float(PX["disk_gib"]), float(PX["resident_gib"]),
                                     float(getattr(model, "PREFIX_PREFILL_TPS", 0) or 0))
SERVED = sv["served_name"] or names.SERVED  # the model name in the API (empty setting: plus.toml served)
GUIDE = None
if settings.patch_on(eng, "tool_grammar"):  # P808: tool_choice required / named under the call's grammar (grammar.py)
    import grammar  # noqa: E402
    GUIDE, why = grammar.make(chat, facts["vocab"], eng)
    (qlog.ok if GUIDE is not None else qlog.warn)("grammar", f"P808 tool_grammar · {why}")
# response_format (json_object / json_schema): any engine with spec_mask whose chat has grammar_vocab, in an image with
# xgrammar — its compiler P808's, or made at the first such request (grammar.make_json); else the field stays a 400
import grammar  # noqa: E402
JGUIDE, why = grammar.make_json(chat, facts["vocab"], eng, GUIDE)
if JGUIDE is not None:
    qlog.ok("grammar", f"response_format · {why}")
front.app = build(chat, sched, SERVED, kv.max_tokens(), S["thinking"], int(sv["max_tokens"]), guide=GUIDE,
                  vocab=int(facts["vocab"]), jguide=JGUIDE, store=STORE)
freeze_heap(0)
d = chat.defaults
pool = (f"KV pool {kv.total * 2 / 1024:.1f} GiB · ≤ {kv.max_tokens():,} tokens a request" if kv.pool else
        f"{sv['context'] // 1024}K each")
qlog.ok("serve", f"http://{sv['host']}:{sv['port']}/v1 · {SERVED} · {sv['slots']} slots · {pool} · "
                 f"chunk {sv['chunk']}"
                 f"{' (' + ', '.join(x for x in (P8 + ' linears' if P8 != 'off' else '', 'fp8 attention' if PA8 else '') if x) + ')' if P8 != 'off' or PA8 else ''} · "
                 f"{str(BLOCK) + ' drafts a round' if BLOCK else 'plain decoding'}"
                 f"{' · copy ≤ ' + str(dc['copy_rows']) + ' rows' if sched.copy else ''}"
                 f"{' · prediction ≤ ' + format(sched.pred_max, ',') + ' tokens' if sched.pred_max else ''} · default "
                 f"sampling T {d['temperature']} · top_k {d['top_k']} · top_p {d['top_p']}")
front.state = "ready"

sched.run()  # returns after a drain
if sched.disk is not None:  # [prefix]: a running save is not kept (a load's request is gone)
    sched.disk.stop(sched)
front.state = "stopped"
time.sleep(0.5)  # the last chunks of cut requests
closing.set()
m.close()  # the workers close their engines and exit
close_engine(eng, "serve")
st = sched.stats
qlog.ok("serve", f"stopped · {st['requests']:,} requests served")
sys.stdout.flush()
os._exit(0)
