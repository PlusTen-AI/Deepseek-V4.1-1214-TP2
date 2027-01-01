#!/usr/bin/env python3
"""test_sched.py — the scheduler and kvguard on the fake engine (engine/tests/fake_engine.py, iface 1): the server's
check without a GPU, a checkpoint, torch, numpy or uvicorn (Python ≥ 3.11, stdlib; in the plus tree's common/ or an
exported engine). python3 server/test_sched.py [-v] [scene …] → exit 0 = every scene
passed (an expected failure, XFAIL, names a known bug and does not fail the run; one that passes is reported).

Scenes:
  same     greedy and seeded tokens are the same for plain decoding, draft rounds and draft + copy rounds (two requests
           at once), also with copies in shared rounds (decode.copy_shared); copy rounds ran
  copyjoin a second request starts while a copy that went on left its drafts for later (P168 cp_nodraft): the drafts
           come from the first request's own kept rows (the fake keeps one set, as Flash's MTP), with its first
           round alone too (server.first_round_first); both replies = one at a time (Mistral 5 Flash #2, magnetism87)
  mediacap MEDIA_STEP_ROWS: a prompt step holding media rows is cut to that many rows (CHUNK_LAST's whole last piece
           too), a step without them is not; the same tokens and reuse when read again (Mistral 5 Flash #6, magnetism87)
  pack     server.prefill_pack: five prompts at once share fills and LAST steps (several sequences a call, ≤ chunk
           rows); each request's tokens, drafts (MTP-style drafter), checkpoints and reuse = reading alone (plain,
           draft, draft + copy rounds)
  packrows server.prefill_pack_rows: a burst of three long and two short prompts — no fill takes a long one along, the
           short ones still share calls (without the limit the long ones share fills); tokens, drafts, checkpoints the
           same with and without it
  gather   server.prefill_gather_ms: five requests that came in together (arrive, then submitted 4 ms apart), idle and
           while a reply decodes — one fill + one LAST step of all five, their first drafts by one spec_draft (not the
           first prompt alone); tokens, drafts and checkpoints = without the window; a lone request does not wait, an
           arrival that never comes holds a read the window at most
  inside   server.checkpoint_inside: the planned point inside a fill saved by fill_ckpt (one prompt fill, not two), the
           same tokens, drafts and restore point as cutting the fill; a refused save leaves its buffer free
  last     server.checkpoint_last: a lone prompt's last step reads its last row too, the prompt-end checkpoint saved
           after it by ckpt_save_at (no one-row LAST step) — the same tokens, drafts, checkpoints and resend restore as
           the step of the last row alone, draft rounds and plain decoding; a refused save leaves its buffer free
  resend   server.checkpoint_resend: the same prompt sent again restores the state its LAST step left (last_load) and
           draws its first token with no step — the same tokens and drafts, alone and after a packed LAST step; a prompt
           that extends it is read as before
  firstrnd server.first_round_first: a resent prompt restored while a reply decodes and a cold prompt waits — its
           first round before the cold prompt's read (off: after it), once; the same tokens either way
  packpos  MODEL PACK_MAX_POS: a prompt longer than it never shares a call; the short ones with it still do
  b1       a long session in one slot (prefill chunks with checkpoints, P146) whose own checkpoints fill the pool: every
           turn is placed and continues its history; an edited turn restores a checkpoint
  b2       ckpt_restore and ckpt_share answering −1: the request is placed again and read from 0, the same tokens
  e2       a pool smaller than the context: a reply that outgrows it ends with "length", a prompt it can never hold is
           refused, two growing replies share it — no deadlock, no "KV pool full" from the engine
  place    a request waiting for the one slot is placed ≤ 0.2 s after the slot frees (PLACE_RETRY_S); with free memory
           (MEM_FIELD, MemAvailable) below the floor requests wait and are placed when it comes back
  forced   thinking budget, loop guard and tool_choice forcing: </think> at the budget (plain and draft rounds; the
           engine's spec_last), the call's tokens after it; a thinking loop (a 5-token pattern, one token) is closed
           at its 256th token in plain, draft and draft + copy rounds, the same reply
  forcedopen  tool_choice forcing for a protocol whose reply opens its own thinking blocks (Scheduler.think_open:
           Inkling, Mistral 5): a reply that answers without a block starts with the call's opening — its first token
           replaced, the rest injected (two-token opening) or nothing more (one token), plain and draft rounds (the
           engine's spec_last / step(INJECT)); the same requests without forcing are the model's own replies
  header   a protocol whose blocks open with a header of several tokens (Scheduler.think_open a token sequence: Muse
           Glimmer's `<|start|>assistant to=self<|message|>`; a planning model that follows what the server forces):
           the thinking budget's end inside the body, never inside a header (budget 0: the answer header at once; 1: an
           empty reasoning message), a reopened reasoning header → the answer's (think_answer), to=self as body text
           kept, a header written inside an unclosed body ends the thinking, the loop guard; tool_choice forcing —
           named after the reasoning or where the reply's header leaves the thinking one (its reasoning header too,
           budget 0), required among two openings (the model's own pick, the first for a token neither takes),
           thinking off (the opening ended the prompt), one call ending at the call message's end; plain and draft
           rounds the same replies; the HTTP front: the forced opening in place of the off form (Rendered.off), the
           openings' common tokens and rests (force_ids with tools=), one call, a stream
  grammar  P808 tool_grammar (a stand-in matcher): tool_choice forcing with the call's grammar — thinking off (the
           forced opening ends the prompt) and on (after </think>), plain and draft rounds: the reply is exactly the
           grammar's call, each constrained token drawn under its mask (spec_mask right before the draw; a round one
           mask a verify row: constrained rounds verify drafts), no copy round while constrained, a request beside it
           keeps the tokens it has alone; no mask left pending;
           tool_choice auto: a call the model opens itself — the round stops at the opening, the call's rest is the
           grammar's, then free text and draft rounds again; a call_trigger arm (outside_thinking) drawn inside the
           thinking arms nothing, after </think> it does
  drain    drain(): a running and a waiting request are cut at the deadline, run() returns
  world3   world 3 through link.hello / Mirror / replay over socketpairs: every worker's engine calls = rank 0's
           mirrored ones, the reads rank 0 makes alone are peeks only; mem_free has 3 values
  world4   the same with 4 ranks (a ring's world), the workers reading through link.SpinReader (server.link_spin_ms)
  linkdrop link.SpinReader: calls in order through the spin and the blocking read; a clean close is no drop (also while
           the engine thread is inside its call), a link dropped inside a call or between calls leaves
  world1   one rank (cluster.world 1, server/main.py's rank-0 path with no workers): link.hello / Mirror over no
           connections, the same scheduler rounds (copy, checkpoint restore); mem_free has 1 value
  media    a model's media hooks (a stand-in server/media.py): place for every placement (its plan, or None — the slot's
           media state cleared), feed before each chunk of a prompt with media (its slot), idle once a loop pass (work
           left keeps the loop from waiting); a second picture behind the same tokens is not reused past its first row;
           the drafter rounds by (sequences, depth) and the checkpoints saved over (kstats, ck_evicted) counted
  mfree    the frame's media memory: an item's payload let go after the chunk with its last row (never before a feed
           that reads it), its digest kept — the same picture again is reused past its rows; a request over
           server.max_media_tokens gets a 400 from the HTTP front
  pred     decode.prediction (OpenAI's predicted outputs as a copy source): a right, a partial (then wrong), a
           two-part, a wrong and no prediction — greedy and seeded tokens = without the field; the right one's tokens
           come out of copy rounds from it, a wrong one gives none; a request without one makes the engine calls of
           before (prediction on or off); the field is no prompt text (two turns: the same reuse and tokens with and
           without it); in shared rounds too (decode.copy_shared); the HTTP front: the field's shapes (text, parts →
           −1 apart, another shape / oversize / setting off → none), cut at prediction_max, never a 400
  rfbg     response_format beside tools (OpenAI's: auto → a call block or the schema's answer — grammar.Either with
           P808, the schema's answer without; required / named → the forced call, the schema not applied), with
           thinking the thinking free and the grammar from its end (think_open too), /v1/responses text.format + tools;
           background: true (queued → GET polls to the reply without it; cancel → cancelled; its 400s / 404),
           truncation auto a 400
  toolstream  tool calls streamed live (Mia's 0048, proto/stream.LiveCalls) through the HTTP front: chat and
           /v1/responses (a function and a custom tool) — the pieces joined = the whole reply's arguments byte for
           byte, a long call (over 1,000 pieces), one call / tool_choice none as before, a call cut by max_tokens left
           open (finish length; its Responses item incomplete); per engine its parser's chat_check stream part when
           PLUS_TOOLSTREAM_MODELS names the tokenizer folders (folder=dir,…)
  sse      the HTTP side (server/app.py through stand-ins for fastapi and the chat module, draft rounds): a reply that
           opens with two tokens the parser hides — with max_tokens 1 the stream still shows its first token (the role
           chunk comes with it, not before the prefill; vLLM's), usage counts every generated token (vLLM's)
  lp       /v1/completions prompt log-probabilities through the HTTP front (the engine's optional prompt_lp): vLLM's
           two forms (echo + logprobs, prompt_logprobs) — shape and values over a prompt of several chunks, read from 0,
           each prompt step marked by the optional prompt_lp_next before it; a request that does not ask answers as
           before and makes neither call; an engine without the call, a
           stream, max_tokens > 1 with echo, logprobs alone and the chat endpoint keep the 400; cache_salt (another
           salt reads from 0, the same one reuses) and ignore_eos (the reply goes on past an end token); plain decoding
           and draft rounds
  api      vLLM's fields beyond sampling (plain and draft rounds; the scheduler and the HTTP front): stop_token_ids ends
           the reply at the token; min_tokens bans the end tokens and stop_token_ids under masks until the reply has that
           many (the tokens before = the plain reply's, no copy round meanwhile, no mask left pending); logit_bias set
           before the slot's first draw and cleared after; the reply's log-probabilities from each draw's record (the
           forced opening None, a forced </think> the drawn token's) as chat logprobs (+ top_logprobs) and completions
           logprobs (no echo; echo with max_tokens > 1), streamed = whole; response_format through a stand-in guide (with
           thinking: after </think>); an engine without the calls keeps the 400s; plain requests make none of the calls
  reclaim  memory below the floor: the engine's mem_reclaim is called (once when the watch turns low, again while a
           request waits) and the waiting request is placed when it brings the memory back (no 503); a [mem] line
  idlerecl server.memory_idle_reclaim_s: after an idle spell the engine's mem_reclaim once ([mem] reclaim · idle),
           not while a reply runs, again after the next one; 0 (default): never above the floor; no call: nothing
  idlepoll kvguard IDLE_POLL_S: idle above the floors no memory read; a request's first pass reads at once
  hard     server.memory_hard_floor_gib: below the floor but above the hard floor a new request waits (as before); below
           the hard floor the waiting one and new ones end at once with 503 (no memory_wait_seconds; the HTTP front's
           503 names the hard floor), the running reply goes on; [mem] lines both ways, /health's hard_floor_gib,
           /metrics mem_hard_low; above it again requests are placed; a hard floor at or above the floor is refused
  mem503   memory below the floor that does not come back: a waiting request ends after server.memory_wait_seconds
           with HTTP 503 + Retry-After (a stream: an error event), naming the node's MemAvailable and the floor; the
           request already running goes on
  norecl   an engine without mem_reclaim: the same wait, then 503; placed again once the memory is back
  ckroom   P146 in a pool full of idle slots' caches and checkpoints (Ergo's sizes, checkpoints growing with their
           position up to rings' size, 8 slots): a prompt-end checkpoint makes room as a request does — a long prompt
           sent twice and every warm request of a cold / warm series 8K … 256K reuse len − 1, the same tokens; chunk-end
           checkpoints thinned
  stagger4 server.prefill_shortest: four 4-chunk prompts arriving a chunk apart — the first one's first token as if
           alone (≤ 1.1 ×, a virtual clock), none passed over more than the cap; taking turns (off) it is not; the
           same tokens
  sharedprefix  P146: a new session sharing an idle session's system prompt takes its checkpoint over into another free
           slot (ckpt_share from an idle slot) — the idle session's next turn continues its whole history; one slot:
           restored in place as before; the same tokens
  pool8    server.pool_full preempt: 8 replies outgrowing a small pool pause, the newest is preempted and read again —
           none cut, every reply = alone (greedy, seeded, penalised; plain and draft rounds), no deadlock; "end" cuts
  drounds  server.decode_chunk + decode_rounds: a long prompt arriving while a reply decodes is read in pieces of
           decode_chunk rows with exactly K decode rounds between two of its calls (K 1 and 3, plain and draft rounds);
           the same tokens either way
  idlefloor server.prefill_gather_idle_ms: idle, three requests submitted 40 ms apart with no arrival pending — one
           fill + one LAST step of all three, on its own (no window) and beside a window; without it the first prompt
           alone; the same tokens; a lone request waits the floor, none while a reply decodes
  more     *opt* fill_more (an engine that leaves a fill's deep work to its slot's next prompt step, DeepSeek-V4.1
           P4630): a 16-chunk cold read, its next turn and an edited prompt — fills marked only at chunk ends whose
           checkpoints P146's thinning drops, each followed by ≥ R rows; checkpoints kept, reuse and tokens = without
           it; decode_chunk pieces raised to R after a mark; a request cancelled after a mark leaves its slot at its
           newest checkpoint (the resent prompt: the same tokens); prefill_pack reads an open slot's next piece alone
  disk     [prefix] on the fake's files (two ranks' parts): conversations taking turns in one slot — each saved before
           its slot goes to the next, a next turn restored from disk with a cold read's tokens; one rank's damaged part →
           every rank reads from 0 (the point deleted); kept across a restart, gone under another version key; the cap;
           no disk room → off; resident_gib 0; a prefill faster than the read; a save stopped when its slot is needed
  dsv      DeepSeek-V4.1's prompt settings together (CKPT_ALIGN 2, fill_more, checkpoint_inside + checkpoint_last,
           decode_chunk): a cold prompt whose last piece holds the planned point read as one fill_ckpt + its 2 last rows,
           a short even-length prompt as one LAST step + ckpt_save_at at len − 2, a prompt beside a decoding reply whose
           piece before the planned point ends R before it (marked) and whose next piece is one fill_ckpt — the same
           tokens, drafts and checkpoints as all off; with the engine's last_ckpt each fill_ckpt + 2-row step is one
           last_ckpt + ckpt_save_at at len − 2
  tail     Mistral 5 Flash's prompt settings (CKPT_ALIGN 64, chunk 8,192, checkpoint_inside) with the engine's last_ckpts
           and CHUNK_LAST 64: a lone cold prompt's last piece one LAST step saving its planned points and the prompt-end
           point inside it (8,192 + 31 rows: one step) — the same tokens, drafts and checkpoints as the fill + tail step
  engines  the served concurrency settings in the engines' serve.model.toml (the plus tree: GLM-5.3-Flash, ERNIE-5.5-Flash,
           Qwen3.8-Flash-Next, Ergo; an exported engine: its own if it is one of them): decode_chunk 4096 / decode_rounds
           1, prefill_shortest on, the idle floor 40 ms where prompts pack
  resp     /v1/responses through the HTTP front (server/responses.py): a Responses request and the chat request it
           stands for make the same engine calls and the same request (text, every effort, a history of every item
           kind, tool_choice required / named / parallel false, the chat extras); output items and stream events
           (order, sequence numbers); store, GET, previous_response_id (a tool result, a chain of three), another
           caller's id 404; store false, a record past the store; incomplete; the refused fields; an engine error
           (503 / error + response.failed); a client that leaves (cancelled)
  msgs     /v1/messages through the HTTP front (server/messages.py, Anthropic's Messages API): a Messages request and the
           chat request it stands for make the same engine calls (sampling, efforts, thinking types + budget,
           tool_choice, stop_sequences, format, a Claude Code history); blocks, stop reasons, usage, the stream (order,
           indexes, signature_delta, ping, live calls), count_tokens, /v1/models fields, the 400s / 503 in Anthropic's
           shape ("prompt is too long"), a client that leaves; the Front's x-api-key and its 401 / 503 shapes
  front    the [req] line names the time before the queue (handler start → queued) when it is long (FRONT_NOTE_S): a
           client's slow body upload and a slow prompt build each show with their part; a quick request has no note
           (release #24: a continued 130K-token prompt 10.7 s at the client, 0.15 s in the [req] line — no mark of where)
Every scene also checks the fake engine's contract (positions, kinds, caps, pool books) and kvguard's throws == 0."""
import contextlib
import os
import random
import socket
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "engine", "tests"), os.path.join(ROOT, "tools")]
if not os.path.exists(os.path.join(ROOT, "plus.toml")):  # the plus tree's common/ (no engine names): a stand-in
    names = types.ModuleType("names")
    names.SHORT = names.STEM = names.PROJECT = "fake"
    names.METRIC, names.ENV = "fake_", "FAKE"
    names.env = lambda k: f"FAKE_{k}"
    sys.modules["names"] = names
sys.modules["media"] = None  # (a model's server/media.py needs numpy / its tower: the fake engine has no media)
import qlog  # noqa: E402

VERBOSE = "-v" in sys.argv
LINES = []


def _out(tag, msg, color=""):
    LINES.append(f"[{tag}] {msg}")
    if VERBOSE:
        sys.stdout.write(f"    [{tag}] {msg}\n")


qlog._out = _out

import fake_engine  # noqa: E402
import iface  # noqa: E402
import link  # noqa: E402
import settings  # noqa: E402

settings.patch_names = lambda root=None: dict(fake_engine.PATCHES)  # (the fake's patches.def)
from fake_engine import FakeEngine  # noqa: E402
from kvguard import KvGuard  # noqa: E402
from scheduler import MIN_PIECE, Req, Scheduler  # noqa: E402

EOS, THINK_END, MSG = 2, 3, 7  # ids < fake_engine.SPECIAL: never drawn by the model's hash
THINK = 4                      # a thinking block's opener (Scheduler.think_open — forcedopen scene)
CALL = [5, 6]                  # a tool call's opening tokens (tool_choice forcing)
CALL_END = 9                   # a tool call's end token (P808 scene)
WAIT_S = 20.0


def text(n, seed):
    rg = random.Random(seed)
    return [rg.randrange(fake_engine.SPECIAL, fake_engine.VOCAB) for _ in range(n)]


def chat(n, seed, msgs=3):
    """n tokens of a chat: messages opened by MSG"""
    out, k = [], max(1, n // msgs)
    for i in range(msgs):
        out += [MSG] + text(k - 1, seed * 100 + i)
    return out[:n]


class Client:
    def __init__(self, prompt, max_tokens, temp=0.0, seed=0, **attrs):
        self.out, self.fin, self.ev, self.t_fin, self.th = [], None, threading.Event(), None, None
        self.r = Req(list(prompt), max_tokens, temp, 0, 1.0, seed, self.push)
        for k, v in attrs.items():
            setattr(self.r, k, v)

    def push(self, toks, fin):
        self.out += toks
        if fin:
            self.fin, self.t_fin = fin, time.time()
            self.ev.set()

    def wait(self, s=WAIT_S):
        t0 = time.time()
        while not self.ev.wait(0.02):
            if self.th is not None and not self.th.is_alive() and not self.ev.is_set():
                raise AssertionError(f"request #{self.r.id}: the scheduler thread died (traceback above)")
            if time.time() - t0 > s:
                raise AssertionError(f"request #{self.r.id} not finished after {s:.0f} s (state {self.r.state}, "
                                     f"{len(self.out)} tokens) — deadlock?")
        return self


class Run:
    """one engine (or rank 0 of a mirrored world) + KvGuard + Scheduler running on its own thread"""

    def __init__(self, slots=2, ctx=8192, chunk=256, block=0, copy=False, pool_gib=1.0, checkpoints=16, every=1024,
                 reserve=512, floor=4.0, decode_chunk=0, eng=None, mirror=None, world=2, poll_s=0.05, wait_s=30.0,
                 align=1, big=0, copy_shared=False, pack=False, inside=False, mtp=False, gather=0, gather_idle=0,
                 drounds=1, pred=0, hard=0.0, think_open=None, think_other=(), idle=0.0, think_answer=None,
                 vocab=fake_engine.VOCAB, disk=None, resend=False, first=False, last=0, media_rows=0, cont=1):
        self.eng = eng or FakeEngine("rank0", mtp=mtp)
        if self.eng.cfg is None:
            logit = max(slots * (block + 1), 64 if copy else 0)
            self.eng.init(iface.cfg("/models/fake", "/work/table.tsv", 0, world, "10.0.0.1", 29000, slots, ctx,
                                    max(chunk + last, logit), logit, True, {"kind": "fake", "n": block} if block else None))
        m = mirror or self.eng
        if block:
            m.draft_init("fake", {})
        m.kv_pool_init(1.0, float(pool_gib), True)
        self.kv = KvGuard(self.eng, ctx, reserve, floor, world, wait_s=wait_s, hard_gib=hard, idle_s=idle)
        self.kv.poll_s = self.kv.idle_poll_s = poll_s  # (the idle reads as often: scene_idlepoll sets its own)
        self.s = Scheduler(m, [EOS], slots, ctx, chunk, think_end=THINK_END, loop_guard=True, block=block, kv=self.kv,
                           checkpoints=checkpoints, checkpoint_every=every, copy=copy, copy_rows=64, copy_match=8,
                           decode_chunk=decode_chunk, msg_start=(MSG,), ckpt_align=align, chunk_big=big,
                           copy_shared=self.eng.cfg["logit_rows"] if copy_shared else 0, pack=pack,
                           ck_inside=inside, gather_ms=gather, gather_idle_ms=gather_idle, decode_rounds=drounds,
                           prediction=pred, think_open=think_open, think_other=think_other, think_answer=think_answer,
                           vocab=vocab, ck_resend=resend, first_first=first, chunk_last=last,
                           media_rows=media_rows, cont_align=cont)
        self.disk_ok = None
        if disk is not None:  # [prefix]: {root, vkey, gib, resident, tps} — main.py's start, on the fake's files
            import diskcache
            self.disk_ok = m.disk_init(disk["root"], disk["vkey"].hex(), disk.get("gib", 64.0) + diskcache.FREE_MARGIN_GIB,
                                       diskcache.SEGMENT)
            if self.disk_ok[0]:
                self.s.disk = diskcache.DiskCache(m, self.eng, disk["root"], disk["vkey"], world, False,
                                                  disk.get("gib", 64.0), disk.get("resident", -1.0), disk.get("tps", 0.0))
        self.t = threading.Thread(target=self.s.run, daemon=True, name="sched")
        self.t.start()

    def ask(self, prompt, max_tokens, **kw):
        c = Client(prompt, max_tokens, **kw)
        c.th = self.t
        self.s.submit(c.r)
        return c

    def stop(self, after=5.0):
        self.s.drain(time.time() + after)
        self.t.join(after + 5.0)
        if self.t.is_alive():
            raise AssertionError("the scheduler did not return after drain()")
        if self.eng.contract:
            raise AssertionError(f"engine contract: {self.eng.contract[:3]}")
        if self.kv.throws:
            raise AssertionError(f"the engine threw KV pool full {self.kv.throws}× (kvguard's books were wrong)")
        self.eng.books()

    def calls(self, name):
        return [a for n, a in self.eng.log if n == name]


def diff(x, y):
    """the first index where two token lists differ"""
    return next((j for j, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---- scenes ----------------------------------------------------------------------------------------------------------
def scene_same():
    """greedy / seeded tokens: plain = draft rounds = draft + copy rounds (= with copies in shared rounds)"""
    X = text(300, 1)
    P1 = X + X[:40]          # repeats its own text: the model copies on (P168 finds it)
    P2 = chat(500, 2)        # no repeats: hash tokens
    want = {}
    for mode, kw in (("plain", {}), ("draft", {"block": 4}), ("copy", {"block": 4, "copy": True}),
                     ("copy_shared", {"block": 4, "copy": True, "copy_shared": True})):
        R = Run(**kw)
        cs = [R.ask(P1, 200), R.ask(P2, 150), R.ask(P2, 120, temp=0.8, seed=11)]
        got = [c.wait().out for c in cs]
        R.stop()
        for i, c in enumerate(cs):
            check(c.fin == "length", f"{mode}: request {i} ended {c.fin}")
        if mode == "copy":
            check(R.calls("spec_copy"), "copy: no spec_copy round ran")
        if mode == "copy_shared":  # (decode.copy_shared: the copy prompt copies while the others decode beside it)
            check(any(any(c) for _, _, _, c in R.calls("spec_round_copy")), "copy_shared: no shared copy round ran")
        if mode != "plain":
            st = R.eng.stats
            check(R.calls("spec_round") and 0 < st["accepted"] < st["verified"],
                  f"{mode}: spec rounds {len(R.calls('spec_round'))}, accepted {st['accepted']} of {st['verified']}")
        if "plain" in want:
            for i in range(3):
                check(got[i] == want["plain"][i], f"{mode}: request {i} tokens differ from plain decoding at "
                      f"{diff(got[i], want['plain'][i])}")
        want[mode] = got
    check(want["plain"][0][:50] == (X[40:] + X)[:50], "the copy prompt was not continued by copying")


def scene_copyjoin():
    """a request placed right after a copy round that went on (its drafts left for the next round): the engine's kept
    rows are one set (spec_begin's drafts or a round of other slots replace them — the fake's vkept), so the left
    drafts are made first; the replies equal reading one at a time. (PR #4's scene on Mistral 5 Flash's repo, by
    magnetism87: the second request submitted from the first fully taken spec_copy)"""
    X = text(400, 1)
    want = None
    for slots, first in ((1, False), (2, False), (2, True)):
        joined = []

        class Arrival(FakeEngine):
            def spec_copy(self, slot, copy, cap, follow, draft_next):
                out = super().spec_copy(slot, copy, cap, follow, draft_next)
                if not joined and follow >= 0 and len(out) == len(copy) + 1 and out[-1] == follow:
                    joined.append(R.ask(chat(69, 2), 23))
                return out

        R = Run(slots=slots, block=4, copy=True, first=first, eng=Arrival("rank0", mtp=True))
        a = R.ask(X + X[:40], 230).wait()
        for c in joined:
            c.wait()
        R.stop()
        check(joined and a.fin == joined[0].fin == "length", f"slots {slots}: both requests must finish")
        got = (a.out, joined[0].out)
        if want is None:
            want = got
            continue
        check(any(len(ids) == 2 for ids, _, _ in R.calls("spec_round")), f"slots {slots}: the requests did not overlap")
        check(got == want, f"slots {slots}, first_round_first {first}: tokens differ from one at a time")


def scene_b1():
    """a long session's own checkpoints fill the pool: every turn is placed and continues"""
    R = Run(slots=2, chunk=64, every=64, checkpoints=64, pool_gib=0.25, reserve=64)  # 128 chunks = 2,048 tokens
    P = chat(300, 3)
    hist = []
    for turn in range(8):
        sent = P
        c = R.ask(P, 40).wait()
        check(c.fin == "length", f"turn {turn}: {c.fin}")
        if turn:
            check(c.r.reuse == "continued" and c.r.cached == len(hist),
                  f"turn {turn}: reuse {c.r.reuse} {c.r.cached} (history {len(hist)})")
        hist = P + c.out[:-1]
        P = P + c.out + chat(150, 10 + turn, 1)
        if len(P) + 64 > R.kv.max_tokens():
            break
    R.eng.books()
    saves = R.calls("ckpt_save")
    over = len(saves) - len({k for _, k in saves})  # saved over an older one (LRU) …
    drops = len(R.calls("ckpt_drop"))               # … or dropped for room
    check(len(saves) >= 16 and over + drops > 0,
          f"the checkpoints never filled the pool: {len(saves)} saves, {over} over older ones, {drops} drops")
    # an edited last message: back to a checkpoint below it
    E = sent[:len(sent) - 120] + chat(100, 99, 1)
    c = R.ask(E, 20).wait()
    check(c.fin == "length" and c.r.reuse == "via checkpoint", f"edited turn: {c.fin} {c.r.reuse} {c.r.cached}")
    R.stop()


def scene_b2():
    """restore / share answering −1: placed again, read from 0, the same tokens"""
    R = Run(slots=2, chunk=128, every=4096, checkpoints=8)
    P = chat(700, 4)
    a = R.ask(P, 30).wait()
    R.eng.restore_fail = 1
    b = R.ask(P, 30).wait()  # the same prompt: restore at len − 1 → −1 → from 0
    check(b.fin == "length" and b.out == a.out, f"restore −1: {b.fin}, tokens equal {b.out == a.out}")
    check(b.r.cached == 0, f"restore −1: reused {b.r.cached} ({b.r.reuse})")
    check(any(n == "ckpt_restore" for n, _ in R.eng.log), "no ckpt_restore was tried")
    c = R.ask(P, 30).wait()  # now it restores
    check(c.r.reuse == "via checkpoint" and c.out == a.out, f"restore: {c.r.reuse} {c.r.cached}")
    # share: a busy slot holds the checkpoint (a long reply), the same prompt again → ckpt_share −1 → from 0
    Q = chat(900, 5)
    long = R.ask(Q, 3000)
    t0 = time.time()
    while len(long.out) < 5 and time.time() - t0 < WAIT_S:
        time.sleep(0.005)
    R.eng.restore_fail = 1
    d = R.ask(Q, 20).wait()
    long.r.cancelled = True
    long.wait()
    check(any(n == "ckpt_share" for n, _ in R.eng.log), "no ckpt_share was tried (the busy slot's checkpoint)")
    check(d.fin == "length" and d.r.cached == 0, f"share −1: {d.fin} {d.r.reuse} {d.r.cached}")
    check(d.out == long.out[:20], "share −1: tokens differ from the same prompt's")
    R.stop()


def scene_e2():
    """a pool smaller than the context"""
    R = Run(slots=2, ctx=8192, chunk=256, pool_gib=0.125, reserve=128)  # 64 chunks = 1,024 tokens
    cap = R.kv.max_tokens()
    check(cap < 8192, f"max_tokens {cap}")
    a = R.ask(chat(700, 6), 4000).wait()
    check(a.fin == "length" and 0 < len(a.out) < 4000, f"outgrowing reply: {a.fin} after {len(a.out)}")
    b = R.ask(chat(cap + 10, 7), 10).wait()
    check(b.fin == "error" and b.r.error, f"a prompt over the pool: {b.fin}")
    c, d = R.ask(chat(400, 8), 4000), R.ask(chat(400, 9), 4000)
    c.wait(), d.wait()
    check(c.fin == "length" and d.fin == "length", f"two growing replies: {c.fin} {d.fin}")
    check(R.kv.full_ends >= 2, f"full ends {R.kv.full_ends}")
    e = R.ask(chat(300, 10), 50).wait()  # the pool is usable again
    check(e.fin == "length" and len(e.out) == 50, f"after: {e.fin} {len(e.out)}")
    R.stop()


def scene_place():
    """the waiting request takes the freed slot at once; free memory below the floor holds requests back"""
    R = Run(slots=1, poll_s=0.1)
    a, b = R.ask(chat(400, 11), 60), R.ask(chat(400, 12), 20)
    a.wait(), b.wait()
    gap = b.r.t_place - a.t_fin
    check(gap < 0.2, f"placed {gap:.3f} s after the slot freed (PLACE_RETRY_S {0.05})")
    R.eng.mem = 1.0  # below the floor (4 GiB)
    time.sleep(0.3)
    c = R.ask(chat(300, 13), 10)
    time.sleep(0.4)
    check(c.r.state == "wait" and not c.out, f"low memory: state {c.r.state}")
    R.eng.mem = 100.0
    c.wait()
    check(c.fin == "length", f"after the memory came back: {c.fin}")
    check(len(R.kv.free_gib) == 2, f"mem_free values {R.kv.free_gib}")
    R.stop()


def scene_forced():
    """thinking budget / loop guard / tool_choice forcing"""
    loops = {}
    for block, copy in ((0, False), (4, False), (4, True)):
        R = Run(block=block, copy=copy)
        # (budget n: n − 1 thinking tokens, then </think> in place of the n-th)
        a = R.ask(chat(300, 14), 30, thinking=True, budget=7).wait()
        check(a.out[6] == THINK_END and THINK_END not in a.out[:6] and len(a.out) == 30,
              f"block {block}: budget → {a.out[:10]}")
        check(a.r.forced == "budget", f"block {block}: forced {a.r.forced}")
        b = R.ask(chat(300, 15), 30, thinking=True, budget=5, force=list(CALL)).wait()
        check(b.out[4] == THINK_END and b.out[5:7] == CALL, f"block {block}: tool forcing → {b.out[:9]}")
        loop = [MSG] + text(5, 16) * 80  # the model repeats a 5-token pattern: the guard closes the thinking
        c = R.ask(loop, 400, thinking=True).wait()
        check(c.r.forced == "loop" and THINK_END in c.out, f"block {block}: loop guard → forced {c.r.forced}")
        # the same loops alone in plain, draft and draft + copy rounds (P168: the repetition comes out of copy rounds,
        # their caps at the guard's first possible token): </think> in place of the 256th thinking token each time,
        # the same reply — a one-token loop too (a word repeated)
        d = R.ask([MSG] + text(40, 17) + [text(1, 18)[0]] * 8, 400, thinking=True).wait()
        for name, x in (("5-token", c), ("one-token", d)):
            check(x.r.forced == "loop" and x.out.index(THINK_END) == 255 and x.r.n_think == 256,
                  f"block {block} copy {copy}: {name} loop → forced {x.r.forced}, </think> at "
                  f"{x.out.index(THINK_END) if THINK_END in x.out else None}, {x.r.n_think} thinking tokens")
            check(not copy or x.r.cpn[3] >= 200, f"{name} loop: copy rounds gave {x.r.cpn[3]} tokens ({x.r.cpn})")
            want = loops.setdefault(name, x.out)
            check(x.out == want, f"block {block} copy {copy}: {name} loop's reply differs at {diff(x.out, want)}")
        if block:
            check(R.calls("spec_last"), "draft rounds: no spec_last after a forced </think>")
            check(R.calls("step") and any(a[0] == iface.INJECT for a in R.calls("step")), "no step(INJECT)")
        else:
            check(any(a[0] == iface.INJECT for a in R.calls("fill")), "plain: no fill(INJECT)")
        R.stop()


class FakeGM:
    """a stand-in for grammar.Matcher (P808): the call must be exactly seq (its forced opening first — taken at once, as
    the app does), then `end`; the mask allows the next one only; rows(drafts) as Matcher.rows"""

    def __init__(self, seq, end, force):
        self.seq, self.end, self.i, self.done = list(seq), end, 0, False
        check(self.accept(force), "FakeGM: the forced opening does not fit")

    def _mask(self, i):
        t = self.seq[i] if i < len(self.seq) else self.end
        w = bytearray(fake_engine.RW)
        w[t >> 3] |= 1 << (t & 7)  # (little-endian words: bit t & 31 of word t >> 5 = bit t & 7 of byte t >> 3)
        return bytes(w)

    def mask(self):
        return self._mask(self.i)

    def rows(self, drafts):
        out, i = [self._mask(self.i)], self.i
        for d in drafts:
            if self.done or d != (self.seq[i] if i < len(self.seq) else self.end) or i == len(self.seq):
                break  # (refused, or the end taken: nothing constrained after it)
            i += 1
            out.append(self._mask(i))
        return out

    def accept(self, toks):
        for t in toks:
            if self.done:
                return False
            if self.i < len(self.seq) and t == self.seq[self.i]:
                self.i += 1
            elif self.i == len(self.seq) and t == self.end:
                self.done = True
            else:
                return False
        return True


def scene_forcedopen():
    """tool_choice forcing with think_open (a reply opens its own thinking blocks): an answer without a block starts
    with the forced opening"""
    for block in (0, 4):
        R = Run(block=block, think_open=THINK, think_other=(CALL[0],))
        a = R.ask(chat(300, 21), 30, thinking=True).wait()
        b = R.ask(chat(300, 21), 30, thinking=True, force=list(CALL)).wait()
        c = R.ask(chat(300, 22), 30, thinking=True, force=CALL[:1]).wait()
        d = R.ask(chat(300, 22), 30, thinking=True).wait()
        check(a.out[0] not in (THINK, *CALL) and d.out[0] not in (THINK, *CALL),
              f"block {block}: unforced replies {a.out[:4]} / {d.out[:4]}")
        check(b.out[:2] == CALL and len(b.out) == 30 and not b.r.thinking and b.r.force is None,
              f"block {block}: two-token opening → {b.out[:6]}")
        check(c.out[0] == CALL[0] and c.out[1] != CALL[1] and len(c.out) == 30 and c.r.force is None,
              f"block {block}: one-token opening → {c.out[:6]}")
        if block:
            check(R.calls("spec_last"), "draft rounds: no spec_last after the replaced first token")
            check(any(x[0] == iface.INJECT for x in R.calls("step")), "draft rounds: no step(INJECT)")
        else:
            check(any(x[0] == iface.INJECT for x in R.calls("fill")), "plain: no fill(INJECT)")
        R.stop()


# ---- header mode (Scheduler.think_open a token sequence: Muse Glimmer's `<|start|>assistant to=self<|message|>`) ----
# message start, "assistant", " to", "=self", "=user", the header's end; GEN: before the prompt's last message start
S, AS, TO, SF, US, HM, GEN = 10, 11, 12, 13, 14, 15, 8
HDR, ANS = (S, AS, TO, SF, HM), (S, AS, TO, US, HM)  # the thinking header (think_open), the answer's (think_answer)
RCPT = {"self": [SF], "user": [US], "A": [21000, 21001], "B": [21002]}  # recipients' tokens (tools A, B)
BODY = {"A": [22000, 22001, 22002, 22003, 22004, 22005], "B": [22000, 22001, 22006, 22007, 22005]}  # call bodies
OPEN = {k: [S, AS, TO] + RCPT[k] + [HM] + BODY[k][:3] for k in ("A", "B")}  # a call's forced opening (whole message)
REASON = text(30, 301)[:12] + [TO, SF] + text(30, 302)[:16]  # (to=self as body text)
ANSWER = text(10, 303)[:4] + [TO, SF] + text(10, 304)[:4]
PLANS = {  # the plan's key (the prompt's token before GEN) → messages and bodies by recipient
    30001: {"msgs": ["self", "user"], "self": REASON, "user": ANSWER},
    30002: {"msgs": ["self", "self", "user"], "self": REASON, "user": ANSWER},
    30003: {"msgs": ["self", "user"], "self": REASON[:12] + [TO, US, HM], "user": ANSWER},  # an unclosed body's header
    30004: {"msgs": ["user"], "user": ANSWER},
    30005: {"msgs": ["self", "B"], "self": REASON},
    30006: {"msgs": ["self", "A", "B"], "self": REASON},
    30007: {"msgs": ["self", "user"], "self": text(5, 305) * 80, "user": ANSWER},  # a thinking loop
    30008: {"msgs": ["user", "B"], "user": ANSWER},
}


def hdr(rc, first=False):
    """a message's header as the planning model writes it"""
    return ([TO] if first else [S, AS, TO]) + RCPT[rc] + [HM]


class HdrEngine(FakeEngine):
    """the fake's model for a header protocol: the reply after the prompt's [GEN, S, AS] is the plan's messages — a
    header (the first one's message start is the prompt's), the body its header's recipient names (a tool: the call's
    body), then EOM, or EOS after an answer or the last one — and it goes on from whatever the server forced: a
    replaced header's recipient, a forced call opening (its body's start), a closed body"""

    def _next(self, s, extra, temp, seed):
        T = s.toks + list(extra)
        j = next((i for i in range(len(T) - 3, 0, -1) if T[i] == GEN and T[i + 1:i + 3] == [S, AS]), None)
        plan = PLANS.get(T[j - 1]) if j is not None else None
        if plan is None:
            return super()._next(s, extra, temp, seed)
        R, msgs = T[j + 3:], plan["msgs"]
        hm = [i for i, x in enumerate(R) if x == HM]
        eom = max((i for i, x in enumerate(R) if x == THINK_END), default=-1)
        if not hm or eom > hm[-1]:  # a header: message len(hm)
            i, cur = len(hm), R[eom + 1:]
            if i >= len(msgs):
                return EOS
            h = hdr(msgs[i], first=i == 0)
            return h[len(cur)] if cur == h[:len(cur)] and len(cur) < len(h) else HM
        i, at = len(hm) - 1, hm[-1]
        to = max(k for k in range(at) if R[k] == TO) if TO in R[:at] else at
        rc = next((k for k, v in RCPT.items() if v == R[to + 1:at]), None)
        body = BODY.get(rc) or plan.get(rc, [])
        b = R[at + 1:]
        if b == body[:len(b)] and len(b) < len(body):
            return body[len(b)]
        return EOS if rc == "user" or i >= len(msgs) - 1 else THINK_END


def scene_header():
    """header mode (Muse Glimmer: chat.think_open = the reasoning message's whole header): the budget's EOM inside the
    body, not inside the header (budget 0: the answer header at once; 1: an empty reasoning message), a reopened
    reasoning header → the answer's, to=self as body text untouched, a header written inside an unclosed body ends the
    thinking, the loop guard; tool_choice forcing — named after the reasoning / where the reply's header leaves the
    thinking one, required among two openings (the model's own choice, or the first one for a token no opening
    takes), thinking off (the opening ended the prompt), one call ending at the call message's EOM; plain and draft
    rounds the same reply; the HTTP front's forced opening in place of the off form, the openings' split, one call,
    a stream"""
    base = chat(120, 31)

    def P(plan, off=()):
        return base + [plan, GEN, S, AS] + list(off)
    R1 = hdr("self", True) + REASON + [THINK_END] + hdr("user") + ANSWER
    n0 = len(REASON)
    cases = [  # (name, plan, request attrs, the reply, n_think, forced, fin)
        ("plain", 30001, {}, R1, n0, None, "stop"),
        ("budget n + 1", 30001, {"budget": n0 + 1}, R1, n0, None, "stop"),
        ("budget 10", 30001, {"budget": 10}, hdr("self", True) + REASON[:9] + [THINK_END] + hdr("user") + ANSWER,
         10, "budget", "stop"),
        ("budget 10 reopen", 30002, {"budget": 10},
         hdr("self", True) + REASON[:9] + [THINK_END] + list(ANS) + ANSWER, 10, "budget", "stop"),
        ("budget 1", 30002, {"budget": 1}, hdr("self", True) + [THINK_END] + list(ANS) + ANSWER, 1, "budget", "stop"),
        ("budget 0", 30002, {"budget": 0}, list(ANS[2:]) + ANSWER, 0, "budget", "stop"),
        ("unclosed", 30003, {"budget": 12 + 2 + 3},
         hdr("self", True) + REASON[:12] + [TO, US, HM] + ANSWER, 14, None, "stop"),
        ("named A", 30001, {"force": OPEN["A"]},
         hdr("self", True) + REASON + [THINK_END] + OPEN["A"] + BODY["A"][3:], n0, None, "stop"),
        ("named A at once", 30004, {"force": OPEN["A"]}, [TO] + OPEN["A"][3:] + BODY["A"][3:], 0, None, "stop"),
        ("named A budget 0", 30001, {"force": OPEN["A"], "budget": 0},  # (its reasoning header → the call's)
         [TO] + OPEN["A"][3:] + BODY["A"][3:] + [THINK_END] + hdr("user") + ANSWER, 0, None, "stop"),
        ("required: B", 30005, {"force": [S, AS, TO], "fsel": [OPEN["A"][3:], OPEN["B"][3:]]},
         hdr("self", True) + REASON + [THINK_END] + OPEN["B"] + BODY["B"][3:], n0, None, "stop"),
        ("required: none → A", 30001, {"force": [S, AS, TO], "fsel": [OPEN["A"][3:], OPEN["B"][3:]]},
         hdr("self", True) + REASON + [THINK_END] + OPEN["A"] + BODY["A"][3:], n0, None, "stop"),
        ("two calls", 30006, {"force": OPEN["A"]}, hdr("self", True) + REASON + [THINK_END] + OPEN["A"] + BODY["A"][3:]
         + [THINK_END] + hdr("B") + BODY["B"], n0, None, "stop"),
        ("one call", 30006, {"force": OPEN["A"], "one_call": True},
         hdr("self", True) + REASON + [THINK_END] + OPEN["A"] + BODY["A"][3:] + [THINK_END], n0, None, "stop"),
    ]
    off = [  # thinking off: the forced opening ended the prompt (prefix_out)
        ("off required", 30004, [TO], {"fsel": [OPEN["A"][3:], OPEN["B"][3:]]}, [TO] + OPEN["A"][3:] + BODY["A"][3:]),
        ("off required one call", 30008, [TO], {"fsel": [OPEN["A"][3:], OPEN["B"][3:]], "one_call": True},
         [TO] + OPEN["A"][3:] + BODY["A"][3:] + [THINK_END]),
        ("off named one call", 30008, OPEN["A"][2:], {"one_call": True}, OPEN["A"][2:] + BODY["A"][3:] + [THINK_END]),
    ]
    got = {}
    for block in (0, 4):
        R = Run(block=block, think_open=HDR, think_answer=ANS, eng=HdrEngine("rank0"))
        for name, plan, kw, want, nt, forced, fin in cases:
            c = R.ask(P(plan), 200, thinking=True, **kw).wait()
            check(c.out == want and c.fin == fin, f"block {block} {name}: reply differs at {diff(c.out, want)}: "
                                                  f"{c.out[max(0, diff(c.out, want) - 3):][:8]} (want "
                                                  f"{want[max(0, diff(c.out, want) - 3):][:8]}) · fin {c.fin}")
            check(c.r.n_think == nt and c.r.forced == forced, f"block {block} {name}: n_think {c.r.n_think} (want "
                                                              f"{nt}) · forced {c.r.forced} (want {forced})")
            got.setdefault(name, c.out)
        for name, plan, pre, kw, want in off:
            c = R.ask(P(plan, pre), 200, prefix_out=list(pre), **kw).wait()
            check(c.out == want and c.fin == "stop", f"block {block} {name}: reply differs at {diff(c.out, want)}: "
                                                     f"{c.out[:10]} (want {want[:10]}) · fin {c.fin}")
        c = R.ask(P(30007), 400, thinking=True).wait()  # the loop guard: EOM in place of the 256th thinking token
        check(c.r.forced == "loop" and c.out.index(THINK_END) == 3 + 255 and c.r.n_think == 256 and
              c.out[3 + 256:3 + 256 + 5] == hdr("user"), f"block {block} loop: forced {c.r.forced}, n_think "
                                                         f"{c.r.n_think}, {c.out[3 + 250:3 + 266]}")
        if block:
            check(R.calls("spec_last"), "draft rounds: no spec_last after a replaced token")
            check(any(x[0] == iface.INJECT for x in R.calls("step")), "draft rounds: no step(INJECT)")
        else:
            check(any(x[0] == iface.INJECT for x in R.calls("fill")), "plain: no fill(INJECT)")
        R.stop()

    # the HTTP front: a forced opening in place of the off form (Rendered.off), openings to choose from (force_ids with
    # tools=), one call, a stream
    import asyncio
    import json

    class Parser:  # every token as content "id "
        def __init__(self, *a, **kw):
            pass

        def feed(self, toks, final=False):
            return [("content", f"{t} ") for t in toks]

    class Chat:
        defaults, call_end = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}, None

        def template_kwargs(self, b):
            return {}

        def render(self, msgs, tl, thinking, level, kw):
            return types.SimpleNamespace(reasoning=thinking, media=(), tail=0, off=0 if thinking else 3,
                                         plan=msgs[0]["content"])

        def encode_chat(self, rd):
            return P(rd.plan, () if rd.reasoning else (TO, US, HM))

        def force_ids(self, named=None, tools=None):
            return OPEN[named] if named else [OPEN[t["function"]["name"]] for t in tools]

    tools = [{"type": "function", "function": {"name": k}} for k in ("A", "B")]
    with _app(Parser) as A:
        A.thinking_mode = lambda b: (b["think"], None)
        A.normalize_tools = lambda t: t
        R = Run(block=4, think_open=HDR, think_answer=ANS, eng=HdrEngine("rank0"))
        reqs, submit = [], R.s.submit
        R.s.submit = lambda r: (reqs.append((r, r.force, r.prefix_out, r.fsel)), submit(r))[1]  # (as submitted)
        app = A.build(Chat(), R.s, "fake/model", 8192)

        async def ask(plan, think, tc, stream=False, **kw):
            b = {"messages": [{"role": "user", "content": plan}], "tools": tools, "tool_choice": tc, "think": think,
                 "max_tokens": 200, "temperature": 0, "seed": 1, "stream": stream, **kw}
            resp = await app.routes["/v1/chat/completions"](_HttpReq(b))
            if not isinstance(resp, dict) and not stream:
                raise AssertionError(f"HTTP {resp.status_code}: {resp.body}")
            if not stream:
                return resp["choices"][0]["message"]["content"], resp["choices"][0]["finish_reason"]
            txt, fin = "", None
            async for line in resp.body:
                if line.startswith("data: {"):
                    for ch in json.loads(line[6:])["choices"]:
                        txt += ch["delta"].get("content") or ""
                        fin = ch["finish_reason"] or fin
            return txt, fin

        async def main():
            return [await ask(30008, False, {"type": "function", "function": {"name": "A"}}),
                    await ask(30004, False, "required", stream=True),
                    await ask(30005, True, "required")]
        res = asyncio.run(main())
        R.stop()
    toks = [[int(x) for x in t.split()] for t, _ in res]
    alts = [OPEN["A"][3:], OPEN["B"][3:]]
    want = [  # (the prompt, prefix_out, force, fsel at submit, one call, the reply's tokens)
        (P(30008) + OPEN["A"][2:], OPEN["A"][2:], None, None, True, OPEN["A"][2:] + BODY["A"][3:] + [THINK_END]),
        (P(30004) + [TO], [TO], None, alts, False, [TO] + OPEN["A"][3:] + BODY["A"][3:]),
        (P(30005), None, [S, AS, TO], alts, False,
         hdr("self", True) + REASON + [THINK_END] + OPEN["B"] + BODY["B"][3:])]
    names = ("named, thinking off", "required, thinking off, streamed", "required, thinking on")
    for name, (r, f0, p0, s0), (prompt, pre, force, fsel, one, out), got_t, (_, fin) in zip(names, reqs, want, toks,
                                                                                            res):
        check(list(r.prompt) == prompt and p0 == pre and f0 == force and s0 == fsel and r.one_call == one and
              r.n_prompt == len(P(0)) and r.fplaced and r.stop_tok == (THINK_END if one else None),
              f"HTTP {name}: prompt …{list(r.prompt)[-8:]} · prefix_out {p0} · force {f0} · fsel {s0} · one_call "
              f"{r.one_call} · n_prompt {r.n_prompt} (want {len(P(0))}) · placed {r.fplaced} · stop {r.stop_tok}")
        check(got_t == out and fin == "stop", f"HTTP {name}: tokens {got_t[:12]} (want {out[:12]}) · finish {fin}")


def scene_grammar():
    """P808: tool_choice forcing under a call grammar"""
    body = text(10, 40) + [CALL_END]
    P, Q = chat(300, 41), chat(400, 42)
    for block, copy in ((0, False), (4, True)):
        alone = Run(block=block, copy=copy)
        free = alone.ask(Q, 40, temp=0.7, seed=5).wait().out
        alone.stop()
        R = Run(block=block, copy=copy)
        # thinking off, one call (named): the prompt ends with the forced opening, the reply stops at the call's end
        g1 = FakeGM(CALL + body, EOS, CALL)
        a = R.ask(P + CALL, 60, prefix_out=list(CALL), n_prompt=len(P), stop_tok=CALL_END, gm=g1)
        b = R.ask(Q, 40, temp=0.7, seed=5)  # beside it: its own tokens and drafts
        a.wait(), b.wait()
        check(a.out == CALL + body and a.fin == "stop", f"block {block}: thinking off → {a.out[:16]} · {a.fin}")
        check(b.out == free, f"block {block}: the request beside it differs at {diff(b.out, free)}")
        # thinking on, calls then the end (required): </think> at the budget, the opening injected, the call, then EOS;
        # alone, its call repeating its prompt's text (P168 would copy it: no copy round while constrained; the drafts
        # follow it: masked rounds verify them)
        C = chat(300, 43)
        body2 = C[100:116] + [CALL_END]
        g2 = FakeGM(CALL + body2, EOS, CALL)
        c = R.ask(C, 80, thinking=True, budget=5, force=list(CALL), gm=g2).wait()
        check(c.out[4] == THINK_END and c.out[5:] == CALL + body2 and c.fin == "stop",
              f"block {block}: thinking on → {c.out[:20]} · {c.fin}")
        # tool_choice auto: the model opens a call itself (its prompt has pre, the opening, a call that goes wrong after
        # 5 tokens: induction copies it); the round stops at the opening, the call's rest is the grammar's (its first 5
        # tokens the model's own: masked rounds verify their drafts), then free text with drafts again
        base, pre, junk = chat(300, 44), text(5, 45), text(8, 46)
        core = junk[:5] + text(5, 47)
        A = base + pre + [CALL[0]] + junk + [CALL_END] + text(20, 48) + base[-4:]
        arm = FakeArm(CALL[0], core, CALL_END)
        n0 = len(R.eng.log)
        d = R.ask(A, 60, gm_arm=arm).wait()
        want = pre + [CALL[0]] + core + [CALL_END]
        check(d.out[:len(want)] == want and len(d.out) == 60,
              f"block {block}: auto → {d.out[:len(want) + 2]} (want {want})")
        check(len(arm.made) == 1 and arm.made[0].done, f"block {block}: auto: {[m.done for m in arm.made]}")
        # tool_choice auto, a call_trigger arm (outside_thinking: DeepSeek-V4.1's DSML): the trigger drawn inside the
        # thinking arms nothing (the reply goes on as the model writes it), after </think> it opens the call's grammar
        b2, x2, pre2 = chat(300, 49), text(6, 50), text(4, 51)
        A2 = b2 + pre + [CALL[0]] + x2 + [THINK_END] + pre2 + [CALL[0]] + junk + [CALL_END] + text(20, 52) + b2[-4:]
        arm2 = FakeArm(CALL[0], core, CALL_END, outside_thinking=True)
        e = R.ask(A2, 60, thinking=True, gm_arm=arm2).wait()
        want2 = pre + [CALL[0]] + x2 + [THINK_END] + pre2 + [CALL[0]] + core + [CALL_END]
        check(e.out[:len(want2)] == want2 and len(arm2.made) == 1 and arm2.made[0].done,
              f"block {block}: auto outside the thinking → {e.out[:len(want2) + 2]} (want {want2}) · "
              f"{[m.done for m in arm2.made]}")
        if block:  # after the call: rounds verify drafts again
            log = R.eng.log[n0:]
            k = max(i for i, (n, _) in enumerate(log) if n == "spec_mask")
            check(any(n == "spec_round" and a[2][0] > 1 for n, a in log[k + 1:]),
                  f"block {block}: auto: no draft round after the call")
        # every constrained token drawn under its mask: a's body, c's body and EOS, d's call after the opening
        n = len(body) + len(body2) + 1 + 2 * (len(core) + 1)
        check(sum(R.eng.gm_drawn.values()) == n, f"block {block}: {R.eng.gm_drawn} masked draws for {n} tokens")
        draws = ("spec_begin", "spec_round", "run") if block else ("run",)
        pend, wide = {}, 0  # slot → the spec_mask call's index; each must be used by the next draw of that slot
        for k, (n, args) in enumerate(R.eng.log):
            if n == "spec_mask":
                check(args[1] == 0 or args[0] not in pend, f"block {block}: a second mask before a draw ({k})")
                if args[1]:
                    pend[args[0]] = k
                else:
                    pend.pop(args[0], None)
            elif n in draws:
                sl = args[0] if n == "spec_round" else [args[0]] if n == "spec_begin" else args[3]
                for j, i in enumerate(sl):
                    if pend.pop(i, None) is not None and n == "spec_round":
                        wide += args[2][j] > 1
        check(not pend and not R.eng.gmask, f"block {block}: masks left pending {pend} {R.eng.gmask}")
        check(not block or wide, f"block {block}: no constrained round verified drafts")
        R.stop()


class FakeArm:
    """a stand-in for grammar.Arm (P808 tool_choice auto): new() → a FakeGM that took the opening, the call core, end"""

    def __init__(self, trig, core, end, outside_thinking=False):
        self.trig, self.core, self.end, self.made = trig, list(core), end, []
        self.outside_thinking = outside_thinking  # (grammar.Arm's: a chat.call_trigger arm)

    def new(self):
        self.made.append(FakeGM([self.trig] + self.core, self.end, [self.trig]))
        return self.made[-1]


def scene_drain():
    """cut at the deadline"""
    R = Run(slots=1)
    R.eng.delay = 0.002  # (a reply that would run for minutes)
    a = R.ask(chat(300, 17), 100000)
    b = R.ask(chat(300, 18), 10)
    t0 = time.time()
    while not a.out and time.time() - t0 < WAIT_S:
        time.sleep(0.005)
    R.s.drain(time.time() + 0.2)
    a.wait(), b.wait()
    R.t.join(5.0)
    check(not R.t.is_alive(), "run() did not return after the deadline")
    check(a.fin == "abort" and b.fin == "abort", f"cut: {a.fin} {b.fin}")
    R.stop()


def scene_linkdrop():
    """server.link_spin_ms (link.SpinReader): the calls in order through the spin and the blocking read; a clean close
    (the close frame last) is not a drop, also while the engine thread is still inside its call; a link dropped while
    it is inside a call is seen by the watcher, one dropped between calls by the read"""
    g0, lost = link.gone, []
    link.gone = lost.append
    try:
        keep = []

        def pair():  # (a Mac: no POLLRDHUP — the reader thread over the same socket, the same checks)
            a, b = socket.socketpair()
            keep.append(b)
            return a, link.reader(b.makefile("rb"), b, 1)
        a, rd = pair()  # calls in order: one at once, one after the spin (the blocking read), then the clean close
        a.sendall(link._frame(("step", (1, [2, 3]))))
        check(rd.get() == ("step", (1, [2, 3])), "first call")
        threading.Timer(0.05, lambda: a.sendall(link._frame(("spec_round", ([0], True, [3]))))).start()
        check(rd.get() == ("spec_round", ([0], True, [3])), "call after the spin")
        if isinstance(rd, link.SpinReader):  # (Linux) link.QUIET: a housekeeping call after an idle gap → no spin
            a0, link.IDLE_S = link.IDLE_S, 0.05
            try:
                time.sleep(0.1)
                a.sendall(link._frame(("mem_free", ())))
                check(rd.get() == ("mem_free", ()) and rd.nospin, "quiet call while idle: the next read blocks at once")
                a.sendall(link._frame(("step", (4,))))
                check(rd.get() == ("step", (4,)) and not rd.nospin, "a step after it: the spin again")
            finally:
                link.IDLE_S = a0
        a.sendall(link.CLOSE_FRAME)
        a.close()
        time.sleep(0.3)  # (the engine thread "inside its call": the close frame still unread)
        check(rd.get() == ("__close__", ()), "close")
        time.sleep(0.3)
        check(not lost, f"clean close taken as a drop: {lost}")
        a, rd = pair()  # dropped while the engine thread is inside a call: the watcher
        a.sendall(link._frame(("step", (1,))))
        check(rd.get() == ("step", (1,)), "call")
        a.close()
        time.sleep(0.5)
        check(len(lost) == 1, f"drop inside a call: gone {len(lost)}×")
        a, rd = pair()  # dropped between calls, a call left unread: the read reaches its end
        lost.clear()
        a.sendall(link._frame(("step", (2,))))
        a.close()
        check(rd.get() == ("step", (2,)) or len(lost) > 0, "unread call before the drop")
        time.sleep(0.5)
        check(len(lost) >= 1, "drop between calls not seen")
    finally:
        link.gone = g0


def scene_world(W):
    """W ranks: the workers replay exactly rank 0's mirrored calls"""
    pairs = [socket.socketpair() for _ in range(W - 1)]
    workers, done, lost, g0 = [], {}, [], link.gone
    link.gone = lost.append  # (the real one leaves the process)
    dig = {"settings": "s", "sources": "x"}

    def worker(r, sock):
        e = FakeEngine(f"rank{r}")
        f = link.hello(sock, r, dig)
        e.init(iface.cfg("/models/fake", "/work/table.tsv", r, W, "10.0.0.1", 29000, 2, 8192, 256, 10, True,
                         {"kind": "fake", "n": 4}))
        done[r] = (e, link.replay(e, link.reader(f, sock, 1 if W == 4 else 0)))  # (world 4: SpinReader, 1 ms spin)

    for r, (a, b) in enumerate(pairs, 1):
        t = threading.Thread(target=worker, args=(r, b), daemon=True)
        t.start()
        workers.append(t)
    socks = [a for a, _ in pairs]
    link.hello(socks, 0, dig)
    e0 = FakeEngine("rank0")
    e0.init(iface.cfg("/models/fake", "/work/table.tsv", 0, W, "10.0.0.1", 29000, 2, 8192, 256, 10, True,
                      {"kind": "fake", "n": 4}))
    m = link.Mirror(e0, socks)
    R = Run(eng=e0, mirror=m, block=4, copy=True, world=W, checkpoints=8, chunk=128)
    X = text(200, 19)
    cs = [R.ask(X + X[:30], 80), R.ask(chat(600, 20), 60, temp=0.7, seed=3)]
    for c in cs:
        c.wait()
    c = R.ask(chat(600, 20), 20).wait()  # the same prompt again: a checkpoint
    check(c.r.reuse == "via checkpoint", f"resend: {c.r.reuse}")
    R.stop()
    m.close()
    for t in workers:
        t.join(10.0)
    check(len(done) == W - 1, "a worker did not finish its replay")
    time.sleep(0.3)  # (a SpinReader's watcher: the clean close is not a dropped link)
    check(not lost, f"world {W}: the link taken as dropped on a clean close: {lost}")
    link.gone = g0
    mirrored = [x for x in e0.log if x[0] not in fake_engine.PEEK and x[0] != "init"]
    for r, (e, n) in sorted(done.items()):
        theirs = [x for x in e.log if x[0] != "init"]
        check(not e.contract, f"rank {r} contract: {e.contract[:2]}")
        check(n == len(theirs), f"rank {r}: replay counted {n}, the engine saw {len(theirs)}")
        if theirs != mirrored:
            i = diff(theirs, mirrored)
            raise AssertionError(f"rank {r}: call {i} differs: {theirs[i:i + 1]} vs rank 0 {mirrored[i:i + 1]} "
                                 f"({len(theirs)} vs {len(mirrored)} calls)")
        check(e.tokens(0) == e0.tokens(0) and e.tokens(1) == e0.tokens(1), f"rank {r}: slot histories differ")
    check(any(x[0] == "spec_copy" for x in mirrored) and any(x[0] == "ckpt_restore" for x in mirrored),
          f"world {W}: no copy round or restore was mirrored")
    check(len(R.kv.free_gib) == W, f"mem_free values {R.kv.free_gib}")


def scene_ckdraft():
    """P146 restore with an MTP-style drafter (its row q − 1 holds the token after q as the earlier prompt had it): a
    prompt that leaves the history exactly at a checkpoint (A's last-row checkpoint, A[:-1] + other text) restores a
    lower one, and its rounds draft what the cold read drafts — the same tokens either way"""
    A = chat(2400, 21, msgs=4)
    B = A[:-1] + text(40, 22)

    def run(prompts):
        eng = FakeEngine("rank0", mtp=True)
        drafts, f = [], eng._draft
        eng._draft = lambda s, last, n, extra=(): drafts.append(f(s, last, n, extra)) or drafts[-1]
        R = Run(slots=1, block=4, eng=eng)
        out = []
        for p in prompts:
            n0 = len(drafts)
            c = R.ask(p, 80).wait()
            out.append((c, drafts[n0:]))
        R.stop()
        return out

    (_, _), (warm, dw) = run([A, B])
    [(cold, dc)] = run([B])
    check(warm.r.reuse == "via checkpoint" and 0 < warm.r.cached < len(A) - 1,
          f"B: reuse {warm.r.reuse} {warm.r.cached} (a checkpoint below the common prefix {len(A) - 1})")
    check(warm.out == cold.out, f"B's tokens differ from the cold read at {diff(warm.out, cold.out)}")
    check(dw == dc, f"B's drafts differ from the cold read's (round {diff(dw, dc)} of {len(dc)})")


def scene_media():
    """the media hooks (place / feed / idle) through a stand-in media module"""
    import scheduler as S
    log, work = [], [3]

    class M:
        @staticmethod
        def place(eng, slot, plan):
            log.append(("place", slot, plan))

        @staticmethod
        def feed(eng, plan, c0, c1, slot=None):
            log.append(("feed", slot, c0, c1))

        @staticmethod
        def idle(eng, budget_s):
            log.append(("idle",))
            work[0] = max(0, work[0] - 1)
            return work[0] > 0

    def pic(ids, digest, row, n):
        p = Prompt(ids)
        p.media = types.SimpleNamespace(items=[types.SimpleNamespace(digest=digest)],
                                        spans=[types.SimpleNamespace(item=0, group=0, row=row, n=n)])
        return p

    class Prompt(list):
        media = None

        def __add__(self, other):
            q = Prompt(list.__add__(self, other))
            q.media = self.media
            return q

    saved = S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE
    S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE = M, True, M.idle, M.place
    try:
        R = Run(slots=1, chunk=128, block=4, checkpoints=4)
        P = chat(600, 31)
        pa, pb = pic(P, "x", 200, 64), pic(P, "y", 200, 64)  # the same ids, another picture at row 200
        a, b = Client(pa, 30), Client(pb, 30)
        for x, p in ((a, pa), (b, pb)):  # (Req keeps the Prompt itself, as the HTTP front gives it)
            x.r.prompt, x.th = p, R.t
            R.s.submit(x.r)
            x.wait()
        c = R.ask(chat(300, 32), 30).wait()          # no media
        R.stop()
    finally:
        S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE = saved
    pl = [x for x in log if x[0] == "place"]
    check(len(pl) == 3 and pl[0][2] is not None and pl[1][2] is not None and pl[2][2] is None,
          f"place calls {[(x[1], x[2] is not None) for x in pl]}")
    fd = [x for x in log if x[0] == "feed"]
    check(fd and all(x[1] == 0 for x in fd) and fd[0][2] == 0, f"feed calls {fd[:3]}")
    check(b.r.cached <= 200, f"the second picture reused {b.r.cached} rows (past its row 200)")
    check(sum(1 for x in log if x[0] == "idle") >= 3 and work[0] == 0, f"idle calls / work left {work[0]}")
    check(R.s.kstats and all(len(v) == 5 and v[0] > 0 for v in R.s.kstats.values()), f"kstats {R.s.kstats}")
    check(a.fin == b.fin == c.fin == "length", f"finishes {a.fin} {b.fin} {c.fin}")


def scene_mediacap():
    """MEDIA_STEP_ROWS on Mistral 5 Flash's prompt settings scaled down (CKPT_ALIGN 64, CHUNK_LAST 64, checkpoint_inside,
    last_ckpts, draft rounds; chunk 512, the cap 384): a step with image rows has at most 384 rows — wherever the image
    lies in the piece, CHUNK_LAST's whole last piece included — and a prompt without media keeps its steps (a chunk +
    its ≤ 64-row rest in one LAST step). Read again, the same tokens from the restored prefix. (Flash #6 / PR #7 by
    magnetism87: an 8,246-row image step reached lin_forward's 8,192-row limit)"""
    import scheduler as S

    class M:
        @staticmethod
        def place(eng, slot, plan):
            pass

        @staticmethod
        def feed(eng, plan, c0, c1, slot=None):
            pass

    class Prompt(list):
        media = None

    def pic(ids, row, n):
        p = Prompt(ids)
        p.media = types.SimpleNamespace(items=[types.SimpleNamespace(digest=f"d{row}")],
                                        spans=[types.SimpleNamespace(item=0, group=0, row=row, n=n)])
        return p

    saved = S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE
    S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE = M, True, None, M.place
    try:
        cases = ((chat(552, 41, msgs=1), None, [552]),           # no media: 512 + 40 in one LAST step (CHUNK_LAST)
                 (chat(552, 42, msgs=1), (100, 64), [384, 168]),  # the image in the first 384 rows
                 (chat(552, 43, msgs=1), (450, 64), [384, 168]),  # the image past the cap, inside the whole piece
                 (chat(1100, 44, msgs=1), (900, 64), [512, 384, 204]),  # a chunk without it, then the cap
                 (chat(300, 45, msgs=1), (10, 64), [300]))        # under the cap: one step
        for ids, img, want in cases:
            R = Run(slots=1, ctx=4096, chunk=512, every=512, align=64, block=4, pool_gib=2.0, inside=True,
                    eng=FakeEngine("rank0", mtp=True, last_cks=True), last=64, media_rows=384)
            outs = []
            for k in range(2):
                P = pic(ids, *img) if img else Prompt(ids)
                c = Client(P, 8)
                c.r.prompt, c.th = P, R.t
                n0 = len(R.eng.log)
                R.s.submit(c.r)
                c.wait()
                outs.append(c)
                if k == 0:
                    got = [x[2] for x in _pieces(types.SimpleNamespace(log=R.eng.log[n0:]), c.r.slot.i)]
            R.stop()
            check(got == want, f"{len(ids)} rows, image {img}: steps {got}, expected {want}")
            a, b = outs
            check(a.fin == b.fin == "length" and a.out == b.out and b.r.cached > 0,
                  f"{len(ids)} rows, image {img}: read again {b.out[:4]} vs {a.out[:4]}, reused {b.r.cached}")
    finally:
        S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE = saved


def scene_mfree():
    """the frame's media memory: an item's payload is let go after the chunk with its last row (scheduler._media_fed,
    the default _release: buffers → None, the digest kept) and never before a feed that reads it; the same picture sent
    again is still reused past its rows (the digest); the HTTP front's cap on a request's media rows
    (server.max_media_tokens → chat.media_tokens): a 400"""
    import asyncio
    import scheduler as S
    seen = []  # (c0, c1, the payload there) for every chunk that touches a picture's rows

    class M:
        @staticmethod
        def feed(eng, plan, c0, c1):
            for sp in plan.spans:
                if c0 < sp.row + sp.n and sp.row < c1:
                    seen.append((c0, c1, plan.items[sp.item].px is not None))

    class Prompt(list):
        media = None

    def pic(ids, digest, row, n):
        p = Prompt(ids)
        p.media = types.SimpleNamespace(items=[types.SimpleNamespace(digest=digest, grid=(1, 1, n), px=bytearray(n))],
                                        spans=[types.SimpleNamespace(item=0, group=0, row=row, n=n)])
        return p

    saved = S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE, S.MEDIA_RELEASE
    S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE, S.MEDIA_RELEASE = M, False, None, None, None
    try:
        R = Run(slots=1, chunk=128, block=4, checkpoints=4)
        P = chat(600, 33)
        pa, pb = pic(P, "x", 200, 300), pic(P, "x", 200, 300)  # rows 200 … 499 over chunks 128 … 512; then again
        a, b = Client(pa, 20), Client(pb, 20)
        for x, p in ((a, pa), (b, pb)):
            x.r.prompt, x.th = p, R.t
            R.s.submit(x.r)
            x.wait()
        R.stop()
    finally:
        S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE, S.MEDIA_RELEASE = saved
    ia, ib = pa.media.items[0], pb.media.items[0]
    check(len(seen) >= 3 and all(x[2] for x in seen), f"feeds over the picture {seen} (the payload there at each)")
    check(ia.px is None and ia.digest == "x" and ia.grid == (1, 1, 300), f"after its prefill: payload {ia.px is not None}"
          f", digest {ia.digest!r}, grid {ia.grid}")
    check(b.r.cached >= 500 and ib.px is None, f"the same picture again: reused {b.r.cached} (want past row 500), "
                                               f"payload let go {ib.px is None}")

    class Chat:  # the HTTP side: a render with media whose plan holds 300 rows, against a cap of 256
        defaults, media_tokens = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}, 256

        def template_kwargs(self, b):
            return {}

        def render(self, msgs, tl, thinking, level, kw):
            return types.SimpleNamespace(reasoning=False, media=({"type": "image_url"},))

        def encode_chat(self, rd):
            return pic(text(600, 34), "z", 200, 300)

    with _app(object) as A:
        R = Run(slots=1, block=4)
        app = A.build(Chat(), R.s, "fake/model", 8192)
        resp = asyncio.run(app.routes["/v1/chat/completions"](_HttpReq({"messages": [{"role": "user", "content": "x"}],
                                                                       "max_tokens": 4})))
        R.stop()
    body = __import__("json").dumps(resp.body)
    check(resp.status_code == 400 and "server.max_media_tokens" in body, f"cap: {resp.status_code} {body[:160]}")


class _HttpReq:
    """a request body for the stand-in HTTP front; caller: the API key's digest the front puts in the scope (app.CALLER;
    None: a server without keys); gone: the client has left"""

    def __init__(self, b, caller=None, raw=None):
        self.b = raw if raw is not None else __import__("json").dumps(b).encode()
        self.scope = {} if caller is None else {"plus.caller": caller}
        self.gone = False

    async def body(self):
        return self.b

    async def is_disconnected(self):
        return self.gone


@contextlib.contextmanager
def _app(parser):
    """server/app.py imported with stand-ins for fastapi and the chat module (no uvicorn, no tokenizer): → the module;
    the stand-in FastAPI's routes are app.routes[path], a response's .status_code / .body"""
    import importlib
    import io

    class FastAPI:
        def __init__(self):
            self.routes = {}

        def post(self, path):
            return lambda fn: self.routes.setdefault(path, fn)
        get = post

    class Resp:
        def __init__(self, body=None, status_code=200, media_type=None, headers=None):
            self.body, self.status_code, self.headers = body, status_code, dict(headers or {})

    fa, far, cm = (types.ModuleType(n) for n in ("fastapi", "fastapi.responses", "chat"))
    fa.FastAPI, fa.Request = FastAPI, object
    far.JSONResponse = far.PlainTextResponse = far.StreamingResponse = Resp
    cm.Detok, cm.Parser, cm.TemplateError = object, parser, type("TemplateError", (Exception,), {})
    cm.normalize_messages, cm.normalize_tools = (lambda m: m), (lambda t: None)
    cm.thinking_mode = lambda b: (False, None)
    stand = {"fastapi": fa, "fastapi.responses": far, "chat": cm, "app": None}
    try:
        import model  # noqa: F401  (an exported engine's server/model.py: stdlib; the plus tree's common/ has none)
    except ImportError:
        stand["model"] = types.ModuleType("model")
    saved = {k: sys.modules.get(k) for k in stand}
    sys.modules.update({k: v for k, v in stand.items() if v is not None})
    sys.modules.pop("app", None)
    try:
        A = importlib.import_module("app")
        A.open = lambda *a, **kw: io.StringIO()  # (build's timing log: /work/results/serve/timing.log)
        yield A
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def scene_sse():
    """the stream's first chunk and usage on a reply whose first tokens the parser hides (Inkling-2's
    <|message_model|> <|content_text|>): the role chunk comes with the first generated token; completion_tokens = every
    generated token (hidden ones and the end token too), max_tokens counting them all"""
    import asyncio
    import json
    HID = (8, 9)  # the reply's framing (ids < SPECIAL): the stand-in parser hides them

    class Parser:
        def __init__(self, *a, **kw):
            pass

        def feed(self, toks, final=False):
            return [("content", f"{t} ") for t in toks if t not in HID]

    class Chat:
        defaults, prompt = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}, []

        def template_kwargs(self, b):
            return {}

        def render(self, msgs, tl, thinking, level, kw):
            return types.SimpleNamespace(reasoning=False, media=())

        def encode_chat(self, rd):
            return list(self.prompt)

    HttpReq = _HttpReq
    with _app(Parser) as A:
        R = Run(slots=1, block=4)
        begin = R.eng.spec_begin

        def slow_begin(*a):  # the first token comes 0.3 s after the request: a role chunk sent at once shows
            time.sleep(0.3)
            return begin(*a)
        R.eng.spec_begin = slow_begin
        reqs, submit = [], R.s.submit
        R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
        ch = Chat()
        app = A.build(ch, R.s, "fake/model", 8192)
        body = text(5, 42)  # the answer's text: the model continues the prompt's copy (the induction rule)
        ch.prompt = text(40, 41) + text(4, 43) + list(HID) + body + [EOS] + text(20, 44) + text(4, 43)

        async def ask(mt, stream=True):
            b = {"messages": [{"role": "user", "content": "x"}], "max_tokens": mt, "temperature": 0, "seed": 1,
                 "stream": stream, "stream_options": {"include_usage": True}}
            resp = await app.routes["/v1/chat/completions"](HttpReq(b))
            if not stream:
                return resp
            out = []
            async for line in resp.body:
                if line.startswith("data: {"):
                    out.append((time.time(), json.loads(line[6:])))
            return out

        async def main():
            return await ask(1), await ask(50), await ask(50, stream=False)
        one, full, whole = asyncio.run(main())
        R.stop()
    for name, got, r, n, fin, txt in (("max_tokens 1", one, reqs[0], 1, "length", ""),
                                      ("to its end", full, reqs[1], len(HID) + len(body) + 1, "stop",
                                       "".join(f"{t} " for t in body))):
        deltas = [c["choices"][0] for _, c in got if c["choices"]]
        usage = next((c["usage"] for _, c in got if c.get("usage")), {})
        t_role = next((t for t, c in got if c["choices"] and c["choices"][0]["delta"].get("role")), None)
        check(deltas and deltas[0]["delta"] == {"role": "assistant", "content": ""},
              f"{name}: the first chunk is not the role chunk: {deltas[:1]}")
        check(t_role is not None and r.t_first is not None and t_role >= r.t_first,
              f"{name}: the role chunk came {(t_role or 0) - (r.t_first or 0):+.3f} s from the first token (before it)")
        check(sum(1 for d in deltas if "role" in d["delta"]) == 1, f"{name}: role chunks {deltas}")
        check(deltas[-1]["finish_reason"] == fin and "".join(d["delta"].get("content") or "" for d in deltas) == txt,
              f"{name}: finish {deltas[-1]['finish_reason']} (want {fin}), content "
              f"{''.join(d['delta'].get('content') or '' for d in deltas)!r} (want {txt!r})")
        check(usage.get("completion_tokens") == n, f"{name}: completion_tokens {usage.get('completion_tokens')}, want "
                                                   f"{n} (every generated token: hidden, text, end)")
    msg = whole["choices"][0]["message"]
    check(msg["content"] == "".join(f"{t} " for t in body) and whole["usage"]["completion_tokens"] == len(HID) +
          len(body) + 1, f"not streamed: content {msg['content']!r} · usage {whole['usage']}")


def scene_pred():
    """decode.prediction: a predicted reply as a copy source — the tokens of plain decoding, copies from it"""
    import asyncio
    from copy_draft import Pred
    PM = 65536
    P, Q = chat(500, 2), chat(500, 3)  # no repeats: the replies are hash tokens (no history copy)
    B = Run(block=4, copy=True)
    g = B.ask(P, 200).wait().out
    sd = B.ask(P, 150, temp=0.8, seed=11).wait().out
    gq = B.ask(Q, 160).wait().out
    B.stop()
    J = text(200, 78)  # a wrong prediction
    cases = (("right", P, 200, {}, g, g), ("right seeded", P, 150, {"temp": 0.8, "seed": 11}, sd, sd),
             ("partial", P, 200, {}, g[:100] + J[:100], g), ("parts", P, 200, {}, g[:100] + [-1] + g[100:], g),
             ("wrong", P, 200, {}, J, g), ("none", P, 200, {}, None, g))
    for name, prompt, mt, kw, pred, want in cases:
        R = Run(block=4, copy=True, pred=PM)
        c = R.ask(prompt, mt, pred=Pred(pred) if pred is not None else None, **kw).wait()
        R.stop()
        pn, cc = c.r.cp.pn if c.r.cp else 0, R.s.copy.c
        _out("pred", f"{name}: {len(c.out)} tokens, {pn} from the prediction · copy {c.r.cpn} · {cc}")
        check(c.out == want, f"{name}: tokens differ from plain decoding at {diff(c.out, want)}")
        check(cc["pred_tokens"] == pn, f"{name}: /metrics pred_tokens {cc['pred_tokens']} ≠ the request's {pn}")
        if name.startswith("right"):
            check(pn >= mt - 16 and cc["pred_rounds"] * 8 <= mt, f"{name}: {pn} of {mt} tokens from the prediction "
                  f"in {cc['pred_rounds']} rounds")
        elif name in ("partial", "parts"):
            check(90 <= pn <= 200 and (name == "partial" or pn >= 180), f"{name}: {pn} tokens from the prediction")
        else:
            check(pn == 0 and cc["pred_rounds"] == 0, f"{name}: {pn} tokens, {cc['pred_rounds']} rounds from it")
    # without the field: the engine calls of before, prediction on or off
    logs = []
    for pm in (0, PM):
        R = Run(block=4, copy=True, pred=pm)
        for p_, mt in ((P, 120), (Q, 120), (P + g[:-1] + chat(80, 9, 1), 60)):
            R.ask(p_, mt).wait()
        R.stop()
        logs.append(list(R.eng.log))
        check(pm == 0 or R.s.copy.c["pred_rounds"] == 0, "no prediction, yet copy rounds from one")
    check(logs[0] == logs[1], f"no prediction: the engine calls differ (prediction on / off) at {diff(*logs)}")
    # no prompt text: two turns with and without it — the same reuse, the same tokens
    seen = []
    for use in (False, True):
        R = Run(block=4, copy=True, pred=PM)
        a = R.ask(P, 200, pred=Pred(g) if use else None).wait()
        T2 = P + a.out + chat(80, 9, 1)
        b = R.ask(T2, 60, pred=Pred(text(60, 5)) if use else None).wait()
        R.stop()
        seen.append((a.out, b.out, a.r.cached, b.r.cached, b.r.reuse))
    check(seen[0] == seen[1], f"two turns: (tokens, reuse) differ with the field: {seen[0][2:]} vs {seen[1][2:]}")
    # shared rounds (decode.copy_shared): two at once, each with its own right prediction
    R = Run(block=4, copy=True, copy_shared=True, pred=PM)
    cs = [R.ask(P, 200, pred=Pred(g)), R.ask(Q, 160, pred=Pred(gq))]
    got = [c.wait().out for c in cs]
    R.stop()
    check(got == [g, gq], f"shared rounds: tokens differ at {[diff(x, y) for x, y in zip(got, [g, gq])]}")
    check(R.s.copy.c["pred_rounds"] > 0 and any(any(x) for _, _, _, x in R.calls("spec_round_copy")),
          f"shared rounds: no copy from a prediction ({R.s.copy.c})")

    # the HTTP front: the field's shapes → Req.pred
    class Parser:
        def __init__(self, *a, **kw):
            pass

        def feed(self, toks, final=False):
            return [("content", f"{t} ") for t in toks]

    class Chat:
        defaults = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}
        seg = types.SimpleNamespace(encode_text=lambda t: [int(x) for x in t.split()])

        def template_kwargs(self, b):
            return {}

        def render(self, msgs, tl, thinking, level, kw):
            return types.SimpleNamespace(reasoning=False, media=())

        def encode_chat(self, rd):
            return list(P)

    words = " ".join(map(str, g))
    shapes = (("text", {"type": "content", "content": words}, PM, g),
              ("parts", {"type": "content", "content": [{"type": "text", "text": words[:200]},
                                                        {"type": "text", "text": ""},
                                                        {"type": "text", "text": words[200:]}]}, PM,
               [int(x) for x in words[:200].split()] + [-1] + [int(x) for x in words[200:].split()]),
              ("cut", {"type": "content", "content": words}, 50, g[:50]),
              ("other type", {"type": "text", "content": words}, PM, None),
              ("bad part", {"type": "content", "content": [{"type": "text", "text": words}, {"type": "image"}]}, PM,
               None),
              ("not a dict", words, PM, None), ("empty", {"type": "content", "content": ""}, PM, None),
              ("too big", {"type": "content", "content": words}, PM, "big"), ("setting off", None, 0, None))
    with _app(Parser) as A:
        for name, field, pm, want in shapes:
            R = Run(slots=1, block=4, copy=True, pred=pm)
            reqs, submit = [], R.s.submit
            R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
            keep = A.PRED_BYTES
            if want == "big":
                A.PRED_BYTES, want = len(words) - 1, None
            try:
                app = A.build(Chat(), R.s, "fake/model", 8192)
                b = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 200, "temperature": 0}
                b["prediction"] = field if field is not None else {"type": "content", "content": words}
                resp = asyncio.run(app.routes["/v1/chat/completions"](_HttpReq(b)))
            finally:
                A.PRED_BYTES = keep
                R.stop()
            check(isinstance(resp, dict) and reqs, f"HTTP {name}: not answered ({getattr(resp, 'status_code', resp)})")
            r = reqs[0]
            got = r.pred.c if r.pred is not None else None
            check(got == want, f"HTTP {name}: Req.pred {None if got is None else got[:8]}… (want "
                               f"{None if want is None else want[:8]}…)")
            out = [int(x) for x in resp["choices"][0]["message"]["content"].split()]
            check(out == g, f"HTTP {name}: the reply differs from plain decoding at {diff(out, g)}")


# ---- prompt log-probabilities, cache_salt, ignore_eos ---------------------------------------------------------------
class _Without(FakeEngine):
    """a binding without some optional calls (WITHOUT)"""
    WITHOUT = ()

    def __getattribute__(self, n):
        if n in type(self).WITHOUT:
            raise AttributeError(n)
        return super().__getattribute__(n)


class _NoLp(_Without):
    """a binding without the optional prompt_lp"""
    WITHOUT = ("prompt_lp",)


class _NoGlp(_Without):
    """a binding without the optional tok_lp / tok_lp_out and logit_bias (the reply's log-probabilities, logit_bias)"""
    WITHOUT = ("tok_lp", "tok_lp_out", "logit_bias")


class _IdChat:
    """the stand-in chat module for /v1/completions: a token's text is its id and a space"""
    defaults = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}

    def encode(self, text):
        return [int(x) for x in text.split()]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(f"{t} " for t in ids)

    def template_kwargs(self, b):  # (the chat endpoint: one fixed prompt)
        return {}

    def render(self, msgs, tl, thinking, level, kw):
        return types.SimpleNamespace(reasoning=False, media=())

    def encode_chat(self, rd):
        return [20, 21, 22]


def scene_lp():
    """/v1/completions prompt log-probabilities through the HTTP front (vLLM's two forms: echo + logprobs,
    prompt_logprobs): the response's shape and values (the fake engine's prompt_lp rows in prompt order over several
    chunks), the prompt read from 0 and nothing reused; requests that do not ask are answered as before and make no
    prompt_lp call; an engine without the call, a stream, max_tokens > 1 with echo, logprobs without echo and the chat
    endpoint keep the 400; cache_salt and ignore_eos"""
    import asyncio
    import json
    from fake_engine import lp_fake

    def post(app, b, path="/v1/completions"):
        return asyncio.run(app.routes[path](_HttpReq(b)))

    def err(resp, text, name):
        e = (resp.body or {}).get("error", {}) if not isinstance(resp, dict) and isinstance(resp.body, dict) else {}
        check(getattr(resp, "status_code", 200) == 400 and text in e.get("message", ""),
              f"{name}: want 400 with {text!r}, got {getattr(resp, 'status_code', 200)} {e.get('message', resp)!r:.160}")

    P = text(700, 61)  # (chunk 256: two fills of 256, one of 187, the last row's step)
    n = len(P)
    with _app(_TextParser) as A:
        for block in (0, 4):
            R = Run(slots=2, block=block, eng=_NoGlp("rank0"))  # (the reply's log-probabilities: scene api)
            reqs, submit = [], R.s.submit
            R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
            app = A.build(_IdChat(), R.s, "fake/model", 8192)
            plain = {"prompt": P, "max_tokens": 6, "temperature": 0}
            a0 = post(app, plain)
            check(isinstance(a0, dict) and set(a0["choices"][0]) == {"index", "text", "finish_reason", "logprobs"} and
                  a0["choices"][0]["logprobs"] is None and not R.calls("prompt_lp") and not R.calls("prompt_lp_next"),
                  f"block {block}: a request that does not ask: {a0 if not isinstance(a0, dict) else a0['choices'][0]}")
            # echo + logprobs 2 (the site's first form, with top 2)
            e = post(app, {"prompt": P, "max_tokens": 1, "temperature": 0, "echo": True, "logprobs": 2})
            check(isinstance(e, dict), f"block {block}: echo form → {getattr(e, 'status_code', '')} {getattr(e, 'body', '')}")
            c, r = e["choices"][0], reqs[-1]
            L, gen = c["logprobs"], r.slot.hist[n:n + 1] or [r.last]
            want = [None] + [lp_fake(i, P[i + 1], 2)[0] for i in range(n - 1)]
            check(r.cached == 0 and e["usage"]["prompt_tokens"] == n and e["usage"]["prompt_tokens_details"] ==
                  {"cached_tokens": 0}, f"block {block}: echo form reused {r.cached} of a prompt a slot held")
            check(len(L["tokens"]) == len(L["token_logprobs"]) == len(L["top_logprobs"]) == len(L["text_offset"]) == n + 1
                  and L["token_logprobs"][:n] == want and L["tokens"][:3] == [f"{t} " for t in P[:3]],
                  f"block {block}: echo form: {len(L['tokens'])} tokens (want {n + 1}); first values "
                  f"{L['token_logprobs'][:3]} (want {want[:3]})")
            check(L["top_logprobs"][0] is None and len(L["top_logprobs"][5]) == 3 and
                  list(L["top_logprobs"][5].items())[0] == (f"{P[5]} ", want[5]) and
                  L["text_offset"][2] == len(f"{P[0]} {P[1]} "),
                  f"block {block}: echo form: top_logprobs[5] {L['top_logprobs'][5]} · offsets {L['text_offset'][:3]}")
            # (the reply's first token: the last row's most likely one — the fake's greedy draw)
            check(L["token_logprobs"][n] == -0.25 and c["text"] == "".join(f"{t} " for t in P + gen) and
                  c["finish_reason"] == "length" and "prompt_logprobs" not in c,
                  f"block {block}: echo form: the reply's token {L['tokens'][n]!r} {L['token_logprobs'][n]} (want −0.25)")
            calls = R.calls("prompt_lp")
            check(len(R.calls("prompt_lp_next")) == len(calls),  # (each prompt step of the request marked before it)
                  f"block {block}: prompt_lp_next {len(R.calls('prompt_lp_next'))}× for {len(calls)} prompt_lp calls")
            check([len(x[1]) for x in calls] == [256, 256, n - 513, 1] and all(x[0] == 0 and x[2] == 2 for x in calls)
                  and calls[0][1] == P[1:257] and calls[-1][1] == [-1],
                  f"block {block}: prompt_lp calls {[(x[0], len(x[1]), x[2]) for x in calls]}")
            # prompt_logprobs 0 (the site's second form); the reply goes on (max_tokens 5)
            k0 = len(calls)
            p = post(app, {"prompt": P, "max_tokens": 5, "temperature": 0, "prompt_logprobs": 0})
            c, r = p["choices"][0], reqs[-1]
            PL = c["prompt_logprobs"]
            check(r.cached == 0 and c["logprobs"] is None and len(PL) == n and PL[0] is None and
                  all(len(x) == 1 for x in PL[1:]) and PL[7] == {str(P[7]): {"logprob": want[7], "rank": None,
                                                                             "decoded_token": f"{P[7]} "}},
                  f"block {block}: prompt_logprobs 0: {len(PL)} rows, [7] = {PL[7] if len(PL) > 7 else None}")
            check(c["text"] == a0["choices"][0]["text"][:len(c["text"])] and p["usage"]["completion_tokens"] == 5 and
                  len(R.calls("prompt_lp")) == k0 + 4 and R.calls("prompt_lp")[-1][2] == 0,
                  f"block {block}: prompt_logprobs: reply {c['text']!r} (the plain reply starts {a0['choices'][0]['text']!r})")
            p3 = post(app, {"prompt": P[:40], "max_tokens": 1, "prompt_logprobs": 3})["choices"][0]["prompt_logprobs"]
            check(len(p3) == 40 and len(p3[9]) == 4 and [v["rank"] for v in p3[9].values()] == [None, 1, 2, 3],
                  f"block {block}: prompt_logprobs 3: [9] = {p3[9]}")
            json.dumps([e, p], allow_nan=False)
            # the same prompt, not asking: it continues what the last request's slot holds
            a1 = post(app, plain)
            check(reqs[-1].cached > 0 and a1["choices"][0] == a0["choices"][0],
                  f"block {block}: after the log-probability requests a plain one reused {reqs[-1].cached}, reply "
                  f"{a1['choices'][0]['text']!r} (before: {a0['choices'][0]['text']!r})")
            # refused
            err(post(app, {"prompt": P, "max_tokens": 1, "echo": True, "logprobs": 1, "stream": True}),
                "unavailable with stream", "stream")
            err(post(app, {"prompt": P, "max_tokens": 4, "echo": True, "logprobs": 1}), "max_tokens must be 1", "max_tokens 4")
            err(post(app, {"prompt": P, "max_tokens": 1, "logprobs": 1}), "logprobs are unavailable", "logprobs alone")
            err(post(app, {"prompt": P, "max_tokens": 1, "prompt_logprobs": 21}), "greater than max allowed", "top 21")
            err(post(app, {"prompt": P, "max_tokens": 1, "cache_salt": ""}), "cache_salt", "empty salt")
            err(post(app, {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1, "prompt_logprobs": 0},
                     "/v1/chat/completions"), "prompt_logprobs are unavailable", "chat")
            # cache_salt: a prompt under another salt reads from 0; the same salt again reuses
            Q = text(600, 62)
            got = []
            for salt in ("a", "b", "b", None, None):
                post(app, dict({"prompt": Q, "max_tokens": 2, "temperature": 0}, **({"cache_salt": salt} if salt else {})))
                got.append(reqs[-1].cached)
            check(got[0] == 0 and got[1] == 0 and got[2] > 0 and got[3] == 0 and got[4] > 0,
                  f"block {block}: cache_salt a, b, b, none, none → cached {got} (want 0, 0, > 0, 0, > 0)")
            # ignore_eos: the model copies its prompt's text past an end token
            body = text(5, 63)
            E = text(40, 64) + text(4, 65) + body + [EOS] + text(20, 66) + text(4, 65)
            x = post(app, {"prompt": E, "max_tokens": 12, "temperature": 0})
            y = post(app, {"prompt": E, "max_tokens": 12, "temperature": 0, "ignore_eos": True})
            check(x["choices"][0]["finish_reason"] == "stop" and x["usage"]["completion_tokens"] == len(body) + 1 and
                  y["choices"][0]["finish_reason"] == "length" and y["usage"]["completion_tokens"] == 12 and
                  y["choices"][0]["text"].startswith(x["choices"][0]["text"] + f"{EOS} "),
                  f"block {block}: ignore_eos: without {x['choices'][0]['finish_reason']} {x['usage']['completion_tokens']} · "
                  f"with {y['choices'][0]['finish_reason']} {y['usage']['completion_tokens']} {y['choices'][0]['text']!r}")
            R.stop()
        R = Run(slots=1, eng=type("_NoLpGlp", (_Without,), {"WITHOUT": _NoLp.WITHOUT + _NoGlp.WITHOUT})("rank0"))
        app = A.build(_IdChat(), R.s, "fake/model", 8192)
        err(post(app, {"prompt": P, "max_tokens": 1, "echo": True, "logprobs": 1}), "logprobs are unavailable",
            "no prompt_lp: echo form")
        err(post(app, {"prompt": P, "max_tokens": 1, "prompt_logprobs": 0}), "prompt_logprobs are unavailable",
            "no prompt_lp: prompt_logprobs")
        ok = post(app, {"prompt": P[:50], "max_tokens": 3})
        check(isinstance(ok, dict) and ok["choices"][0]["logprobs"] is None, "no prompt_lp: a plain request")
        R.stop()


# ---- vLLM's fields beyond sampling: stop_token_ids, min_tokens, logit_bias, response_format, the reply's log-probs ---
class _FakeJson:
    """a stand-in for grammar.JsonGuide: the answer must be exactly seq, then EOS (matcher: from the first draw; arm:
    after think_end — a FakeGM that takes no trigger token); schemas: what each request asked"""

    def __init__(self, seq):
        self.seq, self.made, self.schemas = list(seq), [], []

    def _new(self):
        self.made.append(FakeGM(self.seq, EOS, []))
        return self.made[-1]

    def matcher(self, schema):
        self.schemas.append(schema)
        return self._new()

    def arm(self, schema, trig, outside_thinking=False):
        self.schemas.append(schema)
        return types.SimpleNamespace(trig=trig, outside_thinking=outside_thinking, new=self._new)


class _IdDetok:
    """the stand-in incremental detokeniser of _IdChat's text"""

    def __init__(self, chat):
        self.chat = chat

    def add(self, ids):
        return self.chat.decode(ids)

    def flush(self):
        return ""


class _LpChat(_IdChat):
    """the stand-in chat for the chat endpoint's checks: the prompt set on it, thinking as set (reasoning), think_end"""
    think_end, reasoning = THINK_END, False

    def __init__(self, prompt):
        self.prompt = list(prompt)

    def render(self, msgs, tl, thinking, level, kw):
        return types.SimpleNamespace(reasoning=self.reasoning, media=())

    def encode_chat(self, rd):
        return list(self.prompt)


def scene_api():
    """vLLM's fields beyond sampling, on the scheduler and through the HTTP front (plain decoding and draft rounds):
    stop_token_ids ends the reply at the token (a draft that is one ends the round); min_tokens draws the end tokens and
    stop_token_ids out under a mask until the reply has that many (one mask a verify row for the rows the ban covers, no
    copy round while it lasts, no mask left pending) and the tokens before it are the plain reply's; logit_bias set on
    the slot before its first draw and cleared when it leaves; the reply's log-probabilities — each sent token's record
    from its draw (the fake engine's glp_fake at its position), None for the server's forced opening, a forced
    </think>'s record the drawn token's — as chat logprobs (content, top_logprobs: the token first, then its row's top)
    and /v1/completions logprobs (no echo; echo with max_tokens > 1), streamed chunks = the whole reply's; response_format
    json_object / json_schema (a stand-in guide): the answer is the grammar's, with thinking from the token after
    </think>; an engine without the calls (no tok_lp / logit_bias, no spec_mask) and a server without the guide keep
    the 400s; requests that send none of the fields make none of the calls"""
    import asyncio
    import json
    from fake_engine import glp_fake

    def post(app, b, path="/v1/completions"):
        return asyncio.run(app.routes[path](_HttpReq(b)))

    def events(app, b, path):
        async def go():
            resp = await app.routes[path](_HttpReq(dict(b, stream=True)))
            return [json.loads(x[6:]) async for x in resp.body if x.startswith("data: {")]
        return asyncio.run(go())

    def err(resp, text, name):
        e = resp.body.get("error", {}) if not isinstance(resp, dict) and isinstance(resp.body, dict) else {}
        check(getattr(resp, "status_code", 200) == 400 and text in e.get("message", ""),
              f"{name}: want 400 with {text!r}, got {getattr(resp, 'status_code', 200)} {e.get('message', resp)!r:.160}")

    body = text(5, 81)
    E = text(40, 82) + text(4, 83) + body + [EOS] + text(30, 84) + text(4, 83)  # the model copies body, then EOS
    C = chat(300, 86)
    seq = text(6, 85)
    for block, copy in ((0, False), (4, True)):
        tag = f"block {block}"
        # ---- the scheduler
        R = Run(block=block, copy=copy)
        plain = R.ask(E, 20).wait()
        check(plain.out == body and plain.fin == "stop", f"{tag}: the plain reply {plain.out} · {plain.fin}")
        n0 = len(R.eng.log)
        ign = R.ask(E, 30, ignore_eos=True).wait()  # (without min_tokens: its copy rounds run)
        cp_free = sum(1 for n, _ in R.eng.log[n0:] if n == "spec_copy")
        # stop_token_ids: body[2] ends the reply (not sent, counted)
        st = R.ask(E, 20, stop_ids=frozenset({body[2]})).wait()
        check(st.out == body[:2] and st.fin == "stop" and st.r.n_out == 3, f"{tag}: stop_token_ids → {st.out} · "
              f"{st.fin} · n_out {st.r.n_out}")
        # min_tokens: the EOS draw banned (the fake's masked draw: the smallest allowed id, 0), the tokens before it the
        # plain reply's; with stop_token_ids body[2] banned too below min_tokens
        n0, g0 = len(R.eng.log), sum(R.eng.gm_drawn.values())
        mn = R.ask(E, 20, min_tok=len(body) + 4).wait()
        check(mn.out[:len(body)] == body and mn.out[len(body)] == 0 and EOS not in mn.out[:len(body) + 4] and
              len(mn.out) >= len(body) + 4, f"{tag}: min_tokens → {mn.out[:12]} · {mn.fin}")
        check(sum(R.eng.gm_drawn.values()) - g0 >= len(body) + 1, f"{tag}: min_tokens: "
              f"{sum(R.eng.gm_drawn.values()) - g0} masked draws for {len(body) + 4} banned tokens")
        ms = R.ask(E, 20, min_tok=4, stop_ids=frozenset({body[2]})).wait()
        check(ms.out[:2] == body[:2] and ms.out[2] == 0 and body[2] not in ms.out[:4] and EOS not in ms.out[:4],
              f"{tag}: min_tokens + stop_token_ids → {ms.out[:8]}")
        # min_tokens over the whole reply: no copy round for it (an ignore_eos reply of the same prompt had some)
        n0 = len(R.eng.log)
        mall = R.ask(E, 30, min_tok=30, ignore_eos=True, stop_ids=frozenset({EOS})).wait()
        cp = sum(1 for n, _ in R.eng.log[n0:] if n == "spec_copy")
        check(len(mall.out) == 30 and mall.fin == "length" and cp == 0 and (not copy or cp_free > 0),
              f"{tag}: min_tokens 30: {len(mall.out)} tokens · {mall.fin} · {cp} copy rounds while banned "
              f"({cp_free} without)")
        check(not R.eng.gmask, f"{tag}: masks left pending {R.eng.gmask}")
        # logit_bias: +100 on X — every draw X (the stand-in); set before the slot's first draw, cleared at the end
        X = text(1, 87)[0]
        n0 = len(R.eng.log)
        lb = R.ask(E, 8, bias=([X], [100.0])).wait()
        log = [(n, a) for n, a in R.eng.log[n0:] if n in ("logit_bias", "run", "spec_begin")]
        check(lb.out == [X] * 8 and log[0] == ("logit_bias", (lb.r.slot.i, [X], [100.0])) and
              log[-1] == ("logit_bias", (lb.r.slot.i, [], [])), f"{tag}: logit_bias → {lb.out} · calls {log[:2]} … "
              f"{log[-1:]}")
        # the reply's log-probabilities: every sent token's record (the fake's at its position)
        g = R.ask(E, 20, glp=2).wait()
        want = [(t,) + tuple(x[:3]) for t, x in ((t, glp_fake(len(E) + i, t, 2)) for i, t in enumerate(g.out))]
        got = [x[:4] if x else None for x in g.r.glp_out]
        check(g.out == body and got == [(w[0], w[1], w[2], list(w[3])[:2]) for w in want],
              f"{tag}: glp records {got[:2]} (want {want[:2]})")
        # forced: thinking off, a named call (the opening ended the prompt: no draw — None), then the grammar's call
        cb = text(6, 88) + [CALL_END]
        f1 = R.ask(C + CALL, 40, prefix_out=list(CALL), n_prompt=len(C), stop_tok=CALL_END,
                   gm=FakeGM(CALL + cb, EOS, CALL), glp=1).wait()
        check(f1.out == CALL + cb and f1.r.glp_out[:2] == [None, None] and all(f1.r.glp_out[2:]) and
              len(f1.r.glp_out) == len(f1.out), f"{tag}: forced opening: {f1.out[:4]} · records "
              f"{[x and x[0] for x in f1.r.glp_out[:4]]}")
        # thinking budget (4: </think> in place of the 4th token): its record is the drawn token's
        f2 = R.ask(C, 12, thinking=True, budget=4, glp=0).wait()
        check(f2.out[3] == THINK_END and f2.r.glp_out[3] and f2.r.glp_out[3][0] != THINK_END,
              f"{tag}: budget: {f2.out[:6]} · record {f2.r.glp_out[3]}")
        # response_format with thinking (After): free thinking, the forced </think>, then the grammar's answer
        J = _FakeJson(seq)
        rf = R.ask(C, 40, thinking=True, budget=3, gm_arm=J.arm({"type": "object"}, THINK_END)).wait()
        check(rf.out[2] == THINK_END and rf.out[3:] == seq and rf.fin == "stop" and len(J.made) == 1 and
              J.made[0].done, f"{tag}: response_format after thinking → {rf.out[:12]} · {rf.fin}")
        R.stop()
        # ---- the HTTP front
        with _app(_TextParser) as A:
            A.Detok = _IdDetok
            R = Run(block=block, copy=copy)
            reqs, submit = [], R.s.submit
            R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
            app = A.build(_IdChat(), R.s, "fake/model", 8192, vocab=fake_engine.VOCAB, jguide=_FakeJson(seq))
            # completions logprobs 2 (no echo)
            c = post(app, {"prompt": E, "max_tokens": 20, "temperature": 0, "logprobs": 2})
            L, out = c["choices"][0]["logprobs"], reqs[-1].glp_out
            toks = [x[0] for x in out]
            offs = [sum(len(f"{t} ") for t in body[:i]) for i in range(len(body))]
            check(toks == body and L["tokens"] == [f"{t} " for t in body] and L["text_offset"] == offs and
                  L["token_logprobs"] == [glp_fake(len(E) + i, t, 2)[0] for i, t in enumerate(body)],
                  f"{tag}: completions logprobs {L['token_logprobs'][:2]} · tokens {L['tokens'][:2]} · offsets "
                  f"{L['text_offset'][:3]}")
            tl0 = L["top_logprobs"][0]
            check(list(tl0)[0] == f"{body[0]} " and 1 <= len(tl0) <= 3, f"{tag}: completions top_logprobs {tl0}")
            ev = events(app, {"prompt": E, "max_tokens": 20, "temperature": 0, "logprobs": 2}, "/v1/completions")
            sl = {k: sum((x["choices"][0]["logprobs"][k] for x in ev if x["choices"] and x["choices"][0]["logprobs"]), [])
                  for k in ("tokens", "token_logprobs", "text_offset")}
            check(sl == {k: L[k] for k in sl}, f"{tag}: streamed completions logprobs {sl['tokens'][:3]} (whole: "
                                               f"{L['tokens'][:3]})")
            # echo + logprobs 1 with max_tokens 4: the prompt's rows, then the reply's tokens from their draws
            e = post(app, {"prompt": E, "max_tokens": 4, "temperature": 0, "echo": True, "logprobs": 1})
            EL = e["choices"][0]["logprobs"]
            check(len(EL["tokens"]) == len(E) + 4 and EL["token_logprobs"][len(E):] ==
                  [glp_fake(len(E) + i, t, 1)[0] for i, t in enumerate(body[:4])],
                  f"{tag}: echo + logprobs, max_tokens 4: {len(EL['tokens'])} tokens, reply's "
                  f"{EL['token_logprobs'][len(E):]}")
            # response_format json_object / json_schema: the text is the grammar's, then the end
            j = post(app, {"prompt": E, "max_tokens": 20, "response_format": {"type": "json_object"}})
            j2 = post(app, {"prompt": E, "max_tokens": 20, "response_format": {"type": "json_schema", "json_schema": {
                "name": "x", "schema": {"type": "array"}}}})
            check(j["choices"][0]["text"] == "".join(f"{t} " for t in seq) and j["choices"][0]["finish_reason"] ==
                  "stop" and j2["choices"][0]["text"] == j["choices"][0]["text"] and
                  app is not None, f"{tag}: response_format → {j['choices'][0]['text']!r} · {j2['choices'][0]!r:.80}")
            err(post(app, {"prompt": E, "max_tokens": 2, "response_format": {"type": "json_schema"}}),
                "needs json_schema.schema", "json_schema without a schema")
            err(post(app, {"prompt": E, "max_tokens": 2, "response_format": {"type": "regex"}}),
                "response_format json_object / json_schema is unavailable", "another type")
            R.stop()
            # the chat endpoint: logprobs + top_logprobs, streamed = whole; response_format with thinking
            R = Run(block=block, copy=copy)
            ch = _LpChat(E)
            J = _FakeJson(seq)
            app = A.build(ch, R.s, "fake/model", 8192, vocab=fake_engine.VOCAB, jguide=J)
            b = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 20, "temperature": 0, "logprobs": True,
                 "top_logprobs": 2}
            w = post(app, b, "/v1/chat/completions")
            LC = w["choices"][0]["logprobs"]["content"]
            check([x["token"] for x in LC] == [f"{t} " for t in body] and
                  [x["logprob"] for x in LC] == [glp_fake(len(E) + i, t, 2)[0] for i, t in enumerate(body)] and
                  all(len(x["top_logprobs"]) == 2 and x["top_logprobs"][0]["token"] == x["token"] and
                      x["bytes"] == list(x["token"].encode()) for x in LC),
                  f"{tag}: chat logprobs {LC[:1]}")
            ev = events(app, b, "/v1/chat/completions")
            LS = sum((x["choices"][0]["logprobs"]["content"] for x in ev if x["choices"] and
                      x["choices"][0].get("logprobs")), [])
            check(LS == LC, f"{tag}: streamed chat logprobs {[x['token'] for x in LS]} (whole: "
                            f"{[x['token'] for x in LC]})")
            check("logprobs" not in post(app, dict(b, logprobs=False, top_logprobs=0), "/v1/chat/completions")[
                "choices"][0], f"{tag}: logprobs false: a logprobs key")
            err(post(app, dict(b, logprobs=False), "/v1/chat/completions"), "`logprobs` must be set to true",
                "top_logprobs without logprobs")
            err(post(app, dict(b, top_logprobs=21), "/v1/chat/completions"), "greater than max allowed", "top 21")
            ch.prompt, ch.reasoning = C, True
            t = post(app, {"messages": [{"role": "user", "content": "x"}], "max_tokens": 40, "temperature": 0,
                           "thinking_token_budget": 3, "response_format": {"type": "json_object"}},
                     "/v1/chat/completions")
            check(t["choices"][0]["message"]["content"].endswith("".join(f"{x} " for x in seq)) and
                  J.schemas == [{"type": "object"}] and J.made and J.made[-1].done,
                  f"{tag}: chat response_format with thinking → {t['choices'][0]['message']['content']!r}")
            R.stop()
    # no calls behind the fields: the 400s stay; a request that sends none of them makes none of the calls
    with _app(_TextParser) as A:
        R = Run(eng=_NoGlp("rank0"), vocab=0)
        app = A.build(_LpChat(E), R.s, "fake/model", 8192, vocab=fake_engine.VOCAB)
        msgs = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 4}
        for k, v, text_ in (("logprobs", True, "logprobs are unavailable"), ("logit_bias", {"5": 1}, "logit_bias is "
                            "unavailable"), ("min_tokens", 2, "min_tokens is unavailable"),
                            ("response_format", {"type": "json_object"}, "response_format json_object")):
            err(post(app, dict(msgs, **{k: v}), "/v1/chat/completions"), text_, f"no call: {k}")
        err(post(app, {"prompt": E, "max_tokens": 2, "logprobs": 1}), "logprobs are unavailable", "no call: completions")
        x = post(app, dict(msgs, stop_token_ids=[body[2]]), "/v1/chat/completions")
        check(x["choices"][0]["message"]["content"] == "".join(f"{t} " for t in body[:2]),
              f"no call: stop_token_ids (server-side) → {x['choices'][0]['message']['content']!r}")
        R.stop()
        R = Run()
        app = A.build(_LpChat(E), R.s, "fake/model", 8192, vocab=fake_engine.VOCAB, jguide=_FakeJson(seq))
        post(app, dict(msgs, max_tokens=20), "/v1/chat/completions")
        post(app, {"prompt": E, "max_tokens": 20})
        used = sorted({n for n, _ in R.eng.log if n in ("tok_lp", "logit_bias", "spec_mask")})
        check(not used, f"plain requests made {used}")
        R.stop()


# ---- memory below the floor: reclaim, a bounded wait, then 503 -------------------------------------------------------
class _TextParser:
    """the stand-in parser: every token as content"""

    def __init__(self, *a, **kw):
        pass

    def feed(self, toks, final=False):
        return [("content", f"{t} ") for t in toks]


class _TextChat:
    """the stand-in chat module's renderer: every request is the same prompt"""
    defaults = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}

    def __init__(self, prompt):
        self.prompt = list(prompt)

    def template_kwargs(self, b):
        return {}

    def render(self, msgs, tl, thinking, level, kw):
        return types.SimpleNamespace(reasoning=False, media=())

    def encode_chat(self, rd):
        return list(self.prompt)


def _http(app, stream=False, mt=8):
    """one chat request through the stand-in HTTP front → (the response — streamed: (response, its data events) —,
    seconds it took)"""
    import asyncio
    import json
    b = {"messages": [{"role": "user", "content": "x"}], "max_tokens": mt, "temperature": 0, "stream": stream}

    async def go():
        resp = await app.routes["/v1/chat/completions"](_HttpReq(b))
        if not stream:
            return resp
        return resp, [json.loads(x[6:]) async for x in resp.body if x.startswith("data: {")]
    t0 = time.time()
    out = asyncio.run(go())
    return out, time.time() - t0


def _refused(resp, dt, wait_s, mem, name):
    """resp: the HTTP front's 503 for a request refused after wait_s below the floor (4 GiB), the memory mem"""
    err = (resp.body or {}).get("error", {}) if isinstance(resp.body, dict) else {}
    msg = err.get("message", "")
    check(resp.status_code == 503 and err.get("code") == 503 and resp.headers.get("Retry-After") == "1",
          f"{name}: HTTP {resp.status_code} {err} · headers {resp.headers} (want 503, Retry-After 1)")
    check(f"MemAvailable rank0 {mem:.1f}" in msg and "floor of 4 GiB" in msg and "server.memory_floor_gib" in msg,
          f"{name}: the message does not name the memory and the floor: {msg!r}")
    check(wait_s <= dt < wait_s + 2.0, f"{name}: answered after {dt:.2f} s (memory_wait_seconds {wait_s})")


def scene_front():
    """the [req] line's note on the HTTP front's part: a slow body read, a slow prompt build, neither"""
    import asyncio
    import scheduler as SC

    class SlowBody(_HttpReq):
        async def body(self):
            await asyncio.sleep(0.5)  # (a client's upload that stalls)
            return self.b

    class SlowChat(_TextChat):
        slow = 0.0

        def encode_chat(self, rd):
            time.sleep(self.slow)  # (render + tokenize in the prep thread)
            return list(self.prompt)

    note0 = SC.FRONT_NOTE_S
    SC.FRONT_NOTE_S = 0.3
    try:
        with _app(_TextParser) as A:
            R = Run(slots=1)
            ch = SlowChat(chat(200, 61))
            app = A.build(ch, R.s, "fake/model", 8192)
            b = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 4, "temperature": 0}

            async def go(req):
                return await app.routes["/v1/chat/completions"](req)
            asyncio.run(go(SlowBody(b)))
            ch.slow = 0.5
            asyncio.run(go(_HttpReq(b)))
            ch.slow = 0.0
            asyncio.run(go(_HttpReq(b)))
            R.stop()
    finally:
        SC.FRONT_NOTE_S = note0
    reqs = [x for x in LINES if x.startswith("[req] #")]
    check(len(reqs) == 3, f"[req] lines: {reqs}")
    import re
    got = [re.search(r"queued ([0-9.]+) s after it came in \(body read ([0-9.]+) s, prompt made ([0-9.]+) s\)", x)
           for x in reqs]
    w = [tuple(float(v) for v in g.groups()) if g else None for g in got]
    check(w[0] is not None and w[0][0] >= 0.5 and w[0][1] >= 0.5 and w[0][2] < 0.2,
          f"a slow body: {reqs[0]!r} (want queued ≥ 0.5 s, body ≥ 0.5 s, prompt < 0.2 s)")
    check(w[1] is not None and w[1][0] >= 0.5 and w[1][1] < 0.2 and w[1][2] >= 0.5,
          f"a slow prompt build: {reqs[1]!r} (want queued ≥ 0.5 s, body < 0.2 s, prompt ≥ 0.5 s)")
    check(w[2] is None and "came in" not in reqs[2], f"a quick request has a note: {reqs[2]!r}")


def scene_reclaim():
    """low memory → mem_reclaim → placed when it brings the memory back"""
    R = Run(slots=1, wait_s=5.0)
    R.kv.reclaim_s = 0.1
    R.eng.mem = 3.0  # below the floor (4 GiB); nothing to give back yet
    time.sleep(0.3)
    n = len(R.calls("mem_reclaim"))
    check(R.kv.low and n == 1, f"low {R.kv.low}, mem_reclaim ×{n} (want 1: the watch turned low, no request waits)")
    c = R.ask(chat(300, 53), 20)
    time.sleep(0.3)
    check(c.r.state == "wait" and not c.out, f"low memory: state {c.r.state}")
    R.eng.reclaim = 2.0  # what the engine can rebuild (its graphs): the next reclaim brings 5 GiB
    c.wait()
    check(c.fin == "length" and len(c.out) == 20 and c.r.t_place is not None, f"after the reclaim: {c.fin} {len(c.out)}")
    check(not R.kv.low and R.kv.refused == 0 and R.eng.mem == 5.0 and len(R.calls("mem_reclaim")) >= 2,
          f"low {R.kv.low} · refused {R.kv.refused} · mem {R.eng.mem} · mem_reclaim ×{len(R.calls('mem_reclaim'))}")
    check(any("[mem] reclaim · freed rank0 +2.00 · rank1 +2.00 GiB" in x and "above the floor" in x for x in LINES),
          "no [mem] reclaim line with the GiB freed per rank and the memory after")
    R.stop()


def scene_hard():
    """server.memory_hard_floor_gib 2 under the floor 4: wait above it, 503 at once below it, placed again above"""
    for bad in (4.0, 5.0, -1.0):  # (checked before the engine is read)
        try:
            KvGuard(None, 8192, 512, 4.0, 2, hard_gib=bad)
            ok = False
        except ValueError:
            ok = True
        check(ok, f"hard floor {bad} with the floor 4: not refused")
    with _app(_TextParser) as A:
        R = Run(slots=2, wait_s=5.0, hard=2.0)
        R.eng.delay = 0.002  # (a reply that runs for the whole scene)
        a = R.ask(chat(300, 51), 100000)
        t0 = time.time()
        while not a.out and time.time() - t0 < WAIT_S:
            time.sleep(0.005)
        R.eng.mem = 3.0  # below the floor, above the hard floor: as before (waits)
        time.sleep(0.3)
        b = R.ask(chat(200, 52), 20)
        time.sleep(0.3)
        check(R.kv.low and not R.kv.hard_low and b.r.state == "wait" and b.fin is None,
              f"between the floors: low {R.kv.low} hard {R.kv.hard_low} · b {b.r.state} {b.fin} (want waiting)")
        R.eng.mem = 1.5  # below the hard floor: the waiting request ends now, not after memory_wait_seconds
        t0 = time.time()
        b.wait(3.0)
        check(b.fin == "error" and "hard floor of 2 GiB" in (b.r.error or "") and time.time() - t0 < 1.0,
              f"b: {b.fin} after {time.time() - t0:.2f} s · {b.r.error!r} (want 503 at once, the hard floor named)")
        app = A.build(_TextChat(chat(200, 53)), R.s, "fake/model", 8192)
        resp, dt = _http(app)
        err = (resp.body or {}).get("error", {}) if isinstance(resp.body, dict) else {}
        check(resp.status_code == 503 and "server.memory_hard_floor_gib" in err.get("message", "") and dt < 1.0 and
              resp.headers.get("Retry-After") == "1", f"HTTP {resp.status_code} after {dt:.2f} s · {err}")
        h, mtx = R.kv.health()["memory"], R.kv.metrics()
        check(h.get("hard_floor_gib") == 2.0 and not h["admitting"] and "mem_hard_low 1" in mtx,
              f"/health {h} · /metrics mem_hard_low {'mem_hard_low 1' in mtx}")
        check(a.fin is None and a.r.state == "decode" and a.out, f"the running reply: {a.fin} {a.r.state}")
        check(any("below the hard floor 2 GiB" in x and "503" in x for x in LINES), "no [mem] line for the hard floor")
        R.eng.mem = 100.0
        time.sleep(0.3)  # (the next reading: until then the last one stands, as the Retry-After says)
        c = R.ask(chat(200, 54), 10)
        c.wait()
        check(c.fin == "length" and len(c.out) == 10, f"above again: {c.fin} {len(c.out)}")
        check(any("above the hard floor again" in x for x in LINES) and R.kv.refused == 2,
              f"no [mem] line back above the hard floor, or refused {R.kv.refused} (want 2)")
        a.r.cancelled = True
        a.wait()
        R.stop()


def scene_mem503():
    """low memory that does not come back: 503 + Retry-After after memory_wait_seconds; the running request goes on"""
    with _app(_TextParser) as A:
        R = Run(slots=2, wait_s=0.5)
        R.eng.delay = 0.002  # (a reply that runs for the whole scene)
        a = R.ask(chat(300, 51), 100000)
        t0 = time.time()
        while not a.out and time.time() - t0 < WAIT_S:
            time.sleep(0.005)
        R.eng.mem = 1.0  # below the floor; mem_reclaim gives nothing back
        time.sleep(0.3)
        check(R.kv.low, "the watch did not turn low")
        app = A.build(_TextChat(chat(200, 52)), R.s, "fake/model", 8192)
        resp, dt = _http(app)
        _refused(resp, dt, 0.5, 1.0, "not streamed")
        (resp, evs), dt = _http(app, stream=True)
        e = evs[-1].get("error", {}) if evs else {}
        check(e.get("code") == 503 and "MemAvailable rank0 1.0" in e.get("message", "") and 0.5 <= dt,
              f"streamed: events {evs[-2:]} after {dt:.2f} s (want an error event, code 503)")
        check(a.fin is None and a.r.state == "decode" and a.out, f"the running request: {a.fin} {a.r.state}")
        check(R.kv.refused == 2 and len(R.calls("mem_reclaim")) == 1,
              f"refused {R.kv.refused} · mem_reclaim ×{len(R.calls('mem_reclaim'))} (want 2 · 1)")
        check(sum(1 for x in LINES if x.startswith("[mem] #") and "503" in x) == 2, "no [mem] line per refused request")
        a.r.cancelled = True
        a.wait()
        R.eng.mem = 100.0
        R.stop()


def scene_idlerecl():
    """server.memory_idle_reclaim_s: after an idle spell the engine's mem_reclaim once (a [mem] reclaim · idle line), not
    while a request runs, again after the next request's idle spell; 0 (the default) never above the floor; an engine
    without the call: nothing"""
    R = Run(slots=1, idle=0.4)
    t0 = time.time()
    while not R.calls("mem_reclaim") and time.time() - t0 < 3.0:  # (the idle spell from the start)
        time.sleep(0.02)
    n0 = len(R.calls("mem_reclaim"))
    check(n0 == 1, f"idle after the start: mem_reclaim ×{n0} (want 1)")
    R.eng.reclaim = 0.5
    R.eng.delay = 0.002  # (a reply that runs longer than the idle spell)
    c = R.ask(chat(300, 61), 400)
    t1 = time.time()
    while not c.out and time.time() - t1 < WAIT_S:
        time.sleep(0.005)
    time.sleep(0.6)
    n1 = len(R.calls("mem_reclaim"))
    check(c.fin is None and n1 == n0, f"while a reply runs: mem_reclaim ×{n1 - n0} (want 0)")
    c.wait()
    R.eng.delay = 0.0
    time.sleep(0.2)
    check(len(R.calls("mem_reclaim")) == n0, "a reclaim before the idle spell passed")
    time.sleep(0.6)
    n2 = len(R.calls("mem_reclaim"))
    check(n2 == n0 + 1 and R.kv.idle_reclaims == 2, f"after the reply + idle: mem_reclaim ×{n2 - n0} (want 1), "
                                                     f"idle reclaims {R.kv.idle_reclaims}")
    time.sleep(0.6)
    check(len(R.calls("mem_reclaim")) == n2, "a second reclaim in the same idle spell")
    check(any("[mem] reclaim · idle 0.4 s · freed rank0 +0.50 · rank1 +0.50 GiB" in x and "above the floor" in x
              for x in LINES), "no [mem] reclaim · idle line with the GiB freed per rank")
    R.stop()
    R = Run(slots=1)  # (the default 0: never above the floor)
    time.sleep(0.5)
    c = R.ask(chat(200, 62), 20)
    c.wait()
    time.sleep(0.5)
    check(not R.calls("mem_reclaim") and R.kv.idle_reclaims == 0, f"idle 0: mem_reclaim ×{len(R.calls('mem_reclaim'))}")
    R.stop()
    R = Run(slots=1, idle=0.2, eng=_NoReclaim("rank0"))  # (a binding without the call)
    time.sleep(0.6)
    check(R.kv.reclaims == 0 and R.kv.idle_reclaims == 0 and not R.kv.low, f"no mem_reclaim: reclaims {R.kv.reclaims}")
    R.stop()


def scene_idlepoll():
    """kvguard IDLE_POLL_S: idle above the floors no memory read (each one wakes the transport proxies); a request reads
    at once in the pass that places it — below the floor it waits, placed when the memory is back"""
    R = Run(slots=1, poll_s=0.05)
    R.kv.idle_poll_s = 60.0
    time.sleep(0.3)  # (the start's read done)
    n0 = len(R.calls("mem_free"))
    time.sleep(0.5)
    n1 = len(R.calls("mem_free"))
    check(n1 == n0, f"idle: mem_free ×{n1 - n0} in 0.5 s (want 0)")
    R.eng.mem = 1.0  # below the floor (4 GiB) while idle: not read yet
    c = R.ask(chat(300, 63), 10)
    time.sleep(0.3)
    check(len(R.calls("mem_free")) > n1 and c.r.state == "wait" and not c.out,
          f"a request after idle: mem_free ×{len(R.calls('mem_free')) - n1}, state {c.r.state} (want read, wait)")
    R.eng.mem = 100.0
    c.wait()
    check(c.fin == "length" and len(c.out) == 10, f"after the memory came back: {c.fin} {len(c.out)}")
    R.stop()


class _NoReclaim(FakeEngine):
    """a binding without the optional mem_reclaim"""

    def __getattribute__(self, n):
        if n == "mem_reclaim":
            raise AttributeError(n)
        return super().__getattribute__(n)


def scene_noreclaim():
    """an engine without mem_reclaim: the wait, then 503; placed once the memory is back"""
    with _app(_TextParser) as A:
        R = Run(slots=1, wait_s=0.3, eng=_NoReclaim("rank0"))
        R.kv.reclaim_s = 0.0
        R.eng.mem = 2.0
        time.sleep(0.2)
        app = A.build(_TextChat(chat(200, 54)), R.s, "fake/model", 8192)
        resp, dt = _http(app)
        _refused(resp, dt, 0.3, 2.0, "no mem_reclaim")
        check(R.kv.reclaims == 0 and not R.calls("mem_reclaim"), f"reclaims {R.kv.reclaims}")
        R.eng.mem = 100.0
        time.sleep(0.2)
        resp, dt = _http(app)
        check(isinstance(resp, dict) and resp["choices"][0]["finish_reason"] == "length",
              f"memory back: {getattr(resp, 'status_code', '')} {getattr(resp, 'body', resp)}")
        R.stop()


def scene_align():
    """server/model.py CKPT_ALIGN = 2 (GLM-5.3's prefill row pairs): every prompt cut — chunk ends, the prompt-end
    checkpoint before the last rows, planned points — at an even position; the same tokens as without it"""
    P1 = chat(1001, 41)                      # odd length: the prompt-end point is the even one below len − 1
    P2 = chat(777, 42)
    got = {}
    for A in (1, 2):
        R = Run(slots=2, chunk=256, every=256, checkpoints=16, align=A)
        c1 = R.ask(P1, 30).wait()
        c2 = R.ask(P2, 30).wait()
        nxt = P1 + c1.out + chat(301, 43, 1)  # a next turn on the same slot, then an edited one (a checkpoint below)
        c3 = R.ask(nxt, 20).wait()
        c4 = R.ask(nxt[:len(nxt) - 150] + chat(91, 44, 1), 20).wait()
        R.stop()
        got[A] = [c.out for c in (c1, c2, c3, c4)]
        if A == 2:
            fills = [a for a in R.calls("fill") if a[0] == iface.PROMPT]  # (INJECT fills: decode-kind rows)
            check(fills, "align: no prompt chunks ran")
            for kind, ids, pos, slot, ss, nxt_ in fills:
                check((pos[-1] + 1) % 2 == 0, f"align: a prompt chunk ends at odd {pos[-1] + 1} (start {pos[0]})")
            lasts = [a for n, a in R.eng.log if n in ("step", "run") and a[0] == iface.LAST]
            for a in lasts:
                check(len(a[1]) <= 2, f"align: a prompt's last step of {len(a[1])} rows (at {a[2][0]})")
            check(c3.r.reuse == "continued" and c4.r.reuse == "via checkpoint",
                  f"align: reuse {c3.r.reuse} / {c4.r.reuse}")
    for i in range(4):
        check(got[1][i] == got[2][i], f"align: request {i} tokens differ from CKPT_ALIGN 1 at {diff(got[1][i], got[2][i])}")


def scene_contalign():
    """server/model.py CONTINUE_ALIGN = 64 (Mistral 5 Flash: P2966's GDP chunk grid — a prompt step that starts inside a
    chunk gives other bits than one read of the same tokens): a slot whose history ends at its last prompt's end off the
    grid (a request that stopped on its first token) is restored from its checkpoint below and read from there, not
    continued in place; with decoded rows since, it is continued; the same tokens as CONTINUE_ALIGN 1"""
    P1 = chat(1001, 41)
    check(len(P1) % 64, "contalign: the first prompt ends on the grid")
    got = {}
    for C in (1, 64):
        R = Run(slots=1, chunk=256, every=256, checkpoints=16, align=64, cont=C)
        c1 = R.ask(P1, 1).wait()  # stops on its first token: the slot's history ends at the prompt's end
        n2 = P1 + c1.out + chat(301, 43, 1)
        c2 = R.ask(n2, 20).wait()
        n3 = n2 + c2.out + chat(211, 44, 1)  # after decoded rows: the history past the prompt's end
        c3 = R.ask(n3, 20).wait()
        R.stop()
        got[C] = [c.out for c in (c1, c2, c3)]
        check(c2.r.reuse == ("continued" if C == 1 else "via checkpoint") and c3.r.reuse == "continued",
              f"contalign {C}: reuse {c2.r.reuse} / {c3.r.reuse}")
        if C == 64:
            starts = [a[2][0] for n, a in R.eng.log if n in ("fill", "step", "run") and a[0] in (iface.PROMPT, iface.LAST)]
            check(len(P1) not in starts, f"contalign: a prompt step starts at the off-grid end {len(P1)}")
    for i in range(3):
        check(got[1][i] == got[64][i], f"contalign: request {i} tokens differ from CONTINUE_ALIGN 1 at {diff(got[1][i], got[64][i])}")


def scene_big():
    """server/model.py CHUNK_BIG (an engine that takes bigger prompt steps when it can): prompt chunks of up to
    CHUNK_BIG rows, cut at CKPT_ALIGN, the same tokens and reuse as server.chunk alone"""
    P1 = chat(1501, 51)
    got = {}
    for big in (0, 512):
        R = Run(slots=2, chunk=256, every=256, checkpoints=16, align=2, big=big)
        c1 = R.ask(P1, 30).wait()
        nxt = P1 + c1.out + chat(901, 52, 1)
        c2 = R.ask(nxt, 20).wait()
        R.stop()
        got[big] = [c1.out, c2.out]
        fills = [a for a in R.calls("fill") if a[0] == iface.PROMPT]
        top = max(len(a[1]) for a in fills)
        check(top == (big or 256), f"big {big}: the largest prompt chunk {top} rows")
        check(all((a[2][-1] + 1) % 2 == 0 for a in fills), f"big {big}: a prompt chunk ends at an odd position")
        check(c2.r.reuse == "continued", f"big {big}: reuse {c2.r.reuse}")
    for i in range(2):
        check(got[0][i] == got[512][i], f"big: request {i} tokens differ from CHUNK_BIG 0 at {diff(got[0][i], got[512][i])}")


def _drafts_by_slot(eng):
    """record the fake drafter's drafts per slot (its _draft wrapped) → {slot: [drafts, …]}"""
    out, f = {}, eng._draft

    def rec(s, last, n, extra=()):
        d = f(s, last, n, extra)
        out.setdefault(eng.slots.index(s), []).append(d)
        return d
    eng._draft = rec
    return out


def scene_pack():
    """server.prefill_pack: prompts arriving together share calls — fills of several sequences (each with its own next
    token) and LAST steps of several (each one's first token from its own logit row; plain decoding: one run) — and every
    request gets the tokens, drafts (an MTP-style drafter: its rows per sequence), checkpoints and reuse it gets with
    each prompt read alone; plain decoding, draft rounds, draft + copy rounds"""
    Ps = [chat(140, 61), chat(300, 62), chat(700, 63), chat(1700, 64, msgs=4), text(90, 65) * 2]
    kws = [{}, {}, {"temp": 0.8, "seed": 5}, {}, {}]
    E = Ps[3][:-200] + chat(150, 66, 1)  # the 1,700-token chat with another end: a checkpoint of its read restored
    got = {}
    for mode, kw in (("plain", {}), ("draft", {"block": 4, "mtp": True}), ("copy", {"block": 4, "copy": True})):
        for pack in (False, True):
            R = Run(slots=5, chunk=2048, checkpoints=32, pack=pack, **kw)
            dr = _drafts_by_slot(R.eng)
            R.eng.delay = 0.01  # (a step takes a while: the prompts are all there when the first is read)
            cs = [R.ask(p, 60, **k) for p, k in zip(Ps, kws)]
            for c in cs:
                c.wait()
            e = R.ask(E, 30).wait()
            R.stop()
            for i, c in enumerate(cs + [e]):
                check(c.fin == "length", f"{mode} pack {pack}: request {i} ended {c.fin}")
            check(e.r.reuse == "via checkpoint" and e.r.cached > 0, f"{mode} pack {pack}: resend {e.r.reuse} {e.r.cached}")
            got[pack] = ([c.out for c in cs + [e]], e.r.cached, dr, sorted(p for p, _ in R.s.slots[3].ck.values()))
            fills = [a for a in R.calls("fill") if a[0] == iface.PROMPT]
            lasts = [a for n, a in R.eng.log if n in ("step", "run") and a[0] == iface.LAST]
            many = [a for a in fills + lasts if len(a[3]) > 1]
            if not pack:
                check(not many, f"{mode}: a call of several prompts with prefill_pack off")
                continue
            check(any(len(a[3]) > 1 for a in fills) and any(len(a[3]) > 1 for a in lasts),
                  f"{mode}: packed fills {sum(len(a[3]) > 1 for a in fills)}, last steps {sum(len(a[3]) > 1 for a in lasts)}")
            check(all(len(a[1]) <= 2048 for a in fills), f"{mode}: a packed fill of {max(len(a[1]) for a in fills)} rows")
        a, b = got[False], got[True]
        for i in range(len(a[0])):
            check(b[0][i] == a[0][i], f"{mode}: request {i} tokens differ from reading alone at {diff(b[0][i], a[0][i])}")
        check(b[1] == a[1] and b[3] == a[3], f"{mode}: checkpoints {b[3]} / reuse {b[1]} (alone: {a[3]} / {a[1]})")
        if mode == "draft":
            check(b[2] == a[2], "draft: the drafter's drafts differ from reading alone (slot "
                  f"{next((s for s in a[2] if a[2][s] != b[2].get(s)), '?')})")


def scene_packrows():
    """server.prefill_pack_rows (with prefill_pack and prefill_gather_ms): a burst of three long prompts and two short
    ones — with the limit no fill takes a long prompt along (two long ones, or a short one with a long one), the two
    short ones still share their calls; without it the long ones share fills. Every request's tokens, drafts (MTP-style
    drafter) and checkpoints are the same with and without the limit."""
    Ps = [chat(700, 101 + i, msgs=2) for i in range(3)] + [chat(100, 111), chat(110, 112)]
    longs = {0, 1, 2}
    got = {}
    for lim in (0, 256):
        R = Run(slots=5, chunk=2048, checkpoints=32, pack=True, gather=300, block=4, mtp=True)
        R.s.pack_rows = lim
        dr = _drafts_by_slot(R.eng)
        R.eng.delay = 0.01
        keys = [R.s.arrive() for _ in Ps]
        cs = []
        for p, k in zip(Ps, keys):
            cs.append(R.ask(p, 40, arr=k))
            time.sleep(0.004)
        for c in cs:
            c.wait()
        R.stop()
        for i, c in enumerate(cs):
            check(c.fin == "length", f"rows {lim}: request {i} ended {c.fin}")
        who = {c.r.slot.i: i for i, c in enumerate(cs)}
        fills = [{who[s] for s in a[3]} for a in R.calls("fill") if a[0] == iface.PROMPT]
        lasts = [{who[s] for s in a[3]} for n, a in R.eng.log if n in ("step", "run") and a[0] == iface.LAST]
        if lim:
            check(not any(len(f & longs) > 1 or (f & longs and f - longs) for f in fills),
                  f"rows {lim}: a long prompt taken along in a fill: {[sorted(f) for f in fills if len(f) > 1]}")
            check(any({3, 4} <= f for f in fills + lasts),
                  f"rows {lim}: the short prompts not read together: fills {[sorted(f) for f in fills]}")
        else:
            check(any(len(f & longs) > 1 for f in fills), f"rows 0: no fill of two long prompts: {[sorted(f) for f in fills]}")
        got[lim] = ([c.out for c in cs], {who[s]: d for s, d in dr.items()},
                    [sorted(p for p, _ in c.r.slot.ck.values()) for c in cs])
    a, b = got[0], got[256]
    for i in range(len(Ps)):
        check(a[0][i] == b[0][i], f"request {i} tokens differ with prefill_pack_rows at {diff(a[0][i], b[0][i])}")
    check(a[1] == b[1], "the drafter's drafts differ with prefill_pack_rows")
    check(a[2] == b[2], f"checkpoints {b[2]} with prefill_pack_rows (without: {a[2]})")


def scene_gather():
    """server.prefill_gather_ms (with prefill_pack): a burst of five requests that came in together (Scheduler.arrive
    for each, then submitted 4 ms apart as the HTTP front hands them over) — with the window the first prompt is not read
    alone: one fill and one LAST step of all five, their first drafts by one spec_draft (spec_begin without drafts);
    also while another reply decodes (its rounds run while the read waits); every request's tokens, drafts (MTP-style
    drafter) and checkpoints = without the window (the first read alone, today's calls); plain decoding and draft
    rounds. A lone request does not wait; an arrival that never comes holds a read the window at most."""
    Ps = [chat(140 + 7 * i, 80 + i) for i in range(5)]
    A = chat(200, 90)  # the reply already running (busy)
    for mode, kw in (("draft", {"block": 4, "mtp": True}), ("plain", {})):
        for busy in (False, True):
            got = {}
            for g in (0, 300):
                R = Run(slots=6, chunk=2048, checkpoints=32, pack=True, gather=g, **kw)
                dr = _drafts_by_slot(R.eng) if kw else {}
                R.eng.delay = 0.01  # (a step takes a while)
                a = R.ask(A, 150) if busy else None
                while a is not None and not a.out:
                    time.sleep(0.005)
                n0 = len(R.eng.log)
                keys = [R.s.arrive() for _ in Ps]
                check((keys[0] is None) == (g == 0), f"{mode} gather {g}: arrive → {keys[0]}")
                cs = []
                for p, k in zip(Ps, keys):
                    cs.append(R.ask(p, 40, arr=k))
                    time.sleep(0.004)
                for c in cs + ([a] if a else []):
                    c.wait()
                R.stop()
                tag, sl = f"{mode} {'busy' if busy else 'idle'} gather {g}", sorted(c.r.slot.i for c in cs)
                log = R.eng.log[n0:]
                fills = [x for n, x in log if n == "fill" and x[0] == iface.PROMPT and set(x[3]) <= set(sl)]
                lasts = [x for n, x in log if n in ("step", "run") and x[0] == iface.LAST]
                if g:
                    check(len(fills) == 1 and sorted(fills[0][3]) == sl and len(lasts) == 1 and sorted(lasts[0][3]) == sl,
                          f"{tag}: fills {[x[3] for x in fills]}, LAST steps {[x[3] for x in lasts]} (one each of {sl})")
                else:
                    check(len(fills) > 1 and (busy or len(fills[0][3]) == 1),
                          f"{tag}: fills {[x[3] for x in fills]} (without the window: the burst in several fills, idle "
                          "the first prompt alone)")
                if kw:
                    begins = [x for n, x in log if n == "spec_begin"]
                    one = [x[0] for n, x in log if n == "spec_draft"]
                    check(all(x[-1] == (not g) for x in begins) and (sorted(sl) in [sorted(s) for s in one]) == bool(g),
                          f"{tag}: spec_begin drafts {[x[-1] for x in begins]}, spec_draft {one}")
                got[g] = ([c.out for c in cs] + ([a.out] if a else []), dr,
                          [sorted(p for p, _ in R.s.slots[i].ck.values()) for i in sl])
                for i, c in enumerate(cs):
                    check(c.fin == "length", f"{tag}: request {i} ended {c.fin}")
            x, y = got[0], got[300]
            for i in range(len(x[0])):
                check(x[0][i] == y[0][i], f"{mode} busy {busy}: request {i} tokens differ at {diff(x[0][i], y[0][i])}")
            check(x[1] == y[1], f"{mode} busy {busy}: the drafts differ (slot "
                  f"{next((s for s in x[1] if x[1][s] != y[1].get(s)), '?')})")
            check(x[2] == y[2], f"{mode} busy {busy}: checkpoints {y[2]} (without the window {x[2]})")
    # a lone request reads at once; an arrival that never comes (a refused request) holds a read ≤ the window
    R = Run(slots=2, chunk=2048, pack=True, gather=300, block=4)
    k = R.s.arrive()
    c = R.ask(Ps[0], 4, arr=k).wait()
    lone = c.r.t_first - c.r.t0
    R.s.arrive()
    d = R.ask(Ps[1], 4).wait()
    late = d.r.t_first - d.r.t0
    R.stop()
    check(lone < 0.15, f"a lone request's first token after {lone:.3f} s (the window 0.3 s)")
    check(0.25 <= late < 1.0, f"a read behind an arrival that never came: first token after {late:.3f} s (window 0.3)")


def scene_inside():
    """server.checkpoint_inside: a planned checkpoint inside a fill is saved there by the engine (fill_ckpt) instead of
    ending the fill — one prompt step fewer, the same checkpoint points, tokens and drafts (MTP-style drafter); an edited
    resend restores it; a save the pool has no chunks for leaves the buffer free"""
    A = chat(1800, 71, msgs=4)  # (planned: 776 = L − 1,024; its last message's start is too close to keep)
    B = A[:-300] + chat(200, 72, 1)
    got = {}
    for inside in (False, True):
        R = Run(slots=2, chunk=4096, checkpoints=16, block=4, inside=inside, mtp=True)
        dr = _drafts_by_slot(R.eng)
        a = R.ask(A, 40).wait()
        na = sum(1 for x in R.calls("fill") if x[0] == iface.PROMPT)
        b = R.ask(B, 40).wait()
        R.stop()
        got[inside] = (a.out, b.out, b.r.cached, dr)
        check(b.r.reuse == "via checkpoint" and b.r.cached == len(A) - 1024,
              f"inside {inside}: resend {b.r.reuse} {b.r.cached} (the point {len(A) - 1024})")
        ins = R.calls("fill_ckpt")
        check(bool(ins) == inside and na == (1 if inside else 2),
              f"inside {inside}: {len(ins)} fill_ckpt, A read in {na} prompt fill(s)")
    x, y = got[False], got[True]
    check(x[0] == y[0] and x[1] == y[1], f"inside: tokens differ ({diff(x[0], y[0])}, {diff(x[1], y[1])})")
    check(x[3] == y[3], "inside: the drafts differ from cutting the fill")
    # the engine refuses the save (−1, its buffer emptied): the buffer free in the books, the prompt read on
    R = Run(slots=1, chunk=4096, checkpoints=4, inside=True)
    f = R.eng.fill_ckpt

    def refuse(*a):
        f(*a)
        R.eng._ck_free(a[-1])
        return -1
    R.eng.fill_ckpt = refuse
    c = R.ask(A, 10).wait()
    R.stop()
    held = sorted(p for p, _ in R.s.slots[0].ck.values())
    check(c.fin == "length" and held == [len(A) - 1] and len(R.s.ck_free) == 3,
          f"refused save: {c.fin}, checkpoints {held}, free buffers {len(R.s.ck_free)} of 4")


def scene_last():
    """server.checkpoint_last: a lone prompt's last step reads its last row too and the prompt-end checkpoint (len − 1)
    is saved after it (ckpt_save_at) instead of a fill ending at len − 1 and a step of the last row alone — the same
    tokens and drafts (MTP-style drafter), draft rounds (step) and plain decoding (run); the same prompt resent restores
    at len − 1; a prompt whose last piece starts at len − 1, a planned point inside it and a refused save as before"""
    A = chat(1800, 81, msgs=4)  # (planned: 776 = L − 1,024 — ends a fill; the last piece then [776, L))
    S = chat(300, 82, 1)  # (no planned point: one piece)
    got = {}
    for block in (4, 0):
        for last in (False, True):
            R = Run(slots=2, chunk=4096, checkpoints=16, block=block, mtp=True)
            R.s.ck_last = last
            dr = _drafts_by_slot(R.eng)
            a = R.ask(A, 30).wait()
            b = R.ask(S, 30).wait()
            one = sum(1 for x in R.calls("step") + R.calls("run") if x[0] == iface.LAST and len(x[1]) == 1)
            c = R.ask(S, 30).wait()
            R.stop()
            sv = R.calls("ckpt_save_at")
            held = sorted(p for k in R.s.slots for p, _ in k.ck.values())
            got[block, last] = (a.out, b.out, c.out, dr, held)
            check(c.r.reuse == "via checkpoint" and c.r.cached == len(S) - 1,
                  f"last {last} block {block}: resend {c.r.reuse} {c.r.cached} (the point {len(S) - 1})")
            check(one == (0 if last else 2) and len(sv) == (2 if last else 0),
                  f"last {last} block {block}: {one} one-row LAST steps, {len(sv)} ckpt_save_at")
        x, y = got[block, False], got[block, True]
        check(x[:3] == y[:3], f"last block {block}: tokens differ ({diff(x[0], y[0])}, {diff(x[1], y[1])})")
        check(x[3] == y[3] and x[4] == y[4], f"last block {block}: drafts or checkpoints differ ({x[4]} / {y[4]})")
    # the engine refuses the save (False, its buffer emptied): the buffer free in the books, the reply as before
    R = Run(slots=1, chunk=4096, checkpoints=4, block=4)
    R.s.ck_last = True
    f = R.eng.ckpt_save_at

    def refuse(sl, k, q):
        f(sl, k, q)
        R.eng._ck_free(k)
        return False
    R.eng.ckpt_save_at = refuse
    c = R.ask(S, 10).wait()
    R.stop()
    held = sorted(p for p, _ in R.s.slots[0].ck.values())
    check(c.fin == "length" and held == [] and len(R.s.ck_free) == 4,
          f"refused save: {c.fin}, checkpoints {held}, free buffers {len(R.s.ck_free)} of 4")


def scene_resend():
    """server.checkpoint_resend: after a prompt's LAST step its state at the end is kept (last_save); the same prompt
    sent again restores it (last_load) and draws its first token with no step — the same tokens and drafts (MTP-style
    drafter) as reading it again, alone and from a packed LAST step; a prompt that extends it is read as before"""
    P = chat(40, 91, 1)    # (one LAST step)
    Q = chat(700, 92, 3)   # (fills, then a LAST step: chunk 512)
    S = chat(60, 93, 1)
    got = {}
    for on in (False, True):
        R = Run(slots=2, chunk=512, checkpoints=16, block=4, mtp=True, resend=on)
        check(R.s.ck_ex == on, f"resend {on}: ck_ex {R.s.ck_ex}")
        dr, f = [], R.eng._draft
        R.eng._draft = lambda s_, last, n, extra=(): dr.append(f(s_, last, n, extra)) or dr[-1]
        cs = [R.ask(x, 30, temp=0.8, seed=sd).wait() for x, sd in ((P, 3), (P, 3), (Q, 5), (Q, 5), (P + S[:9], 3))]
        R.stop()
        lasts = sum(1 for x in R.calls("step") if x[0] == iface.LAST)
        got[on] = ([c.out for c in cs], dr)
        hit = [c.r.reuse == "resent" and c.r.cached == len(c.r.prompt) for c in cs]
        check(hit == [False, on, False, on, False] and lasts == (3 if on else 5) and
              len(R.calls("last_load")) == (2 if on else 0),
              f"resend {on}: hits {hit}, {lasts} LAST steps, {len(R.calls('last_load'))} last_load")
    check(got[False][0] == got[True][0], f"resend: tokens differ ({[diff(x, y) for x, y in zip(*[got[o][0] for o in (0, 1)])]})")
    check(got[False][1] == got[True][1], "resend: drafts differ")
    # the reply's log-probabilities / logit_bias resent: on the resend checkpoint too (their settings on the slot before
    # last_load) — the same tokens and records as the cold read, not a read of the last row from the point below
    R = Run(slots=2, chunk=512, checkpoints=16, block=4, mtp=True, resend=True)
    X = 7
    cs = [R.ask(Q, 20, glp=2).wait(), R.ask(Q, 20, glp=2).wait(), R.ask(Q, 20).wait(),
          R.ask(Q, 8, bias=([X], [100.0])).wait()]
    R.stop()
    rec = [c.r.glp_out for c in cs[:2]]
    check([c.r.reuse == "resent" for c in cs] == [False, True, True, True] and cs[0].out == cs[1].out == cs[2].out and
          rec[0] == rec[1] and cs[3].out == [X] * 8 and len(R.calls("last_load")) == 3,
          f"resend glp / bias: reuse {[c.r.reuse for c in cs]}, tokens equal {cs[0].out == cs[1].out == cs[2].out}, "
          f"records equal {rec[0] == rec[1]}, biased {cs[3].out}")
    # packed: two prompts read in one LAST step (prefill_pack, an idle burst), each resent alone
    got = {}
    for on in (False, True):
        R = Run(slots=4, chunk=512, checkpoints=16, block=4, mtp=True, pack=True, gather_idle=60, resend=on)
        a, b = R.ask(P, 20, temp=0.8, seed=7), R.ask(S, 20, temp=0.8, seed=8)
        a.wait(), b.wait()
        c, d = R.ask(S, 25, temp=0.8, seed=8).wait(), R.ask(P, 25, temp=0.8, seed=7).wait()
        R.stop()
        packed = [x for x in R.calls("step") if x[0] == iface.LAST and len(x[3]) == 2]
        got[on] = [x.out for x in (a, b, c, d)]
        check(len(packed) == 1 and [x.r.reuse == "resent" for x in (c, d)] == [on, on],
              f"resend {on} packed: {len(packed)} packed LAST steps, reuse {c.r.reuse} / {d.r.reuse}")
    check(got[False] == got[True], "resend packed: tokens differ")


def scene_firstrnd():
    """server.first_round_first: a request placed on its resend checkpoint while a reply decodes, with a cold prompt
    arriving with it — on: the restored one's first spec round runs before the cold prompt's first call (off: after it);
    the same tokens and drafts either way"""
    P, Q, X = chat(40, 131, 1), chat(60, 132, 1), chat(30, 133, 1)
    got = {}
    for on in (False, True):
        R = Run(slots=4, chunk=512, checkpoints=16, block=4, mtp=True, resend=True, first=on)
        a = R.ask(P, 10, temp=0.8, seed=3).wait()
        x = R.ask(X, 400, temp=0.8, seed=4)
        while x.r.n_out < 20:
            time.sleep(0.005)
        sr = R.eng.spec_round  # (rounds of 30 ms from here: both requests come in during one, read the next pass)

        def slow(*a, **k):
            time.sleep(0.03)
            return sr(*a, **k)
        R.eng.spec_round = slow
        time.sleep(0.01)
        c, d = R.ask(P, 25, temp=0.8, seed=3), R.ask(Q, 25, temp=0.8, seed=5)
        for y in (x, c, d):
            y.wait()
        R.stop()
        ds = d.r.slot.i
        log = R.eng.log
        ll = max(i for i, (n, _) in enumerate(log) if n == "last_load")
        rd = next((i for i in range(ll, len(log)) if log[i][0] in ("spec_round", "spec_copy", "spec_round_copy")), None)
        lst = next((i for i in range(ll, len(log)) if log[i][0] in ("step", "fill") and ds in log[i][1][3]), None)
        got[on] = [y.out for y in (a, x, c, d)]
        check(c.r.reuse == "resent" and rd is not None and lst is not None and (rd < lst) == on,
              f"firstrnd {on}: reuse {c.r.reuse}, first round at {rd}, the cold prompt's first call at {lst}")
    check(got[False] == got[True], f"firstrnd: tokens differ ({[diff(p, q) for p, q in zip(got[False], got[True])]})")


def scene_packpos():
    """MODEL PACK_MAX_POS (server.prefill_pack): a prompt longer than it is read alone — never in a call of several
    sequences — while the short ones that came with it still share theirs; tokens as without packing"""
    A, B, C = chat(300, 95, 1), chat(100, 96, 1), chat(90, 97, 1)
    got = {}
    for pack in (False, True):
        R = Run(slots=4, chunk=512, checkpoints=16, block=4, mtp=True, pack=pack, gather_idle=60)
        R.s.pack_pos = 256
        cs = [R.ask(x, 20, temp=0.8, seed=i) for i, x in enumerate((A, B, C))]
        for c in cs:
            c.wait()
        R.stop()
        got[pack] = [c.out for c in cs]
        multi = [x for x in R.calls("step") + R.calls("fill") if len(x[3]) > 1]
        a = cs[0].r.slot.i
        check((len(multi) >= 1) == pack and all(a not in x[3] for x in multi),
              f"packpos {pack}: {len(multi)} calls of several sequences {[x[3] for x in multi]}, the long one's slot {a}")
    check(got[False] == got[True], "packpos: tokens differ")


def _clock(log, slot, F=64):
    """a virtual clock over an engine log (a call costs F + its prompt rows; a decode round F) → the time slot's prompt
    gave its first token (its LAST step's end)"""
    t = 0
    for n, a in log:
        if n == "fill" and a[0] == iface.PROMPT or n in ("step", "run") and a[0] == iface.LAST:
            t += F + len(a[1])
            if a[0] == iface.LAST and slot in a[3]:
                return t
        elif n in ("spec_round", "spec_copy", "spec_round_copy") or n == "run" and a[0] == iface.DECODE:
            t += F
    return None


def scene_stagger4():
    """server.prefill_shortest: four prompts of four chunks each, each arriving while the one before is read (one chunk
    apart) — the first one's first token comes as if it were read alone (≤ 1.1 × on a virtual clock: a call F + its
    rows), none passed over more than N calls at a time; with the setting off (prompts take turns) the first one's comes
    near the end (the bug); the same tokens either way"""
    Ps = [chat(900, 120 + i, msgs=2) for i in range(4)]
    N = 3

    def run(order, n):
        R = Run(slots=4, chunk=256, checkpoints=16, block=4)
        R.s.shortest = order
        cs, todo, f = [], [], R.eng.fill
        for p in Ps[:n]:
            c = Client(p, 8)
            c.th = R.t
            cs.append(c)
        todo += cs[1:]

        def fill(*a):  # (the next request arrives with each prompt chunk of the one before)
            out = f(*a)
            if a[0] == iface.PROMPT and todo:
                R.s.submit(todo.pop(0).r)
            return out
        R.eng.fill = fill
        R.s.submit(cs[0].r)
        for c in cs:
            c.wait()
        R.stop()
        return [c.out for c in cs], _clock(R.eng.log, cs[0].r.slot.i), max(c.r.skips_max for c in cs), \
            [_clock(R.eng.log, c.r.slot.i) for c in cs]
    alone = run(0, 1)
    off, on = run(0, 4), run(N, 4)
    _out("stagger4", f"first request's first token (virtual): alone {alone[1]} · turns {off[1]} · shortest {on[1]}; "
                     f"all four: turns {off[3]} · shortest {on[3]}; a prompt waited at most {on[2]} rows of others "
                     f"(cap {N} × 256)")
    check(off[1] > 1.1 * alone[1], f"turns: the first request's first token {off[1]} (alone {alone[1]}) — the scene "
                                   "does not show the bug")
    check(on[1] <= 1.1 * alone[1], f"shortest: the first request's first token {on[1]} (alone {alone[1]})")
    # (the cap is checked before a call: the call that crosses it, ≤ a chunk, is the most past it)
    check(on[2] <= (N + 1) * 256, f"shortest: a prompt waited {on[2]} rows of others (cap {N} × 256 + one call)")
    check(on[0] == off[0] and on[0][0] == alone[0][0],
          f"tokens differ: request {next(i for i in range(4) if on[0][i] != off[0][i]) if on[0] != off[0] else 0}")


def scene_sharedprefix():
    """P146: an idle session A (a long history) and a new session B whose prompt shares only A's first messages (its
    system prompt): B takes A's checkpoint over into another free slot (ckpt_share from the idle slot) instead of
    restoring it in A's slot — A's next turn continues its whole history; the same tokens as each read cold. With no
    other free slot B restores in place, as before."""
    S = chat(800, 130, msgs=2)
    A1, B = S + chat(3000, 131, msgs=4), S + chat(600, 132, msgs=2)
    cold = {}
    for name, p in (("B", B),):
        R = Run(slots=1, chunk=256, every=256, checkpoints=32)
        cold[name] = R.ask(p, 30).wait().out
        R.stop()
    R = Run(slots=4, chunk=256, every=256, checkpoints=32)
    a1 = R.ask(A1, 40).wait()
    b = R.ask(B, 30).wait()
    A2 = A1 + a1.out + chat(200, 133, 1)
    hist = len(A1) + len(a1.out) - 1
    a2 = R.ask(A2, 30).wait()
    R.stop()
    R0 = Run(slots=1, chunk=256, every=256, checkpoints=32)
    a2c = R0.ask(A2, 30).wait().out
    R0.stop()
    _out("sharedprefix", f"B: {b.r.reuse} {b.r.cached} · A's next turn: {a2.r.reuse} {a2.r.cached} of history {hist}")
    check(b.r.reuse.startswith("shared from slot") and 0 < b.r.cached <= len(S) + 1,
          f"B: {b.r.reuse} {b.r.cached} (want A's checkpoint taken over: shared from A's slot)")
    check(a2.r.reuse == "continued" and a2.r.cached >= hist - 1,
          f"A's next turn reused {a2.r.cached} ({a2.r.reuse}) of its history {hist}")
    check(b.out == cold["B"] and a2.out == a2c, "tokens differ from the cold reads")
    R = Run(slots=1, chunk=256, every=256, checkpoints=32)  # no other free slot: in place, as before
    R.ask(A1, 40).wait()
    b1 = R.ask(B, 30).wait()
    R.stop()
    check(b1.r.reuse == "via checkpoint" and b1.out == cold["B"], f"one slot: B {b1.r.reuse} {b1.r.cached}")


def scene_disk():
    """[prefix] (diskcache.py on the fake's real files, two ranks' parts): one slot, conversations taking turns — each
    one's prompt-end checkpoint saved before its slot goes to the next (the request waits for it), a next turn restored
    from disk (reuse "from disk", the point's q) with the tokens of a cold read; one rank's damaged part → every rank
    reads from 0, the point deleted; kept across a restart (the same version key) and gone under another; the disk cap
    (least recently used out); a node without the room: off at start; resident_gib 0: an idle slot saved, then given
    back; prefill faster than the read: not restored; a save stopped when its slot is needed (no pin broken)"""
    import shutil
    import tempfile

    import diskcache
    keep = (diskcache.SAVE_IDLE_S, diskcache.SEGMENT, diskcache.EVICT_WAIT_S, diskcache.POLL_S)
    diskcache.SAVE_IDLE_S, diskcache.SEGMENT, diskcache.EVICT_WAIT_S, diskcache.POLL_S = 0.05, 512, 3.0, 0.002
    tmp = tempfile.mkdtemp(prefix="sched-disk-")
    try:
        vk = diskcache.version_key({"scene": "disk"})
        root = os.path.join(tmp, "fake", "w2", vk.hex())
        kw = dict(slots=1, chunk=256, every=256, checkpoints=32, block=4, mtp=True)
        A1, B1 = chat(3000, 150, msgs=4), chat(2600, 151, msgs=3)
        R = Run(disk={"root": root, "vkey": vk}, **kw)
        a1 = R.ask(A1, 40).wait()
        b1 = R.ask(B1, 40).wait()  # (slot 0 goes from A to B: A's point saved first)
        A2 = A1 + a1.out + chat(300, 152, 1)
        a2 = R.ask(A2, 30).wait()  # (B saved, A restored)
        B2 = B1 + b1.out + chat(200, 153, 1)
        dk = R.s.disk
        e = next(x for x in dk.entries.values() if x.q == len(B1) - 1)
        p1 = e.files[0].replace(os.sep + "r0" + os.sep, os.sep + "r1" + os.sep)
        with open(p1, "r+b") as f:  # (rank 1's part damaged: a byte of its rows)
            f.seek(4096 + 3)
            x = f.read(1)
            f.seek(4096 + 3)
            f.write(bytes([x[0] ^ 1]))
        b2 = R.ask(B2, 30).wait()
        c = dict(dk.c)
        n_pts = len(dk.entries)
        R.stop()
        _out("disk", f"A2 {a2.r.reuse} {a2.r.cached} · B2 {b2.r.reuse} {b2.r.cached} · {c}")
        check(a2.r.reuse == "from disk" and a2.r.cached == len(A1) - 1, f"A2: {a2.r.reuse} {a2.r.cached}")
        check(b2.r.reuse == "reset" and b2.r.cached == 0 and c["restore_failed"] == 1, f"B2: {b2.r.reuse} {c}")
        check(e.hex not in dk.entries and not os.path.exists(e.files[0]), "the damaged point was not deleted")
        cold = {}
        R0 = Run(**kw)
        for name, p_, n in (("a2", A2, 30), ("b2", B2, 30)):
            cold[name] = R0.ask(p_, n).wait().out
        R0.stop()
        check(a2.out == cold["a2"] and b2.out == cold["b2"], "tokens differ from the cold reads")
        # restart: the same version key keeps the points (A2's prompt-end is there); another key does not
        A3 = A2 + a2.out + chat(200, 154, 1)
        R = Run(disk={"root": root, "vkey": vk}, **kw)
        check(len(R.s.disk.entries) == n_pts, f"restart: {len(R.s.disk.entries)} points of {n_pts}")
        a3 = R.ask(A3, 20).wait()
        R.stop()
        check(a3.r.reuse == "from disk" and a3.r.cached == len(A2) - 1, f"after a restart: {a3.r.reuse} {a3.r.cached}")
        vk2 = diskcache.version_key({"scene": "disk", "patches": "another"})
        root2 = os.path.join(tmp, "fake", "w2", vk2.hex())
        R = Run(disk={"root": root2, "vkey": vk2}, **kw)
        a3b = R.ask(A3, 20).wait()
        R.stop()
        check(not os.path.exists(root) and a3b.r.reuse == "reset", f"another version: old folder {os.path.exists(root)}, "
                                                                     f"{a3b.r.reuse}")
        check(a3.out == a3b.out, "restored vs read from 0: tokens differ")
        # the cap: a tiny one keeps nothing; no room on the disk: off
        R = Run(disk={"root": root2, "vkey": vk2, "gib": 1e-6}, **kw)
        R.ask(A1, 10).wait()
        R.ask(B1, 10).wait()
        c = dict(R.s.disk.c)
        R.stop()
        check(c["saved"] >= 1 and c["evicted"] >= 1 and R.s.disk.total <= 1e-6 * (1 << 30), f"cap: {c}")
        eng = FakeEngine("rank0", mtp=True)
        eng.disk_free = 10.0
        R = Run(eng=eng, disk={"root": root2, "vkey": vk2}, **kw)
        R.stop()
        check(R.disk_ok is not None and not R.disk_ok[0] and R.s.disk is None, f"no room: {R.disk_ok}")
        # resident_gib 0: an idle slot goes to disk, then its memory back; two slots
        R = Run(disk={"root": root2, "vkey": vk2, "resident": 0.0}, **dict(kw, slots=2))
        R.ask(A1, 10).wait()
        t0 = time.time()
        while time.time() - t0 < 5 and (R.eng.kv_held(0) + R.eng.kv_held(1)):
            time.sleep(0.01)
        held = R.eng.kv_held(0) + R.eng.kv_held(1)
        c = dict(R.s.disk.c)
        R.stop()
        check(held == 0 and c["saved"] >= 1, f"resident 0: {held} chunks held, {c}")
        # a prefill faster than the read: read from 0
        R = Run(disk={"root": root2, "vkey": vk2, "tps": 1e15}, **kw)
        R.ask(A1, 10).wait()
        R.ask(B1, 10).wait()
        a = R.ask(A1 + [9] * 40, 10).wait()
        R.stop()
        check(a.r.reuse == "reset", f"prefill faster: {a.r.reuse}")
        # a save stopped by its slot's next request (the scheduler stops it before the slot is cut: no pin broken)
        eng = FakeEngine("rank0", mtp=True)
        eng.disk_delay = 10 ** 9
        R = Run(eng=eng, disk={"root": root2, "vkey": vk2}, **kw)
        R.ask(chat(2000, 156, 3), 10).wait()  # (a conversation not on disk yet)
        t0 = time.time()
        while R.s.disk.job is None and time.time() - t0 < 5:
            time.sleep(0.01)
        x = R.ask(chat(1500, 155, 2), 10).wait()  # (another conversation: waits EVICT_WAIT_S, then the save stops)
        R.stop()
        check(x.fin == "length" and any(n == "disk_cancel" for n, _ in eng.log), "the save was not stopped")
    finally:
        diskcache.SAVE_IDLE_S, diskcache.SEGMENT, diskcache.EVICT_WAIT_S, diskcache.POLL_S = keep
        shutil.rmtree(tmp, ignore_errors=True)


def scene_pool8():
    """server.pool_full preempt: 8 slots, a pool of 2,048 tokens (each reply 400 tokens past its 64-token reservation,
    8 × 614 > 2,048): replies that cannot grow pause; when none can go on the newest is preempted and read again from
    its prompt + reply so far — every request ends at max_tokens with exactly the tokens it gets alone (greedy, seeded,
    penalised; plain decoding and draft rounds), its stream contiguous; no "length" cut, no deadlock (every wait
    bounded), the pool's books exact. With pool_full "end" (the default) replies are cut (the bug)."""
    Ps = [chat(150, 140 + i, msgs=2) for i in range(8)]
    kws = [{}, {"temp": 0.8, "seed": 3}, {}, {"pen": (1.1, 0.0, 0.0)}, {"temp": 0.6, "seed": 9}, {}, {}, {}]
    M = 400
    for block in (4, 0):
        R = Run(slots=8, block=block, chunk=256, pool_gib=1.0, reserve=64, checkpoints=16)
        alone = [R.ask(p, M, **k).wait().out for p, k in zip(Ps, kws)]
        R.stop()
        for mode in ("end", "preempt"):
            R = Run(slots=8, block=block, chunk=256, pool_gib=0.25, reserve=64, checkpoints=16)
            R.kv.preempt = mode == "preempt"
            cs = [R.ask(p, M, **k) for p, k in zip(Ps, kws)]
            for c in cs:
                c.wait(60)
            R.stop()
            cut = [i for i, c in enumerate(cs) if len(c.out) < M]
            _out("pool8", f"block {block} {mode}: cut {cut} · full ends {R.kv.full_ends} · pauses {R.kv.pauses} · "
                          f"preempted {R.kv.preempts} ({[c.r.preempts for c in cs]})")
            if mode == "end":
                check(cut and R.kv.full_ends, f"block {block} end: no reply cut — the scene does not fill the pool")
                continue
            check(not cut and R.kv.full_ends == 0 and all(c.fin == "length" for c in cs),
                  f"block {block}: replies cut {cut} · full ends {R.kv.full_ends} · {[c.fin for c in cs]}")
            check(R.kv.preempts and R.kv.pauses, f"block {block}: preempted {R.kv.preempts}, paused {R.kv.pauses} "
                                                 "(the pool never filled)")
            for i, c in enumerate(cs):
                check(c.out == alone[i], f"block {block}: request {i} (preempted {c.r.preempts}×) differs from alone at "
                                         f"{diff(c.out, alone[i])}")


class _RingCk(FakeEngine):
    """a checkpoint that grows with its position up to rings' size (Ergo: 48 sliding rings × 1 KiB × min(q, 576) +
    5 drafter rings × 768 B × min(q, 32,896), 2 MiB chunks) — up to 2.3 × the positional KV of checkpoint_every tokens"""
    def ckpt_need(self, q):
        return -(-(48 * 1024 * min(q, 576) + 5 * 768 * min(q, 32896)) // (2 << 20))


def scene_ckroom():
    """P146 prompt-end checkpoints in a pool full of idle slots' caches and checkpoints (Ergo's sizes: 256-token
    chunks, 5,067 of them, 8 slots, checkpoints up to 74 chunks): a checkpoint makes room as a request does (chunk-end
    checkpoints first, then idle slots' caches, then other slots' prompt-end checkpoints) — a long prompt sent twice
    reuses len − 1, and so does every warm request of a cold / warm series 8K · 32K · 64K · 128K · 256K (the bench's
    order); the same tokens; chunk-end checkpoints below a newer one thinned to one a doubling"""
    old = fake_engine.CHUNK
    fake_engine.CHUNK = 256
    try:
        eng = _RingCk("rank0")
        R = Run(slots=8, ctx=1 << 20, chunk=4096, pool_gib=5067 / fake_engine.GIB_CHUNKS, checkpoints=128, every=8192,
                reserve=32768, eng=eng)
        seed, bad, short = 300, [], [0]
        room = R.kv.ckpt_room

        def counted(sched, need, *a):  # (the checkpoints that found the pool short: room had to be given back)
            short[0] += eng.kv_free() - R.kv.promised(sched) < need
            return room(sched, need, *a)
        R.kv.ckpt_room = counted
        for n in (8192, 8192, 8192, 8192, 7666, 3568, 2512, 3059, 3122, 1931, 1313, 1295, 1331, 1310, 1323):
            seed += 1  # short chats with long replies: idle slots' caches and checkpoints fill the pool
            R.ask(text(130, seed), n).wait(120)

        def pair(L, tag):
            nonlocal seed
            seed += 1
            P = text(L, seed)
            a = R.ask(P, 8).wait(120)
            b = R.ask(P, 8).wait(120)
            if b.r.reuse != "via checkpoint" or b.r.cached != L - 1 or b.out != a.out:
                bad.append(f"{tag} {L // 1024}K: {b.r.reuse} {b.r.cached:,} (want {L - 1:,}), same tokens "
                           f"{b.out == a.out}")

        for L in (8192, 32768, 65536):
            for _ in range(3):
                pair(L, "fill")
        pair(196608, "(i)")  # a long prompt twice, the pool full
        for L in (8192, 32768, 65536, 131072, 262144):  # (ii) the bench's series
            for _ in range(2):
                pair(L, "(ii)")
        R.stop()
        check(short[0], "no checkpoint found the pool short (the scene did not fill it)")
        check(not bad, f"{len(bad)} warm request(s) not from len − 1: " + "; ".join(bad[:4]))
        mids = [sorted(p for k, (p, _) in s.ck.items() if k in R.s.ck_mid) for s in R.s.slots]
        check(all(len(m) <= 7 for m in mids), f"chunk-end checkpoints not thinned: {max(mids, key=len)}")
        check(R.s.ck_saved and R.s.ck_evicted, f"counters: saved {R.s.ck_saved}, evicted {R.s.ck_evicted}")
    finally:
        fake_engine.CHUNK = old


def scene_drounds():
    """server.decode_chunk + server.decode_rounds K: reply A decodes; prompt B (several chunks) arrives — B's calls carry
    ≤ decode_chunk rows each and exactly K decode rounds run between two of them while A decodes (K 1: the loop's own,
    as before; K 3); B's first call does not wait; A's and B's tokens the same for every K (plain and draft rounds)"""
    A, B = chat(120, 140), chat(3000, 141, msgs=2)
    for mode, kw in (("draft", {"block": 4}), ("plain", {})):
        got = {}
        for K in (1, 3):
            R = Run(slots=2, chunk=2048, decode_chunk=512, checkpoints=16, drounds=K, **kw)
            R.eng.delay = 0.002  # (a step takes a while: A still decodes through B's read)
            a = R.ask(A, 900)
            while len(a.out) < 40:  # (A's own prompt call K passes back: a new prompt is not held)
                time.sleep(0.002)
            n0 = len(R.eng.log)
            b = R.ask(B, 8).wait()
            still = not a.ev.is_set()
            a.wait()
            R.stop()
            tag, sb = f"{mode} K {K}", b.r.slot.i
            check(still, f"{tag}: reply A ended before B's read did (the scene does not show the rounds)")
            seq = []  # B's prompt calls ("p", rows) and the decode rounds between them, from B's placement on
            for n, x in R.eng.log[n0:]:
                if n == "fill" and x[0] == iface.PROMPT and sb in x[3] or n in ("step", "run") and x[0] == iface.LAST \
                        and sb in x[3]:
                    seq.append(("p", len(x[1])))
                    if x[0] == iface.LAST:
                        break
                elif n in ("spec_round", "spec_copy", "spec_round_copy") or n == "run" and x[0] == iface.DECODE:
                    seq.append(("d", 0))
            pis = [i for i, x in enumerate(seq) if x[0] == "p"]
            gaps = [pis[j + 1] - pis[j] - 1 for j in range(len(pis) - 1)]
            big = [x[1] for x in seq if x[0] == "p" and x[1] >= 512 + MIN_PIECE]  # (a chunk's rest < MIN_PIECE joins)
            _out("drounds", f"{tag}: B's {len(pis)} prompt calls, decode rounds between them {gaps}")
            check(len(pis) >= 5 and not big, f"{tag}: B's prompt calls {[x[1] for x in seq if x[0] == 'p']} rows "
                                             "(≥ 5 pieces of 512, a chunk's rest < MIN_PIECE with its last)")
            check(all(g == K for g in gaps), f"{tag}: decode rounds between B's prompt calls {gaps} (K {K})")
            check(pis[0] <= 1, f"{tag}: B's first call after {pis[0]} rounds (not held: none or the pass's own)")
            got[K] = (a.out, b.out)
        check(got[1] == got[3], f"{mode}: tokens differ with decode_rounds 3")


def _marked(eng):
    """*opt* fill_more: [(the marked fill's end, rows promised)] from the engine's log in order"""
    out, n = [], 0
    for name, a in eng.log:
        if name == "fill_more":
            n = a[0]
        elif name == "fill" and n:
            out.append((a[2][-1] + 1, n))
            n = 0
    return out


def scene_more():
    """*opt* fill_more (an engine that leaves the deep work of a fill to its slot's next prompt step — DeepSeek-V4.1
    P4630, R 2,541 of an 8,192-row chunk; here R 640 of 2,048): a cold read of 16 chunks + a next turn that continues it
    + an edited prompt that restores a chunk-end checkpoint — the fills marked at the chunk ends whose checkpoints P146's
    thinning drops (3, 5–7, 9–15 × 2,048 of the cold read), none at a checkpoint the slot keeps; the checkpoints left,
    the reuse and the tokens = without the hook (R 0), fewer saves; while a reply decodes (decode_chunk 512 < R): the
    piece after a marked fill raised to R rows, the same tokens; a request cancelled after a marked fill leaves its slot
    at its newest checkpoint below (ckpt_restore) and the same prompt again gets the same tokens; prefill_pack with a
    burst: an open slot's next piece read alone. The fake engine's contract checks each marked fill's next step"""
    CH, Rm = 2048, 640
    P = chat(16 * CH + 300, 151, msgs=40)
    got = {}
    for more in (0, Rm):
        R = Run(slots=2, ctx=65536, chunk=CH, every=CH, checkpoints=32, pool_gib=8.0,
                eng=FakeEngine("rank0", more=more))
        c = R.ask(P, 30).wait()
        kept = sorted(p for p, _ in c.r.slot.ck.values())
        n_save = len(R.calls("ckpt_save"))
        m0 = _marked(R.eng)
        P2 = P + c.out + chat(5000, 152, msgs=2)  # the next turn: continues the whole history
        c2 = R.ask(P2, 30).wait()
        E = P[:20000] + chat(6000, 153, msgs=2)  # an edited prompt: back to a chunk-end checkpoint of the cold read
        c3 = R.ask(E, 30).wait()
        R.stop()
        cs = (c, c2, c3)
        for i, x in enumerate(cs):
            check(x.fin == "length", f"more {more}: request {i} ended {x.fin}")
        check(c2.r.reuse == "continued" and c3.r.reuse in ("via checkpoint", "shared from slot 0"),
              f"more {more}: reuse {c2.r.reuse} / {c3.r.reuse}")
        got[more] = ([x.out for x in cs], kept, [x.r.cached for x in cs])
        _out("more", f"R {more}: cold read {n_save} checkpoint saves, kept {kept}, marked {[e for e, _ in m0]}; "
                     f"all {len(_marked(R.eng))} marked fills")
        if not more:
            check(not R.calls("fill_more"), "R 0: fill_more called")
            n0 = n_save
            continue
        ends = {e for e, _ in m0}
        want = {k * CH for k in (3, 5, 6, 7, 9, 10, 11, 12, 13, 14)}
        check(want <= ends and not ends & set(kept), f"cold read marked at {sorted(ends)} (want ⊇ {sorted(want)}, none "
                                                     f"at a kept checkpoint {kept})")
        check(n_save < n0, f"checkpoint saves {n_save} with the hook, {n0} without")
        check(len(_marked(R.eng)) > len(m0), "the next turns marked no fill")
    a, b = got[0], got[Rm]
    for i in range(3):
        check(b[0][i] == a[0][i], f"request {i}: tokens differ from R 0 at {diff(b[0][i], a[0][i])}")
    check(b[1] == a[1] and b[2] == a[2], f"checkpoints kept {b[1]} / reuse {b[2]} (R 0: {a[1]} / {a[2]})")
    cold = a[0][0]

    # decode_chunk 512 < R: the piece after a marked fill raised to R rows while a reply decodes
    A, B = chat(120, 154), chat(4 * CH + 700, 155, msgs=2)
    got = {}
    for more in (0, Rm):
        R = Run(slots=2, ctx=65536, chunk=CH, every=CH, decode_chunk=512, checkpoints=16, pool_gib=8.0,
                eng=FakeEngine("rank0", more=more))
        R.eng.delay = 0.002  # (A decodes through B's read)
        a = R.ask(A, 1500)
        while len(a.out) < 40:
            time.sleep(0.002)
        n0 = len(R.eng.log)
        b = R.ask(B, 8).wait()
        still = not a.ev.is_set()
        a.wait()
        R.stop()
        check(still, f"decode_chunk R {more}: reply A ended before B's read did")
        sb = b.r.slot.i
        rows = [len(x[1]) for n, x in R.eng.log[n0:] if n == "fill" and x[0] == iface.PROMPT and sb in x[3]]
        _out("more", f"decode_chunk R {more}: B's fills {rows}, marked {_marked(R.eng)}")
        if more:
            check(_marked(R.eng) and any(512 < x < CH for x in rows),
                  f"decode_chunk: marked {_marked(R.eng)}, B's fills {rows} (a piece raised to ≥ {Rm})")
        got[more] = (a.out, b.out)
    check(got[0] == got[Rm], "decode_chunk: tokens differ from R 0")

    # a request cancelled after a marked fill: its slot back to its newest checkpoint; the same prompt again
    R = Run(slots=1, ctx=65536, chunk=CH, every=CH, checkpoints=16, pool_gib=8.0, eng=FakeEngine("rank0", more=Rm))
    box, fm0 = [], R.eng.fill_more

    def fm(n):
        fm0(n)
        if len(R.calls("fill_more")) == 2:  # (the second mark: cut right after its fill)
            box[0].r.cancelled = True
    R.eng.fill_more = fm
    box.append(R.ask(P, 30))
    x = box[0].wait()
    s = x.r.slot
    open_at = _marked(R.eng)[-1][0]
    check(x.fin == "abort" and len(s.hist) < open_at and len(s.hist) in [p for p, _ in s.ck.values()] and
          R.calls("ckpt_restore"), f"cancelled: {x.fin}, slot at {len(s.hist)} (open at {open_at}), checkpoints "
                                   f"{sorted(p for p, _ in s.ck.values())}, restores {len(R.calls('ckpt_restore'))}")
    kept = len(s.hist)
    y = R.ask(P, 30).wait()
    R.stop()
    check(y.r.reuse == "continued" and y.r.cached == kept and y.out == cold,
          f"cancelled: the resent prompt {y.r.reuse} {y.r.cached} (slot at {kept}), tokens "
          f"{'same' if y.out == cold else 'differ'}")

    # prefill_pack: a long prompt's open slot never shares its next piece — a prompt of 500 comes in right when its fill
    # at 6,144 is marked: the short one is read first and the long one's rest (~1,000 rows) fits its call — packable
    # but for the mark
    Ps = [chat(3 * CH + 1000, 156, msgs=3), chat(500, 157)]
    got = {}
    for more in (0, Rm):
        R = Run(slots=4, ctx=65536, chunk=CH, every=CH, checkpoints=32, pool_gib=8.0, pack=True,
                eng=FakeEngine("rank0", more=more))
        cs, f0 = [R.ask(Ps[0], 20)], R.eng.fill

        def fill(*a, R=R, cs=cs, f0=f0):
            if a[2] and a[2][-1] + 1 == 3 * CH and len(cs) == 1:  # (the fill that ends at 6,144: marked with the hook)
                cs.extend(R.ask(p, 20) for p in Ps[1:])
            return f0(*a)
        R.eng.fill = fill
        cs[0].wait()
        for x in cs:
            x.wait()
        R.stop()
        got[more] = [x.out for x in cs]
        sl = cs[0].r.slot.i
        after = [a for n, a in R.eng.log if n in ("fill", "step", "run") and a[0] in (iface.PROMPT, iface.LAST)
                 and sl in a[3] and a[2][a[4][a[3].index(sl)]] == 3 * CH]  # (its rows in the call start at 6,144)
        _out("more", f"pack R {more}: the long prompt's piece from 6,144: {[(len(a[1]), len(a[3])) for a in after]} "
                     f"(rows, sequences)")
        if more:
            check(3 * CH in {e for e, _ in _marked(R.eng)} and after and len(after[0][3]) == 1,
                  f"pack: marked {_marked(R.eng)}, the piece after 6,144 {[(len(a[1]), a[3]) for a in after]}")
        else:
            check(after and len(after[0][3]) > 1, "pack R 0: the long prompt's last piece was not packed (the scene "
                                                  "does not show the rule)")
    check(got[0] == got[Rm], "pack: tokens differ from R 0")


def _pieces(eng, sl):
    """a slot's prompt calls in order: (name, first position, rows, fill_ckpt point or 0, marked)"""
    out, mark = [], 0
    for name, a in eng.log:
        if name == "fill_more":
            mark = a[0]
        elif (name in ("fill_ckpt", "last_ckpt", "last_ckpts", "fill", "step", "run") and
              a[0] in (iface.PROMPT, iface.LAST) and a[3] == [sl]):
            if ((name, out and out[-1][0]) in (("fill", "fill_ckpt"), ("step", "last_ckpt"), ("step", "last_ckpts")) and
                    out[-1][1] == a[2][0]):
                continue  # (the fill / step inside the stand-in's fill_ckpt / last_ckpt / last_ckpts)
            out.append((name, a[2][0], len(a[1]),
                        a[6] if name == "fill_ckpt" else a[5] if name in ("last_ckpt", "last_ckpts") else 0, bool(mark)))
            mark = 0
    return out


def scene_dsv():
    """DeepSeek-V4.1's prompt settings together — server/model.py CKPT_ALIGN 2, *opt* fill_more (R 2,541),
    server.checkpoint_inside + checkpoint_last, chunk 8,192, decode_chunk 4,096 — against all of them off: (1) a cold
    8,192-token prompt alone, its planned point (7,168) in its last piece: one fill_ckpt up to the prompt-end point
    (8,190) and a LAST step of its 2 last rows — not a fill ending at the planned point and a 1,024-row LAST step with
    ckpt_save_at; an edited resend restores 7,168; (2) a short prompt of even length (no planned point): one LAST step
    and ckpt_save_at at len − 2 (no 2-row step); its resend restores len − 2; (3) a 15,462-token prompt read beside a
    decoding reply: the decode_chunk piece before the planned point (14,438) ends R before it (11,896, CKPT_ALIGN down),
    marked, and the next piece is one fill_ckpt to the prompt-end point (the R-row piece and the 1,022-row one of
    before in one); with the engine's last_ckpt (lc) each of those fill_ckpt + 2-row LAST pairs is one LAST step that
    saves the planned point inside it and ckpt_save_at at len − 2 after it; tokens, drafts and checkpoint points the
    same as all off"""
    CH, Rm = 8192, 2541
    A = chat(8192, 211, msgs=1)
    A2 = A[:-300] + chat(400, 212, 1)
    S = chat(300, 213, msgs=1)
    D, B = chat(120, 214, msgs=1), chat(15462, 215, msgs=1)
    got = {}
    for on, lc in ((False, False), (True, False), (True, True)):
        R = Run(slots=2, ctx=32768, chunk=CH, every=CH, decode_chunk=4096, checkpoints=32, pool_gib=8.0, align=2,
                block=4, inside=on, eng=FakeEngine("rank0", more=Rm if on else 0, mtp=True, last_ck=lc))
        R.s.ck_last = on
        dr = _drafts_by_slot(R.eng)
        a = R.ask(A, 20).wait()
        pa = _pieces(R.eng, a.r.slot.i)
        a2 = R.ask(A2, 20).wait()
        n0 = len(R.eng.log)
        b = R.ask(S, 20).wait()
        ps = [x for x in _pieces(R.eng, b.r.slot.i)]
        sv = [x for n, x in R.eng.log[n0:] if n == "ckpt_save_at"]
        b2 = R.ask(S, 20).wait()
        R.eng.delay = 0.002  # (D decodes through B's read)
        d = R.ask(D, 3000)
        while len(d.out) < 40:
            time.sleep(0.002)
        n1 = len(R.eng.log)
        c = R.ask(B, 8).wait()
        still = not d.ev.is_set()
        d.wait()
        R.stop()
        sl = c.r.slot.i
        pb = [x for x in _pieces(types.SimpleNamespace(log=R.eng.log[n1:]), sl)]
        held = sorted(p for k in R.s.slots for p, _ in k.ck.values())
        got[on, lc] = ([x.out for x in (a, a2, b, b2, d, c)], dr, held, [x.r.cached for x in (a2, b2)])
        _out("dsv", f"on {on} lc {lc}: A {pa} · S {ps} ckpt_save_at {[x[2] for x in sv]} · B beside a reply {pb}")
        check(still, f"on {on}: reply D ended before B's read did")
        check(a2.r.reuse == "via checkpoint" and a2.r.cached == 7168, f"on {on}: A2 {a2.r.reuse} {a2.r.cached} (7,168)")
        check(b2.r.reuse == "via checkpoint" and b2.r.cached == 298, f"on {on}: S resent {b2.r.reuse} {b2.r.cached} (298)")
        if not on:
            check([(x[0], x[1], x[2]) for x in pa] == [("fill", 0, 7168), ("fill", 7168, 1022), ("step", 8190, 2)],
                  f"off: A read as {pa}")
            continue
        wa = [("last_ckpt", 0, 8192, 7168)] if lc else [("fill_ckpt", 0, 8190, 7168), ("step", 8190, 2, 0)]
        check([(x[0], x[1], x[2], x[3]) for x in pa] == wa, f"on lc {lc}: A read as {pa} (want {wa})")
        sa = [x[2] for n, x in R.eng.log if n == "ckpt_save_at" and x[0] == a.r.slot.i][:1]
        check(not lc or sa == [8190], f"lc: A's ckpt_save_at {sa} (want [8190])")
        check([(x[0], x[1], x[2]) for x in ps] == [("step", 0, 300)] and [x[2] for x in sv] == [298],
              f"on lc {lc}: S read as {ps}, ckpt_save_at {sv}")
        want = [("fill", 0, 4096, 0, True), ("fill", 4096, 4096, 0, False), ("fill", 8192, 3704, 0, True)]
        want += ([("last_ckpt", 11896, 3566, 14438, False)] if lc else
                 [("fill_ckpt", 11896, 3564, 14438, False), ("step", 15460, 2, 0, False)])
        check(pb == want, f"on lc {lc}: B beside a reply read as {pb} (want {want})")
    x = got[False, False]
    for k in ((True, False), (True, True)):
        y = got[k]
        for i in range(6):
            check(x[0][i] == y[0][i], f"{k} request {i}: tokens differ at {diff(x[0][i], y[0][i])}")
        check(x[1] == y[1], f"{k}: drafts differ")
        check(x[2] == y[2] and x[3] == y[3], f"{k}: checkpoints {y[2]} / reuse {y[3]} (off: {x[2]} / {x[3]})")


def scene_tail():
    """Mistral 5 Flash's prompt settings (CKPT_ALIGN 64, chunk 8,192, checkpoint_inside, draft rounds) with the
    engine's last_ckpts and CHUNK_LAST 64 against without them: a lone cold prompt's last piece is one LAST step that
    saves its planned points and P146's prompt-end point (len − 1 down to 64) inside it — not a fill(_ckpt) up to the
    prompt-end point and a step of the 1 … 64 rows past it; a prompt of 8,192 + 31 rows is one LAST step of 8,223 rows
    (CHUNK_LAST), one of 2 × 8,192 + 31 a fill of 8,192 and one of 8,223; a short prompt (no planned point) one LAST step
    saving len − 1 down to 64. The same tokens, drafts (MTP-style drafter) and checkpoint points; an edited resend and a
    resent prompt restore the same points; a refused save leaves its buffer free"""
    CH, AL = 8192, 64
    A, B, C = chat(4129, 221, msgs=1), chat(8223, 222, msgs=3), chat(16415, 223, msgs=1)
    S = chat(300, 224, msgs=1)
    A2 = A[:-300] + chat(400, 225, 1)
    got = {}
    for on in (False, True):
        R = Run(slots=4, ctx=32768, chunk=CH, every=CH, checkpoints=32, pool_gib=8.0, align=AL, block=4, inside=True,
                eng=FakeEngine("rank0", mtp=True, last_cks=on), last=AL if on else 0)
        dr = _drafts_by_slot(R.eng)
        ps, outs, held = [], [], []
        for P in (A, A2, B, C, S, S):  # (A2 and the resent S right after the prompt they restore)
            n0 = len(R.eng.log)
            c = R.ask(P, 20).wait()
            ps.append(_pieces(types.SimpleNamespace(log=R.eng.log[n0:]), c.r.slot.i))
            outs.append(c)
            held.append(sorted(p for k in R.s.slots for p, _ in k.ck.values()))
        R.stop()
        a2, s2 = outs[1], outs[5]
        ps = [ps[0], ps[2], ps[3], ps[4]]
        got[on] = ([x.out for x in outs], dr, held, [x.r.cached for x in (a2, s2)])
        _out("tail", f"on {on}: " + " · ".join(str([x[:4] for x in p]) for p in ps) + f" · held {held[-1]}")
        check(a2.r.reuse == "via checkpoint" and a2.r.cached == 3072, f"on {on}: A2 {a2.r.reuse} {a2.r.cached} (3,072)")
        check(s2.r.reuse == "via checkpoint" and s2.r.cached == 256, f"on {on}: S resent {s2.r.reuse} {s2.r.cached} (256)")
        if on:
            want = [[("last_ckpts", 0, 4129, [3072, 4096])], None,
                    [("fill", 0, 8192, 0), ("last_ckpts", 8192, 8223, [15360, 16384])],
                    [("last_ckpts", 0, 300, [256])]]
        else:
            want = [[("fill_ckpt", 0, 4096, 3072), ("step", 4096, 33, 0)], None,
                    [("fill", 0, 8192, 0), ("fill_ckpt", 8192, 8192, 15360), ("step", 16384, 31, 0)],
                    [("fill", 0, 256, 0), ("step", 256, 44, 0)]]
        for i, w in enumerate(want):
            if w is not None:
                check([x[:4] for x in ps[i]] == w, f"on {on}: prompt {i} read as {ps[i]} (want {w})")
        pb = [x[:3] for x in ps[1]]
        check(pb == ([("last_ckpts", 0, 8223)] if on else [("fill_ckpt", 0, 7168), ("fill", 7168, 1024), ("step", 8192, 31)])
              and (not on or ps[1][0][3] == [2688, 7168, 8192]), f"on {on}: B read as {ps[1]}")
    x, y = got[False], got[True]
    for i in range(6):
        check(x[0][i] == y[0][i], f"tail: request {i} tokens differ at {diff(x[0][i], y[0][i])}")
    check(x[1] == y[1], "tail: drafts differ")
    check(x[2] == y[2], f"tail: checkpoints after each request {y[2]} (off: {x[2]})")
    check(x[3] == y[3], f"tail: reuse {y[3]} (off: {x[3]})")
    # the engine refuses one save (−1, its buffer emptied): that buffer free in the books, the other kept
    R = Run(slots=1, chunk=CH, ctx=32768, checkpoints=4, pool_gib=8.0, align=AL, block=4, inside=True,
            eng=FakeEngine("rank0", last_cks=True), last=AL)
    f = R.eng.last_ckpts

    def refuse(*a):
        q = f(*a)
        R.eng._ck_free(a[-1][-1])
        return q[:-1] + [-1]
    R.eng.last_ckpts = refuse
    c = R.ask(A, 10).wait()
    R.stop()
    held = sorted(p for p, _ in R.s.slots[0].ck.values())
    check(c.fin == "length" and held == [3072] and len(R.s.ck_free) == 3,
          f"refused save: {c.fin}, checkpoints {held}, free buffers {len(R.s.ck_free)} of 4")


def scene_idlefloor():
    """server.prefill_gather_idle_ms (with prefill_pack): a burst whose requests reach the server 40 ms apart with no
    arrival pending (a client on a jittery link) — idle, with the floor one fill and one LAST step of all three, on its
    own (no window: GLM-5.3-Flash's form) and beside a window (ERNIE's, Qwen's); without it the first prompt alone; the
    same tokens. A lone request on an idle server waits the floor; while a reply decodes, not."""
    Ps = [chat(140 + 7 * i, 180 + i) for i in range(3)]
    A = chat(200, 190)
    got = {}
    for g, gi in ((0, 0), (0, 200), (100, 200)):
        R = Run(slots=6, chunk=2048, checkpoints=32, pack=True, gather=g, gather_idle=gi)
        R.eng.delay = 0.01
        n0 = len(R.eng.log)
        cs = []
        for p in Ps:
            cs.append(R.ask(p, 30))
            time.sleep(0.04)
        for c in cs:
            c.wait()
        R.stop()
        tag, sl = f"window {g} floor {gi}", sorted(c.r.slot.i for c in cs)
        log = R.eng.log[n0:]
        fills = [x for n, x in log if n == "fill" and x[0] == iface.PROMPT and set(x[3]) <= set(sl)]
        lasts = [x for n, x in log if n in ("step", "run") and x[0] == iface.LAST]
        if gi:
            check(len(fills) == 1 and sorted(fills[0][3]) == sl and len(lasts) == 1 and sorted(lasts[0][3]) == sl,
                  f"{tag}: fills {[x[3] for x in fills]}, LAST steps {[x[3] for x in lasts]} (one each of {sl})")
        else:
            check(len(fills) > 1 and len(fills[0][3]) == 1, f"{tag}: fills {[x[3] for x in fills]} (the first prompt "
                  "alone)")
        got[(g, gi)] = [c.out for c in cs]
    for k in ((0, 200), (100, 200)):
        for i in range(3):
            check(got[(0, 0)][i] == got[k][i], f"window {k[0]} floor {k[1]}: request {i} tokens differ at "
                                               f"{diff(got[(0, 0)][i], got[k][i])}")
    R = Run(slots=2, chunk=2048, pack=True, gather_idle=200, block=4)
    R.eng.delay = 0.01  # (a step takes a while: the reply below still decodes when the next request comes)
    c = R.ask(Ps[0], 4).wait()
    lone = c.r.t_first - c.r.t0
    a = R.ask(A, 400)
    while not a.out:
        time.sleep(0.005)
    d = R.ask(Ps[1], 4).wait()
    busy = d.r.t_first - d.r.t0
    still = not a.ev.is_set()
    a.wait()
    R.stop()
    _out("idlefloor", f"floor 0.2 s: a lone request's first token after {lone:.3f} s, beside a decoding reply {busy:.3f} s")
    check(0.19 <= lone < 0.4, f"idle floor 0.2 s: a lone request's first token after {lone:.3f} s")
    check(still and busy < 0.15, f"idle floor 0.2 s, a reply decoding ({'still' if still else 'NOT any more'}): a new "
                                 f"request's first token after {busy:.3f} s (no floor)")


# the served concurrency settings: folder → server settings
ENGINES = {"glm-5.3-flash": {"decode_chunk": 4096, "decode_rounds": 1, "prefill_shortest": 4,
                             "prefill_gather_idle_ms": 40},
           "ernie-5.5-flash": {"decode_chunk": 4096, "decode_rounds": 1, "prefill_shortest": 4,
                               "prefill_gather_idle_ms": 40},
           "qwen3.8-flash-next": {"decode_chunk": 4096, "decode_rounds": 1, "prefill_shortest": 2,
                                  "prefill_gather_idle_ms": 40},
           "ergo": {"decode_chunk": 4096, "decode_rounds": 1, "prefill_shortest": 8, "prefill_gather_idle_ms": 0}}


def scene_engines():
    """the engines' serve.model.toml carry the 12-14 settings (ENGINES) — and each one works there: decode_chunk below
    the chunk (else it does nothing) or equal to it (Ergo: already so), the idle floor only with prefill_pack, the aging
    cap prefill_shortest × chunk = 32,768 rows"""
    import shutil
    import tempfile

    class Every:
        def __contains__(self, k):
            return True
    trees = {}
    mods = os.path.join(os.path.dirname(ROOT), "models")
    if not os.path.exists(os.path.join(ROOT, "plus.toml")):  # the plus tree's common/: every engine's folder
        for m in ENGINES:
            trees[m] = os.path.join(mods, m)
    else:  # an exported engine: itself, when it is one of them (plus.toml short)
        with open(os.path.join(ROOT, "plus.toml")) as f:
            short = next((ln.split('"')[1] for ln in f if ln.startswith("short")), "")
        m = {"glm53f": "glm-5.3-flash", "e55": "ernie-5.5-flash", "q38": "qwen3.8-flash-next",
             "ergo": "ergo"}.get(short)
        if m:
            trees[m] = ROOT
    if not trees:
        _out("engines", "not one of the four engines: nothing to check")
        return
    keep = settings.patch_names
    settings.patch_names = lambda root=None: Every()  # (an alias to a patch: the model's patches.def, not the fake's)
    try:
        for m, tree in trees.items():
            tmp = tempfile.mkdtemp(prefix="sched-engines-")
            try:
                shutil.copy(os.path.join(ROOT, "serve.toml"), tmp)
                shutil.copy(os.path.join(tree, "serve.model.toml"), tmp)
                sv = settings.defaults(tmp)[0]["server"]
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            want = ENGINES[m]
            have = {k: sv[k] for k in want}
            _out("engines", f"{m}: {have} · chunk {sv['chunk']} · prefill_pack {sv['prefill_pack']}")
            check(have == want, f"{m}: {have} (the 12-14 settings: {want})")
            check(sv["decode_chunk"] <= sv["chunk"], f"{m}: decode_chunk {sv['decode_chunk']} > chunk {sv['chunk']}")
            check(not sv["prefill_gather_idle_ms"] or sv["prefill_pack"], f"{m}: the idle floor without prefill_pack")
            check(sv["prefill_shortest"] * sv["chunk"] == 32768, f"{m}: aging cap {sv['prefill_shortest']} × "
                                                                f"{sv['chunk']} rows (32,768)")
    finally:
        settings.patch_names = keep


# ---- /v1/responses: the chat path's requests in the Responses API's form -------------------------------------------
TOOL_TOK = 8  # the resp scene's stand-in parser: this token is a whole tool call
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
POLL = ("mem_free", "mem_reclaim")  # engine calls made by time (kvguard's memory watch), not by a request


def _effort(b):
    """the stand-in thinking_mode: reasoning_effort none → off; a named effort its level; none named → high"""
    eff = b.get("reasoning_effort")
    if eff is not None and eff not in EFFORTS:
        raise ValueError(f"reasoning effort must be one of {', '.join(EFFORTS)}, got {eff!r}")
    return (False, None) if eff == "none" else (True, eff or "high")


class _RespParser:
    """reasoning until </think> (a reply that starts thinking), then content; TOOL_TOK → a whole call (its tool_delta
    and tool events, as the models' parsers send them); a token's text is its id and a space"""

    def __init__(self, chat, thinking, tl=None, suppress=False, max_calls=None, **kw):
        self.st, self.n = ("reasoning" if thinking else "content"), 0
        self.call = getattr(chat, "call", None)  # (name, arguments) of the calls; None: get, {"n": k}

    def feed(self, toks, final=False):
        ev = []
        for t in toks:
            if t == THINK_END and self.st == "reasoning":
                self.st = "content"
            elif t == TOOL_TOK:
                name, args = self.call or ("get", f'{{"n": {self.n}}}')
                call = {"id": f"chatcmpl-tool-{self.n}", "type": "function",
                        "function": {"name": name, "arguments": args}}
                ev += [("tool_delta", dict(call, index=self.n)), ("tool", call)]
                self.n += 1
            else:
                ev.append((self.st, f"{t} "))
        return ev


class _RespChat:
    """the stand-in chat module for the resp scene: a render is the conversation as JSON (kept in .seen), its prompt
    tokens hashed from it, then the scripted reply (.reply) the fake model copies (the induction rule); a token's text
    is its id and a space (the log-probabilities' token strings)"""
    defaults, call_end, think_end = {"temperature": 1.0, "top_k": -1, "top_p": 1.0}, CALL_END, THINK_END
    MARK = text(4, 4343)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(f"{t} " for t in ids)

    def __init__(self):
        self.reply, self.seen, self.call = [], [], None

    def template_kwargs(self, b):
        return dict(b.get("chat_template_kwargs") or {})

    def render(self, msgs, tl, thinking, level, kw):
        import json
        key = json.dumps([msgs, tl, thinking, level, kw], sort_keys=True)
        self.seen.append(json.loads(key))
        return types.SimpleNamespace(reasoning=thinking, media=(), key=key)

    def encode_chat(self, rd):
        import hashlib
        h = int(hashlib.sha256(rd.key.encode()).hexdigest()[:12], 16)
        return text(40, h) + self.MARK + list(self.reply) + [EOS] + text(12, h + 1) + self.MARK

    def force_ids(self, named=None):
        return list(CALL)


def scene_resp():
    """/v1/responses through the HTTP front (draft rounds, the stand-in parser / chat above): a Responses request and the
    chat request it stands for make the same engine calls (every call and argument, a fresh engine each) and the same
    request (prompt, sampling, thinking, budget, forcing) — text, every effort, a history of every item kind (with
    instructions, a developer message, parts and an image), tool_choice required / named / parallel false, the chat
    extras and vLLM's fields (logit_bias, stop_token_ids, min_tokens, text.format → response_format, include
    message.output_text.logprobs + top_logprobs → logprobs: the output_text's logprobs = the chat reply's, streamed
    deltas = the part's); the output items and the stream's events (order, sequence numbers, names); store / GET /
    previous_response_id
    (a tool result sent back, a chain of three, instructions not carried); another caller's id 404; store false and a
    record larger than the store; max_output_tokens → incomplete; the refused fields (400) and an unknown previous id
    (404); an engine error (503; streamed: error + response.failed); a client that leaves (cancelled, 499)"""
    import asyncio
    import json

    pings = []

    def sse(chunks):
        out = []
        for c in chunks:
            if c.startswith(":"):  # (a keep-alive comment)
                pings.append(c)
                continue
            name, data = c.split("\n")[:2]
            e = json.loads(data[6:])
            check(name == f"event: {e['type']}", f"event line {name!r} for {e['type']}")
            out.append(e)
        return out

    async def call(app, path, b, caller=None, raw=None, gone=False):
        req = _HttpReq(b, caller, raw)
        req.gone = gone
        resp = await app.routes[path](req)
        if hasattr(resp, "body") and not isinstance(resp.body, (dict, type(None))):
            return resp, sse([x async for x in resp.body])
        return resp, None

    def body_of(resp):
        return resp if isinstance(resp, dict) else resp.body

    def code(resp):
        return getattr(resp, "status_code", 200)

    def strip(o):
        """a response without what differs between two of the same: ids, created_at"""
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in ("id", "created_at", "item_id")}
        return [strip(x) for x in o] if isinstance(o, list) else o

    REQ = ("prompt", "max_tokens", "temp", "top_k", "top_p", "seed", "min_p", "pen", "salt", "ignore_eos", "thinking",
           "budget", "force", "prefix_out", "stop_tok", "one_call", "n_prompt", "bias", "glp", "stop_ids", "min_tok")

    with _app(_RespParser) as A:
        A.normalize_tools = lambda t: t
        A.thinking_mode = _effort
        ch = _RespChat()

        def fresh(path, b):
            """one request on a fresh engine → (response, the Req's fields, the engine's calls)"""
            R = Run(slots=1, block=4)
            reqs, submit = [], R.s.submit
            R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
            app = A.build(ch, R.s, "fake/model", 8192, {"budget_low": 6}, store=A.responses.Store(1, 3600),
                          jguide=_FakeJson(text(6, 85)))
            resp, _ = asyncio.run(call(app, path, b))
            R.stop()
            check(len(reqs) == 1, f"{path}: {len(reqs)} requests submitted · {body_of(resp)!r:.200}")
            return resp, {k: getattr(reqs[0], k, None) for k in REQ}, [x for x in R.eng.log if x[0] not in POLL]

        # -- the same engine calls: a Responses request and its chat request
        ch.reply = text(3, 61) + [THINK_END] + text(3, 62)
        T = [{"type": "function", "name": "get", "description": "d", "parameters": {"type": "object"}}]
        TC = [{"type": "function", "function": {"name": "get", "description": "d", "parameters": {"type": "object"}}}]
        img = "data:image/png;base64,QUJD"
        hist = [{"role": "developer", "content": "dev"},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "a"},
                                                                 {"type": "input_text", "text": "b"},
                                                                 {"type": "input_image", "image_url": img}]},
                {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text",
                                                                                "text": "think"}]},
                {"type": "message", "role": "assistant", "id": "msg_1", "status": "completed",
                 "content": [{"type": "output_text", "text": "ok", "annotations": []}]},
                {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "get", "arguments": "{}"},
                {"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "get", "arguments": '{"n": 1}'},
                {"type": "function_call_output", "call_id": "c1", "output": "r1"},
                {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "r2"}]},
                {"role": "user", "content": "go on"}]
        hist_chat = [{"role": "system", "content": "be brief"}, {"role": "developer", "content": "dev"},
                     {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"},
                                                  {"type": "image_url", "image_url": {"url": img}}]},
                     {"role": "assistant", "reasoning_content": "think", "content": "ok", "tool_calls": [
                         {"id": "c1", "type": "function", "function": {"name": "get", "arguments": "{}"}},
                         {"id": "c2", "type": "function", "function": {"name": "get", "arguments": '{"n": 1}'}}]},
                     {"role": "tool", "tool_call_id": "c1", "content": "r1"},
                     {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "r2"}]},
                     {"role": "user", "content": "go on"}]
        hi = [{"role": "user", "content": "hi"}]
        # Codex's request (codex-rs core/src/client.rs: a developer message first, store false, its default tools:
        # functions, web_search, the multi_agent_v1 namespace; here also a custom tool)
        FN = {"description": "d", "strict": False, "parameters": {"type": "object", "properties": {}}}
        codex = {"model": "m", "stream": True, "store": False, "tool_choice": "auto", "parallel_tool_calls": True,
                 "reasoning": {"summary": "auto"}, "include": ["reasoning.encrypted_content"],
                 "prompt_cache_key": "thread-1", "client_metadata": {"x": "y"}, "text": {"verbosity": "low"},
                 "input": [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "base"}]},
                           {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
                 "tools": [dict(FN, type="function", name="exec_command"),
                           {"type": "web_search", "external_web_access": False},
                           {"type": "namespace", "name": "multi_agent_v1", "description": "agents",
                            "tools": [dict(FN, type="function", name="spawn_agent")]},
                           {"type": "custom", "name": "apply_patch", "description": "patch",
                            "format": {"type": "grammar", "syntax": "lark", "definition": "start: x"}}]}
        ex = {"top_k": 5, "min_p": 0.1, "repetition_penalty": 1.1, "presence_penalty": 0.5, "frequency_penalty": 0.2,
              "stop": ["zz"], "thinking_token_budget": 3, "cache_salt": "s", "ignore_eos": True,
              "chat_template_kwargs": {"x": 1}}
        pairs = [("text", {"input": "hi", "max_output_tokens": 8, "temperature": 0.7, "top_p": 0.9, "seed": 5},
                  {"messages": hi, "max_tokens": 8, "temperature": 0.7, "top_p": 0.9, "seed": 5})]
        pairs += [(f"effort {e}", {"input": "hi", "reasoning": {"effort": e, "summary": "auto"}, "seed": 1,
                                   "max_output_tokens": 10},
                   {"messages": hi, "reasoning_effort": e, "seed": 1, "max_tokens": 10}) for e in EFFORTS]
        pairs += [("effort unset", {"input": "hi", "seed": 1, "max_output_tokens": 10},
                   {"messages": hi, "seed": 1, "max_tokens": 10}),
                  ("history", {"instructions": "be brief", "input": hist, "tools": T, "seed": 2,
                               "max_output_tokens": 10},
                   {"messages": hist_chat, "tools": TC, "seed": 2, "max_tokens": 10}),
                  ("required, thinking off", {"input": "hi", "tools": T, "tool_choice": "required",
                                              "reasoning": {"effort": "none"}, "seed": 3, "max_output_tokens": 10},
                   {"messages": hi, "tools": TC, "tool_choice": "required", "reasoning_effort": "none", "seed": 3,
                    "max_tokens": 10}),
                  ("named, thinking low", {"input": "hi", "tools": T, "tool_choice": {"type": "function", "name": "get"},
                                           "reasoning": {"effort": "low"}, "seed": 3, "max_output_tokens": 10},
                   {"messages": hi, "tools": TC, "tool_choice": {"type": "function", "function": {"name": "get"}},
                    "reasoning_effort": "low", "seed": 3, "max_tokens": 10}),
                  ("parallel false", {"input": "hi", "tools": T, "parallel_tool_calls": False, "seed": 4,
                                      "max_output_tokens": 10},
                   {"messages": hi, "tools": TC, "parallel_tool_calls": False, "seed": 4, "max_tokens": 10}),
                  ("chat extras", dict(ex, input="hi", seed=6, max_output_tokens=10),
                   dict(ex, messages=hi, seed=6, max_tokens=10)),
                  ("Codex's first request", dict(codex, stream=False, seed=7, max_output_tokens=10),
                   {"messages": [{"role": "developer", "content": [{"type": "text", "text": "base"}]},
                                 {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                    "tools": [{"type": "function", "function": dict(FN, name="exec_command")},
                              {"type": "function", "function": dict(FN, name="multi_agent_v1__spawn_agent")},
                              {"type": "function", "function": {"name": "apply_patch", "description": "patch",
                                                                "parameters": A.responses.CUSTOM_PARAMS}}],
                    "tool_choice": "auto", "parallel_tool_calls": True, "seed": 7, "max_tokens": 10}),
                  ("ultra", {"input": "hi", "reasoning": {"effort": "ultra"}, "seed": 1, "max_output_tokens": 10},
                   {"messages": hi, "reasoning_effort": "max", "seed": 1, "max_tokens": 10})]
        inc = ["reasoning.encrypted_content", "message.output_text.logprobs"]
        vx = {"logit_bias": {"5": 3, "7": -100}, "stop_token_ids": [9], "min_tokens": 2}
        pairs += [("vLLM's fields, logprobs", dict(vx, input="hi", reasoning={"effort": "none"}, seed=7, temperature=0.8,
                                                   max_output_tokens=10, include=inc, top_logprobs=2),
                   dict(vx, messages=hi, reasoning_effort="none", seed=7, temperature=0.8, max_tokens=10,
                        logprobs=True, top_logprobs=2)),
                  ("logprobs, thinking", {"input": "hi", "seed": 7, "max_output_tokens": 10, "include": inc},
                   {"messages": hi, "seed": 7, "max_tokens": 10, "logprobs": True, "top_logprobs": 0}),
                  ("top_logprobs without the include", {"input": "hi", "seed": 7, "max_output_tokens": 10,
                                                        "top_logprobs": 3},
                   {"messages": hi, "seed": 7, "max_tokens": 10}),
                  ("text.format json_schema", {"input": "hi", "reasoning": {"effort": "none"}, "seed": 8,
                                               "max_output_tokens": 10, "text": {"format": {
                                                   "type": "json_schema", "name": "x", "schema": {"type": "object"},
                                                   "strict": True}}},
                   {"messages": hi, "reasoning_effort": "none", "seed": 8, "max_tokens": 10, "response_format": {
                       "type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"},
                                                              "strict": True}}}),
                  ("text.format json_object, thinking", {"input": "hi", "seed": 9, "max_output_tokens": 14,
                                                         "text": {"format": {"type": "json_object"}}},
                   {"messages": hi, "seed": 9, "max_tokens": 14, "response_format": {"type": "json_object"}})]
        got = {}
        for name, rb, cb in pairs:
            r1, q1, log1 = fresh("/v1/responses", rb)
            r2, q2, log2 = fresh("/v1/chat/completions", cb)
            got[name] = (r1, r2)
            check(isinstance(r1, dict) and isinstance(r2, dict), f"{name}: {body_of(r1)!r:.200} / {body_of(r2)!r:.200}")
            check(q1 == q2, f"{name}: the requests differ: " + ", ".join(f"{k} {q1[k]!r:.60} / {q2[k]!r:.60}"
                                                                         for k in REQ if q1[k] != q2[k]))
            k = diff(log1, log2)
            check(log1 == log2 and len(log1) > 3, f"{name}: the engine calls differ at {k}: {log1[k:k + 1]!r:.160} / "
                                                  f"{log2[k:k + 1]!r:.160}")
            u, v = r1["usage"], r2["usage"]
            check(u["input_tokens"] == v["prompt_tokens"] and u["output_tokens"] == v["completion_tokens"],
                  f"{name}: usage {u} / {v}")
        # the reply's log-probabilities: the output_text's = the chat reply's (thinking off: every token is the answer's)
        r1, r2 = got["vLLM's fields, logprobs"]
        L1, L2 = r1["output"][-1]["content"][0]["logprobs"], r2["choices"][0]["logprobs"]["content"]
        check(L1 == L2 and len(L1) == len(r1["output"][-1]["content"][0]["text"].split()) and
              all(len(x["top_logprobs"]) == 2 for x in L1) and r1["top_logprobs"] == 2,
              f"logprobs: {len(L1)} / {len(L2)} entries, same {L1 == L2}, tops {[len(x['top_logprobs']) for x in L1]}, "
              f"echo {r1['top_logprobs']}")
        r1, r2 = got["logprobs, thinking"]  # (the answer's tokens: the chat reply's last ones — the boundary batch's
        L1, L2 = r1["output"][-1]["content"][0]["logprobs"], r2["choices"][0]["logprobs"]["content"]  # with them)
        na = len(r1["output"][-1]["content"][0]["text"].split())
        check(r1["output"][0]["type"] == "reasoning" and na <= len(L1) < len(L2) and L1 == L2[len(L2) - len(L1):],
              f"logprobs with thinking: {len(L1)} entries for {na} answer tokens of {len(L2)}")
        r1, r2 = got["top_logprobs without the include"]
        check(r1["output"][-1]["content"][0]["logprobs"] == [] and r2["choices"][0].get("logprobs") is None,
              "top_logprobs without the include: none")
        r1, _ = got["text.format json_schema"]
        check(r1["output"][-1]["content"][0]["text"] == "".join(f"{t} " for t in text(6, 85)) and
              r1["text"]["format"]["type"] == "json_schema", f"text.format: {r1['output'][-1]!r:.160}")
        lv = [s[3] for s in ch.seen[2:2 + 2 * len(EFFORTS):2]]
        check(lv == [None if e == "none" else e for e in EFFORTS], f"efforts → levels {lv}")

        # -- one engine, the store: output items, the stream, GET, previous_response_id, callers
        R = Run(slots=2, block=4)
        reqs, submit = [], R.s.submit
        R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
        app = A.build(ch, R.s, "fake/model", 8192, {}, store=A.responses.Store(1, 3600))

        def go(b, caller="k1", **kw):
            return asyncio.run(call(app, "/v1/responses", b, caller, **kw))

        def get(rid, caller):
            return asyncio.run(app.routes["/v1/responses/{rid}"](rid, _HttpReq({}, caller)))
        think, ans = text(3, 71), text(2, 72)
        ch.reply = think + [THINK_END] + ans + [TOOL_TOK]
        rb = {"instructions": "sys", "input": "q", "tools": T, "temperature": 0, "max_output_tokens": 40,
              "reasoning": {"effort": "high"}}
        a, _ = go(rb)
        check(isinstance(a, dict) and a["status"] == "completed" and a["store"] is True, f"a reply: {body_of(a)!r:.300}")
        o = a["output"]
        check([x["type"] for x in o] == ["reasoning", "message", "function_call"], f"items {[x['type'] for x in o]}")
        check(o[0]["content"] == [{"type": "reasoning_text", "text": "".join(f"{t} " for t in think)}] and
              o[1]["content"][0]["text"] == "".join(f"{t} " for t in ans) and o[2]["name"] == "get" and
              o[2]["arguments"] == '{"n": 0}' and o[2]["call_id"] == "chatcmpl-tool-0", f"items {o}")
        check(a["usage"]["output_tokens"] == len(ch.reply) + 1 and a["usage"]["output_tokens_details"][
            "reasoning_tokens"] > 0 and a["object"] == "response" and a["id"].startswith("resp_"), f"usage {a['usage']}")
        _, ev = go(dict(rb, stream=True))
        kinds = [e["type"] for e in ev]
        want = ["response.created", "response.in_progress", "response.output_item.added",
                "response.content_part.added"] + ["response.reasoning_text.delta"] * len(think) + [
            "response.reasoning_text.done", "response.content_part.done", "response.output_item.done",
            "response.output_item.added", "response.content_part.added"] + ["response.output_text.delta"] * len(ans) + [
            "response.output_text.done", "response.content_part.done", "response.output_item.done",
            "response.output_item.added", "response.function_call_arguments.delta",
            "response.function_call_arguments.done", "response.output_item.done", "response.completed"]
        check(kinds == want, f"the stream's events: {kinds}")
        check([e["sequence_number"] for e in ev] == list(range(len(ev))), "sequence numbers")
        fin = ev[-1]["response"]
        fa = {k: (v, a.get(k)) for k, v in strip(fin).items() if v != strip(a).get(k)}
        check(list(fa) == ["usage"] and fa["usage"][0]["input_tokens_details"]["cached_tokens"] > 0 and
              dict(fa["usage"][0], input_tokens_details=0) == dict(fa["usage"][1], input_tokens_details=0),
              f"the stream's response = the reply's (but its prompt reused): {fa}")
        dl = "".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta")
        check(dl == fin["output"][1]["content"][0]["text"] and ev[0]["response"]["status"] == "in_progress",
              f"deltas {dl!r}")
        x, ev = go(dict(rb, include=["message.output_text.logprobs"], top_logprobs=1, stream=True))
        d = [e for e in ev if e["type"] == "response.output_text.delta"]
        dn = [e for e in ev if e["type"] == "response.output_text.done"]
        part = ev[-1]["response"]["output"][1]["content"][0]["logprobs"]
        check(len(dn) == 1 and sum((e["logprobs"] for e in d), []) == dn[0]["logprobs"] == part and
              len(part) >= len(ans) and d[0]["logprobs"], f"streamed logprobs: {len(part)} entries, "
              f"deltas {[len(e['logprobs']) for e in d]}")
        g = get(a["id"], "k1")
        check(g == a, f"GET: {body_of(g)!r:.200}")
        check(code(get(a["id"], "k2")) == 404 and code(get(a["id"], None)) == 404, "another caller's GET")
        # the tool's result sent back: the history = the first request's input + its output (instructions not carried)
        ch.reply = text(2, 73)
        b2 = {"previous_response_id": a["id"], "tools": T, "temperature": 0, "max_output_tokens": 20,
              "input": [{"type": "function_call_output", "call_id": o[2]["call_id"], "output": "42"}]}
        n_seen = len(ch.seen)
        c2, _ = go(b2)
        check(isinstance(c2, dict) and c2["previous_response_id"] == a["id"], f"tool turn: {body_of(c2)!r:.200}")
        msgs = ch.seen[n_seen][0]
        want = [{"role": "user", "content": "q"},
                {"role": "assistant", "reasoning_content": o[0]["content"][0]["text"],
                 "content": o[1]["content"][0]["text"],
                 "tool_calls": [{"id": o[2]["call_id"], "type": "function",
                                 "function": {"name": "get", "arguments": '{"n": 0}'}}]},
                {"role": "tool", "tool_call_id": o[2]["call_id"], "content": "42"}]
        check(msgs == want, f"tool turn's messages: {msgs}")
        c3, _ = go({"previous_response_id": c2["id"], "input": "more", "temperature": 0, "max_output_tokens": 20})
        msgs = ch.seen[-1][0]
        # (c2 thought all along — no </think>: its output a reasoning item and an empty message, the chat reply's "")
        check(isinstance(c3, dict) and [x["type"] for x in c2["output"]] == ["reasoning", "message"] and msgs == want + [
            {"role": "assistant", "reasoning_content": c2["output"][0]["content"][0]["text"], "content": ""},
            {"role": "user", "content": "more"}], f"a chain of three: {msgs}")
        x, _ = go(dict(b2), "k2")
        check(code(x) == 404 and "not found" in x.body["error"]["message"],
              f"another caller's previous_response_id: {code(x)}")
        # store false; a record larger than the store
        x, _ = go({"input": "q", "store": False, "temperature": 0, "max_output_tokens": 4})
        check(x["store"] is False and code(get(x["id"], "k1")) == 404, f"store false: {x['store']}")
        app_small = A.build(ch, R.s, "fake/model", 8192, {}, store=A.responses.Store(64 / 2**20, 3600))
        x, _ = asyncio.run(call(app_small, "/v1/responses", {"input": "q", "temperature": 0, "max_output_tokens": 4}))
        check(x["store"] is False, f"a record larger than the store: store {x['store']}")
        # the reply's length: incomplete
        ch.reply = text(30, 74)
        x, _ = go({"input": "q", "temperature": 0, "max_output_tokens": 3})
        check(x["status"] == "incomplete" and x["incomplete_details"] == {"reason": "max_output_tokens"} and
              x["usage"]["output_tokens"] == 3, f"length: {x['status']} {x['incomplete_details']}")
        _, ev = go({"input": "q", "temperature": 0, "max_output_tokens": 3, "stream": True})
        check(ev[-1]["type"] == "response.incomplete", f"length streamed: {ev[-1]['type']}")
        # a long wait (the prompt's read): ": ping" comments, the events as without them
        ch.reply, R.eng.delay, A.PING_S = text(3, 79), 0.15, 0.05
        _, ev = go({"input": "q", "temperature": 0, "max_output_tokens": 8, "stream": True})
        R.eng.delay, A.PING_S = 0.0, 25.0
        check(pings and all(p == ": ping\n\n" for p in pings) and ev[-1]["type"] == "response.completed" and
              [e["sequence_number"] for e in ev] == list(range(len(ev))), f"pings: {len(pings)} · {ev[-1]['type']}")
        # Codex's first request, streamed: the dropped tools leave a reply as before
        ch.reply = text(2, 76) + [THINK_END] + text(2, 77) + [TOOL_TOK]
        ch.call = ("multi_agent_v1__spawn_agent", '{"n": 0}')
        x, ev = go(codex, None)
        check(ev and ev[-1]["type"] == "response.completed" and ev[-1]["response"]["store"] is False,
              f"Codex's first request: {[e['type'] for e in ev or []][-3:]} {body_of(x)!r:.160}")
        fc = ev[-1]["response"]["output"][-1]
        check(fc["type"] == "function_call" and fc["name"] == "spawn_agent" and fc["namespace"] == "multi_agent_v1",
              f"a namespace tool's call split back: {fc}")
        # sent back as Codex does (store false: the whole history; the reasoning as text): the call's name flat again
        n_seen = len(ch.seen)
        back = codex["input"] + [{k: v for k, v in it.items() if k != "id"} for it in ev[-1]["response"]["output"]] + \
            [{"type": "function_call_output", "call_id": fc["call_id"], "output": "spawned"}]
        ch.call = None
        x, _ = go(dict(codex, input=back, stream=False))
        m = ch.seen[n_seen][0]
        check(isinstance(x, dict) and m[2]["tool_calls"][0]["function"]["name"] == "multi_agent_v1__spawn_agent" and
              m[2]["reasoning_content"] and m[3] == {"role": "tool", "tool_call_id": fc["call_id"],
                                                     "content": "spawned"}, f"the namespace call sent back: {m[2:]}")
        # a custom tool's call: a custom_tool_call item (streamed: its input events), back as {"input": …}
        ch.reply, ch.call = [TOOL_TOK], ("apply_patch", '{"input": "*** Begin Patch"}')
        x, ev = go(dict(codex, reasoning={"effort": "none"}))
        ct = ev[-1]["response"]["output"][-1]
        check(ct["type"] == "custom_tool_call" and ct["name"] == "apply_patch" and ct["input"] == "*** Begin Patch" and
              [e["type"] for e in ev if "custom_tool_call_input" in e["type"]] == [
                  "response.custom_tool_call_input.delta", "response.custom_tool_call_input.done"],
              f"a custom tool's call: {ct}")
        n_seen = len(ch.seen)
        x, _ = go(dict(codex, stream=False, input=codex["input"] + [
            {"type": "custom_tool_call", "call_id": ct["call_id"], "name": "apply_patch", "input": ct["input"]},
            {"type": "custom_tool_call_output", "call_id": ct["call_id"], "output": "done"}]))
        m = ch.seen[n_seen][0]
        check(isinstance(x, dict) and m[2]["tool_calls"][0]["function"] == {
            "name": "apply_patch", "arguments": '{"input": "*** Begin Patch"}'} and m[3]["content"] == "done",
              f"the custom call sent back: {m[2:]}")
        ch.call = None
        # a history from another server (an Agents SDK handoff): hosted calls with their result → a call + a tool
        # message; those without one dropped
        ch.reply = text(2, 78)
        hosted = [{"role": "user", "content": "q"},
                  {"type": "web_search_call", "id": "ws_1", "status": "completed",
                   "action": {"type": "search", "query": "q"}},
                  {"type": "mcp_call", "id": "mcp_1", "server_label": "s", "name": "t", "arguments": "{}",
                   "output": "o"},
                  {"type": "code_interpreter_call", "id": "ci_1", "code": "print(1)",
                   "outputs": [{"type": "logs", "logs": "1"}]},
                  {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a"}]},
                  {"type": "reasoning", "id": "rs_x", "summary": [{"type": "summary_text", "text": "s"}],
                   "encrypted_content": "gAAA"},
                  {"type": "image_generation_call", "id": "ig_1", "result": "QUJD"},
                  {"type": "shell_call", "call_id": "sh_1", "action": {"commands": ["ls"]}},
                  {"type": "shell_call_output", "call_id": "sh_1", "output": [{"stdout": "f", "stderr": ""}]},
                  {"type": "item_reference", "id": "x"},
                  {"role": "user", "content": "next"}]
        n_seen = len(ch.seen)
        x, _ = go({"input": hosted, "temperature": 0, "max_output_tokens": 4})
        m = ch.seen[n_seen][0]
        want = [{"role": "user", "content": "q"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "mcp_1", "type": "function", "function": {"name": "s__t", "arguments": "{}"}},
                    {"id": "ci_1", "type": "function", "function": {"name": "code_interpreter",
                                                                    "arguments": '{"code": "print(1)"}'}}]},
                {"role": "tool", "tool_call_id": "mcp_1", "content": "o"},
                {"role": "tool", "tool_call_id": "ci_1", "content": "1"},
                {"role": "assistant", "content": "a"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "sh_1", "type": "function", "function": {"name": "shell",
                                                                    "arguments": '{"commands": ["ls"]}'}}]},
                {"role": "tool", "tool_call_id": "sh_1", "content": '[{"stdout": "f", "stderr": ""}]'},
                {"role": "user", "content": "next"}]
        check(isinstance(x, dict) and m == want, f"a handoff's hosted items: {m}")
        # refused
        for name, b, text_ in (
                ("background with stream", {"input": "q", "background": True, "stream": True}, "background"),
                ("conversation", {"input": "q", "conversation": "c1"}, "conversation"),
                ("prompt", {"input": "q", "prompt": {"id": "p"}}, "prompt"),
                ("hosted tool_choice", {"input": "q", "tools": T, "tool_choice": {"type": "web_search"}},
                 "tool_choice"),
                ("text.format", {"input": "q", "text": {"format": {"type": "yaml"}}}, "text.format"),
                ("json_schema without a guide", {"input": "q", "text": {"format": {"type": "json_schema"}}},
                 "response_format"),
                ("top_logprobs", {"input": "q", "top_logprobs": 21}, "top_logprobs must be"),
                ("truncation", {"input": "q", "truncation": "auto"}, "truncation"),
                ("input", {"input": 5}, "input must be"),
                ("an unknown item", {"input": [{"type": "nothing_known", "id": "x"}]}, "nothing_known"),
                ("file", {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]},
                 "input_file"),
                ("file_id image", {"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "f"}]}]},
                 "file_id"),
                ("allowed_tools", {"input": "q", "tools": T, "tool_choice": {"type": "allowed_tools"}}, "tool_choice"),
                ("stream", {"input": "q", "stream": "yes"}, "stream must be"),
                ("effort", {"input": "q", "reasoning": {"effort": "bogus"}}, "reasoning effort"),
                ("max_output_tokens", {"input": "q", "max_output_tokens": 0}, "max_tokens"),
                ("required without tools", {"input": "q", "tool_choice": "required"}, "tools"),
                ("past the context", {"input": "q", "max_output_tokens": 9000}, "max_model_len")):
            x, _ = go(b)
            check(code(x) == 400 and text_ in x.body["error"]["message"],
                  f"refused {name}: {code(x)} {body_of(x)!r:.160}")
        R2 = Run(eng=_NoGlp("rank0"), vocab=0)  # an engine without tok_lp / logit_bias: the chat endpoint's 400s
        app2 = A.build(ch, R2.s, "fake/model", 8192, {}, store=A.responses.Store(1, 3600))
        for k, v, text_ in (("include", ["message.output_text.logprobs"], "logprobs are unavailable"),
                            ("logit_bias", {"5": 1}, "logit_bias is unavailable")):
            x, _ = asyncio.run(call(app2, "/v1/responses", {"input": "q", "max_output_tokens": 4, k: v}))
            check(code(x) == 400 and text_ in x.body["error"]["message"], f"no call: {k} → {code(x)} {body_of(x)!r:.120}")
        R2.stop()
        x, _ = go(None, raw=b"{not json")
        check(code(x) == 400 and "invalid JSON" in x.body["error"]["message"], f"bad JSON: {code(x)}")
        x, _ = go({"input": "q", "previous_response_id": "resp_none"})
        check(code(x) == 404 and x.body["error"]["param"] == "previous_response_id", f"unknown previous: {x.body}")
        # an engine error: 503 (Retry-After); streamed: error + response.failed
        sub = R.s.submit

        def refuse(r):
            r.error, r.retry_after = "memory below the floor", 3
            r.push([], "error")
        R.s.submit = refuse
        x, _ = go({"input": "q", "max_output_tokens": 4})
        check(code(x) == 503 and x.headers.get("Retry-After") == "3", f"engine error: {code(x)}")
        _, ev = go({"input": "q", "max_output_tokens": 4, "stream": True})
        check([e["type"] for e in ev[-2:]] == ["error", "response.failed"] and ev[-2]["param"] is None and
              ev[-1]["response"]["status"] == "failed" and [e["sequence_number"] for e in ev] == list(range(len(ev))),
              f"engine error streamed: {ev[-2:]}")
        R.s.submit = sub
        # a client that leaves: the request is cancelled (streamed: after its first piece; not streamed: 499)
        ch.reply = text(200, 75)  # (≥ 2 s at 0.05 s a round: the front looks for a gone client once a second)
        R.eng.delay = 0.05

        async def leave():
            resp = await app.routes["/v1/responses"](_HttpReq({"input": "q", "temperature": 0,
                                                               "max_output_tokens": 200, "stream": True}, "k1"))
            seen = []
            async for c in resp.body:
                seen.append(c)
                if "_text.delta" in c:
                    break
            await resp.body.aclose()
            return seen
        seen = asyncio.run(leave())
        r = reqs[-1]
        t0 = time.time()
        while r.state != "done" and time.time() - t0 < 5:
            time.sleep(0.02)
        check(r.cancelled and r.state == "done" and r.n_out < 200 and not any("completed" in c for c in seen),
              f"a stream left: cancelled {r.cancelled} · {r.state} · {r.n_out} tokens")
        x, _ = go({"input": "q", "temperature": 0, "max_output_tokens": 200}, gone=True)
        r = reqs[-1]
        check(code(x) == 499 and r.cancelled, f"a reply left: {code(x)}")
        R.eng.delay = 0.0
        R.stop()


class _LiveParser:
    """the toolstream scene's stand-in model parser, streaming its calls live with the common proto/stream.LiveCalls
    as the models' parsers do: TOOL_TOK opens a call to chat.call (name, key) — its header and the key at once —,
    each token after it is the value's next text (escapes and a non-ASCII letter in every piece), CALL_END closes it
    (the parse: {key: the value}); a reply that ends inside a call (cut): no call, the header left open (LiveCalls.drop);
    anything else is content"""

    def __init__(self, chat, thinking, tl=None, suppress=False, max_calls=None, stream=False, **kw):
        from proto.stream import LiveCalls
        self.live = LiveCalls(stream and tl and not suppress and max_calls is None)
        self.name, self.key = chat.call
        self.st, self.n, self.raw, self.p = "content", 0, [], None

    @staticmethod
    def val(t):
        return f'{t}"\\\n\u00e9 '

    def feed(self, toks, final=False):
        import json
        from proto.stream import Pairs, add_call
        ev = []
        for t in toks:
            if self.st == "content" and t == TOOL_TOK:
                self.st, self.raw, self.p = "call", [], Pairs(self.live, self.n)
                if self.live.head(ev, self.n, self.name):
                    self.p.key(ev, self.key, True)
            elif self.st == "call" and t == CALL_END:
                args = {self.key: "".join(self.raw)}
                if self.live.streamed(self.n):
                    self.live.done(ev, self.n, {"id": "x", "type": "function", "function": {
                        "name": self.name, "arguments": json.dumps(args, ensure_ascii=False)}})
                else:
                    add_call(ev, self.n, self.name, args)
                self.n, self.st = self.n + 1, "content"
            elif self.st == "call":
                self.raw.append(self.val(t))
                self.p.text(ev, self.raw[-1])
            elif t != EOS:
                ev.append(("content", f"{t} "))
        if final and self.st == "call":
            self.live.drop("cut")
        return ev


def scene_toolstream():
    """tool calls streamed live (Mia's 0048; proto/stream.LiveCalls) through the HTTP front (the stand-in parser above,
    draft rounds): the chat stream — a header (index, id, type, name, arguments ""), then argument pieces, joined = the
    call's arguments of the same request not streamed, byte for byte; finish tool_calls; a long call (1,500 tokens:
    over 1,000 pieces); two calls; one call (parallel_tool_calls false) and tool_choice none as before (whole / none);
    a call cut by max_tokens: its header and pieces, finish length, no tool_calls in the whole reply — and
    /v1/responses: the item at its header (output_item.added), each piece a function_call_arguments.delta (a custom
    tool's: custom_tool_call_input.delta of its input's text), joined = the .done's = the item's = the whole
    response's; the cut call's item closed incomplete. Per engine, the models' own parsers: their
    engine/tests/chat_check.py's stream part (DSV4.1 C, Hy4.1 C, Muse Glimmer E, Mistral 5 Flash / Nano C: a long
    call each) and their response_format grammar part (R: the model's vocabulary, xgrammar) — run here when
    PLUS_TOOLSTREAM_MODELS
    names their tokenizer folders ("folder=dir,…", e.g. deepseek-v4.1-flash=/models/x), else said and skipped"""
    import asyncio
    import json
    import subprocess

    def sse(chunks):
        out = []
        for c in chunks:
            if c.startswith(":"):
                continue
            if c.startswith("event:"):
                out.append(json.loads(c.split("\n")[1][6:]))
            elif c.startswith("data: ") and not c.startswith("data: [DONE]"):
                out.append(json.loads(c[6:]))
        return out

    async def call(app, path, b):
        resp = await app.routes[path](_HttpReq(b))
        if hasattr(resp, "body") and not isinstance(resp.body, (dict, type(None))):
            return sse([x async for x in resp.body])
        return resp if isinstance(resp, dict) else resp.body

    def tool_deltas(ev):
        return [d for e in ev if e.get("choices") for d in (e["choices"][0]["delta"].get("tool_calls") or ())]

    with _app(_LiveParser) as A:
        A.normalize_tools = lambda t: t
        A.thinking_mode = _effort
        ch = _RespChat()

        def run(path, b, reply, name=("write", "content")):
            ch.reply, ch.call = reply, name
            R = Run(slots=1, block=4)
            app = A.build(ch, R.s, "fake/model", 16384, {}, store=A.responses.Store(1, 3600))
            out = asyncio.run(call(app, path, b))
            R.stop()
            return out

        T = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}]
        base = {"messages": [{"role": "user", "content": "go"}], "tools": T, "reasoning_effort": "none",
                "max_tokens": 4000}
        long_ = [TOOL_TOK] + text(1500, 71) + [CALL_END]
        cases = [("one call", text(3, 70) + [TOOL_TOK] + text(5, 72) + [CALL_END]),
                 ("long call", long_),
                 ("two calls", [TOOL_TOK] + text(4, 73) + [CALL_END] + [TOOL_TOK] + text(6, 74) + [CALL_END])]
        for name, reply in cases:
            whole = run("/v1/chat/completions", base, reply)
            want = [c["function"]["arguments"] for c in whole["choices"][0]["message"]["tool_calls"]]
            ev = run("/v1/chat/completions", dict(base, stream=True), reply)
            got, heads, fin = {}, [], None
            for d in tool_deltas(ev):
                if "id" in d:
                    heads.append(d)
                got.setdefault(d["index"], []).append(d["function"]["arguments"])
            fin = [e["choices"][0]["finish_reason"] for e in ev if e.get("choices") and e["choices"][0]["finish_reason"]]
            joined = ["".join(got[i]) for i in sorted(got)]
            check(joined == want and all(h["function"]["arguments"] == "" for h in heads) and fin == ["tool_calls"],
                  f"chat {name}: pieces joined = the whole reply's arguments ({[len(g) for g in got.values()]} "
                  f"pieces, finish {fin})")
            if name == "long call":
                check(len(got[0]) > 1000, f"chat long call: {len(got[0])} pieces")
        # with log-probabilities (lp-wire): the same pieces; every generated token's entry given out once
        reply = text(3, 70) + [TOOL_TOK] + text(5, 72) + [CALL_END]
        whole = run("/v1/chat/completions", base, reply)
        want = [c["function"]["arguments"] for c in whole["choices"][0]["message"]["tool_calls"]]
        ev = run("/v1/chat/completions", dict(base, stream=True, logprobs=True, top_logprobs=2), reply)
        ds = tool_deltas(ev)
        lps = [x for e in ev if e.get("choices") for x in ((e["choices"][0].get("logprobs") or {}).get("content")
                                                           or ())]
        check("".join(d["function"]["arguments"] for d in ds) == want[0] and ds[0]["function"]["arguments"] == ""
              and len(lps) == len(reply), f"chat with logprobs: the pieces joined = the arguments, {len(lps)} "
                                          f"log-probability entries for {len(reply)} tokens")
        reply = [TOOL_TOK] + text(5, 75) + [CALL_END]
        for name, extra in (("one call (parallel_tool_calls false)", {"parallel_tool_calls": False}),
                            ("tool_choice none", {"tool_choice": "none"})):
            ds = tool_deltas(run("/v1/chat/completions", dict(base, stream=True, **extra), reply))
            check(len(ds) == (1 if "one" in name else 0) and all(d["function"]["arguments"] for d in ds),
                  f"chat {name}: as before ({len(ds)} delta(s), whole)")
        cut = [TOOL_TOK] + text(40, 76) + [CALL_END]
        ev = run("/v1/chat/completions", dict(base, stream=True, max_tokens=10), cut)
        ds = tool_deltas(ev)
        fin = [e["choices"][0]["finish_reason"] for e in ev if e.get("choices") and e["choices"][0]["finish_reason"]]
        check(bool(ds) and ds[0]["function"]["arguments"] == "" and not "".join(
            d["function"]["arguments"] for d in ds).endswith("}") and fin == ["length"],
            f"chat cut call: header and pieces, left open, finish {fin}")
        whole = run("/v1/chat/completions", dict(base, max_tokens=10), cut)
        check("tool_calls" not in whole["choices"][0]["message"] and whole["choices"][0]["finish_reason"] == "length",
              "chat cut call, not streamed: no call, finish length")

        # -- /v1/responses: a function and a custom tool
        RT = [{"type": "function", "name": "write", "parameters": {"type": "object"}},
              {"type": "custom", "name": "apply_patch"}]
        rb = {"input": "go", "tools": RT, "reasoning": {"effort": "none"}, "max_output_tokens": 4000}
        for name, reply, cl in (("long call", long_, ("write", "content")),
                                ("custom tool", [TOOL_TOK] + text(300, 77) + [CALL_END], ("apply_patch", "input"))):
            whole = run("/v1/responses", rb, reply, cl)
            item = [x for x in whole["output"] if x["type"] in ("function_call", "custom_tool_call")][0]
            field = "arguments" if item["type"] == "function_call" else "input"
            kind = "function_call_arguments" if field == "arguments" else "custom_tool_call_input"
            ev = run("/v1/responses", dict(rb, stream=True), reply, cl)
            types_ = [e["type"] for e in ev]
            deltas = [e["delta"] for e in ev if e["type"] == f"response.{kind}.delta"]
            done = [e for e in ev if e["type"] == f"response.{kind}.done"]
            fin = [e for e in ev if e["type"] == "response.completed"]
            sitem = [x for x in (fin[0]["response"]["output"] if fin else []) if x["type"] == item["type"]]
            added = types_.index("response.output_item.added") if "response.output_item.added" in types_ else 1 << 30
            first = types_.index(f"response.{kind}.delta") if deltas else -1
            ok = ("".join(deltas) == item[field] and done and done[0][field] == item[field] and sitem
                  and sitem[0][field] == item[field] and len(deltas) > 100 and added < first)
            check(ok, f"responses {name}: {len(deltas)} {kind}.delta joined = .done = the item = the whole "
                      f"response's ({len(item[field])} characters)")
        ev = run("/v1/responses", dict(rb, stream=True, max_output_tokens=10), cut)
        inc = [e for e in ev if e["type"] == "response.incomplete"]
        its = inc[0]["response"]["output"] if inc else []
        check(bool(inc) and bool(its) and its[-1]["type"] == "function_call" and its[-1]["status"] == "incomplete",
              f"responses cut call: the item closed incomplete {[(x['type'], x['status']) for x in its]}")

    # -- per engine: the models' own parsers (their chat_check stream part, with their tokenizers)
    tree = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dirs = dict(x.split("=", 1) for x in os.environ.get("PLUS_TOOLSTREAM_MODELS", "").split(",") if "=" in x)
    for m, p in (("deepseek-v4.1-flash", "C"), ("hy4.1-flash", "C"), ("muse-glimmer-1.5", "E"),
                 ("mistral-5-flash", "C"), ("mistral-5-nano", "C")):
        chk = os.path.join(tree, "models", m, "engine", "tests", "chat_check.py")
        if not os.path.exists(chk):
            continue
        if m not in dirs:
            _out("toolstream", f"{m}: its parser's stream part skipped (PLUS_TOOLSTREAM_MODELS names no tokenizer)")
            continue
        for part in (p, "R"):  # (the stream part, then response_format's grammar on the model's vocabulary)
            r = subprocess.run([sys.executable, chk, "--model", dirs[m], "--part", part], capture_output=True,
                               text=True)
            tail = (r.stdout.strip().splitlines() or [""])[-1]
            fails = [x.strip() for x in r.stdout.splitlines() if x.strip().startswith("FAIL")]
            check(r.returncode == 0, f"{m}: chat_check --part {part}: {tail} {fails[:3]} {r.stderr[-300:]}")
            _out("toolstream", f"{m}: chat_check --part {part}: {tail}")


def scene_rfbg():
    """response_format beside tools and background responses, through the HTTP front (a stand-in guide, draft rounds) —
    OpenAI's meaning: response_format with tools and tool_choice auto is the grammar's answer without P808 (the calls'
    grammar not armed); with P808 (a stand-in call guide) the reply a call block or the schema's answer (grammar.Either
    of the two stand-in matchers: the fake draw takes the lower allowed id — a call, then the JSON); required / named:
    the forced call, the schema not applied (200, no JSON matcher made); with thinking (a reply that opens its own blocks too) the thinking free and
    the grammar from its end; /v1/responses text.format beside tools (codex exec
    --output-schema) served. background: true — the response at once (queued), GET polls it to the same response the
    request gives without background; cancel → status cancelled (again: the same; not background: 400; ended: 400;
    unknown: 404); with stream or store false a 400; truncation auto a 400 (TensorFold)"""
    import asyncio
    import json

    body = text(5, 91)
    E = text(40, 92) + text(4, 93) + body + [EOS] + text(30, 94) + text(4, 93)
    C = chat(300, 96)  # (a prompt the fake model thinks on: the budget's </think> ends the thinking)
    seq = text(6, 95)
    tools = [{"type": "function", "function": {"name": "get", "parameters": {"type": "object"}}}]
    msgs = [{"role": "user", "content": "x"}]

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in ("id", "created_at", "item_id", "background")}
        return [strip(x) for x in o] if isinstance(o, list) else o

    def code(resp):
        return getattr(resp, "status_code", 200)

    def msg(resp):
        b = resp.body if not isinstance(resp, dict) else resp
        return (b.get("error") or {}).get("message", "") if isinstance(b, dict) else ""

    with _app(_TextParser) as A:
        A.normalize_tools = lambda t: t
        for block in (0, 4):
            tag = f"block {block}"
            R = Run(block=block)
            ch = _LpChat(E)
            J = _FakeJson(seq)
            J.whole = lambda tg, J=J: (J.schemas.append(tg), J._new())[1]
            app = A.build(ch, R.s, "fake/model", 8192, vocab=fake_engine.VOCAB, jguide=J,
                          store=A.responses.Store(1, 3600))

            def post(b, path="/v1/chat/completions"):
                return asyncio.run(app.routes[path](_HttpReq(b)))

            want = "".join(f"{t} " for t in seq)
            # tools + response_format, tool_choice auto: the grammar's answer
            t = post({"messages": msgs, "tools": tools, "max_tokens": 20, "temperature": 0,
                      "response_format": {"type": "json_object"}})
            check(code(t) == 200 and t["choices"][0]["message"]["content"] == want and J.made[-1].done,
                  f"{tag}: tools + response_format (auto) → {code(t)} {msg(t) or t['choices'][0]['message']!r:.120}")
            ch.force_ids, ch.call_end = (lambda named=None: list(CALL)), CALL_END
            for tc in ("required", {"type": "function", "function": {"name": "get"}}):
                n = len(J.made)
                t = post({"messages": msgs, "tools": tools, "tool_choice": tc, "max_tokens": 20, "temperature": 0,
                          "response_format": {"type": "json_object"}})
                c_ = t["choices"][0]["message"]["content"] if code(t) == 200 else msg(t)
                check(code(t) == 200 and c_.startswith(f"{CALL[0]} {CALL[1]} ") and len(J.made) == n,
                      f"{tag}: tools + response_format, tool_choice {tc!r:.40} → {code(t)} the forced call {c_!r:.60}")
            # with P808 (a stand-in call guide): a call block or the schema's answer (grammar.Either)
            import grammar
            big = fake_engine.VOCAB - 1 if seq[0] != fake_engine.VOCAB - 1 else fake_engine.VOCAB - 2
            for cs, what in ((list(CALL) + text(3, 97), "a call"), ([big] + text(3, 98), "the JSON")):
                made = []
                G = types.SimpleNamespace(arm=lambda tl: None, calls=lambda tl, one, cs=cs: (
                    lambda: (made.append(FakeGM(cs, EOS, [])), made[-1])[1]))

                def either(schema, calls, trig=None, outside=False, J=J):
                    J.schemas.append(schema)
                    new = lambda: grammar.Either([J._new(), calls()])  # noqa: E731
                    return new() if trig is None else types.SimpleNamespace(trig=trig, outside_thinking=outside,
                                                                            new=new)
                J.either = either
                app2 = A.build(ch, R.s, "fake/model", 8192, guide=G, vocab=fake_engine.VOCAB, jguide=J)
                t = asyncio.run(app2.routes["/v1/chat/completions"](_HttpReq(
                    {"messages": msgs, "tools": tools, "max_tokens": 20, "temperature": 0,
                     "response_format": {"type": "json_object"}})))
                c_ = t["choices"][0]["message"]["content"] if code(t) == 200 else msg(t)
                exp = "".join(f"{x} " for x in cs) if what == "a call" else want
                check(code(t) == 200 and c_ == exp and (made[-1].done if what == "a call" else J.made[-1].done),
                      f"{tag}: tools + response_format (auto, P808) → {what}: {code(t)} {c_!r:.80}")
                del J.either
            del ch.force_ids, ch.call_end
            # thinking on, a model whose reply opens its own blocks too (think_open): the thinking free, the grammar
            # armed at the thinking's end (TensorFold's `after`, vLLM's is_reasoning_end) — here the budget's </think>
            ch.prompt, ch.reasoning, ch.think_open = C, True, (THINK,)
            n = len(J.made)
            t = post({"messages": msgs, "max_tokens": 40, "temperature": 0, "thinking_token_budget": 3,
                      "response_format": {"type": "json_object"}})
            c_ = t["choices"][0]["message"]["content"] if code(t) == 200 else ""
            check(code(t) == 200 and c_.endswith(want) and c_ != want and len(J.made) == n + 1 and J.made[-1].done,
                  f"{tag}: thinking (think_open): free, then the grammar's answer → {code(t)} {msg(t) or c_!r:.100}")
            ch.prompt, ch.reasoning, ch.think_open = E, False, None
            # /v1/responses: text.format beside tools (codex exec --output-schema)
            rb = {"input": "x", "tools": [{"type": "function", "name": "get", "parameters": {"type": "object"}}],
                  "text": {"format": {"type": "json_schema", "name": "o", "schema": {"type": "object"}}},
                  "max_output_tokens": 20, "temperature": 0, "reasoning": {"effort": "none"}}
            t = post(rb, "/v1/responses")
            check(code(t) == 200 and t["status"] == "completed" and t["output"][-1]["content"][0]["text"] == want,
                  f"{tag}: responses text.format + tools → {code(t)} {msg(t) or t.get('status')!r:.100}")
            whole = post(dict(rb, text=None), "/v1/responses")

            # background
            async def flow():
                q = await app.routes["/v1/responses"](_HttpReq(dict(rb, text=None, background=True)))
                first = dict(q)
                rid = q["id"]
                for _ in range(2000):
                    g = await app.routes["/v1/responses/{rid}"](rid, _HttpReq({}))
                    if isinstance(g, dict) and g["status"] not in ("queued", "in_progress"):
                        return first, g
                    await asyncio.sleep(0.005)
                return first, None
            first, done = asyncio.run(flow())
            check(first["status"] == "queued" and first["background"] is True and done is not None and
                  done["status"] == "completed" and strip(done["output"]) == strip(whole["output"]),
                  f"{tag}: background → {first['status']}, then {done and done['status']} = the reply without it")
            for extra, words in (({"stream": True}, "with stream: true"), ({"store": False}, "needs store: true")):
                t = post(dict(rb, background=True, **extra), "/v1/responses")
                check(code(t) == 400 and words in msg(t), f"{tag}: background {extra} → {code(t)} {msg(t)!r:.80}")
            t = post(dict(rb, truncation="auto"), "/v1/responses")
            check(code(t) == 400 and "truncation" in msg(t), f"{tag}: truncation auto → {code(t)}")

            async def cancel_flow():
                R.eng.delay = 0.002
                q = await app.routes["/v1/responses"](_HttpReq(dict(rb, text=None, background=True, ignore_eos=True,
                                                                     max_output_tokens=4000)))
                await asyncio.sleep(0.05)
                c1 = await app.routes["/v1/responses/{rid}/cancel"](q["id"], _HttpReq({}))
                c2 = await app.routes["/v1/responses/{rid}/cancel"](q["id"], _HttpReq({}))
                g = await app.routes["/v1/responses/{rid}"](q["id"], _HttpReq({}))
                R.eng.delay = 0
                nb = await app.routes["/v1/responses/{rid}/cancel"](whole["id"], _HttpReq({}))
                ended = await app.routes["/v1/responses/{rid}/cancel"](done["id"], _HttpReq({}))
                nf = await app.routes["/v1/responses/{rid}/cancel"]("resp_none", _HttpReq({}))
                return c1, c2, g, nb, ended, nf
            c1, c2, g, nb, ended, nf = asyncio.run(cancel_flow())
            check(isinstance(c1, dict) and c1["status"] == "cancelled" and c2["status"] == "cancelled" and
                  g["status"] == "cancelled" and code(nb) == 400 and "background: true" in msg(nb) and
                  code(ended) == 400 and "already ended" in msg(ended) and code(nf) == 404,
                  f"{tag}: cancel → {c1.get('status') if isinstance(c1, dict) else c1} / again "
                  f"{c2.get('status') if isinstance(c2, dict) else c2} / GET {g.get('status')} · not background "
                  f"{code(nb)} · ended {code(ended)} · unknown {code(nf)}")
            R.stop()


# ---- /v1/messages: the chat path's requests in Anthropic's Messages API form -----------------------------------------
def _acc(ev):
    """Anthropic stream events → (the message they build, as the SDKs' accumulators do; the signature_delta count),
    checking the order: message_start first, each block started at its index, its deltas inside it, its stop before the
    next, message_delta then message_stop last"""
    import json
    check(ev and ev[0]["type"] == "message_start" and ev[0]["message"]["content"] == [],
          f"msgs stream: message_start first ({[e['type'] for e in ev[:2]]})")
    msg, blocks, js, open_, sigs = dict(ev[0]["message"]), [], {}, None, 0
    for e in ev[1:-2]:
        t = e["type"]
        if t == "content_block_start":
            check(open_ is None and e["index"] == len(blocks), f"msgs stream: block {e['index']} opened at "
                                                               f"{len(blocks)} with {open_} open")
            blocks.append(dict(e["content_block"]))
            open_, js[e["index"]] = e["index"], ""
        elif t == "content_block_delta":
            d, b = e["delta"], blocks[e["index"]]
            check(e["index"] == open_, f"msgs stream: a delta of block {e['index']} with {open_} open")
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            elif d["type"] == "signature_delta":
                b["signature"], sigs = d["signature"], sigs + 1
            elif d["type"] == "input_json_delta":
                js[e["index"]] += d["partial_json"]
        elif t == "content_block_stop":
            check(e["index"] == open_, f"msgs stream: stop of {e['index']} with {open_} open")
            if blocks[open_]["type"] == "tool_use":
                try:  # (a call cut by max_tokens: its pieces so far — the SDKs parse them as partial JSON)
                    blocks[open_]["input"] = json.loads(js[open_]) if js[open_] else {}
                except ValueError:
                    blocks[open_]["input"] = None
            open_ = None
        else:
            check(False, f"msgs stream: event {t} inside the blocks")
    check([e["type"] for e in ev[-2:]] == ["message_delta", "message_stop"] and open_ is None,
          f"msgs stream: ends {[e['type'] for e in ev[-2:]]}, open {open_}")
    msg.update(ev[-2]["delta"], usage=ev[-2]["usage"], content=blocks)
    return msg, sigs, js


def scene_msgs():
    """/v1/messages through the HTTP front (server/messages.py; draft rounds, the resp scene's stand-in parser / chat):
    a Messages request and the chat request it stands for make the same engine calls (a fresh engine each) and the same
    request — text with sampling, every effort, thinking enabled + budget / disabled / between_tools / adaptive,
    tool_choice auto / any / tool / none + disable_parallel_tool_use, stop_sequences, output_config.format, a Claude
    Code history (system blocks with the billing header, images base64 / url, a document, thinking read back,
    redacted_thinking dropped, tool_use, tool_result with text and an image, system messages among the messages); the
    reply's blocks (thinking, text, tool_use with a toolu_ id), stop_reason end_turn / tool_use / max_tokens /
    stop_sequence (its string) / model_context_window_exceeded, usage (input + cache_read = the prompt, the second turn
    reused); the stream (event names and order, block indexes, one signature_delta, accumulated = the whole reply),
    `event: ping` in a long wait, calls streamed live (input_json_delta joined = the input; a cut call closed,
    max_tokens); count_tokens = the prompt's tokens; /v1/models' fields; the 400s in Anthropic's shape ("prompt is too
    long: N tokens > M maximum", server tool types, max_tokens, file / PDF sources, mcp_servers); an engine error (503
    overloaded_error; streamed: an error event); a client that leaves (cancelled); the Front: x-api-key and Bearer, its
    401 / 503 in Anthropic's shape on /v1/messages (OpenAI's elsewhere)"""
    import asyncio
    import json
    import re

    pings = []

    def sse(chunks):
        out = []
        for c in chunks:
            name, data = c.split("\n")[:2]
            e = json.loads(data[6:])
            check(name == f"event: {e['type']}", f"event line {name!r} for {e['type']}")
            if e["type"] == "ping":
                pings.append(e)
                continue
            out.append(e)
        return out

    async def call(app, path, b, raw=None, gone=False):
        req = _HttpReq(b, None, raw)
        req.gone = gone
        resp = await app.routes[path](req)
        if hasattr(resp, "body") and not isinstance(resp.body, (dict, type(None))):
            return resp, sse([x async for x in resp.body])
        return resp, None

    def body_of(resp):
        return resp if isinstance(resp, dict) else resp.body

    def code(resp):
        return getattr(resp, "status_code", 200)

    REQ = ("prompt", "max_tokens", "temp", "top_k", "top_p", "seed", "min_p", "pen", "salt", "ignore_eos", "thinking",
           "budget", "force", "prefix_out", "stop_tok", "one_call", "n_prompt", "bias", "glp", "stop_ids", "min_tok")

    with _app(_RespParser) as A:
        A.normalize_tools = lambda t: t
        A.thinking_mode = _effort
        ch = _RespChat()

        def fresh(path, b):
            R = Run(slots=1, block=4)
            reqs, submit = [], R.s.submit
            R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
            app = A.build(ch, R.s, "fake/model", 8192, {"budget_low": 6}, jguide=_FakeJson(text(6, 85)))
            resp, _ = asyncio.run(call(app, path, b))
            R.stop()
            check(len(reqs) == 1, f"{path}: {len(reqs)} requests submitted · {body_of(resp)!r:.200}")
            return resp, {k: getattr(reqs[0], k, None) for k in REQ}, [x for x in R.eng.log if x[0] not in POLL]

        # -- the same engine calls: a Messages request and its chat request
        ch.reply = text(3, 61) + [THINK_END] + text(3, 62)
        hi, HI = [{"role": "user", "content": "hi"}], [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        AT = [{"name": "get", "description": "d", "input_schema": {"type": "object"},
               "cache_control": {"type": "ephemeral"}}]
        TC = [{"type": "function", "function": {"name": "get", "description": "d", "parameters": {"type": "object"}}}]
        png = {"type": "base64", "media_type": "image/png", "data": "QUJD"}
        hist = {"system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=00000;"},
                           {"type": "text", "text": "You are X.", "cache_control": {"type": "ephemeral"}},
                           {"type": "text", "text": "Be brief."}],
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image", "source": png},
                                                 {"type": "image", "source": {"type": "url", "url": "https://x/y.png"}},
                                                 {"type": "document", "source": {"type": "text", "media_type":
                                                                                 "text/plain", "data": "doc"}}]},
                    {"role": "system", "content": "remember"},
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "think", "signature": ""},
                        {"type": "redacted_thinking", "data": "QUJD"}, {"type": "text", "text": "ok"},
                        {"type": "tool_use", "id": "toolu_1", "name": "get", "input": {}},
                        {"type": "tool_use", "id": "toolu_2", "name": "get", "input": {"n": 1}}]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "r1"},
                        {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": True, "content": [
                            {"type": "text", "text": "r2"}, {"type": "text", "text": "r3"},
                            {"type": "tool_reference", "tool_name": "x"},
                            {"type": "image", "source": dict(png, data="REVG")}]},
                        {"type": "text", "text": "go on", "cache_control": {"type": "ephemeral"}}]},
                    {"role": "system", "content": [{"type": "text", "text": "note"}]}],
                "tools": AT, "metadata": {"user_id": "u"}, "context_management": {"edits": []},
                "service_tier": "auto", "thinking": {"type": "adaptive", "display": "omitted"},
                "output_config": {"effort": "high"}}
        hist_chat = [{"role": "system", "content": "You are X.\nBe brief."},
                     {"role": "user", "content": [{"type": "text", "text": "a"},
                                                  {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
                                                  {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
                                                  {"type": "text", "text": "doc"},
                                                  {"type": "text", "text": "<system>remember</system>"}]},
                     {"role": "assistant", "content": "ok", "reasoning_content": "think", "tool_calls": [
                         {"id": "toolu_1", "type": "function", "function": {"name": "get", "arguments": "{}"}},
                         {"id": "toolu_2", "type": "function", "function": {"name": "get", "arguments": '{"n": 1}'}}]},
                     {"role": "tool", "tool_call_id": "toolu_1", "content": "r1"},
                     {"role": "tool", "tool_call_id": "toolu_2", "content": "r2\nr3"},
                     {"role": "user", "content": [{"type": "image_url", "image_url":
                                                   {"url": "data:image/png;base64,REVG"}}]},
                     {"role": "user", "content": [{"type": "text", "text": "go on"},
                                                  {"type": "text", "text": "<system>note</system>"}]}]

        def M(**kw):
            return dict({"model": "claude-x", "messages": HI, "max_tokens": 10, "seed": 1}, **kw)

        def C(**kw):
            return dict({"messages": hi, "max_tokens": 10, "seed": 1}, **kw)
        pairs = [("text, sampling", M(temperature=0.7, top_p=0.9, top_k=5, stop_sequences=["zz", "yy"]),
                  C(temperature=0.7, top_p=0.9, top_k=5, stop=["zz", "yy"]))]
        pairs += [(f"effort {e}", M(output_config={"effort": e}), C(reasoning_effort=e))
                  for e in ("low", "medium", "high", "xhigh", "max")]
        pairs += [("effort unset", M(), C()),
                  ("thinking enabled + budget", M(thinking={"type": "enabled", "budget_tokens": 5}),
                   C(thinking_token_budget=5)),
                  ("thinking enabled, effort low", M(thinking={"type": "enabled", "budget_tokens": 2048},
                                                     output_config={"effort": "low"}),
                   C(thinking_token_budget=2048, reasoning_effort="low")),
                  ("thinking disabled", M(thinking={"type": "disabled"}, output_config={"effort": "max"}),
                   C(reasoning_effort="none")),
                  ("thinking between_tools", M(thinking={"type": "between_tools"}), C(reasoning_effort="none")),
                  ("thinking adaptive", M(thinking={"type": "adaptive"}), C()),
                  ("tool_choice auto + disable_parallel", M(tools=AT, tool_choice={
                      "type": "auto", "disable_parallel_tool_use": True}),
                   C(tools=TC, tool_choice="auto", parallel_tool_calls=False)),
                  ("tool_choice any, thinking off", M(tools=AT, tool_choice={"type": "any"},
                                                      thinking={"type": "disabled"}),
                   C(tools=TC, tool_choice="required", reasoning_effort="none")),
                  ("tool_choice tool", M(tools=AT, tool_choice={"type": "tool", "name": "get"}),
                   C(tools=TC, tool_choice={"type": "function", "function": {"name": "get"}})),
                  ("tool_choice none", M(tools=AT, tool_choice={"type": "none"}), C(tools=TC, tool_choice="none")),
                  ("output_config.format", M(thinking={"type": "disabled"}, output_config={
                      "format": {"type": "json_schema", "schema": {"type": "object"}}}),
                   C(reasoning_effort="none", response_format={"type": "json_schema", "json_schema": {
                       "name": "output", "schema": {"type": "object"}}})),
                  ("chat extras", M(min_p=0.1, repetition_penalty=1.1, chat_template_kwargs={"x": 1}),
                   C(min_p=0.1, repetition_penalty=1.1, chat_template_kwargs={"x": 1})),
                  ("Claude Code history", M(**hist), C(messages=hist_chat, tools=TC, reasoning_effort="high"))]
        for name, mb, cb in pairs:
            r1, q1, log1 = fresh("/v1/messages", mb)
            r2, q2, log2 = fresh("/v1/chat/completions", cb)
            check(isinstance(r1, dict) and isinstance(r2, dict), f"{name}: {body_of(r1)!r:.200} / {body_of(r2)!r:.200}")
            check(q1 == q2, f"{name}: the requests differ: " + ", ".join(f"{k} {q1[k]!r:.60} / {q2[k]!r:.60}"
                                                                         for k in REQ if q1[k] != q2[k]))
            k = diff(log1, log2)
            check(log1 == log2 and len(log1) > 3, f"{name}: the engine calls differ at {k}: {log1[k:k + 1]!r:.160} / "
                                                  f"{log2[k:k + 1]!r:.160}")
            u, v = r1["usage"], r2["usage"]
            check(u["input_tokens"] + u["cache_read_input_tokens"] == v["prompt_tokens"] and
                  u["output_tokens"] == v["completion_tokens"], f"{name}: usage {u} / {v}")
        js = ch.seen[-2][0]  # (the history as the template got it: the chat request's, above)
        check(js == json.loads(json.dumps(hist_chat, sort_keys=True)), f"history: {js}")

        # -- one engine: blocks, stop reasons, usage, the stream, count_tokens, models
        R = Run(slots=2, block=4)
        reqs, submit = [], R.s.submit
        R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
        app = A.build(ch, R.s, "fake/model", 8192, {}, default_max=4096)

        def go(b, path="/v1/messages", **kw):
            return asyncio.run(call(app, path, b, **kw))
        think, ans = text(3, 71), text(2, 72)
        ch.reply = think + [THINK_END] + ans + [TOOL_TOK]
        mb = {"model": "claude-x", "system": "sys", "messages": [{"role": "user", "content": "q"}], "tools": AT,
              "temperature": 0, "max_tokens": 40, "thinking": {"type": "enabled", "budget_tokens": 1024}}
        a, _ = go(mb)
        check(isinstance(a, dict) and a["type"] == "message" and a["role"] == "assistant" and a["id"].startswith("msg_")
              and a["model"] == "fake/model", f"a reply: {body_of(a)!r:.300}")
        bl = a["content"]
        check([x["type"] for x in bl] == ["thinking", "text", "tool_use"], f"blocks {[x['type'] for x in bl]}")
        check(bl[0] == {"type": "thinking", "thinking": "".join(f"{t} " for t in think), "signature": ""} and
              bl[1] == {"type": "text", "text": "".join(f"{t} " for t in ans)} and bl[2]["name"] == "get" and
              bl[2]["input"] == {"n": 0} and bl[2]["id"] == "toolu_0" and a["stop_reason"] == "tool_use" and
              a["stop_sequence"] is None, f"blocks {bl} · {a['stop_reason']}")
        u = a["usage"]
        check(u["output_tokens"] == len(ch.reply) + 1 and u["output_tokens_details"]["thinking_tokens"] > 0 and
              u["cache_creation_input_tokens"] == 0 and u["input_tokens"] + u["cache_read_input_tokens"] ==
              reqs[-1].n_prompt, f"usage {u} (prompt {reqs[-1].n_prompt})")
        _, ev = go(dict(mb, stream=True))
        want = ["message_start", "content_block_start"] + ["content_block_delta"] * (len(think) + 1) + [
            "content_block_stop", "content_block_start"] + ["content_block_delta"] * len(ans) + [
            "content_block_stop", "content_block_start", "content_block_delta", "content_block_stop", "message_delta",
            "message_stop"]
        check([e["type"] for e in ev] == want, f"the stream's events: {[e['type'] for e in ev]}")
        sm, sigs, _ = _acc(ev)
        su = sm.pop("usage")
        check(sigs == 1 and {k: v for k, v in sm.items() if k != "id"} == {k: v for k, v in a.items()
                                                                          if k not in ("id", "usage")} and
              su["cache_read_input_tokens"] > 0 and
              su["input_tokens"] + su["cache_read_input_tokens"] == reqs[-1].n_prompt and
              ev[0]["message"]["usage"]["cache_read_input_tokens"] == su["cache_read_input_tokens"],
              f"the stream's message = the reply's, its prompt reused ({su}; {sigs} signature_delta)")
        # stop reasons: end_turn; max_tokens; stop_sequence (its string, the text before it)
        ch.reply = ans + text(3, 73)
        x, _ = go(dict(mb, tools=None, thinking={"type": "disabled"}))
        check(x["stop_reason"] == "end_turn" and x["stop_sequence"] is None and [b["type"] for b in x["content"]] ==
              ["text"], f"end_turn: {x['stop_reason']} {x['content']}")
        x, _ = go(dict(mb, tools=None, thinking={"type": "disabled"}, max_tokens=2))
        check(x["stop_reason"] == "max_tokens" and x["usage"]["output_tokens"] == 2, f"max_tokens: {x['stop_reason']}")
        s = f"{ch.reply[2]} "
        for st in (False, True):
            x, ev = go(dict(mb, tools=None, thinking={"type": "disabled"}, stop_sequences=["nope", s], stream=st))
            if st:
                x = _acc(ev)[0]
            check(x["stop_reason"] == "stop_sequence" and x["stop_sequence"] == s and x["content"][0]["text"] ==
                  "".join(f"{t} " for t in ch.reply[:2]), f"stop_sequence (stream {st}): {x['stop_reason']} "
                                                            f"{x['stop_sequence']!r} {x['content']}")
        # count_tokens = the prompt's tokens of the same request; /v1/models
        x, _ = go(dict(mb, thinking={"type": "disabled"}))
        n = reqs[-1].n_prompt
        y, _ = go({k: v for k, v in mb.items() if k not in ("max_tokens", "temperature")} | {
            "thinking": {"type": "disabled"}}, "/v1/messages/count_tokens")
        check(y == {"input_tokens": n}, f"count_tokens {y} (prompt {n})")
        m = asyncio.run(app.routes["/v1/models"]())
        d = m["data"][0]
        check(m["has_more"] is False and m["first_id"] == m["last_id"] == "fake/model" and d["type"] == "model" and
              d["id"] == d["display_name"] == "fake/model" and d["max_input_tokens"] == 8192 and d["max_tokens"] == 4096
              and d["created_at"].endswith("Z") and d["object"] == "model" and d["max_model_len"] == 8192,
              f"models: {m}")
        # a long wait (the prompt's read): `event: ping`, the events as without them
        ch.reply, R.eng.delay, A.PING_S = text(3, 79), 0.15, 0.05
        pings.clear()
        _, ev = go(dict(mb, tools=None, stream=True, max_tokens=8))
        R.eng.delay, A.PING_S = 0.0, 25.0
        check(pings and all(p == {"type": "ping"} for p in pings) and ev[-1]["type"] == "message_stop" and
              _acc(ev)[0]["stop_reason"] == "end_turn", f"pings: {len(pings)} · {ev[-1]['type']}")
        # refused, in Anthropic's shape
        for name, b, text_ in (
                ("max_tokens missing", {"messages": hi}, "max_tokens: Field required"),
                ("max_tokens 0", {"messages": hi, "max_tokens": 0}, "max_tokens"),
                ("server tool", dict(mb, tools=[{"type": "web_search_20250305", "name": "web_search"}] + AT),
                 "'fake/model' does not support tool types: web_search_20250305"),
                ("Anthropic-defined tool", dict(mb, tools=[{"type": "bash_20250124", "name": "bash"}]),
                 "does not support tool types: bash_20250124"),
                ("file source", dict(mb, messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "file", "file_id": "f"}}]}]), "file sources"),
                ("PDF", dict(mb, messages=[{"role": "user", "content": [
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                    "data": "x"}}]}]), "PDF"),
                ("mcp_servers", dict(mb, mcp_servers=[{"type": "url", "url": "u"}]), "mcp_servers"),
                ("thinking type", dict(mb, thinking={"type": "sometimes"}), "thinking.type"),
                ("effort", dict(mb, output_config={"effort": "bogus"}), "reasoning effort"),
                ("a role", dict(mb, messages=[{"role": "tool", "content": "x"}]), "role"),
                ("past the context", dict(mb, max_tokens=9000), "max_model_len")):
            x, _ = go(b)
            e = body_of(x)
            check(code(x) == 400 and e.get("type") == "error" and e["error"]["type"] == "invalid_request_error" and
                  text_ in e["error"]["message"], f"refused {name}: {code(x)} {e!r:.200}")
        x, _ = go(None, raw=b"{not json")
        check(code(x) == 400 and x.body["error"]["type"] == "invalid_request_error", f"bad JSON: {code(x)}")
        small = A.build(ch, R.s, "fake/model", 40, {})
        x, _ = asyncio.run(call(small, "/v1/messages", dict(mb, max_tokens=4)))
        check(code(x) == 400 and re.fullmatch(r"prompt is too long: \d+ tokens > 40 maximum",
                                              x.body["error"]["message"] or ""), f"too long: {body_of(x)}")
        x, _ = asyncio.run(call(small, "/v1/messages/count_tokens", {"messages": hi}))
        check(isinstance(x, dict) and x["input_tokens"] > 40, f"count_tokens past the context: {body_of(x)}")
        # the context's end before max_tokens: model_context_window_exceeded
        ch.reply = text(30, 74)
        edge = A.build(ch, R.s, "fake/model", 100, {})
        x, _ = asyncio.run(call(edge, "/v1/messages", dict(mb, tools=None, thinking={"type": "disabled"},
                                                         max_tokens=100)))
        check(isinstance(x, dict) and x["stop_reason"] == "model_context_window_exceeded" and
              x["usage"]["input_tokens"] + x["usage"]["cache_read_input_tokens"] + x["usage"]["output_tokens"] == 100,
              f"context's end: {body_of(x)!r:.200}")
        # an engine error: 503 overloaded_error (Retry-After); streamed: an error event
        sub = R.s.submit

        def refuse(r):
            r.error, r.retry_after = "memory below the floor", 3
            r.push([], "error")
        R.s.submit = refuse
        x, _ = go(dict(mb, max_tokens=4))
        check(code(x) == 503 and x.headers.get("Retry-After") == "3" and x.body["error"]["type"] == "overloaded_error",
              f"engine error: {code(x)} {body_of(x)}")
        _, ev = go(dict(mb, max_tokens=4, stream=True))
        check([e["type"] for e in ev] == ["error"] and ev[0]["error"]["type"] == "overloaded_error",
              f"engine error streamed: {ev}")
        R.s.submit = sub
        # a client that leaves: the request is cancelled
        ch.reply = text(200, 75)
        R.eng.delay = 0.05

        async def leave():
            resp = await app.routes["/v1/messages"](_HttpReq(dict(mb, tools=None, max_tokens=200, stream=True,
                                                                  thinking={"type": "disabled"})))
            seen = []
            async for c in resp.body:
                seen.append(c)
                if "text_delta" in c:
                    break
            await resp.body.aclose()
            return seen
        seen = asyncio.run(leave())
        r = reqs[-1]
        t0 = time.time()
        while r.state != "done" and time.time() - t0 < 5:
            time.sleep(0.02)
        check(r.cancelled and r.state == "done" and r.n_out < 200 and not any("message_stop" in c for c in seen),
              f"a stream left: cancelled {r.cancelled} · {r.state} · {r.n_out} tokens")
        R.eng.delay = 0.0
        R.stop()

        # -- the Front: x-api-key and Bearer; its 401 / 503 in Anthropic's shape on /v1/messages
        async def front(f, path, hdr):
            sent = []

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(m):
                sent.append(m)
            await f({"type": "http", "path": path, "headers": hdr}, receive, send)
            st = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
            bd = next((json.loads(m["body"]) for m in sent if m["type"] == "http.response.body"), None)
            return st, bd

        async def inner(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})
        f = A.Front("k1, k2")
        f.app, f.state = inner, "ready"
        for name, path, hdr, want in (("x-api-key", "/v1/messages", [(b"x-api-key", b"k2")], 200),
                                      ("Bearer", "/v1/messages", [(b"authorization", b"Bearer k1")], 200),
                                      ("x-api-key elsewhere", "/v1/chat/completions", [(b"x-api-key", b"k1")], 200),
                                      ("wrong x-api-key", "/v1/messages", [(b"x-api-key", b"k3")], 401),
                                      ("none", "/v1/messages/count_tokens", [], 401),
                                      ("none, chat", "/v1/chat/completions", [], 401)):
            st, bd = asyncio.run(front(f, path, hdr))
            shape = (bd.get("type") == "error" and bd["error"]["type"] == "authentication_error" if "messages" in path
                     else bd.get("error", {}).get("code") == 401) if want == 401 else True
            check(st == want and shape, f"front {name}: {st} {bd}")
        f.state = "loading"
        st, bd = asyncio.run(front(f, "/v1/messages", [(b"x-api-key", b"k1")]))
        st2, bd2 = asyncio.run(front(f, "/v1/chat/completions", [(b"x-api-key", b"k1")]))
        check(st == st2 == 503 and bd["error"]["type"] == "overloaded_error" and "loading" in bd["error"]["message"]
              and bd2["error"]["code"] == 503, f"front loading: {bd} / {bd2}")

    # -- calls streamed live (proto/stream.LiveCalls): a tool_use block at its header, input_json_delta pieces
    with _app(_LiveParser) as A:
        A.normalize_tools = lambda t: t
        A.thinking_mode = _effort
        ch = _RespChat()

        def run(b, reply):
            ch.reply, ch.call = reply, ("write", "content")
            R = Run(slots=1, block=4)
            app = A.build(ch, R.s, "fake/model", 16384, {})
            resp, ev = asyncio.run(call(app, "/v1/messages", b))
            R.stop()
            return ev if ev is not None else body_of(resp)

        WT = [{"name": "write", "input_schema": {"type": "object"}}]
        base = {"messages": hi, "tools": WT, "thinking": {"type": "disabled"}, "max_tokens": 4000}
        reply = text(3, 70) + [TOOL_TOK] + text(300, 71) + [CALL_END] + [TOOL_TOK] + text(5, 73) + [CALL_END]
        whole = run(base, reply)
        ev = run(dict(base, stream=True), reply)
        sm, _, js = _acc(ev)
        tu = [i for i, b in enumerate(sm["content"]) if b["type"] == "tool_use"]
        nd = sum(e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta" and e["index"] == tu[0]
                 for e in ev)
        check(whole["stop_reason"] == sm["stop_reason"] == "tool_use" and len(tu) == 2 and nd > 100 and
              [b.get("input") for b in sm["content"]] == [b.get("input") for b in whole["content"]] and
              all(b["id"].startswith("toolu_") for b in (sm["content"][i] for i in tu)),
              f"live calls: {nd} input_json_delta, the inputs = the whole reply's ({sm['stop_reason']})")
        cut = [TOOL_TOK] + text(40, 76) + [CALL_END]
        ev = run(dict(base, stream=True, max_tokens=10), cut)
        sm, _, js = _acc(ev)
        check(sm["stop_reason"] == "max_tokens" and sm["content"] and sm["content"][-1]["type"] == "tool_use" and
              js[len(sm["content"]) - 1] and not js[len(sm["content"]) - 1].endswith("}"),
              f"a cut call: closed with what went out, max_tokens ({sm['stop_reason']})")


SCENES = {"copyjoin": scene_copyjoin, "mediacap": scene_mediacap, "align": scene_align, "contalign": scene_contalign, "big": scene_big, "same": scene_same, "pack": scene_pack, "packrows": scene_packrows, "gather": scene_gather, "inside": scene_inside, "last": scene_last, "resend": scene_resend, "packpos": scene_packpos, "firstrnd": scene_firstrnd, "b1": scene_b1, "b2": scene_b2, "e2": scene_e2, "place": scene_place,
          "forced": scene_forced, "forcedopen": scene_forcedopen, "header": scene_header, "grammar": scene_grammar, "drain": scene_drain, "world1": lambda: scene_world(1), "world3": lambda: scene_world(3),
          "world4": lambda: scene_world(4), "linkdrop": scene_linkdrop, "ckdraft": scene_ckdraft, "media": scene_media, "mfree": scene_mfree,
          "pred": scene_pred, "sse": scene_sse, "lp": scene_lp, "api": scene_api, "reclaim": scene_reclaim, "idlerecl": scene_idlerecl, "idlepoll": scene_idlepoll, "hard": scene_hard, "mem503": scene_mem503, "norecl": scene_noreclaim, "ckroom": scene_ckroom,
          "stagger4": scene_stagger4, "sharedprefix": scene_sharedprefix, "pool8": scene_pool8,
          "drounds": scene_drounds, "idlefloor": scene_idlefloor, "engines": scene_engines, "more": scene_more,
          "dsv": scene_dsv, "tail": scene_tail, "resp": scene_resp, "msgs": scene_msgs, "toolstream": scene_toolstream, "rfbg": scene_rfbg, "disk": scene_disk, "front": scene_front}
XFAIL = {}  # scene → the known bug it shows (one line)


def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SCENES)
    bad = 0
    t00 = time.time()
    for n in want:
        LINES.clear()
        t0 = time.time()
        try:
            SCENES[n]()
            ok, why = True, ""
        except AssertionError as e:
            ok, why = False, str(e)
        dt = time.time() - t0
        if n in XFAIL:
            print(f"{'XPASS' if ok else 'XFAIL'} {n:7s} {dt:5.1f} s · {XFAIL[n]}" + (f" · {why}" if why else ""))
        else:
            print(f"{'ok   ' if ok else 'FAIL '} {n:7s} {dt:5.1f} s" + (f" · {why}" if why else ""))
            bad += not ok
        if not ok and not VERBOSE:
            for line in LINES[-8:]:
                print(f"      {line}")
    print(f"{len(want) - bad}/{len(want)} scenes passed · {time.time() - t00:.1f} s")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
