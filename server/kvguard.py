"""Memory defense (rank 0, the scheduler thread): admission by the engine's shared KV pool (P125 kv_pool) and a watch on
both nodes' free memory. The scheduler calls in at four points: admit (placing a request), grow (before a decode step
or forced tokens), call (an engine call that may meet a full pool) and poll (every loop iteration).

Pool (engine kv_*): the slots' growing caches share one pool of 2 MiB chunks taken at start (kv_pool_init: the room left
on the node with less of it after the warm-up, less server.memory_free_gib, at most server.kv_pool_gib), mapped as a
sequence grows. A request is placed only when the pool can hold its prompt + min(max_tokens, server.output_reserve) on
top of what the running requests may still map within their reservations; the prefix checkpoints (P146, the buffers
all slots share; a new one gets its chunks beyond those reservations as a request does — ckpt_room: chunk-end ones
first, then for a prompt-end one the other idle slots and the other slots' prompt-end ones) and the idle slots (whose
caches a later prompt could continue; an emptied slot's checkpoints go with it) give theirs back first, least recently
used first (a checkpoint by its last save / restore / share, a slot by its last request; a slot whose caches are all
shared with another frees nothing alone: after the others), then the placed slot's own checkpoints (its newest last;
not the one it restores); else it waits (first come, first served) — or, when nothing runs, the slot starts over
rather than keep a checkpoint the pool cannot hold beside the request (the scheduler's _place). Chunks two slots
map (a prefix taken over with ckpt_share) count once: a slot gives back only the ones no other slot maps. A request no
pool could ever hold is refused (vLLM's 400: the HTTP front's max_model_len is what one request can have; here too, for
a prompt that reached the scheduler some other way). A reply that grows past its reservation takes another
output_reserve tokens' worth as it goes and ends with finish "length" only when the pool has none left —
server.pool_full "preempt" (vLLM's and SGLang's way): it pauses instead (its rounds skipped, nothing new placed) until
room frees; when no running request can go on, the newest one is preempted — back to the front of the queue, read again
from the text it holds when room frees, its stream going on (Scheduler._unblock / _preempt) — and only a request
running alone ends with "length". The engine
throws "KV pool full" only if this accounting was wrong (before anything changed, on every rank): that slot's request
ends, the server goes on.

Watch: every MEM_POLL_S seconds every node's MemAvailable through one tiny collective (engine mem_free, mirrored to
every rank); with nothing running or waiting and memory above both floors every IDLE_POLL_S s only (each read wakes
every rank's transport proxy for ~0.2 s of CPU: ~4 % of a core a rank at 5 s) — a request that comes reads it at once,
in the loop pass that places it (the last read older than MEM_POLL_S), and server.memory_idle_reclaim_s's read comes on
time. A read below server.memory_floor_gib on any node first asks the
engine to give back what it can rebuild (MODEL: the optional engine call mem_reclaim, mirrored — every rank runs it at
the same point; e.g. its cached step graphs, captured again on their next use) and reads the memory again at once (one
[mem] line: GiB freed per rank, the memory after) — when the watch turns low and again while requests wait, at most
once every RECLAIM_S; an engine without the call skips this. server.memory_idle_reclaim_s (0 = never): after that long
with nothing running or waiting the same call once (until the next request), so an idle server is back at its memory
after start (an engine that keeps a warm-up set gives back what serving captured beyond it). Still below: no new request is placed (one [mem] warn
line; /health "low memory"); placing resumes when every node is above it again. A request that waits while memory
stays below the floor ends after server.memory_wait_seconds with an error (overdue: HTTP 503 + Retry-After, a stream
an error event; one [mem] line); requests already running are never cut. /metrics: pool chunks total / used /
promised, MemAvailable per node, reclaims, refused requests (snapshot taken by the scheduler thread: the HTTP thread
never calls the engine).
Hard floor (server.memory_hard_floor_gib, 0 = none; below memory_floor_gib): while a node reads below it, the waiting
requests — a new one at its first loop pass — end at once with the 503 (no memory_wait_seconds); running requests go
on. (The engine reads the same floor from cfg.extra: no new step graphs below it, and its post-load check at start.)
MODEL (server/model.py MEM_FIELD, optional): the /proc/meminfo field the engine's mem_free reads, when it is not
MemAvailable — the [mem] lines, /health's key and the metric name say it."""
import math
import time

import names
import link  # noqa: E402
import qlog

SLACK = 64        # rows a request may write past its tokens in one call (verify + draft rows, forced tokens)
MEM_POLL_S = 5.0  # seconds between the memory reads
IDLE_POLL_S = 30.0  # … while nothing runs or waits and memory is above both floors (a request reads at once)
SNAP_S = 0.5      # seconds between two /metrics · /health snapshots of the pool (O(running requests) engine reads)
RECLAIM_S = 10.0  # the engine's mem_reclaim at most once in this many seconds (it drops what the next steps rebuild)



def _ranks(f):
    return " · ".join(f"rank{i} {g:.1f}" for i, g in enumerate(f))

class KvGuard:
    def __init__(self, eng, ctx, output_reserve, floor_gib, world=2, mem="MemAvailable", wait_s=30.0, pool_full="end",
                 hard_gib=0.0, idle_s=0.0):
        """eng: rank 0's engine module itself (pool queries: not mirrored); the scheduler's mirror makes the calls that
        change state or run collectives (reset, mem_free, mem_reclaim). world: the ranks (mem_free's values). mem: the
        meminfo field mem_free reads (MODEL: server/model.py MEM_FIELD) — its name in the lines, /health and /metrics.
        wait_s: server.memory_wait_seconds (a request waiting while memory stays below the floor, at most). pool_full:
        server.pool_full — "end" (a reply that finds no room to grow ends with "length") or "preempt" (it pauses; when
        every running reply is paused the newest request is preempted: grow, Scheduler._unblock). hard_gib:
        server.memory_hard_floor_gib (0 = none; else below floor_gib) — below it a waiting request ends at once. idle_s:
        server.memory_idle_reclaim_s (0 = never) — after that long with nothing running or waiting, the engine's
        mem_reclaim once (until the next request)."""
        if pool_full not in ("end", "preempt"):
            raise ValueError(f'server.pool_full = {pool_full!r}: "end" or "preempt"')
        if hard_gib < 0 or (hard_gib > 0 and hard_gib >= floor_gib):
            raise ValueError(f"server.memory_hard_floor_gib = {hard_gib:g}: 0 (none) or below the floor {floor_gib:g}")
        self.hard, self.hard_low = float(hard_gib), False
        self.preempt = pool_full == "preempt"
        self.eng, self.ctx, self.reserve, self.floor = eng, ctx, output_reserve, floor_gib
        self.wait_s = float(wait_s)
        self.mem = mem
        self.mem_key = {"MemFree": "free", "MemAvailable": "available"}.get(mem, mem.lower())
        self.pool = bool(eng.kv_on()) and eng.kv_total() > 0
        self.total = eng.kv_total() if self.pool else 0
        lo, hi = 0, ctx  # the longest single request the whole pool holds
        if self.pool:
            while lo < hi:
                m = (lo + hi + 1) // 2
                lo, hi = (m, hi) if eng.kv_need(m + SLACK) <= self.total else (lo, m - 1)
        self.cap = lo if self.pool else ctx
        self.low, self.free_gib, self.t_poll, self.t_snap = False, [float("nan")] * world, 0.0, 0.0
        self.full_ends = 0  # replies ended with "length" because the pool was full (/metrics)
        self.preempts = 0   # server.pool_full preempt: requests preempted (/metrics)
        self.pauses = 0     # server.pool_full preempt: replies paused for room (/metrics)
        self.throws = 0     # the engine's "KV pool full" (the accounting was wrong; should stay 0)
        self.reclaims = 0   # mem_reclaim calls (/metrics)
        self.refused = 0    # requests ended after waiting memory_wait_seconds below the floor (/metrics)
        self.t_reclaim = -math.inf
        self.idle_s, self.t_busy, self.idle_done = max(0.0, float(idle_s)), time.time(), False
        self.idle_reclaims = 0  # server.memory_idle_reclaim_s: mem_reclaim calls after an idle spell (/metrics: in reclaims)
        self.snap = {}
        self.poll_s, self.reclaim_s, self.idle_poll_s = MEM_POLL_S, RECLAIM_S, IDLE_POLL_S

    def max_tokens(self):
        """prompt + output of one request at most: the context setting, or less if the pool holds fewer"""
        return min(self.ctx, self.cap)

    # ---- accounting (scheduler thread) --------------------------------------------------------------------------
    def need(self, tokens):
        return self.eng.kv_need(tokens) if self.pool else 0

    def promised(self, sched):
        """chunks the running requests may still map within their reservations"""
        return sum(max(0, self.need(x.kv_tok) - self.eng.kv_held(x.slot.i)) for x in sched.running
                   if x.slot is not None and getattr(x, "kv_tok", 0))

    def room(self, sched, need, keep, extra=0, avoid=(), own=(), spare=None, save=False):
        """`need` chunks free beyond the running requests' promises (+ `extra` about to come back): (P146) the
        checkpoints but `avoid` (the placed slot's that go — counted in extra —, the one it restores, a takeover's
        source) and `own`, and the idle slots but `keep` give theirs back, least recently used first; then `own` (the
        placed slot's checkpoints that would stay, in the order given: a long session's own checkpoints can fill the
        pool) → whether it fits. spare: an idle slot whose caches stay (a takeover's idle source). save ([prefix] on, a
        request's placement): an idle slot whose newest checkpoint is not on disk yet is saved before it is given back
        (diskcache.hold: the request waits for it, at most EVICT_WAIT_S)"""
        own = [k for k in own if k not in avoid]
        while self.eng.kv_free() + extra - self.promised(sched) < need:
            c = [(t, 0, k) for k, t in sched.ck_t.items() if k not in avoid and k not in own]
            c += [(s.used + (0 if self.eng.kv_sole(s.i) or s.ck else 1e12), 1, s.i) for s in sched.slots
                  if s.req is None and s is not keep and s is not spare and (self.eng.kv_held(s.i) > 0 or s.ck)]
            if not c:
                while own and own[0] not in sched.ck_of:
                    own.pop(0)
                if not own:
                    return False
                c = [(0, 0, own.pop(0))]
            _, kind, x = min(c)
            dk = getattr(sched, "disk", None) if save else None
            if dk is not None:  # [prefix]: what goes back is saved first (its newest point), the request waiting
                s = sched.slots[x] if kind else sched.ck_of[x]
                if s.req is None and (kind or (x not in s.ex and x == max((kk for kk in s.ck if kk not in s.ex),
                                                                          key=lambda kk: s.ck[kk][0]))) \
                        and dk.hold(sched, s):
                    return False
            if kind:
                sched._reset(sched.slots[x])
            else:
                sched._ck_drop(sched.ck_of[x], x)
                sched.ck_evicted += 1
        return True

    def ckpt_room(self, sched, need, s, must=True, avoid=(), ex=False):
        """P146: slot s's new checkpoint's `need` chunks free beyond the running requests' promises — what the pool
        keeps gives them back as for a request, as many as it takes: (a) the chunk-end checkpoints, oldest first;
        must (a prompt-end one: before the last row, a planned point) then (b) the other idle slots' caches (with their
        checkpoints), least recently used first, and (c) the other slots' prompt-end checkpoints, least recently used
        first. Never s's own, `avoid` (the buffer it saves over) or a running request's reservation → whether it fits.
        ex (server.checkpoint_resend's checkpoint): only the other slots' resend checkpoints, least recently used first"""
        if not self.pool:
            return True
        while self.eng.kv_free() - self.promised(sched) < need:
            if ex:
                c = [(t, k) for k, t in sched.ck_t.items()
                     if k not in avoid and sched.ck_of.get(k) not in (s, None) and k in sched.ck_of[k].ex]
                if not c:
                    return False
                k = min(c)[1]
                sched._ck_drop(sched.ck_of[k], k)
                sched.ck_evicted += 1
                continue
            c = [(sched.ck_t.get(k, 0.0), k) for k in sched.ck_mid
                 if k not in avoid and sched.ck_of.get(k) not in (s, None)]
            if not c and must:
                c = [(x.used + (0 if self.eng.kv_sole(x.i) or x.ck else 1e12), -1, x.i) for x in sched.slots
                     if x.req is None and x is not s and (self.eng.kv_held(x.i) > 0 or x.ck)]
                if c:
                    sched._reset(sched.slots[min(c)[2]])
                    continue
                c = [(t, k) for k, t in sched.ck_t.items() if k not in avoid and sched.ck_of.get(k) not in (s, None)]
            if not c:
                return False
            k = min(c)[1]
            sched._ck_drop(sched.ck_of[k], k)
            sched.ck_evicted += 1
        return True

    def admit(self, sched, r, s, keep, src=None, ck=None):
        """Before r takes slot s, which keeps the first `keep` positions of its history (all: continuing it; fewer: P146,
        restoring its checkpoint there — the caches above it and the checkpoints above it come back, going back below a
        prefix shared with another slot copies the chunks it rewrites; 0: the slot starts over, everything comes back;
        src: the busy slot whose checkpoint `ck` at `keep` it then takes over — s starts over and maps src's chunks below
        it): False = wait (memory low, or no room yet); None = refused (r ended with an error); True = placed, r.kv_tok
        = its reservation."""
        if self.low:
            return False
        if not self.pool:
            return True
        L = len(r.prompt)
        if L + 1 > self.cap:
            r.error = (f"This model's maximum context length is {self.max_tokens()} tokens. However, your prompt "
                       f"contains {L} input tokens, which exceeds what the server's cache memory holds for one request.")
            r.state = "done"
            sched._push(r, [], "error")
            return None
        T = min(self.cap, L + min(r.max_tokens - r.n_out, self.reserve)) + SLACK  # (n_out: a preempted request's)
        mapped, sole = self.eng.kv_held(s.i), self.eng.kv_sole(s.i)
        go = [k for k, (p, _) in s.ck.items() if src is not None or not keep or p > keep]  # its checkpoints that go
        cks = sum(s.ck[k][1] for k in go)
        if src is not None:  # P146 takeover: s starts over, then maps src's chunks below keep (no new memory)
            held, extra = self.eng.kv_shared(keep), sole + cks
        elif not keep:
            held, extra = 0, sole + cks
        elif keep >= len(s.hist):
            held, extra = mapped, 0
        else:  # P146: the caches above the checkpoint (+ slack) come back — the ones no other slot maps
            held = min(mapped, self.need(keep))
            extra = min(mapped - held, sole) + cks
            if sole < mapped:  # a prefix shared with another slot: going back below it copies what it rewrites
                held = max(0, held - self.eng.kv_copies(keep))
        # s's own checkpoints: the ones that go are counted in extra, the one restored is needed (a takeover's is the
        # busy slot's); the others give theirs back only after everything else (a session continued alone: its own
        # checkpoints can fill the pool) — least recently used first, its newest last
        top = max((p for p, _ in s.ck.values()), default=None)
        own = sorted((k for k in s.ck if k not in go and k != ck),
                     key=lambda k: (s.ck[k][0] == top, sched.ck_t.get(k, 0.0)))
        if not self.room(sched, max(0, self.need(T) - held), s, extra, set(go) | {ck}, own, src, save=True):
            return False
        r.kv_tok = T
        return True

    def grow(self, sched, items):
        """items: [(request, rows it is about to run)] before a step. A reply about to pass its reservation takes
        another output_reserve tokens' worth (or just what this step needs), or ends with "length" when the pool has
        nothing left — server.pool_full preempt: is paused instead (Req.paused; this step runs without it, the next
        pass asks again; when no running request can go on, Scheduler._unblock preempts the newest) → the requests
        that go on."""
        if not self.pool:
            return [r for r, _ in items]
        keep = []
        for r, rows in items:
            want = len(r.slot.hist) + rows + SLACK
            if want > r.kv_tok:
                old, r.kv_tok = r.kv_tok, 0  # out of the promises: it asks for all it still has to map
                held = self.eng.kv_held(r.slot.i)
                for T in (max(want, min(self.cap + SLACK, old + self.reserve)), want):
                    if self.room(sched, max(0, self.need(T) - held), r.slot):
                        r.kv_tok = T
                        break
                if not r.kv_tok:
                    r.kv_tok = old
                    if self.preempt:
                        if not r.paused:
                            self.pauses += 1
                            qlog.warn("req", f"#{r.id}: the cache memory is full — reply paused at {r.n_out:,} tokens "
                                             "until room frees", key=("kv pause", r.id))
                        r.paused = True
                        continue
                    self.end_full(sched, r)
                    continue
            r.paused = False
            keep.append(r)
        return keep

    def end_full(self, sched, r):
        """a running reply the pool has no room for ends with "length\""""
        self.full_ends += 1
        qlog.warn("req", f"#{r.id}: the cache memory is full — reply ends at {r.n_out:,} tokens", key=("kv full", r.id))
        sched._finish(r, "length")
        sched._push(r, [], "length")

    def call(self, sched, fn, *a):
        """fn(*a); the engine's "KV pool full" (thrown before the call changed anything, on every rank) ends that slot's
        request (length if it has output, else an error) and empties the slot; the others go on. → fn's result, or None"""
        try:
            return fn(*a)
        except RuntimeError as e:
            msg = str(e)
            if not msg.startswith(link.REQUEST_ERRORS):  # (the pool full, or the engine's refusal of that request)
                raise
            full = msg.startswith("KV pool full")
            self.throws += 1
            i = int(msg.split("slot ", 1)[1].split()[0].rstrip(":"))
            r = next((x for x in sched.running if x.slot is not None and x.slot.i == i), None)
            qlog.warn("req", f"#{r.id if r else '?'}: {msg} — the request ends, the server goes on")
            if r is not None:
                fin = "length" if r.n_out else "error"
                r.error = "the server's cache memory is full" if full else msg.split(": ", 1)[-1]
                sched._finish(r, fin)
                sched._push(r, [], fin)
            sched._reset(sched.slots[i])
            return None

    # ---- memory watch -------------------------------------------------------------------------------------------
    def poll(self, sched):
        """every node's memory (MEM_FIELD) every MEM_POLL_S s (a collective through the mirror) — idle above both floors
        every IDLE_POLL_S s, a request's first pass at once (busy: MEM_POLL_S), the idle reclaim's read when it is due;
        below the floor the engine gives back what it can first (reclaim); the floor decides admission"""
        now = time.time()
        busy = bool(sched.running or sched.waiting or getattr(sched, "_media_busy", False))
        if busy and self.idle_s > 0:  # (every loop pass: a request that came and went between two reads counts)
            self.t_busy, self.idle_done = now, False
        quiet = not busy and not self.low and not self.hard_low
        every = max(self.poll_s, self.idle_poll_s) if quiet else self.poll_s
        idle_due = quiet and self.idle_s > 0 and not self.idle_done and now - self.t_busy >= self.idle_s
        if now - self.t_poll >= every or idle_due:
            self.t_poll = now
            f = list(sched.eng.mem_free())
            low = min(f) < self.floor
            if low and now - self.t_reclaim >= self.reclaim_s and (not self.low or sched.waiting):
                f, low = self.reclaim(sched, f, now)
            elif self.idle_s > 0 and not busy and not self.idle_done and now - self.t_busy >= self.idle_s:
                # server.memory_idle_reclaim_s: once an idle spell, what serving took beyond the start
                self.idle_done = True
                f, low = self.reclaim(sched, f, now, idle=True)
            self.free_gib = f
            hard = self.hard > 0 and min(f) < self.hard
            if hard and not self.hard_low:
                qlog.warn("mem", f"{self.mem} {_ranks(f)} GiB — below the hard floor {self.hard:g} GiB "
                                 "(server.memory_hard_floor_gib): new requests end at once with 503",
                          key=("mem hard", now))
            elif self.hard_low and not hard:
                qlog.ok("mem", f"{self.mem} {_ranks(f)} GiB — above the hard floor again")
            self.hard_low = hard
            if low and not self.low:
                qlog.warn("mem", f"{self.mem} {_ranks(f)} GiB — below the floor {self.floor:g} GiB "
                                 f"(server.memory_floor_gib): new requests wait, at most {self.wait_s:g} s "
                                 "(server.memory_wait_seconds), then 503", key=("mem low", now))
            elif self.low and not low:
                qlog.ok("mem", f"{self.mem} {_ranks(f)} GiB — above the floor again: requests "
                               "are placed")
            self.low = low
        elif now - self.t_snap < SNAP_S:
            return
        self.t_snap = now
        self.snap = {"total": self.total, "free": self.eng.kv_free() if self.pool else 0,
                     "promised": self.promised(sched) if self.pool else 0, "mem": list(self.free_gib), "low": self.low,
                     "hard_low": self.hard_low,
                     "full_ends": self.full_ends, "preempts": self.preempts, "pauses": self.pauses,
                     "throws": self.throws, "reclaims": self.reclaims,
                     "refused": self.refused}

    def reclaim(self, sched, f, now, idle=False):
        """memory f below the floor (idle: after server.memory_idle_reclaim_s with nothing to do): the engine gives back
        what it can rebuild (MODEL: the optional call mem_reclaim, through the mirror — every rank, at this point of the
        call order), then every node's memory is read again at once → (memory, still below the floor). An engine without
        the call: (f, min(f) < floor)."""
        fn = getattr(sched.eng, "mem_reclaim", None)  # (link.Mirror / a model's wrap: AttributeError → None)
        if fn is None:
            return f, min(f) < self.floor
        if idle:
            self.idle_reclaims += 1
        else:
            self.t_reclaim = now
        self.reclaims += 1
        t0 = time.time()
        fn()
        g = list(sched.eng.mem_free())
        low = min(g) < self.floor
        freed = " · ".join(f"rank{i} {b - a:+.2f}" for i, (a, b) in enumerate(zip(f, g)))
        line = (f"reclaim{f' · idle {self.idle_s:g} s' if idle else ''} · freed {freed} GiB in {time.time() - t0:.2f} s "
                f"→ {self.mem} {_ranks(g)} GiB · "
                + (f"still below the floor {self.floor:g} GiB" if low else "above the floor"))
        if low:
            qlog.warn("mem", line, key=("mem reclaim", now))
        else:
            qlog.ok("mem", line)
        return g, low

    def overdue(self, sched):
        """the waiting requests while memory is below the floor: each waits at most server.memory_wait_seconds (from the
        first loop pass it waited at low memory), then ends with an error — the HTTP front's 503 with Retry-After (the
        next memory read), a stream's error event; the message names the nodes below the floor and the floor. A placed
        request is never cut. Above the floor the clocks stop: a wait for a slot or for pool room is not this one."""
        if not self.low:
            for r in sched.waiting:
                r.t_low = None
            return
        now = time.time()
        wait_s = 0.0 if self.hard_low else self.wait_s  # (below the hard floor: no wait)
        for r in list(sched.waiting):
            if r.t_low is None:
                r.t_low = now
                if not self.hard_low:  # (its clock starts; below the hard floor it ends now)
                    continue
            if now - r.t_low >= wait_s and r.n_out:  # (preempted, server.pool_full: its stream is open — it
                sched.waiting.remove(r)                       # ends as a full pool ended a reply before)
                self.full_ends += 1
                r.state = "done"
                qlog.warn("req", f"#{r.id}: preempted and not placed again after {now - r.t_low:.1f} s below the "
                                 f"floor — reply ends at {r.n_out:,} tokens", key=("kv full", r.id))
                sched._push(r, [], "length")
            elif now - r.t_low >= wait_s:
                w, below = now - r.t_low, " · ".join(f"rank{i} {g:.1f}" for i, g in enumerate(self.free_gib)
                                                     if g < self.floor)
                sched.waiting.remove(r)
                self.refused += 1
                if self.hard_low:
                    r.error = (f"The server is low on memory: {self.mem} {below} GiB, below its hard floor of "
                               f"{self.hard:g} GiB (server.memory_hard_floor_gib); retry later.")
                    why = f"below the hard floor ({self.mem} {below} GiB < {self.hard:g} GiB)"
                else:
                    r.error = (f"The server is low on memory: {self.mem} {below} GiB, below its floor of "
                               f"{self.floor:g} GiB (server.memory_floor_gib). The request waited {w:.0f} s "
                               "(server.memory_wait_seconds) without being started; retry later.")
                    why = f"not placed after {w:.1f} s below the floor ({self.mem} {below} GiB < {self.floor:g} GiB)"
                r.retry_after = max(1, math.ceil(self.poll_s))
                r.state = "done"
                qlog.warn("mem", f"#{r.id}: {why} — ends with 503", key=("mem refused", r.id))
                sched._push(r, [], "error")

    # ---- HTTP thread (reads the snapshot only) -----------------------------------------------------------------
    def health(self):
        s = self.snap
        out = {"memory": {f"{self.mem_key}_gib": [round(x, 2) if x == x else None  # null until the first reading
                                                   for x in s.get("mem", self.free_gib)],
                          "floor_gib": self.floor,
                          "admitting": not s.get("low", False)}}
        if self.hard > 0:
            out["memory"]["hard_floor_gib"] = self.hard
        if self.pool:
            out["kv_pool"] = {"chunks": s.get("total", self.total), "used": s.get("total", 0) - s.get("free", 0),
                              "promised": s.get("promised", 0), "max_tokens": self.max_tokens()}
        return out

    def metrics(self):
        s, rows = self.snap, []
        if self.pool:
            tot, used = s.get("total", self.total), s.get("total", 0) - s.get("free", 0)
            rows += [("gauge", names.METRIC + "kv_pool_chunks", tot),
                     ("gauge", names.METRIC + "kv_pool_chunks_used", used),
                     ("gauge", names.METRIC + "kv_pool_chunks_promised", s.get("promised", 0)),
                     ("counter", names.METRIC + "kv_pool_full_ends_total", s.get("full_ends", 0)),
                     ("counter", names.METRIC + "kv_pool_full_throws_total", s.get("throws", 0))]
            if self.preempt:  # server.pool_full preempt
                rows += [("counter", names.METRIC + "kv_pool_preemptions_total", s.get("preempts", 0)),
                         ("counter", names.METRIC + "kv_pool_pauses_total", s.get("pauses", 0))]
        txt = "".join(f"# TYPE {n.removesuffix('_total')} {t}\n{n} {v}\n" for t, n, v in rows)
        for i, g in enumerate(s.get("mem", self.free_gib)):
            txt += f'{names.METRIC}mem_{self.mem_key}_gib{{rank="{i}"}} {g:.3f}\n'
        txt += f"{names.METRIC}mem_low {int(s.get('low', False))}\n"
        if self.hard > 0:
            txt += f"{names.METRIC}mem_hard_low {int(s.get('hard_low', False))}\n"
        txt += "".join(f"# TYPE {names.METRIC}mem_{k} counter\n{names.METRIC}mem_{k}_total {s.get(k, 0)}\n"
                       for k in ("reclaims", "refused"))
        return txt
