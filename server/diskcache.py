"""diskcache.py — [prefix]: idle conversations' reusable prefixes on each node's local disk (rank 0's side; the engine's
calls: engine/tests/bind/disk_bind.h, docs/iface.md §1.2; the files: server/diskfmt.py). Off unless serve.toml
[prefix] enabled (the common default false; an engine turns it on in its serve.model.toml once its check passed).

What is saved: an idle slot's newest P146 checkpoint (the prompt-end one a next turn restores in memory) — its
positional rows in segments of SEGMENT positions (named by the token prefix and, per rank, its bytes: the same text with
the same bytes is stored once — a system prompt shared by conversations, a conversation's earlier turns) and a point
file (the last segment's rows + the checkpoint's own bytes). Every rank writes its own part on its own disk. Running
requests stay in memory only. Text only: a slot with image / video rows below the point is not saved.
When: an idle slot SAVE_IDLE_S after its request ended; an idle slot (or its newest checkpoint) about to be given to
another conversation or given back to the KV pool for a new request (that request waits for the save, at most
EVICT_WAIT_S); [prefix] resident_gib ≥ 0: idle slots beyond
that many GiB of the pool are saved and then given back (least recently used first; 0 = an idle slot goes to disk at
once). A save or a restore runs in the background (the engine's worker threads; the decode steps go on); one at a time.
An idle conversation stays in the KV pool (up to [prefix] resident_gib), its files' pages then in the OS page cache (the
last saves: a restore soon after reads memory), then only on the disk. Host memory outside the pool: 16 MiB of the
workers' buffers, taken out of the pool's budget (server/main.py).
Restore: a request whose prompt shares a saved point longer than what memory offers is restored into a free slot when
the read is faster than prefilling the rows it saves (bytes ÷ the measured read rate < rows ÷ the measured prefill
rate; first values READ_GBPS0 and the model's PREFIX_PREFILL_TPS). Every rank reads and checks its own part; one rank's
missing, mismatched or damaged part sends every rank to a normal prefill (and that point is deleted).
Files: <dir>/<short>/w<world>/<version key>/r<rank>/{seg,pt}/ (0700 folders, 0600 files). The version key (weights,
engine sources, KV layout, the settings that change KV numbers, the patch state) names the folder: another version
never reads these files (its start deletes the old folder). Kept across restarts; at most [prefix] disk_gib a node
(least recently used points out, with the segments no point uses)."""
import hashlib
import json
import os
import time

import diskfmt
import qlog

MIN_TOKENS = 1024       # shorter prefixes are not saved (Mia's TF_DSV41_SESSION_DISK_MIN)
SAVE_IDLE_S = 10.0      # an idle slot's checkpoint saved this long after its request ended
EVICT_WAIT_S = 5.0      # a request waits at most this long for a save of what the pool gives back for it
FREE_MARGIN_GIB = 20.0  # the start keeps saving off when a node's free disk (+ its prefix files) < disk_gib + this
SEGMENT = 16384         # positions a segment
POLL_S = 0.02           # a running job is polled this often (a 4-byte gather of every rank)
READ_GBPS0 = 1.5        # restore read rate before the first measured one (one stream: core/weights.h)
PREFILL_TPS0 = 4000.0   # prefill rate before the first measured one (a model's PREFIX_PREFILL_TPS wins)
RETRY_S = 300.0         # a failed save (or one the cap gave back at once) is not tried again for this long
LOAD_TIMEOUT_S = 60.0   # a restore still running after this long stops (the request reads from 0)
SAVE_TIMEOUT_S = 600.0  # a save still running after this long stops
EWMA = 0.3
GIB = 1 << 30


def version_key(parts):
    """the 16-byte version key of a dict of strings"""
    return hashlib.blake2b(json.dumps(parts, sort_keys=True).encode(), digest_size=16).digest()


def weights_id(model_dir):
    """the checkpoint's identity: every file's name and size (one level deep) and the index / config files' bytes"""
    h, out = hashlib.sha256(), []
    for root, dirs, files in os.walk(model_dir):
        if os.path.relpath(root, model_dir).count(os.sep) >= 1:
            dirs[:] = []
        for f in sorted(files):
            p = os.path.join(root, f)
            try:
                out.append(f"{os.path.relpath(p, model_dir)}:{os.path.getsize(p)}")
                if f.endswith((".json", ".jinja")) and os.path.getsize(p) < (64 << 20):
                    with open(p, "rb") as fh:
                        h.update(fh.read())
            except OSError:
                pass
    h.update("\n".join(sorted(out)).encode())
    return h.hexdigest()


class Entry:
    __slots__ = ("hex", "q", "aux", "files", "bytes", "t")

    def __init__(self, hx, q, aux, files, nbytes, t):
        self.hex, self.q, self.aux, self.files, self.bytes, self.t = hx, q, aux, files, nbytes, t


class DiskCache:
    def __init__(self, m, peek, root, vkey, world, at_lcp, disk_gib, resident_gib, prefill_tps=0):
        """m: the mirror (every rank's calls); peek: rank 0's engine; root: <dir>/<short>/w<world>/<vkey hex> (disk_init
        made it on every rank); at_lcp: the model's CKPT_AT_LCP (a point's name then has no next token)"""
        self.m, self.peek, self.root, self.vkey, self.world, self.at_lcp = m, peek, root, vkey, world, at_lcp
        self.dir0 = os.path.join(root, "r0")
        self.cap = float(disk_gib) * GIB
        self.resident = float(resident_gib)  # < 0: no limit
        self.read_bps = READ_GBPS0 * 1e9
        self.pf_tps = float(prefill_tps) or PREFILL_TPS0
        self.entries = {}  # point hex → Entry
        self.total = 0     # rank 0's file bytes (budget(): the /metrics thread reads only this and the count)
        self.job = None    # {"kind": "save" | "load", …}
        self.t_poll = 0.0
        self.failed = {}   # point hex → when a save of it failed
        self.hold_t = {}   # slot → when a request first waited for its save (save before evict)
        self.named = {}    # slot → (history length, q, buffer, salt) → (point hex, aux, seg hexes)
        self.c = {"saved": 0, "save_failed": 0, "restored": 0, "restore_failed": 0, "evicted": 0, "written_bytes": 0,
                  "read_bytes": 0}
        self.scan()
        n = self.m.disk_reconcile(sorted(self.entries))  # (every rank: what rank 0 does not list goes)
        self.budget()
        qlog.ok("prefix", f"{len(self.entries)} saved prefix(es) · {self.total / GIB:.1f} GiB of {self.cap / GIB:g} GiB"
                          f" · {root}" + (f" · {n} leftover file(s) removed" if n and n > 0 else ""))

    # ---- the books (rank 0's files) ------------------------------------------------------------------------------------
    def scan(self):
        self.entries = {}
        d = os.path.join(self.dir0, "pt")
        for f in os.listdir(d) if os.path.isdir(d) else ():
            if not f.endswith(".kv") or len(f) != 35:
                continue
            p = os.path.join(d, f)
            h = diskfmt.read_header(p)
            if h is None or h["kind"] != diskfmt.KIND_POINT or h["vkey"] != self.vkey:
                continue
            self.add(f[:32], h, p)

    def add(self, hx, h, path):
        files = [path] + [os.path.join(self.dir0, "seg", diskfmt.seg_file(b, d)) for b, d in h["segs"]]
        nb = sum(os.path.getsize(x) for x in files if os.path.exists(x))
        try:
            t = os.path.getmtime(path)
        except OSError:
            t = time.time()
        self.entries[hx] = Entry(hx, h["b"], h["aux"], files, nb, t)
        return self.entries[hx]

    def held(self):
        """bytes of rank 0's files (a segment several points use counted once)"""
        seen, n = set(), 0
        for e in self.entries.values():
            for f in e.files:
                if f not in seen:
                    seen.add(f)
                    try:
                        n += os.path.getsize(f)
                    except OSError:
                        pass
        return n

    def forget(self, hexes, why=""):
        hexes = [h for h in hexes if h in self.entries]
        if not hexes or self.job is not None:
            return
        self.m.disk_forget(hexes)
        for h in hexes:
            del self.entries[h]
        self.c["evicted"] += len(hexes) if why == "budget" else 0

    def budget(self):
        """[prefix] disk_gib: least recently used points out until rank 0's files fit"""
        while self.entries and self.job is None and self.held() > self.cap:
            e = min(self.entries.values(), key=lambda x: x.t)
            self.forget([e.hex], "budget")
            self.failed[e.hex] = time.time()  # (not saved again at once)
        self.total = self.held()

    # ---- names -------------------------------------------------------------------------------------------------------
    def _names(self, toks, q, salt):
        """(point hex, aux, segment hexes) of tokens[:q] (aux: the token at q its drafter rows hold; −1 at_lcp)"""
        aux = -1 if self.at_lcp else int(toks[q])
        bounds = [SEGMENT * (j + 1) for j in range(q // SEGMENT)] + [q]
        nm = diskfmt.prefix_names(diskfmt.seed(self.vkey, salt), toks, bounds)
        return (diskfmt.point_name(nm[q], aux).hex(), aux, [nm[b].hex() for b in bounds[:-1]])

    def _point_of(self, s):
        """slot s's newest checkpoint as a save → (q, buffer, point hex, aux, seg hexes), or None (nothing to save:
        none, shorter than MIN_TOKENS, image / video rows below it, its next token unknown)"""
        ck = [kv for kv in s.ck.items() if kv[0] not in s.ex]  # (server.checkpoint_resend's: its own prompt only)
        if not ck:
            return None
        k, (q, _) = max(ck, key=lambda kv: kv[1][0])
        if q < MIN_TOKENS or (not self.at_lcp and q >= len(s.hist)) or any(r < q for r in s.media):
            return None
        key = (len(s.hist), q, k, s.salt)
        got = self.named.get(s.i)
        if got is None or got[0] != key:
            got = self.named[s.i] = (key, self._names(s.hist, q, s.salt))
        return (q, k) + got[1]

    # ---- the job -----------------------------------------------------------------------------------------------------
    def busy(self):
        return self.job is not None

    def wait_s(self):
        return POLL_S if self.job is not None else None

    def _save(self, s, p, why):
        q, k, hx, aux, segs = p
        self.job = {"kind": "save", "slot": s.i, "k": k, "q": q, "hex": hx, "t0": time.time(), "why": why}
        self.m.disk_save(s.i, k, q, hx, aux, segs)

    def tick(self, sched):
        """every loop pass: the running job's verdict, else the next save (resident limit, then the idle ones)"""
        now = time.time()
        if self.job is not None:
            if now - self.t_poll >= POLL_S:
                self.t_poll = now
                self._poll(sched, now)
            j = self.job
            if j is not None and now - j["t0"] > (LOAD_TIMEOUT_S if j["kind"] == "load" else SAVE_TIMEOUT_S):
                self.cancel(sched, f"still running after {now - j['t0']:.0f} s")
            return
        if sched.draining:
            return
        if self.resident >= 0 and self._resident(sched, now):
            return
        best = None
        for s in sched.slots:
            if s.req is not None or now - s.used < SAVE_IDLE_S:
                continue
            p = self._point_of(s)
            if p is None or p[2] in self.entries or now - self.failed.get(p[2], -1e18) < RETRY_S:
                continue
            if best is None or s.used < best[0].used:
                best = (s, p)
        if best is not None:
            self._save(best[0], best[1], "idle")

    def _resident(self, sched, now):
        """[prefix] resident_gib: idle slots' pool chunks (caches + checkpoints) beyond it — the least recently used one
        saved (if it holds a point not on disk), then given back → whether a job started"""
        peek = self.peek
        idle = [s for s in sched.slots if s.req is None and (peek.kv_held(s.i) or s.ck)]
        held = sum(peek.kv_sole(s.i) + sum(c for _, c in s.ck.values()) for s in idle) * (2 << 20)
        if held <= self.resident * GIB or not idle:
            return False
        s = min(idle, key=lambda x: x.used)
        p = self._point_of(s)
        if p is not None and p[2] not in self.entries and now - self.failed.get(p[2], -1e18) >= RETRY_S:
            self._save(s, p, "resident")
            return True
        sched._reset(s)
        return False

    def _poll(self, sched, now):
        v, info, err = self.m.disk_poll()
        if v == 1:
            return
        j, self.job = self.job, None
        secs, nb = float(info.get("seconds", 0)), float(info.get("bytes", 0))
        if j["kind"] == "save":
            if v == 2:
                p = os.path.join(self.dir0, "pt", j["hex"] + ".kv")
                h = diskfmt.read_header(p)
                if h is not None:
                    e = self.add(j["hex"], h, p)
                    w = float(info.get("written", 0))
                    self.c["saved"] += 1
                    self.c["written_bytes"] += int(w)
                    qlog.info("prefix", f"saved slot {j['slot']} ({j['why']}) · {j['q']:,} tokens · {e.bytes / 1e9:.2f} GB "
                                        f"a rank ({w / 1e9:.2f} GB new) · {secs:.2f} s")
                self.budget()
            else:
                self.failed[j["hex"]] = now
                self.c["save_failed"] += 1
                qlog.warn("prefix", f"save of slot {j['slot']} not kept: {err or 'stopped'}", key=("prefix save", j["hex"]))
            return
        r, ok = j["req"], v == 2
        e = self.entries.get(j["hex"])
        if ok:
            self.c["restored"] += 1
            self.c["read_bytes"] += int(nb)
            if secs > 0 and nb > 0:
                self.read_bps = (1 - EWMA) * self.read_bps + EWMA * nb / secs
            if e is not None:
                e.t = now
                try:
                    os.utime(e.files[0])
                except OSError:
                    pass
            qlog.info("prefix", f"#{r.id} restored {j['q']:,} tokens into slot {j['slot']} · {nb / 1e9:.2f} GB a rank · "
                                f"{secs:.2f} s")
        else:
            self.c["restore_failed"] += 1
            qlog.warn("prefix", f"#{r.id}: restore failed ({err or 'stopped'}) — every rank reads the prompt from 0; "
                                "the point is deleted", key=("prefix load", j["hex"]))
            self.forget([j["hex"]])
            self.total = self.held()
        sched._disk_loaded(r, ok, j["q"])

    # ---- restore -----------------------------------------------------------------------------------------------------
    def pick(self, sched, P, salt, n, target):
        """the longest saved point a prompt P (under salt) can start from beyond n (what memory gives) and worth reading,
        into slot `target` → (q, entry), "wait" (one is, but a load runs now, or the save of target's own conversation),
        or None. Another slot's save stops for it."""
        L = len(P)
        qs = sorted({e.q for e in self.entries.values() if n < e.q < L})
        if not qs:
            return None
        sd = diskfmt.seed(self.vkey, salt)
        nm = diskfmt.prefix_names(sd, P, qs)
        best = None
        for q in reversed(qs):
            hx = diskfmt.point_name(nm[q], -1 if self.at_lcp else int(P[q])).hex()
            e = self.entries.get(hx)
            if e is not None:
                best = (q, e)
                break
        if best is None:
            return None
        q, e = best
        if e.bytes / self.read_bps >= (q - n) / self.pf_tps:  # (reading it is not faster than prefilling its rows)
            return None
        if self.job is not None:
            if self.job["kind"] == "load" or self.job["slot"] == target.i:
                return "wait"
            self.cancel(sched, "a restore goes first")
        return best

    def load(self, sched, r, s, q, e):
        """r takes free slot s (reset) from point e at q → the job runs (False: KV pool full — r reads from 0)"""
        nsegs = q // SEGMENT
        try:
            self.m.disk_load(s.i, q, e.hex, e.aux, list(r.prompt[:q]), nsegs)
        except RuntimeError as x:
            if not str(x).startswith("KV pool full"):
                raise
            qlog.warn("prefix", f"#{r.id}: no pool room for the restore — read from 0")
            return False
        self.job = {"kind": "load", "slot": s.i, "q": q, "hex": e.hex, "req": r, "t0": time.time()}
        self.t_poll = 0.0
        return True

    def saw_prefill(self, rows, secs):
        """a cold read of `rows` prompt rows took secs (placement → first token): the prefill rate's measure"""
        if rows >= 8192 and secs > 0:
            self.pf_tps = (1 - EWMA) * self.pf_tps + EWMA * rows / secs

    # ---- the scheduler's touches ---------------------------------------------------------------------------------------
    def cancel(self, sched, why):
        """stop the running job on every rank (a save: its files go; a load: its slot is reset by the engine)"""
        j, self.job = self.job, None
        if j is None:
            return
        self.m.disk_cancel()
        qlog.info("prefix", f"{j['kind']} of slot {j['slot']} stopped: {why}")
        if j["kind"] == "load":
            sched._disk_loaded(j["req"], False, j["q"], cancelled=True)
        else:
            self.failed.pop(j["hex"], None)

    def touch(self, sched, slot=None, k=None, keep=0):
        """the scheduler is about to reset or restore slot `slot` (keep: where to) or drop / save over buffer k: a save
        that reads them stops first"""
        j = self.job
        if j is None or j["kind"] != "save":
            return
        if (slot is not None and slot == j["slot"]) or (k is not None and k == j["k"]):  # (any restore: a chunk below
            # q may be remapped — KvPool::own)
            self.cancel(sched, "its slot or checkpoint is needed")

    def hold(self, sched, s):
        """the pool is about to give back idle slot s (or its newest checkpoint) for a request: True = the request waits
        (s's point is being saved first, at most EVICT_WAIT_S); False = go on"""
        now = time.time()
        p = self._point_of(s)
        if p is None or p[2] in self.entries or now - self.failed.get(p[2], -1e18) < RETRY_S:
            self.hold_t.pop(s.i, None)
            return False
        t0 = self.hold_t.setdefault(s.i, now)
        if now - t0 >= EVICT_WAIT_S:
            self.hold_t.pop(s.i, None)
            if self.job is not None and self.job["kind"] == "save" and self.job["slot"] == s.i:
                self.cancel(sched, f"the pool needs it ({EVICT_WAIT_S:g} s)")
            return False
        if self.job is None:
            self._save(s, p, "evict")
        return True

    def stop(self, sched):
        """the server stops: a running job ends (a save is not kept)"""
        if self.job is not None:
            self.cancel(sched, "the server stops")

    def metrics(self, metric):
        txt = "".join(f"# TYPE {metric}prefix_disk_{k} counter\n{metric}prefix_disk_{k}_total {v}\n"
                      for k, v in self.c.items())
        return txt + (f"{metric}prefix_disk_points {len(self.entries)}\n{metric}prefix_disk_bytes {self.total}\n")
