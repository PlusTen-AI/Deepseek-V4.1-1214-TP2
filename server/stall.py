"""stall.py — the stall watch (server.stall_s; 0 = off, the default): an engine call that makes no progress for stall_s
seconds is logged once, on every rank, and the server keeps waiting (nothing is killed or retried).

Every engine call of a rank goes through Tracked (rank 0: under the command link's Mirror and the scheduler's direct
reads; a worker: under link.replay): two attribute stores a call (the call, its start). A daemon thread wakes every few
seconds; a call older than stall_s gets one [stall] block in the rank's log:
  - the call and its arguments (a step / fill / run: its kind, rows, sequences, slots, positions);
  - the engine's own view when it has the optional calls (MODEL): stall_info — the last steps (launched or not, how long
    ago), the last op a plan launched, the Engram / transport counts —, then every thread's native stack (stall_stacks:
    a signal a thread, inside this container) and the streams' state (stall_streams: a CUDA query, last — it may wait
    where the stuck call holds the driver);
  - every Python thread's stack (faulthandler);
  - rank 0: a /metrics snapshot (requests running / waiting, tokens, the KV pool, memory) from its own HTTP front.
When that call ends after all, one more line says how long it took. The engine's calls release the GIL while they run
(the binding), so this thread can run beside a stuck one; a call that kept the GIL would keep this thread out too."""
import faulthandler
import os
import sys
import threading
import time
import urllib.request

import qlog

KINDS = {0: "prompt", 1: "last", 2: "inject", 3: "decode", 4: "verify"}  # iface 1 kinds (iface.py), for the log only


def _seq(x):
    if isinstance(x, (list, tuple)):
        if len(x) > 8:
            return f"[{len(x):,}: {x[0]} … {x[-1]}]"
        return "[" + ", ".join(_seq(y) for y in x) + "]"
    s = repr(x)
    return s if len(s) <= 60 else s[:57] + "…"


def summary(name, args):
    """an engine call in words: a step-like call (kind, ids, pos, slot, seq_start …) by its rows, else its arguments"""
    if name in ("fill", "step", "run") and len(args) >= 5:
        kind, ids, pos, slot, ss = args[:5]
        seqs = " ".join(f"{s}@{pos[ss[i]] if ss[i] < len(pos) else '?'}+{ss[i + 1] - ss[i]}"
                        for i, s in enumerate(list(slot)[:6]) if i + 1 < len(ss))
        return (f"{name}({KINDS.get(kind, kind)} · {len(ids):,} rows · {len(slot)} sequence(s) · slot@position+rows: "
                f"{seqs}{' …' if len(slot) > 6 else ''})")
    return f"{name}({', '.join(_seq(a) for a in args)})"


class Tracked:
    """an engine (module or wrapper) whose calls the watch sees: cur = (n, name, args, start) while one runs"""

    def __init__(self, eng, watch):
        self._eng, self._w = eng, watch

    def __getattr__(self, name):
        v = getattr(self._eng, name)
        if not callable(v):
            return v
        w = self._w

        def call(*args, **kw):
            w.n += 1
            w.cur = (w.n, name, args, time.monotonic())
            try:
                return v(*args, **kw)
            finally:
                w.cur = None
        return call


class Watch:
    def __init__(self, eng, rank, limit_s, metrics_url=""):
        """eng: the engine itself (the watch's own reads — never through the command link); limit_s > 0"""
        self.eng, self.rank, self.limit, self.url = eng, rank, float(limit_s), metrics_url
        self.n, self.cur, self.told = 0, None, None
        threading.Thread(target=self._run, daemon=True, name="stall").start()

    def track(self, eng):
        return Tracked(eng, self)

    def _run(self):
        tick = min(5.0, max(1.0, self.limit / 10))
        while True:
            time.sleep(tick)
            c = self.cur
            if self.told is not None and (c is None or c[0] != self.told[0]):
                qlog.ok("stall", f"rank {self.rank} · engine call #{self.told[0]} {self.told[1]} ended after "
                                 f"{time.monotonic() - self.told[3]:.0f} s")
                self.told = None
            if c is None or self.told is not None or time.monotonic() - c[3] < self.limit:
                continue
            self.told = c
            try:
                self._report(c)
            except Exception as e:  # (a log only: never take the server down)
                qlog.warn("stall", f"rank {self.rank} · the report itself failed: {type(e).__name__}: {e}")

    def _say(self, text):
        """every line of every block printed (qlog.warn prints an identical line once a process: a later block's line
        that matches an earlier one — a header, an unchanged streams line — would be lost), still as a warning"""
        for line in str(text).rstrip("\n").split("\n"):
            if line:
                self._k = getattr(self, "_k", 0) + 1
                qlog.warn("stall", line, key=("stall", self._k))

    def _report(self, c):
        n, name, args, t0 = c
        self._say(f"rank {self.rank} · engine call #{n} {summary(name, args)} running {time.monotonic() - t0:.0f} s "
                  f"without returning (server.stall_s {self.limit:.0f}) — the server keeps waiting; what follows is a "
                  f"snapshot")
        info = getattr(self.eng, "stall_info", None)
        if info is not None:
            self._say(info())
        if self.url:
            try:
                with urllib.request.urlopen(self.url, timeout=5) as r:
                    keep = ("vllm:num_requests", "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
                            "vllm:spec_decode_num_drafts_total", "kv_pool", "mem")
                    m = [x for x in r.read().decode().splitlines() if not x.startswith("#") and any(k in x for k in keep)]
                self._say(f"rank {self.rank} · /metrics: " + " · ".join(x.replace(" ", " = ", 1) for x in m))
            except Exception as e:
                self._say(f"rank {self.rank} · /metrics not read: {type(e).__name__}: {e}")
        sys.stdout.flush()
        sys.stderr.flush()
        self._say(f"rank {self.rank} · Python stacks (every thread):")
        faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
        sys.stdout.flush()
        stacks = getattr(self.eng, "stall_stacks", None)
        if stacks is not None:
            self._say(f"rank {self.rank} · native stacks (every thread, glibc backtrace from a signal):")
            got = stacks(sys.stdout.fileno())
            self._say(f"rank {self.rank} · native stacks: {got} thread(s) answered")
        streams = getattr(self.eng, "stall_streams", None)
        if streams is not None:
            self._say(f"rank {self.rank} · querying the streams (a CUDA call: may wait where the stuck call holds the "
                      f"driver) …")
            self._say(streams())
        sys.stdout.flush()


def start(eng, rank, limit_s, port=0):
    """the watch on this rank when server.stall_s > 0 (else None): one [stall] armed line"""
    if not limit_s or float(limit_s) <= 0:
        return None
    w = Watch(eng, rank, limit_s, f"http://127.0.0.1:{port}/metrics" if rank == 0 and port else "")
    extra = [x for x in ("stall_info", "stall_stacks", "stall_streams") if hasattr(eng, x)]
    qlog.ok("stall", f"rank {rank} · armed · an engine call without progress for {float(limit_s):.0f} s is logged once "
                     f"(the call, {', '.join(extra) + ', ' if extra else ''}Python stacks"
                     f"{', /metrics' if rank == 0 and port else ''}); the server keeps waiting")
    return w
