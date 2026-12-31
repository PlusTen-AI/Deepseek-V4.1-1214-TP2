"""The command link (iface 1, docs/iface.md §1.1 / §3). Every rank must make the same engine calls in the same order
(every step has collectives), and only rank 0 runs the scheduler. Rank 0 sends each call (name, args) over one TCP
connection per other rank (world − 1; world 2 on the CX7 link, world > 2 on the addresses the head reaches the workers
at — cluster.node_addrs or their ssh hosts: the head has no cable to the ranks across a ring) before making it itself;
every other rank replays the stream.
Results are not sent back: every rank computes the same logits and draws the same tokens (sampling keys depend only on
seed and position), so a worker needs nothing from rank 0 but the calls. The link is opened before the engine loads:
the ranks first compare their settings and sources (hello). Any rank gone stops them all.
Frames: 4-byte length + pickle (both ends are this file; a worker binds that one address only).
server.link_spin_ms > 0 (a worker's receive, SpinReader): the worker's engine thread reads the link itself and spins on
it for that long after each call before it blocks — the next call starts without a thread's wake-up from idle (GB10:
~1 ms a call from rank 0's send to the worker's start with the reader thread and queue; rank 0 waits that long at the
call's first collective). The same calls in the same order; one core busy between a worker's calls."""
import fcntl
import os
import pickle
import queue
import select
import socket
import struct
import sys
import termios
import threading
import time

import qlog



# a RuntimeError of an engine call that ends one request, not the process (every rank throws it at the same call, before
# the call changed anything): "KV pool full · slot N …" (P125) and "request error · slot N: …" (a model's refusal, e.g.
# DeepSeek-V4.1's prompt_lp past its bounded replay) — kvguard.call ends slot N's request on rank 0, the workers go on
REQUEST_ERRORS = ("KV pool full", "request error")

def _frame(obj):
    b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return struct.pack("<I", len(b)) + b


CLOSE_FRAME = _frame(("__close__", ()))  # (Mirror.close's frame: a SpinReader's watcher looks for it)


def _send(s, obj):
    s.sendall(_frame(obj))


def _recv(f):
    h = f.read(4)
    if len(h) < 4:
        return None
    return pickle.loads(f.read(struct.unpack("<I", h)[0]))


def _alive(s):
    """A peer whose machine or cable is gone sends no FIN: keepalive probes (idle 5 s, every 2 s, 3 misses) and a 15 s
    limit on unacknowledged sends end the connection, so the watchers below see it within ~20 s."""
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt, v in (("TCP_KEEPIDLE", 5), ("TCP_KEEPINTVL", 2), ("TCP_KEEPCNT", 3), ("TCP_USER_TIMEOUT", 15000)):
        if hasattr(socket, opt):
            s.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), v)


def connect(peer, port, timeout=600, rank=1):
    """Rank 0: connect to one worker rank (retries while it starts)."""
    t0 = time.time()
    while True:
        try:
            s = socket.create_connection((peer, port), timeout=5)
            break
        except OSError:
            if time.time() - t0 > timeout:
                qlog.fail("link", f"rank {rank} at {peer}:{port} not reachable ({timeout} s)")
            time.sleep(0.5)
    _alive(s)
    s.settimeout(None)
    qlog.ok("link", f"connected to rank {rank} {peer}:{port} · {time.time() - t0:.1f} s")
    return s


def connect_all(peers, port, timeout=600):
    """Rank 0: one connection per worker rank (peers[i] = rank i + 1's address), in rank order."""
    return [connect(p, port, timeout, i + 1) for i, p in enumerate(peers)]


def accept(bind, port):
    """A worker: wait for rank 0 on this node's address (XX_PEER_IPS: world 2 its CX7 one)."""
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind((bind, port))
    ls.listen(1)
    s, addr = ls.accept()
    ls.close()
    _alive(s)
    qlog.ok("link", f"rank 0 {addr[0]} connected on {bind}:{port}")
    return s


def hello(s, rank, digest):
    """Every rank: compare digests (settings, patches, sources). A mismatch stops all with the differing parts.
    Rank 0: s = its connections (a list, or one socket); a worker: its connection — returns the link's reader (the
    worker keeps reading calls from it)."""
    if rank == 0:
        for i, x in enumerate(s if isinstance(s, (list, tuple)) else [s]):
            _send(x, ("__hello__", digest))
            r = _recv(x.makefile("rb"))
            if r != ("__ok__",):
                qlog.fail("link", f"rank {i + 1} runs with different {r[1] if r else 'settings (link closed)'} — "
                                  "same repo and serve.local.toml on every node?")
    else:
        f = s.makefile("rb")
        r = _recv(f)
        if not r or r[0] != "__hello__":
            qlog.fail("link", "rank 0 closed the link before hello")
        diff = [k for k in digest if digest[k] != r[1].get(k)]
        _send(s, ("__ok__",) if not diff else ("__diff__", ", ".join(diff)))
        if diff:
            qlog.fail("link", f"rank 0 runs with different {', '.join(diff)} — same repo and serve.local.toml on both?")
        return f


def gone(msg):
    """The other rank is gone: say so and leave at once — this rank may be stuck in a collective with it, and the
    process exit releases the GPU, NCCL and RDMA resources."""
    qlog.error("link", msg)
    sys.stdout.flush()
    os._exit(1)


def watch(s, closing, on_gone):
    """Rank 0: a worker sends nothing after hello, so a read returns only when its link closes. Unless we are closing
    it ourselves, call on_gone() (in that watcher thread). s: the connections (a list, or one socket)."""
    def run(x, r):
        try:
            d = x.recv(1)
        except OSError:
            d = b""
        if not closing.is_set():
            on_gone(f"rank {r} is gone (link closed)" if not d else f"rank {r} sent unexpected data")
    for i, x in enumerate(s if isinstance(s, (list, tuple)) else [s]):
        threading.Thread(target=run, args=(x, i + 1), daemon=True, name=f"link-watch{i + 1}").start()


def reader(f, sock=None, spin_ms=0):
    """A worker: a thread reads rank 0's calls into a queue (so a dropped link is seen even while the main thread is
    inside an engine call). Ends with ("__close__", ()) on a clean close; leaves the process if the link drops.
    spin_ms > 0 (server.link_spin_ms) and sock (the link's socket; f's buffer is empty after hello — rank 0 sends
    nothing until the worker's answer): a SpinReader instead, its get() reads the socket in the calling thread (Linux;
    elsewhere — a test on a Mac — the reader thread)."""
    if spin_ms > 0 and sock is not None and hasattr(select, "POLLRDHUP"):  # (Linux: the watcher's hang-up event)
        return SpinReader(sock, spin_ms / 1e3)
    calls = queue.Queue()

    def run():
        while True:
            try:
                m = _recv(f)
            except (OSError, EOFError, pickle.UnpicklingError):
                m = None
            if m is None:
                gone("rank 0 is gone (link dropped) — stopping")
                return  # (gone() returned: only a test's stand-in does)
            calls.put(m)
            if m[0] == "__close__":
                return
    threading.Thread(target=run, daemon=True, name="link-read").start()
    return calls


SO_INCOMING_CPU = getattr(socket, "SO_INCOMING_CPU", 49)  # (Linux: the CPU that processed a socket's last packet)
AWAKE_S = 2.0  # SpinReader: its child keeps the link's interrupt CPU awake while the last call came at most this long ago
# SpinReader: the server's housekeeping calls (kvguard's memory watch every MEM_POLL_S s — idle too —, its reclaim, the
# [prefix] job's poll) are not "calls" for the awake timer: an idle server's watch keeps no core spinning (each one kept
# the child spinning AWAKE_S: ~40 % of a core on Flash's idle rank 1), and after one of them while idle the engine thread
# blocks at once instead of spinning server.link_spin_ms. Steps refresh the timer as before (a watch read between two
# rounds changes nothing for them).
QUIET = frozenset({"mem_free", "mem_reclaim", "disk_poll"})


def _proxy_cpus():
    """the CPUs the engine's transport proxies spin on (kernels/comm rdma_ar.cu / ring.cu): XX_RDMA_CPU / XX_RING_CPU
    when set, else the first by capacity (the highest, ties by the higher index)"""
    env = {int(v) for k, v in os.environ.items() if k.endswith(("_RDMA_CPU", "_RING_CPU")) and v.lstrip("-").isdigit()}
    cap = []
    for i in range(os.cpu_count() or 0):
        try:
            with open(f"/sys/devices/system/cpu/cpu{i}/cpu_capacity") as f:
                cap.append((-int(f.read().strip() or 0), -i))
        except (OSError, ValueError):
            cap.append((0, -i))
    return {c for c in env if c >= 0} | ({-min(cap)[1]} if cap else set())


class SpinReader:
    """A worker's calls read by the engine thread itself (server.link_spin_ms): get() takes the next frame from the
    socket — a non-blocking read in a loop for up to spin_s from the first miss (the gap between two of rank 0's calls),
    then a blocking one; a child process keeps the CPU that takes the link's packets awake meanwhile (_awake). A watcher thread waits for the link's hang-up or error only (no data wakes it): a clean close
    leaves rank 0's close frame last among the unread bytes (the engine thread reaches it after its call); else the
    process leaves at once, as reader()'s thread does on a dropped link — also while the engine thread is inside a call."""

    def __init__(self, s, spin_s):
        self.s, self.spin_s, self.buf, self.closed = s, spin_s, bytearray(), False
        self.t_call, self.nospin = time.perf_counter(), False  # (the last call not in QUIET; after a QUIET one while idle)
        self.kid = self._awake()  # (before the watcher thread: the only fork, of a process without threads of ours)
        threading.Thread(target=self._watch, daemon=True, name="link-watch").start()

    def _cpu(self):
        try:
            c = self.s.getsockopt(socket.SOL_SOCKET, SO_INCOMING_CPU)
        except OSError:
            return -1
        return c if 0 <= c < (os.cpu_count() or 0) else -1

    def _awake(self):
        """The link's interrupt CPU kept awake (GB10: an idle core's wake-up is up to 433 µs, and the call's packet
        waits for it): a child process forked here — before the engine loads, no CUDA in it — spins on the CPU that
        took the link's last packet (SO_INCOMING_CPU, followed when it changes) while calls keep coming (the last within
        AWAKE_S), else sleeps — blocked on a pipe that get() writes a byte to when a call comes after a longer gap (no
        polling while idle), at most 1 s between looks at the parent; not on a transport proxy's CPU (awake already). It
        ends with this process (the pipe's end at EOF)."""
        c = self._cpu()
        if c < 0:
            return None
        import mmap
        self.shm = mmap.mmap(-1, 16)  # [last call (perf_counter s), the CPU]: shared with the child (MAP_SHARED)
        struct.pack_into("<di", self.shm, 0, time.perf_counter(), c)
        parent, avoid = os.getpid(), _proxy_cpus()
        rd, wr = os.pipe()  # get() → the child: a call after a gap longer than AWAKE_S (the child asleep)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # (3.12's note on fork with threads: none of ours yet)
            pid = os.fork()
        if pid:
            os.close(rd)
            os.set_blocking(wr, False)
            self.wake = wr
            qlog.info("link", f"calls read by the engine thread (spin {1e3 * self.spin_s:g} ms) · CPU {c} kept awake while "
                              f"calls come (the link's interrupts; child {pid})")
            return pid
        try:  # the child: no file of the server's held (the link's socket, logs), nothing but this loop
            os.closerange(3, rd)  # (all but the pipe's read end: the write end's only holder is the parent)
            os.closerange(rd + 1, 1 << 16)
            on, mask, n = -1, os.sched_getaffinity(0), 0
            sh = self.shm
            while True:
                t, c = struct.unpack_from("<di", sh, 0)
                n += 1
                if n & 0xFFF == 0 and os.getppid() != parent:
                    break
                if time.perf_counter() - t > AWAKE_S:  # asleep until a call comes (get() writes the pipe)
                    if os.getppid() != parent:
                        break
                    if select.select([rd], [], [], 1.0)[0] and not os.read(rd, 4096):
                        break  # (EOF: the parent is gone)
                    continue
                if c in avoid or c not in mask:
                    if os.getppid() != parent:
                        break
                    time.sleep(0.005)
                    continue
                if c != on:
                    os.sched_setaffinity(0, {c})
                    on = c
        finally:
            os._exit(0)

    def _fill(self, need):
        s, buf, t_end = self.s, self.buf, None
        while len(buf) < need:
            try:
                d = s.recv(1 << 20, socket.MSG_DONTWAIT)
            except BlockingIOError:
                now = time.perf_counter()
                if t_end is None:
                    t_end = now + (0.0 if self.nospin else self.spin_s)
                if now < t_end:
                    continue
                try:
                    d = s.recv(1 << 20)
                except OSError:
                    d = b""
            except OSError:
                d = b""
            if not d:
                gone("rank 0 is gone (link dropped) — stopping")
                return False
            buf += d
        return True

    def get(self):
        try:
            if not self._fill(4):
                return ("__close__", ())  # (gone() returned: only a test's stand-in does)
            n = struct.unpack_from("<I", self.buf)[0]
            if not self._fill(4 + n):
                return ("__close__", ())
            m = pickle.loads(bytes(self.buf[4:4 + n]))
        except (EOFError, pickle.UnpicklingError, struct.error):
            gone("rank 0 is gone (link dropped) — stopping")
            return ("__close__", ())
        if m[0] == "__close__":
            self.closed = True
        del self.buf[:4 + n]
        now = time.perf_counter()
        if m[0] in QUIET:  # (housekeeping: the timer stays; idle → the next read blocks at once)
            self.nospin = now - self.t_call > AWAKE_S
            return m
        gap, self.t_call, self.nospin = now - self.t_call, now, False
        if self.kid:
            struct.pack_into("<di", self.shm, 0, now, self._cpu())
            if gap > AWAKE_S / 2:  # (the child asleep: woken — half: no race at the edge; a spare byte is harmless)
                try:
                    os.write(self.wake, b"\0")
                except OSError:
                    pass
        return m

    def _pending(self):
        try:
            n = struct.unpack("i", fcntl.ioctl(self.s.fileno(), termios.FIONREAD, b"\0\0\0\0"))[0]
            return self.s.recv(n, socket.MSG_PEEK | socket.MSG_DONTWAIT) if n > 0 else b""
        except OSError:
            return b""

    def _watch(self):
        p = select.poll()
        p.register(self.s, select.POLLRDHUP | select.POLLHUP | select.POLLERR)
        try:
            p.poll()
        except OSError:
            pass
        for _ in range(2):  # (twice, 0.1 s apart: the engine thread may be between taking the close frame and marking it)
            if self.closed or self._pending().endswith(CLOSE_FRAME) or bytes(self.buf).endswith(CLOSE_FRAME):
                return
            time.sleep(0.1)
        gone("rank 0 is gone (link dropped) — stopping")


class Mirror:
    """Rank 0: eng.<call>(...) through m.<call>(...) — forwarded to every other rank (one pickle, sent on each
    connection in rank order), then run here. s: the connections (a list, or one socket)."""

    def __init__(self, eng, s):
        self.eng, self.s = eng, list(s) if isinstance(s, (list, tuple)) else [s]

    def __getattr__(self, name):
        fn = getattr(self.eng, name)

        def call(*args):
            b = _frame((name, args))
            for x in self.s:
                x.sendall(b)
            return fn(*args)
        return call

    def close(self):
        b = CLOSE_FRAME
        for x in self.s:
            x.sendall(b)
            x.close()


def replay(eng, calls):
    """A worker: run rank 0's calls (from reader()) until it closes the link. Returns the number of calls."""
    n = 0
    while True:
        name, args = calls.get()
        if name == "__close__":
            return n
        try:
            getattr(eng, name)(*args)
        except RuntimeError as e:  # a request error (REQUEST_ERRORS above: the shared KV pool full, an engine's own
            # refusal of one request's call): rank 0 got the same at the same call, ends that request and goes on
            if not str(e).startswith(REQUEST_ERRORS):
                raise
        n += 1
