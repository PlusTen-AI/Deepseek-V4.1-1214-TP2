"""server.call_trace (development; off by default): every engine call of this rank — its start (epoch s), wall ms, name
and the length of its first list argument (a step's rows) — one line each in results/serve/calls<rank>.log, so a
request's time between the HTTP front's marks (timing.log) and the engine's own work can be told apart: rank 0's are
the scheduler thread's calls (after the mirror sent them on), the other ranks' the replayed ones (when each began
there). Off: the engine object is used as it is (no wrapper, no cost)."""
import time


class Trace:
    def __init__(self, eng, path):
        self._eng, self._f = eng, open(path, "a", buffering=1)  # (line by line: the server leaves by os._exit)

    def __getattr__(self, n):
        a = getattr(self._eng, n)  # (an optional call the engine lacks: AttributeError, as without the trace)
        if not callable(a):
            return a
        f = self._f

        def call(*x, **k):
            t0 = time.time()
            try:
                return a(*x, **k)
            finally:
                rows = next((len(v) for v in x if isinstance(v, (list, tuple))), 0)
                f.write(f"{t0:.6f} {1e3 * (time.time() - t0):.3f} {n} {rows}\n")
        return call

    def flush(self):
        self._f.flush()


def wrap(eng, on, path):
    return Trace(eng, path) if on else eng
