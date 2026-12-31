"""lrbuild.py — a draft head shortlist's factor (kernels/lrhead; Mistral 5 Flash P3241 mtp_lrhead, Muse Glimmer 1.5
P3352 dfl_lrhead), made by the starting server itself on its first start for a pack (MODEL: server/model.py wrap → after
draft_init, on every rank in step, before the KV pool and the warm-up). The model's part (MODEL: server/model.py):
  LR_PATCH, LR_TAG   the patch's name and number ("mtp_lrhead", "P3241")
  LR_HIDDEN          the draft head's input width (a dumped row: LR_HIDDEN bf16)
  LR_FILES           the factor's files beside lr.json (tools/draft_lowrank.py's)
  lr_key(model_dir, rank, world, fmt) → the text whose sha256 keys the cache (the factor's inputs only)
  LR_RELEASE         (repo, revision, folder, file → (bytes, sha256), ident) — the published factor, or None
  lr_release_ok(model_dir, ident) → True when LR_RELEASE was made for this pack (ident: its last field)
  (optional) lr_tool_args(states) → more arguments for the tool (e.g. a second dump beside states), LR_FACTOR_S its time
  estimate (s; default FACTOR_S), LR_BUILD_MIN the whole build's estimate (minutes, or {world: minutes}) for the first line
The calibration contents are common (tools/lr_cal), the tool the model's (tools/draft_lowrank.py <pack> <out> --rank R
--states <dump> --holdout N).
XX_LR_NO_FETCH=1 (tests: measuring the build) skips the published factor: a start without the cache makes it.

The factor (tools/draft_lowrank.py's LR_FILES + lr.json) lives in the engine's cache,
/work/cache/lr/<key>/ (the engine folder's .work/: git-ignored — a git pull or tools/release.sh never touches it), key =
model.lr_key (Flash: the drafter sidecar's sha256, drafter.json), rank, world and FORMAT — an engine update reuses it. A
start that finds it (sha256 as lr.json says) attaches it (engine draft_lr: every rank or none). A start without it takes
the published one (model.LR_RELEASE, e.g. Flash's 131 MB) from paths.weights/<folder>/ (./start.sh download) or the
repo — one progress line, sha256 checked — and attaches it. Only when that fails it makes it — the recipe of 12-29
(results/runs/2026-12-29-m5f-dec/cal/run.sh calgd) with its replies B at a time:
  1. the calibration replies (tools/lr_cal/cal_hi.json · cal_lo.json · cal_txt.json — make_cal_content.py's): each
     content's warm reply with seed 1, then its requests with seeds 1, 2, … (as step_prof.py --replies 640: the serving
     sampling of serve.toml < serve.model.toml, effort as the content says, ≤ 640 tokens), B = 4 in shared draft rounds
     (the serving rounds of 4 sequences; 12-29 ran them one at a time), with the draft head's inputs dumped
     (the engine's draft_gdump ring of 65,536 rows, all of it written at the end → <dir>/gd.r<rank>.bin);
  2. python3 tools/draft_lowrank.py <pack> <dir> --rank 256 --states gd.r<rank>.bin --holdout 8 — each rank on its own
     node from its own dump (the draft states are the same on both ranks: C–D 12-29, the same factor's sha256);
  3. attached on every rank (or on none), the dump deleted.
Rank 0 shows each step (`[lr]` lines, ./start.sh prints them while it waits: model.START_PROGRESS) — rows, ETA — and
ends with "[lr] draft factor ready · done in N s". Anything that fails: one warning, the patch stays off (the drafts take
the head's every row, as without the factor), the server starts as usual. Nothing runs with the patch off
(patches.<LR_PATCH> false / XX_PATCHES -<LR_PATCH>), without the drafter, or with the test hook XX_DRAFT_LR set (the
engine read that factor at load)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import qlog

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CAL = os.path.join(ROOT, "tools", "lr_cal")
CONTENTS = (("cal_hi", "cal_hi.json"), ("cal_lo", "cal_lo.json"), ("cal_txt", "cal_txt.json"))  # (run.sh's order)
TOOL = os.path.join(ROOT, "tools", "draft_lowrank.py")
CACHE = "/work/cache/lr"
N = 640           # --replies 640
B = 4             # replies at once (the c 4 serving rounds; 12-29: one at a time, 44,839 rows → 0.9832 / 0.8066)
# the factor's format: the recipe above (contents, B, N, CAP, ARGS, draft_lowrank.py's method) — the cache key holds this
# number, not the files: bump it by hand only when the method changes (an engine update never makes a factor again)
FORMAT = 1
CAP = 65536       # M5F_PROF_GDUMP_CAP (run.sh CAP default): every reply's draft states (B 4: 53,015 rows)
ARGS = ["--rank", "256", "--holdout", "8"]
FACTOR_S = 30      # step 2's estimate (C–D 12-29 in the server: 10 s)


def _env(k):
    import names
    return names.env(k)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _key(model_dir, rank, world):
    """the factor's inputs only (model.lr_key: e.g. the drafter's sha256), the rank and world, FORMAT — not the engine,
    the tool or the contents' files"""
    import model as M
    return hashlib.sha256(M.lr_key(model_dir, rank, world, FORMAT).encode()).hexdigest()


def _have(d):
    """→ (dir or "", tag): the factor in d with lr.json's sha256 for each file, its tag (lr_b.bin's first 24 bits)"""
    try:
        with open(os.path.join(d, "lr.json")) as f:
            meta = json.load(f)
        import model as M
        for n in M.LR_FILES:
            if _sha(os.path.join(d, n)) != meta[n]:
                return "", 0
        return d, int(meta["lr_b.bin"][:6], 16)
    except (OSError, ValueError, KeyError):
        return "", 0


def _fetch(model_dir, fin, say):
    """the published factor (model.LR_RELEASE) for this drafter sidecar into fin: from paths.weights/lr256/ (./start.sh
    download put it there) or from the repo, each file's sha256 checked → (fin or "", tag), "" when not for this sidecar
    or not fetched (the reason warned)"""
    import model as M
    import urllib.request
    if not getattr(M, "LR_RELEASE", None):
        return "", 0
    repo, rev, sub, files, ident = M.LR_RELEASE
    if not M.lr_release_ok(model_dir, ident):
        return "", 0
    tmp = fin + ".dl"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        src = os.path.join(model_dir, getattr(M, "LR_DEST", sub))  # (./start.sh download's copy: the model's LR_DEST, else the repo folder's path)
        if all(os.path.isfile(os.path.join(src, f)) and os.path.getsize(os.path.join(src, f)) == n
               for f, (n, _) in files.items()):
            for f in files:
                shutil.copyfile(os.path.join(src, f), os.path.join(tmp, f))
            how = f"from {src}"
        else:
            t0, tot, got = time.time(), sum(n for n, _ in files.values()), 0
            said = t0
            say(f"draft factor · downloading {sub}/ from {repo} @ {rev[:8]} · 0 / {tot / 2**20:.0f} MB")
            ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
            hd = {"User-Agent": "plus-engine"}
            if os.environ.get("HF_TOKEN"):
                hd["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
            for f in files:
                rq = urllib.request.Request(f"{ep}/{repo}/resolve/{rev}/{sub}/{f}", headers=hd)
                with urllib.request.urlopen(rq, timeout=30) as r, open(os.path.join(tmp, f), "wb") as o:
                    for b in iter(lambda: r.read(1 << 20), b""):
                        o.write(b)
                        got += len(b)
                        if time.time() - said >= 5:
                            said = time.time()
                            say(f"draft factor · downloading · {got / 2**20:.0f} / {tot / 2**20:.0f} MB")
            how = f"downloaded {tot / 2**20:.0f} MB · done in {time.time() - t0:.0f} s"
        for f, (n, sha) in files.items():
            if _sha(os.path.join(tmp, f)) != sha:
                raise ValueError(f"{sub}/{f}: sha256 differs from the release's")
        shutil.rmtree(fin, ignore_errors=True)
        os.rename(tmp, fin)
        say(f"draft factor · {how} · sha256 as lr.json")
        return _have(fin)
    except Exception as e:
        qlog.warn("lr", f"the published draft factor: {type(e).__name__}: {e} — making it here instead")
        return "", 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _mem():
    with open("/proc/meminfo") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("MemAvailable:")) / 1048576


def _mins(s):
    s = max(0, int(s))
    return f"{s // 60}:{s % 60:02d}"


def _sets(model_dir):
    """conc_prof.py reply_sets for the three contents: [(name, [request ids], warm ids, (T, top_k, top_p, min_p),
    effort)], the end tokens"""
    import chat
    import ext
    import model as M
    dflt = ext.chat(model_dir).defaults  # (conc_prof contents(): the serving sampling)
    ch = chat.Chat(model_dir)
    think = getattr(M, "CHAT_THINKING", True)
    out = []
    for name, f in CONTENTS:
        with open(os.path.join(CAL, f)) as fh:
            j = json.load(fh)
        eff = j.get("effort")
        kw = {} if eff is None else {"level": chat.EFFORT_LEVEL[eff]}

        def enc(x, kw=kw):
            msgs = [{"role": "user", "content": x}] if isinstance(x, str) else x
            return ch.encode_chat(ch.render(msgs, thinking=think, **kw))
        reqs = [enc(x) for x in j["requests"]]
        s = dict(dflt, **(j.get("sampling") or {}))
        tk = int(s.get("top_k", -1) or 0)
        out.append((name, reqs, enc(j["warm"]) if j.get("warm") else reqs[0],
                    (float(s.get("temperature", 1.0)), max(tk, 0), float(s.get("top_p", 1.0)),
                     float(s.get("min_p", 0.0) or 0.0)), eff))
    return out, set(ch.eos)


def _wave(E, jobs, eos):
    """the replies of jobs [(ids, (T, top_k, top_p, min_p), seed)] in slots 0 … len(jobs) − 1 at once: each prompt read
    (one LAST step) and its first token drawn (spec_begin, the next drafts made), then shared draft rounds of the
    replies still running (≤ N tokens each, to an end token) — the serving rounds of B sequences"""
    import iface
    out = []
    for b, (ids, smp, seed) in enumerate(jobs):
        E.reset(b)
        E.step(iface.LAST, ids, list(range(len(ids))), [b], [0, len(ids)], False, [])  # (≤ 1,101 tokens: one chunk)
        out.append([E.spec_begin(b, smp[0], seed, 0, smp[1], smp[2], smp[3], 1.0, 0.0, 0.0, True)])
    live = [b for b in range(len(jobs)) if out[b][-1] not in eos]
    while live:
        toks = E.spec_round(live, True, [N - len(out[b]) for b in live])
        for b, t in zip(live, toks):
            k = next((i + 1 for i, x in enumerate(t) if x in eos), len(t))
            out[b] += t[:k]
        live = [b for b in live if len(out[b]) < N and out[b][-1] not in eos]
    for b in range(len(jobs)):
        E.reset(b)
    return out


def _factor(model_dir, states, out, rank, floor, say):
    """step 2: draft_lowrank.py as a child process (its [lr] lines shown on rank 0); stopped when MemAvailable falls
    below floor GiB → (ok, the lowest MemAvailable seen)"""
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")  # (memory only)
    import model as M
    more = list(getattr(M, "lr_tool_args", lambda st: [])(states))
    p = subprocess.Popen([sys.executable, TOOL, model_dir, out, *ARGS[:2], "--states", states, *ARGS[2:], *more],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    low, cut, last, t0 = [_mem()], [], [time.time()], time.time()

    def watch():  # (MemAvailable; and a line at least every 30 s while the tool says nothing)
        while p.poll() is None:
            m = _mem()
            low[0] = min(low[0], m)
            if m < floor and not cut:
                cut.append(m)
                p.kill()
            if time.time() - last[0] >= 30:
                last[0] = time.time()
                say(f"2/2 draft factor · working · {_mins(time.time() - t0)} in")
            time.sleep(0.25)
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-6:]
        if line.startswith("[lr] "):
            say("  " + line[5:])
            last[0] = time.time()
    rc = p.wait()
    t.join()
    if cut:
        qlog.warn("lr", f"rank{rank} · draft_lowrank.py stopped: MemAvailable {cut[0]:.1f} GiB < {floor:g}")
    elif rc:
        qlog.warn("lr", f"rank{rank} · draft_lowrank.py exit {rc}: " + " | ".join(tail)[-400:])
    return rc == 0 and not cut, low[0]


def run(E, rank, S, model_dir):
    """after draft_init, on every rank (the same calls in the same order: the replies' tokens are every rank's)"""
    import model as M
    if os.environ.get(_env("DRAFT_LR")) or not E.patch_on(M.LR_PATCH):
        return
    t0 = time.time()
    say = (lambda m: qlog.info("lr", m)) if rank == 0 else (lambda m: None)
    d, tag, key = "", 0, ""
    try:
        key = _key(model_dir, rank, int(S.get("cluster", {}).get("world", 2)))
        d, tag = _have(os.path.join(CACHE, key[:16]))
    except Exception as e:  # (a rank that cannot even look: it has none — draft_lr below agrees with every rank)
        qlog.warn("lr", f"rank{rank} · the factor's cache: {type(e).__name__}: {e}")
    why = E.draft_lr(d, tag)  # (every rank: a collective)
    if not why:
        E.mem_reclaim()  # (a draft graph from before would replay the full head)
        say(f"draft factor ready · {os.path.join(CACHE, key[:16])} (made before) · {time.time() - t0:.1f} s")
        return
    if not key or why in ("no drafter", "a factor is attached already") or "draft head" in why:
        qlog.warn("lr", f"{M.LR_TAG} off: no factor ({why})")
        return
    fin = os.path.join(CACHE, key[:16])
    try:
        if os.environ.get(_env("LR_NO_FETCH")):
            d, tag = "", 0
            say(f"the published draft factor skipped ({_env('LR_NO_FETCH')})")
        else:
            d, tag = _fetch(model_dir, fin, say)
    except Exception as e:
        qlog.warn("lr", f"rank{rank} · the published draft factor: {type(e).__name__}: {e}")
        d, tag = "", 0
    why = E.draft_lr(d, tag)  # (every rank: a collective — all attach or none)
    if not why:
        E.mem_reclaim()
        say(f"draft factor ready · done in {time.time() - t0:.1f} s")
        return
    tmp = fin + ".build"
    gd = os.path.join(tmp, "gd")
    dumping = False
    try:
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        sets, eos = _sets(model_dir)
        total = sum(1 + len(r) for _, r, *_ in sets)  # (the warm replies' states are in the dump too)
        est = getattr(M, "LR_BUILD_MIN", None)
        est = est.get(int(S.get("cluster", {}).get("world", 2))) if isinstance(est, dict) else est
        say(f"first start: building the draft factor{f' — about {est} min' if est else ''}, this is normal; progress "
            f"below")
        say(f"no draft factor for this pack yet — making it now (once; reused by later starts): 1/2 {total} calibration "
            f"replies of ≤ {N} tokens, 2/2 tools/draft_lowrank.py {' '.join(ARGS)} · {fin}")
        E.draft_gdump(gd, CAP)
        dumping = True
        fs = getattr(M, "LR_FACTOR_S", FACTOR_S)
        jobs = [(ids, smp, 1 if i == 0 else i, name) for name, reqs, warm, smp, eff in sets
                for i, ids in enumerate([warm] + reqs)]  # (warm: seed 1; request i − 1: seed i)
        done, t1 = 0, time.time()
        for w0 in range(0, total, B):
            wv = jobs[w0:w0 + B]
            _wave(E, [x[:3] for x in wv], eos)
            done += len(wv)
            if rank == 0:
                rows = E.draft_gdump_rows()
                el = time.time() - t1
                say(f"1/2 calibration replies · {done}/{total} ({wv[-1][3]}, {B} at a time) · rows {rows:,} / "
                    f"≈{rows * total // done:,} · {_mins(el)} in · ETA {_mins(el / done * (total - done) + fs)}")
        E.draft_gdump("", 0)  # (off: every row in the ring written, the ring freed)
        dumping = False
        E.mem_reclaim()  # (the replies' step / draft graphs: captured with the dump's kernel, the full head — let go)
        st = f"{gd}.r{rank}.bin"
        rows = os.path.getsize(st) // (M.LR_HIDDEN * 2)
        say(f"1/2 calibration replies done · {total} replies · {rows:,} rows in the dump · {time.time() - t1:.0f} s")
        say(f"2/2 draft factor · tools/draft_lowrank.py {' '.join(ARGS)} · {rows:,} rows · MemAvailable "
            f"{_mem():.1f} GiB · ETA {_mins(fs)}")
        t2 = time.time()
        ok, low = _factor(model_dir, st, tmp, rank, float(S["server"]["memory_floor_gib"]), say)
        for f in os.listdir(tmp):  # (the dump(s): gd.r<rank>.bin, and a model's second one beside it)
            if f.startswith("gd."):
                os.remove(os.path.join(tmp, f))
        if ok:
            shutil.rmtree(fin, ignore_errors=True)
            os.rename(tmp, fin)
            d, tag = _have(fin)
        say(f"2/2 draft factor {'made' if ok else 'FAILED'} · {time.time() - t2:.0f} s · MemAvailable lowest {low:.1f} GiB")
    except Exception as e:
        qlog.warn("lr", f"rank{rank} · making the factor: {type(e).__name__}: {e}")
        if dumping:
            E.draft_gdump("", 0)
            for b in range(B):
                E.reset(b)
            E.mem_reclaim()
        d, tag = "", 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    why = E.draft_lr(d, tag)  # (every rank: a collective — all attach or none)
    if why:
        qlog.warn("lr", f"{M.LR_TAG} off: the draft factor was not made ({why}) — serving without it")
        return
    E.mem_reclaim()
    say(f"draft factor ready · done in {time.time() - t0:.0f} s")
