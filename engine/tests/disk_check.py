#!/usr/bin/env python3
"""disk_check.py — [prefix] on the real engine (every rank: tools/tp2.sh / tpn.sh; the binding's disk_* calls,
engine/tests/bind/disk_bind.h): a prompt read cold, its prompt-end checkpoint saved to disk and restored into another
slot — the rows below the point and the checkpoint's bytes compared (xxh64, every rank its own part) with the source
and with a second cold read of the same prompt, and the greedy tokens after the point compared with the cold slot's;
the save's and the restore's seconds and bytes, and decode rounds' ms while the save runs; one rank's part damaged →
every rank's verdict "failed", the slot empty. --c4: four slots each saved and restored (bytes compared), and three
slots' decode rounds while the fourth is restored (ms against the same rounds without it). Exit 0 = every check held.
  python3 engine/tests/disk_check.py --rank R --head-ip <ip> [--len 131072] [--c4] [--root /work/prefix-check]"""
import argparse
import hashlib
import os
import random
import shutil
import sys
import time

import ext
import iface  # (server/iface.py)
import model as M  # (server/model.py)
import torch  # noqa: F401  (the extension needs torch loaded)

sys.path.insert(0, os.path.join(os.path.dirname(ext.ROOT), "server"))
import diskfmt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default=os.environ.get(ext.nm.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--model", default=f"/models/{ext.nm.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--len", type=int, default=131072, help="the prompt (its point: len − 1)")
ap.add_argument("--chunk", type=int, default=8192)
ap.add_argument("--gen", type=int, default=32, help="greedy tokens compared after the point")
ap.add_argument("--rounds", type=int, default=24, help="decode rounds timed (with and without a disk job)")
ap.add_argument("--c4", action="store_true", help="also four slots: each saved / restored, a restore beside 3 decoding")
ap.add_argument("--c4-len", type=int, default=32768)
ap.add_argument("--root", default="/work/prefix-check")
ap.add_argument("--served-pool", action="store_true", help="the pool as the server takes it with [prefix] on (served "
                "memory_free_gib / kv_pool_gib, the cap less the prefix buffers: server/main.py), MemAvailable after it "
                "against the same start without the prefix — for an engine whose served cap holds this check's prompts")
ap.add_argument("--mem-only", action="store_true", help="--served-pool, then exit")
ap.add_argument("--arms", default="", help="sizing arms 'buf:piece' MiB, comma-separated: each the workers' buffers so "
                "(XX_PREFIX_TEST_BUF_MIB / PIECE_MIB), one save of the point (decode rounds beside it), a warm restore "
                "(the files' pages cached) and a cold one (their pages dropped first), bytes checked; then exit")
a = ap.parse_args()
R0 = a.rank == 0
SEG = 16384
bad = []


def say(m):
    print(f"[disk r{a.rank}] {m}", flush=True)


def check(ok, m):
    say(("ok   " if ok else "FAIL ") + m)
    if not ok:
        bad.append(m)


world, links = ext.run_world()
table = a.table if os.path.exists(a.table) else ext.rank_table(a.model, a.rank, world, "disk")
L, CH = a.len, a.chunk
S = 4
LR = max(S * (1 + M.DRAFTS), 64)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, table, a.rank, a.head_ip, a.port, S, L + CH + 1024, CH, LR, pool=True, world=world,
                    links=links))
ext.after_init(E, M)
layout, align = E.disk_layout()
vkey = hashlib.blake2b(f"disk_check {layout}".encode(), digest_size=16).digest()
root = f"{a.root}/{ext.nm.SHORT}/w{world}/{vkey.hex()}"
import settings  # noqa: E402  (server/settings.py: the engine's served memory — serve.toml < serve.model.toml)
SV = settings.defaults(os.path.dirname(ext.ROOT))[0]["server"]
E.sync()
m0 = E.mem_free()[a.rank % world]  # (MemAvailable GiB: every rank's, this one's)
ok, why, free, held, fixed = E.disk_init(root, vkey.hex(), 0.0, SEG)  # (before the pool, as the server)
m1 = E.mem_free()[a.rank % world]
check(ok, f"disk_init {root}: free {free:.0f} GiB · {fixed * 1024:.0f} MiB pinned host memory "
          f"(MemAvailable {m0:.2f} → {m1:.2f} GiB) {why}")
if a.mem_only or a.served_pool:  # the served pool, as server/main.py takes it with [prefix] on
    cap0 = float(SV["kv_pool_gib"])
    cap = round(max(0.25, cap0 - fixed), 3) if cap0 > 0 else 0.0
    E.kv_pool_init(float(SV["memory_free_gib"]), cap, False)
    E.sync()
    m2 = E.mem_free()[a.rank % world]
    pool = E.kv_total() * 2 / 1024
    base = m0 - (cap0 if cap0 > 0 else m0 - float(SV["memory_free_gib"]))  # (the same start without the prefix)
    say(f"served start: memory_free_gib {SV['memory_free_gib']:g} · kv_pool_gib {cap0:g} → {cap:g} GiB with the prefix · "
        f"pool {pool:.2f} GiB · MemAvailable after the pool {m2:.2f} GiB (without the prefix: pool {cap0 if cap0 > 0 else m0 - float(SV['memory_free_gib']):.2f} "
        f"GiB, MemAvailable {base:.2f} GiB)")
    check(m2 >= base - 0.15, f"MemAvailable after the pool {m2:.2f} ≥ without the prefix {base:.2f} (−0.15 GiB noise): "
                             "the reserve and the floors untouched")
    if a.mem_only:
        E.close()
        sys.exit(1 if bad else 0)
# a small fixed pool, never one sized from the free memory: this check's prompts — S slots of the longest, its 16
# checkpoints — and 25 % more (chunks of 2 MiB); the served memory_free_gib still kept free
POOL_GIB = round((S * E.kv_need(L + CH + 1024) + 16 * E.ckpt_need(L)) * 1.25 * 2 / 1024 + 0.25, 2)
if not a.served_pool:
    E.kv_pool_init(float(SV["memory_free_gib"]), POOL_GIB, False)
    say(f"KV pool fixed {POOL_GIB:g} GiB ({S} slots × {L + CH + 1024:,} positions + 16 checkpoints, + 25 %) · "
        f"{SV['memory_free_gib']:g} GiB kept free")
elif E.kv_total() * 2 / 1024 < POOL_GIB - 0.25:
    say(f"the served pool is below this check's {POOL_GIB:g} GiB — its prompts may not fit")
E.ckpt_init(16)
say(f"layout align {align} · {layout[:160]}…")


def text(n, seed):
    try:
        d = ext.doc_tokens("")
        r = (7919 * seed) % len(d)
        return ((d[r:] + d[:r]) * (n // len(d) + 2))[:n]
    except SystemExit:
        g = random.Random(seed)
        return [g.randrange(1000, 100000) for _ in range(n)]


def fill_to(b, P, q):
    """slot b (reset) reads P[:q] in prompt chunks as the server does (the token after each chunk along)"""
    E.reset(b)
    for c0 in range(0, q, CH):
        n = min(CH, q - c0)
        E.fill(iface.PROMPT, P[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], [P[c0 + n]])


def gen(b, P, q, n):
    """slot b at history q: the row at q, then n greedy tokens (draft rounds) → the tokens"""
    E.step(iface.LAST, [P[q]], [q], [b], [0, 1], False, [])
    out = [E.spec_begin(b, 0.0, 7, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    while len(out) < n:
        out += E.spec_round([b], True, [n - len(out)])[0]
    return out[:n]


def names(P, q):
    nm = diskfmt.prefix_names(diskfmt.seed(vkey), P, [SEG * (j + 1) for j in range(q // SEG)] + [q])
    aux = -1 if getattr(M, "CKPT_AT_LCP", False) else int(P[q])
    return diskfmt.point_name(nm[q], aux).hex(), aux, [nm[SEG * (j + 1)].hex() for j in range(q // SEG)]


def run_job(tick=None):
    """poll the job to its verdict (tick(): work between polls, e.g. decode rounds) → (verdict, info, error, wall s)"""
    t0 = time.perf_counter()
    while True:
        if tick is not None:
            tick()
        v, info, err = E.disk_poll()
        if v != 1:
            return v, info, err, time.perf_counter() - t0
        if tick is None:
            time.sleep(0.002)


def rounds_ms(slots, n, tick_job=False):
    """n decode rounds over slots → their ms (each round synced); tick_job: a disk job polled between them"""
    ms, verdict = [], None
    for _ in range(n):
        E.sync()
        t0 = time.perf_counter()
        E.spec_round(slots, True, [0] * len(slots))
        E.sync()
        ms.append(1e3 * (time.perf_counter() - t0))
        if tick_job and verdict is None:
            v, info, err = E.disk_poll()
            if v != 1:
                verdict = (v, info, err)
    return sorted(ms), verdict


def med(x):
    return x[len(x) // 2] if x else float("nan")


def drop_pages(d):
    """this rank's prefix files out of the page cache (clean pages: a cold read, as after a restart)"""
    for r, _, fs in os.walk(d):
        for f in fs:
            fd = os.open(os.path.join(r, f), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def arms(AL):
    """--arms: the buffers' sizes against save / restore time and decode beside a save"""
    P, q = text(L, 1), (L - 1) // AL * AL
    fill_to(0, P, q)
    check(E.ckpt_save(0, 0), f"checkpoint of slot 0 at {q:,}")
    gen(0, P, q, a.gen)
    base, _ = rounds_ms([0], a.rounds)
    h_src = E.disk_hash(0, 0, q)
    say(f"decode round c1 median {med(base):.2f} ms (no disk job)")
    hx, aux, segs = names(P, q)
    for arm in a.arms.split(","):
        buf, piece = (int(x) for x in arm.split(":"))
        for k, v in (("BUF_MIB", buf), ("PIECE_MIB", piece)):
            os.environ[ext.nm.env(f"PREFIX_TEST_{k}")] = str(v)
        ok_, why_, _, _, fx = E.disk_init(root, vkey.hex(), 0.0, SEG)
        E.disk_save(0, 0, q, hx, aux, segs)
        during, vr = rounds_ms([0], a.rounds, True)
        v, info, err = vr if vr is not None else run_job()[:3]
        sv_s, nb = info.get("seconds", 0), info.get("bytes", 0)
        out = []
        for how in ("warm", "cold"):
            if how == "cold":
                drop_pages(f"{root}/r{a.rank}")
            E.reset(2)
            E.disk_load(2, q, hx, aux, P[:q], q // SEG)
            v2, info2, err2, _ = run_job()
            h = E.disk_hash(2, -1, q)
            out.append((how, v2, info2.get("seconds", 0), h[:2] == h_src[:2], err2))
        E.reset(2)
        E.disk_forget([hx])
        good = ok_ and v == 2 and all(o[1] == 2 and o[3] for o in out)
        check(good, f"arm buffers {buf} MiB ({buf // max(piece, 1)} × {piece} MiB; pinned {fx * 1024:.0f} MiB): "
                    f"save {sv_s:.3f} s ({nb / 1e9:.3f} GB, {nb / 1e9 / max(sv_s, 1e-9):.2f} GB/s) · decode beside it "
                    f"{med(during):.2f} ms (max {during[-1] if during else 0:.2f}) · "
                    + " · ".join(f"restore {o[0]} {o[2]:.3f} s bytes {'=' if o[3] else '≠'}"
                                 for o in out) + f" {err or ''}{why_}")


try:
    AL = int(getattr(M, "CKPT_ALIGN", 1) or 1)
    if a.arms:
        arms(AL)
        raise SystemExit(0)  # (the model's checkpoint points: multiples of CKPT_ALIGN)
    P, q = text(L, 1), (L - 1) // AL * AL
    # 1. slot 0 cold: read to q, the checkpoint (buffer 0), the last row, greedy tokens
    t0 = time.perf_counter()
    fill_to(0, P, q)
    E.sync()
    t_pf = time.perf_counter() - t0
    check(E.ckpt_save(0, 0), f"checkpoint of slot 0 at {q:,}")
    T0 = gen(0, P, q, a.gen)
    base, _ = rounds_ms([0], a.rounds)
    say(f"prefill {q:,} rows {t_pf:.2f} s ({q / t_pf:,.0f} tok/s) · decode round c1 median {med(base):.2f} ms")
    # 2. save (decode rounds of slot 0 beside it: its rows ≥ q only)
    hx, aux, segs = names(P, q)
    E.disk_save(0, 0, q, hx, aux, segs)
    during, vr = rounds_ms([0], a.rounds, True)
    v, info, err = vr if vr is not None else run_job()[:3]
    check(v == 2, f"save {q:,} tokens: {info.get('bytes', 0) / 1e9:.3f} GB a rank, {info.get('seconds', 0):.2f} s "
                  f"({info.get('bytes', 0) / 1e9 / max(info.get('seconds', 1e-9), 1e-9):.2f} GB/s) {err}")
    say(f"decode round c1 during the save: median {med(during):.2f} ms (without {med(base):.2f})")
    # 3. a second cold read (slot 1) and the restore (slot 2): bytes against the source and the cold slot
    fill_to(1, P, q)
    E.reset(2)
    E.disk_load(2, q, hx, aux, P[:q], q // SEG)
    v, info, err, wall = run_job()
    check(v == 2, f"restore {q:,} tokens: {info.get('bytes', 0) / 1e9:.3f} GB a rank, {info.get('seconds', 0):.2f} s "
                  f"(wall {wall:.2f} s) · prefill was {t_pf:.2f} s {err}")
    h_src, h_cold, h_back = E.disk_hash(0, 0, q), E.disk_hash(1, -1, q), E.disk_hash(2, -1, q)
    check(h_back[0] == h_src[0] == h_cold[0], f"rows below {q:,}: source {h_src[0]} · cold {h_cold[0]} · restored "
                                             f"{h_back[0]} ({h_back[2] / 1e9:.3f} GB)")
    check(h_back[1] == h_src[1] == h_cold[1], f"checkpoint bytes: source {h_src[1]} · cold {h_cold[1]} · restored "
                                             f"{h_back[1]}")
    T1, T2 = gen(1, P, q, a.gen), gen(2, P, q, a.gen)
    check(T2 == T0 and T1 == T0, f"greedy tokens after the point: restored = cold = source ({len(T0)})")
    # 4. rank 1's part damaged (its point file, a byte of its rows): every rank's verdict failed, the slot empty
    if a.rank == 1 % world:
        p = f"{root}/r{a.rank}/pt/{hx}.kv"
        with open(p, "r+b") as f:
            f.seek(4096 + 5)
            x = f.read(1)
            f.seek(4096 + 5)
            f.write(bytes([x[0] ^ 1]))
    E.reset(3)
    E.disk_load(3, q, hx, aux, P[:q], q // SEG)
    v, info, err, wall = run_job()
    check(v == 3 and E.history(3) == 0 and E.kv_held(3) == 0, f"damaged part on rank {1 % world}: verdict {v} "
                                                               f"({err}) · slot history {E.history(3)}")
    E.disk_forget([hx])
    for b in range(S):
        E.reset(b)
    # 5. c=4: four slots saved and restored; three decode while the fourth is restored
    if a.c4:
        Q, pts = (a.c4_len - 1) // AL * AL, []
        for b in range(S):
            Pb = text(a.c4_len, 10 + b)
            fill_to(b, Pb, Q)
            check(E.ckpt_save(b, 4 + b), f"c4 slot {b} checkpoint")
            h = E.disk_hash(b, 4 + b, Q)
            hx_b, aux_b, segs_b = names(Pb, Q)
            E.disk_save(b, 4 + b, Q, hx_b, aux_b, segs_b)
            v, info, err, _ = run_job()
            check(v == 2, f"c4 slot {b} saved {info.get('bytes', 0) / 1e9:.3f} GB {info.get('seconds', 0):.2f} s {err}")
            pts.append((Pb, hx_b, aux_b, h))
        for b in range(S):
            E.reset(b)
        for b in (1, 2, 3):
            Pb, hx_b, aux_b, h = pts[b]
            E.disk_load(b, Q, hx_b, aux_b, Pb[:Q], Q // SEG)
            v, info, err, _ = run_job()
            hb = E.disk_hash(b, -1, Q)
            check(v == 2 and hb[0] == h[0] and hb[1] == h[1], f"c4 slot {b} restored {info.get('seconds', 0):.2f} s · "
                                                              f"bytes {'=' if hb[:2] == h[:2] else '≠'} {err}")
            gen(b, Pb, Q, 2)
        base4, _ = rounds_ms([1, 2, 3], a.rounds)
        Pb, hx_b, aux_b, h = pts[0]
        E.disk_load(0, Q, hx_b, aux_b, Pb[:Q], Q // SEG)
        during4, vr = rounds_ms([1, 2, 3], a.rounds, True)
        v, info, err = vr if vr is not None else run_job()[:3]
        hb = E.disk_hash(0, -1, Q)
        check(v == 2 and hb[:2] == h[:2], f"c4 slot 0 restored beside 3 decoding: {info.get('seconds', 0):.2f} s · bytes "
                                          f"{'=' if hb[:2] == h[:2] else '≠'} {err}")
        say(f"c4: decode rounds of 3 slots median {med(base4):.2f} ms · while slot 0 is restored {med(during4):.2f} ms "
            f"(max {during4[-1] if during4 else 0:.2f})")
        E.disk_forget([p[1] for p in pts])
except SystemExit:
    pass
finally:
    shutil.rmtree(f"{a.root}/{ext.nm.SHORT}", ignore_errors=True)  # (this test's files only)
    try:
        E.close()
    except Exception:
        pass
say(f"{'every check held' if not bad else f'{len(bad)} check(s) failed'}")
sys.exit(1 if bad else 0)
