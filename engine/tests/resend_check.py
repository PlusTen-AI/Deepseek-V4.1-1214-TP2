#!/usr/bin/env python3
"""resend_check.py — server.checkpoint_resend on TP2 (the binding's last_save / last_load): a resent prompt's logit row,
first token, drafts and next decode step bitwise = the cold read's. One load; run through tools/tp2.sh (it appends
--rank --head-ip):
  DSV41_TREE=<t> tools/tp2.sh rs env DSV41_ENGRAM_L1=… DSV41_ENGRAM_L14=… python3 engine/tests/resend_check.py
Prompts (tools/ref's prompts.json doc_long rotated per prompt): a 43 rows (odd: the ratio-2 compressors' group open at the
end), b 50 (even) — each one LAST step, as the server reads a short cold prompt —, c 4,801 (a fill [0, 4096) and the
LAST step of the rest), and d 43 + e 50 read in ONE LAST step of two sequences (server.prefill_pack). Each: the cold
read, last_save right after its LAST step, spec_begin (the served sampling: T 1, a seed; P811 draws; drafts at once),
three decode steps (the slot past its prompt), last_load → the logit row, the first token and drafts (spec_begin from
logit row 0) and the next decode step's logits = the cold read's (read again from a reset slot). Also: last_save after
a non-LAST step is refused (false), and last_load of a buffer saved over by ckpt_save answers −1. Prints the cold LAST
step's and last_load's ms (synchronized). Exit 0 = every check passed."""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--prompts", default="", help="FILE:KEY (ext.doc_tokens; default: tools/ref's prompts.json doc_long)")
a = ap.parse_args()
R0 = a.rank == 0
LENS = {"a": 43, "b": 50, "c": 4801, "d": 43, "e": 50}
SLOT = {"a": 0, "b": 1, "c": 2, "d": 0, "e": 1}
SEED = 7
fails = []
ms = {}


def say(m):
    if R0:
        print(m, flush=True)


def check(ok, what):
    say(f"[rs] {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


doc = ext.doc_tokens(a.prompts)
P = {}
for i, n in enumerate(LENS):
    r = (997 * (i + 1)) % len(doc)
    rot = doc[r:] + doc[:r]
    P[n] = (rot * (LENS[n] // len(rot) + 1))[:LENS[n]]
table = ext.rank_table(a.model, a.rank, 2, "rs")
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, table, a.rank, a.head_ip, a.port, 4, 16384, 8192, 64, draft=True, pool=True))
ext.after_init(E, M, draft=True)
n = E.kv_pool_init(6.0, 4.0, True)
if not E.ckpt_on():
    raise SystemExit("P146 prefix_ckpt off")
E.ckpt_init(8)
say(f"[rs] pool {n} chunks · prompts {LENS}")


def sync_ms(key, f):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = f()
    torch.cuda.synchronize()
    ms.setdefault(key, []).append((time.perf_counter() - t0) * 1e3)
    return out


def last(names_, c0=None):
    """one LAST step of the prompts' rows [c0 or 0, len) (each ends its prompt) → their logit rows (cpu), in order"""
    ids, pos, sl, ss = [], [], [], [0]
    for k in names_:
        s0 = c0 or 0
        ids += P[k][s0:]
        pos += list(range(s0, LENS[k]))
        sl.append(SLOT[k])
        ss.append(len(ids))
    return sync_ms("cold LAST " + "+".join(names_), lambda: E.step(iface.LAST, ids, pos, sl, ss, False, [])).cpu()


def cold(names_):
    """reset, read as the server reads a cold prompt (c: a fill of 4,096 rows first) → logit rows by name"""
    for k in names_:
        E.reset(SLOT[k])
    if names_ == ["c"]:
        E.fill(iface.PROMPT, P["c"][:4096], list(range(4096)), [SLOT["c"]], [0, 4096], [P["c"][4096]])
        return {"c": last(["c"], 4096)[0]}
    rows = last(names_)
    return {k: rows[j] for j, k in enumerate(names_)}


def begin(k, lrow):
    """spec_begin (served sampling: T 1, top_p 1; drafts at once) → (first token, drafts)"""
    t = E.spec_begin(SLOT[k], 1.0, SEED + SLOT[k], lrow, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
    return t, list(E.spec_drafts(SLOT[k]))


def decode(toks):
    """one decode step of the slots, each its token at its history → {name: logits row (cpu)}"""
    ks = list(toks)
    lg = E.step(iface.DECODE, [toks[k] for k in ks], [E.history(SLOT[k]) for k in ks], [SLOT[k] for k in ks],
                list(range(len(ks) + 1)), True, []).cpu()
    return {k: lg[i] for i, k in enumerate(ks)}


def same(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32))


buf = 0
for group in (["a"], ["b"], ["c"], ["d", "e"]):
    lg0 = cold(group)
    saved, ids = {}, {}
    for k in group:
        ids[k] = buf
        saved[k] = E.last_save(SLOT[k], buf)
        buf += 1
    f0 = {k: begin(k, j) for j, k in enumerate(group)}
    tok = {k: f0[k][0] for k in group}
    for _ in range(3):  # (the reply moves the slots past their prompts)
        rows = decode(tok)
        tok = {k: int(rows[k].argmax()) for k in group}
    got = {}
    for k in group:
        q = sync_ms("last_load", lambda: E.last_load(SLOT[k], ids[k]))
        lg1 = E.spec_logits()[0].cpu()
        got[k] = (q, lg1, begin(k, 0))
    dec1 = decode({k: got[k][2][0] for k in group})
    cold(group)  # the cold read's next decode step, again
    for j, k in enumerate(group):
        begin(k, j)
    dec0 = decode({k: f0[k][0] for k in group})
    for k in group:
        q, lg1, (t1, d1) = got[k]
        ok = [saved[k], q == LENS[k], same(lg0[k], lg1), f0[k][0] == t1, f0[k][1] == d1, same(dec0[k], dec1[k])]
        check(all(ok), f"{k} ({LENS[k]} rows{', packed with ' + '+'.join(group) if len(group) > 1 else ''}): last_save "
              f"{saved[k]} · last_load {q} · logit row {'same' if ok[2] else 'DIFFERENT'} · first token {f0[k][0]}"
              f"{'' if ok[3] else ' vs ' + str(t1)} · {len(f0[k][1])} drafts {'same' if ok[4] else 'DIFFERENT'} · next "
              f"decode-step logits {'same' if ok[5] else 'DIFFERENT'}")

# refusals: after a decode step (not a LAST one) nothing is saved; a buffer saved over is not a resend one any more
E.reset(0)
lg = cold(["a"])
t, _ = begin("a", 0)
decode({"a": t})
check(not E.last_save(0, buf), "last_save after a decode step: refused (false)")
cold(["a"])
check(E.last_save(0, buf), "last_save after the LAST step again")
check(E.ckpt_save(0, buf), "ckpt_save over that buffer")
check(E.last_load(0, buf) == -1, "last_load of a buffer saved over: −1")

for k, v in ms.items():
    say(f"[rs] ms {k}: {' '.join(f'{x:.1f}' for x in v)}")
say(f"[rs] {'ALL IDENTICAL (resend = cold read, bitwise)' if not fails else 'FAILED: ' + '; '.join(fails)}")
E.close()
sys.exit(1 if fails and R0 else 0)
