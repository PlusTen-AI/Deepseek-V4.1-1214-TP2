#!/usr/bin/env python3
"""ckpt_inside_check.py — server.checkpoint_inside / checkpoint_last on TP2 (the binding's fill_ckpt and ckpt_save_at),
bitwise against the split steps they replace. One load; run through tools/tp2.sh (it appends --rank --head-ip):
  DSV41_TREE=<t> tools/tp2.sh ckin env DSV41_ENGRAM_L1=… DSV41_ENGRAM_L14=… python3 engine/tests/ckpt_inside_check.py
Four slots start from one state (slot 0 reads [0, 256), its checkpoint shared into slots 1 … 3: every ring row and
record byte the same, so whole-state hashes compare), then read the same 8,192-token text to 8,190 (the server's
cold-prompt cut: the planned point 7,168 = len − 1,024, the prompt-end point len − 2):
  split    slot 0: fill [256, 7168), ckpt_save, fill [7168, 8190) — what the server ran before
  inside   slot 1: fill_ckpt [256, 8190) at 7,168 (the replay's two triangles in one step)
  open     slot 2: a marked fill (fill_more) [256, 4352), then fill_ckpt [4352, 8190) at 7,168 (the server's piece after
           a marked fill: the C4 lane's shape)
  no replay  slot 3: the same pair with prompt_lp_next before each step (every row of every layer: a request with
           prompt log-probabilities) — split, then (reset, shared again) inside
Checked bitwise: the point fill_ckpt answers (7,168); the slot's state after the read (slot_hash: 40 window rings, the
drafter's 3, the 3 open-group record pages) = split's; the checkpoint at 7,168 restored = split's checkpoint restored
(every byte ckpt_save copies); the LAST step [8190, 8192)'s logits and the greedy first token + first drafts
(spec_begin) = split's; restored at 7,168 and read on: the same logits and drafts. ckpt_save_at: a LAST step [7168,
8192) then the state at 8,190 — restored there, the last 2 rows' logits and drafts = split's. last_ckpt (slot 2, shared
at 256 again): one LAST step [256, 8192) that saves 7,168 inside it, then ckpt_save_at 8,190 — what the server runs for
a last piece holding the planned point (instead of fill_ckpt up to 8,190 and the 2-row LAST step): the point answered,
the step's logits (bitwise), the slot's state after it = fill [256, 7168) + LAST [7168, 8192)'s (split's 2-row LAST
leaves rows outside every later window that differ: printed, not compared), first token and drafts; the
checkpoint at 8,190 restored = save_at's after a LAST [7168, 8192) (every byte), read on: logits and drafts; the one at 7,168 restored = split's
(every byte), read on: logits and drafts. Prints each fill's ms (synchronized) for the record. Exit 0 = every check
passed."""
import argparse
import hashlib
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
ap.add_argument("--prompts", default="golden/prompts.json:doc_long", help="FILE:KEY (ext.doc_tokens)")
a = ap.parse_args()
R0 = a.rank == 0
X, D, C1, L = 256, 7168, 8190, 8192
O = X + 4096  # (the open path's marked fill ends here: D − O ≥ fill_more_rows)
fails = []


def say(m):
    if R0:
        print(m, flush=True)


def check(ok, what):
    say(f"[ck] {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


P = ext.doc_tokens(a.prompts)[:L + 1]
if len(P) < L + 1:
    raise SystemExit(f"{a.prompts}: {len(P)} tokens (want {L + 1})")
table = ext.rank_table(a.model, a.rank, 2, "ckin")
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, table, a.rank, a.head_ip, a.port, 4, 16384, 8192, 64, draft=True, pool=True))
ext.after_init(E, M, draft=True)
n = E.kv_pool_init(6.0, 4.0, True)
if not E.ckpt_on():
    raise SystemExit("P146 prefix_ckpt off")
E.ckpt_init(12)
RM = E.fill_more_rows()
say(f"[ck] pool {n} chunks · fill_more_rows {RM} · patches pf_replay {E.patch_on('pf_replay')} pf_open "
    f"{E.patch_on('pf_open')} pf_lanes {E.patch_on('pf_lanes')} pf_tail_ab {E.patch_on('pf_tail_ab')}")
if RM <= 0 or D - O < RM:
    raise SystemExit(f"fill_more_rows {RM}: the open path needs 0 < R ≤ {D - O}")
BX, BA0, BA1, BB0, BC0, BD0, BE0, BS, BL0, BL1 = range(10)
ms = {}


def timed(key, f):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = f()
    torch.cuda.synchronize()
    ms[key] = (time.perf_counter() - t0) * 1e3
    return out


def fill(sl, p0, p1):
    E.fill(iface.PROMPT, P[p0:p1], list(range(p0, p1)), [sl], [0, p1 - p0], [P[p1]])


def fill_ckpt(sl, p0, p1, at, k):
    return E.fill_ckpt(iface.PROMPT, P[p0:p1], list(range(p0, p1)), [sl], [0, p1 - p0], [P[p1]], at, k)


def lg_hash(t):
    lg = t[0].float().cpu()
    return hashlib.sha256(lg.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def last(sl, p0, p1):
    return lg_hash(E.step(iface.LAST, P[p0:p1], list(range(p0, p1)), [sl], [0, p1 - p0], False, []))


def first(sl):
    tok = E.spec_begin(sl, 0.0, 7, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
    return tok, list(E.spec_drafts(sl))


# one starting state for every slot
for s in range(4):
    E.reset(s)
fill(0, 0, X)
check(E.ckpt_save(0, BX), f"ckpt_save at {X}")
for s in (1, 2, 3):
    q = E.ckpt_share(s, BX)
    check(q == X, f"slot {s} shares the checkpoint at {X} ({q})")

# split (slot 0): what the server ran before
timed("split fill 1", lambda: fill(0, X, D))
check(E.ckpt_save(0, BA0), f"split: ckpt_save at {D}")
timed("split fill 2", lambda: fill(0, D, C1))
hA = E.slot_hash(0)
check(E.ckpt_save(0, BA1), f"split: ckpt_save at {C1}")
lgA = last(0, C1, L)
hL = E.slot_hash(0)  # (the state after the LAST step, before the first drafts write past the prompt)
fA = first(0)
say(f"[ck] split: state {hA} · LAST logits {lgA} · first token / drafts {fA}")

# inside (slot 1)
q = timed("inside fill_ckpt", lambda: fill_ckpt(1, X, C1, D, BB0))
check(q == D, f"inside: fill_ckpt answers {q} (want {D})")
check(E.slot_hash(1) == hA, "inside: the slot's state after the read = split's")
check(timed("inside LAST 2 rows", lambda: last(1, C1, L)) == lgA, "inside: LAST logits = split's")
check(first(1) == fA, "inside: first token and drafts = split's")

# open (slot 2): a marked fill, then fill_ckpt from its end
E.fill_more(RM)
timed("open marked fill", lambda: fill(2, X, O))
q = timed("open fill_ckpt", lambda: fill_ckpt(2, O, C1, D, BC0))
check(q == D, f"open: fill_ckpt answers {q} (want {D})")
check(E.slot_hash(2) == hA, "open: the slot's state after the read = split's")
check(last(2, C1, L) == lgA, "open: LAST logits = split's")
check(first(2) == fA, "open: first token and drafts = split's")

# the checkpoints at D: every byte ckpt_save copies (restored, then hashed)
q = E.ckpt_restore(0, BA0)
h0 = E.slot_hash(0)
check(q == D, f"split checkpoint restored at {q}")
for s, k, what in ((1, BB0, "inside"), (2, BC0, "open")):
    q = E.ckpt_restore(s, k)
    check(q == D and E.slot_hash(s) == h0, f"{what}: its checkpoint at {q} restored = split's checkpoint (every byte)")
# read on from the inside checkpoint: the cold read's logits and drafts
fill(1, D, C1)
check(last(1, C1, L) == lgA and first(1) == fA, "inside: restored at 7,168 and read on — LAST logits, drafts = split's")

# ckpt_save_at (slot 0, at D after the restore): a LAST step past C1, the state at C1 saved after it
check(timed("last step past q", lambda: last(0, D, L)) == lgA, "save_at: LAST [7168, 8192) logits = split's")
check(E.ckpt_save_at(0, BS, C1), f"save_at: ckpt_save_at {C1} after it")
q = E.ckpt_restore(0, BS)
check(q == C1, f"save_at: restored at {q}")
check(last(0, C1, L) == lgA and first(0) == fA, "save_at: restored at 8,190 — LAST logits, drafts = split's")
check(not E.ckpt_save_at(0, BS, C1 - 130), "save_at: a point 130 rows back is refused (rings keep 64 beyond)")

# no replay (slot 3): prompt_lp_next before each step — split, then (reset, shared again) inside
E.prompt_lp_next()
fill(3, X, D)
check(E.ckpt_save(3, BD0), f"no replay split: ckpt_save at {D}")
E.prompt_lp_next()
fill(3, D, C1)
hD = E.slot_hash(3)
q = E.ckpt_restore(3, BD0)
hD0 = E.slot_hash(3)
E.reset(3)
q2 = E.ckpt_share(3, BX)
check(q == D and q2 == X, f"no replay: restored {q}, shared again {q2}")
E.prompt_lp_next()
q = fill_ckpt(3, X, C1, D, BE0)
check(q == D, f"no replay inside: fill_ckpt answers {q}")
check(E.slot_hash(3) == hD, "no replay inside: the slot's state after the read = split's")
q = E.ckpt_restore(3, BE0)
check(q == D and E.slot_hash(3) == hD0, "no replay inside: its checkpoint restored = split's (every byte)")

# last_ckpt (slot 2, shared at X again): one LAST step [X, L) saving D inside it, then ckpt_save_at C1
E.reset(2)
q = E.ckpt_share(2, BX)
check(q == X, f"last_ckpt: slot 2 shares the checkpoint at {X} again ({q})")
q = timed("last_ckpt", lambda: E.last_ckpt(iface.LAST, P[X:L], list(range(X, L)), [2], [0, L - X], D, BL0))
check(q == D, f"last_ckpt: answers {q} (want {D})")
check(lg_hash(E.spec_logits()) == lgA, "last_ckpt: the step's logits = split's LAST logits (bitwise)")
hM = E.slot_hash(2)  # (vs a LAST step [7168, 8192) from the split checkpoint below: the shipped checkpoint_last form —
# split's 2-row LAST leaves its rings' rows of positions past every later window as other steps wrote them, e.g. layer
# 39's 8,062 / 8,063, which a step whose layer 39 starts at 8,064 does not write: not compared with split's)
say(f"[ck] last_ckpt: state {hM} · split after its 2-row LAST {hL} (rows outside every later window may differ)")
E.reset(3)
q = E.ckpt_share(3, BX)
fill(3, X, D)
check(q == X and last(3, D, L) == lgA and E.slot_hash(3) == hM,
      "last_ckpt: the slot's state after the step = fill [256, 7168) + LAST [7168, 8192)'s (the split form it stands for)")
check(E.ckpt_save_at(2, BL1, C1), f"last_ckpt: ckpt_save_at {C1} after it")
check(first(2) == fA, "last_ckpt: first token and drafts = split's")
# (the reference: save_at's form again on slot 0 — restored at 7,168, LAST [7168, 8192), ckpt_save_at 8,190, restored)
q = E.ckpt_restore(0, BA0)
check(q == D and last(0, D, L) == lgA and E.ckpt_save_at(0, BS, C1), f"save_at again: restored at {q}, LAST, saved")
q = E.ckpt_restore(0, BS)
hS = E.slot_hash(0)
q2 = E.ckpt_restore(2, BL1)
check(q == C1 and q2 == C1 and E.slot_hash(2) == hS,
      f"last_ckpt: its checkpoint at {q2} restored = save_at's checkpoint at {q} (every byte)")
check(last(2, C1, L) == lgA and first(2) == fA, "last_ckpt: restored at 8,190 — LAST logits, drafts = split's")
q = E.ckpt_restore(2, BL0)
check(q == D and E.slot_hash(2) == h0, f"last_ckpt: its checkpoint at {q} restored = split's checkpoint (every byte)")
fill(2, D, C1)
check(last(2, C1, L) == lgA and first(2) == fA, "last_ckpt: restored at 7,168 and read on — LAST logits, drafts = split's")

say("[ck] ms (synchronized): " + " · ".join(f"{k} {v:.0f}" for k, v in ms.items()))
E.close()
say(f"[ck] {'ALL CHECKS PASSED' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
