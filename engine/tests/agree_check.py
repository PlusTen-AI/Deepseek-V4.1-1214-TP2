#!/usr/bin/env python3
"""agree_check.py — P816 spec_agree on TP2 (common core/spec SpecTarget::agree; model.cc target): a round's verify counts
and verified drafts are rank 0's on every rank. One load; run through tools/tp2.sh (it appends --rank --head-ip); every
rank prints its own [agree] r<rank> lines (rank 1's in its log on the head, <work>/results/runs/tp2-<name>-<time>/),
compared afterwards; the hook's own P816 warn lines name any round whose ranks' values differed.
Served shape and order: 8 slots, the served drafter rule (draft_init as server/model.py draft_args: P805 with the
round-cost table), P146 checkpoints, a request as the scheduler runs it — reset, one LAST step, the prompt-end checkpoint
(ckpt_save_at at len − 1 down to even: server.checkpoint_last), spec_begin (T 1, a seed; drafts at once), 16 rounds.
  A  P816 on, the ranks' own values: the 12-30 warm request (rendered as the server renders it) × 40 seeds and 24
     short texts (40 … 63 rows) — agree_k / agree_d count the sequence-rounds where rank 0's values replaced this rank's
     (0: the ranks agreed in every round; > 0: a natural bit difference, guarded — the warn lines say where)
  B  the ranks made to disagree: 6 of A's replies again, rank 1's first-round confidences lowered by 6 (its own
     P805 length 0): the rounds run rank 0's rows on both ranks — agree_k ≥ 1 on rank 1 — and the tokens are A's.
     Without P816 that round's steps differ between the ranks and hang.
  C  arrivals between rounds (B > 1): prompts join a running reply after their own LAST step (alone or packed) while
     the others' drafts are pending — 2 plans × 2 seeds, agree counts; and plan 0 with rank 1's joining slot skewed.
  cost: the exchange's host wall (ms_agree / rounds) on each rank.
Each reply's tokens are printed as a hash (rank 0 = rank 1 checked from the logs). Exit 0 = this rank's checks passed."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--prompts", default="", help="FILE:KEY (ext.doc_tokens; default: tools/ref's prompts.json doc_long)")
ap.add_argument("--parts", default="ABC", help="which parts run (A, B, C; B needs A's tokens)")
a = ap.parse_args()
SLOTS, CTX, ROUNDS = 8, 16384, 16
fails = []


def say(m):
    print(f"[agree] r{a.rank} {m}", flush=True)


def check(ok, what):
    say(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


prompts = []
import chat_model  # noqa: E402
chat = chat_model.Chat(a.model, True)
rd = chat.render([{"role": "user", "content": "Explain how an LRU cache works and when it is the right choice, in a short "
                                              "paragraph for a new programmer."}])
prompts.append(("warm", list(chat.encode_chat(rd))))
doc = ext.doc_tokens(a.prompts)
for i in range(24):
    r = (613 * (i + 1)) % len(doc)
    prompts.append((f"d{i}", (doc[r:] + doc[:r])[:40 + i]))
runs = [("warm", prompts[0][1], 3000 + k) for k in range(40)] + [(nm, P, 2000 + i) for i, (nm, P) in enumerate(prompts[1:])]
table = ext.rank_table(a.model, a.rank, 2, "agree")
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, table, a.rank, a.head_ip, a.port, SLOTS, CTX, 8192, 64, draft=True, pool=True))
S = {"decode": {"verify": "cost", "gate": 0.0, "copy_rows": 64, "copy": True, "copy_shared": True},
     "server": {"slots": SLOTS}}
E.draft_init(M.DRAFTER, M.draft_args(S))
n = E.kv_pool_init(6.0, 4.0, True)
E.ckpt_init(16)
say(f"pool {n} chunks · P816 {E.patch_on('spec_agree')} · {len(prompts)} prompts")


def reply(P, seed, skew=0.0):
    """slot 0 as the scheduler runs a cold request: reset, one LAST step, the prompt-end checkpoint, spec_begin (T 1),
    ROUNDS rounds (cap 400) → the emitted tokens; skew: this rank's first-round confidences raised by it (rank 1 only)"""
    E.reset(0)
    L = len(P)
    E.step(iface.LAST, P, list(range(L)), [0], [0, L], False, [])
    E.ckpt_save_at(0, 0, (L - 1) // 2 * 2)
    out = [E.spec_begin(0, 1.0, seed, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    if skew and a.rank == 1:
        E.spec_conf_set(0, [c + skew for c in E.spec_conf(0)])
    for _ in range(ROUNDS):
        out += list(E.spec_round([0], True, [400])[0])
    return out


def stats():
    s = E.spec_stats(True)
    return int(s.get("rounds", 0)), s.get("ms_agree", 0.0), int(s.get("agree_k", 0)), int(s.get("agree_d", 0))


import hashlib  # noqa: E402


def th(t):
    return hashlib.sha256(str(t).encode()).hexdigest()[:12]


E.spec_stats(True)
ref, R, MS, AK, AD = {}, 0, 0.0, 0, 0
for name, P, seed in (runs if "A" in a.parts else []):
    ref[(name, seed)] = t = reply(P, seed)
    r, ms, ak, ad = stats()
    R, MS, AK, AD = R + r, MS + ms, AK + ak, AD + ad
    say(f"A {name} seed {seed}: {len(t)} tokens {th(t)} · agree_k {ak} agree_d {ad}")
if "A" in a.parts:
    say(f"A: {len(runs)} replies, {R} rounds · agree_k {AK} agree_d {AD} (sequence-rounds rank 0's values replaced this "
        f"rank's) · exchange {1e3 * MS / max(R, 1):.1f} µs a round")
for name, P, seed in (runs[:4] + runs[40:42] if "B" in a.parts and "A" in a.parts else []):
    t = reply(P, seed, skew=-6.0)
    r, ms, ak, ad = stats()
    say(f"B {name} seed {seed}: {len(t)} tokens {th(t)}")
    check(t == ref[(name, seed)], f"B {name} seed {seed}: rank 1's first-round confidences −6 — tokens = A's")
    check((ak >= 1) if a.rank == 1 else (ak == 0),
          f"B {name} seed {seed}: agree_k {ak} (rank 1 ≥ 1: its lengths replaced; rank 0: 0) · agree_d {ad} · "
          f"{1e3 * ms / max(r, 1):.1f} µs a round")
# C: arrivals between rounds, as the server interleaves them — sequences join a running reply's rounds after their own
# LAST step (alone, or two in one packed LAST step) while the others' drafts are pending; every round with all of them
def conc(order, seed0, skew_slot=-1):
    """order: (round index, [prompt names]) — before that round, those prompts read in slots in one LAST step (several:
    packed), each spec_begin; every round then runs every active slot → {slot: tokens}"""
    act, outs, nxt = [], {}, 0
    for sl in range(SLOTS):
        E.reset(sl)
    for rnd in range(24):
        for at, names_ in order:
            if at != rnd:
                continue
            ids, pos, sls, ss = [], [], [], [0]
            for nm in names_:
                P = dict(prompts)[nm]
                ids += P
                pos += list(range(len(P)))
                sls.append(nxt)
                ss.append(len(ids))
                nxt += 1
            E.step(iface.LAST, ids, pos, sls, ss, False, [])
            for j, sl in enumerate(sls):
                outs[sl] = [E.spec_begin(sl, 1.0, seed0 + sl, j, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
                if sl == skew_slot and a.rank == 1:
                    E.spec_conf_set(sl, [x - 6.0 for x in E.spec_conf(sl)])
                act.append(sl)
        if act:
            rs = E.spec_round(act, True, [400] * len(act))
            for sl, t in zip(act, rs):
                outs[sl] += list(t)
    return outs


plans = [[(0, ["warm"]), (3, ["d3"]), (6, ["d10", "d17"]), (9, ["d5"])],
         [(0, ["d1", "d2"]), (2, ["warm"]), (5, ["d20", "d21", "d22"])]]
E.spec_stats(True)
cref = {}
for i, pl in enumerate(plans if "C" in a.parts else []):
    for sd in (4000, 5000):
        cref[(i, sd)] = o = conc(pl, sd)
        r, ms, ak, ad = stats()
        say(f"C plan {i} seed {sd}: {' '.join(f'{k}:{len(v)}:{th(v)}' for k, v in sorted(o.items()))} · {r} rounds · "
            f"agree_k {ak} agree_d {ad} · {1e3 * ms / max(r, 1):.1f} µs a round")
if "C" in a.parts:
    o = conc(plans[0], 4000, skew_slot=2)
    r, ms, ak, ad = stats()
    check(o == cref[(0, 4000)], "C plan 0 seed 4000, rank 1's slot 2 confidences −6 when it joins: the same tokens")
    check((ak >= 1) if a.rank == 1 else (ak == 0), f"C skew: agree_k {ak} · agree_d {ad}")
say(f"{'ALL PASSED' if not fails else 'FAILED: ' + '; '.join(fails)}")
E.close()
sys.exit(1 if fails else 0)
