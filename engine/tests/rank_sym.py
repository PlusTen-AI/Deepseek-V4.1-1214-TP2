#!/usr/bin/env python3
"""rank_sym.py — do both TP2 ranks hold the same bits where each computes the same thing? (12-30: a served request's
first round verified 4 rows on rank 0 and 5 on rank 1 — the round's length comes from the drafter's confidences on each
rank, model/spec_len.h — and the step's collectives hung.) One load; run through tools/tp2.sh (it appends --rank
--head-ip); every rank prints its own lines ([sym] r<rank> …: rank 1's are in its log on the head,
<work>/results/runs/tp2-<name>-<time>/), compared afterwards line by line.
Served shape: 8 slots, the served drafter rule (draft_init as server/model.py draft_args: P805 with the round-cost
table). Prompts: the 12-30 warm request rendered as the server renders it (thinking on, the default effort), and 24
short texts (golden doc_long rotated, 40 … 63 rows). Each in slot 0 after a reset: one LAST step, spec_begin (T 1,
seed k, drafts at once), then per rank: the LAST logit row's hash, the head input row (hidden_hash), the drafter's
source row (main_hidden of the last prompt row), the slot's rings + records (slot_hash), the five drafts, their
confidences as hex bits, and the verify length the served rule gives them (spec_len.h replayed in Python with the
binding's table — each rank on its own numbers). No round is run (a length that differs would hang it)."""
import argparse
import hashlib
import math
import os
import struct
import sys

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
SLOTS, CTX = 8, 16384


def say(m):
    print(f"[sym] r{a.rank} {m}", flush=True)


def h(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


prompts = []
try:  # the warm request of ttft-r2-before-e, rendered as the server does (server/chat_model.py)
    import chat_model
    chat = chat_model.Chat(a.model, True)
    rd = chat.render([{"role": "user", "content": "Explain how an LRU cache works and when it is the right choice, in a "
                                                  "short paragraph for a new programmer."}])
    prompts.append(("warm", list(chat.encode_chat(rd))))
except Exception as e:  # noqa: BLE001
    say(f"chat render failed: {e!r}")
doc = ext.doc_tokens(a.prompts)
for i in range(24):
    r = (613 * (i + 1)) % len(doc)
    prompts.append((f"d{i}", (doc[r:] + doc[:r])[:40 + i]))
table = ext.rank_table(a.model, a.rank, 2, "sym")
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, table, a.rank, a.head_ip, a.port, SLOTS, CTX, 8192, 64, draft=True, pool=True))
S = {"decode": {"verify": "cost", "gate": 0.0, "copy_rows": 64, "copy": True, "copy_shared": True},
     "server": {"slots": SLOTS}}
da = M.draft_args(S)
E.draft_init(M.DRAFTER, da)
n = E.kv_pool_init(6.0, 4.0, True)
W = da["rmax"] + 1
tab = da["round_cost"]
say(f"pool {n} chunks · draft_args gate {da['gate']} rmax {da['rmax']} · {len(prompts)} prompts")


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def length(conf, drafts, cap):
    """spec_len.h's P805 joint rule for one sequence (B 1), float32 like the host code"""
    f = lambda x: struct.unpack("f", struct.pack("f", x))[0]  # noqa: E731
    nn = min(drafts, cap - 1)
    ms = tab[:W]
    R, E_ = 1, 1.0
    best, p, k, bm = f(E_ / ms[R]), 1.0, 0, 0
    while R < W - 1 and k < nn and k < len(conf):
        g = f(p * f(sig(conf[k])))
        if not (f(f(E_ + g) / ms[R + 1]) > best):
            break
        p, k, R, E_ = g, k + 1, R + 1, f(E_ + g)
        best, bm = f(E_ / ms[R]), k
    return bm


for k, (name, P) in enumerate(prompts):
    E.reset(0)
    L = len(P)
    lg = E.step(iface.LAST, P, list(range(L)), [0], [0, L], False, [])
    hid = E.hidden_hash([0])
    mh = h(E.main_hidden(L - 1, 1))
    tok = E.spec_begin(0, 1.0, 1000 + k, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
    dr = list(E.spec_drafts(0))
    cf = list(E.spec_conf(0))
    say(f"{name} L {L} · logits {h(lg[0])} · hidden {hid} · main_hidden {mh} · slot {E.slot_hash(0)} · first {tok} · "
        f"drafts {dr} · conf {' '.join(struct.pack('>f', x).hex() for x in cf)} · length@cap31 {length(cf, len(dr), 31)}")
say("done")
E.close()
