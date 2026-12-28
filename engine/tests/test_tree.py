#!/usr/bin/env python3
"""test_tree.py — P813 spec_tree's rounds on one GPU (core/spec Spec::round with side candidates; the host half —
layout, side candidates, walk, the exact law by enumeration, the size rule — is tests/test_tree.cpp): a stand-in target
and drafter (hash-seeded logits of each prefix: no weights, any engine's export builds it — tests/bind/tree.cpp), whole
replies of speculative rounds against plain decoding:
  python3 engine/tests/test_tree.py [--build] [--n N]
  1. greedy: tree rounds (side candidates: 2 a node, a child under each) == plain greedy decoding, token for token,
     B 2 × 80 tokens; side rows kept in some rounds; every tree_verify row's path / position / anc bits as the rule
  2. P811 coupled (Spec::gumbel): tree rounds == plain decoding's Gumbel draws (T 0.8; T 0.7 top_k 8 top_p 0.9)
  1b. walk rows (the spine cut short, the drafts after it as side rows — P813 kw): still plain greedy
  3. sampled law: the first two tokens of a reply by tree rounds (drawn drafts — standard speculative sampling on the
     spine — then the side walk, every other call with one walk row; and greedy drafts at T 1) against the target's exact law of them (χ² over N replies,
     p > 1e-4); the same counts against the law at 1.15 × T must fail (the test's power)
  4. no side candidates: the tree-capable target's rounds == the chain target's (sampled, drawn drafts), bitwise
--build: compile only."""
import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--n", type=int, default=4000, help="calls of 4 replies for each law case")
ap.add_argument("--no-time", action="store_true", help="(no timing parts here; accepted as tools/common_check.sh passes it to every unit test)")
a = ap.parse_args()
SRC = ["src/core/spec.cc", "src/core/step.cc", "src/core/stage.cc", "src/kernels/sample/sample.cu",
       "src/kernels/sample/penalty.cu", "src/kernels/misc/misc.cu", "src/model/patches.cc"]
LM = ext.load("tree", SRC, log="/tmp/build-tree.log", ldflags=["-lcuda"])
if a.build:
    print("[tree] built")
    sys.exit(0)
bad = 0


def say(ok, what):
    global bad
    bad += not ok
    print(f"[tree] {'ok  ' if ok else 'FAIL'} {what}")


def law_row(x, T, tk, tp):  # the truncated target distribution of a logit row (core: kernels/sample's rule, in fp64)
    x = x.double()
    if T <= 0:
        p = torch.zeros_like(x)
        p[int(torch.argmax(x))] = 1
        return p
    w = torch.exp((x - x.max()) / T)
    order = sorted(range(len(x)), key=lambda v: (-float(x[v]), v))
    keep = order[:tk] if 0 < tk < len(x) else order
    Wk = sum(float(w[v]) for v in keep)
    out, acc = [], 0.0
    for v in keep:
        if acc >= tp * Wk and tp < 1:
            break
        out.append(v)
        acc += float(w[v])
    p = torch.zeros_like(x)
    for v in out:
        p[v] = w[v]
    return p / p.sum()


def chi2_p(obs, exp):  # χ² (cells with expected ≥ 5, the rest merged) → upper-tail p (Wilson–Hilferty)
    o2, e2, ro, re = [], [], 0.0, 0.0
    for o, e in zip(obs, exp):
        if e >= 5:
            o2.append(o), e2.append(e)
        else:
            ro += o
            re += e
    if re > 0:
        o2.append(ro), e2.append(re)
    x = sum((o - e) ** 2 / e for o, e in zip(o2, e2))
    k = max(1, len(o2) - 1)
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return x, k, 0.5 * math.erfc(z / math.sqrt(2))


WORLD = 4242
# ---- 1. greedy ------------------------------------------------------------------------------------------------------
V = 64
tok, stt = LM.tree_run(V, 2, 80, 0.0, 0, 1.0, 1, True, False, False, 2, 1.5, 4, WORLD, False, 0)
ok = True
for b in range(2):
    h, want = [b % V, 3], []
    for _ in range(80):
        t = int(torch.argmax(LM.tree_logits(h, V, WORLD)))
        want.append(t), h.append(t)
    ok &= tok[b].tolist() == want
s = stt.tolist()
say(ok and s[4] == 1 and s[2] > 0, f"greedy: tree rounds == plain greedy (B 2 × 80 tokens; {s[0]} rounds, side rows "
    f"{s[1]}, kept {s[2]}, tree sequence-rounds {s[3]}; rows / positions / anc as the rule: {bool(s[4])})")

# ---- 1b. walk rows (P813 kw): the spine cut 2 drafts short, those 2 as walk rows — still plain greedy -----------
tok, stt = LM.tree_run(V, 2, 80, 0.0, 0, 1.0, 1, True, False, False, 2, 1.5, 4, WORLD, False, 2)
ok = True
for b in range(2):
    h, want = [b % V, 3], []
    for _ in range(80):
        t = int(torch.argmax(LM.tree_logits(h, V, WORLD)))
        want.append(t), h.append(t)
    ok &= tok[b].tolist() == want
s = stt.tolist()
say(ok and s[4] == 1 and s[2] > 0, f"greedy with walk rows (spine − 2, those 2 as side rows): == plain greedy ({s[0]} "
    f"rounds, side rows {s[1]}, kept {s[2]})")

# ---- 2. P811 coupled --------------------------------------------------------------------------------------------------
okg, msg = True, []
for T, tk, tp in ((0.8, 0, 1.0), (0.7, 8, 0.9)):
    tok, stt = LM.tree_run(V, 2, 60, T, tk, tp, 5, True, True, False, 2, 1.5, 4, WORLD, False, 0)
    for b in range(2):
        okg &= tok[b].tolist() == LM.gumbel_plain(V, b, 60, T, tk, tp, 5, WORLD).tolist()
    okg &= stt[4].item() == 1
    msg.append(f"T {T} top_k {tk} top_p {tp}: side kept {stt[2].item()} of {stt[1].item()}")
say(okg, "P811 coupled tree rounds == plain decoding's Gumbel draws, token for token (" + "; ".join(msg) + ")")

# ---- 3. sampled law ---------------------------------------------------------------------------------------------------
V2 = 12
ctx = [1, 3]
for T, tk, tp, prob in ((1.0, 0, 1.0, True), (0.7, 6, 0.9, True), (1.0, 0, 1.0, False)):
    cnt = torch.zeros(V2, V2, dtype=torch.float64)
    side_kept = side_rows = 0
    rows_ok = True
    for i in range(a.n):
        tok, stt = LM.tree_run(V2, 4, 2, T, tk, tp, 1000 + i, True, False, prob, 2, 1.0, 3, WORLD, True, 1 if i % 2 else 0)
        for b in range(4):
            cnt[tok[b, 0], tok[b, 1]] += 1
        side_rows += stt[1].item()
        side_kept += stt[2].item()
        rows_ok &= stt[4].item() == 1
    N = cnt.sum().item()

    def law(Tl):
        p1 = law_row(LM.tree_logits(ctx, V2, WORLD), Tl, tk, tp)
        L = torch.zeros(V2, V2, dtype=torch.float64)
        for t1 in range(V2):
            if p1[t1] > 0:
                L[t1] = p1[t1] * law_row(LM.tree_logits(ctx + [t1], V2, WORLD), Tl, tk, tp)
        return L

    x, k, p = chi2_p(cnt.flatten().tolist(), (law(T) * N).flatten().tolist())
    xc, kc, pc = chi2_p(cnt.flatten().tolist(), (law(T * 1.15) * N).flatten().tolist())
    say(p > 1e-4 and pc < 1e-4 and rows_ok and side_kept > 0,
        f"law T {T} top_k {tk} top_p {tp} {'drawn' if prob else 'greedy'} drafts: {int(N)} replies, side rows kept "
        f"{side_kept} of {side_rows}; χ² {x:.1f} / {k} cells p {p:.3g} (vs 1.15 T: χ² {xc:.1f} p {pc:.2g})")

# ---- 4. no side candidates: the chain round's tokens --------------------------------------------------------------
t0, _ = LM.tree_run(V, 3, 50, 1.0, 0, 1.0, 9, False, False, True, 0, 1.0, 4, WORLD, False, 0)
t1, s1 = LM.tree_run(V, 3, 50, 1.0, 0, 1.0, 9, True, False, True, 0, 1.0, 4, WORLD, False, 0)
say(torch.equal(t0, t1) and s1[3].item() == 0, "no side candidates: tree-capable target's rounds == the chain round's "
    "(B 3 × 50 tokens, T 1, drawn drafts), bitwise")

print(f"[tree] {'all passed' if not bad else f'FAILED: {bad}'}")
sys.exit(1 if bad else 0)
