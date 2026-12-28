#!/usr/bin/env python3
"""lp_check.py — the optional iface calls logit_bias / tok_lp / tok_lp_out on a loaded engine, one run (TP2, or the
ring; docs/iface.md §1.2, kernels/lp/tok_lp.h, tests/bind/lp_bind.h):
  (a) none asked: patch_check's stages long, c1, c2, dec (its sizes, prompts and calls) — the greedy tokens against
      the golden record's dec_tokens (golden/golden.json; world 1: golden-tp1.json when there), the stages' sha256
      reported beside them (a golden record older than a default change differs there, not in the tokens)
  (b) tok_lp(0, 20) before a fresh prompt: the first token's record (spec_begin from the fill's row) against fp64
      log_softmax of the fill's logits row on this rank — the full row, one rank: lp, the top 20 ids (ties to the lower
      id) and log-probabilities; greedy rounds, a copy round (P168: the next tokens of slot 1's own greedy stream) and a
      run() draw: every emitted token has a record, rank 1, its lp = its row's top-1, Σ exp(top) ≤ 1
  (c) logit_bias: −100 on the greedy stream's most frequent token → it never comes; +100 on a token x: the fill row is
      the unbiased one + 100 at x and the same bits elsewhere, every token x (greedy rounds beside slot 1 without fields
      — its tokens its unbiased stream's, its records rank 1 — a run() draw, sampled rounds at temp 1); cleared: the
      greedy stream again
  XX_TREE=<t> tools/tp2.sh lp python3 engine/tests/lp_check.py --model /models --table <table> --prompts <prompts.json>
Rank 0 prints one line a check and writes <out>/<label>.json; exit 1 when one fails."""
import argparse
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server"))
import iface  # noqa: E402
import names  # noqa: E402
import ext  # noqa: E402

WORLD, LINKS = ext.run_world()
TABLE = "/work/cache/table.tsv"
ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29691)
ap.add_argument("--label", default="lp")
ap.add_argument("--out", default="/work/results/lp-check")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default=TABLE)
ap.add_argument("--prompts", default="")
ap.add_argument("--golden", default="", help="the golden record (default: golden/golden.json, world 1 golden-tp1.json)")
ap.add_argument("--rounds", type=int, default=6)
a = ap.parse_args()
if not a.head_ip and WORLD > 1:
    raise SystemExit(f"[lp] no --head-ip and no {names.env('HEAD_IP')}")
if WORLD != 2 and a.table == TABLE:
    a.table = ext.rank_table(a.model, a.rank, WORLD, "lp")
import torch  # noqa: E402

a.prompts = ext.ref_path(a.prompts)
R0 = a.rank == 0
res = {"checks": {}, "world": WORLD}
bad = []


def say(*x):
    if R0:
        print(*x, flush=True)


def check(name, ok, info=""):
    res["checks"][name] = {"ok": bool(ok), "info": info}
    if not ok:
        bad.append(name)
    say(f"[lp] {'ok  ' if ok else 'FAIL'} {name}" + (f" · {info}" if info else ""))


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-run{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
import model as M  # noqa: E402

# patch_check's sizes (SHAPE) and init
S = {"slots": 2, "ctx": 8192, "logit_rows": 64, "long": 6000,
     "long_rows": [0, 1, 2046, 2047, 2048, 2049, 4095, 4096, 4097, 5000, 5998, 5999],
     "c1_rows": [0, 511, 512, 2047, 2048, 3071, 3072, 4095], "c2": 1000, "c2_rows": [0, 1, 63, 64, 500, 997, 998, 999]}
LONG = S["long"]
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S["slots"], S["ctx"], LONG, S["logit_rows"],
                    draft=True, pool=False, world=WORLD, links=LINKS))
ext.after_init(E, M, draft=True)
for c in ("logit_bias", "tok_lp", "tok_lp_out"):
    if not hasattr(E, c):
        raise SystemExit(f"[lp] the binding has no {c}")
d, t = ext.prompts(a.prompts, ("doc_long", "en_tools"))
T0, T1 = (d * (LONG // len(d) + 2))[:LONG + 6], (t * (8000 // len(t) + 2))[:8000]


def sha(x):
    x = x.detach().cpu().contiguous()
    return hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


# ---- (a) none asked: patch_check's long, c1, c2, dec -----------------------------------------------------------------
E.reset(0)
st = {"long": E.step(iface.LAST, T0[:LONG], list(range(LONG)), [0], [0, LONG], False, S["long_rows"]).cpu()}
E.reset(1)
st["c1"] = E.step(iface.LAST, T1[:4096], list(range(4096)), [1], [0, 4096], False, S["c1_rows"]).cpu()
n = S["c2"]
st["c2"] = E.step(iface.LAST, T1[4096:4096 + n], list(range(4096, 4096 + n)), [1], [0, n], False, S["c2_rows"]).cpu()
p = 4096 + n
tok = int(st["c2"][-1].argmax())
toks, dl = [tok], []
for i in range(16):
    if i < 12:
        lg = E.step(iface.DECODE, [tok], [p], [1], [0, 1], False, []).cpu()
        dl.append(lg)
        tok = int(lg[0].argmax())
    else:
        tok = E.run(iface.DECODE, [tok], [p], [1], [0, 1], [0.0], [0], [1.0], [0.0], [1], [p + 1], [1.0], [0.0], [0.0])[0]
    toks.append(tok)
    p += 1
st["dec"] = torch.cat(dl)
gpath = a.golden or next((g for g in (["golden/golden-tp1.json"] if WORLD == 1 else []) + ["golden/golden.json"]
                          if os.path.exists(g)), "")
G = json.load(open(gpath))["stages"] if gpath else {}
gt = G.get("dec_tokens", {}).get("values")
check("a: greedy tokens = golden", gt is not None and toks == gt, f"{gpath or 'no golden'} · {toks[:6]}…")
res["stages_sha"] = {k: (sha(v) == G.get(k, {}).get("sha256")) for k, v in st.items()}
say(f"[lp] (a) stages' sha256 = golden: {res['stages_sha']} (info: a golden older than a default change differs here)")

# ---- (b) tok_lp ---------------------------------------------------------------------------------------------------
Q = T1[:256]
NQ = len(Q)


def fill(slot, bias=None, top=None):
    """a fresh prompt Q in slot (its fields set first, as the server at placement) → the fill's logits row (cpu)"""
    E.reset(slot)
    if top is not None:
        E.tok_lp(slot, top)
    if bias is not None:
        E.logit_bias(slot, bias[0], bias[1])
    return E.step(iface.LAST, Q, list(range(NQ)), [slot], [0, NQ], False, []).cpu()[0]


def begin(slot, temp=0.0, seed=7):
    return E.spec_begin(slot, temp, seed, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)


def recs(slot):
    lp, rank, ids, lps = E.tok_lp_out(slot)
    return list(lp), list(rank), list(ids), list(lps)


def recs_ok(name, out, r, top):
    """every emitted token: a record, rank 1, lp = its row's top-1 (greedy), Σ exp(top) ≤ 1, the top in order"""
    lp, rank, ids, lps = r
    errs = []
    if len(lp) != len(out):
        errs.append(f"{len(lp)} records for {len(out)} tokens")
    for j in range(min(len(lp), len(out))):
        I, L = ids[j * top:(j + 1) * top], lps[j * top:(j + 1) * top]
        if rank[j] != 1 or I[0] != out[j] or abs(lp[j] - L[0]) > 1e-9:
            errs.append(f"token {j} {out[j]}: rank {rank[j]}, top {I[:2]}, lp {lp[j]:.6g} vs {L[0]:.6g}")
        if sum(math.exp(x) for x in L) > 1 + 1e-9 or any(L[k] < L[k + 1] for k in range(top - 1)):
            errs.append(f"token {j}: Σ exp(top) {sum(math.exp(x) for x in L):.9f} or unordered")
    check(name, not errs, "; ".join(errs[:3]) or f"{len(out)} tokens")
    return not errs


# slot 1: the unbiased greedy stream of Q without fields (the reference stream: plain rounds)
fill(1)
ref = [begin(1)]
for _ in range(a.rounds + 4):  # (longer than slot 0's rounds + its copy round: every compare inside it)
    ref += E.spec_round([1], True, [])[0]
# slot 0: tok_lp 20
row = fill(0, top=20)
t0 = begin(0)
lp, rank, ids, lps = recs(0)
want = torch.log_softmax(row.double(), -1)
v, o = torch.sort(want, descending=True, stable=True)  # (ties: the lower id first)
dl = abs(lp[0] - float(want[t0])) if lp else float("inf")
dt = max(abs(x - float(y)) for x, y in zip(lps[:20], v[:20])) if lps else float("inf")
check("b: first token = fp64 log_softmax of the full row (TP parts merged)",
      len(lp) == 1 and t0 == ref[0] == int(o[0]) and rank[0] == 1 and ids[:20] == o[:20].tolist() and dl < 1e-5 and dt < 1e-5,
      f"token {t0} (ref {ref[0]}) · |Δlp| {dl:.2e} · |Δtop| {dt:.2e} · top ids equal {ids[:20] == o[:20].tolist()}")
g = [t0]
ok = True
for i in range(a.rounds):
    out = E.spec_round([0], True, [])[0]
    ok &= recs_ok(f"b: round {i} records", out, recs(0), 20)
    g += out
check("b: greedy stream with tok_lp = without", g == ref[:len(g)], f"{len(g)} tokens")
if E.patch_on("copy_draft"):  # a copy round of slot 1's next tokens (accepted while they are the greedy draws)
    nc = min(5, getattr(M, "VERIFY_ROWS", 21) - 1)
    cp = ref[len(g):len(g) + nc]
    out = E.spec_copy(0, cp, 0, -1, True)
    recs_ok(f"b: copy round records ({len(out)} emitted of {len(cp)} copied)", out, recs(0), 20)
    g += out
    check("b: copy round tokens = the stream", g[:len(ref)] == ref[:len(g)],  # (the stream's length at most)
          f"{out} vs {ref[len(g) - len(out):len(g)]}")
h = E.history(0)
x1 = E.run(iface.DECODE, [g[-1]], [h], [0], [0, 1], [0.0], [0], [1.0], [0.0], [1], [h + 1], [1.0], [0.0], [0.0])
recs_ok("b: run() draw record", x1, recs(0), 20)
E.tok_lp(0, -1)

# ---- (c) logit_bias -------------------------------------------------------------------------------------------------
cnt = {}
for x in ref:
    cnt[x] = cnt.get(x, 0) + 1
f = max(cnt, key=lambda k: (cnt[k], -ref.index(k)))
fill(0, bias=([f], [-100.0]))
s = [begin(0)]
while len(s) < len(ref):
    s += E.spec_round([0], True, [])[0]
check("c: −100 token never comes", f not in s, f"token {f} ({cnt[f]}× in the stream) · first diff at "
      f"{next((i for i, (u, w) in enumerate(zip(s, ref)) if u != w), -1)}")
xb = 5000 if 5000 not in ref else 5001
r1 = fill(1, top=5)  # slot 1 first: unbiased, its records on
b1 = begin(1)
r0 = fill(0, bias=([xb], [100.0]))
b0 = begin(0)
same = torch.equal(torch.cat([r0[:xb], r0[xb + 1:]]).view(torch.int32), torch.cat([r1[:xb], r1[xb + 1:]]).view(torch.int32))
plus = r0[xb].item() == (r1[xb] + torch.tensor(100.0)).item()
check("c: +100 row = unbiased row + 100 at x, same bits elsewhere", same and plus,
      f"x {xb}: {r1[xb].item():.4f} → {r0[xb].item():.4f}, others bitwise {same}")
s0, s1 = [b0], [b1]
for i in range(a.rounds):
    o0, o1 = E.spec_round([0, 1], True, [])
    recs_ok(f"c: round {i}: slot 1 records beside a biased slot", o1, recs(1), 5)
    check(f"c: round {i}: slot 0 no records", recs(0)[0] == [], "")
    s0 += o0
    s1 += o1
check("c: +100 → every token x (greedy rounds)", set(s0) == {xb}, f"{len(s0)} tokens · {sorted(set(s0))[:4]}")
check("c: the unbiased slot beside it = its own stream", s1 == ref[:len(s1)], f"{len(s1)} tokens")
h = E.history(0)
x2 = E.run(iface.DECODE, [s0[-1]], [h], [0], [0, 1], [0.0], [0], [1.0], [0.0], [1], [h + 1], [1.0], [0.0], [0.0])
check("c: +100 → x (run())", x2 == [xb], f"{x2}")
fill(0, bias=([xb], [100.0]))
s2 = [begin(0, 1.0, 11)]
for _ in range(3):
    s2 += E.spec_round([0], True, [])[0]
check("c: +100 → every token x (sampled, temp 1)", set(s2) == {xb}, f"{len(s2)} tokens · {sorted(set(s2))[:4]}")
E.logit_bias(0, [], [])
E.tok_lp(1, -1)
fill(0)
s3 = [begin(0)]
while len(s3) < len(ref):
    s3 += E.spec_round([0], True, [])[0]
check("c: cleared → the greedy stream again", s3[:len(ref)] == ref[:len(s3)], f"{len(s3)} tokens")
E.close()

if R0:
    os.makedirs(a.out, exist_ok=True)
    res["bad"] = bad
    with open(os.path.join(a.out, f"{a.label}.json"), "w") as fo:
        json.dump(res, fo, indent=1)
    say(f"[lp] {'ALL PASS' if not bad else f'{len(bad)} FAILED: {bad}'}")
sys.exit(1 if bad else 0)
