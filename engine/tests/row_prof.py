#!/usr/bin/env python3
"""row_prof.py — a verify step's cost a row, by stage, next to the routed experts' byte floor (TP=2; through
tools/tp2.sh, which appends --rank / --head-ip):
  DSV41_TREE=<t> tools/tp2.sh rowprof python3 engine/tests/row_prof.py --ctx 8192 --widths 1,2,3,4,5,6 --vseqs 1,4 \
      [--ab '+p;-q'] --prompts /work/ref/pc-prompts.json
B sequences prefilled to --ctx (slot b: its own rotation of doc_long, as group_prof's --vseqs), then for each B, each
width n (rows a sequence) and each patch set (the defaults first):
  wall     --steps verify steps (kind VERIFY, every slot rewound before each: group_prof's vstep), the graph path
  staged   the same with every stage synchronized (sync mode 2): ms a step by stage name
  experts  2 steps with the binding's expert-count probe (eager): distinct local experts a layer and their bytes (this
           rank's halves) → the routed experts' byte floor = bytes ÷ 237 GB/s (the router's 0.66 ms not in it)
then per B the slope over the widths (least squares, ms a step row: B4's width step adds 4 rows) of wall, every stage
and the floor. Rank 0 prints."""
import argparse
import collections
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
import settings  # noqa: E402
import torch  # noqa: E402

GBS = 237e9
SV = settings.defaults(ROOT)[0]["server"]
ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--widths", default="1,2,3,4,5,6")
ap.add_argument("--vseqs", default="1,4")
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--ab", default="", help="patch sets after the defaults, ';'-separated ('+p,-q;+r')")
ap.add_argument("--no-experts", action="store_true")
ap.add_argument("--key", default="doc_long", help="the prompts file's token list for the context and the rows")
ap.add_argument("--rows-text", default="", help="more row contents, 'name=FILE,…': the file's text through the "
                "checkpoint's tokenizer.json as the verify rows (slot b from token 61 b) after the same context")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="")
ap.add_argument("--chunk", type=int, default=SV["chunk"])
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


def sets(spec):
    out = []
    for s in [x for x in spec.split(";") if x.strip()]:
        out.append([(t.lstrip("+-"), not t.startswith("-")) for t in (x.strip() for x in s.split(",")) if t])
    return out


def label(s):
    return ",".join(("+" if on else "-") + n for n, on in s) or "defaults"


VR = [int(x) for x in a.widths.split(",") if x]
VBS = [int(x) for x in a.vseqs.split(",") if x]
VB, NV, CH, STEPS = max(VBS), max(VR), a.chunk, a.steps
AB = [[]] + sets(a.ab)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, VB, a.ctx + 2 * STEPS + 8 + NV, CH, NV * VB,
                    draft=False))
ext.after_init(E, M, draft=False)
if not a.no_experts and not hasattr(E, "expert_count"):
    raise SystemExit("this binding has no expert_count")
base, = ext.prompts(a.prompts, (a.key,))
p = a.ctx - 1
VS = []
for b in range(VB):  # slot b: doc_long rotated by 997 b (group_prof's --vseqs), prefilled to p
    rb = base[(997 * b) % len(base):] + base[:(997 * b) % len(base)]
    ib = (rb * ((p + NV) // len(rb) + 1))[:p + NV]
    E.reset(b)
    for c0 in range(0, p, CH):
        c1 = min(p, c0 + CH)
        E.fill(iface.PROMPT, ib[c0:c1], list(range(c0, c1)), [b], [0, c1 - c0], [])
    VS.append(ib[p:])
torch.cuda.synchronize()
CONT = [("doc", VS)]
for spec in [x for x in a.rows_text.split(",") if x]:
    from tokenizers import Tokenizer
    nm, path = spec.split("=", 1)
    with open(path, encoding="utf-8") as f:
        tk = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json")).encode(f.read(), add_special_tokens=False).ids
    if len(tk) < 61 * VB + NV:
        raise SystemExit(f"--rows-text {nm}: {len(tk)} tokens, fewer than {61 * VB + NV}")
    CONT.append((nm, [tk[61 * b:61 * b + NV] for b in range(VB)]))
    say(f"[row] content {nm}: {len(tk)} tokens from {path}")


def vstep(nb, nv, k):
    for _ in range(k):
        for b in range(nb):
            E.set_history(b, p)
        E.step(iface.VERIFY, [t for v in VS[:nb] for t in v[:nv]], [q for _ in range(nb) for q in range(p, p + nv)],
               list(range(nb)), [b * nv for b in range(nb + 1)], True, [])


def switch(s):
    was = [(n, E.patch_on(n)) for n, _ in s]
    for n, on in s:
        E.patch(n, on)
    return was


def restore(was):
    for n, on in was:
        E.patch(n, on)


res = collections.defaultdict(dict)  # (content, set, nb) → nv → (wall, {stage: ms}, floor ms, experts a layer, GB)
for ci, (cn, rows_c) in enumerate(CONT):
    VS = rows_c
    for si, s in enumerate(AB):
        for nb in VBS:
            for nv in VR:
                was = switch(s)
                vstep(nb, nv, 2)
                E.sync()
                t = time.time()
                vstep(nb, nv, STEPS)
                E.sync()
                wall = 1e3 * (time.time() - t) / STEPS
                E.sync_mode(2)
                E.prof()
                vstep(nb, nv, STEPS)
                E.sync()
                rows = E.prof()
                E.sync_mode(0)
                g = collections.OrderedDict()
                for name, line, ms, cnt in sorted(rows, key=lambda x: x[1]):
                    g[name] = g.get(name, 0.0) + ms / STEPS
                fl = ex = gb = 0.0
                if not a.no_experts:
                    E.expert_count(True)
                    vstep(nb, nv, 2)
                    c, n = E.expert_take()
                    by = E.expert_bytes()
                    E.expert_count(False)
                    u = [x for x in c if x > 0]
                    ex, gb = sum(u) / max(1, len(u)), sum(by) / 1e9
                    fl = 1e3 * sum(by) / GBS
                restore(was)
                res[(ci, si, nb)][nv] = (wall, g, fl, ex, gb)
                say(f"[row] {cn} {label(s)} B{nb} w{nv} ({nb * nv} rows): wall {wall:.2f} ms · staged "
                    f"{sum(g.values()):.2f} · moe {g.get('moe', 0):.2f} · moe.comb {g.get('moe.comb', 0):.3f} · "
                    f"experts a layer {ex:.1f} · {gb:.3f} GB → floor {fl:.2f} ms "
                    f"({g.get('moe', 0) / fl if fl else 0:.2f}×)")
                say("  stages: " + " · ".join(f"{k} {v:.3f}" for k, v in g.items()))


def slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0


for (ci, si, nb), d in res.items():
    ws = sorted(d)
    if len(ws) < 2:
        continue
    xs = [w * nb for w in ws]  # rows of the step
    names_ = list(dict.fromkeys(k for w in ws for k in d[w][1]))
    say(f"[row slope] {CONT[ci][0]} {label(AB[si])} B{nb} widths {ws[0]}…{ws[-1]} (ms a step row, least squares): wall "
        f"{slope(xs, [d[w][0] for w in ws]):.3f} · floor {slope(xs, [d[w][2] for w in ws]):.3f} · experts a layer "
        f"{slope(xs, [d[w][3] for w in ws]):.2f} · staged sum {slope(xs, [sum(d[w][1].values()) for w in ws]):.3f}")
    say("  stages: " + " · ".join(f"{k} {slope(xs, [d[w][1].get(k, 0.0) for w in ws]):+.3f}" for k in names_))
    say("  first → last: wall " + " → ".join(f"{d[w][0]:.2f}" for w in ws) + " · moe " +
        " → ".join(f"{d[w][1].get('moe', 0):.2f}" for w in ws) + " · floor " + " → ".join(f"{d[w][2]:.2f}" for w in ws))
E.close()
