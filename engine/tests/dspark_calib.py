#!/usr/bin/env python3
"""dspark_calib.py — DSpark round logs and the verify-length rule check (DSV4.1, TP2; through tools/tp2.sh, which
appends --rank and --head-ip):
  XX_TREE=<t> tools/tp2.sh calib python3 engine/tests/dspark_calib.py --mode log --out /work/<…>/log.jsonl \
      [--seqs 1,4] [--rounds 1=600,4=300] [--content code,prose=FILE,code0=FILE,…]
max(seqs) slots, each content in turn: the first B slots prefilled to --ctx (doc_long or the content's filler + the
request, as engine/tests/conc_prof.py), the first token and drafts, then rounds of all B sequences.
  log   draft_init with gate 0 (every draft verified). Per round and sequence (rank 0 → --out, one JSON line a round):
        the drafts' confidence logits conf[5], the drafts, a = drafts accepted (the engine's accept: P811 — the
        target's draw equals the draft), and at T > 0 per draft j (q = the draft row j at T, p = the verify row j at T,
        both softmax of fp32 logits): pd = p_j(d_j), qd = q_j(d_j), smin = Σ_v min(p_j, q_j) — what standard
        speculative sampling (spec_accept) would accept with (P(accept d_j | its prefix) = smin_j in expectation over
        d_j ~ q_j). The verify and the next drafts are separate calls here (spec_round without draft_next, then spec_draft
        of all B together): no timing.
  rule  draft_init as the server's (server/model.py draft_args over serve.toml < serve.model.toml, slots = max(seqs);
        --args JSON over it). Rounds timed (host wall of spec_round, which ends with the next drafts' wait): per B and
        content tokens a round a sequence, verified drafts a round, round ms median / mean, tokens per ms; per round
        (rank 0 → --out when given) B, k and emitted per sequence, wall.
--variants 'name=+patch,-patch;…' (both modes): each variant's rounds in turn on the same slots (two uncounted rounds
after a switch; --turns R: turns of R rounds on the same replies, one uncounted round after each switch), or with
--var-outer each variant over all contents in turn; name@s runs at T > 0 only. Rule mode also splits each variant's
round into verify / accept / commit / draft ms (spec_stats).
A sequence whose reply ended (an end token) or nears the slot's last position is reset and prefilled again with the
next seed (rounds stay B-wide). Rank 0 prints."""
import argparse
import collections
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import settings  # noqa: E402
import ext  # noqa: E402
import torch  # noqa: E402
import conc_prof  # noqa: E402  (contents: the requests as the server renders them)

SV = settings.defaults(ROOT)[0]
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("log", "rule"), required=True)
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--seqs", default="1,4")
ap.add_argument("--rounds", default="1=600,4=300", help="counted rounds by B, 'B=N,…'")
ap.add_argument("--content", default="", help="as step_prof --content (conc_prof.contents)")
ap.add_argument("--variants", default="base=", help="'name=+patch,-patch;…' (a name ending in @s: sampled contents "
                "only)")
ap.add_argument("--turns", type=int, default=0, help="the variants take turns of this many rounds on the same "
                "replies (0: each its N rounds in one go)")
ap.add_argument("--var-outer", action="store_true", help="each variant over every content and B in turn (else the "
                "variants in turn on a content's slots)")
ap.add_argument("--args", default="", help="rule: JSON over draft_args")
ap.add_argument("--out", default="")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="")
ap.add_argument("--chunk", type=int, default=SV["server"]["chunk"])
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
R0 = a.rank == 0
TRACE = os.environ.get("DSPARK_CALIB_TRACE") == "1"  # every rank: a line before and after each round (stderr)


def say(*x):
    if R0:
        print(*x, flush=True)


seqs = [int(x) for x in a.seqs.split(",")]
S = max(seqs)
NR = 1 + M.DRAFTS
CH = a.chunk
LR = max(NR * S, 64)
LIM = a.ctx + CH  # positions a slot holds
rounds_at = {int(k): int(v) for k, v in (x.split("=") for x in a.rounds.split(",") if x)}
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, LIM, CH, LR))
for f in M.INIT_CALLS:
    getattr(E, f)()
if a.mode == "log":
    dargs = M.draft_args(None)  # gate 0: every draft verified
else:
    SS = json.loads(json.dumps(SV))
    SS["server"]["slots"] = S
    dargs = M.draft_args(SS)
    dargs.update(json.loads(a.args) if a.args else {})
info = E.draft_init(M.DRAFTER, dargs)
say(f"[calib] mode {a.mode} · draft_init gate {info['gate']} rmax {info['rmax']} · slots {S} · ctx {a.ctx} (+{CH})")
d, = ext.prompts(a.prompts, ("doc_long",))
cont, dflt = conc_prof.contents(a.content, a.model, d)
import chat  # noqa: E402
EOS = set(chat.Chat(a.model).eos)
out = open(a.out, "a") if a.out and R0 else None


def sampling(lab):
    s = dict(dflt, **conc_prof.SAMPLING.get(lab, {}))
    return float(s.get("temperature", 1.0)), max(int(s.get("top_k", -1) or 0), 0), float(s.get("top_p", 1.0))


seed_n = {}


def prefill(b, code, fill, smp, draft):
    """slot b: reset, the filler (rotated by slot and restart) + the request, the first token (and drafts)"""
    n = seed_n[b] = seed_n.get(b, -1) + 1
    r = (997 * b + 7919 * n) % len(fill)
    f2 = (fill[r:] + fill[:r]) * (a.ctx // len(fill) + 2)
    ids = f2[:max(0, a.ctx - len(code))] + code
    E.reset(b)
    for c0 in range(0, len(ids), CH):
        m = min(CH, len(ids) - c0)
        if c0 + m < len(ids):
            E.fill(iface.PROMPT, ids[c0:c0 + m], list(range(c0, c0 + m)), [b], [0, m], [ids[c0 + m]])
        else:
            E.step(iface.LAST, ids[c0:c0 + m], list(range(c0, c0 + m)), [b], [0, m], False, [])
    T, tk, tp = smp
    E.spec_begin(b, T, 1000 + 101 * n + b, 0, tk, tp, 0.0, 1.0, 0.0, 0.0, draft)


def pq_stats(dl, vl, rows_d, rows_v, drafts, T):
    """per draft row pair: p(d), q(d), Σ min(p, q) at temperature T (fp32 softmax)"""
    if not rows_d:
        return [], [], []
    q = torch.softmax(dl[rows_d] / T, dim=-1)
    p = torch.softmax(vl[rows_v] / T, dim=-1)
    di = torch.tensor(drafts, device=q.device).unsqueeze(1)
    pd = p.gather(1, di).squeeze(1)
    qd = q.gather(1, di).squeeze(1)
    sm = torch.minimum(p, q).sum(-1)
    return pd.tolist(), qd.tolist(), sm.tolist()


def toggles(spec):
    o = []
    for x in [y.strip() for y in spec.split(",") if y.strip()]:
        o.append((x[1:], x[0] == "+"))
    return o


variants = []
for it in [x for x in a.variants.split(";") if x.strip()]:
    nm, _, sp = it.partition("=")
    variants.append((nm.strip(), toggles(sp)))
defaults = {p: E.patch_on(p) for _n, t in variants for p, _ in t}

order = []
if a.var_outer:  # each variant over every content and B in turn (its own prefills)
    for v in variants:
        order += [(c, B, [v]) for c in cont for B in seqs]
else:  # a content and B's prefill shared by the variants
    order = [(c, B, variants) for c in cont for B in seqs]
for (lab, code, fill), B, vlist in order:
    smp = sampling(lab)
    T = smp[0]
    vlist = [v for v in vlist if not (v[0].endswith("@s") and T == 0)]  # name@s: sampled contents only
    if not vlist:
        continue
    if True:
        sl = list(range(B))
        seed_n.clear()
        t0 = time.perf_counter()
        for b in sl:
            prefill(b, code, fill, smp, a.mode == "rule")
        if a.mode == "log":
            E.spec_draft(sl)  # all B in one draft call (draft_logits: rows b·5 + j)
        say(f"[calib] {lab or 'code'} T {T} B {B}: prefilled {B} × {a.ctx} in {time.perf_counter() - t0:.0f} s")
        N = rounds_at.get(B, 100)
        sts = {v[0]: {"emit": 0, "ver": 0, "acc": 0, "walls": [], "restarts": 0, "n": 0,
                      "ms": collections.Counter()} for v in vlist}
        TURN = a.turns if a.turns > 0 else N  # rounds a variant runs before the next takes over (the same replies)
        i = -1
        cur, left, first = -1, 0, set()
        while any(sts[v[0]]["n"] < N for v in vlist):
            if left == 0:  # the next variant's turn: its patches; its first round uncounted (drafts in hand: the last's)
                cur = (cur + 1) % len(vlist)
                if sts[vlist[cur][0]]["n"] >= N:
                    continue
                var, tg = vlist[cur]
                for p, w in defaults.items():
                    E.patch(p, w)
                for p, w in tg:
                    E.patch(p, w)
                left, skip = TURN, (1 if var in first else 2)  # (its first turn: 2 — the graphs)
                first.add(var)
            st = sts[var]
            i += 1
            pre = [(E.spec_drafts(b), E.spec_conf(b), E.spec_pos(b)) for b in sl]
            if TRACE:
                print(f"[trace] r{a.rank} i {i} {var} pos {[x[2] for x in pre]} drafts {[x[0] for x in pre]}",
                      file=sys.stderr, flush=True)
            E.spec_stats(True)
            if a.mode == "log":
                dl = E.draft_logits() if T > 0 else None
                res = E.spec_round(sl, False, [])
                ver = E.spec_verified()
                vl = E.spec_logits() if T > 0 else None
                wall = 0.0
            else:
                E.sync()
                t1 = time.perf_counter()
                res = E.spec_round(sl, True, [])
                wall = (time.perf_counter() - t1) * 1e3
                ver = E.spec_verified()
            parts = E.spec_stats(True)
            if TRACE:
                print(f"[trace] r{a.rank} i {i} done k {list(ver)} out {res}", file=sys.stderr, flush=True)
            rec = []
            rd, rv, dd = [], [], []
            off = 0
            for b in sl:
                dr, cf, pos = pre[b]
                k = ver[b]
                if T > 0 and a.mode == "log":
                    for j in range(k):
                        rd.append(b * M.DRAFTS + j), rv.append(off + j), dd.append(dr[j])
                off += k + 1
                rec.append({"b": b, "pos": pos, "conf": [round(x, 4) for x in cf], "d": dr, "k": k,
                            "a": len(res[b]) - 1})
            if rd:
                pd, qd, sm = pq_stats(dl, vl, rd, rv, dd, T)
                n = 0
                for r in rec:
                    r["pd"] = [float(f"{x:.5g}") for x in pd[n:n + r["k"]]]
                    r["qd"] = [float(f"{x:.5g}") for x in qd[n:n + r["k"]]]
                    r["smin"] = [float(f"{x:.5g}") for x in sm[n:n + r["k"]]]
                    n += r["k"]
            done = [b for b in sl if any(t in EOS for t in res[b]) or E.spec_pos(b) + 2 * NR >= LIM - 1]
            if skip:
                skip -= 1
            elif st["n"] < N:
                left -= 1
                st["n"] += 1
                st["emit"] += sum(len(x) for x in res)
                st["ver"] += sum(ver)
                st["acc"] += sum(r["a"] for r in rec)
                st["walls"].append(wall)
                for kk in ("ms_verify", "ms_accept", "ms_commit", "ms_draft"):
                    st["ms"][kk] += parts.get(kk, 0.0)
                if out:
                    out.write(json.dumps({"c": lab or "code", "T": T, "B": B, "v": var, "i": i, "wall": round(wall, 3),
                                          "s": rec, "end": done, "parts": {k: round(v, 3) for k, v in parts.items()
                                                                           if k.startswith("ms_")}}) + "\n")
                    out.flush()
            else:
                left = 0
            for b in done:
                st["restarts"] += 1
                prefill(b, code, fill, smp, a.mode == "rule")
            if a.mode == "log":
                E.spec_draft(sl)
        for var, _tg in vlist:
            st = sts[var]
            w = st["walls"]
            n = max(1, st["n"])
            line = (f"[{a.mode}] {lab or 'code'} T {T} B {B} {var}: {st['n']} rounds · tokens/round/seq "
                    f"{st['emit'] / (n * B):.3f} · drafts verified/round/seq {st['ver'] / (n * B):.2f} · "
                    f"accepted/verified {st['acc'] / max(1, st['ver']):.3f} · restarts {st['restarts']}")
            if a.mode == "rule":
                line += (f" · round ms median {statistics.median(w):.2f} mean {statistics.mean(w):.2f} (verify "
                         f"{st['ms']['ms_verify'] / n:.2f} · accept {st['ms']['ms_accept'] / n:.2f} · commit "
                         f"{st['ms']['ms_commit'] / n:.2f} · draft {st['ms']['ms_draft'] / n:.2f}) · tokens/ms "
                         f"{st['emit'] / sum(w):.4f} ({st['emit'] / sum(w) * 1e3:.1f} tok/s all {B})")
            say(line)
if out:
    out.close()
E.close()
