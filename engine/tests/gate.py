#!/usr/bin/env python3
"""gate.py — the correctness gate (skeleton): the engine (TP=2, both ranks) against the reference forward
(tools/ref/<model>_ref.py dumps — MODEL: written from the official serving code; the drafter's round too when the model
drafts), layer by layer. Run through tools/tp2.sh (it appends --rank and --head-ip):
  XX_TREE=<t> tools/tp2.sh gate python3 engine/tests/gate.py [--ref /work/results/ref] [--names a,b]
Both ranks make the same calls; the rank that finds the dumps compares and writes <ref>/gate-<name>.txt (the other
needs only <ref>/prompts.json). Per prompt:
  A. one prefill step over the whole prompt: per-layer taps (MODEL: layer_lines — residual, attention / FFN outputs,
     the model's own pieces) and the final hidden at the dump's positions; logits there (top-1 agreement, KL, max |Δ|)
     and the prompt's next-token NLL, engine and reference side by side
  C. a DSpark round from the end of the prompt (spec_begin at T 0: the first token = the engine's argmax at the last
     row): the drafts, their logits, confidences and main_hidden against the reference's round (dsv41_ref.py --drafter)
  B. the same prompt through the caches: chunks of 1000, the rest less 32 as one chunk, then 32 decode steps — logits
     of the last 32 against the reference and against step A (batch invariance: bitwise; prefill vs decode may differ
     in the last bits when the engine's prefill rule allows it — then judged against the reference's noise floor)
  D. greedy draft rounds from the prompt's end against plain greedy decoding (the same 33 tokens), draft acceptance
  R. P4600 pf_replay (bounded replay): the prompt as one step with the patch on against off (every row of every layer) —
     the last row's logits and the hidden rows that both compute (bitwise), every layer's window ring after it (bitwise)
     — then the ring rows against the reference's L<i>.win (the last prompt; FP8 values dequantised by the reference)
The dumps (tools/ref/dsv41_ref.py): prompt_ids, sel (its pick(n, 64) — the same rule here), L<i>.{engram, attn, ffn}
(the stream [k, 4, 5120] after that sublayer's post), L<i>.pre_attn / pre_ffn [k, 4], L<i>.topk (index sources),
hidden, logits [k, 129280]; with --drafter main_hidden, draft.ids / logits / conf (C). C and D need the drafter (init
cfg.draft): skipped without it."""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")]
import model as M  # noqa: E402
import names  # noqa: E402
import ext  # noqa: E402
import iface  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/work/results/ref")
ap.add_argument("--names", default="code,reason,tools,long")  # tools/ref/prompts.py names (dsv41_ref.py dumps)
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--max-rows", type=int, default=4608)
ap.add_argument("--exact-p", action="store_true", help="diagnostics: attention P exact (XX_EXACT_P=1), not bf16")
ap.add_argument("--tag", default="", help="suffix of the summary files")
ap.add_argument("--save", action="store_true", help="diagnostics: step A's taps and logits → <ref>/eng-<name>.safetensors")
a = ap.parse_args()
if a.exact_p:
    os.environ[names.env("EXACT_P")] = "1"
LAYERS = 40  # decoder layers (config.json); the dump keys: tools/ref/dsv41_ref.py docstring
ENGRAM = (1, 14)
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)


def pick(n, k):
    """tools/ref/dsv41_ref.py pick: up to k positions spread over [0, n) and the last 32 (the dump's sel)"""
    last = list(range(max(0, n - 32), n))
    spread = [round(i * (n - 1) / max(1, k - len(last) - 1)) for i in range(max(0, k - len(last)))] if n > 32 else []
    return sorted(set(spread + last))


def layer_lines(taps, D, sel, T_):
    """Per-layer comparison lines of step A: taps = E.taps() ({stage: uint8 [layers][n][bytes]}, model.cc
    tap_names: engram / attn / ffn the stream [n][4][5120] bf16, pre_attn / pre_ffn [n][4] fp32, topk [n][512] int32,
    hidden [1][n][5120] bf16), D = the reference dump. → (lines, hidden at sel)."""
    n = len(sel)

    def view(st, li, dt, shape):
        return taps[st][li].view(dt).view(n, *shape)
    lines = []
    for li in range(LAYERS):
        f = []
        if li in ENGRAM and f"L{li}.engram" in D:
            f.append(f"engram {rel(view('engram', li, torch.bfloat16, (4, 5120)), D[f'L{li}.engram']):.2e}")
        for st in ("attn", "ffn"):
            k = f"L{li}.{st}"
            if k in D:
                e_, d_ = view(st, li, torch.bfloat16, (4, 5120)).float(), D[k].float()
                rr = (e_ - d_).flatten(1).norm(dim=1) / d_.flatten(1).norm(dim=1).clamp_min(1e-30)
                w = int(rr.argmax())
                f.append(f"{st} {rel(e_, d_):.2e} (rows median {rr.median().item():.1e}, worst {rr[w].item():.1e} at "
                         f"{sel[w]})")
        for st in ("pre_attn", "pre_ffn"):
            k = f"L{li}.{st}"
            if k in D:
                f.append(f"{st} max |Δ| {(view(st, li, torch.float32, (4,)) - D[k].float()).abs().max().item():.2e}")
        if li in INDEX_SOURCES and f"L{li}.topk" in D:
            # model.py's ids are into cat(the prefill's window kv of T rows, the compressed rows): offset T (−1 kept)
            e, r = view("topk", li, torch.int32, (512,)), D[f"L{li}.topk"]
            r = torch.where(r >= 0, r - T_, -1)
            f.append(f"topk overlap {overlap(e, r):.4f} · same sets {sets_equal(e, r):.3f}")
        lines.append(f"L{li:02d}: " + " · ".join(f))
    hid = taps["hidden"][0].view(torch.bfloat16).view(n, 5120) if "hidden" in taps else None
    return lines, hid


t0 = time.time()
prompts = json.load(open(os.path.join(a.ref, "prompts.json")))
have = {n: os.path.exists(os.path.join(a.ref, f"{n}.safetensors")) for n in a.names.split(",")}
CMP = any(have.values())  # this rank compares


def say(*x):
    if CMP or a.rank == 0:
        print(*x, flush=True)


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
say(f"[gate] rank {a.rank} · engine built · {time.time() - t0:.0f} s · compares: {CMP}")
# steps A and R run a prompt as one step: the context and the step's rows from the longest named prompt (+ B's 32
# decode steps and D's rounds)
# — a prompt longer than the engine's step (8192 rows: a prefill chunk is one call) runs as chunks of CH rows in A, D and
# R (the engine's chunked prefill: the same per-token meaning; R: P4600's triangle a chunk, exact across chunks)
TMAX = max(len(prompts[n]) for n in a.names.split(","))
CH = min(8192, max(a.max_rows, TMAX))
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 2, max(8192, TMAX + 256), CH, 512))
ext.after_init(E, M)  # MODEL: server/model.py INIT_CALLS, the drafter's draft_init
DRAFTER = bool(M.DRAFTS) and E.info(False)["drafts"] > 0  # (the binding made the DSpark drafter)
say(f"[gate] loaded · {time.time() - t0:.0f} s")
if os.environ.get(names.env("GATE_SYNC")) == "1":  # diagnostics: every stage synchronized, a failing kernel named
    E.sync_mode(1)


def prefill(ids, sel=None):
    """the prompt in steps of ≤ CH rows (one step when it fits). sel (positions): taps and logits there (the taps'
    rows of each chunk joined in position order) → (logits at sel, or the last row's; taps or None)"""
    T, out, tp, lg = len(ids), [], None, None
    for c0 in range(0, T, CH):
        n = min(CH, T - c0)
        rows = [p - c0 for p in sel if c0 <= p < c0 + n] if sel is not None else []
        if sel is not None:
            E.set_taps(rows)
        lg = E.step(iface.LAST, ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n], False, rows)
        if rows:
            out.append(lg.clone())
            t_ = {k: v.clone() for k, v in E.taps().items()}
            tp = t_ if tp is None else {k: torch.cat([tp[k], t_[k]], 1) for k in tp}
    if sel is not None:
        E.set_taps([])
    return (torch.cat(out) if sel is not None else lg), tp


def rel(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm().clamp_min(1e-30)).item()


def logit_stats(lg, ref):
    lp, lq = torch.log_softmax(ref.float(), -1), torch.log_softmax(lg.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top = (lg.argmax(-1) == ref.argmax(-1)).float()
    return top.mean().item(), kl.mean().item(), kl.max().item(), (lg - ref).abs().max().item()


def nll_stats(lg, ref, nxt):
    lp, lq = torch.log_softmax(ref.float(), -1), torch.log_softmax(lg.float(), -1)
    t = torch.tensor(nxt, device=lg.device)[:, None]
    conf = lp.max(-1).values.exp() >= 0.5
    agree = (lg.argmax(-1) == ref.argmax(-1))[conf].float()
    return (-lq.gather(1, t).mean().item(), -lp.gather(1, t).mean().item(),
            agree.mean().item() if conf.any() else float("nan"), int(conf.sum()))


def overlap(x, y):
    """mean over rows of |x ∩ y| / |y| (index lists, −1 = none)"""
    x, y = x.long(), y.long()
    n = x.shape[0]
    off = torch.arange(n, device=x.device)[:, None] << 32
    xv, yv = x >= 0, y >= 0
    hit = torch.isin((x + off)[xv], (y + off)[yv])
    per = torch.zeros(n, device=x.device).index_add_(0, xv.nonzero()[:, 0], hit.float())
    return (per / yv.sum(1).clamp_min(1)).mean().item()


def sets_equal(x, y):
    """rows whose sorted id sets are equal (−1 = none: the narrower side padded with −1 — model.py's top-k is
    min(512, the compressed rows) wide, the engine's 512)"""
    w = max(x.shape[-1], y.shape[-1])
    x, y = (F.pad(v.long(), (0, w - v.shape[-1]), value=-1) for v in (x, y))
    return (x.sort(-1).values == y.sort(-1).values).all(-1).float().mean().item()


for name in a.names.split(","):
    ids = prompts[name]
    T = len(ids)
    sel = pick(T, 64)
    D = load_file(os.path.join(a.ref, f"{name}.safetensors"), device="cuda") if have[name] else None
    if D is not None:
        assert D["prompt_ids"].tolist() == ids and D["sel"].tolist() == sel, f"{name}: dump ids / positions differ"
    lines = []
    # ---- A: one step
    E.reset(0)
    t = time.time()
    # --save: every row tapped (T ≤ 8192; a probe reruns a layer on the engine's own input), the compares at sel
    tsel = list(range(T)) if a.save and T <= min(CH, 512) else sel  # (512: init's logit rows)
    lgA, taps = prefill(ids, tsel)
    torch.cuda.synchronize()
    if tsel is not sel:
        full, ix = taps, torch.tensor([tsel.index(p) for p in sel], device=lgA.device)
        taps = {k: v.index_select(1, ix) for k, v in full.items()}
        lgA_full, lgA = lgA, lgA.index_select(0, ix)
    dt = time.time() - t
    say(f"[gate] {name}: A {T} tokens in {-(-T // CH)} step(s) · {dt:.2f} s")
    if D is not None:
        lines.append(f"{name}: {T} tokens · prefill step {dt:.2f} s")
        ll, hid = layer_lines(taps, D, sel, T)
        if a.save:
            from safetensors.torch import save_file
            sv = {"logits": (lgA_full if tsel is not sel else lgA).float().cpu(), "sel": torch.tensor(tsel)}
            for st, x in (full if tsel is not sel else taps).items():
                sv[f"tap.{st}"] = x.cpu()
            save_file(sv, os.path.join(a.ref, f"eng-{name}{a.tag}.safetensors"))
        lines += ll
        if hid is not None and "hidden" in D:
            lines.append(f"hidden: rel {rel(hid, D['hidden']):.2e}")
        top1, kl, klmax, dmax = logit_stats(lgA, D["logits"])
        lines.append(f"logits at {len(sel)} positions: top-1 agree {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e} · "
                     f"max |Δ| {dmax:.3f}")
        k = [i for i, p in enumerate(sel) if p + 1 < T]
        ne, nr, ca, nc = nll_stats(lgA[k], D["logits"][k], [ids[sel[i] + 1] for i in k])
        lines.append(f"prompt next-token NLL at {len(k)} positions: engine {ne:.3f} · reference {nr:.3f} · "
                     f"top-1 agree where the reference is sure {ca:.3f} ({nc} positions)")
    del taps
    # ---- C: a DSpark round from the end of the prompt (step A ran every row: the drafter's rings hold the prompt's last
    # 128 rows) — at temperature 0 (P811's draw is the argmax): the first token = the engine's argmax at T − 1, then
    # the 5 drafts at anchor T against the reference's round (dsv41_ref.py --drafter: draft.ids / logits / conf,
    # main_hidden of the last 128 rows)
    bonus = int(lgA[-1].argmax())
    if DRAFTER:
        t = time.time()
        # (the last step's logit row of T − 1: sel's rows in the last chunk)
        lrow = sum(1 for p in tsel if p >= (T - 1) // CH * CH) - 1  # (tsel: the rows step A returned)
        first = E.spec_begin(0, 0.0, 1, lrow, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
        dr, cf = E.spec_drafts(0), E.spec_conf(0)
        dl = E.draft_logits()
        dtc = time.time() - t
        say(f"[gate] {name}: C first {first} (argmax {bonus}) drafts {dr} · {dtc * 1e3:.1f} ms")
        if D is not None and "draft.ids" in D:
            rid = D["draft.ids"].tolist()
            n = 0
            while n < min(len(dr), len(rid) - 1) and dr[n] == rid[n + 1]:
                n += 1
            top1, kl, klmax, dmax = logit_stats(dl, D["draft.logits"])
            cr = (torch.tensor(cf, device="cuda") - D["draft.conf"]).abs().max().item()
            k = min(T, 128, T - (T - 1) // CH * CH)     # main_hidden rows of the last step (the last chunk)
            mh = rel(E.main_hidden(T - k - (T - 1) // CH * CH, k), D["main_hidden"][-k:])
            lines.append(f"DSpark round at anchor {T}: first engine {first} / ref {rid[0]} · drafts {dr} vs ref {rid[1:]} "
                         f"(first {n} equal) · draft logits top-1 {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e} · "
                         f"max |Δ| {dmax:.3f} · conf max |Δ| {cr:.3g} · main_hidden rel {mh:.2e}" +
                         ("" if rid[0] == first else " · (first token differs: not comparable)"))
    # ---- B: through the caches
    E.reset(0)
    tail = min(32, T - 1)
    cut = T - tail
    pos = 0
    t = time.time()
    trace = os.environ.get(names.env("GATE_TRACE")) == "1"  # diagnostics: each B step named on every rank
    while pos < cut:
        n = min(1000, cut - pos)
        if trace:
            print(f"[gate] rank {a.rank} {name} B chunk {pos}+{n}", flush=True)
        E.step(iface.LAST, ids[pos:pos + n], list(range(pos, pos + n)), [0], [0, n], False, [])
        pos += n
    outs = []
    for p in range(cut, T):
        if trace:
            print(f"[gate] rank {a.rank} {name} B decode {p}", flush=True)
        outs.append(E.step(iface.DECODE, [ids[p]], [p], [0], [0, 1], False, [])[0])
    torch.cuda.synchronize()
    dtb = time.time() - t
    lgB = torch.stack(outs)
    idx = [sel.index(p) for p in range(cut, T)]
    same = (lgB - lgA[idx]).abs().max().item()
    bits = torch.equal(lgB.view(torch.int32), lgA[idx].view(torch.int32))
    say(f"[gate] {name}: B cached path {dtb:.1f} s · against step A max |Δ| {same:.3g} (bitwise {bits})")
    if D is not None:
        top1, kl, klmax, dmax = logit_stats(lgB, D["logits"][idx])
        lines.append(f"cached path (chunks of 1000, then {tail} single steps, {dtb:.1f} s): top-1 agree {top1:.3f} · "
                     f"KL mean {kl:.2e} max {klmax:.2e} · max |Δ| {dmax:.3f} · against step A max |Δ| {same:.3g} "
                     f"(bitwise {bits})")
    # ---- D: greedy draft rounds against plain greedy decoding from the same prompt (tokens must be identical)
    if DRAFTER:
        N = 32
        # both arms from the same caches: the prompt prefilled as in the spec arm below (B's cached path may differ from
        # it in the last bits — prefill vs decode — and a near tie then picks another token: not what D checks)
        E.reset(0)
        plain, t = [], int(prefill(ids)[0][-1].argmax())
        for i in range(N):
            plain.append(t)
            t = int(E.step(iface.DECODE, [t], [T + i], [0], [0, 1], False, [])[0].argmax())
        plain.append(t)
        E.reset(0)
        prefill(ids)
        E.spec_stats(True)
        spec = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
        rounds = 0
        while len(spec) < N + 1:
            spec += E.spec_round([0], True, [])[0]
            rounds += 1
        st = E.spec_stats(True)
        same = spec[:N + 1] == plain
        say(f"[gate] {name}: D {rounds} draft rounds → {len(spec)} tokens · identical to plain greedy {same} · accepted "
            f"{st['accepted'] / max(1, st['verified']):.3f} of verified drafts · {st['emitted'] / max(1, st['rounds']):.2f} "
            f"tokens a round")
        if D is not None:
            lines.append(f"greedy draft rounds from the prompt end: {rounds} rounds, {len(spec)} tokens, identical to plain "
                         f"greedy decoding {same} · draft acceptance {st['accepted'] / max(1, st['verified']):.3f} · "
                         f"{st['emitted'] / max(1, st['rounds']):.2f} tokens a round")
    # ---- R: P4600 bounded replay against every row of every layer (the same engine, the patch switched in-process)
    if E.patch_on("pf_replay"):
        res = {}
        for on in (False, True):
            E.patch("pf_replay", on)
            E.reset(0)
            lg = prefill(ids)[0].clone()
            torch.cuda.synchronize()
            res[on] = (lg, E.hidden_hash([T - 1 - (T - 1) // CH * CH]),  # (the last step's row of T − 1)
                       [E.cache_rows("win", li, 0, max(0, T - 128), min(T, 128)) for li in range(LAYERS)])
        E.patch("pf_replay", True)
        lbits = torch.equal(res[True][0].view(torch.int32), res[False][0].view(torch.int32))
        wbad = [li for li in range(LAYERS) if not torch.equal(res[True][2][li], res[False][2][li])]
        say(f"[gate] {name}: R replay = full: logits bitwise {lbits} · last hidden {res[True][1] == res[False][1]} · "
            f"window rings differ at layers {wbad or 'none'}")
        if D is not None:
            lines.append(f"P4600 bounded replay vs every row: last-row logits bitwise {lbits} · last hidden "
                         f"{res[True][1] == res[False][1]} · window rings (last {min(T, 128)} positions) differ at "
                         f"{wbad or 'no layer'}")
    if D is not None:
        txt = "\n".join(lines)
        print(txt, flush=True)
        open(os.path.join(a.ref, f"gate-{name}{a.tag}.txt"), "w").write(txt + "\n")
    del D
    torch.cuda.empty_cache()
E.close()
say(f"[gate] done · {time.time() - t0:.0f} s")
