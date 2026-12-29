#!/usr/bin/env python3
"""tune.py — P900 tune: the same-bit candidates of this model's linear / format GEMM calls (the PLUS_TUNE_CALL lines of
engine/src/model/tune_table.h) measured on one GPU with random weights; rewrites that file's PLUS_TUNE rows (core/tune.h).
  python3 tools/tune.py [--log FILE]        (the dev container, from the exported tree's root; GPU 0)
Per call, family and row range, at the range's top M: the rule (no table) and every candidate. A candidate whose outputs
are not bitwise the rule's is dropped (listed). ms per call: min of 3 rounds, interleaved; decode weights cold (copies
≥ 256 MB rotated). The fastest candidate (not the rule's own pick, where the library names it) is measured again against
the rule, 5 rounds in alternating order; a row where it beat the rule by ≥ 3 % both times. Neighbouring ranges of one
pick merge.
PLUS_TUNE_CALL(name, lib, fmt, "parts", k, epi, "kinds", w12, split) — lib lin | gemm · fmt bf16 | mxfp8 | nvfp4 (lin),
fp8b | a8 | e8 (gemm; e8: one weight, the e8b kernel — dec ≤ 128 rows, pf above) · parts the weights' rows "n" or
"n1+n2…" (lin: two = a P114 pair with fp32 out, more = P671 / P670 parts; gemm: weights on one activation) · epi bf16 |
f32 | gluq (a glu weight) | relu2 (kEpiRelu2) · kinds "dec pf" · w12 (lin, bf16): none,
dec (12-bit copy for M ≤ 64, the bf16 one above: P770), only (kPack12Only), both (kPack12Both) · split 0 = the shape's.
lin nvfp4 (W4A16, one weight, kind dec): family kLinMid at 8 … 256 rows — P2924's launch shapes or none (the decode
kernel, also with its half-size chunks ≤ 64 rows / P004); w12 = the weight's decode form f0 | f1 | f2 (lin_nvfp4_muse: forms 1 / 2 run the same kNvMu kernels,
one key), + "w" when the step reads it from L2 (e.g. P350 prefetches it before its call: timed warm, one copy).
lib fitq (FITQ 2.0, kernels/fitq, kind dec): family kFitqA8 — gemm8d's A8 decode configuration (P1440 fitq_a8d: the
model's small linears) at ≤ 32 rows, picks CT + 10 · pre (column tiles a piece 8 · 4 · 2, the operand pre-pass) · fmt
the code name (fq5 …), parts the outputs (Σ of a fitq_linear_n set), k the inputs, epi bf16, w12 none (weights cold:
copies ≥ 1 GB rotated) | w (one copy, L2-resident).
--lib <name>: only that library's calls measured; the table keeps the other families' rows.
PLUS_TUNE_GEMM(mx_bc, relu2_c) (optional, once) — the model's gemm_model() arithmetic the gemm calls run with: mxfp8_a8
activations by ActMxBc (1) or ActMx (0), kEpiRelu2's clamp c (0: none) — Mistral 5's kernels/gemm/gemm.cu."""
import argparse
import math
import os
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine", "tests"))
import ext  # noqa: E402

TABLE = os.path.join(ROOT, "engine", "src", "model", "tune_table.h")
MARK = "// rows — tools/tune.py"
LIN_DEC, LIN_PF, GEMM_DEC, GEMM_PF, GEMM_E8, LIN_MID, FITQ_A8 = range(7)
NV_MU = 5  # linear.cu kNvMu: the key of NVFP4 forms 1 / 2
EPI = {"bf16": 0, "f32": 1, "gluq": 4, "relu2": 9}
GFMT = {"fp8b": 2, "a8": 3, "e8": 4}
GCAND = {(2, False): [0, 3, 9, 10, 12], (2, True): [2, 8], (3, False): [0, 1, 3, 5], (3, True): [0, 1, 3, 5]}
E8RULE = {"P1000": 10, "P1007": 40, "P1001": 50}  # gemm_path's e8b kernel → its pick (mid / seq: their own tile inside)


def e8_cands(M, split):  # core/tune.h kGemmE8 where the kernel can take the rows (its ok() decides the rest)
    return ([10] if M <= 32 else []) + ([21, 22, 23] if 17 <= M <= 128 else []) + \
        (list(range(30, 37)) if M >= 256 and split >= 2 else []) + ([40] if M >= 256 and split <= 2 else []) + \
        ([50] if M > 32 else [])
MARGIN, ROUNDS, CONFIRM, COLD = 0.97, 3, 5, 256 << 20

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--log", default="/tmp/tune.log")
ap.add_argument("--lib", default="", help="only this library's calls (lin | gemm | fitq); the others' rows kept")
a = ap.parse_args()
logf = open(a.log, "w")


def say(s):
    print(s, flush=True)
    logf.write(s + "\n")


src = open(TABLE).read()
calls = []
for m in re.finditer(r"^PLUS_TUNE_CALL\((.*)\)\s*$", src, re.M):
    f = [x.strip().strip('"') for x in m.group(1).split(",")]
    calls.append(dict(name=f[0], lib=f[1], fmt=f[2], parts=[int(p) for p in f[3].split("+")], k=int(f[4]), epi=f[5],
                      kinds=f[6].split(), w12=f[7], split=int(f[8])))
if a.lib:
    calls = [c for c in calls if c["lib"] == a.lib]
defs = open(os.path.join(ROOT, "engine", "src", "model", "patches.def")).read()
on = {n: d == "true" for n, d in re.findall(r"^\w+_PATCH\(\d+,\s*(\w+),\s*(true|false)", defs, re.M)}
torch.manual_seed(0)
dev = torch.device("cuda")
X = {}


def xin(k):
    if k not in X:
        X[k] = torch.randn(8192, k, device=dev).bfloat16().contiguous()
    return X[k]


def same(u, v):
    return all(torch.equal(p.view(torch.uint8), q.view(torch.uint8)) for p, q in zip(u, v))


def e4m3(n, k):
    return (torch.randn(n, k) * 64).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


# ---- the libraries: make the weights, run a call, time it (fam's pick forced: -2 the rule, else the candidate) ----
FQ = None
if any(c["lib"] == "fitq" for c in calls):
    FQ = ext.load("fitqd", ["tests/bind/fitqd_k.cu"], log="/tmp/build-fitqd.log")
    FQ.init()
LM = ext.load("tune", ["src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"],
              log="/tmp/build-tune.log")
GM = None
if any(c["lib"] == "gemm" for c in calls):
    GM = ext.load("gemmlib", ["tests/bind/gemmlib_inst.cu", "src/core/weights.cc"], log="/tmp/build-gemmlib.log")
    gm = re.search(r"^PLUS_TUNE_GEMM\((.*)\)\s*$", src, re.M)
    if gm:
        mx_bc, relu2_c = [x.strip() for x in gm.group(1).split(",")]
        GM.set_mx(mx_bc not in ("0", "false"), float(relu2_c))


class NvLin:  # one NVFP4 W4A16 weight (lin_load_nvfp4 of random codes / e4m3 scales; forms 1 / 2: lin_nvfp4_muse)
    def __init__(s, c):
        s.c, s.f32, k, n = c, c["epi"] == "f32", c["k"], c["parts"][0]
        form = c["w12"]
        s.warm, form = form.endswith("w"), form.rstrip("w")
        if form not in ("f0", "f1", "f2") or len(c["parts"]) != 1:
            sys.exit(f"[tune] {c['name']}: lin nvfp4 takes one weight and w12 f0 | f1 | f2 (+ w)")
        s.mu = form != "f0"

        def one():
            codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
            sc = (torch.rand(n, k // 16) * 400 + 1).to(torch.float8_e4m3fn).view(torch.uint8)
            h = LM.load_nvfp4(codes, sc, 1 / 1500, c["split"])
            if s.mu:  # form 2: c = e4m3 / 1500 (muse's quotient), form 1: c = e4m3 · 1 / 1500
                LM.nv_muse(h, 1500.0 if form == "f2" else 1 / 1500, form == "f2")
            return h
        s.hs = [one()]
        s.split = LM.info(s.hs[0])[2]
        ng = 1 if s.warm else max(1, min(64, COLD // (n * k * 9 // 16) + 1))
        s.groups = [s.hs] + [[one()] for _ in range(ng - 1)]

    def cands(s, M):  # picks at M: 0 / 1 the decode kernel (1: half chunks, ≤ 64 rows), P2924's 10 · mul + q; the rule's
        cs = LM.mid_cands(s.hs[0], M, s.f32)
        rp = next((10 * c[8] + c[3] for c in cs if c[7]), 0)
        return [0] + ([1] if M <= 64 else []) + [10 * c[8] + c[3] for c in cs], rp

    def rule(s, fam, M):
        return s.cands(M)[1]

    def run(s, fam, v, M):
        LM.force(fam, v)
        return LM.run(s.hs, xin(s.c["k"]), M, s.f32)

    def ms(s, fam, v, M, it):
        LM.force(fam, v)
        return LM.bench(s.groups, xin(s.c["k"]), M, s.f32, it)


class Lin:
    def __init__(s, c, pf):
        s.c, s.f32, k = c, c["epi"] == "f32", c["k"]
        mode = {"none": 0, "dec": 0 if pf else 1, "only": 2, "both": 1}[c["w12"]]
        mx = c["fmt"] == "mxfp8"

        def one(n):
            if mx:
                return LM.make(1, e4m3(n, k), torch.randint(118, 128, (n, k // 32), dtype=torch.uint8), k, c["split"], 0)
            w = (torch.randn(n, k) * 0.02).bfloat16().view(torch.uint8)
            return LM.make(0, w, torch.empty(0, dtype=torch.uint8), k, c["split"], mode)
        # prefill: equal parts on their own inputs run one by one (the engine's lin_forward_parts: P670 takes one x only)
        parts = c["parts"][:1] if pf and len(set(c["parts"])) == 1 else c["parts"]
        s.hs = [one(n) for n in parts]
        inf = LM.info(s.hs[0])
        s.split, pk = inf[2], inf[5]
        ng = 1 if pf else max(1, min(64, COLD // (sum(parts) * k * (1 if mx else 2)) + 1))
        s.groups = [s.hs] + [[one(n) for n in parts] for _ in range(ng - 1)]
        # the families' keys (core/tune.h) as the calls see them
        s.dec_fmt = -1 if mx else (3 if pk and (mode == 2 or on.get("lin_pack12")) else 0)
        # (a K split with P775 lin12_split_pf on: its cluster has the one tile — no choice)
        p098 = pk and (mode == 2 or on.get("lin12_prefill")) and (s.split == 1 or (s.f32 and not on.get("lin12_split_pf")))
        s.pf_fmt = 3 if p098 else (1 if mx else 0) if s.split == 1 and on.get("gemm_tune") else None

    def rule(s, fam, M):
        return None

    def run(s, fam, v, M):
        LM.force(fam, v)
        return LM.run(s.hs, xin(s.c["k"]), M, s.f32)

    def ms(s, fam, v, M, it):
        LM.force(fam, v)
        return LM.bench(s.groups, xin(s.c["k"]), M, s.f32, it)


class Gemm:
    def __init__(s, c, pf):
        s.c, fmt, k = c, GFMT[c["fmt"]], c["k"]
        glu = 1 if c["epi"] == "gluq" else 0
        s.hs = []
        for n in c["parts"]:
            w = e4m3(n, k)
            if fmt == 3:
                sc = [torch.randint(118, 128, (n, k // 32), dtype=torch.uint8)]
            elif fmt == 2:
                sc = [torch.rand((n + 127) // 128, k // 128) * 0.01 + 1e-3]
            else:
                sc = [torch.exp2(torch.randint(-12, -6, ((n + 127) // 128, k // 128)).float())]
            s.hs.append(GM.make(fmt, w, sc, [n], glu, 0))
        s.epis = [EPI[c["epi"]]] * len(s.hs)
        s.split = GM.info(s.hs[0])[4]

    def rule(s, fam, M):  # the rule's pick: gemm_path's "dec MT <n> …" / "prefill cfg <n> …" / e8b "P1000" …
        GM.tune_force(fam, -2)
        p = GM.path(1 if fam == GEMM_PF else 0, s.hs[0], M, s.epis[0])
        if fam == GEMM_E8:
            return E8RULE.get(p)
        return int(re.search(r"(?:MT|cfg) (\d+)", p).group(1))

    def run(s, fam, v, M):
        GM.tune_force(fam, v)
        return GM.run(1 if fam == GEMM_PF else 0, s.hs, s.epis, xin(s.c["k"]), M)

    def ms(s, fam, v, M, it):
        GM.tune_force(fam, v)
        return GM.bench(1 if fam == GEMM_PF else 0, s.hs, s.epis, xin(s.c["k"]), M, it, M <= 128 and fam != GEMM_PF)


class FitqA8:  # one FITQ linear's A8 decode calls (kernels/fitq gemm8d, P1440): picks CT + 10 · pre
    def __init__(s, c):
        import test_fitqd as TF
        s.c, k, n = c, c["k"], c["parts"][0]
        s.cv, W, _, s.unit, _ = TF.CODES[c["fmt"]]
        if len(c["parts"]) != 1 or c["kinds"] != ["dec"]:
            sys.exit(f"[tune] {c['name']}: lib fitq takes one weight, kind dec")
        # cold (≥ 1 GB of copies), or w12 "w": one copy, L2-resident (a model whose decode steps prefetch the weights)
        g = 1 if c["w12"] == "w" else max(3, math.ceil(1.0e9 / (k * n * W * 4 / 256)))
        s.L = [TF.rand_lin(c["fmt"], k, n) for _ in range(g)]
        s.args = ([v[0] for v in s.L], [v[1] for v in s.L], [v[2] for v in s.L], [v[3] for v in s.L], 1, s.cv, s.unit, 128)
        FQ.set_model(True, False), FQ.set_dk(True), FQ.set_a8d(True), FQ.set_tune(True)
        FQ.set_a8_xr(bool(on.get("fitq_a8d")))  # (the model's A8 operand form: Flash's P1440 sets a8_xr)

    def cands(s, M):
        return [8, 4, 2, 18, 14, 12] if M <= 32 else []

    def rule(s, fam, M):
        return FQ.a8d_rule(s.c["k"], s.c["parts"][0], M)

    def run(s, fam, v, M):
        FQ.tune_force(fam, v)
        w = s.L[0]
        return [FQ.linear(w[0], w[1], w[2], w[3], s.cv, s.unit, 128, xin(s.c["k"])[:M], 1, None, 0, True, 0)]

    def ms(s, fam, v, M, it):
        FQ.tune_force(fam, v)
        return FQ.bench_n(*s.args, xin(s.c["k"])[:M], False, 0, it)


def tops(fam, pf):
    if fam == FITQ_A8:  # (Flash's verify widths: c 1 1 … 7 rows, c 4 to 28)
        return 1, [1, 2, 4, 8, 16, 32]
    if fam == LIN_MID:  # (P2924's row groups: 8-row steps to 64, then 16 / 32)
        return 1, list(range(8, 65, 8)) + [80, 96, 112, 128, 160, 192, 224, 256]
    if fam == LIN_DEC:
        return 1, list(range(8, (64 if on.get("lin_small64") else 32) + 1, 8))
    if fam == LIN_PF:
        return 65, [128, 256, 512, 1024, 2048, 4096, 8192]
    if fam == GEMM_DEC or (fam == GEMM_E8 and not pf):
        return 9, [16, 24, 32, 48, 64, 96, 128]
    return 129, [256, 512, 1024, 2048, 4096, 8192]


# ---- measure -------------------------------------------------------------------------------------------------------
rows, dropped, keys = [], [], {}
for c in calls:
    for kind in c["kinds"]:
        pf = kind == "pf"
        if c["lib"] == "fitq":
            if pf:
                say(f"{c['name']:16s} {kind}: lib fitq is the decode kind only — skipped")
                continue
            L = FitqA8(c)
            fam, fmt, epi, n = FITQ_A8, L.cv, 0, c["parts"][0]
            cands = L.cands(32)
        elif c["lib"] == "lin" and c["fmt"] == "nvfp4":
            if pf or not on.get("lin_mid"):
                say(f"{c['name']:16s} {kind}: no {'prefill (P004 keeps its rule)' if pf else 'P2924'} choice — skipped")
                continue
            L = NvLin(c)
            fam, fmt, epi, n, cands = LIN_MID, NV_MU if L.mu else 2, EPI[c["epi"]], c["parts"][0], None
        elif c["lib"] == "lin":
            L = Lin(c, pf)
            fam = LIN_PF if pf else LIN_DEC
            fmt = L.pf_fmt if pf else (L.dec_fmt if on.get("lin_small") and L.dec_fmt >= 0 else None)
            if fmt is None or (pf and len(L.hs) > 1):
                say(f"{c['name']:16s} {kind}: no {'P004 / P098' if pf else 'P115'} choice for this call — skipped")
                continue
            n = c["parts"][0] if pf else sum(c["parts"])
            cands, epi = ([0, 1] if pf else [1, 2, 4]), 0
        else:
            L = Gemm(c, pf)
            fmt, epi = GFMT[c["fmt"]], EPI[c["epi"]]
            fam = GEMM_E8 if fmt == 4 else GEMM_PF if pf else GEMM_DEC
            if (pf or fam == GEMM_E8) and len(c["parts"]) > 1:
                say(f"{c['name']:16s} {kind}: one weight a call only — skipped")
                continue
            n = c["parts"][0] if pf else sum(c["parts"])
            cands = [] if fam == GEMM_E8 else GCAND[(fmt, epi == 4)] if pf else [8, 16, 32, 64]
            if pf and fmt == 2:  # 12: q_b-like shapes only (the rule's condition)
                cands = [v for v in cands if v != 12 or (n >= 8192 and c["k"] <= 2048)]
        key = (fam, fmt, n, c["k"], epi)
        if (key, kind) in keys:
            say(f"{c['name']:16s} {kind}: same key as {keys[key, kind]} — measured there")
            continue
        keys[key, kind] = c["name"]
        lo, ts = tops(fam, pf)
        picks = []
        for M in ts:
            ref = L.run(fam, -2, M)
            good = []
            for v in (e8_cands(M, L.split) if fam == GEMM_E8 else L.cands(M)[0] if fam == LIN_MID else
                      L.cands(M) if fam == FITQ_A8 else cands):
                if same(L.run(fam, v, M), ref):
                    good.append(v)
                else:
                    dropped.append(f"{c['name']} fam {fam} M {M} pick {v}")
            t1 = L.ms(fam, -2, M, 3)
            it = 200 if not pf else max(3, min(50, int(30 / max(t1, 1e-3))))
            if fam == LIN_MID:  # (≈ 20 ms a timing: the large drafter / head-sized weights at 256 rows)
                it = max(20, min(200, int(20 / max(t1, 1e-3))))
            rp = L.rule(fam, M)
            best = {v: 1e9 for v in [-2] + good if v != rp}
            for _ in range(ROUNDS):
                for v in best:
                    best[v] = min(best[v], L.ms(fam, v, M, it))
            t0 = best.pop(-2)
            w = min(best, key=best.get) if best else None
            win, conf = w is not None and best[w] < MARGIN * t0, ""
            if win:  # again, alternating order
                tw = tr = 1e9
                for r in range(CONFIRM):
                    for v in ((w, -2) if r % 2 else (-2, w)):
                        t = L.ms(fam, v, M, it)
                        tw, tr = (min(tw, t), tr) if v == w else (tw, min(tr, t))
                win, conf = tw < MARGIN * tr, f" · again {tr * 1000:.2f} / {tw * 1000:.2f}"
            picks.append(w if win else None)
            say(f"{c['name']:16s} fam {fam} M {M:5d} rule{'' if rp is None else f' ({rp})'} {t0 * 1000:9.2f} µs · " +
                " ".join(f"{v}:{best[v] * 1000:.2f}" for v in best) + conf + (f" → {w}" if win else ""))
        prev = lo
        for M, p in zip(ts, picks):
            if p is not None:
                if rows and rows[-1][:5] == list(key) and rows[-1][6] == prev - 1 and rows[-1][7] == p:
                    rows[-1][6] = M
                else:
                    rows.append(list(key) + [prev, M, p])
            prev = M + 1
LM.force(LIN_DEC, -1), LM.force(LIN_PF, -1)
if hasattr(LM, "mid_cands"):
    LM.force(LIN_MID, -1)
if GM:
    GM.tune_force(GEMM_DEC, -1), GM.tune_force(GEMM_PF, -1), GM.tune_force(GEMM_E8, -1)
if FQ:
    FQ.tune_force(FITQ_A8, -1), FQ.set_a8d(False), FQ.set_tune(False)

# ---- write ----------------------------------------------------------------------------------------------------------
head = src.split(MARK)[0].rstrip("\n")
if a.lib:  # (the other families' rows as they were)
    fams = {r[0] for r in rows} | {FITQ_A8} if a.lib == "fitq" else {r[0] for r in rows}
    keep = [list(map(int, m.group(1).split(","))) for m in re.finditer(r"^PLUS_TUNE\((.*)\)\s*$", src, re.M)]
    rows = [r for r in keep if r[0] not in fams] + rows
body = "\n".join(f"PLUS_TUNE({', '.join(str(v) for v in r)})" for r in rows)
with open(TABLE, "w") as f:
    f.write(f"{head}\n{MARK} on {torch.cuda.get_device_name()} (family, fmt, n, k, epi, M lo, M hi, pick)\n" +
            (body + "\n" if body else ""))
say(f"[tune] {len(rows)} rows → {os.path.relpath(TABLE, ROOT)}; dropped (bits): {', '.join(dropped) or 'none'}")
