#!/usr/bin/env python3
"""test_cert.py — P840 cert_head (kernels/cert, kernels/linear lin_forward_f32_tiles / _gated) on a checkpoint's lm_head.
  python3 engine/tests/test_cert.py --model /models [--tensor output.weight] [--cap 1536] [--no-time] [--build]
The head's bf16 rows → a 12-bit-only Lin (an engine's decode head) and its CertHead; the whole vocabulary (world 1) and
its two halves (TP2's parts on one GPU, the maxima exchanged as the engine's gather does). Inputs: peaked rows (a few
head rows mixed, the scale of a real readout: top logit ≈ 15 … 35), flat rows (noise: the full head expected) — R 1 2 4 8 16 64.
Checks (each call):
  1. no fallback: every value either bitwise the full call's or −inf; every v with y_v ≥ max − w (the exact row, w the
     row's window) kept; fallback: the whole row bitwise the full call's.
  2. the sampler on the certified rows == on the full rows, bitwise: sample_rows (T 1, min_p 0.005 / 0.1; + top_k 40 +
     top_p 0.9), greedy, spec_accept (random drafts and q rows, P016 on) — tokens, probabilities, n_acc / next.
  3. µs a call (the head > L2: cold as it streams): the full head vs the certified call at R 1, 4, 16 (world 1, a half).
--build: compile only."""
import argparse
import glob
import json
import math
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--tensor", default="output.weight")
ap.add_argument("--cap", type=int, default=1536)
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--build", action="store_true")
a = ap.parse_args()
C = ext.load("cert", ["src/kernels/cert/cert.cu", "src/kernels/linear/linear.cu", "src/core/weights.cc",
                      "src/model/patches.cc"], log="/tmp/build-cert.log")
S = ext.load("sample", ["src/kernels/sample/sample.cu", "src/kernels/sample/penalty.cu",
                        "src/kernels/sample/p809_greedy_conf.cu", "src/model/patches.cc"], log="/tmp/build-sample.log")
if a.build:
    print("[cert] built")
    sys.exit(0)


def tensor(model, name):
    """bf16 [n, k] cpu from the checkpoint's safetensors (memory-mapped)"""
    for f in sorted(glob.glob(os.path.join(model, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        if name in h:
            t = h[name]
            assert t["dtype"] == "BF16", t
            o0, o1 = t["data_offsets"]
            mm = np.memmap(f, dtype=np.uint16, mode="r", offset=8 + n + o0, shape=((o1 - o0) // 2,))
            return torch.from_numpy(np.array(mm)).view(torch.bfloat16).view(*t["shape"])
    raise SystemExit(f"{name} not found in {model}")


torch.manual_seed(0)
W = tensor(a.model, a.tensor)
n, k = W.shape
print(f"[cert] {a.tensor} {n}×{k}", flush=True)
ONLY12 = 2
H1, C1 = C.head(W, ONLY12), C.cert(W, a.cap, 64)
half = n // 2
Wh = [W[:half].contiguous(), W[half:].contiguous()]
H2 = [C.head(w, ONLY12) for w in Wh]
C2 = [C.cert(w, a.cap, 64) for w in Wh]
Wf = W.cuda().float()
rn = Wf.norm(dim=1)
c1 = C.coef(C1)
print(f"[cert] bound coefficient c / ‖W‖: median {float((c1 / rn).median()):.5f}, max {float((c1 / rn).max()):.5f}", flush=True)
WIN = -math.log(0.005) * (1 + 1e-6)


def rows(R, kind, g):
    """peaked: a few head rows mixed (+ noise), scaled to a top logit of 15 … 35; flat: noise at a readout's norm"""
    if kind == "flat":
        x = torch.randn(R, k, generator=g).cuda() * 1.5
        return x.bfloat16()
    out = []
    for _ in range(R):
        ids = torch.randint(0, n, (4,), generator=g)
        c = torch.tensor([1.0, 0.7, 0.5, 0.3]) * (0.5 + torch.rand(4, generator=g))
        u = (c.cuda()[:, None] * (Wf[ids] / rn[ids, None])).sum(0) + torch.randn(k, generator=g).cuda() * 0.004
        u = u / u.norm()
        top = (Wf @ u).max()
        out.append(u * (15 + 20 * float(torch.rand(1, generator=g))) / top)
    return torch.stack(out).bfloat16()


def same(a_, b_):
    return bool(torch.equal(a_.view(torch.int32), b_.view(torch.int32)))


def check_vals(yf, yc, st, win, tag):
    """1: kept values bitwise, the rest −inf, every v within the window kept; fallback: all bitwise"""
    if st[1]:
        assert same(yf, yc), f"{tag}: fallback rows differ from the full call"
        return "full"
    kept = yc != float("-inf")
    assert same(yc[kept], yf[kept]), f"{tag}: kept values differ"
    m = yf.max(dim=1, keepdim=True).values
    need = yf >= m - win[:, None]
    assert bool((kept | ~need).all()), f"{tag}: a token inside the window was dropped"
    return "cert"


def check_draws(yf, yc, tag, g, win):
    """the draws each row's window serves: greedy for every row; T 1 with min_p ≥ 0.005 (+ top-k / top-p inside it) for
    the rows whose window is T·ln(1 / 0.005); the accept at min_p 0.005 when every row has that window"""
    full = win >= WIN * (1 - 1e-6)
    t0, _ = S.sample(yf, torch.zeros(yf.shape[0], device="cuda"), torch.zeros(yf.shape[0], dtype=torch.int64, device="cuda"),
                     torch.zeros(yf.shape[0], dtype=torch.int64, device="cuda"), None, None, None)
    t1, _ = S.sample(yc, torch.zeros(yf.shape[0], device="cuda"), torch.zeros(yf.shape[0], dtype=torch.int64, device="cuda"),
                     torch.zeros(yf.shape[0], dtype=torch.int64, device="cuda"), None, None, None)
    assert torch.equal(t0, t1), f"{tag}: greedy differs"
    if not bool(full.any()):
        return
    accept_ok = bool(full.all())
    yf, yc = yf[full].contiguous(), yc[full].contiguous()
    R, V = yf.shape
    seed = torch.randint(0, 2**62, (R,), generator=g).cuda()
    ctr = torch.randint(0, 2**40, (16, R), generator=g).cuda()
    for mp in (0.005, 0.1):
        temp = torch.ones(R, device="cuda")
        mpt = torch.full((R,), mp, device="cuda")
        for tk, tp in ((None, None), (torch.full((R,), 40, dtype=torch.int32, device="cuda"), torch.full((R,), 0.9, device="cuda"))):
            t0, p0 = S.sample(yf, temp, seed, ctr, tk, tp, mpt)
            t1, p1 = S.sample(yc, temp, seed, ctr, tk, tp, mpt)
            assert torch.equal(t0, t1) and same(p0, p1), f"{tag}: sample_rows differs (min_p {mp})"
    if accept_ok and R >= 2:  # one sequence: rows 0 … R−1 the target rows of R − 1 drafts
        kd = R - 1
        ql = (yf[:kd].clone() + torch.randn(kd, V, generator=g).cuda() * 2).contiguous()
        dr = S.sample(ql, torch.ones(kd, device="cuda"), seed[:kd], ctr[0, :kd], None, None, None)[0].view(-1).int()
        # half the drafts the target's own argmax (accepted often), half drawn from q
        dr[::2] = yf[:kd:2].argmax(dim=1).int()
        ps, qs = torch.tensor([0, R], dtype=torch.int32).cuda(), torch.tensor([0, kd], dtype=torch.int32).cuda()
        for i in range(8):
            o0 = S.accept(yf, ps, ql, qs, dr, torch.ones(1, device="cuda"), seed[:1], ctr[i, :1], None, None,
                          torch.full((1,), 0.005, device="cuda"), None, None, None)
            o1 = S.accept(yc, ps, ql, qs, dr, torch.ones(1, device="cuda"), seed[:1], ctr[i, :1], None, None,
                          torch.full((1,), 0.005, device="cuda"), None, None, None)
            assert all(torch.equal(u, v) for u, v in zip(o0, o1)), f"{tag}: spec_accept differs"


g = torch.Generator().manual_seed(1)
tally = {}
kept_log = []
empty = 0  # TP2 parts certified with no kept tile (every value −inf: the peer part holds every token that can matter)
for R in (1, 2, 4, 8, 16, 64):
    for kind in ("peaked", "flat"):
        for wkind in ("minp", "greedy", "mixed", "none"):
            x = rows(R, kind, g)
            win = torch.full((R,), WIN if wkind != "greedy" else 0.0, device="cuda")
            if wkind == "mixed":
                win[::2] = 0.0
            if wkind == "none":
                win[-1] = -1.0
            yf = C.full(H1, x)
            yc, st = C.certified(H1, C1, x, win)
            tag = f"w1 R{R} {kind} {wkind}"
            r = check_vals(yf, yc, st.tolist(), win, tag)
            if wkind == "none":
                assert r == "full", f"{tag}: a row without a window was certified"
            check_draws(yf, yc, tag, g, win)
            tally[(R, kind, r)] = tally.get((R, kind, r), 0) + 1
            if r == "cert":
                kept_log.append((R, kind, st[2].item() / R, st[3].item()))
            # TP2's two parts (the maxima exchanged): each part bitwise the full call's (fallback) or certified
            y2, s2 = C.certified2(H2, C2, x, win)
            m = yf.max(dim=1, keepdim=True).values
            for p in range(2):
                sl = slice(p * half, (p + 1) * half)
                f_, c_ = yf[:, sl].contiguous(), y2[:, sl].contiguous()
                if s2[p, 1]:
                    assert same(f_, c_), f"w2 R{R} {kind} {wkind}: part {p} fallback differs"
                else:
                    kept = c_ != float("-inf")
                    empty += int(not bool(kept.any()))
                    assert same(c_[kept], f_[kept]), f"w2 R{R} {kind} {wkind}: part {p} kept values differ"
                    assert bool((kept | ~(f_ >= m - win[:, None])).all()), f"w2 R{R} {kind} {wkind}: part {p} dropped one"
            check_draws(yf, y2, f"w2 R{R} {kind} {wkind}", g, win)
print(f"[cert] TP2 parts certified with no kept tile: {empty}", flush=True)
print("[cert] values + draws bitwise: PASS · " + ", ".join(f"R{R} {kd} {r} {c}" for (R, kd, r), c in sorted(tally.items())),
      flush=True)
for R, kind, kr, tl in kept_log[:16]:
    print(f"    kept R{R} {kind}: {kr:.1f} tokens a row, {tl} tiles", flush=True)

if not a.no_time:
    def ms(f, it=30):
        for _ in range(3):
            f()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(it):
            f()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / it * 1000
    for R in (1, 4, 16):
        x = rows(R, "peaked", g)
        win = torch.full((R,), WIN, device="cuda")
        tf = ms(lambda: C.full(H1, x))
        tc = ms(lambda: C.certified(H1, C1, x, win, False))
        ts = ms(lambda: C.screen(C1, x))
        th = ms(lambda: C.full(H2[0], x))
        tch = ms(lambda: C.certified(H2[0], C2[0], x, win, False))
        print(f"[cert] µs R {R}: world 1 full {tf:.0f} · certified {tc:.0f} ({tc - tf:+.0f}) | a half full {th:.0f} · "
              f"certified {tch:.0f} ({tch - th:+.0f}) · world 1 screen alone {ts:.0f}", flush=True)
print("[cert] done", flush=True)
