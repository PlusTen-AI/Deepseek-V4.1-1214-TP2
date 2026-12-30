#!/usr/bin/env python3
"""test_two.py — stream two (12-30): the column copies of P4992 mp_split / P4993 qa_split on synthetic EXL3 weights (the
common exl3d binding, tests/bind/exl3d_k.cu; random trellis words, fixed seeds) at this model's EXL3 switches (patches.def:
P1300–P1312 as DeepSeek-V4.1 has them, P1313 / P1314 / P1319 / P1320 / P1324 / P1321 / P1403 on, P1402 off):
  a. bitwise — a rank's output-column half (its trellis tiles copied into their own [in/16, n/16, 16·bits], svh from c0),
     as model.cc / dspark.cc build it, == the whole call's columns [c0, c0 + n):
       wq_a 5120 → 1280 and wkv 5120 → 512 at K 4 and K 5 (halves 640 / 256): single calls into a row-stride window of the
       whole rows (bf16 out, ldy 1280 / 512 — attn.qa's writes) and the two halves as one exl3_linear_n call (P1320's);
       main_proj's two K halves 7680 → 5120 at K 4 (halves 2560): the first into the fp32 rows' window, the second
       accumulated there (ctx_mp's calls), == the whole pair;
     at M 1 / 6 / 12 / 18 / 24 (the decode-kind rows: verify 6 a sequence × 1 … 4), both ranks' halves; S of each half
     printed beside the whole's (the reason the chains agree)
  b. µs a call (CUDA graph of back-to-back calls over weight copies > L2, as test_exl3d's bench): wq_a + wkv whole
     (exl3_linear_n) vs the halves (exl3_linear_n), main_proj's pair whole vs half — at M 6 and 24: what each split takes
     off a step (×40 layers for wq_a + wkv; ×1 a round for main_proj)
  node (dev container):  python3 engine/tests/test_two.py [--build] [--no-time]"""
import argparse
import os
import statistics
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--no-time", action="store_true")
a = ap.parse_args()

import torch  # noqa: E402
import ext  # noqa: E402

LOG = os.path.join(ext.CACHE, "exl3d-build.log")
try:
    X = ext.load("exl3d", ["tests/bind/exl3d_k.cu"], log=LOG)
except Exception:
    print(open(LOG).read()[-8000:])
    raise
print("[two] built (exl3d library)")
if a.build:
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
# patches.def: pdl nocl deep fin pf pair epi w2 pf2 mid mid_fr mid_pair mid_tk | dk pf3 | dk2 dkn | dkt | pfa | pf2a pfn
X.set_model([True, True, True, True, True, False, False, True, True, True, True, False, True] +
            [True, True, True, True, True, True, False, True])
X.init()
DEC = 0
dev = "cuda"
FAIL = []


def gen(tag, k, n, bits):
    g = torch.Generator(device=dev).manual_seed(zlib.crc32(tag.encode()))
    tr = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=torch.int32, generator=g, device=dev)
    suh = (torch.randn(k, generator=g, device=dev) * 0.5).half()
    svh = (torch.randn(n, generator=g, device=dev) * 0.05).half()
    return tr.to(torch.int16).contiguous(), suh, svh


def cols(w, c0, n):
    """a rank's output columns [c0, c0 + n): the trellis tiles copied (model.cc exl3_colcopy / dspark.cc cols_copy)"""
    tr, suh, svh = w
    return tr[:, c0 // 16:(c0 + n) // 16, :].contiguous(), suh, svh[c0:c0 + n].contiguous()


def same(t1, t2):
    return t1.shape == t2.shape and t1.dtype == t2.dtype and torch.equal(t1.contiguous().view(torch.uint8),
                                                                         t2.contiguous().view(torch.uint8))


def check(ok, what):
    if not ok:
        FAIL.append(what)
    return ok


gx = torch.Generator(device=dev).manual_seed(5)
XS = {k: torch.randn(64, k, generator=gx, device=dev).bfloat16() for k in (5120, 15360)}
MS = (1, 6, 12, 18, 24)

# ---- a. bits
for bits in (4, 5):
    wq = gen(f"two wq_a K{bits}", 5120, 1280, bits)
    wk = gen(f"two wkv K{bits}", 5120, 512, bits)
    print(f"[two] K{bits} S: wq_a {X.split(5120, 1280)} / half {X.split(5120, 640)} · wkv {X.split(5120, 512)} / half "
          f"{X.split(5120, 256)}")
    res, taken = [], []
    for M in MS:
        x = XS[5120][:M]
        yq, yk = X.linear(*wq, x, DEC, 1), X.linear(*wk, x, DEC, 1)  # the whole calls (bf16, attn.qa's)
        for r in (0, 1):
            hq, hk = cols(wq, 640 * r, 640), cols(wk, 256 * r, 256)
            # single calls into the whole rows' window (ldy = the whole's width, off = the rank's columns)
            sq = X.linear(*hq, x, DEC, 1, ldy=1280, off=640 * r)
            sk = X.linear(*hk, x, DEC, 1, ldy=512, off=256 * r)
            ok1 = same(sq[:, 640 * r:640 * (r + 1)], yq[:, 640 * r:640 * (r + 1)]) and \
                same(sk[:, 256 * r:256 * (r + 1)], yk[:, 256 * r:256 * (r + 1)])
            # the two halves as one exl3_linear_n call (P1320) into column windows of [M, 1280] / [M, 512] rows
            oq = torch.full((M, 1280), -1e30, device=dev).bfloat16()
            ok_ = torch.full((M, 512), -1e30, device=dev).bfloat16()
            vq, vk = oq[:, 640 * r:640 * (r + 1)], ok_[:, 256 * r:256 * (r + 1)]
            wsb = X.ws_bytes_n([list(hq), list(hk)], M) + 256
            ws = torch.full((wsb,), 0xFF, dtype=torch.uint8, device=dev)
            took = X.into_n([list(hq), list(hk)], [x, x], [vq, vk], ws)
            # (not taken: model.cc's qk_half runs the single calls — ok1's)
            ok2 = not took or (same(vq, yq[:, 640 * r:640 * (r + 1)]) and same(vk, yk[:, 256 * r:256 * (r + 1)]))
            taken.append(took)
            res.append(check(ok1 and ok2, f"qa K{bits} M {M} rank {r} (single {ok1}, linear_n {ok2} taken {took})"))
    print(f"[two] wq_a / wkv K{bits} halves == the whole's columns (single calls in row-stride windows, exl3_linear_n "
          f"taken {sum(taken)}/{len(taken)}) at M {'/'.join(map(str, MS))}, both ranks: {'ok' if all(res) else 'DIFF'}")

mp = gen("two main_proj K4", 15360, 5120, 4)
mph = [(mp[0][480 * h:480 * (h + 1)].contiguous(), mp[1][7680 * h:7680 * (h + 1)].contiguous(), mp[2]) for h in (0, 1)]
print(f"[two] main_proj K4 S: K half {X.split(7680, 5120)} / column half {X.split(7680, 2560)}")
res = []
for M in MS:
    x = XS[15360][:M]
    y = X.linear(*mph[0], x[:, :7680], DEC, 0)  # ctx_mp's whole pair: fp32, the second accumulated
    y = X.linear(*mph[1], x[:, 7680:], DEC, 2, y0=y)
    for r in (0, 1):
        h0, h1 = cols(mph[0], 2560 * r, 2560), cols(mph[1], 2560 * r, 2560)
        z = X.linear(*h0, x[:, :7680], DEC, 0, ldy=5120, off=2560 * r)
        z = X.linear(*h1, x[:, 7680:], DEC, 2, y0=z[:, 2560 * r:2560 * (r + 1)], ldy=5120, off=2560 * r)
        res.append(check(same(z[:, 2560 * r:2560 * (r + 1)], y[:, 2560 * r:2560 * (r + 1)]), f"mp M {M} rank {r}"))
print(f"[two] main_proj column halves (K halves, the second accumulated) == the whole's columns at M "
      f"{'/'.join(map(str, MS))}, both ranks: {'ok' if all(res) else 'DIFF'}")


# ---- b. µs
def bench_n(groups, xs, M, reps=9):
    """µs a call: a graph of back-to-back exl3_linear_n calls cycling the weight copies (each group [w…], bf16 out)"""
    ys = [torch.empty(M, w[2].numel(), dtype=torch.bfloat16, device=dev) for w in groups[0]]
    wsb = max(X.ws_bytes_n([list(w) for w in g], M) for g in groups) + 256
    ws = torch.empty(wsb, dtype=torch.uint8, device=dev)
    for g in groups:
        if not X.into_n([list(w) for w in g], xs, ys, ws):
            return float("nan")  # (not taken: the engine's single calls — not timed here)
    torch.cuda.synchronize()
    n = max(len(groups), 24)
    s = torch.cuda.Stream()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=s):
        for i in range(n):
            X.into_n([list(w) for w in groups[i % len(groups)]], xs, ys, ws)
    gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        gr.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / n)
    del gr
    return statistics.median(ts)


def bench_mp(pairs, x, M, reps=9):
    """µs of ctx_mp's pair (fp32, the second accumulated) cycling the weight copies"""
    out = pairs[0][0][2].numel()
    y = torch.empty(M, out, dtype=torch.float32, device=dev)
    ws = torch.empty(max(X.ws_bytes(*p[0], M) for p in pairs) + 256, dtype=torch.uint8, device=dev)
    for p in pairs:
        X.into(*p[0], x[:, :7680], DEC, 0, y, ws), X.into(*p[1], x[:, 7680:], DEC, 2, y, ws)
    torch.cuda.synchronize()
    n = max(len(pairs), 12)
    s = torch.cuda.Stream()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=s):
        for i in range(n):
            p = pairs[i % len(pairs)]
            X.into(*p[0], x[:, :7680], DEC, 0, y, ws)
            X.into(*p[1], x[:, 7680:], DEC, 2, y, ws)
    gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        gr.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / n)
    del gr
    return statistics.median(ts)


if not a.no_time:
    wq, wk = gen("two wq_a K4", 5120, 1280, 4), gen("two wkv K4", 5120, 512, 4)
    whole = [(wq, wk)] + [(tuple(t.clone() for t in wq), tuple(t.clone() for t in wk)) for _ in range(39)]
    half = [(cols(q, 0, 640), cols(k, 0, 256)) for q, k in whole]
    mpw = [mph] + [[tuple(t.clone() for t in h) for h in mph] for _ in range(5)]
    mpc = [[cols(h, 0, 2560) for h in p] for p in mpw]
    for M in (6, 24):
        x = XS[5120][:M]
        tw, th = bench_n(whole, [x, x], M), bench_n(half, [x, x], M)
        fw = (5120 * 1792 * 4 // 8) / 237.6e3
        print(f"[two] wq_a + wkv (one exl3_linear_n) M {M}: whole {tw:.1f} µs (floor {fw:.1f}) · half {th:.1f} "
              f"(floor {fw / 2:.1f}) · −{tw - th:.1f} µs a layer, ×40 = −{40 * (tw - th) / 1000:.2f} ms a step")
        x = XS[15360][:M]
        tw, th = bench_mp(mpw, x, M), bench_mp(mpc, x, M)
        fw = (15360 * 5120 * 4 // 8) / 237.6e3
        print(f"[two] main_proj pair M {M}: whole {tw:.1f} µs (floor {fw:.1f}) · half {th:.1f} (floor {fw / 2:.1f}) · "
              f"−{tw - th:.1f} µs a round")
print(f"[two] {'ALL OK' if not FAIL else 'FAILED: ' + '; '.join(FAIL)}")
sys.exit(1 if FAIL else 0)
