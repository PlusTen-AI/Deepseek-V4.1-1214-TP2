#!/usr/bin/env python3
"""test_arwres.py — kernels/wres wres_ar_step (the wide-residual step in the pair transport's fused all-reduce kernel:
core/comm.h Comm::ar_rows, kernels/comm/rdma_ar_dev.cuh) against the all-reduce followed by wres_step, at Mistral 5
Flash's shape (H 5632, three streams; tests/bind/arwres_k.cu), on both ranks (TP2, no checkpoint):
  XX_TREE=<t> tools/tp2.sh arw python3 engine/tests/test_arwres.py
  bits  M 1 / 4 / 16 / 28 × the forms (ld H · 1 read, H · 2 reads, H + 1536 · 1 read, 2H two-part update · 2 / 1 reads,
        2H with the second part gathered by halves · 2 / 1 reads — its reference the all-reduce of rows whose peer half
        holds −0): the buffer after, the streams and the normed rows == the reference, bitwise; the 1 MiB edge (2H at
        46 rows fused, 47 not: nothing issued)
  time  µs a call back-to-back, reference vs fused, M 1 / 4 / 16 / 28 (ld H + 1536 and 2H), rows_call's chunk KiB
        (--kb list)
Exit 1 when a bits check fails."""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29661)
ap.add_argument("--kb", default="16,32,64")
ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--reps", type=int, default=9)
a = ap.parse_args()
os.environ.setdefault(ext.nm.env("RDMA_TIMEOUT_S"), "30")
m = ext.load("arwres", ["src/core/comm.cc", "src/kernels/comm/rdma_ar.cu", "src/model/patches.cc", "tests/bind/arwres_k.cu"],
             log=f"/tmp/arwres_build{a.rank}.log", ldflags=["-lnccl", "-libverbs"])
R0 = a.rank == 0
m.init(a.rank, a.head_ip, a.port)
for p in ("rdma_ar", "rdma_gather", "ar_pdl", "ar_bf_post", "ar_host_seq", "ar_plan"):  # (the served defaults)
    m.set_patch(p, True)
H = m.hidden()
dev = "cuda"
bad = []


def say(*x):
    if R0:
        print(*x, flush=True)


def gen(shape, seed, scale=1.0):
    g = torch.Generator(device=dev).manual_seed(seed)
    return (torch.randn(shape, generator=g, device=dev) * scale).to(torch.bfloat16)


def case(M, ld, seed):
    U = gen((M, ld), 1000 * seed + 17 * a.rank + 1, 0.5)  # (this rank's partial)
    S = gen((M, 3 * H), 1000 * seed + 2)
    g = torch.Generator(device=dev).manual_seed(1000 * seed + 3)
    lg = (torch.randn(12, generator=g, device=dev) * 2).float()
    w0, w1 = gen((H,), 1000 * seed + 4) , gen((H,), 1000 * seed + 5)
    return U, S, lg, w0, w1


def eq(x, y):
    return torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16))


FORMS = ((H, 0, 1), (H, 0, 2), (H + 1536, 0, 1), (2 * H, 1, 2), (2 * H, 1, 1), (2 * H, 2, 2), (2 * H, 2, 1))
n = 0
for M in (1, 4, 16, 28):
    for ld, two, nr in FORMS:
        n += 1
        U, S, lg, w0, w1 = case(M, ld, n)
        if two == 2:  # (the second part's peer half: −0.0 — the all-reduce form's input; the gather form sends its own)
            h = H // 2
            U[:, H + (1 - a.rank) * h:H + (2 - a.rank) * h] = -0.0
        out = []
        for fused in (False, True):
            u, s_ = U.clone(), S.clone()
            y0, y1 = torch.zeros((M, H), dtype=torch.bfloat16, device=dev), torch.zeros((M, H), dtype=torch.bfloat16, device=dev)
            ok = m.step(u, s_, lg, w0, w1, y0, y1, nr, two, fused)
            torch.cuda.synchronize()
            if fused and not ok:
                bad.append(f"M {M} ld {ld}: not fused")
            out.append((u, s_, y0, y1))
        (u0, s0, a0, b0), (u1, s1, a1, b1) = out
        same = eq(u0, u1) and eq(s0, s1) and eq(a0, a1) and (nr < 2 or eq(b0, b1))
        if not same:
            bad.append(f"M {M} ld {ld} two {two} nr {nr}: U {eq(u0, u1)} S {eq(s0, s1)} y0 {eq(a0, a1)} y1 {eq(b0, b1)}")
        say(f"[arw] bits M {M:2d} ld {ld:5d} two {two} reads {nr}: {'same' if same else 'DIFFER'}")
# the 1 MiB edge (2H rows: 46 fused, 47 not)
for M, want in ((46, True), (47, False)):
    U, S, lg, w0, w1 = case(M, 2 * H, 99)
    y0, y1 = torch.zeros((M, H), dtype=torch.bfloat16, device=dev), torch.zeros((M, H), dtype=torch.bfloat16, device=dev)
    u, s_ = U.clone(), S.clone()
    ok = m.step(u, s_, lg, w0, w1, y0, y1, 2, 1, True)
    if not ok:
        m.step(u, s_, lg, w0, w1, y0, y1, 2, 1, False)  # (both ranks issue the same calls)
    ur, sr = U.clone(), S.clone()
    yr0, yr1 = torch.zeros_like(y0), torch.zeros_like(y1)
    m.step(ur, sr, lg, w0, w1, yr0, yr1, 2, 1, False)
    torch.cuda.synchronize()
    same = eq(u, ur) and eq(s_, sr) and eq(y0, yr0) and eq(y1, yr1)
    if ok != want or not same:
        bad.append(f"edge M {M}: fused {ok} (want {want}), same {same}")
    say(f"[arw] edge M {M} 2H: fused {ok} (want {want}) · {'same' if same else 'DIFFER'}")
# timing: zeros (in-place sums stay finite)
for ld, two, nr, tag in ((H + 1536, 0, 1, "mixer U ‖ latent"), (2 * H, 1, 2, "FFN shared ‖ up"),
                         (2 * H, 2, 2, "FFN shared ‖ up gathered")):
    for M in (1, 4, 16, 28):
        U = torch.zeros((M, ld), dtype=torch.bfloat16, device=dev)
        S = torch.zeros((M, 3 * H), dtype=torch.bfloat16, device=dev)
        lg = torch.zeros(12, dtype=torch.float32, device=dev)
        w0 = torch.ones(H, dtype=torch.bfloat16, device=dev)
        y0, y1 = torch.zeros((M, H), dtype=torch.bfloat16, device=dev), torch.zeros((M, H), dtype=torch.bfloat16, device=dev)
        line = f"[arw] time {tag} M {M:2d} ({M * ld * 2 // 1024} KiB):"
        if two < 2:  # (the gathered form's reference: the line above)
            r = m.timed(U, S, lg, w0, w0, y0, y1, nr, two, False, a.iters, a.reps)
            line += f" AR + wres {r[0]:6.2f} µs (min {r[1]:.2f})"
        for kb in [int(x) for x in a.kb.split(",") if x]:
            m.tune_rows(kb)
            f = m.timed(U, S, lg, w0, w0, y0, y1, nr, two, True, a.iters, a.reps)
            line += f" · fused {kb} KiB {f[0]:6.2f} (min {f[1]:.2f})"
        m.tune_rows(32)
        say(line)
m.close()
for b in bad:
    say(f"[arw] FAIL {b}")
say(f"{'PASS' if not bad else 'FAIL'} test_arwres: {n} bit cases + 2 edges, {len(bad)} failures")
sys.exit(1 if bad else 0)
