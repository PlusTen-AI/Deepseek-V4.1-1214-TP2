#!/usr/bin/env python3
"""test_delta.py — the delta-rule library (engine/src/kernels/delta: decode / verify / commit, product-form prefill)
against a reference. This engine's own test binding of its delta-rule family (gdn: Qwen, kda: GLM, gdp: Mistral 5
Nano — the one this engine has):
  gdn, kda  built twice: from this tree, and with the family's kernel files from another revision (--old: a folder laid
            out like engine/src that holds that revision's kernels/<family>/ files, first on the include path). Random
            weights and inputs (no checkpoint); every output of plain, verify, commit and verify-with-pending (core, o,
            S, conv state, records) compared bitwise; then µs of the verify step with pending rows (1 + DRAFTS rows, c=1
            and c=4) and of the commit, old vs new.
  gdp       built once (no --old): a torch fp32 form of the fork's GDP (token recurrence, same inputs and weights) for
            prefill and verify rows; bitwise: prefill == dec kind, a prefill split anywhere == one call, a restored
            state blob in another slot continues bit for bit, verify == plain, verify + commit(n) == plain on n rows,
            a pending-verify chain + flush == plain, c=1 rows == the same rows at c=4 (the prefill as the patch
            defaults set it); then P2960 gdp_pf_wide on vs off (delta_pfw vs delta_pf) bitwise on prefill rows (B 3
            300 | 37 | 5, B 4 1 | 2 | 9 | 16, B 1 8192) and µs of one call, the lane shape (2048 rows) and 8192 rows.

  python3 engine/tests/test_delta.py --old /work/old-src     (inside the dev container, one GPU)
  python3 engine/tests/test_delta.py --build-only [--old …]  (compile the modules, run nothing)

Both modules are loaded into one process with hidden symbols (each binds to its own kernels and patch table)."""
import argparse
import os
import sys
import time

import torch
from torch.utils import cpp_extension

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

ROOT = ext.ROOT  # engine/
dev = "cuda"
FAM = {  # family → (kernel file, binding sources besides it); MODEL: a new user of the library adds its line
    "gdn": ("kernels/gdn/gdn.cu", ["src/core/weights.cc", "src/model/patches.cc"]),
    "kda": ("kernels/kda/kda.cu", ["src/core/weights.cc", "src/model/patches.cc"]),
    "gdp": ("kernels/gdp/gdp.cu", ["src/core/weights.cc", "src/model/patches.cc"]),
}
NO_OLD = {"gdp"}  # families checked against a torch form instead of an older build


def build(fam, tag, inc):
    """The family's binding + kernel file under include roots `inc` (first wins), module <short>_delta_<tag>."""
    kfile, extra = FAM[fam]
    src = [os.path.join(ROOT, "tests", "bind", f"{fam}.cpp"), os.path.join(inc[0], kfile)] + \
        [os.path.join(ROOT, s) for s in extra]
    name = f"{ext.nm.SHORT}_delta_{tag}"
    bdir = os.path.join(ext.CACHE, f"delta_{tag}")
    os.makedirs(bdir, exist_ok=True)
    log = os.path.join(ext.CACHE, f"delta_{tag}.log")
    t = time.time()
    import contextlib
    import io
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            m = cpp_extension.load(name=name, sources=src, extra_include_paths=inc, build_directory=bdir,
                                   extra_cflags=["-O3", "-std=c++17", "-fvisibility=hidden"] + ext.NAMES,
                                   extra_cuda_cflags=ext.FLAGS + ["-Xcompiler", "-fvisibility=hidden"],
                                   with_cuda=True, verbose=True)
    finally:
        with open(log, "w") as f:
            f.write(buf.getvalue())
    print(f"[delta] built {name} ({fam}, {os.path.relpath(src[1], os.path.dirname(ROOT))}) · {time.time() - t:.0f} s")
    return m


def bits(t):
    return t.contiguous().view(torch.uint8)


class Check:
    def __init__(self):
        self.bad = 0

    def same(self, what, a, b):
        ok = torch.equal(bits(a), bits(b))
        if not ok:
            d = (bits(a) != bits(b)).nonzero()
            self.bad += 1
            print(f"[delta] DIFF {what}: {d.shape[0]} bytes differ (first at {d[0].tolist()})")
        return ok

    def case(self, name, outs_new, outs_old):
        ok = all([self.same(f"{name}.{k}", outs_new[k], outs_old[k]) for k in outs_new])
        print(f"[delta] {name}: {'bitwise equal' if ok else 'DIFFERS'} ({', '.join(outs_new)})")


def rnd(gen, *s, sc=1.0):
    return torch.randn(*s, generator=gen, device=dev) * sc


# ---- gdn (Qwen: 24 v-heads, 8 k-heads, qkvz [M, 8192] | ba [M, 48]) ------------------------------------------------
def gdn(mods, gen, ck, drafts):
    N = 8
    cw, A = rnd(gen, 5120, 4, sc=0.3).bfloat16(), -torch.exp(torch.rand(24, generator=gen, device=dev) * 2.7)
    dt, nw = rnd(gen, 24, sc=0.5), (1 + rnd(gen, 128, sc=0.1)).bfloat16()
    for m in mods.values():
        m.set_weights(0, cw, A, dt, nw)
        m.set_patch(False, 32)  # P2503 off: plain = the library kernel at any rows
    S0, cv0 = rnd(gen, N, 24, 128, 128, sc=0.02), rnd(gen, N, 3, 5120).bfloat16()
    rec0 = torch.zeros(N, mods["new"].rec_bytes(), dtype=torch.uint8, device=dev)

    def inputs(T):
        M = sum(T)
        return rnd(gen, M, 8192, sc=0.5).bfloat16(), rnd(gen, M, 48).bfloat16(), [0] + list(torch.tensor(T).cumsum(0))

    def run(case, fn):
        res = {}
        for k, m in mods.items():
            st = {"S": S0.clone(), "conv": cv0.clone(), "rec": rec0.clone()}
            res[k] = fn(m, st)
        ck.case(case, res["new"], res["old"])

    x, ba, ss = inputs([1, 7, 20])  # 20 rows: two on-chip chunks

    def plain(m, st):
        core, o = (torch.empty(x.shape[0], 3072, dtype=torch.bfloat16, device=dev) for _ in range(2))
        m.run(0, x, ba, st["S"], st["conv"], [0, 1, 2], [int(v) for v in ss], core, o)
        return {"core": core, "o": o, "S": st["S"], "conv": st["conv"]}
    run("plain B3 T1/7/20", plain)

    xs, bs, sss = inputs([1 + drafts, 16])
    xp, bp, ssp = inputs([1 + drafts, 1])

    def spec(m, st):
        core = torch.empty(xs.shape[0], 3072, dtype=torch.bfloat16, device=dev)
        m.run_spec(0, xs, bs, st["S"], st["conv"], st["rec"], [0, 3], [int(v) for v in sss], core)
        return {"core": core, "S": st["S"], "conv": st["conv"], "rec": st["rec"]}
    run(f"verify B2 T{1 + drafts}/16", spec)

    def commit(m, st):
        spec(m, st)
        m.commit(st["S"], st["conv"], st["rec"], [0, 3], [3, 16])
        return {"S": st["S"], "conv": st["conv"]}
    run("verify + commit n 3/16", commit)

    def pend(m, st):  # double-buffered (Qwen's two parities): pending in rows 0, 3; new rows into 4, 5
        spec(m, st)
        core = torch.empty(xp.shape[0], 3072, dtype=torch.bfloat16, device=dev)
        m.run_spec_pending(0, xp, bp, st["S"], st["conv"], st["rec"], [0, 3], [4, 5], [0, 3], [3, 16],
                           [int(v) for v in ssp], core)
        return {"core": core, "S": st["S"], "conv": st["conv"], "rec": st["rec"]}
    run(f"verify + pending 3/16 T{1 + drafts}/1", pend)

    for k, m in mods.items():
        us = [m.bench_spec_pending(0, B, 1 + drafts, 3, 200, 8, 1) for B in (1, 4)]
        cm = m.bench_commit(36, 1, 3, 50)
        print(f"[delta] µs {k}: verify+pending 3, {1 + drafts} rows: B1 {us[0]:.2f} · B4 {us[1]:.2f} "
              f"(graph, one layer) · commit 36 layers n 3 B1 {cm:.2f}")


# ---- kda (GLM: 32 heads 1:1, qkv [M, 12288] | β [M, 32] | g, z [M, 4096]) -------------------------------------------
def kda(mods, gen, ck, drafts):
    N = 8
    cw = rnd(gen, 12288, 4, sc=0.3).bfloat16().float()
    al, dt = torch.rand(32, generator=gen, device=dev) * 2.7, rnd(gen, 4096, sc=0.5)
    nw = (1 + rnd(gen, 128, sc=0.1)).bfloat16()
    for m in mods.values():
        m.set_weights(cw, al, dt, nw)
    sb, rb = mods["new"].state_bytes(), mods["new"].rec_bytes()
    bl0 = torch.zeros(N, sb, dtype=torch.uint8, device=dev)
    bl0[:, :32 * 128 * 128 * 4].view(torch.float32).copy_(rnd(gen, N, 32 * 128 * 128, sc=0.02))
    bl0[:, 32 * 128 * 128 * 4:].view(torch.bfloat16).copy_(rnd(gen, N, 3 * 12288).bfloat16())
    rec0 = torch.zeros(N, rb, dtype=torch.uint8, device=dev)

    def inputs(T):
        M = sum(T)
        return ([rnd(gen, M, 12288, sc=0.5).bfloat16(), rnd(gen, M, 32).bfloat16(), rnd(gen, M, 4096).bfloat16(),
                 rnd(gen, M, 4096).bfloat16()], [0] + [int(v) for v in torch.tensor(T).cumsum(0)])

    def run(case, fn):
        res = {}
        for k, m in mods.items():
            res[k] = fn(m, {"bl": bl0.clone(), "rec": rec0.clone()})
        ck.case(case, res["new"], res["old"])

    x, ss = inputs([1, 6, 12])  # 12 rows: two on-chip chunks

    def plain(m, st):
        core, o = (torch.empty(ss[-1], 4096, dtype=torch.bfloat16, device=dev) for _ in range(2))
        m.run(0, *x, st["bl"], [0, 1, 2], ss, core, o)
        return {"core": core, "o": o, "state": st["bl"]}
    run("plain B3 T1/6/12", plain)

    xs, sss = inputs([1 + drafts, 16])
    xp, ssp = inputs([1 + drafts, 3])

    def spec(m, st):
        core = torch.empty(sss[-1], 4096, dtype=torch.bfloat16, device=dev)
        m.verify(*xs, st["bl"], st["rec"], [0, 3], [0, 3], [0, 3], [0, 0], sss, core)
        return {"core": core, "state": st["bl"], "rec": st["rec"]}
    run(f"verify B2 T{1 + drafts}/16", spec)

    def commit(m, st):
        spec(m, st)
        m.commit(st["bl"], st["rec"], [0, 3], [0, 3], [3, 16])
        return {"state": st["bl"]}
    run("verify + commit n 3/16", commit)

    def pend(m, st):  # in place (GLM's records): pending rows 4 / 12 (two pending chunks of 8), new rows over them
        spec(m, st)
        core = torch.empty(ssp[-1], 4096, dtype=torch.bfloat16, device=dev)
        m.verify(*xp, st["bl"], st["rec"], [0, 3], [0, 3], [0, 3], [4, 12], ssp, core)
        return {"core": core, "state": st["bl"], "rec": st["rec"]}
    run(f"verify + pending 4/12 T{1 + drafts}/3", pend)

    for k, m in mods.items():
        us = [m.bench(0, B, 1 + drafts, 3, 8, 200) for B in (1, 4)]
        print(f"[delta] µs {k}: verify+pending 3, {1 + drafts} rows: B1 {us[0]:.2f} · B4 {us[1]:.2f} "
              "(graph, one layer)")


# ---- gdp (Mistral 5 Nano: 12 heads 1:1 a rank, 3 updates a token, v 64; the merged projection row y [M, 9264]) -------
GH, GU, GDK, GDV = 12, 3, 128, 64
GQ, GK = GH * GDK, GH * GU * GDK
GQKV, GZ0, GD0, GB0, GN = 8448, 8448, 9216, 9228, 9264
GSB = GH * GDV * GDK * 4  # S bytes of a state blob (then conv [3][8448] bf16)


def gdp(mods, gen, ck, drafts):
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    m = mods["new"]
    rows = 4  # a verify round: the last token + 3 MTP drafts (kGdpRecRows)
    cw = rnd(gen, GQKV, 4, sc=0.3).bfloat16()
    A_log = (torch.rand(GH, generator=gen, device=dev) * 2 - 1).bfloat16().float()  # stored bf16 in the checkpoint
    dt = (torch.rand(GH, generator=gen, device=dev) * -6).bfloat16().float()        # slow (≈ −6) … fast (0) decay
    nw = (1 + rnd(gen, GH * GDV, sc=0.1)).bfloat16()
    m.set_weights(cw, A_log, dt, nw)
    A = -torch.exp(A_log)
    sb, rb = m.state_bytes(), m.rec_bytes()

    def bS(bl, i):
        return bl[i, :GSB].view(torch.float32).view(GH, GDV, GDK)

    def bC(bl, i):
        return bl[i, GSB:].view(torch.bfloat16).view(3, GQKV)

    NS = 8
    bl0 = torch.zeros(NS, sb, dtype=torch.uint8, device=dev)
    for i in range(NS):
        if i != 2:  # slot 2: a new sequence (zero state)
            bS(bl0, i).copy_(rnd(gen, GH, GDV, GDK, sc=0.05))
            bC(bl0, i).copy_(rnd(gen, 3, GQKV, sc=0.5).bfloat16())

    def ys(T):  # merged projection rows: q|k|v pre-conv | z | decay | β logits
        y = torch.empty(T, GN, device=dev)
        y[:, :GQKV] = rnd(gen, T, GQKV, sc=0.5)
        y[:, GZ0:GD0] = rnd(gen, T, GH * GDV)
        y[:, GD0:GB0] = rnd(gen, T, GH)
        y[:, GB0:] = rnd(gen, T, GH * GU, sc=1.5)
        return y.bfloat16()

    def ref(y, S, cv):  # the fork's GDP for one sequence in torch fp32 (token recurrence) → core, o, S, conv state
        T = y.shape[0]
        x = torch.cat([cv, y[:, :GQKV]]).float()
        w = cw.float()
        acc = x[0:T] * w[:, 0]  # bf16 × bf16 products are exact in fp32: the kernel's fma chain, bit for bit
        for i in (1, 2, 3):
            acc = acc + x[i:i + T] * w[:, i]
        c = (acc / (1 + torch.exp(-acc))).bfloat16().float()
        q = c[:, :GQ].view(T, GH, GDK)
        k = c[:, GQ:GQ + GK].view(T, GH, GU, GDK)
        v = c[:, GQ + GK:].view(T, GH, GU, GDV)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * GDK ** -0.5
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        z = y[:, GZ0:GD0].float().view(T, GH, GDV)
        eg = torch.exp(A[None] * F.softplus(y[:, GD0:GB0].float() + dt[None]))
        beta = torch.sigmoid(y[:, GB0:].float().view(T, GH, GU))
        S = S.clone()
        o = torch.empty(T, GH, GDV, device=dev)
        for t in range(T):  # S ← e^g S; per update: δ = β(v − S k̂), S += δ k̂ᵀ; o = S q̂
            S = S * eg[t][:, None, None]
            for u in range(GU):
                ku = k[t, :, u]
                d = beta[t, :, u, None] * (v[t, :, u] - torch.einsum("hvk,hk->hv", S, ku))
                S = S + d[:, :, None] * ku[:, None, :]
            o[t] = torch.einsum("hvk,hk->hv", S, q[t])
        ob = o.bfloat16()
        uu = ob.float() * (z * torch.sigmoid(z))  # mamba2 gate before the norm, group 64
        core = (uu * torch.rsqrt((uu * uu).mean(-1, keepdim=True) + 1e-5) * nw.float().view(GH, GDV)).bfloat16()
        return core.view(T, -1), ob.view(T, -1), S, x[T:T + 3].bfloat16()

    tol = {"core": (2e-2, 2e-3), "o": (2e-2, 2e-3), "S": (2e-3, 2e-4)}
    worst = {}

    def close(what, kind, a, r):
        a, r = a.float(), r.float()
        d = (a - r).abs()
        mx = (d.max() / r.abs().max().clamp_min(1e-30)).item()
        mn = (d.mean() / r.abs().mean().clamp_min(1e-30)).item()
        ok = mx <= tol[kind][0] and mn <= tol[kind][1]
        w0 = worst.get(kind, (0.0, 0.0))
        worst[kind] = (max(w0[0], mx), max(w0[1], mn))
        if not ok:
            ck.bad += 1
        print(f"[delta] gdp vs torch fp32 {what}: max|Δ|/max|ref| {mx:.2e} · mean|Δ|/mean|ref| {mn:.2e} "
              f"({'ok' if ok else 'FAIL'})")

    def same(what, a, b):
        ok = ck.same(what, a, b)
        print(f"[delta] gdp {what}: {'bitwise equal' if ok else 'DIFFERS'}")

    def cum(T):
        return [0] + [int(v) for v in torch.tensor(T).cumsum(0)]

    def emp(M):
        return torch.empty(M, GH * GDV, dtype=torch.bfloat16, device=dev)

    # ---- prefill: B 3 (300 rows from a state, 37 from a state, 5 from zero), the prefill kind ----
    TA = [300, 37, 5]
    yA, ssA = ys(sum(TA)), cum(TA)
    blA, cA, oA = bl0.clone(), emp(ssA[-1]), emp(ssA[-1])
    m.run(1, yA, blA, [0, 1, 2], ssA, cA, oA)
    for b in range(3):
        lo, hi = ssA[b], ssA[b + 1]
        rc_, ro_, rS, rcv = ref(yA[lo:hi], bS(bl0, b), bC(bl0, b))
        close(f"prefill seq {b} ({hi - lo} rows) core", "core", cA[lo:hi], rc_)
        close(f"prefill seq {b} o", "o", oA[lo:hi], ro_)
        close(f"prefill seq {b} S", "S", bS(blA, b), rS)
        same(f"prefill seq {b} conv state == torch", bC(blA, b), rcv)
    blD, cD, oD = bl0.clone(), emp(ssA[-1]), emp(ssA[-1])
    m.run(0, yA, blD, [0, 1, 2], ssA, cD, oD)
    same("dec kind == prefill kind (core)", cD, cA)
    same("dec kind == prefill kind (o)", oD, oA)
    same("dec kind == prefill kind (states)", blD[:3], blA[:3])
    # sequence 0 in three prefill calls (100 | 37 | 163 rows); after the second, its blob restored into slot 7 (a
    # prefix checkpoint taken and given back to another slot), the third call there
    blS, cS = bl0.clone(), emp(300)
    for lo, hi, slot in ((0, 100, 0), (100, 137, 0), (137, 300, 7)):
        if slot == 7:
            blS[7].copy_(blS[0])
        m.run(1, yA[lo:hi], blS, [slot], [0, hi - lo], cS[lo:hi])
    same("prefill split 100|37|163 + restore into slot 7 == one call (core)", cS, cA[:300])
    same("prefill split 100|37|163 + restore into slot 7 == one call (state)", blS[7], blA[0])

    # ---- verify / commit on the post-prefill states (slots 0–2) and slot 3, 4 rows a sequence ----
    st = blA.clone()
    st[3].copy_(bl0[3])
    rec0 = torch.zeros(8, rb, dtype=torch.uint8, device=dev)
    yV = ys(4 * rows)
    cores = {}
    for B, keep in ((1, [2]), (4, [0, 1, 3, 4])):
        M, ss, sl = B * rows, [rows * b for b in range(B + 1)], list(range(B))
        y = yV[:M]
        stv, rec, cv_ = st.clone(), rec0.clone(), emp(M)
        m.verify(y, stv, rec, sl, sl, sl, [0] * B, ss, cv_)
        cores[B] = cv_
        stp, cp_ = st.clone(), emp(M)
        m.run(0, y, stp, sl, ss, cp_)
        same(f"M {M}: verify core == plain", cv_, cp_)
        same(f"M {M}: verify leaves the states", stv, st)
        m.commit(stv, rec, sl, sl, keep)
        stn = st.clone()
        for b in range(B):
            if keep[b]:
                m.run(0, y[ss[b]:ss[b] + keep[b]], stn, [b], [0, keep[b]], emp(keep[b]))
        same(f"M {M}: verify + commit n {keep} == plain on n rows (states)", stv, stn)
        for b in range(B):
            rc_, _, rS, rcv = ref(y[ss[b]:ss[b + 1]], bS(st, b), bC(st, b))
            close(f"M {M} seq {b}: verify core", "core", cv_[ss[b]:ss[b + 1]], rc_)
            if keep[b]:
                _, _, rS, rcv = ref(y[ss[b]:ss[b] + keep[b]], bS(st, b), bC(st, b))
                close(f"M {M} seq {b}: S after commit {keep[b]}", "S", bS(stv, b), rS)
                same(f"M {M} seq {b}: conv state after commit {keep[b]} == torch", bC(stv, b), rcv)
    same("c=1 rows == the same rows at c=4 (verify core)", cores[1], cores[4][:rows])

    # ---- a pending-verify chain (records in place): round 1, round 2 applies round 1's kept rows first, flush ----
    B, M, sl, ss = 4, 4 * rows, [0, 1, 2, 3], [rows * b for b in range(5)]
    n1, n2 = [1, 4, 2, 3], [4, 0, 3, 1]
    y1, y2 = ys(M), ys(M)
    stc, rec = st.clone(), rec0.clone()
    m.verify(y1, stc, rec, sl, sl, sl, [0] * B, ss, emp(M))
    c2 = emp(M)
    m.verify(y2, stc, rec, sl, sl, sl, n1, ss, c2)
    m.commit(stc, rec, sl, sl, n2)
    stq = st.clone()
    for b in range(B):
        m.run(0, y1[ss[b]:ss[b] + n1[b]], stq, [b], [0, n1[b]], emp(n1[b]))
    stq2, cq2 = stq.clone(), emp(M)
    m.run(0, y2, stq2, sl, ss, cq2)
    same(f"pending chain: round 2 core (pending {n1}) == plain", c2, cq2)
    for b in range(B):
        if n2[b]:
            m.run(0, y2[ss[b]:ss[b] + n2[b]], stq, [b], [0, n2[b]], emp(n2[b]))
    same(f"pending chain: flush {n2} == plain on n1 + n2 rows (states)", stc[:B], stq[:B])
    print(f"[delta] gdp worst vs torch fp32 (max|Δ|/max|ref|, mean|Δ|/mean|ref|): " +
          " · ".join(f"{k} {v[0]:.2e}, {v[1]:.2e}" for k, v in worst.items()))

    # ---- P2960 gdp_pf_wide (delta_pfw: a head on 4 CTAs) vs the base prefill (delta_pf): bitwise, then µs ----
    P = "gdp_pf_wide"
    dflt = m.patch_on(P)
    for name, y, ss, sl in (("B 3 300 | 37 | 5 rows (states, states, zero)", yA, ssA, [0, 1, 2]),
                            ("B 4 1 | 2 | 9 | 16 rows", ys(28), cum([1, 2, 9, 16]), [5, 6, 2, 3]),
                            ("B 1 8192 rows", ys(8192), [0, 8192], [4])):
        res = {}
        for on in (False, True):
            m.set_patch(P, on)
            bl, c, o = bl0.clone(), emp(ss[-1]), emp(ss[-1])
            m.run(1, y, bl, sl, ss, c, o)
            res[on] = {"core": c, "o": o, "states": bl}
        for k in ("core", "o", "states"):
            same(f"P2960 on == off, {name}: {k}", res[True][k], res[False][k])
    for T in (2048, 8192):  # 2048: a lane of an 8192-row chunk (P260), one sequence
        y, us = ys(T), {}
        for on in (False, True):
            m.set_patch(P, on)
            us[on] = m.bench(y, bl0.clone(), [0], [0, T], emp(T), 20)
        print(f"[delta] gdp prefill µs, {T} rows B 1 (one layer, 20 calls): P2960 off (delta_pf) {us[False]:.1f} · "
              f"on (delta_pfw) {us[True]:.1f} ({us[False] / us[True]:.2f}×)")
    m.set_patch(P, dflt)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", help="engine/src-like folder: the reference revision's kernels/<family>/ (gdn, kda)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--build-only", action="store_true", help="compile the modules, run nothing")
    a = ap.parse_args()
    src = os.path.join(ROOT, "src")
    fams = [f for f, (k, _) in FAM.items() if os.path.exists(os.path.join(src, k))]
    if len(fams) != 1:
        raise SystemExit(f"[delta] this engine has {len(fams)} delta-rule families ({', '.join(fams) or 'none'})")
    fam = fams[0]
    if fam in NO_OLD:
        mods = {"new": build(fam, "new", [src])}
    else:
        if not a.old or not os.path.exists(os.path.join(a.old, FAM[fam][0])):
            raise SystemExit(f"[delta] --old {a.old}: no {FAM[fam][0]}")
        mods = {"new": build(fam, "new", [src]), "old": build(fam, "old", [os.path.abspath(a.old), src])}
    if a.build_only:
        return
    import model  # server/model.py (ext put server/ on the path): DRAFTS
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    ck = Check()
    {"gdn": gdn, "kda": kda, "gdp": gdp}[fam](mods, gen, ck, model.DRAFTS)
    torch.cuda.synchronize()
    if fam in NO_OLD:
        print(f"[delta] {fam}: {'ALL CHECKS PASS' if ck.bad == 0 else f'{ck.bad} CHECKS FAIL'}")
    else:
        print(f"[delta] {fam}: {'ALL BITWISE EQUAL' if ck.bad == 0 else f'{ck.bad} OUTPUTS DIFFER'}")
    sys.exit(1 if ck.bad else 0)


if __name__ == "__main__":
    main()
