#!/usr/bin/env python3
"""test_delta.py — the delta-rule library (engine/src/kernels/delta: decode / verify / commit, product-form prefill)
against a reference. This engine's own test binding of its delta-rule family (gdn: Qwen, kda: GLM, gdp: Mistral 5
Nano / Flash — the one this engine has):
  gdn, kda  built twice: from this tree, and with the family's kernel files from another revision (--old: a folder laid
            out like engine/src that holds that revision's kernels/<family>/ files, first on the include path). Random
            weights and inputs (no checkpoint); every output of plain, verify, commit and verify-with-pending (core, o,
            S, conv state, records) compared bitwise; then µs of the verify step with pending rows (1 + DRAFTS rows, c=1
            and c=4) and of the commit, old vs new.
  gdp       built once (with --pfc also --old: see below): a torch fp32 form of the fork's GDP (token recurrence, same
            inputs and weights) for prefill and verify rows; bitwise: prefill == dec kind, a prefill split anywhere == one call, a restored
            state blob in another slot continues bit for bit, verify == plain, verify + commit(n) == plain on n rows,
            a pending-verify chain + flush == plain, c=1 rows == the same rows at c=4 (the prefill as the patch
            defaults set it); then P2960 gdp_pf_wide (and P2962 gdp_pf_two where the model has it: delta_pfw at NC 2)
            on vs off (delta_pfw vs delta_pf) bitwise on prefill rows (B 3 300 | 37 | 5, B 4 1 | 2 | 9 | 16, B 1 8192)
            and µs of one call, the lane shape (2048 rows) and 8192 rows. --pf-only PATCH: only that patch's bitwise
            cases and its µs at 8192 rows (the delta_pf arm untimed — its recorded value is the base).
            The shape comes from the binding's shape() when it has one (Mistral 5 Flash: 20 heads, two projection
            buffers as one test row, the log-decay bound −20 — then also the bound itself: verify records' e^g of
            heads driven far below the bound == expf(−20), the others == the unbounded value); else Nano's constants.
            --pf-var: P2964 gdp_pf_cv2 (delta_pfw's conv pairs) on the wide prefill: bits vs delta_pf, µs base / variant.
            P2966 gdp_pf_chunk (where the model has it; the checks above run with it off): delta_pfc.cuh against
            frost_core — cuDNN Frost's chunked prefill (the official Blackwell server path) in torch with its rounding
            points —, judged by the official form's own distance from the fp32 recurrence (mean ≤ ¼, max ≤ ½ of it),
            bitwise batch invariance / splits on the 64-token grid / restore, an off-grid split vs frost_core split the
            same way, µs at 8192 rows. --l1p: the checks up to the bound's (with P4868 gdp_dec_log1p where the
            binding has log_decay: its device g == torch F.softplus's bitwise, the records' e^g == exp(g)). --pfc: only those; with --old (an engine/src-like folder holding the reference
            revision's kernels/delta/ and kernels/gdp/gdp.cu) every output of B 3 / B 4 / B 1 8192 rows / the grid splits
            bitwise the reference build's (a speed change of delta_pfc.cuh keeps the bits).
            --stamp: the -DPLUS_DELTA_STAMP build (delta_stamp.cuh, test only): stage clocks of delta_pfw at 8192 rows
            (recurrence and producers; normal, recurrence alone, producers alone), its bits, its µs.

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


def build(fam, tag, inc, defs=()):
    """The family's binding + kernel file under include roots `inc` (first wins), module <short>_delta_<tag>
    (`defs`: extra -D flags, e.g. the stamp build)."""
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
                                   extra_cuda_cflags=ext.FLAGS + list(defs) + ["-Xcompiler", "-fvisibility=hidden"],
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


# ---- gdp (Mistral 5 Nano: 12 heads 1:1 a rank, 3 updates a token, v 64; the merged projection row y [M, 9264];
# Flash: the binding's shape()) ---------------------------------------------------------------------------------------
GH, GU, GDK, GDV = 12, 3, 128, 64
GQ, GK = GH * GDK, GH * GU * GDK
GQKV, GZ0, GD0, GB0, GN = 8448, 8448, 9216, 9228, 9264
GSB = GH * GDV * GDK * 4  # S bytes of a state blob (then conv [3][8448] bf16)
GLB, GRR, GRB = None, 16, 0  # log-decay lower bound (None: none), record rows, record row bytes (0: not read)


LOG2E = 1.4426950408889634


def frost_scan(x):
    """cuDNN Frost's chunk scan of [..., 64] fp32 values: two warp halves, Hillis–Steele shuffles (each step adds the
    value `off` lanes down, read before the step), then the first half's total added to the second half"""
    h = x.reshape(*x.shape[:-1], 2, 32)
    for off in (1, 2, 4, 8, 16):
        h = torch.cat([h[..., :off], h[..., off:] + h[..., :-off]], -1)
    lo, hi = h[..., 0, :], h[..., 1, :]
    return torch.cat([lo, hi + lo[..., 31:32]], -1)


def frost_inv(M):
    """(I + strict_lower(M))⁻¹ of M [H, 64, 64] bf16 in Frost's blockwise form (common/blockwise_inverse.py): the 8 × 8
    diagonal blocks by Gauss–Jordan rows in fp32 (each update a product then a sum, two roundings) → bf16, then
    8 → 16 → 32 → 64: C ← bf16(bf16(−(D⁻¹·C))·A⁻¹), C the raw M block; fp32 sums of bf16 operands"""
    Mf = M.float()
    X = torch.zeros_like(Mf)
    ar = torch.arange(8, device=M.device)
    for d in range(0, 64, 8):
        Rw = Mf[:, d:d + 8, d:d + 8].clone()
        Rw[:, ar, ar] = 1.0
        for s in range(7):
            sc = -Rw[:, :, s].clone()
            src = Rw[:, s, :s].clone()
            act = (ar > s)[None, :, None]
            Rw[:, :, :s] = torch.where(act, Rw[:, :, :s] + sc[:, :, None] * src[:, None, :], Rw[:, :, :s])
            Rw[:, :, s] = torch.where(act[:, :, 0], sc, Rw[:, :, s])
        X[:, d:d + 8, d:d + 8] = Rw.bfloat16().float()
    for n in (8, 16, 32):
        for d in range(0, 64, 2 * n):
            Di, Ai, C = X[:, d + n:d + 2 * n, d + n:d + 2 * n], X[:, d:d + n, d:d + n], Mf[:, d + n:d + 2 * n, d:d + n]
            Tm = (-(Di @ C)).bfloat16().float()
            X[:, d + n:d + 2 * n, d:d + n] = (Tm @ Ai).bfloat16().float()
    return X.bfloat16()


def frost_core(qn, kn, v, beta, g, S, pos0, scale=128 ** -0.5):
    """One sequence's GDP prefill core in cuDNN Frost's chunked form (the official Blackwell server path: the fork's
    F/gdp.py prefills_in_cudnn → gdp_engine.py's num_householder expansion of kernel/gdn_prefill_f16.py), with its
    rounding points: qn [T,H,128] / kn [T,H,U,128] the l2-normed q / k in fp32 (bf16 here: Frost's l2norm output),
    v [T,H,U,DV] the bf16 conv values, beta [T,H,U] fp32, g [T,H] the log decay (natural log), S [H,DV,128] fp32, pos0
    the absolute position of row 0 (the chunk grid: 64 expanded positions p = 3t + u, blocks of 64 tokens, from the
    sequence's position 0; positions outside the call neutral). Returns o [T,H,DV] bf16, S."""
    T, H, U, DK = kn.shape
    dev_, b16 = kn.device, torch.bfloat16
    qb, kb, vb = qn.bfloat16().float(), kn.bfloat16().float(), v.float()
    g2 = g.float() * LOG2E
    P0, P1 = 3 * pos0, 3 * (pos0 + T)
    S = S.clone().float()
    o = torch.zeros(T, H, v.shape[-1], device=dev_)
    low = torch.tril(torch.ones(64, 64, dtype=torch.bool, device=dev_))
    ar = torch.arange(64, device=dev_)
    blk_cur, Oacc, Qb, ct = None, None, None, None

    def store(blk):
        tok = 64 * blk + ar
        ok = (tok >= pos0) & (tok < pos0 + T)
        o[(tok - pos0)[ok]] = Oacc[:, ok].permute(1, 0, 2)

    for cg in range(P0 // 64, (P1 - 1) // 64 + 1):
        blk, cb = cg // 3, cg % 3
        p = 64 * cg + ar
        t, u = p // 3, p % 3
        ok = (t >= pos0) & (t < pos0 + T)
        ti = (t - pos0).clamp(0, T - 1)
        Kc = torch.where(ok[None, :, None], kb[ti, :, u].permute(1, 0, 2), 0.0)       # [H,64,128]
        Vc = torch.where(ok[None, :, None], vb[ti, :, u].permute(1, 0, 2), 0.0)       # [H,64,DV]
        Bc = torch.where(ok[None, :], beta[ti, :, u].permute(1, 0), 0.0)               # [H,64]
        cs = frost_scan(torch.where((ok & (u == 0))[None, :], g2[ti].permute(1, 0), 0.0))
        cp = torch.exp2(cs)
        Sb = S.bfloat16().float()
        if blk != blk_cur:  # the block's first chunk in the call: Q·S_b once
            if Oacc is not None:
                store(blk_cur)
            blk_cur = blk
            tok = 64 * blk + ar
            tv = (tok >= pos0) & (tok < pos0 + T)
            tt = (tok - pos0).clamp(0, T - 1)
            Qb = torch.where(tv[None, :, None], qb[tt].permute(1, 0, 2), 0.0)
            ct = frost_scan(torch.where(tv[None, :], g2[tt].permute(1, 0), 0.0))
            Oacc = ((Qb @ Sb.transpose(-1, -2)) * torch.exp2(ct)[:, :, None]) * scale
        KK = Kc @ Kc.transpose(-1, -2)
        M = torch.where(low, (KK * torch.exp2(cs[:, :, None] - cs[:, None, :])) * Bc[:, :, None], 0.0).bfloat16()
        Tb = (frost_inv(M).float() * Bc[:, None, :]).bfloat16().float()
        Y = (Vc - ((Kc @ Sb.transpose(-1, -2)) * cp[:, :, None]).bfloat16().float()).bfloat16().float()
        Ua = Tb @ Y
        dU = (Ua * torch.exp2(cs[:, 63:64] - cs)[:, :, None]).bfloat16().float()
        S = S * cp[:, 63][:, None, None] + dU.transpose(-1, -2) @ Kc
        pre = ct[:, (64 * cb - 1) // 3:(64 * cb - 1) // 3 + 1] if cb > 0 else torch.zeros_like(ct[:, :1])
        jm = ar[None, :] <= (3 * ar + 2 - 64 * cb)[:, None]                              # [token, position]
        A = torch.where(jm, ((Qb @ Kc.transpose(-1, -2)) * torch.exp2((ct - pre)[:, :, None] - cs[:, None, :])) * scale,
                        0.0).bfloat16().float()
        Oacc = Oacc + A @ Ua.bfloat16().float()
    store(blk_cur)
    return o.bfloat16(), S


def gdp_shape(m):
    """the binding's shape (a binding without shape(): Nano's constants above)"""
    global GH, GQ, GK, GQKV, GZ0, GD0, GB0, GN, GSB, GLB, GRR, GRB
    if not hasattr(m, "shape"):
        return
    d = m.shape()
    GH, GQKV, GZ0, GD0, GB0, GN = d["H"], d["QKV"], d["Z0"], d["D0"], d["B0"], d["N"]
    GQ, GK, GSB = GH * GDK, GH * GU * GDK, GH * GDV * GDK * 4
    GLB, GRR, GRB = float(d["LB"]), d["REC_ROWS"], d["REC_ROW"]
    assert GQKV == GQ + GK + GH * GU * GDV and GZ0 == GQKV and GB0 == GD0 + GH, "gdp shape"
    print(f"[delta] gdp shape from the binding: {GH} heads, pre-conv {GQKV}, test row {GN}, log-decay bound {GLB}")


def gdp(mods, gen, ck, drafts, pf_only=None, stamp=False, pf_var=False, pfc=False, l1p_only=False, pfc_ab=None):
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    m, old = mods["new"], mods.get("old")
    gdp_shape(m)
    # (a binding with log_decay: P4868 gdp_dec_log1p — the decode policy's softplus log1p(exp), the prefill's log(1 +
    # exp): the dec == prefill contracts below with it off, then both forms against torch at the bound's section)
    l1p = hasattr(m, "log_decay")
    if l1p:
        l1p_dflt = m.patch_on("gdp_dec_log1p")
        m.set_patch("gdp_dec_log1p", False)
    # (a binding with dec_forms(): its official kernels' gate-form patches — Mistral 5 Nano P4876 gdp_dec_cake, P4877
    # gdp_pf_safe — off for every check here: the contracts and torch forms below are the base's; the forms themselves
    # against the official statements: the model's engine/tests/test_gdp_forms.py)
    for n in (list(m.dec_forms()) if hasattr(m, "dec_forms") else []):
        m.set_patch(n, False)
    rows = 4  # a verify round: the last token + 3 MTP drafts (kGdpRecRows)
    cw = rnd(gen, GQKV, 4, sc=0.3).bfloat16()
    A_log = (torch.rand(GH, generator=gen, device=dev) * 2 - 1).bfloat16().float()  # stored bf16 in the checkpoint
    dt = (torch.rand(GH, generator=gen, device=dev) * -6).bfloat16().float()        # slow (≈ −6) … fast (0) decay
    nw = (1 + rnd(gen, GH * GDV, sc=0.1)).bfloat16()
    for mm in mods.values():
        mm.set_weights(cw, A_log, dt, nw)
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
        y[:, GZ0:GZ0 + GH * GDV] = rnd(gen, T, GH * GDV)
        y[:, GD0:GB0] = rnd(gen, T, GH)
        y[:, GB0:GB0 + GH * GU] = rnd(gen, T, GH * GU, sc=1.5)
        return y.bfloat16()

    def log_decay(d):  # the fork's compute_log_decay: −exp(A_log)·softplus(d + dt_bias), clamp_min(lower_bound)
        g = A[None] * F.softplus(d.float() + dt[None])
        return g if GLB is None else g.clamp_min(GLB)

    def conv(y, cv):  # conv + silu (bf16 values) → q [T,H,128], k [T,H,U,128], v [T,H,U,DV], conv state
        T = y.shape[0]
        x = torch.cat([cv, y[:, :GQKV]]).float()
        w = cw.float()
        acc = x[0:T] * w[:, 0]  # bf16 × bf16 products are exact in fp32: the kernel's fma chain, bit for bit
        for i in (1, 2, 3):
            acc = acc + x[i:i + T] * w[:, i]
        c = (acc / (1 + torch.exp(-acc))).bfloat16().float()
        return (c[:, :GQ].view(T, GH, GDK), c[:, GQ:GQ + GK].view(T, GH, GU, GDK), c[:, GQ + GK:].view(T, GH, GU, GDV),
                x[T:T + 3].bfloat16())

    def out_norm(ob, y):  # the gated RMSNorm (mamba2 gate before the norm, group 64) of the bf16 o [T,H,DV] → core
        T = y.shape[0]
        z = y[:, GZ0:GZ0 + GH * GDV].float().view(T, GH, GDV)
        uu = ob.float() * (z * torch.sigmoid(z))
        return (uu * torch.rsqrt((uu * uu).mean(-1, keepdim=True) + 1e-5) * nw.float().view(GH, GDV)).bfloat16()

    def ref_frost(y, S, cv, pos0, calls=None):
        """the official prefill (cuDNN Frost's chunked form, frost_core) of one sequence from absolute position pos0 →
        core, o, S, conv state; calls: the row counts of consecutive calls (default one call)"""
        q, k, v, cvn = conv(y, cv)
        qn = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)  # Frost's l2norm (bf16 inside frost_core)
        kn = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        g = log_decay(y[:, GD0:GB0])
        beta = torch.sigmoid(y[:, GB0:GB0 + GH * GU].float().view(y.shape[0], GH, GU))
        S, outs, r = S.clone().float(), [], 0
        for n in calls or [y.shape[0]]:
            o, S = frost_core(qn[r:r + n], kn[r:r + n], v[r:r + n], beta[r:r + n], g[r:r + n], S, pos0 + r)
            outs.append(o)
            r += n
        ob = torch.cat(outs)
        return out_norm(ob, y).view(y.shape[0], -1), ob.view(y.shape[0], -1), S, cvn

    def ref(y, S, cv):  # the fork's GDP for one sequence in torch fp32 (token recurrence) → core, o, S, conv state
        T = y.shape[0]
        q, k, v, cvn = conv(y, cv)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * GDK ** -0.5
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        eg = torch.exp(log_decay(y[:, GD0:GB0]))
        beta = torch.sigmoid(y[:, GB0:GB0 + GH * GU].float().view(T, GH, GU))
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
        return out_norm(ob, y).view(T, -1), ob.view(T, -1), S, cvn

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
    with open(os.path.join(ROOT, "src", "model", "patches.def")) as f:
        has_pfc = ", gdp_pf_chunk," in f.read()
    pfc_dflt = m.patch_on("gdp_pf_chunk") if has_pfc else False
    if pfc:
        if not has_pfc:
            raise SystemExit("[delta] --pfc: this model has no gdp_pf_chunk patch")
        return gdp_pfc(m, ys, emp, bl0, bS, bC, ref, ref_frost, ck, same, pfc_dflt, stamp, old, pfc_ab)
    if has_pfc:  # the checks below are the recurrent prefill's (delta_pf / delta_pfw): P2966 off for them
        m.set_patch("gdp_pf_chunk", False)
    if stamp:
        return gdp_stamp(m, ys, emp, bl0, same, pf_only)
    if pf_var:
        return gdp_pf_var(m, ys, cum, emp, bl0, same, yA, ssA)
    if pf_only:
        return gdp_pf_wide(m, ys, cum, emp, bl0, same, yA, ssA, [pf_only], (8192,), base_us=False)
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

    # ---- the log-decay bound (a policy with kDecayLB): e^g as the verify records it, 4 rows of one sequence. Even
    # heads' decay input +100 (g ≤ −exp(−1)·94 < −34 for every A_log, dt_bias drawn above: far below the bound), odd
    # heads' as drawn. Clamped: e^g == fp32 expf(−20) (torch's exp of the fp32 −20 on this GPU: both libdevice expf —
    # bitwise expected; the unbounded value would be < 1e-15); the others: torch's exp of the unbounded g within 1e-5
    # relative (the kernel's softplus is log(1 + e^x) — the fork's kernels' form —, torch's log1p(e^x): a few ulp
    # apart at small e^x), all > expf(−20).
    # P4868 (a binding with log_decay): both forms through the verify records as above (the e^g that differ from torch's
    # exp(g) counted — torch.exp is not libdevice expf bit for bit: 12-31 unit-u1 1 of 40 with g bitwise equal; the
    # official e^g is FLA's tl.exp, outside P4868), and g itself (log_decay: the policy's device function on 2^20 inputs
    # — the decay input over [−110, 40] with the threshold's and the bound's edges) == the fork's compute_log_decay in
    # torch fp32 bitwise (P4868's form); the off form (log(1 + e^x)) against the same: the elements that differ
    for on in ((False, True) if l1p else (None,)):
        if GLB is None:
            break
        if on is not None:
            m.set_patch("gdp_dec_log1p", on)
        yb = ys(rows)
        yb[:, GD0:GB0:2] = 100.0
        stb, recb = st.clone(), rec0.clone()
        m.verify(yb, stb, recb, [0], [0], [0], [0], [0, rows], emp(rows))
        eg = torch.stack([recb[0, t * GRB:t * GRB + 4 * GH].view(torch.float32) for t in range(rows)])  # [rows, GH]
        lb_v = torch.exp(torch.tensor(GLB, dtype=torch.float32, device=dev))
        g = log_decay(yb[:, GD0:GB0])
        clamped = g <= GLB
        ok_c = bool(clamped[:, 0::2].all()) and torch.equal(eg[clamped].view(torch.int32),
                                                            lb_v.expand(int(clamped.sum())).contiguous().view(torch.int32))
        free = ~clamped
        er = ((eg[free].double() - torch.exp(g[free]).double()).abs() / torch.exp(g[free]).double())
        ok_f = bool((er <= 1e-5).all()) and bool((eg[free] > lb_v).all())
        if not (ok_c and ok_f):
            ck.bad += 1
        tag = "" if on is None else f" (P4868 {'on' if on else 'off'})"
        print(f"[delta] gdp log-decay bound {GLB}{tag}: {int(clamped.sum())} clamped e^g == expf({GLB}) bitwise {ok_c} · "
              f"{int(free.sum())} unclamped within 1e-5 of torch's exp(g), above the bound "
              f"{ok_f} (max rel {float(er.max()) if er.numel() else 0.0:.1e}, differ "
              f"{int((eg[free] != torch.exp(g[free])).sum())}) · {'ok' if ok_c and ok_f else 'FAIL'}")
    if l1p:
        n = 1 << 20
        x = torch.cat([torch.linspace(-110.0, 40.0, n - 4096, device=dev),
                       torch.tensor([19.999998, 20.0, 20.000002, -20.0, 0.0, -0.0, -87.5, -103.9], device=dev).repeat(512)])
        x = x[torch.randperm(n, device=dev)].contiguous()
        dtb, Ah = dt.contiguous(), A.contiguous()
        ref = (Ah.repeat(n // GH + 1)[:n] * F.softplus(x + dtb.repeat(n // GH + 1)[:n])).clamp_min(GLB)
        gn, go = m.log_decay(x, dtb, Ah, True), m.log_decay(x, dtb, Ah, False)
        ok = torch.equal(gn.view(torch.int32), ref.view(torch.int32))
        nd, ndn = int((go != ref).sum()), int((gn != ref).sum())
        if not ok:
            ck.bad += 1
        print(f"[delta] gdp P4868 log decay on {n} inputs: decode policy (log1p) == the fork's torch F.softplus g "
              f"bitwise {ok} ({ndn} differ) · log(1 + exp) form differs in {nd} ({nd / n:.3%}) · {'ok' if ok else 'FAIL'}")
        m.set_patch("gdp_dec_log1p", l1p_dflt)
    if l1p_only:
        return

    # ---- P2960 gdp_pf_wide (delta_pfw: a head on 4 CTAs), P2962 gdp_pf_two (on 2) vs the base prefill (delta_pf) ----
    gdp_pf_wide(m, ys, cum, emp, bl0, same, yA, ssA, None, (2048, 8192), base_us=True)
    if has_pfc:
        gdp_pfc(m, ys, emp, bl0, bS, bC, ref, ref_frost, ck, same, pfc_dflt)  # (restores its default)


def gdp_pfc(m, ys, emp, bl0, bS, bC, ref, ref_frost, ck, same, dflt, stamp=False, old=None, ab=None):
    """P2966 gdp_pf_chunk (delta_pfc.cuh: cuDNN Frost's chunked form on mma.sync) against the torch form of the same
    rounding points (frost_core), judged against the official form's own distance from exact arithmetic (frost_core vs
    the fp32 token recurrence, the same rows): one 64-token block from the same state (the kernel's own state before it,
    every block of 8192 rows) — mean ≤ 1/16 and max ≤ 1× of it: the same rounding points, only sum orders and ex2 / rsqrt
    approximations differ, so nearly every element is equal and the largest differences are single bf16 roundings that
    fell the other way (o is bf16: one ulp of a large element is ~2⁻⁸ of max|o|) —; whole sequences (B 3: 300 rows at 0, 37 at 100, 5 from zero; B 1 8192 rows) — mean ≤ ½,
    max ≤ 1× of it: two bit-different evaluations of a rounded recurrence drift apart over a long sequence (a bf16
    rounding that falls the other way changes later state) toward the form's own noise, never beyond it. Then bitwise: a
    sequence alone == in a batch, calls split at multiples of 64 tokens (the grid from position 0) == one call (core, o,
    S, conv state), a restored state blob continues bit for bit; an off-grid split against frost_core split the same
    way; µs at 8192 rows B 1 (one layer). stamp (the --stamp build): the phase clocks of one 8192-row call, its µs.
    old (--old: the module built with the reference revision's kernels first on the include path): every output of the
    cases below (B 3, B 4 with odd offsets, B 1 8192 rows, the grid splits with a restore) bitwise the reference's — a
    speed change of delta_pfc.cuh keeps the bits. ab (--pfc-ab PATCH): only that patch off vs on in this module — the
    --old cases bitwise, then µs of both arms (interleaved, 20 calls each, twice)."""
    m.set_patch("gdp_pf_chunk", True)
    if ab:
        return gdp_pfc_ab(m, ys, emp, bl0, same, ab, dflt)
    if stamp:
        env = ext.nm.env("DSTAMP")
        T = 8192
        y = ys(T)
        m.run(1, y, bl0.clone(), [4], [0, T], emp(T), emp(T))
        for mode in ("0", "1", "2", "3", "4"):  # normal · math alone · prep alone · prep loads only · prep math only
            print(f"[delta] stamp gdp_pf_chunk mode {mode}:", flush=True)
            os.environ[env] = mode
            m.run(1, y, bl0.clone(), [4], [0, T], emp(T), emp(T))
        del os.environ[env]
        us = m.bench(y, bl0.clone(), [0], [0, T], emp(T), 20)
        print(f"[delta] gdp prefill µs, stamped gdp_pf_chunk, {T} rows B 1 (one layer, 20 calls): {us:.1f}")
        m.set_patch("gdp_pf_chunk", dflt)
        return

    def rel(a, r):
        d = (a.float() - r.float()).abs()
        return (d.mean() / r.float().abs().mean().clamp_min(1e-30)).item(), \
            (d.max() / r.float().abs().max().clamp_min(1e-30)).item()

    def judge(what, kern, frost, rec, fm_=0.5, fx_=1.0, got=None):
        km, kx = got if got else rel(kern, frost)
        fm, fx = rel(frost, rec) if got is None else (frost, rec)
        ok = km <= fm_ * fm and kx <= fx_ * fx
        if not ok:
            ck.bad += 1
        print(f"[delta] gdp_pf_chunk {what}: kernel vs frost mean {km:.2e} max {kx:.2e} · frost vs fp32 recurrence "
              f"mean {fm:.2e} max {fx:.2e} (limits {fm_:g}×, {fx_:g}×: {'ok' if ok else 'FAIL'})")

    def call(y, seqs, bl, mm=None):  # seqs: (rows, pos0, slot) a sequence → core, o, blobs
        ss = [0]
        for T, _, _ in seqs:
            ss.append(ss[-1] + T)
        c, o = emp(ss[-1]), emp(ss[-1])
        (mm or m).run(1, y, bl, [sl for _, _, sl in seqs], ss, c, o, [p0 for _, p0, _ in seqs])
        return c, o, ss

    # ---- against the torch forms: B 3 (300 rows at 0 from a state, 37 rows at 100 from a state, 5 rows from zero),
    # B 1 8192 rows at 0 ----
    for name, seqs in (("B 3", [(300, 0, 0), (37, 100, 1), (5, 0, 2)]), ("B 1 8192", [(8192, 0, 4)])):
        y = ys(sum(T for T, _, _ in seqs))
        bl = bl0.clone()
        c, o, ss = call(y, seqs, bl)
        for i, (T, p0, sl) in enumerate(seqs):
            lo, hi = ss[i], ss[i + 1]
            fc, fo, fS, fcv = ref_frost(y[lo:hi], bS(bl0, sl), bC(bl0, sl), p0)
            rc, ro, rS, _ = ref(y[lo:hi], bS(bl0, sl), bC(bl0, sl))
            tag = f"{name} seq {i} ({T} rows at {p0})"
            judge(f"{tag} o", o[lo:hi], fo, ro)
            judge(f"{tag} core", c[lo:hi], fc, rc)
            judge(f"{tag} S", bS(bl, sl), fS, rS)
            same(f"gdp_pf_chunk {tag}: conv state == torch", bC(bl, sl), fcv)
    # ---- one block from the same state: every 64-token block of 8192 rows from the kernel's own state before it (its
    # calls split on the grid are one call's bits: checked below) ----
    T = 8192
    y = ys(T)
    bl = bl0.clone()
    agg = {k: [0.0, 0.0, 0.0, 0.0] for k in ("o", "S")}  # Σ kernel mean, max kernel max, Σ frost mean, max frost max
    for blk in range(T // 64):
        lo = 64 * blk
        S_in, C_in = bS(bl, 4).clone(), bC(bl, 4).clone()
        c, o = emp(64), emp(64)
        m.run(1, y[lo:lo + 64], bl, [4], [0, 64], c, o, [lo])
        _, fo, fS, _ = ref_frost(y[lo:lo + 64], S_in, C_in, lo)
        _, ro, rS, _ = ref(y[lo:lo + 64], S_in, C_in)
        for k, kv, fv, rv in (("o", o, fo, ro), ("S", bS(bl, 4), fS, rS)):
            km, kx = rel(kv, fv)
            fm, fx = rel(fv, rv)
            a = agg[k]
            a[0], a[1], a[2], a[3] = a[0] + km, max(a[1], kx), a[2] + fm, max(a[3], fx)
    nb = T // 64
    for k, a in agg.items():
        judge(f"one block from the same state ({nb} blocks of 8192 rows: mean of means, max of maxes) {k}", None,
              a[2] / nb, a[3], 1 / 16, 1.0, got=(a[0] / nb, a[1]))
    # ---- bitwise: alone == batched; split on the grid == one call; restore into another slot ----
    yB, blB, bl1 = ys(300 + 37 + 5), bl0.clone(), bl0.clone()
    cB, oB, _ = call(yB, [(300, 0, 0), (37, 100, 1), (5, 0, 2)], blB)
    c1, o1, _ = call(yB[300:337], [(37, 100, 1)], bl1)
    same("gdp_pf_chunk seq 1 alone == in the B 3 call (core)", c1, cB[300:337])
    same("gdp_pf_chunk seq 1 alone == in the B 3 call (o)", o1, oB[300:337])
    same("gdp_pf_chunk seq 1 alone == in the B 3 call (state)", bl1[1], blB[1])
    for p0, parts in ((0, [192, 64, 128]), (128, [64, 256, 64])):
        T = sum(parts)
        y = ys(T)
        blo = bl0.clone()
        co, oo, _ = call(y, [(T, p0, 0)], blo)
        bls, cs_, os_, r = bl0.clone(), emp(T), emp(T), 0
        for k, n in enumerate(parts):
            sl = 0 if k < len(parts) - 1 else 7
            if sl == 7:
                bls[7].copy_(bls[0])
            m.run(1, y[r:r + n], bls, [sl], [0, n], cs_[r:r + n], os_[r:r + n], [p0 + r])
            r += n
        tag = f"{' | '.join(map(str, parts))} rows at {p0} (last in slot 7)"
        same(f"gdp_pf_chunk split {tag} == one call (core)", cs_, co)
        same(f"gdp_pf_chunk split {tag} == one call (o)", os_, oo)
        same(f"gdp_pf_chunk split {tag} == one call (state)", bls[7], blo[0])
    # ---- off the grid: 100 | 37 | 163 rows at 0 against frost_core split the same way ----
    y = ys(300)
    bls, cs_, os_, r = bl0.clone(), emp(300), emp(300), 0
    for n in (100, 37, 163):
        m.run(1, y[r:r + n], bls, [0], [0, n], cs_[r:r + n], os_[r:r + n], [r])
        r += n
    fc, fo, fS, _ = ref_frost(y, bS(bl0, 0), bC(bl0, 0), 0, calls=[100, 37, 163])
    rc, ro, rS, _ = ref(y, bS(bl0, 0), bC(bl0, 0))
    judge("off-grid split 100 | 37 | 163 o", os_, fo, ro)
    judge("off-grid split 100 | 37 | 163 S", bS(bls, 0), fS, rS)
    # ---- --old: bitwise the reference revision's kernel (same inputs, both modules) ----
    def vs_old():
        old.set_patch("gdp_pf_chunk", True)
        for name, seqs in (("B 3 300@0 | 37@100 | 5@0 (states, states, zero)", [(300, 0, 0), (37, 100, 1), (5, 0, 2)]),
                           ("B 4 1@0 | 9@70 | 130@1 | 64@128", [(1, 0, 5), (9, 70, 6), (130, 1, 3), (64, 128, 7)]),
                           ("B 1 8192@0", [(8192, 0, 4)])):
            y = ys(sum(T for T, _, _ in seqs))
            r = {}
            for k, mm in (("new", m), ("old", old)):
                bl = bl0.clone()
                c, o, _ = call(y, seqs, bl, mm)
                r[k] = (c, o, bl)
            for i, k in enumerate(("core", "o", "states")):
                same(f"gdp_pf_chunk new == old, {name}: {k}", r["new"][i], r["old"][i])
        for p0, parts in ((0, [192, 64, 128]), (128, [64, 256, 64])):
            T = sum(parts)
            y = ys(T)
            r = {}
            for k, mm in (("new", m), ("old", old)):
                bls, cs_, os_, rr = bl0.clone(), emp(T), emp(T), 0
                for q, n in enumerate(parts):
                    sl = 0 if q < len(parts) - 1 else 7
                    if sl == 7:
                        bls[7].copy_(bls[0])
                    mm.run(1, y[rr:rr + n], bls, [sl], [0, n], cs_[rr:rr + n], os_[rr:rr + n], [p0 + rr])
                    rr += n
                r[k] = (cs_, os_, bls)
            tag = f"{' | '.join(map(str, parts))} rows at {p0} (last in slot 7)"
            for i, k in enumerate(("core", "o", "states")):
                same(f"gdp_pf_chunk new == old, split {tag}: {k}", r["new"][i], r["old"][i])
    if old is not None:
        vs_old()
    # ---- µs: 8192 rows B 1 at 0 (the recurrent prefill not timed: its recorded value) ----
    T = 8192
    us = m.bench(ys(T), bl0.clone(), [0], [0, T], emp(T), 20)
    print(f"[delta] gdp prefill µs, {T} rows B 1 (one layer, 20 calls): gdp_pf_chunk {us:.1f}")
    m.set_patch("gdp_pf_chunk", dflt)


def gdp_pfc_ab(m, ys, emp, bl0, same, P, dflt):
    """--pfc-ab P: P2966's chunked prefill with patch P off vs on (the same module) — every --old case bitwise (B 3, B 4
    with odd offsets, B 1 8192 rows, the grid splits with a restore: core, o, states), then µs at 8192 rows B 1 (one
    layer): off, on, off, on (20 calls each)"""
    def call(y, seqs, bl):
        ss = [0]
        for T, _, _ in seqs:
            ss.append(ss[-1] + T)
        c, o = emp(ss[-1]), emp(ss[-1])
        m.run(1, y, bl, [sl for _, _, sl in seqs], ss, c, o, [p0 for _, p0, _ in seqs])
        return c, o, bl
    p_dflt = m.patch_on(P)
    for name, seqs in (("B 3 300@0 | 37@100 | 5@0 (states, states, zero)", [(300, 0, 0), (37, 100, 1), (5, 0, 2)]),
                       ("B 4 1@0 | 9@70 | 130@1 | 64@128", [(1, 0, 5), (9, 70, 6), (130, 1, 3), (64, 128, 7)]),
                       ("B 1 8192@0", [(8192, 0, 4)])):
        y = ys(sum(T for T, _, _ in seqs))
        r = {}
        for on in (False, True):
            m.set_patch(P, on)
            r[on] = call(y, seqs, bl0.clone())
        for i, k in enumerate(("core", "o", "states")):
            same(f"gdp_pf_chunk {P} on == off, {name}: {k}", r[True][i], r[False][i])
    for p0, parts in ((0, [192, 64, 128]), (128, [64, 256, 64])):
        T = sum(parts)
        y = ys(T)
        r = {}
        for on in (False, True):
            m.set_patch(P, on)
            bls, cs_, os_, rr = bl0.clone(), emp(T), emp(T), 0
            for q, n in enumerate(parts):
                sl = 0 if q < len(parts) - 1 else 7
                if sl == 7:
                    bls[7].copy_(bls[0])
                m.run(1, y[rr:rr + n], bls, [sl], [0, n], cs_[rr:rr + n], os_[rr:rr + n], [p0 + rr])
                rr += n
            r[on] = (cs_, os_, bls)
        tag = f"{' | '.join(map(str, parts))} rows at {p0} (last in slot 7)"
        for i, k in enumerate(("core", "o", "states")):
            same(f"gdp_pf_chunk {P} on == off, split {tag}: {k}", r[True][i], r[False][i])
    T = 8192
    y = ys(T)
    us = {False: [], True: []}
    for on in (False, True, False, True):
        m.set_patch(P, on)
        us[on].append(m.bench(y, bl0.clone(), [0], [0, T], emp(T), 20))
    print(f"[delta] gdp prefill µs, {T} rows B 1 (one layer, 20 calls, twice interleaved): gdp_pf_chunk {P} off "
          f"{' / '.join(f'{u:.1f}' for u in us[False])} · on {' / '.join(f'{u:.1f}' for u in us[True])}")
    m.set_patch(P, p_dflt)
    m.set_patch("gdp_pf_chunk", dflt)


def gdp_pf_wide(m, ys, cum, emp, bl0, same, yA, ssA, pats, rows, base_us):
    """each wide prefill patch in `pats` (None: every one the model has) on vs all off (delta_pf): bitwise on three B
    cases, then µs of one call at `rows` (the delta_pf arm too if base_us)"""
    with open(os.path.join(ROOT, "src", "model", "patches.def")) as f:
        pdef = f.read()
    have = [P for P in ("gdp_pf_wide", "gdp_pf_two") if f", {P}," in pdef]
    pats = have if pats is None else pats
    dflt = {P: m.patch_on(P) for P in have}
    cases = (("B 3 300 | 37 | 5 rows (states, states, zero)", yA, ssA, [0, 1, 2]),
             ("B 4 1 | 2 | 9 | 16 rows", ys(28), cum([1, 2, 9, 16]), [5, 6, 2, 3]),
             ("B 1 8192 rows", ys(8192), [0, 8192], [4]))

    def only(P):  # P on (None: all off)
        for q in dflt:
            m.set_patch(q, q == P)
    for P in pats:
        for name, y, ss, sl in cases:
            res = {}
            for on in (False, True):
                only(P if on else None)
                bl, c, o = bl0.clone(), emp(ss[-1]), emp(ss[-1])
                m.run(1, y, bl, sl, ss, c, o)
                res[on] = {"core": c, "o": o, "states": bl}
            for k in ("core", "o", "states"):
                same(f"{P} on == off, {name}: {k}", res[True][k], res[False][k])
    for T in rows:  # 2048: a lane of an 8192-row chunk (P260), one sequence
        y, us = ys(T), {}
        for P in ([None] if base_us else []) + list(pats):
            only(P)
            us[P] = m.bench(y, bl0.clone(), [0], [0, T], emp(T), 20)
        line = " · ".join(f"{P} on (delta_pfw) {us[P]:.1f}" + (f" ({us[None] / us[P]:.2f}×)" if base_us else "")
                          for P in pats)
        base = f"off (delta_pf) {us[None]:.1f} · " if base_us else "delta_pf not timed (its recorded value) · "
        print(f"[delta] gdp prefill µs, {T} rows B 1 (one layer, 20 calls): {base}{line}")
    for q, v in dflt.items():
        m.set_patch(q, v)


def gdp_pf_var(m, ys, cum, emp, bl0, same, yA, ssA):
    """--pf-var: the delta_pfw variant (P2964 gdp_pf_cv2, if the model has it) on the model's wide prefill (gdp_pf_two if
    on by default, else gdp_pf_wide): bitwise delta_pf (all wide patches off) on the three B cases, then µs of the base
    wide form and the variant (same process, same node) at 8192 rows B 1"""
    with open(os.path.join(ROOT, "src", "model", "patches.def")) as f:
        pdef = f.read()
    names = [P for P in ("gdp_pf_wide", "gdp_pf_two", "gdp_pf_cv2") if f", {P}," in pdef]
    dflt = {P: m.patch_on(P) for P in names}
    base = "gdp_pf_two" if dflt.get("gdp_pf_two") else "gdp_pf_wide"
    arms = [a for a in ((), ("gdp_pf_cv2",)) if all(P in names for P in a)]

    def setp(on):
        for q in names:
            m.set_patch(q, q in on)
    cases = (("B 3 300 | 37 | 5 rows (states, states, zero)", yA, ssA, [0, 1, 2]),
             ("B 4 1 | 2 | 9 | 16 rows", ys(28), cum([1, 2, 9, 16]), [5, 6, 2, 3]),
             ("B 1 8192 rows", ys(8192), [0, 8192], [4]))

    def call(on, y, ss, sl):
        setp(on)
        bl, c, o = bl0.clone(), emp(ss[-1]), emp(ss[-1])
        m.run(1, y, bl, sl, ss, c, o)
        return {"core": c, "o": o, "states": bl}
    for name, y, ss, sl in cases:
        ref = call((), y, ss, sl)
        for a in arms:
            r = call((base,) + a, y, ss, sl)
            for k in ("core", "o", "states"):
                same(f"{'+'.join((base,) + a)} == delta_pf, {name}: {k}", r[k], ref[k])
    T = 8192
    y, us = ys(T), {}
    for a in arms:
        setp((base,) + a)
        us[a] = m.bench(y, bl0.clone(), [0], [0, T], emp(T), 20)
    b0 = us[()]
    print(f"[delta] gdp prefill µs, {T} rows B 1 (one layer, 20 calls): " +
          " · ".join(f"{'+'.join((base,) + a)} {us[a]:.1f} ({b0 / us[a]:.3f}×)" for a in arms))
    for q, v in dflt.items():
        m.set_patch(q, v)


def gdp_stamp(m, ys, emp, bl0, same, pf_only):
    """--stamp (the -DPLUS_DELTA_STAMP build: delta_stamp.cuh): each wide prefill patch the model has (or PATCH) at 8192
    rows B 1, the binding's run printing the cycle stamps ([dstamp] lines) in mode 0 (normal; outputs bitwise the
    delta_pf call), 1 (the recurrence alone) and 2 (the producers alone), each after a warm call; then µs of the stamped
    kernel in mode 0 (20 calls, no copy-out) against the default build's recorded value"""
    with open(os.path.join(ROOT, "src", "model", "patches.def")) as f:
        pdef = f.read()
    have = [P for P in ("gdp_pf_wide", "gdp_pf_two") if f", {P}," in pdef]
    pats = [pf_only] if pf_only else have
    dflt = {P: m.patch_on(P) for P in have}
    env = ext.nm.env("DSTAMP")
    T, y = 8192, ys(8192)

    def call(P):
        for q in dflt:
            m.set_patch(q, q == P)
        bl, c, o = bl0.clone(), emp(T), emp(T)
        m.run(1, y, bl, [4], [0, T], c, o)
        return {"core": c, "o": o, "states": bl}
    base = call(None)
    for P in pats:
        for mode in (0, 1, 2):
            os.environ[env] = str(mode)
            print(f"[delta] stamp {P} mode {mode} (warm call, then the stamped one):", flush=True)
            call(P)
            r = call(P)
            os.environ.pop(env)
            if mode == 0:
                for k in ("core", "o", "states"):
                    same(f"stamp build {P} mode 0 == delta_pf, B 1 8192 rows: {k}", r[k], base[k])
        for q in dflt:
            m.set_patch(q, q == P)
        us = m.bench(y, bl0.clone(), [0], [0, T], emp(T), 20)
        print(f"[delta] gdp prefill µs, stamped kernel {P} mode 0, 8192 rows B 1 (one layer, 20 calls): {us:.1f}")
    for q, v in dflt.items():
        m.set_patch(q, v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", help="engine/src-like folder: the reference revision's kernels/<family>/ (gdn, kda; gdp "
                    "with --pfc: its kernels/gdp/gdp.cu and kernels/delta/ — the chunked prefill bitwise the reference)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--build-only", action="store_true", help="compile the modules, run nothing")
    ap.add_argument("--pf-only", metavar="PATCH", help="gdp: only PATCH's (gdp_pf_wide, gdp_pf_two) bitwise cases vs "
                    "delta_pf and its µs at 8192 rows; the delta_pf arm untimed (its recorded value)")
    ap.add_argument("--stamp", action="store_true", help="gdp: the cycle-stamp build of delta_pfw (delta_stamp.cuh) at "
                    "8192 rows: stage clocks of the recurrence and producers (modes: normal, recurrence alone, producers "
                    "alone), its bits vs delta_pf, its µs")
    ap.add_argument("--pf-var", action="store_true", help="gdp: the delta_pfw variant patch (gdp_pf_cv2) on the model's "
                    "wide prefill: bits vs delta_pf, µs of base and variant at 8192 rows")
    ap.add_argument("--pfc", action="store_true", help="gdp: only P2966 gdp_pf_chunk (cuDNN Frost's chunked form): "
                    "against its torch form, bitwise batch / grid-split / restore, µs at 8192 rows")
    ap.add_argument("--pfc-ab", metavar="PATCH", help="gdp --pfc: only PATCH off vs on in the same module (a same-bits "
                    "speed patch of the chunked prefill): the --old cases bitwise, µs of both arms")
    ap.add_argument("--l1p", action="store_true", help="gdp: the plain / verify / commit checks and the log-decay "
                    "bound's (P4868 gdp_dec_log1p both ways where the binding has it), no prefill-form sections")
    a = ap.parse_args()
    src = os.path.join(ROOT, "src")
    fams = [f for f, (k, _) in FAM.items() if os.path.exists(os.path.join(src, k))]
    if len(fams) != 1:
        raise SystemExit(f"[delta] this engine has {len(fams)} delta-rule families ({', '.join(fams) or 'none'})")
    fam = fams[0]
    if fam in NO_OLD:
        mods = {"new": build(fam, "stamp", [src], ["-DPLUS_DELTA_STAMP"]) if a.stamp else build(fam, "new", [src])}
        if a.old:  # gdp --pfc: the reference revision's delta kernels (bitwise check of a speed change)
            if not os.path.exists(os.path.join(a.old, FAM[fam][0])):
                raise SystemExit(f"[delta] --old {a.old}: no {FAM[fam][0]}")
            mods["old"] = build(fam, "old", [os.path.abspath(a.old), src])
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
    if fam == "gdp":
        gdp(mods, gen, ck, model.DRAFTS, a.pf_only, a.stamp, a.pf_var, a.pfc or bool(a.pfc_ab), a.l1p, a.pfc_ab)
    else:
        {"gdn": gdn, "kda": kda}[fam](mods, gen, ck, model.DRAFTS)
    torch.cuda.synchronize()
    if fam in NO_OLD:
        print(f"[delta] {fam}: {'ALL CHECKS PASS' if ck.bad == 0 else f'{ck.bad} CHECKS FAIL'}")
    else:
        print(f"[delta] {fam}: {'ALL BITWISE EQUAL' if ck.bad == 0 else f'{ck.bad} OUTPUTS DIFFER'}")
    sys.exit(1 if ck.bad else 0)


if __name__ == "__main__":
    main()
