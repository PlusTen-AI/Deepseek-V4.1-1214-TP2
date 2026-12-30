#!/usr/bin/env python3
"""test_attn.py — the attention family (kernels/attn: csa.cu K3, indexer.cu K4) against tools/ref/attn_ref.py on one GPU
(random inputs, no weights; the reference runs the official ops on CUDA), then one ms each.

  python3 engine/tests/test_attn.py [--only rope,qrope,kv,cmp,attn,idx,ms] [--build]

Cases (one line each: `same` / `DIFF n` / a measured error; exit 1 on a DIFF where bits are required):
  rope   csa_rope_tables vs model.py freqs_cis (θ 1e4 plain, θ 1.6e5 YaRN, pos − 1) at positions 0 … 1,048,575: bits
  qrope  csa_q_rope vs apply_rotary_emb on 32 heads: bits
  kv     csa_kv_rows (no norm) vs RoPE → act_quant in place → Fp8x32 bytes: bits; with kv_norm: values differing (the
         sum of squares' order — counted, not required); csa_ring_store rows: bits
  cmp    csa_compress ratio 2 / 1 over 2,601 positions as one call, 1,000-row chunks and decode steps of 1 … 6 rows with
         rejected verify rows redone: the three runs' bytes identical (required); against the official one-call prefill
         (compress_prefill): bytes differing (RMSNorm / wk sum order — counted)
  attn   csa_attn decode at M 1 / 24 / 48 (pieces 5 / 2 / 1): the same row's bits in every call (required); decode and
         prefill vs the fp64 reference (max |Δ| / max |o|, reported); padding rows 0
  idx    idx_q_prep bytes vs the reference (required); scores vs the reference's scores_tree — model.py's bf16 form (bits, required); lists vs
         the rule on the kernel's own scores (required): ratio 2, ratio 1 with layer 20's blocks, layer 24's candidate
         mode, U ≤ 512 rows
  pf     P4612 csa_pf (the prefill kind in Pico's form) against the current prefill kernel (k_pf) and the fp64 reference
         (rows with list blocks, short lists, window only, a replay floor): the error of each (reported; required: the
         new within 2 × the old's + 1e-3), a row's bits the same in any call (required), padding rows 0; P4613 idx_pf (the
         prefill score form) == k_score bitwise (scores, layer 20's block maxima, lists; two sequences in one pass, rows
         of ≤ 512 entries among them; required)
  mspf   csa_attn prefill 4096 rows at 128K, P4612 off / on (the kernel alone; error vs fp64 on 16 rows); the indexer's
         prefill pass of 1024 rows at 128K (ratio 2; ratio 1 + blocks): scores alone and the whole pass, P4613 off / on
  pf32   P4619 csa_pf32 (a CTA a row over the 32 heads) == P4612 bitwise (rows with list blocks, short lists, window
         only, a replay floor, 560 rows of ratio 1 with its 528-row and 100-400 calls; required), a row's bits the same in
         any call and padding rows 0 (P4619, P4620; required); P4620 csa_pf32x (exact running max) vs the fp64 reference
         beside P4612's: max |Δ| / max |o| and each row's (reported)
  mspf32 csa_attn prefill 4096 rows at 0 and at 128K: P4612 / P4619 / P4620 ms (the kernel alone), P4619 == P4612 on
         all rows (required), the error vs fp64 on 16 rows
  pfstag P4961 csa_pf_stag (the staggered head groups) == the plain form bitwise (P4619; o and P4760's xh; the pf32
         cases, a part of the rows + padding; required); the xh form's ms at 4096 rows @0 / @128K off / on
  pfpair P4962 cq_pair (P4960's 64-head rows as one call, xh) == the two halves' calls bitwise (P4961 off / on;
         required); ms at 2048 rows @0 / @128K: two calls vs the pair, P4961 off / on (not in the default list)
  pfsel  P4915 idx_pf_sel (the prefill plain pass by the sampled bound) == the dense path: lists and counts bitwise
         (required) at 128K (1024 rows, every 7th row's scores all tied) and two sequences + padding in 64-row passes;
         the pass ms off / on at 128K and 32K (1024 rows, the engine's 512 MiB workspace)
  pfcsel P4963 idx_pf_csel (under P4915: k_t0x / k_csel512) == k_t0s / k_csels: lists and counts bitwise (required,
         the pfsel cases); the pass ms off / on at 128K and 32K (not in the default list)
  pftail P4964 idx_pf_cand: layer 24's candidate pass at 128K (1024 rows) by P4615's kernels (k_score_d / k_score
         forms) == the base path: lists and counts bitwise (required); the pass ms (not in the default list)
  pfcand P4916 idx_cand_all: layer 24's candidate pass at 12K (600 rows, all blocks candidates) == the plain pass
         (lists and counts bitwise, required); its ms off / on
  idxdec P4615 idx_dec (decode-kind passes: 256-entry score chunks, k_dsel selection) against the base, patch off vs on:
         scores (and block maxima, candidate counts) and lists bitwise — ratio 2 (two sequences, one of them dense, and
         padding rows), ratio 1 with layer 20's blocks, candidate mode at 40,000 (2048 blocks, a partial newest block)
         at M 6 and 24 (required); then in CUDA graphs (20 passes a graph, µs a pass) at 8K with the served max_pos
         bucket 16,383, M 6 / 24: the pass (q prep + idx_run) off / on, and its scores alone off / on
  decprof (diagnostic, not in the default list) the decode kernel's time by phase: tests/bind/attnprof_k.cu's copy of
         k_dec with clock stamps and knock-outs at 8K, M 6 / 24 (the copy's bits == csa_attn's; graph µs of each)
  deckeys P4616 dec_keys: decode bits off vs on (window + compressed and window only at 70,001, M 6; 8K M 24 — M rows,
         one row a call, padded to 30 and 48 rows; padding rows 0), then at 8K M 6 / 24 graph µs off / on; with decprof
         also each part alone and the stamped copy on P4616's policy (decprof's report)
  p4907  P4907 dec_qrope: decode bits vs the base (csa_q_rope then csa_attn) — window + compressed at 70,001 M 6,
         window only, 8K M 24, lists < 512 at 300; M rows, one row a call, padded to 12 / 30 / 48 rows; padding rows 0
         (required); then at 8K M 6 / 24 graph µs: q_rope + attn (the base step) vs attn on the unrotated q
  ms     csa_attn decode M 6 / 24, prefill 4096 rows; idx_run decode M 6 / 24 at 128K and 1M (ratio 2 and 1 + blocks,
         candidate mode); one 64-row prefill pass at 128K; csa_compress / csa_kv_rows decode M 24 — CUDA events, median
         of 20 after 3
"""
import argparse
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "ref"))
import attn_ref as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only", default="rope,qrope,kv,cmp,attn,idx,idxdec,idx2,deckeys,p4907,pf,pf32,mspf,pfsel,pfcand,ms")  # (+ xh: P4760)
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--ab-base", action="store_true", help="p4907: also time the base attention (logged on C–D)")
ap.add_argument("--cases", default="", help="p4907: only these bit cases (indices; a re-run after a failure)")
ap.add_argument("--bits-only", action="store_true", help="idxdec: the bit checks only (no graph µs)")
a = ap.parse_args()
m = ext.load("attn", ["src/kernels/attn/csa.cu", "src/kernels/attn/p4612_csa_pf.cu", "src/kernels/attn/p4619_csa_pf32.cu",
                     "src/kernels/attn/indexer.cu", "src/model/patches.cc"])
PROF_SRC = ["tests/bind/attnprof_k.cu", "src/kernels/attn/p4612_csa_pf.cu", "src/model/patches.cc"]  # (decprof)
if a.build:
    if "decprof" in a.only.split(","):
        ext.load("attnprof", PROF_SRC)
    print("[attn] built")
    sys.exit(0)
ONLY = set(a.only.split(","))
dev = "cuda"
I32, U8, F32, BF16 = torch.int32, torch.uint8, torch.float32, torch.bfloat16
E = torch.empty(0, device=dev)
EI = torch.empty(0, dtype=I32, device=dev)
fail = 0
g = torch.Generator(device=dev).manual_seed(1214)


def say(name, msg, ok=True):
    global fail
    if not ok:
        fail += 1
    print(f"[attn] {name:28s} {msg}")


def bits(x, y):  # differing elements (bitwise)
    if x.dtype in (torch.float32, torch.int32):
        return int((x.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).sum())
    if x.dtype in (torch.bfloat16, torch.float16):
        return int((x.contiguous().view(torch.int16) != y.contiguous().view(torch.int16)).sum())
    return int((x != y).sum())


def rnd(*shape, scale=1.0, dtype=BF16):
    return (torch.randn(*shape, generator=g, device=dev) * scale).to(dtype)


def rows_of(seqs):
    """seqs [(slot, p0, n[, wlo_floor])] → CsaRow [M, 6], idxsel::Seq [B, 4] (rows relative to the call)"""
    rows, sq = [], []
    for s in seqs:
        slot, p0, n = s[:3]
        floor = s[3] if len(s) > 3 else 0
        r0 = len(rows)
        for i in range(n):
            p = p0 + i
            rows.append([p, slot, r0, p0, p0 + n - 1, max(0, p - 127, floor)])
        if slot >= 0:
            sq.append([slot, p0, r0, n])
    return (torch.tensor(rows, dtype=I32, device=dev),
            torch.tensor(sq, dtype=I32, device=dev) if sq else torch.empty(0, 4, dtype=I32, device=dev))


def tables(rows):
    M = rows.size(0)
    t = [torch.zeros(M, 32, 2, dtype=F32, device=dev) for _ in range(3)]
    m.rope_tables(rows, *t)
    return t  # win, cmp, grp


FW, FC = {}, {}


def fcis(n, yarn):
    d = FC if yarn else FW
    if n not in d:
        d.clear()
        d[n] = A.freqs_cis(n, yarn, dev)
    return d[n]


def timeit(fn):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(a.reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


# ---------------------------------------------------------------------------------------------------------------- rope
if "rope" in ONLY:
    pos = [0, 1, 2, 127, 128, 4095, 65535, 65536, 131071, 524287, 1048575]
    rows, _ = rows_of([(0, p, 1) for p in pos])
    win, cmp, grp = tables(rows)
    fw, fc = A.freqs_cis(max(pos) + 1, False, dev), A.freqs_cis(max(pos) + 1, True, dev)
    pt = torch.tensor(pos, device=dev)
    say("rope win", f"{'same' if not bits(win, torch.view_as_real(fw[pt])) else 'DIFF'}", not bits(win, torch.view_as_real(fw[pt])))
    say("rope cmp", f"{'same' if not bits(cmp, torch.view_as_real(fc[pt])) else 'DIFF'}", not bits(cmp, torch.view_as_real(fc[pt])))
    pg = (pt - 1).clamp_min(0)
    say("rope grp (pos − 1)", f"{'same' if not bits(grp, torch.view_as_real(fc[pg])) else 'DIFF'}",
        not bits(grp, torch.view_as_real(fc[pg])))
    del fw, fc

# ---------------------------------------------------------------------------------------------------------------- qrope
if "qrope" in ONLY:
    pos0 = 70001
    rows, _ = rows_of([(0, pos0, 8)])
    _, cmp, _ = tables(rows)
    q = rnd(8, 32 * 512, scale=2.0)
    qk = q.clone()
    m.q_rope(qk, 32, rows, cmp)
    fc = A.freqs_cis(pos0 + 8, True, dev)[pos0:pos0 + 8]
    qr = A.rope(q.view(1, 8, 32, 512), fc)[0].reshape(8, -1)
    n = bits(qk, qr)
    say("q_rope 32 heads", "same" if not n else f"DIFF {n}", not n)

# ---------------------------------------------------------------------------------------------------------------- kv
if "kv" in ONLY:
    M, pos0 = 300, 1000
    rows, _ = rows_of([(0, pos0, M)])
    win, cmp, _ = tables(rows)
    kv = rnd(M, 512, scale=3.0)
    st = torch.zeros(M, 528, dtype=U8, device=dev)
    m.kv_rows(kv, E, rows, cmp, st)
    fc = A.freqs_cis(pos0 + M, True, dev)[pos0:pos0 + M]
    ref, _ = A.window_rows(kv.unsqueeze(0), None, fc)
    n = bits(st, ref)
    say("kv rows (no norm) bytes", "same" if not n else f"DIFF {n}", not n)
    normw = rnd(512, scale=0.3) + 1
    m.kv_rows(kv, normw, rows, cmp, st)
    _, vref = A.window_rows(kv.unsqueeze(0), normw, fc)
    n = bits(A.fp8x32_decode(st), vref)
    say("kv rows (kv_norm) values", f"{n} of {vref.numel()} differ (sum-of-squares order; not required)")
    ring = torch.zeros(1, m.kWinRing, 528, dtype=U8, device=dev)
    m.ring_store(st, rows, ring)
    ps = torch.arange(pos0 + M - m.kWinRing, pos0 + M, device=dev)
    n = bits(ring[0, ps % m.kWinRing], st[ps - pos0])
    say("ring store (last kWinRing rows)", "same" if not n else f"DIFF {n}", not n)

# ---------------------------------------------------------------------------------------------------------------- cmp
if "cmp" in ONLY:
    S = 2601
    normw, wk, knorm = rnd(512, scale=0.3) + 1, rnd(128, 512, scale=512 ** -0.5), rnd(128, scale=0.3) + 1
    fc = A.freqs_cis(S + 2, True, dev)
    for ratio in (2, 1):
        kvs = torch.randn(S, 1024, generator=g, device=dev) * 2
        kv1 = rnd(S, 512, scale=2.0)
        nent = S // ratio
        gg = torch.Generator().manual_seed(5)
        steps, p = [], 0
        while p < S:
            mm = min(int(torch.randint(1, 7, (1,), generator=gg)), S - p)
            keep = int(torch.randint(1, mm, (1,), generator=gg)) if mm > 2 and int(torch.randint(0, 2, (1,), generator=gg)) else mm
            steps.append((p, mm, keep))
            p += keep
        plans = {"one call": [(0, S, S)], "chunks 1000": [(p, min(1000, S - p), min(1000, S - p)) for p in range(0, S, 1000)],
                 "decode steps": steps}
        outs = {}
        for name, plan in plans.items():
            comp = torch.zeros(1, nent + 8, 288, dtype=U8, device=dev)
            keys = torch.zeros(1, nent + 8, 68, dtype=U8, device=dev)
            state = torch.zeros(1, m.kCsaStateFloats, dtype=F32, device=dev)
            for p0, mm, keep in plan:
                rows, _ = rows_of([(0, p0, mm)])
                _, cmp, grp = tables(rows)
                x2, x1 = kvs[p0:p0 + mm].clone(), kv1[p0:p0 + mm].clone()
                if keep < mm:  # rejected drafts: other inputs (redone by the next step)
                    x2[keep:] = torch.randn(mm - keep, 1024, generator=g, device=dev)
                    x1[keep:] = rnd(mm - keep, 512)
                m.compress(ratio, x2 if ratio == 2 else E, x1 if ratio == 1 else E.to(BF16), normw, wk, knorm, rows,
                           cmp, grp, comp, keys, state)
            outs[name] = (comp[0, :nent].clone(), keys[0, :nent].clone())
        base = outs["one call"]
        for name in ("chunks 1000", "decode steps"):
            n = bits(outs[name][0], base[0]) + bits(outs[name][1], base[1])
            say(f"compress r{ratio} {name}", "same as one call" if not n else f"DIFF {n}", not n)
        cr, kr = A.compress_prefill(kvs, kv1, ratio, normw, wk, knorm, fc)
        say(f"compress r{ratio} vs official",
            f"comp bytes {bits(base[0], cr)} / {cr.numel()}, key bytes {bits(base[1], kr)} / {kr.numel()} differ "
            "(RMSNorm / wk sum order; not required)")


# ---------------------------------------------------------------------------------------------------------------- attn
def attn_setup(P, M, ratio=2, comp_on=True, floor=0):
    """slot 0 with P positions of history (ring + compressed rows), a step of M rows at P …"""
    ring = torch.zeros(1, m.kWinRing, 528, dtype=U8, device=dev)
    if P > 0:  # (P = 0: a first chunk, no history)
        hist_rows, _ = rows_of([(0, P - m.kWinRing, m.kWinRing)])
        _, hc, _ = tables(hist_rows)
        hst = torch.zeros(m.kWinRing, 528, dtype=U8, device=dev)
        m.kv_rows(rnd(m.kWinRing, 512, scale=2.0), E, hist_rows, hc, hst)
        m.ring_store(hst, hist_rows, ring)
    nent = (P + M) // ratio
    comp, cvals = A.fp4x16_row(rnd(nent + 8, 512, scale=2.0))
    comp = comp.unsqueeze(0).contiguous()
    rows, _ = rows_of([(0, P, M, floor)])
    _, cmp, _ = tables(rows)
    st = torch.zeros(M, 528, dtype=U8, device=dev)
    m.kv_rows(rnd(M, 512, scale=2.0), E, rows, cmp, st)
    idx = torch.full((M, 512), -1, dtype=I32, device=dev)
    cnt = torch.zeros(M, dtype=I32, device=dev)
    for r in range(M):
        U = (P + r + 1) // ratio
        k = min(512, U)
        sel = torch.randperm(U, generator=torch.Generator().manual_seed(r))[:k].sort().values
        idx[r, :k] = sel.to(dev)
        cnt[r] = k
    q = rnd(M, 32 * 512)
    sink = torch.randn(32, generator=g, device=dev)
    return dict(ring=ring, comp=comp if comp_on else E.to(U8), cvals=cvals, rows=rows, cs=cmp, st=st,
                idx=idx if comp_on else EI, cnt=cnt if comp_on else EI, q=q, sink=sink, P=P, M=M)


def attn_call(S, sel, pad=0, prefill=False, q=None, q_raw=False):
    """rows sel (a contiguous range of S's step) as one call with `pad` padding rows after them; their o (q: instead of
    S's; q_raw: P4907's unrotated q)"""
    k0, k1 = sel
    n = k1 - k0
    rows = S["rows"][k0:k1].clone()
    rows[:, 2] -= k0  # r0 relative to the call's pointers (advanced by k0)
    if pad:
        rows = torch.cat([rows, torch.tensor([[0, -1, 0, 0, 0, 0]] * pad, dtype=I32, device=dev)])
    M = n + pad

    def ext_(t):  # the step's tensor from row k0, padded to M rows
        x = t[k0:k1]
        return torch.cat([x, torch.zeros(pad, *x.shape[1:], dtype=x.dtype, device=dev)]) if pad else x.contiguous()
    o = torch.zeros(M, 32 * 512, dtype=BF16, device=dev)
    ws = torch.zeros(max(1, m.attn_ws_bytes(M) // 4), dtype=F32, device=dev)
    idx = ext_(S["idx"]) if S["idx"].numel() else EI
    cnt = ext_(S["cnt"]) if S["cnt"].numel() else EI
    m.attn(ext_(S["q"] if q is None else q), S["st"][k0:], S["ring"], S["comp"], idx, cnt, S["sink"], ext_(S["cs"]), o,
           rows, prefill, ws, q_raw)
    return o


def attn_ref_rows(S, sel=None):
    """fp64 reference of every row (or of the rows `sel`) → bf16 o after the inverse RoPE (the kernel's output form)"""
    P, M = S["P"], S["M"]
    win_vals = {}
    st_vals = A.fp8x32_decode(S["st"])
    ring_vals = A.fp8x32_decode(S["ring"][0])
    fc = A.freqs_cis(P + M, True, dev)[P:P + M]
    out = torch.zeros(M, 32, 512, dtype=BF16, device=dev)
    for r in (range(M) if sel is None else sel):
        p = P + r
        lo = max(0, p - 127, int(S["rows"][r, 5]))
        ws = [st_vals[t - P] if t >= P else ring_vals[t % m.kWinRing] for t in range(lo, p + 1)]
        keys = torch.stack(ws)
        if S["cnt"].numel():
            k = int(S["cnt"][r])
            keys = torch.cat([keys, S["cvals"][S["idx"][r, :k].long()]])
        o = A.attention_ref(S["q"][r].view(32, 512), keys, S["sink"]).to(BF16)
        out[r] = A.rope(o.view(1, 1, 32, 512), fc[r:r + 1], inverse=True)[0, 0]
    return out.view(M, -1), win_vals


if "attn" in ONLY:
    for comp_on in (True, False):
        S = attn_setup(70001, 6, comp_on=comp_on)
        tag = "window+cmp" if comp_on else "window only"
        o6 = attn_call(S, (0, 6))                 # 6 rows: pieces 5
        o1 = torch.cat([attn_call(S, (r, r + 1)) for r in range(6)])     # one row a call: pieces 5
        o24 = attn_call(S, (0, 6), pad=18)[:6]    # pieces 2
        o48 = attn_call(S, (0, 6), pad=42)        # pieces 1
        n = bits(o1, o6) + bits(o24, o6) + bits(o48[:6], o6)
        say(f"attn {tag} decode M 1/6/24/48", "same bits" if not n else f"DIFF {n}", not n)
        npad = int((o48[6:] != 0).sum())
        say(f"attn {tag} padding rows", "0" if not npad else f"DIFF {npad}", not npad)
        ref, _ = attn_ref_rows(S)
        scale = ref.float().abs().max().item()
        e_dec = (o6.float() - ref.float()).abs().max().item() / scale
        op = attn_call(S, (0, 6), prefill=True)
        e_pf = (op.float() - ref.float()).abs().max().item() / scale
        say(f"attn {tag} vs fp64", f"decode {e_dec:.2e}, prefill {e_pf:.2e} (max |Δ| / max |o|; bf16 P as official)")

# ---------------------------------------------------------------------------------------------------------------- idx
def idx_setup(ratio, P, M, n_extra=8):
    nent = (P + M) // ratio + n_extra
    keys, kvals = A.fp4x32_row(rnd(nent, 128, scale=2.0))
    rows, seqs = rows_of([(0, P, M)])
    _, cmp, _ = tables(rows)
    qi, wp = rnd(M, 32 * 128, scale=2.0), rnd(M, 32, scale=4.0)
    q = torch.zeros(M, 32, 68, dtype=U8, device=dev)
    w = torch.zeros(M, 32, dtype=F32, device=dev)
    m.idx_q_prep(qi, wp, rows, cmp, q, w)
    return dict(keys=keys.unsqueeze(0).contiguous(), kvals=kvals, rows=rows, seqs=seqs, cs=cmp, qi=qi, wp=wp, q=q, w=w,
                P=P, M=M, ratio=ratio)


def idx_run(S, cand=EI, blocks=EI, pass_rows=None, prefill=False):
    M = S["M"]
    max_pos = S["P"] + M - 1
    idx = torch.zeros(M, 512, dtype=I32, device=dev)
    cnt = torch.zeros(M, dtype=I32, device=dev)
    wsb = m.idx_ws_bytes(S["ratio"], blocks.numel() > 0, cand.numel() > 0, M, max_pos, pass_rows or M)
    ws = torch.zeros(wsb, dtype=U8, device=dev)
    m.idx_run(S["ratio"], S["keys"], S["q"], S["w"], S["rows"], S["seqs"], max_pos, cand, blocks, idx, cnt, ws,
              prefill=prefill)
    return idx, cnt


def idx_kernel_scores(S, cand=EI, blocks=False):
    M, ratio = S["M"], S["ratio"]
    U = (S["P"] + M) // ratio
    ld = (min(U, 16384) if cand.numel() else U) + 4
    L = torch.full((M, ld), float("nan"), dtype=F32, device=dev)
    Lb = torch.full((M, (U + 7) // 8 + 4), float("nan"), dtype=F32, device=dev) if blocks else E
    nc = torch.zeros(M, dtype=I32, device=dev) if cand.numel() else EI
    m.idx_scores(ratio, S["keys"], S["q"], S["w"], S["rows"], S["P"] + M - 1, cand, 0, M, L, Lb, nc)
    return L, Lb, nc


if "idx" in ONLY:
    # queries
    S = idx_setup(2, 9000, 6)
    fc = A.freqs_cis(9006, True, dev)[9000:9006]
    qr, qv, wr = A.idx_q(S["qi"].view(6, 32, 128), S["wp"], fc)
    n = bits(S["q"], qr) + bits(S["w"], wr)
    say("idx q prep bytes, w", "same" if not n else f"DIFF {n}", not n)
    S["qv"] = qv
    # ratio 2: scores and lists (U 4500 … 4503) and a short row set (U ≤ 512)
    L, _, _ = idx_kernel_scores(S)
    bad = 0
    for r in range(6):
        U = (9000 + r + 1) // 2
        ref = A.scores_tree(qv[r:r + 1], wr[r:r + 1], S["kvals"][:U])[0]
        bad += bits(L[r, :U], ref)
    say("idx scores r2 vs model.py bf16 form", "same bits" if not bad else f"DIFF {bad}", not bad)
    idx, cnt = idx_run(S)
    bad = 0
    for r in range(6):
        U = (9000 + r + 1) // 2
        want = A.topk_rule(L[r, :U].cpu(), U)
        bad += int(idx[r, :int(cnt[r])].tolist() != want) + int(int(cnt[r]) != len(want))
    say("idx lists r2 (rule on kernel scores)", "same" if not bad else f"DIFF {bad}", not bad)
    Ss = idx_setup(2, 700, 6)
    idx, cnt = idx_run(Ss)
    bad = sum(int(idx[r, :int(cnt[r])].tolist() != list(range((700 + r + 1) // 2))) for r in range(6))
    say("idx U ≤ 512 rows: every entry", "same" if not bad else f"DIFF {bad}", not bad)
    # ratio 1 at 40,000: layer 20 (lists + blocks), then layer 24's candidate mode
    S20 = idx_setup(1, 40000, 6)
    fc = A.freqs_cis(40006, True, dev)[40000:40006]
    _, qv20, w20 = A.idx_q(S20["qi"].view(6, 32, 128), S20["wp"], fc)
    L20, Lb20, _ = idx_kernel_scores(S20, blocks=True)
    blocks = torch.zeros(6, 2048, 2, dtype=I32, device=dev)
    idx, cnt = idx_run(S20, blocks=blocks)
    bad_l = bad_b = 0
    for r in range(6):
        U = 40000 + r + 1
        bad_l += int(idx[r, :int(cnt[r])].tolist() != A.topk_rule(L20[r, :U].cpu(), U))
        bad_b += int(blocks[r, :, 1].tolist() != A.blocks_rule(L20[r, :U].cpu(), U))
    say("idx lists r1 (layer 20)", "same" if not bad_l else f"DIFF {bad_l}", not bad_l)
    say("idx blocks (layer 20)", "same" if not bad_b else f"DIFF {bad_b}", not bad_b)
    S24 = dict(S20)
    S24["qi"], S24["wp"] = rnd(6, 32 * 128, scale=2.0), rnd(6, 32, scale=4.0)
    S24["q"], S24["w"] = torch.zeros_like(S20["q"]), torch.zeros_like(S20["w"])
    m.idx_q_prep(S24["qi"], S24["wp"], S24["rows"], S24["cs"], S24["q"], S24["w"])
    _, qv24, w24 = A.idx_q(S24["qi"].view(6, 32, 128), S24["wp"], fc)
    Lc, _, nc = idx_kernel_scores(S24, cand=blocks)
    idx, cnt = idx_run(S24, cand=blocks)
    bad_s = bad_l = 0
    for r in range(6):
        U = 40000 + r + 1
        bl = blocks[r, :, 1].tolist()
        ents = [b * 8 + e for b in bl for e in range(8) if b * 8 + e < U]
        ref = A.scores_tree(qv24[r:r + 1], w24[r:r + 1], S24["kvals"][torch.tensor(ents, device=dev)])[0]
        bad_s += bits(Lc[r, :len(ents)], ref) + int(int(nc[r]) != len(ents))
        sc = Lc[r, :len(ents)].cpu()
        want = A.cand_select_rule(lambda es, sc=sc: sc, U, bl)  # (called with the same compact order)
        bad_l += int(idx[r, :int(cnt[r])].tolist() != want)
    say("idx scores candidate mode (24)", "same bits" if not bad_s else f"DIFF {bad_s}", not bad_s)
    say("idx lists candidate mode (24)", "same" if not bad_l else f"DIFF {bad_l}", not bad_l)

# ---------------------------------------------------------------------------------------------------------------- idxdec
def graph_us(fn, n=20):
    """fn captured n times in one CUDA graph, µs a call: median of --reps replays"""
    fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(n):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(a.reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return 1000.0 * statistics.median(ts) / n


def idx_multi(ratio, segs):
    """a call of several sequences (slot, p0, n) and padding rows (slot −1): keys of both slots, q prep'd"""
    rows, seqs = rows_of(segs)
    M = rows.size(0)
    maxp = int(rows[:, 0].max())
    nent = (maxp + 1) // ratio + 8
    kb, _ = A.fp4x32_row(rnd(2 * nent, 128, scale=2.0))
    _, cmp, _ = tables(rows)
    qi, wp = rnd(M, 32 * 128, scale=2.0), rnd(M, 32, scale=4.0)
    q = torch.zeros(M, 32, 68, dtype=U8, device=dev)
    w = torch.zeros(M, 32, dtype=F32, device=dev)
    m.idx_q_prep(qi, wp, rows, cmp, q, w)
    return dict(keys=kb.view(2, nent, 68).contiguous(), q=q, w=w, rows=rows, seqs=seqs, P=maxp + 1 - M, M=M,
                ratio=ratio, qi=qi, wp=wp, cs=cmp)


def dec_both(fn):
    m.patch("idx_dec", False)
    x0 = fn()
    m.patch("idx_dec", True)
    x1 = fn()
    m.patch("idx_dec", False)
    return x0, x1


def nb(x, y):
    return sum(bits(u, v) for u, v in zip(x, y))


if "idxdec" in ONLY:
    # ratio 2: two sequences (slot 1 at U ≤ 512: dense rows) and padding rows; scores and lists
    S = idx_multi(2, [(0, 30000, 6), (1, 700, 3), (-1, 0, 2)])
    (L0, _, _), (L1, _, _) = dec_both(lambda: idx_kernel_scores(S))
    U = [(int(S["rows"][r, 0]) + 1) // 2 if int(S["rows"][r, 1]) >= 0 else 0 for r in range(S["M"])]
    ns = sum(bits(L0[r, :u], L1[r, :u]) for r, u in enumerate(U) if u > 512)
    l0, l1 = dec_both(lambda: idx_run(S))
    nl = nb(l0, l1)
    say("P4615 r2 scores / lists (2 seqs, dense, pad)", "same bits" if not (ns or nl) else f"DIFF {ns} / {nl}",
        not (ns or nl))
    # ratio 1 at 12,000 (layer 20: lists + blocks, every block), then candidate mode at 40,000 (2048 blocks: the base's
    # layer-20 pass — its U is past the k_dsel bound) at M 6 and 24
    S1 = idx_multi(1, [(0, 12000, 6), (1, 300, 2)])
    blk = lambda: torch.zeros(S1["M"], 2048, 2, dtype=I32, device=dev)  # noqa: E731
    (b0, b1) = (blk(), blk())
    m.patch("idx_dec", False)
    j0 = idx_run(S1, blocks=b0)
    m.patch("idx_dec", True)
    j1 = idx_run(S1, blocks=b1)
    m.patch("idx_dec", False)
    n1 = nb(j0, j1) + bits(b0, b1)
    say("P4615 r1 lists + blocks (layer 20)", "same bits" if not n1 else f"DIFF {n1}", not n1)
    for Mc in (6, 24):
        Sc = idx_setup(1, 40000, Mc)
        bl = torch.zeros(Mc, 2048, 2, dtype=I32, device=dev)
        idx_run(Sc, blocks=bl)  # (P > 16,384 entries: the base path either way)
        (Lc0, _, c0), (Lc1, _, c1) = dec_both(lambda: idx_kernel_scores(Sc, cand=bl))
        nsc = bits(c0, c1) + sum(bits(Lc0[r, :int(c0[r])], Lc1[r, :int(c0[r])]) for r in range(Mc))
        k0, k1 = dec_both(lambda: idx_run(Sc, cand=bl))
        nc_ = nb(k0, k1)
        say(f"P4615 cand (24) scores / lists M {Mc}", "same bits" if not (nsc or nc_) else f"DIFF {nsc} / {nc_}",
            not (nsc or nc_))
        del Sc
    del S, S1
    # graphs at 8K, the served bucket
    MAXP = 16383
    for M in (() if a.bits_only else (6, 24)):
        Si = {r: idx_setup(r, 8192, M) for r in (2, 1)}
        bl = torch.zeros(M, 2048, 2, dtype=I32, device=dev)
        idx = torch.zeros(M, 512, dtype=I32, device=dev)
        cnt = torch.zeros(M, dtype=I32, device=dev)
        for tag, ratio, cand, blkm in (("r2", 2, False, False), ("r1+blocks", 1, False, True), ("cand", 1, True, False)):
            Sx = Si[ratio]
            wsb = torch.zeros(m.idx_ws_bytes(ratio, blkm, cand, M, MAXP, M), dtype=U8, device=dev)
            ld = (min(MAXP + 1, 16384) if cand else (MAXP + 1) // ratio) + 4
            Lx = torch.zeros(M, ld, dtype=F32, device=dev)
            Lbx = torch.zeros(M, ld // 8 + 4, dtype=F32, device=dev) if blkm else E
            ncx = torch.zeros(M, dtype=I32, device=dev) if cand else EI

            def ipass():
                m.idx_q_prep(Sx["qi"], Sx["wp"], Sx["rows"], Sx["cs"], Sx["q"], Sx["w"])
                m.idx_run(ratio, Sx["keys"], Sx["q"], Sx["w"], Sx["rows"], Sx["seqs"], MAXP, bl if cand else EI,
                          bl if blkm else EI, idx, cnt, wsb)

            def iscore():
                m.idx_scores(ratio, Sx["keys"], Sx["q"], Sx["w"], Sx["rows"], MAXP, bl if cand else EI, 0, M, Lx, Lbx, ncx)
            t = {}
            for on in (False, True):
                m.patch("idx_dec", on)
                t[on] = (graph_us(ipass), graph_us(iscore))
            m.patch("idx_dec", False)
            say(f"us idx pass {tag} M {M} 8K", f"base {t[False][0]:.1f} → P4615 {t[True][0]:.1f} µs (scores alone "
                f"{t[False][1]:.1f} → {t[True][1]:.1f})")
        del Si

# ---------------------------------------------------------------------------------------------------------------- idx2
# P4950 idx_fuse (one launch from the raw query inputs), P4951 idx_dsel16 (k_dsel's two-pass selection): lists, counts
# (and layer 20's blocks) bitwise against the base decode pass (P4615), the fused pass's fp32 scores against k_score_d's;
# then graph µs at 8K (bucket 16,383) M 6 / 24 of each arm's pass
IDX_ARMS = (("base", False, False), ("P4951", False, True), ("P4950", True, False))


def idx_run2(S, cand=EI, blocks=EI, raw=False, L=None, maxp=None):
    M = S["M"]
    max_pos = S["P"] + M - 1 if maxp is None else maxp
    idx = torch.full((M, 512), 7, dtype=I32, device=dev)
    cnt = torch.full((M,), 7, dtype=I32, device=dev)
    wsb = m.idx_ws_bytes(S["ratio"], blocks.numel() > 0, cand.numel() > 0, M, max_pos, M)
    ws = torch.zeros(wsb, dtype=U8, device=dev)
    kw = {}
    if raw:
        kw.update(qi=S["qi"], wp=S["wp"], cs=S["cs"])
    if L is not None:
        kw["test_L"] = L
    m.idx_run(S["ratio"], S["keys"], S["q"], S["w"], S["rows"], S["seqs"], max_pos, cand, blocks, idx, cnt, ws, **kw)
    return idx, cnt


def idx_arms(fn, arms=IDX_ARMS):
    out = {}
    for name, fz, d16 in arms:
        m.patch("idx_fuse", fz), m.patch("idx_dsel16", d16)
        out[name] = fn(fz)
    m.patch("idx_fuse", False), m.patch("idx_dsel16", False)
    return out


if "idx2" in ONLY:
    m.patch("idx_dec", True)  # (P4615, the default — idxdec's dec_both leaves it off: P4950 / P4951 sit on its path)
    def check(tag, outs, extra=""):
        b = outs["base"]
        res = [f"{k} {nb(v, b)}" for k, v in outs.items() if k != "base"]
        bad = sum(nb(v, b) for k, v in outs.items() if k != "base")
        say(tag, ("same bits " if not bad else "DIFF ") + " · ".join(res) + extra, not bad)

    # ratio 2: two sequences (slot 1 at U ≤ 512: dense rows) and padding rows, U ≈ 15,000 (P4615's bound)
    S = idx_multi(2, [(0, 30000, 6), (1, 700, 3), (-1, 0, 2)])
    U = [(int(S["rows"][r, 0]) + 1) // 2 if int(S["rows"][r, 1]) >= 0 else 0 for r in range(S["M"])]
    check("P4950/51 r2 lists (2 seqs, dense, pad)", idx_arms(lambda fz: idx_run2(S, raw=fz)))
    m.patch("idx_fuse", True)
    Lf = torch.full((S["M"], 16384 + 4), float("nan"), dtype=F32, device=dev)
    idx_run2(S, raw=True, L=Lf)
    m.patch("idx_fuse", False)
    L0, _, _ = idx_kernel_scores(S)
    ns = sum(bits(Lf[r, :u], L0[r, :u]) for r, u in enumerate(U) if u > 512)
    say("P4950 r2 scores vs k_score_d", "same bits" if not ns else f"DIFF {ns}", not ns)
    # every key the same: every score of a row tied — the top 512 is entries 0 … 511
    St = idx_multi(2, [(0, 9000, 6)])
    St["keys"][:] = St["keys"][0, 0].clone()
    o = idx_arms(lambda fz: idx_run2(St, raw=fz))
    first = sum(int(o["P4950"][0][r].tolist() != list(range(512))) for r in range(6))
    check("P4950/51 all scores tied", o, f" · P4950 lists = 0 … 511: {'yes' if not first else f'NO ({first})'}")
    fail += first > 0
    # ratio 1 at 12,000 (layer 20: lists + blocks), two sequences
    S1 = idx_multi(1, [(0, 12000, 6), (1, 300, 2)])

    def r1(fz):
        b = torch.full((S1["M"], 2048, 2), 7, dtype=I32, device=dev)
        i, c = idx_run2(S1, blocks=b, raw=fz)
        return i, c, b
    check("P4950/51 r1 lists + blocks (layer 20)", idx_arms(r1))
    # candidate mode at 40,000 (2048 blocks, a partial newest block) M 6 and 24
    for Mc in (6, 24):
        Sc = idx_setup(1, 40000, Mc)
        bl = torch.zeros(Mc, 2048, 2, dtype=I32, device=dev)
        idx_run(Sc, blocks=bl)  # (P > 16,384 entries: the base path)
        Sc["seqs"] = Sc["seqs"]
        check(f"P4950/51 cand (24) lists M {Mc}", idx_arms(lambda fz: idx_run2(Sc, cand=bl, raw=fz)))
        m.patch("idx_fuse", True)
        Lf = torch.full((Mc, 16384 + 4), float("nan"), dtype=F32, device=dev)
        idx_run2(Sc, cand=bl, raw=True, L=Lf)
        m.patch("idx_fuse", False)
        Lc0, _, c0 = idx_kernel_scores(Sc, cand=bl)
        ns = sum(bits(Lf[r, :int(c0[r])], Lc0[r, :int(c0[r])]) for r in range(Mc))
        say(f"P4950 cand scores vs k_score_d M {Mc}", "same bits" if not ns else f"DIFF {ns}", not ns)
        del Sc
    del S, S1, St
    # graphs at 8K, the served bucket: the pass (q prep + idx_run; P4950: idx_run on the raw inputs) of each arm
    MAXP = 16383
    for M in (6, 24):
        Si = {r: idx_setup(r, 8192, M) for r in (2, 1)}
        bl = torch.zeros(M, 2048, 2, dtype=I32, device=dev)
        idx_run(Si[1], blocks=bl)  # layer 20's blocks at 8K (every block)
        idx = torch.zeros(M, 512, dtype=I32, device=dev)
        cnt = torch.zeros(M, dtype=I32, device=dev)
        for tag, ratio, cand, blkm in (("r2", 2, False, False), ("r1+blocks", 1, False, True), ("cand", 1, True, False)):
            Sx = Si[ratio]
            wsb = torch.zeros(m.idx_ws_bytes(ratio, blkm, cand, M, MAXP, M), dtype=U8, device=dev)
            blo = torch.zeros(M, 2048, 2, dtype=I32, device=dev)
            t = {}
            for name, fz, d16 in IDX_ARMS:
                m.patch("idx_fuse", fz), m.patch("idx_dsel16", d16)
                kw = dict(qi=Sx["qi"], wp=Sx["wp"], cs=Sx["cs"]) if fz else {}

                def ipass(fz=fz, kw=kw):
                    if not fz:
                        m.idx_q_prep(Sx["qi"], Sx["wp"], Sx["rows"], Sx["cs"], Sx["q"], Sx["w"])
                    m.idx_run(ratio, Sx["keys"], Sx["q"], Sx["w"], Sx["rows"], Sx["seqs"], MAXP, bl if cand else EI,
                              blo if blkm else EI, idx, cnt, wsb, **kw)
                t[name] = graph_us(ipass)
            m.patch("idx_fuse", False), m.patch("idx_dsel16", False)
            say(f"us idx2 pass {tag} M {M} 8K", " · ".join(f"{k} {v:.1f}" for k, v in t.items()) + " µs")
        del Si

# ---------------------------------------------------------------------------------------------------------------- decprof
# diagnostic (not a gate): where k_dec's time goes — tests/bind/attnprof_k.cu's copy of k_dec with clock
# stamps (lane 0 of every warp at each phase boundary) and knock-outs, at 8K (the recorded graph µs' setup), M 6 / 24
PLAB = {2: "prologue: q, list, compaction", 3: "first tile issue / load+expand", 10: "loop bookkeeping",
        12: "G1 gate: own P·V done", 11: "G1 issue cp.async (32 rows)", 13: "wait QK turn", 25: "QK LDSM+MMA issue",
        14: "QK results → S stores", 15: "wait group after QK", 16: "softmax", 17: "wait P·V turn",
        18: "P·V MMA (to results)", 19: "chunk end: fold / partial store", 20: "G0 wait key load (mbarrier)",
        22: "G0 expand rows", 23: "G0 fence (threadfence_block)", 21: "G0 group barrier after expand",
        4: "loop exit", 5: "epilogue writes"}


def smi():
    import subprocess
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"nvidia-smi: {e}"


def prof_report(tag, hdr, stp, M, G):
    h = hdr.cpu().tolist()
    s = stp.cpu()
    ncta = M * G
    ghz = [(x[3] - x[1]) / max(1, x[2] - x[0]) for x in h]
    life = [(x[2] - x[0]) / 1000 for x in h]
    t0, t1 = min(x[0] for x in h), max(x[2] for x in h)
    ss = sorted(ghz)
    clk = ss[len(ss) // 2]
    say(f"{tag} SM clock", f"{clk:.3f} GHz median of {ncta} CTAs (min {ss[0]:.3f}, max {ss[-1]:.3f}); "
        f"SMs {len(set(x[4] for x in h))}; nvidia-smi: {smi()}")
    lf = sorted(life)
    say(f"{tag} CTA life", f"median {lf[len(lf) // 2]:.1f} µs, max {lf[-1]:.1f}; kernel span {(t1 - t0) / 1000:.1f} µs, "
        f"start skew {(max(x[0] for x in h) - t0) / 1000:.1f} µs")
    tot = {}  # (group, label) → cycles summed over CTAs and the group's warps
    tiles = []
    slow = max(range(ncta), key=lambda c: life[c])
    slow_t = {}
    for c in range(ncta):
        for w in range(8):
            st = s[c, w].tolist()
            prev = None
            nt = 0
            for sid, ck in st:
                if sid == 0:
                    break
                ck &= 0xFFFFFFFF
                if prev is not None:
                    d = (ck - prev) & 0xFFFFFFFF
                    k = (w >> 2, sid)
                    tot[k] = tot.get(k, 0) + d
                    if c == slow:
                        slow_t[k] = slow_t.get(k, 0) + d
                if sid == 14:
                    nt += 1
                prev = ck
            if w == 0:
                tiles.append(nt)
    say(f"{tag} tiles a CTA", f"{sorted(set(tiles))} (slowest CTA {slow}: {tiles[slow]} tiles, {life[slow]:.1f} µs)")
    for c in (0, slow):  # the raw timeline of warps 0 (G0) and 4 (G1): id@cycles from the CTA's first stamp
        base = min(int(s[c, w, 0, 1]) & 0xFFFFFFFF for w in range(8))
        for w in (0, 4):
            ev = []
            for sid, ck in s[c, w].tolist():
                if sid == 0:
                    break
                ev.append(f"{sid}@{((ck & 0xFFFFFFFF) - base) & 0xFFFFFFFF}")
            print(f"[attn] {tag} raw CTA {c} warp {w}: " + " ".join(ev))
    for grp in (0, 1):
        rows = sorted(((k[1], v) for k, v in tot.items() if k[0] == grp), key=lambda x: -x[1])
        allc = sum(v for _, v in rows)
        for sid, v in rows:
            us = v / (4 * ncta) / (clk * 1000)
            sl = slow_t.get((grp, sid), 0) / 4 / (clk * 1000)
            say(f"{tag} G{grp} {PLAB.get(sid, sid)}"[:28 + 40],
                f"{us:6.2f} µs a CTA ({100 * v / allc:4.1f} %) · slowest CTA {sl:6.2f} µs · a tile "
                f"{v / (4 * max(1, sum(tiles))):7.0f} cyc")


if "decprof" in ONLY:
    mp = ext.load("attnprof", PROF_SRC)
    print(f"[attn] decprof before: nvidia-smi {smi()}")
    for M in (6, 24):
        S = attn_setup(8192, M)
        G = mp.pieces(M, True)
        o_ref = torch.zeros(M, 32 * 512, dtype=BF16, device=dev)
        o = torch.zeros_like(o_ref)
        ws = torch.zeros(max(1, m.attn_ws_bytes(M) // 4), dtype=F32, device=dev)
        hdr = torch.zeros(M * G, 8, dtype=torch.int64, device=dev)
        stp = torch.zeros(M * G, 8, mp.kStW, 2, dtype=I32, device=dev)

        def real():
            m.attn(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], o_ref, S["rows"], False,
                   ws)

        def prof(var):
            return lambda: mp.dec_prof(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], o,
                                       S["rows"], ws, G, var, hdr, stp)
        real()
        nb_ = []
        for var in (0, 1, 4, 6):
            o.zero_()
            prof(var)()
            nb_.append(bits(o, o_ref))
        say(f"decprof M {M} copy == csa_attn", f"bits differ: copy {nb_[0]}, stamped {nb_[1]}, KO4 {nb_[2]}, KO16 "
            f"{nb_[3]} (G {G})", not any(nb_))
        t = {"stamped": graph_us(prof(1))}  # (csa_attn, the copy, KO1 / 2 / 4 / 1+2, the fold, an empty grid: a-u1)
        prof_report(f"M{M}", hdr, stp, M, G)  # (the stamped graph's last call)
        for name, var in (("KO16 no fence", 6),):
            t[name] = graph_us(prof(var))
        say(f"decprof M {M} graph µs", " · ".join(f"{k} {v:.1f}" for k, v in t.items()))
        del S
    print(f"[attn] decprof after: nvidia-smi {smi()}")

# ---------------------------------------------------------------------------------------------------------------- deckeys
if "deckeys" in ONLY:  # P4616 dec_keys: bits off vs on, then graph µs (8K) and the stamped copy on its policy
    def keys_both(fn):
        m.patch("dec_keys", False)
        x0 = fn()
        m.patch("dec_keys", True)
        x1 = fn()
        m.patch("dec_keys", False)
        return x0, x1
    for P0, M, comp_on in ((70001, 6, True), (70001, 6, False), (8192, 24, True)):
        S = attn_setup(P0, M, comp_on=comp_on)

        def calls():  # M rows (pieces of M), one row a call (pieces 5, r0 < 0), +pad rows (pieces 1 … 2), 48 rows
            o48 = attn_call(S, (0, M), pad=48 - M)
            return [attn_call(S, (0, M)), torch.cat([attn_call(S, (r, r + 1)) for r in range(M)]),
                    attn_call(S, (0, M), pad=30 - M)[:M], o48[:M], o48[M:]]
        x0, x1 = keys_both(calls)
        n_on = sum(bits(a, b) for a, b in zip(x0, x1))
        n_any = sum(bits(x1[0], b) for b in x1[1:4])
        npad = int((x1[4] != 0).sum())
        say(f"P4616 {'window+cmp' if comp_on else 'window only'} M {M} at {P0}",
            ("same bits off vs on" if not n_on else f"DIFF off/on {n_on}") +
            (", every call the same" if not n_any else f", DIFF between calls {n_any}") + f", padding {npad}",
            not n_on and not n_any and not npad)
        del S
    mp = ext.load("attnprof", PROF_SRC) if "decprof" in ONLY else None  # (the parts and the stamps: with decprof)
    for M in (6, 24):
        S = attn_setup(8192, M)
        G = mp.pieces(M, True) if mp else 0
        o = torch.zeros(M, 32 * 512, dtype=BF16, device=dev)
        ws = torch.zeros(max(1, m.attn_ws_bytes(M) // 4), dtype=F32, device=dev)
        hdr = torch.zeros(max(1, M * G), 8, dtype=torch.int64, device=dev)
        stp = torch.zeros(max(1, M * G), 8, mp.kStW if mp else 1, 2, dtype=I32, device=dev)
        real = lambda: m.attn(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], o,  # noqa
                              S["rows"], False, ws)

        def prof(var):
            return lambda: mp.dec_prof(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], o,
                                       S["rows"], ws, G, var, hdr, stp)
        m.patch("dec_keys", False)
        t = {"off": graph_us(real)}
        m.patch("dec_keys", True)
        t["on"] = graph_us(real)
        m.patch("dec_keys", False)
        if mp:
            real()
            ref = o.clone()
            nb_ = []
            for var in (10, 11, 12):
                o.zero_()
                prof(var)()
                nb_.append(bits(o, ref))
            say(f"P4616 parts M {M} == off", f"bits differ: stamped on {nb_[0]}, part 1 {nb_[1]}, part 2 {nb_[2]}",
                not any(nb_))
            t["part 1 rows"] = graph_us(prof(11))
            t["part 2 e2m1x2"] = graph_us(prof(12))
            t["on stamped"] = graph_us(prof(10))
            prof_report(f"P4616 M{M}", hdr, stp, M, G)
        say(f"P4616 M {M} graph µs (8K)", " · ".join(f"{k} {v:.1f}" for k, v in t.items()))
        del S


# ---------------------------------------------------------------------------------------------------------------- p4907
if "p4907" in ONLY:  # P4907 dec_qrope: decode bits vs the base (q_rope then attn), then graph µs (8K)
    def q_rot(S):
        q = S["q"].clone()
        m.q_rope(q, 32, S["rows"], S["cs"])
        return q
    CASES = ((70001, 6, True), (70001, 6, False), (8192, 24, True), (300, 6, True))
    for ci, (P0, M, comp_on) in enumerate(CASES):
        if a.cases and str(ci) not in a.cases.split(","):
            continue
        S = attn_setup(P0, M, comp_on=comp_on)  # S["q"]: wq_b's (unrotated)
        qr = q_rot(S)

        def calls(q, raw):  # M rows (pieces of M), one row a call (pieces 5, r0 < 0), padded to 12 / 30 / 48 rows
            op = [attn_call(S, (0, M), pad=K - M, q=q, q_raw=raw) for K in (12, 30, 48) if K > M]
            return [attn_call(S, (0, M), q=q, q_raw=raw),
                    torch.cat([attn_call(S, (r, r + 1), q=q, q_raw=raw) for r in range(M)])] + \
                [x[:M] for x in op] + [x[M:] for x in op]
        out = {}
        for name, q, raw in (("base", qr, False), ("P4907", S["q"], True)):
            out[name] = calls(q, raw)
        b = out["base"]
        nr = 2 + (len(b) - 2) // 2  # the row outputs, then the padding rows
        nb = {k: sum(bits(x, y) for x, y in zip(v[:nr], b[:nr])) for k, v in out.items() if k != "base"}
        nany = sum(bits(b[0], y) for y in b[1:nr])
        npad = sum(int((y != 0).sum()) for v in out.values() for y in v[nr:])
        say(f"P4907 {'window+cmp' if comp_on else 'window only'} M {M} at {P0}",
            " · ".join(f"{k} {'same bits' if not n else f'DIFF {n}'}" for k, n in nb.items()) +
            f" (base calls {'same' if not nany else f'DIFF {nany}'}, padding {npad})", not any(nb.values()) and not nany
            and not npad)
        del S
    for M in (6, 24):
        S = attn_setup(8192, M)
        qr = q_rot(S)
        qb = qr.clone()  # (q_rope on a copy each call: the timing of the base step's two launches)
        o = torch.zeros(M, 32 * 512, dtype=BF16, device=dev)
        ws = torch.zeros(max(1, m.attn_ws_bytes(M) // 4), dtype=F32, device=dev)

        def run(q, raw):
            m.attn(q, S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], o, S["rows"], False, ws, raw)
        t = {}
        if a.ab_base:
            t["attn (base)"] = graph_us(lambda: run(qr, False))
        t["q_rope + attn (base)"] = graph_us(lambda: (m.q_rope(qb, 32, S["rows"], S["cs"]), run(qb, False)))
        t["P4907 attn"] = graph_us(lambda: run(S["q"], True))
        say(f"P4907 M {M} graph µs (8K)", " · ".join(f"{k} {v:.1f}" for k, v in t.items()))
        del S

# ---------------------------------------------------------------------------------------------------------------- pf
def err(o, ref, rows=None):
    x = o.float() if rows is None else o[rows].float()
    return (x - ref.float()).abs().max().item() / ref.float().abs().max().item()


if "pf" in ONLY:
    # P4612: list blocks (full lists), short lists (early positions: ⌈cnt / 64⌉ blocks), window only, a replay floor
    for P0, M, comp_on, floor, tag in ((70001, 64, True, 0, "full lists"), (300, 200, True, 0, "short lists"),
                                       (5000, 96, False, 0, "window only"), (9000, 64, True, 9000, "replay floor")):
        S = attn_setup(P0, M, comp_on=comp_on, floor=floor)
        ref, _ = attn_ref_rows(S)
        m.patch("csa_pf", False)
        o_old = attn_call(S, (0, M), prefill=True)
        m.patch("csa_pf", True)
        o_new = attn_call(S, (0, M), prefill=True)
        k0, k1 = M // 3, M // 3 + 7
        o_part = attn_call(S, (k0, k1), pad=5, prefill=True)
        nb = bits(o_part[:k1 - k0], o_new[k0:k1])
        npad = int((o_part[k1 - k0:] != 0).sum())
        eo, en = err(o_old, ref), err(o_new, ref)
        say(f"P4612 {tag} vs fp64", f"old {eo:.2e}, new {en:.2e}; new vs old {err(o_new, o_old):.2e} (max |Δ| / max |o|)",
            en <= 2 * eo + 1e-3)
        say(f"P4612 {tag} rows alone", ("same bits" if not nb else f"DIFF {nb}") + f", padding {npad}", not nb and not npad)
    # P4613: two sequences in one pass (slot 1's first rows have ≤ 512 entries: not scored), ratio 2 and 1 (+ blocks)
    for ratio, P1 in ((2, 900), (1, 380)):
        segs = [(0, 20000, 150), (1, P1, 300)]
        rows, seqs = rows_of(segs)
        M = rows.size(0)
        U = [(int(rows[r, 0]) + 1) // ratio for r in range(M)]
        nent = max(U) + 8
        kb, _ = A.fp4x32_row(rnd(2 * nent, 128, scale=2.0))
        keys = kb.view(2, nent, 68).contiguous()
        _, cmp, _ = tables(rows)
        qi, wp = rnd(M, 32 * 128, scale=2.0), rnd(M, 32, scale=4.0)
        q = torch.zeros(M, 32, 68, dtype=U8, device=dev)
        w = torch.zeros(M, 32, dtype=F32, device=dev)
        m.idx_q_prep(qi, wp, rows, cmp, q, w)
        maxp = int(rows[:, 0].max())
        ld = max(U) + 4
        out = {}
        for pf in (False, True):
            L = torch.full((M, ld), float("nan"), dtype=F32, device=dev)
            Lb = torch.full((M, (max(U) + 7) // 8 + 4), float("nan"), dtype=F32, device=dev) if ratio == 1 else E
            m.idx_scores(ratio, keys, q, w, rows, maxp, EI, 0, M, L, Lb, EI, prefill=pf)
            Sx = dict(keys=keys, q=q, w=w, rows=rows, seqs=seqs, P=maxp + 1 - M, M=M, ratio=ratio)
            bl = torch.zeros(M, 2048, 2, dtype=I32, device=dev) if ratio == 1 else EI
            idx, cnt = idx_run(Sx, blocks=bl, prefill=pf)
            out[pf] = (L, Lb, idx, cnt, bl)
        bad_s = bad_b = 0
        for r in range(M):
            n = U[r] if U[r] > 512 else 0
            bad_s += bits(out[True][0][r, :n], out[False][0][r, :n])
            if ratio == 1:
                nbk = (n + 7) // 8
                bad_b += bits(out[True][1][r, :nbk], out[False][1][r, :nbk])
        bad_l = bits(out[True][2], out[False][2]) + bits(out[True][3], out[False][3])
        if ratio == 1:
            bad_l += bits(out[True][4], out[False][4])
        say(f"P4613 r{ratio} scores == k_score", "same bits" if not bad_s else f"DIFF {bad_s}", not bad_s)
        if ratio == 1:
            say("P4613 r1 block maxima", "same bits" if not bad_b else f"DIFF {bad_b}", not bad_b)
        say(f"P4613 r{ratio} lists (+ blocks) == base", "same" if not bad_l else f"DIFF {bad_l}", not bad_l)
        del out

# ---------------------------------------------------------------------------------------------------------------- pf2
if "pf2" in ONLY:  # P4612 at chunk sizes of many items a CTA (the gate's 528-row chunk vs its 560-row step), every row
    S = attn_setup(200, 560, ratio=1)
    ref, _ = attn_ref_rows(S)
    m.patch("csa_pf", False)
    o_old = attn_call(S, (0, 560), prefill=True)
    m.patch("csa_pf", True)
    o560 = attn_call(S, (0, 560), prefill=True)
    o528 = attn_call(S, (0, 528), prefill=True)
    o_mid = attn_call(S, (100, 400), prefill=True)
    nb = bits(o528, o560[:528]) + bits(o_mid, o560[100:400])
    rel = lambda o, r: ((o.float() - r.float()).abs().amax(-1) / r.float().abs().amax(-1).clamp(min=1e-30))  # noqa: E731
    ro, rn = rel(o_old, ref), rel(o560, ref)
    worst = int(rn.argmax())
    say("P4612 560 rows vs fp64 (each row)", f"old max {ro.max().item():.2e} median {ro.median().item():.2e} · new max "
        f"{rn.max().item():.2e} (row {worst}) median {rn.median().item():.2e}", rn.max().item() <= 2 * ro.max().item() + 1e-3)
    say("P4612 528 / rows 100-400 == 560", "same bits" if not nb else f"DIFF {nb}", not nb)
    del S, ref

# ---------------------------------------------------------------------------------------------------------------- pf32
def pf_mode(mode):  # P4612 alone, P4619 or P4620 (both under P4612)
    m.patch("csa_pf", True)
    m.patch("csa_pf32", mode == 4619)
    m.patch("csa_pf32x", mode == 4620)


def row_rel(o, r):  # each row's max |Δ| / max |o|
    return (o.float() - r.float()).abs().amax(-1) / r.float().abs().amax(-1).clamp(min=1e-30)


if "pf32" in ONLY:
    for P0, M, ratio, comp_on, floor, tag in ((70001, 64, 2, True, 0, "full lists"), (300, 200, 2, True, 0, "short lists"),
                                              (5000, 96, 2, False, 0, "window only"),
                                              (9000, 64, 2, True, 9000, "replay floor"),
                                              (200, 560, 1, True, 0, "560 rows r1")):
        S = attn_setup(P0, M, ratio=ratio, comp_on=comp_on, floor=floor)
        ref, _ = attn_ref_rows(S)
        out = {}
        for mode in (4612, 4619, 4620):
            pf_mode(mode)
            out[mode] = attn_call(S, (0, M), prefill=True)
        nb = bits(out[4619], out[4612])
        say(f"P4619 {tag} == P4612", "same bits" if not nb else f"DIFF {nb}", not nb)
        parts = [(M // 3, M // 3 + 7, 5)] + ([(0, 528, 0), (100, 400, 0)] if M == 560 else [])
        for mode in (4619, 4620):
            pf_mode(mode)
            nb = npad = 0
            for k0, k1, pad in parts:
                o_part = attn_call(S, (k0, k1), pad=pad, prefill=True)
                nb += bits(o_part[:k1 - k0], out[mode][k0:k1])
                npad += int((o_part[k1 - k0:] != 0).sum())
            say(f"P{mode} {tag} rows alone", ("same bits" if not nb else f"DIFF {nb}") + f", padding {npad}",
                not nb and not npad)
        r12, r20 = row_rel(out[4612], ref.view(M, -1)), row_rel(out[4620], ref.view(M, -1))
        say(f"P4620 {tag} vs fp64", f"P4612 {err(out[4612], ref):.2e} → P4620 {err(out[4620], ref):.2e} (max |Δ| / max |o|); "
            f"rows: P4612 median {r12.median().item():.2e} max {r12.max().item():.2e} → P4620 median "
            f"{r20.median().item():.2e} max {r20.max().item():.2e}; P4620 vs P4612 {err(out[4620], out[4612]):.2e}")
        del S, ref, out
    pf_mode(4612)

# ------------------------------------------------------------------------------------------------------------------ xh
def rot_ref(o, suh):  # the EXL3 library's rot128 of bf16 rows o [M, 4·4096] with suh [4, 4096] → [4, M, 4096] fp16
    M = o.shape[0]
    v = o.float().view(M, 4, 4096).transpose(0, 1) * suh.float().view(4, 1, 4096)  # (fp32 products)
    v = v.reshape(4, M, 32, 128)
    s = 1
    while s < 128:  # strides 1, 2, … 64: lo' = lo + hi, hi' = lo − hi (fp32, one op each)
        w = v.view(4, M, 32, 128 // (2 * s), 2, s)
        lo, hi = w[..., 0, :], w[..., 1, :]
        v = torch.stack((lo + hi, lo - hi), dim=-2).reshape(4, M, 32, 128)
        s *= 2
    return (v * torch.tensor(0.088388347648, dtype=torch.float32, device=dev)).half().reshape(4, M, 4096)


if "xh" in ONLY:  # P4760: the attention's xh == rot128 of its o, bitwise (P4619 and P4620), + ms at 4096 rows
    suh = (torch.randn(4, 4096, generator=g, device=dev) * 0.5).half()
    for P0, M, ratio, comp_on, tag in ((70001, 64, 2, True, "full lists"), (5000, 96, 2, False, "window only"),
                                       (200, 560, 1, True, "560 rows r1")):
        S = attn_setup(P0, M, ratio=ratio, comp_on=comp_on)
        for mode in (4619, 4620):
            pf_mode(mode)
            o = attn_call(S, (0, M), prefill=True)
            xh = torch.full((4, M + 5, 4096), float("nan"), dtype=torch.half, device=dev)
            rows = torch.cat([S["rows"], torch.tensor([[0, -1, 0, 0, 0, 0]] * 5, dtype=I32, device=dev)])
            pad = lambda t: torch.cat([t, torch.zeros(5, *t.shape[1:], dtype=t.dtype, device=dev)])  # noqa: E731
            ws = torch.zeros(max(1, m.attn_ws_bytes(M + 5) // 4), dtype=F32, device=dev)
            m.attn_xh(pad(S["q"]), S["st"], S["ring"], S["comp"], pad(S["idx"]) if S["idx"].numel() else EI,
                      pad(S["cnt"]) if S["cnt"].numel() else EI, S["sink"], pad(S["cs"]), xh, suh, rows, ws)
            ref = rot_ref(o, suh)
            nb = bits(xh[:, :M], ref)
            npad = int((xh[:, M:].view(torch.int16) != 0).sum())
            say(f"P4760 xh {tag} P{mode} == rot128(o)", ("same bits" if not nb else f"DIFF {nb}") + f", padding {npad}",
                not nb and not npad)
        del S
    xh = torch.zeros(4, 4096, 4096, dtype=torch.half, device=dev)
    o = torch.zeros(4096, 32 * 512, dtype=BF16, device=dev)
    wsa = torch.zeros(max(1, m.attn_ws_bytes(4096) // 4), dtype=F32, device=dev)
    pf_mode(4619)
    for P0 in (0, 131072):
        S = attn_setup(P0, 4096)
        t0 = timeit(lambda: m.attn(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], o,
                                   S["rows"], True, wsa))
        t1 = timeit(lambda: m.attn_xh(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], xh,
                                      suh, S["rows"], wsa))
        nb = bits(xh, rot_ref(o, suh))
        say(f"ms pf 4096 rows @{P0} P4619 o → xh", f"{t0:.3f} → {t1:.3f} ms; xh == rot128(o) "
            + ("same bits" if not nb else f"DIFF {nb}"), not nb)
        del S
    pf_mode(4612)

# -------------------------------------------------------------------------------------------------------------- pfstag
# P4961 csa_pf_stag: the staggered form == the plain form bitwise (P4619; o and P4760's xh; the pf32 cases, a
# part of the rows alone + padding rows), then the engine's form (xh) ms at 4096 rows @0 / @128K, stag off / on
def stag(on):
    m.patch("csa_pf_stag", on)


if "pfstag" in ONLY:
    suh = (torch.randn(4, 4096, generator=g, device=dev) * 0.5).half()
    for P0, M, ratio, comp_on, floor, tag in ((70001, 64, 2, True, 0, "full lists"), (300, 200, 2, True, 0, "short lists"),
                                              (5000, 96, 2, False, 0, "window only"),
                                              (9000, 64, 2, True, 9000, "replay floor"),
                                              (200, 560, 1, True, 0, "560 rows r1")):
        S = attn_setup(P0, M, ratio=ratio, comp_on=comp_on, floor=floor)
        for mode in (4619,):  # (P4961 takes P4619's lazy max only)
            pf_mode(mode)
            out, xo = {}, {}
            for on in (False, True):
                stag(on)
                out[on] = attn_call(S, (0, M), prefill=True)
                xh = torch.full((4, M, 4096), float("nan"), dtype=torch.half, device=dev)
                ws = torch.zeros(max(1, m.attn_ws_bytes(M) // 4), dtype=F32, device=dev)
                m.attn_xh(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], xh, suh,
                          S["rows"], ws)
                xo[on] = xh
            nb, nx = bits(out[True], out[False]), bits(xo[True], xo[False])
            k0, k1 = M // 3, M // 3 + 7
            o_part = attn_call(S, (k0, k1), pad=5, prefill=True)  # (stag on: a part of the rows + 5 padding rows)
            npart, npad = bits(o_part[:k1 - k0], out[False][k0:k1]), int((o_part[k1 - k0:] != 0).sum())
            say(f"P4961 {tag} P{mode} == plain", f"o {'same bits' if not nb else f'DIFF {nb}'} · xh "
                f"{'same bits' if not nx else f'DIFF {nx}'} · rows alone {'same' if not npart else f'DIFF {npart}'}, "
                f"padding {npad}", not nb and not nx and not npart and not npad)
            stag(False)
        del S
    xh = torch.zeros(4, 4096, 4096, dtype=torch.half, device=dev)
    wsa = torch.zeros(max(1, m.attn_ws_bytes(4096) // 4), dtype=F32, device=dev)
    pf_mode(4619)
    for P0 in (0, 131072):
        S = attn_setup(P0, 4096)
        t = {}
        for on in (False, True):
            stag(on)
            t[on] = timeit(lambda: m.attn_xh(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"],
                                             S["cs"], xh, suh, S["rows"], wsa))
        say(f"ms pf xh 4096 rows @{P0} P4619 → +P4961", f"{t[False]:.3f} → {t[True]:.3f} ms")
        del S
    stag(False)
    pf_mode(4612)

# -------------------------------------------------------------------------------------------------------------- pfpair
# P4962 cq_pair (P4960's row-owned rows: 64 heads a row, q / xh packed as the engine's): the pair call == the two halves'
# calls bitwise (plain and P4961), then ms at 2048 rows (a lane's SP part) @0 / @128K: two calls vs the pair, P4961 off / on
if "pfpair" in ONLY:
    suh = (torch.randn(8, 4096, generator=g, device=dev) * 0.5).half()
    for P0, M, comp_on, tag in ((70001, 64, True, "full lists"), (5000, 96, False, "window only"), (300, 200, True, "short lists")):
        S = attn_setup(P0, M, comp_on=comp_on)
        q = rnd(M, 64 * 512)
        sk = torch.randn(64, generator=g, device=dev)
        ws = torch.zeros(max(1, m.attn_ws_bytes(M) // 4), dtype=F32, device=dev)
        pf_mode(4619)
        for on in (False, True):
            stag(on)
            ref = torch.full((8, M, 4096), float("nan"), dtype=torch.half, device=dev)
            for h in range(2):
                xh = torch.full((4, M, 4096), float("nan"), dtype=torch.half, device=dev)
                m.attn_xh(q[:, 16384 * h:16384 * (h + 1)], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"],
                          sk[32 * h:32 * h + 32].contiguous(), S["cs"], xh, suh[4 * h:4 * h + 4].contiguous(), S["rows"], ws)
                ref[4 * h:4 * h + 4] = xh
            xp = torch.full((8, M, 4096), float("nan"), dtype=torch.half, device=dev)
            m.attn_xh_pair(q[:, :16384], q[:, 16384:], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"],
                           sk[:32].contiguous(), sk[32:].contiguous(), S["cs"], xp[:4], xp[4:], suh[:4].contiguous(),
                           suh[4:].contiguous(), S["rows"])
            nb = bits(xp, ref)
            say(f"P4962 {tag} pair == two calls (P4961 {'on' if on else 'off'})", "same bits" if not nb else f"DIFF {nb}",
                not nb)
        del S
    M = 2048
    xh = torch.zeros(8, M, 4096, dtype=torch.half, device=dev)
    wsa = torch.zeros(max(1, m.attn_ws_bytes(M) // 4), dtype=F32, device=dev)
    for P0 in (0, 131072):
        S = attn_setup(P0, M)
        q = rnd(M, 64 * 512)
        sk = torch.randn(64, generator=g, device=dev)
        s0, s1, u0, u1 = sk[:32].contiguous(), sk[32:].contiguous(), suh[:4].contiguous(), suh[4:].contiguous()
        x0, x1 = xh[:4], xh[4:]
        two = lambda: (m.attn_xh(q[:, :16384], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], s0, S["cs"], x0, u0,  # noqa: E731
                                 S["rows"], wsa),
                       m.attn_xh(q[:, 16384:], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], s1, S["cs"], x1, u1,
                                 S["rows"], wsa))
        pair = lambda: m.attn_xh_pair(q[:, :16384], q[:, 16384:], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"],  # noqa: E731
                                      s0, s1, S["cs"], x0, x1, u0, u1, S["rows"])
        r = []
        for on in (False, True):
            stag(on)
            r.append(f"P4961 {'on' if on else 'off'}: two calls {timeit(two):.3f} · pair {timeit(pair):.3f}")
        say(f"ms pf 2048 rows × 64 heads @{P0}", " · ".join(r) + " ms")
        del S
    stag(False)
    pf_mode(4612)

# -------------------------------------------------------------------------------------------------------------- mspf32
if "mspf32" in ONLY:
    o = torch.zeros(4096, 32 * 512, dtype=BF16, device=dev)
    wsa = torch.zeros(max(1, m.attn_ws_bytes(4096) // 4), dtype=F32, device=dev)
    for P0 in (0, 131072):
        S = attn_setup(P0, 4096)
        sel = list(range(0, 4096, 256))
        ref, _ = attn_ref_rows(S, sel)
        ref = ref[sel]
        out = {}
        for mode in (4612, 4619, 4620):  # (the kernel alone: o and its workspace made once)
            pf_mode(mode)
            run = lambda: m.attn(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], o,  # noqa: E731
                                 S["rows"], True, wsa)
            t = timeit(run)
            out[mode] = o.clone()
            say(f"ms pf 4096 rows @{P0} P{mode}", f"{t:.3f} ms · vs fp64 (16 rows) {err(o, ref, sel):.2e}")
        nb = bits(out[4619], out[4612])
        say(f"P4619 4096 rows @{P0} == P4612", "same bits" if not nb else f"DIFF {nb}", not nb)
        del S, ref, out
    pf_mode(4612)

# ---------------------------------------------------------------------------------------------------------------- mspf
if "mspf" in ONLY:
    S = attn_setup(131072, 4096)
    sel = list(range(0, 4096, 256))
    ref, _ = attn_ref_rows(S, sel)
    ref = ref[sel]
    o = torch.zeros(4096, 32 * 512, dtype=BF16, device=dev)
    wsa = torch.zeros(max(1, m.attn_ws_bytes(4096) // 4), dtype=F32, device=dev)
    for on in (False, True):  # (the kernel alone: o and its workspace made once)
        m.patch("csa_pf", on)
        run = lambda: m.attn(S["q"], S["st"], S["ring"], S["comp"], S["idx"], S["cnt"], S["sink"], S["cs"], o, S["rows"],
                             True, wsa)
        t = timeit(run)
        say(f"ms attn prefill 4096 rows P4612 {'on' if on else 'off'}", f"{t:.3f} ms · vs fp64 (16 rows) {err(o, ref, sel):.2e}")
    del S, ref
    # the indexer's prefill pass: 1024 rows at 128K (ratio 2: layers 2, 8, 14; ratio 1 + blocks: layer 20) — the
    # scores alone and the whole pass (scores + selection), P4613 off (k_score) / on
    for ratio, blk in ((2, False), (1, True)):
        Sp = idx_setup(ratio, 131072 - 1024, 1024)
        M, maxp = 1024, 131071
        Uh = 131072 // ratio
        bl = torch.zeros(M, 2048, 2, dtype=I32, device=dev) if blk else EI
        L = torch.zeros(M, Uh + 4, dtype=F32, device=dev)
        Lb = torch.zeros(M, (Uh + 7) // 8 + 4, dtype=F32, device=dev) if blk else E
        idx = torch.zeros(M, 512, dtype=I32, device=dev)
        cnt = torch.zeros(M, dtype=I32, device=dev)
        ws = torch.zeros(m.idx_ws_bytes(ratio, blk, False, M, maxp, M), dtype=U8, device=dev)
        for pf in (False, True):
            ts = timeit(lambda: m.idx_scores(ratio, Sp["keys"], Sp["q"], Sp["w"], Sp["rows"], maxp, EI, 0, M, L, Lb, EI,
                                             prefill=pf))
            tr = timeit(lambda: m.idx_run(ratio, Sp["keys"], Sp["q"], Sp["w"], Sp["rows"], Sp["seqs"], maxp, EI, bl, idx,
                                          cnt, ws, prefill=pf))
            say(f"ms idx r{ratio}{'+blocks' if blk else ''} pf 1024 rows 128K P4613 {'on' if pf else 'off'}",
                f"scores {ts:.3f} ms · pass {tr:.3f} ms")
        del Sp, L, Lb, ws

# ---------------------------------------------------------------------------------------------------------------- pfsel
# P4915 idx_pf_sel: the prefill plain pass by the sampled bound == the dense path (lists and counts bitwise, required) —
# one sequence at 128K (1024 rows: two passes in the test's workspace) and a call of two sequences (one dense: U ≤ 512)
# with padding rows and 64-row passes; rows with all scores tied (q zero: every score 0 — every entry a candidate, the
# k_csels radix over all of them); then the pass ms off / on at 128K and 32K (1024 rows: the threshold's decision)
def sel_both(fn):
    m.patch("idx_pf_sel", False)
    x0 = fn()
    torch.cuda.synchronize()
    m.patch("idx_pf_sel", True)
    x1 = fn()
    torch.cuda.synchronize()
    m.patch("idx_pf_sel", False)
    return x0, x1


if "pfsel" in ONLY:
    m.patch("idx_pf", True)
    cases = []
    S = idx_setup(2, 131072 - 1024, 1024)
    S["q"][::7] = 0  # (every 7th row: all scores tied at 0)
    cases.append(("r2 128K 1024 rows", S, None))
    Sm = idx_multi(2, [(0, 40000, 200), (1, 700, 30), (-1, 0, 6), (1, 34000, 100)])
    Sm["q"][5:9] = 0
    cases.append(("r2 two seqs + pad, 64-row passes", Sm, 64))
    for name, Sx, pr in cases:
        (i0, c0), (i1, c1) = sel_both(lambda: idx_run(Sx, pass_rows=pr, prefill=True))
        n = bits(i0, i1) + bits(c0, c1)
        say(f"pfsel {name}", "same lists" if not n else f"DIFF {n}", not n)
    del cases, S, Sm
if "pfcand" in ONLY:
    # P4916 idx_cand_all: layer 24's candidate pass at < 16K positions (layer 20's blocks: all of them) == the plain pass
    S20 = idx_setup(1, 12000, 600)
    bl = torch.zeros(600, 2048, 2, dtype=I32, device=dev)
    idx_run(S20, blocks=bl, prefill=True)
    S24 = dict(S20)
    S24["q"], S24["w"] = torch.zeros_like(S20["q"]), torch.zeros_like(S20["w"])
    m.idx_q_prep(rnd(600, 32 * 128, scale=2.0), rnd(600, 32, scale=4.0), S24["rows"], S24["cs"], S24["q"], S24["w"])
    m.patch("idx_cand_all", False)
    i0, c0 = idx_run(S24, cand=bl, prefill=True)
    m.patch("idx_cand_all", True)
    i1, c1 = idx_run(S24, cand=bl, prefill=True)
    torch.cuda.synchronize()
    n = bits(i0, i1) + bits(c0, c1)
    say("pfsel P4916 cand (24) @12K 600 rows", "same lists" if not n else f"DIFF {n}", not n)
    for on in (False, True):
        m.patch("idx_cand_all", on)
        say(f"ms idx cand (24) pf 600 rows 12K P4916 {'on' if on else 'off'}",
            f"pass {timeit(lambda: idx_run(S24, cand=bl, prefill=True)):.3f} ms")
    m.patch("idx_cand_all", False)
    del S20, S24, bl
if "pfcsel" in ONLY:
    # P4963 idx_pf_csel (under P4915): k_t0x / k_csel512 == k_t0s / k_csels — lists and counts bitwise (required) in the
    # pfsel cases, then the pass ms off / on at 128K and 32K (1024 rows, the engine's 512 MiB workspace)
    m.patch("idx_pf", True)
    m.patch("idx_pf_sel", True)
    S = idx_setup(2, 131072 - 1024, 1024)
    S["q"][::7] = 0
    Sm = idx_multi(2, [(0, 40000, 200), (1, 700, 30), (-1, 0, 6), (1, 34000, 100)])
    Sm["q"][5:9] = 0
    for name, Sx, pr in (("r2 128K 1024 rows", S, None), ("r2 two seqs + pad, 64-row passes", Sm, 64)):
        m.patch("idx_pf_csel", False)
        i0, c0 = idx_run(Sx, pass_rows=pr, prefill=True)
        m.patch("idx_pf_csel", True)
        i1, c1 = idx_run(Sx, pass_rows=pr, prefill=True)
        torch.cuda.synchronize()
        n = bits(i0, i1) + bits(c0, c1)
        say(f"pfcsel P4963 {name}", "same lists" if not n else f"DIFF {n}", not n)
    del S, Sm
    for ctx in (131072, 32768):
        Sp = idx_setup(2, ctx - 1024, 1024)
        M, maxp = 1024, ctx - 1
        idx = torch.zeros(M, 512, dtype=I32, device=dev)
        cnt = torch.zeros(M, dtype=I32, device=dev)
        ws = torch.zeros(512 << 20, dtype=U8, device=dev)
        t = []
        for on in (False, True):
            m.patch("idx_pf_csel", on)
            t.append(timeit(lambda: m.idx_run(2, Sp["keys"], Sp["q"], Sp["w"], Sp["rows"], Sp["seqs"], maxp, EI, EI, idx,
                                              cnt, ws, prefill=True)))
        say(f"ms idx r2 pf 1024 rows {ctx // 1024}K P4915 + P4963 off → on", f"pass {t[0]:.3f} → {t[1]:.3f} ms")
        del Sp, ws
    m.patch("idx_pf_csel", False)
    m.patch("idx_pf_sel", False)
if "pftail" in ONLY:
    # P4964 idx_pf_cand: layer 24's candidate pass at 128K (1024 rows, layer 20's blocks of a 128K pass) by P4615's
    # kernels (k_score_d; the k_score form) == the base candidate path — lists and counts bitwise (required); ms each
    m.patch("idx_pf", True)
    S20 = idx_setup(1, 131072 - 1024, 1024)
    bl = torch.zeros(1024, 2048, 2, dtype=I32, device=dev)
    idx_run(S20, blocks=bl, prefill=True)
    S24 = dict(S20)
    S24["q"], S24["w"] = torch.zeros_like(S20["q"]), torch.zeros_like(S20["w"])
    m.idx_q_prep(rnd(1024, 32 * 128, scale=2.0), rnd(1024, 32, scale=4.0), S24["rows"], S24["cs"], S24["q"], S24["w"])
    m.patch("idx_pf_cand", False)
    i0, c0 = idx_run(S24, cand=bl, prefill=True)
    t = {"base": timeit(lambda: idx_run(S24, cand=bl, prefill=True))}
    m.patch("idx_pf_cand", True)
    for form, name in ((0, "k_score_d"), (1, "k_score")):
        m.idx_test_pfc(form)
        i1, c1 = idx_run(S24, cand=bl, prefill=True)
        torch.cuda.synchronize()
        n = bits(i0, i1) + bits(c0, c1)
        say(f"pftail P4964 ({name}) cand (24) @128K 1024 rows == base", "same lists" if not n else f"DIFF {n}", not n)
        t[name] = timeit(lambda: idx_run(S24, cand=bl, prefill=True))
    m.idx_test_pfc(0)
    m.patch("idx_pf_cand", False)
    say("ms idx cand (24) pf 1024 rows 128K", " · ".join(f"{k} {v:.3f}" for k, v in t.items()) + " ms (pass)")
    del S20, S24, bl
if "pfsel" in ONLY:
    for ctx in (131072, 32768):
        Sp = idx_setup(2, ctx - 1024, 1024)
        M, maxp = 1024, ctx - 1
        idx = torch.zeros(M, 512, dtype=I32, device=dev)
        cnt = torch.zeros(M, dtype=I32, device=dev)
        ws = torch.zeros(512 << 20, dtype=U8, device=dev)  # (the engine's idx_ws_mib)
        for on in (False, True):
            m.patch("idx_pf_sel", on)
            tr = timeit(lambda: m.idx_run(2, Sp["keys"], Sp["q"], Sp["w"], Sp["rows"], Sp["seqs"], maxp, EI, EI, idx,
                                          cnt, ws, prefill=True))
            say(f"ms idx r2 pf 1024 rows {ctx // 1024}K P4915 {'on' if on else 'off'}", f"pass {tr:.3f} ms")
        m.patch("idx_pf_sel", False)
        del Sp, ws

# ---------------------------------------------------------------------------------------------------------------- ms
if "ms" in ONLY:
    for M in (6, 24):
        S = attn_setup(131072, M)
        say(f"ms attn decode M {M}", f"{timeit(lambda: attn_call(S, (0, M))):.3f} ms")
    for ctx in (131072, 1048576):
        for M in (6, 24):
            S2 = idx_setup(2, ctx - M, M)
            say(f"ms idx r2 decode {ctx // 1024}K M {M}", f"{timeit(lambda: idx_run(S2)):.3f} ms")
            S1 = idx_setup(1, ctx - M, M)
            bl = torch.zeros(M, 2048, 2, dtype=I32, device=dev)  # (filled by the layer-20 runs: candidate mode's input)
            say(f"ms idx r1+blocks {ctx // 1024}K M {M}", f"{timeit(lambda: idx_run(S1, blocks=bl)):.3f} ms")
            say(f"ms idx cand (24) {ctx // 1024}K M {M}", f"{timeit(lambda: idx_run(S1, cand=bl)):.3f} ms")
            del S2, S1
    S1 = idx_setup(1, 131072 - 64, 64)
    say("ms idx r1 prefill pass 64 rows 128K", f"{timeit(lambda: idx_run(S1)):.3f} ms")
    rows, _ = rows_of([(s, 70001, 6) for s in range(4)])
    _, cmp, grp = tables(rows)
    comp = torch.zeros(4, 40000, 288, dtype=U8, device=dev)
    keys = torch.zeros(4, 40000, 68, dtype=U8, device=dev)
    state = torch.zeros(4, m.kCsaStateFloats, dtype=F32, device=dev)
    kvs = torch.randn(24, 1024, generator=g, device=dev)
    normw, wk, knorm = rnd(512) + 1, rnd(128, 512, scale=512 ** -0.5), rnd(128) + 1
    say("ms compress r2 decode M 24", f"{timeit(lambda: m.compress(2, kvs, E.to(BF16), normw, wk, knorm, rows, cmp, grp, comp, keys, state)):.3f} ms")
    st = torch.zeros(24, 528, dtype=U8, device=dev)
    kv = rnd(24, 512)
    say("ms kv rows decode M 24", f"{timeit(lambda: m.kv_rows(kv, normw, rows, cmp, st)):.3f} ms")

print(f"[attn] {'OK' if not fail else f'{fail} FAILED'}")
sys.exit(1 if fail else 0)
