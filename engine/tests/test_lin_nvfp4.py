#!/usr/bin/env python3
"""test_lin_nvfp4.py — the linear library's NVFP4 W4A16 Lins at every M (kernels/linear: the decode kernel at M ≤ 64, the
tiled linear_prefill.cuh / p004_gemm_tune.cuh above it), in any engine's tree (no engine build: tests/bind/tune.cpp, as
tools/tune.py). --model: a checkpoint with modelopt W4A16_NVFP4 attention / head tensors (Muse Glimmer 1.5: layer
--layer's q/k/v/gate/o_proj and lm_head, world 1 and world 2 shapes); without it random codes / scales of those shapes.
  python3 engine/tests/test_lin_nvfp4.py [--build] [--model DIR [--table TSV] [--ref DIR [--ref-name N] [--ref-v]]]
        [--layer L] [--x FILE] [--no-time] [--mid | --mid-only] [--muse | --muse-only]
  1. bits: at M 65 / 100 / 128 / 256 / 1000 / 8192 every path — P004 (auto, Row and Small tiles forced), the base kernels
     (gemm_tune off: big:: / sp::), the 64-row passes (sparse grids, split > 5) — == the decode kernel's 64-row passes,
     bitwise, bf16 and fp32 out; bf16 out == bf16(fp32 out); K-split shapes (split 2, 4: sp::; 8: passes)
  2. load: q ‖ k ‖ v ‖ gate as one Lin == the four Lins side by side (bitwise: one global scale); with --model also
     lin_upload through a tensor table (--table: the model's tools/tensor_table.py output, else one written here with
     its rules — world 1; world 2 ranks 0 / 1: q/k/v/gate/lm_head rows d0, o_proj columns d1, the global scales rep)
     == lin_load_nvfp4 of the same bytes cut here (bitwise)
  3. accuracy: fp32 out vs the official formula in fp64 (w = e2m1 · e4m3 · g, y = x · wᵀ) at M 256:
     |y − ref| ≤ 1e-5 · Σ|x·w| (lm_head: 8192 of its rows)
     --ref (a reference dump of tools/ref/mg15_ref.py --tp 1, prompt --ref-name): on its detail layers the TP1 Lins (the
     default path) on its own rows — q_lin / k_lin / g (and v with --ref-v: a --kv bf16 dump, whose v rows are v_proj's)
     from L.a, y from L.og, the final logits (× 0.196…, 20 · tanh(· / 20)) from hN — each within 1 bf16 ulp of the
     dump + 1e-5 · Σ|x·w| (logits: 0.196 · 1e-5 · Σ|x·w| + 4e-6), and the logits' argmax the dump's
  4. ms (weights cold: copies rotated past L2; P004 on) at decode M 1 / 4 / 16 / 64, verify rows 128 / 256 and the
     prefill chunk 8192 (not lm_head), and the base kernels (P004 off) at 8192 — vs the floor max(bytes / 237 GB/s,
     FLOPs / 103 TFLOPS: bf16 MMA, assumed = half the measured FP8 peak)
  5. --mid (P2924 lin_mid, a tree that has it): on q‖k‖v‖gate / o_proj TP1 / TP2, every launch shape (lin_mid_cands)
     and the estimate's choice at M 17 … 256 == the decode kernel's 64-row passes (bitwise; bf16, fp32 at 64 / 256; P061 on
     and off), then µs (cold) at M 16 … 256 of the paths it replaces (patch off), the choice and every shape, vs the floor
  6. --muse (forms 1 / 2: lin_nvfp4_muse, Meta muse-inference's 16-bit decode — form 2 c = e4m3 / gs, gs = nvfp4_ref.muse_gs
     of the group's weight_scale_2; form 1 c = e4m3 · weight_scale_2): (a) the operands == nvfp4_ref.muse_dequant —
     x = identity rows (M = K) through the Lin, fp32 out = the weights (by value: a zero weight's sign does not reach a
     sum) — on qkvg / o TP2, lm_head TP2's first 8192 rows and a split-8 shape; (b) every path == the decode kernel's
     64-row passes (section 1's paths and M, K splits 2 / 4 / 8, P2924's launch shapes and choice at 25 … 256 rows on
     the attention shapes (form 2) and the drafter's (form 1), pair / parts calls == one call each); (c) form 0 is
     lib_check's (vs the base common); then µs (cold) at M 1 / 16 / 64 of form 2 vs form 0 on the target's shapes
The reference passes and the P004 / base labels run with P2924 off (the decode kernel, P004's tiles); "mid" = P2924 on.
--x FILE: a torch tensor [T, ≥ K] (e.g. a reference dump's layer input) whose rows replace the random x where K fits.
--build: compile only."""
import argparse
import json
import os
import struct
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--model", default="")
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--table", default="")
ap.add_argument("--ref", default="")
ap.add_argument("--ref-name", default="doc_long")
ap.add_argument("--ref-v", action="store_true")
ap.add_argument("--x", default="")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--mid", action="store_true")
ap.add_argument("--mid-only", action="store_true")  # section 5 alone (1–4 passed before; P2924 adds no other path)
ap.add_argument("--muse", action="store_true")
ap.add_argument("--muse-only", action="store_true")  # section 6 alone (form 0's paths: lib_check)
a = ap.parse_args()
LM = ext.load("tune", ["src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"],
              log="/tmp/build-tune.log")
if a.build:
    print("[nvfp4] built")
    sys.exit(0)
if not hasattr(LM, "load_nvfp4"):
    sys.exit("[nvfp4] this tree's linear has no NVFP4 at every M (PLUS_LIN_NVFP4_ALL_M)")

HAS_MID = hasattr(LM, "mid_cands")  # P2924 lin_mid in this tree
if a.mid_only:
    a.mid = True
    if not HAS_MID:
        sys.exit("[nvfp4] --mid-only: this tree's linear has no P2924 lin_mid")
if a.muse_only:
    a.muse = True
if a.muse and not hasattr(LM, "nv_muse"):
    sys.exit("[nvfp4] --muse: this tree's linear has no muse forms (PLUS_LIN_NV_MUSE)")
torch.manual_seed(0)
GBS, BF16_FLOPS = 237e9, 103e12
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64, device="cuda")
ok = True


def say(msg):
    print(f"[nvfp4] {msg}", flush=True)


def check(cond, msg):
    global ok
    ok &= bool(cond)
    say(f"{msg}: {'ok' if cond else 'FAIL'}")


def same(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int16) if x.dtype == torch.bfloat16 else x.view(torch.int32),
                                              y.view(torch.int16) if y.dtype == torch.bfloat16 else y.view(torch.int32))


# ---- the tensors: a checkpoint's (--model) or random ones of the same shapes ------------------------------------------
class Ckpt:
    """modelopt NVFP4 tensors of a safetensors checkpoint, read with pread (then dropped from the page cache)"""

    def __init__(self, d):
        self.d = d
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}
        for f in sorted(set(idx.values())):
            with open(os.path.join(d, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            for k, v in h.items():
                if k != "__metadata__":
                    self.hdr[k] = (f, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0],
                                   v["dtype"], v["shape"])

    def raw(self, name):
        f, off, nb, _, shape = self.hdr[name]
        fd = os.open(os.path.join(self.d, f), os.O_RDONLY)
        try:
            b = bytearray(nb)
            mv, got = memoryview(b), 0
            while got < nb:
                got += os.preadv(fd, [mv[got:]], off + got)
            if hasattr(os, "posix_fadvise"):  # (Linux)
                os.posix_fadvise(fd, off, nb, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return b

    def nvfp4(self, w):
        """(codes u8 [n, k/2], scales u8 [n, k/16], g) of weight tensor name w"""
        g = struct.unpack("<f", bytes(self.raw(w + "_scale_2")[:4]))[0]
        c, s = (torch.frombuffer(self.raw(nm), dtype=torch.uint8).view(*self.hdr[nm][4]) for nm in (w, w + "_scale"))
        return c, s, g

    def table(self, path, names, world):
        """a tensor table (tools/tensor_table.py's columns) of names: codes / scales by their rule, globals rep"""
        cols = "name file offset nbytes dtype shape layer block part tp lin".split()
        with open(path, "w") as f:
            f.write("\t".join(cols) + "\n")
            for w, rule in names:
                for nm, tp in ((w, rule), (w + "_scale", rule), (w + "_scale_2", "rep")):
                    fl, off, nb, dt, shape = self.hdr[nm]
                    sh = "x".join(map(str, shape)) if shape else "-"
                    f.write("\t".join([nm, fl, str(off), str(nb), dt, sh, "-1", "test", "-", tp if world > 1 else "rep",
                                       "-"]) + "\n")


def rand_nvfp4(n, k, gen):
    """random stored NVFP4: every code (incl. −0), scales mostly normal around 1, some subnormal (as the checkpoint's
    2^-9 floor) and zero"""
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=gen)
    s = torch.randint(0x30, 0x41, (n, k // 16), dtype=torch.uint8, generator=gen)
    pick = torch.rand(n, k // 16, generator=gen)
    s[pick < 0.02] = torch.randint(1, 8, (int((pick < 0.02).sum()),), dtype=torch.uint8, generator=gen)
    s[pick > 0.998] = 0
    return codes, s, 7.5e-5


def deq(codes, scales, g):
    """fp64 [n, k] = e2m1 · e4m3 · g (the official formula's weights)"""
    c = codes.cuda()
    q = torch.stack([(c & 15).long(), (c >> 4).long()], -1).view(c.shape[0], -1)
    v = E2M1[q & 7] * torch.where(q >= 8, -1.0, 1.0).double()
    s = scales.cuda().view(torch.float8_e4m3fn).float().double()
    return (v.view(c.shape[0], -1, 16) * s.unsqueeze(-1)).view(c.shape[0], -1) * g


L = a.layer
P = f"model.language_model.layers.{L}.self_attn."
ck = Ckpt(a.model) if a.model else None
gen = torch.Generator().manual_seed(1)
if ck:
    q, k_, v, gt, o = (ck.nvfp4(P + nm + ".weight") for nm in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"))
    head = ck.nvfp4("lm_head.weight")
    say(f"checkpoint {a.model}: layer {L} q {tuple(q[0].shape)} k {tuple(k_[0].shape)} gate {tuple(gt[0].shape)} "
        f"o {tuple(o[0].shape)} lm_head {tuple(head[0].shape)} · global scales q {q[2]:.6g} k {k_[2]:.6g} "
        f"v {v[2]:.6g} gate {gt[2]:.6g}")
else:
    q, k_, v, gt = (rand_nvfp4(n, 6656, gen) for n in (4096, 256, 256, 4096))  # one global scale (as the checkpoint's)
    o, head = rand_nvfp4(6656, 4096, gen), rand_nvfp4(202048, 6656, gen)
    say("random tensors of Muse Glimmer 1.5's shapes (no --model)")
H = q[0].shape[1] * 2
nq, nkv = q[0].shape[0], k_[0].shape[0]


def cut_rows(t, r, W):
    n = t[0].shape[0] // W
    return t[0][r * n:(r + 1) * n].contiguous(), t[1][r * n:(r + 1) * n].contiguous(), t[2]


def cut_cols(t, r, W):
    c, s = t[0].shape[1] // W, t[1].shape[1] // W
    return t[0][:, r * c:(r + 1) * c].contiguous(), t[1][:, r * s:(r + 1) * s].contiguous(), t[2]


def fuse(parts):
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), parts[0][2]


# per rank: (name, (codes, scales, g), fp32 out)
qkvg1 = fuse([q, k_, v, gt])
SHAPES = [("qkvg TP1", qkvg1, False), ("qkvg TP2", fuse([cut_rows(t, 0, 2) for t in (q, k_, v, gt)]), False),
          ("o TP1", o, False), ("o TP2", cut_cols(o, 0, 2), False),
          ("head TP2", cut_rows(head, 0, 2), True), ("head TP1", head, True)]

xs = {}


def xin(k):
    if k not in xs:
        x = torch.randn(8192, k, device="cuda") * torch.exp(torch.randn(8192, 1, device="cuda") * 0.5)
        if a.x:
            t = torch.load(a.x, map_location="cuda")
            t = t.reshape(-1, t.shape[-1])
            if t.shape[-1] >= k:
                x[:min(8192, t.shape[0])] = t[:8192, :k].float()
        xs[k] = x.bfloat16().contiguous()
    return xs[k]


def mid_set(on):
    if HAS_MID:
        LM.patch_set("lin_mid", on)


def passes(h, x, M, f32):  # the reference: the decode kernel (P2924 off)
    mid_set(False)
    y = torch.cat([LM.run([h], x[m0:m0 + min(64, M - m0)].contiguous(), min(64, M - m0), f32)[0]
                   for m0 in range(0, M, 64)])
    mid_set(True)
    return y


def all_paths(h, x, M, f32):
    out = {}
    mid_set(False)
    for lab, t in (("p004", -1), ("p004 Row", 0), ("p004 Small", 1), ("p004 Small5", 2)):
        LM.p004_tile(t)
        out[lab] = LM.run([h], x, M, f32)[0]
    LM.p004_tile(-1)
    LM.patch_set("gemm_tune", False)
    out["base"] = LM.run([h], x, M, f32)[0]
    LM.patch_set("gemm_tune", True)
    mid_set(True)
    if HAS_MID and M <= 256:
        out["mid"] = LM.run([h], x, M, f32)[0]
    return out


if not (a.mid_only or a.muse_only):  # sections 1–4 (--mid-only: section 5 alone; --muse-only: section 6)
    # ---- 1. bits ------------------------------------------------------------------------------------------------------------
    say("1. bits: every path at M > 64 == the decode kernel's 64-row passes")
    for name, t, f32 in SHAPES:
        h = LM.load_nvfp4(t[0], t[1], t[2], 0)
        n, k, split = LM.info(h)[:3]
        x = xin(k)
        bad = []
        for M in ((65, 128, 256) if name.startswith("head") else (65, 100, 128, 256, 1000, 8192)):
            for ff in ((True, False) if M in (256, 8192) or f32 else (False,)):
                ref = passes(h, x, M, ff)
                for lab, y in all_paths(h, x, M, ff).items():
                    if not same(y, ref):
                        bad.append(f"M {M} {'fp32' if ff else 'bf16'} {lab}")
        y32, yb = LM.run([h], x, 256, True)[0], LM.run([h], x, 256, False)[0]
        bf_ok = same(yb, y32.bfloat16())
        check(not bad and bf_ok, f"{name} n {n} k {k} split {split}: paths == decode passes"
              f"{' (' + '; '.join(bad[:4]) + ')' if bad else ''} · bf16 out == bf16(fp32 out) {'ok' if bf_ok else 'FAIL'}")
        LM.free_lin(h)
    for n, k, split in ((512, 6656, 0), (256, 4096, 0), (256, 4096, 8)):  # K splits: sp:: (S 2, 4), passes (S 8)
        c, s, g = rand_nvfp4(n, k, gen)
        h = LM.load_nvfp4(c, s, g, split)
        sp = LM.info(h)[2]
        x = xin(k)
        bad = [f"M {M} {lab}" for M in (65, 128, 1000) for lab, y in all_paths(h, x, M, False).items()
               if not same(y, passes(h, x, M, False))]
        bad += [f"M {M} fp32 {lab}" for M in (256,) for lab, y in all_paths(h, x, M, True).items()
                if not same(y, passes(h, x, M, True))]
        check(not bad, f"split {sp} n {n} k {k}: paths == decode passes{' (' + '; '.join(bad[:4]) + ')' if bad else ''}")
        LM.free_lin(h)

    # ---- 2. load ------------------------------------------------------------------------------------------------------------
    say("2. load: q ‖ k ‖ v ‖ gate one Lin == the four; lin_upload through a table == lin_load_nvfp4")
    hf = LM.load_nvfp4(qkvg1[0], qkvg1[1], qkvg1[2], 1)
    hp = [LM.load_nvfp4(t[0], t[1], t[2], 1) for t in (q, k_, v, gt)]
    fus_ok = True
    for M in (64, 256):
        x = xin(H)
        yf = LM.run([hf], x, M, False)[0]
        yp = torch.cat([LM.run([h], x, M, False)[0] for h in hp], 1)
        fus_ok &= same(yf, yp)
    check(fus_ok, f"q ‖ k ‖ v ‖ gate ({nq} + {nkv} + {nkv} + {nq} rows) == four Lins, M 64 / 256")
    for h in [hf] + hp:
        LM.free_lin(h)
    if ck:
        tmp = tempfile.mkdtemp(prefix="nvfp4-")
        attn = [P + nm + ".weight" for nm in ("q_proj", "k_proj", "v_proj", "gate_proj")]
        rules = [(w, "d0") for w in attn] + [(P + "o_proj.weight", "d1"), ("lm_head.weight", "d0")]
        up_bad = []
        for W in (1, 2):
            tsv = a.table or os.path.join(tmp, f"w{W}.tsv")
            if not a.table:
                ck.table(tsv, rules, W)
            for r in range(W):
                cases = [("qkvg", attn, fuse([cut_rows(t, r, W) for t in (q, k_, v, gt)]), False),
                         ("o", [P + "o_proj.weight"], cut_cols(o, r, W), False)]
                if W == 2:
                    cases.append(("lm_head", ["lm_head.weight"], cut_rows(head, r, W), True))
                for lab, names, t, f32 in cases:
                    hu, hl = LM.upload(a.model, tsv, r, W, names), LM.load_nvfp4(t[0], t[1], t[2], 0)
                    x = xin(t[0].shape[1] * 2)
                    for M in (64, 256):
                        if LM.info(hu) != LM.info(hl) or not same(LM.run([hu], x, M, f32)[0], LM.run([hl], x, M, f32)[0]):
                            up_bad.append(f"world {W} rank {r} {lab} M {M}")
                    LM.free_lin(hu), LM.free_lin(hl)
        check(not up_bad, f"lin_upload ({a.table or 'table written here'}: world 1; world 2 ranks 0, 1) == lin_load_nvfp4 "
              f"of the bytes cut here"
              f"{' (' + '; '.join(up_bad[:4]) + ')' if up_bad else ''}")

    # ---- 3. accuracy ----------------------------------------------------------------------------------------------------------
    say("3. accuracy: fp32 out vs the official formula in fp64 (w = e2m1 · e4m3 · g), M 256")
    for name, t, f32 in SHAPES:
        h = LM.load_nvfp4(t[0], t[1], t[2], 0)
        n, k = LM.info(h)[:2]
        x = xin(k)[:256]
        rows = torch.cat([torch.arange(4096), torch.arange(n - 4096, n)]) if n > 8192 else torch.arange(n)
        wd = deq(t[0][rows], t[1][rows], t[2])
        y = LM.run([h], x, 256, True)[0][:, rows.cuda()].double()
        ref = x.double() @ wd.T
        mag = x.double().abs() @ wd.abs().T
        rel = ((y - ref).abs() / mag.clamp_min(1e-300)).max().item()
        check(rel <= 1e-5, f"{name}: max |y − ref| / Σ|x·w| {rel:.2e} over {len(rows)} rows")
        del wd, ref, mag
        LM.free_lin(h)

    # ---- 3b. the reference dump ----------------------------------------------------------------------------------------------
    if a.ref and ck:
        from safetensors import safe_open
        fn = os.path.join(a.ref, a.ref_name + ".safetensors")
        say(f"3b. reference dump {fn}: the TP1 Lins (default path) on its rows")
        MUL = torch.tensor(0.19611613513818404, dtype=torch.float32, device="cuda")
        CAP = torch.tensor(20.0, dtype=torch.float32, device="cuda")

        def vs_ref(lab, ours, ref, mag):
            o, r = ours.float(), ref.cuda().float()
            ulp = torch.where(r == 0, torch.zeros_like(r), torch.exp2(torch.floor(torch.log2(r.abs())) - 7))
            worst = ((o - r).abs() / (ulp + 1e-5 * mag).clamp_min(1e-30)).max().item()
            eq = (ours.view(torch.int16) == ref.cuda().view(torch.int16)).float().mean().item() * 100
            return worst <= 1.0, f"{lab} {eq:.2f} % bitwise, {worst:.2f}"

        with safe_open(fn, "pt", device="cpu") as d:
            keys = set(d.keys())
            psel, plg = d.get_tensor("pos_sel").long(), d.get_tensor("pos_lg").long()
            for ly in sorted({int(kk.split(".")[0][1:]) for kk in keys if kk.endswith(".q_lin")}):
                pl = f"model.language_model.layers.{ly}.self_attn."
                parts = [ck.nvfp4(pl + nm + ".weight") for nm in ("q_proj", "k_proj", "v_proj", "gate_proj")]
                fw, ow = fuse(parts), ck.nvfp4(pl + "o_proj.weight")
                hq, ho = LM.load_nvfp4(fw[0], fw[1], fw[2], 0), LM.load_nvfp4(ow[0], ow[1], ow[2], 0)
                x, og = d.get_tensor(f"L{ly}.a").cuda().contiguous(), d.get_tensor(f"L{ly}.og").cuda().contiguous()
                P_ = x.shape[0]
                y, yo = LM.run([hq], x, P_, False)[0], LM.run([ho], og, P_, False)[0]
                m1 = (x.double().abs() @ deq(fw[0], fw[1], fw[2]).abs().T).float()
                m2 = (og.double().abs() @ deq(ow[0], ow[1], ow[2]).abs().T).float()
                a0, a1, a2 = nq, nq + nkv, nq + 2 * nkv
                res = [vs_ref("q_lin", y[:, :a0], d.get_tensor(f"L{ly}.q_lin"), m1[:, :a0]),
                       vs_ref("k_lin", y[:, a0:a1], d.get_tensor(f"L{ly}.k_lin"), m1[:, a0:a1]),
                       vs_ref("g", y[:, a2:], d.get_tensor(f"L{ly}.g"), m1[:, a2:]),
                       vs_ref("y", yo, d.get_tensor(f"L{ly}.y"), m2)]
                if a.ref_v:
                    res.append(vs_ref("v", y[:, a1:a2], d.get_tensor(f"L{ly}.v")[psel].reshape(P_, -1), m1[:, a1:a2]))
                check(all(r[0] for r in res), f"layer {ly} ({P_} rows, M {P_}): " + " · ".join(r[1] for r in res) +
                      " (% equal bits, max |d| / (1 ulp + 1e-5 Σ|x·w|))")
                LM.free_lin(hq), LM.free_lin(ho)
                del m1, m2
            idx = torch.tensor([int((psel == p).nonzero()[0]) for p in plg.tolist()])
            hN = d.get_tensor("hN")[idx].cuda().contiguous()
            lref = d.get_tensor("logits").cuda()
        hh = LM.load_nvfp4(head[0], head[1], head[2], 0)
        raw = LM.run([hh], hN, hN.shape[0], True)[0]
        LM.free_lin(hh)
        fin = torch.tanh(raw * MUL / CAP) * CAP
        mag = torch.zeros_like(raw)
        for r0 in range(0, head[0].shape[0], 16384):
            mag[:, r0:r0 + 16384] = (hN.double().abs() @ deq(head[0][r0:r0 + 16384], head[1][r0:r0 + 16384],
                                                              head[2]).abs().T).float()
        worst = ((fin - lref).abs() / (0.19611613513818404 * 1e-5 * mag + 4e-6)).max().item()
        am = (fin.argmax(-1) == lref.argmax(-1)).float().mean().item() * 100
        check(worst <= 1.0 and am == 100.0, f"logits ({hN.shape[0]} rows × {raw.shape[1]}): max |d| / bound {worst:.2f} · "
              f"argmax the dump's {am:.1f} %")
        del mag

    # ---- 4. ms ----------------------------------------------------------------------------------------------------------------
    if not a.no_time:
        say("4. ms (cold weights) vs floor = max(bytes / 237 GB/s, FLOPs / 103 TFLOPS)")
        for name, t, f32 in SHAPES:
            h = LM.load_nvfp4(t[0], t[1], t[2], 0)
            n, k = LM.info(h)[:2]
            wb = n * k * 9 // 16
            copies = max(1, -(-64 * 2 ** 20 // wb))
            hs = [h] + [LM.load_nvfp4(t[0], t[1], t[2], 0) for _ in range(copies - 1)]
            x = xin(k)
            out = []
            Ms = (1, 4, 16, 64, 128, 256) + (() if name.startswith("head") else (8192,))
            for M in Ms:
                it = 200 if wb * 1.0 + M * n * 2 < 2 ** 27 else 20
                ms = LM.bench([[c] for c in hs], x, M, f32, it if M < 8192 else 10)
                fl = max((wb + M * k * 2 + M * n * (4 if f32 else 2)) / GBS, 2.0 * M * n * k / BF16_FLOPS) * 1e3
                out.append(f"M{M} {ms * 1e3:.1f} µs ({ms / fl:.2f}×)")
            line = " · ".join(out)
            if 8192 in Ms:
                LM.patch_set("gemm_tune", False)
                mb = LM.bench([[c] for c in hs], x, 8192, f32, 10)
                LM.patch_set("gemm_tune", True)
                line += f" · base (P004 off) M8192 {mb * 1e3:.1f} µs"
            say(f"  {name} {n}×{k} ({wb / 2 ** 20:.1f} MiB, {copies} copies): {line}")
            for c in hs:
                LM.free_lin(c)
# ---- 5. P2924 lin_mid + P004's NVFP4 tiles ---------------------------------------------------------------------------------
def cstr(c):
    return f"NT{c[0]} CK{c[1]} ST{c[2]} q{c[3]} G{c[4]} nc{c[5]} W{c[6]}"


# the DFlash-2 drafter's W4A16 Lins (glim-u3.md §5, a rank's n × K; random codes / scales of those shapes — o is the
# target's o shape): q, down, fc, gate‖up at world 1 / 2
DRAFT = [("d.q TP1", 4096, 6656), ("d.q TP2", 2048, 6656), ("d.down TP1", 6656, 19968), ("d.down TP2", 6656, 9984),
         ("d.fc TP1", 6656, 33280), ("d.fc TP2", 3328, 33280), ("d.gate‖up TP1", 39936, 6656),
         ("d.gate‖up TP2", 19968, 6656)]
ATTN = {"qkvg TP1", "qkvg TP2", "o TP1", "o TP2"}  # their old paths at M ≤ 256: glim-u4 run 1 (not measured again)


def shape_iter(heads=False):
    for name, t, f32 in SHAPES[:4] + ([SHAPES[4]] if heads else []):
        yield name, t, f32
    for name, n, k in DRAFT:
        yield name, rand_nvfp4(n, k, gen), False


def floor_us(wb, n, k, M, f32):
    return max((wb + M * k * 2 + M * n * (4 if f32 else 2)) / GBS, 2.0 * M * n * k / BF16_FLOPS) * 1e6


if a.mid and HAS_MID:
    MB = (25, 32, 40, 48, 56, 64, 72, 96, 100, 128, 160, 192, 256)
    say("5. P2924 lin_mid: every launch shape and the rule's choice == the decode kernel's 64-row passes; P004's NVFP4 "
        "tiles (Row, Small, Small5) == the passes at 128 / 256 / 1024 rows")
    for name, t, f32 in shape_iter(heads=True):
        h = LM.load_nvfp4(t[0], t[1], t[2], 0)
        n, k = LM.info(h)[:2]
        x = xin(k)
        bad, nl = [], 0
        for pdl in (True, False):
            LM.patch_set("lin_pdl", pdl)
            for M in (MB if pdl else (48, 128)):
                cs0 = LM.mid_cands(h, M, f32)
                if not cs0:
                    continue
                for ff in ((False, True) if M in (64, 256) and not f32 else (f32,)):
                    ref = passes(h, x, M, ff)
                    cs = LM.mid_cands(h, M, ff)
                    for ci in list(range(len(cs))) + [-1]:
                        LM.mid_force(ci)
                        y = LM.run([h], x, M, ff)[0]
                        nl += 1
                        if not same(y, ref):
                            bad.append(f"mid M {M} {'fp32' if ff else 'bf16'} P061 {'on' if pdl else 'off'} "
                                       f"{cstr(cs[ci]) if ci >= 0 else 'choice'}")
                    LM.mid_force(-1)
        LM.patch_set("lin_pdl", True)
        for M in ((128, 256) if name.startswith("head") else (128, 256, 1024)):
            ref = passes(h, x, M, f32)
            mid_set(False)
            for tl in (0, 1, 2):
                LM.p004_tile(tl)
                nl += 1
                if not same(LM.run([h], x, M, f32)[0], ref):
                    bad.append(f"p004 M {M} tile {tl}")
            LM.p004_tile(-1)
            mid_set(True)
        check(not bad, f"{name} n {n} k {k}: {nl} launches == decode passes{' (' + '; '.join(bad[:4]) + ')' if bad else ''}")
        LM.free_lin(h)

    if not a.no_time:
        say("5b. µs (cold weights; P004 · P061 on): old = the paths P2924 replaces (patch off; the target's four shapes: run 1), "
            "mid = the rule's choice, then every shape; P004's NVFP4 tiles at 128 / 256 / 1024 rows")
        for name, t, f32 in shape_iter(heads=True):
            h = LM.load_nvfp4(t[0], t[1], t[2], 0)
            n, k = LM.info(h)[:2]
            wb = n * k * 9 // 16
            copies = max(1, -(-64 * 2 ** 20 // wb))
            hs = [h] + [LM.load_nvfp4(t[0], t[1], t[2], 0) for _ in range(copies - 1)]
            x = xin(k)

            def bench(M):
                return LM.bench([[c] for c in hs], x, M, f32, 200 if M <= 256 else 20) * 1e3

            for M in (32, 48, 64, 96, 128, 192, 256):
                cs = LM.mid_cands(hs[0], M, f32)
                if not cs and name in ATTN | {"head TP2"}:
                    continue
                fl = floor_us(wb, n, k, M, f32)
                line = f"  {name} M{M}:"
                if name not in ATTN:
                    mid_set(False)
                    old = bench(M)
                    mid_set(True)
                    line += f" old {old:.1f} µs ({old / fl:.2f}×) ·"
                if not cs:
                    say(line + f" (no P2924 shape) · floor {fl:.1f}")
                    continue
                ch = bench(M)
                pick = next((i for i, c in enumerate(cs) if c[7]), -1)
                say(line + f" default {ch:.1f} µs ({ch / fl:.2f}×) [{cstr(cs[pick]) if pick >= 0 else 'not taken'}]"
                    f" · floor {fl:.1f}")
                for ci in range(len(cs)):
                    LM.mid_force(ci)
                    us = bench(M)
                    say(f"      {cstr(cs[ci])}: {us:.1f} µs ({us / fl:.2f}×)")
                LM.mid_force(-1)
            mid_set(False)
            for M in ((128, 256) if name.startswith("head") else (128, 256, 1024)):
                fl = floor_us(wb, n, k, M, f32)
                res = []
                for tl, lab in ((0, "Row"), (1, "Small"), (2, "Small5")):
                    if lab == "Small" and M <= 256 and name in ATTN:
                        continue  # = the old path at ≤ 256 rows, run 1
                    LM.p004_tile(tl)
                    us = bench(M)
                    res.append(f"{lab} {us:.1f} µs ({us / fl:.2f}×)")
                LM.p004_tile(-1)
                if M > 256 or name not in ATTN:
                    us = bench(M)
                    res.append(f"auto {us:.1f} µs ({us / fl:.2f}×)")
                say(f"  {name} P004 M{M}: " + " · ".join(res) + f" · floor {fl:.1f}")
            mid_set(True)
            for c in hs:
                LM.free_lin(c)

# ---- 6. muse forms 1 / 2 ----------------------------------------------------------------------------------------------------
if a.muse:
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
    from nvfp4_ref import muse_dequant, muse_gs  # noqa: E402

    def muse_lin(t, form, split=0):
        """(handle, scale): t's Lin in form 1 (scale = the stored weight_scale_2) or 2 (scale = muse_gs(ws2)'s gs)"""
        h = LM.load_nvfp4(t[0], t[1], t[2], split)
        sc = muse_gs(t[2])[1] if form == 2 else t[2]
        LM.nv_muse(h, sc, form == 2)
        return h, sc

    say("6. forms 1 / 2 (lin_nvfp4_muse): (a) operands == nvfp4_ref.muse_dequant; (b) every path == the decode kernel's "
        "64-row passes; (c) form 0: lib_check")
    # (a) x = identity rows: y[m, j] = w[j, m] exactly (one bf16 product a sum, no scale)
    OPS = [("qkvg TP2", SHAPES[1][1]), ("o TP2", SHAPES[3][1]),
           ("head TP2 rows 0 … 8191", tuple(v[:8192].contiguous() if i < 2 else v for i, v in enumerate(SHAPES[4][1]))),
           ("split 8 256×4096", rand_nvfp4(256, 4096, gen))]
    for form in (1, 2):
        for name, t in OPS:
            h, sc = muse_lin(t, form, 8 if name.startswith("split") else 0)
            n, k = LM.info(h)[:2]
            y = LM.run([h], torch.eye(k, dtype=torch.bfloat16, device="cuda"), k, True)[0]
            ref = muse_dequant(t[0], t[1], sc, form == 2).float().T.cuda()  # (the reference on the CPU: IEEE fp32)
            nbad = int((y != ref).sum())
            check(nbad == 0, f"(a) form {form} {name} n {n} k {k} (scale {sc:.9g}): operands == muse_dequant"
                  f"{'' if nbad == 0 else f' ({nbad} differ)'}")
            LM.free_lin(h)
            del y, ref
    # (b) section 1's paths (P004 auto / Row / Small / Small5, base, P2924 at ≤ 256 rows) at its M, both outputs
    for form in (1, 2):
        for name, t, f32 in SHAPES:
            h, _ = muse_lin(t, form)
            n, k, split = LM.info(h)[:3]
            x = xin(k)
            bad = []
            for M in ((65, 128, 256) if name.startswith("head") else (65, 100, 128, 256, 1000, 8192)):
                for ff in ((True, False) if M in (256, 8192) or f32 else (False,)):
                    ref = passes(h, x, M, ff)
                    bad += [f"M {M} {'fp32' if ff else 'bf16'} {lab}" for lab, y in all_paths(h, x, M, ff).items()
                            if not same(y, ref)]
            bf_ok = same(LM.run([h], x, 256, False)[0], LM.run([h], x, 256, True)[0].bfloat16())
            check(not bad and bf_ok, f"(b) form {form} {name} n {n} k {k} split {split}: paths == decode passes"
                  f"{' (' + '; '.join(bad[:4]) + ')' if bad else ''} · bf16 out == bf16(fp32 out) {'ok' if bf_ok else 'FAIL'}")
            LM.free_lin(h)
        for n, k, split in ((512, 6656, 0), (256, 4096, 0), (256, 4096, 8)):  # K splits: sp:: (S 2, 4), passes (S 8)
            h, _ = muse_lin(rand_nvfp4(n, k, gen), form, split)
            sp = LM.info(h)[2]
            x = xin(k)
            bad = [f"M {M} {lab}" for M in (65, 128, 1000) for lab, y in all_paths(h, x, M, False).items()
                   if not same(y, passes(h, x, M, False))]
            bad += [f"M 256 fp32 {lab}" for lab, y in all_paths(h, x, 256, True).items() if not same(y, passes(h, x, 256, True))]
            check(not bad, f"(b) form {form} split {sp} n {n} k {k}: paths == decode passes"
                  f"{' (' + '; '.join(bad[:4]) + ')' if bad else ''}")
            LM.free_lin(h)
    # (b) P2924: every launch shape and the choice (the target's attention shapes in form 2, the drafter's in form 1)
    if HAS_MID:
        mids = [(2, nm, t, f32) for nm, t, f32 in SHAPES[:4]] + [(1, nm, rand_nvfp4(n, k, gen), False) for nm, n, k in DRAFT]
        for form, name, t, f32 in mids:
            h, _ = muse_lin(t, form)
            n, k = LM.info(h)[:2]
            x = xin(k)
            bad, nl = [], 0
            for pdl, Ms in ((True, (25, 48, 64, 100, 128, 256)), (False, (48,))):
                LM.patch_set("lin_pdl", pdl)
                for M in Ms:
                    for ff in ((False, True) if M in (64, 256) else (False,)):
                        cs = LM.mid_cands(h, M, ff)
                        if not cs:
                            continue
                        ref = passes(h, x, M, ff)
                        for ci in list(range(len(cs))) + [-1]:
                            LM.mid_force(ci)
                            nl += 1
                            if not same(LM.run([h], x, M, ff)[0], ref):
                                bad.append(f"M {M} {'fp32' if ff else 'bf16'} P061 {'on' if pdl else 'off'} "
                                           f"{cstr(cs[ci]) if ci >= 0 else 'choice'}")
                        LM.mid_force(-1)
            LM.patch_set("lin_pdl", True)
            check(not bad, f"(b) form {form} P2924 {name} n {n} k {k}: {nl} launches == decode passes"
                  f"{' (' + '; '.join(bad[:4]) + ')' if bad else ''}")
            LM.free_lin(h)
    # (b) pair (fp32: lin_forward_f32_pair) and parts (bf16: lin_forward_parts) calls == one call per Lin
    to = SHAPES[2][1]  # o TP1, then two more Lins of its shape (same K and split)
    hs = [muse_lin(t, f)[0] for t, f in ((to, 2), (rand_nvfp4(to[0].shape[0], to[0].shape[1] * 2, gen), 2), (to, 1))]
    x = xin(LM.info(hs[0])[1])
    bad = []
    for M in (16, 64, 200):
        if not all(same(y, LM.run([h], x, M, True)[0]) for y, h in zip(LM.run(hs[:2], x, M, True), hs[:2])):
            bad.append(f"pair M {M}")
        if not all(same(y, LM.run([h], x, M, False)[0]) for y, h in zip(LM.run(hs, x, M, False), hs)):
            bad.append(f"parts M {M}")
    check(not bad, f"(b) pair / parts of NVFP4 forms 2, 2, 1 == one call each, M 16 / 64 / 200"
          f"{' (' + '; '.join(bad) + ')' if bad else ''}")
    for h in hs:
        LM.free_lin(h)
    # µs: form 2 vs form 0 at the decode / verify rows (cold weights: copies rotated past L2; patches at their defaults)
    if not a.no_time:
        say("6. µs (cold weights) form 2 vs form 0 at M 1 / 16 / 64")
        for name, t, f32 in SHAPES:
            n, k = t[0].shape[0], t[0].shape[1] * 2
            wb = n * k * 9 // 16
            copies = max(1, -(-64 * 2 ** 20 // wb))
            x = xin(k)
            res = {}
            for form in (0, 2):
                hs = [LM.load_nvfp4(t[0], t[1], t[2], 0) for _ in range(copies)]
                if form:
                    sc = muse_gs(t[2])[1]
                    for h in hs:
                        LM.nv_muse(h, sc, True)
                res[form] = [LM.bench([[c] for c in hs], x, M, f32, 200 if wb < 2 ** 27 else 20) * 1e3 for M in (1, 16, 64)]
                for h in hs:
                    LM.free_lin(h)
            say(f"  {name} {n}×{k}: " + " · ".join(f"M{M} {u0:.1f} → {u2:.1f} µs ({u2 / u0:.3f}×)"
                                                 for M, u0, u2 in zip((1, 16, 64), res[0], res[2])))
say("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
