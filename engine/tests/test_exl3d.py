#!/usr/bin/env python3
"""test_exl3d.py — the EXL3 dense linear library (src/kernels/exl3, exl3_dense.h; built by tests/bind/exl3d_k.cu) on
synthetic weights (random trellis words, fixed seeds), beside the same library at the base revision (lib_check's base:
the newest common-* tag, or --base <rev>) as a second translation unit:
  Mac, in a dev export:  python3 engine/tests/test_exl3d.py --prep [--base <rev>]   (stages the base's kernels/exl3,
                         core/common.h and kernels/expert/fmt_exl3.cuh from the plus tree into scratch/exl3d_base, its
                         switches P1300–P1312 on (the library's defaults; the later ones off), an empty model/consts.h,
                         includes made relative — nothing of the base changed — + exl3_ref.py (Ergo's tools/ref, --ref))
  node (dev container):  python3 engine/tests/test_exl3d.py [--shapes ergo|<name,…>] [--no-time] [--build]
Per shape (default: one TP4 rank of Ergo — wqkv, wo, shared up / down at K 6 and 5, dense L0 up / down and head K 6):
  a. bitwise == the base library at the same switches (P1300–P1312 on): M 1 / 8 / 32 dec, 4096 prefill
     (fp32 out; bf16 at M 1 / 4096; acc at M 8); pair / epilogue entries at M 8 (K 8) and 32 (K 5)
  b. xh == exl3_ref.rotate_in and W' == exl3_ref.wprime bitwise; y (fp32) vs fp64 of the same math (xh, W' exact) at
     M 8 dec and 256 prefill: |Δ| ≤ 2^-20 · Σ|xh·W'| carried through the output transform (test_gemmlib's rule; rms
     printed beside torch fp32's, TF32 off, on the same operands) — head: columns 0 … 8191
  c. batch invariance, bitwise: dec rows alone (M 1) and of M 8 == the rows of M 32; prefill 2 × 2048 == 4096, a row
     alone and rows [1000, 1200) == the same rows of 4096
  d. µs per call (CUDA graph of back-to-back calls over weight copies > L2, bf16 out) at M 1 / 8 / 32 dec and 4096
     prefill vs the floor: bytes / 237.6 GB/s (trellis + signs + x + y; prefill + xh) and FLOPs / 90 TFLOPS
  e. output row stride: y at [off, off + out) of [M, 2·out] rows (ldy 2·out, off out: a partial in the second half of
     all-reduce rows) == the contiguous call, bitwise, the other columns untouched — every store path: fused (cluster
     and partials + finish), w2, mid / mid_fr / mid_tk, P1304, P1308, tiled (switches off), the pair / epilogue finishes
  --dk (node, no base staging needed): the off-by-default P1313 (dec kind ≤ 64 rows) and P1314 (prefill kind) against
     the current paths at Ergo's TP4 shapes — bitwise at M 1 / 4 / 8 / 9 / 16 / 32 / 36 and prefill 2048 / 300, then µs
     and Ergo's 64-layer sums (dk_main)
  --q8 (node, no base staging): the 8-bit prefill kinds (kExl3Prefill8 int8, kExl3PrefillF8 fp8, kExl3PrefillF8U fp8
     with DeepSeek act_quant's ue8m0 scale a 32-block — the scale word's 4 bytes checked; q8_pf.cuh; --q8-forms) at Ergo's TP4 shapes (--shapes dsv41: one TP2 rank of
     DeepSeek-V4.1-Flash's EXL3 linears), Ergo's switches (P1300–P1314 on) for the A16 side — operand == the rule bitwise, y vs fp64 of the
     8-bit formula, rel rms vs A16, batch invariance and output modes bitwise, µs at M 4096 / 2048 vs the 8-bit FLOP
     floor; the operand given (exl3_operand8 rows == rotate8's bytes and scales, whole and by column quarters, relu²
     in front; exl3_linear_q8 on them == the call on x, bitwise; µs without the operand pass) (q8_main)"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))
STAGE = os.path.join(TREE, "scratch", "exl3d_base")

ap = argparse.ArgumentParser()
ap.add_argument("--prep", action="store_true", help="Mac: stage the base library (scratch/exl3d_base)")
ap.add_argument("--plus", default="", help="--prep: the plus tree (default: the git tree this export is under)")
ap.add_argument("--base", default="", help="--prep: the plus revision whose common kernels/exl3 is the reference "
                "(default: the newest common-* tag, as lib_check)")
ap.add_argument("--ref", default="models/ergo/tools/ref/exl3_ref.py", help="--prep: exl3_ref.py (rotate_in, wprime, "
                "fwht, HAD_SCALE), a path in the plus tree")
ap.add_argument("--shapes", default="ergo")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--dk", action="store_true", help="P1313 / P1314 (off by default) vs the current paths: bits, µs")
ap.add_argument("--dk-var", default="dk", help="--dk: the P1313 placements timed beside the current path (dk std lite)")
ap.add_argument("--q8", action="store_true", help="the 8-bit prefill kinds (int8 / fp8 / fp8u): operand, formula, bits, µs")
ap.add_argument("--q8-forms", default="int8,fp8,fp8u", help="--q8: the forms (fp8u: fp8 with act_quant's ue8m0 scale)")
ap.add_argument("--dsv41", action="store_true", help="DeepSeek-V4.1's TP2 dense shapes at decode rows: bits, µs, op groups")
ap.add_argument("--dsv41-pf", action="store_true", help="DeepSeek-V4.1's TP2 dense shapes at a prompt chunk's prefill "
                "calls: P1304 / P1314 × slabs / P1321 bits, µs, the chunk's sums")
ap.add_argument("--pf-parts", action="store_true", help="--dsv41-pf: also the rotation alone and the GEMM alone a call")
ap.add_argument("--pf-rot", action="store_true", help="--dsv41-pf: also P1321's rotation alone at M 4096 (bits, µs)")
ap.add_argument("--pf-dense", action="store_true", help="P1402 exl3_pf2a (P1308's rule at every DSV41 shape: vs fp64, "
                "bits, µs) and P1403 exl3_pfn (exl3_linear_n at the prefill kind, operand given: bits, µs) — DSV41 TP2")
ap.add_argument("--dsv-var", default="dk2,dkt", help="--dsv41: the variants timed a call (every variant's bits are checked)")
ap.add_argument("--dsv-ms", default="1,2,3,4,6,16,17,18,20,24", help="--dsv41: the rows (M) checked and timed")
ap.add_argument("--dsv-groups", default="dk2+n,dk2+n+dkt", help="--dsv41: the op-group variants timed (40 layers)")
a = ap.parse_args()

# ---- Mac: the base library, staged ----------------------------------------------------------------------------------
SHIM_CONSTS = """// shim (test_exl3d.py --prep): no model constants in the base library's translation unit
#pragma once
"""
WRAP = """// base_wrap.cu (test_exl3d.py --prep) — the EXL3 dense library at the base revision (%(rev)s), its own translation
// unit in namespace exl3b, beside this tree's: exl3d_base::* (tests/bind/exl3d.cpp reaches them through weak symbols)
#undef PLUS_NS
#define PLUS_NS exl3b
#include "kernels/exl3/exl3_impl.cuh"

namespace exl3b {
// P1300–P1312 on (the library's defaults; the test's own side: set_model([True] * 13)); the later switches stay the
// base's defaults (off: a common default never changes an output)
Exl3Model exl3_model() {
  Exl3Model m;
  m.pdl = m.nocl = m.deep = m.fin = m.pf = m.pair = m.epi = m.w2 = m.pf2 = true;
  m.mid = m.mid_fr = m.mid_pair = m.mid_tk = true;
  return m;
}
}  // namespace exl3b

namespace exl3d_base {
exl3b::Exl3Lin mat(const uint16_t* tr, const half* suh, const half* svh, int in, int out, int K) {
  exl3b::Exl3Lin m;
  m.in = in, m.out = out, m.bits = K, m.trellis = tr, m.suh = suh, m.svh = svh;
  return m;
}
void init() { exl3b::exl3_init(); }
size_t ws_bytes(int in, int out, int K, int M) { return exl3b::exl3_ws_bytes(mat(nullptr, nullptr, nullptr, in, out, K), M); }
// mode 0 fp32 · 1 bf16 · 2 acc; dec: kExl3Dec, else kExl3Prefill
void linear(const uint16_t* tr, const half* suh, const half* svh, int in, int out, int K, const void* x, bool xf32, int M,
            int ldx, int mode, void* y, bool dec, void* ws, cudaStream_t s) {
  using exl3b::bf16;
  const auto w = mat(tr, suh, svh, in, out, K);
  const int kind = dec ? exl3b::kExl3Dec : exl3b::kExl3Prefill;
  const auto* xf = static_cast<const float*>(x);
  const auto* xb = static_cast<const bf16*>(x);
  if (mode == 0) {
    if (xf32) exl3b::exl3_linear(w, kind, xf, M, ldx, static_cast<float*>(y), s, ws);
    else exl3b::exl3_linear(w, kind, xb, M, ldx, static_cast<float*>(y), s, ws);
  } else if (mode == 1) {
    if (xf32) exl3b::exl3_linear(w, kind, xf, M, ldx, static_cast<bf16*>(y), s, ws);
    else exl3b::exl3_linear(w, kind, xb, M, ldx, static_cast<bf16*>(y), s, ws);
  } else {
    if (xf32) exl3b::exl3_linear_acc(w, kind, xf, M, ldx, static_cast<float*>(y), s, ws);
    else exl3b::exl3_linear_acc(w, kind, xb, M, ldx, static_cast<float*>(y), s, ws);
  }
}
// op 0 linear2 (ya, yb bf16) · 1 linear2_silu (ya) · 2 linear_round (ya fp32) · 3 linear_acc_bf16 (ya fp32 +=, yb)
bool pair(int op, const uint16_t* const* tr, const half* const* suh, const half* const* svh, const int* in,
          const int* out, int K, const void* x, int M, int ldx, void* ya, void* yb, bool dec, void* ws,
          cudaStream_t s) {
  using exl3b::bf16;
  const auto A = mat(tr[0], suh[0], svh[0], in[0], out[0], K), B = mat(tr[1], suh[1], svh[1], in[1], out[1], K);
  const int kind = dec ? exl3b::kExl3Dec : exl3b::kExl3Prefill;
  const auto* xb = static_cast<const bf16*>(x);
  if (op == 0) return exl3b::exl3_linear2(A, B, kind, xb, M, ldx, static_cast<bf16*>(ya), static_cast<bf16*>(yb), s, ws);
  if (op == 1) return exl3b::exl3_linear2_silu(A, B, kind, xb, M, ldx, static_cast<bf16*>(ya), s, ws);
  if (op == 2) return exl3b::exl3_linear_round(A, kind, xb, M, ldx, static_cast<float*>(ya), s, ws);
  return exl3b::exl3_linear_acc_bf16(A, kind, xb, M, ldx, static_cast<float*>(ya), static_cast<bf16*>(yb), s, ws);
}
}  // namespace exl3d_base
"""


def git(plus, *args):
    r = subprocess.run(["git", "-C", plus] + list(args), capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"[exl3d] git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def prep():
    plus = a.plus or subprocess.run(["git", "-C", TREE, "rev-parse", "--show-toplevel"], capture_output=True,
                                    text=True).stdout.strip()
    if not plus:
        raise SystemExit("[exl3d] no plus git tree above this export: pass --plus <plus tree>")
    rev = a.base or (git(plus, "tag", "-l", "common-*", "--sort=-v:refname").split() or [""])[0]
    if not rev:
        raise SystemExit("[exl3d] no common-* tag in the plus tree: pass --base <rev>")
    src = "common/engine/src/"
    files = {}
    for f in git(plus, "ls-tree", "--name-only", rev, src + "kernels/exl3/").split():
        files[f[len(src):]] = git(plus, "show", f"{rev}:{f}")
    if "kernels/exl3/exl3_impl.cuh" not in files:
        raise SystemExit(f"[exl3d] {rev}: no {src}kernels/exl3/exl3_impl.cuh (a base before the library)")
    for f in ("core/common.h", "kernels/expert/fmt_exl3.cuh"):
        files[f] = git(plus, "show", f"{rev}:{src}{f}")
    files["model/consts.h"] = SHIM_CONSTS
    files["base_wrap.cu"] = WRAP % {"rev": rev}

    def rel(path, inc):  # a staged file's include → relative to its own folder (searched first); others untouched
        return "../" * path.count("/") + inc if inc in files else None

    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    for path, text in files.items():
        text = re.sub(r'(#include |__has_include\()"([^"]+)"',
                      lambda m: m.group(1) + '"' + (rel(path, m.group(2)) or m.group(2)) + '"', text)
        os.makedirs(os.path.join(STAGE, os.path.dirname(path)), exist_ok=True)
        with open(os.path.join(STAGE, path), "w") as f:
            f.write(text)
    ref = os.path.join(plus, a.ref)
    if not os.path.isfile(ref):
        raise SystemExit(f"[exl3d] --ref {a.ref}: not in {plus}")
    shutil.copy2(ref, os.path.join(STAGE, "exl3_ref.py"))
    with open(os.path.join(STAGE, "BASE"), "w") as f:
        f.write(rev + "\n")
    commit = git(plus, "log", "-1", "--format=%h", rev, "--", src + "kernels/exl3").strip()
    print(f"[exl3d] staged kernels/exl3 of {rev} (last change {commit}) + {a.ref} → "
          f"{os.path.relpath(STAGE, TREE)} ({len(files)} files)")


if a.prep:
    prep()
    sys.exit(0)

# ---- node ----------------------------------------------------------------------------------------------------------
import torch  # noqa: E402

sys.path.insert(0, HERE)
sys.path.insert(0, STAGE)
import ext  # noqa: E402

LOG = os.path.join(ext.CACHE, "exl3d-build.log")
if a.dk or a.q8 or a.dsv41 or a.dsv41_pf or a.pf_dense:  # the library alone (no base TU): its new paths against its current ones
    try:
        X = ext.load("exl3d", ["tests/bind/exl3d_k.cu"], log=LOG)
    except Exception:
        print(open(LOG).read()[-8000:])
        raise
    print("[exl3d] built (library)")
else:
    if not os.path.isfile(os.path.join(STAGE, "base_wrap.cu")):
        raise SystemExit("[exl3d] scratch/exl3d_base missing: on the Mac, python3 engine/tests/test_exl3d.py --prep")
    import exl3_ref as R  # noqa: E402
    BASE = open(os.path.join(STAGE, "BASE")).read().strip()
    try:
        X = ext.load("exl3d", ["tests/bind/exl3d_k.cu", os.path.relpath(os.path.join(STAGE, "base_wrap.cu"), ext.ROOT)],
                     log=LOG)
    except Exception:
        print(open(LOG).read()[-8000:])
        raise
    assert X.base_has(), "the base library's TU not linked"
    print(f"[exl3d] built (library + the library at {BASE})")
if a.build:
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
X.set_model([True] * 13)
X.init()
DEC, PF = 0, 1
dev = "cuda"
SHAPES = {  # name → (in, out, bits list): one TP4 rank of Ergo
    "wqkv": (8192, 2560, (6, 5)), "wo": (2048, 8192, (6, 5)), "sh_up": (8192, 2048, (6, 5)),
    "sh_down": (2048, 8192, (6, 5)), "dense_up": (8192, 8192, (6,)), "dense_down": (8192, 8192, (6,)),
    "head": (8192, 65536, (6,)),
}
names = list(SHAPES) if a.shapes == "ergo" else [n for n in a.shapes.split(",") if n]
FAIL = []


def gen(tag, k, n, bits):
    g = torch.Generator(device=dev).manual_seed(zlib.crc32(tag.encode()))
    tr = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=torch.int32, generator=g, device=dev)
    suh = (torch.randn(k, generator=g, device=dev) * 0.5).half()
    svh = (torch.randn(n, generator=g, device=dev) * 0.05).half()
    return tr.to(torch.int16).contiguous(), suh, svh


def same(t1, t2):
    return t1.shape == t2.shape and t1.dtype == t2.dtype and torch.equal(t1.view(torch.uint8), t2.view(torch.uint8))


def check(ok, what):
    if not ok:
        FAIL.append(what)
    return "ok" if ok else "DIFF"


gx = torch.Generator(device=dev).manual_seed(7)
XS = {k: torch.randn(4096, k, generator=gx, device=dev).bfloat16() for k in (2048, 8192)}
Y0 = torch.randn(4096, 65536, generator=gx, device=dev)  # acc mode's y_old (sliced)


def fwht64(y):
    n, s = 128, 1
    shape = y.shape
    y = y.reshape(-1, shape[-1] // n, n)
    while s < n:
        y = y.view(*y.shape[:-1], n // (2 * s), 2, s)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2).reshape(*y.shape[:-3], n)
        s *= 2
    return y.reshape(shape)


def bench(mats, x, kind, M, out, reps=5, mode=1):
    """µs a call: a CUDA graph of back-to-back calls cycling the weight copies, median of `reps` replays (mode 1 bf16
    out, 0 fp32)"""
    y = torch.empty(M, out, dtype=torch.bfloat16 if mode == 1 else torch.float32, device=dev)
    ws = torch.empty(X.ws_bytes(*mats[0], M) + 256, dtype=torch.uint8, device=dev)
    xs = x[:M]
    n = max(len(mats), 24 if M <= 128 else 3)
    for c in mats:
        X.into(*c, xs, kind, mode, y, ws)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for i in range(n):
            X.into(*mats[i % len(mats)], xs, kind, mode, y, ws)
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / n)
    del g
    return statistics.median(ts)


def bench_ready(mat, rows, kind, M, out, reps=5):
    """bench()'s µs a call for exl3_linear_q8 over given operand rows (bf16 out)"""
    y = torch.empty(M, out, dtype=torch.bfloat16, device=dev)
    X.into_q8(*mat, rows, kind, y)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(3):
            X.into_q8(*mat, rows, kind, y)
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / 3)
    del g
    return statistics.median(ts)


def floor_us(k, n, bits, kind, M):
    by = k * n * bits // 8 + 2 * (k + n) + M * k * 2 + M * n * 2 + (2 * M * k * 2 if kind == PF else 0)
    return max(by / 237.6e3, 2.0 * M * k * n / 90e6 if kind == PF else 0)


def dk_main():
    """--dk: P1313 (dec kind, 1 … 64 rows: its table, and every call in both register configs) and P1314 (prefill kind)
    against the paths they replace — P1300–P1312 on: bitwise == the current call (fp32 at every M; bf16, acc and an
    output row stride at M 9 / 36; prefill 2048 and 300 rows), then µs a call (graph of back-to-back calls over weight
    copies > L2, bf16 out, median of 9) vs the bytes floor, and Ergo's step sums (64 layers: attention K 6 in layers
    0–6, shared K 6 in 1–6, K 5 after; shared = up + the quarter split's down, both 8192 → 2048)."""
    on13 = [True] * 13
    VAR = {  # name → (P1313 on, exl3_test_dk(pfa, rot)); rot 1 / 2: every call ≤ 64 rows of its shapes
        "cur": (False, (4, 0)),
        "dk": (True, (4, 0)),    # its table (as Ergo turns it on)
        "std": (True, (4, 1)),   # every call, the standard config
        "lite": (True, (4, 2)),  # every call, Cfg LITE at one row tile
    }

    def use(v, pf3=False):
        on, d = VAR[v]
        X.set_model(on13 + [on, pf3])
        X.dk(*d)

    shapes = [("wqkv", 8192, 2560, 5), ("wqkv", 8192, 2560, 6), ("wo", 2048, 8192, 5), ("wo", 2048, 8192, 6),
              ("sh", 8192, 2048, 5), ("sh", 8192, 2048, 6), ("dense", 8192, 8192, 6)]
    if a.shapes != "ergo":
        shapes = [s for s in shapes if f"{s[0]}{s[3]}" in a.shapes.split(",")]
    MS = (1, 4, 8, 9, 16, 32, 36)
    tv = [v for v in a.dk_var.split(",") if v]
    T = {}
    for name, k, n, bits in shapes:
        tag = f"{name} K{bits} {k}→{n}"
        W = gen(f"dk {tag}", k, n, bits)
        x = XS[k]
        res = []
        for M in MS:
            use("cur")
            ref = X.linear(*W, x[:M], DEC, 0)
            for v in ("dk", "std", "lite"):
                use(v)
                res.append(check(same(X.linear(*W, x[:M], DEC, 0), ref), f"{tag} {v} M {M}"))
        for M in (9, 36):
            y0 = Y0[:M, :n].contiguous()

            def outs():
                return [X.linear(*W, x[:M], DEC, 1), X.linear(*W, x[:M], DEC, 2, y0=y0),
                        X.linear(*W, x[:M], DEC, 1, ldy=2 * n, off=n), X.linear(*W, x[:M], DEC, 0, ldy=2 * n, off=n)]
            use("cur")
            refs = outs()
            for v in ("dk", "std", "lite"):
                use(v)
                res.append(check(all(same(p, q) for p, q in zip(outs(), refs)), f"{tag} {v} M {M} bf16 / acc / ldy"))
        pf3 = not (k >= 3072 and n >= 3072)  # P1308's shapes keep the prefill rule (P1314 never takes them)
        if pf3:
            for M, mode in ((2048, 0), (300, 1)):
                use("cur")
                ref = X.linear(*W, x[:M], PF, mode)
                use("cur", True)
                res.append(check(same(X.linear(*W, x[:M], PF, mode), ref), f"{tag} pf3 prefill M {M}"))
        print(f"[dk] {tag} S {X.split(k, n)}: dec M {'/'.join(map(str, MS))} × table / std / lite == current"
              f"{', bf16 / acc / ldy at M 9 / 36' }{', prefill 2048 / 300 pf3' if pf3 else ''}: "
              f"{'ok' if all(r == 'ok' for r in res) else ' '.join(res)}")
        if a.no_time:
            continue
        wb = k * n * bits // 8
        nc = max(1, min(16, -(-192 * 2 ** 20 // wb)))
        mats = [W] + [tuple(t.clone() for t in W) for _ in range(nc - 1)]
        vs = ["cur"] + tv
        for v in vs:
            use(v)
            for M in MS:
                T[(name, bits, v, M)] = bench(mats, x, DEC, M, n, reps=9)
        if pf3:
            use("cur")
            T[(name, bits, "cur", 2048)] = bench([W], x, PF, 2048, n)
            use("cur", True)
            T[(name, bits, "pf3", 2048)] = bench([W], x, PF, 2048, n)
        for M in MS + ((2048,) if pf3 else ()):
            kind = PF if M == 2048 else DEC
            fl = floor_us(k, n, bits, kind, M)
            cells = [f"{v} {T[(name, bits, v, M)]:.1f} (×{T[(name, bits, v, M)] / fl:.2f})"
                     for v in vs + ["pf3"] if (name, bits, v, M) in T]
            print(f"[dk] {tag} M {M}: floor {fl:.1f} µs · " + " · ".join(cells))
        del mats
        torch.cuda.empty_cache()
    if not a.no_time:  # the prefill kinds' input rotation alone (inside every prefill call above): 2048 rows
        for k in (8192, 2048):
            W = gen(f"rot {k}", k, 128, 5)
            xs = XS[k][:2048]
            X.rotate(*W, xs)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(10):
                X.rotate(*W, xs)
            e1.record()
            e1.synchronize()
            us = e0.elapsed_time(e1) * 100
            print(f"[dk] rotation 2048 × {k}: {us:.1f} µs (bytes floor {2048 * k * 4 / 237.6e3:.1f})")
    if T:  # Ergo's step: ms over 64 layers
        def step(v, M):
            g = lambda nm, b: T.get((nm, b, v, M), T.get((nm, b, "cur", M), 0.0))  # noqa: E731
            attn = 7 * (g("wqkv", 6) + g("wo", 6)) + 57 * (g("wqkv", 5) + g("wo", 5))
            sh = 6 * 2 * g("sh", 6) + 57 * 2 * g("sh", 5)
            return attn / 1e3, sh / 1e3, 2 * g("dense", 6) / 1e3

        def fstep(M):
            kind = PF if M == 2048 else DEC
            f = lambda nm, k, n, b: floor_us(k, n, b, kind, M)  # noqa: E731
            attn = 7 * (f("wqkv", 8192, 2560, 6) + f("wo", 2048, 8192, 6)) + 57 * (f("wqkv", 8192, 2560, 5) + f("wo", 2048, 8192, 5))
            return attn / 1e3, (12 * f("sh", 8192, 2048, 6) + 114 * f("sh", 8192, 2048, 5)) / 1e3
        for M in MS + (2048,):
            fa, fs = fstep(M)
            cells = []
            for v in ["cur"] + tv + ["pf3"]:
                if any((s[0], s[3], v, M) in T for s in shapes):
                    at, sh, de = step(v, M)
                    cells.append(f"{v} qkv+o {at:.2f} shared {sh:.2f}")
            print(f"[dk] step M {M} (ms, 64 layers; floor qkv+o {fa:.2f} shared {fs:.2f}): " + " · ".join(cells))


def q8_main():
    """--q8: kExl3Prefill8 (int8) and kExl3PrefillF8 (fp8) at Ergo's TP4 shapes (fmt_exl3.cuh "8-bit forms"):
      operand: rotate8 == the rule bitwise (fp32 rotation with the kernel's butterflies, amax, inv / s, rint or e4m3,
        q8_slot order, s, zs) at M 256;
      y (fp32, M 256) vs fp64 of the formula on those operands and the weights' 8-bit form taken from W' (int8: s from
        v = fp16((1024 + s)·k_inv + k_bias), q = ((s + 2) >> 2) − 128; fp8: e4m3(v)): max |Δ| / max |y|, rel rms; rel
        rms vs the A16 prefill kernel (information);
      bitwise: a row alone, rows [1000, 1200), 2 × 2048, three ragged ranges (P4500 lanes) and forced slab counts 1 / 8
        == M 4096; bf16 == bf16(fp32), acc == y0 + fp32, an output row stride, x fp32 == x bf16 (M 300);
      µs a call (graph, bf16 out) at M 4096 / 2048: A16 (Ergo's path) · int8 · fp8 · int8 one slab · int8 operand alone,
        vs the 8-bit FLOP floor 2·M·in·out / 206e12; Ergo's 64-layer sums;
      operand given (the rows layout [M][in + in/16]: a producer wrote it): operand8's rows == rotate8's xq / sz — the
        whole input, four column quarters written one by one into poisoned rows, and with relu² in front == the rows of
        bf16(relu(x)²); linear_q8 on the rows == linear on x bitwise (M 4096 fp32, M 300 bf16, three row ranges); µs of
        that call (no operand pass) beside the call on x at M 4096 / 1024."""
    X.set_model([True] * 15)  # Ergo's switches: the A16 prefill paths it runs (P1308 dense, P1314 the rest)
    I8, F8, F8U = 2, 3, 4
    HAS_READY = hasattr(X, "operand8")  # exl3_operand8 / exl3_linear_q8 (the operand given)
    FORMS = tuple((f, kd) for f, kd in (("int8", I8), ("fp8", F8), ("fp8u", F8U)) if f in a.q8_forms.split(","))
    INV448 = torch.tensor(1 / 448, dtype=torch.float32, device=dev)  # fl(1/448), as the kernel's constant
    KI, KB = 0.00676727294921875, -10.3828125  # mul1: v = fp16((1024 + s) · k_inv + k_bias) (fp16 0x1eee, 0xc931)
    QA = float(torch.tensor(0.027069091796875, dtype=torch.float32))  # kQ8A, kQ8B as the kernel's fp32
    QB = float(torch.tensor(0.008335472, dtype=torch.float32))
    HAD = torch.tensor(0.088388347648, dtype=torch.float32, device=dev)
    shapes = [("wqkv", 8192, 2560, 6), ("wqkv", 8192, 2560, 5), ("wo", 2048, 8192, 6), ("wo", 2048, 8192, 5),
              ("sh", 8192, 2048, 6), ("sh", 8192, 2048, 5), ("dense", 8192, 8192, 6)]
    if a.shapes == "dsv41":  # one TP2 rank of DeepSeek-V4.1-Flash-1214 (the 2.8 pack: attention / shared K 4, idx wq_b 6)
        shapes = [("wq_a", 5120, 1280, 4), ("wq_b", 1280, 16384, 4), ("wkv", 5120, 512, 4), ("wo_a", 4096, 1024, 4),
                  ("wo_b", 4096, 5120, 4), ("sh_w13", 5120, 1152, 4), ("sh_w2", 1152, 5120, 4), ("iq_b", 1280, 4096, 6)]
    elif a.shapes != "ergo":
        shapes = [s for s in shapes if f"{s[0]}{s[3]}" in a.shapes.split(",")]

    def slot(n):  # q8_slot: storage position of k
        k = torch.arange(n, device=dev)
        return (k & ~15) | (((k & 7) >> 1) << 2) | (k & 1) | (((k & 15) >> 3) << 1)

    def operand(x, suh, form):  # the rule in torch: q (int8: float values; fp8: e4m3) [M, nb, 128], s, zs
        M, k = x.shape
        v = (fwht64(x.float() * suh.float()) * HAD).view(M, k // 128, 128)
        amax = v.abs().amax(-1)
        if form == "fp8u":  # act_quant (block 32): s = 2^ceil(log2(fl(max(amax, 1e-4) · fl(1/448)))), q = e4m3(x / s)
            # → q [M, nb, 128], s [M, nb, 4] (a 32-block each), the scale words [M, nb] (byte i = e of block i)
            v32 = v.view(M, k // 128, 4, 32)
            b = (v32.abs().amax(-1).clamp(min=1e-4) * INV448).view(torch.int32)
            e = ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0).to(torch.int32)
            s = (e << 23).view(torch.float32)
            inv = ((254 - e) << 23).view(torch.float32)
            word = e[..., 0] | (e[..., 1] << 8) | (e[..., 2] << 16) | (e[..., 3] << 24)
            q = (v32 * inv[..., None]).to(torch.float8_e4m3fn).view(M, k // 128, 128)
            return q, s, word
        lim = 127.0 if form == "int8" else 448.0
        lt = torch.full_like(amax, lim)  # tensor / tensor: correctly rounded (a CPU scalar operand → · reciprocal)
        inv = torch.where(amax > 0, lt / amax, torch.zeros_like(amax))
        s = amax / lt
        y = v * inv[..., None]
        if form == "int8":
            q = torch.round(y)
            return q, s, s * q.sum(-1)
        return y.to(torch.float8_e4m3fn), s, torch.zeros_like(s)

    def window(full, ref, n):  # the window [n, 2n) of [M, 2n] rows == ref, the rest the sentinel
        sent = torch.tensor(-1e30, device=dev).to(full.dtype)
        return same(full[:, n:].contiguous(), ref) and bool((full[:, :n] == sent).all())

    T = {}
    for name, k, n, bits in shapes:
        tag = f"{name} K{bits} {k}→{n}"
        tr, suh, svh = W = gen(f"q8 {tag}", k, n, bits)
        if k not in XS:
            XS[k] = torch.randn(4096, k, generator=gx, device=dev).bfloat16()
        x = XS[k]
        wp = X.reconstruct(tr, suh, svh, 0).double()
        t = (wp - KB) / KI - 1024
        sw = torch.round(t)
        okw = (t - sw).abs().max().item() < 0.25 and sw.min().item() >= 0 and sw.max().item() <= 1020
        check(okw, f"{tag} W' on the mul1 grid")
        WQ = {"int8": torch.floor((sw + 2) / 4) - 128, "fp8": wp.float().to(torch.float8_e4m3fn).double()}
        WQ["fp8u"] = WQ["fp8"]  # (the same weights: e4m3 of the fp16 mul1 value)
        del t, sw
        M = 256
        xs = x[:M]
        y16 = X.linear(*W, xs, PF, 0).double()
        sl = slot(k)
        for form, kind in FORMS:
            q, s, zs = operand(xs, suh, form)
            xq, sz = X.rotate8(*W, xs, kind)
            xn = xq[:, sl]
            if form == "int8":
                okq = same(xn.view(torch.int8), q.reshape(M, k).to(torch.int8))
            else:
                okq = same(xn, q.reshape(M, k).view(torch.uint8))
            if form == "fp8u":  # s holds the block's 4 UE8M0 bytes as a word, zs 0
                oks = same(sz[..., 0].t().contiguous().view(torch.int32), zs) and bool((sz[..., 1] == 0).all())
            else:
                oks = same(sz[..., 0].t().contiguous(), s) and same(sz[..., 1].t().contiguous(), zs)
            qd = q.double() if form == "int8" else q.to(torch.float32).double()
            if form == "fp8u":
                yp = (qd.view(M, k // 128, 4, 32) * s.double()[..., None]).reshape(M, k) @ WQ[form]
            else:
                yp = (qd * s.double()[..., None]).reshape(M, k) @ WQ[form]
            if form == "int8":
                yp = QA * yp + QB * (s.double() * q.sum(-1).double()).sum(-1, keepdim=True)
            ref = fwht64(yp) * HAD.double() * svh.double()
            y = X.linear(*W, xs, kind, 0).double()
            d = y - ref
            mx = (d.abs().max() / ref.abs().max()).item()
            rr = (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
            r16 = ((y - y16).pow(2).mean().sqrt() / y16.pow(2).mean().sqrt()).item()
            T[(name, bits, form, "err")] = (mx, rr, r16)
            # bitwise: invariance and output modes
            Y = X.linear(*W, x, kind, 0)
            inv = [same(X.linear(*W, x[100:101], kind, 0)[0], Y[100]),
                   same(X.linear(*W, x[1000:1200], kind, 0), Y[1000:1200]),
                   same(torch.cat([X.linear(*W, x[:2048], kind, 0), X.linear(*W, x[2048:], kind, 0)]), Y),
                   same(torch.cat([X.linear(*W, x[r0:r1], kind, 0) for r0, r1 in ((0, 1365), (1365, 2730), (2730, 4096))]), Y)]
            for ns in (1, 8):
                X.q8_slabs(ns)
                inv.append(same(X.linear(*W, x, kind, 0), Y))
            X.q8_slabs(0)
            y32 = Y[:300]
            y0 = Y0[:300, :n].contiguous()
            modes = [same(X.linear(*W, x[:300], kind, 1), y32.bfloat16()),
                     same(X.linear(*W, x[:300], kind, 2, y0=y0), y0 + y32),
                     window(X.linear(*W, x[:300], kind, 0, ldy=2 * n, off=n), y32, n),
                     same(X.linear(*W, x[:300].float(), kind, 0), y32)]
            print(f"[q8] {tag} {form}: operand {check(okq and oks, f'{tag} {form} operand')} · y vs fp64 max {mx:.2e} "
                  f"rms {rr:.2e} {check(mx < 1e-4, f'{tag} {form} error')} · rel rms vs A16 {r16:.4f} · row / 200 rows / "
                  f"2×2048 / 3 ranges / slabs 1, 8 == 4096 {check(all(inv), f'{tag} {form} invariance')} · bf16 / acc / "
                  f"ldy / x fp32 {check(all(modes), f'{tag} {form} modes')}")
            if HAS_READY and (k + k // 16) % 16 == 0:  # the operand given: rows [M][k + k/16] == rotate8's, the GEMM on them == the call on x
                # (rows of k + k/16 bytes must be 16-byte aligned: not at k 1152)
                def rows_of(xx, pre=0, quarters=False):
                    r = torch.full((xx.shape[0], k + k // 16), 0xA5, dtype=torch.uint8, device=dev)
                    nb = k // 128  # four pieces at 128-block bounds (k / 4 need not be a multiple of 128: DSV41 1280)
                    cut = [round(i * nb / 4) * 128 for i in range(5)]
                    for k0, nk in (((cut[i], cut[i + 1] - cut[i]) for i in (2, 0, 3, 1)) if quarters else ((0, k),)):
                        X.operand8(*W, xx, kind, k0, nk, pre, r)
                    return r

                def rows_ref(xx):  # rotate8's xq [M, k] and sz [k/128, M, 2] as rows
                    q8_, sz_ = X.rotate8(*W, xx, kind)
                    return torch.cat([q8_, sz_.permute(1, 0, 2).contiguous().view(torch.uint8).view(xx.shape[0], -1)], 1)

                R = rows_of(x)
                RR = rows_ref(x)
                relu2 = (lambda t: t * t)(x.float().clamp(min=0)).bfloat16()
                opn = [same(R, RR), same(rows_of(x, quarters=True), RR), same(rows_of(x, pre=1), rows_ref(relu2)),
                       same(rows_of(x[:1300], pre=1, quarters=True), rows_ref(relu2[:1300]))]

                def ready(rr, dt=torch.float32):
                    yy = torch.full((rr.shape[0], n), -1e30, dtype=dt, device=dev)
                    X.into_q8(*W, rr, kind, yy)
                    return yy

                gem = [same(ready(R), Y), same(ready(R[:300].contiguous(), torch.bfloat16), y32.bfloat16()),
                       same(torch.cat([ready(R[r0:r1].contiguous()) for r0, r1 in ((0, 1024), (1024, 2048), (2048, 4096))]), Y)]
                print(f"[q8] {tag} {form}: operand given — rows == rotate8 (whole / column quarters / relu² first / relu² "
                      f"quarters M 1300) {check(all(opn), f'{tag} {form} operand8')} · linear_q8 == linear on x (M 4096 / "
                      f"M 300 bf16 / 3 row ranges) {check(all(gem), f'{tag} {form} linear_q8')}")
                del R, RR, relu2
            del Y, y, d, ref, yp, xq, sz, xn, q
        del WQ, wp, y16
        if not a.no_time:
            for M in (4096, 2048):
                T[(name, bits, "a16", M)] = bench([W], x, PF, M, n)
                for form, kind in FORMS:
                    T[(name, bits, form, M)] = bench([W], x, kind, M, n)
                if "int8" not in a.q8_forms.split(","):  # (the int8 extras below need int8)
                    fl = 2.0 * M * k * n / 206e6
                    print(f"[q8] {tag} M {M} µs: A16 {T[(name, bits, 'a16', M)]:.1f} · " + " · ".join(
                        f"{f} {T[(name, bits, f, M)]:.1f} (×{T[(name, bits, 'a16', M)] / T[(name, bits, f, M)]:.2f})"
                        for f, _ in FORMS) + f" · floor8 {fl:.1f}")
                else:
                    X.q8_slabs(1)
                    T[(name, bits, "int8 1", M)] = bench([W], x, I8, M, n)
                    X.q8_slabs(0)
                    xs = x[:M]
                    X.rotate8(*W, xs, I8)
                    torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(10):
                        X.rotate8(*W, xs, I8)
                    e1.record()
                    e1.synchronize()
                    T[(name, bits, "quant", M)] = e0.elapsed_time(e1) * 100
                    if HAS_READY:  # the same GEMM over given operand rows (no operand pass, one launch)
                        for Mr in ((M, 1024) if M == 4096 else ()):
                            rws = torch.empty(Mr, k + k // 16, dtype=torch.uint8, device=dev)
                            X.operand8(*W, x[:Mr], I8, 0, k, 0, rws)
                            T[(name, bits, "ready", Mr)] = bench_ready(W, rws, I8, Mr, n)
                            if Mr != M:
                                T[(name, bits, "int8", Mr)] = bench([W], x, I8, Mr, n)
                            print(f"[q8] {tag} M {Mr} µs: int8 on x {T[(name, bits, 'int8', Mr)]:.1f} · on given operand rows "
                                  f"{T[(name, bits, 'ready', Mr)]:.1f} "
                                  f"(−{T[(name, bits, 'int8', Mr)] - T[(name, bits, 'ready', Mr)]:.1f})")
                            del rws
                    fl = 2.0 * M * k * n / 206e6
                    g = lambda v: T[(name, bits, v, M)]  # noqa: E731
                    print(f"[q8] {tag} M {M} µs: A16 {g('a16'):.1f} · int8 {g('int8'):.1f} (×{g('a16') / g('int8'):.2f}) · "
                          f"fp8 {g('fp8'):.1f} (×{g('a16') / g('fp8'):.2f}) · floor8 {fl:.1f} (int8 ×{g('int8') / fl:.2f}) · "
                          f"int8 one slab {g('int8 1'):.1f} = operand {g('quant'):.1f} + GEMM ~{g('int8 1') - g('quant'):.1f} "
                          f"(×{(g('int8 1') - g('quant')) / fl:.2f})")
        del W, tr
        torch.cuda.empty_cache()
    if not a.no_time and len(shapes) == 7 and a.shapes == "ergo" and len(FORMS) == 3:  # Ergo's 64 layers (ms a chunk): attention K 6 in layers 0–6, shared in 1–6
        for M in (4096, 2048):
            cells = []
            for v in ("a16", "int8", "fp8"):
                g = lambda nm, b: T[(nm, b, v, M)]  # noqa: E731
                at = 7 * (g("wqkv", 6) + g("wo", 6)) + 57 * (g("wqkv", 5) + g("wo", 5))
                sh = 6 * 2 * g("sh", 6) + 57 * 2 * g("sh", 5)
                cells.append(f"{v} qkv+o {at / 1e3:.1f} shared {sh / 1e3:.1f} dense {2 * g('dense', 6) / 1e3:.1f} "
                             f"Σ {(at + sh + 2 * g('dense', 6)) / 1e3:.1f}")
            f = lambda kk, nn: 2.0 * M * kk * nn / 206e9  # noqa: E731
            fs = 64 * (f(8192, 2560) + f(2048, 8192)) + 126 * f(8192, 2048) + 2 * f(8192, 8192)
            print(f"[q8] step M {M} (ms, 64 layers; floor8 Σ {fs:.1f}): " + " · ".join(cells))


def dsv_main():
    """--dsv41: DeepSeek-V4.1-Flash-1214's dense EXL3 shapes (one TP2 rank, models/deepseek-v4.1-flash consts.h) at its
    switches (P1300–P1312 as its patches.def), at the rows a decode-kind call carries (verify 1 … 6 a sequence, 4
    sequences: 16 / 18 / 24). Variants: cur (P1313 / P1319 off), dk (P1313's table), dk2 (P1319's table), std / lite
    (P1313's kernel at every call, standard / LITE config). a. every variant bitwise == cur (fp32 out; dk2 also bf16 out
    and a row-stride window at M 6 / 18); exl3_linear_n (P1320) members bitwise == their single calls (wo_a × 4 on
    column slices of one o into windows of one oa, w1 + w3, wq_a + wkv, wq_b + wq_a: other S and inputs). b. µs a call
    (graph of back-to-back calls over weight copies > L2, the model's output dtype, median of 9) vs the bytes floor.
    c. the model's op groups as it issues them (attn.q = wq_a, wq_b on its output, wkv; attn.o = 4 wo_a group slices,
    wo_b; shared = w1, w3, w2), 40 layers over weight copies: ms vs floor, cur / dk / dk2 / dk2 + exl3_linear_n.
    P1324 (17 … 24 rows): dkt (the switch, dk2 on) and its form with a config forced (tn0 / tn1 / tn2) — bitwise == cur
    like the others; --dsv-var: the variants timed a call, --dsv-groups: the group variants (dk2+n+dkt: P1324 on)."""
    base = [True, True, True, True, True, False, False, True, True, True, True, False, True]  # DSV41 patches.def
    # name → (dk, dk2, P1313 rot, dkt, form forced, config forced)
    VAR = {"cur": (False, False, 0, False, 0, -1), "dk": (True, False, 0, False, 0, -1),
           "dk2": (False, True, 0, False, 0, -1), "std": (True, False, 1, False, 0, -1),
           "lite": (True, False, 2, False, 0, -1), "dkt": (False, True, 0, True, 0, -1),
           "tn0": (False, True, 0, False, 3, 0), "tn1": (False, True, 0, False, 3, 1),
           "tn2": (False, True, 0, False, 3, 2)}

    def use(v, dkn=False):
        dk, dk2, rot, dkt, fm, cf = VAR[v]
        X.set_model(base + [dk, False, dk2, dkn, dkt])
        X.dk(4, rot)
        X.dk16(fm, cf)

    # name → (in, out, bits, output mode (1 bf16, 0 fp32))
    shapes = {"wq_a": (5120, 1280, 4, 1), "wq_b": (1280, 16384, 4, 1), "wkv": (5120, 512, 4, 1),
              "wo_a": (4096, 1024, 4, 1), "wo_b": (4096, 5120, 4, 0), "sh13": (5120, 1152, 4, 1),
              "sh2": (1152, 5120, 4, 0), "iq_b": (1280, 4096, 6, 1), "mp": (7680, 5120, 4, 0),
              "head": (5120, 64640, 6, 0)}
    if a.shapes not in ("ergo", "dsv41"):
        shapes = {k: v for k, v in shapes.items() if k in a.shapes.split(",")}
    MS = tuple(int(m) for m in a.dsv_ms.split(","))
    VS = ("cur", "dk", "dk2", "std", "lite", "dkt", "tn0", "tn1", "tn2")
    TV = [v for v in a.dsv_var.split(",") if v]
    assert all(v in VAR for v in TV), TV
    gx2 = torch.Generator(device=dev).manual_seed(11)
    XD = {k: torch.randn(64, k, generator=gx2, device=dev).bfloat16() for k in (1152, 1280, 4096, 5120, 7680, 16384)}
    W = {nm: gen(f"dsv {nm}", k, n, b) for nm, (k, n, b, _) in shapes.items()}
    W["sh3"] = gen("dsv sh3", 5120, 1152, 4)
    W["wo_a"] = [W["wo_a"]] + [gen(f"dsv wo_a {j}", 4096, 1024, 4) for j in (1, 2, 3)]
    T = {}
    for nm, (k, n, bits, mode) in shapes.items():
        x = XD[k]
        w0 = W[nm][0] if nm == "wo_a" else W[nm]
        res = []
        ms = (1, 6, 24) if nm == "head" else MS
        mk = [M for M in (6, 18, 20, 24) if M in MS]  # bf16 / row-stride window checks
        if nm != "head":
            for M in ms:
                use("cur")
                ref = X.linear(*w0, x[:M], DEC, 0)
                for v in VS[1:]:
                    use(v)
                    res.append(check(same(X.linear(*w0, x[:M], DEC, 0), ref), f"dsv {nm} {v} M {M}"))
            for M in mk:
                use("cur")
                refs = [X.linear(*w0, x[:M], DEC, 1), X.linear(*w0, x[:M], DEC, 1, ldy=2 * n, off=n)]
                for v in ("dk2", "dkt"):
                    use(v)
                    outs = [X.linear(*w0, x[:M], DEC, 1), X.linear(*w0, x[:M], DEC, 1, ldy=2 * n, off=n)]
                    res.append(check(all(same(p, q) for p, q in zip(outs, refs)), f"dsv {nm} {v} M {M} bf16 / ldy"))
        print(f"[dsv] {nm} K{bits} {k}→{n} S {X.split(k, n)}: {' / '.join(VS[1:])} == cur at M "
              f"{'/'.join(map(str, ms))}, dk2 / dkt bf16 / ldy at M {'/'.join(map(str, mk))}: "
              f"{'ok' if all(r == 'ok' for r in res) else ' '.join(res)}")
        if a.no_time:
            continue
        wb = k * n * bits // 8
        nc = max(1, min(16, -(-192 * 2 ** 20 // wb)))
        mats = [w0] + [tuple(t.clone() for t in w0) for _ in range(nc - 1)]
        for v in (("cur",) if nm == "head" else TV):
            use(v)
            for M in ms:
                T[(nm, v, M)] = bench(mats, x, DEC, M, n, reps=9, mode=mode)
        for M in ms:
            fl = floor_us(k, n, bits, DEC, M)
            cells = [f"{v} {T[(nm, v, M)]:.1f} (×{T[(nm, v, M)] / fl:.2f})" for v in TV + ["cur"] if (nm, v, M) in T]
            print(f"[dsv] {nm} M {M}: floor {fl:.1f} µs · " + " · ".join(cells))
        del mats
        torch.cuda.empty_cache()

    # exl3_linear_n (P1320): members bitwise == their single calls (cur)
    def tr3(w):
        return [w[0], w[1], w[2]]

    def members(kind, M):
        """[(w, x view, y view)] and the y tensors of one call of a group kind"""
        if kind == "wo_a":
            o = XD[16384][:M]
            oa = torch.full((M, 4096), -1e30, device=dev).bfloat16()
            return [(W["wo_a"][j], o[:, 4096 * j:4096 * (j + 1)], oa[:, 1024 * j:1024 * (j + 1)]) for j in range(4)], [oa]
        if kind == "sh13":
            ys = [torch.full((M, 1152), -1e30, device=dev).bfloat16() for _ in range(2)]
            return [(W["sh13"], XD[5120][:M], ys[0]), (W["sh3"], XD[5120][:M], ys[1])], ys
        if kind == "qkv":
            ys = [torch.full((M, 1280), -1e30, device=dev).bfloat16(), torch.full((M, 512), -1e30, device=dev).bfloat16()]
            return [(W["wq_a"], XD[5120][:M], ys[0]), (W["wkv"], XD[5120][:M], ys[1])], ys
        ys = [torch.full((M, 16384), -1e30, device=dev).bfloat16(), torch.full((M, 1280), -1e30, device=dev).bfloat16()]
        return [(W["wq_b"], XD[1280][:M], ys[0]), (W["wq_a"], XD[5120][:M], ys[1])], ys

    if all(nm in shapes for nm in ("wo_a", "sh13", "wq_a", "wkv", "wq_b")):
        NV = ("dk2", "dkt", "tn0", "tn1", "tn2")  # the forms of exl3_linear_n's grid
        for kind in ("wo_a", "sh13", "qkv", "qb+qa"):
            res = []
            for M in MS:
                mem, ys = members(kind, M)
                use("cur")
                refs = [X.linear(*w, xv, DEC, 1) for w, xv, _ in mem]
                for v in NV:
                    use(v, True)
                    for y in ys:
                        y.fill_(-1e30)
                    wsb = X.ws_bytes_n([tr3(w) for w, _, _ in mem], M) + 256
                    ws = torch.full((wsb,), 0xFF, dtype=torch.uint8, device=dev)
                    took = X.into_n([tr3(w) for w, _, _ in mem], [xv for _, xv, _ in mem], [yv for _, _, yv in mem], ws)
                    ok = took and all(same(yv.contiguous(), r) for (_, _, yv), r in zip(mem, refs))
                    res.append(check(ok, f"dsv linear_n {kind} {v} M {M}"))
            print(f"[dsv] exl3_linear_n {kind} ({' / '.join(NV)}) == single calls at M {'/'.join(map(str, MS))}: "
                  f"{'ok' if all(r == 'ok' for r in res) else ' '.join(r for r in res if r != 'ok')}")
    if a.no_time or a.shapes not in ("ergo", "dsv41"):
        return

    # the op groups as the model issues them, 40 layers over weight copies (> 192 MB a group)
    G = {"attn.q": ("wq_a", "wq_b", "wkv"), "attn.o": ("wo_a",) * 4 + ("wo_b",), "shared": ("sh13", "sh3", "sh2")}
    LB = {g: sum(shapes["sh13" if m == "sh3" else m][0] * shapes["sh13" if m == "sh3" else m][1] *
                 shapes["sh13" if m == "sh3" else m][2] // 8 for m in mem) for g, mem in G.items()}

    def wt(m, j):
        return W["wo_a"][j] if m == "wo_a" else W[m]

    for v in [g for g in a.dsv_groups.split(",") if g]:
        nv = v.startswith("dk2+n")
        use((v[6:] or "dk2") if nv else v, nv)
        for M in MS:
            cells = []
            for g, mem in G.items():
                nc = max(2, -(-192 * 2 ** 20 // LB[g]))
                L = [[tuple(t.clone() for t in wt(m, j)) for j, m in enumerate(mem)] for _ in range(nc)]
                xs = XD[5120][:M]
                qa = torch.randn(M, 1280, device=dev).bfloat16()
                o = XD[16384][:M]
                oa = torch.empty(M, 4096, device=dev).bfloat16()
                sa = torch.randn(M, 1152, device=dev).bfloat16()
                ys = {m: torch.empty(M, shapes["sh13" if m == "sh3" else m][1], device=dev,
                                     dtype=torch.float32 if m in ("wo_b", "sh2") else torch.bfloat16) for m in set(mem)}
                wsb = max(X.ws_bytes(*wt(m, 0), M) for m in mem)
                if nv:
                    wsb = max(wsb, X.ws_bytes_n([tr3(W["wo_a"][j]) for j in range(4)], M),
                              X.ws_bytes_n([tr3(W["sh13"]), tr3(W["sh3"])], M),
                              X.ws_bytes_n([tr3(W["wq_a"]), tr3(W["wkv"])], M))
                ws = torch.empty(wsb + 256, dtype=torch.uint8, device=dev)

                def layer(wl, pair_q=False):
                    if g == "attn.q":
                        if pair_q:
                            assert X.into_n([tr3(wl[0]), tr3(wl[2])], [xs, xs], [ys["wq_a"], ys["wkv"]], ws)
                        else:
                            X.into(*wl[0], xs, DEC, 1, ys["wq_a"], ws)
                        X.into(*wl[1], qa, DEC, 1, ys["wq_b"], ws)
                        if not pair_q:
                            X.into(*wl[2], xs, DEC, 1, ys["wkv"], ws)
                    elif g == "attn.o":
                        if nv:
                            assert X.into_n([tr3(w) for w in wl[:4]], [o[:, 4096 * j:4096 * (j + 1)] for j in range(4)],
                                            [oa[:, 1024 * j:1024 * (j + 1)] for j in range(4)], ws)
                        else:
                            for j in range(4):
                                X.into(*wl[j], o[:, 4096 * j:4096 * (j + 1)], DEC, 1, ys["wo_a"], ws)
                        X.into(*wl[4], oa, DEC, 0, ys["wo_b"], ws)
                    else:
                        if nv:
                            assert X.into_n([tr3(wl[0]), tr3(wl[1])], [xs, xs], [ys["sh13"], ys["sh3"]], ws)
                        else:
                            X.into(*wl[0], xs, DEC, 1, ys["sh13"], ws)
                            X.into(*wl[1], xs, DEC, 1, ys["sh3"], ws)
                        X.into(*wl[2], sa, DEC, 0, ys["sh2"], ws)

                def timed(pair_q=False):
                    for wl in L:
                        layer(wl, pair_q)
                    torch.cuda.synchronize()
                    st = torch.cuda.Stream()
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, stream=st):
                        for i in range(40):
                            layer(L[i % nc], pair_q)
                    gr.replay()
                    torch.cuda.synchronize()
                    ts = []
                    for _ in range(9):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        gr.replay()
                        e1.record()
                        e1.synchronize()
                        ts.append(e0.elapsed_time(e1))
                    del gr
                    return statistics.median(ts)
                t = timed()
                fl = 40 * sum(floor_us(*shapes["sh13" if m == "sh3" else m][:3], DEC, M) for m in mem) / 1e3
                T[(g, v, M)] = t
                cells.append(f"{g} {t:.2f} (floor {fl:.2f}, ×{t / fl:.2f})")
                if g == "attn.q" and nv:
                    t2 = timed(True)
                    cells.append(f"attn.q with wq_a + wkv as one call {t2:.2f} (×{t2 / fl:.2f})")
                del L
            print(f"[dsv] groups {v} M {M} (ms, 40 layers): " + " · ".join(cells))
            torch.cuda.empty_cache()


def dsvpf_main():
    """--dsv41-pf: DeepSeek-V4.1-Flash-1214's dense EXL3 shapes (one TP2 rank, K 4) at the prefill-kind calls of one
    8192-row prompt chunk (P260 lanes: layers 0–19 two lanes of 4096 rows; P4600 + P4618: layer 20 + k its 128 +
    (19 − k) · 127 replay rows as lane 0 = all but the last 640, lane 1 the last ≤ 640), DSV41's switches; variants
    (same bits by construction): P1304 / P1314 (wo_b: P1308) × slabs / P1321 (the rotation ahead of one grid).
    a. bitwise == the current call (P1314 slabs; wo_b P1308 slabs): every variant, fp32 out at M 4096 / 1901 / 640 /
       300 / 123, bf16 out and a row-strided x and y (ldx 2·in, ldy 2·out) at M 1901, a poisoned workspace.
    b. µs a call (graph of back-to-back calls over weight copies, the model's output dtype, median of 5) — vs the
       FLOP floor at 103.2 TFLOPS (mma.m16n8k16 f16 → f32 measured);
       --pf-parts: the rotation alone (x bf16 → xh) and the GEMM alone on that xh beside each slab call.
    c. the chunk's sum over the model's calls (wq_a, wq_b, wkv · wo_a × 4, wo_b · w1, w3, w2 a lane-layer), layers
       0–19 / 20–39, per variant and for the best same-bits variant per (shape, M)."""
    base = [True, True, True, True, True, False, False, True, True, True, True, False, True]  # DSV41 patches.def

    def use(pf3, pfa=False):
        X.set_model(base + [True, pf3, True, True, True, pfa])  # (… dk2 dkn dkt | pfa: DSV41 patches.def)

    PEAK = 103.2e12
    # name → (in, out, output mode (1 bf16, 0 fp32), calls a lane-layer)
    shapes = {"wq_a": (5120, 1280, 1, 1), "wq_b": (1280, 16384, 1, 1), "wkv": (5120, 512, 1, 1),
              "wo_a": (4096, 1024, 1, 4), "wo_b": (4096, 5120, 0, 1), "sh13": (5120, 1152, 1, 2),
              "sh2": (1152, 5120, 0, 1)}
    if a.shapes not in ("ergo", "dsv41"):
        shapes = {k: v for k, v in shapes.items() if k in a.shapes.split(",")}
    calls = {4096: 40}  # M → lane-layers of the chunk
    for k in range(20):
        R = 128 + (19 - k) * 127
        for m in (R - min(640, R), min(640, R)):
            if m > 0:
                calls[m] = calls.get(m, 0) + 1
    MS = sorted(calls, reverse=True)
    if True:  # the kernels' resources (co-residency of P1321's rotation with the GEMMs)
        for wh, nm in ((0, "P1304"), (1, "P1314"), (2, "P1308 (BM 128)"), (3, "rot_kernel"),
                       (4, "P1321 rotation beside P1304"), (6, "P1321 rotation beside P1308"), (5, "P1304 ready mode"),
                       (7, "P1308 ready mode")):
            r = X.kinfo(wh)
            print(f"[pf] {nm}: {r[0]} registers a thread, {r[1]} B dynamic + {r[4] if len(r) > 4 else 0} B static shared "
                  f"memory, {r[3]} threads, {r[2]} CTAs an SM")
    gx3 = torch.Generator(device=dev).manual_seed(13)
    XP = {k: torch.randn(4096, 2 * k, generator=gx3, device=dev).bfloat16() for k in (1152, 1280, 4096, 5120)}

    def tg(fn, n, reps=5):  # µs a call: graph of n calls (fn(i)), median of reps replays
        for i in range(n):
            fn(i)
        torch.cuda.synchronize()
        st = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=st):
            for i in range(n):
                fn(i)
        g.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            g.replay()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000 / n)
        del g
        return statistics.median(ts)

    def kernel_of(p2, pf3, M, pfa=False, n=0):  # the kernel a call takes (DSV41's switches; P1321: p1321_pfa.cuh takes)
        if pfa and (M >= 1600 or n >= 1280):
            return ("P1308" if p2 else "P1304") + " + P1321"
        return "P1308" if p2 else ("P1314" if pf3 and M >= 128 else "P1304")

    VARS = [(False, False), (True, False), (False, True), (True, True)]  # (pf3, pfa)
    T = {}
    for nm, (k, n, mode, _) in shapes.items():
        W = gen(f"dsvpf {nm}", k, n, 4)
        xw = XP[k]               # [4096, 2k]: x = its first k columns (ldx 2k) or a contiguous copy
        x = xw[:, :k].contiguous()
        p2 = k >= 3072 and n >= 3072  # P1308's shape
        res = []
        for M in (4096, 1901, 640, 300, 123):
            use(True)
            ref = X.linear(*W, x[:M], PF, 0)
            for pf3, pfa in VARS[1:] if not p2 else [(True, True)]:
                use(pf3, pfa)
                res.append(check(same(X.linear(*W, x[:M], PF, 0), ref), f"dsvpf {nm} pf3 {pf3} pfa {pfa} M {M}"))
        M = 1901
        use(True)
        refs = [X.linear(*W, x[:M], PF, 1), X.linear(*W, xw[:M, :k], PF, 0, ldy=2 * n, off=n)]
        for pf3, pfa in VARS[1:] if not p2 else [(True, True)]:
            use(pf3, pfa)
            outs = [X.linear(*W, x[:M], PF, 1), X.linear(*W, xw[:M, :k], PF, 0, ldy=2 * n, off=n)]
            res.append(check(all(same(o, r) for o, r in zip(outs, refs)), f"dsvpf {nm} pf3 {pf3} pfa {pfa} bf16 / ld"))
        print(f"[pf] {nm} K4 {k}→{n} S {X.split(k, n)}: {'P1308 + P1321' if p2 else 'P1304 slabs · P1321 (P1314 on / off)'}"
              f" == P1314{' (P1308)' if p2 else ''} slabs at M 4096 / 1901 / 640 / 300 / 123 fp32, M 1901 bf16 and "
              f"ldx 2·in + ldy 2·out: {'ok' if all(r == 'ok' for r in res) else ' '.join(res)}")
        if a.no_time:
            continue
        wb = k * n // 2
        nc = max(2, min(16, -(-64 * 2 ** 20 // wb)))
        mats = [W] + [tuple(t.clone() for t in W) for _ in range(nc - 1)]
        dt = torch.bfloat16 if mode == 1 else torch.float32
        y = torch.empty(4096, n, dtype=dt, device=dev)
        xh = torch.empty(4096, k, dtype=torch.half, device=dev)
        ws = torch.empty(X.ws_bytes(*W, 4096) + 256, dtype=torch.uint8, device=dev)
        nn = max(nc, 3)
        for M in MS:
            xs, ys, xhs = x[:M], y[:M], xh[:M]
            for pf3, pfa in VARS:
                tag = kernel_of(p2, pf3, M, pfa, n)
                if (nm, tag, M) in T:
                    continue
                use(pf3, pfa)
                T[(nm, tag, M)] = tg(lambda i: X.into(*mats[i % nc], xs, PF, mode, ys, ws), nn)
                if a.pf_parts and not pfa:
                    wh = 2 if p2 else (1 if tag == "P1314" else 0)
                    X.rot_into(*W, xs, xhs)
                    T[(nm, tag + " gemm", M)] = tg(lambda i: X.gemm_only(*mats[i % nc], xhs, wh, ys), nn)
            if a.pf_parts:
                T[(nm, "rot", M)] = tg(lambda i: X.rot_into(*mats[i % nc], xs, xhs), nn)
            if (a.pf_parts or a.pf_rot) and hasattr(X, "rot_ahead"):
                if M == 4096:  # P1321's rotation alone; its xh == the rotation's (the counters all 4 · in / 128)
                    cnt = torch.empty(64, dtype=torch.int32, device=dev)
                    xr = torch.empty_like(xhs)
                    X.rot_ahead(*W, xs, xr, cnt)
                    X.rot_into(*W, xs, xhs)
                    ok = same(xr, xhs) and bool((cnt == 4 * (k // 128)).all())
                    check(ok, f"dsvpf {nm} P1321 rotation == rot_kernel, counters")
                    T[(nm, "rot ahead", M)] = tg(lambda i: X.rot_ahead(*mats[i % nc], xs, xr, cnt), nn)
        del mats
        torch.cuda.empty_cache()
        fl = lambda M: 2.0 * M * k * n / PEAK * 1e6  # noqa: E731
        for M in (4096, 1901, 640, 128):
            tags = sorted({kernel_of(p2, pf3, M, pfa, n) for pf3, pfa in VARS})
            cells = [f"{t} {T[(nm, t, M)]:.1f} (×{T[(nm, t, M)] / fl(M):.2f})" for t in tags]
            cells += ([f"P1321 rotation alone {T[(nm, 'rot ahead', M)]:.1f}"] if (nm, "rot ahead", M) in T else [])
            if a.pf_parts:
                cells += [f"rotation alone {T[(nm, 'rot', M)]:.1f}"] + [
                    f"{t} GEMM alone {T[(nm, t + ' gemm', M)]:.1f}" for t in tags if (nm, t + " gemm", M) in T]
            print(f"[pf] {nm} M {M}: FLOP floor {fl(M):.1f} µs · " + " · ".join(cells))
    if a.no_time:
        return

    # c. the chunk's sums (ms): the model's calls a lane-layer × the lane-layers of each M
    def tcall(nm, M, var):  # var: (pf3, pfa) or "best" (the fastest same-bits variant of this call)
        k, n = shapes[nm][:2]
        p2 = k >= 3072 and n >= 3072
        if var == "best":
            return min(tcall(nm, M, v) for v in VARS)
        return T[(nm, kernel_of(p2, var[0], M, var[1], n), M)]

    def tsum(var, full, only=None):  # full: layers 0–19's 4096-row lanes, else the replay lanes
        t = 0.0
        for nm, (k, n, mode, cnt) in shapes.items():
            if only and nm != only:
                continue
            for M, c in calls.items():
                if full is not None and full != (M == 4096):
                    continue
                t += c * cnt * (2.0 * M * k * n / PEAK * 1e6 if var == "floor" else tcall(nm, M, var))
        return t / 1e3

    lab = {(True, False): "P1314 slabs (current)", (False, False): "P1304 slabs",
           (True, True): "P1321 on (P1314 where it does not take)", (False, True): "P1321 on, P1314 off",
           "best": "best same-bits variant a call"}
    for part, full in (("layers 0–19 (40 × 4096 rows)", True), ("layers 20–39 (replay lanes)", False), ("chunk", None)):
        f = tsum("floor", full)
        cells = [f"{lab[v]} {tsum(v, full):.1f} (×{tsum(v, full) / f:.2f})" for v in [(True, False)] + VARS[0:1] + VARS[2:] + ["best"]]
        print(f"[pf] {part}, ms: floor {f:.1f} · " + " · ".join(cells))
    for nm in shapes:
        f = tsum("floor", None, nm)
        cells = [f"{lab[v]} {tsum(v, None, nm):.1f}" for v in [(True, False), (True, True), (False, True), "best"]]
        print(f"[pf] chunk {nm} ×{shapes[nm][3]} (ms; floor {f:.1f}): " + " · ".join(cells))
    rows = ", ".join(f"{M}×{c}" for M, c in sorted(calls.items(), reverse=True))
    print(f"[pf] chunk lane-layer rows: {rows}")
    # the best same-bits variant per (shape, M) (P1322's table material)
    for nm in shapes:
        k, n = shapes[nm][:2]
        bt = []
        for M in MS:
            v = min(VARS, key=lambda u: tcall(nm, M, u))
            bt.append(f"{M}:{kernel_of(k >= 3072 and n >= 3072, v[0], M, v[1], n).replace(' + P1321', 'a')}")
        print(f"[pf] best {nm} (M:kernel, a = P1321): " + " ".join(bt))

def pfd_main():
    """--pf-dense: P1402 exl3_pf2a and P1403 exl3_pfn at DeepSeek-V4.1-Flash-1214's TP2 dense shapes (one rank; DSV41's
    switches, P1321 on — the current calls are the base):
    a. P1402 vs fp64 (y fp32, M 256: rms |Δ| / rms ref, max |Δ| / max |ref|, each row's max |Δ| / max |ref row| median
       and max) beside the current rule (the dec chain: P1304 / P1314; wo_b P1308 already); P1402 bitwise: a row alone,
       2 halves and rows [100, 300) == the whole (M 1901), slabs (P1321 off) == P1321, bf16 out == bf16(fp32)
    b. P1403: each member == its own exl3_linear call, bitwise (P1402 off and on): groups qk (wq_a + wkv on x), sh13
       (w1 + w3 on x), oa (wo_a × 4 on o's 4 column slices; and with each operand given as exl3_rotate's xh) at
       M 4096 / 1901 / 640 / 123
    c. µs a call (graph of back-to-back calls over weight copies, median of 5) at the chunk's lane rows: each shape
       current vs P1402; each group single calls vs P1403 (oa: + operand given) — the chunk's sums (layers 0–19's 40 ×
       4096-row lanes, 20–39's replay lanes), FLOP floor 103.2 TFLOPS"""
    base = [True, True, True, True, True, False, False, True, True, True, True, False, True]  # DSV41 patches.def

    def use(pf2a=False, pfn=False, pfa=True):
        X.set_model(base + [True, True, True, True, True, pfa, pf2a, pfn])  # dk pf3 dk2 dkn dkt | pfa pf2a pfn

    PEAK = 103.2e12
    HAD = 0.088388347648
    # name → (in, out, bits, output mode (1 bf16, 0 fp32), calls a lane-layer)
    shapes = {"wq_a": (5120, 1280, 4, 1, 1), "wq_b": (1280, 16384, 4, 1, 1), "wkv": (5120, 512, 4, 1, 1),
              "wo_a": (4096, 1024, 4, 1, 4), "wo_b": (4096, 5120, 4, 0, 1), "sh13": (5120, 1152, 4, 1, 2),
              "sh2": (1152, 5120, 4, 0, 1), "iq_b": (1280, 4096, 6, 1, 0)}
    calls = {4096: 40}
    for kk in range(20):
        R = 128 + (19 - kk) * 127
        for m in (R - min(640, R), min(640, R)):
            if m > 0:
                calls[m] = calls.get(m, 0) + 1
    MS = sorted(calls, reverse=True)
    for wh, nm in ((2, "P1308 BM 128"), (7, "P1308 BM 128 ready"), (8, "P1308 BM 64 ready"), (9, "P1403 P1308 BM 128"),
                   (10, "P1403 P1308 BM 64"), (11, "P1403 P1304"), (6, "P1321 rotation beside P1308"),
                   (12, "P1403 rotation beside P1308")):
        r = X.kinfo(wh)
        print(f"[pfd] {nm}: {r[0]} registers, {r[1]} B dynamic + {r[4]} B static smem, {r[2]} CTAs an SM")
    gx = torch.Generator(device=dev).manual_seed(25)
    XP = {k: torch.randn(4096, k, generator=gx, device=dev).bfloat16() for k in (1152, 1280, 4096, 5120)}
    O = torch.randn(4096, 16384, generator=gx, device=dev).bfloat16()  # attention output rows (4 wo_a slices)
    W = {nm: gen(f"pfd {nm}", k, n, b) for nm, (k, n, b, _, _) in shapes.items()}
    W["wo_a"] = [gen(f"pfd wo_a {j}", 4096, 1024, 4) for j in range(4)]
    W["sh13"] = [gen(f"pfd sh {j}", 5120, 1152, 4) for j in range(2)]

    def w1(nm):
        return W[nm][0] if isinstance(W[nm], list) else W[nm]

    # a. P1402 vs fp64 and its bits
    for nm, (k, n, b, mode, _) in shapes.items():
        Wt = w1(nm)
        x = XP[k][:256]
        xh = X.rotate(*Wt, x)
        wp = X.reconstruct(*Wt, 0)
        ref = fwht64(xh.double() @ wp.double()) * HAD * Wt[2].double()
        del wp
        out = {}
        for tag, f in (("current", False), ("P1402", True)):
            use(pf2a=f)
            y = X.linear(*Wt, x, PF, 0).double()
            d = (y - ref).abs()
            rr = (d.amax(-1) / ref.abs().amax(-1)).float()
            out[tag] = ((d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), (d.max() / ref.abs().max()).item(),
                        rr.median().item(), rr.max().item())
        c, p = out["current"], out["P1402"]
        ok = p[0] <= c[0] * 1.0001 and p[1] <= c[1] * 1.0001
        print(f"[pfd] a {nm} K{b} {k}→{n} S {X.split(k, n)} vs fp64 (rms · max · row median · row max): current "
              f"{c[0]:.3e} {c[1]:.3e} {c[2]:.3e} {c[3]:.3e} → P1402 {p[0]:.3e} {p[1]:.3e} {p[2]:.3e} {p[3]:.3e} "
              f"(×{p[0] / c[0]:.2f} rms) {check(ok, f'pfd {nm} P1402 error <= current')}")
        del ref, xh
        use(pf2a=True)
        xx = XP[k][:1901]
        yw = X.linear(*Wt, xx, PF, 0)
        res = [same(X.linear(*Wt, xx[100:101], PF, 0)[0], yw[100]),
               same(torch.cat([X.linear(*Wt, xx[:950], PF, 0), X.linear(*Wt, xx[950:], PF, 0)]), yw),
               same(X.linear(*Wt, xx[100:300], PF, 0), yw[100:300]),
               same(X.linear(*Wt, xx, PF, 1), yw.bfloat16())]
        use(pf2a=True, pfa=False)
        res.append(same(X.linear(*Wt, xx, PF, 0), yw))
        print(f"[pfd] a {nm} P1402 row / halves / 200 rows / bf16 / slabs == M 1901: "
              f"{check(all(res), f'pfd {nm} P1402 invariance')} {res}")

    # b. P1403 bits
    def members(g, M, given=False):  # [ws], [xs], [ys], [xhs]
        if g == "qk":
            ms = [(W["wq_a"], XP[5120][:M]), (W["wkv"], XP[5120][:M])]
        elif g == "sh13":
            ms = [(W["sh13"][j], XP[5120][:M]) for j in range(2)]
        else:
            ms = [(W["wo_a"][j], O[:M, 4096 * j:4096 * (j + 1)]) for j in range(4)]
        ys = [torch.empty(M, w[0].shape[1] * 16, dtype=torch.bfloat16, device=dev) for w, _ in ms]
        xhs = [X.rotate(*w, xm) if given else torch.empty(0, dtype=torch.half, device=dev) for w, xm in ms]
        return [list(w) for w, _ in ms], [xm for _, xm in ms], ys, xhs

    for f in (False, True):
        for g in ("qk", "sh13", "oa", "oa xh"):
            res = []
            for M in (4096, 1901, 640, 123):
                ws_, xs, ys, xhs = members(g.split()[0], M, g.endswith("xh"))
                use(pf2a=f)
                refs = [X.linear(*w, xm, PF, 1) for w, xm in zip(ws_, xs)]
                use(pf2a=f, pfn=True)
                wsp = torch.full((X.ws_bytes_pfn(ws_, M) + 256,), 0xFF, dtype=torch.uint8, device=dev)
                taken = X.into_nk(ws_, xs, ys, wsp, PF, xhs)
                res.append(taken and all(same(y, r) for y, r in zip(ys, refs)))
            print(f"[pfd] b P1403 {g} (P1402 {'on' if f else 'off'}) == own calls at M 4096 / 1901 / 640 / 123: "
                  f"{check(all(res), f'pfd P1403 {g} P1402 {f}')} {res}")
    if a.no_time:
        return

    # c. µs
    def tg(fn, n, reps=5):
        for i in range(n):
            fn(i)
        torch.cuda.synchronize()
        st = torch.cuda.Stream()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=st):
            for i in range(n):
                fn(i)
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

    def copies(Wt, k, n, b):
        nc = max(2, min(16, -(-64 * 2 ** 20 // (k * n * b // 8))))
        return [Wt] + [tuple(t.clone() for t in Wt) for _ in range(nc - 1)]

    T = {}
    for nm, (k, n, b, mode, cnt) in shapes.items():
        mats = copies(w1(nm), k, n, b)
        nc = len(mats)
        dt = torch.bfloat16 if mode == 1 else torch.float32
        y = torch.empty(4096, n, dtype=dt, device=dev)
        ws = torch.empty(X.ws_bytes(*mats[0], 4096) + 256, dtype=torch.uint8, device=dev)
        for M in (MS if cnt else [4096]):
            xs, ys = XP[k][:M], y[:M]
            for tag, f in (("cur", False), ("P1402", True)):
                use(pf2a=f)
                T[(nm, tag, M)] = tg(lambda i: X.into(*mats[i % nc], xs, PF, mode, ys, ws), max(nc, 3))
        fl = 2.0 * 4096 * k * n / PEAK * 1e6
        print(f"[pfd] c {nm} M 4096: floor {fl:.1f} µs · current {T[(nm, 'cur', 4096)]:.1f} "
              f"(×{T[(nm, 'cur', 4096)] / fl:.2f}) · P1402 {T[(nm, 'P1402', 4096)]:.1f} (×{T[(nm, 'P1402', 4096)] / fl:.2f})")
        del mats, ws, y
        torch.cuda.empty_cache()
    G = {"qk": ["wq_a", "wkv"], "sh13": ["sh13", "sh13"], "oa": ["wo_a"] * 4}
    for g in ("qk", "sh13", "oa"):
        sets = []
        for c in range(3):  # weight copies (groups cycled)
            ms = members(g, 4096, False)[0]
            sets.append([[t.clone() for t in w] for w in ms] if c else ms)
        for M in MS:
            _, xs, ys, _ = members(g, M, False)
            xhs_g = members(g, M, True)[3] if g == "oa" else None
            wsp = torch.empty(max(X.ws_bytes_pfn(sets[0], M), max(X.ws_bytes(*w, M) for w in sets[0])) + 256,
                              dtype=torch.uint8, device=dev)
            empt = [torch.empty(0, dtype=torch.half, device=dev)] * len(xs)
            for f in (False, True):
                tg_ = "P1402" if f else "cur"
                use(pf2a=f)
                T[(g, tg_ + " calls", M)] = tg(lambda i: [X.into(*w, xm, PF, 1, ym, wsp) for w, xm, ym in
                                                       zip(sets[i % 3], xs, ys)], 3)
                use(pf2a=f, pfn=True)
                T[(g, tg_ + " P1403", M)] = tg(lambda i: X.into_nk(sets[i % 3], xs, ys, wsp, PF, empt), 3)
                if xhs_g is not None:
                    T[(g, tg_ + " P1403 xh", M)] = tg(lambda i: X.into_nk(sets[i % 3], xs, ys, wsp, PF, xhs_g), 3)
            del wsp
        cells = [f"{t} {T[(g, t, 4096)]:.1f}" for t in ("cur calls", "cur P1403", "P1402 calls", "P1402 P1403")
                 + (("cur P1403 xh", "P1402 P1403 xh") if g == "oa" else ())]
        print(f"[pfd] c group {g} M 4096 µs: " + " · ".join(cells))
        del sets
        torch.cuda.empty_cache()

    def tsum(key, part):  # ms over the chunk (part: True layers 0–19, False 20–39, None both)
        t = 0.0
        for M, c in calls.items():
            if part is not None and part != (M == 4096):
                continue
            t += c * key(M)
        return t / 1e3
    single = lambda tag: lambda M: sum(T[(nm, tag, M)] * shapes[nm][4] for nm in shapes if shapes[nm][4])  # noqa: E731
    floor = lambda M: sum(2.0 * M * shapes[nm][0] * shapes[nm][1] / PEAK * 1e6 * shapes[nm][4] for nm in shapes)  # noqa: E731

    def grouped(tag, xh):  # qk, sh13, oa as groups (P1403), wq_b / wo_b / sh2 single
        def f(M):
            t = sum(T[(nm, tag, M)] for nm in ("wq_b", "wo_b", "sh2"))
            t += T[("qk", tag + " P1403", M)] + T[("sh13", tag + " P1403", M)]
            return t + T[("oa", tag + (" P1403 xh" if xh else " P1403"), M)]
        return f
    arms = [("current", single("cur")), ("P1402", single("P1402")), ("current + P1403", grouped("cur", False)),
            ("P1402 + P1403", grouped("P1402", False)), ("P1402 + P1403 + oa xh", grouped("P1402", True)),
            ("current + P1403 + oa xh", grouped("cur", True))]
    for part, lab in ((True, "layers 0–19"), (False, "layers 20–39"), (None, "chunk")):
        fl = tsum(floor, part)
        print(f"[pfd] c {lab} ms (wq_a wq_b wkv wo_a×4 wo_b sh13×2 sh2 a lane-layer): floor {fl:.1f} · " +
              " · ".join(f"{n_} {tsum(k_, part):.1f} (×{tsum(k_, part) / fl:.2f})" for n_, k_ in arms))
    print("[pfd] c iq_b M 4096 (6 calls in layers 0–19): current "
          f"{T[('iq_b', 'cur', 4096)]:.1f} · P1402 {T[('iq_b', 'P1402', 4096)]:.1f} µs")
    for nm in shapes:
        if shapes[nm][4]:
            print(f"[pfd] c {nm} chunk ms: current {tsum(lambda M: T[(nm, 'cur', M)] * shapes[nm][4], None):.1f} · "
                  f"P1402 {tsum(lambda M: T[(nm, 'P1402', M)] * shapes[nm][4], None):.1f}")


if a.pf_dense:
    pfd_main()
    print(f"[exl3d] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
    sys.exit(1 if FAIL else 0)
if a.dsv41_pf:
    dsvpf_main()
    print(f"[exl3d] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
    sys.exit(1 if FAIL else 0)
if a.dsv41:
    dsv_main()
    print(f"[exl3d] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
    sys.exit(1 if FAIL else 0)
if a.dk:
    dk_main()
    print(f"[exl3d] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
    sys.exit(1 if FAIL else 0)
if a.q8:
    q8_main()
    print(f"[exl3d] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
    sys.exit(1 if FAIL else 0)

TIMES = []
for name in names:
    k, n, bl = SHAPES[name]
    for bits in bl:
        tag = f"{name} K{bits} {k}→{n}"
        tr, suh, svh = gen(tag, k, n, bits)
        W = (tr, suh, svh)
        x = XS[k]
        S = X.split(k, n)
        # a. vs the base library
        res = []
        for M in (1, 8, 32):
            res.append(check(same(X.linear(*W, x[:M], DEC, 0), X.base_linear(*W, x[:M], True, 0)), f"{tag} base dec M {M}"))
        res.append(check(same(X.linear(*W, x[:1], DEC, 1), X.base_linear(*W, x[:1], True, 1)), f"{tag} base dec M 1 bf16"))
        y0 = Y0[:8, :n].contiguous()
        res.append(check(same(X.linear(*W, x[:8], DEC, 2, y0=y0), X.base_linear(*W, x[:8], True, 2, y0=y0)),
                         f"{tag} base dec M 8 acc"))
        yl = X.linear(*W, x, PF, 0)
        res.append(check(same(yl, X.base_linear(*W, x, False, 0)), f"{tag} base prefill M 4096"))
        y4096 = X.linear(*W, x, PF, 1)
        res.append(check(same(y4096, X.base_linear(*W, x, False, 1)), f"{tag} base prefill M 4096 bf16"))
        print(f"[a] {tag} S {S}: vs {BASE} dec M 1/8/32 fp32, M 1 bf16, M 8 acc, prefill 4096 fp32/bf16: {' '.join(res)}")
        # b. correctness
        cols = min(n, 8192)
        trc = tr[:, :cols // 16].contiguous()
        wp = R.wprime(trc, R.mul1_lut(trc.device))
        okw = same(X.reconstruct(trc, suh, svh[:cols].contiguous(), 0), wp)
        if name == "wqkv":
            okw = okw and all(same(X.reconstruct(trc, suh, svh[:cols].contiguous(), h), wp) for h in (1, 2))
        lines = [f"W' {check(okw, tag + ' wprime')}"]
        for kind, M in ((DEC, 8), (PF, 256)):
            xs = x[:M]
            xh = X.rotate(*W, xs)
            okx = same(xh, R.rotate_in(xs, suh))
            y = X.linear(*W, xs, kind, 0)[:, :cols]
            ref = fwht64(xh.double() @ wp.double()) * R.HAD_SCALE * svh[:cols].double()
            t32 = (R.fwht(xh.float() @ wp.float()) * R.HAD_SCALE * svh[:cols].float()).double()
            rms = ref.pow(2).mean().sqrt()
            ek, et = ((y.double() - ref).pow(2).mean().sqrt() / rms).item(), ((t32 - ref).pow(2).mean().sqrt() / rms).item()
            mk = ((y.double() - ref).abs().max() / ref.abs().max()).item()
            # test_gemmlib's rule (|Δv| ≤ 2^-20 · Σ|xh·W'|) through the output transform: |Δy_n| ≤ kHad · |svh_n| ·
            # Σ_{j in n's 128-block} |Δv_j| (+ 2^-20 |y|: the butterflies' and scales' fp32 roundings)
            A = (xh.double().abs() @ wp.double().abs()).view(M, cols // 128, 128).sum(-1, keepdim=True)
            bnd = 2.0 ** -20 * (R.HAD_SCALE * svh[:cols].double().abs() * A.expand(M, cols // 128, 128).reshape(M, cols)
                                + ref.abs())
            q = ((y.double() - ref).abs() / bnd).max().item()
            lines.append(f"{'dec' if kind == DEC else 'pf'} M {M}: xh {check(okx, f'{tag} xh M {M}')} rms {ek:.2e} "
                         f"(torch fp32 {et:.2e}) max {mk:.2e} bound use {q:.3f} {check(q <= 1, f'{tag} error M {M}')}")
            del A, bnd
        del wp
        print(f"[b] {tag}: " + " · ".join(lines))
        # c. batch invariance
        y32 = X.linear(*W, x[:32], DEC, 0)
        okd = all(same(X.linear(*W, x[r:r + 1], DEC, 0)[0], y32[r]) for r in (0, 5, 31))
        okd = okd and same(X.linear(*W, x[:8], DEC, 0), y32[:8])
        okp = same(torch.cat([X.linear(*W, x[:2048], PF, 0), X.linear(*W, x[2048:], PF, 0)]), yl)
        okp = okp and same(X.linear(*W, x[100:101], PF, 0)[0], yl[100]) and same(X.linear(*W, x[1000:1200], PF, 0), yl[1000:1200])
        print(f"[c] {tag}: dec rows alone / M 8 == M 32 {check(okd, tag + ' dec invariance')} · prefill 2×2048 / row / "
              f"200 rows == 4096 {check(okp, tag + ' prefill invariance')}")
        del yl, y4096, y32
        # d. µs
        if not a.no_time:
            wb = k * n * bits // 8
            nc = max(1, min(16, -(-192 * 2 ** 20 // wb)))
            mats = [W] + [tuple(t.clone() for t in W) for _ in range(nc - 1)]
            row = []
            for kind, M in ((DEC, 1), (DEC, 8), (DEC, 32), (PF, 4096)):
                us = bench(mats if kind == DEC else [W], x, kind, M, n)
                by = wb + 2 * (k + n) + M * k * 2 + M * n * 2 + (2 * M * k * 2 if kind == PF else 0)
                fl = max(by / 237.6e3, 2.0 * M * k * n / 90e6 if kind == PF else 0)
                row.append((M, us, fl))
            TIMES.append((tag, row))
            print(f"[d] {tag}: " + " · ".join(f"M {M} {us:.1f} µs (floor {fl:.1f}, ×{us / fl:.2f})" for M, us, fl in row))
            del mats
        del W, tr
        torch.cuda.empty_cache()

# pair / epilogue entries vs the base library (dec kind): K 8 at M 8 (P1305 / P1306), K 5 at M 32 (P1311 mid)
for bits, M, (k, na, nb) in ((8, 8, (8192, 2048, 2048)), (5, 32, (8192, 2560, 2560))):
    A = gen(f"pair a K{bits}", k, na, bits)
    B = gen(f"pair b K{bits}", k, nb, bits)
    x = XS[k][:M]
    y0 = Y0[:M, :na].contiguous()
    res = []
    for op, lab in ((0, "linear2"), (1, "silu"), (2, "round"), (3, "acc_bf16")):
        ours = X.pair(op, list(A), list(B), x, DEC, y0=y0)
        theirs = X.base_pair(op, list(A), list(B), x, True, y0=y0)
        ok = len(ours) == len(theirs) and len(ours) > 0 and all(same(p, q) for p, q in zip(ours, theirs))
        res.append(f"{lab} {'taken' if ours else 'NOT taken'} {check(ok, f'pair K{bits} M {M} {lab}')}")
    print(f"[a] pairs K{bits} M {M} {k}→{na}|{nb}: " + " · ".join(res))

# e. ldy > out: the window at the stride, the rest untouched
SENT = {torch.float32: torch.tensor(-1e30), torch.bfloat16: torch.tensor(-1e30).bfloat16()}


def window_ok(full, ref, off):
    n = ref.shape[1]
    rest = torch.cat([full[:, :off], full[:, off + n:]], 1)
    return same(full[:, off:off + n].contiguous(), ref) and bool((rest == SENT[full.dtype].to(dev)).all())


for name, k, n, bits in (("sh_down", 2048, 8192, 5), ("wqkv", 8192, 2560, 5), ("narrow", 8192, 1536, 5),
                         ("dense_down", 8192, 8192, 6)):
    W = gen(f"ldy {name}", k, n, bits)
    x = XS[k]
    L, off = 2 * n, n
    res = []
    runs = [(DEC, M, 0, True) for M in (1, 8, 24, 48)] + [(DEC, 8, 1, True), (DEC, 8, 0, False), (PF, 300, 0, True),
                                                         (PF, 300, 1, True)]
    for kind, M, mode, ws in runs:
        ok = window_ok(X.linear(*W, x[:M], kind, mode, ws, ldy=L, off=off), X.linear(*W, x[:M], kind, mode, ws), off)
        res.append(check(ok, f"ldy {name} {'dec' if kind == DEC else 'pf'} M {M} mode {mode} ws {ws}"))
    y0 = Y0[:8, :n].contiguous()
    res.append(check(window_ok(X.linear(*W, x[:8], DEC, 2, y0=y0, ldy=L, off=off), X.linear(*W, x[:8], DEC, 2, y0=y0), off),
                     f"ldy {name} acc"))
    if name == "sh_down":  # the base paths (cluster, tiled)
        X.set_model([False] * 13)
        for kind, M in ((DEC, 8), (PF, 300)):
            res.append(check(window_ok(X.linear(*W, x[:M], kind, 0, ldy=L, off=off), X.linear(*W, x[:M], kind, 0), off),
                             f"ldy {name} switches off M {M}"))
        X.set_model([True] * 13)
    print(f"[e] ldy {L} off {off} {name} K{bits} {k}→{n}: dec M 1/8/24/48, bf16, no ws, pf 300 fp32/bf16, acc"
          f"{', switches off dec / pf' if name == 'sh_down' else ''}: {' '.join(res)}")
for bits, M, (k, na) in ((8, 8, (8192, 2048)), (5, 32, (8192, 2560))):
    A, B = gen(f"pair a K{bits}", k, na, bits), gen(f"pair b K{bits}", k, na, bits)
    x = XS[k][:M]
    y0 = Y0[:M, :na].contiguous()
    res = []
    for op, lab in ((0, "linear2"), (1, "silu"), (2, "round"), (3, "acc_bf16")):
        p = X.pair(op, list(A), list(B), x, DEC, y0=y0, ldy=2 * na, off=na)
        q = X.pair(op, list(A), list(B), x, DEC, y0=y0)
        ok = len(p) == len(q) > 0 and all(window_ok(u, v, na) for u, v in zip(p, q))
        res.append(f"{lab} {check(ok, f'ldy pair K{bits} M {M} {lab}')}")
    print(f"[e] ldy pairs K{bits} M {M}: " + " · ".join(res))

if TIMES:
    print("[d] µs a call (bf16 out) vs floor — " + "; ".join(
        f"{t}: " + "/".join(f"{us:.1f}" for _, us, _ in r) for t, r in TIMES))
print(f"[exl3d] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
sys.exit(1 if FAIL else 0)
