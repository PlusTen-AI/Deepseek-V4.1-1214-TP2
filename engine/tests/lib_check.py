#!/usr/bin/env python3
"""lib_check.py — the common kernel libraries against a pinned common revision, bit for bit, without weights: every
library path that has a test binding runs on synthetic inputs (fixed seeds) in two builds — this tree, and the same
engine on the base revision's common layer (--base, default the newest common-* tag) — one process each, and every case's outputs
are compared by sha256: with the common patches at their defaults, and once with all of them off (P001–P999 on by
default switched off through XX_PATCHES; the format GEMM's prefill / glu switches off too). Both builds use this
tree's bindings (tests/bind) and ext.py — only the library sources (engine/src) are each tree's — so a call the base
has is run there whatever binding was added since. A common change is checked here before an engine pinned to the
base moves its pin (no weights, one GPU). The builds: one process a family and side, --jobs at once; the runs (each
side × patch state its own process, as before) all at once on the GPU (--serial: one after another).
  Mac, in a dev export of any engine:   python3 engine/tests/lib_check.py --agent <name> [--base <rev>]
      = --prep (scratch/lib_check/<rev>: tools/export.sh <this model> --common <rev>, this tree's tests/bind and ext.py
        laid over it), then tools/agent.sh <name> --gpu python3 engine/tests/lib_check.py --base <rev>
  node (dev container, after --prep):  python3 engine/tests/lib_check.py [--base <rev>] [--only linear,gemm,idxsel,exl3,exl3d,fitqd,ihc,mhc,gqa]
      [--build: compile both builds only] [--cache <kept folder> --cache-id <image id>] [--jobs N] [--serial]
  --cache (tools/common_check.sh): the base side's results are a function of its inputs — every file of the base tree's
      engine/ (its sources, this tree's bindings and ext.py), server/names.py and plus.toml, this lib_check.py, the family
      list, the patch state and its XX_PATCHES, --cache-id (the image), the GPU name and driver, torch and CUDA versions.
      Each run's results are stored under that key (one file a side and state, replaced); a base whose key matches one
      (its own run before, or the new run of the tree it was tagged from) is taken from there and, both states stored,
      not built. The new side is always built (no cache) and run. A base build that runs keeps its objects in one slot
      (base-ext, stamped with the base tree and --cache-id: another one rebuilds everything there).
Cases (each in both patch states):
  linear  kernels/linear (tests/bind/tune.cpp): bf16, MXFP8 W8A16, bf16 + the P013 12-bit copy, the 12-bit copy only
          (P098) on four shapes (split 1, K splits incl. 5 and 8) at M 1 / 8 / 32 / 64 / 128 / 4096, bf16 and fp32 out;
          NVFP4 copies (lin_make_nvfp4, fmt_nvfp4.cuh's dequant) at M 1 – 64 (and M 128 / 4096 where the tree's NVFP4
          Lins take every M); P114 pairs (bf16, MXFP8) at M ≤ 64;
          parts (P671 / P670) at M 1 – 4096; the INT8 copy where the tree has it
  gemm    kernels/gemm (tests/bind/gemmlib.cpp): FP8 block (fp32 / power-of-two scales) and MXFP8 W8A8, five shapes
          (multi-part, three weights a call), epilogues bf16 / fp32 / add / glu / gluq, dec kind M 1 / 8 / 32 / 64 / 128,
          prefill M 128 / 4096, a pre-quantized activation, gemm_act_quant
  idxsel  kernels/idxsel (tests/bind/idxsel.cpp): both rules, two ranks — dense + merge tree, prefix (cap 3072 / 16,
          first level given), sampled k_t0 / k_t0s (app 0 / 1), k_csel / k_csels, the final merges
  exl3    kernels/expert fmt_exl3.cuh, mul1 codebook (tests/bind/exl3lib.cpp): K 3 / 3.5 / 4 tile pairs plain and
          P2712-interleaved — decode fragments, rot128, the MMA chain, finish_store fp32 / bf16; state / dq4 / dq2x2
          at K 3 / 4
  exl3d   kernels/exl3 (exl3_dense.h, tests/bind/exl3d.cpp + exl3d_k.cu): the dense EXL3 linear (mul1) at K 5 / 6 / 8 —
          dec kind M 1 / 8 / 32 / 128, prefill M 1 / 200 / 4096, fp32 / bf16 / acc, no workspace, xh and W', the pair
          / epilogue entries (K 8 M 8, K 5 M 32), an output row stride (ldy 2·out); "off" = every Exl3Model switch off
          (the base paths). A tree without the library (bases before it) builds and runs nothing for it: its cases
          are "new, no base"
  fitqd   kernels/fitq (fitq_dense.h, tests/bind/fitqd.cpp + fitqd_k.cu; format kernels/expert/fmt_fitq.cuh): the FITQ
          2.0 dense linear, fq3p5 / fq5 / fq6 (rot_out 128, and 1 at fq6) — A16 dec M 1 / 16 / 40, prefill M 200,
          fp32 / bf16 / acc / ldy / no workspace, xh and q − c; A8 (FitqModel a8) at M 16 / 200; "off" = pdl off. New
          since common-1.6.30: "new, no base" against older bases
  ihc     kernels/mhc ihc_lib.cuh (tests/bind/ihclib.cpp + ihclib_k.cu): the iHC boundary under Hy4's policy shape (D 3072,
          ε 1e-5) — sublayer pre <8> with / without the post step, the head <4>: base k_stats + k_finish at T 1 / 6 / 64 /
          65 / 300 / 4096, onepass (P2410) at T 65 / 300 / 4096, dec (P2411) at T 1 / 6 / 24 / 64, dec + norm (P2412) at
          T 1 / 6 / 64; the post step alone (k_post, dec::post). The schedules are called directly (no patch switch),
          so both patch states run the same calls
  mhc     kernels/mhc mhc_lib.cuh (tests/bind/mhcfam.cpp + mhcfam_k.cu): the mHC boundary under fixed policies of each
          engine shape — e55 (H 4096, fp32 fn, ERNIE's factor and collapse), g53 (H 4096, bf16 fn, GLM's), dsv41 (H 5120,
          pre from the previous mixer: "new, no base" against a common from before the shape was a policy member) — modes 0–3 × base (M 1 / 6 / 40 / 130
          / 300), chunk_rows (rb 128 at M 1 / 6 / 24 / 40 / 130, early chunk, R 8, rb 16, row ranges), pf NB 1 / 2,
          pf2 NB 2 / 4 (+ discard, row ranges) at M 37 / 300, each schedule also in its cpa form (P2417's argument);
          dsv41 also pre in place, the tail (post + collapse + ol, post alone, collapse alone) and stream_mean. Called
          directly (no patch switch)
  dsk     kernels/dsk dsk.cu + dfl2.cu (tests/bind/dsklib.cpp): the drafter library's kernels at the shapes the engines
          before Mistral 5 Nano's DFlash-2 run (the selector's top 16, ≤ 64 query rows a kv head) — cand_pack (both
          forms) + cand_merge (W 1 / 2), the selector (sel_index, take_rows, sel_edges both forms, the walk sel_row /
          sel_pick at every draft) at block 16 / 8, B 1 / 3, the block attention (block 16 × GQA 4 and 2, block 8 × GQA 8;
          K / V bf16 and K e4m3; causal, non-causal, the row window; ring and positional rows; anchors past the window),
          the conv (both forms; unchanged, a control) — each with PDL off and on. Its new shapes (top 32, 128 rows a kv
          head) are checked against the reference: Mistral 5 Nano's test_dfl2.py
  gqa     kernels/gqa core.cuh (tests/bind/gqalib.cpp + gqalib_k.cu, gqalib_{ergo,ink,glim}.cu): core_k decode-kind
          (+ fold_k) and prefill-kind under the three engines' policy shapes — Ergo (kvh 2, G 8: sliding bf16 / full
          e4m3 rows), Inkling-2-Small (kvh 4, G 6: bf16 / e4m3 / INT4 rows, the relative bias with REL off / on, L2
          prefetch on / off), Muse Glimmer kvh 1 and 2 (G 16: bf16 / e4m3 rows, local and full) — decode 4 × 16 (1–24
          chunks), 3 × 1, 9 + 5 + 16 (a row tile with no key in its last chunk): NW 4 / 5 / 8, PDL with the PRE bit,
          P2902's page lookup, the engines' grid and 7 CTAs, the item order bit pv 64 (a base without it runs its own
          order: the same bits are the check); prefill 384 + 200 rows. Called directly (no patch switch)
Exit 1 when a case differs (or is missing in this tree, or a build fails); paths new since the base are listed."""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.dirname(HERE)          # engine/
TREE = os.path.dirname(ENG)          # the export (repo root)
FAMS = ("linear", "gemm", "idxsel", "exl3", "exl3d", "fitqd", "ihc", "mhc", "gqa", "dsk")
BUILD = {  # family → (binding, engine-relative sources): the same lists as the family's own test / tools/tune.py
    "linear": ("tune", ["src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"]),
    "gemm": ("gemmlib", ["tests/bind/gemmlib_inst.cu", "src/core/weights.cc"]),
    "idxsel": ("idxsel", ["tests/bind/idxsel_k.cu"]),
    "exl3": ("exl3lib", ["tests/bind/exl3lib_k.cu"]),
    "exl3d": ("exl3d", ["tests/bind/exl3d_k.cu"]),
    "fitqd": ("fitqd", ["tests/bind/fitqd_k.cu"]),
    "ihc": ("ihclib", ["tests/bind/ihclib_k.cu"]),
    "mhc": ("mhcfam", ["tests/bind/mhcfam_k.cu"]),
    "gqa": ("gqalib", ["tests/bind/gqalib_k.cu", "tests/bind/gqalib_ergo.cu", "tests/bind/gqalib_ink.cu",
                       "tests/bind/gqalib_glim.cu"]),
    "dsk": ("dsklib", ["src/kernels/dsk/dsk.cu", "src/kernels/dsk/dfl2.cu"]),
}
LIB = {"exl3d": "kernels/exl3/exl3_dense.h", "fitqd": "kernels/fitq/fitq_dense.h", "ihc": "kernels/mhc/ihc_lib.cuh"}  # a family whose library a base may not have yet (then: skipped there)
# library paths this tool does not run, and where they are checked (printed with every run)
ELSEWHERE = [
    ("kernels/expert fmt_nvfp4_a4 (W4A4) + pair_chain, kernels/moe_common (route / top-k / plan / chain / sync)",
     "the engines' MoE bindings: test_moe_common.py --engine glm|ernie|hy4 --old <export on the base> --new ."),
    ("kernels/latent", "the engine's attention cores: test_latent.py --old scratch/lib_check/<rev> (GLM, ERNIE, HY4)"),
    ("kernels/mhc hc_lib (gated HC; mhc_lib, ihc_lib: the mhc / ihc families here)",
     "no common case (the gated-HC engine's own checks); test_mhc.py --fam all: mhc_lib against the official op"),
    ("kernels/delta", "the engine's gdn / kda family: test_delta.py --old <base engine/src> (GLM, Qwen)"),
    ("kernels/sample", "test_sample.py + test_penalty.py + test_strict.py (against references, not vs the base; "
     "tools/common_check.sh unit)"),
    ("kernels/comm + core/comm (all-reduce, gathers)", "TP2 only: test_comm.py --parts bits (tools/common_check.sh tp2), "
     "test_comm.cu, test_ring.cu"),
    ("core frame (program, cache, lanes, misc)", "test_frame.py, the fake engine (eager == derived, not vs the base)"),
]
# tree features new since the base (file under engine/src, token): reported as "new, no base" when only this tree has them
FEATURES = [
    ("INT8 copy (kInt8Both / kInt8Only, lin_forward_q8): test_lin_int8.py", "kernels/linear/linear.h", "kInt8Both"),
    ("NVFP4 Lins at every M (prefill kernels, lin_upload of NVFP4): test_lin_nvfp4.py", "kernels/linear/linear.h",
     "PLUS_LIN_NVFP4_ALL_M"),
    ("EXL3 mcg codebook: Inkling's test_moe.py", "kernels/expert/fmt_exl3.cuh", "kMcg"),
    ("EXL3 K 2 tiles (Tile<4>): Inkling's test_moe.py", "kernels/expert/fmt_exl3.cuh", "struct Tile<4, CB>"),
    ("EXL3 expert groups (Grp): Inkling's test_moe.py", "kernels/expert/fmt_exl3.cuh", "struct Grp"),
    ("GQA prefill turns kernel (kernels/gqa/pf_turns.cuh): Glimmer's test_attn.py (P2911 == the base)",
     "kernels/gqa/pf_turns.cuh", "turns_k"),
    ("GQA decode turns kernel (kernels/gqa/dec_turns.cuh): Glimmer's test_attn.py (P2929 off == on)",
     "kernels/gqa/dec_turns.cuh", "dturns_k"),
    ("GQA NVFP4 KV rows (kFmtNvfp4: core_k, both turns kernels): Glimmer's test_attn.py (muse's quantizer, the read-back)",
     "kernels/gqa/core.cuh", "kFmtNvfp4"),
    ("NVFP4 Lins' 16-bit weight decode (Lin::nv_dec 1 / 2, lin_nvfp4_muse): test_lin_nvfp4.py --muse",
     "kernels/linear/linear.h", "PLUS_LIN_NV_MUSE"),
    ("MXFP8 GEMM on NVFP4 Lins (lin_forward_mx8): test_lin_mx8.py", "kernels/linear/linear.h", "PLUS_LIN_MX8"),
    ("W4A4 quotient multiplier and fp32 SwiGLU (GemmLin::os_div / glu_f32): test_gemmlib.py --nv4-cases n10",
     "kernels/gemm/gemm.h", "PLUS_GEMM_API_NV4MUSE"),
    ("DFlash-2 muse rounding (Config::muse_round: conv, selector, candidates, linears): Glimmer's test_dfl2.py",
     "core/drafter.h", "muse_round"),
]

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--base", default="", help="the plus revision (tag / commit) whose common layer is the base (default: "
                "the newest common-* tag of the plus tree; on a node, the one base tree --prep wrote)")
ap.add_argument("--only", default="", help="comma list of " + ", ".join(FAMS))
ap.add_argument("--build", action="store_true", help="compile both builds only")
ap.add_argument("--cache", default="", help="node: a folder kept between runs — <cache>/lib_check/base-ext, the base "
                "build's extension cache (one slot: this base tree and --cache-id; another one rebuilds it all), and "
                "<cache>/lib_check/results, each build's results by what they are made of (a base whose inputs match "
                "a stored run — the same base before, or the tree it was tagged from — is neither built nor run again)")
ap.add_argument("--cache-id", default="", help="what the results depend on beyond the trees (the image id)")
ap.add_argument("--jobs", type=int, default=6, help="builds at once (one process a family and side; default 6)")
ap.add_argument("--serial", action="store_true", help="the runs one after another (default: every run at once on the "
                "GPU — each its own process, the same calls)")
ap.add_argument("--prep", action="store_true", help="Mac: write the base tree (scratch/lib_check/<rev>)")
ap.add_argument("--agent", default="", help="Mac: --prep, then this run through tools/agent.sh <name> --gpu")
ap.add_argument("--plus", default="", help="Mac: the plus tree (default: the git tree this export is under)")
ap.add_argument("--side", choices=["base", "new"], help=argparse.SUPPRESS)
ap.add_argument("--off", action="store_true", help=argparse.SUPPRESS)
ap.add_argument("--out", default="", help=argparse.SUPPRESS)
a = ap.parse_args()


def default_base():
    """the newest common-* tag of the plus tree this export is under (Mac); else (a node: no git tree) the one base tree
    --prep wrote under scratch/lib_check"""
    plus = a.plus or subprocess.run(["git", "-C", TREE, "rev-parse", "--show-toplevel"], capture_output=True,
                                    text=True).stdout.strip()
    if plus:
        tags = subprocess.run(["git", "-C", plus, "tag", "-l", "common-*", "--sort=-v:refname"], capture_output=True,
                              text=True).stdout.split()
        if tags:
            return tags[0]
    d = os.path.join(TREE, "scratch", "lib_check")
    have = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))) if os.path.isdir(d) else []
    if len(have) == 1:
        return have[0]
    raise SystemExit(f"[lib_check] no --base: no plus git tree here and {len(have)} base trees in {d} — pass --base <rev>")


if not a.base and not a.side:
    a.base = default_base()
ONLY = [f for f in (a.only.split(",") if a.only else FAMS) if f]
bad = sorted(set(ONLY) - set(FAMS))
if bad:
    raise SystemExit(f"--only: {', '.join(bad)} (families: {', '.join(FAMS)})")


def base_dir(rev):
    return os.path.join(TREE, "scratch", "lib_check", re.sub(r"[^A-Za-z0-9._-]", "_", rev))


SLOW = ("fitqd", "linear", "exl3d", "mhc", "gemm")  # the longest builds (12-31: 284 / 130 / 107 / 35 / 31 s), started first
OLD_TIME = 946684800  # (2000-01-01) a kept base build slot's tree times: older than every object built in it


def tree_files(root):
    """what one build is made of in tree root: every file under engine/ (sources, bindings, ext.py, the tests) and the
    names the build reads (server/names.py, plus.toml) — not __pycache__"""
    out = []
    for dp, dn, fn in os.walk(os.path.join(root, "engine")):
        dn[:] = [x for x in dn if x != "__pycache__"]
        out += [os.path.join(dp, f) for f in fn if not f.endswith(".pyc")]
    out += [p for p in (os.path.join(root, "server", "names.py"), os.path.join(root, "plus.toml")) if os.path.isfile(p)]
    return sorted(out)


def digest(root):
    """sha256 of tree_files(root) by path (relative to root) and content: equal for a base tree and the export it was
    tagged from (both with this tree's tests/bind and ext.py)"""
    h = hashlib.sha256()
    for f in tree_files(root):
        with open(f, "rb") as fh:
            h.update(os.path.relpath(f, root).encode() + b"\0" + hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def store(c, role, st):
    """the stored run of one role (base / new) and patch state for this --only: one file each, replaced by the next
    run (the store stays at 2 × 2 files a family list)"""
    fams = "all" if sorted(ONLY) == sorted(FAMS) else "-".join(ONLY)
    return os.path.join(c, "results", f"{role}-{st}-{fams}.json")


def put_store(c, role, st, d):
    p = store(c, role, st)
    with open(p + ".tmp", "w") as f:
        json.dump(d, f)
    os.replace(p + ".tmp", p)


def toml_str(path, key):
    m = re.search(rf'^{key}\s*=\s*"([^"]*)"', open(path).read(), re.M)
    return m.group(1) if m else ""


# ---- Mac: the base tree ---------------------------------------------------------------------------------------------
def prep(rev):
    plus = a.plus or subprocess.run(["git", "-C", TREE, "rev-parse", "--show-toplevel"], capture_output=True,
                                    text=True).stdout.strip()
    if not plus or not os.path.isfile(os.path.join(plus, "tools", "export.sh")):
        raise SystemExit("[lib_check] not inside the plus tree (an export under plus/out/): pass --plus <plus tree>")
    short = toml_str(os.path.join(TREE, "plus.toml"), "short")
    md = os.path.join(plus, "models")
    model = next((d for d in sorted(os.listdir(md)) if d != "_template" and os.path.isfile(os.path.join(md, d, "plus.toml"))
                  and toml_str(os.path.join(md, d, "plus.toml"), "short") == short), "")
    if not model:
        raise SystemExit(f"[lib_check] no models/*/plus.toml with short = {short} in {plus}")
    dst = base_dir(rev)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    r = subprocess.run([os.path.join(plus, "tools", "export.sh"), model, dst, "--common", rev], capture_output=True,
                       text=True)
    if r.returncode:
        raise SystemExit(f"[lib_check] export of {model} on {rev} failed:\n{r.stderr.strip()}")
    for f in os.listdir(os.path.join(HERE, "bind")):  # this tree's harness over the base's library sources
        shutil.copy2(os.path.join(HERE, "bind", f), os.path.join(dst, "engine", "tests", "bind", f))
    shutil.copy2(os.path.join(HERE, "ext.py"), os.path.join(dst, "engine", "tests", "ext.py"))
    commit = subprocess.run(["git", "-C", plus, "rev-parse", "--short", f"{rev}^{{commit}}"], capture_output=True,
                            text=True).stdout.strip()
    with open(os.path.join(dst, "lib_check.json"), "w") as f:
        json.dump({"rev": rev, "commit": commit, "model": model}, f)
    print(f"[lib_check] base tree: {os.path.relpath(dst, TREE)} — models/{model} on {rev} ({commit}), "
          f"this tree's tests/bind + ext.py")


# ---- one build's cases (--side) -------------------------------------------------------------------------------------
def side():
    root = base_dir(a.base) if a.side == "base" else TREE
    sys.path.insert(0, os.path.join(root, "engine", "tests"))
    import ext  # noqa: E402  (that tree's: its ROOT, this tree's code)
    import torch  # noqa: E402
    dev = "cuda"
    res = {}

    def has(path, token=None):
        p = os.path.join(root, "engine", "src", path)
        return os.path.exists(p) and (token is None or token in open(p).read())

    def blog(fam):
        return os.path.join(ext.CACHE, f"lib_check-{fam}.log")

    def load(fam):
        b, srcs = BUILD[fam]
        return ext.load(b, srcs, log=blog(b))

    absent = [f for f in ONLY if f in LIB and not has(LIB[f])]
    if a.build:
        for fam in ONLY:
            if fam in absent:
                print(f"[lib_check] {a.side}: {fam} not in this tree (new, no base) — not built")
                continue
            t = time.time()
            try:
                load(fam)
            except Exception as e:  # noqa: BLE001
                print(f"[lib_check] {a.side}: {fam} build FAILED: {str(e).splitlines()[-1] if str(e) else e} · log "
                      f"{blog(BUILD[fam][0])}")
                sys.exit(1)
            print(f"[lib_check] {a.side}: {fam} built · {time.time() - t:.0f} s")
        return

    def put(name, out):
        if name in res:
            raise SystemExit(f"case name twice: {name}")
        h = hashlib.sha256()
        for t in (out if isinstance(out, (list, tuple)) else [out]):
            t = t.detach().contiguous()
            h.update(f"{tuple(t.shape)} {t.dtype}".encode())
            h.update(t.view(torch.uint8).cpu().numpy().tobytes())
        res[name] = h.hexdigest()

    def seed(tag):
        s = zlib.crc32(tag.encode())
        torch.manual_seed(s)
        return torch.Generator().manual_seed(s)

    # ---- linear ----
    def linear():
        LM = load("linear")
        BF, MX = 0, 1
        NONE, P12, P12ONLY, I8, I8ONLY = 0, 1, 2, 3, 4
        int8 = has("kernels/linear/linear.h", "kInt8Both")
        nv_all = has("kernels/linear/linear.h", "PLUS_LIN_NVFP4_ALL_M")  # NVFP4 at M > 64 (new: no base before it)
        MS = (1, 8, 32, 64, 128, 4096)
        e = torch.empty(0, dtype=torch.uint8)

        def mx(g, n, k):
            w = torch.randint(0, 256, (n, k), dtype=torch.uint8, generator=g)
            w[(w & 0x7F) == 0x7F] -= 1  # no e4m3 NaN
            return w, torch.randint(115, 123, (n, k // 32), dtype=torch.uint8, generator=g)

        for n, k in ((4096, 4096), (512, 8192), (256, 16384), (48, 2560)):
            sh = f"n{n} k{k}"
            g = seed(f"linear {sh}")
            ws = [(torch.randn(n, k, generator=g) * 0.02).bfloat16() for _ in range(3)]
            wm, sm = mx(g, n, k)
            wm2, sm2 = mx(g, n, k)
            x = torch.randn(4096, k, device=dev).bfloat16()
            lins = {"bf16": LM.make(BF, ws[0].view(torch.uint8), e, k, 0, NONE),
                    "mxfp8": LM.make(MX, wm, sm, k, 0, NONE),
                    "bf16+p013": LM.make(BF, ws[0].view(torch.uint8), e, k, 0, P12),
                    "p013-only": LM.make(BF, ws[0].view(torch.uint8), e, k, 0, P12ONLY)}
            if int8:
                lins["int8+bf16"] = LM.make(BF, ws[0].view(torch.uint8), e, k, 0, I8)
                lins["int8-only"] = LM.make(BF, ws[0].view(torch.uint8), e, k, 0, I8ONLY)
            for lab, h in lins.items():
                for M in MS:
                    for f32 in (False, True):
                        put(f"linear {lab} {sh} split {LM.info(h)[2]} M {M} {'fp32' if f32 else 'bf16'}",
                            LM.run([h], x, M, f32))
                if lab == "int8+bf16":
                    for M in (128, 4096):
                        put(f"linear int8 q8-forced {sh} M {M}", LM.run_q8(h, x, M, False))
            hn = LM.make_nvfp4(ws[0])
            for M in (1, 8, 32, 64) + ((128, 4096) if nv_all else ()):
                for f32 in (False, True):
                    put(f"linear nvfp4 {sh} M {M} {'fp32' if f32 else 'bf16'}", LM.run([hn], x, M, f32))
            if n == 512:  # P114 pairs (fp32), parts (bf16)
                pb = [lins["bf16"], LM.make(BF, ws[1].view(torch.uint8), e, k, 0, NONE)]
                pm = [lins["mxfp8"], LM.make(MX, wm2, sm2, k, 0, NONE)]
                for M in (1, 8, 32, 64):
                    put(f"linear pair bf16 {sh} M {M}", LM.run(pb, x, M, True))
                    put(f"linear pair mxfp8 {sh} M {M}", LM.run(pm, x, M, True))
            if n in (512, 256):
                pp = [lins["bf16"]] + [LM.make(BF, w.view(torch.uint8), e, k, 0, NONE) for w in ws[1:]]
                for M in (1, 8, 32, 128, 4096):
                    put(f"linear parts x3 {sh} split {LM.info(pp[0])[2]} M {M}", LM.run(pp, x, M, False))

    # ---- gemm ----
    def gemm():
        GM = load("gemm")
        on = not a.off
        GM.set_model(10.0, on, on, on, on)
        FB, A8, E8 = 2, 3, 4
        DEC, PF = 0, 1
        BF16, F32, ADD, GLU, GLUQ = 0, 1, 2, 3, 4
        E4 = torch.float8_e4m3fn
        RUNS = ((DEC, 1), (DEC, 8), (DEC, 32), (DEC, 64), (DEC, 128), (PF, 128), (PF, 4096))
        SHAPES = [("q_a+kv_a", [[1536, 512]], 4096, [BF16]), ("o", [[4096]], 8192, [BF16, ADD]),
                  ("q_b", [[8192]], 1536, [F32]), ("q+k+v", [[1024], [1024], [1024]], 2048, [BF16]),
                  ("gate_up", [[4096]], 4096, [GLU, GLUQ])]

        def make_w(fmt, parts, k, glu):  # random weights quantized the format's way (as test_gemmlib.py)
            n = sum(parts)
            w = torch.randn(n, k, device=dev) * 0.02
            if fmt == A8:
                gr = w.view(n, k // 32, 32)
                sb = (torch.ceil(torch.log2(gr.abs().amax(-1).clamp(min=2.0 ** -100) / 448)) + 127).clamp(0, 254)
                q = (gr / torch.exp2(sb - 127)[..., None]).clamp(-448, 448).to(E4)
                qb, sc = q.view(n, k).view(torch.uint8).cpu(), [sb.to(torch.uint8).cpu()]
            else:
                qs, sc, r0 = [], [], 0
                for p in parts:
                    gr = w[r0:r0 + p].view(p // 128, 128, k // 128, 128)
                    amax = gr.abs().amax((1, 3)).clamp(min=2.0 ** -100)
                    s = amax / 448 if fmt == FB else torch.exp2(torch.ceil(torch.log2(amax / 448)))
                    qs.append((gr / s[:, None, :, None]).clamp(-448, 448).to(E4).view(p, k))
                    sc.append(s.float().cpu())
                    r0 += p
                qb = torch.cat(qs).view(torch.uint8).cpu()
            return GM.make(fmt, qb, sc, parts, glu, 0)

        for fname, fmt in (("fp8b", FB), ("mxfp8-a8", A8), ("fp8-e8", E8)):
            for name, wparts, k, epis in SHAPES:
                epis = [BF16] if fmt == E8 and GLU in epis else epis  # (e8b: no SwiGLU epilogue)
                seed(f"gemm {fname} {name}")
                glu = 1 if GLU in epis else 0
                hs = [make_w(fmt, p, k, glu) for p in wparts]
                x = torch.randn(4096, k, device=dev).bfloat16()
                n0 = sum(wparts[0])
                ee = torch.randn(4096, n0, device=dev).bfloat16()
                for epi in epis:
                    for kind, M in RUNS:
                        put(f"gemm {fname} {name} epi {epi} {('dec', 'prefill')[kind]} M {M}",
                            GM.run(kind, hs, [epi] * len(hs), x[:M].contiguous(), M,
                                   e=ee[:M].contiguous() if epi == ADD else None))
                if name == "o":
                    for kind, M in ((DEC, 8), (PF, 4096)):
                        q, qs = GM.act_quant(x[:M].contiguous(), fmt)
                        put(f"gemm {fname} {name} quantized act {('dec', 'prefill')[kind]} M {M}",
                            GM.run(kind, hs, [BF16], x[:M].contiguous(), M, q=q, qs=qs))
                    put(f"gemm {fname} act_quant M 4096 k {k}", GM.act_quant(x, fmt))
                for h in hs:
                    GM.release(h)

    # ---- idxsel ----
    def idxsel():
        m = load("idxsel")
        NR, M = 2, 7
        RULES = {0: dict(top=512, own=False, dense=True), 1: dict(top=511, own=True, dense=False)}
        SEQS = [(0, 70000, 0, 3), (1, 5000, 3, 2), (2, 1500, 5, 1)]  # slot, pos0, row0, n; row 6: padding

        def pos(row):
            return next((p0 + row - r0 for _, p0, r0, n in SEQS if r0 <= row < r0 + n), -1)

        def pools(R, p):
            return 0 if p < 0 else (p if R["own"] else p + 1) // 4

        def lcount(U, r):
            P, rem = U >> 6, U & 63
            return 64 * ((P - r + NR - 1) // NR if P > r else 0) + (rem if P % NR == r else 0)

        def ul(R, p, r):
            U = pools(R, p)
            return 0 if R["dense"] and U <= R["top"] else lcount(U, r)

        def glob(i, r):
            return (((i >> 6) * NR + r) << 6) | (i & 63)

        def okey_to_float(k):
            return (k ^ 0x80000000) if k & 0x80000000 else (~k & 0xFFFFFFFF)

        def tens(rows, ld):
            t = torch.zeros(len(rows), ld, dtype=torch.int64)
            for i, ks in enumerate(rows):
                if ks:
                    t[i, :len(ks)] = torch.tensor([v - (1 << 32) if v >= 1 << 31 else v for v in ks], dtype=torch.int64)
            return t.to(torch.int32).to(dev)

        rnd = random.Random(zlib.crc32(b"idxsel"))
        UMAX = max(pools(RULES[0], pos(r)) for r in range(M)) + 1
        KEYS = []
        for row in range(M):
            if row % 3 == 0:
                ks = [0xC0000000] * UMAX
            elif row % 3 == 1:
                ks = [0x80000000 + rnd.randrange(40) for _ in range(UMAX)]
            else:
                ks = []
                while len(ks) < UMAX:
                    v = rnd.randrange(1 << 32)
                    if v != 0x7FFFFFFF and (okey_to_float(v) >> 23) & 0xFF != 0xFF:
                        ks.append(v)
            KEYS.append(ks)
        seqs = torch.tensor([list(s) for s in SEQS], dtype=torch.int32, device=dev)
        for rule, R in RULES.items():
            cands = []
            for r in range(NR):
                tag = f"idxsel rule {rule} rank {r}"
                lg = [[glob(i, r) for i in range(ul(R, pos(row), r))] for row in range(M)]
                lk = [[KEYS[row][g] for g in gs] for row, gs in enumerate(lg)]
                nmax = max(len(v) for v in lk)
                ld = max(4, (nmax + 255) // 256 * 256)
                out = m.dense(rule, tens([[okey_to_float(v) for v in x] for x in lk], ld).view(torch.float32), seqs, r,
                              NR, max(1, (nmax + 8191) // 8192))
                put(f"{tag} dense", out)
                cands.append(out)
                Lk = tens(lk, ld)
                for cap, hist in ((3072, False), (16, False), (3072, True)):
                    gh = torch.empty(0, dtype=torch.int32, device=dev)
                    if hist:
                        gh = torch.zeros(M, 2048, dtype=torch.int32)
                        for row, x in enumerate(lk):
                            for v in x:
                                gh[row, v >> 21] += 1
                        gh = gh.to(dev)
                    put(f"{tag} prefix cap {cap}{' hist' if hist else ''}", m.dsel(rule, Lk, seqs, r, NR, cap, gh))
                st = 4
                sk = [[x[i] for i in range(len(x)) if (i >> 6) % st == 0] for x in lk]
                Ls = tens(sk, max(4, (max(len(x) for x in sk) + 3) // 4 * 4))
                ldc = (nmax + 3) // 4 * 4
                T0 = None
                for prefix in (False, True):
                    for app in (0, 1):
                        ck = torch.zeros(M, ldc, dtype=torch.int32, device=dev)
                        cg = torch.zeros(M, ldc, dtype=torch.int32, device=dev)
                        t0, cnt = m.t0(rule, prefix, Ls, seqs, r, NR, st, ck, cg, app)
                        c = cnt.cpu().tolist()  # appended candidates in any order (atomics): sorted per row
                        app_rows = [sorted(zip(ck[i, :c[i]].cpu().tolist(), cg[i, :c[i]].cpu().tolist())) for i in range(M)]
                        put(f"{tag} {'k_t0s' if prefix else 'k_t0'} app {app}",
                            [t0, cnt, torch.tensor([v for row in app_rows for p in row for v in p], dtype=torch.int64)])
                        if T0 is None:
                            T0 = [v & 0xFFFFFFFFFFFFFFFF for v in t0.cpu().tolist()]
                # candidates: every item ≥ the row's T0 (k64 = key << 32 | ~g), in index order
                cs = [[(k, g) for k, g in zip(lk[i], lg[i]) if ((k << 32) | (~g & 0xFFFFFFFF)) >= T0[i]] for i in range(M)]
                ck2, cg2 = tens([[k for k, _ in x] for x in cs], ldc), tens([[g for _, g in x] for x in cs], ldc)
                cn2 = torch.tensor([len(x) for x in cs], dtype=torch.int32, device=dev)
                for pc in (False, True):
                    put(f"{tag} {'k_csels' if pc else 'k_csel'}", m.csel(rule, pc, ck2, cg2, cn2, seqs, r, NR))
            cand = torch.stack(cands)
            for two in (False, True):
                put(f"idxsel rule {rule} merge {'k_merge2' if two else 'k_merge final'}", m.merge(rule, two, cand, seqs))

    # ---- exl3 ----
    def exl3():
        X = load("exl3")
        K, N = 1024, 256
        g = seed("exl3")

        def words(n):
            return torch.randint(0, 1 << 32, (n,), dtype=torch.int64, generator=g).to(torch.int32).to(dev)

        x = torch.randn(16, K, generator=g).bfloat16().to(dev)
        suh, svh = torch.randn(K, generator=g).half().to(dev), torch.randn(N, generator=g).half().to(dev)
        for k2, lab in ((6, "K 3"), (7, "K 3.5"), (8, "K 4")):
            w = words(K // 16 * N // 32 * 2 * X.words(k2))
            for il in (False, True):
                for f32 in (False, True):
                    put(f"exl3 mul1 {lab} {'interleaved' if il else 'plain'} pairs {'fp32' if f32 else 'bf16'}",
                        X.gemm(k2, il, f32, w, x, suh, svh))
        for k in (3, 4):
            t = words(64 * 8 * k).view(64, 8 * k)
            for form, lab in ((0, "state+mul1"), (1, "dq4"), (2, "dq2x2")):
                put(f"exl3 mul1 K {k} {lab}", X.ref(k, t, form))

    # ---- exl3d (the dense EXL3 linear) ----
    def exl3d():
        X = load("exl3d")
        X.set_model([not a.off] * 13)  # Exl3Model: all on (the defaults) / all off (the base paths)
        X.init()
        DEC, PF = 0, 1

        def mat(tag, k, n, bits):
            g = seed(f"exl3d {tag}")
            tr = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=torch.int32, generator=g)
            return (tr.to(torch.int16).to(dev), (torch.randn(k, generator=g) * 0.5).half().to(dev),
                    (torch.randn(n, generator=g) * 0.05).half().to(dev))

        for name, k, n, bits in (("wqkv", 8192, 2560, 5), ("wo", 2048, 8192, 6), ("k8", 8192, 2048, 8)):
            W = mat(name, k, n, bits)
            g = seed(f"exl3d {name} x")
            x = torch.randn(4096, k, generator=g).bfloat16().to(dev)
            y0 = torch.randn(32, n, generator=g).to(dev)
            lab = f"exl3d {name} K {bits} {k}→{n}"
            for kind, ms in ((DEC, (1, 8, 32, 128)), (PF, (1, 200, 4096))):
                for M in ms:
                    for mode in (0, 1):
                        put(f"{lab} {('dec', 'prefill')[kind]} M {M} {('fp32', 'bf16')[mode]}",
                            X.linear(*W, x[:M], kind, mode))
            put(f"{lab} dec M 32 acc", X.linear(*W, x[:32], DEC, 2, y0=y0))
            put(f"{lab} dec M 8 no workspace", X.linear(*W, x[:8], DEC, 0, False))
            put(f"{lab} xh, W'", [X.rotate(*W, x[:16]), X.reconstruct(*W, 0)])
            for kind, M in ((DEC, 8), (DEC, 32), (PF, 200)):  # output row stride 2n, the window at n
                put(f"{lab} {('dec', 'prefill')[kind]} M {M} ldy", X.linear(*W, x[:M], kind, 1, ldy=2 * n, off=n))
        for bits, M, k, n in ((8, 8, 8192, 2048), (5, 32, 8192, 2560)):
            A, B = mat(f"pair a {bits}", k, n, bits), mat(f"pair b {bits}", k, n, bits)
            g = seed(f"exl3d pair {bits} x")
            x = torch.randn(M, k, generator=g).bfloat16().to(dev)
            y0 = torch.randn(M, n, generator=g).to(dev)
            for op, nm in ((0, "linear2"), (1, "silu"), (2, "round"), (3, "acc_bf16")):
                put(f"exl3d pair K {bits} M {M} {nm}", X.pair(op, list(A), list(B), x, DEC, y0=y0))

    # ---- fitqd (the dense FITQ 2.0 linear) ----
    def fitqd():
        X = load("fitqd")
        X.init()
        for code, cv, W, unit, k, n, ro in (("fq3p5", 0x87, 28, 0.14546478, 1536, 384, 128),
                                            ("fq5", 0x8A, 40, 0.03301749, 5632, 256, 128),
                                            ("fq6", 0x8C, 48, 0.03549775, 5632, 256, 128), ("fq6", 0x8C, 48, 0.03549775, 5632, 384, 1)):
            g = seed(f"fitqd {code} {k} {n} {ro}")
            L = (torch.randint(-2**31, 2**31 - 1, (k // 16, n // 16, W), dtype=torch.int32, generator=g).to(dev),
                 (torch.rand(n, generator=g) * 0.02 + 0.005).to(dev),
                 (torch.randint(0, 2, (k,), generator=g) * 2 - 1).half().to(dev),
                 ((torch.randint(0, 2, (n,), generator=g) * 2 - 1).half() if ro > 1 else torch.empty(0).half()).to(dev),
                 cv, unit, ro)
            x = torch.randn(200, k, generator=g).bfloat16().to(dev)
            y0 = torch.randn(16, n, generator=g).to(dev)
            lab = f"fitqd {code} {k}→{n} rot {ro}"
            X.set_model(not a.off, False)
            for kind, ms in ((0, (1, 16, 40)), (1, (200,))):
                for M in ms:
                    for mode in (0, 1):
                        put(f"{lab} A16 {('dec', 'prefill')[kind]} M {M} {('fp32', 'bf16')[mode]}",
                            X.linear(*L, x[:M], mode, None, kind, True, 0))
            put(f"{lab} A16 dec M 16 acc", X.linear(*L, x[:16], 2, y0, 0, True, 0))
            put(f"{lab} A16 dec M 16 ldy", X.linear(*L, x[:16], 0, None, 0, True, 2 * n))
            put(f"{lab} A16 dec M 16 no workspace", X.linear(*L, x[:16], 0, None, 0, False, 0))
            put(f"{lab} xh, q − c", [X.rotate(*L, x[:16]), X.reconstruct(*L)])
            X.set_model(not a.off, True)
            for kind, M in ((0, 16), (1, 200)):
                put(f"{lab} A8 {('dec', 'prefill')[kind]} M {M}", X.linear(*L, x[:M], 0, None, kind, True, 0))
            put(f"{lab} A8 operand", list(X.quant8(*L, x[:16])))
            X.set_model(not a.off, False)

    # ---- ihc ----
    def ihc():
        m = load("ihc")
        D = m.hidden()
        Q = 4 * D
        g = seed("ihc")

        def bf(*shape, s=1.0):
            return (torch.randn(*shape, generator=g) * s).bfloat16().to(dev)

        def mixer(nm):  # fn ~ hc_fn's spread (mix · rstd ≈ O(1)), base / scales so the sigmoids stay off their ends
            fn = (torch.randn(nm, Q, generator=g) * 0.01).to(dev)
            sb = torch.cat([torch.randn(nm, generator=g) * 0.5, torch.rand(2, generator=g) + 0.5]).to(dev)
            return fn, sb, bf(D, s=0.1) + 1

        e = torch.empty(0, device=dev)
        eb = e.bfloat16()
        Tmax = 4096
        R0, Y0, Z0 = bf(Tmax, 4, D), bf(Tmax, D), bf(Tmax, D, s=3.0)
        P0 = (torch.rand(Tmax, 4, generator=g) * 2).to(dev)
        zw = bf(D, s=0.1) + 1
        SCHED = {0: ("base", (1, 6, 64, 65, 300, 4096)), 1: ("onepass", (65, 300, 4096)), 2: ("dec", (1, 6, 24, 64)),
                 3: ("dec+norm", (1, 6, 64))}
        for nm, lab in ((8, "pre"), (4, "head")):
            fn, sb, nw = mixer(nm)
            for sc, (sname, Ts) in SCHED.items():
                if sc == 3 and nm == 4:
                    continue
                for T in Ts:
                    R = R0[:T].contiguous()
                    for withy in ((True,) if sc == 3 else (False, True)):
                        y = (Z0 if sc == 3 else Y0)[:T].contiguous() if withy else eb
                        p = P0[:T].contiguous() if withy else e
                        put(f"ihc {lab} {sname} T {T} {'post' if withy else 'no post'}",
                            m.run(sc, nm, fn, sb, nw, R, y, zw if sc == 3 else eb, p))
        for sc, sname, Ts in ((0, "k_post", (1, 300, 4096)), (2, "dec::post", (1, 6, 64))):
            for T in Ts:
                put(f"ihc post {sname} T {T}", m.post(sc, R0[:T].contiguous(), Y0[:T].contiguous(), P0[:T].contiguous()))

    # ---- mhc ----
    def mhc():
        m = load("mhc")
        names = ("e55", "g53", "dsv41")  # tests/bind/mhcfam_k.cu's order
        m.reserve(4096)
        e = torch.empty(0, device=dev)
        SCHED = [  # (label, sched, arg, flags, rows force, Ms, ranges)
            ("base", 0, 0, 0, 0, (1, 6, 40, 130, 300), None),
            ("chunk_rows rb 128", 1, 128, 1, 0, (1, 6, 24, 40, 130), None),
            ("chunk_rows rb 128 early chunk", 1, 128, 3, 0, (6,), None),
            ("chunk_rows rb 128 R 8", 1, 128, 1, 8, (24,), None),
            ("chunk_rows rb 16", 1, 16, 0, 0, (40, 300), None),
            ("chunk_rows rb 128 rows 0+37 37+54", 1, 128, 1, 0, (91,), [0, 37, 37, 54]),
            ("pf NB 1", 2, 1, 0, 0, (37, 300), None),
            ("pf NB 2", 2, 2, 0, 0, (37, 300), None),
            ("pf2 NB 2", 3, 2, 0, 0, (37, 300), None),
            ("pf2 NB 4", 3, 4, 0, 0, (300,), None),
            ("pf2 NB 4 discard", 3, 4, 1, 0, (37, 300), None),
            ("pf2 NB 4 discard rows 0+100 100+200", 3, 4, 1, 0, (300,), [0, 100, 100, 200]),
        ]
        for p in range(m.policies()):
            pol = m.policy(p)
            fn_f32, from_r, H, pprev = bool(pol[0]), bool(pol[8]), int(pol[9]), bool(pol[10])
            D, nm = 4 * H, names[p]
            g = seed(f"mhc {nm}")

            def mk(broadcast):
                fn = torch.randn(24, D, generator=g) / (D ** 0.5 / 2)
                if not fn_f32:
                    fn = fn.bfloat16().float()
                return m.upload(p, fn, torch.randn(24, generator=g) / 5, torch.randn(3, generator=g) / 3,
                                (1.0 + 0.2 * torch.randn(H, generator=g)).bfloat16(), broadcast)

            hm, hb = mk(False), mk(True)
            Mx = 300
            R0 = (torch.randn(Mx, D, generator=g) / 3).bfloat16().to(dev)
            O0 = (torch.randn(Mx, H, generator=g) / 4).bfloat16().to(dev)
            P0 = (torch.sigmoid(torch.randn(Mx, 4, generator=g)) * 2).to(dev)
            C0 = torch.softmax(torch.randn(Mx, 4, 4, generator=g), -1).reshape(Mx, 16).contiguous().to(dev)
            Q0 = (torch.sigmoid(torch.randn(Mx, 4, generator=g)) + 1e-6).to(dev)
            for mode in (0, 1, 2, 3):
                for lab, sc, arg, flags, rf, Ms, ranges in SCHED:
                    for cpa in ((False,) if sc == 0 else (False, True)):
                        for M in Ms:
                            x = O0[:M].contiguous()
                            R = x[:, None, :].expand(-1, 4, -1).reshape(M, D).contiguous() if mode == 2 and from_r else R0[:M].contiguous()
                            m.cpa(cpa)
                            m.rows_force(rf)
                            m.poison()
                            put(f"mhc {nm} mode {mode} {lab}{' cpa' if cpa else ''} M {M}",
                                m.run(sc, mode, arg, flags, hm if mode != 2 else hb, x, R, P0[:M].contiguous(),
                                      C0[:M].contiguous(), Q0[:M].contiguous() if pprev else e, ranges or [0, M]))
                            m.rows_force(0)
                            m.cpa(False)
                if pprev:  # pre_in and pre_out one buffer
                    for lab, sc, arg, flags, M in (("chunk_rows rb 128", 1, 128, 3, 6), ("pf2 NB 4 discard", 3, 4, 1, 300)):
                        x = O0[:M].contiguous()
                        R = R0[:M].contiguous()
                        m.poison()
                        put(f"mhc {nm} mode {mode} {lab} pre in place M {M}",
                            m.run_inplace(sc, mode, arg, flags, hm if mode != 2 else hb, x, R, P0[:M].contiguous(),
                                          C0[:M].contiguous(), Q0[:M].contiguous()))
            if pprev and m.has_tail():
                for M in (1, 6, 300):
                    x, R, po, co, q = (t[:M].contiguous() for t in (O0, R0, P0, C0, Q0))
                    put(f"mhc {nm} tail post+collapse+ol M {M}", m.tail(hm, x, R, po, co, q, True))
                    put(f"mhc {nm} tail post M {M}", m.tail(hm, x, R, po, co, e, False))
                    put(f"mhc {nm} tail collapse M {M}", m.tail(hm, x[:0], R, po, co, q, False))
                    put(f"mhc {nm} stream_mean M {M}", m.smean(p, R, 3 * H, H))

    # ---- gqa ----
    def gqa():
        m = load("gqa")
        sms = m.sms()
        e = torch.empty(0, device=dev)
        U8, BF = torch.uint8, torch.bfloat16
        BFK, F8K, I4K = 0, 1, 2
        PR, SLOTS, CTX = 96, 8, 20080  # page rows (tiles straddle pages: P2902's two-page path), slots, positions
        # (pol, name, kvh, G, ring rows, decode chunks, row bytes by format, (format, local) pairs, decode NW, rel, pv base)
        POLS = [(0, "ergo", 2, 8, 576, 48, {BFK: 1024, F8K: 512}, ((BFK, True), (F8K, False)), (4, 5, 8), False, 8),
                (1, "ink", 4, 6, 1088, 24, {BFK: 2048, F8K: 1024, I4K: 576},
                 ((BFK, True), (BFK, False), (F8K, True), (F8K, False), (I4K, False)), (4,), True, 4 | 8),
                (2, "glim1", 1, 16, 2112, 24, {BFK: 512, F8K: 256},
                 ((BFK, True), (BFK, False), (F8K, True), (F8K, False)), (4, 5, 8), False, 8),
                (3, "glim2", 2, 16, 2112, 24, {BFK: 1024, F8K: 512},
                 ((BFK, True), (BFK, False), (F8K, True), (F8K, False)), (4, 5, 8), False, 8)]
        DEC = {"4x16": [(0, 37, 16), (1, 1500, 16), (2, 5003, 16), (3, 20000, 16)],
               "3x1": [(4, 100, 1), (5, 7000, 1), (6, 19000, 1)],
               "9+5+16": [(7, 9000, 9), (0, 4000, 5), (1, 2036, 16)]}
        PF = [(2, 3000, 384), (3, 0, 200)]

        def rows_of(seqs):
            pos, slot, seq = [], [], [0]
            for sl, p0, n in seqs:
                pos += list(range(p0, p0 + n))
                slot += [sl] * n
                seq.append(seq[-1] + n)
            t = lambda v: torch.tensor(v, dtype=torch.int32, device=dev)  # noqa: E731
            return t(pos), t(slot), t(seq)

        def rand_rows(g, n, rb, fmt, kvh):  # [n, rb] bytes of finite rows in the format
            if fmt == F8K:  # e4m3, exponent ≤ 7 (no NaN code)
                return torch.randint(0, 256, (n, rb), dtype=U8, generator=g) & 0xBF
            if fmt == BFK:
                return torch.randn(n, rb // 2, generator=g).to(BF).view(U8)
            codes = torch.randint(0, 256, (n, 2 * kvh * 64), dtype=U8, generator=g)  # INT4: codes ‖ fp16 scales
            sc = (torch.rand(n, kvh * 8, generator=g) * 0.1 + 0.01).half().view(U8)
            return torch.cat([codes, sc], 1)

        for pol, name, kvh, G, RR, MAXCH, RBS, FMTS, NWS, REL, PVB in POLS:
            QH = G * kvh
            for fmt, local in FMTS:
                rb = RBS[fmt]
                lab = f"gqa {name} {('bf16', 'fp8', 'int4')[fmt]} {'local' if local else 'full'}"
                g = seed(lab)
                np_ = -(-CTX // PR)
                pool = torch.empty(SLOTS * np_, PR, rb, dtype=U8)
                for i in range(0, pool.shape[0], 256):
                    blk = pool[i:i + 256]
                    blk.copy_(rand_rows(g, blk.shape[0] * PR, rb, fmt, kvh).view(blk.shape))
                pool = pool.to(dev)
                perm = torch.randperm(SLOTS * np_, generator=g).to(dev)
                table = (pool.data_ptr() + perm.to(torch.int64) * PR * rb).view(SLOTS, np_) if not local else e
                ring = rand_rows(g, SLOTS * RR, rb, fmt, kvh).view(SLOTS, RR, rb).to(dev) if local else e
                rel_t = (torch.randn(1024, 16, generator=g) * 0.1).to(BF).to(dev) if REL else e
                Mx = 640  # rows (the prefill step: 584)
                Q0 = (torch.randn(Mx, QH * 128, generator=g) * 2).to(BF).to(dev)
                G0 = (torch.randn(Mx, QH * 128, generator=g) * 1.5).to(BF).to(dev)
                RC0 = torch.randn(Mx, QH * 16, generator=g).to(BF).to(dev) if REL else e
                SK0 = torch.randn(Mx, QH, generator=g).to(BF).to(dev) if REL else e
                KVW0 = rand_rows(g, 1024, rb, fmt, kvh).to(dev) if local and fmt != I4K else e

                def call(kind, sname, seqs, nw, pdl, rel, pre, pv, grid, glab="eng"):
                    pos, slot, seq = rows_of(seqs)
                    M = pos.numel()
                    q, gg = Q0[:M], G0[:M]
                    rc, sk = (RC0[:M], SK0[:M]) if REL else (e, e)
                    y = torch.full((M, QH * 128), float("nan"), dtype=BF, device=dev)
                    if kind == 0:
                        po = torch.full((MAXCH * M * QH * 128,), float("nan"), device=dev)
                        pml = torch.full((MAXCH * M * QH * 2,), float("nan"), device=dev)
                    else:
                        po = pml = e
                    kvw = KVW0[:M] if kind == 1 and local else e
                    m.run(pol, kind, fmt, nw, pdl, rel, pre, pv, grid, pos, slot, seq, q, gg, rc, sk, rel_t, table, PR,
                          rb, ring, kvw, local, po, pml, y)
                    tag = (f"{('dec', 'prefill')[kind]} {sname} nw {nw}{' pdl' if pdl else ''}{' pre' if pre else ''}"
                           f"{' rel' if rel else ''} grid {glab} pv {pv}")
                    put(f"{lab} {tag}", [po, pml, y] if kind == 0 else y)

                for sname, seqs in DEC.items():
                    M, B = sum(n for _, _, n in seqs), len(seqs)
                    bound = ((G * M + 63) // 64 + B) * kvh * MAXCH

                    def go(nw, pv, pdl=False, pre=False, rel=False, grid=0):  # grid 0: the engines' grid
                        call(0, sname, seqs, nw, pdl, rel, pre, pv, grid or min((1 if nw > 5 else 2) * sms, bound),
                             str(grid) if grid else "eng")
                    for nw in (NWS if sname != "3x1" else NWS[:1]):
                        for order in (0, 64):
                            go(nw, PVB | order)
                    if sname == "3x1":
                        continue
                    n0, nl = NWS[0], NWS[-1]
                    go(n0, 64)  # (no page lookup; Inkling: its L2 prefetch on)
                    for nw in sorted({n0, nl}):
                        go(nw, PVB | 1 | 64, pdl=True, pre=True)
                    go(nl, PVB | 64, pdl=True)
                    for order in (0, 64):
                        go(nl, PVB | order, grid=7)
                        if REL:
                            go(n0, PVB | order, rel=True)
                M, B = sum(n for _, _, n in PF), len(PF)
                grid = ((G * M + 127) // 128 + B) * kvh
                for rel in ((False, True) if REL else (False,)):
                    for pv in (0, 8):
                        call(1, f"{M}", PF, 8, False, rel, False, pv, grid)
                pool = table = ring = e  # (the next shape's caches)
                torch.cuda.empty_cache()

    # ---- dsk ----
    def dsk():
        m = load("dsk")
        I32, BF = torch.int32, torch.bfloat16
        RL = m.rec_len()

        def recs(g, M, V):  # sample_cands' records: distinct ids, larger x first, ties to the lower id (bf16 ties)
            r = torch.zeros(M, RL, 2, dtype=I32)
            for i in range(M):
                ids = torch.randperm(V, generator=g)[:RL - 1]
                x = (torch.randn(RL - 1, generator=g) * 3).bfloat16().float()
                o = sorted(range(RL - 1), key=lambda j: (-float(x[j]), int(ids[j])))
                r[i, :RL - 1, 0] = ids[o].to(I32)
                r[i, :RL - 1, 1] = x[o].view(I32)
            return r.to(dev)

        def lists(g, M, W, V):  # W ranks' first 16: distinct ids across the ranks
            a = torch.zeros(M, W, 16, 2, dtype=I32)
            for i in range(M):
                ids = torch.randperm(V, generator=g)[:16 * W].view(W, 16)
                for w in range(W):
                    x = (torch.randn(16, generator=g) * 3).bfloat16().float().sort(descending=True).values
                    a[i, w, :, 0], a[i, w, :, 1] = ids[w].to(I32), x.view(I32)
            return a.to(dev)

        for pdl in (False, True):
            for M, W in ((16, 1), (48, 2)):
                g = seed(f"dsk cands {M} {W}")
                r, al = recs(g, M, 4096), lists(g, M, W, 4096)
                for muse in (False, True):
                    put(f"dsk cands M {M} W {W} muse {int(muse)} pdl {int(pdl)}", m.cands(r, al, W, muse, pdl))
            for B, block in ((1, 16), (3, 16), (3, 8)):
                g = seed(f"dsk sel {B} {block}")
                V, rank, MR = 4096, 256, B * block
                ids = torch.stack([torch.randperm(V, generator=g)[:16] for _ in range(MR)]).to(I32).to(dev)
                anc = torch.randint(0, V, (B,), generator=g, dtype=I32).to(dev)
                x = (torch.randn(MR, 16, generator=g) * 3).bfloat16().float().to(dev)
                hp = torch.randn(MR, rank, generator=g).to(BF).to(dev)
                pc, sc = (torch.randn(V, rank, generator=g) * 0.3).to(BF).to(dev), (torch.randn(V, rank, generator=g) * 0.3).to(BF).to(dev)
                for muse in (False, True):
                    put(f"dsk selector B {B} block {block} muse {int(muse)} pdl {int(pdl)}",
                        m.selector(ids, anc, x, hp, pc, sc, B, block, muse, pdl))
            # attention: (block, grp, kvh) × (kf8, vf8) × (causal: 0 off, 1 on, 2 row window) × (ring rows, window)
            for block, grp, kvh in ((16, 4, 2), (16, 2, 2), (8, 8, 1)):
                for kf8, vf8 in ((False, False), (True, False)):
                    rb = m.row_bytes(kvh, kf8, vf8)
                    for ring, window in ((2176, 2048), (0, 0)):
                        g = seed(f"dsk attn {block} {grp} {kvh} {int(kf8)} {ring}")
                        pos = [37, 2500, 3100]
                        B, rows = len(pos), (ring or 3200)
                        kb = kvh * 128 * (1 if kf8 else 2)
                        if kf8:  # K e4m3 (no NaN code), V bf16
                            kpart = (torch.randint(0, 256, (B, rows, kb), dtype=torch.uint8, generator=g) & 0xB7)
                        else:
                            kpart = torch.randn(B, rows, kb // 2, generator=g).to(BF).view(torch.uint8)
                        vpart = torch.randn(B, rows, kvh * 128, generator=g).to(BF).view(torch.uint8)
                        cache = torch.cat([kpart, vpart], 2).contiguous().to(dev)
                        seq = torch.tensor([[b, p] for b, p in enumerate(pos)], dtype=I32, device=dev)
                        q = torch.randn(B * block, kvh * grp * 128, generator=g).to(BF).to(dev)
                        hmax = max(pos) + block
                        for causal in (0, 1, 2):
                            if causal == 2 and not window:
                                continue
                            put(f"dsk attn block {block} grp {grp} kvh {kvh} kf8 {int(kf8)} ring {ring} causal {causal} "
                                f"pdl {int(pdl)}", m.attn(q, seq, cache, block, grp, kvh, kf8, vf8, ring, int(causal == 1),
                                                         window, causal == 2, hmax, pdl))
            for H in (3072, 6656):
                g = seed(f"dsk conv {H}")
                M, G = 32, H // 16
                xx, cf = torch.randn(M, H, generator=g).to(BF).to(dev), (torch.randn(M, 4 * G, generator=g) * 0.1).to(BF).to(dev)
                base = (torch.randn(2, 2, H, generator=g) * 0.5 + 0.5).to(BF).to(dev)
                for side in (0, 1):
                    for muse in (False, True):
                        put(f"dsk conv H {H} side {side} muse {int(muse)} pdl {int(pdl)}",
                            m.conv(xx, cf, side, base, 16, 16, muse, pdl))

    t, tf = time.time(), {}
    for fam in ONLY:
        if fam in absent:
            continue
        t1 = time.time()
        {"linear": linear, "gemm": gemm, "idxsel": idxsel, "exl3": exl3, "exl3d": exl3d, "fitqd": fitqd, "ihc": ihc,
         "mhc": mhc, "gqa": gqa, "dsk": dsk}[fam]()
        torch.cuda.synchronize()
        tf[fam] = round(time.time() - t1, 1)
    res["_s"] = round(time.time() - t, 1)
    res["_t"] = tf  # each family's seconds (where a run's time goes)
    with open(a.out, "w") as f:
        json.dump(res, f)


# ---- the run: both builds, both patch states, compared --------------------------------------------------------------
def main():
    base = base_dir(a.base)
    if not os.path.isfile(os.path.join(base, "lib_check.json")):
        raise SystemExit(f"[lib_check] {os.path.relpath(base, TREE)} missing: on the Mac, python3 engine/tests/lib_check.py "
                         f"--prep --base {a.base} in this export (or --agent <name>)")
    info = json.load(open(os.path.join(base, "lib_check.json")))
    sys.path.insert(0, HERE)
    import ext  # noqa: E402
    envk, cache = ext.nm.env("PATCHES"), ext.CACHE
    pdef = open(os.path.join(ENG, "src", "model", "patches.def")).read()
    off = [(int(n), nm) for n, nm, d in re.findall(r"^\s*\w+_PATCH\(\s*(\d+)\s*,\s*(\w+)\s*,\s*(true|false)", pdef, re.M)
           if int(n) < 1000 and d == "true"]
    print(f"[lib_check] base: common {info['rev']} ({info['commit']}) + models/{info['model']} · new: this tree · "
          f"families {', '.join(ONLY)}")
    print(f"[lib_check] patches off: {len(off)} common ({', '.join(f'P{n:03d} {nm}' for n, nm in off)}) + the format "
          f"GEMM's pf_mx2 / pf_fb / pf_fb2 / gluq_dec + the dense EXL3 switches (P1300–P1312)")
    T = time.time()
    STATES, SIDES = ("default", "off"), ("base", "new")
    C = os.path.join(a.cache, "lib_check") if a.cache else ""
    bext = os.path.join(C, "base-ext") if C else os.path.join(cache, "lib_check-" + os.path.basename(base))

    def env(sd, is_off):
        e = dict(os.environ)
        if sd == "base":
            e[ext.nm.env("EXT_CACHE")] = bext
        e.pop(envk, None)
        if is_off:
            e[envk] = ",".join("-" + nm for _, nm in off)
        return e

    def cmd(sd, *extra, only=None):
        return [sys.executable, os.path.abspath(__file__), "--side", sd, "--base", a.base, "--only",
                only or ",".join(ONLY), *extra]

    # ---- the results store (--cache): a side's results are a function of what this key names; the base side is
    # taken from a stored run with its key (the new side is always built and run, and stored for the next base) ----
    keys, hit = {}, {}
    if C:
        import torch  # noqa: E402  (already imported by ext's cpp_extension)
        os.makedirs(os.path.join(C, "results"), exist_ok=True)
        try:
            gpu = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()
        except OSError:
            gpu = ""
        with open(os.path.abspath(__file__), "rb") as f:
            me = hashlib.sha256(f.read()).hexdigest()
        trees = {"base": digest(base), "new": digest(TREE)}
        for st in STATES:
            for sd in SIDES:
                keys[st, sd] = hashlib.sha256(json.dumps(
                    {"tree": trees[sd], "lib_check": me, "only": ONLY, "state": st, "patches": env(sd, st == "off").get(envk),
                     "id": a.cache_id, "gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda},
                    sort_keys=True).encode()).hexdigest()
            for role in SIDES:  # this base's own run before, or the run of the tree it was tagged from
                try:
                    with open(store(C, role, st)) as f:
                        s = json.load(f)
                except (OSError, ValueError):
                    continue
                if s.get("key") == keys[st, "base"] and st not in hit:
                    hit[st] = s
        print(f"[lib_check] cache {C} · base results: " + " · ".join(
            f"{st} {'hit (the ' + hit[st]['role'] + ' run of ' + hit[st]['what'] + ', ' + hit[st]['when'] + ')' if st in hit else 'miss'}"
            for st in STATES) + f" · gpu {gpu or '?'}")

    # ---- builds: one process a family and side, --jobs at once, the long ones first (no GPU work); a side whose runs
    # are all stored is not built ----
    sides = SIDES if a.build or len(hit) < len(STATES) else ("new",)
    tmp = tempfile.mkdtemp(prefix="lib_check-")
    try:
        if C and "base" in sides:  # the base slot: kept objects stand only for this base tree and image
            stamp = os.path.join(bext, "stamp.json")
            want = {"tree": base, "rev": info["rev"], "commit": info["commit"], "id": a.cache_id}
            try:
                with open(stamp) as f:
                    same = json.load(f) == want
            except (OSError, ValueError):
                same = False
            # ninja rebuilds by time: the streamed tree's times are the export's, so they are set here — the same slot:
            # all old (ext.load then touches what differs in content from the last build: its inputs.json); another
            # tree or image: all now (every object again)
            when = OLD_TIME if same else time.time()
            for f in tree_files(base):
                os.utime(f, (when, when))
            print(f"[lib_check] base build slot {bext}: {'the same base tree and image — ext rebuilds what changed' if same else 'new base tree or image — a full build'}")
        t = time.time()
        jobs = [(sd, fam) for fam in sorted(ONLY, key=lambda f: SLOW.index(f) if f in SLOW else len(SLOW)) for sd in sides]
        running, rcs = [], {}
        while jobs or running:
            while jobs and len(running) < max(1, a.jobs):
                sd, fam = jobs.pop(0)
                lf = open(os.path.join(tmp, f"build-{sd}-{fam}.txt"), "w")
                running.append((sd, fam, lf, subprocess.Popen(cmd(sd, "--build", only=fam), env=env(sd, False), stdout=lf,
                                                              stderr=subprocess.STDOUT, text=True)))
            time.sleep(0.5)
            for r in [r for r in running if r[3].poll() is not None]:
                running.remove(r)
                r[2].close()
                rcs[r[0], r[1]] = r[3].returncode
        failed = False
        for sd in sides:  # (the compiler's lines are the logs'; a failed build shows its tail)
            for fam in ONLY:
                with open(os.path.join(tmp, f"build-{sd}-{fam}.txt")) as f:
                    out = f.read().rstrip().splitlines()
                print("\n".join(ln for ln in out if ln.startswith("[lib_check]")) if rcs[sd, fam] == 0 else "\n".join(out[-30:]))
                failed |= rcs[sd, fam] != 0
        if C and "base" in sides and not any(rcs["base", f] for f in ONLY):
            with open(stamp, "w") as f:
                json.dump(want, f)
        print(f"[lib_check] builds {'FAILED' if failed else 'done'} · {', '.join(sides)} · {time.time() - t:.0f} s"
              f"{'' if 'base' in sides else ' · base not built: both runs stored'}")
        if failed or a.build:
            sys.exit(1 if failed else 0)

        # ---- runs: each (side, patch state) its own process, as before — all at once on the GPU (--serial: one
        # after another) ----
        res = {(st, "base"): hit[st]["res"] for st in hit}
        runs = [(st, sd) for st in STATES for sd in SIDES if (st, sd) not in res]
        procs = {}
        for st, sd in runs:
            lf = open(os.path.join(tmp, f"run-{st}-{sd}.txt"), "w")
            procs[st, sd] = (lf, subprocess.Popen(cmd(sd, "--out", os.path.join(tmp, f"{st}-{sd}.json"),
                                                      *(["--off"] if st == "off" else [])), env=env(sd, st == "off"),
                                                  stdout=lf, stderr=subprocess.STDOUT, text=True))
            if a.serial:
                procs[st, sd][1].wait()
        failed = False
        for st in STATES:
            for sd in SIDES:
                if (st, sd) in procs:
                    lf, p = procs[st, sd]
                    p.wait()
                    lf.close()
                    out = os.path.join(tmp, f"{st}-{sd}.json")
                    if p.returncode or not os.path.exists(out):
                        with open(lf.name) as f:
                            print(f"[lib_check] {sd} ({st} patches) FAILED (exit {p.returncode}):\n" +
                                  "\n".join(f.read().strip().splitlines()[-30:]))
                        failed = True
                        continue
                    with open(out) as f:
                        res[st, sd] = json.load(f)
                    if C:  # the next check's base when this tree is tagged (new), or this base's again (base)
                        put_store(C, sd, st, {"key": keys[st, sd], "role": sd, "when": time.strftime("%m-%d %H:%M"),
                                              "what": f"common {info['rev']}" if sd == "base" else "a checked tree",
                                              "res": res[st, sd]})
                    how = f"{res[st, sd]['_s']:.0f} s"
                else:
                    how = f"stored ({hit[st]['role']} run, {hit[st]['when']})"
                r = res[st, sd]
                tf = r.get("_t") or {}
                print(f"[lib_check] {sd} · {st} patches: {sum(1 for k in r if not k.startswith('_'))} cases · {how}"
                      + (" · " + ", ".join(f"{k} {v:.0f}" for k, v in tf.items()) if tf else ""))
        if failed:
            sys.exit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    bad, new = [], set()
    for st in STATES:
        b, n = dict(res[st, "base"]), dict(res[st, "new"])
        for x in (b, n):
            x.pop("_s", None), x.pop("_t", None)
        for fam in ONLY:
            names = sorted(c for c in set(b) | set(n) if c.split(" ")[0] == fam)
            same = [c for c in names if c in b and c in n and b[c] == n[c]]
            diff = [c for c in names if c in b and c in n and b[c] != n[c]]
            gone = [c for c in names if c in b and c not in n]
            nw = [c for c in names if c in n and c not in b]
            new.update(nw)
            print(f"[lib_check] {st:7s} {fam:6s} {len(same):4d} same · {len(diff)} differ · {len(gone)} missing here · "
                  f"{len(nw)} new (no base)")
            bad += [f"DIFF {st}: {c}" for c in diff] + [f"MISSING {st}: {c} (the base has it)" for c in gone]
    for ln in bad:
        print(f"[lib_check]   {ln}")
    groups = sorted({" ".join(c.split(" ")[:2]) for c in new})
    for lab, path, tok in FEATURES:
        p_new, p_base = (os.path.join(r, "engine", "src", path) for r in (TREE, base))
        if os.path.exists(p_new) and tok in open(p_new).read() and not (os.path.exists(p_base) and tok in open(p_base).read()):
            groups.append(lab)
    if groups:
        print(f"[lib_check] new, no base: {'; '.join(groups)}")
    for what, where in ELSEWHERE:
        print(f"[lib_check] not run here: {what} — {where}")
    print(f"[lib_check] {'FAIL' if bad else 'OK'}: {len(bad)} of the base's cases differ or are missing vs common "
          f"{info['rev']} · {time.time() - T:.0f} s")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if a.prep or a.agent:
        prep(a.base)
        if a.agent:
            agent = os.path.join(TREE, "tools", "agent.sh")
            os.execv(agent, [agent, a.agent] + ([] if a.build else ["--gpu"]) +  # a compile needs no GPU lock
                     ["python3", "engine/tests/lib_check.py", "--base", a.base] + (["--only", a.only] if a.only else []) +
                     (["--build"] if a.build else []))
    elif a.side:
        side()
    else:
        main()
