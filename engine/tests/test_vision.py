#!/usr/bin/env python3
"""test_vision.py — the vision tower (engine/src/model/vision.{h,cc}, kernels/vision: tower.cu and the common vit.cu)
on one GPU, against the model maker's own modules (tools/ref/dsv41_vision_ref.py Official: inference/vision.py ViT +
Aligner, image_processor.py, model.py's span layout).

  python3 engine/tests/test_vision.py build                    compile the binding only
  python3 engine/tests/test_vision.py check --model <vision weights> --ref <reference code>   one run of what decides:
      inputs  a synthetic 800 × 600 picture (43 × 58 patches: the aligner pads both ways) through server/media.py
      stages  embed, block0 … block31, norm, aligner, span — two rules, kept apart:
              kernels  every stage on the engine's own input (its previous tap; R.Official.local): the engine's rms
                       error against the official op in fp32 (weights upcast) ≤ 1.25 × the official op's in bf16 as
                       served, on that same input; span bitwise the official placement of the engine's aligner rows
              end      the whole forward's end output (span): the engine's rms error against the fp32 forward ≤ 1.25 ×
                       the official bf16 forward's as written (its 3D SDPA call: MATH); the same call on PyTorch's
                       fused kernel and the MATH kernel's precision switch print as diagnostics, not in the bar
              the carried errors per stage (engine / served, whole forward) print as a diagnostic only: their ratio
              moves with the rows' weighting (block31 0.84 → norm 1.38 on the first GPU run, the norm kernel bit-true
              on its input: the norm turns a sum weighted by each row's size into one row by row), so it proves no
              stage;
              the span's delimiter rows bitwise the stored vectors; a second encode bitwise the first (determinism: the
              replicated tower gives every rank the same rows); the staging copy and the put_rows hook bitwise
      ms      the 800 × 600 picture and a 2880 × 2880 one (93 × 93 patches, 994 span rows: near the largest grid) —
              5 back-to-back encodes each (events), against the FLOP floor at 90 TFLOPS bf16
  <vision weights>: a .safetensors with vision.*, aligner.*, image_* (or a checkpoint folder with its index); the
  table: <work>/dev/vision/table.tsv (written here from the file headers, every tensor `rep`).
  <reference code>: the checkpoint's inference/ and encoding/ (HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa)."""
import argparse
import json
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "ref"))
WD = "/work/dev/vision" if os.path.isdir("/work") else "/tmp"
SRC = ["src/model/vision.cc", "src/kernels/vision/tower.cu", "src/kernels/vision/vit.cu",
       "src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"]
BF = torch.bfloat16


def mod():
    os.makedirs(WD, exist_ok=True)
    log = f"{WD}/vision-build.log"
    try:
        return ext.load("vision_test", SRC, log=log, ldflags=["-lcuda"])
    except Exception as x:  # noqa: BLE001
        print(f"[vision] build FAILED: {str(x).splitlines()[-1] if str(x) else x} · log {log}")
        sys.exit(1)


def table(model):
    """a tensor table of the vision tensors (every one `rep`) → (model dir, table path)"""
    files = [model] if os.path.isfile(model) else None
    d = os.path.dirname(model) if files else model
    if files is None:
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        files = sorted({os.path.join(d, f) for k, f in idx.items() if k.startswith(("vision.", "aligner.", "image_"))})
    os.makedirs(WD, exist_ok=True)
    path = f"{WD}/table.tsv"
    cols = "name file offset nbytes dtype shape layer block part tp lin".split()
    with open(path, "w") as fo:
        fo.write("\t".join(cols) + "\n")
        for f in files:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            for k, v in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
                if k == "__metadata__" or not k.startswith(("vision.", "aligner.", "image_")):
                    continue
                a, b = v["data_offsets"]
                row = dict(name=k, file=os.path.relpath(f, d), offset=8 + n + a, nbytes=b - a, dtype=v["dtype"],
                           shape="x".join(map(str, v["shape"])) or "-", layer=-1, block="vision", part="-", tp="rep",
                           lin="-")
                fo.write("\t".join(str(row[c]) for c in cols) + "\n")
    return d, path


def flop_floor_ms(nvh, nvw):
    P = nvh * nvw
    L = -(-nvh // 3) * -(-nvw // 3)
    lin = 2 * P * 640 * 1024 + 32 * 2 * P * (1088 * 3072 + 1088 * 1024 + 1024 * 5632 + 2816 * 1024)
    att = 32 * 16 * 4 * P * P * 64
    ali = 2 * L * (9280 * 5120 + 5184 * 5120)
    return (lin + att + ali) / 90e12 * 1e3


def check(a):
    import dsv41_vision_ref as R
    R.use_ref(a.ref)
    import media
    m = mod()
    d, tbl = table(a.model)
    gib = m.init(d, tbl, 8192)
    print(f"[vision] tower on GPU · {gib:.2f} GiB (weights + buffers of its own)")
    cfg = media.Cfg.load(os.path.join(a.ref, "inference"))
    it = media.image(R.synthetic(800, 600), cfg)
    nvh, nvw, nlh, nlw = it.grid
    img = it.pixels().contiguous()
    out = m.encode(img, True)
    taps = dict(m.taps())
    print(f"[vision] 800x600 → {nvh}x{nvw} patches → {nlh}x{nlw} cells · {out.shape[0]} span rows")

    import image_processor as ip
    patches, *_ = ip.load_image({"data": R.synthetic(800, 600)}, R.args_of(a.ref))
    sd = R.load_vision_state(a.model)
    args = R.args_of(a.ref)
    o16, o32 = R.Official(args, sd, "cuda", BF), R.Official(args, sd, "cuda", torch.float32)
    del sd
    names = ["embed"] + [f"block{i}" for i in range(32)] + ["norm", "aligner", "span"]
    key = ("embed", "block0", "block15", "block31", "norm", "aligner", "span")
    # 1. kernels: every stage on the engine's own input
    rows = R.stage_gate(taps, o16.local(patches, taps, nvh, nvw), o32.local(patches, taps, nvh, nvw), names)
    ok = all(r[4] for r in rows)
    worst = (0.0, "")
    for k, er, sr, bit, good in rows:
        if er is None:
            print(f"[vision] kernel {k:8s} the official placement of the engine's aligner rows: bitwise {bit * 100:5.1f} % "
                  f"· {'ok' if good else 'FAIL'}")
            continue
        worst = max(worst, (er / max(sr, 1e-30), k))
        if k in key or not good:
            print(f"[vision] kernel {k:8s} on the engine's input, rms rel vs fp32 op: engine {er:.2e} · served {sr:.2e} "
                  f"(× {er / max(sr, 1e-30):.2f}) · bitwise vs served {bit * 100:5.1f} % · {'ok' if good else 'FAIL'}")
    print(f"[vision] kernels: worst engine / served {worst[0]:.2f} ({worst[1]}) · {'OK' if ok else 'FAIL'} "
          f"(≤ {R.BF16_MARGIN})")
    # 2. the whole forward: the served forms and the truth
    print(f"[vision] served forms: {R.math_sdp_note()}")
    ref32 = o32.run(patches, nvh, nvw)
    del o32
    vmax, hooks = [], []  # P902: V's range on this image (fp16 holds |v| < 65,520 exactly above its subnormals)
    for blk in o16.vit.blocks:
        hooks.append(blk.attn.wqkv.register_forward_hook(
            lambda m, i, out: vmax.append(float(out.chunk(3, dim=-1)[2].abs().float().max()))))
    ref16 = {"as written": o16.run(patches, nvh, nvw)}
    for hk in hooks:
        hk.remove()
    print(f"[vision] V range (official bf16, {len(vmax)} blocks): max |v| {max(vmax) if vmax else float('nan'):.1f} "
          f"(block {vmax.index(max(vmax)) if vmax else -1}) · fp16 limit 65,504 · {'fits' if vmax and max(vmax) < 65504 else 'DOES NOT FIT'}")
    try:
        f16 = o16.run(patches, nvh, nvw, attn="fused")
        ref16[f"fused ({R.FUSED_USED[('cuda', BF)]})"] = f16
    except RuntimeError as x:
        print(f"[vision] served fused SDPA (diagnostic): {x}")
    for k in key:  # the carried errors: a diagnostic, no pass / fail
        er = R.rel(taps[k], ref32[k])[1]
        bit = float((taps[k].view(torch.int16) == ref16["as written"][k].to(BF).view(torch.int16)).float().mean())
        print(f"[vision] carried  {k:8s} rms rel vs fp32: engine {er:.2e} · " +
              " · ".join(f"served {n} {R.rel(t[k], ref32[k])[1]:.2e}" for n, t in ref16.items()) +
              f" · bitwise vs served as written {bit * 100:5.1f} %")
    er, sr, bar, good = R.end_gate(taps["span"], ref32["span"], ref16["as written"]["span"])
    ok &= good
    print(f"[vision] end (span) rms rel vs fp32: engine {er:.2e} · served as written {sr:.2e} (× {er / max(sr, 1e-30):.2f})"
          f" · {'OK' if good else 'FAIL'} (≤ {bar:.2e} = {R.BF16_MARGIN} × served as written; fused: diagnostic above)")
    del o16, ref16, ref32
    # delimiters, determinism, staging, the hook
    R_ = out.shape[0]
    st = {"image_start": [0], "image_end": [R_ - 1], "image_newline": [1 + i * (nlw + 1) + nlw for i in range(nlh)]}
    sd2 = R.load_vision_state(a.model)
    dl = all(torch.equal(out[r].cpu().view(torch.int16), sd2[k].view(torch.int16)) for k, rs in st.items() for r in rs)
    again = m.encode(img, False)
    det = torch.equal(again.view(torch.int16), out.view(torch.int16))
    sg = m.stage(5, 100, 7, 107)
    stg = torch.equal(sg[7:107].view(torch.int16), out[5:105].view(torch.int16))
    e = torch.randn(300, 5120, device="cuda").to(BF)
    rows = torch.tensor([3, 50, 299], dtype=torch.int32, device="cuda")
    src = out[:3].contiguous()
    e1 = e.clone()
    m.put_rows(e1, rows, src, False)
    e2 = e.clone()
    m.put_rows(e2, rows, src, True)
    keep = torch.ones(300, dtype=torch.bool, device="cuda")
    keep[rows.long()] = False
    hook = (torch.equal(e1[rows.long()].view(torch.int16), src.view(torch.int16)) and
            bool((e2[rows.long()] == 0).all()) and torch.equal(e1[keep], e[keep]) and torch.equal(e2[keep], e[keep]))
    ok &= dl and det and stg and hook
    print(f"[vision] delimiters bitwise {dl} · second encode bitwise {det} · staging {stg} · put_rows {hook}")
    # ms
    for name, data in (("800x600", R.synthetic(800, 600)), ("2880x2880", R.synthetic(2880, 2880, seed=7))):
        it = media.image(data, cfg)
        ms = m.time_encode(it.pixels().contiguous(), 5)
        print(f"[vision] ms {name} ({it.grid[0]}x{it.grid[1]} patches, {it.tokens} span rows): {ms:.1f} ms an encode "
              f"(warm, 5) · FLOP floor {flop_floor_ms(it.grid[0], it.grid[1]):.1f} ms")
    m.close()
    print(f"[vision] {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "check"])
    ap.add_argument("--model", default="/models/vision/vision.safetensors")
    ap.add_argument("--ref", default="/work/ref/dsv41-1214")
    a = ap.parse_args()
    if a.what == "build":
        mod()
        print("[vision] built")
        sys.exit(0)
    sys.exit(0 if check(a) else 1)
