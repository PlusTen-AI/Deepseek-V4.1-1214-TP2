#!/usr/bin/env python3
"""test_fitq_cpu.py — the FITQ 2.0 decode policy (kernels/expert/fitq_codec.h, built from tests/fitq_cpu.cpp with the host
compiler) against independent decoders of the format, on the CPU (no GPU). Two modes:
  --fitq2 <dir with fitq2.py> --rec <rec.json>   real tiles (fq3p5 / fq5 / fq6) against fitq2.py decode_q: every tile's
      q bytes, and every lane's A16 / A8 MMA fragment bytes against the q of the (k, n) places they stand for. rec.json: a
      list of records {key, code, W, at, nbytes} (corner tiles of a pack's packed records), at / nbytes into the rec.bin
      beside it (U32 streams [KT][NT][W] — any tiles: each is decoded alone).
  --fitq <FITQ checkout, v2.0.2>   every code (fq2p5 … fq6) on synthetic linears written by FITQ's own Writer (random
      words are valid tiles: no pad bits in a 16×16 tile of a V = 4 code) and read back by its reader (HxFile):
        q       our q bytes (from the file's streams) == HxFile.qvalues; A16 / A8 lane fragments == those q
        consts  fitq_codec.h's W, centre, A8 wide (q > 127: q ^ 0x80) == the file's words a tile, the reader's centre,
                reader2's q range (and this file's CODES table)
        W~      ((fp32(q) − c) · unit) · s_row (FORMAT.md §1.3, our q and c) == HxFile.rotated (bit)
        W       diag(σ_out) · H128 · W~ · H128 · diag(σ_in) in fp64 (σ from the records' bits by fitq_dense.h's rule,
                LSB first, bit 1 → −1) → fp32 == HxFile.weight (bit, or the count that differs by fp64 order)
        y       our CPU reference of y = x · Wᵀ (fitq_dense.h's math: xr = fp32 H128(x · σ_in) · 2^-3.5 in fwht128's
                order, A16 on xh = fp16(xr) with per-block fp32 chains, A8 the bit contract on xr — q8 / c8 per code)
                vs fp64 x · HxFile.weightᵀ: max |Δ| / max |ref| within the roundings (A16 < 2e-3: xh's fp16; A8 < 3e-2:
                int8 per 128-block); one linear with in 19968 (> 16384: the library's former cap, Muse Glimmer TP1's
                down_proj), one head (rot_out 1) with out 400 (% 128 ≠ 0: Muse Glimmer's vocabulary 202048 unpadded)
        A8 = §4 our A8 operand (a, s) of xr == FITQ's own A8 reference (fitq.convert.a8.quantize_activation_a8,
                block 128, U identity: on the same fp32 x_rot) — bit; FITQ end to end (its own fp32 x_rot, a dense fp32
                matmul — the spec leaves that order open): the count that differs, reported
  --vectors <FITQ checkout>   the format's published conformance vectors (vectors_v2/single + EXPECTED.json): every
      packed record of a code in CODES — W~ = ((fp32(q) − c) · unit) · s_row from our q, and W = diag(σ_out) · H_out ·
      W~ · H_in · diag(σ_in) in fp64 → fp32 (the records' own rotation blocks) — against the expected sha256 of each
  python3 engine/tests/test_fitq_cpu.py --fitq <dir> [--cxx c++]  |  --fitq2 <dir> --rec <rec.json> [--cxx c++]  |
  --vectors <dir> [--cxx c++]
Exit 1 on any difference."""
import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# name → (code value, W, centre, A8 wide: q − 128 and c − 128) — FORMAT.md v2.0 §2 / §2.2
CODES = {"fq2p5": (0x85, 20, 22.5, False), "fq3": (0x86, 24, 19.0, False), "fq3p5": (0x87, 28, 21.0, False),
         "fq4": (0x88, 32, 28.5, False), "fq4p5": (0x89, 36, 28.5, False), "fq5": (0x8A, 40, 114.5, True),
         "fq5p5": (0x8B, 44, 97.5, True), "fq6": (0x8C, 48, 120.0, True),
         "fq2": (0x84, 16, 22.5, False)}  # (fq2 last: the --fitq cases before it keep their random data)
CODE = {k: v[0] for k, v in CODES.items()}
KHAD = np.float32(0.088388347648)  # 2^-3.5 as fmt_exl3.cuh's kHad


def build(cxx="c++"):
    """the CPU decode harness (tests/fitq_cpu.cpp) → its executable's path"""
    d = tempfile.mkdtemp()
    atexit.register(shutil.rmtree, d, True)
    exe = os.path.join(d, "fitq_cpu")
    subprocess.run([cxx, "-std=c++17", "-O2", "-DPLUS_NS=fq", "-I", os.path.join(os.path.dirname(HERE), "src"),
                    os.path.join(HERE, "fitq_cpu.cpp"), "-o", exe], check=True)
    return exe


def codec(exe, code, words):
    """words [n, W] uint32 (n tiles) → [n, 768] uint8: q[256] (p = 16·n + k), A16 lanes [32][2][4], A8 lanes [32][2][4]"""
    n = words.shape[0]
    out = subprocess.run([exe], input=np.array([CODE[code], n], np.int32).tobytes() +
                         np.ascontiguousarray(words, np.uint32).tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(n, 768)


def codec_q(exe, code, st):
    """q [K, N] (row k, column n) of streams st [K/16, N/16, W] as our decode reads them"""
    KT, NT, W = st.shape
    o = codec(exe, code, st.reshape(-1, W))
    return o[:, :256].reshape(KT, NT, 16, 16).transpose(0, 3, 1, 2).reshape(16 * KT, 16 * NT).astype(np.int64)


def consts(exe, code):
    """fitq_codec.h's constants of a code (fitq_cpu with 0 tiles): (W, centre, A8 wide)"""
    o = subprocess.run([exe], input=np.array([CODE[code], 0], np.int32).tobytes(), capture_output=True, check=True).stdout
    return int(np.frombuffer(o, np.int32)[0]), float(np.frombuffer(o, np.float32)[1]), bool(np.frombuffer(o, np.int32)[2])


def tile_check(o, ref):
    """o: codec output [n, 768]; ref [n, 256] q of the same tiles (p = 16·n + k) → (q, A16 lane, A8 lane) differences"""
    n = o.shape[0]
    lane = np.arange(32)
    g, t4 = lane // 4, lane % 4
    q = ref.reshape(n, 16, 16)                                                       # [tile, output n, input k]
    e_q = int((o[:, :256] != ref).sum())
    # A16: lane, block b → bytes at k = 2t4, 2t4 + 1, 2t4 + 8, 2t4 + 9 of column g + 8b
    ks = np.stack([2 * t4, 2 * t4 + 1, 2 * t4 + 8, 2 * t4 + 9], -1)                 # [32, 4]
    a16 = np.stack([q[:, (g + 8 * b)[:, None], ks] for b in range(2)], 2)            # [n, 32, 2, 4]
    e16 = int((o[:, 256:512].reshape(n, 32, 2, 4) != a16).sum())
    # A8: lane, block b → step lane + 32 b = output g + 8 b, inputs 4 t4 … + 3
    k8 = 4 * t4[:, None] + np.arange(4)[None, :]
    a8 = np.stack([q[:, (g + 8 * b)[:, None], k8] for b in range(2)], 2)
    e8 = int((o[:, 512:].reshape(n, 32, 2, 4) != a8).sum())
    return e_q, e16, e8


def rec_mode(a, exe):
    sys.path.insert(0, a.fitq2)
    import fitq2 as F2
    recs = json.load(open(a.rec))
    blob = open(os.path.join(os.path.dirname(a.rec), "rec.bin"), "rb").read()
    bad = 0
    for r in recs:
        W = r["W"]
        words = np.frombuffer(blob[r["at"]:r["at"] + r["nbytes"]], dtype=np.uint32).reshape(-1, W)
        n = words.shape[0]
        o = codec(exe, r["code"], words)
        ref = F2.decode_q(torch.from_numpy(words.astype(np.int64)), r["code"]).numpy()   # [n, 256], p = 16 n + k
        e_q, e16, e8 = tile_check(o, ref)
        ok = e_q == e16 == e8 == 0
        bad += not ok
        print(f"{r['key']:9s} {r['code']:6s} {n:4d} tiles  q {'=' if not e_q else f'{e_q} differ'}  A16 lanes "
              f"{'=' if not e16 else f'{e16} differ'}  A8 lanes {'=' if not e8 else f'{e8} differ'}")
    return bad


# ---- the CPU reference of y = x · Wᵀ (fitq_dense.h) ----------------------------------------------------------------
def fma32(a, b, c):
    """fl32(a·b + c), one rounding (test_fitqd.py's: a·b exact in float64, the sum's error by TwoSum)"""
    a, b, c = np.broadcast_arrays(*(np.asarray(v, np.float32) for v in (a, b, c)))
    p = a.astype(np.float64) * b.astype(np.float64)
    c64 = c.astype(np.float64)
    s = p + c64
    bb = s - p
    e = (p - (s - bb)) + (c64 - bb)
    r = s.astype(np.float32)
    nb = np.nextafter(r, np.where(s > r.astype(np.float64), np.float32(np.inf), np.float32(-np.inf)))
    mid = (r.astype(np.float64) != s) & ((r.astype(np.float64) + nb.astype(np.float64)) * 0.5 == s) & (e != 0)
    if mid.any():
        s = s.copy()
        s[mid] = np.nextafter(s[mid], np.where(e[mid] > 0, np.inf, -np.inf))
    return s.astype(np.float32)


def fwht_f32(z):
    """H128 (unnormalized) along the last axis, float32 per op, butterflies stride 1, 2, … 64 (lo + hi | lo − hi)"""
    m, n = z.shape
    y = z.reshape(m, n // 128, 128).astype(np.float32).copy()
    h = 1
    while h < 128:
        y = y.reshape(m, n // 128, 128 // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :].copy(), y[:, :, :, 1, :].copy()
        y[:, :, :, 0, :], y[:, :, :, 1, :] = (a + c).astype(np.float32), (a - c).astype(np.float32)
        h *= 2
    return y.reshape(m, n)


def x_rot(x, sin):
    """xr [M, K] fp32 = fl(H128(fl(x · σ_in)) · 2^-3.5) — rot128's / rot128f's operations in fwht128's order"""
    return (fwht_f32((x * sin[None, :]).astype(np.float32)) * KHAD).astype(np.float32)


def a8_operand(xr):
    """FORMAT.md §4 on xr [M, K] fp32 (fitq_dense.h's A8, fmt_fitq.cuh quant8): a [M, K/128, 128] int64, s [M, K/128]
    fp32, S [M] fp32 (Σ_b s_b · Σa_b: 32 fma chains, then the xor butterfly)"""
    M, K = xr.shape
    nkb = K // 128
    xb = xr.reshape(M, nkb, 128)
    amax = np.maximum(np.abs(xb).max(-1), np.float32(1e-8)).astype(np.float32)
    inv = (np.float32(127.0) / amax).astype(np.float32)
    ar = np.rint((xb * inv[..., None]).astype(np.float32)).astype(np.int64)
    sr = (amax / np.float32(127.0)).astype(np.float32)
    sa = ar.sum(-1)
    ch = np.zeros((M, 32), np.float32)
    for kb in range(nkb):
        ch[:, kb % 32] = fma32(sr[:, kb], sa[:, kb].astype(np.float32), ch[:, kb % 32])
    for i in range(5):
        ch = (ch + ch[:, np.arange(32) ^ (1 << i)]).astype(np.float32)
    return ar, sr, ch[:, 0]


def ref_y(x, q, c, wide, unit, s_row, sin, sout, a8):
    """x [M, K] fp32 (bf16 values), q [K, N], σ_in [K] / σ_out [N] (None: rot_out 1) as ±1 fp32 → y [M, N] fp32"""
    M, K = x.shape
    N = q.shape[1]
    xr = x_rot(x, sin)
    xh = xr.astype(np.float16).astype(np.float32)
    nkb = K // 128
    if not a8:  # per 128-block a fp32 chain (here: the block's exact sum, rounded once), per K1024 split T, then v
        acc = np.einsum("mbk,bkn->mbn", xh.reshape(M, nkb, 128).astype(np.float64),
                        (q - c).reshape(nkb, 128, N).astype(np.float64)).astype(np.float32)
        v = np.zeros((M, N), np.float32)
        for sp in range((K + 1023) // 1024):
            t = np.zeros((M, N), np.float32)
            for kb in range(8 * sp, min(8 * sp + 8, nkb)):
                t = (t + acc[:, kb]).astype(np.float32)
            v = (v + t).astype(np.float32)
    else:  # the A8 contract (bit): a, s, S of xr; acc exact; fma chains; v = fma(−c8, S, v)
        ar, sr, S = a8_operand(xr)
        q8 = q - 128 if wide else q
        c8 = np.float32(c - 128 if wide else c)
        assert q8.min() >= -128 and q8.max() <= 127
        acc = np.einsum("mbk,bkn->mbn", ar.astype(np.float64),
                        q8.reshape(nkb, 128, N).astype(np.float64)).astype(np.float32)
        v = np.zeros((M, N), np.float32)
        for sp in range((K + 1023) // 1024):
            t = np.zeros((M, N), np.float32)
            for kb in range(8 * sp, min(8 * sp + 8, nkb)):
                t = fma32(acc[:, kb, :], sr[:, kb:kb + 1], t)
            v = (v + t).astype(np.float32)
        if c8 != 0:
            v = fma32(-c8, S[:, None], v)
    z = (v * (s_row * np.float32(unit)).astype(np.float32)[None, :]).astype(np.float32)
    if sout is not None:
        z = ((fwht_f32(z) * KHAD).astype(np.float32) * sout[None, :]).astype(np.float32)
    return z


def bits_pm1(bits, n):
    """a signs record (U32 words) → ±1 fp32 [n]: element i = bit i % 32 of word i / 32, bit 1 → −1 (fitq_signs)"""
    i = np.arange(n)
    return np.where((bits[i >> 5] >> (i & 31).astype(np.uint32)) & 1, np.float32(-1), np.float32(1)).astype(np.float32)


def h128_rows(w):
    """w [m, n] fp64 · blockdiag(H128 / √128) (n a multiple of 128; H symmetric)"""
    i = np.arange(128)
    h = np.where(np.bitwise_count(i[:, None] & i[None, :]) & 1, -1.0, 1.0) / np.sqrt(128.0)
    m, n = w.shape
    return (w.reshape(m, n // 128, 128) @ h).reshape(m, n)


def had_rows(w, b):
    """w [m, n] fp64 · blockdiag(H_b / √b) (n a multiple of b; H symmetric)"""
    i = np.arange(b)
    h = np.where(np.bitwise_count(i[:, None] & i[None, :]) & 1, -1.0, 1.0) / np.sqrt(float(b))
    m, n = w.shape
    return (w.reshape(m, n // b, b) @ h).reshape(m, n)


def vectors_mode(a, exe):
    import hashlib
    d = os.path.join(a.vectors, "vectors_v2", "single")
    man = json.load(open(os.path.join(d, "fitq_manifest.json")))["tensors"]
    exp = json.load(open(os.path.join(a.vectors, "vectors_v2", "EXPECTED.json")))["files"]["single"]["tensors"]
    blob = open(os.path.join(d, "model.safetensors"), "rb").read()
    n = int(np.frombuffer(blob[:8], np.uint64)[0])
    hdr, base = json.loads(blob[8:8 + n]), 8 + n

    def arr(name, dt):
        a0, a1 = hdr[name]["data_offsets"]
        return np.frombuffer(blob[base + a0:base + a1], dt).reshape(hdr[name]["shape"])
    bad, seen = 0, set()
    for name, r in sorted(man.items()):
        if r["kind"] != "packed" or r["code"] not in CODES:
            continue
        seen.add(r["code"])
        code, (N, K), ri, ro = r["code"], r["shape"], r["rot_in"], r["rot_out"]
        W, c, _ = consts(exe, code)
        st = arr(r["parts"]["streams"], "<u4")
        e_c = list(st.shape) != [K // 16, N // 16, W]
        q = codec_q(exe, code, st.reshape(K // 16, N // 16, W)) if not e_c else None
        s_row = arr(r["parts"]["s_row"], "<f4")
        wt = ((q.T.astype(np.float32) - np.float32(c)) * np.float32(r["unit"])).astype(np.float32) * s_row[:, None]
        e_wt = hashlib.sha256(np.ascontiguousarray(wt, "<f4").tobytes()).hexdigest() != exp[name]["rotated_f32_sha256"]
        Wo = wt.astype(np.float64)
        if ri > 1:
            Wo = had_rows(Wo, ri) * bits_pm1(arr(man[r["sign_in"]]["parts"]["bits"], "<u4"), K)[None, :]
        if ro > 1:
            Wo = bits_pm1(arr(r["parts"]["out_signs"], "<u4"), N)[:, None] * had_rows(Wo.T.copy(), ro).T
        e_w = hashlib.sha256(np.ascontiguousarray(Wo.astype(np.float32), "<f4").tobytes()).hexdigest() != \
            exp[name]["orig_f32_sha256"]
        ok = not (e_c or e_wt or e_w)
        bad += not ok
        print(f"{code:6s} {name}  {N}×{K} rot {ri}/{ro}  streams {'=' if not e_c else 'shape differs'}  W~ sha "
              f"{'=' if not e_wt else 'differs'}  W sha {'=' if not e_w else 'differs'}{'' if ok else '  FAIL'}")
    if seen != set(CODES):
        print(f"codes without a vector: {sorted(set(CODES) - seen)}  FAIL")
        bad += 1
    return bad


def fitq_mode(a, exe):
    sys.path.insert(0, a.fitq)
    from fitq.format.codes import CodeChoice
    from fitq.convert.a8 import quantize_activation_a8
    from fitq.format.container import (NAMES_01, PackedTensor, SignVector, Writer, read, rings_to_states,
                                       split_rings_to_states)
    from fitq.format.hadamard import RHT
    from fitq.format.header import rht_from_signs
    sys.path.insert(0, os.path.join(a.fitq, "reader2"))
    import fitq_codec as R2  # (the code table: q ranges)
    snap = "2.0"
    rng = np.random.default_rng(11)
    # (code, K, N, rot_out): every code at rot 128 / 128; the head form (rot_out 1) once (the output transform is code-free)
    # + the head form (rot_out 1) at out 128 and at out 400 (a multiple of 16, not of 128: the library's short last
    # column block), and in 19968 (> 16384)
    cases = [(c, 256, 256, 128) for c in CODES if c != "fq2"] + [("fq5p5", 384, 128, 1), ("fq6", 384, 400, 1),
                                                                   ("fq4", 19968, 256, 128), ("fq2", 256, 256, 128)]
    tmp = tempfile.mkdtemp()
    atexit.register(shutil.rmtree, tmp, True)
    out = os.path.join(tmp, "pack")
    os.makedirs(out)
    open(os.path.join(out, "config.json"), "w").write(json.dumps({"model_type": "llama", "hidden_size": 256}))
    w = Writer(out, os.path.join(tmp, "spool"), names=NAMES_01)
    made = []
    for i, (code, K, N, ro) in enumerate(cases):
        cc = CodeChoice(code, snapshot=snap)
        W = CODES[code][1]
        words = rng.integers(0, 2**32, (N // 16) * (K // 16) * W, dtype=np.uint64).astype(np.uint32)
        arr = words.reshape(-1, W)
        if cc.pm.is_split:
            st = split_rings_to_states(arr, cc.L, cc.pm.kS_c, cc.pm.f_bits, 64, code)
        else:
            st = rings_to_states(torch.from_numpy(arr.astype(np.int64)), cc.L, cc.kS, 64)
        key = f"L{i}.in"
        w.add(SignVector(key=key, neg=torch.from_numpy(rng.integers(0, 2, K).astype(bool)), block=128))
        name = f"model.language_model.layers.{i}.mlp.{code}_{ro}.weight"
        w.add(PackedTensor(name=name, layer=i, shape=(N, K), code=cc.describe(),
                           states=st.reshape(N // 16, K // 16, 64), s_row=torch.from_numpy(
                               (rng.random(N) * 0.02 + 0.005).astype(np.float32)), sign_in=key, rot_in=128,
                           out_neg=torch.from_numpy(rng.integers(0, 2, N).astype(bool)) if ro > 1 else None,
                           rot_out=ro, role="mlp"))
        made.append((code, K, N, ro, name, key))
    w.close({"snapshot": snap, "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128,
             "model": {"model_type": "llama", "config_sha256": "b" * 64}})
    bad = 0
    with read(out) as hx:
        for code, K, N, ro, name, key in made:
            W, c, wide = consts(exe, code)  # fitq_codec.h's Code<>: W, centre, A8 wide
            e = hx.entry(name)
            raw = hx._raw(name, "streams").view("<u4")
            ct = R2.CODE_TYPES_V2[code]
            qmax = ct.sc * {"Q2": 30, "Q3": 45, "Q4": 60}[ct.family] + ct.delta * ((1 << ct.f_bits) - 1)
            e_c = [k for k, ok in (("W", raw.size == (K // 16) * (N // 16) * W), ("centre", c == hx.code_params(e)[4]),
                                   ("wide", wide == (qmax > 127)), ("table", (W, c, wide) == CODES[code][1:])) if not ok]
            st = raw.reshape(K // 16, N // 16, W)  # as stored: input-major
            o = codec(exe, code, st.reshape(-1, W))
            qv = hx.qvalues(name).numpy()                                               # [N, K]
            ref = qv.reshape(N // 16, 16, K // 16, 16).transpose(2, 0, 1, 3).reshape(-1, 256)  # [kt, nt] tiles
            e_q, e16, e8 = tile_check(o, ref)
            q = codec_q(exe, code, st)                                                  # [K, N]
            unit = np.float32(e["unit"])
            s_row = hx._s_row(name).numpy()
            wt = ((q.T.astype(np.float32) - np.float32(c)) * unit).astype(np.float32) * s_row[:, None]
            e_wt = int((wt.astype(np.float32) != hx.rotated(name).numpy()).sum())
            sin = bits_pm1(hx._raw(key, "bits").view("<u4"), K)
            sout = bits_pm1(hx._raw(name, "out_signs").view("<u4"), N) if ro > 1 else None
            Wr = hx.weight(name).numpy()
            Wo = h128_rows(wt.astype(np.float64)) * sin[None, :]
            if ro > 1:
                Wo = sout[:, None] * h128_rows(Wo.T.copy()).T
            e_w = int((Wo.astype(np.float32) != Wr).sum())
            x = torch.randn(8, K, generator=torch.Generator().manual_seed(len(name))).mul(2).bfloat16().float().numpy()
            yt = x.astype(np.float64) @ Wr.astype(np.float64).T
            r16 = float(np.abs(ref_y(x, q, c, wide, unit, s_row, sin, sout, False) - yt).max() / np.abs(yt).max())
            r8 = float(np.abs(ref_y(x, q, c, wide, unit, s_row, sin, sout, True) - yt).max() / np.abs(yt).max())
            # A8 = FORMAT.md §4: our operand of xr vs FITQ's reference on the same xr (U identity), then end to end
            xr = x_rot(x, sin)
            ar, sr, _ = a8_operand(xr)
            fa, fs = quantize_activation_a8(torch.from_numpy(xr), RHT(K, 0, 1), block_size=128)
            fa, fs = fa.numpy().reshape(ar.shape), fs.numpy().reshape(sr.shape)
            e_a8 = int((fa != ar).sum()) + int((fs.view(np.uint32) != sr.view(np.uint32)).sum())
            neg = torch.from_numpy(sin < 0)
            ga, gs = quantize_activation_a8(torch.from_numpy(x), rht_from_signs(K, 128, neg, "cpu"), block_size=128)
            g_a, g_s = int((ga.numpy().reshape(ar.shape) != ar).sum()), int((gs.numpy().reshape(sr.shape) != sr).sum())
            ok = e_q == e16 == e8 == e_wt == e_w == e_a8 == 0 and not e_c and r16 < 2e-3 and r8 < 3e-2
            bad += not ok
            print(f"{code:6s} {K}→{N} rot {ro:3d} q≤{q.max():3d}  W {W} c {c} {'wide ' if wide else ''}"
                  f"{'= FITQ' if not e_c else f'≠ FITQ {e_c}'}  q {'=' if not e_q else f'{e_q} differ'}  lanes A16 "
                  f"{'=' if not e16 else f'{e16} differ'} A8 {'=' if not e8 else f'{e8} differ'}  W~ "
                  f"{'=' if not e_wt else f'{e_wt} differ'}  W {'=' if not e_w else f'{e_w} differ'}  y A16 {r16:.1e} "
                  f"A8 {r8:.1e}  A8 operand {'= FITQ §4' if not e_a8 else f'{e_a8} differ from FITQ §4'} (FITQ end to "
                  f"end: a {g_a}/{ar.size}, s {g_s}/{sr.size} differ){'' if ok else '  FAIL'}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq2")
    ap.add_argument("--rec")
    ap.add_argument("--fitq")
    ap.add_argument("--vectors")
    ap.add_argument("--cxx", default="c++")
    a = ap.parse_args()
    if not a.fitq and not a.vectors and not (a.fitq2 and a.rec):
        ap.error("--fitq <dir>, --vectors <dir>, or --fitq2 <dir> --rec <rec.json>")
    exe = build(a.cxx)
    bad = rec_mode(a, exe) if a.fitq2 else vectors_mode(a, exe) if a.vectors else fitq_mode(a, exe)
    print("PASS" if not bad else f"FAIL ({bad} records)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
