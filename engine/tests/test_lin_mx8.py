#!/usr/bin/env python3
"""test_lin_mx8.py — lin_forward_mx8 (kernels/linear/linear_mx8.cu: Meta muse-inference's MXFP8 prefill GEMM on an NVFP4
Lin in form 2), in any engine's tree (no engine build, no checkpoint: random NVFP4 codes / scales at Muse Glimmer 1.5's
attention projection shapes — q‖k‖v‖gate 8704 / 4352 × 6656, o_proj 6656 × 4096 / 2048, world 1 / 2). References: torch
ports of muse's (ExecuTorch @3c0b0e2a backends/cuda/nvfp4_tensor.py nvfp4_to_mxfp8_weight_reference and
mxfp8_qdq_reference's quantizer; its zero block's exponent −126 as the kernel's _ceil_log2, where frexp gives 0).
  python3 engine/tests/test_lin_mx8.py [--build] [--no-time]
  1. weight conversion (the GEMM's own device functions, tests/bind/linmx8_k.cu) == the reference, bitwise (e4m3 bytes
     and ue8m0 bytes): q‖k‖v‖gate TP2 random codes / scale bytes with planted rows (zero scales in one / both
     16-blocks, subnormal scale bytes, 448, negative scale bytes, −0 codes, ±6 at 448) at a checkpoint-like gs, and
     small Lins at gs 1, 2^-100 and 2^100 (the bounds lin_forward_mx8 takes)
  2. activation quantization == the reference, bitwise: random rows (magnitudes 2^-8 … 2^8) with planted blocks (zero,
     amax ≤ 448 · 2^-126, bf16 subnormals, amax 448 · 2^3 exactly and one bf16 above it, ±inf with finite neighbours)
  3. the GEMM vs fp64 of 1's and 2's dequantized operands, |y − ref| ≤ ulp_bf16(ref) + 2^-20 · Σ|x·w|, on 576 × 6656
     (partial weight and token tiles) at M 300, both tiles forced — and the two tiles' outputs bitwise equal
  4. batch / chunk invariance at the four shapes, bitwise: M 8192 == [0, 2048) + [2048, 4096) + [4096, 8192) as three
     calls == [0, 8191) + row 8191; rows 0 / 777 / 8191 alone, rows [100, 137) (M 37) and [1000, 2000) (M 1000) == the
     same rows of M 8192; M 1000 with each tile forced == automatic
  5. ms (--no-time: none) at M 2048 / 8192 on the four shapes, with the floor FLOPs ÷ 206 TFLOPS (GB10's measured FP8
     mma.sync peak) and the W4A16 path's ms at 8192 as recorded (P004 on; not run here)
--build: compile only."""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--no-time", action="store_true")
a = ap.parse_args()
M8 = ext.load("linmx8", ["src/kernels/linear/linear.cu", "src/kernels/linear/linear_mx8.cu", "tests/bind/linmx8_k.cu",
                         "src/core/weights.cc", "src/model/patches.cc"], log="/tmp/build-linmx8.log")
if a.build:
    print("[mx8] built")
    sys.exit(0)

torch.manual_seed(0)
DEV = "cuda"
FP8_FLOPS = 206e12
SHAPES = [("qkvg TP1", 8704, 6656), ("qkvg TP2", 4352, 6656), ("o TP1", 6656, 4096), ("o TP2", 6656, 2048)]
W4A16_MS = {"qkvg TP1": 10.36, "qkvg TP2": 5.19, "o TP1": 4.94, "o TP2": 2.56}  # M 8192, P004 on (recorded 12-19)
GS = 13296.5  # ≈ 2688 / amax of a checkpoint's attention projection (weight_scale_2 ≈ 7.5e-5)
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                    device=DEV)
ok = True


def say(msg):
    print(f"[mx8] {msg}", flush=True)


def check(cond, msg):
    global ok
    say(("ok   " if cond else "FAIL ") + msg)
    ok = ok and bool(cond)


def pow2(e):  # 2^e for int32 e in [-126, 127], exact
    return ((e + 127) << 23).to(torch.int32).view(torch.float32)


def ceil_log2(r):  # nvfp4_mxfp8.py _ceil_log2 on fp32 r ≥ 0
    bits = r.view(torch.int32)
    ex = (bits >> 23) & 255
    e = ex - 127 + ((bits & 0x7FFFFF) != 0).int()
    return torch.where(ex == 0, -126, e).clamp(-126, 127)


def w_ref(codes, scales, gs):
    """nvfp4_to_mxfp8_weight_reference with global_scale gs (every division tensor / tensor: IEEE, as the kernel's
    div_rn — torch turns a division by a scalar into a reciprocal multiply) → (e4m3 bytes [n, k], ue8m0 [n, k/32])"""
    n, k = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack([codes & 15, codes >> 4], -1).reshape(n, k).long()
    vals = E2M1[nib].reshape(n, k // 16, 16)
    c = scales.view(torch.float8_e4m3fn).float()
    c = c / torch.full_like(c, gs)
    cmax = c.abs().reshape(n, k // 32, 2).amax(2)
    e = ceil_log2((cmax * 6.0) / torch.full_like(cmax, 448.0))
    v = (vals * c[:, :, None]).bfloat16().float()
    v = v.reshape(n, k // 32, 32) * pow2(1 - e)[:, :, None] * 0.5
    w8 = v.clamp(-448, 448).to(torch.float8_e4m3fn)
    return w8.view(torch.uint8).reshape(n, k), (e + 127).to(torch.uint8)


def x_ref(x):
    """mxfp8_qdq_reference's quantizer → (e4m3 bytes [M, k], ue8m0 [M, k/32])"""
    m, k = x.shape
    b = x.float().reshape(m, k // 32, 32)
    amax = torch.where(b.isnan(), 0.0, b.abs()).amax(2)
    e = ceil_log2(amax / torch.full_like(amax, 448.0))
    q = (b / torch.exp2(e.float())[:, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).reshape(m, k), (e + 127).to(torch.uint8)


def deq(q8, e8):  # e4m3 bytes [r, k] · 2^(e8 − 127) per 32 → fp64
    r, k = q8.shape
    v = q8.view(torch.float8_e4m3fn).double().reshape(r, k // 32, 32)
    return (v * torch.exp2(e8.double() - 127)[:, :, None]).reshape(r, k)


def rand_nvfp4(n, k, plant=True):
    """codes [n, k/2], e4m3 scale bytes [n, k/16] (cpu): random, rows 0 … 7 planted"""
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scales = torch.randint(0x08, 0x7F, (n, k // 16), dtype=torch.uint8)
    if plant:
        g = k // 16
        scales[0] = 0                                                      # both 16-blocks zero
        scales[1, 0::2] = 0                                                # one of each pair zero
        scales[2] = torch.randint(1, 8, (g,), dtype=torch.uint8)           # subnormal scale bytes
        scales[3] = 0x7E                                                   # 448
        scales[4] |= 0x80                                                  # negative scale bytes
        codes[5] = 0x88                                                    # −0 codes
        codes[6] = torch.tensor([0x77, 0xF7, 0x7F, 0xFF], dtype=torch.uint8)[torch.randint(0, 4, (k // 2,))]
        scales[6] = 0x7E                                                   # ±6 at 448 (the top of the grid)
        scales[7, 1::2] = torch.randint(1, 8, (g // 2,), dtype=torch.uint8)  # a subnormal beside a normal scale
    return codes, scales


def rand_x(m, k, plant=False):
    x = torch.randn(m, k, device=DEV) * torch.exp2(torch.randint(-8, 9, (m, 1), device=DEV).float())
    x = x.bfloat16()
    if plant:
        x[0, 0:32] = 0                                      # zero block
        x[0, 32:64] = 1e-38                                 # amax ≤ 448 · 2^-126
        x[0, 64:96] = torch.randn(32, device=DEV).bfloat16() * 1e-39  # bf16 subnormals
        x[0, 96:128] = torch.randn(32, device=DEV).clamp(-3, 3).bfloat16()
        x[0, 96] = 3584.0                                   # amax 448 · 2^3 exactly
        x[0, 128:160] = x[0, 96:128]
        x[0, 128] = 3600.0                                  # the next bf16 above it
        x[1, 0:32] = torch.randn(32, device=DEV).bfloat16() * 2.0 ** 100
        x[1, 5] = float("inf")                              # ±inf beside finite values
        x[1, 32:64] = torch.randn(32, device=DEV).bfloat16()
        x[1, 40] = float("-inf")
    return x


def load(codes, scales, gs):
    return M8.load(codes, scales, gs)


def bits_equal(name, got, ref):
    d = (got != ref)
    check(not bool(d.any()), f"{name}: {int(d.sum())} of {got.numel()} bytes differ")
    if bool(d.any()):
        idx = d.nonzero()[:4].tolist()
        say("     first: " + ", ".join(f"{tuple(i)} got {int(got[tuple(i)])} ref {int(ref[tuple(i)])}" for i in idx))


# ---- 1. weight conversion -------------------------------------------------------------------------------------------
codes, scales = rand_nvfp4(4352, 6656)
h = load(codes, scales, GS)
w8, e8 = M8.weights(h)
r8, re8 = w_ref(codes.to(DEV), scales.to(DEV), GS)
bits_equal("1. weights qkvg TP2 gs 13296.5 e4m3", w8, r8)
bits_equal("1. weights qkvg TP2 gs 13296.5 ue8m0", e8, re8)
M8.free_lin(h)
for gs in (1.0, 2.0 ** -100, 2.0 ** 100):
    c2, s2 = rand_nvfp4(128, 1024)
    h = load(c2, s2, gs)
    w8, e8 = M8.weights(h)
    r8, re8 = w_ref(c2.to(DEV), s2.to(DEV), gs)
    bits_equal(f"1. weights 128 × 1024 gs {gs:g} e4m3", w8, r8)
    bits_equal(f"1. weights 128 × 1024 gs {gs:g} ue8m0", e8, re8)
    M8.free_lin(h)

# ---- 2. activation quantization -------------------------------------------------------------------------------------
x = rand_x(1000, 6656, plant=True)
q8, qe8 = M8.act(x)
rq8, rqe8 = x_ref(x)
bits_equal("2. activation 1000 × 6656 e4m3", q8, rq8)
bits_equal("2. activation 1000 × 6656 ue8m0", qe8, rqe8)

# ---- 3. the GEMM vs fp64 --------------------------------------------------------------------------------------------
codes, scales = rand_nvfp4(576, 6656)
h = load(codes, scales, GS)
x = rand_x(300, 6656)
w8, e8 = M8.weights(h)
q8, qe8 = M8.act(x)
W, X = deq(w8, e8), deq(q8, qe8)
ref, A = X @ W.T, X.abs() @ W.abs().T
tol = A * 2.0 ** -20 + torch.exp2(torch.floor(torch.log2(ref.abs().clamp(min=2.0 ** -126))) - 7)
ys = []
for f in (0, 1):
    M8.force(f)
    y = M8.run(h, x, 300)
    ys.append(y)
    err = ((y.double() - ref).abs() / tol).max().item()
    check(err <= 1.0, f"3. 576 × 6656 M 300 tile {f}: max |y − ref| / bound {err:.3f}")
M8.force(-1)
check(torch.equal(ys[0], ys[1]), "3. tiles 0 and 1 bitwise equal")
M8.free_lin(h)

# ---- 4. batch / chunk invariance ------------------------------------------------------------------------------------
lins = {}
for name, n, k in SHAPES:
    codes, scales = rand_nvfp4(n, k)
    h = load(codes, scales, GS)
    lins[name] = (h, k)
    x = rand_x(8192, k)
    Y = M8.run(h, x, 8192)
    same = torch.equal(torch.cat([M8.run(h, x[0:2048], 2048), M8.run(h, x[2048:4096], 2048),
                                  M8.run(h, x[4096:8192], 4096)]), Y)
    same &= torch.equal(torch.cat([M8.run(h, x[0:8191], 8191), M8.run(h, x[8191:8192], 1)]), Y)
    for r in (0, 777, 8191):
        same &= torch.equal(M8.run(h, x[r:r + 1], 1)[0], Y[r])
    same &= torch.equal(M8.run(h, x[100:137], 37), Y[100:137])
    Y1k = M8.run(h, x[1000:2000], 1000)
    same &= torch.equal(Y1k, Y[1000:2000])
    for f in (0, 1):
        M8.force(f)
        same &= torch.equal(M8.run(h, x[1000:2000], 1000), Y1k)
    M8.force(-1)
    check(same, f"4. {name}: chunks, rows alone, M 37 / 1000 and both tiles == M 8192, bitwise")

# ---- 5. ms ----------------------------------------------------------------------------------------------------------
if not a.no_time:
    for name, n, k in SHAPES:
        h, _ = lins[name]
        x = rand_x(8192, k)
        for M in (2048, 8192):
            ms = M8.bench(h, x, M, 20 if M == 2048 else 10)
            fl = 2.0 * M * n * k
            w4 = f" · W4A16 {W4A16_MS[name]:.2f} ms (recorded)" if M == 8192 else ""
            say(f"5. {name} M {M}: {ms:.3f} ms · {fl / ms / 1e9:.1f} TFLOPS · floor {fl / FP8_FLOPS * 1e3:.3f} ms "
                f"({ms / (fl / FP8_FLOPS * 1e3):.2f}×){w4}")
for h, _ in lins.values():
    M8.free_lin(h)
say("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
