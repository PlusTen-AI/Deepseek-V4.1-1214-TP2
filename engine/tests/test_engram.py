#!/usr/bin/env python3
"""test_engram.py — kernels/engram on the GPU with the checkpoint's own Engram of layer 1 (original shard 47; one GPU,
one run). What lower tests already proved is not repeated: the hash (tests/engram/hashcheck: bitwise vs engram.py on
2.27 M positions), the pack arithmetic on the CPU (tests/engram/packcheck), the store's records (tests/engram/storecheck).
1. rows: the store (world 1) for the hash ids of n positions; a sample against plain reads of the shard
2. pack: GPU == the CPU arithmetic (packcheck.ref: the official dequant → bf16 → act_quant(32, ue8m0)), bitwise, on the
   real rows and on packcheck's edge rows; the world-2 gathered layout == world 1; dead rows q 0 / qs 127
3. wkv: decode kind (each rank's half: views of the full upload and a half-only upload) == the prefill kind's columns,
   bitwise; rows alone == batched (decode), a 512-row chunk == its rows of 2048 (prefill); against fp64 Σ q·w (the
   official order un-permuted): bf16 ulps
4. gate: kv_full == kv_gathered, bitwise; == a torch port of the kernel's order, bitwise; against the official formula
   (model.py Engram.forward, fp32 torch): bf16 ulps; dead rows unchanged; rows alone == batched
5. wait: the flag kernel sees a host store (µs)
6. ms: pack, wkv (decode n 1 / 5 / 24 a half, prefill 8192), gate (1 / 5 / 24 / 8192)
  tools/agent.sh k5 --gpu python3 engine/tests/test_engram.py --ckpt /models/DeepSeekV4.1-Flash-1214/dsv41-orig"""
import argparse
import json
import os
import struct
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "engram"))
import ext  # noqa: E402
import packcheck  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/models/DeepSeekV4.1-Flash-1214/dsv41-orig")
ap.add_argument("--map", default="", help="engram_map.bin (default: tools/engram_map.py into /tmp)")
ap.add_argument("--n", type=int, default=2048)
a = ap.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
E = ext.load("engram", ["src/kernels/engram/engram.cu", "src/kernels/engram/hash.cu", "src/kernels/engram/store.cu",
                       "src/kernels/gemm/gemm.cu", "src/core/weights.cc", "src/model/patches.cc"],
           log="/tmp/build-engram.log")
idx = json.load(open(os.path.join(a.ckpt, "model.safetensors.index.json")))["weight_map"]
S47 = os.path.join(a.ckpt, idx["layers.1.engram.embed.weight"])
S48 = os.path.join(a.ckpt, idx["layers.14.engram.embed.weight"])
fails = []


def say(*x):
    print(*x, flush=True)


def check(ok, what):
    say(("  ok  " if ok else "  FAIL") + " " + what)
    if not ok:
        fails.append(what)


def st(path, name):
    """raw bytes of a tensor (uint8 numpy, its shape) from a safetensors file"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    e = h[name]
    b, z = e["data_offsets"]
    return np.fromfile(path, dtype=np.uint8, count=z - b, offset=8 + n + b), e["shape"]


def ms(f, reps=20):
    for _ in range(3):
        f()
    t = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        f()
        e.record()
        torch.cuda.synchronize()
        t.append(s.elapsed_time(e))
    return sorted(t)[len(t) // 2]


def ulps(x, y):
    xi, yi = x.contiguous().view(torch.int16).int(), y.contiguous().view(torch.int16).int()
    return (xi - yi).abs()


def bf16_ulp(x):
    """one bf16 ulp at |x| (fp64)"""
    return torch.pow(2.0, torch.floor(torch.log2(x.abs().double().clamp_min(1e-30))) - 7)


def within(ours, exact, scale, rel=2.0 ** -16):
    """|ours − exact| ≤ one bf16 ulp of exact + rel · scale (scale: the operands' magnitude — Σ|x·w|, |h| + |g·v| — so a
    result that cancels to near 0 is judged by its inputs, not by its own tiny ulp) → (ok, worst ratio to the bound)"""
    err = (ours.double() - exact.double()).abs()
    bound = bf16_ulp(exact) + rel * scale.double()
    r = (err / bound).max().item()
    return r <= 1.0, r


# ---- 1. rows ----
mp = a.map or "/tmp/engram_map.bin"
if not a.map:
    subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "tools", "engram_map.py"), a.ckpt, mp], check=True)
H = E.map_load(mp)
n = a.n
g = torch.Generator().manual_seed(1214)
tok = torch.randint(0, 128000, (n,), generator=g, dtype=torch.int32)
tok[n // 2:n // 2 + 256] = tok[:256]  # repeated n-grams: rows read twice
ids = E.hash_rows(H, tok, 0, 0)  # [n, 2, 24]
s1 = E.store_open(H, S47, S48, 0, 1, 256, False, 0)
say("store:", E.store_describe(s1))
seg = E.store_rows(s1, 0, ids, 1)  # [n, 24, 264]
with open(S47, "rb") as f:
    hn = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hn))
wb = 8 + hn + hdr["layers.1.engram.embed.weight"]["data_offsets"][0]
sb = 8 + hn + hdr["layers.1.engram.embed.scale"]["data_offsets"][0]
bad = 0
with open(S47, "rb") as f:
    for p in range(0, n, 37):
        for c in range(24):
            r = int(ids[p, 0, c])
            f.seek(wb + r * 256)
            w = f.read(256)
            f.seek(sb + r * 8)
            s = f.read(8)
            bad += bytes(seg[p, c].numpy().tobytes()) != w + s
check(bad == 0, f"1 rows: the store's records == plain reads ({(n + 36) // 37 * 24} sampled)")

# ---- 2. pack ----
rows1 = seg.reshape(-1).to(dev)
q, qs = E.pack(rows1, 1, n, torch.empty(0, dtype=torch.uint8, device=dev))
rq, rs = packcheck.ref(seg.reshape(-1, 264).numpy())
check(np.array_equal(q.cpu().numpy().reshape(-1, 256), rq) and np.array_equal(qs.cpu().numpy().reshape(-1, 8), rs),
      f"2 pack: real rows ({n} × 24) bitwise the official dequant → act_quant")
same = (q.cpu().numpy().reshape(-1, 256) == seg.reshape(-1, 264)[:, :256].numpy()).all(1).mean()
say(f"     (rows whose activation bytes are the table's own: {100 * same:.1f} %)")
er = packcheck.rows(24 * 4096, np.random.default_rng(7))
eq, es = E.pack(torch.from_numpy(er).reshape(-1).to(dev), 1, 4096, torch.empty(0, dtype=torch.uint8, device=dev))
xq, xs = packcheck.ref(er)
check(np.array_equal(eq.cpu().numpy().reshape(-1, 256), xq) and np.array_equal(es.cpu().numpy().reshape(-1, 8), xs),
      "2 pack: edge rows (packcheck.rows: extreme scales, zeros, 448, amax < 1e-4, subnormals) bitwise")
gath = seg.view(n, 3, 2, 4, 264).permute(2, 0, 1, 3, 4).reshape(2, n, 12, 264).contiguous()  # rank r: heads 4r … 4r+3
q2, qs2 = E.pack(gath.reshape(-1).to(dev), 2, n, torch.empty(0, dtype=torch.uint8, device=dev))
check(torch.equal(q2, q) and torch.equal(qs2, qs), "2 pack: world-2 gathered layout == world 1")
live = (torch.rand(n, generator=g) > 0.1).to(torch.uint8)
ql, qsl = E.pack(rows1, 1, n, live.to(dev))
lv = live.bool().to(dev)
check(torch.equal(ql[lv], q[lv]) and torch.equal(qsl[lv], qs[lv]) and not ql[~lv].any() and (qsl[~lv] == 127).all(),
      "2 pack: dead rows q 0, qs 127, live rows unchanged")

# ---- 3. wkv ----
W, _ = st(S47, "layers.1.engram.wkv.weight")
Sc, _ = st(S47, "layers.1.engram.wkv.scale")
QW, _ = st(S47, "layers.1.engram.q_weight")
KW, _ = st(S47, "layers.1.engram.k_weight")
Wt = torch.from_numpy(W.copy()).view(25600, 6144)
St = torch.from_numpy(Sc.copy()).view(800, 192)
qwt = torch.from_numpy(QW.copy()).view(torch.int16).view(4, 5120)
kwt = torch.from_numpy(KW.copy()).view(torch.int16).view(4, 5120)
hf = E.wkv_make(Wt, St, qwt, kwt, True, 0)
h0 = E.wkv_make(Wt, St, qwt, kwt, False, 0)
h1 = E.wkv_make(Wt, St, qwt, kwt, False, 1)
kv = E.wkv_prefill(hf, q, qs)  # [n, 25600] permuted
ok = True
for r, hh in ((0, h0), (1, h1)):
    a1 = E.wkv_decode(hf, r, q[:24], qs[:24])
    a2 = E.wkv_decode(hh, r, q[:24], qs[:24])
    ok &= torch.equal(a1, kv[:24, r * 12800:(r + 1) * 12800]) and torch.equal(a2, a1)
check(ok, "3 wkv: decode halves (views and half-only uploads) == the prefill kind's columns, bitwise")
rows_alone = torch.cat([E.wkv_decode(hf, 0, q[i:i + 1], qs[i:i + 1]) for i in range(24)])
check(torch.equal(rows_alone, E.wkv_decode(hf, 0, q[:24], qs[:24])), "3 wkv: decode rows alone == batched (24)")
check(torch.equal(E.wkv_prefill(hf, q[:512], qs[:512]), kv[:512]), "3 wkv: prefill 512 rows == their rows of 2048")
perm = torch.tensor([(c * 5120 if c < 4 else 20480) + r * 2560 + j for r in range(2) for c in range(5)
                     for j in range(2560)])
kv_off = torch.empty_like(kv)
kv_off[:, perm.to(dev)] = kv  # official order
m = 64
xd = (q[:m].cpu().view(torch.float8_e4m3fn).float().double().view(m, 192, 32) *
      torch.pow(2.0, qs[:m].cpu().double() - 127).unsqueeze(-1)).view(m, 6144)
wd = (Wt.view(torch.float8_e4m3fn).float().double().view(800, 32, 192, 32) *
      torch.pow(2.0, St.double() - 127).view(800, 1, 192, 1)).view(25600, 6144)
xg, wg = xd.to(dev), wd.to(dev)
ref = xg @ wg.T
u = ulps(kv_off[:m], ref.to(torch.bfloat16))
ok, r = within(kv_off[:m], ref, xg.abs() @ wg.abs().T)
say(f"  3 wkv vs fp64 Σ (official order): {100 * (u > 0).float().mean():.3f} % of outputs differ from bf16(exact); "
    f"worst error / (1 ulp + 2^-16 Σ|x·w|) = {r:.2f}")
check(ok, "3 wkv: within one bf16 ulp (+ the fp32 accumulation's 2^-16 Σ|x·w|) of fp64")
del wd, wg, xg

# ---- 4. gate ----
wqk = E.wqk(hf)
h = (torch.randn(n, 4, 5120, generator=g) * 0.7).to(torch.bfloat16).to(dev)
none = torch.empty(0, dtype=torch.uint8, device=dev)
o_full = h.clone()
E.gate(o_full, kv, False, hf, none)
kv_g = kv.view(n, 2, 12800).transpose(0, 1).contiguous()  # [2][n][12800]: the decode form after its all-gather
o_g = h.clone()
E.gate(o_g, kv_g, True, hf, none)
check(torch.equal(o_full, o_g), "4 gate: kv_full == kv_gathered, bitwise")


def gate_port(h, kv, wqk):
    nn_ = h.shape[0]
    kp = kv.view(nn_, 2, 5, 2560).float()
    key = kp[:, :, :4].permute(0, 2, 1, 3).reshape(nn_, 4, 640, 8)
    val = kp[:, :, 4].reshape(nn_, 5120)
    hv = h.float().view(nn_, 4, 640, 8)
    w = wqk.view(4, 640, 8)
    sh = torch.zeros_like(hv[..., 0])  # the kernel's chains start from +0
    sk = torch.zeros_like(sh)
    sd = torch.zeros_like(sh)
    for e in range(8):
        sh = sh + hv[..., e] * hv[..., e]
        sk = sk + key[..., e] * key[..., e]
        sd = sd + (hv[..., e] * w[..., e]) * key[..., e]

    def red(x):
        x = x.view(nn_, 4, 20, 32)
        for k in (16, 8, 4, 2, 1):
            x = x[..., :k] + x[..., k:2 * k]
        x = x[..., 0]
        s = x[..., 0]
        for i in range(1, 20):
            s = s + x[..., i]
        return s

    sh, sk, sd = red(sh), red(sk), red(sd)
    inv = torch.tensor(1.0 / 5120, dtype=torch.float32, device=h.device)
    eps = torch.tensor(1e-20, dtype=torch.float32, device=h.device)

    def rs(x):
        return (1.0 / torch.sqrt((x * inv + eps).double())).float()

    rstd = rs(sh) * rs(sk)
    dot = (sd * rstd) * torch.tensor(5120 ** -0.5, dtype=torch.float32, device=h.device)
    mm = torch.copysign(torch.sqrt(dot.abs().clamp_min(1e-6)), dot)
    gg = 1.0 / (1.0 + torch.exp(-mm))
    return (h.float() + gg.unsqueeze(-1) * val.unsqueeze(1)).to(torch.bfloat16)


check(torch.equal(gate_port(h, kv, wqk), o_full), "4 gate: == the torch port of the kernel's order, bitwise")
key = kv_off[:, :20480].float().view(n, 4, 5120)
val = kv_off[:, 20480:]
qw = qwt.view(torch.bfloat16).float().to(dev)
kw = kwt.view(torch.bfloat16).float().to(dev)
hh = h.float()
rstd = torch.rsqrt(hh.square().mean(-1) + 1e-20) * torch.rsqrt(key.square().mean(-1) + 1e-20)
dot = (hh * (qw * kw) * key).sum(-1) * rstd * 5120 ** -0.5
gt = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
gv = gt.unsqueeze(-1) * val.float().unsqueeze(-2)
off = hh + gv
u = ulps(o_full, off.to(torch.bfloat16))
ok, r = within(o_full, off, hh.abs() + gv.abs())
say(f"  4 gate vs the official formula: {100 * (u > 0).float().mean():.4f} % of outputs differ from its bf16; "
    f"worst error / (1 ulp + 2^-16 (|h| + |g·v|)) = {r:.2f}")
check(ok, "4 gate: within one bf16 ulp (+ 2^-16 of |h| + |g·v|) of the official formula")
o_l = h.clone()
E.gate(o_l, kv, False, hf, live.to(dev))
check(torch.equal(o_l[lv], o_full[lv]) and torch.equal(o_l[~lv], h[~lv]), "4 gate: dead rows unchanged, live as batched")
o_1 = h[:24].clone()
for i in range(24):
    x = o_1[i:i + 1]
    E.gate(x, kv[i:i + 1], False, hf, none)
check(torch.equal(o_1, o_full[:24]), "4 gate: rows alone == batched")

# ---- 5. wait ----
us = [E.wait_check(2000) for _ in range(5)]
say(f"  5 wait: the kernel ends {min(us):.1f}–{max(us):.1f} µs after the host's store")

# ---- 6. ms ----
q8 = q.repeat(4, 1)[:8192].contiguous()
qs8 = qs.repeat(4, 1)[:8192].contiguous()
rows8 = rows1.view(n, -1).repeat(4, 1)[:8192].contiguous().view(-1)
h8 = h.repeat(4, 1, 1)[:8192].contiguous()
kv8 = E.wkv_prefill(hf, q8, qs8)
say("  6 ms (median of 20):")
for k in (1, 5, 24, 8192):
    t_pack = ms(lambda: E.pack(rows8, 1, k, none))
    hk = h8[:k].clone()
    t_gate = ms(lambda: E.gate(hk, kv8[:k], False, hf, none))
    if k < 8192:
        t_w = ms(lambda: E.wkv_decode(hf, 0, q8[:k], qs8[:k]))
        wname = "wkv decode half"
    else:
        t_w = ms(lambda: E.wkv_prefill(hf, q8, qs8))
        wname = "wkv prefill full"
    say(f"     n {k:5d}: pack {t_pack:.3f} · {wname} {t_w:.3f} · gate {t_gate:.3f}")
say("     floors: wkv half 78.6 MB ÷ 237 GB/s = 0.33 ms; prefill 8192 × 6144 × 25600 × 2 = 2.58 TFLOP ÷ 206 T = 12.5 ms")
say("FAILED: " + "; ".join(fails) if fails else "ALL OK")
sys.exit(1 if fails else 0)
