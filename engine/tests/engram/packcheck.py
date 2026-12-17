#!/usr/bin/env python3
"""packcheck.py (CPU: Mac or a node) — pack_math.h (the engram_pack kernel's arithmetic, built as libpackcheck) against
a torch port of the official path: inference/model.py ParallelEngramEmbedding.forward (e4m3 · e8m0 → bfloat16), then
kernel.py act_quant(x, 32, "ue8m0") (amax from 1e-4, scale 2^ceil(log2(amax · fl32(1/448))), q = e4m3(clamp(x / s))).
Rows: random e4m3 bytes under realistic and extreme scales, plus edge blocks (all zero, a 448 maximum, amax < 1e-4,
subnormal products, scale 0 / 1 / 200, single non-zero values).

  python3 packcheck.py <libpackcheck.{so,dylib}> [rows]       → bitwise q and qs, exit 1 on any mismatch"""
import ctypes
import sys

import numpy as np
import torch


def ref(rec):
    w = torch.from_numpy(rec[:, :256].copy()).view(torch.float8_e4m3fn).float()
    s = torch.from_numpy(rec[:, 256:].copy()).view(torch.float8_e8m0fnu).float()
    values = (w.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
    x = values.float().unflatten(-1, (-1, 32))
    amax = x.abs().amax(-1).clamp_min(1e-4)
    t = (amax * (1 / 448)).contiguous().view(torch.int32)
    e = ((t >> 23) & 0xFF) + ((t & 0x7FFFFF) != 0).to(torch.int32)
    div = (e << 23).view(torch.float32)
    q = (x / div.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.flatten(-2).view(torch.uint8).numpy(), e.to(torch.uint8).numpy()


def rows(n, rng):
    rec = rng.integers(0, 256, size=(n, 264), dtype=np.uint8)
    w = rec[:, :256]
    w[(w & 0x7F) == 0x7F] = 0x7E  # no NaN codes in a table
    rec[:, 256:] = rng.integers(100, 135, size=(n, 8), dtype=np.uint8)  # realistic: 2^−27 … 2^7
    k = n // 8
    rec[:k, 256:] = rng.integers(0, 246, size=(k, 8), dtype=np.uint8)  # any scale whose products stay finite
    e = rec[k:2 * k]  # edge blocks
    e[0::7, :32] = 0
    e[1::7, :32] &= 0xB7  # small mantissas
    e[1::7, 31] = 0x7E  # a 448 in the block
    e[2::7, 256] = 1
    e[3::7, 256] = 0
    e[4::7, :32] = 0
    e[4::7, 5] = 0x01  # one subnormal e4m3 value
    e[5::7, 256] = 108  # amax < 1e-4 (2^−19 · ≤ 448)
    e[6::7, 256] = 200
    return rec


def main():
    lib = ctypes.CDLL(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    rng = np.random.default_rng(1214)
    rec = np.ascontiguousarray(rows(n, rng))
    q = np.zeros((n, 256), np.uint8)
    qs = np.zeros((n, 8), np.uint8)
    p = ctypes.POINTER(ctypes.c_uint8)
    lib.pack_rows(rec.ctypes.data_as(p), ctypes.c_int(n), q.ctypes.data_as(p), qs.ctypes.data_as(p))
    rq, rs = ref(rec)
    bq, bs = int((q != rq).sum()), int((qs != rs).sum())
    same = int((q == rec[:, :256]).all(axis=1).sum())
    print(f"{n} rows ({n * 8} k32 blocks): q bytes differing {bq}, scale bytes differing {bs}; "
          f"rows whose q is the table's own bytes {same} ({100 * same / n:.1f} %)")
    if bq or bs:
        i = int(np.argwhere((q != rq).any(1) | (qs != rs).any(1))[0, 0])
        print("first bad row", i, "scales", rec[i, 256:], "ours", qs[i], "ref", rs[i])
        sys.exit(1)


if __name__ == "__main__":
    main()
