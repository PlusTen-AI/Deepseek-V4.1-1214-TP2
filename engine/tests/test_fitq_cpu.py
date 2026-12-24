#!/usr/bin/env python3
"""test_fitq_cpu.py — the FITQ 2.0 decode policy (kernels/expert/fitq_codec.h, built from tests/fitq_cpu.cpp with the host
compiler) against an independent decoder of the format (fitq2.py: decode_q, torch), on real tiles: every tile's q bytes,
and every lane's A16 / A8 MMA fragment bytes against the q of the (k, n) places they stand for. No GPU.
  python3 engine/tests/test_fitq_cpu.py --fitq2 <dir with fitq2.py> --rec <rec.json> [--cxx c++]
rec.json: a list of records {key, code, W, at, nbytes} (corner tiles of a pack's packed records), at / nbytes into the
rec.bin beside it (U32 streams [KT][NT][W] — any tiles: each is decoded alone). Exit 1 on any difference."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = {"fq3p5": 0x87, "fq5": 0x8A, "fq6": 0x8C}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq2", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--cxx", default="c++")
    a = ap.parse_args()
    sys.path.insert(0, a.fitq2)
    import fitq2 as F2
    exe = os.path.join(tempfile.mkdtemp(), "fitq_cpu")
    subprocess.run([a.cxx, "-std=c++17", "-O2", "-DPLUS_NS=fq", "-I", os.path.join(os.path.dirname(HERE), "src"),
                    os.path.join(HERE, "fitq_cpu.cpp"), "-o", exe], check=True)
    recs = json.load(open(a.rec))
    blob = open(os.path.join(os.path.dirname(a.rec), "rec.bin"), "rb").read()
    bad = 0
    lane = np.arange(32)
    g, t4 = lane // 4, lane % 4
    for r in recs:
        W = r["W"]
        words = np.frombuffer(blob[r["at"]:r["at"] + r["nbytes"]], dtype=np.uint32).reshape(-1, W)
        n = words.shape[0]
        out = subprocess.run([exe], input=np.array([CODE[r["code"]], n], np.int32).tobytes() + words.tobytes(),
                             capture_output=True, check=True).stdout
        o = np.frombuffer(out, dtype=np.uint8).reshape(n, 768)
        ref = F2.decode_q(torch.from_numpy(words.astype(np.int64)), r["code"]).numpy()   # [n, 256], p = 16 n + k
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
        ok = e_q == e16 == e8 == 0
        bad += not ok
        print(f"{r['key']:9s} {r['code']:6s} {n:4d} tiles  q {'=' if not e_q else f'{e_q} differ'}  A16 lanes "
              f"{'=' if not e16 else f'{e16} differ'}  A8 lanes {'=' if not e8 else f'{e8} differ'}")
    print("PASS" if not bad else f"FAIL ({bad} records)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
