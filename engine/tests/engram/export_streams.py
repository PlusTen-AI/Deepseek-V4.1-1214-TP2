#!/usr/bin/env python3
"""export_streams.py (Mac, the project .venv) — token rows and their official Engram hash ids as one binary stream
file for the host tools (hashcheck: the C++ hash against these ids; cachesim: the row cache's hit rates).

Inputs: a data file of the KL / calibration tools ({"rows": [n] int64 …} with "hashes" [n, 2, 24] beside them, or a
<stem>-hashes.pt next to it whose data_sha256 matches — the conversion's hashes.py: the checkpoint's
inference/engram.py NgramHashState over each row from position 0, the 1214 tokenizer).

  python3 export_streams.py <out.bin> <data.pt[:hashes.pt]> …

Format "EGS2": int64 rows; per row int32 n, int32 n_prompt (the prompt's positions; the rest the model's reply),
int32 ids [n], uint32 hash ids [n][2][24]."""
import hashlib
import struct
import sys

import numpy as np
import torch


def rows_of(spec):
    data, _, hpath = spec.partition(":")
    d = torch.load(data, weights_only=False)
    rows = [torch.as_tensor(r).long() for r in d["rows"]]
    if hpath:
        h = torch.load(hpath, weights_only=False)
        sha = hashlib.sha256(torch.cat(rows).numpy().astype("<i8").tobytes()).hexdigest()
        assert h["data_sha256"] == sha, (hpath, h["data_sha256"][:16], sha[:16])
        hashes = h["hashes"]
    else:
        hashes = d["hashes"]
    assert len(hashes) == len(rows)
    n_prompt = d.get("n_prompt") or [r.numel() for r in rows]
    for r, hh, npr in zip(rows, hashes, n_prompt):
        assert tuple(hh.shape) == (r.numel(), 2, 24), (tuple(hh.shape), r.numel())
        yield r.numpy().astype(np.int32), hh.numpy().astype(np.uint32), int(npr)


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    n_rows, n_tok = 0, 0
    with open(out, "wb") as f:
        f.write(struct.pack("<4sq", b"EGS2", 0))
        for spec in specs:
            for ids, hh, npr in rows_of(spec):
                f.write(struct.pack("<ii", ids.size, npr))
                f.write(ids.tobytes())
                f.write(hh.tobytes())
                n_rows += 1
                n_tok += ids.size
        f.seek(4)
        f.write(struct.pack("<q", n_rows))
    print(f"{out}: {n_rows} rows, {n_tok} tokens")


if __name__ == "__main__":
    main()
