#!/usr/bin/env python3
"""mask_cases.py (Mac, the project .venv) — hash cases with dead (image-span) positions from the official
inference/engram.py NgramHashState, for hashcheck: rows of a data file with random spans masked out, each hashed by
the reference in random chunks (start_pos > 0: its cache carries the history across the calls, as prefill / decode).

  python3 mask_cases.py <checkpoint or ref dir> <data.pt> <out.bin> [rows] [seed]

Format "EGM1": int64 rows; per row int32 n, int32 ids [n], uint8 live [n], uint32 hash ids [n][2][24] (the
reference's ids also at dead positions; hashcheck compares the live ones and expects kDead at the others)."""
import importlib.util
import json
import os
import random
import struct
import sys
import types

import numpy as np
import torch


def main():
    ref, data, out = sys.argv[1:4]
    nrows = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    rng = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 1214)
    spec = importlib.util.spec_from_file_location("engram_official", os.path.join(ref, "inference", "engram.py"))
    EG = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(EG)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ref)
    cfg = json.load(open(os.path.join(ref, "inference", "config.json")))
    d = torch.load(data, weights_only=False)
    rows = [torch.as_tensor(r).long() for r in d["rows"]][:nrows]
    maxlen = max(r.numel() for r in rows)
    args = types.SimpleNamespace(engram_layer_ids=tuple(cfg["engram_layer_ids"]),
                                 engram_num_embeddings=tuple(cfg["engram_num_embeddings"]),
                                 engram_max_ngram_size=cfg["engram_max_ngram_size"],
                                 engram_vocab_size=cfg["engram_vocab_size"], engram_n_heads=cfg["engram_n_heads"],
                                 engram_head_dim=cfg["engram_head_dim"], engram_pad_id=cfg["engram_pad_id"],
                                 engram_compressed_vocab_size=cfg["engram_compressed_vocab_size"],
                                 max_batch_size=1, max_seq_len=maxlen)
    layout = EG.EngramLayout.from_args(args)
    hs = EG.NgramHashState(args, layout, tok)
    with open(out, "wb") as f:
        f.write(struct.pack("<4sq", b"EGM1", len(rows)))
        for r in rows:
            n = r.numel()
            live = torch.ones(n, dtype=torch.bool)
            for _ in range(rng.randint(1, 4)):  # image spans anywhere, incl. at 0 and touching each other
                a = rng.randrange(n)
                live[a:a + rng.randint(1, 40)] = False
            hh, p = [], 0
            while p < n:  # random chunks, single positions among them
                c = rng.choice([1, 1, 2, 3, 5, 17, 64, 300, 1000])
                c = min(c, n - p)
                hh.append(hs(r[None, p:p + c], p, live[None, p:p + c])[0])
                p += c
            h = torch.cat(hh).to(torch.int64)
            assert tuple(h.shape) == (n, 2, 24)
            f.write(struct.pack("<i", n))
            f.write(r.numpy().astype(np.int32).tobytes())
            f.write(live.numpy().astype(np.uint8).tobytes())
            f.write(h.numpy().astype(np.uint32).tobytes())
    print(f"{out}: {len(rows)} rows with dead spans, chunked")


if __name__ == "__main__":
    main()
