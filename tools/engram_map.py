#!/usr/bin/env python3
"""engram_map.py — the Engram hash constants of a DeepSeek-V4.1 checkpoint as engram_map.bin (the engine's
kernels/engram/hash.cu HashMap::load reads it and recomputes the primes and offsets).

The constants come from the official inference/engram.py itself (the checkpoint folder's own copy, else --engram):
build_compressed_token_map over the checkpoint's tokenizer (`tokenizers` only — the backend tokenizer of
tokenizer.json), compute_hash_multipliers, EngramLayout.from_args (primes, offsets). sympy (engram.py's isprime) is
replaced by a trial-division isprime when it is not installed — the primes are recomputed and checked by the C++ load.

  python3 tools/engram_map.py <checkpoint dir> <out.bin> [--engram path/to/engram.py]

Format: magic "DSV4EGM1"; int64 version 1, n_tokens, vocab, pad, bucket_start, layers 2, max n-gram 4, heads 8;
int64 layer_ids [2], num_embeddings [2], mult [2][4], prime [2][24], offset [2][24]; int32 token_map [n_tokens].
The file's sha256 is printed (the same checkpoint gives the same bytes)."""
import argparse
import hashlib
import importlib.util
import json
import os
import struct
import sys
import types

import numpy as np


def _isprime(n):
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def load_engram(path):
    try:
        import sympy  # noqa: F401
    except ImportError:
        sys.modules["sympy"] = types.SimpleNamespace(isprime=_isprime)
    spec = importlib.util.spec_from_file_location("engram_official", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Tok:
    """What build_compressed_token_map reads of a tokenizer: len() and .backend_tokenizer (tokenizer.json)."""

    def __init__(self, ckpt):
        from tokenizers import Tokenizer
        self.backend_tokenizer = Tokenizer.from_file(os.path.join(ckpt, "tokenizer.json"))
        self.n = self.backend_tokenizer.get_vocab_size(with_added_tokens=True)

    def __len__(self):
        return self.n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--engram", default=None, help="engram.py (default: <ckpt>/inference/engram.py)")
    ap.add_argument("--hf-tokenizer", action="store_true",
                    help="len() and the backend from transformers.AutoTokenizer (as the reference's caller) instead of "
                         "tokenizers alone")
    a = ap.parse_args()
    eg_path = a.engram or os.path.join(a.ckpt, "inference", "engram.py")
    cfg_path = os.path.join(a.ckpt, "inference", "config.json")
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join(os.path.dirname(eg_path), "config.json")
    cfg = json.load(open(cfg_path))
    EG = load_engram(eg_path)
    if a.hf_tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.ckpt)
    else:
        tok = _Tok(a.ckpt)
    token_map, vocab = EG.build_compressed_token_map(tok)
    assert vocab == cfg["engram_compressed_vocab_size"], (vocab, cfg["engram_compressed_vocab_size"])
    args = types.SimpleNamespace(engram_layer_ids=tuple(cfg["engram_layer_ids"]),
                                 engram_num_embeddings=tuple(cfg["engram_num_embeddings"]),
                                 engram_max_ngram_size=cfg["engram_max_ngram_size"],
                                 engram_vocab_size=cfg["engram_vocab_size"], engram_n_heads=cfg["engram_n_heads"],
                                 engram_head_dim=cfg["engram_head_dim"])
    lay = EG.EngramLayout.from_args(args)
    L, N, H = len(lay.layer_ids), lay.max_ngram_size, lay.n_heads
    assert (L, N, H) == (2, 4, 8), (L, N, H)
    mult = EG.compute_hash_multipliers(lay.layer_ids, N, vocab).numpy().astype(np.int64)  # [2, 4]
    primes = np.array([[p for per in layer for p in per] for layer in lay.primes], dtype=np.int64)  # [2, 24]
    offsets = np.array([np.cumsum([0, *row[:-1]]) for row in primes], dtype=np.int64)
    for li in range(L):
        assert int(primes[li].sum()) == lay.num_embeddings[li], (li, int(primes[li].sum()), lay.num_embeddings[li])
    pad = token_map[cfg["engram_pad_id"]]
    hdr = struct.pack("<8s8q", b"DSV4EGM1", 1, len(token_map), vocab, pad, cfg["engram_vocab_size"], L, N, H)
    body = (np.array(lay.layer_ids, np.int64).tobytes() + np.array(lay.num_embeddings, np.int64).tobytes() +
            mult.tobytes() + primes.tobytes() + offsets.tobytes() + np.array(token_map, np.int32).tobytes())
    data = hdr + body
    tmp = a.out + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, a.out)
    print(f"{a.out}: {len(token_map)} tokens → {vocab} compressed ids, pad {pad}, {len(data)} bytes, "
          f"sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
