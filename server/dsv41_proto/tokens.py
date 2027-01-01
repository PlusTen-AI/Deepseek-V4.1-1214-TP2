"""Encoder prompts → token ids as the checkpoint's encoding.py tokenize_prompt does it (MIT, DeepSeek), with the
`tokenizers` library alone: each control span the encoder marked (_Prompt.special_spans) is its added token's id; the
text between two spans is BPE-encoded by tokenizer.json with every added token removed (padding / truncation off), each
gap on its own — so client text can never become a control token, and a written control spelling stays text.

(The common proto/tokens.py SpanTokenizer needs literal added tokens; this tokenizer has 47 marked "normalized", and
the encoder already says which spans are control tokens — the 8 grounding markers inside an assistant's text too.)

A gap's ids are a pure function of its text (this tokenizer, each gap on its own), so gaps of GAP_MIN characters or
more are kept text → ids in a bounded LRU (CACHE_BYTES: the text's and the ids' bytes; per instance, so per tokenizer):
the next turn of a conversation re-tokenizes only its new text (Mia's 0146/0147). The same ids as without it."""
from __future__ import annotations

import json
import os
import sys
import threading
from array import array
from collections import OrderedDict

from tokenizers import Tokenizer


class PromptTokenizer:
    GAP_MIN = 256           # shorter gaps are encoded each time (cheap; keeps the cache to history-sized text)
    CACHE_BYTES = 64 << 20  # the cache's bound (a gap bigger than it is not kept); 0 = no cache

    def __init__(self, model_dir: str, cache_bytes: int | None = None):
        self.cache_bytes = self.CACHE_BYTES if cache_bytes is None else cache_bytes
        self._cache: OrderedDict[str, array] = OrderedDict()
        self._held = 0
        self._lock = threading.Lock()  # (the prep thread and the media threads both encode)
        with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
            config = json.load(f)
        self.added = {t["content"]: t["id"] for t in config.get("added_tokens", [])}
        self.reserved = frozenset(self.added.values())
        config["added_tokens"], config["padding"], config["truncation"] = [], None, None
        self.plain = Tokenizer.from_str(json.dumps(config, ensure_ascii=False))
        self.full = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))  # raw prompts, decoding

    def encode_prompt(self, prompt) -> list[int]:
        """An intact encode_messages result (encoding._Prompt) → ids (tokenize_prompt)."""
        spans = getattr(prompt, "special_spans", None)
        if spans is None:
            raise TypeError("an intact prompt from encode_messages() is needed (its control spans)")
        text = str(prompt)
        runs, cur = [], 0  # str = one BPE gap, int = a control token
        for a, b in spans:
            if a > cur:
                runs.append(text[cur:a])
            tok = text[a:b]
            if tok not in self.added:
                raise ValueError(f"the tokenizer has no control token {tok!r}")
            runs.append(self.added[tok])
            cur = b
        if cur < len(text):
            runs.append(text[cur:])
        got = self._cached([r for r in runs if isinstance(r, str)])
        ids: list[int] = []
        k = 0
        for r in runs:
            if isinstance(r, int):
                ids.append(r)
            else:
                ids.extend(got[k])
                k += 1
        return ids

    @staticmethod
    def _cost(text, a):
        return sys.getsizeof(text) + a.itemsize * len(a) + 128

    def _cached(self, gaps):
        """each gap's ids (in order): the cache's where it has them, the rest through one encode_batch"""
        out, miss = [None] * len(gaps), []
        keep = self.cache_bytes > 0
        with self._lock:
            for i, g in enumerate(gaps):
                a = self._cache.get(g) if keep and len(g) >= self.GAP_MIN else None
                if a is None:
                    miss.append(i)
                else:
                    self._cache.move_to_end(g)
                    out[i] = a.tolist()
        if miss:
            encs = self.plain.encode_batch([gaps[i] for i in miss], add_special_tokens=False)
            for i, e in zip(miss, encs):
                out[i] = e.ids
            if keep:
                with self._lock:
                    for i in miss:
                        g = gaps[i]
                        if len(g) < self.GAP_MIN or g in self._cache:
                            continue
                        a = array("I", out[i])
                        c = self._cost(g, a)
                        if c > self.cache_bytes:
                            continue
                        self._cache[g] = a
                        self._held += c
                        while self._held > self.cache_bytes:
                            t, b = self._cache.popitem(last=False)
                            self._held -= self._cost(t, b)
        return out

    def encode_text(self, text: str) -> list[int]:
        """Plain text, never an added token."""
        return self.plain.encode(text, add_special_tokens=False).ids
