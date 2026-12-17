"""Encoder prompts → token ids as the checkpoint's encoding.py tokenize_prompt does it (MIT, DeepSeek), with the
`tokenizers` library alone: each control span the encoder marked (_Prompt.special_spans) is its added token's id; the
text between two spans is BPE-encoded by tokenizer.json with every added token removed (padding / truncation off), each
gap on its own — so client text can never become a control token, and a written control spelling stays text.

(The common proto/tokens.py SpanTokenizer needs literal added tokens; this tokenizer has 47 marked "normalized", and
the encoder already says which spans are control tokens — the 8 grounding markers inside an assistant's text too.)"""
from __future__ import annotations

import json
import os

from tokenizers import Tokenizer


class PromptTokenizer:
    def __init__(self, model_dir: str):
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
        gaps = [r for r in runs if isinstance(r, str)]
        enc = iter(self.plain.encode_batch(gaps, add_special_tokens=False) if gaps else ())
        ids: list[int] = []
        for r in runs:
            if isinstance(r, int):
                ids.append(r)
            else:
                ids.extend(next(enc).ids)
        return ids

    def encode_text(self, text: str) -> list[int]:
        """Plain text, never an added token."""
        return self.plain.encode(text, add_special_tokens=False).ids
