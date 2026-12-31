"""Rendered spans → token ids with the `tokenizers` library alone. In template spans every added token's text is that
token (as Hugging Face matches added tokens); client spans are never matched. The text between two such tokens — template
and client pieces joined — is one run, BPE-encoded by tokenizer.json with its added tokens removed: the same split
Hugging Face makes, so a prompt without special-looking client text gets exactly the plain tokenizer's ids.

Long runs (encode_runs): a run longer than 2 × SPLIT_CHARS characters is cut into pieces of about SPLIT_CHARS, all
encoded in one encode_batch (the library's worker threads: a 128K-token prompt's BPE no longer runs on one core) and
joined — the same ids as the whole run, by construction: a cut is made only before a space between two ASCII letters,
and only for a tokenizer (split_ok) whose ids are its pre-tokens' ids concatenated (BPE without dropout, no added
tokens, no normalizer) and whose pre-tokenizer is a sequence of the reviewed Split regexes below, Digits and ByteLevel
(no prefix space). In each of those regexes no alternative takes the space after a letter, nothing looks behind or
anchors, and a look-ahead only reads inside a digit or whitespace run — so a letter run ends at the cut both in the
whole run and in the left piece, and the right piece's scan starts there as the whole run's does. Another tokenizer
(a new pattern, a normalizer, Metaspace, added tokens) encodes every run whole, as before."""
from __future__ import annotations

import json
import os
import re

from tokenizers import Tokenizer

SPLIT_CHARS = 32768  # a run longer than twice this is encoded in pieces of about this many characters
_CUT = re.compile(r"[A-Za-z] [A-Za-z]")  # a cut goes before the space (ASCII letters: a letter in every Unicode table)
# the Split regexes reviewed for cutting (each an isolating split, not inverted): tekken v15 (Mistral 5 Flash / Nano),
# o200k-style (Muse Glimmer 1.5), DeepSeek-V4.1 / Hy4.1's three, the cl100k-style GLM one
SPLIT_PATTERNS = frozenset((
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}"
    r"\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}"
    r"\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}"
    "\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|"
    r"\s+(?!\S)|\s+",
))


def split_ok(cfg) -> bool:
    """whether a tokenizer (its tokenizer.json as a dict) encodes a run cut as encode_runs cuts it to the whole run's ids"""
    m, nz, pre = cfg.get("model") or {}, cfg.get("normalizer"), cfg.get("pre_tokenizer")
    if m.get("type") != "BPE" or m.get("dropout") is not None or cfg.get("added_tokens"):
        return False
    if nz is not None and not (nz.get("type") == "Sequence" and not nz.get("normalizers")):
        return False
    if not pre:
        return False
    for p in (pre.get("pretokenizers") or []) if pre.get("type") == "Sequence" else [pre]:
        t = p.get("type")
        if t == "Split":
            if p.get("behavior") != "Isolated" or p.get("invert") or \
                    (p.get("pattern") or {}).get("Regex") not in SPLIT_PATTERNS:
                return False
        elif t == "ByteLevel":
            if p.get("add_prefix_space"):
                return False
        elif t != "Digits":
            return False
    return True


def split_ok_tok(tok) -> bool:
    """split_ok of a built Tokenizer (its JSON read once: call at start)"""
    return split_ok(json.loads(tok.to_str()))


def _cut(text, n=SPLIT_CHARS):
    """text → pieces of about n characters, cut only before a space between two ASCII letters"""
    if len(text) <= 2 * n:
        return [text]
    out, at = [], 0
    while len(text) - at > 2 * n:
        m = _CUT.search(text, at + n)
        if m is None:
            break
        out.append(text[at:m.start() + 1])
        at = m.start() + 1
    out.append(text[at:])
    return out


def encode_runs(tok, texts, ok) -> list[list[int]]:
    """each text's ids (tok without its special tokens) — the long ones in pieces, in parallel, when ok (split_ok)"""
    if not texts:
        return []
    if not ok or all(len(t) <= 2 * SPLIT_CHARS for t in texts):
        return [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
    pieces = [_cut(t) for t in texts]
    it = iter(tok.encode_batch([p for ps in pieces for p in ps], add_special_tokens=False))
    out = []
    for ps in pieces:
        ids = next(it).ids
        for _ in ps[1:]:
            ids.extend(next(it).ids)
        out.append(ids)
    return out


class SpanTokenizer:
    def __init__(self, model_dir: str):
        with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
            config = json.load(f)
        added = config.get("added_tokens", [])
        if any(t.get(k) for t in added for k in ("single_word", "lstrip", "rstrip", "normalized")):
            raise ValueError("span encoding needs literal added tokens (no lstrip / rstrip / single_word / normalized)")
        self.added = {t["content"]: t["id"] for t in added}
        self.special = frozenset(t["id"] for t in added if t.get("special"))
        self.reserved = frozenset(self.added.values())
        self.pattern = re.compile("|".join(re.escape(s) for s in sorted(self.added, key=len, reverse=True)))
        config["added_tokens"], config["padding"], config["truncation"] = [], None, None
        self.ordinary = Tokenizer.from_str(json.dumps(config))
        self.split = split_ok(config)  # long runs in pieces (encode_runs)
        self.full = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))  # raw prompts, decoding

    def encode_spans(self, spans) -> list[int]:
        runs: list = []  # str = one BPE run, int = an added token
        buf: list[str] = []

        def flush():
            if buf:
                runs.append("".join(buf))
                buf.clear()

        for client, text in spans:
            if not client:
                at = 0
                for m in self.pattern.finditer(text):
                    if m.start() > at:
                        buf.append(text[at:m.start()])
                    flush()
                    runs.append(self.added[m.group()])
                    at = m.end()
                text = text[at:]
            if text:
                buf.append(text)
        flush()
        texts = [r for r in runs if isinstance(r, str)]
        enc = iter(encode_runs(self.ordinary, texts, self.split))
        ids: list[int] = []
        for r in runs:
            if isinstance(r, int):
                ids.append(r)
                continue
            run = next(enc)
            if not self.reserved.isdisjoint(run):
                raise ValueError("an ordinary BPE run produced an added-token id")
            ids.extend(run)
        return ids

    def encode_text(self, text: str) -> list[int]:
        """Plain text, never an added token."""
        return self.ordinary.encode(text, add_special_tokens=False).ids


def byte_level_vocab(model_dir):
    """xgrammar's raw vocabulary for a byte-level BPE tokenizer.json (P808 / response_format: a chat's grammar_vocab):
    each id's bytes — a piece as GPT-2's bytes_to_unicode maps it back, every added token (the template's markers, the
    end tokens …) bytes no text has (0xff + its id), so text rules never take one and a grammar names the ones it wants
    by id (the form of GLM-5.4's and Mistral 5's grammar_vocab)"""
    import json
    import os
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    dec = cfg.get("decoder") or {}
    kinds = {dec.get("type")} | {d.get("type") for d in dec.get("decoders") or ()}
    if "ByteLevel" not in kinds:
        raise ValueError(f"tokenizer.json: decoder {sorted(k for k in kinds if k)}, not byte-level BPE")
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = list(bs), 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte = {chr(u): b for b, u in zip(bs, cs)}
    added = {t["id"] for t in cfg.get("added_tokens", [])}
    size = max([*cfg["model"]["vocab"].values(), *added]) + 1
    out = [b""] * size
    for piece, i in cfg["model"]["vocab"].items():
        if i not in added:
            try:
                out[i] = bytes(byte[ch] for ch in piece)
            except KeyError:  # (a piece outside the byte alphabet: its own text)
                out[i] = piece.encode()
    for i in added:
        out[i] = b"\xff" + str(i).encode()
    return out
