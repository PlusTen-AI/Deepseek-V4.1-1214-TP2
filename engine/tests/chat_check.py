#!/usr/bin/env python3
"""chat_check.py — DeepSeek-V4.1's reply parser and P808 call grammar without a GPU (tokenizers; xgrammar for part B):
  python3 engine/tests/chat_check.py --model <dir>     (<dir>: the checkpoint's tokenizer.json and config.json)
Replies are written as ids the way the model draws them: a tag's ｜DSML｜, </think> and the end of sentence as their
token ids, every other letter BPE (also a ｜DSML｜ or </think> written inside a value or the thinking).
  A. parser (chat_model.Parser, fed all at once and one id at a time — the same events): a normal call, several calls,
     JSON values and a nested JSON object, the V4 block name, text after the block; a DSML example inside a value (a
     whole block, a lone </｜DSML｜ calls>, a lone </｜DSML｜ parameter>) stays the value; string= left out stays text
     (no DeepSeek parser reads it; a duplicate parameter too); unspaced tags — V3.2 function_calls or inside a V4.1
     block, mixed or not — read as deepseek-recipe reads them; a non-JSON string="false" value as text; the end token
     after a closed invoke gives the call, inside an invoke nothing; a BPE </think> in the thinking stays thinking; a block opened inside the thinking is the call (deepseek-recipe); a BPE
     DSML block in the answer is content; tool_choice none drops a block; replies cut by max_tokens (no calls,
     the text before the block).
  B. grammar (chat_model.Chat.call_grammar / grammar_vocab through the common server/grammar.py, xgrammar): the
     encoder's own rendering of calls is accepted token by token (required, named, auto, strict schema); refused: string=
     left out, an unspaced tag, a BPE-written tag ｜DSML｜, a non-JSON string="false" value, an undeclared tool, a
     missing required parameter (schema), a value against its $defs schema; a BPE ｜DSML｜ inside a string value is
     taken; auto through grammar.Arm (call_trigger): opens at the DSML token, ends at the end token.
  C. live tool-call streaming (stream= on, Mia's 0048): part A's replies and a long write, typed values, a namespace,
     two invokes, a refused block, a cut value — the same parse as not streamed, the pieces joined = the arguments.
  R. response_format's grammar on the real vocabulary (xgrammar): the JSON after </think>, other text refused.
  T. the prompt tokenizer's gap cache (dsv41_proto/tokens.py): a long multi-turn render and its next turn — the same
     ids as without the cache, the next turn's history from the cache; the cache's byte bound held.
  --part A|B|C|R|T runs one part."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # the model folder (or an export)
SERVER = os.path.join(ROOT, "server")
COMMON = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "common", "server")  # (tree layout; absent in an export)
sys.path[:0] = [SERVER] + ([COMMON] if os.path.isdir(COMMON) else [])
import proto  # noqa: E402  (the model's proto/ first; the tree's common proto/ joined to it)

if os.path.isdir(os.path.join(COMMON, "proto")):
    proto.__path__.append(os.path.join(COMMON, "proto"))
import chat_model as M  # noqa: E402

FAILS = []
D, E, T = "\x00D", "\x00E", "\x00T"  # in a written reply: a tag's ｜DSML｜, the end of sentence, </think> as ids


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def ids_of(chat, s):
    """a written reply → ids: D / E / T the token ids, the rest BPE (never an added token)"""
    tok = {D: chat.dsml, E: chat.ids[M.EOS], T: chat.think_end}
    out, cur = [], 0
    while cur < len(s):
        k = s.find("\x00", cur)
        if k < 0:
            k = len(s)
        if k > cur:
            out += chat.seg.encode_text(s[cur:k])
        if k < len(s):
            out.append(tok[s[k:k + 2]])
            k += 2
        cur = k
    return out


def par(n, v, flag="true", tag=" parameter"):
    a = f' string="{flag}"' if flag is not None else ""
    return f'<{D}{tag} name="{n}"{a}>{v}</{D}{tag}>\n'


def inv(n, params):
    return f'<{D} invoke name="{n}">\n{params}</{D} invoke>\n'


def blk(inner, name=" calls"):
    return f"\n\n<{D}{name}>\n{inner}</{D}{name}>"


def run(chat, s, thinking=False, tools=True, suppress=False, final=True):
    """→ (reasoning, content, [(name, arguments)]) — fed whole and id by id; a difference between the two fails"""
    ids = ids_of(chat, s)
    got = []
    for parts in ([ids], [[t] for t in ids]):
        p = M.Parser(chat, thinking, [{"type": "function", "function": {"name": "t"}}] if tools else None,
                     suppress=suppress)
        ev = []
        for x in parts[:-1]:
            ev += p.feed(x)
        ev += p.feed(parts[-1], final=final)
        got.append(("".join(v for k, v in ev if k == "reasoning"), "".join(v for k, v in ev if k == "content"),
                    [(v["function"]["name"], v["function"]["arguments"]) for k, v in ev if k == "tool"]))
    if got[0] != got[1]:
        check(False, f"whole vs id by id differ: {got[0]!r} / {got[1]!r}")
    return got[0]


def a_cases():
    """part A's replies: (name, written reply, content, calls)"""
    L = M.DSML  # a ｜DSML｜ written as letters (BPE)
    return [
        ("normal call", blk(inv("terminal", par("command", "ls -la") + par("timeout", "30", "false"))) + E,
         "", [("terminal", '{"command": "ls -la", "timeout": 30}')]),
        ("two calls, nested JSON", blk(inv("a", par("q", "x")) + inv("b", par("o", '{"k": [1, {"z": null}]}', "false")))
         + E, "", [("a", '{"q": "x"}'), ("b", '{"o": {"k": [1, {"z": null}]}}')]),
        ("V4 tool_calls name", blk(inv("t", par("q", "a")), name=" tool_calls") + E, "", [("t", '{"q": "a"}')]),
        ("text after the block dropped", "Sure." + blk(inv("t", par("q", "a"))) + "\ntrailing" + E,
         "Sure.", [("t", '{"q": "a"}')]),
        ("multi-line value with quotes and tags", blk(inv("t", par("q", 'l1\n"q"\n<b>t</b>'))) + E, "",
         [("t", json.dumps({"q": 'l1\n"q"\n<b>t</b>'}))]),
        # a DSML example inside a value (the tags written as letters): the value, the call whole
        ("value: a whole DSML block", blk(inv("write_file", par("path", "x.md") + par(
            "content", f'\n\n<{L} calls>\n<{L} invoke name="t">\n<{L} parameter name="q" string="true">z'
                       f'</{L} parameter>\n</{L} invoke>\n</{L} calls>'))) + E, "",
         [("write_file", json.dumps({"path": "x.md", "content": f'\n\n<{L} calls>\n<{L} invoke name="t">\n<{L} '
                                     f'parameter name="q" string="true">z</{L} parameter>\n</{L} invoke>\n</{L} calls>'},
                                    ensure_ascii=False))]),
        ("value: a lone </DSML calls>", blk(inv("w", par("c", f"a block ends with </{L} calls> ok"))) + E, "",
         [("w", json.dumps({"c": f"a block ends with </{L} calls> ok"}, ensure_ascii=False))]),
        ("value: a lone </DSML parameter>", blk(inv("w", par("c", f"use </{L} parameter> to close"))) + E, "",
         [("w", json.dumps({"c": f"use </{L} parameter> to close"}, ensure_ascii=False))]),
        # string= left out (#176): no DeepSeek parser reads it (encoding.py refuses, deepseek-recipe writes arguments
        # that are not JSON) — the block as text
        ("string= left out: text", blk(inv("s", par("q", "a")) + inv("s", par("q", "b", None) + par("n", "8", None)))
         + E, blk(inv("s", par("q", "a")) + inv("s", par("q", "b", None) + par("n", "8", None))), []),
        ("string= left out + duplicate: text", blk(inv("s", par("q", "a", None) + par("q", "b"))) + E,
         blk(inv("s", par("q", "a", None) + par("q", "b"))), []),
        ("duplicate parameter: text", blk(inv("s", par("q", "a") + par("q", "b"))) + E,
         blk(inv("s", par("q", "a") + par("q", "b"))), []),
        ("colon header (#176 variant): text", blk(inv("t", f'<{D} parameter name="q": {{"a":1}}</{D} parameter>\n'))
         + E, blk(inv("t", f'<{D} parameter name="q": {{"a":1}}</{D} parameter>\n')), []),
        ("cut at max_tokens: in the invoke's name (dropped)", "Sure." + f'\n\n<{D} calls>\n<{D} invoke name="ter',
         "Sure.", []),
        ("cut at max_tokens: after a closed invoke (both dropped)", "Sure." + f'\n\n<{D} calls>\n' + inv("t", par(
            "q", "a")) + f'\n<{D} invoke name="t">\n<{D} parameter name="q" string="true">b', "Sure.", []),
        ("cut at max_tokens: before the block's end (dropped)", "Sure." + blk(inv("t", par("q", "a")))[:-len(f"</{D} calls>")], "Sure.", []),
        ("unspaced parameter (deepseek-recipe reads it)", blk(inv("t", par("q", "ls", tag="parameter"))) + E,
         "", [("t", '{"q": "ls"}')]),
        ("end token after a closed invoke, no block end: the call", "Sure." + f'\n\n<{D} calls>\n' + inv("t", par(
            "q", "a")) + E, "Sure.", [("t", '{"q": "a"}')]),
        ("end token inside an invoke: no call, no text", "Sure." + f'\n\n<{D} calls>\n' + inv("t", par("q", "a"))
         + f'\n<{D} invoke name="t">\n<{D} parameter name="q" string="true">b' + E, "Sure.", []),
        ("V3.2 function_calls, no parameter", f'\n\n<{D}function_calls>\n<{D}invoke name="w">\n</{D}invoke>\n'
         f'</{D}function_calls>' + E, "", [("w", "{}")]),
        ("V3.2 function_calls, unspaced parameters", "Sure." + blk(
            f'<{D}invoke name="w">\n' + par("path", "a.md", tag="parameter") + par("n", "3", "false", tag="parameter")
            + par("c", f"see <{L}parameter> and </{L}function_calls>", tag="parameter") + f'</{D}invoke>\n',
            name="function_calls") + E, "Sure.",
         [("w", json.dumps({"path": "a.md", "n": 3, "c": f"see <{L}parameter> and </{L}function_calls>"},
                           ensure_ascii=False))]),
        ("V3.2 function_calls, spaced parameters", blk(f'<{D}invoke name="w">\n' + par("path", "a.md")
                                                        + f'</{D}invoke>\n', name="function_calls") + E,
         "", [("w", '{"path": "a.md"}')]),
        ("V3.2 function_calls, mixed parameters", blk(f'<{D}invoke name="w">\n' + par("path", "a.md") + par(
            "c", "x", tag="parameter") + f'</{D}invoke>\n', name="function_calls") + E,
         "", [("w", '{"path": "a.md", "c": "x"}')]),
        ("V3.2 function_calls, string= left out: text", blk(f'<{D}invoke name="w">\n' + par(
            "n", "8", None, tag="parameter") + f'</{D}invoke>\n', name="function_calls") + E,
         blk(f'<{D}invoke name="w">\n' + par("n", "8", None, tag="parameter") + f'</{D}invoke>\n',
             name="function_calls"), []),
        ("string=false not JSON: text", blk(inv("t", par("n", "eight", "false") + par("m", "[1, 2]", "false") +
                                                    par("x", "NaN", "false"))) + E,
         "", [("t", '{"n": "eight", "m": [1, 2], "x": "NaN"}')]),
        ("string=false not JSON + string= left out: text", blk(inv("t", par("n", "eight", "false") + par(
            "k", "7", None))) + E, blk(inv("t", par("n", "eight", "false") + par("k", "7", None))), []),
        ("answer: a DSML block in letters is content", "Format is:" + blk(inv("t", par("q", "a"))).replace(D, L)
         + " ok" + E, "Format is:" + blk(inv("t", par("q", "a"))).replace(D, L) + " ok", []),
        ("cut at max_tokens: opening only", "Sure." + f"\n\n<{D} calls>\n", "Sure.", []),
        ("cut at max_tokens: inside a value (dropped)", "Sure." + f'\n\n<{D} calls>\n<{D} invoke name="t">\n<{D} '
         f'parameter name="q" string="true">abc', "Sure.", []),
    ]


def part_a(chat):
    for name, s, content, calls in a_cases():
        fin = "length" if name.startswith("cut") else True
        r, c, k = run(chat, s, final=fin)
        want_c = content.replace(D, M.DSML).replace(E, M.EOS)
        check((c, k) == (want_c, calls), f"A {name}: {(c[:70], k)!r}" + ("" if (c, k) == (want_c, calls) else
                                                                          f" — want {(want_c[:70], calls)!r}"))
    r, c, k = run(chat, f"the tag </think> closes it, then{T}Answer." + E, thinking=True)
    check((r, c) == ("the tag </think> closes it, then", "Answer."), f"A BPE </think> in the thinking: {(r, c)!r}")
    r, c, k = run(chat, f"plan{T}" + blk(inv("t", par("q", "a"))) + E, thinking=True)
    check((r, c, k) == ("plan", "", [("t", '{"q": "a"}')]), f"A thinking then a call: {(r, c, k)!r}")
    r, c, k = run(chat, "plan" + blk(inv("t", par("q", "a"))) + E, thinking=True)
    check((r, c, k) == ("plan", "", [("t", '{"q": "a"}')]),
          f"A a block inside the thinking (no </think>): the call, as deepseek-recipe {(r[-30:], c, k)!r}")
    r, c, k = run(chat, "plan" + blk(inv("t", par("q", "a"))) + E, thinking=True, tools=False)
    check(k == [] and r == "plan" + blk(inv("t", par("q", "a"))).replace(D, M.DSML),
          f"A a block inside the thinking, no tools offered: reasoning text {(r[-30:], c, k)!r}")
    r, c, k = run(chat, blk(inv("t", par("q", "a"))) + E, suppress=True)
    check((c, k) == ("", []), f"A tool_choice none: {(c, k)!r}")
    r, c, k = run(chat, blk(inv("t", par("q", "a"))) + E, tools=False)
    check(k == [] and c == blk(inv("t", par("q", "a"))).replace(D, M.DSML), f"A no tools offered: text {c[:40]!r}")


def part_c(chat):
    """C. live tool-call streaming (Mia's 0048, proto/stream.LiveCalls; common server/toolcheck.py): every part A reply
    and the ones below, streamed id by id with stream= on — the same parse as not streamed, each call's pieces joined =
    its arguments byte for byte, no text between a call's header and its last piece; the block's first invoke live (a
    header and pieces), its later ones whole at the block's end; one call (max_calls), stream off: whole"""
    import toolcheck
    tools = [{"type": "function", "function": {"name": "t"}}]
    L = M.DSML
    big = "".join(f'line {i}: "q" \\ <b>{chr(0x4e00 + i % 50)}</b> </{L} parameter> \t\n' for i in range(600))
    extra = [
        ("long write (a string value of {} characters)".format(len(big)),
         "Writing." + blk(inv("write_file", par("path", "a/b.md") + par("content", big) + par("n", "7", "false")))
         + E, 1),
        ("typed values", blk(inv("t", par("a", '{"k": [1, 2]}', "false") + par("b", "x") + par("c", "eight", "false")))
         + E, 1),
        ("namespace", blk(inv("ns::t", par("q", "x"))) + E, 1),
        ("two invokes: the second whole", blk(inv("a", par("q", "x")) + inv("b", par("q", "y"))) + E, 1),
        ("a parameter twice (the block refused, its text)", blk(inv("t", par("q", "a") + par("q", "b"))) + E, 1),
        ("cut inside the value", "Sure." + f'\n\n<{D} calls>\n<{D} invoke name="t">\n<{D} parameter name="q" '
         f'string="true">abcdef', 1),
        ("V4 block name: whole", blk(inv("t", par("q", "a")), name=" tool_calls") + E, 0),
    ]
    runs = [(n, s, None) for n, s, _, _ in a_cases()] + extra
    for name, s, want_live in runs:
        fin = "length" if name.startswith("cut") else "stop"
        ids = ids_of(chat, s)
        for step in (1, 3):
            bad, st = toolcheck.stream_check(M.Parser, chat, ids, tools=tools, step=step, final=fin)
            ok = not bad and (want_live is None or st["live"] == want_live)
            check(ok, f"C {name} (step {step}): {st}" + ("" if ok else f" — {bad[:2]}"))
        if name.startswith("long"):
            check(st["pieces"] > 100, f"C long write: {st['pieces']} argument pieces (live, not one)")
    ids = ids_of(chat, blk(inv("t", par("q", "x"))) + E)
    bad, st = toolcheck.stream_check(M.Parser, chat, ids, tools=tools, max_calls=1)
    check(not bad and st["live"] == 0 and st["whole"] == 1, f"C one call (parallel_tool_calls false): whole {st}")
    ev = toolcheck.feed(M.Parser, chat, ids, False, tools, False, 1)
    check([k for k, _ in ev] == ["tool_delta", "tool"], f"C not streamed: the call whole {[k for k, _ in ev]}")


def part_r(chat):
    """R. response_format's grammar on the real vocabulary (common toolcheck.rf_check, xgrammar): the answer — after
    </think> with thinking, the server arms it there (the thinking is free) — the schema's JSON and the end token taken,
    other text refused"""
    import toolcheck
    cases = [("the JSON", ids_of(chat, '{"a": 5}' + E), True),
             ("JSON without the required key", ids_of(chat, '{"b": 5}' + E), False),
             ("text", ids_of(chat, "Hello" + E), False)]
    for name, ok in toolcheck.rf_check(chat, len(chat.grammar_vocab()[0]), cases):
        check(ok, f"R {name}")


def part_t(chat):
    """T. PromptTokenizer's gap cache: the same ids with and without it (a ~130K-token conversation, then its next
    turn), the second turn's history gaps taken from the cache; a small bound: held ≤ bound, the oldest gaps gone"""
    import time
    from dsv41_proto.tokens import PromptTokenizer
    src = open(M.enc.__file__, encoding="utf-8").read().replace("｜", "|")  # (no control spelling)
    doc = "".join(f"[{i}] {src[(i * 7919) % len(src):][:4000]}\n한국어 {i} 日本語 ✓\n" for i in range(130))
    msgs = [{"role": "system", "content": "You read code."}, {"role": "user", "content": "Read this:\n" + doc},
            {"role": "assistant", "content": "Read it. " * 200, "reasoning_content": "thinking " * 100},
            {"role": "user", "content": "What does encode_messages do?"}]
    turn2 = msgs + [{"role": "assistant", "content": "It renders. " * 300, "reasoning_content": "hm " * 50},
                    {"role": "user", "content": "And the tools?"}]
    renders = [M.enc.encode_messages(m, thinking_mode="thinking") for m in (msgs, turn2)]
    off, on = PromptTokenizer(chat.model_dir, cache_bytes=0), PromptTokenizer(chat.model_dir)
    same, ms = [], []
    for p in renders:
        t0 = time.perf_counter()
        a = off.encode_prompt(p)
        t1 = time.perf_counter()
        b = on.encode_prompt(p)
        t2 = time.perf_counter()
        same.append(a == b and a == chat.seg.encode_prompt(p))
        ms.append((len(a), round((t1 - t0) * 1e3), round((t2 - t1) * 1e3)))
    check(all(same) and not off._cache and len(on._cache) >= 2,
          f"T same ids with the cache (tokens, ms without, ms with): {ms}, {len(on._cache)} gaps held "
          f"({on._held >> 10} KiB)")
    small = PromptTokenizer(chat.model_dir, cache_bytes=256 << 10)
    gaps = [f"gap {i}: " + doc[i * 3000:(i + 1) * 3000] for i in range(120)]
    for g in gaps:
        small._cached([g])
    gone = gaps[0] not in small._cache and gaps[-1] in small._cache
    held, was = sum(small._cost(t, a) for t, a in small._cache.items()), small._held
    first = small._cached([gaps[0]])[0] == off.encode_text(gaps[0]) == small._cached([gaps[0]])[0]  # again, cached
    check(first and gone and held == was <= small.cache_bytes and small._held <= small.cache_bytes,
          f"T bound {small.cache_bytes >> 10} KiB: held {was >> 10} KiB in {len(small._cache)} gaps, "
          f"oldest gone")


def part_b(chat):
    import grammar
    if grammar.xgr is None:
        check(False, f"B: xgrammar is not importable ({grammar.WHY})")
        return
    vocab = 129280
    g = grammar.Guide(chat, vocab)
    W = {"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                         "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
    F = {"type": "function", "function": {"name": "write_file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"]}}}
    R = {"type": "function", "function": {"name": "plan", "strict": True, "parameters": {
        "type": "object", "$defs": {"step": {"type": "object", "properties": {"n": {"type": "integer"}},
                                             "required": ["n"], "additionalProperties": False}},
        "properties": {"steps": {"type": "array", "items": {"$ref": "#/$defs/step"}}, "note": {}},
        "required": ["steps"]}}}
    N = {"type": "function", "function": {"name": "now"}}
    tools = [W, F, R, N]

    def encoder_ids(calls):
        """the encoder's own rendering of an assistant turn with these calls (after </think>): its call block's ids"""
        msgs = [{"role": "system", "content": "", "tools": tools}, {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [
                    {"type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in calls]}]
        p = M.enc.encode_messages(msgs, thinking_mode="thinking", drop_thinking=False)
        ids = chat.seg.encode_prompt(p)
        k = len(ids) - 1 - ids[::-1].index(chat.think_end)
        return ids[k + 1:]  # "\n\n<" D " calls>" … "</" D " calls>" + the end of sentence

    def takes(m, ids):
        for i, t in enumerate(ids):
            w = m.mask()[4 * (t >> 5):4 * (t >> 5) + 4]
            if not (int.from_bytes(w, "little") >> (t & 31)) & 1 or not m.m.accept_token(int(t)):
                return i
        return -1

    def required(ids, named=None, one=False):
        force = chat.force_ids(named)
        if ids[:len(force)] != force:
            return "force"
        m = g.matcher(tools, named, one, force)
        return takes(m, ids[len(force):])

    def auto(ids):
        a = g.arm(tools)
        k = ids.index(a.trig)
        m = a.new()
        r = takes(m, ids[k + 1:])
        return r if r >= 0 else ("done" if m.m.is_terminated() else "open")

    good = [("get_weather", {"city": "Seoul", "days": 3}), ("write_file", {"path": "a.md", "content": "x"}),
            ("now", {}), ("plan", {"steps": [{"n": 1}, {"n": 2}], "note": "free"}),
            ("get_weather", {"city": "Busan", "unit": "f"})]
    ids = encoder_ids(good)
    check(chat.ids[M.EOS] == ids[-1], "B the encoder's block ends with the end token")
    check(required(ids) == -1, "B required: the encoder's five calls taken token by token")
    check(required(encoder_ids(good[:1]), one=True) == -1, "B required, one: one call")
    check(required(encoder_ids(good), one=True) >= 0, "B required, one: a second call refused")
    check(required(encoder_ids([good[1]]), named="write_file") == -1, "B named write_file")
    check(required(encoder_ids([good[0]]), named="write_file") != -1, "B named write_file: another tool refused")
    check(auto(ids) == "done", "B auto (Arm at DSML): taken, ended at the end token")
    lit = M.DSML
    v = f'\n\n<{lit} calls>\n<{lit} invoke name="t">\n</{lit} invoke>\n</{lit} calls>'
    check(required(encoder_ids([("write_file", {"path": "d.md", "content": v})])) == -1,
          "B a written ｜DSML｜ block inside a string value taken")
    # refused (written replies): each must stop before its end
    bad = [
        ("string= left out", blk(inv("get_weather", par("city", "Seoul", None)))),
        ("unspaced parameter", blk(inv("get_weather", par("city", "Seoul", tag="parameter")))),
        ("a tag's ｜DSML｜ in letters", blk(inv("get_weather", par("city", "Seoul").replace(D, lit, 1)))),
        ("string=false not JSON", blk(inv("get_weather", par("city", "Seoul") + par("days", "three", "false")))),
        ("an undeclared tool", blk(inv("rm_rf", par("p", "/")))),
        ("a required parameter missing", blk(inv("get_weather", par("days", "3", "false")))),
        ("an enum value outside", blk(inv("get_weather", par("city", "S") + par("unit", "k")))),
        ("$defs: a step without n", blk(inv("plan", par("steps", '[{"m": 1}]', "false")))),
        ("schema order", blk(inv("get_weather", par("days", "3", "false") + par("city", "S")))),
    ]
    for name, s in bad:
        r = required(ids_of(chat, s + E))
        check(r != -1 and r != "force", f"B refused: {name} (at token {r})")
    # auto, a tool without strict: parameters free (names and JSON) but the form held
    free = blk(inv("get_weather", par("anything", "x") + par("n", '{"a": 1}', "false"))) + E
    check(auto(ids_of(chat, free)) == "done", "B auto, not strict: free parameters taken")
    check(auto(ids_of(chat, blk(inv("get_weather", par("n", "x", "false"))) + E)) != "done",
          "B auto: string=false not JSON refused")
    check(auto(ids_of(chat, blk(inv("plan", par("steps", '[{"m": 1}]', "false"))) + E)) != "done",
          "B auto, strict: its schema binds")
    check(auto(ids_of(chat, blk(inv("rm_rf", "")) + E)) != "done", "B auto: an undeclared tool refused")
    # Chat.tool_std (common grammar.py): a loose schema ("int") through vLLM's aliases, a schema xgrammar cannot
    # compile (a pattern that is no regex) leaves that tool unconstrained — a matcher, never a 400
    loose = [{"type": "function", "function": {"name": "count", "parameters": {
                 "type": "object", "properties": {"n": {"type": "int"}}, "required": ["n"]}}},
             {"type": "function", "function": {"name": "odd", "parameters": {
                 "type": "object", "properties": {"y": {"type": "string", "pattern": "("}}, "required": ["y"]}}}]
    force = chat.force_ids()
    try:
        m = g.matcher(loose, None, False, force)
        r = takes(m, encoder_ids([("count", {"n": 5}), ("odd", {"y": "b", "z": 1})])[len(force):])
        rb = takes(g.matcher(loose, None, False, force), encoder_ids([("count", {"n": "five"})])[len(force):])
    except ValueError as e:
        r = rb = f"refused: {e}"
    check(r == -1 and rb != -1, f"B tool_std: int → integer binds (a string refused: {rb}), the broken schema's "
          f"tool free ({r})")
    # a string property's "pattern" is ECMA (unanchored: a match anywhere in the value, Mia's #304) — "\\S" takes
    # "two words" and a newline value, refuses blanks; an anchored ^…$ one stays whole-value
    P = {"type": "function", "function": {"name": "note", "parameters": {
        "type": "object", "properties": {"s": {"type": "string", "pattern": "\\S"},
                                         "a": {"type": "string", "pattern": "^\\S+$"}}, "required": ["s"]}}}

    def note(args):
        f = chat.force_ids("note")
        ids_ = encoder_ids([("note", args)])
        return takes(g.matcher([P], "note", False, f), ids_[len(f):]) if ids_[:len(f)] == f else "force"
    pat = [note({"s": "two words"}), note({"s": "line one\nline two"}), note({"s": "x", "a": "ab"})]
    bad_pat = [note({"s": " \n "}), note({"s": "x", "a": "a b"})]
    forms = [M.search_regex("^a|b$"), M.search_regex("a)(b"), M.search_regex("\\$")]
    check(pat == [-1] * 3 and all(r not in (-1, "force") for r in bad_pat)
          and forms == ["(?:(?:a)[\\s\\S]*)|(?:[\\s\\S]*(?:b))", "a)(b", "[\\s\\S]*(?:\\$)[\\s\\S]*"],
          f"B pattern unanchored: \\S takes 'two words' / a newline value {pat}, blanks and ^\\S+$ on 'a b' refused "
          f"{bad_pat}, per-alternative anchors {forms}")
    # inside a string value: no control token (the end, </think>, a ｜DSML｜ token) until "</" — then the DSML token
    m = g.arm(tools).new()
    head = ids_of(chat, f'{D} calls>\n<{D} invoke name="write_file">\n<{D} parameter name="path" string="true">ab')[1:]
    ok = all(m.m.accept_token(t) for t in head)

    def allowed(t):
        w = m.mask()[4 * (t >> 5):4 * (t >> 5) + 4]
        return bool((int.from_bytes(w, "little") >> (t & 31)) & 1)
    inside = [allowed(t) for t in (chat.ids[M.EOS], chat.think_end, chat.dsml)]
    ok = ok and all(m.m.accept_token(t) for t in chat.seg.encode_text("</"))
    check(ok and inside == [False] * 3 and allowed(chat.dsml),
          f"B in a string value: end / </think> / DSML refused {inside}, DSML after '</'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--no-grammar", action="store_true", help="parts A and C only")
    ap.add_argument("--part", choices=("A", "B", "C", "R", "T"), help="one part only")
    a = ap.parse_args()
    chat = M.Chat(a.model)
    if a.part in (None, "A"):
        part_a(chat)
    if a.part in (None, "C"):
        part_c(chat)
    if a.part in (None, "R"):
        part_r(chat)
    if a.part in (None, "T"):
        part_t(chat)
    if a.part == "B" or a.part is None and not a.no_grammar:
        part_b(chat)
    print(f"[chat_check] {'FAIL ' + str(len(FAILS)) if FAILS else 'all passed'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
