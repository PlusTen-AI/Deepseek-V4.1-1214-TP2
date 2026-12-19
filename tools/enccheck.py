#!/usr/bin/env python3
"""enccheck.py — the served chat protocol (server/chat_model.py, server/dsv41_proto) against the checkpoint's
encoding.py on a case file, CPU only (needs the `tokenizers` package).

  python3 tools/enccheck.py <enc_cases.jsonl> <checkpoint dir: tokenizer.json, config.json> [--common <plus>/common]

The case file: Pico's frontend/tools/gen_encoding_cases.py (MIT, Andy Shu; the PlusTen fork @00280f1) run against
the checkpoint's encoding/ and tokenizer.json — ENC=<encoding dir> TOKENIZER=<tokenizer.json> OUT=<dir> python3
gen_encoding_cases.py → <dir>/enc_cases.jsonl (6,759 encode cases, 738 of them raising; 4,009 parse cases, 1,187 raising;
384 sessions). Checks, each a count of mismatches:
  encode   the vendored encoder's prompt = the case's, its ids (dsv41_proto/tokens.py) = encoding.tokenize_prompt's; a
           raising case raises the same error
  session  every turn's prompt and ids
  api      the cases a request can express (no context / drop_thinking / bos flags, an effort of the six levels or none,
           tools on a leading system message): chat_model's normalize_messages / normalize_tools / Chat.render /
           encode_chat give the same prompt and ids
  parse    chat_model.Parser fed the completion's ids one at a time (tools offered) = parse_message_from_completion_text
           (content, reasoning, tool calls); for a raising case only what the parser does is counted (no error to match)
  cut      replies cut at max_tokens (no case file needed), fed one id at a time and all at once: a call block cut right
           after (or inside) its opening, no call begun, is dropped — not shown as content; a whole call stays a call, a
           call cut inside its parameters stays text (as before), a plain answer's trailing text stays
"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    args = sys.argv[1:]
    common = os.path.join(HERE, "..", "..", "..", "common")
    if "--common" in args:
        i = args.index("--common")
        common = args[i + 1]
        del args[i:i + 2]
    cases_path, ckpt = args
    # the served layout: the model's server/ over the common server/ (proto/stream.py from common)
    sys.path[:0] = [os.path.join(common, "server"), os.path.join(HERE, "..", "server")]
    import proto  # the model's proto/ package (its __init__) over common's files, as the exported tree merges them
    proto.__path__.append(os.path.join(common, "server", "proto"))
    import chat_model as M
    from dsv41_proto import encoding as enc

    chat = M.Chat(ckpt)
    bad = Counter()
    n = Counter()
    show = []

    def miss(kind, name, what):
        bad[kind] += 1
        if len(show) < int(os.environ.get("ENCCHECK_SHOW", "12")):
            show.append(f"{kind} {name}: {what}")

    def encode(messages, mode, context, drop, bos, effort):
        return enc.encode_messages(messages, thinking_mode=mode, context=context, drop_thinking=drop,
                                   add_default_bos_token=bos, reasoning_effort=effort)

    parse_out, note = Counter(), Counter()
    for line in open(cases_path):
        c = json.loads(line)
        k = c["kind"]
        if k == "encode":
            n["encode"] += 1
            eff = c.get("reasoning_effort")
            try:
                p = encode(c["messages"], c["thinking_mode"], c["context"], c["drop_thinking"], c["add_bos"], eff)
            except Exception as e:  # noqa: BLE001 — the case records any exception
                got = f"{type(e).__name__}: {e}"
                if "error" not in c or got.split(" Valid ")[0] != c["error"].split(" Valid ")[0]:
                    miss("encode", c["name"], f"raised {got[:80]} / want {c.get('error', 'a prompt')[:80]}")
                continue
            if "error" in c:
                miss("encode", c["name"], f"no error / want {c['error'][:80]}")
                continue
            if str(p) != c["prompt"]:
                miss("encode", c["name"], "prompt text")
            if "ids" in c:
                n["encode ids"] += 1
                if chat.seg.encode_prompt(p) != c["ids"]:
                    miss("encode ids", c["name"], "ids")
            api_case(c, M, chat, n, miss, note)
        elif k == "session":
            for s, st in enumerate(c["steps"]):
                n["session turns"] += 1
                p = encode(st["messages"], st["thinking_mode"], None, st["drop_thinking"], True, st["reasoning_effort"])
                if str(p) != st["prompt"] or chat.seg.encode_prompt(p) != st["ids"]:
                    miss("session", f"{c['name']}#{s}", "prompt / ids")
        elif k == "parse":
            n["parse"] += 1
            ev = feed(M, chat, c["text"], c["thinking_mode"] == "thinking")
            if "error" in c:
                parse_out["raising case → " + ("calls" if ev["calls"] else "text only")] += 1
                continue
            r = c["result"]
            want = (r["reasoning_content"], r["content"], [(t["function"]["name"], t["function"]["arguments"])
                                                         for t in r["tool_calls"]])
            got = (ev["reasoning"], ev["content"], [(t["function"]["name"], t["function"]["arguments"])
                                                    for t in ev["calls"]])
            if got != want:
                miss("parse", c["name"], f"got {str(got)[:120]} / want {str(want)[:120]}")
    cut_cases(M, chat, n, miss)
    print("[enccheck] " + " · ".join(f"{k} {n[k]:,} ({bad[k]} differ)" for k in n))
    if note:
        print("[enccheck] api, apart by design: " + " · ".join(f"{k} {v}" for k, v in note.items()))
    if parse_out:
        print("[enccheck] parse cases the encoder rejects: " + " · ".join(f"{k} {v}" for k, v in parse_out.items()))
    for s in show:
        print("  " + s)
    return 1 if sum(bad.values()) else 0


TOOL = [{"type": "function", "function": {"name": "any"}}]


def feed(M, chat, text, thinking):
    """the completion's ids (the full tokenizer, as the model writes them) through the Parser one at a time"""
    ids = chat.tok.encode(text, add_special_tokens=False).ids
    p = M.Parser(chat, thinking, tools=TOOL)
    ev = []
    for t in ids:
        ev += p.feed([t])
    ev += p.feed([], final=True)
    out = {"reasoning": "", "content": "", "calls": []}
    for kind, v in ev:
        if kind in ("reasoning", "content"):
            out[kind] += v
        elif kind == "tool":
            out["calls"].append(v)
    return out


def cut_cases(M, chat, n, miss):
    """replies cut at max_tokens (the Parser's final feed): (name, text, content wanted, calls wanted as names)"""
    D = M.DSML
    call = (f'<{D} invoke name="any">\n<{D} parameter name="q" string="true">x</{D} parameter>\n</{D} invoke>')
    cases = [
        ("opening only", f"Sure.\n\n<{D} calls>\n", "Sure.", []),
        ("opening cut", f"Sure.\n\n<{D}", "Sure.", []),
        ("opening, invoke tag cut", f"Sure.\n\n<{D} calls>\n<{D} inv", "Sure.", []),
        ("V4 name, opening only", f"Sure.\n\n<{D} tool_calls>\n", "Sure.", []),
        ("whole call", f"Sure.\n\n<{D} calls>\n{call}\n</{D} calls>", "Sure.", ["any"]),
        ("call cut in its parameter (kept as text)", f"Sure.\n\n<{D} calls>\n{call[:call.index('x<')]}",
         f"Sure.\n\n<{D} calls>\n{call[:call.index('x<')]}", []),
        ("plain text, trailing newlines", "Sure.\n\n", "Sure.\n\n", []),
        ("plain text, a lone <", "a\n\n<", "a\n\n<", []),
    ]
    for name, text, content, calls in cases:
        ids = chat.tok.encode(text, add_special_tokens=False).ids
        for how in ("one at a time", "all at once"):
            n["cut"] += 1
            p = M.Parser(chat, False, tools=TOOL)
            ev = []
            for part in ([[t] for t in ids] if how == "one at a time" else [ids]):
                ev += p.feed(part)
            ev += p.feed([], final=True)
            got_c = "".join(v for k, v in ev if k == "content")
            got_t = [v["function"]["name"] for k, v in ev if k == "tool"]
            if (got_c, got_t) != (content, calls):
                miss("cut", f"{name} ({how})", f"got {(got_c, got_t)!r} / want {(content, calls)!r}")


def api_case(c, M, chat, n, miss, note):
    """a case a chat request can express → the served path's prompt and ids. By design apart (counted in `note`, not as
    differences): the API's own refusals (no messages, a role or part type the API does not take, non-string content);
    a null content of a tool result / reminder is "" (encoding.py would print "None"); tools re-keyed as the kit's
    SGLang sends them (name, description, parameters, strict) — the prompt is then compared with the tools as written."""
    msgs = c["messages"]
    eff = c.get("reasoning_effort")
    if eff is None:
        level = M.EFFORT_DEFAULT
    elif isinstance(eff, str):
        level = eff if eff in ("low", "high", "max") else None  # (the encoder's names: 50 / 75 / 100 — ours too)
    else:
        level = {v: k for k, v in M.EFFORT_VALUE.items()}.get(eff) if type(eff) is int else None
    if c["context"] or not c["drop_thinking"] or not c["add_bos"] or level is None:
        return
    lead = bool(msgs) and msgs[0].get("role") == "system"
    tools = msgs[0].get("tools") if lead else None
    if any(m.get("tools") for m in msgs[1 if lead else 0:]) or (tools and msgs[0].get("content") is None):
        return
    if any(set(m) - {"role", "content", "tools", "tool_calls", "tool_call_id", "reasoning_content", "name", "task"}
           for m in msgs):
        return
    plain = [{k: v for k, v in m.items() if k != "tools"} for m in msgs]
    if tools and plain[0].get("content", "") == "" and set(plain[0]) == {"role", "content"}:
        plain = plain[1:]  # the empty system message the server puts first for tools
    try:
        nm = M.normalize_messages(plain)
    except ValueError:
        note["API refusal (empty, role, part type, content type)"] += 1
        return
    if any(m.get("content") is None and m.get("role") in ("tool", "latest_reminder") for m in plain):
        note["null tool / reminder content as \"\" (encoder: \"None\")"] += 1
        return
    n["api"] += 1
    th = c["thinking_mode"] == "thinking"
    try:
        rd = chat.render(nm, M.normalize_tools(tools) if tools else None, thinking=th, level=level)
    except (M.TemplateError, ValueError) as e:
        miss("api", c["name"], f"refused: {str(e)[:80]}")
        return
    if tools and rd.text != c["prompt"]:
        note["tools re-keyed (kit form)"] += 1
        rd = chat.render(nm, tools, thinking=th, level=level)
    ids = chat.encode_chat(rd) if not rd.images else chat.seg.encode_prompt(rd.prompt)  # (images: before expanding)
    if rd.text != c["prompt"] or ("ids" in c and ids != c["ids"]):
        miss("api", c["name"], "prompt / ids")


if __name__ == "__main__":
    sys.exit(main())
