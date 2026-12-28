"""toolcheck.py — a model's reply parser with live tool-call streaming (proto/stream.LiveCalls) checked against itself
not streamed (no GPU, no weights; a model's engine/tests/chat_check.py and test_sched.py's toolstream scene use it).
Stdlib only.

stream_check(Parser, chat, ids, …) feeds one reply's ids to the parser twice — not streamed, all at once (the reply
as a whole one returns it), and streamed, in pieces of `step` ids — and returns (problems, stats):
  - the streamed parse = the whole one: the same reasoning, content, calls (names, arguments) and their order
  - each call's deltas: a header first (index, id, type, name; arguments "" when it streams live, else the whole
    arguments in it), then argument pieces; the pieces joined = the call's arguments byte for byte; its ("tool",
    call) under the header's id
  - no reasoning / content between a call's header and its last piece (Mia's 0048: a text delta ends a call for a
    client)
stats: live (the calls streamed live), pieces (their argument pieces), whole (the calls sent whole)."""
import json


def feed(P, chat, ids, thinking, tools, stream, step, final="stop", **kw):
    """the parser's events for ids fed in pieces of `step` (0: all at once)"""
    args = dict(kw)
    if stream is not None:
        args["stream"] = stream
    p = P(chat, thinking, tools, **args)
    ev = []
    parts = [ids] if not step else [ids[i:i + step] for i in range(0, len(ids), step)] or [[]]
    for x in parts[:-1]:
        ev += p.feed(x)
    ev += p.feed(parts[-1], final=final)
    return ev


def summary(ev):
    return ("".join(v for k, v in ev if k == "reasoning"), "".join(v for k, v in ev if k == "content"),
            [(v["function"]["name"], v["function"]["arguments"]) for k, v in ev if k == "tool"])


def stream_check(P, chat, ids, thinking=False, tools=None, step=1, final="stop", differ=False, streamed=None, **kw):
    """differ: a reply whose parse changes what already went out — its call's pieces must then stop short of the
    parse's arguments (no closing brace: LiveCalls' settle), not join to them. streamed: {index: the arguments the
    reference server's stream sends in all} where that differs from the parse's (LiveCalls.tool: the Mistral fork's
    text as written, vLLM hy_v4's key written twice) — the pieces must join to that"""
    streamed = streamed or {}
    whole = feed(P, chat, ids, thinking, tools, False, 0, final, **kw)
    live = feed(P, chat, ids, thinking, tools, True, step, final, **kw)
    bad = []
    if summary(whole) != summary(live):
        bad.append(f"streamed parse differs: {summary(live)!r} vs whole {summary(whole)!r}")
    calls, order, last = {}, [], {}
    for n, (k, v) in enumerate(live):
        if k == "tool_delta":
            i = v["index"]
            if "id" in v:
                if i in calls:
                    bad.append(f"call {i}: a second header")
                calls[i] = {"id": v["id"], "name": v["function"]["name"], "live": v["function"]["arguments"] == "",
                            "args": [v["function"]["arguments"]], "tool": None}
                order.append(i)
            elif i not in calls:
                bad.append(f"call {i}: a piece before its header")
                continue
            else:
                calls[i]["args"].append(v["function"]["arguments"])
            last[i] = n
        elif k == "tool":
            i = next((j for j, c in calls.items() if c["id"] == v["id"]), None)
            if i is None:
                bad.append(f"a call {v['function']['name']!r} without its header (id {v['id']})")
                continue
            calls[i]["tool"] = v
    for i, c in calls.items():
        t = c["tool"]
        if t is None:
            continue  # (a header the parse did not return: LiveCalls' warning; the parse itself is checked above)
        if t["function"]["name"] != c["name"]:
            bad.append(f"call {i}: header name {c['name']!r}, parse {t['function']['name']!r}")
        joined = "".join(c["args"])
        if i in streamed:
            if joined != streamed[i]:
                bad.append(f"call {i}: pieces join to {joined!r}, the reference stream's {streamed[i]!r}")
            continue
        if c["live"] and not differ and joined != t["function"]["arguments"]:
            bad.append(f"call {i}: pieces join to {joined!r}, parse {t['function']['arguments']!r}")
        if c["live"] and differ and (joined == t["function"]["arguments"] or joined.endswith("}")):
            bad.append(f"call {i}: pieces {joined!r} should stop short of the parse's {t['function']['arguments']!r}")
    heads = {calls[i]["id"]: n for n, (k, v) in enumerate(live) if k == "tool_delta" and "id" in v
             for i in [v["index"]]}
    for i, c in calls.items():
        h = heads[c["id"]]
        between = [k for k, _ in live[h + 1:last[i]] if k in ("reasoning", "content")]
        if between:
            bad.append(f"call {i}: {between[0]} between its header and its last piece")
    if order != sorted(order):
        bad.append(f"headers out of order: {order}")
    stats = {"live": sum(c["live"] for c in calls.values()),
             "pieces": sum(len(c["args"]) - 1 for c in calls.values() if c["live"]),
             "whole": sum(not c["live"] for c in calls.values())}
    return bad, stats


def args_of(ev):
    return [json.loads(v["function"]["arguments"]) for k, v in ev if k == "tool"]


def rf_check(chat, vocab, cases):
    """response_format's grammar on a model's real vocabulary (common grammar.JsonGuide with xgrammar; no engine): cases =
    [(name, answer ids — an end id last, ok)] — the answer taken whole by the schema's grammar when ok, refused somewhere
    when not (the thinking before an answer is never constrained: the server arms the grammar after it, After) →
    [(name, passed)]"""
    import grammar
    jg = grammar.JsonGuide(chat, vocab)
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    out = []
    for name, ids, ok in cases:
        m = jg.matcher(schema)
        took = all(m.accept([t]) for t in ids) and m.done
        out.append((name, took == ok))
    return out
