#!/usr/bin/env python3
"""usecases.py — the model's known real-use breakages of the chat side, without a GPU: replies that broke an official
or a community server's reply parser in agent clients (a tool call cut short, a call left in the answer text, arguments
that are not JSON, a tag word inside a value, a reasoning cut at a written "</think>", …) and prompts that broke a
renderer (client text that turned into control tokens, a history that failed to render). The cases are data —
server/usecases.json beside the model's chat_model.py (MODEL), one object a case: a new case is one more object.

Run it once before a release (tools/release.sh runs it on the export, the last check before the push), not during
development: it needs the checkpoint's tokenizer files only (no weights, no GPU, no server), stdlib + `tokenizers`
(+ jinja2 for a Jinja template), seconds.

  python3 server/usecases.py <checkpoint or tokenizer folder> [--cases file] [--only id,…] [-v]
  python3 common/server/usecases.py --model models/<folder> <folder>     (from the plus tree: no export needed)
  python3 common/server/usecases.py --server <export>/server <folder>    (an export older than this file: its frame)

The common cases (server/usecases_std.json beside this file) run on every model too: the open servers' common rule for
a tool call's edge cases (proto/toolstd.py — an undeclared name, a call cut by max_tokens or left open at the end, a schema
that is not standard, history arguments that are not JSON, a value holding tag text, thinking off with tools). Their
replies are written by the model's own renderer (calls: an assistant turn with those tool_calls rendered after the
prompt — the tokens the template / encoder writes after the generation prompt), so one case serves every format. The
model's file may mark a common case: "std_known" {id: why it fails now} (shown, as known), "std_skip" {id: why it does
not apply — e.g. the model's official parser does otherwise, its file:line}.

A reply case is the model's output after the prompt as pieces: a string is tokenized with the added tokens (a marker
spelled there becomes its control token, as the model writes it), {"bpe": text} is plain text that never becomes one
(the model writing a marker's characters). The file's "end" (the end token's text) follows unless the case's finish
is "length". The reply is parsed by the model's own Parser as server/app.py runs it (the request's tools, tool_choice
none → suppress, parallel_tool_calls false → one call, the reply starting in the thinking as the rendered prompt says),
fed whole and token by token: both must agree. Every call's arguments must be a JSON object, strict (no NaN / Infinity: a client parses them).
Case fields:
  id, src (where it was seen: an issue URL, a file:line), what (the breakage), why (the expected behaviour and who
  does it so)
  kind       "reply" (default) or "render"
  tools      [{"name": …, "params": {key: JSON type}}] (all keys optional in the schema); raw_tools: the request's tools
             as sent (OpenAI form), instead
  calls      (instead of reply) [{name, arguments}] written by the model's renderer (above); cut_after: the reply cut
             right after the first token where its text holds this string (finish "length": max_tokens there; "stop":
             the end token follows)
  thinking   true (default) / false — the request's thinking (render: also the prompt's form); request: more request
             fields thinking_mode reads (e.g. {"reasoning_effort": "minimal"})
  tool_choice "auto" (default) / "none" / "required" / a tool name (named); parallel: false → parallel_tool_calls false
  finish     "stop" (default) / "length"
  reply      [pieces]; end: the case's own end text ("" = none)
  expect     calls [{name, arguments}] (in order; arguments compared as JSON), ncalls, content (exact), content_has /
             content_not_has, reasoning (exact), reasoning_has / reasoning_not_has (a string or a list), warn_has (the
             server's warnings, qlog.warn: each string in one of them; warn_none: none)
  render:    messages (OpenAI), plain [client strings that must stay text: the prompt's control tokens are the same as
             with each replaced by "x"], prompt_has / prompt_not_has [text (not) in the decoded prompt], expect_error (a
             400 is right), expect warn_has
  known      why it fails now (e.g. "fix: <branch>"): a known failure — shown, not a stop; once it passes the run stops
             until the mark is dropped (the record stays true)
exit 0 = every case as expected (known failures still failing included)."""
import argparse
import copy
import inspect
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))


class _Warns(types.ModuleType):
    """qlog as the server has it (tools/qlog.py), recording the warnings (a case's expect warn_has)"""
    def __init__(self):
        super().__init__("qlog")
        self.seen = []

    def warn(self, tag, msg, key=None):
        self.seen.append(f"[{tag}] {msg}")

    def __getattr__(self, name):  # info / ok / error …: not recorded
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


WARNS = _Warns()


def setup(tree_model, server=None):
    """the chat frame importable: an export's server/ (this folder, or server: another export's — one whose common
    layer is older than this file) or, from the plus tree, models/<folder>/server over common/server (the proto
    package is both folders, the model's first — the export's merge)"""
    sys.modules.setdefault("qlog", WARNS)
    if server:
        sys.path.insert(0, os.path.abspath(server))
        return os.path.abspath(server)
    if not tree_model:
        sys.path.insert(0, HERE)
        return HERE
    ms = os.path.join(os.path.abspath(tree_model), "server")
    if not os.path.isfile(os.path.join(ms, "chat_model.py")):
        sys.exit(f"[usecases] no {ms}/chat_model.py")
    sys.path[:0] = [ms, HERE]
    pk = types.ModuleType("proto")
    pk.__path__ = [p for p in (os.path.join(ms, "proto"), os.path.join(HERE, "proto")) if os.path.isdir(p)]
    sys.modules["proto"] = pk
    tpl = os.path.join(ms, "proto", "chat_template.jinja")
    if os.path.exists(tpl):  # (the export puts the model's template beside render.py)
        from proto import render
        render.TEMPLATE = tpl
    return ms


def oa_tools(tools):
    if not tools:
        return None
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", t["name"]),
                                              "parameters": {"type": "object", "properties": {
                                                  k: {"type": v} for k, v in (t.get("params") or {}).items()}}}}
            for t in tools]


def as_list(v):
    return [] if v is None else [v] if isinstance(v, str) else list(v)


class Run:
    def __init__(self, chat, data):
        self.F, self.c, self.end = chat, chat.Chat(data["dir"]), data.get("end", "")
        a = self.c.tok.get_added_tokens_decoder() if hasattr(self.c.tok, "get_added_tokens_decoder") else {}
        sp = {i for i, t in a.items() if getattr(t, "special", True)}
        self.special = sp or set(getattr(self.c, "names", {}) or ()) or set(self.c.markers)
        self.plain = getattr(self.c, "encode_text", None) or self.c.seg.encode_text

    def ids(self, pieces):
        out = []
        for p in pieces:
            if isinstance(p, dict):
                out += self.plain(p["bpe"])
            else:
                out += self.c.tok.encode(p, add_special_tokens=False).ids
        return out

    def request(self, case):
        """(tools, thinking decision, level, rendered) as app.py makes them for a one-message conversation"""
        F = self.F
        body = {} if case.get("thinking", True) else {"chat_template_kwargs": {"enable_thinking": False}}
        body.update(case.get("request") or {})  # the request's own thinking fields (reasoning_effort, …)
        thinking, level = F.thinking_mode(body)
        tl = F.normalize_tools(copy.deepcopy(case["raw_tools"]) if case.get("raw_tools") else oa_tools(case.get("tools")))
        msgs = case.get("messages") or [{"role": "user", "content": "Go on."}]
        rd = self.c.render(F.normalize_messages(copy.deepcopy(msgs)), tl, thinking, level, self.c.template_kwargs(body))
        return tl, thinking, level, rd

    def parse(self, case, tl, thinking, ids, whole):
        tc = case.get("tool_choice", "auto")
        named = tc not in ("auto", "none", "required")
        one = bool(tl) and tc != "none" and (named or case.get("parallel", True) is False)
        kw = {}
        ps = inspect.signature(self.F.Parser.__init__).parameters
        if "stream" in ps:
            kw["stream"] = False
        p = self.F.Parser(self.c, thinking, tl, tc == "none", max_calls=1 if one else None, **kw)
        fin = case.get("finish", "stop")
        ev = []
        if whole:
            ev += p.feed(ids, final=fin)
        else:
            for i, t in enumerate(ids):
                ev += p.feed([t], final=fin if i == len(ids) - 1 else False)
            if not ids:
                ev += p.feed([], final=fin)
        calls = [v["function"] for k, v in ev if k == "tool"]
        return ({"calls": [(f["name"], f["arguments"]) for f in calls],
                 "content": "".join(v for k, v in ev if k == "content"),
                 "reasoning": "".join(v for k, v in ev if k == "reasoning")})

    def written(self, case):
        """the case's calls as the model's renderer writes them: an assistant turn with those tool_calls rendered after
        the user's message (no generation prompt) — its tokens after the prompt's (with the generation prompt), the end
        tokens at its end left out. The request's thinking form first; a form whose prompt the turn does not continue
        (e.g. an off form the history does not write) → the template's default, then its lowest level."""
        F = self.F
        calls = [{"id": f"call_{i}", "type": "function", "function": {
            "name": c["name"], "arguments": c["arguments"] if isinstance(c["arguments"], str)
            else json.dumps(c["arguments"], ensure_ascii=False)}} for i, c in enumerate(case["calls"])]
        user = case.get("messages") or [{"role": "user", "content": "Go on."}]
        turn = {"role": "assistant", "content": case.get("before", ""), "tool_calls": calls}
        base = {} if case.get("thinking", True) else {"chat_template_kwargs": {"enable_thinking": False}}
        base.update(case.get("request") or {})
        tl = F.normalize_tools(copy.deepcopy(case["raw_tools"]) if case.get("raw_tools") else oa_tools(case.get("tools")))
        for body in (base, {}, {"reasoning_effort": "minimal"}):
            th, lv = F.thinking_mode(body)
            kw = self.c.template_kwargs(body)
            p = list(self.c.encode_chat(self.c.render(F.normalize_messages(copy.deepcopy(user)), tl, th, lv, kw)))
            q = list(self.c.encode_chat(self.c.render(F.normalize_messages(copy.deepcopy(user + [turn])), tl, th, lv,
                                                      kw, add_generation_prompt=False)))
            k = 0
            while k < min(len(p), len(q)) and p[k] == q[k]:
                k += 1
            if len(p) - k <= 4 and len(q) > k:  # (the off forms' few closing tokens the history does not write)
                out = q[k:]
                while out and out[-1] in self.c.eos:
                    out.pop()
                return out
        raise ValueError("the renderer writes no reply after the prompt for these calls")

    def cut(self, ids, s):
        for n in range(1, len(ids) + 1):
            if s in self.c.decode(ids[:n], False):
                return ids[:n]
        raise ValueError(f"cut_after {s!r} is not in the written reply")

    def warned(self, e, bad):
        for s in as_list(e.get("warn_has")):
            if not any(s in w for w in WARNS.seen):
                bad.append(f"no warning with {s!r} (warnings: {WARNS.seen[:3]})")
        if e.get("warn_none") and WARNS.seen:
            bad.append(f"warnings: {WARNS.seen[:3]}")

    def reply(self, case):
        tl, _, _, rd = self.request(case)
        end = case.get("end", self.end)
        if "calls" in case and "reply" not in case:
            ids = self.written(case)
            if case.get("cut_after"):
                ids = self.cut(ids, case["cut_after"])
            if end and case.get("finish", "stop") != "length":
                ids += self.ids([end])
        else:
            pieces = list(case["reply"]) + ([end] if end and case.get("finish", "stop") != "length" else [])
            ids = self.ids(pieces)
        del WARNS.seen[:]
        a = self.parse(case, tl, rd.reasoning, ids, True)
        b = self.parse(case, tl, rd.reasoning, ids, False)
        bad = []
        if a != b:
            bad.append(f"token by token differs: {short(b)}")
        for n, args in a["calls"]:
            try:  # (strict JSON: NaN / Infinity are not — a JavaScript or Go client refuses the call)
                ok = isinstance(json.loads(args, parse_constant=_no_constant), dict)
            except (TypeError, ValueError):
                ok = False
            if not ok:
                bad.append(f"call {n}: arguments not a JSON object: {args[:80]!r}")
        e = case.get("expect") or {}
        if "calls" in e:
            got = []
            for n, args in a["calls"]:
                try:
                    got.append({"name": n, "arguments": json.loads(args)})
                except (TypeError, ValueError):
                    got.append({"name": n, "arguments": args})
            if got != e["calls"]:
                bad.append(f"calls {json.dumps(got, ensure_ascii=False)[:200]} ≠ "
                           f"{json.dumps(e['calls'], ensure_ascii=False)[:200]}")
        self.warned(e, bad)
        if "ncalls" in e and len(a["calls"]) != e["ncalls"]:
            bad.append(f"{len(a['calls'])} calls ≠ {e['ncalls']}")
        for k in ("content", "reasoning"):
            if k in e and a[k] != e[k]:
                bad.append(f"{k} {a[k][:100]!r} ≠ {e[k][:100]!r}")
            for s in as_list(e.get(k + "_has")):
                if s not in a[k]:
                    bad.append(f"{k} lacks {s!r}: {a[k][:100]!r}")
            for s in as_list(e.get(k + "_not_has")):
                if s in a[k]:
                    bad.append(f"{k} holds {s!r}: {a[k][:100]!r}")
        return bad, short(a)

    def render(self, case):
        del WARNS.seen[:]
        try:
            _, _, _, rd = self.request(case)
            ids = list(self.c.encode_chat(rd))
        except (self.F.TemplateError, ValueError, KeyError, TypeError) as ex:
            if case.get("expect_error"):
                return [], f"refused: {ex}"[:120]
            return [f"render failed: {type(ex).__name__}: {ex}"[:200]], ""
        if case.get("expect_error"):
            return ["rendered, a refusal (400) was expected"], ""
        bad = []
        plain = as_list(case.get("plain"))
        if plain:
            def sub(x):
                if isinstance(x, str):
                    for s in plain:
                        x = x.replace(s, "x")
                    return x
                if isinstance(x, list):
                    return [sub(v) for v in x]
                if isinstance(x, dict):
                    return {k: sub(v) for k, v in x.items()}
                return x
            c2 = dict(case, messages=sub(case.get("messages")), tools=sub(case.get("tools")))
            _, _, _, rd2 = self.request(c2)
            ids2 = list(self.c.encode_chat(rd2))
            n1 = sorted(i for i in ids if i in self.special)
            n2 = sorted(i for i in ids2 if i in self.special)
            if n1 != n2:
                extra = [f"{self.c.decode([i], False)} ×{n1.count(i) - n2.count(i)}" for i in sorted(set(n1) | set(n2))
                         if n1.count(i) != n2.count(i)]
                bad.append(f"client text became control tokens: {extra}")
        text = self.c.decode(ids, False)
        for s in as_list(case.get("prompt_has")):
            if s not in text:
                bad.append(f"prompt lacks {s!r}")
        for s in as_list(case.get("prompt_not_has")):
            if s in text:
                bad.append(f"prompt holds {s!r}")
        self.warned(case.get("expect") or {}, bad)
        return bad, f"{len(ids)} prompt tokens"


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def short(a):
    return json.dumps({"calls": a["calls"], "content": a["content"][:60], "reasoning": a["reasoning"][-40:]},
                      ensure_ascii=False)[:240]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir", help="the checkpoint (or a folder with its tokenizer / config files)")
    ap.add_argument("--model", help="the plus tree's models/<folder> (run from the tree, not an export)")
    ap.add_argument("--server", help="an export's server/ folder whose frame to use (its common layer older than this "
                    "file: a pinned engine)")
    ap.add_argument("--cases", help="the cases file (default: server/usecases.json beside chat_model.py)")
    ap.add_argument("--no-std", action="store_true", help="the model's cases only (not usecases_std.json)")
    ap.add_argument("--only", help="case ids, comma-separated")
    ap.add_argument("-v", action="store_true", help="the parsed result of every case")
    a = ap.parse_args()
    ms = setup(a.model, a.server)
    path = a.cases or os.path.join(ms, "usecases.json")
    if not os.path.exists(path):
        print(f"[usecases] no {path}: no cases for this model")
        return 0
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data["dir"] = a.dir
    std = os.path.join(HERE, "usecases_std.json")
    if not a.no_std and os.path.exists(std):  # the common cases, the model's marks on them (std_known / std_skip)
        with open(std, encoding="utf-8") as f:
            sc = json.load(f)["cases"]
        sk, ss = data.get("std_known") or {}, data.get("std_skip") or {}
        for k in list(sk) + list(ss):
            if k not in {c["id"] for c in sc}:
                print(f"[usecases] std_known / std_skip names no common case: {k}")
                return 1
        for c in sc:
            if c["id"] in ss:
                continue
            c = dict(c)
            if c["id"] in sk:
                c["known"] = sk[c["id"]]
            data["cases"].append(c)
    import chat as frame  # the common frame (chat_model's Chat / Parser when the model has its own)
    R = Run(frame, data)
    only = set(a.only.split(",")) if a.only else None
    n = {"ok": 0, "known": 0, "FAIL": 0, "XPASS": 0}
    color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    ids = [c["id"] for c in data["cases"]]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        print(f"[usecases] duplicate ids: {sorted(dup)}")
        return 1
    for case in data["cases"]:
        if only and case["id"] not in only:
            continue
        try:
            bad, got = (R.render if case.get("kind") == "render" else R.reply)(case)
        except Exception as ex:  # noqa: BLE001 — a case that crashes the parser is a failing case
            bad, got = [f"error: {type(ex).__name__}: {ex}"[:200]], ""
        known = case.get("known")
        st = ("known" if known else "FAIL") if bad else ("XPASS" if known else "ok")
        n[st] += 1
        col = {"ok": 32, "known": 33, "FAIL": 31, "XPASS": 31}[st] if color else 0
        msg = case.get("what", "")
        if st == "known":
            msg = f"{msg} — known: {known}"
        elif st == "XPASS":
            msg = f"{msg} — passes now: drop its \"known\" mark ({known})"
        print((f"\033[{col}m{st:<5}\033[0m" if col else f"{st:<5}") + f" {case['id']}: {msg}")
        if bad and (st == "FAIL" or a.v):
            for b in bad:
                print(f"        {b}")
        if a.v and got:
            print(f"        → {got}")
    total = sum(n.values())
    print(f"[usecases] {data.get('format', '?')}: {total} cases · ok {n['ok']} · known failures {n['known']} · "
          f"FAIL {n['FAIL']} · known now passing {n['XPASS']}")
    return 1 if n["FAIL"] or n["XPASS"] else 0


if __name__ == "__main__":
    sys.exit(main())
