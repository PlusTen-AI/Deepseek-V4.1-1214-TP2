#!/usr/bin/env python3
"""test_front.py — the HTTP front's request checks and the server's small helpers, without a GPU (the fake engine and
test_sched.py's stand-ins for fastapi and the chat module; Python ≥ 3.11, stdlib). python3 server/test_front.py →
exit 0 = every check passed.
  ids      /v1/completions token ids: an empty prompt ([] or text that encodes to none), an id < 0, ≥ vocab or past
           int32 — also with prompt_logprobs / echo + logprobs — are a 400 before anything is queued; /detokenize the
           same; the server keeps serving
  fields   suffix, echo without logprobs, min_tokens > max_tokens, out-of-vocabulary stop_token_ids / logit_bias ids:
           400 (neutral values pass); a list of prompts: one is served as that prompt, several are a 400;
           stop_token_ids ends the reply at that token (not in the text, finish "stop")
  stop     /v1/completions `stop`: the text ends before the stop string (not returned), finish "stop" — streamed and not
  patches  settings.patches_env: serve.local.toml's [patches] < XX_PATCHES in the environment < --set
  url      mediaurl.get: data: URLs, server.fetch_urls off, a loopback / private host refused before any connection
  keys     server.api_key with several keys: a missing / wrong key → 401 (nothing reaches the app), each right key
           → its own caller in the scope (app.CALLER, never the key itself), no key set → no caller; /health needs
           none
  store    /v1/responses' Store: the buffer taken at start and never grown; a record back as kept, only for its caller;
           older than the seconds → gone; written round the buffer oldest-first (2,000 records of random sizes: every
           record still listed decodes to itself); larger than the buffer → not kept; the index's bound
  respmap  responses.to_chat on Codex / Agents SDK shapes: text.format → response_format, ultra / persistent → max,
           hosted tools dropped, a namespace flat (<ns>__<name>), a custom tool a one-string function"""
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_sched as T  # noqa: E402  (its stand-ins: names, media, the fake engine, _app)

FAILS = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


class _Detok:
    """the stand-in incremental detokeniser (the stand-in chat's text: each id and a space)"""

    def __init__(self, chat):
        self.chat = chat

    def add(self, ids):
        return self.chat.decode(ids)

    def flush(self):
        return ""


def _post(app, b, path="/v1/completions"):
    return asyncio.run(app.routes[path](T._HttpReq(b)))


def _status(resp):
    return getattr(resp, "status_code", 200)


def _msg(resp):
    body = getattr(resp, "body", None)
    return body.get("error", {}).get("message", "") if isinstance(body, dict) else ""


def _sse(resp):
    """a stand-in StreamingResponse's events → [chunk dict]"""
    async def run():
        return [x async for x in resp.body]
    return [json.loads(x[6:]) for x in asyncio.run(run()) if x.startswith("data: {")]


def scene_ids_fields_stop():
    P = T.text(60, 71)
    with T._app(T._TextParser) as A:
        A.Detok = _Detok
        R = T.Run(slots=2, block=4)
        app = A.build(T._IdChat(), R.s, "fake/model", 8192, vocab=T.fake_engine.VOCAB)
        V = T.fake_engine.VOCAB
        for name, b, text in (
                ("empty ids", {"prompt": [], "max_tokens": 2}, "cannot be empty"),
                ("empty text", {"prompt": "", "max_tokens": 2}, "cannot be empty"),
                ("id = vocab", {"prompt": P + [V], "max_tokens": 2}, f"Token id {V} is out of vocabulary"),
                ("id < 0", {"prompt": [-1] + P, "max_tokens": 2}, "Token id -1 is out of vocabulary"),
                ("id past int32", {"prompt": P + [1 << 31], "max_tokens": 2}, "out of vocabulary"),
                ("a float id", {"prompt": P + [3.0], "max_tokens": 2}, "integer token ids"),
                ("prompt_logprobs", {"prompt": P + [V + 5], "max_tokens": 1, "prompt_logprobs": 1}, "out of vocabulary"),
                ("echo + logprobs", {"prompt": [V] + P, "max_tokens": 1, "echo": True, "logprobs": 1},
                 "out of vocabulary"),
                ("stop_token_ids id = vocab", {"prompt": P, "max_tokens": 2, "stop_token_ids": [V]}, "out of vocabulary"),
                ("stop_token_ids not ids", {"prompt": P, "max_tokens": 2, "stop_token_ids": ["5"]}, "integer token ids"),
                ("min_tokens > max_tokens", {"prompt": P, "max_tokens": 2, "min_tokens": 3},
                 "min_tokens must be less than or equal to max_tokens=2"),
                ("min_tokens < 0", {"prompt": P, "max_tokens": 2, "min_tokens": -1}, "greater than or equal to 0"),
                ("logit_bias id = vocab", {"prompt": P, "max_tokens": 2, "logit_bias": {str(V): 3}}, "out-of-vocab"),
                ("logit_bias key", {"prompt": P, "max_tokens": 2, "logit_bias": {"x": 3}}, "keys must be token ids"),
                ("suffix", {"prompt": P, "max_tokens": 2, "suffix": "x"}, "suffix"),
                ("echo alone", {"prompt": P, "max_tokens": 2, "echo": True}, "echo without logprobs"),
                ("two prompts", {"prompt": ["1 2", "3 4"], "max_tokens": 2}, "a list of 2 prompts"),
                ("a dict prompt", {"prompt": {"a": 1}, "max_tokens": 2}, "prompt must be"),
                ("stop not str", {"prompt": P, "max_tokens": 2, "stop": [1]}, "stop must be")):
            resp = _post(app, b)
            check(_status(resp) == 400 and text in _msg(resp), f"ids/fields {name}: {_status(resp)} {_msg(resp)!r:.90}")
        resp = _post(app, {"tokens": [0, V]}, "/detokenize")
        check(_status(resp) == 400 and "out of vocabulary" in _msg(resp), f"detokenize id = vocab: {_status(resp)}")
        resp = _post(app, {"tokens": [-3]}, "/detokenize")
        check(_status(resp) == 400, f"detokenize id < 0: {_status(resp)}")
        # still serving; neutral values and the one-prompt list forms answer as the plain prompt
        a = _post(app, {"prompt": P, "max_tokens": 6, "temperature": 0})
        ok = isinstance(a, dict) and a["usage"]["completion_tokens"] == 6
        check(ok, f"a plain request after the refusals: {a if not ok else a['choices'][0]['finish_reason']}")
        for name, b in (("neutral fields", {"prompt": P, "stop_token_ids": [], "min_tokens": 0, "logit_bias": {}}),
                        ("[ids]", {"prompt": [P]}),
                        ("[text]", {"prompt": [" ".join(map(str, P))]}),
                        ("text", {"prompt": " ".join(map(str, P))})):
            x = _post(app, dict(b, max_tokens=6, temperature=0))
            check(isinstance(x, dict) and x["choices"][0]["text"] == a["choices"][0]["text"],
                  f"{name}: {x['choices'][0]['text'] if isinstance(x, dict) else (_status(x), _msg(x))!r:.80}")
        # stop: the reply's 3rd token's text (each token's text is "<id> ")
        toks = a["choices"][0]["text"].split()
        s = f"{toks[2]} "
        x = _post(app, {"prompt": P, "max_tokens": 6, "temperature": 0, "stop": [s, "never"]})
        want = "".join(f"{t} " for t in toks[:2])
        check(isinstance(x, dict) and x["choices"][0]["text"] == want and x["choices"][0]["finish_reason"] == "stop",
              f"stop: {x['choices'][0] if isinstance(x, dict) else _msg(x)!r:.120} (want {want!r}, stop)")
        y = _post(app, {"prompt": P, "max_tokens": 6, "temperature": 0, "stop": s, "stream": True})
        ev = _sse(y)
        txt = "".join(c["choices"][0]["text"] for c in ev if c.get("choices"))
        fin = [c["choices"][0]["finish_reason"] for c in ev if c.get("choices") and c["choices"][0]["finish_reason"]]
        check(txt == want and fin == ["stop"], f"stop streamed: {txt!r} {fin} (want {want!r}, ['stop'])")
        z = _post(app, {"prompt": P, "max_tokens": 6, "temperature": 0, "stop": "no such text"})
        check(isinstance(z, dict) and z["choices"][0]["text"] == a["choices"][0]["text"] and
              z["choices"][0]["finish_reason"] == "length", f"a stop that never comes: {z['choices'][0]!r:.120}")
        # stop_token_ids: the reply's 3rd token ends it (not in the text), finish stop; usage counts it (vLLM's)
        x = _post(app, {"prompt": P, "max_tokens": 6, "temperature": 0, "stop_token_ids": [int(toks[2]), 7]})
        check(isinstance(x, dict) and x["choices"][0]["text"] == want and x["choices"][0]["finish_reason"] == "stop"
              and x["usage"]["completion_tokens"] == 3,
              f"stop_token_ids: {x['choices'][0] if isinstance(x, dict) else _msg(x)!r:.120} (want {want!r}, stop)")
        R.stop()


def scene_patches():
    import settings
    saved = settings.env_prefix
    settings.env_prefix = lambda root=None: "FAKE"
    import shutil
    import tempfile
    root = tempfile.mkdtemp(prefix="test_front_patches_")
    try:
        # a model root: the common serve.toml, a patches.def of two FAKE patches, a serve.local.toml with [patches]
        shutil.copy(os.path.join(settings.REPO, "serve.toml"), root)
        os.makedirs(os.path.join(root, "engine", "src", "model"))
        with open(os.path.join(root, "engine", "src", "model", "patches.def"), "w") as f:
            f.write("FAKE_PATCH(125, kv_pool, false, \"\")\nFAKE_PATCH(168, copy_draft, true, \"\")\n")
        with open(os.path.join(root, "serve.local.toml"), "w") as f:
            f.write("[patches]\nkv_pool = true\ncopy_draft = false\n")
        sets = ["patches.copy_draft=false"]
        s = settings.load(root, sets, {})
        check(s["patches"] == {"kv_pool": True, "copy_draft": False},
              f"load: serve.local.toml's [patches] in the settings: {s['patches']}")
        v = settings.patches_env(s, root, sets, {"FAKE_PATCHES": "+copy_draft,-kv_pool"})
        check(v == "+kv_pool,+copy_draft,-kv_pool,-copy_draft",
              f"patches_env order (files, environment, --set; the last word wins): {v}")
        f1 = settings.patches_env(settings.load(root, [], {}), root, [], {})
        check(f1 == "+kv_pool,-copy_draft", f"serve.local.toml's [patches] alone reach XX_PATCHES: {f1!r}")
        last = {}
        for w in v.split(","):
            last[w[1:]] = w[0] == "+"
        check(last == {"kv_pool": False, "copy_draft": False}, f"the engine's reading: {last}")
    finally:
        settings.env_prefix = saved
        shutil.rmtree(root, ignore_errors=True)


def scene_url():
    import mediaurl
    saved = mediaurl.URLS
    try:
        check(mediaurl.get("data:image/png;base64,QUJD", 16, 1.0) == b"ABC", "data: base64")
        check(mediaurl.get("data:text/plain,a%20b", 16, 1.0) == b"a b", "data: percent-encoded")
        for name, url, cap, on, text in (("too large", "data:x;base64,QUJDREVGR0g=", 4, True, "larger than"),
                                         ("off", "http://example.com/a.png", 16, False, "server.fetch_urls"),
                                         ("loopback", "http://127.0.0.1/a.png", 16, True, "not a public address"),
                                         ("private", "https://10.1.2.3/a.png", 16, True, "not a public address"),
                                         ("link-local", "http://169.254.169.254/x", 16, True, "not a public address"),
                                         ("scheme", "ftp://example.com/a", 16, True, "http(s) or data:")):
            mediaurl.URLS = on
            try:
                mediaurl.get(url, cap, 1.0)
                check(False, f"url {name}: fetched")
            except ValueError as e:
                check(text in str(e), f"url {name}: {e}")
    finally:
        mediaurl.URLS = saved


def scene_keys():
    with T._app(T._TextParser) as A:
        seen = []

        async def inner(scope, receive, send):
            seen.append(dict(scope))

        async def go(front, path, auth=None):
            sent = []

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(m):
                sent.append(m)
            hdr = [(b"authorization", auth.encode())] if auth is not None else []
            await front({"type": "http", "path": path, "headers": hdr}, receive, send)
            return next((m["status"] for m in sent if m["type"] == "http.response.start"), None)

        f = A.Front("k1, k2")
        f.app, f.state = inner, "ready"
        for name, path, auth, want in (("no key", "/v1/responses", None, 401),
                                       ("wrong key", "/v1/models", "Bearer k3", 401),
                                       ("a key's prefix", "/v1/models", "Bearer k", 401),
                                       ("k1", "/v1/responses", "Bearer k1", None),
                                       ("k2", "/v1/responses", "Bearer k2", None),
                                       ("health", "/health", None, None)):
            n = len(seen)
            got = asyncio.run(go(f, path, auth))
            check(got == want and (len(seen) == n + 1) == (want is None), f"keys {name}: {got} (want {want})")
        c1, c2, ch = (seen[i].get(A.CALLER) for i in (0, 1, 2))
        check(c1 and c2 and c1 != c2 and "k1" not in c1 and ch is None,
              f"keys: each key its own caller, not the key itself ({c1}, {c2}); /health none ({ch})")
        f = A.Front("")
        f.app, f.state = inner, "ready"
        check(asyncio.run(go(f, "/v1/responses", "Bearer anything")) is None and A.CALLER not in seen[-1],
              "no api_key: every caller one space (no caller in the scope)")


def scene_store():
    import random
    import time as tm

    import responses as R
    s = R.Store(1, 3600)
    check(len(s.buf) == 1 << 20 and s.most == 64, f"store: buffer {len(s.buf)}, index bound {s.most}")
    resp = {"id": "resp_a", "output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]}
    check(s.put("resp_a", "c1", [{"role": "user", "content": "q"}], resp), "store: kept")
    check(s.get("resp_a", "c1") == {"input": [{"role": "user", "content": "q"}], "response": resp},
          "store: back as kept")
    check(s.get("resp_a", "c2") is None and s.get("resp_a", "") is None and s.get("resp_b", "c1") is None,
          "store: another caller, no caller, an unknown id → None")
    check(s.history("resp_a", "c1") == [{"role": "user", "content": "q"}] + resp["output"], "store: history")
    t, now = R.time, [tm.monotonic()]
    R.time = type("Clock", (), {"monotonic": staticmethod(lambda: now[0])})
    try:
        s2 = R.Store(1, 10)
        s2.put("old", "c", [], {"output": []})
        now[0] += 5
        s2.put("new", "c", [], {"output": []})
        now[0] += 6
        check(s2.get("old", "c") is None and s2.get("new", "c") is not None, "store: older than the seconds → gone")
    finally:
        R.time = t
    s3 = R.Store(64 / 1024, 3600)  # 64 KiB: records written round it
    s3.most = 1 << 20  # (the bytes bound alone: records go when written over)
    rg, keep = random.Random(5), {}
    for i in range(2000):
        txt = "".join(chr(rg.randrange(32, 127)) for _ in range(rg.randrange(10, 3000)))
        keep[f"r{i}"] = txt
        s3.put(f"r{i}", "c", [], {"output": [txt]})
    ids = list(s3.idx)
    ok = all(s3.get(k, "c")["response"]["output"] == [keep[k]] for k in ids)
    newest = [f"r{i}" for i in range(1990, 2000)]
    check(ok and ids == sorted(ids, key=lambda k: int(k[1:])) and all(k in s3.idx for k in newest) and
          len(s3.buf) == 64 * 1024 and sum(s3.idx[k][2] for k in ids) <= len(s3.buf),
          f"store: round the buffer — {len(ids)} kept (the newest {ids[-1]}), each decodes to itself: {ok}")
    big = "".join(chr(rg.randrange(32, 127)) for _ in range(200000))
    check(not s3.put("big", "c", [], {"output": [big]}) and s3.get("big", "c") is None and
          s3.get(ids[-1], "c") is not None, "store: a record larger than the buffer → not kept, the others stay")
    s0 = R.Store(0, 3600)
    check(not s0.put("x", "c", [], {"output": []}) and s0.get("x", "c") is None, "store: 0 MiB keeps none")


def scene_respmap():
    """responses.to_chat on the shapes Codex / the Agents SDK send: text.format → the chat endpoint's response_format,
    Codex's ultra / persistent → max, the tools the model is shown (hosted ones dropped, a namespace flat, a custom tool
    a one-string function)"""
    import responses as R
    sch = {"type": "object", "properties": {"a": {"type": "string"}}}
    for fmt, want in (({"type": "json_schema", "name": "final_output", "schema": sch, "strict": True},
                       {"type": "json_schema", "json_schema": {"name": "final_output", "schema": sch, "strict": True}}),
                      ({"type": "json_object"}, {"type": "json_object"}), ({"type": "text"}, None)):
        cb, _ = R.to_chat({"input": "x", "text": {"format": fmt, "verbosity": "low"}})
        check(cb.get("response_format") == want, f"respmap text.format {fmt['type']}: {cb.get('response_format')}")
    for e, want in (("ultra", "max"), ("persistent", "max"), ("xhigh", "xhigh"), ("none", "none")):
        cb, _ = R.to_chat({"input": "x", "reasoning": {"effort": e}})
        check(cb.get("reasoning_effort") == want, f"respmap effort {e} → {cb.get('reasoning_effort')}")
    fn = {"type": "function", "name": "f", "parameters": {"type": "object"}}
    cb, _ = R.to_chat({"input": "x", "tools": [fn, {"type": "web_search"}, {"type": "mcp", "server_label": "s"},
                                               {"type": "namespace", "name": "ns", "tools": [dict(fn, name="g")]},
                                               {"type": "custom", "name": "c", "description": "d"},
                                               {"type": "file_search"}, {"type": "image_generation"}]})
    got = [(t["function"]["name"], t["function"].get("parameters")) for t in cb["tools"]]
    check(got == [("f", {"type": "object"}), ("ns__g", {"type": "object"}), ("c", R.CUSTOM_PARAMS)],
          f"respmap tools: {got}")
    cb, _ = R.to_chat({"input": "x", "tools": [{"type": "web_search"}], "tool_choice": "auto"})
    check("tools" not in cb and cb["tool_choice"] == "auto", f"respmap only hosted tools: {cb}")
    check(R.out_names({"tools": [{"type": "namespace", "name": "ns", "tools": [dict(fn, name="g")]},
                                 {"type": "custom", "name": "c"}]}) == ({"ns__g": ("ns", "g")}, {"c"}),
          "respmap out_names")


if __name__ == "__main__":
    for f in (scene_ids_fields_stop, scene_patches, scene_url, scene_keys, scene_store, scene_respmap):
        f()
    print(f"{'FAIL' if FAILS else 'ok'} · {len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)
