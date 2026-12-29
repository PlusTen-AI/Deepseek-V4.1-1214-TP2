"""Anthropic's Messages API on the chat path (server/app.py: POST /v1/messages, POST /v1/messages/count_tokens): a
request becomes the chat endpoint's body (to_chat), which the chat endpoint's own preparation renders, encodes and submits
(app.py chat_begin — the same template, efforts and thinking budget, loop guard, P808 tool grammar, parser, scheduler,
cancel and limits), and the reply's events become Messages content blocks and stream events (Out). A request and the
chat request it converts to make the same engine calls, byte for byte (test_sched.py msgs). What Claude Code and the
Anthropic SDKs send (vLLM's, SGLang's and llama.cpp's Anthropic endpoints as references).

Request:
  system — a string or text blocks (joined by "\\n"; a block of Claude Code's x-anthropic-billing-header line left out,
    vLLM's: it changes every request) → the system message first
  messages — user / assistant, content a string or blocks:
    text → a text part; image (source base64 → a data: URL, url → its URL; a model that reads images) → an image_url
      part; document with a text source (or a content source of text blocks) → its text
    tool_result (user) → a tool message (tool_use_id → tool_call_id; its text blocks joined by "\\n"; is_error and
      tool_reference blocks not read), before the message's other blocks (vLLM's order); its images → a user message
      of those images after it (vLLM's: the template reads images in user messages)
    thinking (assistant) → the turn's reasoning_content (its signature not read: none is checked); redacted_thinking
      and an empty thinking block are dropped
    tool_use (assistant) → the turn's tool_calls (id, name, input dumped as the arguments)
    one text part → the message's content as a string, several (or images) → the list of parts (vLLM's)
  a role "system" message among them (Claude Code's reminders) → "<system>…</system>" text on the message before it
    when that is a user or tool one (SGLang's: the prefix before it stays), else on the leading system message, else a
    user message of its own
  tools — custom tools (type absent or "custom": name, description, input_schema → parameters, strict, defer_loading)
    → functions; an Anthropic-defined or server tool type (bash_*, text_editor_*, web_search_*, code_execution_*, …)
    is a 400 with the API's wording ("'<model>' does not support tool types: …"): this server runs no tool
  tool_choice auto / any (→ required) / tool {name} (→ named) / none; disable_parallel_tool_use → parallel_tool_calls
    false
  thinking enabled {budget_tokens} → thinking on with thinking_token_budget = budget_tokens (the server closes the
    thinking there); disabled / between_tools → effort none (thinking off); adaptive or absent → on, at
    output_config.effort (low … max: the chat endpoint's efforts and budgets) or the template's default; display is not
    read (the thinking comes back as text)
  output_config.format json_schema {schema} → response_format json_schema (what the chat endpoint serves)
  max_tokens (≥ 1; 0 — a cache fill only — and a missing one are a 400), stop_sequences → stop, temperature, top_p,
    top_k, stream; the chat endpoint's own min_p, seed, penalties, chat_template_kwargs, cache_salt pass as they are
  Taken without effect: metadata, cache_control (everywhere), service_tier, speed, context_management, inference_geo,
    diagnostics, the anthropic-version / anthropic-beta headers, ?beta=true. Refused (400): container, mcp_servers,
    a file source, a PDF document, a content block type this server does not read.
Response: id msg_…, content [thinking {thinking, signature ""}, text, tool_use {id toolu_…, name, input}] in reply
  order, stop_reason end_turn / tool_use / max_tokens / stop_sequence (stop_sequence: the string that ended it) /
  model_context_window_exceeded (the reply ran to the context's end, below its max_tokens), usage {input_tokens: the
  prompt's tokens not read again, cache_read_input_tokens: the ones reused (a slot's history continued, a prefix
  checkpoint), cache_creation_input_tokens 0, output_tokens, output_tokens_details.thinking_tokens}. The prompt's
  total = input + cache_read (the API's rule).
Stream (named SSE events): message_start (the engine's first output: the prompt's usage then known) → per block
  content_block_start / content_block_delta (text_delta, thinking_delta, input_json_delta; a thinking block's one
  signature_delta "" before its stop) / content_block_stop, index = the block's place in content → message_delta
  (stop_reason, stop_sequence, the whole usage) → message_stop; `event: ping` every app.PING_S without an event (before
  message_start too: a long prompt's read); an engine error mid-reply: `event: error`. A call the model's parser streams
  live (proto/stream.LiveCalls) opens its tool_use block at its header and sends each piece as an input_json_delta
  (joined: the call's arguments); a block opening closes the one before it; a call cut by max_tokens is closed with
  what went out. Errors: {"type": "error", "error": {type, message}} with the API's types (invalid_request_error,
  authentication_error, not_found_error, overloaded_error, api_error …); a prompt past the context:
  "prompt is too long: N tokens > M maximum" (Claude Code compacts on it)."""
import json
import re
import uuid

BILLING_HEADER = "x-anthropic-billing-header"  # (chat.BILLING_HEADER: vLLM drops this system text)
EXTRA = ("min_p", "seed", "repetition_penalty", "frequency_penalty", "presence_penalty", "chat_template_kwargs",
         "cache_salt")  # the chat endpoint's own fields a Messages request may carry (passed as they are)
CHOICE = {"auto": "auto", "any": "required", "none": "none"}
NO_THINK = ("disabled", "between_tools")
KIND = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error", 404: "not_found_error",
        413: "request_too_large", 429: "rate_limit_error", 499: "invalid_request_error", 500: "api_error",
        503: "overloaded_error", 529: "overloaded_error"}
ID_OK = re.compile(r"[^A-Za-z0-9_-]")


class Bad(ValueError):
    """a 400 naming its field"""

    def __init__(self, msg, param=None):
        super().__init__(msg)
        self.param = param


def error(code, msg):
    """the API's error body"""
    return {"type": "error", "error": {"type": KIND.get(code, "api_error"), "message": msg},
            "request_id": f"req_{uuid.uuid4().hex}"}


def _image(where, blk):
    """an image block → an image_url part (base64 → a data: URL, url → its URL); file → 400"""
    src = blk.get("source")
    t = src.get("type") if isinstance(src, dict) else None
    if t == "base64" and isinstance(src.get("data"), str):
        url = f"data:{src.get('media_type') or 'image/png'};base64,{src['data']}"
    elif t == "url" and isinstance(src.get("url"), str):
        url = src["url"]
    else:
        raise Bad(f"{where}: an image source must be base64 or url (file sources are unavailable on this server)",
                  "messages")
    return {"type": "image_url", "image_url": {"url": url}}


def _doc_text(where, blk):
    """a document block's text (a text source, or a content source of text blocks); others (PDF) → 400"""
    src = blk.get("source")
    t = src.get("type") if isinstance(src, dict) else None
    if t == "text" and isinstance(src.get("data"), str):
        return src["data"]
    if t == "content" and isinstance(src.get("content"), (str, list)):
        c = src["content"]
        return c if isinstance(c, str) else "\n".join(_texts(where, c))
    raise Bad(f"{where}: document sources other than text are unavailable on this server (no PDF reading)", "messages")


def _texts(where, blocks):
    """text blocks' texts (others in them refused)"""
    out = []
    for b in blocks:
        if isinstance(b, str):
            out.append(b)
        elif isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str):
            out.append(b["text"])
        else:
            raise Bad(f"{where}: only text blocks are read here", "messages")
    return out


def _result(where, blk):
    """a tool_result block → (its text, its images as image_url parts)"""
    c = blk.get("content")
    if c is None or isinstance(c, str):
        return c or "", []
    if not isinstance(c, list):
        raise Bad(f"{where}: tool_result content must be a string or an array of blocks", "messages")
    texts, imgs = [], []
    for j, p in enumerate(c):
        t = p.get("type") if isinstance(p, dict) else None
        w = f"{where}.content.{j}"
        if t == "text" and isinstance(p.get("text"), str):
            texts.append(p["text"])
        elif t == "image":
            imgs.append(_image(w, p))
        elif t == "document":
            texts.append(_doc_text(w, p))
        elif t == "search_result":
            texts.append("\n".join(_texts(w, p.get("content") or [])))
        elif t == "tool_reference":
            continue  # (tool search's reference: not read — a template may refuse it, vLLM #77928)
        else:
            raise Bad(f"{w}: tool_result block type {t!r} is unavailable on this server", "messages")
    return "\n".join(texts), imgs


def _content(parts):
    """one text part → the string; else the list of parts"""
    if len(parts) == 1 and parts[0]["type"] == "text":
        return parts[0]["text"]
    return parts


def _sys_texts(where, c):
    """system content (a string or text blocks) → its texts, the billing-header block left out"""
    if isinstance(c, str):
        texts = [c]
    elif isinstance(c, list):
        texts = _texts(where, c)
    else:
        raise Bad(f"{where} must be a string or an array of text blocks", "system")
    return [t for t in texts if t and not t.startswith(BILLING_HEADER)]


def _attach(out, text):
    """a system message among the messages → <system>…</system> on the message before it (module doc)"""
    w = f"<system>{text}</system>"
    last = out[-1] if out else None
    if last is not None and last["role"] == "tool":
        last["content"] = (last["content"] + "\n" if last["content"] else "") + w
    elif last is not None and last["role"] == "user":
        c = last["content"]
        last["content"] = ([{"type": "text", "text": c}] if isinstance(c, str) else list(c)) + [{"type": "text",
                                                                                                  "text": w}]
    elif last is not None and last["role"] == "system":
        last["content"] = last["content"] + "\n" + text
    else:
        out.append({"role": "user", "content": w})


def messages_of(b):
    """the request's system + messages → chat messages (the module's doc)"""
    out = []
    if b.get("system") is not None:
        st = _sys_texts("system", b["system"])
        if st:
            out.append({"role": "system", "content": "\n".join(st)})
    ms = b.get("messages")
    if not isinstance(ms, list) or not ms:
        raise Bad("messages: must be a non-empty array", "messages")
    for i, m in enumerate(ms):
        where = f"messages.{i}"
        if not isinstance(m, dict):
            raise Bad(f"{where}: must be an object", "messages")
        role, c = m.get("role"), m.get("content")
        if role == "system":
            st = _sys_texts(where, c)
            if st:
                if not out:
                    out.append({"role": "system", "content": "\n".join(st)})
                else:
                    _attach(out, "\n".join(st))
            continue
        if role not in ("user", "assistant"):
            raise Bad(f"{where}.role: must be user or assistant, got {role!r}", "messages")
        if isinstance(c, str):
            out.append({"role": role, "content": c})
            continue
        if not isinstance(c, list):
            raise Bad(f"{where}.content: must be a string or an array of content blocks", "messages")
        parts, calls, reasoning = [], [], []
        for j, blk in enumerate(c):
            w = f"{where}.content.{j}"
            t = blk.get("type") if isinstance(blk, dict) else None
            if t == "text":
                if not isinstance(blk.get("text"), str):
                    raise Bad(f"{w}: a text block needs a string text", "messages")
                if blk["text"]:
                    parts.append({"type": "text", "text": blk["text"]})
            elif t == "image" and role == "user":
                parts.append(_image(w, blk))
            elif t == "document" and role == "user":
                parts.append({"type": "text", "text": _doc_text(w, blk)})
            elif t == "tool_result" and role == "user":
                if not isinstance(blk.get("tool_use_id"), str):
                    raise Bad(f"{w}: tool_result needs its tool_use_id", "messages")
                txt, imgs = _result(w, blk)
                out.append({"role": "tool", "tool_call_id": blk["tool_use_id"], "content": txt})
                if imgs:
                    out.append({"role": "user", "content": imgs})
            elif t == "thinking" and role == "assistant":
                if isinstance(blk.get("thinking"), str) and blk["thinking"]:
                    reasoning.append(blk["thinking"])
            elif t == "redacted_thinking" and role == "assistant":
                continue  # (opaque: nothing the model can read)
            elif t == "tool_use" and role == "assistant":
                if not isinstance(blk.get("id"), str) or not isinstance(blk.get("name"), str):
                    raise Bad(f"{w}: tool_use needs an id and a name", "messages")
                inp = blk.get("input")
                calls.append({"id": blk["id"], "type": "function", "function": {
                    "name": blk["name"], "arguments": json.dumps(inp if inp is not None else {}, ensure_ascii=False)}})
            else:
                raise Bad(f"{w}: content block type {t!r} is unavailable in a {role} message on this server",
                          "messages")
        if role == "user":
            if parts:
                out.append({"role": "user", "content": _content(parts)})
            continue
        msg = {"role": "assistant", "content": _content(parts) if parts else ("" if not calls else None)}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if calls:
            msg["tool_calls"] = calls
        out.append(msg)
    return out


def tools_of(tools, served):
    """custom tools → chat functions; any other type → 400 (the API's wording)"""
    if not isinstance(tools, list):
        raise Bad("tools: must be an array", "tools")
    conv, other = [], []
    for j, t in enumerate(tools):
        if not isinstance(t, dict):
            raise Bad(f"tools.{j}: must be an object", "tools")
        kind = t.get("type")
        if kind not in (None, "custom"):
            other.append(str(kind))
            continue
        if not isinstance(t.get("name"), str):
            raise Bad(f"tools.{j}.name: Field required", "tools")
        sc = t.get("input_schema")
        if not isinstance(sc, dict):
            raise Bad(f"tools.{j}.input_schema: Field required (an object)", "tools")
        f = {"name": t["name"]}
        if t.get("description") is not None:
            f["description"] = t["description"]
        f["parameters"] = sc
        for k in ("strict", "defer_loading"):
            if t.get(k) is not None:
                f[k] = t[k]
        conv.append({"type": "function", "function": f})
    if other:
        raise Bad(f"'{served}' does not support tool types: {', '.join(other)}. This server runs no tool: send them "
                  "as custom tools with an input_schema", "tools")
    return conv


def to_chat(b, served, count=False):
    """A Messages request's parsed body → the chat endpoint's body. count: a count_tokens body (no max_tokens).
    Bad (a 400) for what is not served."""
    if not isinstance(b, dict):
        raise Bad("the request body must be a JSON object")
    for k in ("container", "mcp_servers"):
        if b.get(k) is not None:
            raise Bad(f"{k}: unavailable on this server (it runs no tool)", k)
    cb = {"messages": messages_of(b)}
    if not count:
        mt = b.get("max_tokens")
        if mt is None:
            raise Bad("max_tokens: Field required", "max_tokens")
        if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
            raise Bad(f"max_tokens: must be an integer of at least 1 on this server, got {mt!r}", "max_tokens")
        cb["max_tokens"] = mt
    if b.get("tools") is not None:
        conv = tools_of(b["tools"], served)
        if conv:  # (the chat endpoint refuses [])
            cb["tools"] = conv
    tc = b.get("tool_choice")
    if tc is not None:
        kind = tc.get("type") if isinstance(tc, dict) else None
        if kind in CHOICE:
            cb["tool_choice"] = CHOICE[kind]
        elif kind == "tool" and isinstance(tc.get("name"), str):
            cb["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
        else:
            raise Bad("tool_choice: type must be auto, any, tool (with a name) or none", "tool_choice")
        if kind != "none" and tc.get("disable_parallel_tool_use") is True:
            cb["parallel_tool_calls"] = False
    oc = b.get("output_config")
    if oc is not None and not isinstance(oc, dict):
        raise Bad("output_config: must be an object", "output_config")
    eff = (oc or {}).get("effort")
    th = b.get("thinking")
    kind = th.get("type") if isinstance(th, dict) else None
    if th is not None and kind not in ("enabled", "adaptive") + NO_THINK:
        raise Bad("thinking.type: must be enabled, adaptive, disabled or between_tools", "thinking")
    if kind in NO_THINK:
        cb["reasoning_effort"] = "none"
    else:
        if eff is not None:
            cb["reasoning_effort"] = eff
        if kind == "enabled":
            bt = th.get("budget_tokens")
            if isinstance(bt, bool) or not isinstance(bt, int) or bt < 0:
                raise Bad(f"thinking.budget_tokens: must be a non-negative integer, got {bt!r}", "thinking")
            cb["thinking_token_budget"] = bt
    fmt = (oc or {}).get("format")
    if fmt is not None:
        if not isinstance(fmt, dict) or fmt.get("type") != "json_schema" or not isinstance(fmt.get("schema"), dict):
            raise Bad("output_config.format: {\"type\": \"json_schema\", \"schema\": {…}}", "output_config")
        cb["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": fmt["schema"]}}
    ss = b.get("stop_sequences")
    if ss is not None:
        if not isinstance(ss, list) or any(not isinstance(s, str) for s in ss):
            raise Bad("stop_sequences: must be an array of strings", "stop_sequences")
        if ss:
            cb["stop"] = list(ss)
    for k in ("temperature", "top_p", "top_k") + EXTRA:
        if b.get(k) is not None:
            cb[k] = b[k]
    if b.get("stream") is not None and not isinstance(b["stream"], bool):
        raise Bad("stream: must be a boolean", "stream")
    if b.get("stream") and not count:
        cb["stream"] = True
    return cb


def tool_id(cid):
    """a call's id as the API's form: toolu_<the id's own part> ([A-Za-z0-9_-])"""
    cid = str(cid)
    return "toolu_" + ID_OK.sub("_", cid[len("chatcmpl-tool-"):] if cid.startswith("chatcmpl-tool-") else cid)


def usage_of(u):
    """the chat path's usage → the API's"""
    np = u["prompt_tokens"]
    cached = min(np, u["prompt_tokens_details"]["cached_tokens"])
    return {"input_tokens": np - cached, "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached,
            "output_tokens": u["completion_tokens"],
            "output_tokens_details": {"thinking_tokens": u["completion_tokens_details"]["reasoning_tokens"]}}


def _input(s):
    try:
        v = json.loads(s)
    except ValueError:
        return {}
    return v if isinstance(v, dict) else {}


class Out:
    """The chat path's reply events → content blocks and stream events. start(usage) → message_start; feed(kind, v) →
    the events of a reasoning / content piece, a live call's header or piece, or a tool call; end(finish, usage, stop,
    full) → the open block's closing events, message_delta, message_stop (msg: the whole message); fail(code, message)
    → an error event."""

    def __init__(self, mid, model):
        self.mid, self.model = mid, model
        self.blocks, self.open = [], None  # open: (kind "text" | "thinking" | "tool", its index)
        self.live, self.live_ids, self.ntool = {}, {}, 0  # live: the chat index → {"i", "buf", "args"}
        self.msg = None

    def message(self, usage, stop_reason=None, stop=None):
        return {"id": self.mid, "type": "message", "role": "assistant", "model": self.model,
                "content": [dict(x) for x in self.blocks], "stop_reason": stop_reason, "stop_sequence": stop,
                "usage": usage}

    def start(self, usage):
        return [{"type": "message_start", "message": dict(self.message(usage), content=[])}]

    def _start(self, block):
        ev = self._close()
        self.blocks.append(block)
        i = len(self.blocks) - 1
        self.open = (block["type"] if block["type"] != "tool_use" else "tool", i)
        empty = dict(block, **({"input": {}} if block["type"] == "tool_use" else {}))
        return ev + [{"type": "content_block_start", "index": i, "content_block": empty}]

    def _close(self):
        if self.open is None:
            return []
        kind, i = self.open
        self.open = None
        ev = []
        if kind == "thinking":  # (we sign nothing: one empty signature, as llama.cpp / LiteLLM)
            ev.append({"type": "content_block_delta", "index": i, "delta": {"type": "signature_delta",
                                                                             "signature": ""}})
        elif kind == "tool":
            L = next((x for x in self.live.values() if x["i"] == i), None)
            if L is not None:  # (a live call: its input as it went out — the parse's when that is no object)
                L["closed"] = True
                v = _input(L["buf"])
                self.blocks[i]["input"] = v if v or L.get("args") is None else _input(L["args"])
        ev.append({"type": "content_block_stop", "index": i})
        return ev

    def _delta(self, i, d):
        return {"type": "content_block_delta", "index": i, "delta": d}

    def feed(self, kind, v):
        if kind in ("reasoning", "content"):
            if not v:
                return []
            k = "thinking" if kind == "reasoning" else "text"
            ev = []
            if self.open is None or self.open[0] != k:
                ev = self._start({"type": "thinking", "thinking": "", "signature": ""} if k == "thinking" else
                                 {"type": "text", "text": ""})
            i = self.open[1]
            self.blocks[i][k] += v
            ev.append(self._delta(i, {"type": "thinking_delta", "thinking": v} if k == "thinking" else
                                  {"type": "text_delta", "text": v}))
            return ev
        if kind == "tool_delta":
            return self._live(v)
        if kind == "tool":
            self.ntool += 1
            f = v["function"]
            if v["id"] in self.live_ids:
                L = self.live[self.live_ids.pop(v["id"])]
                L["args"] = f["arguments"]
                if not L.get("closed"):
                    ev = self._close()
                    return ev
                return []
            ev = self._start({"type": "tool_use", "id": tool_id(v["id"]), "name": f["name"],
                              "input": _input(f["arguments"])})
            i = self.open[1]
            ev.append(self._delta(i, {"type": "input_json_delta", "partial_json": f["arguments"]}))
            return ev + self._close()
        return []

    def _live(self, v):
        """a live call's delta (proto/stream.LiveCalls): the header opens its tool_use block, a piece is an
        input_json_delta; a whole call's delta (arguments not "") is not read — its "tool" event makes the block"""
        f, ci = v.get("function") or {}, v.get("index")
        if "id" in v:
            if f.get("arguments") != "" or ci in self.live:
                return []
            ev = self._start({"type": "tool_use", "id": tool_id(v["id"]), "name": f.get("name"), "input": {}})
            self.live[ci], self.live_ids[v["id"]] = {"i": self.open[1], "buf": ""}, ci
            return ev
        L, piece = self.live.get(ci), f.get("arguments") or ""
        if L is None or L.get("closed") or not piece:
            return []
        L["buf"] += piece
        return [self._delta(L["i"], {"type": "input_json_delta", "partial_json": piece})]

    def end(self, finish, usage, stop=None, full=False):
        """the reply's end (the chat path's finish reason, its usage, the stop string that ended it, whether it ran to
        the context's end) → the closing events; self.msg the message"""
        ev = self._close()
        if finish == "length":
            reason = "model_context_window_exceeded" if full else "max_tokens"
        elif self.ntool:
            reason = "tool_use"
        elif stop is not None:
            reason = "stop_sequence"
        else:
            reason = "end_turn"
        stop = stop if reason == "stop_sequence" else None
        self.msg = self.message(usage, reason, stop)
        return ev + [{"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": stop},
                      "usage": usage}, {"type": "message_stop"}]

    def fail(self, code, msg):
        self.open = None
        return [{"type": "error", "error": {"type": KIND.get(code, "api_error"), "message": msg}}]


def sse(e):
    return f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"


PING = sse({"type": "ping"})
