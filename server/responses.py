"""OpenAI Responses API on the chat path (server/app.py: POST /v1/responses, GET /v1/responses/{id}): a request's
input becomes the chat endpoint's body (to_chat), which the chat endpoint's own preparation renders, encodes and submits
(app.py chat_begin — the same template, efforts and thinking budget, loop guard, P808 tool grammar, parser, scheduler,
cancel and limits), and the reply's events become Responses output items and stream events (Out). A request and the
chat request it converts to make the same engine calls, byte for byte (test_sched.py resp).

Input: a string (one user message) or a list of items —
  message (type "message", or an item with a role): user / system / developer / assistant, content a string or parts
    input_text / output_text / refusal / input_image (image_url: an http(s) or data: URL, for a model that reads
    images); an assistant message of one text part is its text (as a chat client sends the reply back)
  function_call → the assistant turn's tool_calls (call_id → id, name — <namespace>__<name> with a namespace —,
    arguments as sent); custom_tool_call → the same, its input as the arguments {"input": …}
  function_call_output / custom_tool_call_output → a tool message (call_id → tool_call_id, output: a string or
    input_text / input_image parts)
  reasoning → the assistant turn's reasoning_content (its content's reasoning_text parts; summary and
    encrypted_content are not read)
  hosted tools' calls a client sends back (a handoff's history from another server): those that hold their result —
    mcp_call (<server_label>__<name>), code_interpreter_call (its logs), local_shell_call / shell_call /
    apply_patch_call with their *_output items — a tool call and a tool message; those that do not (web_search_call,
    file_search_call, image_generation_call, computer_call(_output), tool_search_*, item_reference, compaction,
    configuration_update, mcp_list_tools, mcp_approval_*) are dropped (a debug log line).
  The reasoning, message and call items between two other items are one assistant turn, as the chat endpoint returns
  it (reasoning, content, tool calls). instructions → a system message first (not carried by previous_response_id:
  OpenAI's rule).
Tools (vLLM's rules): function as sent (name, description, parameters, strict); namespace → its function tools, each
named <namespace>__<name> for the model, the output's calls split back into namespace + name (Codex routes by both);
custom (freeform) → a function of one string `input`, the output's call a custom_tool_call item; every other type
(web_search, file_search, mcp, code_interpreter, image_generation, computer, shell, local_shell, apply_patch,
tool_search …) is dropped with a debug log line — this server runs no tool (no web search, no remote MCP): tools run on
the client, as its function tools. tool_choice none / auto / required / {"type": "function" | "custom", "name"}; a
hosted one or allowed_tools is a 400.
Fields: max_output_tokens → max_tokens, temperature, top_p, stream, parallel_tool_calls, reasoning.effort →
reasoning_effort (the chat endpoint's efforts none … max, the same levels and budgets; Codex's ultra / persistent →
max), text.format json_object / json_schema → the chat endpoint's response_format (what it serves), include
message.output_text.logprobs → logprobs true with top_logprobs (0 … 20; without that include none are returned:
vLLM's rule) — the engine's tok_lp records, refused as the chat endpoint refuses logprobs. The chat endpoint's own
fields pass through as they are (EXTRA: top_k, min_p, seed, penalties, stop, cache_salt, ignore_eos,
thinking_token_budget, chat_template_kwargs, reasoning_effort, and vLLM's logit_bias, stop_token_ids, min_tokens).
background: true (TensorFold's responses_background.zig, vLLM's the same): the response at once with status queued, its
turn run on after the POST returns (app.py), GET /v1/responses/{id} polls it (queued / in_progress, then the stored
response), POST /v1/responses/{id}/cancel stops it (status cancelled); it needs store (a 400 with store false) and no
stream (a 400, as TensorFold); 64 at once on the server, 16 an API key (TensorFold's Limits: a 429 past them).
Refused with 400: conversation, prompt (stored prompt templates), file / audio inputs, truncation "auto" (TensorFold
refuses it too, responses_translate.zig:344: a prompt past the context is a 400), an unknown item type. Taken without effect: metadata, user, service_tier, safety_identifier,
prompt_cache_key, client_metadata, max_tool_calls (hosted tools'), text.verbosity, reasoning.summary, include's other
values (reasoning.encrypted_content: the reasoning comes back as text). `model` is not checked (as the chat endpoint).

Output: reasoning (content [reasoning_text]), message (content [output_text]), function_call (call_id, name, namespace
for a namespace tool, arguments) and custom_tool_call (call_id, name, input) items in reply order; status completed, or
incomplete (max_output_tokens) when the reply was cut at its length. Log-probabilities (asked): an output_text part's
logprobs are its tokens' entries in the chat endpoint's form (token, logprob, bytes, top_logprobs) — a piece of text
takes the tokens that came with it, the tokens of reasoning text none (a token batch that ends the reasoning and
starts the answer goes with the answer); streamed, each output_text.delta carries its piece's and output_text.done the
part's. Streamed: named SSE events — response.created,
response.in_progress, per item output_item.added, content_part.added, reasoning_text.delta / output_text.delta
(function_call_arguments.delta, custom_tool_call_input.delta), their .done, content_part.done, output_item.done, then
response.completed / response.incomplete; an engine error mid-reply: an error event and response.failed. Every event
has its sequence_number. A call the model's parser streams live (proto/stream.LiveCalls: the chat stream's header and
argument pieces — Mia's 0048, TensorFold's tool streamer) opens its item at its header and sends each piece as it
comes (a custom call: its input's text, decoded); the parse's call then closes it (.done with what went out — the
pieces join to the parse's arguments); one the parse never returns (refused, cut) closes as incomplete at the end.

Store (store true, OpenAI's default): the response and its history (the chain's input items and its output) kept in
rank 0's memory — GET /v1/responses/{id}, and previous_response_id puts that history before the request's input.
Each API key of server.api_key keeps its own (another key's id: 404, as one that is not there); without a key every
caller shares one space. Store: one buffer of server.responses_store_mib taken at start (before the KV pool: the
server's memory does not grow with it), records written round it oldest-first, each kept at most
server.responses_store_seconds; a record larger than the buffer is not kept (store false in the response). A restart
loses them all."""
import json
import logging
import threading
import time
import uuid
import zlib
from collections import OrderedDict

# the chat endpoint's own fields a Responses request may carry (passed as they are)
EXTRA = ("top_k", "min_p", "seed", "repetition_penalty", "frequency_penalty", "presence_penalty", "stop", "cache_salt",
         "ignore_eos", "thinking_token_budget", "thinking_budget", "chat_template_kwargs", "reasoning_effort",
         "logit_bias", "stop_token_ids", "min_tokens")
LP_INCLUDE = "message.output_text.logprobs"
TEXT_PARTS = ("input_text", "output_text", "text")
PAGE = 4096
LOG = logging.getLogger("plus.responses")  # (debug lines: what a request's tools and items lost)
NS_SEP = "__"  # a namespace tool's function as <namespace>__<name> (vLLM's)
FN_KEYS = ("name", "description", "parameters", "strict")
CUSTOM_KEY = "input"  # a custom (freeform) tool as a function of this one string (vLLM's shim)
CUSTOM_PARAMS = {"type": "object", "properties": {CUSTOM_KEY: {"type": "string", "description": "The freeform text "
                                                               "payload for this tool."}},
                 "required": [CUSTOM_KEY], "additionalProperties": False}
EFFORT_TOP = {"ultra": "max", "persistent": "max"}  # (Codex's efforts past max: the chat endpoint's top level)
# input items read as a call / a call's result (the hosted tools' calls a client sends back, e.g. a handoff's history)
CALL_ITEMS = ("function_call", "custom_tool_call", "mcp_call", "code_interpreter_call", "local_shell_call",
              "shell_call", "apply_patch_call")
RESULT_ITEMS = ("function_call_output", "custom_tool_call_output", "local_shell_call_output", "shell_call_output",
                "apply_patch_call_output")
# input items dropped: hosted calls whose result the model cannot read (and bookkeeping items)
DROP_ITEMS = ("web_search_call", "file_search_call", "image_generation_call", "computer_call", "computer_call_output",
              "tool_search_call", "tool_search_output", "item_reference", "compaction", "configuration_update",
              "mcp_list_tools", "mcp_approval_request", "mcp_approval_response")


class Bad(ValueError):
    """a 400 naming its field"""

    def __init__(self, msg, param=None):
        super().__init__(msg)
        self.param = param


def _content(where, role, c):
    """an item's content → the chat message's: a string as it is; parts as chat parts (input_text / output_text →
    text, refusal, input_image → image_url); an assistant's one text part → its text"""
    if c is None:
        return None
    if isinstance(c, str):
        return c
    if not isinstance(c, list):
        raise Bad(f"{where}: content must be a string or an array of content parts", "input")
    out = []
    for p in c:
        t = p.get("type") if isinstance(p, dict) else None
        if t in TEXT_PARTS:
            if not isinstance(p.get("text"), str):
                raise Bad(f"{where}: a {t} part needs a string text", "input")
            out.append({"type": "text", "text": p["text"]})
        elif t == "refusal":
            out.append({"type": "refusal", "refusal": p.get("refusal")})
        elif t == "input_image":
            u = p.get("image_url")
            if not isinstance(u, str) or not u:
                raise Bad(f"{where}: input_image needs an image_url (an http(s) or data: URL; file_id is unavailable "
                          "on this server)", "input")
            img = {"url": u}
            if p.get("detail") is not None:
                img["detail"] = p["detail"]
            out.append({"type": "image_url", "image_url": img})
        else:
            raise Bad(f"{where}: content part type {t!r} is unavailable on this server (text and images)", "input")
    if role == "assistant" and len(out) == 1 and out[0]["type"] == "text":
        return out[0]["text"]
    return out


def flat(ns, name):
    """a namespace tool's name as the model sees it (vLLM's rule: <namespace>__<name>)"""
    return f"{ns}{NS_SEP}{name}" if ns else name


def _args(x):
    """a hosted call's arguments as the chat tool call's: a JSON string as it is, anything else dumped"""
    return x if isinstance(x, str) else json.dumps(x if x is not None else {}, ensure_ascii=False)


def _out_text(where, x):
    """a hosted call's result as a tool message's content: a string as it is, parts as parts, anything else dumped"""
    if x is None or isinstance(x, str):
        return x or ""
    if isinstance(x, list) and all(isinstance(p, dict) and p.get("type") in TEXT_PARTS + ("input_image",) for p in x):
        return _content(where, "tool", x)
    return json.dumps(x, ensure_ascii=False)


def _ci_text(outputs):
    """code_interpreter_call outputs → their logs (an image as [image])"""
    return "\n".join(o.get("logs", "") if o.get("type") == "logs" else "[image]"
                      for o in (outputs or []) if isinstance(o, dict))


def messages(items):
    """Responses input items → chat messages (the module's doc)"""
    out, cur, after = [], None, []  # cur: the assistant turn being gathered; after: its calls' own results

    def flush():
        nonlocal cur
        if cur is not None:
            out.append(cur)
            cur = None
        out.extend(after)
        after.clear()

    def call(cid, name, args, result=None):
        """a call into the assistant turn (its result, when the item holds it, as a tool message after the turn)"""
        nonlocal cur
        cur = cur or {"role": "assistant", "content": None}
        cur.setdefault("tool_calls", []).append({"id": cid, "type": "function",
                                                 "function": {"name": name, "arguments": args}})
        if result is not None:
            after.append({"role": "tool", "tool_call_id": cid, "content": result})

    def result(cid, content):
        flush()
        out.append({"role": "tool", "tool_call_id": cid, "content": content})

    dropped = []
    for i, it in enumerate(items):
        where = f"input[{i}]"
        if not isinstance(it, dict):
            raise Bad(f"{where} must be an object", "input")
        t = it.get("type", "message" if "role" in it else None)
        # (a call's id: its call_id — the items that hold no call_id are known by their id)
        cid = it.get("call_id") or (it.get("id") if t in ("mcp_call", "code_interpreter_call",
                                                           "local_shell_call_output") else None)
        if t in CALL_ITEMS + RESULT_ITEMS and not isinstance(cid, str):
            raise Bad(f"{where}: {t} needs its call_id", "input")
        if t == "message":
            role = it.get("role")
            if role not in ("user", "system", "developer", "assistant"):
                raise Bad(f"{where}: role must be user, system, developer or assistant, got {role!r}", "input")
            c = _content(where, role, it.get("content"))
            if role != "assistant":
                flush()
                out.append({"role": role, "content": c})
                continue
            if cur is not None and ("content" in cur and cur["content"] is not None or cur.get("tool_calls")):
                flush()
            cur = cur or {"role": "assistant"}
            cur["content"] = c
        elif t == "reasoning":
            parts = it.get("content") or []
            if not isinstance(parts, list):
                raise Bad(f"{where}: reasoning content must be an array", "input")
            texts = [p.get("text") for p in parts if isinstance(p, dict) and p.get("type") == "reasoning_text"]
            if any(not isinstance(x, str) for x in texts):
                raise Bad(f"{where}: reasoning_text parts need a string text", "input")
            if cur is not None and ("content" in cur and cur["content"] is not None or cur.get("tool_calls")):
                flush()
            if texts:  # (none readable — e.g. encrypted_content alone: the turn still ends here)
                cur = cur or {"role": "assistant"}
                cur["reasoning_content"] = cur.get("reasoning_content", "") + "".join(texts)
        elif t == "function_call":
            name, args = it.get("name"), it.get("arguments")
            if not isinstance(name, str) or not isinstance(args, str):
                raise Bad(f"{where}: function_call needs call_id, name and arguments (strings)", "input")
            call(cid, flat(it.get("namespace"), name), args)
        elif t == "custom_tool_call":
            if not isinstance(it.get("name"), str) or not isinstance(it.get("input"), str):
                raise Bad(f"{where}: custom_tool_call needs call_id, name and input (strings)", "input")
            call(cid, flat(it.get("namespace"), it["name"]),
                 json.dumps({CUSTOM_KEY: it["input"]}, ensure_ascii=False))
        elif t == "mcp_call":
            name = it.get("name") if isinstance(it.get("name"), str) else "mcp"
            call(cid, flat(it.get("server_label"), name), _args(it.get("arguments")),
                 _out_text(where, it.get("output") if it.get("output") is not None else it.get("error")))
        elif t == "code_interpreter_call":
            call(cid, "code_interpreter", _args({"code": it.get("code") or ""}),
                 _ci_text(it.get("outputs")))
        elif t in ("local_shell_call", "shell_call"):
            call(cid, t[:-5], _args(it.get("action")))
        elif t == "apply_patch_call":
            call(cid, "apply_patch", _args(it.get("operation")))
        elif t in ("function_call_output", "custom_tool_call_output", "shell_call_output", "apply_patch_call_output"):
            o = it.get("output")
            result(cid, _content(where, "tool", o) if t in ("function_call_output", "custom_tool_call_output")
                   else _out_text(where, o if o is not None else it.get("status")))
        elif t == "local_shell_call_output":
            result(cid, _out_text(where, it.get("output")))
        elif t in DROP_ITEMS:
            dropped.append(t)
        else:
            raise Bad(f"{where}: item type {t!r} is unavailable on this server", "input")
    flush()
    if dropped:
        LOG.debug("input items dropped (hosted tools' calls without a result the model can read): %s",
                  ", ".join(dropped))
    return out


def tools_of(tools):
    """Responses tools → (the chat tools, {the model's name: (namespace, name)} of the namespace tools, the custom
    tools' names as the model sees them). function as it is; namespace → its function tools as <namespace>__<name>;
    custom → a function of one string `input` (vLLM's shim); any other type (hosted: web_search, file_search, mcp,
    code_interpreter, image_generation, computer, shell, local_shell, apply_patch, tool_search …) dropped — the server
    runs no tool, the client's own function tools do (vLLM's rule)."""
    conv, names, custom, dropped = [], {}, set(), []
    for j, t in enumerate(tools or ()):
        kind = t.get("type") if isinstance(t, dict) else None
        if kind == "function":
            if not isinstance(t.get("name"), str):
                raise Bad(f"tools[{j}]: a function tool needs a name", "tools")
            conv.append({"type": "function", "function": {k: t[k] for k in FN_KEYS if k in t}})
        elif kind == "namespace":
            ns = t.get("name")
            if not isinstance(ns, str) or not isinstance(t.get("tools"), list):
                raise Bad(f"tools[{j}]: a namespace tool needs a name and its tools", "tools")
            for f in t["tools"]:
                if isinstance(f, dict) and f.get("type") == "function" and isinstance(f.get("name"), str):
                    g = {k: f[k] for k in FN_KEYS if k in f}
                    g["name"] = flat(ns, f["name"])
                    names[g["name"]] = (ns, f["name"])
                    conv.append({"type": "function", "function": g})
        elif kind == "custom":
            if not isinstance(t.get("name"), str):
                raise Bad(f"tools[{j}]: a custom tool needs a name", "tools")
            g = {"name": t["name"]}
            if "description" in t:
                g["description"] = t["description"]
            g["parameters"] = CUSTOM_PARAMS
            custom.add(t["name"])
            conv.append({"type": "function", "function": g})
        else:
            dropped.append(str(kind))
    if dropped:
        LOG.debug("tools dropped (not functions — the server runs no tool): %s", ", ".join(dropped))
    return conv, names, custom


def out_names(b):
    """the request's tools → (namespace names, custom names) for its output items (Out)"""
    tl = b.get("tools") if isinstance(b, dict) and isinstance(b.get("tools"), list) else None
    _, names, custom = tools_of(tl)
    return names, custom


def to_chat(b, history=None):
    """A Responses request's parsed body (+ the previous response's history items, previous_response_id) → (the chat
    endpoint's body, this request's input items as stored). Bad (a 400) for what is not served."""
    if not isinstance(b, dict):
        raise Bad("the request body must be a JSON object")
    if b.get("background") is not None and not isinstance(b["background"], bool):
        raise Bad("background must be a boolean", "background")
    if b.get("background"):  # (TensorFold's responses_background_request.zig validate 7-11)
        if b.get("store") is False:
            raise Bad("background: true needs store: true (the default): GET /v1/responses/{id} polls the stored "
                      "response", "background")
        if b.get("stream"):
            raise Bad("background: true with stream: true is not supported: send stream: false and poll "
                      "GET /v1/responses/{id}", "background")
    for k in ("conversation", "prompt"):
        if b.get(k) is not None:
            raise Bad(f"{k} is unavailable on this server (send the input items, or previous_response_id)", k)
    for k in ("stream", "store", "parallel_tool_calls"):
        if b.get(k) is not None and not isinstance(b[k], bool):
            raise Bad(f"{k} must be a boolean", k)
    top = b.get("top_logprobs")
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= 20):
        raise Bad("top_logprobs must be an integer from 0 to 20", "top_logprobs")
    inc = b.get("include")
    if inc is not None:
        if not isinstance(inc, list) or any(not isinstance(x, str) for x in inc):
            raise Bad("include must be an array of strings", "include")
    if b.get("truncation") not in (None, "disabled"):  # (TensorFold's refusal, responses_translate.zig:344)
        raise Bad("truncation must be \"disabled\": a prompt too long for the context is refused", "truncation")
    tx, rf = b.get("text"), None
    if tx is not None:
        fmt = tx.get("format") if isinstance(tx, dict) else None
        if not isinstance(tx, dict) or (fmt is not None and not isinstance(fmt, dict)):
            raise Bad("text must be an object, text.format an object", "text")
        kind = (fmt or {}).get("type", "text")
        if kind == "json_object":
            rf = {"type": "json_object"}
        elif kind == "json_schema":  # (the chat endpoint's response_format: its json_schema object)
            rf = {"type": "json_schema", "json_schema": {k: fmt[k] for k in ("name", "description", "schema", "strict")
                                                         if k in fmt}}
        elif kind != "text":
            raise Bad(f"text.format type {kind!r}: text, json_object or json_schema", "text.format")
    items = b.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    elif not isinstance(items, list):
        raise Bad("input must be a string or an array of input items", "input")
    msgs = []
    ins = b.get("instructions")
    if ins is not None and not isinstance(ins, str):
        raise Bad("instructions must be a string", "instructions")
    if ins:
        msgs.append({"role": "system", "content": ins})
    msgs += messages(list(history or ()) + items)
    cb = {"messages": msgs}
    tools = b.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise Bad("tools must be an array", "tools")
        conv, _, _ = tools_of(tools)
        if conv:  # (none left: no tools — the chat endpoint refuses [])
            cb["tools"] = conv
    tc = b.get("tool_choice")
    if tc is not None:
        if isinstance(tc, str) and tc in ("none", "auto", "required"):
            cb["tool_choice"] = tc
        elif isinstance(tc, dict) and tc.get("type") in ("function", "custom") and isinstance(tc.get("name"), str):
            cb["tool_choice"] = {"type": "function", "function": {"name": flat(tc.get("namespace"), tc["name"])}}
        else:
            raise Bad("tool_choice must be none, auto, required or {\"type\": \"function\", \"name\": …} "
                      "(allowed_tools and hosted tools are unavailable on this server)", "tool_choice")
    if b.get("parallel_tool_calls") is not None:
        cb["parallel_tool_calls"] = b["parallel_tool_calls"]
    rs = b.get("reasoning")
    if rs is not None:
        if not isinstance(rs, dict):
            raise Bad("reasoning must be an object", "reasoning")
        if rs.get("effort") is not None:
            cb["reasoning_effort"] = EFFORT_TOP.get(rs["effort"], rs["effort"])
    if rf is not None:
        cb["response_format"] = rf
    for src, dst in (("max_output_tokens", "max_tokens"), ("temperature", "temperature"), ("top_p", "top_p")):
        if b.get(src) is not None:
            cb[dst] = b[src]
    for k in EXTRA:
        if b.get(k) is not None:
            cb[k] = b[k]
    if inc and LP_INCLUDE in inc:  # (vLLM: the reply's log-probabilities only with this include; top_logprobs: N)
        cb["logprobs"], cb["top_logprobs"] = True, top or 0
    if b.get("stream"):
        cb["stream"] = True
    return cb, items


def _id(prefix):
    return f"{prefix}_{uuid.uuid4().hex}"


class Out:
    """The chat path's reply events → the Responses output items and stream events. begin() → created / in_progress;
    feed(kind, value) → the events of a reasoning / content piece, a live call's header or piece, or a tool call (its
    item's whole events, or a live item's .done); end(finish, usage) → the
    open item's closing events (resp: the response object, its store still to set); terminal() → response.completed
    / incomplete; fail(message) → error + response.failed."""

    def __init__(self, rid, base, names=None, custom=()):
        self.base, self.seq = dict(base, id=rid), 0
        self.items, self.cur = [], None  # cur: the open item's (kind, item, text so far, its logprobs so far)
        self.resp = None
        # (the request's tools: a namespace function's name as the model saw it → (namespace, name); the custom tools)
        self.names, self.custom = names or {}, set(custom)
        # calls streamed live (the chat stream's header delta, arguments "", then its pieces: proto/stream.LiveCalls):
        # the chat index → {item, n (output index), buf (the arguments so far), inp (a custom call's input sent)}
        self.live, self.live_ids = {}, {}

    def _ev(self, kind, **kw):
        e = {"type": kind, **kw, "sequence_number": self.seq}
        self.seq += 1
        return e

    def response(self, status, usage=None, incomplete=None, error=None):
        return {**self.base, "status": status, "error": error, "incomplete_details": incomplete,
                "output": [dict(x) for x in self.items], "usage": usage}

    def begin(self):
        r = self.response("in_progress")
        return [self._ev("response.created", response=r), self._ev("response.in_progress", response=dict(r))]

    def _open(self, kind):
        ev = self._close()
        n = len(self.items)
        if kind == "reasoning":
            item, part = {"id": _id("rs"), "type": "reasoning", "summary": [], "content": [],
                          "status": "in_progress"}, {"type": "reasoning_text", "text": ""}
        else:
            item, part = {"id": _id("msg"), "type": "message", "role": "assistant", "status": "in_progress",
                          "content": []}, {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
        self.items.append(item)
        self.cur = (kind, item, [], [])
        ev.append(self._ev("response.output_item.added", output_index=n, item=dict(item, content=[])))
        ev.append(self._ev("response.content_part.added", item_id=item["id"], output_index=n, content_index=0,
                           part=part))
        return ev

    def _close(self):
        if self.cur is None:
            return []
        kind, item, texts, lps = self.cur
        self.cur = None
        n, text = len(self.items) - 1, "".join(texts)
        if kind == "reasoning":
            part = {"type": "reasoning_text", "text": text}
            ev = [self._ev("response.reasoning_text.done", item_id=item["id"], output_index=n, content_index=0,
                           text=text)]
        else:
            part = {"type": "output_text", "text": text, "annotations": [], "logprobs": lps}
            ev = [self._ev("response.output_text.done", item_id=item["id"], output_index=n, content_index=0,
                           text=text, logprobs=list(lps))]
        item["content"], item["status"] = [part], "completed"
        ev.append(self._ev("response.content_part.done", item_id=item["id"], output_index=n, content_index=0,
                           part=dict(part)))
        ev.append(self._ev("response.output_item.done", output_index=n, item=dict(item)))
        return ev

    def feed(self, kind, v, lps=None):
        """an event of the chat path (lps: a content piece's log-probability entries, the chat endpoint's form)"""
        if kind in ("reasoning", "content"):
            if not v:
                return []
            k = "reasoning" if kind == "reasoning" else "message"
            ev = self._open(k) if self.cur is None or self.cur[0] != k else []
            self.cur[2].append(v)
            if k == "message" and lps:
                self.cur[3].extend(lps)
            item, n = self.cur[1], len(self.items) - 1
            if k == "reasoning":
                ev.append(self._ev("response.reasoning_text.delta", item_id=item["id"], output_index=n,
                                   content_index=0, delta=v))
            else:
                ev.append(self._ev("response.output_text.delta", item_id=item["id"], output_index=n, content_index=0,
                                   delta=v, logprobs=list(lps or ())))
            return ev
        if kind == "tool_delta":  # a call streamed live: its header (arguments "") opens its item, its pieces follow
            return self._live(v)
        if kind == "tool":  # (a whole call; its tool_delta, the chat stream's form, is not used)
            if v["id"] in self.live_ids:
                return self._live_done(self.live_ids.pop(v["id"]), v)
            ev, n, f = self._close(), len(self.items), v["function"]
            ns, name = self.names.get(f["name"], (v.get("namespace"), f["name"]))
            if f["name"] in self.custom:
                return ev + self._custom(n, v["id"], name, f["arguments"])
            item = {"id": _id("fc"), "type": "function_call", "status": "in_progress", "arguments": "",
                    "call_id": v["id"], "name": name}
            if ns is not None:
                item["namespace"] = ns
            self.items.append(item)
            ev.append(self._ev("response.output_item.added", output_index=n, item=dict(item)))
            ev.append(self._ev("response.function_call_arguments.delta", item_id=item["id"], output_index=n,
                               delta=f["arguments"]))
            ev.append(self._ev("response.function_call_arguments.done", item_id=item["id"], output_index=n,
                               name=f["name"], arguments=f["arguments"]))
            item["arguments"], item["status"] = f["arguments"], "completed"
            ev.append(self._ev("response.output_item.done", output_index=n, item=dict(item)))
            return ev
        return []  # start

    def _live(self, v):
        """a live call's delta (proto/stream.LiveCalls): the header → its function_call / custom_tool_call item
        (output_item.added); a piece → function_call_arguments.delta, a custom call's → custom_tool_call_input.delta of
        its input's text so far (the shim's `input` string decoded). A whole call's delta (arguments not "") is not
        read: its "tool" event makes the item, as before."""
        f, i = v.get("function") or {}, v.get("index")
        if "id" in v:
            if f.get("arguments") != "" or i in self.live:
                return []
            ev, n = self._close(), len(self.items)
            ns, name = self.names.get(f["name"], (v.get("namespace"), f["name"]))
            custom = f["name"] in self.custom
            item = ({"id": _id("ctc"), "type": "custom_tool_call", "status": "in_progress", "call_id": v["id"],
                     "name": name, "input": ""} if custom else
                    {"id": _id("fc"), "type": "function_call", "status": "in_progress", "arguments": "",
                     "call_id": v["id"], "name": name})
            if ns is not None and not custom:
                item["namespace"] = ns
            self.items.append(item)
            self.live[i], self.live_ids[v["id"]] = {"item": item, "n": n, "buf": "", "inp": "", "fn": f["name"]}, i
            ev.append(self._ev("response.output_item.added", output_index=n, item=dict(item)))
            return ev
        L, piece = self.live.get(i), f.get("arguments") or ""
        if L is None or L.get("done") or not piece:
            return []
        L["buf"] += piece
        item = L["item"]
        if item["type"] == "function_call":
            return [self._ev("response.function_call_arguments.delta", item_id=item["id"], output_index=L["n"],
                             delta=piece)]
        inp = _input_so_far(L["buf"])
        if inp is None or not inp.startswith(L["inp"]) or len(inp) == len(L["inp"]):
            return []
        d, L["inp"] = inp[len(L["inp"]):], inp
        return [self._ev("response.custom_tool_call_input.delta", item_id=item["id"], output_index=L["n"], delta=d)]

    def _live_done(self, i, v):
        """the parse's call for a live item: its .done events with what went out (the pieces join to the parse's
        arguments; when they do not — LiveCalls' warning — the item keeps what the client got, as TensorFold's)"""
        L = self.live[i]
        L["done"], item, n, args = True, L["item"], L["n"], L["buf"]
        if item["type"] == "function_call":
            ev = [self._ev("response.function_call_arguments.done", item_id=item["id"], output_index=n,
                           name=L["fn"], arguments=args)]
            item["arguments"] = args
        else:
            inp, ev = _custom_input(args), []
            if inp.startswith(L["inp"]) and len(inp) > len(L["inp"]):  # (input the pieces could not show yet)
                ev.append(self._ev("response.custom_tool_call_input.delta", item_id=item["id"], output_index=n,
                                   delta=inp[len(L["inp"]):]))
            ev.append(self._ev("response.custom_tool_call_input.done", item_id=item["id"], output_index=n, input=inp))
            item["input"] = inp
        item["status"] = "completed"
        ev.append(self._ev("response.output_item.done", output_index=n, item=dict(item)))
        return ev

    def _live_left(self):
        """live items the parse never returned (a block it refused, a reply cut inside a call): closed as incomplete,
        with what went out"""
        ev = []
        for i, L in self.live.items():
            if L.get("done"):
                continue
            L["done"], item, n = True, L["item"], L["n"]
            if item["type"] == "function_call":
                item["arguments"] = L["buf"]
                ev.append(self._ev("response.function_call_arguments.done", item_id=item["id"], output_index=n,
                                   name=L["fn"], arguments=L["buf"]))
            else:
                item["input"] = L["inp"]
                ev.append(self._ev("response.custom_tool_call_input.done", item_id=item["id"], output_index=n,
                                   input=L["inp"]))
            item["status"] = "incomplete"
            ev.append(self._ev("response.output_item.done", output_index=n, item=dict(item)))
        return ev

    def _custom(self, n, cid, name, args):
        """a call to a custom tool → a custom_tool_call item (its input: the shim's `input` string, else the arguments
        as written)"""
        inp = _custom_input(args)
        item = {"id": _id("ctc"), "type": "custom_tool_call", "status": "in_progress", "call_id": cid, "name": name,
                "input": ""}
        self.items.append(item)
        ev = [self._ev("response.output_item.added", output_index=n, item=dict(item)),
              self._ev("response.custom_tool_call_input.delta", item_id=item["id"], output_index=n, delta=inp),
              self._ev("response.custom_tool_call_input.done", item_id=item["id"], output_index=n, input=inp)]
        item["input"], item["status"] = inp, "completed"
        ev.append(self._ev("response.output_item.done", output_index=n, item=dict(item)))
        return ev

    def end(self, finish, usage):
        """the reply's end (the chat path's finish reason, its usage) → the closing events; self.resp the response"""
        ev = self._close() + self._live_left()
        if not any(x["type"] in ("message", "function_call", "custom_tool_call") for x in self.items):
            # (no text, no call: the chat endpoint's content "" — an empty message, so the history has the turn)
            ev += self._open("message") + self._close()
        u = {"input_tokens": usage["prompt_tokens"],
             "input_tokens_details": {"cached_tokens": usage["prompt_tokens_details"]["cached_tokens"]},
             "output_tokens": usage["completion_tokens"],
             "output_tokens_details": {"reasoning_tokens": usage["completion_tokens_details"]["reasoning_tokens"]},
             "total_tokens": usage["total_tokens"]}
        if finish == "length":
            self.resp = self.response("incomplete", u, {"reason": "max_output_tokens"})
        else:
            self.resp = self.response("completed", u)
        return ev

    def terminal(self):
        kind = "response.incomplete" if self.resp["status"] == "incomplete" else "response.completed"
        return [self._ev(kind, response=self.resp)]

    def fail(self, msg, code="server_error"):
        self.cur = None
        r = self.response("failed", error={"code": code, "message": msg})
        r["store"] = False
        return [self._ev("error", code=code, message=msg, param=None),
                self._ev("response.failed", response=r)]


def _custom_input(args):
    """a custom call's input from its arguments: the shim's `input` string, else the arguments as written"""
    try:
        a = json.loads(args)
    except ValueError:
        a = None
    return a[CUSTOM_KEY] if isinstance(a, dict) and isinstance(a.get(CUSTOM_KEY), str) else args


def _input_so_far(buf):
    """a live custom call's arguments so far → its input's text so far (the shim's `{"input": "…` as
    json.dumps writes it, decoded up to the last whole escape; the value's closing quote ends it), None when they do
    not start so"""
    head = "{" + json.dumps(CUSTOM_KEY) + ': "'
    if not buf.startswith(head):
        return None
    body, i, end = buf[len(head):], 0, 0
    while i < len(body):
        ch = body[i]
        if ch == '"':
            break
        if ch == "\\":
            step = 6 if body[i + 1:i + 2] == "u" else 2
            if i + step > len(body):
                break
            i += step
        else:
            i += 1
        end = i
    try:
        return json.loads('"' + body[:end] + '"')
    except ValueError:
        return None


def echo(b, served, temperature, top_p, prev):
    """the response object's request fields"""
    rs = b.get("reasoning") if isinstance(b.get("reasoning"), dict) else {}
    tx = b.get("text") if isinstance(b.get("text"), dict) else {}
    return {"object": "response", "created_at": int(time.time()), "background": b.get("background") is True,
            "instructions": b.get("instructions"), "max_output_tokens": b.get("max_output_tokens"),
            "max_tool_calls": b.get("max_tool_calls"), "model": served,
            "parallel_tool_calls": b.get("parallel_tool_calls") is not False, "previous_response_id": prev,
            "reasoning": {"effort": rs.get("effort"), "summary": rs.get("summary")},
            "service_tier": b.get("service_tier") or "default", "store": b.get("store") is not False,
            "temperature": temperature,
            "text": {"format": tx.get("format") or {"type": "text"}, "verbosity": tx.get("verbosity", "medium")},
            "tool_choice": b.get("tool_choice", "auto"), "tools": b.get("tools") or [],
            "top_logprobs": b.get("top_logprobs") or 0,
            "top_p": top_p, "truncation": "disabled", "user": b.get("user"), "metadata": b.get("metadata") or {}}


class Store:
    """Stored responses (the module's doc): one buffer of `mib` MiB taken at start (every page written once, so the
    memory is the process's from then on), records (the response and its history, JSON compressed) written one after
    another round it; a record written over goes, the oldest first, and so does one older than `seconds`. The index
    is bounded too (one record per 16 KiB of the buffer, at least 16). Thread-safe (the event loop and the threads that
    compress)."""

    def __init__(self, mib, seconds):
        self.cap, self.ttl = max(0, int(float(mib) * 2**20)), float(seconds)
        self.buf = bytearray(self.cap)
        if self.cap:
            self.buf[::PAGE] = b"\1" * len(range(0, self.cap, PAGE))
        self.at = 0
        self.idx = OrderedDict()  # id → (caller, offset, length, expiry), oldest first
        self.most = max(16, self.cap >> 14)
        self.lock = threading.Lock()

    def _expire(self, now):
        while self.idx and next(iter(self.idx.values()))[3] <= now:
            self.idx.popitem(last=False)

    def put(self, rid, caller, history, resp):
        """keep resp (the response object) and its history (input items) under the caller → whether it was kept"""
        blob = zlib.compress(json.dumps({"input": history, "response": resp}, separators=(",", ":")).encode(), 1)
        n = len(blob)
        if not self.cap or n > self.cap:
            return False
        with self.lock:
            now = time.monotonic()
            self._expire(now)
            if self.at + n > self.cap:  # round the buffer: the records past the cursor (the oldest) go
                while self.idx and next(iter(self.idx.values()))[1] >= self.at:
                    self.idx.popitem(last=False)
                self.at = 0
            while self.idx:  # the records the new one writes over (the oldest)
                _, off, ln, _ = next(iter(self.idx.values()))
                if off >= self.at + n or off + ln <= self.at:
                    break
                self.idx.popitem(last=False)
            while len(self.idx) >= self.most:
                self.idx.popitem(last=False)
            self.buf[self.at:self.at + n] = blob
            self.idx[rid] = (caller, self.at, n, now + self.ttl)
            self.at += n
        return True

    def get(self, rid, caller):
        """→ {"input": items, "response": object}, or None (not kept, gone, or another caller's)"""
        with self.lock:
            self._expire(time.monotonic())
            e = self.idx.get(rid) if isinstance(rid, str) else None
            if e is None or e[0] != caller:
                return None
            blob = bytes(self.buf[e[1]:e[1] + e[2]])
        return json.loads(zlib.decompress(blob))

    def history(self, rid, caller):
        """previous_response_id → the items before a new request's input (the chain's input + its output), or None"""
        rec = self.get(rid, caller)
        return None if rec is None else rec["input"] + rec["response"]["output"]
