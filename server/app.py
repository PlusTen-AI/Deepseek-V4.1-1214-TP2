"""OpenAI-compatible HTTP front (rank 0), shaped like vLLM's: /v1/models, /v1/chat/completions, /v1/completions,
/health. Sampling: request value → generation_config default → OpenAI default (vLLM's priority). Streaming is SSE with
reasoning_content / content / tool_calls deltas, opened by the role chunk when the first token is generated (vLLM's: with
the engine's first output — not before the prefill; a reply whose first tokens the parser hides still marks its first
token); `stream_options.include_usage` adds a usage chunk (completion_tokens = every generated token: hidden ones and
the end token too, as vLLM); usage carries prompt_tokens_details.cached_tokens (prefix reuse: the prompt tokens not read
again — a slot's history continued, or a prefix checkpoint restored). A dropped client cancels its request. Parameters
the server does not implement (n > 1, best_of, guided_json, suffix, `echo` without logprobs, several prompts in one
/v1/completions request — and the fields below on an engine without the call they need) are refused with 400 rather
than silently ignored.
vLLM's fields beyond sampling (each only when the request sends it; a request without them makes the engine calls of
before): `stop_token_ids` (each ends the reply as an end token: not in the text, finish "stop"); `min_tokens` (the end
tokens and stop_token_ids masked out until the reply has that many — an engine with spec_mask); `logit_bias` ({token id:
bias}, clamped to ±100 as vLLM — an engine with the optional logit_bias call); `response_format` json_object /
json_schema (the answer under the schema's grammar, xgrammar — an engine with spec_mask, a chat with grammar_vocab and
xgrammar in the image: grammar.JsonGuide; thinking: from the token after it; beside tools as OpenAI's: with
tool_choice auto and P808 the answer a call block or the schema's JSON (grammar.Either; without P808 the schema's),
with required / named the forced call, the schema not applied); the reply's log-probabilities — chat `logprobs` + `top_logprobs` (choices[0].logprobs.content,
each streamed chunk its tokens'), /v1/completions `logprobs` (choices[0].logprobs {tokens, token_logprobs, top_logprobs,
text_offset}, streamed too; with `echo` the prompt's from prompt_lp, then the reply's, any max_tokens) — an engine with
the optional tok_lp / tok_lp_out (docs/iface.md §1.2): vLLM's raw_logprobs (the model's logits before penalties, bias,
temperature, truncation and masks), top_logprobs vLLM's (the first N of the token and its row's most likely ones), every
token sent (the end token not), a token the server put in place of the drawn one (a forced </think>) looked up in that
row's top (else −9999.0) and one it placed with no draw (a forced call opening) 0.0 with no top.
A prompt is checked before it is queued (vLLM's 400s): an empty prompt (no tokens — `[]`, or text that encodes to none)
and token ids that are not integers in 0 … vocab − 1 (the engine's logit width; /detokenize too) are refused.
/v1/completions `prompt`: a string, token ids, or a list of one of them (vLLM's batch form, one prompt only). `stop`
(a string or a list of them) ends the text there as in the chat endpoint (not returned, finish "stop").
Prompt log-probabilities (/v1/completions, not streamed, an engine with the optional prompt_lp call — docs/iface.md
§1.2; without it the fields stay refused): vLLM's two forms. `echo: true` + `logprobs: N` → choices[0].logprobs
{tokens, token_logprobs, top_logprobs, text_offset} over the prompt's tokens and the reply's first token (the first
prompt token: null; on an engine without tok_lp max_tokens must be 1 and the reply's first token is looked up in its
row's top max(N, 1): one that is not there, a sampled one, has null — with tok_lp every reply token from its draw) and the text
starts with the prompt; `prompt_logprobs: N` → choices[0].prompt_logprobs, null then per prompt token {token id:
{logprob, rank, decoded_token}} of the token itself and the N most likely (rank: null for a token outside its row's
top max(N, 1)). N ≤ LP_MAX. Such a request reads its prompt from position 0 (cached_tokens 0). `logprobs` without
`echo` and the chat endpoint's fields: the reply's log-probabilities (below; refused on an engine without tok_lp).
`cache_salt` (vLLM's): a non-empty string; prompts under different salts share no prefix cache. `ignore_eos` (vLLM's):
the reply does not end at an end token.
Image / video parts (MODEL: when the model takes them — chat.encode_chat fetches, decodes and preprocesses a render's
media) are encoded in worker threads, off the event loop: the other requests' streams go on meanwhile; a large body
(media as data: URLs) is parsed in a thread too, and a prompt's template render and tokenization run in one prep
thread.
tool_choice required / named (P808 tool_grammar, when the model and its image have it — grammar.py): the call after its
forced opening is decoded under its grammar (the tool's parameters JSON schema), as vLLM decodes it with xgrammar; auto:
each call the model opens itself, from its opening to its end token (grammar.Guide.arm); a grammar that does not
compile is a 400 (vLLM's).
`prediction` (OpenAI's predicted outputs, /v1/chat/completions, with decode.prediction): {"type": "content", "content":
text or [{"type": "text", "text": …}, …]} — its text, tokenized as plain text (parts apart, at most decode.prediction_max
tokens: cut there), is a copy-draft source of the request (copy_draft.Pred): drafts only, the reply is the reply without
it. Another shape, empty text or more than PRED_BYTES is no prediction (never an error); with the setting off the field
is ignored as before. A request with images / video takes it too (the reply's tokens are drawn the same way).
/v1/responses and GET /v1/responses/{id}: OpenAI's Responses API on the chat endpoint's own path (chat_begin, chat_run;
server/responses.py: the input → a chat body, the reply's events → output items and stream events, the stored
responses apart by API key — Front puts the caller in the scope).
/v1/messages and /v1/messages/count_tokens: Anthropic's Messages API on the same path (server/messages.py: the request
→ a chat body, the reply's events → content blocks and named stream events; its errors in that API's shape, Front's
401 / 503 too; the API key also as x-api-key). /v1/models carries that API's model fields beside OpenAI's."""
import asyncio
import functools
import hashlib
import hmac
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

import copy_draft
import messages
import model  # MODEL: the model's hooks (server/model.py; stdlib, no side effects)
import names
import responses
import settings
from chat import Detok, Parser, TemplateError, normalize_messages, normalize_tools, thinking_mode
from scheduler import Req

class EngineGone(Exception):
    """The request ended with an error from the server's side (503): the engine stopped under it (the other rank is
    gone), or it was refused (kvguard: memory below the floor longer than server.memory_wait_seconds — retry: seconds
    for the Retry-After header)."""

    def __init__(self, msg, retry=None):
        super().__init__(msg)
        self.retry = retry


CALLER = "plus.caller"  # the ASGI scope's key for the caller (Front): its API key's digest, "" without keys


class Front:
    """ASGI entry. Before the engine is ready and while stopping it answers by itself: /health → 503 {"status":
    "loading" | "stopping" | "stopped" | "failed"}, any other path → 503. When ready everything goes to the app; requests
    already inside it (running streams) go on while stopping. api_key: server.api_key — one key, or several apart by
    commas (each its own caller: /v1/responses keeps each one's stored responses apart; scope[CALLER])."""

    def __init__(self, api_key=""):
        self.app, self.state = None, "loading"
        keys = [k.strip() for k in api_key.split(",") if k.strip()]
        self.keys = [(("Bearer " + k).encode(), k.encode(), hashlib.sha256(k.encode()).hexdigest()[:24]) for k in keys]
        self.key = bool(self.keys)

    async def __call__(self, scope, receive, send):
        # /v1/messages (Anthropic's API): its errors in that API's shape; the key also as x-api-key (Anthropic's header)
        anth = scope["type"] == "http" and scope["path"].startswith("/v1/messages")
        if scope["type"] == "http" and self.key and scope["path"].startswith("/v1"):
            hd = dict(scope.get("headers") or [])
            auth, xk = hd.get(b"authorization", b""), hd.get(b"x-api-key", b"")
            who = None
            for k, raw, digest in self.keys:  # (every key compared: the time does not tell which one matched)
                if hmac.compare_digest(auth, k) | hmac.compare_digest(xk, raw):
                    who = digest
            if who is None:
                await self._answer(receive, send, 401, messages.error(401, "invalid x-api-key") if anth else
                                   {"error": {"message": "invalid or missing API key", "type": "authentication_error",
                                              "code": 401}})
                return
            scope[CALLER] = who
        if scope["type"] == "http" and (self.state != "ready" or self.app is None):
            st = self.state
            await self._answer(receive, send, 503, {"status": st} if scope["path"] == "/health" else
                               messages.error(503, f"server is {st}") if anth else
                               {"error": {"message": f"server is {st}", "type": "ServiceUnavailableError", "param": None,
                                          "code": 503}})
            return
        await self.app(scope, receive, send)

    @staticmethod
    async def _answer(receive, send, status, obj):
        while True:  # read the request body first: closing with unread data would reset the connection
            m = await receive()
            if m["type"] != "http.request" or not m.get("more_body"):
                break
        body = json.dumps(obj).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class BadRequest(ValueError):
    """A 400 with vLLM's wording; param names the field (vLLM appends " (parameter=…, value=…)" for these)."""

    def __init__(self, msg, param=None, value=None):
        super().__init__(msg + (f" (parameter={param}, value={value})" if param is not None else ""))
        self.param, self.value = param, value


# accepted only at their neutral value: (neutral, message) — vLLM 0.32's text where it has one
UNSUPPORTED = {
    "logit_bias": (None, "logit_bias is unavailable on this server"),
    "logprobs": (False, "logprobs are unavailable on this server"),
    "top_logprobs": (None, "top_logprobs are unavailable on this server"),
    "prompt_logprobs": (None, "prompt_logprobs are unavailable on this server"),
    "n": (1, "n > 1 is unavailable on this server"),
    "best_of": (None, "best_of is unavailable on this server"),
    "guided_json": (None, "guided decoding is unavailable on this server"),
    # agent clients drop response_format and retry when the text has "response_format" with "unavailable" /
    # "json_schema"
    "response_format": (None, "response_format json_object / json_schema is unavailable on this server (no guided "
                              "decoding)"),
    "stop_token_ids": (None, "stop_token_ids are unavailable on this server"),  # ([] is neutral too)
    "min_tokens": (0, "min_tokens is unavailable on this server"),
    "suffix": (None, "suffix is not currently supported"),  # (/v1/completions; vLLM's text)
}
INT32 = 1 << 31  # token ids reach the engine as int32 (the binding's std::vector<int>)


def check_ids(ids, vocab=None, what="prompt", empty=False):
    """Token ids a client sent → the list, or BadRequest (vLLM's texts): not a list of integers, an empty one (unless
    empty), or an id outside 0 … vocab − 1 (vocab: the engine's logit width; None: inside int32)."""
    if not isinstance(ids, list) or any(type(x) is not int for x in ids):  # (bool is not a token id)
        raise BadRequest(f"{what} must be a list of integer token ids", what)
    if not ids:
        if empty:
            return ids
        raise BadRequest("The decoder prompt cannot be empty", what)
    hi = vocab if vocab else INT32
    lo, top = min(ids), max(ids)
    if lo < 0 or top >= hi:
        raise BadRequest(f"Token id {lo if lo < 0 else top} is out of vocabulary", what)
    return ids


def stop_list(b):
    """`stop` (vLLM's: a string or a list of strings) → [non-empty strings]."""
    s = b.get("stop")
    if s is None:
        return []
    s = [s] if isinstance(s, str) else s
    if not isinstance(s, list) or any(not isinstance(x, str) for x in s):
        raise BadRequest("stop must be a string or a list of strings", "stop")
    return [x for x in s if x]
# requests whose images / video are encoded at once (MODEL: the media module bounds its own work inside one request,
# e.g. the clips decoding at once over all requests)
MEDIA_THREADS = 2
# MODEL (server/model.py, optional): metrics(sched) → more /metrics lines (the scheduler's counters under the model's
# own names); a model's own chat_model.Parser may take stream= (whether the reply streams: e.g. a parser that emits
# tool-call deltas only for a streamed reply, as its reference server does — or streams its calls live as the model
# writes them, proto/stream.LiveCalls, Mia's 0048: a header, then argument pieces, the call at its parse), and stops= (the request's stop strings: a
# parser that holds text back — e.g. a reply's content until its end — lets it out once a stop string is in it, so the
# stop ends the reply as the tokens come, as streamed)
METRICS = getattr(model, "metrics", None)
PARSER_STREAM = "stream" in __import__("inspect").signature(Parser).parameters
PARSER_STOPS = "stops" in __import__("inspect").signature(Parser).parameters
BIG_BODY = 8 << 20  # a request body this large (media as data: URLs) is parsed in a thread, off the event loop
ERR_TYPE = {400: "BadRequestError", 401: "AuthenticationError", 404: "NotFoundError", 499: "BadRequestError",
            500: "InternalServerError", 503: "ServiceUnavailableError"}
PRED_BYTES = 4 << 20  # a prediction's text at most (UTF-8 bytes, all parts): a larger one is no prediction
BG_JOBS, BG_PER_KEY = 64, 16  # background responses queued or running at once: the server's, an API key's (TensorFold's
# responses_background.zig Limits — a 429 past them)
BG_CANCEL_WAIT_S = 2.0  # a cancel waits this long for its response to end, then answers with it as it stands (TF's)
PING_S = 25.0  # /v1/responses streams: a ": ping" comment after this many seconds without a line (Mia's 0032 / 0065)
LP_MAX = 20  # prompt log-probabilities: the most top tokens a position (vLLM's max_logprobs default; the engine's bound)


def pred_texts(v):
    """`prediction` (OpenAI's predicted outputs) → its texts in order; [] for none, another shape, empty text or more
    than PRED_BYTES (it only drafts: never an error)"""
    if not isinstance(v, dict) or v.get("type") != "content":
        return []
    c = v.get("content")
    if isinstance(c, str):
        out = [c]
    elif isinstance(c, list):
        out = []
        for part in c:
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                return []
            out.append(part["text"])
    else:
        return []
    out = [t for t in out if t]
    return out if sum(len(t.encode("utf-8", "surrogatepass")) for t in out) <= PRED_BYTES else []


def pred_of(encode, texts, most):
    """the texts as one copy-draft source: each part's plain-text tokens, parts apart by −1 (never copied), cut at most
    tokens → copy_draft.Pred or None"""
    ids = []
    try:
        for t in texts:
            if len(ids) >= most:
                break
            if ids:
                ids.append(-1)
            ids += encode(t)
    except (ValueError, TypeError):  # (text the tokenizer refuses, e.g. a lone surrogate: no prediction)
        return None
    ids = ids[:most]
    return copy_draft.Pred(ids) if any(x >= 0 for x in ids) else None


def _lpv(x):
    """a log-probability as JSON: vLLM's floor −9999.0 for −inf; no value (NaN) → null"""
    return None if x != x else max(float(x), -9999.0)


def _lpf(x):
    """a reply token's log-probability as JSON (a number: −9999.0 for none)"""
    v = _lpv(x)
    return -9999.0 if v is None else v


def build(chat, sched, served, ctx, think_cfg=None, default_max=0, guide=None, vocab=None, jguide=None, store=None):
    """guide: P808's grammar.Guide (None: tool_choice forcing places the call's opening only); vocab: the engine's
    logit width (init facts) — token ids a client sends must be below it (None: inside int32 only); jguide:
    response_format's grammar.JsonGuide (None: the field refused as before); store: /v1/responses' stored responses
    (responses.Store, taken at start; None: none kept — store false)"""
    think_cfg = think_cfg or {}
    app = FastAPI()
    bgjobs = {}  # background responses still queued or running: id → their job (responses_create)
    media_pool = ThreadPoolExecutor(MEDIA_THREADS, thread_name_prefix="media")
    prep = ThreadPoolExecutor(1, thread_name_prefix="prep")  # render + tokenize: first come, first through
    # decode.prediction (the scheduler's, 0 = off): a prediction's tokens at most; its text as plain text (MODEL: the
    # model's span tokenizer's encode_text, else the chat's own, else the raw prompt encoder)
    pred_max = getattr(sched, "pred_max", 0)
    pred_enc = getattr(getattr(chat, "seg", None), "encode_text", None) or getattr(chat, "encode_text", None) or \
        getattr(chat, "encode", None)
    # MODEL: a force_ids that takes tools= (the request's tools: required's openings, when a call's opening names
    # its tool)
    fi = getattr(chat, "force_ids", None)
    force_tools = fi is not None and "tools" in __import__("inspect").signature(fi).parameters
    # MODEL (Chat.none_drops_tools, optional, default False): tool_choice "none" renders the prompt without the tools
    # and parses the reply as one without tools offered (e.g. Muse Glimmer: its official server, and SGLang); False:
    # vLLM's — the tools rendered, a call the reply writes dropped
    none_drops = bool(getattr(chat, "none_drops_tools", False))

    async def off(fn, *a, **kw):
        """fn(*a, **kw) in the prep thread; the event loop serves the other requests meanwhile (the tokenizer lets go
        of the GIL while it runs)"""
        return await asyncio.get_running_loop().run_in_executor(prep, functools.partial(fn, *a, **kw))

    async def parse(raw):
        return json.loads(raw) if len(raw) < BIG_BODY else await asyncio.to_thread(json.loads, raw)

    async def encode(rd):
        """chat.encode_chat(rd); a render with image / video parts (rd.media, MODEL:) is encoded in the media threads —
        the fetch, decode and preprocessing happen there while the event loop keeps serving the other requests. Its
        media rows (the plan's spans) above chat.media_tokens (server.max_media_tokens; 0 = no cap) are a 400 — the
        model's media.py refuses them from the headers first when it can (chat.media_items)."""
        if not getattr(rd, "media", ()):
            return await off(chat.encode_chat, rd)
        p = await asyncio.get_running_loop().run_in_executor(media_pool, chat.encode_chat, rd)
        pl, cap = getattr(p, "media", None), getattr(chat, "media_tokens", 0)
        n = sum(sp.n for sp in pl.spans) if pl else 0
        if cap and n > cap:
            raise BadRequest(f"the request's images / video take {n} prompt rows; this server takes at most {cap} a "
                             f"request (server.max_media_tokens)")
        return p

    def err(code, msg, param=None, retry=None):
        """vLLM's error body: {"error": {message, type, param, code}}; retry: a Retry-After header (seconds)."""
        return JSONResponse({"error": {"message": msg, "type": ERR_TYPE.get(code, "BadRequestError"), "param": param,
                                       "code": code}}, status_code=code,
                            **({"headers": {"Retry-After": str(int(retry))}} if retry else {}))

    lp_ok = bool(getattr(sched, "lp_ok", False))  # the engine has the optional prompt_lp (docs/iface.md §1.2)
    # the engine's calls behind the fields the module docstring lists (Scheduler: spec_mask, logit_bias, tok_lp)
    mask_ok = bool(getattr(sched, "mask_ok", False))
    bias_ok = bool(getattr(sched, "bias_ok", False))
    glp_ok = bool(getattr(sched, "glp_ok", False))

    def fields(b):
        """stop_token_ids, min_tokens, logit_bias → (Req attributes, the fields served); min_tokens and logit_bias only
        on an engine with their call (else sampling() refuses them as before; their neutral values pass)"""
        at, sv = {}, []
        st = b.get("stop_token_ids")
        if st is not None and st != []:
            at["stop_ids"] = frozenset(check_ids(st, vocab, "stop_token_ids"))
            sv.append("stop_token_ids")
        mn = b.get("min_tokens")
        if mask_ok and mn is not None and mn != 0:
            if isinstance(mn, bool) or not isinstance(mn, int) or mn < 0:
                raise BadRequest(f"min_tokens must be greater than or equal to 0, got {mn}.", "min_tokens", mn)
            at["min_tok"] = mn
            sv.append("min_tokens")
        lb = b.get("logit_bias")
        if lb == {}:
            sv.append("logit_bias")
        elif bias_ok and lb is not None:
            if not isinstance(lb, dict):
                raise BadRequest("logit_bias must be an object of token ids and biases", "logit_bias")
            d = {}
            for k, v in lb.items():
                try:
                    t = int(k)
                except (TypeError, ValueError):
                    raise BadRequest(f"logit_bias keys must be token ids, got {k!r}", "logit_bias") from None
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
                    raise BadRequest(f"logit_bias values must be numbers, got {v!r}", "logit_bias")
                d[t] = min(100.0, max(-100.0, float(v)))  # (vLLM clamps to [-100, 100])
            bad = sorted(t for t in d if not 0 <= t < (vocab or INT32))
            if bad:
                raise BadRequest(f"token_id(s) {bad} in logit_bias contain out-of-vocab token ids. Vocabulary size: "
                                 f"{vocab}", "logit_bias")
            at["bias"] = (sorted(d), [d[t] for t in sorted(d)])
            sv.append("logit_bias")
        return at, sv

    def rformat(b):
        """response_format → the JSON schema the answer is held to (json_object: any object), or None: none, "text", or
        not served (no JSON guide; another type) — sampling() then refuses a non-neutral one as before"""
        v = b.get("response_format")
        if v is None or jguide is None or v == {"type": "text"}:
            return None
        if not isinstance(v, dict):
            raise BadRequest("response_format must be an object with a type", "response_format")
        if v.get("type") == "json_object":
            return {"type": "object"}
        if v.get("type") == "json_schema":
            js = v.get("json_schema")
            sc = js.get("schema") if isinstance(js, dict) else None
            if not isinstance(sc, (dict, bool)):
                raise BadRequest("response_format json_schema needs json_schema.schema (a JSON schema)",
                                 "response_format")
            return sc
        return None

    def chat_glp(b):
        """chat logprobs / top_logprobs (vLLM's checks) → (the top tokens a reply token or None, the fields served);
        logprobs true on an engine without tok_lp: refused by sampling() as before"""
        lp, top = b.get("logprobs"), b.get("top_logprobs")
        if top is not None:
            if isinstance(top, bool) or not isinstance(top, int) or top < 0:
                raise BadRequest("`top_logprobs` must be a positive value.", "top_logprobs", top)
            if top > 0 and lp is not True:
                raise BadRequest("when using `top_logprobs`, `logprobs` must be set to true.", "top_logprobs", top)
        if lp is None or lp is False:
            return None, ("top_logprobs",) if top == 0 else ()
        if not isinstance(lp, bool):
            raise BadRequest(f"logprobs must be true or false, got {lp!r}", "logprobs", lp)
        if not glp_ok:
            return None, ()
        n = top or 0
        if n > LP_MAX:
            raise BadRequest(f"Requested sample logprobs of {n}, which is greater than max allowed: {LP_MAX}",
                             "top_logprobs", n)
        return n, ("logprobs", "top_logprobs")

    def gen_want(b):
        """/v1/completions logprobs N (with echo too) → the reply's top count, or None: not asked, or no tok_lp"""
        v = b.get("logprobs")
        if not glp_ok or v is None or v is False:
            return None
        v = 1 if v is True else v
        if not isinstance(v, int) or v < 0:
            raise BadRequest(f"logprobs must be a non-negative integer, got {v!r}.", "logprobs", v)
        if v > LP_MAX:
            raise BadRequest(f"Requested logprobs of {v}, which is greater than max allowed: {LP_MAX}", "logprobs", v)
        return v

    def glp_vals(r, k, toks):
        """the reply's tokens toks, sent from index k (Req.glp_out's records) → [(token, log-probability, [(id, lp) of its
        row's top])]: a drawn token its draw's; one the server put in its place (a forced </think>) looked up in that
        row's top (−9999.0 when not there); one the server placed without a draw (a forced call opening) 0.0, no top"""
        out = []
        for i, t in enumerate(toks):
            rec = r.glp_out[k + i] if k + i < len(r.glp_out) else None
            if rec is None:
                out.append((t, 0.0, []))
                continue
            d, lp, _, ids, lps = rec
            tp = [(q, x) for q, x in zip(ids, lps) if q >= 0]
            out.append((t, _lpf(lp) if d == t else next((_lpf(x) for q, x in tp if q == t), -9999.0), tp))
        return out

    def _tops(t, v, tp, n):
        """vLLM's order: the token, then its row's most likely ones (each once) — the first n"""
        d = {t: v}
        for q, x in tp:
            d.setdefault(q, _lpf(x))
        return list(d.items())[:n]

    def chat_lp(vals, N):
        """[(token, lp, top)] → vLLM's chat logprobs content entries"""
        S = tok_strs({t for t, _, _ in vals} | {q for _, _, tp in vals for q, _ in tp})

        def one(t, x):
            s = S[t]
            return {"token": s, "logprob": x, "bytes": list(s.encode("utf-8", "replace"))}
        return [dict(one(t, v), top_logprobs=[one(q, x) for q, x in _tops(t, v, tp, N)]) for t, v, tp in vals]

    def comp_lp(vals, N, at=0):
        """[(token, lp, top)] → (vLLM's CompletionLogProbs of those tokens from text offset at, the offset after them)"""
        S = tok_strs({t for t, _, _ in vals} | {q for _, _, tp in vals for q, _ in tp})
        out = {"text_offset": [], "token_logprobs": [], "tokens": [], "top_logprobs": []}
        for t, v, tp in vals:
            out["tokens"].append(S[t])
            out["text_offset"].append(at)
            out["token_logprobs"].append(v)
            out["top_logprobs"].append({S[q]: x for q, x in _tops(t, v, tp, N + 1)})
            at += len(S[t])
        return out, at

    def lp_want(b):
        """/v1/completions prompt log-probabilities → (echo form's top count or None, prompt_logprobs' or None), or
        None: not asked — or not served (an engine without prompt_lp; `logprobs` without `echo`): sampling() refuses
        the fields as before."""
        if not lp_ok:
            return None

        def num(k):
            v = b.get(k)
            if v is None or v is False:
                return None
            v = 1 if v is True else v
            if not isinstance(v, int) or v < 0:
                raise BadRequest(f"{k} must be a non-negative integer, got {v!r}.", k, v)
            if v > LP_MAX:
                raise BadRequest(f"Requested {k} of {v}, which is greater than max allowed: {LP_MAX}", k, v)
            return v
        e, pl = (num("logprobs") if b.get("echo") else None), num("prompt_logprobs")
        if e is None and pl is None:
            return None
        if b.get("stream"):
            raise BadRequest("prompt log-probabilities are unavailable with stream on this server", "stream", True)
        return e, pl

    def tok_strs(ids):
        """{token id: its text, decoded alone} (vLLM's token strings)"""
        u = sorted(ids)
        tk = getattr(chat, "tok", None)
        if hasattr(tk, "decode_batch"):
            return dict(zip(u, tk.decode_batch([[i] for i in u], skip_special_tokens=False)))
        return {i: chat.decode([i], skip_special_tokens=False) for i in u}

    def lp_reply(r, gen, e, pl, gvals=None):
        """The scheduler's rows (Req.lp_out: row i = the distribution after prompt token i) as vLLM's two objects:
        (CompletionLogProbs over the prompt's tokens and the reply's first token — e: its top count, None: not asked —,
        the prompt_logprobs list — pl likewise). gvals (glp_vals of the whole reply, an engine with tok_lp): the echo
        form goes on over every reply token with those."""
        P = list(r.prompt[:r.n_prompt])
        n, K = len(P), r.lp
        lp, rank, tid, tlp = r.lp_out or ([], [], [], [])
        rows = len(lp)
        G = list(gen) if gvals is not None else list(gen[:1])
        S = tok_strs(set(P) | set(G) | {x for x in tid if x >= 0} |
                     {q for _, _, tp in gvals or () for q, _ in tp})

        def top(i, N):  # row i's N most likely: [(id, log-probability)]
            return [(tid[i * K + k], tlp[i * K + k]) for k in range(min(N, K)) if tid[i * K + k] >= 0]
        echo = None
        if e is not None:
            echo = {"text_offset": [], "token_logprobs": [], "tokens": [], "top_logprobs": []}
            at = 0
            for j, t in enumerate(P + G):
                s, i, v, tops = S[t], j - 1, None, None
                if j >= n and gvals is not None:  # (the reply's tokens: their draws' records)
                    _, v, tp = gvals[j - n]
                    tops = {S[q]: x for q, x in _tops(t, v, tp, e + 1)}
                elif 0 <= i < rows:
                    # (a prompt token: its row's target; the reply's first token: among the last row's top tokens)
                    v = _lpv(lp[i]) if j < n else next((_lpv(x) for q, x in top(i, K) if q == t), None)
                    tops = {} if v is None else {s: v}
                    for q, x in top(i, e):
                        tops[S[q]] = _lpv(x)
                echo["tokens"].append(s)
                echo["text_offset"].append(at)
                echo["token_logprobs"].append(v)
                echo["top_logprobs"].append(tops)
                at += len(s)
        pls = None
        if pl is not None:
            pls = [None]
            for j in range(1, n):
                i, t = j - 1, P[j]
                if i >= rows:
                    pls.append(None)
                    continue
                d = {str(t): {"logprob": _lpv(lp[i]), "rank": rank[i] or None, "decoded_token": S[t]}}
                for k, (q, x) in enumerate(top(i, pl)):
                    d[str(q)] = {"logprob": _lpv(x), "rank": k + 1, "decoded_token": S[q]}
                pls.append(d)
        return echo, pls

    def sampling(b, served=()):
        for k, (v, msg) in UNSUPPORTED.items():
            if k in served:  # (prompt log-probabilities this request is served: lp_want)
                continue
            if b.get(k) is not None and b[k] != v and not (k == "response_format" and b[k] == {"type": "text"}) \
                    and not (k == "stop_token_ids" and b[k] == []):
                raise BadRequest(msg, k, b[k])
        d = chat.defaults
        temp = float(b["temperature"]) if b.get("temperature") is not None else float(d["temperature"])
        top_p = float(b["top_p"]) if b.get("top_p") is not None else float(d["top_p"])
        top_k = int(b["top_k"]) if b.get("top_k") is not None else int(d["top_k"])
        seed = int(b["seed"]) if b.get("seed") is not None else uuid.uuid4().int & ((1 << 63) - 1)
        if not 0 <= temp <= 2:
            raise BadRequest(f"temperature must be in [0, 2], got {temp}.", "temperature", temp)
        if not 0 < top_p <= 1:
            raise BadRequest(f"top_p must be in (0, 1], got {top_p}.", "top_p", top_p)
        if top_k < -1:
            raise BadRequest(f"top_k must be 0 (disable), or at least 1, got {top_k}.", "top_k", top_k)
        min_p = float(b["min_p"]) if b.get("min_p") is not None else float(d.get("min_p", 0.0))
        rep = float(b["repetition_penalty"]) if b.get("repetition_penalty") is not None else 1.0
        freq = float(b["frequency_penalty"]) if b.get("frequency_penalty") is not None else 0.0
        pres = float(b["presence_penalty"]) if b.get("presence_penalty") is not None else 0.0
        if not 0 <= min_p <= 1:
            raise BadRequest(f"min_p must be in [0, 1], got {min_p}.", "min_p", min_p)
        if not rep > 0:
            raise BadRequest(f"repetition_penalty must be greater than zero, got {rep}.", "repetition_penalty", rep)
        for k, v in (("presence_penalty", pres), ("frequency_penalty", freq)):
            if not -2 <= v <= 2:
                raise BadRequest(f"{k} must be in [-2, 2], got {v}.", k, v)
        if temp < 1e-5:  # greedy (vLLM: below 1e-5; truncation off, penalties still apply)
            temp, min_p = 0.0, 0.0
        elif temp < 0.01:  # vLLM raises tiny temperatures to 0.01
            temp = 0.01
        return temp, (top_k if top_k > 0 else 0), top_p, seed, min_p, (rep, freq, pres)

    def limits(b, n_prompt):
        """vLLM's rules: a prompt with no room left is an error (the window and the token count in the text — agent
        clients read them to adapt); max_tokens beyond the room is cut to it; omitted = server.max_tokens (0: all the
        room), cut to the room."""
        room = ctx - n_prompt
        if room < 1:
            raise BadRequest(f"This model's maximum context length is {ctx} tokens. However, your prompt contains "
                             f"{n_prompt} input tokens, which exceeds this limit even without any output tokens. "
                             "Please reduce the length of the input prompt.", "input_tokens", n_prompt)
        mt = b.get("max_completion_tokens") if b.get("max_completion_tokens") is not None else b.get("max_tokens")
        if mt is None:
            return min(room, default_max) if default_max > 0 else room
        mt = int(mt)
        if mt < 1:
            raise BadRequest(f"max_tokens must be at least 1, got {mt}.", "max_tokens", mt)
        if mt > ctx:
            raise BadRequest(f"max_tokens={mt} cannot be greater than max_model_len={ctx}. Please request fewer "
                             "output tokens.", "max_tokens", mt)
        return min(mt, room)

    def tool_choice(b, tl):
        """→ ("none" | "auto" | "required" | "named", function name or None), with vLLM's defaults and errors."""
        tc = b.get("tool_choice")
        if tc is None:
            return ("auto" if tl else "none"), None
        if isinstance(tc, dict):
            name = (tc.get("function") or {}).get("name")
            if not tl:
                raise BadRequest("When using `tool_choice`, `tools` must be set.", "tool_choice")
            if name not in {t["function"]["name"] for t in tl}:
                raise BadRequest("The tool specified in `tool_choice` does not match any of the specified `tools`",
                                 "tool_choice")
            return "named", name
        if tc not in ("none", "auto", "required"):
            raise BadRequest(f"Invalid value for `tool_choice`: {tc!r}", "tool_choice")
        if tc == "required" and not tl:
            raise BadRequest("When using `tool_choice`, `tools` must be set.", "tool_choice")
        return tc, None

    def submit(prompt, b, label, thinking=False, budget=None, **attrs):
        if not len(prompt):  # (a text that encodes to no token: the engine has no row to read)
            raise BadRequest("The decoder prompt cannot be empty", "prompt")
        ex, sv = fields(b)
        temp, top_k, top_p, seed, min_p, pen = sampling(b, tuple(attrs.pop("lp_fields", ())) + tuple(sv) +
                                                        tuple(attrs.pop("api_fields", ())))
        mt = limits(b, len(prompt))
        if ex.get("min_tok", 0) > mt:  # (vLLM's check against the request's max_tokens)
            raise BadRequest(f"min_tokens must be less than or equal to max_tokens={mt}, got {ex['min_tok']}.",
                             "min_tokens", ex["min_tok"])
        attrs.update(ex)
        if attrs.get("lp_gen") and mt > 1:
            raise BadRequest("echo with logprobs gives the log-probabilities of the prompt's tokens and of the first "
                             "generated token: max_tokens must be 1 (prompt_logprobs takes any max_tokens).",
                             "max_tokens", mt)
        salt = b.get("cache_salt")
        if salt is not None and (not isinstance(salt, str) or not salt):  # vLLM's check and text
            raise BadRequest("Parameter 'cache_salt' must be a non-empty string if provided.", "cache_salt", salt)
        loop, q = asyncio.get_running_loop(), asyncio.Queue()
        r = Req(prompt, mt, temp, top_k, top_p, seed, lambda t, f: loop.call_soon_threadsafe(q.put_nowait, (t, f)), label)
        r.min_p, r.pen = min_p, pen
        r.salt, r.ignore_eos = salt, b.get("ignore_eos") is True
        r.thinking, r.budget = thinking, budget  # the scheduler's thinking budget / loop guard (it sees token ids)
        for k, v in attrs.items():  # everything the scheduler reads is set before it can see the request
            setattr(r, k, v)
        sched.submit(r)
        return r, q

    async def tokens(r, q, req):
        """(new token ids, finish) until finished. The request is cancelled when the client goes away: checked about
        once a second even while tokens flow, and whenever the response is torn down early (generator closed)."""
        done, last = False, time.time()
        try:
            while True:
                try:
                    t, f = await asyncio.wait_for(q.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    t, f = None, None
                if time.time() - last > 1.0 or t is None:
                    last = time.time()
                    if await req.is_disconnected():
                        return
                if t is None:
                    continue
                if f == "error":
                    raise EngineGone(r.error or sched.error or "the engine stopped", r.retry_after)
                yield t, f
                if f:
                    done = True
                    return
        finally:
            if not done:
                r.cancelled = True

    tlog = open("/work/results/serve/timing.log", "a")

    def timing(r):
        """one line per request at its first streamed text: ms between the marks, and when its body began (epoch s: a
        burst's arrival spread)"""
        th, d = getattr(r, "th", None), lambda a, b: f"{1e3 * (b - a):.0f}" if a and b else "-"
        if not th:
            return
        tlog.write(f"#{r.id} prompt {len(r.prompt):,} (reused {r.cached:,}{' ' + r.reuse if r.cached else ''}) · body {d(th[0], th[1])} · parse {d(th[1], th[2])} · "
                   f"render {d(th[2], th[3])} · tokenize {d(th[3], th[4])} · queued→placed {d(r.t0, r.t_place)} · "
                   f"placed→prefill done {d(r.t_place, r.t_pf)} · prefill done→first token {d(r.t_pf, r.t_first)} · "
                   f"first token→SSE {d(r.t_first, r.t_sse)} · total {d(th[0], r.t_sse)} ms · at {th[0]:.3f}\n")
        tlog.flush()

    def usage(r, n_out):
        np = getattr(r, "n_prompt", len(r.prompt))  # without tokens forced onto the prompt's end (tool_choice)
        n_out = max(n_out, r.n_out)  # the scheduler's count includes the EOS token (as vLLM's)
        return {"prompt_tokens": np, "completion_tokens": n_out, "total_tokens": np + n_out,
                "prompt_tokens_details": {"cached_tokens": r.cached},
                "completion_tokens_details": {"reasoning_tokens": min(r.n_think, n_out)}}

    @app.get("/health")
    async def health():
        out = {"status": "ok", "busy": sched.busy()}
        kv = getattr(sched, "kv", None)  # kvguard: memory and the KV pool (a snapshot)
        if kv is not None:
            out.update(kv.health())
            if not out["memory"]["admitting"]:
                out["status"] = "low memory"
        return out

    @app.get("/metrics")
    async def metrics():
        """Prometheus text with vLLM's names for what the bench reads (requests running / waiting, token counters,
        speculative counters — also per draft position), the drafter rounds per draft position and slot and by verify
        rows (the engine's GPU-timed parts), P168 copy lookups / rounds, decode steps by sequences (count, ms inside
        the step, ms between step starts and its count), the tokens each slot's caches hold and the P146 checkpoints
        (saved, not saved for want of room, given back for room or saved over, chunk-end ones thinned)."""
        run, wait = sched.counts()
        st, lab = sched.stats, f'{{model_name="{served}"}}'
        rows = [("gauge", "vllm:num_requests_running", run), ("gauge", "vllm:num_requests_waiting", wait),
                ("counter", "vllm:prompt_tokens_total", st["prompt"]),
                ("counter", "vllm:prompt_tokens_cached_total", st["cached"]),
                ("counter", "vllm:generation_tokens_total", st["out"]),
                ("counter", "vllm:request_success_total", st["requests"]),
                ("counter", "vllm:spec_decode_num_drafts_total", st.get("drafts", 0)),
                ("counter", "vllm:spec_decode_num_draft_tokens_total", st.get("draft_tokens", 0)),
                ("counter", "vllm:spec_decode_num_accepted_tokens_total", st.get("accepted", 0))]
        txt = "".join(f"# TYPE {n.removesuffix('_total')} {t}\n{n}{lab} {v}\n" for t, n, v in rows)
        ap, vp = list(st.get("acc_pos", ())), list(st.get("ver_pos", ()))  # drafter rounds, per draft position
        if ap:
            txt += "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos counter\n" + "".join(
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{model_name="{served}",position="{i}"}} {v}\n'
                for i, v in enumerate(ap))
            txt += "".join(f'{names.METRIC}spec_verified_per_pos_total{{position="{i}"}} {v}\n'
                           for i, v in enumerate(vp))
            n = len(ap)
            for s, z in sorted(dict(st.get("slot_pos", {})).items()):  # by slot (a stream while it holds the slot)
                z = list(z)
                txt += f'{names.METRIC}spec_slot_rounds_total{{slot="{s}"}} {z[0]}\n' + "".join(
                    f'{names.METRIC}spec_slot_{w}_per_pos_total{{slot="{s}",position="{i}"}} {z[o + i]}\n'
                    for w, o in (("accepted", 1), ("verified", 1 + n)) for i in range(n))
        for R, v in sorted(dict(getattr(sched, "vrows", {})).items()):  # drafter rounds by verify rows (GPU-timed)
            for name, x in zip(("rounds", "seqs", "verified", "accepted", "verify_ms", "draft_ms", "accept_ms"),
                               list(v)):
                txt += f'{names.METRIC}spec_{name}_total{{rows="{R}"}} {x}\n'
        if getattr(sched, "copy", None) is not None:  # P168 copy drafts: lookups with a copy / none, rounds, whole
            txt += "".join(f'{names.METRIC}copy_{k}_total {v}\n' for k, v in dict(sched.copy.c).items())
        for B, v in sorted(dict(sched.rstats).items()):
            for name, x in zip(("steps", "engine_ms", "wall_ms", "wall_steps"), v):
                txt += f'{names.METRIC}decode_{name}_total{{b="{B}"}} {x}\n'
        for i, busy, n in sched.slot_status():
            txt += f'{names.METRIC}slot_tokens{{slot="{i}",busy="{int(busy)}"}} {n}\n'
        if getattr(sched, "kv", None) is not None:  # KV pool chunks, MemAvailable per node
            txt += sched.kv.metrics()
        if getattr(sched, "ck_n", 0):  # P146 checkpoints: saved, not saved (no room), given back / saved over, thinned
            txt += "".join(f"# TYPE {names.METRIC}prefix_ckpt_{k} counter\n{names.METRIC}prefix_ckpt_{k}_total "
                           f"{getattr(sched, 'ck_' + k, 0)}\n" for k in ("saved", "skipped", "evicted", "thinned"))
            if getattr(sched, "ck_ex", False):  # server.checkpoint_resend: requests placed on a resend checkpoint
                txt += (f"# TYPE {names.METRIC}prefix_resend_hits counter\n"
                        f"{names.METRIC}prefix_resend_hits_total {sched.ex_hits}\n")
        if getattr(sched, "disk", None) is not None:  # [prefix]: saves, restores, failures, points and bytes on disk
            txt += sched.disk.metrics(names.METRIC)
        if METRICS is not None:  # MODEL: the model's own lines (e.g. names an earlier release of it exported)
            txt += METRICS(sched)
        return PlainTextResponse(txt)

    def card():
        """OpenAI's model object (vLLM's fields) and Anthropic's (type, display_name, created_at, max_input_tokens,
        max_tokens) in one"""
        now = int(time.time())
        return {"id": served, "object": "model", "created": now, "owned_by": f"{names.STEM}-engine",
                "root": served, "parent": None, "max_model_len": ctx, "type": "model", "display_name": served,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "max_input_tokens": ctx,
                "max_tokens": min(default_max, ctx) if default_max > 0 else ctx}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [card()], "first_id": served, "last_id": served, "has_more": False}

    @app.get("/v1/models/{name:path}")
    async def model(name: str):
        return card() if name == served else err(404, f"The model `{name}` does not exist.", "model")

    @app.get("/version")
    async def version():
        return {"version": settings.version(), "engine": "plus"}

    @app.post("/tokenize")
    async def tokenize(req: Request):
        """vLLM's /tokenize: {prompt} or {messages, tools, chat_template_kwargs, add_generation_prompt} →
        {count, max_model_len, tokens, token_strs}."""
        try:
            b = await parse(await req.body())
            if "messages" in b:
                thinking, level = thinking_mode(b)
                tl = normalize_tools(b.get("tools"))
                if none_drops and b.get("tool_choice") == "none":
                    tl = None
                rd = await off(chat.render, normalize_messages(b["messages"]), tl, thinking,
                               level, b.get("chat_template_kwargs"),
                               add_generation_prompt=b.get("add_generation_prompt", True))
                ids = await encode(rd)
            else:
                ids = await off(chat.encode, str(b["prompt"]))
        except (TemplateError, ValueError, KeyError, TypeError) as e:
            return err(400, str(e), getattr(e, "param", None))
        strs = [chat.tok.id_to_token(i) for i in ids] if b.get("return_token_strs") else None
        return {"count": len(ids), "max_model_len": ctx, "tokens": ids, "token_strs": strs}

    @app.post("/detokenize")
    async def detokenize(req: Request):
        try:
            b = await parse(await req.body())
            ids = check_ids(b["tokens"], vocab, "tokens", empty=True)
            return {"prompt": await off(chat.tok.decode, ids, skip_special_tokens=False)}
        except (ValueError, KeyError, TypeError) as e:
            return err(400, str(e))

    async def chat_begin(b, th, arr, label="chat"):
        """A chat request (its parsed body b; th: its timing marks, arr: sched.arrive()'s key) rendered, encoded and
        submitted → its state (r, q, thinking, tl, tc, one_call: what chat_run and the reply's form read).
        /v1/responses comes here with the chat body its input makes (responses.to_chat): the same template, efforts,
        budget, forcing, grammar and scheduler. Raises a 400's exceptions (BadRequest, TemplateError, ValueError,
        KeyError, TypeError)."""
        if "messages" not in b:
            raise BadRequest("Field required: messages", "messages")
        thinking, level = thinking_mode(b)
        tl = normalize_tools(b.get("tools"))
        tc, named = tool_choice(b, tl)
        if none_drops and tc == "none":
            tl = None  # (the tools neither rendered nor parsed)
        kw = chat.template_kwargs(b)  # chat_template_kwargs + the model's options from other fields (chat_model)
        one_call = bool(tl) and tc != "none" and (tc == "named" or b.get("parallel_tool_calls") is False)
        rd = await off(chat.render, normalize_messages(b["messages"]), tl, thinking, level, kw)
        thinking = rd.reasoning  # the reply starts inside <think> (not when continuing a raw last assistant turn)
        th.append(time.time())
        prompt = await encode(rd)
        n_prompt = len(prompt)
        th.append(time.time())
        # tool_choice required / named: the reply starts with a call (vLLM: a grammar from the first token, or right
        # after the thinking) — here the call's opening tokens are forced there: required: <tool_calls><tool_call>;
        # named: and the name, as the template writes it (MODEL: a template without a parallel_tool_calls switch: one
        # call is enforced by the stop at </tool_call>)
        force = chat.force_ids(named) if tc == "named" else (
            chat.force_ids(tools=tl) if force_tools else chat.force_ids()) if tc == "required" else None
        fsel = None
        if force and isinstance(force[0], (list, tuple)):
            # MODEL: openings to choose from (e.g. required where a call's opening names its tool: one a tool) —
            # their common tokens (at least one) are forced, the reply draws the rest among them (Req.fsel)
            alts = [list(a) for a in force]
            n = 0
            while all(len(a) > n for a in alts) and all(a[n] == alts[0][n] for a in alts):
                n += 1
            force, fsel = alts[0][:n], [a[n:] for a in alts]
        if force and not thinking:
            cut = getattr(rd, "off", 0)
            if cut:
                # MODEL (Rendered.off): the off form's last prompt tokens, whose place the forced opening takes
                # — but not the opening's first tokens the prompt then ends with (its message start)
                base = prompt[:len(prompt) - cut]
                k = next(k for k in range(min(len(base), len(force)), -1, -1)
                         if list(base[len(base) - k:]) == list(force[:k]))
                force = force[k:]
                p2 = list(base) + force
                if hasattr(prompt, "media"):  # (chat.Prompt: its media plan stays — the cut is after its rows)
                    p2 = type(prompt)(p2)
                    p2.media = prompt.media
                prompt, n_prompt = p2, len(base)
            else:
                prompt = prompt + force
        # P146: the prompt's last tokens a next turn renders otherwise (MODEL: Rendered.tail, e.g. m5n's thinking-off
        # [THINK][/THINK]; the forced call opening after it) — the prompt-end checkpoint goes before them
        back = getattr(rd, "tail", 0)
        back += len(force) if back and force and not thinking else 0
        # thinking budget: vLLM's thinking_token_budget (also thinking_budget); 0 = answer at once; else the setting
        budget = next((b[k] for k in ("thinking_token_budget", "thinking_budget") if b.get(k) is not None), None)
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 0):
            raise BadRequest(f"thinking_token_budget must be a non-negative integer, got {budget}.",
                             "thinking_token_budget", budget)
        if budget is None:
            budget = think_cfg.get(f"budget_{level}", 0) or None if thinking else None
        extra = {"th": th, "n_prompt": n_prompt, "arr": arr, **({"ck_back": back} if back else {})}
        if getattr(rd, "no_think", False):
            # MODEL (Rendered.no_think): thinking off as a reply that writes its own header (e.g. a call's, whose
            # recipient is the tool) — no thinking in it: budget 0, and a thinking header later in the reply too
            # becomes the answer's (think_answer), as once the server closed the thinking
            budget, extra["forced"] = 0, "off"
        pt = pred_texts(b.get("prediction")) if pred_max else []
        if pt:  # decode.prediction: a copy source beside the history (never prompt text: no cache key changes)
            pr = await off(pred_of, pred_enc, pt, pred_max)
            if pr is not None:
                extra["pred"] = pr
        if force or fsel:
            extra["force"], extra["prefix_out"] = (None, force or None) if not thinking else (force, None)
            if fsel:
                extra["fsel"] = fsel
            elif guide is not None:  # P808: the rest of the call under its grammar (the matcher took the opening)
                extra["gm"] = await off(guide.matcher, tl, named, one_call, force)
        elif guide is not None and tc == "auto" and tl:  # P808: each call the model opens, under the call grammar
            extra["gm_arm"] = await off(guide.arm, tl)
        if tl and tc != "none" and (tc == "named" or b.get("parallel_tool_calls") is False):
            extra["stop_tok"] = chat.call_end  # one tool block, then the reply ends
            extra["one_call"] = True  # (header mode — chat.think_open a sequence: the forced call's message end)
        rf, api = rformat(b), []
        if rf is not None and not (tl and tc in ("required", "named")):
            # response_format: the answer under the schema's grammar (grammar.JsonGuide). Beside tools, OpenAI's
            # meaning (the Agents SDK's output_type + tools: calls in the turns, the schema the final answer's):
            # tool_choice auto with P808 on — where the answer starts the reply is a call block (the call grammar of
            # required, unconstrained by the schema) or the schema's JSON (grammar.Either; P808's auto arm not set);
            # without P808 the schema's grammar takes the reply. required / named: the forced call as without
            # response_format (above; the schema not applied to it — no 400)
            extra.pop("gm_arm", None)
            calls = await off(guide.calls, tl, one_call) if guide is not None and tc == "auto" and tl else None
            if thinking:  # (vLLM: structured output after the reasoning — from the token after think_end; TF's
                # `after`: the thinking is free; MODEL *opt* chat.json_after = (trigger, outside_thinking))
                trig, outside = getattr(chat, "json_after", None) or (chat.think_end, False)
                extra["gm_arm"] = await off(jguide.arm, rf, trig, outside) if calls is None else \
                    await off(jguide.either, rf, calls, trig, outside)
            else:
                extra["gm"] = await off(jguide.matcher, rf) if calls is None else await off(jguide.either, rf, calls)
        if rf is not None:
            api.append("response_format")
        glp, gf = chat_glp(b)
        api += gf
        if glp is not None:
            extra["glp"] = glp
        r, q = submit(prompt, b, label, thinking, budget, api_fields=tuple(api), **extra)
        # (stopped: the stop string that ended the reply, chat_run's — /v1/messages' stop_sequence)
        return SimpleNamespace(b=b, r=r, q=q, thinking=thinking, tl=tl, tc=tc, one_call=one_call, glp=glp,
                               stopped=None)

    def stop_strs(b):
        return [b["stop"]] if isinstance(b.get("stop"), str) else list(b.get("stop") or [])

    async def chat_run(c, req, stops, lpp=None):
        """chat_begin's request → events (kind, value) and the final finish reason / token count. Stop strings end the
        answer (not returned); the last len−1 characters of reasoning / content wait — a stop may span pieces. lpp (a
        list; the request's glp asked): each token's log-probability values appended as its tokens come (glp_vals)."""
        b, r, q, thinking, tl, tc, one_call = c.b, c.r, c.q, c.thinking, c.tl, c.tc, c.one_call
        n, started = 0, False
        par = Parser(chat, thinking, tl, tc == "none", max_calls=1 if one_call else None,
                     **({"stream": bool(b.get("stream"))} if PARSER_STREAM else {}),
                     **({"stops": tuple(stops)} if PARSER_STOPS else {}))
        hold = max(len(s) for s in stops) - 1 if stops else 0
        held = {"reasoning": "", "content": ""}
        async for t, f in tokens(r, q, req):
            if not started:  # the engine's first output: ("start", None) — the stream's role chunk goes now
                started = True
                yield ("start", None)
            if c.glp is not None and lpp is not None:
                lpp.extend(glp_vals(r, n, t))
            n += len(t)
            evs = par.feed(t, final=f or False)  # (the finish reason: "length" tells a cut-off reply)
            if stops:
                out = []
                for kind, v in evs:
                    if kind not in held:
                        out.append((kind, v))
                        continue
                    held[kind] += v
                    hits = [(held[kind].find(s), s) for s in stops if s and s in held[kind]]
                    if hits:  # (the first in the text; c.stopped: which string — the first listed at a tie)
                        at, c.stopped = min(hits, key=lambda h: h[0])
                        out.append((kind, held[kind][:at]))
                        held[kind], f = "", "stop"
                        r.cancelled = True
                        break
                    cut = max(0, len(held[kind]) - hold)
                    out.append((kind, held[kind][:cut]))
                    held[kind] = held[kind][cut:]
                if f:
                    out += [(k, v) for k, v in held.items() if v]
                evs = [(k, v) for k, v in out if v or k not in held]
            for ev in evs:
                yield ev
            if f:
                yield ("finish", ("stop" if f == "abort" else f, n))
                return

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Request):
        th = [time.time()]  # timing marks (results/serve/timing.log): handler start, body read, parsed, rendered, encoded
        arr = sched.arrive()  # (server.prefill_gather_ms: prompts on their way join the first read; Req.arr clears it)
        raw = await req.body()
        th.append(time.time())
        try:
            b = await parse(raw)
        except ValueError as e:
            return err(400, f"invalid JSON body: {e}")
        th.append(time.time())
        try:
            c = await chat_begin(b, th, arr)
        except (TemplateError, ValueError, KeyError, TypeError) as e:
            return err(400, str(e), getattr(e, "param", None))
        r, tc, glp = c.r, c.tc, c.glp
        show_reasoning = b.get("include_reasoning", True) is not False  # vLLM: still generated, returned as null
        cid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
        stops = stop_strs(b)

        lpp = []  # the reply's log-probabilities (glp): the tokens' values not yet given out (glp_vals)

        def chunk(delta, finish=None):
            c = {"index": 0, "delta": delta, "finish_reason": finish}
            if lpp:  # (a stream: the tokens since the last chunk — their text may be held back by a stop string)
                c["logprobs"] = {"content": chat_lp(lpp, glp)}
                lpp.clear()
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": served, "choices": [c]}

        def run():
            return chat_run(c, req, stops, lpp)

        if b.get("stream"):
            inc = (b.get("stream_options") or {}).get("include_usage", False)

            async def sse():
                try:
                    async for x in sse_events():
                        yield x
                except EngineGone as e:
                    yield f"data: {json.dumps({'error': {'message': str(e), 'type': ERR_TYPE[503], 'param': None, 'code': 503}})}\n\n"
                yield "data: [DONE]\n\n"

            async def sse_events():
                ntool = 0
                async for kind, v in run():
                    if kind == "start":  # vLLM: the role chunk with the first generated token (one the parser hides too)
                        yield f"data: {json.dumps(chunk({'role': 'assistant', 'content': ''}))}\n\n"
                    elif kind == "reasoning":
                        if r.t_sse is None:
                            r.t_sse = time.time()
                            timing(r)
                        if show_reasoning:  # vLLM 0.32 names it `reasoning`; older clients read `reasoning_content`
                            yield f"data: {json.dumps(chunk({'reasoning': v, 'reasoning_content': v}), ensure_ascii=False)}\n\n"
                    elif kind == "content":
                        if r.t_sse is None:
                            r.t_sse = time.time()
                            timing(r)
                        yield f"data: {json.dumps(chunk({'content': v}), ensure_ascii=False)}\n\n"
                    elif kind == "tool_delta":  # vLLM's streaming: the name first, then the arguments in pieces
                        yield f"data: {json.dumps(chunk({'tool_calls': [v]}), ensure_ascii=False)}\n\n"
                    elif kind == "tool":
                        ntool += 1  # the whole call: already streamed as its deltas (the finish reason counts the
                        # parse's calls — a call streamed live that the parse then refused is none, Mia's 0048)
                    else:
                        fin, n = v
                        tcf = 'tool_calls' if ntool and fin == 'stop' and tc != "named" else fin  # vLLM's rule
                        yield f"data: {json.dumps(chunk({}, tcf))}\n\n"
                        if inc:
                            u = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": served,
                                 "choices": [], "usage": usage(r, n)}
                            yield f"data: {json.dumps(u)}\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        reasoning, content, calls, fin, n = "", "", [], "stop", 0
        try:
            async for kind, v in run():
                if kind == "reasoning":
                    reasoning += v
                elif kind == "content":
                    content += v
                elif kind == "tool":
                    calls.append({k: v[k] for k in ("id", "type", "function")})
                elif kind == "finish":
                    fin, n = v
        except EngineGone as e:
            return err(503, str(e), retry=e.retry)
        if r.cancelled and fin != "stop":
            return err(499, "client closed request")
        rs = (reasoning or None) if show_reasoning else None
        msg = {"role": "assistant", "content": content or (None if calls else ""), "reasoning": rs, "reasoning_content": rs}
        if calls:
            msg["tool_calls"], fin = calls, ("tool_calls" if fin == "stop" and tc != "named" else fin)
        if tc in ("required", "named"):
            msg["content"] = content  # vLLM: "" rather than null
        ch = {"index": 0, "message": msg, "finish_reason": fin}
        if glp is not None:  # (asked: every token sent)
            ch["logprobs"] = {"content": await off(chat_lp, list(lpp), glp)}
        return {"id": cid, "object": "chat.completion", "created": created, "model": served,
                "choices": [ch], "usage": usage(r, n)}

    async def kept(rid, caller, history, resp):
        """store true: resp (store set) kept with its history (in a thread: the JSON and its compression)"""
        resp["store"] = bool(store is not None and resp["store"] and
                             await asyncio.to_thread(store.put, rid, caller, history, dict(resp, store=True)))

    @app.post("/v1/responses")
    async def responses_create(req: Request):
        """OpenAI's Responses API on the chat path (server/responses.py): the input → the chat body → chat_begin,
        the reply's events → output items / stream events"""
        th = [time.time()]
        arr = sched.arrive()
        raw = await req.body()
        th.append(time.time())
        try:
            rb = await parse(raw)
        except ValueError as e:
            return err(400, f"invalid JSON body: {e}")
        th.append(time.time())
        caller = req.scope.get(CALLER, "")
        try:
            pid = rb.get("previous_response_id") if isinstance(rb, dict) else None
            past = None
            if pid is not None:
                past = await asyncio.to_thread(store.history, pid, caller) if store is not None else None
                if past is None:
                    return err(404, f"Previous response with id '{pid}' not found.", "previous_response_id")
            cb, items = responses.to_chat(rb, past)
            stops = stop_strs(cb)
            bg = rb.get("background") is True
            if bg and store is None:
                raise BadRequest("background: true needs the response store (server.responses_store_mib 0 keeps none)",
                                 "background")
            if bg and (len(bgjobs) >= BG_JOBS or sum(j["caller"] == caller for j in bgjobs.values()) >= BG_PER_KEY):
                mine = len(bgjobs) < BG_JOBS
                return JSONResponse({"error": {"message": "too many background responses are queued or running "
                                               + ("for this API key" if mine else "on this server")
                                               + "; retry when one ends", "type": "RateLimitError", "param": "background",
                                               "code": "background_limit_exceeded"}}, status_code=429)
            c = await chat_begin(cb, th, arr, "responses")
        except (TemplateError, ValueError, KeyError, TypeError) as e:
            return err(400, str(e), getattr(e, "param", None))
        r = c.r
        rid = f"resp_{uuid.uuid4().hex}"
        out = responses.Out(rid, responses.echo(rb, served, r.temp, r.top_p, pid), *responses.out_names(rb))
        history = list(past or ()) + items

        def first(kind):
            if r.t_sse is None and kind in ("reasoning", "content"):
                r.t_sse = time.time()
                timing(r)

        # the reply's log-probabilities (include message.output_text.logprobs): the tokens' values as they come (lpp,
        # chat_run), a content piece takes the ones since the last piece — a reasoning piece's go (none in Responses),
        # but a batch that ends the reasoning and starts the answer goes with the answer (rmark: lpp's length at the
        # last reasoning piece; grown since: those first entries were the reasoning's)
        lpp, lpm = ([] if c.glp is not None else None), [None]

        def lps_of(kind, v):
            if lpp is None or kind == "start" or (kind in ("reasoning", "content") and not v):
                return None
            if kind == "reasoning":
                lpm[0] = len(lpp)
                return None
            if kind != "content":
                lpp.clear()
                lpm[0] = None
                return None
            if lpm[0] is not None and len(lpp) > lpm[0]:
                del lpp[:lpm[0]]
            lpm[0] = None
            v = chat_lp(lpp, c.glp)
            lpp.clear()
            return v

        if bg:  # background: true — the response at once (queued), its turn on after the POST (TensorFold's create)
            job = {"out": out, "caller": caller, "state": "queued", "cancel": False, "end": asyncio.Event(), "r": r}
            bgjobs[rid] = job

            class Gone:  # (the turn's "client": it goes away only at a cancel)
                @staticmethod
                async def is_disconnected():
                    return job["cancel"]

            async def turn():
                fin = None
                try:
                    async for kind, v in chat_run(c, Gone, stops, lpp):
                        if kind == "finish":
                            fin = v
                            continue
                        job["state"] = "in_progress"
                        out.feed(kind, v, lps_of(kind, v))
                    if job["cancel"] or fin is None:  # cancelled: the response as it stood, status cancelled
                        out.end("stop", usage(r, r.n_out))
                        out.resp["status"] = "cancelled"
                        for x in out.resp["output"]:
                            if x.get("status") == "in_progress":
                                x["status"] = "incomplete"
                    else:
                        out.end(fin[0], usage(r, fin[1]))
                except Exception as e:  # noqa: BLE001  (an engine error: the response failed, kept so GET tells it)
                    r.cancelled = True
                    out.fail(str(e) or type(e).__name__)
                    out.resp = out.response("failed", error={"code": "server_error", "message": str(e) or
                                                             type(e).__name__})
                finally:
                    try:
                        await kept(rid, caller, history, out.resp)
                    finally:
                        bgjobs.pop(rid, None)
                        job["end"].set()
            job["task"] = asyncio.ensure_future(turn())
            return out.response("queued")

        if cb.get("stream"):
            async def sse():
                def line(e):
                    return f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"
                for e in out.begin():
                    yield line(e)
                run, nxt = chat_run(c, req, stops, lpp), None
                try:
                    fin, last = None, time.time()
                    while True:
                        # a ": ping" comment after PING_S without a line (a long prompt's read: a proxy closes an
                        # idle stream), the reply's events as they come
                        nxt = nxt or asyncio.ensure_future(run.__anext__())
                        done, _ = await asyncio.wait({nxt}, timeout=max(0.0, last + PING_S - time.time()))
                        if not done:
                            last = time.time()
                            yield ": ping\n\n"
                            continue
                        try:
                            kind, v = nxt.result()
                        except StopAsyncIteration:
                            break
                        finally:
                            nxt = None if done else nxt
                        if kind == "finish":
                            fin = v
                            continue
                        first(kind)
                        for e in out.feed(kind, v, lps_of(kind, v)):
                            last = time.time()
                            yield line(e)
                    if fin is None:  # (the client went away: the request is cancelled)
                        return
                    for e in out.end(fin[0], usage(r, fin[1])):
                        yield line(e)
                    await kept(rid, caller, history, out.resp)
                    for e in out.terminal():
                        yield line(e)
                except Exception as e:  # noqa: BLE001 — the stream ends with error + response.failed, whatever broke
                    r.cancelled = True
                    for x in out.fail(str(e) or type(e).__name__):
                        yield line(x)
                finally:  # (the client went away: the reply's loop closed — its tokens' loop cancels the request)
                    if nxt is not None:
                        nxt.cancel()
                    else:
                        await run.aclose()
            # (no proxy buffering: the events as they come)
            return StreamingResponse(sse(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        fin = None
        try:
            async for kind, v in chat_run(c, req, stops, lpp):
                if kind == "finish":
                    fin = v
                else:
                    out.feed(kind, v, lps_of(kind, v))
        except EngineGone as e:
            return err(503, str(e), retry=e.retry)
        if fin is None:
            return err(499, "client closed request")
        out.end(fin[0], usage(r, fin[1]))
        await kept(rid, caller, history, out.resp)
        return out.resp

    @app.get("/v1/responses/{rid}")
    async def responses_get(rid: str, req: Request):
        """a stored response (store true) of the same caller — a background one still queued or running as it stands
        (status queued / in_progress); else 404"""
        job = bgjobs.get(rid)
        if job is not None and job["caller"] == req.scope.get(CALLER, ""):
            return job["out"].response(job["state"])
        rec = await asyncio.to_thread(store.get, rid, req.scope.get(CALLER, "")) if store is not None else None
        if rec is None:
            return err(404, f"Response with id '{rid}' not found.", "response_id")
        return rec["response"]

    @app.post("/v1/responses/{rid}/cancel")
    async def responses_cancel(rid: str, req: Request):
        """a background response still queued or running stops: the response as it stands (status cancelled) once it
        ended (at most BG_CANCEL_WAIT_S); again for one already cancelled; 400 for one not made with background: true
        or already ended otherwise; 404 when there is none (TensorFold's responses_background.zig cancel 461-475)"""
        caller = req.scope.get(CALLER, "")
        job = bgjobs.get(rid)
        if job is not None and job["caller"] == caller:
            job["cancel"] = job["r"].cancelled = True
            try:
                await asyncio.wait_for(job["end"].wait(), BG_CANCEL_WAIT_S)
            except asyncio.TimeoutError:
                return dict(job["out"].response("cancelled"))
            return job["out"].resp
        rec = await asyncio.to_thread(store.get, rid, caller) if store is not None else None
        if rec is None:
            return err(404, f"Response with id '{rid}' not found.", "response_id")
        kept_ = rec["response"]
        if not kept_.get("background"):
            return err(400, "only a response created with background: true can be cancelled", "response_id")
        if kept_.get("status") == "cancelled":
            return kept_
        return err(400, f"the response has already ended (status {kept_.get('status')}); only a queued or in-progress "
                        "one can be cancelled", "response_id")

    def aerr(code, msg, retry=None):
        """Anthropic's error body (messages.error); retry: a Retry-After header (seconds)"""
        return JSONResponse(messages.error(code, msg), status_code=code,
                            **({"headers": {"Retry-After": str(int(retry))}} if retry else {}))

    def a400(e):
        """a 400's exception → Anthropic's error; a prompt past the context in the API's words (Claude Code compacts
        the conversation on them)"""
        if isinstance(e, BadRequest) and e.param == "input_tokens":
            return aerr(400, f"prompt is too long: {e.value} tokens > {ctx} maximum")
        return aerr(400, str(e))

    @app.post("/v1/messages")
    async def messages_create(req: Request):
        """Anthropic's Messages API on the chat path (server/messages.py): the request → the chat body → chat_begin,
        the reply's events → content blocks / stream events"""
        th = [time.time()]
        arr = sched.arrive()
        raw = await req.body()
        th.append(time.time())
        try:
            mb = await parse(raw)
        except ValueError as e:
            return aerr(400, f"invalid JSON body: {e}")
        th.append(time.time())
        try:
            cb = messages.to_chat(mb, served)
            c = await chat_begin(cb, th, arr, "messages")
        except (TemplateError, ValueError, KeyError, TypeError) as e:
            return a400(e)
        r, stops = c.r, stop_strs(cb)
        out = messages.Out(f"msg_{uuid.uuid4().hex}", served)

        def done(fin):
            """the reply's end → Out.end's events (the stop string, whether the context's end cut it)"""
            return out.end(fin[0], messages.usage_of(usage(r, fin[1])), c.stopped,
                           fin[0] == "length" and r.max_tokens < cb["max_tokens"])

        if cb.get("stream"):
            async def sse():
                run, nxt, started = chat_run(c, req, stops), None, False
                try:
                    fin, last = None, time.time()
                    while True:
                        # `event: ping` after PING_S without an event (a long prompt's read: before message_start
                        # too), the reply's events as they come
                        nxt = nxt or asyncio.ensure_future(run.__anext__())
                        done_, _ = await asyncio.wait({nxt}, timeout=max(0.0, last + PING_S - time.time()))
                        if not done_:
                            last = time.time()
                            yield messages.PING
                            continue
                        try:
                            kind, v = nxt.result()
                        except StopAsyncIteration:
                            break
                        finally:
                            nxt = None if done_ else nxt
                        if kind == "finish":
                            fin = v
                            continue
                        if kind == "start":  # (the engine's first output: the prompt's reuse is known)
                            started, last = True, time.time()
                            yield messages.sse(out.start(messages.usage_of(usage(r, 0)))[0])
                            continue
                        if r.t_sse is None and kind in ("reasoning", "content"):
                            r.t_sse = time.time()
                            timing(r)
                        for e in out.feed(kind, v):
                            last = time.time()
                            yield messages.sse(e)
                    if fin is None:  # (the client went away: the request is cancelled)
                        return
                    if not started:
                        yield messages.sse(out.start(messages.usage_of(usage(r, 0)))[0])
                    for e in done(fin):
                        yield messages.sse(e)
                except Exception as e:  # noqa: BLE001 — the stream ends with an error event, whatever broke
                    r.cancelled = True
                    for x in out.fail(503 if isinstance(e, EngineGone) else 500, str(e) or type(e).__name__):
                        yield messages.sse(x)
                finally:  # (the client went away: the reply's loop closed — its tokens' loop cancels the request)
                    if nxt is not None:
                        nxt.cancel()
                    else:
                        await run.aclose()
            return StreamingResponse(sse(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        fin = None
        try:
            async for kind, v in chat_run(c, req, stops):
                if kind == "finish":
                    fin = v
                else:
                    out.feed(kind, v)
        except EngineGone as e:
            return aerr(503, str(e), retry=e.retry)
        if fin is None:
            return aerr(499, "client closed request")
        done(fin)
        return out.msg

    @app.post("/v1/messages/count_tokens")
    async def messages_count(req: Request):
        """the request's prompt tokens as /v1/messages renders and encodes them (template, tools, thinking mode,
        images) → {"input_tokens": n}"""
        try:
            cb = messages.to_chat(await parse(await req.body()), served, count=True)
            thinking, level = thinking_mode(cb)
            tl = normalize_tools(cb.get("tools"))
            tc, _ = tool_choice(cb, tl)
            if none_drops and tc == "none":
                tl = None
            rd = await off(chat.render, normalize_messages(cb["messages"]), tl, thinking, level,
                           chat.template_kwargs(cb))
            ids = await encode(rd)
        except (TemplateError, ValueError, KeyError, TypeError) as e:
            return a400(e)
        return {"input_tokens": len(ids)}

    @app.post("/v1/completions")
    async def completions(req: Request):
        arr = sched.arrive()  # (as the chat endpoint's)
        try:
            b = await parse(await req.body())
        except ValueError as e:
            return err(400, f"invalid JSON body: {e}")
        try:
            p = b["prompt"]
            if isinstance(p, list) and p and all(isinstance(x, (str, list)) for x in p):  # vLLM's batch form
                if len(p) > 1:
                    raise BadRequest(f"a list of {len(p)} prompts is unavailable on this server (one prompt a "
                                     "request)", "prompt")
                p = p[0]
            if not isinstance(p, (str, list)):
                raise BadRequest("prompt must be a string, a list of token ids, or a list of one of them", "prompt")
            given = isinstance(p, list)  # token ids already
            prompt = check_ids(list(p), vocab) if given else await off(chat.encode, p)
            stops = stop_list(b)
            if b.get("echo") and not b.get("logprobs"):  # (with logprobs: lp_want's form, or refused by sampling)
                raise BadRequest("echo without logprobs is unavailable on this server", "echo", b["echo"])
            want, attrs, gn = lp_want(b), {}, gen_want(b)
            if gn is not None and b.get("echo") and want is None:  # (echo: the prompt's needs prompt_lp)
                raise BadRequest("echo with logprobs (the prompt's log-probabilities) is unavailable on this server",
                                 "echo", b["echo"])
            if want is not None:  # (lp: the top tokens a row the engine keeps — ≥ 1 for the reply's first token)
                first = want[0] is not None and gn is None  # (with tok_lp the reply's tokens come from their draws)
                attrs = {"lp": max(want[0] or 0, want[1] or 0, 1 if first else 0), "lp_gen": first,
                         "lp_fields": tuple(k for k, v in zip(("logprobs", "prompt_logprobs"), want) if v is not None)}
            if gn is not None:  # the reply's log-probabilities (tok_lp)
                attrs["glp"] = gn
                attrs["lp_fields"] = tuple(attrs.get("lp_fields", ())) + ("logprobs",)
            rf = rformat(b)
            if rf is not None:  # response_format: the text under the schema's grammar from its first token
                attrs["gm"] = await off(jguide.matcher, rf)
                attrs["api_fields"] = ("response_format",)
            r, q = submit(prompt, b, "completion", arr=arr, **attrs)
        except (ValueError, KeyError, TypeError) as e:
            return err(400, str(e), getattr(e, "param", None))
        cid, created = f"cmpl-{uuid.uuid4().hex}", int(time.time())

        def chunk(text, finish=None):
            return {"id": cid, "object": "text_completion", "created": created, "model": served,
                    "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": None}]}

        hold = max((len(s) for s in stops), default=1) - 1

        def stop_cut(held, txt, f):
            """`stop`: (text to send now, held back, finish) — the text before the first stop string (the reply ends
            there: finish "stop", the request cancelled), else all but the last len − 1 characters (a stop may span
            pieces; all of it at the reply's end)"""
            held += txt
            hits = [held.find(s) for s in stops if s in held]
            if hits:
                r.cancelled = True
                return held[:min(hits)], "", "stop"
            cut = len(held) if f else max(0, len(held) - hold)
            return held[:cut], held[cut:], f

        if b.get("stream"):
            inc = (b.get("stream_options") or {}).get("include_usage", False)

            async def sse():
                det, n, held, lpv, at = Detok(chat), 0, "", [], 0
                try:
                    async for t, f in tokens(r, q, req):
                        if gn is not None:  # (the reply's log-probabilities: given with the next chunk that goes out)
                            lpv += glp_vals(r, n, t)
                        n += len(t)
                        txt = (det.add(t) if t else "") + (det.flush() if f else "")
                        f0 = f
                        if stops:
                            txt, held, f = stop_cut(held, txt, f)
                        if txt or f:
                            c = chunk(txt, None if not f else ('stop' if f == 'abort' else f))
                            if lpv:
                                c["choices"][0]["logprobs"], at = comp_lp(lpv, gn, at)
                                lpv = []
                            yield f"data: {json.dumps(c, ensure_ascii=False)}\n\n"
                        if f and inc:  # vLLM: one last chunk with no choices and the usage
                            u = {"id": cid, "object": "text_completion", "created": created, "model": served,
                                 "choices": [], "usage": usage(r, n)}
                            yield f"data: {json.dumps(u)}\n\n"
                        if f and not f0:  # (a stop string: the request is cancelled, its tokens not read further)
                            break
                except EngineGone as e:
                    yield f"data: {json.dumps({'error': {'message': str(e), 'type': ERR_TYPE[503], 'param': None, 'code': 503}})}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")
        ids, fin, det, text, held = [], "stop", Detok(chat) if stops else None, "", ""
        try:
            async for t, f in tokens(r, q, req):
                ids += t
                f0 = f
                if stops:  # (the text as it comes, to end at a stop string and cancel the rest)
                    txt, held, f = stop_cut(held, (det.add(t) if t else "") + (det.flush() if f else ""), f)
                    text += txt
                if f:
                    fin = "stop" if f == "abort" else f
                    if not f0:  # (a stop string: the request is cancelled, its tokens not read further)
                        break
        except EngineGone as e:
            return err(503, str(e), retry=e.retry)
        out = chunk(text if stops else await off(chat.decode, ids), fin)
        gv = glp_vals(r, 0, ids) if gn is not None else None
        if want is not None:
            echo, pls = await off(lp_reply, r, ids, *want, gv)
            c = out["choices"][0]
            if echo is not None:  # vLLM's echo: the text starts with the prompt
                c["logprobs"] = echo
                c["text"] = (await off(chat.decode, prompt, skip_special_tokens=False) if given else str(p)) + c["text"]
            if pls is not None:
                c["prompt_logprobs"] = pls
        if gv is not None and out["choices"][0]["logprobs"] is None:  # (logprobs without echo: the reply's tokens)
            out["choices"][0]["logprobs"] = (await off(comp_lp, gv, gn))[0]
        out["usage"] = usage(r, len(ids))
        return out

    return app
