"""The model's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): DeepSeek-V4.1-Flash-1214's
protocol as the checkpoint ships it — not a Jinja template (the card: "the encoding implementation is
authoritative"), so this file gives the frame its own Chat (chat.py: chat_model.Chat): server/dsv41_proto/encoding.py
(the checkpoint's encoding.py, unchanged) renders a conversation into a prompt with its control spans,
dsv41_proto/tokens.py turns that into ids as its tokenize_prompt does, and the parser below follows its
parse_message_from_completion_text / parse_tool_calls on the streamed reply. The frame's thinking decision
(thinking_mode with EFFORT_LEVEL below) and its incremental detokeniser (proto/stream.py Detok) are used as they are.

Requests → the encoder's messages (normalize_messages / normalize_tools, as the kit's SGLang feeds it): developer is
system; tools ride on a leading system message (an empty one is put first when the conversation has none); a tool's
function keeps name / description / parameters / strict, only those sent; `reasoning` is `reasoning_content`.

Client text never becomes a control token: the encoder marks only its own literals (and, in an assistant's text, the 8
grounding markers) as control spans; everything else is BPE-encoded without the added tokens. server.plain_specials =
false: the whole prompt through the full tokenizer instead (a client's written "<｜User｜>" becomes the token).

Efforts: the encoder's numeric "Reasoning Effort" (thinking mode only, the first message): minimal 25, low 50, medium 62,
high 75 (none named — the encoder's default "high"), xhigh 88, max 100 (the six levels the DSV4.1 recipes serve);
none / no_think / enable_thinking false → the encoder's chat mode (</think> after <｜Assistant｜>).

Parser: the output starts in reasoning when the prompt ends with <think>; "</think>" switches to content; with tools
offered, "\\n\\n<｜DSML｜ calls" starts the tool block, parsed at "</｜DSML｜ calls>" by the encoder's parse_tool_calls
(arguments as it decodes them: string="true" values JSON-quoted, the others as written). Also taken (hn 0095, vLLM
#62517): "\\n\\n<｜DSML｜ tool_calls" … "</｜DSML｜ tool_calls>" — the V4 block name the model sometimes writes. After the
block only the end token may follow (the rest is dropped, as vLLM). A block that does not parse is returned as content
text. <｜end▁of▁sentence｜> (config eos 1) ends the reply. A reply cut by max_tokens (finish "length") inside the block
gives no calls (those already closed in it too) and only the content before the block, the finish staying "length" —
Meta's muse-inference rule (serving/tool_parsers/atem.py detect_and_parse; boss 12-23), also the engines' for Mistral 5
Nano and Muse Glimmer here.

Delimiters by provenance: </think>, <｜end▁of▁sentence｜>, <think> and every ｜DSML｜ of a call block count only when
the model drew them as their own token ids; the same letters written as BPE text are text. That is how the encoder
writes them: render_message / encode_arguments_to_dsml mark only the tags' ｜DSML｜ as control spans (_special,
dsv41_proto/encoding.py:662-693, 805-819) and leave a value's text unmarked (_assistant_content, :125-129), which
tokenize_prompt encodes with every added token removed (:158-188). So a DSML example inside a value (a file about DSML,
a quoted </｜DSML｜ calls>) stays the value instead of cutting the block, a BPE </think> inside the thinking stays
thinking, a DSML block written in BPE is content. Parser.feed turns each such id into a private marker (a lone
surrogate — decoded text is valid UTF-8 and never holds one) and back into its letters when text is emitted; a block is
parsed by the encoder's parse_tool_calls on its text with the markers as the tags and a value's written ｜DSML｜ kept
out of its way (parse_block).
A parameter without its string= attribute (`<｜DSML｜ parameter name="q">8</…>`, a slip the 1214 model makes — the
official parser refuses the block): only when parse_tool_calls fails, each such parameter gets string="false" when its
value is strict finite JSON and string="true" otherwise, and the block is parsed again (the behaviour of dsgx10's
frontend/src/encoding.rs format_param_value — NOTICE; no code taken). A V3.2 block ("\\n\\n<｜DSML｜function_calls"
… "</｜DSML｜function_calls>", unspaced invoke / parameter tags — a prompt example copied, Mia 2x issue #266): only when
parse_tool_calls fails, the tags get the encoder's spacing (the parameters only when none of the block is spaced
already: all unspaced or all spaced, as Mia 2x patch 0116) and the block is parsed again. A string="false" value that
is not strict JSON (parse_tool_calls takes it and writes arguments that are not JSON): that parameter is read as
string="true", its value text (vLLM's and SGLang's DeepSeek parsers: json.loads, else the literal text). Each fallback
logs one qlog warning. An unspaced parameter tag inside a V4.1 " calls" block stays refused (text): no other server
takes it (SGLang drops the invoke, vLLM the parameter, Mia 2x refuses a mixed spelling). Anything else the official
parser refuses stays text as before.

P808 tool_grammar (common server/grammar.py, xgrammar in the image): Chat.call_grammar / grammar_vocab give the call
block in the encoder's own spelling (encoding.py:566-574, 662-693 — not xgrammar's built-in DeepSeek styles, whose
tags are text), every ｜DSML｜ the token id (the parser's rule above), a string value any text without that token, the
others JSON (the property's schema where one binds). tool_choice auto: Chat.call_trigger = (｜DSML｜, end of sentence) —
the call's opening is several tokens here, so the grammar arms at the block's first ｜DSML｜ drawn outside the thinking
and ends at the end token (the block is the reply's last part)."""
import copy
import dataclasses
import json
import math
import os
import re

from dsv41_proto import encoding as enc
from dsv41_proto.tokens import PromptTokenizer
from proto.stream import Detok, qlog

# ---- the frame's names (chat.py, proto/render.py; the Jinja path is not used here) ----------------------------------
EFFORT_LEVEL = {"minimal": "minimal", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}
EFFORT_DEFAULT = "high"
EFFORT_VALUE = {"minimal": 25, "low": 50, "medium": 62, "high": 75, "xhigh": 88, "max": 100}
THINK, THINK_END = enc.thinking_start_token, enc.thinking_end_token
CALLS = CALLS_END = CALL = CALL_END = ""
GRAMMAR = ()
KNOWN_ROLES = ("system", "user", "assistant", "tool", "latest_reminder")
KWARGS = ("drop_thinking",)  # chat_template_kwargs passed to the encoder
MSG_STARTS = (enc.USER_SP_TOKEN, enc.SYSTEM_SP_TOKEN, enc.LATEST_REMINDER_SP_TOKEN)
OFF_CLOSES_THINK = False

DSML = enc.dsml_token
EOS = enc.eos_token
BLOCKS = ((f"\n\n<{DSML}{enc.tool_calls_block_name}", f"</{DSML}{enc.tool_calls_block_name}>"),  # " calls"
          (f"\n\n<{DSML} tool_calls", f"</{DSML} tool_calls>"),                                 # V4's name (hn 0095)
          (f"\n\n<{DSML}function_calls", f"</{DSML}function_calls>"))                           # V3.2's (Mia 2x 0116)
INVOKE = f"<{DSML}{enc.tool_call_tag_name}"  # " invoke"
PARAM = f"{DSML}{enc.tool_parameter_tag_name}"  # " parameter"

# provenance markers (module doc): a control token drawn as its id → one lone surrogate in the parser's text; _UNMARK
# gives the letters back
MARK = {EOS: "\udc01", THINK: "\udc02", THINK_END: "\udc03", DSML: "\udc04"}
_UNMARK = str.maketrans({m: t for t, m in MARK.items()})
_LIT = "\udc05"  # a value's written (BPE) ｜DSML｜ while the encoder's parser reads the block
M_EOS, M_THINK, M_THINK_END, M_DSML = MARK[EOS], MARK[THINK], MARK[THINK_END], MARK[DSML]
M_BLOCKS = tuple((s.replace(DSML, M_DSML), e.replace(DSML, M_DSML)) for s, e in BLOCKS)
M_INVOKE = INVOKE.replace(DSML, M_DSML)
M_INVOKE_V32 = f"<{M_DSML}invoke"  # (V3.2's unspaced invoke)
# a parameter header written without string= (in the encoder parser's text: tags' DSML as letters, values' as _LIT)
_NO_STRING = re.compile(f'(<{PARAM} name="[^"]*")>(.*?)(</{PARAM}>)', flags=re.DOTALL)
# a string="false" parameter (its value checked for strict JSON)
_TYPED = re.compile(f'(<{PARAM} name="[^"]*" string=)"false"(>)(.*?)(</{PARAM}>)', flags=re.DOTALL)
# V3.2's unspaced tags (in a function_calls block only): invoke always, parameter when every one of the block's is so
_V32_INVOKE = re.compile(f"(</?{DSML})(invoke)\\b")
_V32_PARAM = re.compile(f"(</?{DSML})(parameter)\\b")
_V4_PARAM = f"{DSML}{enc.tool_parameter_tag_name}"


def _strict_json(v):
    """v is strict finite RFC 8259 JSON (no NaN / Infinity, no number that overflows a double)"""
    def bad(c):
        raise ValueError(c)

    def finite(x):
        if isinstance(x, float):
            return math.isfinite(x)
        if isinstance(x, list):
            return all(finite(y) for y in x)
        if isinstance(x, dict):
            return all(finite(y) for y in x.values())
        return True
    try:
        return finite(json.loads(v, parse_constant=bad))
    except (ValueError, RecursionError):
        return False


def _fill_string(text):
    """the block's text with string= added to each parameter header that lacks it: "false" for a strict JSON value,
    else "true" (module doc)"""
    return _NO_STRING.sub(lambda m: f'{m[1]} string="{"false" if _strict_json(m[2]) else "true"}">{m[2]}{m[3]}', text)


def _v32_spaced(text):
    """a V3.2 function_calls block's inside in the encoder's spacing: <｜DSML｜invoke → <｜DSML｜ invoke, and
    <｜DSML｜parameter → <｜DSML｜ parameter when no parameter of the block is spaced already (Mia 2x 0116: all
    unspaced or all spaced, never mixed — a mixed block is left as it is, which the official parser refuses)"""
    text = _V32_INVOKE.sub(r"\1 \2", text)
    if _V4_PARAM not in text:
        text = _V32_PARAM.sub(r"\1 \2", text)
    return text


def _typed_as_text(text):
    """the block's text with each string="false" parameter whose value is not strict JSON made string="true" (its
    value taken as text, as vLLM's and SGLang's DeepSeek parsers do)"""
    return _TYPED.sub(lambda m: m[0] if _strict_json(m[3]) else f'{m[1]}"true"{m[2]}{m[3]}{m[4]}', text)


def parse_block(marked, v32=False):
    """a call block's marked text (after its opening, up to and including its end) → the encoder's calls
    (tool_calls_to_openai_format's input); ValueError / AssertionError: a block the official parser does not take
    (also after the fallbacks). Fallbacks, each only where the official parser fails (module doc): v32 (a V3.2
    function_calls block) → the encoder's spacing; string= left out → filled; a string="false" value that is not strict
    JSON (the official arguments would not be JSON) → text."""
    text = marked.replace(DSML, _LIT).translate(_UNMARK)
    try:
        _, _, calls = enc.parse_tool_calls(0, text)
    except (ValueError, AssertionError):
        fixed = _v32_spaced(text) if v32 else text
        try:
            _, _, calls = enc.parse_tool_calls(0, fixed)
        except (ValueError, AssertionError):
            filled = _fill_string(fixed)
            if filled == fixed:
                raise
            _, _, calls = enc.parse_tool_calls(0, filled)
            if qlog:
                qlog.warn("parse", "a tool parameter without string= taken (strict JSON as JSON, else text)")
            fixed = filled
        if v32 and fixed is not text and qlog:
            qlog.warn("parse", "a V3.2 function_calls block taken (unspaced tags read as the V4.1 ones)")
        text = fixed
    if not all(_strict_json(c["arguments"]) for c in calls):
        typed = _typed_as_text(text)
        if typed != text:
            _, _, calls = enc.parse_tool_calls(0, typed)
            if qlog:
                qlog.warn("parse", 'a string="false" value that is not JSON taken as text')
    return [{k: v.replace(_LIT, DSML) if isinstance(v, str) else v for k, v in c.items()} for c in calls]


class TemplateError(ValueError):
    pass


def template_vars(thinking, level):  # (the Jinja frame's hook; not used by this Chat)
    return {}


def tool_kwargs(body, kw):
    return kw


def normalize_tools(tools):
    """Tools as the kit's SGLang renders them: {"type": "function", "function": {name, description, parameters, strict}}
    — only the keys the client sent, non-null, in that order (encoding.py dumps the function as it is); a namespace kept."""
    if tools is None:
        return None
    if not isinstance(tools, list) or not tools:
        raise ValueError("`tools` must not be an empty array. Either provide at least one tool or omit the field "
                         "entirely.")
    out = []
    for t in tools:
        f = (t or {}).get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise ValueError("each tool needs function.name")
        if f.get("parameters") is not None and not isinstance(f["parameters"], dict):
            raise ValueError("function.parameters must be an object")
        g = {k: f[k] for k in ("name", "description", "parameters", "strict") if f.get(k) is not None}
        tool = {"type": "function", "function": g}
        ns = t.get("namespace") if t.get("namespace") is not None else f.get("namespace")
        if ns is not None:
            tool["namespace"] = ns
        out.append(tool)
    return out


def normalize_messages(messages):
    """OpenAI chat messages → the encoder's: developer → system; null content → ""; text and image parts kept (others
    refused); name, tool_calls, tool_call_id, reasoning_content (or `reasoning`), task kept."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise ValueError(f"messages[{i}] must be an object")
        role = "system" if m.get("role") == "developer" else m.get("role")
        if role not in KNOWN_ROLES:
            raise ValueError(f"messages[{i}]: unsupported role {m.get('role')!r}")
        c = m.get("content")
        if c is None:
            c = ""
        elif isinstance(c, list):
            for p in c:
                if not isinstance(p, dict):
                    raise ValueError(f"messages[{i}]: content parts must be objects")
                if p.get("type") not in ("text", "input_text", "output_text", "image_url", "image"):
                    raise ValueError(f"messages[{i}]: content part type {p.get('type')!r} is not supported (text and "
                                     "images)")
            c = [dict(p, type="text") if p.get("type") in ("input_text", "output_text") else p for p in c]
        elif not isinstance(c, str):
            raise ValueError(f"messages[{i}]: content must be a string or an array of parts")
        n = {"role": role, "content": c}
        for k in ("name", "tool_calls", "tool_call_id", "reasoning_content", "task"):
            if m.get(k) is not None:
                n[k] = m[k]
        if "reasoning_content" not in n and isinstance(m.get("reasoning"), str):
            n["reasoning_content"] = m["reasoning"]
        out.append(n)
    return out


@dataclasses.dataclass(frozen=True)
class Rendered:
    """The encoder's prompt (an intact _Prompt with its control spans), whether the reply starts inside the thinking,
    the conversation's image records in prompt order (encode_messages' media data)."""
    prompt: object
    reasoning: bool
    images: tuple = ()

    @property
    def text(self):
        return str(self.prompt)


class Chat:
    media_tokens = 0  # a request's image tokens at most (server.max_media_tokens, set by main.py; 0 = no cap)

    def __init__(self, model_dir, plain_specials=True):
        self.model_dir, self.plain, self._media = model_dir, plain_specials, None
        self.seg = PromptTokenizer(model_dir)
        self.tok = self.seg.full  # all added tokens (ids ↔ text)
        a = self.seg.added
        self.ids = {s: a[s] for s in (enc.bos_token, EOS, THINK, THINK_END, DSML)}
        self.think, self.think_end, self.dsml = a[THINK], a[THINK_END], a[DSML]
        self.call = self.call_end = None  # the call block is a run of text and DSML tokens: no one-token stop
        self.markers = set(self.ids.values())
        self.ctl = {a[t]: m for t, m in MARK.items()}  # the parser's provenance markers by token id
        # P808 auto (common grammar.Arm, *opt*): the call grammar arms at the block's first DSML token drawn outside the
        # thinking and ends at the end token
        self.call_trigger = (a[DSML], a[EOS])
        self.msg_start = {a[s] for s in MSG_STARTS}  # P146: a checkpoint at the start of a prompt's last message
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
        eos = cfg.get("eos_token_id", 1)
        gp = os.path.join(model_dir, "generation_config.json")  # (not in the 1214 repo; a pack may add one)
        gc = json.load(open(gp)) if os.path.exists(gp) else {}
        eos = gc.get("eos_token_id", eos)
        self.eos = set(eos if isinstance(eos, list) else [eos])
        # server defaults: the card's recommended sampling (temperature 1.0, top_p 1.0), generation_config's if present
        self.defaults = {"temperature": gc.get("temperature", 1.0), "top_k": gc.get("top_k", -1),
                         "top_p": gc.get("top_p", 1.0)}

    def template_kwargs(self, body):
        return dict(body.get("chat_template_kwargs") or {})

    def render(self, messages, tools=None, thinking=True, level=EFFORT_DEFAULT, kwargs=None,
               add_generation_prompt=True):
        """→ Rendered. messages / tools: normalize_messages / normalize_tools' (tools ride on a leading system
        message); level: thinking_mode's (None when off); kwargs: chat_template_kwargs (drop_thinking)."""
        msgs = copy.deepcopy(list(messages))
        if tools:
            if not msgs or msgs[0].get("role") != "system":
                msgs.insert(0, {"role": "system", "content": ""})
            msgs[0]["tools"] = copy.deepcopy(tools)
        if not add_generation_prompt and msgs and msgs[-1].get("role") == "assistant":
            msgs[-1]["wo_eos"] = True  # continue the last assistant turn
        kw = kwargs or {}
        mode = "thinking" if thinking else "chat"
        effort = EFFORT_VALUE[level if level in EFFORT_VALUE else EFFORT_DEFAULT]
        try:
            prompt, mm = enc.encode_messages(msgs, thinking_mode=mode, drop_thinking=bool(kw.get("drop_thinking", True)),
                                             reasoning_effort=effort, return_multi_modal_data=True)
        except (AssertionError, KeyError, TypeError, ValueError, NotImplementedError) as e:
            raise TemplateError(str(e) or type(e).__name__) from e
        sp = prompt.special_spans
        reasoning = bool(thinking) and bool(sp) and sp[-1][1] == len(prompt) and str(prompt).endswith(THINK) \
            and add_generation_prompt
        return Rendered(prompt, reasoning, tuple(mm["images"]))

    def encode_chat(self, rendered):
        ids = self.seg.encode_prompt(rendered.prompt) if self.plain else \
            self.tok.encode(rendered.text, add_special_tokens=False).ids
        if not rendered.images:
            return ids
        import chat as frame  # (the common frame: media_items, Prompt; imported here — it imports this module)
        if frame.media is None:
            raise ValueError("image input needs server/media.py")
        if self._media is None:
            self._media = frame.media.Media(self.model_dir)
        items = frame.media_items(self._media, list(rendered.images), self.media_tokens)
        ex, spans = self._media.expand(ids, items, self.encode)
        p = frame.Prompt(ex)
        p.media = frame.media.Plan(items, spans)
        return p

    def force_ids(self, named=None):
        """tool_choice forcing, as the encoder writes a call block right after </think>: required — "\\n\\n<" DSML
        " calls>\\n<" DSML; named — and the cut of the next run (' invoke name="NAME">\\n<') to its longest token
        prefix whose text stays within ' invoke name="NAME' (a cut the model has seen, the name's end left to it)."""
        ids = self.seg.encode_text("\n\n<") + [self.dsml] + self.seg.encode_text(f"{enc.tool_calls_block_name}>\n<") + \
            [self.dsml]
        if named is None:
            return ids
        run = self.seg.encode_text(f'{enc.tool_call_tag_name} name="{named}">\n<')
        want, k = f'{enc.tool_call_tag_name} name="{named}', 0
        while k < len(run) and want.startswith(self.decode(run[:k + 1], False)):
            k += 1
        return ids + run[:k]

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): the tokenizer with its added tokens, as vLLM."""
        return self.tok.encode_batch([text], add_special_tokens=False)[0].ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    # ---- P808 tool_grammar (common server/grammar.py) ---------------------------------------------------------------
    def call_grammar(self, tools, named=None, one=False, auto=False):
        """The reply's call block as an xgrammar structural tag, in the encoder's spelling (render_message,
        encoding.py:805-819; tool_call_template / tool_calls_template :566-574; encode_arguments_to_dsml :662-693):
          "\\n\\n<" D " calls>\\n" (INVOKE "\\n")+ "</" D " calls>"
          INVOKE = "<" D ' invoke name="NAME">\\n' (PARAM "\\n")* "</" D " invoke>"   (no parameter: ">\\n\\n</" as written)
          PARAM  = "<" D ' parameter name="K" string="true">' text "</" D " parameter>"
                 | "<" D ' parameter name="K" string="false">' JSON "</" D " parameter>"
        D = the ｜DSML｜ token (its id, never BPE letters); text = any text without it (a written ｜DSML｜ is text).
        From force_ids' first token ("\\n\\n<"): required — any of the tools, one or more invokes (one: one);
        named — that tool once. auto (call_trigger: from the block's first D, drawn by the model): any declared tool,
        one or more invokes, as vLLM's default tool strictness — parameters free (a name, string="true" text or
        string="false" any JSON) unless the tool says strict: true. Where the schema binds (required, named, strict):
        the properties in the schema's order, the required ones present, no other; a string property text
        (enum / const → those strings, pattern → that regex), a typed one JSON under its schema (with the root's
        $defs / definitions), an untyped one either."""
        D = {"type": "token", "token": self.dsml}

        def c(s):
            return {"type": "const_string", "value": s}

        def seq(*e):
            return {"type": "sequence", "elements": list(e)}

        def alt(e):
            return e[0] if len(e) == 1 else {"type": "or", "elements": list(e)}

        def param(name, flag, val):
            return seq(c("<"), D, c(f'{enc.tool_parameter_tag_name} name="{name}" string="{flag}">'), val, c("</"), D,
                       c(f"{enc.tool_parameter_tag_name}>"))

        text = {"type": "any_text"}

        def text_of(p):
            if "const" in p and isinstance(p["const"], str):
                return c(p["const"])
            if isinstance(p.get("enum"), list) and p["enum"] and all(isinstance(v, str) for v in p["enum"]):
                return alt([c(v) for v in p["enum"]])
            if isinstance(p.get("pattern"), str):
                return {"type": "regex", "pattern": p["pattern"]}
            return text

        def props(schema):
            """the parameters of a binding schema: each (PARAM "\\n"), optional unless required, in order"""
            defs = {k: schema[k] for k in ("$defs", "definitions") if isinstance(schema.get(k), dict)}
            req = set(schema.get("required") or ())
            out = []
            for k, p in (schema.get("properties") or {}).items():
                p = p if isinstance(p, dict) else {}
                t = p.get("type")
                ts = set(t) if isinstance(t, list) else {t} if isinstance(t, str) else set()
                js = {"type": "json_schema", "json_schema": {**p, **defs}, "style": "json"}
                if ts == {"string"}:
                    v = [param(k, "true", text_of(p))]
                elif ts and "string" not in ts:
                    v = [param(k, "false", js)]
                else:  # untyped, anyOf / oneOf, or a type list with string: either form
                    v = [param(k, "true", text), param(k, "false", js)]
                e = seq(alt(v), c("\n"))
                out.append(e if k in req else {"type": "optional", "content": e})
            return out

        def param_free(flag, val):  # any parameter name (the encoder's parser reads it up to its closing quote)
            return seq(c("<"), D, c(f'{enc.tool_parameter_tag_name} name="'), {"type": "regex", "pattern": '[^"\\n]+'},
                       c(f'" string="{flag}">'), val, c("</"), D, c(f"{enc.tool_parameter_tag_name}>"))

        free = {"type": "star", "content": seq(alt([
            param_free("true", text), param_free("false", {"type": "json_schema", "json_schema": True, "style": "json"})]),
            c("\n"))}

        invokes = []
        for t in tools:
            f = t.get("function", t)
            if named is not None and f.get("name") != named:
                continue
            name = enc._tool_name_for_encoding(dict(f, namespace=t.get("namespace")))
            schema = f.get("parameters") if isinstance(f.get("parameters"), dict) else {"type": "object"}
            bind = (not auto or f.get("strict") is True) and isinstance(schema.get("properties"), dict)
            body = props(schema) if bind else [free]
            invokes.append(seq(c("<"), D, c(f'{enc.tool_call_tag_name} name="{name}">\n'),
                               alt([seq(*body), c("\n")]) if body else c("\n"),
                               c("</"), D, c(f"{enc.tool_call_tag_name}>")))
        inv = seq(alt(invokes), c("\n"))
        many = inv if (named is not None or one) and not auto else {"type": "plus", "content": inv}
        block = [D, c(f"{enc.tool_calls_block_name}>\n"), many, c("</"), D, c(f"{enc.tool_calls_block_name}>")]
        return {"type": "structural_tag", "format": seq(*block) if auto else seq(c("\n\n<"), *block)}

    def grammar_vocab(self):
        """P808: (each token id's bytes for xgrammar's raw vocabulary, the end ids) — the byte-level BPE pieces as their
        bytes; every added token (control and placeholder: ｜DSML｜, <think>, </think>, the end of sentence …) bytes no
        text has (0xff + its id), so text rules never take one and the grammar names the ones it wants by id"""
        if getattr(self, "_gvocab", None) is None:
            with open(os.path.join(self.model_dir, "tokenizer.json"), encoding="utf-8") as f:
                cfg = json.load(f)
            bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
                list(range(ord("®"), ord("ÿ") + 1))  # GPT-2's bytes_to_unicode (the ByteLevel pre-tokenizer)
            cs, n = list(bs), 0
            for b in range(256):
                if b not in bs:
                    bs.append(b)
                    cs.append(256 + n)
                    n += 1
            byte = {chr(u): b for b, u in zip(bs, cs)}
            added = {t["id"] for t in cfg.get("added_tokens", [])}
            size = max([*cfg["model"]["vocab"].values(), *added]) + 1
            enc_ = [b""] * size
            for piece, i in cfg["model"]["vocab"].items():
                if i not in added:
                    enc_[i] = bytes(byte[ch] for ch in piece)
            for i in added:
                enc_[i] = b"\xff" + str(i).encode()
            self._gvocab = enc_
        return self._gvocab, sorted(self.eos)


def _hold(buf, pats):
    """the length of buf's longest suffix that is a proper prefix of one of pats (text that may still become one)"""
    best = 0
    for p in pats:
        for n in range(min(len(p) - 1, len(buf)), best, -1):
            if buf.endswith(p[:n]):
                best = n
                break
    return best


class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). tools: the request's tool list (None: call blocks stay text); suppress: tool_choice "none" (a block
    the model writes anyway is dropped); max_calls: parallel_tool_calls false / named → the first call only."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.state = "reasoning" if thinking else "content"
        self.det = Detok(chat, skip=False)
        self.buf, self.block, self.start, self.end = "", "", "", None
        self.ncall, self.max_calls, self.first = 0, max_calls, True

    def _emit(self, ev, kind, txt):
        txt = txt.translate(_UNMARK)  # (the parser's markers back to their letters)
        if txt:
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _calls(self, ev, start, end):
        """the block's text (after its opening) up to and including its end → calls, or the block back as content"""
        text = self.block
        if end != M_BLOCKS[0][1] and text.endswith(end):  # V4's name: parsed as the encoder's block
            text = text[:-len(end)] + M_BLOCKS[0][1]
        try:
            calls = parse_block(text, v32=end == M_BLOCKS[2][1])
        except (ValueError, AssertionError) as e:
            if M_INVOKE not in self.block and M_INVOKE_V32 not in self.block:  # no call begun (cut right after the
                # opening, length): nothing to show
                if qlog:
                    qlog.warn("parse", f"tool block without a call dropped: {e}")
                return
            if qlog:
                qlog.warn("parse", f"tool block kept as text: {e}")
            self._emit(ev, "content", start + self.block)
            return
        if self.suppress:
            return
        for c in enc.tool_calls_to_openai_format(calls):
            if self.max_calls is not None and self.ncall >= self.max_calls:
                break
            call = {"id": f"chatcmpl-tool-{os.urandom(16).hex()}", "type": "function", "function": c["function"]}
            if c.get("namespace") is not None:
                call["namespace"] = c["namespace"]
            ev.append(("tool_delta", dict(call, index=self.ncall)))
            ev.append(("tool", call))
            self.ncall += 1

    def _run(self, ev, final):
        while True:
            b = self.buf
            if self.state == "done":
                self.buf = ""
                return
            if self.state == "reasoning":
                if self.first and b.startswith(M_THINK):  # a reopened think block at the start: not text
                    self.buf = b = b[1:]
                if b:
                    self.first = False
                i, j = b.find(M_THINK_END), b.find(M_EOS)
                if i >= 0 and (j < 0 or i < j):
                    self._emit(ev, "reasoning", b[:i])
                    self.buf, self.state = b[i + 1:], "content"
                    continue
                if j >= 0:  # ended inside the thinking
                    self._emit(ev, "reasoning", b[:j])
                    self.state = "done"
                    continue
                self._emit(ev, "reasoning", b)  # (the markers are one character each: nothing to hold back)
                self.buf = ""
                return
            if self.state == "content":
                hits = [(b.find(M_EOS), "eos", M_EOS, None)]
                if self.tools is not None:
                    hits += [(b.find(s), "block", s, e) for s, e in M_BLOCKS]
                hits = [x for x in hits if x[0] >= 0]
                if hits:
                    i, kind, s, e = min(hits, key=lambda x: x[0])
                    self._emit(ev, "content", b[:i])
                    if kind == "eos":
                        self.state = "done"
                    else:
                        self.buf, self.block, self.start, self.end, self.state = b[i + len(s):], "", s, e, "block"
                    continue
                h = _hold(b, [s for s, _ in M_BLOCKS]) if self.tools is not None else 0
                if final:  # the end: a block's opening cut short (its DSML tag written) is dropped, any other tail is text
                    cut = self.tools is not None and f"<{M_DSML}" in b[len(b) - h:]
                    self._emit(ev, "content", b[:len(b) - h] if cut else b)
                    self.buf = ""
                    return
                self._emit(ev, "content", b[:len(b) - h])
                self.buf = b[len(b) - h:]
                return
            if self.state == "block":
                self.block += b
                self.buf = ""
                i = self.block.find(self.end)
                if i >= 0:
                    rest = self.block[i + len(self.end):]
                    self.block = self.block[:i + len(self.end)]
                    self._calls(ev, self.start, self.end)
                    self.block, self.state, self.buf = "", "after", rest
                    continue
                if final == "length":  # cut off inside the block by max_tokens: no calls, no text (the content
                    # before the block stays) — muse-inference's rule (serving/tool_parsers/atem.py detect_and_parse)
                    if qlog:
                        qlog.warn("parse", "tool block cut by max_tokens: no call")
                    self.block, self.state = "", "after"
                elif final:  # the reply ended otherwise inside the block: what parse_tool_calls makes of it, or text
                    self._calls(ev, self.start, self.end)
                    self.block, self.state = "", "after"
                return
            if self.state == "after":  # only the end token may follow the block (vLLM drops the rest)
                self.buf = ""
                return

    def _text(self, ids, final):
        """the ids' text, each control token drawn as its id (Chat.ctl) as its marker"""
        out, run = [], []
        for t in ids:
            m = self.c.ctl.get(t)
            if m is None:
                run.append(t)
                continue
            if run:
                out.append(self.det.add(run))
                run = []
            out += [self.det.flush(), m]
        if run:
            out.append(self.det.add(run))
        if final:
            out.append(self.det.flush())
        return "".join(out)

    def feed(self, ids, final=False):
        ev = []
        self.buf += self._text(list(ids), final)
        self._run(ev, final)
        return ev
