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
Meta's muse-inference rule (serving/tool_parsers/atem.py detect_and_parse), also the engines' for Mistral 5
Nano and Muse Glimmer here.
Streamed with tools (more than one call allowed): the block's first invoke goes out as it decodes — Mia's
DeepSeek-V4.1 0048 (by nuk3s; common proto/stream.LiveCalls): its header once its name is whole, each parameter's key,
a string="true" value as JSON-escaped pieces while it decodes, a string="false" one when it closes, the closing brace
and the block's later invokes at the block's end, where the parse checks what went out (the pieces join to its
arguments byte for byte; a block it refuses: no more pieces, its text as content, a warning). Not streamed, or one
call: as before.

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
Edge cases (the maker's server parser first, then the open servers' common rule, ours only where neither
has one or following it would run a broken call or kill the request). DeepSeek's production parser is deepseek-recipe
(the card: "parses model output back into … tool calls"; deepseek-recipe/src/stream/output_parser.rs @ 935817c), the
encoder's parse_tool_calls the reference. Taken as deepseek-recipe takes them: unspaced invoke / parameter tags (it
reads the words "invoke name=" / "parameter name=" after the ｜DSML｜ token, a space or not — V3.2's function_calls
block, Mia 2x issue #266, and a slip inside a V4.1 block): only when parse_tool_calls fails, the tags get the encoder's
spacing and the block is parsed again; a call to a tool the request did not declare: passed (a warning logged); the end
token after every invoke closed but before the block's end: the calls (it sends each invoke as it closes). Ours, where
deepseek-recipe would send arguments that are not JSON: an invoke still open at the end token → no calls, no text; a
parameter without its string= attribute → the block is text (encoding.py refuses it; the 1.0.9 fill-in is gone); a
string="false" value that is not strict JSON → that parameter read as string="true", its value text (vLLM's and
SGLang's DeepSeek parsers: json.loads, else the literal text). A history call's arguments that are not a JSON object:
the encoder's {"arguments": <the text>}, as deepseek-recipe, with a warning. Each fallback logs one qlog warning.
A call block opened inside the thinking (no </think> before it) ends the thinking and is the reply's calls, as
deepseek-recipe reads it (encoding.py would refuse the reply). Anything else the official parser refuses
stays text as before.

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
from proto.stream import Detok, LiveCalls, Pairs, qlog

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
# a string="false" parameter (its value checked for strict JSON)
_TYPED = re.compile(f'(<{PARAM} name="[^"]*" string=)"false"(>)(.*?)(</{PARAM}>)', flags=re.DOTALL)
# a block's invoke tags (spaced or not), in the parser's marked text
_INVOKE_OPEN = re.compile(f"<{M_DSML} ?invoke\\b")
_INVOKE_CLOSE = re.compile(f"</{M_DSML} ?invoke>")
# unspaced invoke / parameter tags (V3.2's spelling, or a slip inside a V4.1 block)
_V32_INVOKE = re.compile(f"(</?{DSML})(invoke)\\b")
_V32_PARAM = re.compile(f"(</?{DSML})(parameter)\\b")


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


def _spaced(text):
    """a block's inside with every unspaced invoke / parameter tag in the encoder's spacing (<｜DSML｜invoke →
    <｜DSML｜ invoke, <｜DSML｜parameter → <｜DSML｜ parameter, mixed or not): deepseek-recipe's parser — DeepSeek's
    production one (the card) — reads the tags by their words "invoke name=" / "parameter name=" after the ｜DSML｜
    token, a space before them or not (deepseek-recipe/src/stream/output_parser.rs Stage::ToolCalls /
    ToolCallArguments, 935817c)"""
    return _V32_PARAM.sub(r"\1 \2", _V32_INVOKE.sub(r"\1 \2", text))


def _typed_as_text(text):
    """the block's text with each string="false" parameter whose value is not strict JSON made string="true" (its
    value taken as text, as vLLM's and SGLang's DeepSeek parsers do)"""
    return _TYPED.sub(lambda m: m[0] if _strict_json(m[3]) else f'{m[1]}"true"{m[2]}{m[3]}{m[4]}', text)


def search_regex(p):
    """A JSON Schema "pattern" (ECMA, unanchored: the value holds a match anywhere) → the full-match regex xgrammar
    compiles (it reads ^ / $ only at the regex's two ends and ignores them elsewhere): each top-level alternative gets
    [\\s\\S]* on a side it does not anchor (a leading ^, a trailing unescaped $ — taken off, the end is the anchor).
    A pattern that does not scan (an unbalanced group or class) is returned as given: xgrammar refuses it as before."""
    alts, cur, depth, cls, i = [], 0, 0, False, 0
    while i < len(p):
        ch = p[i]
        if ch == "\\":
            i += 2
            continue
        if cls:
            cls = ch != "]"
        elif ch == "[":
            cls = True
            if p[i + 1:i + 2] == "^":
                i += 1
            if p[i + 1:i + 2] == "]":  # a leading ] is a member
                i += 1
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return p
        elif ch == "|" and depth == 0:
            alts.append(p[cur:i])
            cur = i + 1
        i += 1
    if cls or depth:
        return p
    alts.append(p[cur:])
    out = []
    for a in alts:
        head = a.startswith("^")
        a = a[1:] if head else a
        tail = a.endswith("$") and (len(a) - 1 - len(a[:-1].rstrip("\\"))) % 2 == 0  # $ not escaped
        a = a[:-1] if tail else a
        out.append(("" if head else "[\\s\\S]*") + f"(?:{a})" + ("" if tail else "[\\s\\S]*"))
    return out[0] if len(out) == 1 else "|".join(f"(?:{a})" for a in out)


def parse_block(marked):
    """a call block's marked text (after its opening, up to and including its end) → the encoder's calls
    (tool_calls_to_openai_format's input); ValueError / AssertionError: a block the official parser does not take
    (also after the fallbacks). Fallbacks, each only where the encoder's parser fails and DeepSeek's production parser
    (deepseek-recipe) or the DeepSeek servers' (vLLM, SGLang) read the block (module doc): unspaced tags → the
    encoder's spacing; a string="false" value that is not strict JSON (the official arguments would not be JSON) →
    text."""
    text = marked.replace(DSML, _LIT).translate(_UNMARK)
    try:
        _, _, calls = enc.parse_tool_calls(0, text)
    except (ValueError, AssertionError):
        fixed = _spaced(text)
        if fixed == text:
            raise
        _, _, calls = enc.parse_tool_calls(0, fixed)
        if qlog:
            qlog.warn("parse", "unspaced DSML tags read as the encoder's (deepseek-recipe reads them so)")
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


_RF = "\x00response_format"  # (template_kwargs' key for the schema: no client key can be it)


def _schema_for_prompt(rf):
    """response_format → the schema the encoder writes as its "## Response Format" (encoding.py response_format_template:
    the system message's), as TensorFold's DeepSeek renderer does (deepseek_schema.zig schemaFor, on by default —
    TF_DSV41_SCHEMA_PROMPT; Mia's recipes keep it): json_object → {"type": "object"}, json_schema → its schema (a
    string parsed); anything else → None"""
    if not isinstance(rf, dict):
        return None
    if rf.get("type") == "json_object":
        return {"type": "object"}
    js = rf.get("json_schema") if rf.get("type") == "json_schema" else None
    if not isinstance(js, dict):
        return None
    sc = js.get("schema") if js.get("schema") is not None else js.get("json_schema")
    if isinstance(sc, str):
        try:
            sc = json.loads(sc)
        except ValueError:
            return None
    return sc if sc is not None else None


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
        if role == "assistant" and isinstance(n.get("tool_calls"), list) and qlog:
            for tc in n["tool_calls"]:
                f = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(f, dict) and not _args_object(f.get("arguments")):
                    # the encoder writes them as {"arguments": <the text>} (encode_arguments_to_dsml), as
                    # deepseek-recipe does with its warning (v4/mod.rs parse_tool_call_arguments)
                    qlog.warn("chat", "a history tool call's arguments are not a JSON object: rendered as the "
                              "encoder writes them ({\"arguments\": text})", key=("chat", "history-args"))
        if "reasoning_content" not in n and isinstance(m.get("reasoning"), str):
            n["reasoning_content"] = m["reasoning"]
        out.append(n)
    return out


def _args_object(a):
    """the encoder takes a history call's arguments as an object: a dict, or a JSON (or twice-encoded JSON) object
    string (encode_arguments_to_dsml)"""
    for _ in range(2):
        if not isinstance(a, str):
            break
        try:
            a = json.loads(a)
        except (ValueError, RecursionError):
            return False
    return isinstance(a, dict)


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
    tool_std = True   # P808: a tool schema xgrammar cannot compile → aliases / that tool unconstrained, never a 400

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
        """chat_template_kwargs, and response_format's schema for the encoder's "## Response Format" (_RF)"""
        kw = dict(body.get("chat_template_kwargs") or {})
        kw.pop(_RF, None)
        rf = _schema_for_prompt(body.get("response_format"))
        if rf is not None:
            kw[_RF] = rf
        return kw

    def render(self, messages, tools=None, thinking=True, level=EFFORT_DEFAULT, kwargs=None,
               add_generation_prompt=True):
        """→ Rendered. messages / tools: normalize_messages / normalize_tools' (tools ride on a leading system
        message); level: thinking_mode's (None when off); kwargs: chat_template_kwargs (drop_thinking)."""
        msgs = copy.deepcopy(list(messages))
        kw = kwargs or {}
        rf = kw.get(_RF)
        if tools or rf is not None:  # (both on the leading system message — TensorFold's dsv41 template.zig:342-347)
            if not msgs or msgs[0].get("role") != "system":
                msgs.insert(0, {"role": "system", "content": ""})
            if tools:
                msgs[0]["tools"] = copy.deepcopy(tools)
            if rf is not None:
                msgs[0]["response_format"] = rf
        if not add_generation_prompt and msgs and msgs[-1].get("role") == "assistant":
            msgs[-1]["wo_eos"] = True  # continue the last assistant turn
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
        (enum / const → those strings, pattern → text holding a match: search_regex), a typed one JSON under its
        schema (with the root's $defs / definitions), an untyped one either."""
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
                return {"type": "regex", "pattern": search_regex(p["pattern"])}  # (ECMA: unanchored)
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


M_P_OPEN = f"<{M_DSML}{enc.tool_parameter_tag_name}"   # "<｜DSML｜ parameter" (markers)
M_P_END = f"/{M_DSML}{enc.tool_parameter_tag_name}"     # the parse's parameter end ("/｜DSML｜ parameter")
M_I_END = f"</{M_DSML}{enc.tool_call_tag_name}"         # the parse's invoke end ("</｜DSML｜ invoke")


class _Live:
    """The first invoke of a " calls" block as it decodes (Mia's DeepSeek-V4.1 0048, proto/stream.LiveCalls): its
    header once its name is whole ( name="…">\n and the start of a parameter or of its end after it), each
    parameter's key as it opens, a string="true" value as JSON-escaped pieces while it decodes (a tail that may begin
    its closer waits), a string="false" value when its parameter closes as the parse writes it (as written when strict
    JSON, else as a JSON string: parse_block's fallback); the closing brace waits for the block's end (its parse).
    Read only in the encoder's own spelling (parse_tool_calls' >\n between the tags); anything else — or a parameter
    written twice (the parse refuses the block) — stops the pieces, and the parse at the block's end decides. The later
    invokes of a block go out at its end (Mia's). block: the block's marked text after its opening, as it grows."""

    WINDOW = 4096  # a tag's text read at once (a header longer than this is not the encoder's: the pieces stop)

    def __init__(self, live, index):
        self.live, self.index, self.pairs = live, index, Pairs(live, index)
        self.pos, self.stage, self.keys, self.string = 0, "lead", set(), False
        self.vat = self.scan = 0  # a value's first unsent character, where its end's search resumes (in the block)

    def feed(self, ev, block):
        while self.stage not in ("off", "end"):
            st = self.stage
            if st == "value":  # up to the parse's parameter end ("/｜DSML｜ parameter", a "<" before it)
                k = block.find(M_P_END, max(self.pos, self.scan))
                if k < 0:
                    self.scan = max(self.pos, len(block) - len(M_P_END) + 1)
                    if self.string:  # (a tail that may begin the closer waits)
                        end = len(block) - _hold(block[-len(M_P_END) - 1:], ["<" + M_P_END])
                        if end > self.vat:
                            self.pairs.text(ev, block[self.vat:end].translate(_UNMARK))
                            self.vat = end
                    return
                if k == self.pos or block[k - 1] != "<":
                    self.stage = "off"
                    return
                if self.string:
                    self.pairs.text(ev, block[self.vat:k - 1].translate(_UNMARK))
                    self.pairs.close(ev)
                else:
                    v = block[self.pos:k - 1].translate(_UNMARK)
                    self.pairs.value(ev, v if _strict_json(v) else enc.to_json(v))
                self.pos = k + len(M_P_END)
                self.stage = "sep"
                continue
            rest = block[self.pos:self.pos + self.WINDOW]
            if st in ("lead", "sep", "iend"):  # ">\n" (then the invoke's opening, first)
                want = ">\n" + (M_INVOKE if st == "lead" else "")
                if len(rest) < len(want):
                    if not want.startswith(rest):
                        self.stage = "off"
                    return
                if not rest.startswith(want):
                    self.stage = "off"
                    return
                self.pos += len(want)
                self.stage = {"lead": "name", "sep": "params", "iend": "end"}[st]
            elif st == "name":  # ' name="X">\n', then a parameter or the invoke's end
                if not rest.startswith(' name="'):
                    if not ' name="'.startswith(rest):
                        self.stage = "off"
                    return
                j = rest.find('">\n', 7)
                if j < 0:
                    if len(rest) == self.WINDOW:
                        self.stage = "off"
                    return
                after = rest[j + 3:]
                if not after:
                    return
                if not (M_P_OPEN.startswith(after[:len(M_P_OPEN)]) or M_I_END.startswith(after[:len(M_I_END)])):
                    self.stage = "off"
                    return
                name = rest[7:j]
                if any(m in name for m in MARK.values()) or _LIT in name:
                    self.stage = "off"
                    return
                try:
                    ns, bare = enc._split_tool_name(name)
                except AssertionError:
                    self.stage = "off"
                    return
                self.live.head(ev, self.index, bare, **({"namespace": ns} if ns is not None else {}))
                self.pos += j + 3
                self.stage = "params"
            elif st == "params":  # a parameter's opening, or the invoke's end
                if rest.startswith(M_I_END):
                    self.pos += len(M_I_END)
                    self.stage = "iend"
                    continue
                if not rest.startswith(M_P_OPEN):
                    if not (M_P_OPEN.startswith(rest) or M_I_END.startswith(rest)):
                        self.stage = "off"
                    return
                h = rest[len(M_P_OPEN):]
                if not h.startswith(' name="'):
                    if not ' name="'.startswith(h):
                        self.stage = "off"
                    return
                hits = [(h.find(t, 7), t) for t in ('" string="true">', '" string="false">')]
                hits = [x for x in hits if x[0] >= 0]
                if not hits:
                    if M_P_END in h or M_I_END in h or len(rest) == self.WINDOW:
                        self.stage = "off"
                    return
                j, t = min(hits)
                key = h[7:j]
                if key in self.keys or any(m in key for m in MARK.values()) or _LIT in key:
                    self.stage = "off"  # (a parameter twice: the parse refuses the block)
                    return
                self.keys.add(key)
                self.string = t == '" string="true">'
                self.pairs.key(ev, key, self.string)
                self.pos += len(M_P_OPEN) + j + len(t)
                self.vat = self.scan = self.pos
                self.stage = "value"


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

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None, stream=False):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.names = {enc._tool_name_for_encoding(dict(t["function"], namespace=t.get("namespace")))
                      for t in self.tools or ()}  # (the request's names as the encoder writes them: "ns::name")
        self.state = "reasoning" if thinking else "content"
        self.det = Detok(chat, skip=False)
        self.buf, self.block, self.start, self.end = "", "", "", None
        self.ncall, self.max_calls, self.first = 0, max_calls, True
        # a streamed reply's calls as they decode (_Live; Mia's 0048): its tools offered, not suppressed, not one call
        self.live = LiveCalls(stream and self.tools is not None and not self.suppress and max_calls is None)
        self.lv = None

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
            calls = parse_block(text)
        except (ValueError, AssertionError) as e:
            if M_INVOKE not in self.block and M_INVOKE_V32 not in self.block:  # no call begun (cut right after the
                # opening, length): nothing to show
                if qlog:
                    qlog.warn("parse", f"tool block without a call dropped: {e}")
                return
            if qlog:
                qlog.warn("parse", f"tool block kept as text: {e}")
            self.live.drop("a block the parse refuses")
            self._emit(ev, "content", start + self.block)
            return
        if self.suppress:
            return
        for c in enc.tool_calls_to_openai_format(calls):
            f = c["function"]
            name = f["name"] if c.get("namespace") is None else f"{c['namespace']}::{f['name']}"
            if name not in self.names and qlog:  # passed as deepseek-recipe and encoding.py pass it (no name check)
                qlog.warn("parse", f"tool call to {name!r}, which the request does not declare: passed through",
                          key=("parse", "undeclared"))
            if self.max_calls is not None and self.ncall >= self.max_calls:
                break
            call = {"id": f"chatcmpl-tool-{os.urandom(16).hex()}", "type": "function", "function": c["function"]}
            if c.get("namespace") is not None:
                call["namespace"] = c["namespace"]
            if self.live.streamed(self.ncall):  # (its header and pieces went out: the rest, then the call)
                self.live.done(ev, self.ncall, call)
            else:
                ev.append(("tool_delta", dict(call, index=self.ncall)))
                ev.append(("tool", call))
            self.ncall += 1

    def _live_block(self):
        """a call block opens: its first invoke streams as it decodes when the reply's calls stream live — the
        encoder's block name only (the V4 / V3.2 names: at the block's end, as before)"""
        self.lv = _Live(self.live, self.ncall) if self.live.on and self.start == M_BLOCKS[0][0] else None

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
                # with tools offered a call block opened inside the thinking ends it and is the reply's calls, as
                # deepseek-recipe opens the tool calls from its reasoning stage too (output_parser.rs Stage::Reasoning)
                blk = [(b.find(s), s, e) for s, e in M_BLOCKS] if self.tools is not None else []
                blk = min([x for x in blk if x[0] >= 0], default=None, key=lambda x: x[0])
                if blk is not None and all(k < 0 or blk[0] < k for k in (i, j)):
                    k, s, e = blk
                    self._emit(ev, "reasoning", b[:k])
                    self.buf, self.block, self.start, self.end, self.state = b[k + len(s):], "", s, e, "block"
                    self._live_block()
                    continue
                if i >= 0 and (j < 0 or i < j):
                    self._emit(ev, "reasoning", b[:i])
                    self.buf, self.state = b[i + 1:], "content"
                    continue
                if j >= 0:  # ended inside the thinking
                    self._emit(ev, "reasoning", b[:j])
                    self.state = "done"
                    continue
                h = _hold(b, [s for s, _ in M_BLOCKS]) if self.tools is not None and not final else 0
                self._emit(ev, "reasoning", b[:len(b) - h])  # (a block's opening may still be coming: held)
                self.buf = b[len(b) - h:]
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
                        self._live_block()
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
                if self.lv is not None:  # (the block's first call as it decodes)
                    self.lv.feed(ev, self.block)
                i, j = self.block.find(self.end), self.block.find(M_EOS)
                if i >= 0 and (j < 0 or i < j):
                    rest = self.block[i + len(self.end):]
                    self.block = self.block[:i + len(self.end)]
                    self._calls(ev, self.start, self.end)
                    self.block, self.state, self.buf = "", "after", rest
                    continue
                if j < 0 and final == "length":  # cut off inside the block by max_tokens: no calls, no text (the
                    # content before the block stays) — muse-inference's rule (serving/tool_parsers/atem.py
                    # detect_and_parse)
                    if qlog:
                        qlog.warn("parse", "tool block cut by max_tokens: every call of the reply dropped")
                    self.live.drop("cut by max_tokens")
                    self.block, self.state = "", "after"
                elif j >= 0 or final:  # the reply ended (its end token) inside the block: every invoke closed → the
                    # calls, as deepseek-recipe streams each invoke at its close; one left open (deepseek-recipe would
                    # send it with unclosed arguments) → no calls, no text
                    self.block = self.block[:j] if j >= 0 else self.block
                    opened = len(_INVOKE_OPEN.findall(self.block))
                    closed = len(_INVOKE_CLOSE.findall(self.block))
                    if opened > closed:
                        if qlog:
                            qlog.warn("parse", "the reply ended inside a tool call: every call of the reply dropped")
                        self.live.drop("the reply ended inside it")
                    elif opened:
                        self.block = self.block.rstrip("\n") + "\n" + self.end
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
