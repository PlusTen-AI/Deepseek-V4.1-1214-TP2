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
text. <｜end▁of▁sentence｜> (config eos 1) ends the reply."""
import copy
import dataclasses
import json
import os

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
          (f"\n\n<{DSML} tool_calls", f"</{DSML} tool_calls>"))                                  # V4's name (hn 0095)
INVOKE = f"<{DSML}{enc.tool_call_tag_name}"  # " invoke"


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
        if txt:
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _calls(self, ev, start, end):
        """the block's text (after its opening) up to and including its end → calls, or the block back as content"""
        text = self.block
        if end != BLOCKS[0][1] and text.endswith(end):  # V4's name: parsed as the encoder's block
            text = text[:-len(end)] + BLOCKS[0][1]
        try:
            _, _, calls = enc.parse_tool_calls(0, text)
        except (ValueError, AssertionError) as e:
            if INVOKE not in self.block:  # no call begun (cut right after the opening, length): nothing to show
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
                if self.first and b.startswith(THINK):  # a reopened think block at the start: not text
                    self.buf = b = b[len(THINK):]
                if b:
                    self.first = False
                i, j = b.find(THINK_END), b.find(EOS)
                if i >= 0 and (j < 0 or i < j):
                    self._emit(ev, "reasoning", b[:i])
                    self.buf, self.state = b[i + len(THINK_END):], "content"
                    continue
                if j >= 0:  # ended inside the thinking
                    self._emit(ev, "reasoning", b[:j])
                    self.state = "done"
                    continue
                h = 0 if final else _hold(b, (THINK_END, EOS, THINK if self.first else THINK_END))
                self._emit(ev, "reasoning", b[:len(b) - h])
                self.buf = b[len(b) - h:]
                return
            if self.state == "content":
                hits = [(b.find(EOS), "eos", EOS, None)]
                if self.tools is not None:
                    hits += [(b.find(s), "block", s, e) for s, e in BLOCKS]
                hits = [x for x in hits if x[0] >= 0]
                if hits:
                    i, kind, s, e = min(hits, key=lambda x: x[0])
                    self._emit(ev, "content", b[:i])
                    if kind == "eos":
                        self.state = "done"
                    else:
                        self.buf, self.block, self.start, self.end, self.state = b[i + len(s):], "", s, e, "block"
                    continue
                pats = [EOS] + ([s for s, _ in BLOCKS] if self.tools is not None else [])
                h = _hold(b, pats)
                if final:  # the end: a block's opening cut short (its DSML tag written) is dropped, any other tail is text
                    cut = self.tools is not None and f"<{DSML}" in b[len(b) - h:]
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
                if final:  # cut off inside the block (length): what parse_tool_calls makes of it (as the encoder's
                    # parser: the calls whose names were written, their parameters so far), else the text
                    self._calls(ev, self.start, self.end)
                    self.block, self.state = "", "after"
                return
            if self.state == "after":  # only the end token may follow the block (vLLM drops the rest)
                self.buf = ""
                return

    def feed(self, ids, final=False):
        ev = []
        self.buf += self.det.add(list(ids))
        if final:
            self.buf += self.det.flush()
        self._run(ev, final)
        return ev
