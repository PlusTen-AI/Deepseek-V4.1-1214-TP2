"""grammar.py — P808 tool_grammar (rank 0): tool_choice required / named decoded under the call's grammar, as vLLM does
(structured outputs with xgrammar: the tool's parameters JSON schema; required = any of the request's tools, named =
that one); tool_choice auto: each call the model opens itself, from its opening token to its end token (Guide.arm —
vLLM's token-triggered call tags: free text unconstrained, a call's frame and arguments JSON held to the grammar). The
model gives the call's frame (MODEL, *opt*: its chat's call_grammar(tools, named, one, auto) → an xgrammar
structural tag that starts at the call's first token — the first of chat.force_ids —, grammar_vocab() → (each token
id's bytes for xgrammar's raw vocabulary, the end ids)); this file compiles it (cached by xgrammar per tag) and gives
each request a Matcher that has already taken the forced call opening. The scheduler then sends the matcher's
next-token bitmask with each draw of that sequence (engine spec_mask: ⌈vocab / 32⌉ int32 words a row, bit id & 31 of
word id >> 5; a draft round: one a verify row along the drafts, Matcher.rows) and feeds it each drawn token; the
matcher's end (an end token taken) ends the constraint.
tool_choice auto arms at chat.call (one token) and ends at chat.call_end; *opt* chat.call_trigger = (trigger id, end id)
instead (default: absent — every engine without it unchanged): for a model whose call opening is several tokens
(DeepSeek-V4.1: "\\n\\n<" ｜DSML｜ " calls>" — the trigger its first control token); such a trigger counts only
outside the thinking (Arm.outside_thinking: the scheduler does not arm while the reply thinks — a control token the model
writes there is not a call).
*opt* chat.tool_std (default: absent — every engine without it unchanged): True → the tools' parameters schemas the
grammar reads go through proto/toolstd.py rule 4 first — vLLM's type aliases (int → integer, …), and a tool whose
schema still does not compile is left unconstrained (its arguments any JSON object) with a warning; a call grammar
that still does not compile then drops every tool's schema. The request is never refused for a tool's schema (without
tool_std: a 400, as vLLM refuses a grammar it cannot build).
xgrammar is optional: an image without it (every engine but the ones whose Dockerfile installs it) has the feature off
(make → None and why).
response_format (json_object / json_schema — make_json, JsonGuide; any engine with spec_mask whose chat has
grammar_vocab, in an image with xgrammar; not tied to P808): the reply's answer under the JSON schema's grammar (xgrammar
compile_json_schema, as vLLM's xgrammar backend; json_object = {"type": "object"}) — from the first draw (Matcher), or
with thinking from the token after think_end (After: vLLM's structured output after the reasoning — its reasoning
parser's is_reasoning_end; TensorFold's `after` close token, server.zig:395): the thinking is never constrained. *opt*
chat.json_after = (trigger id, outside_thinking) for a reply whose answer opens otherwise (Muse Glimmer: the
<|message|> of the answer's header). The grammar's end is an end token. Its compiler is P808's when that is on, else made at the first such request (no start cost for others).
response_format beside tools (OpenAI's meaning: the schema is the answer's, a call stays possible): tool_choice auto
with P808 on — where the answer starts (the first draw, or after the thinking as above) the reply is either a call
block (Guide.calls: tool_choice required's call grammar from the call's first token, nothing forced) or the schema's
JSON (Either: both grammars side by side, the mask their OR, a grammar that refuses a drawn token dropped);
required / named — the forced call as without response_format (app.py)."""
import json
import threading
import time

from proto import toolstd

try:
    import xgrammar as xgr
    WHY = ""
except Exception as e:  # noqa: BLE001  (not installed, or a dependency missing: the feature is off)
    xgr, WHY = None, f"{type(e).__name__}: {e}"


def version():
    try:
        from importlib.metadata import version as v
        return v("xgrammar")
    except Exception:  # noqa: BLE001
        return "?"


def make(chat, vocab, eng):
    """→ (Guide or None, the log line's words). vocab: the engine's (init facts) — the logit row's width."""
    if xgr is None:
        return None, f"off · xgrammar is not importable ({WHY})"
    if not (callable(getattr(chat, "call_grammar", None)) and callable(getattr(chat, "grammar_vocab", None))):
        return None, "off · the model's chat has no call grammar (call_grammar / grammar_vocab)"
    if not hasattr(eng, "spec_mask"):
        return None, "off · the engine binding has no spec_mask"
    t0 = time.time()
    g = Guide(chat, int(vocab))
    return g, f"xgrammar {version()} · vocabulary {int(vocab):,} · {time.time() - t0:.1f} s"


def _compiler(chat, vocab):
    """the model's raw vocabulary (grammar_vocab: each id's bytes, the end ids) → xgrammar's (TokenizerInfo, compiler)"""
    enc, stop = chat.grammar_vocab()
    if len(enc) > vocab:
        raise ValueError(f"grammar vocabulary of {len(enc)} tokens > the engine's {vocab}")
    info = xgr.TokenizerInfo(list(enc), vocab_type=xgr.VocabType.RAW, vocab_size=vocab,
                             stop_token_ids=sorted(int(t) for t in stop))
    return info, xgr.GrammarCompiler(info, cache_enabled=True)


def make_json(chat, vocab, eng, guide=None):
    """response_format → (JsonGuide or None, the log line's words). guide: P808's Guide (its compiler is shared)."""
    if xgr is None:
        return None, f"off · xgrammar is not importable ({WHY})"
    if not callable(getattr(chat, "grammar_vocab", None)):
        return None, "off · the model's chat has no grammar_vocab"
    if not hasattr(eng, "spec_mask"):
        return None, "off · the engine binding has no spec_mask"
    return JsonGuide(chat, int(vocab), guide), f"xgrammar {version()} · json_object / json_schema"


class Guide:
    def __init__(self, chat, vocab):
        self.chat, self.vocab = chat, vocab
        self.info, self.comp = _compiler(chat, vocab)

    def _schema_compiles(self, schema):
        try:
            self.comp.compile_json_schema(json.dumps(schema, ensure_ascii=False))
            return True
        except Exception:  # noqa: BLE001
            return False

    def _compile(self, tools, tag_of):
        """tag_of(tools) → the structural tag, compiled; chat.tool_std: the tools through toolstd rule 4 first, and a
        tag that still fails is built again with no tool's schema (each call's arguments any JSON object)"""
        std = bool(getattr(self.chat, "tool_std", False))
        if std:
            tools = toolstd.std_tools(tools, self._schema_compiles)[0]
        try:
            return self.comp.compile_structural_tag(json.dumps(tag_of(tools), ensure_ascii=False))
        except Exception as e:  # noqa: BLE001  (xgrammar's InvalidJSONError / InvalidStructuralTagError / RuntimeError)
            err = e
        if std:
            loose = [dict(t, function=dict(t["function"], parameters=None)) for t in tools]
            try:
                cg = self.comp.compile_structural_tag(json.dumps(tag_of(loose), ensure_ascii=False))
            except Exception:  # noqa: BLE001
                cg = None
            if cg is not None:
                if toolstd.qlog:
                    toolstd.qlog.warn("grammar", f"the call grammar does not compile with the tools' schemas ({err}) — "
                                      "the calls are not constrained", key=("grammar", "loose-all"))
                return cg
        raise ValueError(f"the tool call's grammar cannot be built from the tools' parameters: {err}") from err

    def matcher(self, tools, named, one, force):
        """tools: the request's (normalized) tool list; named: the tool's name or None (required); one: a single call
        (named, or parallel_tool_calls false); force: the call's opening tokens the server places (taken at once).
        ValueError: the grammar does not compile (the request is refused, as vLLM refuses it)."""
        cg = self._compile(tools, lambda tl: self.chat.call_grammar(tl, named, one))
        m = Matcher(cg, self.vocab)
        if not m.accept(force):
            raise ValueError("the forced call opening does not fit the call's grammar (server/chat_model.py)")
        return m

    def calls(self, tools, one):
        """response_format beside tool_choice auto (JsonGuide.either): → a factory of fresh Matchers of the call block
        as tool_choice required's grammar (any of the tools; one: one call), from the call's first token — nothing
        taken. Compiled here once (the request's prep)."""
        cg = self._compile(tools, lambda tl: self.chat.call_grammar(tl, None, one))
        return lambda: Matcher(cg, self.vocab)

    def arm(self, tools):
        """tool_choice auto (vLLM: the model's parser at its default --tool-strict-level; Ergo's is function): nothing
        constrained until the model opens a call itself (chat.call, drawn), then that call's rest up to its end token
        (chat.call_end) under chat.call_grammar(tools, None, True, auto=True); then free again, armed for the next call.
        Compiled here once (the request's prep); the scheduler takes a fresh Matcher at each opening (Arm.new)."""
        cg = self._compile(tools, lambda tl: self.chat.call_grammar(tl, None, True, auto=True))
        trig = getattr(self.chat, "call_trigger", None)  # *opt*: (trigger, end) — a call opening of several tokens
        if trig is not None:
            a = Arm(cg, self.vocab, int(trig[0]), int(trig[1]), outside_thinking=True)
        else:
            a = Arm(cg, self.vocab, int(self.chat.call), int(self.chat.call_end))
        a.new()  # the opening fits (else the model's hook is wrong: refused here, not mid-reply)
        return a


class JsonGuide:
    """response_format's grammars (module docstring): matcher(schema) — the answer from the first draw; arm(schema,
    think_end) — from the token after the thinking ends. ValueError: the schema does not compile (a 400, as vLLM)."""

    def __init__(self, chat, vocab, guide=None):
        self.chat, self.vocab = chat, vocab
        self.comp = guide.comp if guide is not None else None
        self.lock = threading.Lock()

    def _compile(self, schema):
        with self.lock:  # (the first request makes the compiler; later ones share it)
            if self.comp is None:
                self.comp = _compiler(self.chat, self.vocab)[1]
        try:
            return self.comp.compile_json_schema(json.dumps(schema, ensure_ascii=False))
        except Exception as e:  # noqa: BLE001  (xgrammar's InvalidJSONError / RuntimeError …)
            raise ValueError(f"response_format: the JSON schema cannot be used for guided decoding: {e}") from e

    def matcher(self, schema):
        return Matcher(self._compile(schema), self.vocab)

    def arm(self, schema, think_end, outside_thinking=False):
        return After(self._compile(schema), self.vocab, int(think_end), outside_thinking)

    def either(self, schema, calls, think_end=None, outside_thinking=False):
        """response_format beside tool_choice auto: the answer the schema's JSON or a call block (calls: Guide.calls'
        factory) — an Either from the first draw (think_end None), else an After whose new() gives one from the token
        after the thinking ends"""
        cg = self._compile(schema)
        a = After(cg, self.vocab, -1 if think_end is None else int(think_end), outside_thinking,
                  lambda: Either([Matcher(cg, self.vocab), calls()]))
        return a.new() if think_end is None else a


class After:
    """response_format with thinking: no constraint until the reply's thinking ends (trig = think_end — drawn, or put
    there by the server's budget / loop guard; a round's cap stops at it), then new() → a Matcher from the answer's
    first token (it takes no trigger token: the grammar is the answer's alone). outside_thinking (MODEL *opt*
    chat.json_after = (trigger id, True): a reply of headers — Muse Glimmer's answer body opens at the <|message|>
    of a header that left the reasoning): trig arms only when drawn outside the thinking."""

    def __init__(self, cg, vocab, trig, outside_thinking=False, make=None):
        self.cg, self.vocab, self.trig, self.outside_thinking = cg, vocab, trig, outside_thinking
        self.make = make  # (JsonGuide.either: an Either's factory)

    def new(self):
        return Matcher(self.cg, self.vocab) if self.make is None else self.make()


class Arm:
    """tool_choice auto: the compiled call grammar; trig = the call's opening token (the scheduler cuts a round there),
    new() → a Matcher that has taken it and ends at the call's end token. outside_thinking (chat.call_trigger): trig
    arms only when drawn outside the thinking."""

    def __init__(self, cg, vocab, trig, end, outside_thinking=False):
        self.cg, self.vocab, self.trig, self.end = cg, vocab, trig, end
        self.outside_thinking = outside_thinking

    def new(self):
        m = Matcher(self.cg, self.vocab, self.end)
        if not m.accept([self.trig]):
            raise ValueError("the call opening does not fit the call's grammar (server/chat_model.py)")
        return m


class Either:
    """Grammars side by side (JsonGuide.either: the schema's JSON, a call block) as one Matcher: the mask the OR of the
    live ones', a drawn token fed to each — one that refuses it dropped (none left: refused) —, done when a live one
    is done (its end token taken: the reply ends). Its parts are Matchers (or stand-ins with mask / rows / accept /
    done / end None)."""

    end = None

    def __init__(self, parts):
        self.parts, self.done = list(parts), False

    @staticmethod
    def _or(rows):
        v = 0
        for r in rows:
            v |= int.from_bytes(r, "little")
        return v.to_bytes(len(rows[0]), "little")

    def mask(self):
        return self._or([p.mask() for p in self.parts])

    def rows(self, drafts):
        """Matcher.rows of each live part, row j the OR of the parts that still take drafts[:j]"""
        each = [p.rows(drafts) for p in self.parts]
        return [self._or([r[j] for r in each if j < len(r)]) for j in range(max(len(r) for r in each))]

    def accept(self, toks):
        for t in toks:
            if self.done:
                return False
            self.parts = [p for p in self.parts if p.accept([t])]
            if not self.parts:
                return False
            self.done = any(p.done for p in self.parts)
        return True


class Matcher:
    """One request's grammar state (the scheduler's thread only, once handed over). end: a token that ends it
    (tool_choice auto: the call's end — free text may follow); else its grammar's own end (an end token taken)."""

    def __init__(self, cg, vocab, end=None):
        self.m = xgr.GrammarMatcher(cg)
        self.buf = xgr.allocate_token_bitmask(1, vocab)  # int32 [1, ⌈vocab / 32⌉] (CPU)
        self.done, self.end = False, end

    def mask(self):
        """the next token's allowed ids: ⌈vocab / 32⌉ little-endian int32 words (bytes)"""
        self.m.fill_next_token_bitmask(self.buf, 0)
        return self.buf.numpy().tobytes()

    def rows(self, drafts):
        """a draft round's masks: row 0's (now), row j's after drafts[:j] — up to the first draft the grammar refuses
        (no masked draw can accept it: the rows after it never emit) or the grammar's end (an end token, the call's
        end: nothing constrained after it) → [bytes] a row; the matcher is left where it was (rolled back)"""
        out, n = [self.mask()], 0
        for d in drafts:
            w = out[-1][4 * (d >> 5):4 * (d >> 5) + 4]
            if len(w) < 4 or not (int.from_bytes(w, "little") >> (d & 31)) & 1 or not self.m.accept_token(int(d)):
                break
            n += 1
            if self.m.is_terminated() or (self.end is not None and int(d) == self.end):
                break
            out.append(self.mask())
        if n:
            self.m.rollback(n)
        return out

    def accept(self, toks):
        """take the drawn tokens; False: one does not fit (the caller drops the constraint)"""
        for t in toks:
            if self.done or not self.m.accept_token(int(t)):
                return False
            self.done = self.m.is_terminated() or (self.end is not None and int(t) == self.end)
        return True
