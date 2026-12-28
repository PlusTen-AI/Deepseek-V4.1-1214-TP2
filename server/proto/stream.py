"""The reply side's common pieces (server/chat.py and a model's own parser in server/chat_model.py use them): the
incremental detokeniser and the tool-call events a parser emits. Stdlib only, no model imports."""
import json
import uuid

try:
    import qlog  # tools/qlog.py (the server puts tools/ on the path)
except ImportError:  # pragma: no cover — used on its own
    qlog = None


class Detok:
    """Incremental detokeniser (vLLM's prefix/read offsets): each step decodes only a short window, so a long answer
    costs O(n); an unfinished UTF-8 sequence (replacement character at the end) is held back until it completes.
    skip: drop special tokens (vLLM's skip_special_tokens: markers the tokenizer does not mark special stay)."""

    def __init__(self, chat, skip=True):
        self.chat, self.skip, self.ids, self.pre, self.read = chat, skip, [], 0, 0

    def _d(self, ids):
        return self.chat.decode(ids, self.skip)

    def add(self, ids):
        self.ids += ids
        head = self._d(self.ids[self.pre:self.read])
        txt = self._d(self.ids[self.pre:])
        if len(txt) <= len(head) or txt.endswith("�"):
            return ""
        self.pre, self.read = self.read, len(self.ids)
        return txt[len(head):]

    def flush(self):
        head = self._d(self.ids[self.pre:self.read])
        txt = self._d(self.ids[self.pre:])
        self.ids, self.pre, self.read = [], 0, 0
        return txt[len(head):]


def add_call(ev, index, name, args):
    """A parsed tool call → its two events: ("tool_delta", the streamed chunk), ("tool", the call); arguments dumped as
    JSON (ensure_ascii False), the id vLLM's form."""
    call = {"id": call_id(), "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
    ev.append(("tool_delta", {"index": index, "id": call["id"], "type": "function", "function": dict(call["function"])}))
    ev.append(("tool", call))


def call_id():
    return f"chatcmpl-tool-{uuid.uuid4().hex}"


def esc(text):
    """text as the inside of a JSON string (json.dumps, ensure_ascii False, without its quotes): per character, so the
    pieces of a text escaped one by one join to the whole text's escape"""
    return json.dumps(text, ensure_ascii=False)[1:-1]


def jkey(key):
    """a key's `"key": ` as json.dumps writes an object (ensure_ascii False, its ", " / ": " separators)"""
    return json.dumps(key, ensure_ascii=False) + ": "


class LiveCalls:
    """Tool calls streamed while the model writes them (Mia's DeepSeek-V4.1 0048, TensorFold's tool streamer): a
    call's header (index, id, type, name, arguments "") once its name is whole and the parse would take it, then its
    arguments in pieces as they decode — a key with its opening, a string value as JSON-escaped pieces (esc), a typed
    value when its parameter closes, nothing the parse could still change (a tail that may begin a closer, the closing
    brace) — and the rest when the parse returns the call (done: the pieces then join to its arguments byte for byte,
    and its ("tool", call) carries the header's id). A model's parser (chat_model.Parser with stream=) makes one with
    on = the reply streams, tools offered and not suppressed, more than one call allowed (parallel_tool_calls false /
    named: off — the call whole at its end, as before, Mia's one-call policy); off, every call is the whole call it
    was. Unchanged in any case: a reply that is not streamed, the calls' parse, the finish reason.
    A call whose header went out but whose parse differs (another name, arguments that do not start with what went
    out — e.g. a parameter written twice) or never comes (a block the parse refuses, a reply cut inside it) gets no
    more pieces: a warning line, and the parse's events as they are (its content, its other calls) — Mia's settle."""

    def __init__(self, on):
        self.on = bool(on)
        self.open = {}  # index → {"id", "name", "sent": [pieces], "n": their length}: calls whose header went out
        self.stopped = set()  # indexes whose parse differed or never came (no more pieces)

    def head(self, ev, index, name, cid=None, **extra):
        """the call `index`'s header (cid: the model's own form of call id, else vLLM's; extra: the parse's other call
        fields, e.g. a namespace) → its id"""
        if not self.on or index in self.open:
            return None
        cid = cid or call_id()
        ev.append(("tool_delta", {"index": index, "id": cid, "type": "function",
                                  "function": {"name": name, "arguments": ""}, **extra}))
        self.open[index] = {"id": cid, "name": name, "sent": [], "n": 0}
        return cid

    def piece(self, ev, index, text):
        """the next piece of the call's arguments (the parser keeps them a prefix of what its parse will give)"""
        c = self.open.get(index)
        if c is None or index in self.stopped or not text:
            return
        ev.append(("tool_delta", {"index": index, "function": {"arguments": text}}))
        c["sent"].append(text)
        c["n"] += len(text)

    def sent(self, index):
        c = self.open.get(index)
        return "".join(c["sent"]) if c else ""

    def streamed(self, index):
        return index in self.open

    def finish(self, ev, index, args):
        """the call's whole arguments known (its parse): the part not yet sent → True, or False (a warning; no more
        pieces) when they do not start with what went out"""
        c = self.open.get(index)
        if c is None or index in self.stopped:
            return False
        sent = "".join(c["sent"])
        if not args.startswith(sent):
            self.stopped.add(index)
            if qlog:
                qlog.warn("parse", f"the streamed tool call {index} is not the reply's parse (its arguments differ): "
                                   "no more of it goes out")
            return False
        self.piece(ev, index, args[len(sent):])
        return True

    def done(self, ev, index, call):
        """the parse's call `index` (a dict: id, type, function {name, arguments}, any other field): its header went
        out → the rest of its arguments and its ("tool", call) under the header's id; else its whole call (add_call's
        two events, the call's own fields)"""
        c = self.open.get(index)
        if c is None:
            ev.append(("tool_delta", dict(call, index=index, function=dict(call["function"]))))
            ev.append(("tool", call))
            return
        call = dict(call, id=c["id"])
        if call["function"]["name"] != c["name"] and index not in self.stopped:
            self.stopped.add(index)
            if qlog:
                qlog.warn("parse", f"the streamed tool call {index} is not the reply's parse (its name differs): no "
                                   "more of it goes out")
        self.finish(ev, index, call["function"]["arguments"])
        ev.append(("tool", call))

    def tool(self, ev, index, call, streamed=None):
        """the parse's call `index` whose stream ends otherwise than its arguments, as its reference server's stream
        does (streamed: the arguments that stream sends in all — e.g. the Mistral fork's text as written, vLLM's hy_v4
        with a key written twice): the rest of those, then its ("tool", call) under the header's id (not streamed:
        done's whole call)"""
        c = self.open.get(index)
        if c is None:
            return self.done(ev, index, call)
        if streamed is not None:
            self.finish(ev, index, streamed)
        ev.append(("tool", dict(call, id=c["id"])))

    def drop(self, why):
        """the parse took none of the calls whose header went out (a block it refuses, a reply cut inside it): they
        stay as they went out (no closing brace), a warning line"""
        left = [i for i in self.open if i not in self.stopped]
        if left and qlog:
            qlog.warn("parse", f"streamed tool call(s) {left} not in the reply's parse ({why}): no more of them goes out")
        self.stopped.update(left)


class Pairs:
    """One live call's arguments written as key / value pairs, as the pieces of json.dumps(object, ensure_ascii False)
    — its separators ", " / ": ": key(k, string) → `{"k": ` or `, "k": ` (and the string's opening quote), text(raw) →
    the string's next characters escaped, close() → its closing quote, value(json) → a typed value's JSON text."""

    def __init__(self, live, index):
        self.live, self.index, self.n = live, index, 0

    def key(self, ev, key, string):
        self.live.piece(ev, self.index, ("{" if not self.n else ", ") + jkey(key) + ('"' if string else ""))
        self.n += 1

    def text(self, ev, raw):
        if raw:
            self.live.piece(ev, self.index, esc(raw))

    def close(self, ev):
        self.live.piece(ev, self.index, '"')

    def value(self, ev, text):
        self.live.piece(ev, self.index, text)
