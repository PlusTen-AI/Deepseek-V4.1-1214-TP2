"""toolstd.py — helpers for a tool call's edge cases, off unless an engine uses them. The order an engine follows (boss
12-23): the model maker's official server parser where it has a behaviour; else the open servers' common rule below
(vLLM, SGLang, llama.cpp, Ollama, the OpenAI API — results/…/std.md); ours only where neither has one or following it
would run a call with broken or cut arguments or kill the request (a 500, a cut stream, a history refused):
  1 a call to a tool the request did not declare → dropped, one warning (declared) — SGLang's default, llama.cpp's and
    Ollama's grammars (vLLM passes it unless validate_tool_names)
  2 a reply cut by max_tokens (finish "length") with a call open → every call of that reply dropped, the text before
    the calls kept, finish "length" (muse-inference atem.py); the reply ended by its end token with a call open → the
    same, finish "stop"; every call closed → the calls
  3 a broken call → only the variants the official parser reads; anything else as its raw text in content, finish
    "stop" — no spelling repairs of our own, never a 500 (SGLang's ToolCallParseError → 500 is not followed)
  4 a tool schema that is not standard → vLLM's type aliases (int → integer, bool → boolean, …; alias_schema); still
    not one the call grammar (P808) can compile → that tool unconstrained and a warning (grammar.py, chat.tool_std);
    the request never fails for it
  5 a history call's arguments that are not a JSON object ("" / text / a list) → {} and a warning (history_arguments;
    vLLM chat_message.py: a refusal would fail every later turn of the conversation too)
  6 a delimiter counts only as its own token id (where the format has one); a value's text is the value
  7 thinking off with tools offered → allowed, the model's own off form
The common use cases (server/usecases_std.json) check the rule on every model; a model whose official parser does
otherwise marks the case std_skip with that parser's file:line. Stdlib only (the type aliases: proto/glm47's port of
vLLM's)."""
import json

from proto.glm47 import _TYPE_ALIASES as TYPE_ALIASES  # vLLM tool_parsers/utils.py _TYPE_ALIASES
from proto.stream import qlog

JSON_TYPES = ("null", "boolean", "object", "array", "number", "string", "integer")


def declared(name, names):
    """rule 1: a parsed call's name is one the request declared (names: the request's tool names) — else False and a
    warning (the call is dropped)"""
    if name in names:
        return True
    if qlog:
        qlog.warn("parse", f"tool call to {name!r} dropped: the request declares no such tool",
                  key=("parse", "undeclared"))
    return False


def history_arguments(a):
    """rule 5: an assistant history call's arguments → a dict: a JSON object string parsed, a dict as it is, anything
    else ("" / None / text that is not JSON / a JSON list or scalar) → {} and a warning (vLLM chat_message.py)"""
    if isinstance(a, dict):
        return a
    v = None
    if isinstance(a, str) and a.strip():
        try:
            v = json.loads(a)
        except (ValueError, RecursionError):
            v = None
    if isinstance(v, dict):
        return v
    if qlog:
        qlog.warn("chat", "a history tool call's arguments are not a JSON object: rendered as {}",
                  key=("chat", "history-args"))
    return {}


def _alias(t):
    if isinstance(t, str):
        k = t.strip().lower()
        return TYPE_ALIASES.get(k, k) if k not in JSON_TYPES else k
    return t


def alias_schema(schema):
    """rule 4: a tool's parameters schema with every "type" name through vLLM's aliases (int → integer, float → number,
    bool → boolean, str → string, dict → object, list → array, …; case and spaces as vLLM folds them) → (the schema — a
    copy when anything changed —, changed)"""
    changed = [False]

    def walk(x):
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                if k == "type" and isinstance(v, (str, list)):
                    n = [_alias(t) for t in v] if isinstance(v, list) else _alias(v)
                    if n != v:
                        changed[0] = True
                    out[k] = n
                elif k in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas") \
                        and isinstance(v, dict):
                    out[k] = {kk: walk(vv) for kk, vv in v.items()}  # (names, not keywords)
                else:
                    out[k] = walk(v)
            return out
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    if not isinstance(schema, dict):
        return schema, False
    out = walk(schema)
    return (out, True) if changed[0] else (schema, False)


def std_tools(tools, compiles=None):
    """rule 4 on a request's normalized tools ({"type": "function", "function": {…, "parameters"}}) → (tools, the
    names left unconstrained): each tool's parameters through alias_schema; compiles(schema) → bool (the call
    grammar's check, grammar.py: xgrammar's JSON schema compiler) false → that tool's parameters dropped from the copy
    the grammar reads (its arguments any JSON object) and a warning. The request's own tools are not touched."""
    out, loose = [], []
    for t in tools or ():
        f = t.get("function") if isinstance(t, dict) else None
        p = f.get("parameters") if isinstance(f, dict) else None
        if not isinstance(p, dict):
            out.append(t)
            continue
        q, ch = alias_schema(p)
        if compiles is not None and not compiles(q):
            q, ch = None, True
            loose.append(f.get("name"))
            if qlog:
                qlog.warn("grammar", f"tool {f.get('name')!r}: its parameters schema does not compile — that tool's "
                          "calls are not constrained", key=("grammar", "loose", f.get("name")))
        out.append(dict(t, function=dict(f, parameters=q)) if ch else t)
    return out, loose
