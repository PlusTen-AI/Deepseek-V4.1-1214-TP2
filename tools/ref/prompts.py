#!/usr/bin/env python3
"""prompts.py — the correctness gate's prompts for DeepSeek-V4.1-Flash-1214 as token ids ({name: ids} — engine/tests
ext.prompts), rendered by the served protocol (server/chat_model.py = the checkpoint's encoding.py + tokenize_prompt),
CPU only (the `tokenizers` package).
  python3 tools/ref/prompts.py <checkpoint dir: tokenizer.json, config.json, inference/> <out.json> [--common <plus>/common]
Prompts:
  code    a Python task, thinking (effort high)
  reason  a word problem, chat mode (thinking off)
  tools   two tools, the user's question, the assistant's call and its result; thinking (effort max)
  long    the checkpoint's own inference/*.py sources (≥ 20,000 tokens) and a question; thinking — longer than
          16,384 positions, so layer 20 picks candidate blocks (2,048 × 8) out of more, and longer than the replay
          triangle (2,541 rows) and every window
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                        "unit": {"type": "string", "enum": ["c", "f"]}},
                       "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "convert_currency", "description": "Convert an amount between two currencies at today's rate.",
        "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string"},
                                                        "to": {"type": "string"}}, "required": ["amount", "from", "to"]}}},
]


def main():
    args = sys.argv[1:]
    common = os.path.join(HERE, "..", "..", "..", "..", "common")
    if "--common" in args:
        i = args.index("--common")
        common = args[i + 1]
        del args[i:i + 2]
    ckpt, out = args
    sys.path[:0] = [os.path.join(common, "server"), os.path.join(HERE, "..", "..", "server")]
    import proto  # the model's proto/ package over common's files, as the exported tree merges them
    proto.__path__.append(os.path.join(common, "server", "proto"))
    import chat_model as M
    chat = M.Chat(ckpt)

    def ids(messages, tools=None, thinking=True, level="high"):
        rd = chat.render(M.normalize_messages(messages), M.normalize_tools(tools) if tools else None, thinking, level)
        return chat.encode_chat(rd)
    src = ""
    for f in ("model.py", "kernel.py", "engram.py", "vision.py", "image_processor.py", "generate.py", "convert.py"):
        src += f"# ===== inference/{f}\n" + open(os.path.join(ckpt, "inference", f)).read().replace(
            "<｜deepseek_image｜>", "<image placeholder>")  # (the encoder refuses the placeholder in text)
        if len(chat.seg.encode_text(src)) >= 20000:
            break
    P = {
        "code": ids([{"role": "user", "content": "Write a Python function that merges overlapping intervals in a "
                                                 "list of [start, end] pairs, with a short docstring and two tests."}]),
        "reason": ids([{"role": "user", "content": "A train leaves at 9:40 and arrives at 13:05, stopping twice for "
                                                   "7 minutes each. How long is it moving? Answer in one sentence."}],
                      thinking=False),
        "tools": ids([{"role": "user", "content": "What's the weather in Paris, and what is 120 EUR in USD?"},
                      {"role": "assistant", "content": "", "reasoning_content": "Two lookups.",
                       "tool_calls": [{"id": "c0", "type": "function", "function": {
                           "name": "get_weather", "arguments": json.dumps({"city": "Paris", "unit": "c"})}},
                                      {"id": "c1", "type": "function", "function": {
                           "name": "convert_currency", "arguments": json.dumps({"amount": 120, "from": "EUR",
                                                                                "to": "USD"})}}]},
                      {"role": "tool", "tool_call_id": "c0", "content": json.dumps({"temp_c": 6.5, "sky": "rain"})},
                      {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"amount": 129.8})}],
                     tools=TOOLS, level="max"),
        "long": ids([{"role": "user", "content": src + "\n\nIn the code above, which layers write the compressed KV "
                                                       "cache, and how does layer 24 choose its 512 positions?"}]),
    }
    json.dump(P, open(out, "w"))
    print("[prompts] " + " · ".join(f"{k} {len(v):,}" for k, v in P.items()) + f" → {out}")


if __name__ == "__main__":
    main()
