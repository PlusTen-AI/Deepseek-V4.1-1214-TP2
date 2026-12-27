# SPDX-License-Identifier: Apache-2.0
"""Responses API for DeepSeek V4.1 Flash. Recipe handles the wire format and Plus owns inference."""
import asyncio
import json
import time
import uuid
from collections import OrderedDict
from contextlib import aclosing
from pathlib import Path

import deepseek_recipe as ds
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from chat import Prompt, media, media_items, normalize_tools

TERMINAL = {"response.completed", "response.incomplete", "response.failed"}


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


HISTORY_BYTES = 16 << 20
HISTORY_SECONDS = 900


class History:
    """Single-key endpoint. Explicit store=true only. Bound retained serialized conversations."""
    def __init__(self):
        self.items = OrderedDict()
        self.size = 0
        self.timer = None

    def expire(self, space=0):
        now = time.monotonic()
        while self.items:
            expiry, data = next(iter(self.items.values()))
            if expiry > now and self.size + space <= HISTORY_BYTES:
                break
            self.items.popitem(last=False)
            self.size -= len(data)

    def put(self, rid, inputs, response):
        data = compact([inputs, response]).encode()
        if len(data) > HISTORY_BYTES:
            return False
        self.expire(len(data))
        self.items[rid] = (time.monotonic() + HISTORY_SECONDS, data)
        self.size += len(data)
        if self.timer is None:
            self.timer = asyncio.get_running_loop().call_later(HISTORY_SECONDS, self.sweep)
        return True

    def sweep(self):
        self.timer = None
        self.expire()
        if self.items:
            expiry, _ = next(iter(self.items.values()))
            self.timer = asyncio.get_running_loop().call_later(max(0, expiry - time.monotonic()), self.sweep)

    def get(self, rid):
        self.expire()
        if not isinstance(rid, str) or rid not in self.items:
            return None
        return json.loads(self.items[rid][1])


def expand_images(chat, ids, images):
    # Use Plus's URL policy, pixel preprocessing, limits and vision plan.
    helper = media.Media(chat.model_dir)
    parts = [{"type": "image_url", "image_url": im.data_url or im.url} for im in images]
    cap = getattr(chat, "media_tokens", 0)
    items = media_items(helper, parts, cap)
    expanded, spans = helper.expand(ids, items, chat.encode)
    if cap and sum(s.n for s in spans) > cap:
        raise ValueError("image token limit exceeded")
    prompt = Prompt(expanded)
    prompt.media = media.Plan(items, spans)
    return prompt


def install(app, chat, served, sched, guide, off, media_pool, submit, tokens, timing, err, engine_gone):
    history = History()
    # The 1214 checkpoint spells the vision placeholder differently from Recipe's default.
    special = ds.SpecialTokens(image="<｜deepseek_image｜>")
    opts = ds.ConversionOptions().with_special_tokens(special).with_model_alias(
        served, ds.ModelVersion.DeepseekV41Flash)
    tok = ds.Tokenizer.from_file(str(Path(chat.model_dir) / "tokenizer.json"))
    encoder = ds.DeepseekV41Encoding().with_special_tokens(special).with_tokenizer(tok)

    def prepare(body, rid):
        for tool in body.get("tools") or ():
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise ValueError("only function tools are supported")
        choice = body.get("tool_choice", "auto")
        named = None
        if isinstance(choice, dict):
            named = choice.get("name")
            if choice.get("type") != "function" or not isinstance(named, str) or not named:
                raise ValueError("only a named function is supported for object tool_choice")
        forced = bool(named) or choice == "required"
        # Recipe rejects forced tools with thinking. Plus forces the opening after thinking,
        # or emits the prefix itself for thinking off. Feed the complete block to Recipe.
        data = dict(body)
        if forced:
            data["tool_choice"] = "auto"
        if "reasoning_effort" in data and "reasoning" not in data:
            data["reasoning"] = {"effort": data["reasoning_effort"]}
        converted = ds.ResponsesRequest(data).convert(opts)
        conv, params = converted.conversation, converted.inference_options
        if params.logprobs:
            raise ValueError("logprobs unavailable on this route")
        try:
            ids = encoder.encode(conv)
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        images = [im for m in conv.messages for im in m.image_sources]
        constraint = params.output_constraint
        tools = None
        if constraint and constraint.kind.startswith("tool_call"):
            tools = normalize_tools(json.loads(constraint.schema))
        elif constraint:
            raise ValueError("unsupported output constraint: " + constraint.kind)
        one = bool(named) or body.get("parallel_tool_calls") is False
        extra = {}
        if forced:
            if not tools or (named and named not in {t["function"]["name"] for t in tools}):
                raise ValueError("tool_choice must refer to a declared tool")
            force = chat.force_ids(named)
            if guide is not None:
                extra["gm"] = guide.matcher(tools, named, one, force)
            extra["force" if conv.thinking_mode else "prefix_out"] = force
        elif tools and guide is not None:
            extra["gm_arm"] = guide.arm(tools)
        if tools and one:
            extra.update(one_call=True, stop_tok=chat.call_end)
        gen = ds.ResponsesRequest.chunk_generator(converted, rid, served)
        processor = ds.StreamProcessor(gen, converted.parsing_options, tok)
        settings = {"temperature": params.temperature, "top_p": params.top_p,
                    "max_tokens": params.max_tokens, "seed": params.seed, "cache_salt": body.get("cache_salt")}
        return ids, images, conv.thinking_mode, processor, settings, extra

    @app.get("/v1/responses/{rid}")
    async def retrieve(rid: str):
        record = history.get(rid)
        return record[1] if record else err(404, "Response is absent or expired", "response_id")

    @app.post("/v1/responses")
    async def responses(req: Request):
        th = [time.time()]
        arr = sched.arrive()
        try:
            raw = await req.body()
            th.append(time.time())
            body = await off(json.loads, raw)
            del raw
            if not isinstance(body, dict) or body.get("model") != served:
                return err(400, "Expected model " + served, "model")
            if body.get("background") or body.get("conversation"):
                return err(400, "background and conversation are unsupported")
            for field in ("store", "parallel_tool_calls", "stream"):
                if body.get(field) is not None and type(body[field]) is not bool:
                    return err(400, field + " must be boolean", field)
            inputs = body.get("input")
            if isinstance(inputs, str):
                inputs = [{"role": "user", "content": inputs}]
            if not isinstance(inputs, list):
                return err(400, "input must be text or an array", "input")
            prev = body.get("previous_response_id")
            if prev is not None:
                saved = history.get(prev)
                if saved is None:
                    return err(404, "Previous response absent or expired. Use store=true or send history.",
                               "previous_response_id")
                inputs = saved[0] + saved[1]["output"] + inputs
                body["input"] = inputs
                del saved
            rid = "resp_" + uuid.uuid4().hex
            th.append(time.time())
            ids, images, thinking, processor, settings, extra = await off(prepare, body, rid)
            th.append(time.time())
            if images:
                ids = await asyncio.get_running_loop().run_in_executor(media_pool, expand_images, chat, ids, images)
            th.append(time.time())
            n = len(ids)
            if extra.get("prefix_out"):
                ids = ids + extra["prefix_out"]
            r, q = submit(ids, settings, "responses", thinking, th=th, arr=arr, n_prompt=n, **extra)
        except (ValueError, KeyError, TypeError, OverflowError, ds.ConversionError, ds.ImageError) as exc:
            return err(400, str(exc)[:600], getattr(exc, "param", None))

        async def events():
            first = True
            try:
                async with aclosing(tokens(r, q, req)) as source:
                    async for batch, finish in source:
                        chunks = []
                        if first:
                            first = False
                            r.t_sse = time.time()
                            timing(r)
                            usage = ds.PromptUsage(prompt_tokens=n, prompt_cache_hit_tokens=min(n, r.cached))
                            chunks.append(ds.InferenceChunk.ready(prompt_usage=usage))
                        if batch:
                            chunks.append(ds.InferenceChunk.tokens(batch))
                        if finish:
                            reason = ds.InferenceFinishReason
                            chunks.append(ds.InferenceChunk.finish(reason.Length if finish == "length" else reason.Stop))
                        for chunk in chunks:
                            if processor.finished:
                                break
                            for event in processor.push(chunk):
                                kind = ds.ResponsesResponse.sse_event_name(event)
                                payload = event.to_json()
                                if kind in TERMINAL or kind in ("response.created", "response.in_progress"):
                                    packet = json.loads(payload)
                                    out = packet["response"]
                                    out.update(previous_response_id=prev, store=body.get("store") is True,
                                               parallel_tool_calls=body.get("parallel_tool_calls") is not False)
                                    if body.get("tool_choice") is not None:
                                        out["tool_choice"] = body["tool_choice"]
                                    if kind in TERMINAL and out["store"]:
                                        out["store"] = history.put(rid, inputs, out)
                                    payload = compact(packet)
                                yield kind, payload
                        if finish or processor.finished:
                            return
            finally:
                processor.close()
                if r.state != "done":
                    r.cancelled = True

        async def sse():
            try:
                async with aclosing(events()) as source:
                    async for name, data in source:
                        yield f"event: {name}\ndata: {data}\n\n"
            except (engine_gone, RuntimeError) as exc:
                yield "event: error\ndata: " + compact({"type": "error", "code": "server_error",
                                                        "message": str(exc)[:400]}) + "\n\n"

        if body.get("stream"):
            return StreamingResponse(sse(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        try:
            async with aclosing(events()) as source:
                async for name, data in source:
                    if name in TERMINAL:
                        return JSONResponse(json.loads(data)["response"])
        except engine_gone as exc:
            return err(503, str(exc), retry=exc.retry)
        except RuntimeError as exc:
            return err(500, str(exc)[:400])
        return err(499 if r.cancelled else 500, "response ended without a terminal event")
