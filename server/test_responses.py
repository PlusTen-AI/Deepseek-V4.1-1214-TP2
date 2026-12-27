# SPDX-License-Identifier: Apache-2.0
"""Offline checks with the checkpoint tokenizer and a fake scheduler (no GPU).
Run with MODEL_DIR=/path/to/checkpoint PYTHONPATH=tools python3 server/test_responses.py.
"""
import io
import json
import os
from unittest.mock import patch

import app
import chat
import plus_responses
from fastapi.testclient import TestClient

model = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
codec = chat.Chat(os.environ["MODEL_DIR"])


class Scheduler:
    answer = "Okay"
    finish = "stop"

    def arrive(self):
        return None

    def submit(self, req):
        self.last = req
        if self.finish == "error":
            req.error, req.retry_after = "busy", 3
            req.state = "done"
            req.push([], "error")
            return
        ids = codec.encode(self.answer)
        if req.prefix_out:
            assert ids[:len(req.prefix_out)] == req.prefix_out
        req.state = "done"
        req.push(ids[:1], None)
        req.push(ids[1:], self.finish)


sched = Scheduler()
front = app.Front("test")
with patch.object(app, "open", return_value=io.StringIO(), create=True):
    front.app = app.build(codec, sched, model, 1048576, install_responses=plus_responses.install)
front.state = "ready"

with TestClient(front) as client:
    path = "/v1/responses"
    assert client.post(path, json={}).status_code == 401
    client.headers["Authorization"] = "Bearer test"

    def post(**extra):
        return client.post(path, json={"model": model, "input": "hi", "reasoning": {"effort": "none"}, **extra})

    # Check the prompt ids handed to the scheduler, not the echoed effort in the API response.
    for effort, native, recipe in [(None, 75, 75), ("none", 0, 0), ("minimal", 25, 50), ("low", 50, 50),
                                   ("medium", 62, 75), ("high", 75, 75), ("xhigh", 88, 75), ("max", 100, 100)]:
        sched.answer = "thought</think>Okay" if native else "Okay"
        chat_body = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
        resp_body = {"model": model, "input": "hi"}
        if effort is not None:
            chat_body["reasoning_effort"] = effort
            resp_body["reasoning"] = {"effort": effort}
        for route, body, value in [("/v1/chat/completions", chat_body, native), (path, resp_body, recipe)]:
            result = client.post(route, json=body)
            assert result.status_code == 200, result.text[:300]
            prompt = codec.decode(sched.last.prompt, False)
            assert sched.last.thinking == bool(value)
            if value:
                assert f"Reasoning Effort: {value} (" in prompt and prompt.endswith("<think>")
            else:
                assert "Reasoning Effort:" not in prompt and prompt.endswith("</think>")

    sched.answer = "Okay"
    first = post(store=True).json()
    assert first["output"][0]["content"][0]["text"] == "Okay"
    assert client.get(path + "/" + first["id"]).json() == first
    second = post(previous_response_id=first["id"]).json()
    assert second["usage"]["input_tokens"] > first["usage"]["input_tokens"]
    assert post(previous_response_id=second["id"]).status_code == 404
    assert post(model="other").status_code == 400
    assert post(tools=[{"type": "web_search"}]).status_code == 400
    assert post(background=True).status_code == 400
    with patch.object(plus_responses, "HISTORY_BYTES", 1):
        assert post(store=True).json()["store"] is False
    first_time = plus_responses.time.monotonic()
    with patch.object(plus_responses, "time", wraps=plus_responses.time) as clock:
        clock.monotonic.return_value = plus_responses.HISTORY_SECONDS + first_time
        assert client.get(path + "/" + first["id"]).status_code == 404
    assert post(tool_choice="required").status_code == 400
    assert post(max_output_tokens=-1).status_code == 400
    streamed = post(stream=True, tools=[])
    events = [json.loads(x[6:]) for x in streamed.text.splitlines() if x.startswith("data: ")]
    assert events[0]["type"] == "response.created" and events[-1]["type"] == "response.completed"
    assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == "Okay"
    sched.answer = "thought</think>Okay"
    answer = post(reasoning={"effort": "high"}).json()
    assert [item["type"] for item in answer["output"]] == ["reasoning", "message"]
    assert sched.last.thinking
    tools = [{"type": "function", "name": "test", "parameters": {
        "type": "object", "properties": {"k": {"type": "string"}}}}]
    block = ('\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="test">\n'
             '<｜DSML｜ parameter name="k" string="true">value</｜DSML｜ parameter>\n'
             '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    for effort, choice in [("none", "required"), ("high", {"type": "function", "name": "test"})]:
        sched.answer = ("thought</think>" if effort == "high" else "") + block
        result = post(tools=tools, tool_choice=choice, reasoning={"effort": effort}, store=True).json()
        call = result["output"][-1]
        assert call["type"] == "function_call" and json.loads(call["arguments"]) == {"k": "value"}
        assert sched.last.force if effort == "high" else sched.last.prefix_out
        sched.answer = "Okay"
        follow = post(previous_response_id=result["id"], tools=tools,
                      input=[{"type": "function_call_output", "call_id": call["call_id"], "output": "ok"}])
        assert follow.status_code == 200, follow.text[:300]
    with patch("plus_responses.expand_images", side_effect=lambda _, ids, images: ids) as expand:
        assert post(input=[{"role": "user", "content": [
            {"type": "input_image", "image_url": "https://example.org/test.png"}]}]).status_code == 200
        assert expand.call_args.args[1].count(chat.media.IMAGE_TOKEN_ID) == 1
    sched.finish = "length"
    assert post(max_output_tokens=1).json()["incomplete_details"]["reason"] == "max_output_tokens"
    sched.finish = "error"
    error = post()
    assert error.status_code == 503 and error.headers["retry-after"] == "3"
    failure = post(stream=True).text
    assert "event: error" in failure and "response.completed" not in failure
print("PASS: auth, chat and responses efforts, history, validation, SSE, tools, image marker, length and errors")
