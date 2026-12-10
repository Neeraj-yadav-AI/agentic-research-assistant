import json

import httpx
import pytest

from research_agent.llm import (
    AnthropicChat,
    OpenAIChat,
    ToolCall,
    from_anthropic_response,
    from_openai_response,
    get_llm,
    to_anthropic_messages,
    to_openai_messages,
)

CONVERSATION = [
    {"role": "user", "content": "What is 2+2 and 3+3?"},
    {
        "role": "assistant",
        "content": "Let me calculate.",
        "tool_calls": [
            ToolCall("c1", "calculator", {"expression": "2+2"}),
            ToolCall("c2", "calculator", {"expression": "3+3"}),
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "name": "calculator", "content": "4"},
    {"role": "tool", "tool_call_id": "c2", "name": "calculator", "content": "6", "is_error": False},
]


def test_openai_message_conversion():
    out = to_openai_messages("sys", CONVERSATION)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[2]["tool_calls"][0]["function"] == {"name": "calculator", "arguments": '{"expression": "2+2"}'}
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "4"}
    assert len(out) == 5


def test_anthropic_groups_tool_results_into_one_user_turn():
    out = to_anthropic_messages(CONVERSATION)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert out[1]["content"][1] == {"type": "tool_use", "id": "c1", "name": "calculator", "input": {"expression": "2+2"}}
    assert [b["tool_use_id"] for b in out[2]["content"]] == ["c1", "c2"]


def test_parse_openai_response():
    data = {
        "choices": [{"message": {"content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{oops"}},
        ]}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }
    r = from_openai_response(data)
    assert r.tool_calls[0] == ToolCall("a", "f", {"x": 1})
    assert "_invalid_json" in r.tool_calls[1].arguments
    assert (r.input_tokens, r.output_tokens) == (10, 3)


def test_parse_anthropic_response():
    data = {
        "content": [
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1}},
        ],
        "usage": {"input_tokens": 7, "output_tokens": 2},
    }
    r = from_anthropic_response(data)
    assert r.text == "Checking." and r.tool_calls == [ToolCall("t1", "f", {"x": 1})]


def _client(expected_url: str, reply: dict, seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == expected_url
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    return httpx.Client(transport=httpx.MockTransport(handler))


TOOLS = [{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}, "required": []}}]


def test_openai_request_shape():
    seen = []
    reply = {"choices": [{"message": {"content": "hi"}}], "usage": {}}
    llm = OpenAIChat("m", api_key="k", client=_client("https://api.openai.com/v1/chat/completions", reply, seen))
    assert llm.complete("sys", [{"role": "user", "content": "hello"}], TOOLS).text == "hi"
    assert seen[0]["tools"][0]["type"] == "function" and seen[0]["model"] == "m"


def test_anthropic_request_shape():
    seen = []
    reply = {"content": [{"type": "text", "text": "hi"}], "usage": {}}
    llm = AnthropicChat("m", api_key="k", client=_client("https://api.anthropic.com/v1/messages", reply, seen))
    assert llm.complete("sys", [{"role": "user", "content": "hello"}], TOOLS).text == "hi"
    assert seen[0]["system"] == "sys" and "input_schema" in seen[0]["tools"][0]


def test_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        get_llm("openai")
    with pytest.raises(ValueError):
        get_llm("other")
