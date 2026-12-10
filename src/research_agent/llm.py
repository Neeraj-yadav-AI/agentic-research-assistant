"""LLM providers with native tool calling.

The agent works with one neutral message format:

    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "..." | None, "tool_calls": [ToolCall, ...]}
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": "..."}

Each provider translates it to and from its own API, so adding a provider never
touches the agent loop.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Protocol

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


# --------------------------------------------------------------------------- OpenAI


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        if m["role"] == "assistant":
            msg: dict = {"role": "assistant", "content": m.get("content")}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in m["tool_calls"]
                ]
            out.append(msg)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": t} for t in tools]


def from_openai_response(data: dict) -> LLMResponse:
    message = data["choices"][0]["message"]
    calls = []
    for c in message.get("tool_calls") or []:
        try:
            arguments = json.loads(c["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            arguments = {"_invalid_json": c["function"]["arguments"]}
        calls.append(ToolCall(c["id"], c["function"]["name"], arguments))
    usage = data.get("usage", {})
    return LLMResponse(
        message.get("content"),
        calls,
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
    )


class OpenAIChat:
    def __init__(self, model: str | None = None, api_key: str | None = None, client: httpx.Client | None = None):
        self.model = model or os.environ.get("AGENT_MODEL", "gpt-4o-mini")
        self.name = f"openai:{self.model}"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY to use the openai provider")
        self.client = client or httpx.Client(timeout=120)

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        body = {"model": self.model, "messages": to_openai_messages(system, messages), "temperature": 0}
        if tools:
            body["tools"] = to_openai_tools(tools)
        response = self.client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=body,
        )
        response.raise_for_status()
        return from_openai_response(response.json())


# --------------------------------------------------------------------------- Anthropic


def to_anthropic_messages(messages: list[dict]) -> list[dict]:
    """Tool results become tool_result blocks; consecutive ones share one user turn."""
    out: list[dict] = []
    for m in messages:
        if m["role"] == "assistant":
            blocks: list[dict] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments})
            out.append({"role": "assistant", "content": blocks})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if m.get("is_error"):
                block["is_error"] = True
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        else:
            out.append({"role": "user", "content": [{"type": "text", "text": m["content"]}]})
    return out


def to_anthropic_tools(tools: list[dict]) -> list[dict]:
    return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]


def from_anthropic_response(data: dict) -> LLMResponse:
    texts, calls = [], []
    for block in data.get("content", []):
        if block["type"] == "text":
            texts.append(block["text"])
        elif block["type"] == "tool_use":
            calls.append(ToolCall(block["id"], block["name"], block.get("input") or {}))
    usage = data.get("usage", {})
    return LLMResponse(
        "".join(texts) or None,
        calls,
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
    )


class AnthropicChat:
    def __init__(self, model: str | None = None, api_key: str | None = None, client: httpx.Client | None = None):
        self.model = model or os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
        self.name = f"anthropic:{self.model}"
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Set ANTHROPIC_API_KEY to use the anthropic provider")
        self.client = client or httpx.Client(timeout=120)

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        body = {
            "model": self.model,
            "max_tokens": 2048,
            "system": system,
            "messages": to_anthropic_messages(messages),
        }
        if tools:
            body["tools"] = to_anthropic_tools(tools)
        response = self.client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            json=body,
        )
        response.raise_for_status()
        return from_anthropic_response(response.json())


# --------------------------------------------------------------------------- testing


class ScriptedLLM:
    """Replays prepared responses. Used in tests and the offline demo."""

    name = "scripted"

    def __init__(self, responses: list[LLMResponse]):
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        if not self.responses:
            raise RuntimeError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)


def get_llm(provider: str) -> LLM:
    provider = provider.lower()
    if provider == "openai":
        return OpenAIChat()
    if provider == "anthropic":
        return AnthropicChat()
    raise ValueError(f"Unknown provider {provider!r} (use openai or anthropic)")
