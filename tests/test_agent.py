import json

import pytest

from research_agent.agent import Agent
from research_agent.llm import LLMResponse, ScriptedLLM, ToolCall
from research_agent.tools import ToolRegistry, tool
from research_agent.tools.builtin import calculator


@tool
def flaky(x: int) -> str:
    """A tool that fails on negative input.

    Args:
        x: A number.
    """
    if x < 0:
        raise RuntimeError("negative input")
    return f"ok {x}"


@tool
def big() -> str:
    """Returns a lot of text."""
    return "y" * 10_000


def make_agent(responses, **kwargs):
    llm = ScriptedLLM(responses)
    agent = Agent(llm, ToolRegistry([calculator, flaky, big]), **kwargs)
    return agent, llm


def test_tool_call_then_answer():
    agent, llm = make_agent(
        [
            LLMResponse("I'll compute it.", [ToolCall("1", "calculator", {"expression": "19 * 21"})], 10, 5),
            LLMResponse("19 × 21 = 399.", [], 20, 4),
        ]
    )
    result = agent.run("What is 19 times 21?")
    assert result.answer == "19 × 21 = 399."
    assert result.tools_used == ["calculator"]
    assert result.steps == 2 and result.stopped == "answered"
    assert (result.input_tokens, result.output_tokens) == (30, 9)
    # The model saw the tool result on its second call.
    tool_msg = llm.calls[1][-1]
    assert tool_msg["role"] == "tool" and tool_msg["content"] == "399"
    assert [e.kind for e in result.events] == ["thought", "tool_call", "tool_result", "answer"]


def test_errors_are_returned_to_the_model():
    agent, llm = make_agent(
        [
            LLMResponse(None, [ToolCall("1", "flaky", {"x": -1})]),
            LLMResponse(None, [ToolCall("2", "no_such_tool", {})]),
            LLMResponse(None, [ToolCall("3", "calculator", {"_invalid_json": "{bad"})]),
            LLMResponse(None, [ToolCall("4", "flaky", {"x": 2})]),
            LLMResponse("Recovered.", []),
        ]
    )
    result = agent.run("try things")
    errors = [e for e in result.events if e.kind == "tool_result" and e.error]
    assert len(errors) == 3
    assert "negative input" in errors[0].content
    assert "Unknown tool" in errors[1].content
    assert "valid JSON" in errors[2].content
    assert result.answer == "Recovered."
    assert llm.calls[1][-1]["is_error"] is True


def test_parallel_tool_calls():
    agent, llm = make_agent(
        [
            LLMResponse(None, [ToolCall("a", "calculator", {"expression": "1+1"}), ToolCall("b", "calculator", {"expression": "2+2"})]),
            LLMResponse("2 and 4", []),
        ]
    )
    agent.run("two sums")
    assert [m["content"] for m in llm.calls[1][-2:]] == ["2", "4"]


def test_long_output_is_truncated():
    agent, llm = make_agent(
        [LLMResponse(None, [ToolCall("1", "big", {})]), LLMResponse("done", [])], max_tool_output=100
    )
    agent.run("get big")
    content = llm.calls[1][-1]["content"]
    assert content.startswith("y" * 100) and "truncated 9900 characters" in content


def test_step_limit_forces_final_answer():
    loop = [LLMResponse(None, [ToolCall(str(i), "flaky", {"x": i})]) for i in range(3)]
    agent, llm = make_agent(loop + [LLMResponse("Partial answer.", [])], max_steps=3)
    result = agent.run("never ends")
    assert result.stopped == "max_steps"
    assert result.answer == "Partial answer."
    assert "used all your steps" in llm.calls[-1][-1]["content"]


def test_events_stream_and_trace_saves(tmp_path):
    seen = []
    agent, _ = make_agent([LLMResponse("Hello.", [])], on_event=seen.append)
    result = agent.run("hi")
    assert [e.kind for e in seen] == ["answer"]
    result.save(tmp_path / "trace.json")
    assert json.loads((tmp_path / "trace.json").read_text())["answer"] == "Hello."


def test_empty_task():
    agent, _ = make_agent([])
    with pytest.raises(ValueError):
        agent.run("  ")
