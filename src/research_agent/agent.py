"""The agent loop.

    task -> model -> tool calls? -- yes --> run tools -> results back to model -> ...
                                 \\- no ---> final answer

Guard rails:
- ``max_steps`` caps model calls. When it is reached, the model is asked once more,
  without tools, to answer from what it has gathered.
- Tool errors are returned to the model as error results instead of crashing the run,
  so it can correct its arguments or try another tool.
- Long tool outputs are truncated before they reach the model.
- Every event is recorded in a trace that can be printed or saved as JSON.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

from .llm import LLM, ToolCall
from .tools import ToolError, ToolRegistry

SYSTEM_PROMPT = """You are a careful research assistant. Today is {today}.

Work in steps: decide what you need to know, use the tools to find it, then answer.
- Prefer the user's notes for questions about their own work; use Wikipedia for general facts.
- Use the calculator for any arithmetic instead of computing in your head.
- If a tool returns an error, read it and try again with corrected input or a different tool.
- Never invent facts or sources. If you could not find something, say so.
- In the final answer, name the sources you used (note file names or Wikipedia URLs).
- If the task asks for a written report, save it with write_report and say where it is."""


@dataclass
class Event:
    kind: str  # "thought" | "tool_call" | "tool_result" | "answer" | "limit"
    content: str
    tool: str | None = None
    arguments: dict | None = None
    error: bool = False
    seconds: float = 0.0


@dataclass
class AgentResult:
    task: str
    answer: str
    events: list[Event] = field(default_factory=list)
    steps: int = 0
    stopped: str = "answered"  # or "max_steps"
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def tools_used(self) -> list[str]:
        return [e.tool for e in self.events if e.kind == "tool_call" and e.tool]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: ToolRegistry,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = 10,
        max_tool_output: int = 4000,
        on_event: Callable[[Event], None] | None = None,
    ):
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt.format(today=date.today().isoformat())
        self.max_steps = max_steps
        self.max_tool_output = max_tool_output
        self.on_event = on_event

    def _emit(self, result: AgentResult, event: Event) -> None:
        result.events.append(event)
        if self.on_event:
            self.on_event(event)

    def _run_tool(self, call: ToolCall) -> tuple[str, bool]:
        try:
            if "_invalid_json" in call.arguments:
                raise ToolError("Arguments were not valid JSON. Send a JSON object.")
            output = self.tools.get(call.name).run(call.arguments)
            error = False
        except ToolError as exc:
            output, error = f"Error: {exc}", True
        except Exception as exc:  # tool bugs or network failures shouldn't kill the run
            output, error = f"Error: {type(exc).__name__}: {exc}", True
        if len(output) > self.max_tool_output:
            output = output[: self.max_tool_output] + f"\n... [truncated {len(output) - self.max_tool_output} characters]"
        return output, error

    def run(self, task: str) -> AgentResult:
        task = task.strip()
        if not task:
            raise ValueError("task must not be empty")
        result = AgentResult(task=task, answer="")
        messages: list[dict] = [{"role": "user", "content": task}]
        specs = self.tools.specs()

        while result.steps < self.max_steps:
            result.steps += 1
            response = self.llm.complete(self.system_prompt, messages, specs)
            result.input_tokens += response.input_tokens
            result.output_tokens += response.output_tokens

            if not response.tool_calls:
                result.answer = (response.text or "").strip()
                self._emit(result, Event("answer", result.answer))
                return result

            if response.text:
                self._emit(result, Event("thought", response.text.strip()))
            messages.append({"role": "assistant", "content": response.text, "tool_calls": response.tool_calls})
            for call in response.tool_calls:
                self._emit(result, Event("tool_call", "", tool=call.name, arguments=call.arguments))
                started = time.perf_counter()
                output, error = self._run_tool(call)
                elapsed = round(time.perf_counter() - started, 3)
                self._emit(result, Event("tool_result", output, tool=call.name, error=error, seconds=elapsed))
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": output, "is_error": error}
                )

        # Out of steps: one last call without tools so the model must answer.
        result.stopped = "max_steps"
        self._emit(result, Event("limit", f"Reached {self.max_steps} steps; asking for a final answer."))
        messages.append(
            {
                "role": "user",
                "content": "You have used all your steps. Answer now with what you found, and say what is still missing.",
            }
        )
        response = self.llm.complete(self.system_prompt, messages, [])
        result.input_tokens += response.input_tokens
        result.output_tokens += response.output_tokens
        result.answer = (response.text or "").strip()
        self._emit(result, Event("answer", result.answer))
        return result
