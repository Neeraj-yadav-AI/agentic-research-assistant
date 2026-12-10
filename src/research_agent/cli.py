"""Command-line interface.

    research-agent "What is the population density of Munich?" --provider anthropic
    research-agent "Summarise my notes on X" --notes ~/notes --provider openai
    research-agent --demo        # offline walkthrough, no API key needed
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .agent import Agent, Event
from .tools import ToolRegistry
from .tools.builtin import calculator, make_notes_tools, make_report_tool, make_wikipedia_tools

EXAMPLE_NOTES = Path(__file__).resolve().parents[2] / "examples" / "notes"


def _short(value: str, limit: int = 300) -> str:
    value = " ".join(value.split())
    return value if len(value) <= limit else value[:limit] + " …"


def print_event(event: Event) -> None:
    if event.kind == "thought":
        print(f"\n💭 {event.content}")
    elif event.kind == "tool_call":
        print(f"🔧 {event.tool}({json.dumps(event.arguments, ensure_ascii=False)})")
    elif event.kind == "tool_result":
        mark = "⚠️ " if event.error else "   ↳ "
        print(f"{mark}{_short(event.content)}  [{event.seconds:.2f}s]")
    elif event.kind == "limit":
        print(f"\n⏱  {event.content}")
    elif event.kind == "answer":
        print(f"\n{'─' * 60}\n{event.content}\n{'─' * 60}")


def build_tools(notes: str | None, wikipedia: bool, reports: str) -> ToolRegistry:
    registry = ToolRegistry([calculator, make_report_tool(reports)])
    if notes:
        for t in make_notes_tools(notes):
            registry.register(t)
    if wikipedia:
        for t in make_wikipedia_tools():
            registry.register(t)
    return registry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="research-agent", description="A tool-using research agent.")
    p.add_argument("task", nargs="?", help="what you want researched")
    p.add_argument("--provider", default="anthropic", help="anthropic or openai")
    p.add_argument("--notes", help="folder of .md/.txt notes the agent may search")
    p.add_argument("--no-wikipedia", action="store_true", help="disable Wikipedia tools")
    p.add_argument("--reports", default="reports", help="folder for reports the agent writes")
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--trace", help="save the full trace as JSON (default: traces/<time>.json)")
    p.add_argument("--quiet", action="store_true", help="print only the final answer")
    p.add_argument("--demo", action="store_true", help="offline walkthrough with scripted decisions")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.demo:
            from .demo import DEMO_TASK, demo_llm

            llm, task = demo_llm(), DEMO_TASK
            tools = build_tools(str(EXAMPLE_NOTES), wikipedia=False, reports=args.reports)
            print("Offline demo: the model's decisions are scripted, the tools run for real.\n")
        else:
            if not args.task:
                print("error: give a task, or use --demo", file=sys.stderr)
                return 2
            from .llm import get_llm

            llm, task = get_llm(args.provider), args.task
            tools = build_tools(args.notes, not args.no_wikipedia, args.reports)

        print(f"Task: {task}\nModel: {llm.name} · Tools: {', '.join(t.name for t in tools)}")
        agent = Agent(llm, tools, max_steps=args.max_steps, on_event=None if args.quiet else print_event)
        result = agent.run(task)
        if args.quiet:
            print(result.answer)
        trace = Path(args.trace or f"traces/{datetime.now():%Y%m%d-%H%M%S}.json")
        result.save(trace)
        print(
            f"\n{result.steps} model calls · {len(result.tools_used)} tool calls · "
            f"{result.input_tokens + result.output_tokens} tokens · trace: {trace}"
        )
        return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
