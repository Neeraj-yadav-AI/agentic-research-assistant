"""An offline walkthrough of the agent loop.

The model's decisions are scripted, but every tool really runs against the example
notes, so you can see the loop, the tool results and the trace without an API key.
Run it with ``research-agent --demo``.
"""

from __future__ import annotations

from .llm import LLMResponse, ScriptedLLM, ToolCall

DEMO_TASK = "Using my notes, what is the payback period of the planned solar installation?"


def demo_llm() -> ScriptedLLM:
    return ScriptedLLM(
        [
            LLMResponse(
                "I'll look up the quote and the electricity figures in the notes.",
                [
                    ToolCall("1", "search_notes", {"query": "solar quote total price yield kWp"}),
                    ToolCall("2", "search_notes", {"query": "electricity tariff feed-in self consumption"}),
                ],
            ),
            LLMResponse(
                "8 kWp × 1,000 kWh = 8,000 kWh per year. 30% is used at home at 0.34 EUR, "
                "70% is exported at 0.08 EUR. I'll calculate the yearly savings.",
                [ToolCall("3", "calculator", {"expression": "8 * 1000 * (0.30 * 0.34 + 0.70 * 0.08)"})],
            ),
            LLMResponse(
                "Yearly benefit is 1,264 EUR. Now the payback period for the 11,200 EUR system.",
                [ToolCall("4", "calculator", {"expression": "11200 / 1264"})],
            ),
            LLMResponse(
                "**Payback period: about 8.9 years.**\n\n"
                "- System: 8 kWp for 11,200 EUR, about 8,000 kWh per year (solar-quote.md)\n"
                "- Self-used 30% saves 0.34 EUR/kWh: 816 EUR per year (electricity.md)\n"
                "- Exported 70% earns 0.08 EUR/kWh: 448 EUR per year (electricity.md)\n"
                "- Total benefit 1,264 EUR per year → 11,200 / 1,264 ≈ 8.9 years\n\n"
                "Not included: panel degradation over time and any battery, which your open "
                "questions mention but the notes don't give figures for.",
                [],
            ),
        ]
    )
