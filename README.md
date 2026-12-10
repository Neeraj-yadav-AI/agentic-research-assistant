# Agentic Research Assistant

[![tests](https://github.com/Neeraj-yadav-AI/agentic-research-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Neeraj-yadav-AI/agentic-research-assistant/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A tool-using AI agent built **from first principles**, with no agent framework: a tool registry, an agent loop with guard rails, native tool calling for **OpenAI** and **Anthropic**, and a full trace of every step.

The agent researches a question by searching your local notes and Wikipedia, does arithmetic with a calculator instead of guessing, and can save a Markdown report.

```text
$ research-agent --demo
Task: Using my notes, what is the payback period of the planned solar installation?

💭 I'll look up the quote and the electricity figures in the notes.
🔧 search_notes({"query": "solar quote total price yield kWp"})
   ↳ [{"file": "solar-quote.md", "text": "Total price including installation: 11,200 EUR ..."}]
🔧 search_notes({"query": "electricity tariff feed-in self consumption"})
   ↳ [{"file": "electricity.md", "text": "Feed-in tariff for exported power: 0.08 EUR per kWh ..."}]
💭 8 kWp × 1,000 kWh = 8,000 kWh per year. 30% is used at home at 0.34 EUR ...
🔧 calculator({"expression": "8 * 1000 * (0.30 * 0.34 + 0.70 * 0.08)"})
   ↳ 1264
🔧 calculator({"expression": "11200 / 1264"})
   ↳ 8.8607594937
────────────────────────────────────────────────────────────
**Payback period: about 8.9 years.**
- System: 8 kWp for 11,200 EUR, about 8,000 kWh per year (solar-quote.md)
- Total benefit 1,264 EUR per year → 11,200 / 1,264 ≈ 8.9 years
Not included: panel degradation and any battery ...
────────────────────────────────────────────────────────────
4 model calls · 4 tool calls · trace: traces/20261210-091500.json
```

> `--demo` runs offline: the model's decisions are scripted, but the tools really run against the notes in `examples/notes`. With an API key, a real model makes the decisions.

## How it works

```mermaid
flowchart TD
    T[Task] --> M[LLM call<br/>with tool schemas]
    M -->|tool calls| X[Run tools<br/>validate args, catch errors,<br/>truncate output]
    X -->|results, incl. errors| M
    M -->|no tool calls| A[Final answer + sources]
    M -->|max steps reached| F[One last call without tools<br/>answer with what was found]
    X -.-> TR[(Trace JSON)]
    A -.-> TR
```

| Part | File | What it does |
|---|---|---|
| Tool registry | `tools/registry.py` | `@tool` turns a typed, documented Python function into a tool. The JSON schema the model sees is **generated from the signature and docstring**, so code and description can't drift apart. Arguments are validated before the function runs. |
| Tools | `tools/builtin.py` | `calculator` (AST-based, no `eval`), `search_notes` / `read_note` (BM25 over a folder), `wikipedia_search` / `wikipedia_summary`, `write_report`. File tools are confined to their folder. |
| Providers | `llm.py` | One neutral message format, translated to OpenAI function calling and Anthropic tool use, including parallel tool calls and tool errors. |
| Agent loop | `agent.py` | Calls the model, runs the requested tools, feeds results back, and repeats until the model answers. |
| CLI | `cli.py` | Streams each step live and saves the trace. |

### Guard rails

- **Step limit.** After `--max-steps` model calls, the agent makes one final call *without* tools, so the model has to answer with what it has and say what is missing.
- **Errors are information.** Unknown tools, invalid JSON arguments, missing parameters and exceptions inside tools go back to the model as error results, so it can correct itself instead of the run crashing.
- **Bounded context.** Long tool outputs are truncated before they reach the model.
- **Sandboxed side effects.** `read_note` can't leave the notes folder; `write_report` only writes plain `.md` names into the reports folder.
- **Observability.** Every thought, tool call, result (with timing and error flag), token usage and the final answer is saved as a JSON trace.

## Quick start

```bash
git clone https://github.com/Neeraj-yadav-AI/agentic-research-assistant.git
cd agentic-research-assistant
pip install -e .

research-agent --demo                       # offline walkthrough
```

With a real model:

```bash
export ANTHROPIC_API_KEY=...                # or OPENAI_API_KEY with --provider openai
research-agent "When was the Technical University of Munich founded, and how many years ago was that?"
research-agent "Using my notes, is a battery worth it? Save a short report." --notes examples/notes
```

| Option | Default | |
|---|---|---|
| `--provider` | `anthropic` | `anthropic` or `openai` (`AGENT_MODEL` picks the model) |
| `--notes DIR` | none | let the agent search a folder of `.md` / `.txt` notes |
| `--no-wikipedia` | off | disable the Wikipedia tools |
| `--max-steps` | 10 | model calls before forcing an answer |
| `--trace FILE` | `traces/<time>.json` | where to save the trace |
| `--quiet` | off | print only the final answer |

## Adding your own tool

```python
from research_agent.tools import tool

@tool
def exchange_rate(base: str, target: str) -> str:
    """Get today's exchange rate between two currencies.

    Args:
        base: ISO code of the currency to convert from, e.g. "EUR".
        target: ISO code of the currency to convert to, e.g. "INR".
    """
    ...
```

Register it with `ToolRegistry.register(exchange_rate)`. The schema, validation, error handling and tracing come for free.

## Tests

```bash
pip install -e ".[dev]"
pytest          # 38 tests, no network or API key needed
```

The tests cover schema generation, every built-in tool (including attempts to escape the sandbox or run code through the calculator), message conversion for both providers against mocked HTTP, and the agent loop's behaviour with a scripted model: recovery from errors, parallel calls, truncation and the step limit.

## Roadmap

- Streaming responses
- A web search tool and page fetching with readability extraction
- Memory across runs
- An evaluation set of research tasks scored on correctness and tool efficiency

## License

MIT
