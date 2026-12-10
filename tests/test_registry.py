from typing import Literal

import pytest

from research_agent.tools import ToolError, ToolRegistry, tool


@tool
def search(query: str, limit: int = 3, mode: Literal["fast", "deep"] = "fast") -> list:
    """Search for something.

    Args:
        query: What to look for.
            Can span two lines.
        limit: How many results.
        mode: Search mode.
    """
    return [query] * limit


def test_schema_from_signature_and_docstring():
    assert search.name == "search"
    assert search.description == "Search for something."
    props = search.parameters["properties"]
    assert props["query"] == {"type": "string", "description": "What to look for. Can span two lines."}
    assert props["limit"] == {"type": "integer", "description": "How many results.", "default": 3}
    assert props["mode"]["enum"] == ["fast", "deep"]
    assert search.parameters["required"] == ["query"]


def test_run_returns_text():
    assert search.run({"query": "x", "limit": 2}) == '["x", "x"]'


def test_run_validates_arguments():
    with pytest.raises(ToolError, match="Missing"):
        search.run({})
    with pytest.raises(ToolError, match="Unknown argument"):
        search.run({"query": "x", "colour": "red"})


def test_registry():
    registry = ToolRegistry([search])
    assert "search" in registry and len(registry) == 1
    assert registry.specs()[0]["name"] == "search"
    with pytest.raises(ToolError, match="Unknown tool"):
        registry.get("nope")
    with pytest.raises(ValueError):
        registry.register(search)


def test_tool_requires_docstring_and_hints():
    with pytest.raises(ValueError):

        @tool
        def undocumented(x: int) -> int:
            return x

    with pytest.raises(TypeError):

        @tool
        def untyped(x):
            """Doc."""
            return x


def test_custom_name():
    @tool(name="lookup")
    def f(term: str) -> str:
        """Look a term up."""
        return term

    assert f.name == "lookup"
