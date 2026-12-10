import json

import httpx
import pytest

from research_agent.tools import ToolError
from research_agent.tools.builtin import (
    calculator,
    make_notes_tools,
    make_report_tool,
    make_wikipedia_tools,
)


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 + 3 * 4", "14"),
        ("(1250 * 1.19) / 12", "123.9583333333"),
        ("sqrt(16) + 2 ** 3", "12"),
        ("round(pi, 2)", "3.14"),
        ("-5 % 3", "1"),
    ],
)
def test_calculator(expression, expected):
    assert calculator.run({"expression": expression}) == expected


@pytest.mark.parametrize(
    "expression", ["__import__('os').system('ls')", "open('x')", "2 ** 100000", "1/0", "2 +"]
)
def test_calculator_rejects_unsafe_or_invalid(expression):
    with pytest.raises(ToolError):
        calculator.run({"expression": expression})


@pytest.fixture
def notes(tmp_path):
    (tmp_path / "solar.md").write_text(
        "# Solar\n\nSolar panels in Germany produce about 950 kWh per kWp each year.\n\n"
        "Panels lose roughly 0.5% efficiency per year."
    )
    (tmp_path / "wind.md").write_text("# Wind\n\nOnshore wind turbines run at a capacity factor near 20% in Germany.")
    return tmp_path


def test_search_notes_ranks_relevant_paragraph(notes):
    search, read = make_notes_tools(notes)
    results = json.loads(search.run({"query": "solar kWh per year"}))
    assert results[0]["file"] == "solar.md"
    assert "950 kWh" in results[0]["text"]
    assert "capacity factor" in read.run({"file": "wind.md"})


def test_read_note_cannot_escape_folder(notes):
    _, read = make_notes_tools(notes)
    with pytest.raises(ToolError):
        read.run({"file": "../../etc/passwd"})


def test_search_notes_no_match(notes):
    search, _ = make_notes_tools(notes)
    assert search.run({"query": "volcano"}) == "No matching notes."


def _wiki_client():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/w/api.php":
            assert request.url.params["srsearch"] == "Ada Lovelace"
            return httpx.Response(
                200,
                json={"query": {"search": [{"title": "Ada Lovelace", "snippet": "English <span>mathematician</span>"}]}},
            )
        if request.url.path == "/api/rest_v1/page/summary/Ada_Lovelace":
            return httpx.Response(
                200,
                json={
                    "title": "Ada Lovelace",
                    "extract": "Ada Lovelace was an English mathematician.",
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Ada_Lovelace"}},
                },
            )
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_wikipedia_tools():
    search, summary = make_wikipedia_tools(_wiki_client())
    hits = json.loads(search.run({"query": "Ada Lovelace"}))
    assert hits == [{"title": "Ada Lovelace", "snippet": "English mathematician"}]
    text = summary.run({"title": "Ada Lovelace"})
    assert "English mathematician" in text and "wiki/Ada_Lovelace" in text
    with pytest.raises(ToolError, match="wikipedia_search"):
        summary.run({"title": "Nonexistent page"})


def test_write_report(tmp_path):
    write = make_report_tool(tmp_path / "reports")
    assert "Saved" in write.run({"filename": "summary.md", "content": "# Hi"})
    assert (tmp_path / "reports" / "summary.md").read_text() == "# Hi"
    for bad in ["../evil.md", "notes.txt", ".hidden.md", "a/b.md"]:
        with pytest.raises(ToolError):
            write.run({"filename": bad, "content": "x"})
