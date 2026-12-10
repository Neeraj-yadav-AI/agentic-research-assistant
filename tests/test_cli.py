import json

from research_agent.cli import main


def test_demo_runs_offline(tmp_path, capsys):
    trace = tmp_path / "trace.json"
    assert main(["--demo", "--trace", str(trace), "--reports", str(tmp_path / "r")]) == 0
    out = capsys.readouterr().out
    assert "8.9 years" in out
    data = json.loads(trace.read_text())
    tool_results = [e["content"] for e in data["events"] if e["kind"] == "tool_result"]
    # The tools really ran: notes were found and the calculator produced the numbers.
    assert "11,200 EUR" in tool_results[0]
    assert tool_results[2] == "1264"


def test_task_required(capsys):
    assert main([]) == 2
    assert "--demo" in capsys.readouterr().err


def test_missing_api_key(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["hello", "--provider", "anthropic", "--no-wikipedia"]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
