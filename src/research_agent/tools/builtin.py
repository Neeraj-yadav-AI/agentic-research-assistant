"""Built-in tools: calculator, local notes search, Wikipedia and report writing.

Tools that need configuration (a folder, an HTTP client) are built by small factory
functions, so the agent only gets access to what it is given.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections import Counter
from pathlib import Path

import httpx

from .registry import Tool, ToolError, tool

# --------------------------------------------------------------------------- calculator

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    name: getattr(math, name)
    for name in ["sqrt", "log", "log10", "exp", "sin", "cos", "tan", "floor", "ceil"]
} | {"abs": abs, "round": round, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ToolError("Exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ToolError(f"Unsupported expression: {ast.dump(node)[:60]}")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly instead of doing maths in your head.

    Args:
        expression: For example "(1250 * 1.19) / 12" or "sqrt(2) * pi". Supports + - * / // % **,
            sqrt, log, log10, exp, sin, cos, tan, floor, ceil, abs, round, min, max, pi and e.
    """
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval(tree)
    except ToolError:
        raise
    except ZeroDivisionError:
        raise ToolError("Division by zero")
    except (SyntaxError, TypeError, ValueError) as exc:
        raise ToolError(f"Could not evaluate {expression!r}: {exc}")
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return str(round(value, 10) if isinstance(value, float) else value)


# --------------------------------------------------------------------------- local notes

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class NotesIndex:
    """BM25 keyword search over the paragraphs of .md and .txt files in a folder."""

    def __init__(self, folder: str | Path, k1: float = 1.5, b: float = 0.75):
        self.folder = Path(folder).resolve()
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Notes folder not found: {folder}")
        self.k1, self.b = k1, b
        self.passages: list[tuple[str, str]] = []  # (file, paragraph)
        for path in sorted(self.folder.rglob("*")):
            if path.suffix.lower() in {".md", ".txt"} and path.is_file():
                rel = str(path.relative_to(self.folder))
                for para in re.split(r"\n\s*\n", path.read_text(encoding="utf-8", errors="replace")):
                    if para.strip():
                        self.passages.append((rel, para.strip()))
        self._docs = [Counter(_tokens(p)) for _, p in self.passages]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lengths) / len(self._lengths) if self._lengths else 0
        df = Counter(term for d in self._docs for term in d)
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, limit: int = 3) -> list[dict]:
        terms = _tokens(query)
        scores = []
        for i, doc in enumerate(self._docs):
            score = 0.0
            for t in terms:
                if t in doc:
                    tf = doc[t]
                    norm = self.k1 * (1 - self.b + self.b * self._lengths[i] / self._avg)
                    score += self._idf[t] * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scores.append((score, i))
        scores.sort(reverse=True)
        return [
            {"file": self.passages[i][0], "score": round(s, 3), "text": self.passages[i][1]}
            for s, i in scores[:limit]
        ]

    def read(self, file: str) -> str:
        path = (self.folder / file).resolve()
        if self.folder not in path.parents or not path.is_file():
            raise ToolError(f"No note named {file!r}")
        return path.read_text(encoding="utf-8", errors="replace")


def make_notes_tools(folder: str | Path) -> list[Tool]:
    index = NotesIndex(folder)

    @tool
    def search_notes(query: str, limit: int = 3) -> list:
        """Search the user's local notes and return the best-matching paragraphs with their file names.

        Args:
            query: Keywords to search for.
            limit: Maximum number of paragraphs to return (1-10).
        """
        return index.search(query, max(1, min(limit, 10))) or "No matching notes."

    @tool
    def read_note(file: str) -> str:
        """Read a whole note file returned by search_notes.

        Args:
            file: The file name exactly as search_notes returned it.
        """
        return index.read(file)

    return [search_notes, read_note]


# --------------------------------------------------------------------------- wikipedia

_USER_AGENT = "research-agent/0.1 (https://github.com/Neeraj-yadav-AI/agentic-research-assistant)"


def make_wikipedia_tools(client: httpx.Client | None = None, lang: str = "en") -> list[Tool]:
    client = client or httpx.Client(timeout=20, headers={"User-Agent": _USER_AGENT})
    base = f"https://{lang}.wikipedia.org"

    @tool
    def wikipedia_search(query: str, limit: int = 5) -> list:
        """Search Wikipedia and return matching article titles with short snippets.

        Args:
            query: What to search for.
            limit: Maximum number of results (1-10).
        """
        response = client.get(
            f"{base}/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max(1, min(limit, 10)),
                "format": "json",
            },
        )
        response.raise_for_status()
        hits = response.json().get("query", {}).get("search", [])
        return [
            {"title": h["title"], "snippet": re.sub(r"<[^>]+>", "", h.get("snippet", ""))}
            for h in hits
        ] or "No results."

    @tool
    def wikipedia_summary(title: str) -> str:
        """Get the introduction of a Wikipedia article by its exact title.

        Args:
            title: Article title, as returned by wikipedia_search.
        """
        response = client.get(f"{base}/api/rest_v1/page/summary/{title.replace(' ', '_')}")
        if response.status_code == 404:
            raise ToolError(f"No Wikipedia article titled {title!r}. Use wikipedia_search first.")
        response.raise_for_status()
        data = response.json()
        url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
        return f"{data.get('title', title)}\n{data.get('extract', '').strip()}\nSource: {url}"

    return [wikipedia_search, wikipedia_summary]


# --------------------------------------------------------------------------- report writing


def make_report_tool(output_dir: str | Path) -> Tool:
    output = Path(output_dir).resolve()

    @tool
    def write_report(filename: str, content: str) -> str:
        """Save a Markdown report for the user. Use it when the task asks for a written result.

        Args:
            filename: A simple file name such as "solar-vs-wind.md" (no folders).
            content: The full Markdown text of the report.
        """
        if not re.fullmatch(r"[\w\-. ]{1,80}\.md", filename) or filename.startswith("."):
            raise ToolError("filename must be a plain name ending in .md, without folders")
        output.mkdir(parents=True, exist_ok=True)
        path = output / filename
        path.write_text(content, encoding="utf-8")
        return f"Saved {len(content)} characters to {path}"

    return write_report
