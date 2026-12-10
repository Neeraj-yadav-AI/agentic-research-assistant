"""Turn plain Python functions into tools an LLM can call.

    @tool
    def add(a: int, b: int) -> int:
        '''Add two numbers.

        Args:
            a: The first number.
            b: The second number.
        '''
        return a + b

The JSON schema the model sees is generated from the signature and docstring, so a
tool's code and its description can't drift apart.
"""

from __future__ import annotations

import inspect
import json
import re
import types
import typing
from dataclasses import dataclass
from typing import Any, Callable, Literal, get_args, get_origin

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


class ToolError(Exception):
    """Raised by a tool for errors the model should see and can recover from."""


def _schema_for(annotation: Any) -> dict:
    origin = get_origin(annotation)
    if origin is Literal:
        values = list(get_args(annotation))
        return {"type": _JSON_TYPES[type(values[0])], "enum": values}
    if origin in (list, typing.List):
        (item,) = get_args(annotation) or (str,)
        return {"type": "array", "items": _schema_for(item)}
    if origin in (typing.Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _schema_for(args[0])
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    raise TypeError(f"Unsupported parameter type for a tool: {annotation!r}")


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Return (description, {param: description}) from a Google-style docstring."""
    doc = inspect.cleandoc(doc or "")
    parts = re.split(r"\n\s*Args:\s*\n", doc, maxsplit=1)
    description = " ".join(parts[0].split())
    params: dict[str, str] = {}
    if len(parts) == 2:
        current = None
        for line in parts[1].splitlines():
            if re.match(r"^\s*(Returns|Raises):", line):
                break
            match = re.match(r"^\s*(\w+)\s*(?:\([^)]*\))?:\s*(.*)$", line)
            if match:
                current = match.group(1)
                params[current] = match.group(2).strip()
            elif current and line.strip():
                params[current] += " " + line.strip()
    return description, params


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., Any]

    def run(self, arguments: dict) -> str:
        """Validate arguments, call the function and return its result as text."""
        props = self.parameters["properties"]
        unknown = set(arguments) - set(props)
        if unknown:
            raise ToolError(f"Unknown argument(s) for {self.name}: {sorted(unknown)}")
        missing = [p for p in self.parameters.get("required", []) if p not in arguments]
        if missing:
            raise ToolError(f"Missing required argument(s) for {self.name}: {missing}")
        result = self.func(**arguments)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)


def tool(func: Callable | None = None, *, name: str | None = None):
    """Decorator that turns a typed, documented function into a Tool."""

    def wrap(f: Callable) -> Tool:
        description, param_docs = _parse_docstring(f.__doc__ or "")
        if not description:
            raise ValueError(f"Tool {f.__name__} needs a docstring")
        hints = typing.get_type_hints(f)
        properties, required = {}, []
        for pname, param in inspect.signature(f).parameters.items():
            if pname not in hints:
                raise TypeError(f"Parameter {pname!r} of {f.__name__} needs a type hint")
            schema = _schema_for(hints[pname])
            if pname in param_docs:
                schema["description"] = param_docs[pname]
            if param.default is inspect.Parameter.empty:
                required.append(pname)
            else:
                schema["default"] = param.default
            properties[pname] = schema
        parameters = {"type": "object", "properties": properties, "required": required}
        return Tool(name or f.__name__, description, parameters, f)

    return wrap(func) if func is not None else wrap


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, t: Tool) -> None:
        if t.name in self._tools:
            raise ValueError(f"Duplicate tool name: {t.name}")
        self._tools[t.name] = t

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolError(f"Unknown tool {name!r}. Available: {sorted(self._tools)}")
        return self._tools[name]

    def specs(self) -> list[dict]:
        """Provider-neutral tool specs: name, description, JSON-schema parameters."""
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self._tools.values()
        ]
