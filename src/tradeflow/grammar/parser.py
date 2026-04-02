"""Public parse API for tradeflow — wraps the textX grammar into typed StrategyFile results."""

from __future__ import annotations

from pathlib import Path

from textx.exceptions import TextXSyntaxError

from tradeflow.errors import ParseError
from tradeflow.grammar import parse_file as _parse_file_raw
from tradeflow.grammar import parse_strategy as _parse_string_raw
from tradeflow.model.ast import StrategyFile, transform


def parse_string(text: str) -> StrategyFile:
    """Parse a strategy DSL string and return a typed StrategyFile AST."""
    try:
        raw = _parse_string_raw(text)
    except TextXSyntaxError as exc:
        raise ParseError(str(exc.message), line=exc.line, col=exc.col) from exc
    return transform(raw)


def parse_file(path: str | Path) -> StrategyFile:
    """Parse a .onyx strategy file and return a typed StrategyFile AST."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_string(text)
