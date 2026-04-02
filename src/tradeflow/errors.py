"""DSL-specific error types for tradeflow."""

from __future__ import annotations


class TradeflowError(Exception):
    """Base error for all tradeflow errors."""


# Backward-compatible alias
OnyxStrategyError = TradeflowError


class ParseError(TradeflowError):
    """Raised when a .onyx file cannot be parsed."""

    def __init__(self, message: str, line: int | None = None, col: int | None = None) -> None:
        self.line = line
        self.col = col
        location = ""
        if line is not None:
            location = f" at line {line}"
            if col is not None:
                location += f", column {col}"
        super().__init__(f"Parse error{location}: {message}")


class ValidationError(TradeflowError):
    """Raised when a parsed strategy fails semantic validation."""

    def __init__(self, message: str, node: str | None = None) -> None:
        self.node = node
        prefix = f"[{node}] " if node else ""
        super().__init__(f"Validation error: {prefix}{message}")


class UndefinedReferenceError(ValidationError):
    """Raised when a name references an undefined variable or indicator."""

    def __init__(self, name: str, context: str | None = None) -> None:
        self.name = name
        ctx = f" in {context}" if context else ""
        super().__init__(f"Undefined reference '{name}'{ctx}", node=name)


class InvalidParameterError(ValidationError):
    """Raised when an indicator parameter has an invalid value."""

    def __init__(self, indicator: str, param: str, value: object, reason: str) -> None:
        self.indicator = indicator
        self.param = param
        self.value = value
        super().__init__(
            f"Invalid parameter '{param}' for {indicator}: {value} ({reason})",
            node=indicator,
        )


class CompilationError(TradeflowError):
    """Raised when strategy compilation fails."""


class InterpreterError(TradeflowError):
    """Raised during strategy interpretation/execution."""
