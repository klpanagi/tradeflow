"""tradeflow: Declarative trading strategy DSL with CCXT live trading and modular backends.

Parse, validate, backtest, and optimize trading strategies
defined in the .onyx DSL format. Supports live trading via CCXT.
"""

from __future__ import annotations

from tradeflow.errors import InterpreterError, ParseError, ValidationError
from tradeflow.grammar.parser import parse_file, parse_string
from tradeflow.interpreter.engine import StrategyInterpreter
from tradeflow.interpreter.simulator import BacktestMetrics, BacktestResult
from tradeflow.model.ast import StrategyDef, StrategyFile
from tradeflow.validation.semantic import validate_strategy as validate

__version__ = "0.1.0"

__all__ = [
    "parse_file",
    "parse_string",
    "StrategyDef",
    "StrategyFile",
    "StrategyInterpreter",
    "BacktestResult",
    "BacktestMetrics",
    "validate",
    "ParseError",
    "ValidationError",
    "InterpreterError",
    "__version__",
]
