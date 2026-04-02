"""Grammar loader and parser for the Onyx Strategy DSL.

Provides functions to load the textX metamodel and parse .onyx strategy files.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from textx import TextXSemanticError, metamodel_from_file

_GRAMMAR_PATH = os.path.join(os.path.dirname(__file__), "strategy.tx")

# Valid timeframe suffixes for documentation / external validation
VALID_TIMEFRAMES = frozenset(
    {
        "1m",
        "5m",
        "15m",
        "30m",
        "1h",
        "2h",
        "4h",
        "6h",
        "12h",
        "1d",
        "3d",
        "1w",
    }
)

# Built-in price field names that don't need indicator definitions
PRICE_FIELDS = frozenset({"open", "high", "low", "close", "volume"})

# Known indicator types for validation
KNOWN_INDICATORS = frozenset(
    {
        "EMA",
        "SMA",
        "RSI",
        "MACD",
        "ATR",
        "VWAP",
        "BollingerBands",
        "Stochastic",
        "ADX",
        "OBV",
        "CCI",
        "WilliamsR",
        "Ichimoku",
        "SuperTrend",
        "PSAR",
        "MFI",
        "ROC",
        "TRIX",
        "KeltnerChannel",
    }
)


def _validate_strategy(strategy: Any) -> None:
    """Validate semantic constraints on a parsed Strategy."""
    if strategy.params:
        names: list[str] = [p.name for p in strategy.params.params]
        seen: set[str] = set()
        for name in names:
            if name in seen:
                raise TextXSemanticError(
                    f"Duplicate parameter name: '{name}'",
                )
            seen.add(name)

    if strategy.indicators:
        ind_names: list[str] = [i.name for i in strategy.indicators.indicators]
        seen_ind: set[str] = set()
        for name in ind_names:
            if name in seen_ind:
                raise TextXSemanticError(
                    f"Duplicate indicator name: '{name}'",
                )
            seen_ind.add(name)


def _validate_strategy_file(strategy_file: Any) -> None:
    """Validate the top-level StrategyFile."""
    names: list[str] = [s.name for s in strategy_file.strategies]
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise TextXSemanticError(
                f"Duplicate strategy name: '{name}'",
            )
        seen.add(name)


@lru_cache(maxsize=1)
def get_metamodel() -> Any:
    """Load and return the textX metamodel for the Onyx Strategy DSL.

    The metamodel is cached after first load. Semantic validators are
    registered for Strategy and StrategyFile rules.

    Returns:
        The textX metamodel object.
    """
    mm = metamodel_from_file(_GRAMMAR_PATH, autokwd=True, debug=False)
    mm.register_obj_processors(
        {
            "Strategy": _validate_strategy,
            "StrategyFile": _validate_strategy_file,
        }
    )
    return mm


def parse_strategy(text: str) -> Any:
    """Parse an Onyx strategy from a string.

    Args:
        text: The strategy DSL source text.

    Returns:
        The parsed textX model (StrategyFile root).

    Raises:
        textx.TextXSyntaxError: On grammar/syntax errors.
        textx.TextXSemanticError: On semantic validation failures.
    """
    mm = get_metamodel()
    return mm.model_from_str(text)


def parse_file(path: str) -> Any:
    """Parse an Onyx strategy from a file path.

    Args:
        path: Path to a .onyx strategy file.

    Returns:
        The parsed textX model (StrategyFile root).

    Raises:
        FileNotFoundError: If the file does not exist.
        textx.TextXSyntaxError: On grammar/syntax errors.
        textx.TextXSemanticError: On semantic validation failures.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Strategy file not found: {path}")
    mm = get_metamodel()
    return mm.model_from_file(path)
