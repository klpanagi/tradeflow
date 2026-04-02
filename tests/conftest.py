"""Shared fixtures for onyx-strategy tests."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from tradeflow.grammar import get_metamodel, parse_strategy
from tradeflow.indicators.registry import get_default_registry
from tradeflow.model.ast import StrategyFile, transform


# ---------------------------------------------------------------------------
# Session-scoped: clear the metamodel cache once per test session
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _clear_metamodel_cache() -> None:
    """Ensure the textX metamodel cache is clean at session start."""
    get_metamodel.cache_clear()


# ---------------------------------------------------------------------------
# Indicator registry
# ---------------------------------------------------------------------------


@pytest.fixture()
def registry():
    """Return the default indicator registry."""
    return get_default_registry()


# ---------------------------------------------------------------------------
# Example .onyx file paths
# ---------------------------------------------------------------------------

_EXAMPLES_DIR = os.path.join(
    os.path.dirname(__file__),
    os.pardir,
    "examples",
)


@pytest.fixture()
def examples_dir() -> str:
    """Return the absolute path to the examples/ directory."""
    return os.path.abspath(_EXAMPLES_DIR)


@pytest.fixture()
def momentum_path(examples_dir: str) -> str:
    return os.path.join(examples_dir, "momentum.onyx")


@pytest.fixture()
def mean_reversion_path(examples_dir: str) -> str:
    return os.path.join(examples_dir, "mean_reversion.onyx")


@pytest.fixture()
def breakout_path(examples_dir: str) -> str:
    return os.path.join(examples_dir, "breakout.onyx")


# ---------------------------------------------------------------------------
# Reusable strategy strings
# ---------------------------------------------------------------------------


SIMPLE_STRATEGY = """\
strategy "Simple" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        fast = EMA(period: 10)
        slow = EMA(period: 30)
    }

    entry long when {
        fast crosses_above slow
    }

    exit long when {
        fast crosses_below slow
    }
}
"""

FULL_STRATEGY = """\
strategy "Full" {
    coin: "ETH"
    timeframe: 15m

    params {
        fast_period = 12
        slow_period = 26
        rsi_period = 14
        rsi_ob = 70
        rsi_os = 30
        risk_pct = 2%
    }

    indicators {
        fast_ema = EMA(period: fast_period)
        slow_ema = EMA(period: slow_period)
        rsi      = RSI(period: rsi_period)
        bb       = BollingerBands(period: 20, std_dev: 2.0)
        atr      = ATR(period: 14)
    }

    entry long when {
        close < bb.lower and rsi < rsi_os
    }

    entry short when {
        close > bb.upper and rsi > rsi_ob
    }

    exit long when {
        close > bb.middle or rsi > 60
    }

    exit short when {
        close < bb.middle or rsi < 40
    }

    risk {
        stop_loss: atr * 1.5
        take_profit: atr * 3.0
        max_position: 10
        max_drawdown: 15
    }
}
"""


@pytest.fixture()
def simple_strategy_text() -> str:
    return SIMPLE_STRATEGY


@pytest.fixture()
def full_strategy_text() -> str:
    return FULL_STRATEGY


# ---------------------------------------------------------------------------
# Parsed + transformed AST helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def simple_ast() -> StrategyFile:
    """Parse and transform the simple strategy into a Pydantic AST."""
    textx_model = parse_strategy(SIMPLE_STRATEGY)
    return transform(textx_model)


@pytest.fixture()
def full_ast() -> StrategyFile:
    """Parse and transform the full strategy into a Pydantic AST."""
    textx_model = parse_strategy(FULL_STRATEGY)
    return transform(textx_model)


# ---------------------------------------------------------------------------
# Synthetic OHLCV DataFrame
# ---------------------------------------------------------------------------


@pytest.fixture()
def ohlcv_df() -> pd.DataFrame:
    """Generate a synthetic OHLCV DataFrame with 200 bars.

    Creates a trending price series with noise, suitable for testing
    indicator computation and strategy execution.

    Uses a DatetimeIndex. The ``ta`` library requires that the index
    supports integer-based slicing, so we use ``pd.DatetimeIndex``
    with ``freq`` set so that ``iloc``-style access works correctly.
    """
    np.random.seed(42)
    n_bars = 200
    start_price = 100.0
    start_time = datetime(2025, 1, 1)

    # Generate trending close prices with random walk
    returns = np.random.normal(0.001, 0.02, n_bars)
    close = start_price * np.cumprod(1 + returns)

    # Generate OHLCV from close
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n_bars)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n_bars)))
    open_ = np.roll(close, 1)
    open_[0] = start_price
    volume = np.random.uniform(1000, 10000, n_bars)

    # Use a RangeIndex (integer-based) because the ``ta`` library's ATR
    # implementation uses integer-based slicing (``series[0 : window]``)
    # which fails with ``pd.DatetimeIndex``.  The interpreter's
    # ``_index_to_datetime`` converts any index value via
    # ``pd.Timestamp()`` which works with integers too.
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
    )
