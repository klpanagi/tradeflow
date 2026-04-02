"""Tests for the Python compiler (onyx_strategy.compiler.python)."""

from __future__ import annotations

from tradeflow.compiler.python import compile_to_python
from tradeflow.grammar import parse_file, parse_strategy
from tradeflow.model.ast import StrategyFile, transform


def _compile_from_text(text: str) -> str:
    """Parse, transform, and compile a strategy string to Python."""
    textx_model = parse_strategy(text)
    ast = transform(textx_model)
    return compile_to_python(ast.strategies[0])


# ---------------------------------------------------------------------------
# Strategy strings
# ---------------------------------------------------------------------------

SIMPLE_STRATEGY = """\
strategy "Simple" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        ema = EMA(period: 21)
    }

    entry long when {
        close > ema
    }

    exit long when {
        close < ema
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
    }

    indicators {
        fast_ema = EMA(period: fast_period)
        slow_ema = EMA(period: slow_period)
        rsi      = RSI(period: rsi_period)
        bb       = BollingerBands(period: 20, std_dev: 2.0)
        atr      = ATR(period: 14)
    }

    entry long when {
        close < bb.lower and rsi < 30
    }

    entry short when {
        close > bb.upper and rsi > 70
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
    }
}
"""


# ---------------------------------------------------------------------------
# Compilation validity
# ---------------------------------------------------------------------------


class TestCompileValid:
    """Verify compiled output is valid Python."""

    def test_compile_simple_strategy_valid_python(self) -> None:
        """Compiled output should be syntactically valid Python."""
        code = _compile_from_text(SIMPLE_STRATEGY)
        # compile() raises SyntaxError if invalid
        compile(code, "<test_simple>", "exec")

    def test_compile_full_strategy_valid_python(self) -> None:
        """Full strategy with all features compiles to valid Python."""
        code = _compile_from_text(FULL_STRATEGY)
        compile(code, "<test_full>", "exec")


# ---------------------------------------------------------------------------
# Output structure
# ---------------------------------------------------------------------------


class TestCompileStructure:
    """Verify the structure of compiled output."""

    def test_contains_header_comment(self) -> None:
        """Generated code should contain a strategy header comment."""
        code = _compile_from_text(SIMPLE_STRATEGY)
        assert "Auto-generated backtest script" in code
        assert "Simple" in code
        assert "BTC" in code

    def test_contains_params_dict(self) -> None:
        """Generated code should contain a PARAMS dict."""
        code = _compile_from_text(FULL_STRATEGY)
        assert "PARAMS" in code
        assert '"fast_period"' in code
        assert '"slow_period"' in code
        assert '"rsi_period"' in code

    def test_contains_compute_indicators_function(self) -> None:
        """Generated code should contain compute_indicators function."""
        code = _compile_from_text(SIMPLE_STRATEGY)
        assert "def compute_indicators(" in code

    def test_contains_evaluate_entry_long_function(self) -> None:
        """Generated code should contain evaluate_entry_long function."""
        code = _compile_from_text(SIMPLE_STRATEGY)
        assert "def evaluate_entry_long(" in code

    def test_contains_run_backtest_function(self) -> None:
        """Generated code should contain run_backtest function."""
        code = _compile_from_text(SIMPLE_STRATEGY)
        assert "def run_backtest(" in code

    def test_contains_main_block(self) -> None:
        """Generated code should contain __main__ block."""
        code = _compile_from_text(SIMPLE_STRATEGY)
        assert 'if __name__ == "__main__":' in code

    def test_contains_imports(self) -> None:
        """Generated code should contain necessary imports."""
        code = _compile_from_text(SIMPLE_STRATEGY)
        assert "import pandas as pd" in code
        assert "import numpy as np" in code

    def test_contains_resolve_helper(self) -> None:
        """Generated code should contain the _resolve helper."""
        code = _compile_from_text(SIMPLE_STRATEGY)
        assert "def _resolve(" in code


# ---------------------------------------------------------------------------
# Example file compilation
# ---------------------------------------------------------------------------


class TestCompileExampleFiles:
    """Compile all 3 example .onyx files and verify valid Python."""

    def test_compile_momentum(self, momentum_path: str) -> None:
        textx_model = parse_file(momentum_path)
        ast = transform(textx_model)
        code = compile_to_python(ast.strategies[0])
        compile(code, "<momentum>", "exec")

    def test_compile_mean_reversion(self, mean_reversion_path: str) -> None:
        textx_model = parse_file(mean_reversion_path)
        ast = transform(textx_model)
        code = compile_to_python(ast.strategies[0])
        compile(code, "<mean_reversion>", "exec")

    def test_compile_breakout(self, breakout_path: str) -> None:
        textx_model = parse_file(breakout_path)
        ast = transform(textx_model)
        code = compile_to_python(ast.strategies[0])
        compile(code, "<breakout>", "exec")


# ---------------------------------------------------------------------------
# Risk rules in compiled output
# ---------------------------------------------------------------------------


class TestCompileRiskRules:
    """Verify risk rules appear in compiled output."""

    def test_stop_loss_in_compiled_output(self) -> None:
        code = _compile_from_text(FULL_STRATEGY)
        assert "sl" in code.lower() or "stop" in code.lower()

    def test_take_profit_in_compiled_output(self) -> None:
        code = _compile_from_text(FULL_STRATEGY)
        assert "tp" in code.lower() or "take_profit" in code.lower()


# ---------------------------------------------------------------------------
# Indicator compilation
# ---------------------------------------------------------------------------


class TestCompileIndicators:
    """Verify indicator computation code is generated."""

    def test_ema_indicator_compiled(self) -> None:
        code = _compile_from_text(SIMPLE_STRATEGY)
        assert "ewm" in code  # EMA uses ewm in pandas

    def test_bollinger_bands_compiled(self) -> None:
        code = _compile_from_text(FULL_STRATEGY)
        assert "bb_upper" in code or "rolling" in code

    def test_rsi_compiled(self) -> None:
        code = _compile_from_text(FULL_STRATEGY)
        assert "RSIIndicator" in code

    def test_atr_compiled(self) -> None:
        code = _compile_from_text(FULL_STRATEGY)
        assert "AverageTrueRange" in code
