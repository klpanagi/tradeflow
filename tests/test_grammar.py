"""Tests for the textX grammar parser (onyx_strategy.grammar)."""

from __future__ import annotations

import pytest
from textx import TextXSemanticError, TextXSyntaxError

from tradeflow.grammar import parse_file, parse_strategy


# ---------------------------------------------------------------------------
# Positive parsing tests
# ---------------------------------------------------------------------------


class TestParseSimple:
    """Parse minimal and simple strategy definitions."""

    def test_parse_minimal_strategy(self) -> None:
        """A strategy with just coin, timeframe, and one entry rule parses."""
        text = """\
strategy "Minimal" {
    coin: "BTC"
    timeframe: 1h

    entry long when {
        close > 100
    }
}
"""
        model = parse_strategy(text)
        assert len(model.strategies) == 1
        assert model.strategies[0].name == "Minimal"
        assert model.strategies[0].coin.value == "BTC"
        assert model.strategies[0].timeframe.value == "1h"

    def test_parse_strategy_with_params(self) -> None:
        """Strategy with a params block parses correctly."""
        text = """\
strategy "WithParams" {
    coin: "ETH"
    timeframe: 15m

    params {
        fast = 12
        slow = 26
        risk = 2.5
    }

    entry long when {
        close > 100
    }
}
"""
        model = parse_strategy(text)
        strat = model.strategies[0]
        assert strat.params is not None
        assert len(strat.params.params) == 3
        assert strat.params.params[0].name == "fast"

    def test_parse_strategy_with_indicators(self) -> None:
        """Strategy with an indicators block parses correctly."""
        text = """\
strategy "WithIndicators" {
    coin: "BTC"
    timeframe: 4h

    indicators {
        ema = EMA(period: 21)
        rsi = RSI(period: 14)
    }

    entry long when {
        ema > close
    }
}
"""
        model = parse_strategy(text)
        strat = model.strategies[0]
        assert strat.indicators is not None
        assert len(strat.indicators.indicators) == 2
        assert strat.indicators.indicators[0].name == "ema"
        assert strat.indicators.indicators[0].call.indicator == "EMA"

    def test_parse_strategy_with_risk(self) -> None:
        """Strategy with a risk block parses correctly."""
        text = """\
strategy "WithRisk" {
    coin: "SOL"
    timeframe: 1d

    indicators {
        atr = ATR(period: 14)
    }

    entry long when {
        close > 50
    }

    risk {
        stop_loss: atr * 2.0
        take_profit: atr * 4.0
        max_position: 10
    }
}
"""
        model = parse_strategy(text)
        strat = model.strategies[0]
        assert strat.risk is not None
        assert len(strat.risk.rules) == 3
        assert strat.risk.rules[0].name == "stop_loss"

    def test_parse_strategy_with_all_blocks(self, full_strategy_text: str) -> None:
        """Strategy with params, indicators, rules, and risk all parses."""
        model = parse_strategy(full_strategy_text)
        strat = model.strategies[0]
        assert strat.name == "Full"
        assert strat.params is not None
        assert strat.indicators is not None
        assert strat.risk is not None
        assert len(strat.rules) >= 4  # entry long, entry short, exit long, exit short


class TestParseDotAccess:
    """Dot-access expressions (the critical bug area)."""

    def test_parse_dot_access_simple(self) -> None:
        """Parse bb.lower in a comparison."""
        text = """\
strategy "DotSimple" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        bb = BollingerBands(period: 20, std_dev: 2.0)
    }

    entry long when {
        close < bb.lower
    }
}
"""
        model = parse_strategy(text)
        assert model.strategies[0].name == "DotSimple"

    def test_parse_dot_access_in_and_chain(self) -> None:
        """Parse dot access combined with 'and' — the critical bug fix."""
        text = """\
strategy "DotAndChain" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        bb  = BollingerBands(period: 20, std_dev: 2.0)
        rsi = RSI(period: 14)
    }

    entry long when {
        close < bb.lower and rsi < 30
    }
}
"""
        model = parse_strategy(text)
        assert model.strategies[0].name == "DotAndChain"

    def test_parse_macd_histogram_dot_access(self) -> None:
        """Parse macd.histogram in a comparison."""
        text = """\
strategy "MacdDot" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        macd = MACD(fast: 12, slow: 26, signal: 9)
    }

    entry long when {
        macd.histogram > 0
    }
}
"""
        model = parse_strategy(text)
        assert model.strategies[0].name == "MacdDot"


class TestParseCrossExpressions:
    """crosses_above / crosses_below expressions."""

    def test_parse_crosses_above(self) -> None:
        text = """\
strategy "CrossAbove" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        fast = EMA(period: 10)
        slow = EMA(period: 30)
    }

    entry long when {
        fast crosses_above slow
    }
}
"""
        model = parse_strategy(text)
        assert model.strategies[0].name == "CrossAbove"

    def test_parse_crosses_below(self) -> None:
        text = """\
strategy "CrossBelow" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        fast = EMA(period: 10)
        slow = EMA(period: 30)
    }

    entry short when {
        fast crosses_below slow
    }
}
"""
        model = parse_strategy(text)
        assert model.strategies[0].name == "CrossBelow"


class TestParseArithmetic:
    """Arithmetic and math expressions."""

    def test_parse_multiplication(self) -> None:
        """Parse close * 1.02."""
        text = """\
strategy "Arith" {
    coin: "BTC"
    timeframe: 1h

    entry long when {
        close > close * 1.02
    }
}
"""
        model = parse_strategy(text)
        assert model is not None

    def test_parse_parenthesized_expression(self) -> None:
        """Parse (close + high) / 2."""
        text = """\
strategy "Parens" {
    coin: "BTC"
    timeframe: 1h

    entry long when {
        close > (close + high) / 2
    }
}
"""
        model = parse_strategy(text)
        assert model is not None

    def test_parse_unary_minus(self) -> None:
        """Parse unary minus in expression."""
        text = """\
strategy "UnaryMinus" {
    coin: "BTC"
    timeframe: 1h

    entry long when {
        close > -10
    }
}
"""
        model = parse_strategy(text)
        assert model is not None


class TestParsePercent:
    """Percent literal parsing."""

    def test_parse_percent_literal_in_params(self) -> None:
        """Parse 2% as a percent literal in params."""
        text = """\
strategy "Pct" {
    coin: "BTC"
    timeframe: 1h

    params {
        risk = 2%
    }

    entry long when {
        close > 100
    }
}
"""
        model = parse_strategy(text)
        strat = model.strategies[0]
        param = strat.params.params[0]
        assert param.name == "risk"
        # The value node should be a PercentLiteral
        assert param.value.__class__.__name__ == "PercentLiteral"
        assert param.value.value == 2.0


class TestParseOrAndPrecedence:
    """Or + and precedence."""

    def test_parse_or_and_precedence(self) -> None:
        """Parse 'a > 1 or b < 2 and c > 3' — and binds tighter."""
        text = """\
strategy "Precedence" {
    coin: "BTC"
    timeframe: 1h

    entry long when {
        close > 100 or close < 50 and volume > 1000
    }
}
"""
        model = parse_strategy(text)
        assert model is not None


class TestParseExampleFiles:
    """Parse all 3 example .onyx files."""

    def test_parse_momentum(self, momentum_path: str) -> None:
        model = parse_file(momentum_path)
        assert len(model.strategies) == 1
        assert model.strategies[0].name == "BTC_Momentum"

    def test_parse_mean_reversion(self, mean_reversion_path: str) -> None:
        model = parse_file(mean_reversion_path)
        assert len(model.strategies) == 1
        assert model.strategies[0].name == "ETH_MeanReversion"

    def test_parse_breakout(self, breakout_path: str) -> None:
        model = parse_file(breakout_path)
        assert len(model.strategies) == 1
        assert model.strategies[0].name == "SOL_Breakout"


# ---------------------------------------------------------------------------
# Negative parsing tests
# ---------------------------------------------------------------------------


class TestParseFailures:
    """Syntax and semantic errors that should be rejected."""

    def test_fail_invalid_syntax_missing_brace(self) -> None:
        """Missing closing brace should fail."""
        text = """\
strategy "Bad" {
    coin: "BTC"
    timeframe: 1h

    entry long when {
        close > 100
"""
        with pytest.raises(TextXSyntaxError):
            parse_strategy(text)

    def test_fail_invalid_syntax_no_coin(self) -> None:
        """Missing coin declaration should fail."""
        text = """\
strategy "NoCoin" {
    timeframe: 1h

    entry long when {
        close > 100
    }
}
"""
        with pytest.raises(TextXSyntaxError):
            parse_strategy(text)

    def test_fail_duplicate_strategy_names(self) -> None:
        """Two strategies with the same name should fail."""
        text = """\
strategy "Dup" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close > 100 }
}

strategy "Dup" {
    coin: "ETH"
    timeframe: 4h

    entry long when { close > 200 }
}
"""
        with pytest.raises(TextXSemanticError, match="Duplicate strategy name"):
            parse_strategy(text)

    def test_fail_duplicate_param_names(self) -> None:
        """Duplicate parameter names should fail."""
        text = """\
strategy "DupParam" {
    coin: "BTC"
    timeframe: 1h

    params {
        period = 14
        period = 21
    }

    entry long when { close > 100 }
}
"""
        with pytest.raises(TextXSemanticError, match="Duplicate parameter name"):
            parse_strategy(text)

    def test_fail_duplicate_indicator_names(self) -> None:
        """Duplicate indicator names should fail."""
        text = """\
strategy "DupInd" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        ema = EMA(period: 10)
        ema = EMA(period: 20)
    }

    entry long when { close > 100 }
}
"""
        with pytest.raises(TextXSemanticError, match="Duplicate indicator name"):
            parse_strategy(text)

    def test_fail_parse_file_not_found(self) -> None:
        """Parsing a non-existent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            parse_file("/nonexistent/path/strategy.onyx")
