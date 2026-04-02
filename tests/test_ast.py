"""Tests for the AST transform (textX model → Pydantic AST)."""

from __future__ import annotations

from tradeflow.grammar import parse_strategy
from tradeflow.model.ast import (
    AndExpr,
    BinMathExpr,
    BinMathOp,
    CompExpr,
    CompOp,
    CrossExpr,
    CrossOp,
    Direction,
    DotAccess,
    NameRef,
    NumberLit,
    OrExpr,
    PercentLit,
    StrategyFile,
    UnaryMinus,
    transform,
)


def _parse_and_transform(text: str) -> StrategyFile:
    """Helper: parse text and transform to Pydantic AST."""
    return transform(parse_strategy(text))


# ---------------------------------------------------------------------------
# StrategyFile / StrategyDef structure
# ---------------------------------------------------------------------------


class TestTransformStructure:
    """Verify top-level structure of the transformed AST."""

    def test_strategy_file_has_strategies(self, simple_ast: StrategyFile) -> None:
        assert isinstance(simple_ast, StrategyFile)
        assert len(simple_ast.strategies) == 1

    def test_strategy_name_coin_timeframe(self, simple_ast: StrategyFile) -> None:
        strat = simple_ast.strategies[0]
        assert strat.name == "Simple"
        assert strat.coin == "BTC"
        assert strat.timeframe == "1h"

    def test_full_strategy_has_all_sections(self, full_ast: StrategyFile) -> None:
        strat = full_ast.strategies[0]
        assert len(strat.params) > 0
        assert len(strat.indicators) > 0
        assert len(strat.rules) >= 4
        assert len(strat.risk_rules) > 0


# ---------------------------------------------------------------------------
# ParamDef
# ---------------------------------------------------------------------------


class TestTransformParams:
    """Verify parameter definitions."""

    def test_param_def_number(self) -> None:
        ast = _parse_and_transform("""\
strategy "P" {
    coin: "BTC"
    timeframe: 1h

    params {
        period = 14
        factor = 2.5
    }

    entry long when { close > 100 }
}
""")
        params = ast.strategies[0].params
        assert len(params) == 2
        assert params[0].name == "period"
        assert params[0].value == 14.0
        assert params[0].is_percent is False
        assert params[1].name == "factor"
        assert params[1].value == 2.5

    def test_param_def_percent(self) -> None:
        ast = _parse_and_transform("""\
strategy "P" {
    coin: "BTC"
    timeframe: 1h

    params {
        risk = 2%
    }

    entry long when { close > 100 }
}
""")
        param = ast.strategies[0].params[0]
        assert param.name == "risk"
        assert param.value == 2.0
        assert param.is_percent is True


# ---------------------------------------------------------------------------
# IndicatorDef
# ---------------------------------------------------------------------------


class TestTransformIndicators:
    """Verify indicator definitions."""

    def test_indicator_def_simple(self) -> None:
        ast = _parse_and_transform("""\
strategy "I" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        ema = EMA(period: 21)
    }

    entry long when { close > ema }
}
""")
        ind = ast.strategies[0].indicators[0]
        assert ind.name == "ema"
        assert ind.indicator == "EMA"
        assert len(ind.args) == 1
        assert ind.args[0].name == "period"
        assert isinstance(ind.args[0].value, NumberLit)
        assert ind.args[0].value.value == 21.0

    def test_indicator_def_with_param_ref(self) -> None:
        ast = _parse_and_transform("""\
strategy "I" {
    coin: "BTC"
    timeframe: 1h

    params {
        p = 14
    }

    indicators {
        rsi = RSI(period: p)
    }

    entry long when { close > 100 }
}
""")
        ind = ast.strategies[0].indicators[0]
        assert ind.args[0].name == "period"
        assert isinstance(ind.args[0].value, NameRef)
        assert ind.args[0].value.name == "p"

    def test_indicator_def_no_args(self) -> None:
        ast = _parse_and_transform("""\
strategy "I" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        vwap = VWAP()
    }

    entry long when { close > vwap }
}
""")
        ind = ast.strategies[0].indicators[0]
        assert ind.name == "vwap"
        assert ind.indicator == "VWAP"
        assert len(ind.args) == 0


# ---------------------------------------------------------------------------
# RuleDef and Direction
# ---------------------------------------------------------------------------


class TestTransformRules:
    """Verify entry/exit rule definitions."""

    def test_entry_long_rule(self, simple_ast: StrategyFile) -> None:
        entry_rules = [r for r in simple_ast.strategies[0].rules if r.kind == "entry"]
        assert len(entry_rules) >= 1
        assert entry_rules[0].direction == Direction.LONG

    def test_exit_long_rule(self, simple_ast: StrategyFile) -> None:
        exit_rules = [r for r in simple_ast.strategies[0].rules if r.kind == "exit"]
        assert len(exit_rules) >= 1
        assert exit_rules[0].direction == Direction.LONG

    def test_entry_short_rule(self, full_ast: StrategyFile) -> None:
        entry_short = [
            r
            for r in full_ast.strategies[0].rules
            if r.kind == "entry" and r.direction == Direction.SHORT
        ]
        assert len(entry_short) >= 1


# ---------------------------------------------------------------------------
# Expression types
# ---------------------------------------------------------------------------


class TestTransformExpressions:
    """Verify expression AST node types."""

    def test_number_lit(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close > 100 }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, CompExpr)
        assert cond.kind == "comparison"
        assert isinstance(cond.right, NumberLit)
        assert cond.right.value == 100.0

    def test_name_ref(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close > open }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, CompExpr)
        assert isinstance(cond.left, NameRef)
        assert cond.left.name == "close"
        assert isinstance(cond.right, NameRef)
        assert cond.right.name == "open"

    def test_dot_access(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        bb = BollingerBands(period: 20, std_dev: 2.0)
    }

    entry long when { close < bb.lower }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, CompExpr)
        assert isinstance(cond.right, DotAccess)
        assert cond.right.kind == "dot"
        assert isinstance(cond.right.base, NameRef)
        assert cond.right.base.name == "bb"
        assert cond.right.fields == ["lower"]

    def test_comp_expr(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close >= 50 }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, CompExpr)
        assert cond.op == CompOp.GTE

    def test_cross_expr(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        fast = EMA(period: 10)
        slow = EMA(period: 30)
    }

    entry long when { fast crosses_above slow }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, CrossExpr)
        assert cond.kind == "crossover"
        assert cond.op == CrossOp.CROSSES_ABOVE
        assert isinstance(cond.left, NameRef)
        assert isinstance(cond.right, NameRef)

    def test_and_expr(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close > 100 and volume > 500 }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, AndExpr)
        assert cond.kind == "and"
        assert len(cond.operands) == 2

    def test_or_expr(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close > 100 or close < 50 }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, OrExpr)
        assert cond.kind == "or"
        assert len(cond.operands) == 2

    def test_bin_math_expr_mul(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close > close * 1.02 }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, CompExpr)
        assert isinstance(cond.right, BinMathExpr)
        assert cond.right.kind == "bin_math"
        assert cond.right.op == BinMathOp.MUL

    def test_bin_math_expr_add(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close > close + 10 }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, CompExpr)
        assert isinstance(cond.right, BinMathExpr)
        assert cond.right.op == BinMathOp.ADD

    def test_unary_minus(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close > -10 }
}
""")
        cond = ast.strategies[0].rules[0].condition
        assert isinstance(cond, CompExpr)
        assert isinstance(cond.right, UnaryMinus)
        assert cond.right.kind == "unary_minus"
        assert isinstance(cond.right.operand, NumberLit)

    def test_percent_lit_in_risk(self) -> None:
        ast = _parse_and_transform("""\
strategy "E" {
    coin: "BTC"
    timeframe: 1h

    entry long when { close > 100 }

    risk {
        max_position: 5%
    }
}
""")
        risk_rule = ast.strategies[0].risk_rules[0]
        assert risk_rule.name == "max_position"
        assert isinstance(risk_rule.value, PercentLit)
        assert risk_rule.value.value == 5.0


# ---------------------------------------------------------------------------
# Risk rules
# ---------------------------------------------------------------------------


class TestTransformRiskRules:
    """Verify risk rule definitions."""

    def test_risk_rule_arithmetic(self, full_ast: StrategyFile) -> None:
        strat = full_ast.strategies[0]
        stop_loss = next(r for r in strat.risk_rules if r.name == "stop_loss")
        assert isinstance(stop_loss.value, BinMathExpr)
        assert stop_loss.value.op == BinMathOp.MUL
