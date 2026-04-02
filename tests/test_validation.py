"""Tests for semantic validation (onyx_strategy.validation.semantic)."""

from __future__ import annotations

from tradeflow.errors import UndefinedReferenceError, ValidationError
from tradeflow.grammar import parse_strategy
from tradeflow.indicators.registry import IndicatorRegistry, get_default_registry
from tradeflow.model.ast import (
    BinMathExpr,
    BinMathOp,
    CompExpr,
    CompOp,
    CrossExpr,
    CrossOp,
    Direction,
    DotAccess,
    IndicatorArg,
    IndicatorDef,
    NameRef,
    NumberLit,
    ParamDef,
    PercentLit,
    RiskRuleDef,
    RuleDef,
    StrategyDef,
    StrategyFile,
    transform,
)
from tradeflow.validation.semantic import validate_file, validate_strategy


def _parse_transform_validate(text: str) -> list[ValidationError]:
    """Parse, transform, and validate a strategy string."""
    textx_model = parse_strategy(text)
    ast = transform(textx_model)
    return validate_file(ast)


def _make_strategy(
    *,
    name: str = "Test",
    coin: str = "BTC",
    timeframe: str = "1h",
    params: list[ParamDef] | None = None,
    indicators: list[IndicatorDef] | None = None,
    rules: list[RuleDef] | None = None,
    risk_rules: list[RiskRuleDef] | None = None,
) -> StrategyDef:
    """Build a StrategyDef directly from Pydantic constructors."""
    return StrategyDef(
        name=name,
        coin=coin,
        timeframe=timeframe,
        params=params or [],
        indicators=indicators or [],
        rules=rules or [],
        risk_rules=risk_rules or [],
    )


# ---------------------------------------------------------------------------
# Valid strategies
# ---------------------------------------------------------------------------


class TestValidStrategies:
    """Strategies that should pass validation with no errors."""

    def test_valid_simple_strategy(self) -> None:
        errors = _parse_transform_validate("""\
strategy "Valid" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        ema = EMA(period: 21)
    }

    entry long when {
        close > ema
    }
}
""")
        assert errors == []

    def test_valid_full_strategy(self, full_strategy_text: str) -> None:
        errors = _parse_transform_validate(full_strategy_text)
        assert errors == []

    def test_valid_strategy_with_all_features(self) -> None:
        """Strategy with params, indicators, entry/exit rules, and risk passes."""
        errors = _parse_transform_validate("""\
strategy "AllFeatures" {
    coin: "ETH"
    timeframe: 4h

    params {
        period = 14
        threshold = 70
    }

    indicators {
        rsi = RSI(period: period)
        ema = EMA(period: 21)
        atr = ATR(period: period)
    }

    entry long when {
        rsi < threshold and close > ema
    }

    exit long when {
        rsi > 80
    }

    risk {
        stop_loss: atr * 2.0
        max_position: 10
    }
}
""")
        assert errors == []


# ---------------------------------------------------------------------------
# Undefined references
# ---------------------------------------------------------------------------


class TestUndefinedReferences:
    """Detect undefined name references in expressions."""

    def test_undefined_name_in_entry_rule(self) -> None:
        errors = _parse_transform_validate("""\
strategy "Undef" {
    coin: "BTC"
    timeframe: 1h

    entry long when {
        close > undefined_var
    }
}
""")
        assert len(errors) >= 1
        assert any(isinstance(e, UndefinedReferenceError) for e in errors)
        assert any("undefined_var" in str(e) for e in errors)

    def test_undefined_param_in_indicator_arg(self) -> None:
        """Indicator arg referencing a non-existent param should error."""
        errors = _parse_transform_validate("""\
strategy "UndefParam" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        ema = EMA(period: nonexistent_param)
    }

    entry long when {
        close > ema
    }
}
""")
        assert len(errors) >= 1
        assert any("nonexistent_param" in str(e) for e in errors)


# ---------------------------------------------------------------------------
# Dot access validation
# ---------------------------------------------------------------------------


class TestDotAccessValidation:
    """Validate dot-access on indicators and price fields."""

    def test_invalid_dot_access_property(self) -> None:
        """Indicator with no property 'xxx' should error."""
        errors = _parse_transform_validate("""\
strategy "BadDot" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        bb = BollingerBands(period: 20, std_dev: 2.0)
    }

    entry long when {
        close < bb.nonexistent
    }
}
""")
        assert len(errors) >= 1
        assert any("nonexistent" in str(e) for e in errors)

    def test_dot_access_on_price_field(self) -> None:
        """Price fields (close, open, etc.) have no sub-properties."""
        errors = _parse_transform_validate("""\
strategy "PriceDot" {
    coin: "BTC"
    timeframe: 1h

    entry long when {
        close.something > 100
    }
}
""")
        assert len(errors) >= 1
        assert any("close" in str(e) and "sub-property" in str(e) for e in errors)

    def test_dot_access_on_indicator_with_no_properties(self) -> None:
        """EMA has no sub-properties; dot access should error."""
        errors = _parse_transform_validate("""\
strategy "NoPropDot" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        ema = EMA(period: 21)
    }

    entry long when {
        close > ema.value
    }
}
""")
        assert len(errors) >= 1
        assert any("no sub-properties" in str(e) for e in errors)


# ---------------------------------------------------------------------------
# Unknown indicator type
# ---------------------------------------------------------------------------


class TestUnknownIndicator:
    """Detect unknown indicator types."""

    def test_unknown_indicator_type(self) -> None:
        errors = _parse_transform_validate("""\
strategy "UnknownInd" {
    coin: "BTC"
    timeframe: 1h

    indicators {
        foo = FakeIndicator(period: 14)
    }

    entry long when {
        close > foo
    }
}
""")
        assert len(errors) >= 1
        assert any("Unknown indicator type" in str(e) for e in errors)


# ---------------------------------------------------------------------------
# Duplicate names (at validation level)
# ---------------------------------------------------------------------------


class TestDuplicateNames:
    """Detect duplicate param and indicator names via validate_strategy."""

    def test_duplicate_param_names(self) -> None:
        registry = get_default_registry()
        strat = _make_strategy(
            params=[
                ParamDef(name="period", value=14),
                ParamDef(name="period", value=21),
            ],
            rules=[
                RuleDef(
                    kind="entry",
                    direction=Direction.LONG,
                    condition=CompExpr(
                        op=CompOp.GT,
                        left=NameRef(name="close"),
                        right=NumberLit(value=100),
                    ),
                ),
            ],
        )
        errors = validate_strategy(strat, registry)
        assert any("Duplicate parameter name" in str(e) for e in errors)

    def test_duplicate_indicator_names(self) -> None:
        registry = get_default_registry()
        strat = _make_strategy(
            indicators=[
                IndicatorDef(
                    name="ema",
                    indicator="EMA",
                    args=[IndicatorArg(name="period", value=NumberLit(value=10))],
                ),
                IndicatorDef(
                    name="ema",
                    indicator="EMA",
                    args=[IndicatorArg(name="period", value=NumberLit(value=20))],
                ),
            ],
            rules=[
                RuleDef(
                    kind="entry",
                    direction=Direction.LONG,
                    condition=CompExpr(
                        op=CompOp.GT,
                        left=NameRef(name="close"),
                        right=NumberLit(value=100),
                    ),
                ),
            ],
        )
        errors = validate_strategy(strat, registry)
        assert any("Duplicate indicator name" in str(e) for e in errors)


# ---------------------------------------------------------------------------
# Missing entry rule
# ---------------------------------------------------------------------------


class TestMissingEntryRule:
    """Strategy must have at least one entry rule."""

    def test_missing_entry_rule(self) -> None:
        registry = get_default_registry()
        strat = _make_strategy(
            rules=[
                RuleDef(
                    kind="exit",
                    direction=Direction.LONG,
                    condition=CompExpr(
                        op=CompOp.GT,
                        left=NameRef(name="close"),
                        right=NumberLit(value=100),
                    ),
                ),
            ],
        )
        errors = validate_strategy(strat, registry)
        assert any("at least one entry rule" in str(e) for e in errors)


# ---------------------------------------------------------------------------
# Invalid cross operands
# ---------------------------------------------------------------------------


class TestInvalidCrossOperands:
    """crosses_above / crosses_below operands must be simple names."""

    def test_arithmetic_in_cross_operand(self) -> None:
        registry = get_default_registry()
        strat = _make_strategy(
            indicators=[
                IndicatorDef(
                    name="ema",
                    indicator="EMA",
                    args=[IndicatorArg(name="period", value=NumberLit(value=21))],
                ),
            ],
            rules=[
                RuleDef(
                    kind="entry",
                    direction=Direction.LONG,
                    condition=CrossExpr(
                        op=CrossOp.CROSSES_ABOVE,
                        left=BinMathExpr(
                            op=BinMathOp.ADD,
                            left=NameRef(name="close"),
                            right=NumberLit(value=10),
                        ),
                        right=NameRef(name="ema"),
                    ),
                ),
            ],
        )
        errors = validate_strategy(strat, registry)
        assert any("simple" in str(e).lower() or "complex" in str(e).lower() for e in errors)


# ---------------------------------------------------------------------------
# validate_file convenience
# ---------------------------------------------------------------------------


class TestValidateFile:
    """Test the validate_file convenience wrapper."""

    def test_validate_file_collects_all_errors(self) -> None:
        """validate_file should collect errors from all strategies."""
        registry = get_default_registry()
        sf = StrategyFile(
            strategies=[
                _make_strategy(
                    name="A",
                    rules=[
                        RuleDef(
                            kind="entry",
                            direction=Direction.LONG,
                            condition=NameRef(name="undefined_a"),
                        ),
                    ],
                ),
                _make_strategy(
                    name="B",
                    rules=[
                        RuleDef(
                            kind="entry",
                            direction=Direction.LONG,
                            condition=NameRef(name="undefined_b"),
                        ),
                    ],
                ),
            ]
        )
        errors = validate_file(sf, registry)
        # Should have errors from both strategies
        assert any("undefined_a" in str(e) for e in errors)
        assert any("undefined_b" in str(e) for e in errors)

    def test_validate_file_uses_default_registry(self) -> None:
        """validate_file with registry=None should use the default."""
        sf = StrategyFile(
            strategies=[
                _make_strategy(
                    indicators=[
                        IndicatorDef(name="ema", indicator="EMA", args=[]),
                    ],
                    rules=[
                        RuleDef(
                            kind="entry",
                            direction=Direction.LONG,
                            condition=CompExpr(
                                op=CompOp.GT,
                                left=NameRef(name="close"),
                                right=NameRef(name="ema"),
                            ),
                        ),
                    ],
                ),
            ]
        )
        errors = validate_file(sf)
        assert errors == []
