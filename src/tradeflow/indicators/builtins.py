"""Built-in indicator definitions for the onyx strategy DSL."""

from __future__ import annotations

from tradeflow.indicators.registry import (
    IndicatorRegistry,
    IndicatorSpec,
    ParamSpec,
    PropertySpec,
)


def create_builtin_registry() -> IndicatorRegistry:
    """Create a registry with all built-in indicators."""
    registry = IndicatorRegistry()

    registry.register(
        IndicatorSpec(
            name="EMA",
            description="Exponential Moving Average",
            params=[
                ParamSpec(
                    name="period",
                    type=int,
                    default=21,
                    min_value=2,
                    max_value=500,
                    description="EMA lookback period",
                ),
            ],
            has_direction=False,
        )
    )

    registry.register(
        IndicatorSpec(
            name="SMA",
            description="Simple Moving Average",
            params=[
                ParamSpec(
                    name="period",
                    type=int,
                    default=20,
                    min_value=2,
                    max_value=500,
                    description="SMA lookback period",
                ),
            ],
            has_direction=False,
        )
    )

    registry.register(
        IndicatorSpec(
            name="RSI",
            description="Relative Strength Index",
            params=[
                ParamSpec(
                    name="period",
                    type=int,
                    default=14,
                    min_value=2,
                    max_value=100,
                    description="RSI lookback period",
                ),
                ParamSpec(
                    name="overbought",
                    type=float,
                    default=70.0,
                    min_value=50.0,
                    max_value=100.0,
                    description="Overbought threshold",
                ),
                ParamSpec(
                    name="oversold",
                    type=float,
                    default=30.0,
                    min_value=0.0,
                    max_value=50.0,
                    description="Oversold threshold",
                ),
            ],
            has_direction=False,
        )
    )

    registry.register(
        IndicatorSpec(
            name="MACD",
            description="Moving Average Convergence Divergence",
            params=[
                ParamSpec(
                    name="fast",
                    type=int,
                    default=12,
                    min_value=2,
                    max_value=100,
                    description="Fast EMA period",
                ),
                ParamSpec(
                    name="slow",
                    type=int,
                    default=26,
                    min_value=2,
                    max_value=200,
                    description="Slow EMA period",
                ),
                ParamSpec(
                    name="signal",
                    type=int,
                    default=9,
                    min_value=2,
                    max_value=50,
                    description="Signal line period",
                ),
            ],
            properties=[
                PropertySpec(name="line", description="MACD line value"),
                PropertySpec(name="signal_line", description="Signal line value"),
                PropertySpec(name="histogram", description="MACD histogram"),
            ],
            has_direction=True,
        )
    )

    registry.register(
        IndicatorSpec(
            name="BollingerBands",
            description="Bollinger Bands",
            params=[
                ParamSpec(
                    name="period",
                    type=int,
                    default=20,
                    min_value=2,
                    max_value=200,
                    description="Lookback period",
                ),
                ParamSpec(
                    name="std_dev",
                    type=float,
                    default=2.0,
                    min_value=0.5,
                    max_value=5.0,
                    description="Standard deviation multiplier",
                ),
            ],
            properties=[
                PropertySpec(name="upper", description="Upper band"),
                PropertySpec(name="middle", description="Middle band (SMA)"),
                PropertySpec(name="lower", description="Lower band"),
                PropertySpec(name="percent_b", description="Percent B (0-1 position)"),
            ],
            has_direction=False,
        )
    )

    registry.register(
        IndicatorSpec(
            name="ATR",
            description="Average True Range (volatility measure)",
            params=[
                ParamSpec(
                    name="period",
                    type=int,
                    default=14,
                    min_value=2,
                    max_value=100,
                    description="ATR lookback period",
                ),
            ],
            has_direction=False,
        )
    )

    registry.register(
        IndicatorSpec(
            name="VWAP",
            description="Volume Weighted Average Price",
            params=[],
            has_direction=False,
        )
    )

    registry.register(
        IndicatorSpec(
            name="Stochastic",
            description="Stochastic Oscillator",
            params=[
                ParamSpec(
                    name="k_period",
                    type=int,
                    default=14,
                    min_value=2,
                    max_value=100,
                    description="%K period",
                ),
                ParamSpec(
                    name="d_period",
                    type=int,
                    default=3,
                    min_value=2,
                    max_value=50,
                    description="%D smoothing period",
                ),
            ],
            properties=[
                PropertySpec(name="k", description="%K line"),
                PropertySpec(name="d", description="%D line"),
            ],
            has_direction=False,
        )
    )

    registry.register(
        IndicatorSpec(
            name="ADX",
            description="Average Directional Index (trend strength)",
            params=[
                ParamSpec(
                    name="period",
                    type=int,
                    default=14,
                    min_value=2,
                    max_value=100,
                    description="ADX lookback period",
                ),
            ],
            properties=[
                PropertySpec(name="plus_di", description="+DI line"),
                PropertySpec(name="minus_di", description="-DI line"),
            ],
            has_direction=False,
        )
    )

    return registry
