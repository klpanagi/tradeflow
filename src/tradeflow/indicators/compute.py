"""Indicator computation engine: compute indicator values from candle data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import ta.momentum
import ta.trend
import ta.volatility


@dataclass
class IndicatorValues:
    """Container for computed indicator values at each bar."""

    name: str
    values: pd.Series  # Primary value series (same length as input data)
    properties: dict[str, pd.Series] = field(default_factory=dict)

    def current(self, offset: int = 0) -> float:
        """Get current value (offset=0) or previous (offset=-1, etc.)."""
        idx = -1 + offset
        if abs(idx) > len(self.values):
            return float("nan")
        val = self.values.iloc[idx]
        return float(val) if pd.notna(val) else float("nan")

    def get_property(self, prop_name: str, offset: int = 0) -> float:
        """Get a named property value at the current bar."""
        if prop_name not in self.properties:
            raise KeyError(
                f"Indicator '{self.name}' has no property '{prop_name}'. "
                f"Available: {sorted(self.properties.keys())}"
            )
        series = self.properties[prop_name]
        idx = -1 + offset
        if abs(idx) > len(series):
            return float("nan")
        val = series.iloc[idx]
        return float(val) if pd.notna(val) else float("nan")

    def previous(self) -> float:
        """Get the previous bar's value."""
        return self.current(offset=-1)


def compute_ema(close: pd.Series, period: int = 21) -> IndicatorValues:
    """Compute Exponential Moving Average."""
    ema = close.ewm(span=period, adjust=False).mean()
    return IndicatorValues(name="EMA", values=ema)


def compute_sma(close: pd.Series, period: int = 20) -> IndicatorValues:
    """Compute Simple Moving Average."""
    sma = close.rolling(window=period).mean()
    return IndicatorValues(name="SMA", values=sma)


def compute_rsi(
    close: pd.Series,
    period: int = 14,
    overbought: float = 70.0,
    oversold: float = 30.0,
) -> IndicatorValues:
    """Compute Relative Strength Index."""
    indicator = ta.momentum.RSIIndicator(close, window=period)
    rsi = indicator.rsi()
    return IndicatorValues(
        name="RSI",
        values=rsi,
        properties={
            "overbought_level": pd.Series([overbought] * len(close), index=close.index),
            "oversold_level": pd.Series([oversold] * len(close), index=close.index),
        },
    )


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> IndicatorValues:
    """Compute MACD."""
    indicator = ta.trend.MACD(close, window_slow=slow, window_fast=fast, window_sign=signal)
    macd_line = indicator.macd()
    signal_line = indicator.macd_signal()
    histogram = indicator.macd_diff()

    return IndicatorValues(
        name="MACD",
        values=macd_line,
        properties={
            "line": macd_line,
            "signal_line": signal_line,
            "histogram": histogram,
        },
    )


def compute_bollinger_bands(
    close: pd.Series,
    period: int = 20,
    std_dev: float = 2.0,
) -> IndicatorValues:
    """Compute Bollinger Bands."""
    bb = ta.volatility.BollingerBands(close, window=period, window_dev=int(std_dev))
    # window_dev expects int but conceptually it's a float multiplier
    # ta library truncates, so we also compute manually for accuracy
    sma = close.rolling(window=period).mean()
    rolling_std = close.rolling(window=period).std()
    upper = sma + std_dev * rolling_std
    lower = sma - std_dev * rolling_std
    percent_b = (close - lower) / (upper - lower)

    return IndicatorValues(
        name="BollingerBands",
        values=sma,  # Primary value = middle band
        properties={
            "upper": upper,
            "middle": sma,
            "lower": lower,
            "percent_b": percent_b,
        },
    )


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> IndicatorValues:
    """Compute Average True Range."""
    indicator = ta.volatility.AverageTrueRange(high, low, close, window=period)
    atr = indicator.average_true_range()
    return IndicatorValues(name="ATR", values=atr)


def compute_vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
) -> IndicatorValues:
    """Compute Volume Weighted Average Price."""
    typical_price = (high + low + close) / 3.0
    cumulative_tp_vol = (typical_price * volume).cumsum()
    cumulative_vol = volume.cumsum()
    vwap = cumulative_tp_vol / cumulative_vol

    return IndicatorValues(name="VWAP", values=vwap)


def compute_stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
) -> IndicatorValues:
    """Compute Stochastic Oscillator."""
    indicator = ta.momentum.StochasticOscillator(
        high, low, close, window=k_period, smooth_window=d_period
    )
    k = indicator.stoch()
    d = indicator.stoch_signal()

    return IndicatorValues(
        name="Stochastic",
        values=k,
        properties={"k": k, "d": d},
    )


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> IndicatorValues:
    """Compute Average Directional Index."""
    indicator = ta.trend.ADXIndicator(high, low, close, window=period)
    adx = indicator.adx()
    plus_di = indicator.adx_pos()
    minus_di = indicator.adx_neg()

    return IndicatorValues(
        name="ADX",
        values=adx,
        properties={"plus_di": plus_di, "minus_di": minus_di},
    )


# Map indicator names to their compute functions
INDICATOR_COMPUTE_MAP: dict[str, Any] = {
    "EMA": compute_ema,
    "SMA": compute_sma,
    "RSI": compute_rsi,
    "MACD": compute_macd,
    "BollingerBands": compute_bollinger_bands,
    "ATR": compute_atr,
    "VWAP": compute_vwap,
    "Stochastic": compute_stochastic,
    "ADX": compute_adx,
}

# Indicators that need OHLCV columns beyond just close
OHLCV_INDICATORS: set[str] = {"ATR", "VWAP", "Stochastic", "ADX"}


def compute_indicator(
    name: str,
    ohlcv: pd.DataFrame,
    params: dict[str, Any],
) -> IndicatorValues:
    """Compute an indicator by name with given parameters.

    Args:
        name: Indicator name (e.g., "EMA", "RSI")
        ohlcv: DataFrame with columns: Open, High, Low, Close, Volume
        params: Indicator parameters (e.g., {"period": 14})

    Returns:
        IndicatorValues with computed data
    """
    compute_fn = INDICATOR_COMPUTE_MAP.get(name)
    if compute_fn is None:
        raise ValueError(
            f"Unknown indicator '{name}'. Available: {sorted(INDICATOR_COMPUTE_MAP.keys())}"
        )

    close = ohlcv["Close"]

    if name in OHLCV_INDICATORS:
        high = ohlcv["High"]
        low = ohlcv["Low"]

        if name == "VWAP":
            volume = ohlcv["Volume"]
            return compute_fn(high=high, low=low, close=close, volume=volume, **params)
        else:
            return compute_fn(high=high, low=low, close=close, **params)
    else:
        return compute_fn(close=close, **params)
