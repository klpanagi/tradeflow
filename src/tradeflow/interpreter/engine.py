"""Strategy interpreter engine: execute a parsed strategy AST against OHLCV data."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import pandas as pd

from tradeflow.errors import InterpreterError
from tradeflow.indicators.compute import IndicatorValues, compute_indicator
from tradeflow.indicators.registry import IndicatorRegistry, get_default_registry
from tradeflow.interpreter.simulator import BacktestResult, TradeSimulator
from tradeflow.interpreter.simulator import Direction as SimDirection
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
    Expr,
    NameRef,
    NumberLit,
    OrExpr,
    PercentLit,
    StrategyDef,
    UnaryMinus,
)

# Price field names available in the evaluation context
_PRICE_FIELDS = frozenset({"open", "high", "low", "close", "volume"})


def _index_to_datetime(index: pd.Index, pos: int) -> datetime:
    """Extract a datetime from a DataFrame index at position *pos*."""
    return pd.Timestamp(index[pos]).to_pydatetime()  # type: ignore[arg-type]


# Default position size as percentage of equity when no risk block is defined
_DEFAULT_POSITION_PCT = 10.0


class StrategyInterpreter:
    """Execute a parsed+validated strategy AST against OHLCV candle data.

    The interpreter computes all indicators, then walks through bars
    evaluating entry/exit conditions and delegating position management
    to a :class:`TradeSimulator`.
    """

    def __init__(
        self,
        strategy: StrategyDef,
        registry: IndicatorRegistry | None = None,
    ) -> None:
        self._strategy = strategy
        self._registry = registry or get_default_registry()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        ohlcv: pd.DataFrame,
        initial_equity: float = 10000.0,
        params: dict[str, float] | None = None,
    ) -> BacktestResult:
        """Run the strategy against *ohlcv* data and return a backtest result.

        Args:
            ohlcv: DataFrame with columns ``Open``, ``High``, ``Low``,
                ``Close``, ``Volume`` and a :class:`~datetime.datetime` index.
            initial_equity: Starting equity in USD.
            params: Optional parameter overrides (merged on top of strategy
                defaults).

        Returns:
            A :class:`BacktestResult` with metrics, trades, and equity curve.
        """
        # 1. Resolve parameters ------------------------------------------------
        resolved_params = self._resolve_params(params)

        # 2. Compute indicators ------------------------------------------------
        indicators = self._compute_indicators(ohlcv, resolved_params)

        # 3. Determine warmup period -------------------------------------------
        warmup = self._warmup_period(indicators)

        # 4. Prepare simulator -------------------------------------------------
        simulator = TradeSimulator(initial_equity=initial_equity)

        # 5. Resolve risk rules that are constant across bars ------------------
        position_pct = self._resolve_max_position(resolved_params, indicators, warmup)

        # 6. Bar-by-bar loop ---------------------------------------------------
        n_bars = len(ohlcv)
        for bar_idx in range(warmup, n_bars):
            row = ohlcv.iloc[bar_idx]
            close_price: float = float(row["Close"])
            timestamp: datetime = _index_to_datetime(ohlcv.index, bar_idx)

            # Skip bar if any indicator value is NaN at this index
            if self._any_indicator_nan(indicators, bar_idx):
                simulator.tick()
                continue

            # Build evaluation context for this bar
            ctx = self._build_context(row, resolved_params, indicators, bar_idx)

            simulator.tick()
            simulator.check_stops(close_price, timestamp)

            if simulator.position is None:
                # --- No position: evaluate entry rules ---
                self._try_entry(
                    simulator,
                    ctx,
                    indicators,
                    bar_idx,
                    close_price,
                    timestamp,
                    resolved_params,
                    position_pct,
                )
            else:
                # --- Position open: evaluate exit rules ---
                current_dir = (
                    Direction.LONG
                    if simulator.position.direction == SimDirection.LONG
                    else Direction.SHORT
                )
                self._try_exit(
                    simulator,
                    ctx,
                    indicators,
                    bar_idx,
                    close_price,
                    timestamp,
                    current_dir,
                )

        # 7. Close any remaining position at last bar's close ------------------
        if simulator.position is not None and n_bars > 0:
            last_close = float(ohlcv.iloc[-1]["Close"])
            last_time = _index_to_datetime(ohlcv.index, -1)
            simulator.close_position(last_close, last_time, "end_of_data")

        # 8. Build and return result -------------------------------------------
        return simulator.build_result(params=resolved_params)

    # ------------------------------------------------------------------
    # Parameter resolution
    # ------------------------------------------------------------------

    def _resolve_params(self, overrides: dict[str, float] | None) -> dict[str, float]:
        """Merge strategy defaults with caller-supplied overrides."""
        resolved: dict[str, float] = {}
        for p in self._strategy.params:
            value = p.value / 100.0 if p.is_percent else p.value
            resolved[p.name] = value
        if overrides:
            resolved.update(overrides)
        return resolved

    # ------------------------------------------------------------------
    # Indicator computation
    # ------------------------------------------------------------------

    def _compute_indicators(
        self,
        ohlcv: pd.DataFrame,
        resolved_params: dict[str, float],
    ) -> dict[str, IndicatorValues]:
        """Compute all indicators declared in the strategy."""
        indicators: dict[str, IndicatorValues] = {}
        for ind_def in self._strategy.indicators:
            # Resolve indicator arguments: NameRef → param lookup, NumberLit → literal
            ind_params: dict[str, Any] = {}
            for arg in ind_def.args:
                ind_params[arg.name] = self._resolve_indicator_arg(arg.value, resolved_params)

            try:
                iv = compute_indicator(ind_def.indicator, ohlcv, ind_params)
            except (ValueError, KeyError, TypeError) as exc:
                raise InterpreterError(
                    f"Failed to compute indicator '{ind_def.name}' ({ind_def.indicator}): {exc}"
                ) from exc

            # Store under the user-defined alias (e.g. "fast_ema")
            indicators[ind_def.name] = iv
        return indicators

    def _resolve_indicator_arg(
        self,
        expr: NumberLit | PercentLit | NameRef | Any,
        resolved_params: dict[str, float],
    ) -> float:
        """Resolve an indicator argument expression to a concrete value."""
        if isinstance(expr, NumberLit):
            return expr.value
        if isinstance(expr, PercentLit):
            return expr.value / 100.0
        if isinstance(expr, NameRef):
            if expr.name not in resolved_params:
                raise InterpreterError(
                    f"Indicator argument references undefined param '{expr.name}'"
                )
            return resolved_params[expr.name]
        raise InterpreterError(f"Unsupported indicator argument expression kind: {expr.kind}")

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    @staticmethod
    def _warmup_period(indicators: dict[str, IndicatorValues]) -> int:
        """Determine how many leading bars to skip (NaN warmup)."""
        max_warmup = 0
        for iv in indicators.values():
            # Count leading NaNs in the primary series
            first_valid = iv.values.first_valid_index()
            if first_valid is not None:
                pos = iv.values.index.get_loc(first_valid)
                idx = pos if isinstance(pos, int) else int(pos)  # type: ignore[arg-type]
                max_warmup = max(max_warmup, idx)
        return max_warmup

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------

    @staticmethod
    def _build_context(
        row: Any,
        resolved_params: dict[str, float],
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
    ) -> dict[str, float]:
        """Build the evaluation context dict for a single bar."""
        ctx: dict[str, float] = {
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "volume": float(row["Volume"]),
        }
        ctx.update(resolved_params)

        # Primary indicator values at this bar
        for name, iv in indicators.items():
            val = iv.values.iloc[bar_idx]
            ctx[name] = float(val) if pd.notna(val) else float("nan")

        return ctx

    # ------------------------------------------------------------------
    # Expression evaluation
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        expr: Expr,
        ctx: dict[str, float],
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
    ) -> float | bool:
        """Recursively evaluate an AST expression at a given bar index."""
        if isinstance(expr, NumberLit):
            return expr.value

        if isinstance(expr, PercentLit):
            return expr.value / 100.0

        if isinstance(expr, NameRef):
            if expr.name in ctx:
                return ctx[expr.name]
            raise InterpreterError(f"Undefined name '{expr.name}' in expression")

        if isinstance(expr, DotAccess):
            return self._evaluate_dot(expr, indicators, bar_idx)

        if isinstance(expr, UnaryMinus):
            operand_val = self._evaluate(expr.operand, ctx, indicators, bar_idx)
            return -float(operand_val)

        if isinstance(expr, BinMathExpr):
            return self._evaluate_bin_math(expr, ctx, indicators, bar_idx)

        if isinstance(expr, CompExpr):
            return self._evaluate_comparison(expr, ctx, indicators, bar_idx)

        if isinstance(expr, CrossExpr):
            return self._evaluate_cross(expr, ctx, indicators, bar_idx)

        if isinstance(expr, AndExpr):
            return all(self._evaluate(op, ctx, indicators, bar_idx) for op in expr.operands)

        if isinstance(expr, OrExpr):
            return any(self._evaluate(op, ctx, indicators, bar_idx) for op in expr.operands)

        raise InterpreterError(f"Unknown expression type: {type(expr).__name__}")

    def _evaluate_dot(
        self,
        expr: DotAccess,
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
    ) -> float:
        """Evaluate a dot-access expression (e.g. ``macd.histogram``)."""
        if not isinstance(expr.base, NameRef):
            raise InterpreterError("Dot access base must be an indicator name")
        base_name: str = expr.base.name
        if base_name not in indicators:
            raise InterpreterError(f"Dot access on unknown indicator '{base_name}'")
        iv = indicators[base_name]

        # Walk through the fields chain (typically just one field)
        if len(expr.fields) != 1:
            raise InterpreterError(
                f"Multi-level dot access not supported: {base_name}.{'.'.join(expr.fields)}"
            )
        prop_name = expr.fields[0]

        if prop_name not in iv.properties:
            raise InterpreterError(
                f"Indicator '{base_name}' has no property '{prop_name}'. "
                f"Available: {sorted(iv.properties.keys())}"
            )
        val = iv.properties[prop_name].iloc[bar_idx]
        return float(val) if pd.notna(val) else float("nan")

    def _evaluate_bin_math(
        self,
        expr: BinMathExpr,
        ctx: dict[str, float],
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
    ) -> float:
        """Evaluate a binary math expression."""
        left = float(self._evaluate(expr.left, ctx, indicators, bar_idx))
        right = float(self._evaluate(expr.right, ctx, indicators, bar_idx))

        if expr.op == BinMathOp.ADD:
            return left + right
        if expr.op == BinMathOp.SUB:
            return left - right
        if expr.op == BinMathOp.MUL:
            return left * right
        if expr.op == BinMathOp.DIV:
            if right == 0.0:
                raise InterpreterError("Division by zero in expression")
            return left / right

        raise InterpreterError(f"Unknown math operator: {expr.op}")

    def _evaluate_comparison(
        self,
        expr: CompExpr,
        ctx: dict[str, float],
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
    ) -> bool:
        """Evaluate a comparison expression."""
        left = float(self._evaluate(expr.left, ctx, indicators, bar_idx))
        right = float(self._evaluate(expr.right, ctx, indicators, bar_idx))

        if expr.op == CompOp.LT:
            return left < right
        if expr.op == CompOp.GT:
            return left > right
        if expr.op == CompOp.LTE:
            return left <= right
        if expr.op == CompOp.GTE:
            return left >= right
        if expr.op == CompOp.EQ:
            return left == right
        if expr.op == CompOp.NEQ:
            return left != right

        raise InterpreterError(f"Unknown comparison operator: {expr.op}")

    def _evaluate_cross(
        self,
        expr: CrossExpr,
        ctx: dict[str, float],
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
    ) -> bool:
        """Evaluate a crossover/crossunder expression.

        ``crosses_above``: current_left > current_right AND prev_left <= prev_right
        ``crosses_below``: current_left < current_right AND prev_left >= prev_right
        """
        if bar_idx < 1:
            return False

        # Build previous-bar context
        prev_ctx = self._build_prev_context(ctx, indicators, bar_idx - 1)

        cur_left = float(self._evaluate(expr.left, ctx, indicators, bar_idx))
        cur_right = float(self._evaluate(expr.right, ctx, indicators, bar_idx))
        prev_left = float(self._evaluate(expr.left, prev_ctx, indicators, bar_idx - 1))
        prev_right = float(self._evaluate(expr.right, prev_ctx, indicators, bar_idx - 1))

        if expr.op == CrossOp.CROSSES_ABOVE:
            return cur_left > cur_right and prev_left <= prev_right
        if expr.op == CrossOp.CROSSES_BELOW:
            return cur_left < cur_right and prev_left >= prev_right

        raise InterpreterError(f"Unknown cross operator: {expr.op}")

    def _build_prev_context(
        self,
        current_ctx: dict[str, float],
        indicators: dict[str, IndicatorValues],
        prev_bar_idx: int,
    ) -> dict[str, float]:
        """Build a context dict for the previous bar (for cross evaluation)."""
        # Start with params (unchanged between bars)
        prev_ctx: dict[str, float] = {}
        for key, val in current_ctx.items():
            if key not in _PRICE_FIELDS and key not in indicators:
                prev_ctx[key] = val

        # We don't have direct access to the previous bar's OHLCV from ctx,
        # but cross expressions typically operate on indicators, not raw prices.
        # For indicator-based crosses, the indicator values at prev_bar_idx suffice.
        # For price-based crosses, we'd need the DataFrame — but that's rare.
        # We populate indicator values at prev_bar_idx.
        for name, iv in indicators.items():
            val = iv.values.iloc[prev_bar_idx]
            prev_ctx[name] = float(val) if pd.notna(val) else float("nan")

        return prev_ctx

    # ------------------------------------------------------------------
    # NaN check
    # ------------------------------------------------------------------

    @staticmethod
    def _any_indicator_nan(
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
    ) -> bool:
        """Return True if any indicator's primary value is NaN at bar_idx."""
        for iv in indicators.values():
            val = iv.values.iloc[bar_idx]
            if pd.isna(val):
                return True
        return False

    # ------------------------------------------------------------------
    # Risk helpers
    # ------------------------------------------------------------------

    def _resolve_max_position(
        self,
        resolved_params: dict[str, float],
        indicators: dict[str, IndicatorValues],
        warmup: int,
    ) -> float:
        """Resolve the max_position risk rule to a percentage value."""
        for rr in self._strategy.risk_rules:
            if rr.name == "max_position":
                # max_position is typically a NumberLit or PercentLit
                ctx: dict[str, float] = dict(resolved_params)
                # Add indicator values at warmup bar for static evaluation
                for name, iv in indicators.items():
                    if warmup < len(iv.values):
                        val = iv.values.iloc[warmup]
                        ctx[name] = float(val) if pd.notna(val) else 0.0
                val_result = self._evaluate(rr.value, ctx, indicators, warmup)
                return float(val_result)
        return _DEFAULT_POSITION_PCT

    def _resolve_risk_value(
        self,
        risk_name: str,
        ctx: dict[str, float],
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
    ) -> float | None:
        """Evaluate a named risk rule at the current bar. Returns None if not defined."""
        for rr in self._strategy.risk_rules:
            if rr.name == risk_name:
                val = self._evaluate(rr.value, ctx, indicators, bar_idx)
                return float(val)
        return None

    def _is_percent_risk(self, risk_name: str) -> bool:
        """Return True if the named risk rule's value is a PercentLit.

        PercentLit evaluation already divides by 100 (e.g. 3% → 0.03),
        so callers must multiply by entry price to get an absolute distance.
        ATR-based rules (e.g. stop_loss: atr * 1.5) are NOT percent — ctx["atr"]
        holds the absolute ATR value, so they produce absolute distances directly.
        """
        for rr in self._strategy.risk_rules:
            if rr.name == risk_name:
                return isinstance(rr.value, PercentLit)
        return False

    # ------------------------------------------------------------------
    # Entry / exit logic
    # ------------------------------------------------------------------

    def _try_entry(
        self,
        simulator: TradeSimulator,
        ctx: dict[str, float],
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
        close_price: float,
        timestamp: Any,
        resolved_params: dict[str, float],
        position_pct: float,
    ) -> None:
        """Evaluate entry rules and open a position on first match."""
        entry_rules = [r for r in self._strategy.rules if r.kind == "entry"]
        for rule in entry_rules:
            try:
                result = self._evaluate(rule.condition, ctx, indicators, bar_idx)
            except InterpreterError:
                continue

            if result:
                sim_dir = (
                    SimDirection.LONG if rule.direction == Direction.LONG else SimDirection.SHORT
                )
                size_usd = simulator.equity * (position_pct / 100.0)

                # Resolve stop/take-profit/trailing as distances from entry
                stop_distance = self._resolve_risk_value("stop_loss", ctx, indicators, bar_idx)
                tp_distance = self._resolve_risk_value("take_profit", ctx, indicators, bar_idx)
                trailing_distance = self._resolve_risk_value(
                    "trailing_stop", ctx, indicators, bar_idx
                )

                # Convert distances to absolute price levels.
                # PercentLit values are already divided by 100 (3% → 0.03),
                # so multiply by close_price to get the actual price distance.
                # ATR-based and numeric rules produce absolute distances directly.
                stop_price: float | None = None
                tp_price: float | None = None

                if stop_distance is not None and not math.isnan(stop_distance):
                    actual_stop_dist = (
                        close_price * stop_distance
                        if self._is_percent_risk("stop_loss")
                        else stop_distance
                    )
                    stop_price = (
                        close_price - actual_stop_dist
                        if sim_dir == SimDirection.LONG
                        else close_price + actual_stop_dist
                    )

                if tp_distance is not None and not math.isnan(tp_distance):
                    actual_tp_dist = (
                        close_price * tp_distance
                        if self._is_percent_risk("take_profit")
                        else tp_distance
                    )
                    tp_price = (
                        close_price + actual_tp_dist
                        if sim_dir == SimDirection.LONG
                        else close_price - actual_tp_dist
                    )

                trailing: float | None = None
                if trailing_distance is not None and not math.isnan(trailing_distance):
                    trailing = (
                        close_price * trailing_distance
                        if self._is_percent_risk("trailing_stop")
                        else trailing_distance
                    )

                simulator.open_position(
                    direction=sim_dir,
                    current_price=close_price,
                    current_time=timestamp,
                    size_usd=size_usd,
                    stop_loss=stop_price,
                    take_profit=tp_price,
                    trailing_stop_distance=trailing,
                )
                return  # First matching entry wins

    def evaluate_current(
        self,
        ohlcv: pd.DataFrame,
        params: dict[str, float] | None = None,
    ) -> tuple[str, float]:
        """Evaluate entry conditions on the last bar only.

        Returns a tuple of (direction, strength) where:
        - direction is ``'long'``, ``'short'``, or ``'flat'``
        - strength is ``+1.0``, ``-1.0``, or ``0.0``

        Requires at least *warmup + 2* bars so that cross expressions
        (which need the previous bar) can be evaluated.
        """
        resolved_params = self._resolve_params(params)
        indicators = self._compute_indicators(ohlcv, resolved_params)
        warmup = self._warmup_period(indicators)
        n_bars = len(ohlcv)

        # Need warmup bars + at least 2 post-warmup bars (for cross expressions)
        if n_bars <= warmup + 1:
            return ("flat", 0.0)

        bar_idx = n_bars - 1

        if self._any_indicator_nan(indicators, bar_idx):
            return ("flat", 0.0)

        row = ohlcv.iloc[bar_idx]
        ctx = self._build_context(row, resolved_params, indicators, bar_idx)

        entry_rules = [r for r in self._strategy.rules if r.kind == "entry"]
        for rule in entry_rules:
            try:
                result = self._evaluate(rule.condition, ctx, indicators, bar_idx)
            except InterpreterError:
                continue

            if result:
                if rule.direction == Direction.LONG:
                    return ("long", 1.0)
                else:
                    return ("short", -1.0)

        return ("flat", 0.0)

    def _try_exit(
        self,
        simulator: TradeSimulator,
        ctx: dict[str, float],
        indicators: dict[str, IndicatorValues],
        bar_idx: int,
        close_price: float,
        timestamp: Any,
        current_direction: Direction,
    ) -> None:
        """Evaluate exit rules for the current direction and close on first match."""
        exit_rules = [
            r for r in self._strategy.rules if r.kind == "exit" and r.direction == current_direction
        ]
        for rule in exit_rules:
            try:
                result = self._evaluate(rule.condition, ctx, indicators, bar_idx)
            except InterpreterError:
                continue

            if result:
                simulator.close_position(close_price, timestamp, "signal")
                return
