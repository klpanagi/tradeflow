"""Compile a parsed Onyx strategy AST into a standalone Python backtest script.

This is an M2T (model-to-text) compiler that transforms a Pydantic
``StrategyDef`` AST into a complete, runnable Python script.  The generated
code depends only on ``pandas``, ``numpy``, and ``ta`` — it does **not**
require the ``onyx_strategy`` package at runtime.
"""

from __future__ import annotations

from tradeflow.errors import CompilationError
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
    IndicatorDef,
    NameRef,
    NumberLit,
    OrExpr,
    ParamDef,
    PercentLit,
    RiskRuleDef,
    RuleDef,
    StrategyDef,
    UnaryMinus,
)

# Re-export operator enums so downstream code can reference them.
_MATH_OPS = set(BinMathOp)
_COMP_OPS = set(CompOp)

# ---------------------------------------------------------------------------
# Indicator → ta library code mapping
# ---------------------------------------------------------------------------

# Which indicators need OHLCV columns beyond just ``close``.
_OHLCV_INDICATORS: set[str] = {"ATR", "VWAP", "Stochastic", "ADX"}

# Map from DSL indicator arg names to the ``ta`` library kwarg names.
_INDICATOR_ARG_MAP: dict[str, dict[str, str]] = {
    "EMA": {"period": "span"},
    "SMA": {"period": "window"},
    "RSI": {"period": "window"},
    "MACD": {"fast": "window_fast", "slow": "window_slow", "signal": "window_sign"},
    "BollingerBands": {"period": "window", "std_dev": "window_dev"},
    "ATR": {"period": "window"},
    "VWAP": {},
    "Stochastic": {"k_period": "window", "d_period": "smooth_window"},
    "ADX": {"period": "window"},
}


# ---------------------------------------------------------------------------
# Expression compiler  (AST → Python source string)
# ---------------------------------------------------------------------------


def _compile_expr(expr: Expr, ctx: str = "current") -> str:
    """Recursively compile an ``Expr`` AST node to a Python expression string.

    Parameters
    ----------
    expr:
        The expression node to compile.
    ctx:
        Either ``"current"`` or ``"prev"`` — controls which bar's indicator
        dict is referenced for ``NameRef`` / ``DotAccess`` look-ups.

    Returns
    -------
    str
        A valid Python expression string.
    """
    if isinstance(expr, NumberLit):
        return str(expr.value)

    if isinstance(expr, PercentLit):
        return str(expr.value / 100.0)

    if isinstance(expr, NameRef):
        # A bare name is either a param reference or a scalar indicator value.
        # At runtime the generated code resolves it via ``params.get(name)``
        # first, then falls back to ``indicators[name]``.
        return f'_resolve("{expr.name}", {ctx}, params)'

    if isinstance(expr, DotAccess):
        # ``base.field`` → indicators["base"]["field"]
        if not isinstance(expr.base, NameRef):
            raise CompilationError(
                f"DotAccess base must be a NameRef, got {type(expr.base).__name__}"
            )
        base_name = expr.base.name
        if len(expr.fields) != 1:
            raise CompilationError(f"DotAccess expects exactly one field, got {expr.fields}")
        field_name = expr.fields[0]
        return f'{ctx}["{base_name}"]["{field_name}"]'

    if isinstance(expr, UnaryMinus):
        return f"-({_compile_expr(expr.operand, ctx)})"

    if isinstance(expr, BinMathExpr):
        left = _compile_expr(expr.left, ctx)
        right = _compile_expr(expr.right, ctx)
        return f"({left} {expr.op.value} {right})"

    if isinstance(expr, CompExpr):
        left = _compile_expr(expr.left, ctx)
        right = _compile_expr(expr.right, ctx)
        return f"({left} {expr.op.value} {right})"

    if isinstance(expr, CrossExpr):
        cur_left = _compile_expr(expr.left, "current")
        cur_right = _compile_expr(expr.right, "current")
        prev_left = _compile_expr(expr.left, "prev")
        prev_right = _compile_expr(expr.right, "prev")
        if expr.op == CrossOp.CROSSES_ABOVE:
            return f"({cur_left} > {cur_right} and {prev_left} <= {prev_right})"
        return f"({cur_left} < {cur_right} and {prev_left} >= {prev_right})"

    if isinstance(expr, AndExpr):
        parts = [_compile_expr(o, ctx) for o in expr.operands]
        return "(" + " and ".join(parts) + ")"

    if isinstance(expr, OrExpr):
        parts = [_compile_expr(o, ctx) for o in expr.operands]
        return "(" + " or ".join(parts) + ")"

    raise CompilationError(f"Unknown expression kind: {type(expr).__name__}")


def _compile_indicator_arg(expr: Expr) -> str:
    """Compile an expression used as an indicator argument.

    Indicator args are evaluated once at compute time using only ``params``,
    not per-bar indicator snapshots.  ``NameRef`` nodes resolve directly
    from the ``params`` dict.
    """
    if isinstance(expr, NumberLit):
        return str(expr.value)

    if isinstance(expr, PercentLit):
        return str(expr.value / 100.0)

    if isinstance(expr, NameRef):
        return f'params["{expr.name}"]'

    if isinstance(expr, UnaryMinus):
        return f"-({_compile_indicator_arg(expr.operand)})"

    if isinstance(expr, BinMathExpr):
        left = _compile_indicator_arg(expr.left)
        right = _compile_indicator_arg(expr.right)
        return f"({left} {expr.op.value} {right})"

    raise CompilationError(f"Unsupported expression in indicator argument: {type(expr).__name__}")


# ---------------------------------------------------------------------------
# Indicator code-gen helpers
# ---------------------------------------------------------------------------


def _compile_indicator_computation(ind: IndicatorDef) -> str:
    """Return Python source lines that compute a single indicator.

    The generated code populates ``indicators[ind.name]`` with either a
    scalar ``float`` (for simple indicators like EMA) or a ``dict`` of
    named properties (for composite indicators like MACD).
    """
    name = ind.indicator  # e.g. "EMA", "MACD"
    alias = ind.name  # user-chosen name, e.g. "fast_ema"

    arg_parts: list[str] = []
    for arg in ind.args:
        arg_parts.append(f'"{arg.name}": {_compile_indicator_arg(arg.value)}')
    args_dict = "{" + ", ".join(arg_parts) + "}" if arg_parts else "{}"

    lines: list[str] = []
    lines.append(
        f"    # --- {alias} = {name}({', '.join(a.name + '=' + _compile_indicator_arg(a.value) for a in ind.args)}) ---"
    )

    if name == "EMA":
        lines.append(f"    _args = {args_dict}")
        lines.append(
            f'    result["{alias}"] = close.ewm(span=int(_args.get("period", 21)), adjust=False).mean()'
        )

    elif name == "SMA":
        lines.append(f"    _args = {args_dict}")
        lines.append(
            f'    result["{alias}"] = close.rolling(window=int(_args.get("period", 20))).mean()'
        )

    elif name == "RSI":
        lines.append(f"    _args = {args_dict}")
        lines.append(
            '    _rsi_ind = ta.momentum.RSIIndicator(close, window=int(_args.get("period", 14)))'
        )
        lines.append(f'    result["{alias}"] = _rsi_ind.rsi()')

    elif name == "MACD":
        lines.append(f"    _args = {args_dict}")
        lines.append("    _macd_ind = ta.trend.MACD(")
        lines.append("        close,")
        lines.append('        window_fast=int(_args.get("fast", 12)),')
        lines.append('        window_slow=int(_args.get("slow", 26)),')
        lines.append('        window_sign=int(_args.get("signal", 9)),')
        lines.append("    )")
        lines.append(f'    result["{alias}"] = {{')
        lines.append('        "line": _macd_ind.macd(),')
        lines.append('        "signal_line": _macd_ind.macd_signal(),')
        lines.append('        "histogram": _macd_ind.macd_diff(),')
        lines.append("    }")

    elif name == "BollingerBands":
        lines.append(f"    _args = {args_dict}")
        lines.append('    _bb_period = int(_args.get("period", 20))')
        lines.append('    _bb_std = float(_args.get("std_dev", 2.0))')
        lines.append("    _bb_sma = close.rolling(window=_bb_period).mean()")
        lines.append("    _bb_rolling_std = close.rolling(window=_bb_period).std()")
        lines.append("    _bb_upper = _bb_sma + _bb_std * _bb_rolling_std")
        lines.append("    _bb_lower = _bb_sma - _bb_std * _bb_rolling_std")
        lines.append("    _bb_pctb = (close - _bb_lower) / (_bb_upper - _bb_lower)")
        lines.append(f'    result["{alias}"] = {{')
        lines.append('        "upper": _bb_upper,')
        lines.append('        "middle": _bb_sma,')
        lines.append('        "lower": _bb_lower,')
        lines.append('        "percent_b": _bb_pctb,')
        lines.append("    }")

    elif name == "ATR":
        lines.append(f"    _args = {args_dict}")
        lines.append(
            '    _atr_ind = ta.volatility.AverageTrueRange(high, low, close, window=int(_args.get("period", 14)))'
        )
        lines.append(f'    result["{alias}"] = _atr_ind.average_true_range()')

    elif name == "VWAP":
        lines.append("    _tp = (high + low + close) / 3.0")
        lines.append("    _cum_tp_vol = (_tp * volume).cumsum()")
        lines.append("    _cum_vol = volume.cumsum()")
        lines.append(f'    result["{alias}"] = _cum_tp_vol / _cum_vol')

    elif name == "Stochastic":
        lines.append(f"    _args = {args_dict}")
        lines.append("    _stoch_ind = ta.momentum.StochasticOscillator(")
        lines.append("        high, low, close,")
        lines.append('        window=int(_args.get("k_period", 14)),')
        lines.append('        smooth_window=int(_args.get("d_period", 3)),')
        lines.append("    )")
        lines.append(f'    result["{alias}"] = {{')
        lines.append('        "k": _stoch_ind.stoch(),')
        lines.append('        "d": _stoch_ind.stoch_signal(),')
        lines.append("    }")

    elif name == "ADX":
        lines.append(f"    _args = {args_dict}")
        lines.append(
            '    _adx_ind = ta.trend.ADXIndicator(high, low, close, window=int(_args.get("period", 14)))'
        )
        lines.append(f'    result["{alias}"] = {{')
        lines.append('        "value": _adx_ind.adx(),')
        lines.append('        "plus_di": _adx_ind.adx_pos(),')
        lines.append('        "minus_di": _adx_ind.adx_neg(),')
        lines.append("    }")

    else:
        raise CompilationError(f"Unknown indicator type: {name}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Rule compilation helpers
# ---------------------------------------------------------------------------


def _rules_for(rules: list[RuleDef], kind: str, direction: Direction) -> list[RuleDef]:
    """Filter rules by kind (entry/exit) and direction."""
    return [r for r in rules if r.kind == kind and r.direction == direction]


def _compile_rule_function(
    func_name: str,
    rules: list[RuleDef],
) -> str:
    """Generate a rule evaluation function.

    The function signature is::

        def <func_name>(current, prev, params) -> bool

    where ``current`` and ``prev`` are dicts mapping indicator names to
    their values at the current and previous bars.
    """
    lines: list[str] = []
    lines.append(f"def {func_name}(current, prev, params):")

    if not rules:
        lines.append("    return False")
        return "\n".join(lines)

    # Combine multiple rules for the same kind/direction with OR.
    conditions = [_compile_expr(r.condition) for r in rules]
    if len(conditions) == 1:
        lines.append(f"    return {conditions[0]}")
    else:
        lines.append("    return (")
        for i, cond in enumerate(conditions):
            suffix = "" if i == len(conditions) - 1 else " or"
            lines.append(f"        {cond}{suffix}")
        lines.append("    )")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Risk rule compilation
# ---------------------------------------------------------------------------


def _compile_risk_value(risk_rules: list[RiskRuleDef], name: str) -> str | None:
    """Return the compiled expression for a named risk rule, or ``None``."""
    for rr in risk_rules:
        if rr.name == name:
            return _compile_expr(rr.value)
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compile_to_python(strategy: StrategyDef) -> str:
    """Compile a ``StrategyDef`` AST into a standalone Python backtest script.

    The returned string is a complete, runnable Python program that:

    1. Loads OHLCV data from a CSV file.
    2. Computes all indicators defined in the strategy.
    3. Evaluates entry/exit rules bar-by-bar.
    4. Simulates trades with risk management (stop-loss, take-profit,
       trailing stop, position sizing, max drawdown).
    5. Prints backtest results to stdout.

    Parameters
    ----------
    strategy:
        The parsed strategy AST.

    Returns
    -------
    str
        A complete Python script as a string.

    Raises
    ------
    CompilationError
        If the AST contains constructs that cannot be compiled.
    """
    sections: list[str] = []

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    sections.append(_emit_header(strategy))

    # ------------------------------------------------------------------
    # Imports
    # ------------------------------------------------------------------
    sections.append(_emit_imports(strategy))

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    sections.append(_emit_params(strategy.params))

    # ------------------------------------------------------------------
    # Resolve helper
    # ------------------------------------------------------------------
    sections.append(_emit_resolve_helper())

    # ------------------------------------------------------------------
    # compute_indicators
    # ------------------------------------------------------------------
    sections.append(_emit_compute_indicators(strategy))

    # ------------------------------------------------------------------
    # Rule functions
    # ------------------------------------------------------------------
    entry_long = _rules_for(strategy.rules, "entry", Direction.LONG)
    entry_short = _rules_for(strategy.rules, "entry", Direction.SHORT)
    exit_long = _rules_for(strategy.rules, "exit", Direction.LONG)
    exit_short = _rules_for(strategy.rules, "exit", Direction.SHORT)

    sections.append(_compile_rule_function("evaluate_entry_long", entry_long))
    sections.append(_compile_rule_function("evaluate_entry_short", entry_short))
    sections.append(_compile_rule_function("evaluate_exit_long", exit_long))
    sections.append(_compile_rule_function("evaluate_exit_short", exit_short))

    # ------------------------------------------------------------------
    # run_backtest
    # ------------------------------------------------------------------
    sections.append(_emit_run_backtest(strategy))

    # ------------------------------------------------------------------
    # __main__ block
    # ------------------------------------------------------------------
    sections.append(_emit_main_block(strategy))

    return "\n\n".join(sections) + "\n"


# ======================================================================
# Private section emitters
# ======================================================================


def _emit_header(strategy: StrategyDef) -> str:
    return (
        f'"""\n'
        f"Auto-generated backtest script for strategy: {strategy.name}\n"
        f"Coin: {strategy.coin}  |  Timeframe: {strategy.timeframe}\n"
        f"\n"
        f"Generated by onyx-strategy compiler.  This script is standalone\n"
        f"and depends only on pandas, numpy, and ta.\n"
        f'"""\n'
    )


def _emit_imports(strategy: StrategyDef) -> str:
    lines = [
        "import sys",
        "from datetime import datetime",
        "",
        "import numpy as np",
        "import pandas as pd",
        "import ta.momentum",
        "import ta.trend",
        "import ta.volatility",
    ]
    return "\n".join(lines)


def _emit_params(params: list[ParamDef]) -> str:
    lines = ["# Strategy parameters"]
    lines.append("PARAMS = {")
    for p in params:
        value = p.value / 100.0 if p.is_percent else p.value
        # Keep integer-valued floats as ints for readability.
        if value == int(value) and not p.is_percent:
            lines.append(f'    "{p.name}": {int(value)},')
        else:
            lines.append(f'    "{p.name}": {value},')
    lines.append("}")
    return "\n".join(lines)


def _emit_resolve_helper() -> str:
    """Emit the ``_resolve`` helper used by compiled NameRef expressions."""
    return (
        "def _resolve(name, indicators, params):\n"
        '    """Resolve a name: params first, then scalar indicator values."""\n'
        "    if name in params:\n"
        "        return params[name]\n"
        "    val = indicators.get(name)\n"
        "    if val is None:\n"
        '        raise KeyError(f"Undefined reference: {name}")\n'
        "    return val"
    )


def _emit_compute_indicators(strategy: StrategyDef) -> str:
    needs_ohlcv = any(ind.indicator in _OHLCV_INDICATORS for ind in strategy.indicators)

    lines: list[str] = []
    lines.append("def compute_indicators(df, params):")
    lines.append('    """Compute all indicators and return a dict of pd.Series / dicts."""')
    lines.append('    close = df["Close"]')
    if needs_ohlcv:
        lines.append('    high = df["High"]')
        lines.append('    low = df["Low"]')
        if any(ind.indicator == "VWAP" for ind in strategy.indicators):
            lines.append('    volume = df["Volume"]')
    lines.append("    result = {}")

    for ind in strategy.indicators:
        lines.append("")
        lines.append(_compile_indicator_computation(ind))

    lines.append("")
    lines.append("    return result")
    return "\n".join(lines)


def _emit_run_backtest(strategy: StrategyDef) -> str:
    """Emit the ``run_backtest`` function."""
    # Pre-compile risk rule expressions.
    stop_loss_expr = _compile_risk_value(strategy.risk_rules, "stop_loss")
    take_profit_expr = _compile_risk_value(strategy.risk_rules, "take_profit")
    trailing_stop_expr = _compile_risk_value(strategy.risk_rules, "trailing_stop")
    max_position_expr = _compile_risk_value(strategy.risk_rules, "max_position")
    max_drawdown_expr = _compile_risk_value(strategy.risk_rules, "max_drawdown")

    lines: list[str] = []
    lines.append("def run_backtest(df, initial_equity=10000.0):")
    lines.append('    """Run the strategy backtest on OHLCV DataFrame."""')
    lines.append("    params = PARAMS.copy()")
    lines.append("    indicators = compute_indicators(df, params)")
    lines.append("")
    lines.append("    equity = initial_equity")
    lines.append("    peak_equity = initial_equity")
    lines.append(
        "    position = None  # None | {'direction', 'entry_price', 'size', 'sl', 'tp', 'trail_dist', 'trail_price'}"
    )
    lines.append("    trades = []")
    lines.append("    equity_curve = []")
    lines.append("")
    lines.append("    n = len(df)")
    lines.append("    for i in range(1, n):")
    lines.append("        price = float(df['Close'].iloc[i])")
    lines.append("        ts = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else i")
    lines.append("")

    # Build current/prev indicator snapshots.
    lines.append("        # Build indicator snapshots for current and previous bar")
    lines.append("        current = {}")
    lines.append("        prev = {}")
    lines.append("        for key, val in indicators.items():")
    lines.append("            if isinstance(val, dict):")
    lines.append(
        "                current[key] = {k: (float(v.iloc[i]) if hasattr(v, 'iloc') else v) for k, v in val.items()}"
    )
    lines.append(
        "                prev[key] = {k: (float(v.iloc[i - 1]) if hasattr(v, 'iloc') else v) for k, v in val.items()}"
    )
    lines.append("            else:")
    lines.append(
        "                current[key] = float(val.iloc[i]) if hasattr(val, 'iloc') else val"
    )
    lines.append(
        "                prev[key] = float(val.iloc[i - 1]) if hasattr(val, 'iloc') else val"
    )
    lines.append("")

    # Skip bars with NaN indicators.
    lines.append("        # Skip bars where indicators are not yet available")
    lines.append("        has_nan = False")
    lines.append("        for key, val in current.items():")
    lines.append("            if isinstance(val, dict):")
    lines.append(
        "                if any(np.isnan(v) for v in val.values() if isinstance(v, float)):"
    )
    lines.append("                    has_nan = True")
    lines.append("                    break")
    lines.append("            elif isinstance(val, float) and np.isnan(val):")
    lines.append("                has_nan = True")
    lines.append("                break")
    lines.append("        if has_nan:")
    lines.append("            equity_curve.append((ts, equity))")
    lines.append("            continue")
    lines.append("")

    # Max drawdown check.
    if max_drawdown_expr is not None:
        lines.append(f"        max_dd_pct = {max_drawdown_expr}")
        lines.append("        if peak_equity > 0:")
        lines.append("            current_dd = ((peak_equity - equity) / peak_equity) * 100.0")
        lines.append("            if current_dd >= max_dd_pct:")
        lines.append("                # Max drawdown breached — close position and stop trading")
        lines.append("                if position is not None:")
        lines.append("                    pnl = _calc_pnl(position, price)")
        lines.append("                    equity += pnl")
        lines.append(
            "                    trades.append(_make_trade(position, price, ts, 'max_drawdown', pnl))"
        )
        lines.append("                    position = None")
        lines.append("                equity_curve.append((ts, equity))")
        lines.append("                continue")
        lines.append("")

    # Check stops on existing position.
    lines.append("        # Check stops on existing position")
    lines.append("        if position is not None:")
    lines.append("            closed = _check_stops(position, price, ts, trades)")
    lines.append("            if closed is not None:")
    lines.append("                equity += closed")
    lines.append("                if equity > peak_equity:")
    lines.append("                    peak_equity = equity")
    lines.append("                position = None")
    lines.append("                equity_curve.append((ts, equity))")
    lines.append("                continue")
    lines.append("")

    # Evaluate exit rules.
    lines.append("        # Evaluate exit rules")
    lines.append("        if position is not None:")
    lines.append("            should_exit = False")
    lines.append("            if position['direction'] == 'long':")
    lines.append("                should_exit = evaluate_exit_long(current, prev, params)")
    lines.append("            else:")
    lines.append("                should_exit = evaluate_exit_short(current, prev, params)")
    lines.append("            if should_exit:")
    lines.append("                pnl = _calc_pnl(position, price)")
    lines.append("                equity += pnl")
    lines.append("                if equity > peak_equity:")
    lines.append("                    peak_equity = equity")
    lines.append("                trades.append(_make_trade(position, price, ts, 'signal', pnl))")
    lines.append("                position = None")
    lines.append("                equity_curve.append((ts, equity))")
    lines.append("                continue")
    lines.append("")

    # Evaluate entry rules.
    lines.append("        # Evaluate entry rules")
    lines.append("        if position is None:")
    lines.append("            direction = None")
    lines.append("            if evaluate_entry_long(current, prev, params):")
    lines.append("                direction = 'long'")
    lines.append("            elif evaluate_entry_short(current, prev, params):")
    lines.append("                direction = 'short'")
    lines.append("")
    lines.append("            if direction is not None:")

    # Position sizing.
    if max_position_expr is not None:
        lines.append(f"                size = equity * ({max_position_expr} / 100.0)")
    else:
        lines.append("                size = equity * 0.1  # default 10% position")

    # Risk levels.
    lines.append("                sl = None")
    lines.append("                tp = None")
    lines.append("                trail_dist = None")

    if stop_loss_expr is not None:
        lines.append(f"                _sl_dist = {stop_loss_expr}")
        lines.append("                if direction == 'long':")
        lines.append("                    sl = price - _sl_dist")
        lines.append("                else:")
        lines.append("                    sl = price + _sl_dist")

    if take_profit_expr is not None:
        lines.append(f"                _tp_dist = {take_profit_expr}")
        lines.append("                if direction == 'long':")
        lines.append("                    tp = price + _tp_dist")
        lines.append("                else:")
        lines.append("                    tp = price - _tp_dist")

    if trailing_stop_expr is not None:
        lines.append(f"                trail_dist = {trailing_stop_expr}")

    lines.append("                position = {")
    lines.append("                    'direction': direction,")
    lines.append("                    'entry_price': price,")
    lines.append("                    'size': size,")
    lines.append("                    'sl': sl,")
    lines.append("                    'tp': tp,")
    lines.append("                    'trail_dist': trail_dist,")
    lines.append("                    'trail_price': None,")
    lines.append("                    'entry_time': ts,")
    lines.append("                    'entry_bar': i,")
    lines.append("                }")
    lines.append("")
    lines.append("        equity_curve.append((ts, equity))")
    lines.append("")

    # Close any remaining position at the end.
    lines.append("    # Close any remaining position at last bar")
    lines.append("    if position is not None:")
    lines.append("        final_price = float(df['Close'].iloc[-1])")
    lines.append(
        "        final_ts = df.index[-1] if isinstance(df.index, pd.DatetimeIndex) else n - 1"
    )
    lines.append("        pnl = _calc_pnl(position, final_price)")
    lines.append("        equity += pnl")
    lines.append(
        "        trades.append(_make_trade(position, final_price, final_ts, 'end_of_data', pnl))"
    )
    lines.append("")
    lines.append("    return _build_results(initial_equity, equity, trades, equity_curve)")
    return "\n".join(lines)


def _emit_main_block(strategy: StrategyDef) -> str:
    lines: list[str] = []

    # Helper functions used by run_backtest.
    lines.append("# ---------------------------------------------------------------------------")
    lines.append("# Trade simulation helpers")
    lines.append("# ---------------------------------------------------------------------------")
    lines.append("")
    lines.append("def _calc_pnl(position, exit_price):")
    lines.append('    """Calculate PnL for closing a position."""')
    lines.append("    if position['direction'] == 'long':")
    lines.append(
        "        pnl_pct = (exit_price - position['entry_price']) / position['entry_price']"
    )
    lines.append("    else:")
    lines.append(
        "        pnl_pct = (position['entry_price'] - exit_price) / position['entry_price']"
    )
    lines.append("    return pnl_pct * position['size']")
    lines.append("")
    lines.append("")
    lines.append("def _make_trade(position, exit_price, exit_time, reason, pnl):")
    lines.append('    """Create a trade record dict."""')
    lines.append("    return {")
    lines.append("        'direction': position['direction'],")
    lines.append("        'entry_price': position['entry_price'],")
    lines.append("        'exit_price': exit_price,")
    lines.append("        'size': position['size'],")
    lines.append("        'pnl': pnl,")
    lines.append("        'entry_time': position['entry_time'],")
    lines.append("        'exit_time': exit_time,")
    lines.append("        'exit_reason': reason,")
    lines.append("    }")
    lines.append("")
    lines.append("")
    lines.append("def _check_stops(position, price, ts, trades):")
    lines.append(
        '    """Check stop-loss, take-profit, and trailing stop.  Returns PnL if closed, else None."""'
    )
    lines.append("    # Update trailing stop")
    lines.append("    if position['trail_dist'] is not None:")
    lines.append("        if position['direction'] == 'long':")
    lines.append("            new_stop = price - position['trail_dist']")
    lines.append(
        "            if position['trail_price'] is None or new_stop > position['trail_price']:"
    )
    lines.append("                position['trail_price'] = new_stop")
    lines.append("        else:")
    lines.append("            new_stop = price + position['trail_dist']")
    lines.append(
        "            if position['trail_price'] is None or new_stop < position['trail_price']:"
    )
    lines.append("                position['trail_price'] = new_stop")
    lines.append("")
    lines.append("    if position['direction'] == 'long':")
    lines.append("        if position['sl'] is not None and price <= position['sl']:")
    lines.append("            pnl = _calc_pnl(position, position['sl'])")
    lines.append(
        "            trades.append(_make_trade(position, position['sl'], ts, 'stop_loss', pnl))"
    )
    lines.append("            return pnl")
    lines.append(
        "        if position['trail_price'] is not None and price <= position['trail_price']:"
    )
    lines.append("            pnl = _calc_pnl(position, position['trail_price'])")
    lines.append(
        "            trades.append(_make_trade(position, position['trail_price'], ts, 'trailing_stop', pnl))"
    )
    lines.append("            return pnl")
    lines.append("        if position['tp'] is not None and price >= position['tp']:")
    lines.append("            pnl = _calc_pnl(position, position['tp'])")
    lines.append(
        "            trades.append(_make_trade(position, position['tp'], ts, 'take_profit', pnl))"
    )
    lines.append("            return pnl")
    lines.append("    else:")
    lines.append("        if position['sl'] is not None and price >= position['sl']:")
    lines.append("            pnl = _calc_pnl(position, position['sl'])")
    lines.append(
        "            trades.append(_make_trade(position, position['sl'], ts, 'stop_loss', pnl))"
    )
    lines.append("            return pnl")
    lines.append(
        "        if position['trail_price'] is not None and price >= position['trail_price']:"
    )
    lines.append("            pnl = _calc_pnl(position, position['trail_price'])")
    lines.append(
        "            trades.append(_make_trade(position, position['trail_price'], ts, 'trailing_stop', pnl))"
    )
    lines.append("            return pnl")
    lines.append("        if position['tp'] is not None and price <= position['tp']:")
    lines.append("            pnl = _calc_pnl(position, position['tp'])")
    lines.append(
        "            trades.append(_make_trade(position, position['tp'], ts, 'take_profit', pnl))"
    )
    lines.append("            return pnl")
    lines.append("    return None")
    lines.append("")
    lines.append("")
    lines.append("def _build_results(initial_equity, final_equity, trades, equity_curve):")
    lines.append('    """Compute backtest metrics from trade history."""')
    lines.append("    total = len(trades)")
    lines.append("    if total == 0:")
    lines.append("        return {")
    lines.append("            'initial_equity': initial_equity,")
    lines.append("            'final_equity': final_equity,")
    lines.append("            'total_return_pct': 0.0,")
    lines.append("            'total_trades': 0,")
    lines.append("            'win_rate': 0.0,")
    lines.append("            'max_drawdown_pct': 0.0,")
    lines.append("            'sharpe_ratio': 0.0,")
    lines.append("            'profit_factor': 0.0,")
    lines.append("            'trades': [],")
    lines.append("            'equity_curve': equity_curve,")
    lines.append("        }")
    lines.append("")
    lines.append("    total_return = ((final_equity - initial_equity) / initial_equity) * 100")
    lines.append("    winners = [t for t in trades if t['pnl'] > 0]")
    lines.append("    losers = [t for t in trades if t['pnl'] <= 0]")
    lines.append("    win_rate = len(winners) / total if total > 0 else 0.0")
    lines.append("")
    lines.append("    # Max drawdown")
    lines.append("    max_dd = 0.0")
    lines.append("    peak = initial_equity")
    lines.append("    for _, eq in equity_curve:")
    lines.append("        if eq > peak:")
    lines.append("            peak = eq")
    lines.append("        dd = ((peak - eq) / peak) * 100 if peak > 0 else 0.0")
    lines.append("        if dd > max_dd:")
    lines.append("            max_dd = dd")
    lines.append("")
    lines.append("    # Sharpe ratio")
    lines.append("    returns = [t['pnl'] / t['size'] for t in trades if t['size'] > 0]")
    lines.append("    avg_ret = np.mean(returns) if returns else 0.0")
    lines.append("    std_ret = np.std(returns, ddof=1) if len(returns) > 1 else 0.0")
    lines.append("    sharpe = (avg_ret / std_ret) * np.sqrt(252) if std_ret > 0 else 0.0")
    lines.append("")
    lines.append("    # Profit factor")
    lines.append("    gross_profit = sum(t['pnl'] for t in winners) if winners else 0.0")
    lines.append("    gross_loss = abs(sum(t['pnl'] for t in losers)) if losers else 0.0")
    lines.append("    pf = gross_profit / gross_loss if gross_loss > 0 else 99.99")
    lines.append("")
    lines.append("    return {")
    lines.append("        'initial_equity': initial_equity,")
    lines.append("        'final_equity': round(final_equity, 2),")
    lines.append("        'total_return_pct': round(total_return, 4),")
    lines.append("        'total_trades': total,")
    lines.append("        'winning_trades': len(winners),")
    lines.append("        'losing_trades': len(losers),")
    lines.append("        'win_rate': round(win_rate, 4),")
    lines.append("        'max_drawdown_pct': round(max_dd, 4),")
    lines.append("        'sharpe_ratio': round(float(sharpe), 4),")
    lines.append("        'profit_factor': round(float(pf), 4),")
    lines.append("        'trades': trades,")
    lines.append("        'equity_curve': equity_curve,")
    lines.append("    }")
    lines.append("")
    lines.append("")

    # __main__ block.
    lines.append('if __name__ == "__main__":')
    lines.append("    if len(sys.argv) < 2:")
    lines.append(f'        print("Usage: python {strategy.name.lower()}_backtest.py <ohlcv.csv>")')
    lines.append("        sys.exit(1)")
    lines.append("")
    lines.append("    csv_path = sys.argv[1]")
    lines.append("    print(f'Loading data from {csv_path}...')")
    lines.append("    df = pd.read_csv(csv_path, parse_dates=True, index_col=0)")
    lines.append("")
    lines.append("    # Ensure standard column names")
    lines.append("    col_map = {c.lower(): c for c in df.columns}")
    lines.append("    rename = {}")
    lines.append(
        "    for std, lower in [('Open', 'open'), ('High', 'high'), ('Low', 'low'), ('Close', 'close'), ('Volume', 'volume')]:"
    )
    lines.append("        if std not in df.columns and lower in col_map:")
    lines.append("            rename[col_map[lower]] = std")
    lines.append("    if rename:")
    lines.append("        df = df.rename(columns=rename)")
    lines.append("")
    lines.append(f'    print(f"Running backtest: {strategy.name}")')
    lines.append(f'    print(f"Coin: {strategy.coin}  |  Timeframe: {strategy.timeframe}")')
    lines.append("    print(f'Data: {len(df)} bars')")
    lines.append("    print()")
    lines.append("")
    lines.append("    results = run_backtest(df)")
    lines.append("")
    lines.append("    print('=== Backtest Results ===')")
    lines.append("    print(f\"Initial equity:  ${results['initial_equity']:,.2f}\")")
    lines.append("    print(f\"Final equity:    ${results['final_equity']:,.2f}\")")
    lines.append("    print(f\"Total return:    {results['total_return_pct']:.2f}%\")")
    lines.append("    print(f\"Total trades:    {results['total_trades']}\")")
    lines.append("    if results['total_trades'] > 0:")
    lines.append("        print(f\"Win rate:        {results['win_rate'] * 100:.1f}%\")")
    lines.append("        print(f\"Max drawdown:    {results['max_drawdown_pct']:.2f}%\")")
    lines.append("        print(f\"Sharpe ratio:    {results['sharpe_ratio']:.4f}\")")
    lines.append("        print(f\"Profit factor:   {results['profit_factor']:.4f}\")")

    return "\n".join(lines)


def compile_to_ccxt(
    strategy: StrategyDef,
    output_path: str | None = None,
) -> str:
    """Generate a standalone CCXT live-trading bot script from a strategy.

    The generated script has no runtime dependency on the tradeflow package.
    It imports ccxt, asyncio, pandas, and python-dotenv only.

    Args:
        strategy: Parsed and validated StrategyDef AST.
        output_path: If given, write the script to this path.

    Returns:
        The generated Python source code as a string.
    """
    coin = strategy.coin
    tf = strategy.timeframe
    name = strategy.name

    lines: list[str] = []
    lines.append('"""')
    lines.append(f"Auto-generated CCXT live bot for strategy: {name}")
    lines.append(f"Coin: {coin}  |  Timeframe: {tf}")
    lines.append('"""')
    lines.append("from __future__ import annotations")
    lines.append("")
    lines.append("import asyncio")
    lines.append("import os")
    lines.append("import sys")
    lines.append("")
    lines.append("import ccxt.async_support as ccxt")
    lines.append("import pandas as pd")
    lines.append("")
    lines.append("try:")
    lines.append("    from dotenv import load_dotenv")
    lines.append("    load_dotenv()")
    lines.append("except ImportError:")
    lines.append("    pass")
    lines.append("")
    lines.append(f'EXCHANGE_ID = "{strategy.coin.lower()}"')
    lines.append(f'SYMBOL = "{coin}/USDT"')
    lines.append(f'TIMEFRAME = "{tf}"')
    lines.append("POLL_INTERVAL = 60")
    lines.append("POSITION_SIZE_PCT = 10.0")
    lines.append("INITIAL_EQUITY = 10_000.0")
    lines.append("")
    lines.append("API_KEY = os.environ.get('EXCHANGE_API_KEY', '')")
    lines.append("API_SECRET = os.environ.get('EXCHANGE_API_SECRET', '')")
    lines.append("")
    lines.append("")
    lines.append("async def fetch_ohlcv(exchange: ccxt.Exchange, limit: int = 300) -> pd.DataFrame:")
    lines.append("    raw = await exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=limit)")
    lines.append("    df = pd.DataFrame(raw, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])")
    lines.append("    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)")
    lines.append("    return df.set_index('timestamp').astype(float)")
    lines.append("")
    lines.append("")
    lines.append("def compute_signal(df: pd.DataFrame) -> str:")
    lines.append("    # TODO: implement indicator computation and entry/exit logic")
    lines.append("    # Indicators declared in strategy:")
    for ind in strategy.indicators:
        lines.append(f"    #   {ind.alias} = {ind.kind}({', '.join(f'{a.name}: {a.value}' for a in ind.args)})")
    lines.append("    # Entry rules:")
    for rule in strategy.rules:
        if rule.kind == "entry":
            lines.append(f"    #   entry {rule.direction.value} when <condition>")
    lines.append("    return 'flat'")
    lines.append("")
    lines.append("")
    lines.append("async def main() -> None:")
    lines.append("    exchange = ccxt.binance({'apiKey': API_KEY, 'secret': API_SECRET})")
    lines.append("    await exchange.load_markets()")
    lines.append(f'    print(f"Bot started: {name} | {{SYMBOL}} {{TIMEFRAME}}")')
    lines.append("    try:")
    lines.append("        while True:")
    lines.append("            df = await fetch_ohlcv(exchange)")
    lines.append("            signal = compute_signal(df)")
    lines.append("            print(f'Signal: {signal}')")
    lines.append("            await asyncio.sleep(POLL_INTERVAL)")
    lines.append("    finally:")
    lines.append("        await exchange.close()")
    lines.append("")
    lines.append("")
    lines.append('if __name__ == "__main__":')
    lines.append("    asyncio.run(main())")

    code = "\n".join(lines)
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(code)
    return code
