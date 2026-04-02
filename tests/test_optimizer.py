"""Tests for the optimizer (sweep + Monte Carlo)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from tradeflow.grammar import parse_strategy
from tradeflow.interpreter.engine import StrategyInterpreter
from tradeflow.interpreter.simulator import (
    BacktestMetrics,
    BacktestResult,
    ClosedTrade,
)
from tradeflow.model.ast import transform
from tradeflow.optimizer.monte_carlo import MonteCarloSimulator, MonteCarloStats
from tradeflow.optimizer.sweep import ParamRange, ParameterSweep, SweepResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_backtest_result(
    *,
    initial_equity: float = 10000.0,
    final_equity: float = 11000.0,
    trades: list[ClosedTrade] | None = None,
) -> BacktestResult:
    """Create a BacktestResult with sensible defaults."""
    if trades is None:
        trades = _make_sample_trades()

    total = len(trades)
    winners = [t for t in trades if t.pnl_usd > 0]
    losers = [t for t in trades if t.pnl_usd <= 0]

    metrics = BacktestMetrics(
        initial_equity=initial_equity,
        final_equity=final_equity,
        total_return_pct=((final_equity - initial_equity) / initial_equity) * 100,
        total_trades=total,
        winning_trades=len(winners),
        losing_trades=len(losers),
        win_rate=len(winners) / total if total > 0 else 0.0,
        avg_win_pct=float(np.mean([t.pnl_pct * 100 for t in winners])) if winners else 0.0,
        avg_loss_pct=float(np.mean([abs(t.pnl_pct) * 100 for t in losers])) if losers else 0.0,
        max_drawdown_pct=5.0,
        sharpe_ratio=1.5,
        profit_factor=2.0,
        avg_bars_held=10.0,
        max_consecutive_wins=3,
        max_consecutive_losses=2,
        expectancy=0.5,
    )

    now = datetime(2025, 1, 1)
    equity_curve = [(now + timedelta(hours=i), initial_equity + i * 10) for i in range(total)]

    return BacktestResult(
        metrics=metrics,
        trades=trades,
        equity_curve=equity_curve,
    )


def _make_sample_trades(n: int = 10) -> list[ClosedTrade]:
    """Create a list of sample trades with mixed PnL."""
    trades = []
    base_time = datetime(2025, 1, 1)
    for i in range(n):
        pnl = 50.0 if i % 3 != 0 else -30.0  # 2/3 winners
        trades.append(
            ClosedTrade(
                direction="long",
                entry_price=100.0 + i,
                exit_price=100.0 + i + (pnl / 10),
                size_usd=1000.0,
                pnl_usd=pnl,
                pnl_pct=pnl / 1000.0,
                entry_time=base_time + timedelta(hours=i * 2),
                exit_time=base_time + timedelta(hours=i * 2 + 1),
                exit_reason="signal",
                bars_held=5,
            )
        )
    return trades


# ---------------------------------------------------------------------------
# ParamRange
# ---------------------------------------------------------------------------


class TestParamRange:
    """Test ParamRange value generation."""

    def test_from_range_generates_correct_values(self) -> None:
        pr = ParamRange.from_range("period", 10, 30, 10)
        assert pr.name == "period"
        assert pr.values == [10, 20, 30]

    def test_from_range_float_step(self) -> None:
        pr = ParamRange.from_range("factor", 1.0, 2.0, 0.5)
        assert pr.name == "factor"
        assert len(pr.values) == 3
        assert pr.values[0] == pytest.approx(1.0)
        assert pr.values[1] == pytest.approx(1.5)
        assert pr.values[2] == pytest.approx(2.0)

    def test_from_list(self) -> None:
        pr = ParamRange.from_list("mode", [1, 5, 10, 20])
        assert pr.name == "mode"
        assert pr.values == [1, 5, 10, 20]


# ---------------------------------------------------------------------------
# ParameterSweep
# ---------------------------------------------------------------------------


class TestParameterSweep:
    """Test grid and random search parameter optimization."""

    def test_grid_search_produces_results(self) -> None:
        """Grid search should produce results for all combinations."""
        results_by_params: dict[tuple, BacktestResult] = {}

        def run_fn(params: dict[str, float]) -> BacktestResult:
            key = tuple(sorted(params.items()))
            if key not in results_by_params:
                # Vary final equity based on params
                final_eq = 10000.0 + params.get("period", 10) * 10
                results_by_params[key] = _make_backtest_result(final_equity=final_eq)
            return results_by_params[key]

        sweep = ParameterSweep(
            run_fn=run_fn,
            param_ranges=[ParamRange.from_list("period", [10, 20, 30])],
            maximize="total_return_pct",
        )
        result = sweep.run()
        assert isinstance(result, SweepResult)
        assert result.tested_combinations == 3
        assert result.total_combinations == 3
        assert len(result.all_results) == 3

    def test_random_search_limits_combinations(self) -> None:
        """Random search should limit to max_combinations."""

        def run_fn(params: dict[str, float]) -> BacktestResult:
            final_eq = 10000.0 + params.get("a", 0) * 10
            return _make_backtest_result(final_equity=final_eq)

        sweep = ParameterSweep(
            run_fn=run_fn,
            param_ranges=[
                ParamRange.from_list("a", list(range(10))),
                ParamRange.from_list("b", list(range(10))),
            ],
            maximize="total_return_pct",
            max_combinations=5,
        )
        result = sweep.run()
        assert result.total_combinations == 100
        assert result.tested_combinations == 5

    def test_sweep_finds_best_params(self) -> None:
        """The sweep should identify the best parameter combination."""

        def run_fn(params: dict[str, float]) -> BacktestResult:
            period = params["period"]
            # period=30 gives the best return
            final_eq = 10000.0 + (30 - abs(period - 30)) * 100
            return _make_backtest_result(final_equity=final_eq)

        sweep = ParameterSweep(
            run_fn=run_fn,
            param_ranges=[ParamRange.from_list("period", [10, 20, 30, 40, 50])],
            maximize="total_return_pct",
        )
        result = sweep.run()
        assert result.best_params["period"] == 30

    def test_sweep_result_top_n(self) -> None:
        """SweepResult.top_n should return sorted results."""

        def run_fn(params: dict[str, float]) -> BacktestResult:
            return _make_backtest_result(final_equity=10000.0 + params["x"] * 100)

        sweep = ParameterSweep(
            run_fn=run_fn,
            param_ranges=[ParamRange.from_list("x", [1, 2, 3, 4, 5])],
            maximize="total_return_pct",
        )
        result = sweep.run()
        top = result.top_n
        assert len(top) <= 10
        # Top result should have highest x
        assert top[0][0]["x"] == 5


# ---------------------------------------------------------------------------
# MonteCarloSimulator
# ---------------------------------------------------------------------------


class TestMonteCarloSimulator:
    """Test Monte Carlo simulation."""

    def test_monte_carlo_produces_stats(self) -> None:
        """Monte Carlo should produce stats with all expected fields."""
        result = _make_backtest_result()
        mc = MonteCarloSimulator(n_simulations=100, random_state=42)
        stats = mc.run(result)
        assert isinstance(stats, MonteCarloStats)
        assert stats.n_simulations == 100
        assert isinstance(stats.mean_return_pct, float)
        assert isinstance(stats.median_return_pct, float)
        assert isinstance(stats.std_return_pct, float)
        assert isinstance(stats.var_95, float)
        assert isinstance(stats.cvar_95, float)
        assert isinstance(stats.probability_of_profit, float)
        assert isinstance(stats.probability_of_ruin, float)

    def test_monte_carlo_var_for_losing_scenario(self) -> None:
        """VaR should be negative or zero for a losing scenario."""
        # Create trades that are all losers
        losing_trades = []
        base_time = datetime(2025, 1, 1)
        for i in range(20):
            losing_trades.append(
                ClosedTrade(
                    direction="long",
                    entry_price=100.0,
                    exit_price=95.0,
                    size_usd=1000.0,
                    pnl_usd=-50.0,
                    pnl_pct=-0.05,
                    entry_time=base_time + timedelta(hours=i),
                    exit_time=base_time + timedelta(hours=i + 1),
                    exit_reason="stop_loss",
                    bars_held=1,
                )
            )
        result = _make_backtest_result(
            final_equity=9000.0,
            trades=losing_trades,
        )
        mc = MonteCarloSimulator(n_simulations=500, random_state=42)
        stats = mc.run(result)
        # VaR (5th percentile of returns) should be negative for all-loser scenario
        assert stats.var_95 <= 0

    def test_monte_carlo_no_trades_returns_defaults(self) -> None:
        """Monte Carlo with no trades should return safe defaults."""
        result = _make_backtest_result(trades=[], final_equity=10000.0)
        mc = MonteCarloSimulator(n_simulations=100, random_state=42)
        stats = mc.run(result)
        assert stats.mean_return_pct == 0.0
        assert stats.probability_of_profit == 0.0
        assert stats.var_95 == 0.0

    def test_monte_carlo_stats_to_dict(self) -> None:
        """MonteCarloStats.to_dict should return a complete dict."""
        result = _make_backtest_result()
        mc = MonteCarloSimulator(n_simulations=50, random_state=42)
        stats = mc.run(result)
        d = stats.to_dict()
        assert "n_simulations" in d
        assert "var_95" in d
        assert "cvar_95" in d
        assert "probability_of_profit" in d
        assert d["n_simulations"] == 50

    def test_monte_carlo_reproducible(self) -> None:
        """Same random_state should produce identical results."""
        result = _make_backtest_result()
        mc1 = MonteCarloSimulator(n_simulations=100, random_state=123)
        mc2 = MonteCarloSimulator(n_simulations=100, random_state=123)
        stats1 = mc1.run(result)
        stats2 = mc2.run(result)
        assert stats1.mean_return_pct == pytest.approx(stats2.mean_return_pct)
        assert stats1.var_95 == pytest.approx(stats2.var_95)


# ---------------------------------------------------------------------------
# Integration: sweep with real interpreter
# ---------------------------------------------------------------------------


class TestSweepWithInterpreter:
    """Integration test: parameter sweep with the real interpreter."""

    def test_sweep_with_real_interpreter(self, ohlcv_df: pd.DataFrame) -> None:
        """Run a parameter sweep using the real interpreter."""
        text = """\
strategy "SweepTest" {
    coin: "BTC"
    timeframe: 1h

    params {
        fast_period = 10
        slow_period = 30
    }

    indicators {
        fast = EMA(period: fast_period)
        slow = EMA(period: slow_period)
    }

    entry long when {
        fast crosses_above slow
    }

    exit long when {
        fast crosses_below slow
    }
}
"""
        textx_model = parse_strategy(text)
        ast = transform(textx_model)
        strat = ast.strategies[0]

        def run_fn(params: dict[str, float]) -> BacktestResult:
            interp = StrategyInterpreter(strat)
            return interp.run(ohlcv_df, params=params)

        sweep = ParameterSweep(
            run_fn=run_fn,
            param_ranges=[
                ParamRange.from_list("fast_period", [5, 10, 15]),
                ParamRange.from_list("slow_period", [25, 30, 40]),
            ],
            maximize="total_return_pct",
        )
        result = sweep.run()
        assert isinstance(result, SweepResult)
        assert result.total_combinations == 9
