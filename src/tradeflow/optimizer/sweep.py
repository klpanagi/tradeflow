"""Parameter sweep optimizer for strategy backtesting."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from tradeflow.interpreter.simulator import BacktestResult


@dataclass
class ParamRange:
    """Definition of a parameter range for optimization."""

    name: str
    values: list[Any]

    @classmethod
    def from_range(cls, name: str, start: float, stop: float, step: float) -> ParamRange:
        """Create from numeric range."""
        values = []
        current = start
        while current <= stop + 1e-9:
            values.append(round(current, 6))
            current += step
        return cls(name=name, values=values)

    @classmethod
    def from_list(cls, name: str, values: list[Any]) -> ParamRange:
        """Create from explicit list of values."""
        return cls(name=name, values=values)


@dataclass
class SweepResult:
    """Result of a parameter sweep optimization."""

    best_params: dict[str, Any]
    best_metric: float
    metric_name: str
    all_results: list[tuple[dict[str, Any], BacktestResult]]
    total_combinations: int
    tested_combinations: int

    @property
    def top_n(self) -> list[tuple[dict[str, Any], BacktestResult]]:
        """Get top 10 results sorted by the optimization metric."""
        return sorted(
            self.all_results,
            key=lambda x: _extract_metric(x[1], self.metric_name),
            reverse=True,
        )[:10]


def _extract_metric(result: BacktestResult, metric_name: str) -> float:
    """Extract a metric value from a backtest result."""
    metrics = result.metrics
    metric_map: dict[str, float] = {
        "sharpe_ratio": metrics.sharpe_ratio,
        "total_return_pct": metrics.total_return_pct,
        "win_rate": metrics.win_rate,
        "profit_factor": metrics.profit_factor,
        "expectancy": metrics.expectancy,
        "max_drawdown_pct": -metrics.max_drawdown_pct,  # Negate so higher is better
    }
    return metric_map.get(metric_name, metrics.sharpe_ratio)


class ParameterSweep:
    """Grid and random search parameter optimizer."""

    def __init__(
        self,
        run_fn: Callable[[dict[str, Any]], BacktestResult],
        param_ranges: list[ParamRange],
        maximize: str = "sharpe_ratio",
        max_combinations: int | None = None,
        random_state: int = 42,
    ) -> None:
        """Initialize parameter sweep.

        Args:
            run_fn: Function that takes params dict and returns BacktestResult
            param_ranges: List of parameter ranges to sweep
            maximize: Metric to maximize (sharpe_ratio, total_return_pct, etc.)
            max_combinations: If set, use random search limited to this many combos
            random_state: Random seed for reproducibility
        """
        self._run_fn = run_fn
        self._param_ranges = param_ranges
        self._maximize = maximize
        self._max_combinations = max_combinations
        self._rng = np.random.RandomState(random_state)

    def run(self) -> SweepResult:
        """Execute the parameter sweep."""
        # Build all combinations
        names = [p.name for p in self._param_ranges]
        value_lists = [p.values for p in self._param_ranges]
        all_combos = list(itertools.product(*value_lists))
        total_combinations = len(all_combos)

        # If max_combinations is set, randomly sample
        if self._max_combinations and total_combinations > self._max_combinations:
            indices = self._rng.choice(
                total_combinations, size=self._max_combinations, replace=False
            )
            combos_to_test = [all_combos[i] for i in sorted(indices)]
        else:
            combos_to_test = all_combos

        tested_combinations = len(combos_to_test)
        all_results: list[tuple[dict[str, Any], BacktestResult]] = []
        best_params: dict[str, Any] = {}
        best_metric = float("-inf")

        for combo in combos_to_test:
            params = dict(zip(names, combo))

            try:
                result = self._run_fn(params)
            except Exception:
                continue

            if result.metrics.total_trades == 0:
                continue

            metric_value = _extract_metric(result, self._maximize)
            all_results.append((params, result))

            if metric_value > best_metric:
                best_metric = metric_value
                best_params = params

        return SweepResult(
            best_params=best_params,
            best_metric=best_metric,
            metric_name=self._maximize,
            all_results=all_results,
            total_combinations=total_combinations,
            tested_combinations=tested_combinations,
        )
