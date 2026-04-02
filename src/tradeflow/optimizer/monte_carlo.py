"""Monte Carlo simulation for strategy robustness analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tradeflow.interpreter.simulator import BacktestResult


@dataclass
class MonteCarloStats:
    """Statistical results from Monte Carlo simulation."""

    n_simulations: int
    original_return_pct: float
    original_max_drawdown_pct: float
    original_sharpe: float

    # Return distribution
    mean_return_pct: float
    median_return_pct: float
    std_return_pct: float
    percentile_5_return: float
    percentile_25_return: float
    percentile_75_return: float
    percentile_95_return: float

    # Drawdown distribution
    mean_max_drawdown_pct: float
    median_max_drawdown_pct: float
    percentile_95_drawdown: float

    # Sharpe distribution
    mean_sharpe: float
    median_sharpe: float
    percentile_5_sharpe: float

    # Risk metrics
    probability_of_profit: float
    probability_of_ruin: float  # Probability of losing > 50% of capital
    risk_of_ruin_pct: float  # Same as above, as percentage
    var_95: float  # Value at Risk (5th percentile of returns)
    cvar_95: float  # Conditional VaR (expected return below VaR)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "n_simulations": self.n_simulations,
            "original_return_pct": round(self.original_return_pct, 4),
            "original_max_drawdown_pct": round(self.original_max_drawdown_pct, 4),
            "original_sharpe": round(self.original_sharpe, 4),
            "mean_return_pct": round(self.mean_return_pct, 4),
            "median_return_pct": round(self.median_return_pct, 4),
            "std_return_pct": round(self.std_return_pct, 4),
            "percentile_5_return": round(self.percentile_5_return, 4),
            "percentile_25_return": round(self.percentile_25_return, 4),
            "percentile_75_return": round(self.percentile_75_return, 4),
            "percentile_95_return": round(self.percentile_95_return, 4),
            "mean_max_drawdown_pct": round(self.mean_max_drawdown_pct, 4),
            "median_max_drawdown_pct": round(self.median_max_drawdown_pct, 4),
            "percentile_95_drawdown": round(self.percentile_95_drawdown, 4),
            "mean_sharpe": round(self.mean_sharpe, 4),
            "median_sharpe": round(self.median_sharpe, 4),
            "percentile_5_sharpe": round(self.percentile_5_sharpe, 4),
            "probability_of_profit": round(self.probability_of_profit, 4),
            "probability_of_ruin": round(self.probability_of_ruin, 4),
            "risk_of_ruin_pct": round(self.risk_of_ruin_pct, 4),
            "var_95": round(self.var_95, 4),
            "cvar_95": round(self.cvar_95, 4),
        }


class MonteCarloSimulator:
    """Monte Carlo simulation using trade resampling.

    Shuffles the order and selection of trades from a backtest result
    to generate a distribution of possible outcomes. This helps answer:
    - "How lucky/unlucky was this particular trade sequence?"
    - "What's the probability of ruin with this strategy?"
    - "What drawdown should I realistically expect?"
    """

    def __init__(
        self,
        n_simulations: int = 1000,
        random_state: int = 42,
        ruin_threshold_pct: float = 50.0,
    ) -> None:
        """Initialize Monte Carlo simulator.

        Args:
            n_simulations: Number of random simulations to run
            random_state: Random seed for reproducibility
            ruin_threshold_pct: Loss percentage to consider "ruin"
        """
        self._n_simulations = n_simulations
        self._rng = np.random.RandomState(random_state)
        self._ruin_threshold = ruin_threshold_pct

    def run(self, result: BacktestResult) -> MonteCarloStats:
        """Run Monte Carlo simulation on a backtest result.

        Uses bootstrap resampling: randomly samples trades WITH replacement
        from the original trade list, computing equity curves for each sample.
        """
        trades = result.trades
        if not trades:
            return self._empty_stats(result)

        initial_equity = result.metrics.initial_equity
        n_trades = len(trades)
        trade_returns_pct = np.array([t.pnl_pct for t in trades])

        sim_returns: list[float] = []
        sim_drawdowns: list[float] = []
        sim_sharpes: list[float] = []
        ruin_count = 0

        for _ in range(self._n_simulations):
            # Bootstrap: sample n_trades with replacement
            sampled_indices = self._rng.randint(0, n_trades, size=n_trades)
            sampled_returns = trade_returns_pct[sampled_indices]

            # Simulate equity curve
            equity = initial_equity
            peak = initial_equity
            max_dd = 0.0
            equities: list[float] = [initial_equity]

            for ret in sampled_returns:
                # Apply return as a proportion of current position size
                # (simplified: assume constant position sizing relative to equity)
                pnl = equity * 0.1 * ret  # 10% position size
                equity += pnl
                equities.append(equity)

                if equity > peak:
                    peak = equity
                dd = ((peak - equity) / peak) * 100 if peak > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd

            total_return = ((equity - initial_equity) / initial_equity) * 100
            sim_returns.append(total_return)
            sim_drawdowns.append(max_dd)

            # Compute Sharpe for this simulation
            if len(sampled_returns) > 1:
                avg_r = np.mean(sampled_returns)
                std_r = np.std(sampled_returns, ddof=1)
                sharpe = (avg_r / std_r) * np.sqrt(252) if std_r > 0 else 0.0
            else:
                sharpe = 0.0
            sim_sharpes.append(float(sharpe))

            # Check ruin
            if max_dd >= self._ruin_threshold:
                ruin_count += 1

        sim_returns_arr = np.array(sim_returns)
        sim_drawdowns_arr = np.array(sim_drawdowns)
        sim_sharpes_arr = np.array(sim_sharpes)

        # VaR and CVaR
        var_95 = float(np.percentile(sim_returns_arr, 5))
        below_var = sim_returns_arr[sim_returns_arr <= var_95]
        cvar_95 = float(np.mean(below_var)) if len(below_var) > 0 else var_95

        return MonteCarloStats(
            n_simulations=self._n_simulations,
            original_return_pct=result.metrics.total_return_pct,
            original_max_drawdown_pct=result.metrics.max_drawdown_pct,
            original_sharpe=result.metrics.sharpe_ratio,
            mean_return_pct=float(np.mean(sim_returns_arr)),
            median_return_pct=float(np.median(sim_returns_arr)),
            std_return_pct=float(np.std(sim_returns_arr)),
            percentile_5_return=float(np.percentile(sim_returns_arr, 5)),
            percentile_25_return=float(np.percentile(sim_returns_arr, 25)),
            percentile_75_return=float(np.percentile(sim_returns_arr, 75)),
            percentile_95_return=float(np.percentile(sim_returns_arr, 95)),
            mean_max_drawdown_pct=float(np.mean(sim_drawdowns_arr)),
            median_max_drawdown_pct=float(np.median(sim_drawdowns_arr)),
            percentile_95_drawdown=float(np.percentile(sim_drawdowns_arr, 95)),
            mean_sharpe=float(np.mean(sim_sharpes_arr)),
            median_sharpe=float(np.median(sim_sharpes_arr)),
            percentile_5_sharpe=float(np.percentile(sim_sharpes_arr, 5)),
            probability_of_profit=float(np.mean(sim_returns_arr > 0)),
            probability_of_ruin=ruin_count / self._n_simulations,
            risk_of_ruin_pct=(ruin_count / self._n_simulations) * 100,
            var_95=var_95,
            cvar_95=cvar_95,
        )

    def _empty_stats(self, result: BacktestResult) -> MonteCarloStats:
        """Return empty stats when there are no trades."""
        return MonteCarloStats(
            n_simulations=self._n_simulations,
            original_return_pct=result.metrics.total_return_pct,
            original_max_drawdown_pct=result.metrics.max_drawdown_pct,
            original_sharpe=result.metrics.sharpe_ratio,
            mean_return_pct=0.0,
            median_return_pct=0.0,
            std_return_pct=0.0,
            percentile_5_return=0.0,
            percentile_25_return=0.0,
            percentile_75_return=0.0,
            percentile_95_return=0.0,
            mean_max_drawdown_pct=0.0,
            median_max_drawdown_pct=0.0,
            percentile_95_drawdown=0.0,
            mean_sharpe=0.0,
            median_sharpe=0.0,
            percentile_5_sharpe=0.0,
            probability_of_profit=0.0,
            probability_of_ruin=0.0,
            risk_of_ruin_pct=0.0,
            var_95=0.0,
            cvar_95=0.0,
        )
