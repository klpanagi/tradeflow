"""Trade simulator for strategy backtesting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np


class Direction(str, Enum):
    LONG = "long"
    SHORT = "short"


@dataclass
class Position:
    """An open position."""

    direction: Direction
    entry_price: float
    size_usd: float
    stop_loss: float | None
    take_profit: float | None
    trailing_stop_distance: float | None
    entry_time: datetime
    trailing_stop_price: float | None = None

    def update_trailing_stop(self, current_price: float) -> None:
        """Update trailing stop price based on current price movement."""
        if self.trailing_stop_distance is None:
            return

        if self.direction == Direction.LONG:
            new_stop = current_price - self.trailing_stop_distance
            if self.trailing_stop_price is None or new_stop > self.trailing_stop_price:
                self.trailing_stop_price = new_stop
        else:
            new_stop = current_price + self.trailing_stop_distance
            if self.trailing_stop_price is None or new_stop < self.trailing_stop_price:
                self.trailing_stop_price = new_stop


@dataclass
class ClosedTrade:
    """A completed trade with PnL."""

    direction: str
    entry_price: float
    exit_price: float
    size_usd: float
    pnl_usd: float
    pnl_pct: float
    entry_time: datetime
    exit_time: datetime
    exit_reason: str
    bars_held: int = 0


@dataclass
class BacktestMetrics:
    """Comprehensive backtest performance metrics."""

    initial_equity: float
    final_equity: float
    total_return_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win_pct: float
    avg_loss_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    profit_factor: float
    avg_bars_held: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    expectancy: float

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "initial_equity": self.initial_equity,
            "final_equity": round(self.final_equity, 2),
            "total_return_pct": round(self.total_return_pct, 4),
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": round(self.win_rate, 4),
            "avg_win_pct": round(self.avg_win_pct, 4),
            "avg_loss_pct": round(self.avg_loss_pct, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct, 4),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "profit_factor": round(self.profit_factor, 4),
            "avg_bars_held": round(self.avg_bars_held, 2),
            "max_consecutive_wins": self.max_consecutive_wins,
            "max_consecutive_losses": self.max_consecutive_losses,
            "expectancy": round(self.expectancy, 4),
        }


@dataclass
class BacktestResult:
    """Full backtest result including metrics, trades, and equity curve."""

    metrics: BacktestMetrics
    trades: list[ClosedTrade]
    equity_curve: list[tuple[datetime, float]]
    params: dict[str, Any] = field(default_factory=dict)


class TradeSimulator:
    """Simulates trade execution for backtesting."""

    def __init__(self, initial_equity: float = 10000.0) -> None:
        self.initial_equity = initial_equity
        self.equity = initial_equity
        self.peak_equity = initial_equity
        self.position: Position | None = None
        self.closed_trades: list[ClosedTrade] = []
        self.equity_curve: list[tuple[datetime, float]] = []
        self._bar_count = 0
        self._entry_bar = 0

    def check_stops(self, current_price: float, current_time: datetime) -> None:
        """Check and execute stop loss, take profit, and trailing stops."""
        if self.position is None:
            return

        # Update trailing stop
        self.position.update_trailing_stop(current_price)

        if self.position.direction == Direction.LONG:
            # Check stop loss
            if self.position.stop_loss is not None and current_price <= self.position.stop_loss:
                self.close_position(self.position.stop_loss, current_time, "stop_loss")
                return
            # Check trailing stop
            if (
                self.position.trailing_stop_price is not None
                and current_price <= self.position.trailing_stop_price
            ):
                self.close_position(
                    self.position.trailing_stop_price, current_time, "trailing_stop"
                )
                return
            # Check take profit
            if self.position.take_profit is not None and current_price >= self.position.take_profit:
                self.close_position(self.position.take_profit, current_time, "take_profit")
                return
        else:
            # Short position
            if self.position.stop_loss is not None and current_price >= self.position.stop_loss:
                self.close_position(self.position.stop_loss, current_time, "stop_loss")
                return
            if (
                self.position.trailing_stop_price is not None
                and current_price >= self.position.trailing_stop_price
            ):
                self.close_position(
                    self.position.trailing_stop_price, current_time, "trailing_stop"
                )
                return
            if self.position.take_profit is not None and current_price <= self.position.take_profit:
                self.close_position(self.position.take_profit, current_time, "take_profit")
                return

    def open_position(
        self,
        direction: Direction,
        current_price: float,
        current_time: datetime,
        size_usd: float,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        trailing_stop_distance: float | None = None,
    ) -> None:
        """Open a new position."""
        if self.position is not None:
            return

        self.position = Position(
            direction=direction,
            entry_price=current_price,
            size_usd=size_usd,
            stop_loss=stop_loss,
            take_profit=take_profit,
            trailing_stop_distance=trailing_stop_distance,
            entry_time=current_time,
        )
        self._entry_bar = self._bar_count

    def close_position(
        self,
        current_price: float,
        current_time: datetime,
        reason: str,
    ) -> None:
        """Close the current position."""
        if self.position is None:
            return

        if self.position.direction == Direction.LONG:
            pnl_pct = (current_price - self.position.entry_price) / self.position.entry_price
        else:
            pnl_pct = (self.position.entry_price - current_price) / self.position.entry_price

        pnl_usd = pnl_pct * self.position.size_usd

        trade = ClosedTrade(
            direction=self.position.direction.value,
            entry_price=self.position.entry_price,
            exit_price=current_price,
            size_usd=self.position.size_usd,
            pnl_usd=pnl_usd,
            pnl_pct=pnl_pct,
            entry_time=self.position.entry_time,
            exit_time=current_time,
            exit_reason=reason,
            bars_held=self._bar_count - self._entry_bar,
        )

        self.equity += pnl_usd
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        self.equity_curve.append((current_time, self.equity))
        self.closed_trades.append(trade)
        self.position = None

    def tick(self) -> None:
        """Advance the bar counter."""
        self._bar_count += 1

    def build_result(self, params: dict[str, Any] | None = None) -> BacktestResult:
        """Build the final backtest result with computed metrics."""
        metrics = _compute_metrics(
            initial_equity=self.initial_equity,
            final_equity=self.equity,
            trades=self.closed_trades,
            equity_curve=self.equity_curve,
        )
        return BacktestResult(
            metrics=metrics,
            trades=self.closed_trades,
            equity_curve=self.equity_curve,
            params=params or {},
        )


def _compute_metrics(
    initial_equity: float,
    final_equity: float,
    trades: list[ClosedTrade],
    equity_curve: list[tuple[datetime, float]],
) -> BacktestMetrics:
    """Compute comprehensive backtest metrics from trade history."""
    total_trades = len(trades)

    if total_trades == 0:
        return BacktestMetrics(
            initial_equity=initial_equity,
            final_equity=final_equity,
            total_return_pct=0.0,
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            win_rate=0.0,
            avg_win_pct=0.0,
            avg_loss_pct=0.0,
            max_drawdown_pct=0.0,
            sharpe_ratio=0.0,
            profit_factor=0.0,
            avg_bars_held=0.0,
            max_consecutive_wins=0,
            max_consecutive_losses=0,
            expectancy=0.0,
        )

    total_return_pct = ((final_equity - initial_equity) / initial_equity) * 100

    winners = [t for t in trades if t.pnl_usd > 0]
    losers = [t for t in trades if t.pnl_usd <= 0]
    winning_trades = len(winners)
    losing_trades = len(losers)
    win_rate = winning_trades / total_trades if total_trades > 0 else 0.0

    avg_win_pct = np.mean([t.pnl_pct * 100 for t in winners]) if winners else 0.0
    avg_loss_pct = np.mean([abs(t.pnl_pct) * 100 for t in losers]) if losers else 0.0

    # Max drawdown from equity curve
    max_drawdown_pct = 0.0
    if equity_curve:
        equity_values = [initial_equity] + [e for _, e in equity_curve]
        peak = equity_values[0]
        for eq in equity_values:
            if eq > peak:
                peak = eq
            dd = ((peak - eq) / peak) * 100 if peak > 0 else 0.0
            if dd > max_drawdown_pct:
                max_drawdown_pct = dd

    # Sharpe ratio (from trade returns, annualized assuming ~252 trading days)
    returns = [t.pnl_pct for t in trades]
    avg_return = np.mean(returns)
    std_return = np.std(returns, ddof=1) if len(returns) > 1 else 0.0
    sharpe_ratio = (avg_return / std_return) * np.sqrt(252) if std_return > 0 else 0.0

    # Profit factor
    gross_profit = sum(t.pnl_usd for t in winners) if winners else 0.0
    gross_loss = abs(sum(t.pnl_usd for t in losers)) if losers else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    if profit_factor == float("inf"):
        profit_factor = 99.99

    # Average bars held
    avg_bars_held = np.mean([t.bars_held for t in trades])

    # Consecutive wins/losses
    max_consec_wins = 0
    max_consec_losses = 0
    current_wins = 0
    current_losses = 0
    for t in trades:
        if t.pnl_usd > 0:
            current_wins += 1
            current_losses = 0
            max_consec_wins = max(max_consec_wins, current_wins)
        else:
            current_losses += 1
            current_wins = 0
            max_consec_losses = max(max_consec_losses, current_losses)

    # Expectancy (average profit per trade as % of equity)
    expectancy = float(avg_return * 100) if total_trades > 0 else 0.0

    return BacktestMetrics(
        initial_equity=initial_equity,
        final_equity=final_equity,
        total_return_pct=total_return_pct,
        total_trades=total_trades,
        winning_trades=winning_trades,
        losing_trades=losing_trades,
        win_rate=win_rate,
        avg_win_pct=float(avg_win_pct),
        avg_loss_pct=float(avg_loss_pct),
        max_drawdown_pct=max_drawdown_pct,
        sharpe_ratio=float(sharpe_ratio),
        profit_factor=profit_factor,
        avg_bars_held=float(avg_bars_held),
        max_consecutive_wins=max_consec_wins,
        max_consecutive_losses=max_consec_losses,
        expectancy=expectancy,
    )
