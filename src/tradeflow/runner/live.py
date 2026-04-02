"""Live strategy runner: poll OHLCV → evaluate → act."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from tradeflow.backends.base import DataBackend, ExecutionBackend, Order, OrderSide, Position
from tradeflow.interpreter.engine import StrategyInterpreter
from tradeflow.model.ast import StrategyDef

logger = logging.getLogger(__name__)


@dataclass
class RunnerConfig:
    poll_interval_seconds: int = 60
    position_size_pct: float = 10.0
    min_signal_strength: float = 1.0
    dry_run: bool = False


@dataclass
class LiveState:
    current_position: Position | None = None
    last_signal: str = "flat"
    last_evaluated_at: datetime | None = None
    total_orders: int = 0
    errors: list[str] = field(default_factory=list)


class LiveRunner:
    """Polls OHLCV data, evaluates strategy, and executes orders."""

    def __init__(
        self,
        strategy: StrategyDef,
        interpreter: StrategyInterpreter,
        data_backend: DataBackend,
        execution_backend: ExecutionBackend,
        config: RunnerConfig | None = None,
    ) -> None:
        self._strategy = strategy
        self._interpreter = interpreter
        self._data = data_backend
        self._execution = execution_backend
        self._config = config or RunnerConfig()
        self._state = LiveState()
        self._running = False
        self._on_signal: Callable[[str, float], None] | None = None

    @property
    def state(self) -> LiveState:
        return self._state

    def on_signal(self, callback: Callable[[str, float], None]) -> None:
        self._on_signal = callback

    async def run(self, limit: int = 200) -> None:
        self._running = True
        symbol = f"{self._strategy.coin}/USDT"
        timeframe = self._strategy.timeframe

        logger.info(
            "LiveRunner started | symbol=%s timeframe=%s interval=%ds dry_run=%s",
            symbol, timeframe, self._config.poll_interval_seconds, self._config.dry_run,
        )

        while self._running:
            try:
                await self._cycle(symbol, timeframe, limit)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                msg = f"Cycle error: {exc}"
                logger.error(msg)
                self._state.errors.append(msg)

            await asyncio.sleep(self._config.poll_interval_seconds)

        logger.info("LiveRunner stopped.")

    async def stop(self) -> None:
        self._running = False

    async def _cycle(self, symbol: str, timeframe: str, limit: int) -> None:
        ohlcv = await self._data.fetch_ohlcv(symbol, timeframe, limit=limit)
        if ohlcv.empty:
            logger.warning("No OHLCV data returned, skipping cycle.")
            return

        signal, strength = self._interpreter.evaluate_current(ohlcv)
        self._state.last_signal = signal
        self._state.last_evaluated_at = datetime.utcnow()

        logger.info("Signal: %s (strength=%.2f)", signal, strength)

        if self._on_signal:
            self._on_signal(signal, strength)

        if abs(strength) < self._config.min_signal_strength:
            return

        position = await self._execution.get_position(symbol)
        self._state.current_position = position

        if signal == "flat":
            return

        if signal == "long" and (position is None or position.side != "long"):
            await self._open_position(symbol, OrderSide.BUY, position)
        elif signal == "short" and (position is None or position.side != "short"):
            await self._open_position(symbol, OrderSide.SELL, position)

    async def _open_position(
        self,
        symbol: str,
        side: OrderSide,
        current_position: Position | None,
    ) -> None:
        if current_position is not None:
            opposite_side = OrderSide.SELL if current_position.side == "long" else OrderSide.BUY
            close_size_usd = current_position.size * current_position.current_price
            if not self._config.dry_run:
                await self._execution.place_market_order(symbol, opposite_side, close_size_usd)
            logger.info("Closed %s position: %s USD", current_position.side, close_size_usd)

        balance = await self._execution.get_balance()
        size_usd = balance * (self._config.position_size_pct / 100.0)

        if size_usd < 1.0:
            logger.warning("Insufficient balance for new position: %.2f USDT", balance)
            return

        if not self._config.dry_run:
            order: Order = await self._execution.place_market_order(symbol, side, size_usd)
            self._state.total_orders += 1
            logger.info(
                "Opened %s position: %.2f USD | order_id=%s",
                side.value, size_usd, order.id,
            )
        else:
            logger.info("[DRY RUN] Would open %s: %.2f USD", side.value, size_usd)
