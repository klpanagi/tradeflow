"""Paper trading execution backend — simulates orders without real exchange."""
from __future__ import annotations

import uuid
from datetime import datetime

from tradeflow.backends.base import (
    ExecutionBackend,
    Order,
    OrderSide,
    OrderStatus,
    Position,
)


class PaperExecutionBackend(ExecutionBackend):
    """Simulates order execution for paper trading.

    Tracks a virtual balance and position in-memory.
    All orders are filled immediately at the given price.
    """

    def __init__(self, initial_balance: float = 10_000.0) -> None:
        self._balance = initial_balance
        self._position: Position | None = None
        self._orders: list[Order] = []

    async def initialize(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def place_market_order(self, symbol: str, side: OrderSide, size_usd: float) -> Order:
        order_id = str(uuid.uuid4())[:8]
        order = Order(
            id=order_id,
            symbol=symbol,
            side=side,
            size=size_usd,
            price=None,
            status=OrderStatus.CLOSED,
            filled=size_usd,
            cost=size_usd,
            timestamp=datetime.utcnow(),
        )
        self._orders.append(order)
        if side == OrderSide.BUY:
            self._balance -= size_usd
        else:
            self._balance += size_usd
        return order

    async def cancel_order(self, order_id: str, symbol: str) -> None:
        pass

    async def get_position(self, symbol: str) -> Position | None:
        if self._position and self._position.symbol == symbol:
            return self._position
        return None

    async def get_balance(self) -> float:
        return self._balance

    def set_position(self, position: Position | None) -> None:
        self._position = position

    @property
    def order_history(self) -> list[Order]:
        return list(self._orders)
