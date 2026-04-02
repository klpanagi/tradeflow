"""Abstract base classes for tradeflow execution and data backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

import pandas as pd


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    CANCELED = "canceled"


@dataclass
class Order:
    id: str
    symbol: str
    side: OrderSide
    size: float
    price: float | None
    status: OrderStatus
    filled: float = 0.0
    cost: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class Position:
    symbol: str
    side: str
    size: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


class ExecutionBackend(ABC):
    """Abstract interface for order execution backends."""

    @abstractmethod
    async def initialize(self) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def place_market_order(self, symbol: str, side: OrderSide, size_usd: float) -> Order: ...

    @abstractmethod
    async def cancel_order(self, order_id: str, symbol: str) -> None: ...

    @abstractmethod
    async def get_position(self, symbol: str) -> Position | None: ...

    @abstractmethod
    async def get_balance(self) -> float: ...

    async def __aenter__(self) -> "ExecutionBackend":
        await self.initialize()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()


class DataBackend(ABC):
    """Abstract interface for OHLCV data providers."""

    @abstractmethod
    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 500,
        since: datetime | None = None,
    ) -> pd.DataFrame: ...

    @abstractmethod
    async def close(self) -> None: ...

    async def __aenter__(self) -> "DataBackend":
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()
