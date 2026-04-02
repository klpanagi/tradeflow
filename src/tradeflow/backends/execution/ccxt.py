"""CCXT-based live execution backend."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from tradeflow.backends.base import (
    ExecutionBackend,
    Order,
    OrderSide,
    OrderStatus,
    Position,
)

try:
    import ccxt.async_support as ccxt
    _CCXT_AVAILABLE = True
except ImportError:
    _CCXT_AVAILABLE = False
    ccxt = None  # type: ignore[assignment]


class CcxtExecutionBackend(ExecutionBackend):
    """Places real orders via CCXT on the configured exchange."""

    def __init__(
        self,
        exchange_id: str,
        api_key: str,
        api_secret: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        if not _CCXT_AVAILABLE:
            raise ImportError(
                "ccxt is required for CcxtExecutionBackend. "
                "Install with: pip install tradeflow[ccxt]"
            )
        exchange_cls = getattr(ccxt, exchange_id, None)
        if exchange_cls is None:
            raise ValueError(f"Unknown CCXT exchange: '{exchange_id}'")
        cfg: dict[str, Any] = {"apiKey": api_key, "secret": api_secret}
        if params:
            cfg.update(params)
        self._exchange: Any = exchange_cls(cfg)
        self._markets_loaded = False

    async def initialize(self) -> None:
        await self._exchange.load_markets()
        self._markets_loaded = True

    async def close(self) -> None:
        await self._exchange.close()

    async def place_market_order(self, symbol: str, side: OrderSide, size_usd: float) -> Order:
        ticker = await self._exchange.fetch_ticker(symbol)
        price: float = float(ticker["last"])
        base_size = size_usd / price

        raw = await self._exchange.create_order(
            symbol=symbol,
            type="market",
            side=side.value,
            amount=base_size,
        )
        return Order(
            id=str(raw.get("id", "")),
            symbol=symbol,
            side=side,
            size=float(raw.get("amount", base_size)),
            price=float(raw.get("price") or price),
            status=OrderStatus.CLOSED,
            filled=float(raw.get("filled", base_size)),
            cost=float(raw.get("cost", size_usd)),
            timestamp=datetime.utcnow(),
        )

    async def cancel_order(self, order_id: str, symbol: str) -> None:
        await self._exchange.cancel_order(order_id, symbol)

    async def get_position(self, symbol: str) -> Position | None:
        try:
            positions = await self._exchange.fetch_positions([symbol])
        except Exception:
            return None

        for pos in positions:
            if pos.get("symbol") == symbol and float(pos.get("contracts", 0)) != 0:
                size = float(pos.get("contracts", 0))
                entry = float(pos.get("entryPrice", 0))
                current = float(pos.get("markPrice", entry))
                side_str = pos.get("side", "long")
                upnl = float(pos.get("unrealizedPnl", 0))
                return Position(
                    symbol=symbol,
                    side=side_str,
                    size=size,
                    entry_price=entry,
                    current_price=current,
                    unrealized_pnl=upnl,
                )
        return None

    async def get_balance(self) -> float:
        balance = await self._exchange.fetch_balance()
        for currency in ("USDT", "USD", "BUSD", "USDC"):
            if currency in balance.get("free", {}):
                return float(balance["free"][currency])
        return 0.0
