from __future__ import annotations

import os
from typing import Any, Protocol

from ..config import Settings
from ..models import Fill, Signal, Trade


class Broker(Protocol):
    """Implement this to trade somewhere else (MT5, another exchange, a prop-firm API)."""

    name: str
    supports_short: bool

    async def open(self, symbol: str, side: Signal, quote_amount: float, ref_price: float) -> Fill: ...

    async def close(self, symbol: str, trade: Trade, ref_price: float) -> Fill: ...

    async def balance(self) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


ENV_KEYS = {
    "binance-spot-testnet": ("BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_API_SECRET"),
    "binance-futures-testnet": ("BINANCE_FUTURES_TESTNET_API_KEY", "BINANCE_FUTURES_TESTNET_API_SECRET"),
    "binance-spot-live": ("BINANCE_API_KEY", "BINANCE_API_SECRET"),
    "binance-futures-live": ("BINANCE_API_KEY", "BINANCE_API_SECRET"),
}


def make_broker(s: Settings) -> Broker:
    from .binance import BinanceBroker
    from .paper import PaperBroker

    b = s.execution.broker
    if b == "paper":
        return PaperBroker(s.execution.starting_balance, s.execution.fee_bps, s.execution.slippage_bps)
    key_env, secret_env = ENV_KEYS[b]
    key, secret = os.environ.get(key_env), os.environ.get(secret_env)
    if not key or not secret:
        raise RuntimeError(f"broker {b} needs {key_env} and {secret_env} in the environment")
    market = "futures" if "futures" in b else "spot"
    return BinanceBroker(key, secret, market=market, testnet=b.endswith("testnet"))
