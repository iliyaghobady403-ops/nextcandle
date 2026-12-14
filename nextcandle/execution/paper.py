"""Simulated fills with fees and slippage. The default broker."""

from __future__ import annotations

import time
import uuid
from typing import Any

from ..models import Fill, Signal, Trade


class PaperBroker:
    name = "paper"
    supports_short = True

    def __init__(self, starting_balance: float = 1000.0, fee_bps: float = 10.0, slippage_bps: float = 2.0):
        self.cash = starting_balance
        self.start = starting_balance
        self.fee = fee_bps / 10_000
        self.slip = slippage_bps / 10_000
        self.realized = 0.0

    async def open(self, symbol: str, side: Signal, quote_amount: float, ref_price: float) -> Fill:
        if quote_amount > self.cash:
            raise RuntimeError(f"paper balance {self.cash:.2f} is below the trade amount {quote_amount:.2f}")
        price = ref_price * (1 + self.slip if side is Signal.BUY else 1 - self.slip)
        qty = quote_amount / price
        fee = quote_amount * self.fee
        self.cash -= fee
        return Fill(side, qty, price, fee, int(time.time() * 1000), uuid.uuid4().hex[:10])

    async def close(self, symbol: str, trade: Trade, ref_price: float) -> Fill:
        exit_side = Signal.SELL if trade.side is Signal.BUY else Signal.BUY
        price = ref_price * (1 - self.slip if trade.side is Signal.BUY else 1 + self.slip)
        fee = trade.qty * price * self.fee
        gross = (price - trade.entry_price) * trade.qty * trade.side.direction
        self.cash += gross - fee
        self.realized += gross - fee - trade.fees
        return Fill(exit_side, trade.qty, price, fee, int(time.time() * 1000), uuid.uuid4().hex[:10])

    async def balance(self) -> dict[str, Any]:
        return {"cash": round(self.cash, 4), "start": self.start, "realized": round(self.realized, 4)}

    async def aclose(self) -> None:
        return None
