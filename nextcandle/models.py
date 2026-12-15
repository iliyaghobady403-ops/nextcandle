from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class Signal(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    NO_TRADE = "NO_TRADE"

    @property
    def direction(self) -> int:
        return {Signal.BUY: 1, Signal.SELL: -1, Signal.NO_TRADE: 0}[self]

    @classmethod
    def from_direction(cls, d: int) -> Signal:
        return cls.BUY if d > 0 else cls.SELL if d < 0 else cls.NO_TRADE


@dataclass(slots=True)
class Candle:
    open_time: int  # ms since epoch
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int  # ms, last millisecond of the candle
    closed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Bars:
    """Column view of a candle list, used by indicators and strategies."""

    t: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray  # noqa: E741
    c: np.ndarray
    v: np.ndarray

    @classmethod
    def from_candles(cls, candles: list[Candle]) -> Bars:
        a = np.array(
            [(k.open_time, k.open, k.high, k.low, k.close, k.volume) for k in candles],
            dtype=float,
        ).reshape(-1, 6)
        return cls(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5])

    def __len__(self) -> int:
        return len(self.c)

    def slice(self, start: int, stop: int) -> Bars:
        return Bars(*(x[start:stop] for x in (self.t, self.o, self.h, self.l, self.c, self.v)))


@dataclass(slots=True)
class Decision:
    """What the AI (or the rule ensemble) answered for one candle."""

    signal: Signal
    confidence: float
    reason: str
    source: str  # "gemini", "ensemble", "mock", ...
    latency_ms: float = 0.0
    timed_out: bool = False
    error: str | None = None
    votes: dict[str, int] = field(default_factory=dict)
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["signal"] = str(self.signal)
        return d


@dataclass(slots=True)
class Fill:
    side: Signal
    qty: float
    price: float
    fee: float
    time_ms: int
    order_id: str = ""


@dataclass(slots=True)
class Trade:
    id: str
    symbol: str
    side: Signal
    qty: float
    quote_amount: float
    entry_price: float
    entry_time: int
    exit_price: float | None = None
    exit_time: int | None = None
    fees: float = 0.0
    pnl: float | None = None
    confidence: float = 0.0
    broker: str = "paper"

    @property
    def open(self) -> bool:
        return self.exit_price is None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["side"] = str(self.side)
        return d
