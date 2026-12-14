from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from ..models import Candle

_UNITS = {"s": 1_000, "m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}


def interval_ms(interval: str) -> int:
    """'1m' -> 60000, '4h' -> 14400000."""
    try:
        return int(interval[:-1]) * _UNITS[interval[-1]]
    except (KeyError, ValueError) as e:
        raise ValueError(f"unsupported interval {interval!r}; use e.g. 1m, 5m, 15m, 1h") from e


class DataSource(Protocol):
    """Anything that can give candles. Add a new market by implementing these four methods."""

    name: str

    async def server_time_ms(self) -> int: ...

    async def history(self, symbol: str, interval: str, limit: int = 300, end_ms: int | None = None) -> list[Candle]: ...

    def stream(self, symbol: str, interval: str) -> AsyncIterator[Candle]:
        """Yield candle updates (the forming candle many times, then closed=True once)."""
        ...

    async def aclose(self) -> None: ...
