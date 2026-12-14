"""Recorded candles: CSV/JSON files for tests, demos and offline backtests."""

from __future__ import annotations

import asyncio
import csv
import json
from collections.abc import AsyncIterator
from pathlib import Path

from ..models import Candle
from .base import interval_ms

FIELDS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]


def load_candles(path: str | Path) -> list[Candle]:
    p = Path(path)
    if p.suffix == ".json":
        rows = json.loads(p.read_text())
        return [Candle(int(r[0]), *map(float, r[1:6]), int(r[6]), True) if isinstance(r, list) else Candle(**r) for r in rows]
    with p.open() as f:
        return [
            Candle(int(r["open_time"]), float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), float(r["volume"]), int(r["close_time"]), True)
            for r in csv.DictReader(f)
        ]


def save_candles(candles: list[Candle], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for c in candles:
            w.writerow([c.open_time, c.open, c.high, c.low, c.close, c.volume, c.close_time])


class ReplayData:
    """Plays recorded candles back as if they were live. speed=60 turns a 1m candle into 1s."""

    name = "replay"

    def __init__(self, candles: list[Candle], warmup: int = 200, speed: float = 60.0, loop: bool = True):
        if len(candles) <= warmup:
            raise ValueError("need more candles than the warmup")
        self.candles = candles
        self.warmup = warmup
        self.speed = speed
        self.loop = loop
        self._i = warmup

    async def server_time_ms(self) -> int:
        return self.candles[min(self._i, len(self.candles) - 1)].open_time

    async def history(self, symbol: str, interval: str, limit: int = 300, end_ms: int | None = None) -> list[Candle]:
        return self.candles[max(0, self._i - limit) : self._i]

    async def stream(self, symbol: str, interval: str) -> AsyncIterator[Candle]:
        step = interval_ms(interval) / 1000 / self.speed
        while True:
            if self._i >= len(self.candles):
                if not self.loop:
                    return
                self._i = self.warmup
            c = self.candles[self._i]
            # one forming update at ~85% of the candle, then the close
            yield Candle(c.open_time, c.open, c.high, c.low, c.close, c.volume, c.close_time, False)
            await asyncio.sleep(step)
            self._i += 1
            yield c

    async def aclose(self) -> None:
        return None
