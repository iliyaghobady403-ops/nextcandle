"""Exchange-clock sync and candle boundary maths."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable


class ExchangeClock:
    """Local clock corrected by the exchange's server time (NTP-style midpoint)."""

    def __init__(self, fetch_server_ms: Callable[[], Awaitable[int]] | None = None):
        self.fetch = fetch_server_ms
        self.offset_ms = 0.0
        self.rtt_ms = 0.0
        self.synced_at = 0.0

    async def sync(self, samples: int = 3) -> float:
        if self.fetch is None:
            return 0.0
        best: tuple[float, float] | None = None
        for _ in range(samples):
            t0 = time.time() * 1000
            server = await self.fetch()
            t1 = time.time() * 1000
            rtt = t1 - t0
            off = server - (t0 + rtt / 2)
            if best is None or rtt < best[0]:
                best = (rtt, off)
        assert best is not None
        self.rtt_ms, self.offset_ms = best
        self.synced_at = time.time()
        return self.offset_ms

    def now_ms(self) -> float:
        return time.time() * 1000 + self.offset_ms

    async def sleep_until(self, target_ms: float) -> None:
        while True:
            left = (target_ms - self.now_ms()) / 1000
            if left <= 0:
                return
            await asyncio.sleep(min(left, 0.5) if left > 0.05 else left)


def next_boundary(now_ms: float, step_ms: int) -> int:
    """Start of the next candle after now_ms (= close of the current one + 1 ms)."""
    return (int(now_ms) // step_ms + 1) * step_ms
