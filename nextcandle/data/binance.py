"""Binance public market data. No API key needed.

Uses the market-data-only hosts (data-api.binance.vision / data-stream.binance.vision),
which serve the same klines as api.binance.com.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator

import httpx

from ..models import Candle
from .base import interval_ms

log = logging.getLogger(__name__)

REST = "https://data-api.binance.vision"
WS = "wss://data-stream.binance.vision/ws"


def parse_kline_row(row: list) -> Candle:
    return Candle(int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), int(row[6]), True)


class BinanceData:
    name = "binance"

    def __init__(self, rest: str = REST, ws: str = WS, client: httpx.AsyncClient | None = None):
        self.rest = rest.rstrip("/")
        self.ws = ws.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=10)

    async def server_time_ms(self) -> int:
        r = await self._client.get(f"{self.rest}/api/v3/time")
        r.raise_for_status()
        return int(r.json()["serverTime"])

    async def history(self, symbol: str, interval: str, limit: int = 300, end_ms: int | None = None) -> list[Candle]:
        """Last `limit` candles (paged, any size). The newest one may still be forming."""
        out: list[Candle] = []
        end = end_ms
        while len(out) < limit:
            params: dict[str, str | int] = {"symbol": symbol.upper(), "interval": interval, "limit": min(1000, limit - len(out))}
            if end is not None:
                params["endTime"] = end
            r = await self._client.get(f"{self.rest}/api/v3/klines", params=params)
            r.raise_for_status()
            rows = r.json()
            if not rows:
                break
            out = [parse_kline_row(x) for x in rows] + out
            end = int(rows[0][0]) - 1
            if len(rows) < int(params["limit"]):
                break
        now = await self.server_time_ms() if out else 0
        if out and out[-1].close_time >= now:
            out[-1].closed = False
        return out

    async def range(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> list[Candle]:
        """Closed candles between two times, oldest first (for backtests)."""
        out: list[Candle] = []
        cur = start_ms
        step = interval_ms(interval)
        while cur < end_ms:
            r = await self._client.get(
                f"{self.rest}/api/v3/klines",
                params={"symbol": symbol.upper(), "interval": interval, "startTime": cur, "endTime": end_ms, "limit": 1000},
            )
            r.raise_for_status()
            rows = r.json()
            if not rows:
                break
            out.extend(parse_kline_row(x) for x in rows)
            cur = int(rows[-1][0]) + step
        return out

    async def stream(self, symbol: str, interval: str) -> AsyncIterator[Candle]:
        import websockets

        url = f"{self.ws}/{symbol.lower()}@kline_{interval}"
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(url, ping_interval=20, open_timeout=10) as ws:
                    backoff = 1.0
                    async for raw in ws:
                        k = json.loads(raw).get("k")
                        if not k:
                            continue
                        yield Candle(int(k["t"]), float(k["o"]), float(k["h"]), float(k["l"]), float(k["c"]), float(k["v"]), int(k["T"]), bool(k["x"]))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # network blips: fall back to REST polling until the socket is back
                log.warning("kline socket dropped (%s); polling REST for %.0fs", e, backoff)
                try:
                    rows = await self.history(symbol, interval, limit=2)
                    for c in rows:
                        yield c
                except Exception as e2:
                    log.warning("REST poll failed too: %s", e2)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    async def aclose(self) -> None:
        await self._client.aclose()
