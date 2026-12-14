import asyncio

import httpx
import pytest

from nextcandle.clock import ExchangeClock, next_boundary
from nextcandle.data import BinanceData, ReplayData, interval_ms, load_candles, save_candles


def test_interval_ms():
    assert interval_ms("1m") == 60_000 and interval_ms("4h") == 14_400_000
    with pytest.raises(ValueError):
        interval_ms("7x")


def test_next_boundary():
    assert next_boundary(299_999, 300_000) == 300_000
    assert next_boundary(300_000, 300_000) == 600_000


async def test_clock_offset_uses_midpoint():
    async def fetch():
        await asyncio.sleep(0.01)
        import time

        return int(time.time() * 1000) + 5000

    c = ExchangeClock(fetch)
    off = await c.sync(samples=2)
    assert 4950 < off < 5050


def kline(t, c=100.0):
    return [t, "100", "101", "99", str(c), "5", t + 59_999, "0", 1, "0", "0", "0"]


async def test_binance_history_pages_and_marks_forming():
    calls = []

    def handler(req: httpx.Request):
        if req.url.path == "/api/v3/time":
            return httpx.Response(200, json={"serverTime": 10 * 60_000 + 30_000})
        calls.append(dict(req.url.params))
        end = int(req.url.params.get("endTime", 10 * 60_000 + 59_999))
        lim = int(req.url.params["limit"])
        last = (end // 60_000) * 60_000
        rows = [kline(t) for t in range(last - (lim - 1) * 60_000, last + 1, 60_000) if t >= 0]
        return httpx.Response(200, json=rows)

    d = BinanceData(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    got = await d.history("BTCUSDT", "1m", limit=8)
    assert len(got) == 8
    assert [c.open_time for c in got] == sorted(c.open_time for c in got)
    assert got[-1].closed is False and got[-2].closed is True


def test_csv_roundtrip(tmp_path, candles):
    p = tmp_path / "c.csv"
    save_candles(candles[:10], p)
    back = load_candles(p)
    assert back == candles[:10]


async def test_replay_stream(candles):
    r = ReplayData(candles, warmup=600, speed=1e9, loop=False)
    seen = [c async for c in r.stream("BTCUSDT", "5m")]
    assert len(seen) == 200 and seen[0].closed is False and seen[1].closed is True
