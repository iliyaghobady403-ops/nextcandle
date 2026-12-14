import json
import urllib.parse

import httpx
import pytest

from nextcandle.execution import BinanceBroker
from nextcandle.models import Signal, Trade

INFO = {"symbols": [{"symbol": "BTCUSDT", "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.00001", "minQty": "0.00001"}, {"filterType": "NOTIONAL", "minNotional": "5"}]}]}


def mk(market="spot"):
    seen = []

    def handler(req: httpx.Request):
        seen.append(req)
        if "exchangeInfo" in req.url.path:
            return httpx.Response(200, json=INFO)
        if req.url.path.endswith("/order"):
            q = dict(urllib.parse.parse_qsl(req.url.query.decode()))
            assert "signature" in q and "timestamp" in q
            assert req.headers["X-MBX-APIKEY"] == "key"
            return httpx.Response(200, json={"orderId": 7, "executedQty": "0.0004", "cummulativeQuoteQty": "20.0", "transactTime": 1, "fills": [{"commission": "0.02", "commissionAsset": "USDT"}]})
        if req.url.path.endswith("/account"):
            return httpx.Response(200, json={"balances": [{"asset": "USDT", "free": "100", "locked": "0"}]})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), headers={"X-MBX-APIKEY": "key"})
    return BinanceBroker("key", "secret", market=market, testnet=True, client=client), seen


async def test_spot_testnet_buy_uses_quote_qty_and_signs():
    b, seen = mk()
    assert b.base == "https://testnet.binance.vision"
    f = await b.open("BTCUSDT", Signal.BUY, 20, 50_000)
    assert f.price == pytest.approx(50_000) and f.qty == pytest.approx(0.0004) and f.fee == pytest.approx(0.02)
    q = dict(urllib.parse.parse_qsl(seen[-1].url.query.decode()))
    assert q["side"] == "BUY" and q["quoteOrderQty"] == "20.00" and q["type"] == "MARKET"


async def test_spot_cannot_short_and_min_notional():
    b, _ = mk()
    with pytest.raises(RuntimeError, match="short"):
        await b.open("BTCUSDT", Signal.SELL, 20, 50_000)
    with pytest.raises(RuntimeError, match="minimum"):
        await b.open("BTCUSDT", Signal.BUY, 1, 50_000)


async def test_spot_close_rounds_to_step():
    b, seen = mk()
    t = Trade("x", "BTCUSDT", Signal.BUY, 0.000399123, 20, 50_000, 0)
    await b.close("BTCUSDT", t, 50_100)
    q = dict(urllib.parse.parse_qsl(seen[-1].url.query.decode()))
    assert q["side"] == "SELL" and float(q["quantity"]) == pytest.approx(0.00039)


async def test_futures_short_reduce_only_close():
    b, seen = mk("futures")
    assert b.base == "https://demo-fapi.binance.com" and b.supports_short
    await b.open("BTCUSDT", Signal.SELL, 20, 50_000)
    q = dict(urllib.parse.parse_qsl(seen[-1].url.query.decode()))
    assert q["side"] == "SELL" and float(q["quantity"]) == pytest.approx(0.0004)
    t = Trade("x", "BTCUSDT", Signal.SELL, 0.0004, 20, 50_000, 0)
    await b.close("BTCUSDT", t, 49_900)
    q = dict(urllib.parse.parse_qsl(seen[-1].url.query.decode()))
    assert q["side"] == "BUY" and q["reduceOnly"] == "true"


async def test_spot_balance():
    b, _ = mk()
    assert await b.balance() == {"USDT": 100.0}


def test_make_broker_needs_env(settings, monkeypatch):
    from nextcandle.execution import make_broker

    settings.execution.broker = "binance-spot-testnet"
    monkeypatch.delenv("BINANCE_TESTNET_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="BINANCE_TESTNET_API_KEY"):
        make_broker(settings)
    monkeypatch.setenv("BINANCE_TESTNET_API_KEY", "a")
    monkeypatch.setenv("BINANCE_TESTNET_API_SECRET", "b")
    assert make_broker(settings).name == "binance-spot-testnet"
    json.dumps({})
