"""Binance REST orders (spot or USD-M futures), testnet or live, HMAC-signed.

Spot testnet:    https://testnet.binance.vision   (keys from testnet.binance.vision)
Futures testnet: https://demo-fapi.binance.com    (keys from the Binance futures demo)
Spot can't go short, so a SELL signal is skipped there (supports_short = False).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import time
import urllib.parse
from typing import Any

import httpx

from ..models import Fill, Signal, Trade

HOSTS = {
    ("spot", True): "https://testnet.binance.vision",
    ("spot", False): "https://api.binance.com",
    ("futures", True): "https://demo-fapi.binance.com",
    ("futures", False): "https://fapi.binance.com",
}


def _round_step(qty: float, step: float) -> float:
    if step <= 0:
        return qty
    n = math.floor(qty / step + 1e-9)
    decimals = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
    return round(n * step, decimals)


class BinanceBroker:
    def __init__(self, api_key: str, api_secret: str, market: str = "spot", testnet: bool = True, client: httpx.AsyncClient | None = None):
        if market not in ("spot", "futures"):
            raise ValueError("market must be spot or futures")
        self.market = market
        self.testnet = testnet
        self.base = HOSTS[(market, testnet)]
        self.name = f"binance-{market}-{'testnet' if testnet else 'live'}"
        self.supports_short = market == "futures"
        self._key = api_key
        self._secret = api_secret.encode()
        self._http = client or httpx.AsyncClient(timeout=10, headers={"X-MBX-APIKEY": api_key})
        self._filters: dict[str, dict[str, float]] = {}
        self._offset_ms = 0

    # -- plumbing --------------------------------------------------------
    def _path(self, spot: str, fut: str) -> str:
        return spot if self.market == "spot" else fut

    def _sign(self, params: dict[str, Any]) -> str:
        params = {**params, "timestamp": int(time.time() * 1000) + self._offset_ms, "recvWindow": 5000}
        q = urllib.parse.urlencode(params)
        sig = hmac.new(self._secret, q.encode(), hashlib.sha256).hexdigest()
        return f"{q}&signature={sig}"

    async def _signed(self, method: str, path: str, params: dict[str, Any]) -> Any:
        r = await self._http.request(method, f"{self.base}{path}?{self._sign(params)}")
        if r.status_code >= 400:
            raise RuntimeError(f"binance {r.status_code}: {r.text[:300]}")
        return r.json()

    async def sync_time(self) -> None:
        r = await self._http.get(f"{self.base}{self._path('/api/v3/time', '/fapi/v1/time')}")
        r.raise_for_status()
        self._offset_ms = int(r.json()["serverTime"]) - int(time.time() * 1000)

    async def _lot(self, symbol: str) -> dict[str, float]:
        if symbol not in self._filters:
            r = await self._http.get(f"{self.base}{self._path('/api/v3/exchangeInfo', '/fapi/v1/exchangeInfo')}", params={"symbol": symbol} if self.market == "spot" else None)
            r.raise_for_status()
            info = next(s for s in r.json()["symbols"] if s["symbol"] == symbol)
            f = {x["filterType"]: x for x in info["filters"]}
            lot = f.get("MARKET_LOT_SIZE") or f.get("LOT_SIZE") or {}
            step = float(lot.get("stepSize", 0) or 0) or float(f.get("LOT_SIZE", {}).get("stepSize", 0))
            mn = f.get("NOTIONAL") or f.get("MIN_NOTIONAL") or {}
            self._filters[symbol] = {"step": step, "min_qty": float(lot.get("minQty", 0)), "min_notional": float(mn.get("minNotional", mn.get("notional", 0)) or 0)}
        return self._filters[symbol]

    @staticmethod
    def _avg_price(o: dict[str, Any], ref: float) -> float:
        qty = float(o.get("executedQty", 0) or 0)
        quote = float(o.get("cummulativeQuoteQty", 0) or o.get("cumQuote", 0) or 0)
        if qty > 0 and quote > 0:
            return quote / qty
        return float(o.get("avgPrice", 0) or 0) or ref

    # -- Broker ----------------------------------------------------------
    async def open(self, symbol: str, side: Signal, quote_amount: float, ref_price: float) -> Fill:
        if side is Signal.SELL and not self.supports_short:
            raise RuntimeError("spot can't open a short; use binance-futures-* for SELL signals")
        lot = await self._lot(symbol)
        if lot["min_notional"] and quote_amount < lot["min_notional"]:
            raise RuntimeError(f"trade amount {quote_amount} is under the exchange minimum {lot['min_notional']}")
        if self.market == "spot":
            o = await self._signed("POST", "/api/v3/order", {"symbol": symbol, "side": "BUY", "type": "MARKET", "quoteOrderQty": f"{quote_amount:.2f}", "newOrderRespType": "FULL"})
        else:
            qty = _round_step(quote_amount / ref_price, lot["step"])
            o = await self._signed("POST", "/fapi/v1/order", {"symbol": symbol, "side": str(side), "type": "MARKET", "quantity": qty, "newOrderRespType": "RESULT"})
        qty = float(o.get("executedQty", 0) or 0)
        fee = sum(float(f.get("commission", 0)) for f in o.get("fills", []) if f.get("commissionAsset") in ("USDT", "BUSD", "USDC"))
        return Fill(side, qty, self._avg_price(o, ref_price), fee, int(o.get("transactTime", o.get("updateTime", time.time() * 1000))), str(o.get("orderId", "")))

    async def close(self, symbol: str, trade: Trade, ref_price: float) -> Fill:
        lot = await self._lot(symbol)
        exit_side = Signal.SELL if trade.side is Signal.BUY else Signal.BUY
        qty = _round_step(trade.qty * (0.999 if self.market == "spot" else 1), lot["step"])  # spot: leave room for the base-asset fee
        params: dict[str, Any] = {"symbol": symbol, "side": str(exit_side), "type": "MARKET", "quantity": qty}
        if self.market == "futures":
            params["reduceOnly"] = "true"
        o = await self._signed("POST", self._path("/api/v3/order", "/fapi/v1/order"), params)
        fee = sum(float(f.get("commission", 0)) for f in o.get("fills", []) if f.get("commissionAsset") in ("USDT", "BUSD", "USDC"))
        return Fill(exit_side, float(o.get("executedQty", qty) or qty), self._avg_price(o, ref_price), fee, int(o.get("transactTime", o.get("updateTime", time.time() * 1000))), str(o.get("orderId", "")))

    async def balance(self) -> dict[str, Any]:
        if self.market == "spot":
            acct = await self._signed("GET", "/api/v3/account", {"omitZeroBalances": "true"})
            return {b["asset"]: float(b["free"]) + float(b["locked"]) for b in acct.get("balances", []) if float(b["free"]) + float(b["locked"]) > 0}
        acct = await self._signed("GET", "/fapi/v3/balance", {})
        return {b["asset"]: float(b["balance"]) for b in acct if float(b["balance"]) > 0}

    async def aclose(self) -> None:
        await self._http.aclose()
