"""The trading loop: capture at T-10s, decide, trade at the next open, score every call."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .ai.base import Predictor
from .chart import BrowserCapture, render_chart
from .clock import ExchangeClock, next_boundary
from .config import Settings
from .data.base import DataSource, interval_ms
from .execution.base import Broker
from .indicators import snapshot
from .ledger import Ledger
from .models import Bars, Candle, Decision, Signal, Trade
from .risk import RiskManager
from .strategies import Ensemble

log = logging.getLogger(__name__)


class Scoreboard:
    """Live hit rate of each decision source on the candles it called."""

    def __init__(self) -> None:
        self.data: dict[str, list[int]] = {}

    def add(self, source: str, hit: bool) -> None:
        h, n = self.data.get(source, [0, 0])
        self.data[source] = [h + int(hit), n + 1]

    def to_dict(self) -> dict[str, Any]:
        return {k: {"hits": h, "calls": n, "hit_rate": round(h / n, 4) if n else None} for k, (h, n) in self.data.items()}


class Engine:
    def __init__(
        self,
        s: Settings,
        data: DataSource,
        broker: Broker,
        ensemble: Ensemble,
        predictor: Predictor | None = None,
        ledger: Ledger | None = None,
        clock: ExchangeClock | None = None,
        ai_note: str = "",
        renderer: Callable[..., bytes] = render_chart,
    ):
        self.s = s
        self.data = data
        self.broker = broker
        self.ensemble = ensemble
        self.predictor = predictor
        self.ledger = ledger or Ledger(s.execution.ledger_path)
        self.clock = clock or ExchangeClock(data.server_time_ms)
        self.risk = RiskManager(s.risk)
        self.renderer = renderer
        self.step = interval_ms(s.interval)
        self.candles: list[Candle] = []
        self.pending: dict[int, dict[str, Decision]] = {}  # target candle open_time -> decisions
        self.open_trades: list[tuple[int, Trade]] = []  # (close at boundary, trade)
        self.scores = Scoreboard()
        self.events: deque[dict[str, Any]] = deque(maxlen=200)
        self.browser = BrowserCapture(s.capture.url) if s.capture.mode == "browser" and s.capture.url else None
        self._open_seen: dict[int, float] = {}
        self._new_candle = asyncio.Event()
        self._params_mtime = self._params_file_mtime()
        self.state: dict[str, Any] = {
            "status": "starting",
            "symbol": s.symbol,
            "interval": s.interval,
            "broker": broker.name,
            "ai_enabled": predictor is not None,
            "ai_note": ai_note or ("AI on" if predictor else "AI off (rules only)"),
            "ai_name": getattr(predictor, "name", None),
            "ai_model": getattr(predictor, "model", None),
            "last_decision": None,
            "last_rules": None,
            "next_boundary": None,
            "started": int(time.time() * 1000),
            "errors": deque(maxlen=20),
            "strategy_set": [m.key for m in ensemble.members],
        }
        Path(s.capture.save_dir).mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- data
    def _ingest(self, c: Candle) -> None:
        if self.candles and c.open_time == self.candles[-1].open_time:
            self.candles[-1] = c
        elif not self.candles or c.open_time > self.candles[-1].open_time:
            if self.candles and not self.candles[-1].closed:
                self.candles[-1].closed = True
            self.candles.append(c)
            self._open_seen.setdefault(c.open_time, c.open)
            self._new_candle.set()
            del self.candles[: max(0, len(self.candles) - self.s.history)]
        self.state["price"] = c.close

    async def _stream(self) -> None:
        async for c in self.data.stream(self.s.symbol, self.s.interval):
            self._ingest(c)

    # ------------------------------------------------------------ decide
    def market_payload(self, window: list[Candle], seconds_to_close: float, votes: dict[str, int] | None) -> dict[str, Any]:
        b = Bars.from_candles(window)
        last = window[-20:]
        payload: dict[str, Any] = {
            "symbol": self.s.symbol,
            "interval": self.s.interval,
            "seconds_to_close": round(seconds_to_close, 1),
            "indicators": snapshot(b),
            "last_candles_ohlcv": [[round(k.open, 8), round(k.high, 8), round(k.low, 8), round(k.close, 8), round(k.volume, 4)] for k in last],
        }
        if votes is not None and self.s.ai.send_strategy_votes:
            payload["ensemble"] = self.ensemble.summary(votes)
        return payload

    async def capture(self, window: list[Candle]) -> bytes | None:
        if not self.s.ai.send_image and self.predictor is not None:
            return None
        try:
            if self.browser is not None:
                return await self.browser.shot()
            return await asyncio.to_thread(self.renderer, window[-self.s.capture.candles :], self.s.symbol, self.s.interval)
        except Exception as e:
            self._error(f"chart capture failed: {e}")
            return None

    async def decide(self, window: list[Candle], seconds_to_close: float, deadline_s: float) -> tuple[Decision, Decision, bytes | None]:
        t0 = time.perf_counter()
        b = Bars.from_candles(window)
        rules = self.ensemble.decide(b)
        png = await self.capture(window)
        if self.predictor is None:
            final = rules
        elif self.s.ai.call_when == "rules_fire" and rules.signal is Signal.NO_TRADE:
            final = Decision(Signal.NO_TRADE, 0.0, "rules had no candidate, AI not asked", "ensemble", votes=rules.votes)
        else:
            left = deadline_s - (time.perf_counter() - t0)
            payload = self.market_payload(window, seconds_to_close, rules.votes)
            final = await self.predictor.predict(png, payload, left)
            final.votes = rules.votes
        if png:
            self._save_png(png)
        return final, rules, png

    def _save_png(self, png: bytes) -> None:
        d = Path(self.s.capture.save_dir)
        (d / "latest.png").write_bytes(png)

    # ------------------------------------------------------------ boundary
    def _score(self, closed: Candle) -> None:
        decs = self.pending.pop(closed.open_time, None)
        if not decs:
            return
        move = 1 if closed.close > closed.open else -1 if closed.close < closed.open else 0
        for key, d in decs.items():
            if d.signal is Signal.NO_TRADE or move == 0:
                continue
            if key == "rules" and decs["final"].source == "ensemble":
                continue
            hit = d.signal.direction == move
            self.scores.add("rules" if key == "rules" else d.source, hit)
            if key == "final":
                self.ledger.write("score", candle=closed.open_time, signal=str(d.signal), source=d.source, hit=hit, move=move)
        self.state["scores"] = self.scores.to_dict()

    async def on_boundary(self, boundary: int, open_price: float, closed: Candle | None) -> None:
        """A new candle opened at `boundary`: score, close what is due, open what was decided."""
        self.risk.on_candle()
        if closed is not None:
            self._score(closed)
        for due, t in list(self.open_trades):
            if due <= boundary:
                await self._close(t, open_price)
                self.open_trades.remove((due, t))
        decs = self.pending.get(boundary)
        if not decs:
            return
        d = decs["final"]
        v = self.risk.check(d)
        if v.ok and d.signal is Signal.SELL and not self.broker.supports_short:
            v.ok, v.reason = False, f"{self.broker.name} can't short"
        if not v.ok:
            if d.signal is not Signal.NO_TRADE:
                self._event("skip", f"{d.signal} skipped: {v.reason}")
            return
        try:
            f = await self.broker.open(self.s.symbol, d.signal, self.s.risk.trade_amount, open_price)
        except Exception as e:
            self._error(f"order failed: {e}")
            return
        t = Trade(uuid.uuid4().hex[:8], self.s.symbol, d.signal, f.qty, self.s.risk.trade_amount, f.price, boundary, fees=f.fee, confidence=d.confidence, broker=self.broker.name)
        self.risk.on_open()
        self.open_trades.append((boundary + self.s.execution.hold_candles * self.step, t))
        self.ledger.write("open", **t.to_dict())
        self._event("open", f"{t.side} {t.qty:.6g} @ {t.entry_price:,.2f} (conf {d.confidence:.2f})")

    async def _close(self, t: Trade, price: float) -> None:
        try:
            f = await self.broker.close(self.s.symbol, t, price)
        except Exception as e:
            self._error(f"close failed for {t.id}: {e}")
            return
        t.exit_price, t.exit_time = f.price, f.time_ms
        t.fees += f.fee
        t.pnl = (t.exit_price - t.entry_price) * t.qty * t.side.direction - t.fees
        self.risk.on_close(t.pnl)
        self.ledger.write("close", **t.to_dict())
        self._event("close", f"{t.side} closed @ {t.exit_price:,.2f}, pnl {t.pnl:+.4f}")

    # ------------------------------------------------------------ strategy hot reload
    def _params_file_mtime(self) -> float:
        p = self.s.strategy.params_file
        return Path(p).stat().st_mtime if p and Path(p).exists() else 0.0

    def maybe_reload_strategies(self) -> bool:
        """Pick up a new ensemble written by `nextcandle optimize --save` without restarting."""
        m = self._params_file_mtime()
        if not m or m == self._params_mtime:
            return False
        self._params_mtime = m
        try:
            self.ensemble = Ensemble.from_file(self.s.strategy.params_file, self.s.strategy.min_agreement)
        except Exception as e:
            self._error(f"could not load {self.s.strategy.params_file}: {e}")
            return False
        self.state["strategy_set"] = [mm.key for mm in self.ensemble.members]
        self._event("reload", "new strategy set: " + ", ".join(k.split("(")[0] for k in self.state["strategy_set"]))
        return True

    # ------------------------------------------------------------ helpers
    def _event(self, kind: str, text: str) -> None:
        self.events.appendleft({"ts": int(time.time() * 1000), "kind": kind, "text": text})
        log.info("%s: %s", kind, text)

    def _error(self, text: str) -> None:
        self.state["errors"].appendleft({"ts": int(time.time() * 1000), "text": text})
        self._event("error", text)

    def record(self, target: int, final: Decision, rules: Decision) -> None:
        self.pending[target] = {"final": final, "rules": rules}
        self.state["last_decision"] = {**final.to_dict(), "target": target}
        self.state["last_rules"] = rules.to_dict()
        self.ledger.write("decision", target=target, final=final.to_dict(), rules=rules.to_dict())
        self._event("decision", f"{final.signal} ({final.source}, conf {final.confidence:.2f}, {final.latency_ms:.0f} ms): {final.reason}")

    async def refresh_balance(self) -> None:
        try:
            self.state["balance"] = await self.broker.balance()
        except Exception as e:
            self._error(f"balance failed: {e}")

    # ------------------------------------------------------------ live loop
    async def run(self, max_cycles: int | None = None, stop: asyncio.Event | None = None) -> None:
        await self.clock.sync()
        self.candles = await self.data.history(self.s.symbol, self.s.interval, self.s.history)
        stream = asyncio.create_task(self._stream())
        await self.refresh_balance()
        lead = self.s.capture.lead_seconds * 1000
        cycles = 0
        self.state["status"] = "running"
        try:
            while not (stop and stop.is_set()) and (max_cycles is None or cycles < max_cycles):
                if time.time() - self.clock.synced_at > 600:
                    await self.clock.sync()
                boundary = next_boundary(self.clock.now_ms(), self.step)
                if boundary - self.clock.now_ms() < lead - 500:  # too late for this candle
                    boundary += self.step
                self.state["next_boundary"] = boundary
                self.maybe_reload_strategies()
                await self.clock.sleep_until(boundary - lead)
                window = [c for c in self.candles if c.open_time < boundary][-self.s.history :]
                if len(window) < 60:
                    self._error("not enough candles yet")
                    await asyncio.sleep(1)
                    continue
                window[-1] = Candle(**{**window[-1].to_dict(), "closed": False})
                left = (boundary - self.clock.now_ms()) / 1000
                deadline = min(self.s.ai.timeout_seconds, left - 0.3)
                final, rules, _ = await self.decide(window, left, deadline)
                self.record(boundary, final, rules)
                await self.clock.sleep_until(boundary)
                open_price = await self._wait_open(boundary)
                closed = next((c for c in self.candles if c.open_time == boundary - self.step), None)
                await self.on_boundary(boundary, open_price, closed)
                await self.refresh_balance()
                self.state["ledger"] = self.ledger.stats()
                cycles += 1
        finally:
            self.state["status"] = "stopped"
            stream.cancel()
            if self.browser:
                await self.browser.aclose()

    async def _wait_open(self, boundary: int, timeout: float = 3.0) -> float:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if boundary in self._open_seen:
                return self._open_seen[boundary]
            self._new_candle.clear()
            try:
                await asyncio.wait_for(self._new_candle.wait(), timeout=max(0.05, end - time.monotonic()))
            except TimeoutError:
                break
        return self.state.get("price") or self.candles[-1].close

    # ------------------------------------------------------------ replay (demo / tests)
    async def replay(self, candles: list[Candle], start: int = 200, pace_s: float = 0.0, max_cycles: int | None = None) -> None:
        """Drive the same decide/trade/score logic over recorded candles, no clock involved."""
        self.state["status"] = "replay"
        await self.refresh_balance()
        n = 0
        for i in range(start, len(candles) - 1):
            self.candles = candles[max(0, i - self.s.history + 1) : i + 1]
            window = list(self.candles)
            window[-1] = Candle(**{**window[-1].to_dict(), "closed": False})
            final, rules, _ = await self.decide(window, self.s.capture.lead_seconds, self.s.ai.timeout_seconds)
            nxt = candles[i + 1]
            self.record(nxt.open_time, final, rules)
            await self.on_boundary(nxt.open_time, nxt.open, candles[i])
            self.state["price"] = nxt.open
            self.state["next_boundary"] = nxt.close_time + 1
            await self.refresh_balance()
            self.state["ledger"] = self.ledger.stats()
            n += 1
            if max_cycles and n >= max_cycles:
                break
            if pace_s:
                await asyncio.sleep(pace_s)
        self.state["status"] = "replay finished"
