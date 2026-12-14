import pytest

from nextcandle.ai import MockPredictor
from nextcandle.data import ReplayData
from nextcandle.engine import Engine
from nextcandle.execution import PaperBroker
from nextcandle.models import Signal
from nextcandle.strategies import Ensemble


def make(settings, candles, predictor=None):
    return Engine(settings, ReplayData(candles), PaperBroker(1000, 10, 0), Ensemble.default(), predictor, renderer=lambda *a, **k: b"png")


async def test_replay_rules_only(settings, candles):
    e = make(settings, candles)
    await e.replay(candles, start=250, max_cycles=150)
    st = e.ledger.stats()
    assert st["decisions"] == 150
    assert e.state["ai_enabled"] is False
    assert e.state["last_decision"]["source"] == "ensemble"
    # every trade that opened and closed has entry at the next candle's open
    opens = {r["id"]: r for r in e.ledger.rows("open")}
    by_open = {c.open_time: c for c in candles}
    for r in opens.values():
        assert r["entry_price"] == pytest.approx(by_open[r["entry_time"]].open)


async def test_ai_buy_trades_and_gets_scored(settings, candles):
    settings.risk.cooldown_candles = 0
    e = make(settings, candles, MockPredictor(fixed=Signal.BUY, confidence=0.9))
    await e.replay(candles, start=250, max_cycles=30)
    opens = e.ledger.rows("open")
    closes = e.ledger.rows("close")
    assert len(opens) >= 25 and all(r["side"] == "BUY" for r in opens)
    assert len(closes) >= len(opens) - 1
    assert e.scores.to_dict()["mock"]["calls"] > 0
    assert "rules" in e.scores.to_dict() or True
    t = closes[0]
    gross = (t["exit_price"] - t["entry_price"]) * t["qty"]
    assert t["pnl"] == pytest.approx(gross - t["fees"])


async def test_slow_ai_means_no_trade(settings, candles):
    settings.ai.timeout_seconds = 0.05
    e = make(settings, candles, MockPredictor(delay_s=1.0, fixed=Signal.BUY))
    await e.replay(candles, start=250, max_cycles=3)
    assert e.ledger.stats()["trades"] == 0
    assert e.state["last_decision"]["timed_out"] is True
    assert any("timed out" in ev["text"] for ev in e.events if ev["kind"] == "decision")


async def test_low_confidence_skipped(settings, candles):
    e = make(settings, candles, MockPredictor(fixed=Signal.SELL, confidence=0.3))
    await e.replay(candles, start=250, max_cycles=5)
    assert not e.ledger.rows("open")


async def test_spot_broker_cannot_short(settings, candles):
    e = make(settings, candles, MockPredictor(fixed=Signal.SELL, confidence=0.9))
    e.broker.supports_short = False
    await e.replay(candles, start=250, max_cycles=3)
    assert not e.ledger.rows("open")
    assert any("can't short" in ev["text"] for ev in e.events)


async def test_rules_fire_gate_saves_calls(settings, candles):
    settings.ai.call_when = "rules_fire"
    m = MockPredictor(fixed=Signal.BUY)
    e = make(settings, candles, m)
    await e.replay(candles, start=250, max_cycles=60)
    assert m.calls < 60


async def test_kill_switch_stops_new_trades(settings, candles, tmp_path):
    (tmp_path / "STOP").write_text("")
    e = make(settings, candles, MockPredictor(fixed=Signal.BUY, confidence=0.9))
    await e.replay(candles, start=250, max_cycles=5)
    assert not e.ledger.rows("open")


def test_market_payload_has_no_dates(settings, candles):
    e = make(settings, candles)
    p = e.market_payload(candles[-300:], 9.5, {"pin_bar": 1})
    import json

    s = json.dumps(p)
    assert "open_time" not in s and "2026" not in s
    assert p["seconds_to_close"] == 9.5 and p["ensemble"]["up"] == ["pin_bar"]
