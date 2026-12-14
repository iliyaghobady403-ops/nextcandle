import pytest

from nextcandle.config import RiskCfg
from nextcandle.execution import PaperBroker
from nextcandle.models import Decision, Signal, Trade
from nextcandle.risk import RiskManager


def d(sig=Signal.BUY, conf=0.8, **kw):
    return Decision(sig, conf, "", "test", **kw)


def test_risk_gate(tmp_path):
    r = RiskManager(RiskCfg(min_confidence=0.7, max_trades=2, daily_loss_cap=1.0, cooldown_candles=1, kill_switch_file=str(tmp_path / "STOP")))
    assert not r.check(d(Signal.NO_TRADE)).ok
    assert "timed out" in r.check(d(Signal.NO_TRADE, 0, timed_out=True)).reason
    assert not r.check(d(conf=0.69)).ok
    assert r.check(d()).ok
    r.on_open()
    r.on_close(-0.4)
    assert "cooling" in r.check(d()).reason
    r.on_candle()
    assert r.check(d()).ok
    r.on_open()
    assert "max trades" in r.check(d()).reason


def test_daily_cap_and_kill_switch(tmp_path):
    stop = tmp_path / "STOP"
    r = RiskManager(RiskCfg(daily_loss_cap=1.0, cooldown_candles=0, kill_switch_file=str(stop)))
    r.on_close(-1.5)
    assert "daily loss cap" in r.check(d()).reason
    r2 = RiskManager(RiskCfg(kill_switch_file=str(stop)))
    stop.write_text("")
    assert "kill switch" in r2.check(d()).reason
    stop.unlink()
    r2.kill()
    assert not r2.check(d()).ok


async def test_paper_long_and_short_pnl():
    b = PaperBroker(1000, fee_bps=10, slippage_bps=0)
    f = await b.open("BTCUSDT", Signal.BUY, 100, 50_000)
    assert f.qty == pytest.approx(0.002) and f.fee == pytest.approx(0.1)
    t = Trade("1", "BTCUSDT", Signal.BUY, f.qty, 100, f.price, 0, fees=f.fee)
    x = await b.close("BTCUSDT", t, 51_000)
    assert x.fee == pytest.approx(0.102)
    assert b.realized == pytest.approx(2.0 - 0.1 - 0.102)
    s = await b.open("BTCUSDT", Signal.SELL, 100, 50_000)
    ts = Trade("2", "BTCUSDT", Signal.SELL, s.qty, 100, s.price, 0, fees=s.fee)
    await b.close("BTCUSDT", ts, 49_000)
    assert b.realized == pytest.approx(2 * (2.0 - 0.1) - 0.102 - 0.098)


async def test_paper_refuses_more_than_balance():
    b = PaperBroker(10)
    with pytest.raises(RuntimeError):
        await b.open("BTCUSDT", Signal.BUY, 100, 1)
