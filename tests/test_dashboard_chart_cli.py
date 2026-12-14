from fastapi.testclient import TestClient

from nextcandle.chart import render_chart
from nextcandle.cli import main
from nextcandle.dashboard import create_app
from nextcandle.data import ReplayData
from nextcandle.engine import Engine
from nextcandle.execution import PaperBroker
from nextcandle.strategies import Ensemble


def test_render_chart_png(candles):
    png = render_chart(candles[-120:], "BTCUSDT", "5m")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 10_000


async def test_dashboard_api(settings, candles):
    e = Engine(settings, ReplayData(candles), PaperBroker(), Ensemble.default(), None, renderer=lambda *a, **k: b"png")
    await e.replay(candles, start=300, max_cycles=20)
    c = TestClient(create_app(e))
    assert "nextcandle" in c.get("/").text
    s = c.get("/api/state").json()
    assert s["symbol"] == "BTCUSDT" and len(s["candles"]) == 140 and s["ai_enabled"] is False
    assert c.get("/api/chart.png").status_code == 200
    assert c.post("/api/stop").json() == {"killed": True}
    assert c.get("/api/state").json()["risk"]["killed"] is True
    assert c.get("/static/style.css").status_code == 200


def test_cli_backtest_and_optimize(capsys):
    from conftest import SAMPLE

    main(["backtest", "--csv", str(SAMPLE), "--interval", "5m"])
    out = capsys.readouterr().out
    assert "hit rate" in out and "ensemble" in out
    main(["optimize", "--csv", str(SAMPLE), "--interval", "5m", "--train", "300", "--test", "100", "--min-signals", "5"])
    out = capsys.readouterr().out
    assert "out-of-sample" in out


def test_config_rejects_unknown_and_live(tmp_path):
    import pytest

    from nextcandle.config import load_settings

    with pytest.raises(ValueError, match="unknown setting"):
        load_settings(None, {"risk": {"oops": 1}})
    with pytest.raises(ValueError, match="live trading is off"):
        load_settings(None, {"execution": {"broker": "binance-spot-live"}})
    p = tmp_path / "c.toml"
    p.write_text('symbol = "ETHUSDT"\n[risk]\ntrade_amount = 5\n')
    s = load_settings(p)
    assert s.symbol == "ETHUSDT" and s.risk.trade_amount == 5
