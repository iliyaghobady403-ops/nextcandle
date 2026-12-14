import numpy as np
import pytest

from nextcandle.indicators import adx, atr, bollinger, ema, macd, rsi, sma, snapshot, stochastic
from nextcandle.models import Bars


def test_sma_and_ema_basic():
    x = np.arange(1, 11, dtype=float)
    assert np.isnan(sma(x, 3)[1])
    assert sma(x, 3)[2] == pytest.approx(2.0)
    e = ema(x, 3)
    assert e[2] == pytest.approx(2.0)
    assert e[3] == pytest.approx(3.0)  # 4*0.5 + 2*0.5


def test_rsi_bounds_and_extremes():
    up = np.arange(1, 50, dtype=float)
    assert rsi(up, 14)[-1] == pytest.approx(100.0)
    flat = np.ones(40)
    assert rsi(flat, 14)[-1] == pytest.approx(50.0)
    noise = np.cumsum(np.random.default_rng(1).normal(size=300)) + 100
    r = rsi(noise, 14)
    assert np.nanmin(r) >= 0 and np.nanmax(r) <= 100


def test_bands_atr_adx_stoch(candles):
    b = Bars.from_candles(candles)
    lo, mid, up = bollinger(b.c)
    ok = ~np.isnan(mid)
    assert (lo[ok] <= mid[ok]).all() and (mid[ok] <= up[ok]).all()
    assert np.nanmin(atr(b.h, b.l, b.c)) > 0
    a = adx(b.h, b.l, b.c)
    assert np.nanmin(a) >= 0 and np.nanmax(a) <= 100
    k, d = stochastic(b.h, b.l, b.c)
    assert np.nanmin(k) >= 0 and np.nanmax(k) <= 100
    line, sig, hist = macd(b.c)
    assert np.allclose(hist[~np.isnan(hist)], (line - sig)[~np.isnan(hist)])


def test_indicators_never_look_ahead(candles):
    b = Bars.from_candles(candles)
    cut = 400
    short = b.slice(0, cut)
    for full, part in [
        (ema(b.c, 21), ema(short.c, 21)),
        (rsi(b.c), rsi(short.c)),
        (atr(b.h, b.l, b.c), atr(short.h, short.l, short.c)),
        (adx(b.h, b.l, b.c), adx(short.h, short.l, short.c)),
        (bollinger(b.c)[2], bollinger(short.c)[2]),
    ]:
        np.testing.assert_allclose(full[:cut], part, equal_nan=True)


def test_snapshot_is_json_friendly(candles):
    import json

    s = snapshot(Bars.from_candles(candles))
    json.dumps(s)
    assert s["price"] == candles[-1].close
    assert s["last_candle"] in ("bull", "bear", "doji")
