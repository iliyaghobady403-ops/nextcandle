import math

import numpy as np
import pytest

from nextcandle.models import Bars, Candle
from nextcandle.research import backtest, binom_p_two_sided, next_returns, score_votes, walk_forward, wilson


def test_binomial_and_wilson():
    assert binom_p_two_sided(50, 100) == pytest.approx(1.0)
    assert binom_p_two_sided(60, 100) == pytest.approx(0.0569, abs=1e-3)
    assert binom_p_two_sided(0, 0) == 1.0
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.19, abs=0.01)


def test_score_votes_fee_math():
    c = [Candle(i, 100, 101, 99, 100 + (1 if i % 2 else -1), 1, i + 1) for i in range(10)]
    b = Bars.from_candles(c)
    nxt = next_returns(b)
    votes = np.ones(10, dtype=np.int8)
    s = score_votes(votes, nxt, 0, 9, fee_bps=10)
    assert s.signals == 9 and s.hits == 5  # next candle up on odd i
    assert s.gross_sum == pytest.approx(0.01)
    assert s.ret_sum == pytest.approx(0.01 - 9 * 0.002)


def test_backtest_report(candles):
    r = backtest(candles)
    assert r["candles"] == len(candles)
    assert "ensemble" in r["strategies"]
    row = r["strategies"]["momentum_last"]
    assert row["signals"] > 300 and 0 <= row["hit_rate"] <= 1


def _regime_candles(n, flip_at):
    """Momentum works before flip_at and mean reversion after it."""
    rng = np.random.default_rng(3)
    out, price, prev = [], 100.0, 1
    for i in range(n):
        d = prev if i < flip_at else -prev
        if rng.random() < 0.2:
            d = -d
        o = price
        c = o * (1 + d * 0.002)
        out.append(Candle(i * 60_000, o, max(o, c) * 1.0005, min(o, c) * 0.9995, c, 1.0, i * 60_000 + 59_999))
        price, prev = c, (1 if c > o else -1)
    return out


def test_walk_forward_only_reports_unseen_windows():
    c = _regime_candles(3400, flip_at=1600)
    r = walk_forward(c, train_bars=800, test_bars=400, fee_bps=0, strategies=["momentum_last", "reversal_last"], top_k=1, warmup=10)
    assert r["folds"] >= 3
    first, last = r["fold_detail"][0], r["fold_detail"][-1]
    assert first["picks"][0].startswith("momentum_last")
    assert first["test"]["hit_rate"] > 0.7
    # the first fold tested on the new regime still uses what it learned on the old one, and pays for it
    crossing = [f for f in r["fold_detail"] if f["test_range"][0] >= 1600 and f["train_range"][0] < 1600]
    assert crossing and crossing[0]["test"]["hit_rate"] < 0.6
    assert last["picks"][0].startswith("reversal_last")
    assert not math.isnan(r["oos_best_single"]["hit_rate"])
