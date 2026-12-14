from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "bb_squeeze",
    "Bollinger squeeze breakout",
    "When band width is in its lowest slice of the last 100 candles, the market is coiling; a close outside the bands votes in the breakout direction.",
    {"n": 20, "k": 2.0, "pct": 0.2, "window": 100},
    {"n": [20], "k": [1.5, 2.0], "pct": [0.1, 0.25]},
    family="volatility",
)
def bb_squeeze(b: Bars, n: int, k: float, pct: float, window: int) -> np.ndarray:
    lo, mid, up = bollinger(b.c, n, k)
    width = (up - lo) / mid
    w = np.nan_to_num(width, nan=np.inf)
    thr = np.full(len(b), np.nan)
    if len(b) >= window:
        win = np.lib.stride_tricks.sliding_window_view(w, window)
        thr[window - 1 :] = np.quantile(np.where(np.isinf(win), np.nan, win), pct, axis=1)
    squeezed = shift(w) <= shift(thr)
    return (squeezed & (b.c > up)).astype(int) - (squeezed & (b.c < lo)).astype(int)
