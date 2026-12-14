from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "stoch_trend",
    "Stochastic cross in the trend direction",
    "With price above the trend EMA, %K crossing up through %D from oversold votes up; below the EMA, a cross down from overbought votes down.",
    {"k": 14, "trend": 50, "lo": 20, "hi": 80},
    {"k": [5, 14], "trend": [50, 200], "lo": [20, 30]},
    family="momentum",
)
def stoch_trend(b: Bars, k: int, trend: int, lo: float, hi: float) -> np.ndarray:
    kk, dd = stochastic(b.h, b.l, b.c, k)
    hi = 100 - lo
    e = ema(b.c, trend)
    up = (kk > dd) & (shift(kk) <= shift(dd)) & (shift(kk) < lo) & (b.c > e)
    dn = (kk < dd) & (shift(kk) >= shift(dd)) & (shift(kk) > hi) & (b.c < e)
    return up.astype(int) - dn.astype(int)
