from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "macd_trend",
    "MACD cross with a 200 EMA trend filter",
    "Above the long EMA, a MACD line crossing up through its signal line below zero votes up; below the EMA, a cross down above zero votes down.",
    {"trend": 200, "fast": 12, "slow": 26, "signal": 9},
    {"trend": [100, 200], "fast": [8, 12], "slow": [21, 26]},
    family="trend following",
)
def macd_trend(b: Bars, trend: int, fast: int, slow: int, signal: int) -> np.ndarray:
    line, sig, _ = macd(b.c, fast, slow, signal)
    e = ema(b.c, trend)
    up_x = (line > sig) & (shift(line) <= shift(sig))
    dn_x = (line < sig) & (shift(line) >= shift(sig))
    return (up_x & (line < 0) & (b.c > e)).astype(int) - (dn_x & (line > 0) & (b.c < e)).astype(int)
