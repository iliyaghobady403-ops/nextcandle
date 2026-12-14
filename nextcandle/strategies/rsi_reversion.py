from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register


@register(
    "rsi_reversion",
    "Short RSI pullback in the direction of the trend",
    "Price above its long average with a deeply oversold short RSI votes up (buy the dip in an uptrend); price below the average with overbought RSI votes down.",
    {"n": 2, "lo": 10, "hi": 90, "trend": 200},
    {"n": [2, 5], "lo": [5, 15], "trend": [50, 200]},
    family="mean reversion",
)
def rsi_reversion(b: Bars, n: int, lo: float, hi: float, trend: int) -> np.ndarray:
    r = rsi(b.c, n)
    t = sma(b.c, trend)
    hi = 100 - lo if hi == 90 and lo != 10 else hi
    return ((b.c > t) & (r < lo)).astype(int) - ((b.c < t) & (r > hi)).astype(int)
