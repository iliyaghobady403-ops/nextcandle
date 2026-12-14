from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "donchian_breakout",
    "Channel breakout (turtle-style)",
    "A close above the highest high of the last n candles votes up, a close below the lowest low votes down. Classic trend following: buy strength, sell weakness.",
    {"n": 20},
    {"n": [10, 20, 55]},
    family="trend following",
)
def donchian_breakout(b: Bars, n: int) -> np.ndarray:
    hi = shift(rolling_max(b.h, n))
    lo = shift(rolling_min(b.l, n))
    return (b.c > hi).astype(int) - (b.c < lo).astype(int)
