from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register


@register(
    "bb_fade",
    "Range fade at the Bollinger bands",
    "In a quiet market (ADX under adx_max), a close below the lower band votes up and a close above the upper band votes down: buy support, sell resistance inside a range.",
    {"n": 20, "k": 2.0, "adx_max": 20},
    {"k": [2.0, 2.5], "adx_max": [20, 25]},
    family="mean reversion",
)
def bb_fade(b: Bars, n: int, k: float, adx_max: float) -> np.ndarray:
    lo, _, up = bollinger(b.c, n, k)
    quiet = adx(b.h, b.l, b.c) < adx_max
    return (quiet & (b.c < lo)).astype(int) - (quiet & (b.c > up)).astype(int)
