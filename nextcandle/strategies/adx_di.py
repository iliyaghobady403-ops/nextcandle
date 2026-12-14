from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register


@register(
    "adx_di",
    "ADX trend strength with DI direction",
    "Only when ADX shows a strong trend (over the threshold), vote with the stronger of +DI and -DI; stay out of weak, choppy markets.",
    {"n": 14, "thr": 25},
    {"n": [14], "thr": [20, 30]},
    family="trend following",
)
def adx_di(b: Bars, n: int, thr: float) -> np.ndarray:
    up = np.diff(b.h, prepend=b.h[0])
    dn = -np.diff(b.l, prepend=b.l[0])
    plus = ema(np.where((up > dn) & (up > 0), up, 0.0), n)
    minus = ema(np.where((dn > up) & (dn > 0), dn, 0.0), n)
    strong = adx(b.h, b.l, b.c, n) > thr
    return (strong & (plus > minus)).astype(int) - (strong & (minus > plus)).astype(int)
