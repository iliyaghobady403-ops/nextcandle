from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "inside_bar",
    "Inside bar breakout",
    "A candle that sits inside the previous one (the mother bar) is a pause; the first close beyond the mother bar's high or low votes that way.",
    {"trend": 0},
    {"trend": [0, 50]},
)
def inside_bar(b: Bars, trend: int) -> np.ndarray:
    mh, ml = shift(b.h, 2), shift(b.l, 2)
    inside_prev = (shift(b.h) <= mh) & (shift(b.l) >= ml)
    up = inside_prev & (b.c > mh)
    dn = inside_prev & (b.c < ml)
    if trend:
        e = ema(b.c, trend)
        up &= b.c > e
        dn &= b.c < e
    return up.astype(int) - dn.astype(int)
