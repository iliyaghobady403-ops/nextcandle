from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "supertrend",
    "Supertrend (ATR trailing stop) direction",
    "An ATR-based trailing line flips when price closes through it; the vote is the current side of the line. Only votes on the flip when mode is 'flip'.",
    {"n": 10, "mult": 3.0, "flip_only": False},
    {"n": [10, 14], "mult": [2.0, 3.0], "flip_only": [False, True]},
    family="trend following",
)
def supertrend(b: Bars, n: int, mult: float, flip_only: bool) -> np.ndarray:
    a = atr(b.h, b.l, b.c, n)
    mid = (b.h + b.l) / 2
    upper, lower = mid + mult * a, mid - mult * a
    d = np.zeros(len(b))
    fu, fl = upper.copy(), lower.copy()
    for i in range(1, len(b)):
        if np.isnan(a[i]):
            continue
        if not np.isnan(fu[i - 1]):
            fu[i] = upper[i] if (upper[i] < fu[i - 1] or b.c[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = lower[i] if (lower[i] > fl[i - 1] or b.c[i - 1] < fl[i - 1]) else fl[i - 1]
        prev = d[i - 1] or 1
        d[i] = 1 if b.c[i] > fu[i - 1 if not np.isnan(fu[i - 1]) else i] else -1 if b.c[i] < fl[i - 1 if not np.isnan(fl[i - 1]) else i] else prev
    if flip_only:
        d = np.where(d != shift(d, 1, 0), d, 0)
    return d
