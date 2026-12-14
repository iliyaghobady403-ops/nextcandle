from __future__ import annotations

import numpy as np

from ..indicators import ema, rolling_max, rolling_min, sma
from ..models import Bars
from .base import register, shift


@register(
    "false_break",
    "False break of support or resistance",
    "In an uptrend, price pokes under the recent support and then closes back above it: the breakdown failed and trapped sellers, vote up. Mirror at resistance in a downtrend.",
    {"lookback": 20, "trend": 50},
    {"lookback": [10, 20, 50], "trend": [0, 50]},
)
def false_break(b: Bars, lookback: int, trend: int) -> np.ndarray:
    sup = shift(rolling_min(b.l, lookback))
    res = shift(rolling_max(b.h, lookback))
    u = (b.l < sup) & (b.c > sup) & (b.c > b.o)
    d = (b.h > res) & (b.c < res) & (b.c < b.o)
    if trend:
        e = ema(b.c, trend)
        u &= sma(b.c, 10) > e
        d &= sma(b.c, 10) < e
    return u.astype(int) - d.astype(int)
