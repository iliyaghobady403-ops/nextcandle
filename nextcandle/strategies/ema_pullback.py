from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register


@register(
    "ema_pullback",
    "Trend pullback to the moving average",
    "In an uptrend (fast EMA over slow EMA, price over slow EMA), wait for price to dip into the fast EMA and close back up. Mirror for downtrends.",
    {"fast": 20, "slow": 50, "tol": 0.001},
    {"fast": [10, 20], "slow": [50, 100], "tol": [0.0005, 0.002]},
    family="trend following",
)
def ema_pullback(b: Bars, fast: int, slow: int, tol: float) -> np.ndarray:
    ef, es = ema(b.c, fast), ema(b.c, slow)
    up = (ef > es) & (b.c > es) & (b.l <= ef * (1 + tol)) & (b.c > b.o) & (b.c > ef)
    dn = (ef < es) & (b.c < es) & (b.h >= ef * (1 - tol)) & (b.c < b.o) & (b.c < ef)
    return up.astype(int) - dn.astype(int)
