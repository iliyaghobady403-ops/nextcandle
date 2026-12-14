from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "engulfing_level",
    "Engulfing candle at support or resistance",
    "A bullish engulfing candle whose low tags the recent swing low (support) votes up; a bearish engulfing at the recent swing high votes down.",
    {"lookback": 20, "tol_atr": 0.5, "need_level": True},
    {"lookback": [20, 50], "tol_atr": [0.3, 1.0], "need_level": [True, False]},
)
def engulfing_level(b: Bars, lookback: int, tol_atr: float, need_level: bool) -> np.ndarray:
    po, pc = shift(b.o), shift(b.c)
    bull = (pc < po) & (b.c > b.o) & (b.c >= po) & (b.o <= pc)
    bear = (pc > po) & (b.c < b.o) & (b.c <= po) & (b.o >= pc)
    if need_level:
        a = atr(b.h, b.l, b.c)
        sup = shift(rolling_min(b.l, lookback))
        res = shift(rolling_max(b.h, lookback))
        bull &= b.l <= sup + tol_atr * a
        bear &= b.h >= res - tol_atr * a
    return bull.astype(int) - bear.astype(int)
