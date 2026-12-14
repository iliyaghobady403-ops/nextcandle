from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "pin_bar",
    "Pin bar rejection (hammer / shooting star)",
    "A long lower wick (at least wick_ratio times the body) near the recent low shows buyers rejecting lower prices; a long upper wick near the recent high shows sellers.",
    {"wick_ratio": 2.0, "lookback": 20, "tol_atr": 0.5},
    {"wick_ratio": [2.0, 3.0], "lookback": [20, 50], "tol_atr": [0.5, 1.0]},
)
def pin_bar(b: Bars, wick_ratio: float, lookback: int, tol_atr: float) -> np.ndarray:
    body = np.abs(b.c - b.o)
    rng = np.maximum(b.h - b.l, 1e-12)
    lower = np.minimum(b.o, b.c) - b.l
    upper = b.h - np.maximum(b.o, b.c)
    a = atr(b.h, b.l, b.c)
    sup = shift(rolling_min(b.l, lookback))
    res = shift(rolling_max(b.h, lookback))
    hammer = (lower >= wick_ratio * np.maximum(body, rng * 0.05)) & (upper <= 0.25 * rng) & (b.l <= sup + tol_atr * a)
    star = (upper >= wick_ratio * np.maximum(body, rng * 0.05)) & (lower <= 0.25 * rng) & (b.h >= res - tol_atr * a)
    return hammer.astype(int) - star.astype(int)
