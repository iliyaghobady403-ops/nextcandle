from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "momentum_last",
    "Baseline: follow the last n candles",
    "Not from any educator. Votes the direction of the last n-candle move. Kept to check whether the named strategies beat something this simple.",
    {"n": 1},
    {"n": [1, 3]},
    family="baseline",
)
def momentum_last(b: Bars, n: int) -> np.ndarray:
    return np.sign(b.c - shift(b.c, n))


@register(
    "reversal_last",
    "Baseline: fade the last n candles",
    "Not from any educator. Votes against the last n-candle move (short-term mean reversion).",
    {"n": 1},
    {"n": [1, 3]},
    family="baseline",
)
def reversal_last(b: Bars, n: int) -> np.ndarray:
    return -np.sign(b.c - shift(b.c, n))
