from __future__ import annotations

import numpy as np

from ..indicators import adx, atr, bollinger, ema, macd, rolling_max, rolling_min, rsi, sma, stochastic  # noqa: F401
from ..models import Bars
from .base import register, shift


@register(
    "three_soldiers",
    "Three soldiers / three crows",
    "n strong candles in a row in one direction (each closing higher, body over half its range) show momentum; vote for one more.",
    {"n": 3, "min_body": 0.5},
    {"n": [3, 4], "min_body": [0.5, 0.65]},
    family="momentum",
)
def three_soldiers(b: Bars, n: int, min_body: float) -> np.ndarray:
    rng = np.maximum(b.h - b.l, 1e-12)
    strong_up = (b.c > b.o) & ((b.c - b.o) / rng >= min_body) & (b.c > shift(b.c))
    strong_dn = (b.c < b.o) & ((b.o - b.c) / rng >= min_body) & (b.c < shift(b.c))
    up = np.ones(len(b), bool)
    dn = np.ones(len(b), bool)
    for k in range(n):
        up &= shift(strong_up.astype(float), k, 0) > 0
        dn &= shift(strong_dn.astype(float), k, 0) > 0
    return up.astype(int) - dn.astype(int)
