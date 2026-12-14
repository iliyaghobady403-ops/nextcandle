from __future__ import annotations

import numpy as np

from ..indicators import bollinger, ema
from ..models import Bars
from .base import register


@register(
    "bb_momentum",
    "Close outside the Bollinger band, with the trend",
    "A close above the upper band (default 20, 2) is fresh upward pressure: vote up if price is also above the trend average. A close under the lower band below the average votes down.",
    {"n": 20, "k": 2.0, "trend": 200},
    {"k": [2.0, 2.5], "trend": [0, 200]},
    family="momentum",
)
def bb_momentum(b: Bars, n: int, k: float, trend: int) -> np.ndarray:
    lo, _, up = bollinger(b.c, n, k)
    upv, dnv = b.c > up, b.c < lo
    if trend:
        e = ema(b.c, trend)
        upv &= b.c > e
        dnv &= b.c < e
    return upv.astype(int) - dnv.astype(int)
