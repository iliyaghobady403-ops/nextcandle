from __future__ import annotations

import numpy as np

from ..indicators import sma
from ..models import Bars
from .base import register, shift


@register(
    "ssl_channel",
    "SSL channel direction",
    "Two averages, one of highs and one of lows. Close above the high average flips the channel bullish, close below the low average flips it bearish; vote the current side (or only the flip).",
    {"n": 10, "flip_only": False},
    {"n": [10, 20], "flip_only": [False, True]},
    family="trend following",
)
def ssl_channel(b: Bars, n: int, flip_only: bool) -> np.ndarray:
    sh, sl = sma(b.h, n), sma(b.l, n)
    state = np.zeros(len(b))
    for i in range(1, len(b)):
        state[i] = 1 if b.c[i] > sh[i] else -1 if b.c[i] < sl[i] else state[i - 1]
    if flip_only:
        state = np.where(state != shift(state, 1, 0), state, 0)
    return state
