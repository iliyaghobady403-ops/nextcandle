from __future__ import annotations

import numpy as np

from ..indicators import rolling_max, rolling_min
from ..models import Bars
from .base import register, shift


@register(
    "brooks_two_bars",
    "Two strong trend bars after a pullback",
    "After a pullback, a second consecutive bull bar closing near its high says the odds favour going higher; vote up. Two bear bars closing near their lows after a bounce vote down.",
    {"close_pct": 0.25, "pullback": 5},
    {"close_pct": [0.2, 0.33], "pullback": [3, 5]},
)
def brooks_two_bars(b: Bars, close_pct: float, pullback: int) -> np.ndarray:
    rng = np.maximum(b.h - b.l, 1e-12)
    bull = (b.c > b.o) & ((b.h - b.c) / rng <= close_pct)
    bear = (b.c < b.o) & ((b.c - b.l) / rng <= close_pct)
    pb_low = shift(rolling_min(b.l, pullback), 2)
    pb_high = shift(rolling_max(b.h, pullback), 2)
    dipped = shift(b.l, 2) <= pb_low  # the bar before the two was the low of the pullback
    popped = shift(b.h, 2) >= pb_high
    u = bull & (shift(bull.astype(float), 1, 0) > 0) & dipped
    d = bear & (shift(bear.astype(float), 1, 0) > 0) & popped
    return u.astype(int) - d.astype(int)
