from __future__ import annotations

import numpy as np

from ..indicators import ema, sma
from ..models import Bars
from .base import register, shift


@register(
    "vwap_dip",
    "Buy the dip to a rolling VWAP in an uptrend",
    "When price trades above its volume-weighted average and the trend is up, a dip that tags the VWAP and closes back above it votes up; the mirror in a downtrend votes down.",
    {"n": 48, "trend": 100},
    {"n": [24, 48, 96], "trend": [50, 100]},
    family="mean reversion",
)
def vwap_dip(b: Bars, n: int, trend: int) -> np.ndarray:
    tp = (b.h + b.l + b.c) / 3
    pv = sma(tp * b.v, n)
    vv = sma(b.v, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        vw = np.where(vv > 0, pv / vv, np.nan)
    e = ema(b.c, trend)
    u = (e > shift(e, 5)) & (b.l <= vw) & (b.c > vw) & (b.c > b.o)
    d = (e < shift(e, 5)) & (b.h >= vw) & (b.c < vw) & (b.c < b.o)
    return u.astype(int) - d.astype(int)
