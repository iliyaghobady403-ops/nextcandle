from __future__ import annotations

import numpy as np

from ..indicators import sma
from ..models import Bars
from .base import register


@register(
    "ma200_side",
    "Which side of the long moving average",
    "The oldest trend filter there is: above the long average the trend is up, below it is down. Votes every candle, so it mainly serves as context for the other rules.",
    {"n": 200, "band": 0.0},
    {"n": [100, 200], "band": [0.0, 0.002]},
    family="trend following",
)
def ma200_side(b: Bars, n: int, band: float) -> np.ndarray:
    m = sma(b.c, n)
    return (b.c > m * (1 + band)).astype(int) - (b.c < m * (1 - band)).astype(int)
