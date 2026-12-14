from __future__ import annotations

import numpy as np

from ..indicators import rolling_max, rolling_min, rsi
from ..models import Bars
from .base import register


@register(
    "rsi_divergence",
    "RSI divergence at a fresh swing",
    "Price makes a lower low than its previous swing low while RSI makes a higher low: selling is fading, vote up. A higher high in price with a lower RSI high votes down.",
    {"n": 14, "swing": 5, "span": 30},
    {"n": [9, 14], "swing": [3, 5], "span": [20, 40]},
    family="mean reversion",
)
def rsi_divergence(b: Bars, n: int, swing: int, span: int) -> np.ndarray:
    r = rsi(b.c, n)
    out = np.zeros(len(b))
    lows = rolling_min(b.l, swing)
    highs = rolling_max(b.h, swing)
    for i in range(span + swing, len(b)):
        if np.isnan(r[i]):
            continue
        if b.l[i] <= lows[i]:  # new short-term low now
            j0, j1 = i - span, i - swing
            j = j0 + int(np.argmin(b.l[j0:j1]))
            if b.l[i] < b.l[j] and r[i] > r[j] + 2 and r[i] < 45:
                out[i] = 1
        if b.h[i] >= highs[i]:
            j0, j1 = i - span, i - swing
            j = j0 + int(np.argmax(b.h[j0:j1]))
            if b.h[i] > b.h[j] and r[i] < r[j] - 2 and r[i] > 55:
                out[i] = -1
    return out
