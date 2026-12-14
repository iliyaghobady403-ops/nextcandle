from __future__ import annotations

import numpy as np

from ..indicators import ema
from ..models import Bars
from .base import register


def aroon(h: np.ndarray, l: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:  # noqa: E741
    up = np.full(len(h), np.nan)
    dn = np.full(len(h), np.nan)
    if len(h) > n:
        wh = np.lib.stride_tricks.sliding_window_view(h, n + 1)
        wl = np.lib.stride_tricks.sliding_window_view(l, n + 1)
        up[n:] = 100 * np.argmax(wh[:, ::-1] == wh.max(axis=1)[:, None], axis=1)
        dn[n:] = 100 * np.argmax(wl[:, ::-1] == wl.min(axis=1)[:, None], axis=1)
        up[n:] = 100 - up[n:] / n
        dn[n:] = 100 - dn[n:] / n
    return up, dn


@register(
    "aroon_trend",
    "Aroon fully stretched, with a 200 EMA filter",
    "Aroon Up at 100 with Aroon Down at 0 (a brand-new high and no recent low) above the 200 EMA votes up; the mirror below the EMA votes down.",
    {"n": 14, "trend": 200, "edge": 100},
    {"n": [14, 25], "trend": [0, 200], "edge": [100, 90]},
    family="trend following",
)
def aroon_trend(b: Bars, n: int, trend: int, edge: float) -> np.ndarray:
    up, dn = aroon(b.h, b.l, n)
    lo_edge = 100 - edge
    u = (up >= edge) & (dn <= lo_edge)
    d = (dn >= edge) & (up <= lo_edge)
    if trend:
        e = ema(b.c, trend)
        u &= b.c > e
        d &= b.c < e
    return u.astype(int) - d.astype(int)
