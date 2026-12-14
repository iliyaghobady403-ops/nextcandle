"""Technical indicators on numpy arrays. Every output has the input's length,
with NaN where there is not enough history yet. Value i only uses data up to i."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .models import Bars


def sma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if n <= 0 or len(x) < n:
        return out
    cs = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    out[n - 1 :] = (cs[n:] - cs[:-n]) / n
    return out


def ema(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if n <= 0 or len(x) < n:
        return out
    k = 2.0 / (n + 1)
    out[n - 1] = x[:n].mean()
    for i in range(n, len(x)):
        out[i] = x[i] * k + out[i - 1] * (1 - k)
    return out


def _wilder(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    out[n - 1] = np.nanmean(x[:n])
    for i in range(n, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    c = np.asarray(c, float)
    out = np.full(len(c), np.nan)
    if len(c) <= n:
        return out
    d = np.diff(c)
    up = _wilder(np.clip(d, 0, None), n)
    dn = _wilder(np.clip(-d, 0, None), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = up / dn
        r = 100 - 100 / (1 + rs)
    r = np.where((dn == 0) & ~np.isnan(dn), 100.0, r)
    r = np.where((dn == 0) & (up == 0), 50.0, r)
    out[1:] = r
    return out


def macd(c: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    line = ema(c, fast) - ema(c, slow)
    sig = np.full(len(c), np.nan)
    valid = ~np.isnan(line)
    if valid.sum() >= signal:
        first = int(np.argmax(valid))
        sig[first:] = ema(line[first:], signal)
    return line, sig, line - sig


def bollinger(c: np.ndarray, n: int = 20, k: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = np.asarray(c, float)
    mid = sma(c, n)
    sd = np.full(len(c), np.nan)
    if len(c) >= n:
        w = np.lib.stride_tricks.sliding_window_view(c, n)
        sd[n - 1 :] = w.std(axis=1)
    return mid - k * sd, mid, mid + k * sd


def true_range(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:  # noqa: E741
    prev = np.roll(c, 1)
    prev[0] = c[0]
    return np.maximum.reduce([h - l, np.abs(h - prev), np.abs(l - prev)])


def atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:  # noqa: E741
    return _wilder(true_range(h, l, c), n)


def adx(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:  # noqa: E741
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = _wilder(true_range(h, l, c), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = 100 * _wilder(plus, n) / tr
        mdi = 100 * _wilder(minus, n) / tr
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    dx = np.nan_to_num(dx, nan=0.0)
    out = np.full(len(c), np.nan)
    if len(c) >= 2 * n:
        out[2 * n - 2 :] = _wilder(dx[n - 1 :], n)[n - 1 :]
    return out


def stochastic(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14, d: int = 3) -> tuple[np.ndarray, np.ndarray]:  # noqa: E741
    k = np.full(len(c), np.nan)
    if len(c) >= n:
        hh = np.lib.stride_tricks.sliding_window_view(h, n).max(axis=1)
        ll = np.lib.stride_tricks.sliding_window_view(l, n).min(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            k[n - 1 :] = np.where(hh > ll, 100 * (c[n - 1 :] - ll) / (hh - ll), 50.0)
    return k, sma(np.nan_to_num(k, nan=50.0), d)


def rolling_max(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1 :] = np.lib.stride_tricks.sliding_window_view(x, n).max(axis=1)
    return out


def rolling_min(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1 :] = np.lib.stride_tricks.sliding_window_view(x, n).min(axis=1)
    return out


def _r(x: float, nd: int = 4) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def snapshot(b: Bars) -> dict[str, Any]:
    """Latest indicator values as a compact dict for the AI prompt and the dashboard."""
    c, h, l, v = b.c, b.h, b.l, b.v  # noqa: E741
    line, sig, hist = macd(c)
    lo, mid, up = bollinger(c)
    a = atr(h, l, c)
    last = len(c) - 1
    rng = h[last] - l[last]
    body = c[last] - b.o[last]
    return {
        "price": _r(c[last], 6),
        "change_pct_last": _r((c[last] / c[last - 1] - 1) * 100 if last > 0 else 0.0),
        "change_pct_10": _r((c[last] / c[max(0, last - 10)] - 1) * 100),
        "ema9": _r(ema(c, 9)[last], 6),
        "ema21": _r(ema(c, 21)[last], 6),
        "ema50": _r(ema(c, 50)[last], 6),
        "rsi14": _r(rsi(c, 14)[last], 2),
        "macd": _r(line[last], 6),
        "macd_signal": _r(sig[last], 6),
        "macd_hist": _r(hist[last], 6),
        "bb_lower": _r(lo[last], 6),
        "bb_mid": _r(mid[last], 6),
        "bb_upper": _r(up[last], 6),
        "atr14": _r(a[last], 6),
        "adx14": _r(adx(h, l, c)[last], 2),
        "volume_vs_avg20": _r(v[last] / np.mean(v[-20:]) if np.mean(v[-20:]) > 0 else 1.0, 3),
        "last_body_pct_of_range": _r(abs(body) / rng * 100 if rng > 0 else 0.0, 1),
        "last_candle": "bull" if body > 0 else "bear" if body < 0 else "doji",
    }
