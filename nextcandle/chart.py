"""Draw a candlestick chart PNG from candles, fast enough to run every candle (~100 ms)."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .indicators import bollinger, ema, rsi  # noqa: E402
from .models import Bars, Candle  # noqa: E402

UP = "#1f8a5b"
DOWN = "#c4473a"
INK = "#1d2420"
GRID = "#e4e7e2"
PAPER = "#fbfbf8"


def render_chart(candles: list[Candle], symbol: str = "", interval: str = "", width_px: int = 1024, height_px: int = 640) -> bytes:
    """Candles + EMA 9/21 + Bollinger bands, volume and RSI panes. Returns PNG bytes."""
    b = Bars.from_candles(candles)
    n = len(b)
    x = np.arange(n)
    dpi = 128
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor=PAPER)
    gs = fig.add_gridspec(3, 1, height_ratios=[5, 1.2, 1.4], hspace=0.05, left=0.06, right=0.92, top=0.93, bottom=0.06)
    ax = fig.add_subplot(gs[0])
    axv = fig.add_subplot(gs[1], sharex=ax)
    axr = fig.add_subplot(gs[2], sharex=ax)
    for a in (ax, axv, axr):
        a.set_facecolor(PAPER)
        a.grid(True, color=GRID, linewidth=0.6)
        a.tick_params(colors=INK, labelsize=7)
        for s in a.spines.values():
            s.set_color(GRID)
        a.yaxis.tick_right()

    up = b.c >= b.o
    colors = np.where(up, UP, DOWN)
    ax.vlines(x, b.l, b.h, colors=colors, linewidth=0.8)
    body_lo = np.minimum(b.o, b.c)
    body_h = np.maximum(np.abs(b.c - b.o), (b.h.max() - b.l.min()) * 0.0008)
    ax.bar(x, body_h, bottom=body_lo, width=0.7, color=colors, edgecolor=colors, linewidth=0.4)
    lo, mid, hi = bollinger(b.c)
    ax.plot(x, hi, color="#8a958d", linewidth=0.7)
    ax.plot(x, lo, color="#8a958d", linewidth=0.7)
    ax.plot(x, ema(b.c, 9), color="#2f6db5", linewidth=1.0, label="EMA 9")
    ax.plot(x, ema(b.c, 21), color="#c98a1b", linewidth=1.0, label="EMA 21")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    if not candles[-1].closed:
        ax.axvspan(n - 1.5, n - 0.5, color="#f1e7c6", alpha=0.6, zorder=0)
    ax.axhline(b.c[-1], color=INK, linewidth=0.5, linestyle=":")
    ax.set_title(f"{symbol} {interval}  last {b.c[-1]:,.6g}", loc="left", fontsize=9, color=INK)

    axv.bar(x, b.v, width=0.7, color=colors, alpha=0.7)
    axv.set_yticks([])
    r = rsi(b.c)
    axr.plot(x, r, color=INK, linewidth=0.9)
    axr.axhline(70, color=DOWN, linewidth=0.5)
    axr.axhline(30, color=UP, linewidth=0.5)
    axr.set_ylim(0, 100)
    axr.set_yticks([30, 70])
    plt.setp(ax.get_xticklabels(), visible=False)
    plt.setp(axv.get_xticklabels(), visible=False)
    axr.set_xticks([])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=PAPER)
    plt.close(fig)
    return buf.getvalue()


async def screenshot_url(url: str, width: int = 1280, height: int = 800, timeout_ms: int = 6000) -> bytes:
    """Screenshot a real chart page (TradingView, your broker...). Needs `pip install nextcandle[browser]`
    and `playwright install chromium`. Slower than render_chart; keep a browser warm with BrowserCapture."""
    cap = BrowserCapture(url, width, height)
    try:
        return await cap.shot(timeout_ms)
    finally:
        await cap.aclose()


class BrowserCapture:
    """Keeps one headless Chromium page open so each screenshot takes ~200 ms instead of seconds."""

    def __init__(self, url: str, width: int = 1280, height: int = 800):
        self.url, self.width, self.height = url, width, height
        self._pw = self._browser = self._page = None

    async def _ensure(self, timeout_ms: int) -> None:
        if self._page is not None:
            return
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch()
        self._page = await self._browser.new_page(viewport={"width": self.width, "height": self.height})
        await self._page.goto(self.url, wait_until="domcontentloaded", timeout=max(timeout_ms, 15000))

    async def shot(self, timeout_ms: int = 6000) -> bytes:
        await self._ensure(timeout_ms)
        return await self._page.screenshot(type="png", timeout=timeout_ms)

    async def aclose(self) -> None:
        if self._browser:
            await self._browser.close()
        if self._pw:
            await self._pw.stop()
        self._pw = self._browser = self._page = None
