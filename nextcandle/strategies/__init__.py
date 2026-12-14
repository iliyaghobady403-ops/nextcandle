"""Named strategies distilled from trading-education videos (see docs/strategies.md)."""

from __future__ import annotations

import json
from pathlib import Path

from . import (  # noqa: F401  (importing registers them)
    adx_di,
    aroon_trend,
    baselines,
    bb_fade,
    bb_momentum,
    bb_squeeze,
    brooks_two_bars,
    donchian_breakout,
    ema_pullback,
    engulfing_level,
    false_break,
    inside_bar,
    ma200_side,
    macd_trend,
    pin_bar,
    rsi_divergence,
    rsi_reversion,
    ssl_channel,
    stoch_trend,
    supertrend,
    three_soldiers,
    vwap_dip,
)
from .base import REGISTRY, Strategy
from .ensemble import Ensemble, EnsembleMember

_SOURCES = Path(__file__).with_name("sources.json")
if _SOURCES.exists():
    for _name, _urls in json.loads(_SOURCES.read_text()).items():
        if _name in REGISTRY:
            REGISTRY[_name].sources = list(_urls)

__all__ = ["REGISTRY", "Strategy", "Ensemble", "EnsembleMember"]
