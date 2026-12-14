"""Strategy registry. A strategy turns bars into a vote per bar: +1 (next candle up), -1 (down), 0 (no view).

Vote i may only use bars 0..i. That is what makes backtests and walk-forward honest.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..models import Bars

SeriesFn = Callable[..., np.ndarray]


@dataclass
class Strategy:
    name: str
    title: str
    idea: str
    fn: SeriesFn
    defaults: dict[str, Any]
    grid: dict[str, list[Any]]
    sources: list[str] = field(default_factory=list)  # filled from docs/sources.json
    family: str = "price action"

    def series(self, b: Bars, **params: Any) -> np.ndarray:
        p = {**self.defaults, **params}
        out = np.nan_to_num(np.asarray(self.fn(b, **p), dtype=float), nan=0.0)
        return np.sign(out).astype(np.int8)

    def vote(self, b: Bars, **params: Any) -> int:
        return int(self.series(b, **params)[-1]) if len(b) else 0

    def combos(self) -> list[dict[str, Any]]:
        if not self.grid:
            return [dict(self.defaults)]
        keys = list(self.grid)
        return [{**self.defaults, **dict(zip(keys, vals, strict=True))} for vals in itertools.product(*(self.grid[k] for k in keys))]


REGISTRY: dict[str, Strategy] = {}


def register(name: str, title: str, idea: str, defaults: dict[str, Any], grid: dict[str, list[Any]] | None = None, family: str = "price action") -> Callable[[SeriesFn], SeriesFn]:
    def deco(fn: SeriesFn) -> SeriesFn:
        REGISTRY[name] = Strategy(name, title, idea, fn, defaults, grid or {}, family=family)
        return fn

    return deco


def shift(x: np.ndarray, k: int = 1, fill: float = np.nan) -> np.ndarray:
    out = np.empty_like(np.asarray(x, dtype=float))
    if k <= 0:
        return np.asarray(x, dtype=float).copy()
    out[:k] = fill
    out[k:] = x[:-k]
    return out
