"""Offline predictors: for tests, demos without a key, and as an honest baseline."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any

from ..models import Decision, Signal


class MockPredictor:
    """Answers from the strategy votes in `market` (or at random), optionally slow, to test the plumbing."""

    name = "mock"

    def __init__(self, delay_s: float = 0.0, fixed: Signal | None = None, confidence: float = 0.75, seed: int = 7, fail: bool = False):
        self.delay_s = delay_s
        self.fixed = fixed
        self.confidence = confidence
        self.rng = random.Random(seed)
        self.fail = fail
        self.calls = 0

    async def predict(self, image_png: bytes | None, market: dict[str, Any], deadline_s: float) -> Decision:
        self.calls += 1
        t0 = time.perf_counter()
        try:
            await asyncio.wait_for(asyncio.sleep(self.delay_s), timeout=deadline_s)
        except TimeoutError:
            return Decision(Signal.NO_TRADE, 0.0, "mock timed out", self.name, deadline_s * 1000, timed_out=True)
        if self.fail:
            return Decision(Signal.NO_TRADE, 0.0, "AI call failed", self.name, error="mock failure")
        if self.fixed is not None:
            sig = self.fixed
        else:
            score = market.get("ensemble", {}).get("score")
            sig = Signal.from_direction(1 if score and score > 0 else -1 if score and score < 0 else self.rng.choice([1, -1]))
        return Decision(sig, self.confidence, "mock answer", self.name, (time.perf_counter() - t0) * 1000)
