"""Keyless free vision backends (no account, no API key), tested 15 Dec 2026 from this box.

All of them speak the OpenAI chat-completions format and accept a base64 PNG chart.
IMPORTANT: send NO Authorization header. Kilo and OVHcloud reject a dummy bearer token
(401 INVALID_TOKEN / 403), while no header at all is treated as anonymous.

Measured with nextcandle's own OpenAICompatPredictor and a real nextcandle chart shot:
  kilo      nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free  6/6 ok, 1.1-1.7 s, vision
            anonymous limit 200 requests/hour per IP
  blockrun  nvidia/nemotron-3-nano-omni-30b-a3b-reasoning       4/6 ok (HTTP 429 "free model
            capacity exhausted" otherwise), 2.0-3.2 s, vision; 10/min, 100/hour per IP
  ovh       qwen3-vl-30b-a3b / Qwen2.5-VL-72B-Instruct          ~1.3-2.2 s when it answers,
            but mostly HTTP 429 on this shared IP; last resort
  pollinations text.pollinations.ai "openai"                    text only, ~0.4-5 s

Used by provider = "keyless", and by provider = "auto" when no GEMINI_API_KEY / GROQ_API_KEY is set.
Only market data and the chart image are sent; there is nothing secret in a request.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from ..models import Decision, Signal
from .openai_compat import OpenAICompatPredictor


@dataclass(frozen=True)
class KeylessBackend:
    name: str
    base_url: str
    model: str
    vision: bool = True


KILO = KeylessBackend("kilo", "https://ai-gateway.kilo.ai/api/v1", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
BLOCKRUN = KeylessBackend("blockrun", "https://blockrun.ai/api/v1", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
OVH_VL = KeylessBackend("ovh", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1", "qwen3-vl-30b-a3b")
POLLINATIONS_TEXT = KeylessBackend("pollinations", "https://text.pollinations.ai/openai", "openai", vision=False)

DEFAULT_CHAIN = (KILO, BLOCKRUN, OVH_VL)


class KeylessChainPredictor:
    """Tries each keyless backend in order until one gives a usable answer before the deadline."""

    name = "keyless"

    @property
    def model(self) -> str:
        return " > ".join(b.name for b in self.chain)

    def __init__(self, chain: tuple[KeylessBackend, ...] = DEFAULT_CHAIN, timeout_s: float = 8.0, daily_budget: int = 2000):
        self.chain = chain
        self.timeout_s = timeout_s
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s + 2))  # no auth header
        self._parts = [
            OpenAICompatPredictor("", b.model, b.base_url, timeout_s, daily_budget=daily_budget, name=b.name, client=self._http)
            for b in chain
        ]

    async def predict(self, image_png: bytes | None, market: dict[str, Any], deadline_s: float) -> Decision:
        t0 = time.perf_counter()
        limit = max(0.1, min(self.timeout_s, deadline_s))
        errors: list[str] = []
        for b, p in zip(self.chain, self._parts, strict=True):
            left = limit - (time.perf_counter() - t0)
            if left < 1.0:
                break
            img = image_png if b.vision else None
            d = await p.predict(img, market, left)
            if not d.error and not d.timed_out:
                d.latency_ms = (time.perf_counter() - t0) * 1000
                d.source = self.name
                d.model = f"{b.name}:{b.model}"
                return d
            errors.append(f"{b.name}: {d.error or 'timeout'}")
        timed_out = not errors or all(e.endswith("timeout") for e in errors)
        return Decision(
            Signal.NO_TRADE, 0.0, "no keyless AI backend answered in time", self.name, (time.perf_counter() - t0) * 1000,
            timed_out=timed_out, error=None if timed_out else "; ".join(errors)[:300],
        )

    async def aclose(self) -> None:
        await self._http.aclose()
