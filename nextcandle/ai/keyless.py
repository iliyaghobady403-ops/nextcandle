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

Z.ai (provider = "zai", needs a free ZAI_API_KEY, base https://api.z.ai/api/paas/v4), tested 15 Dec 2026:
  glm-4.6v-flash  vision, 3.5 s with thinking disabled when it answers, but HTTP 429 code 1305
                  "overloaded" on 15 of 16 tries an hour apart from this box; so it goes first
                  (a 429 costs ~0.6 s) and the keyless gateways catch the rest
  glm-4.5-flash   text only, ~4 s, answered every time; last resort in the zai chain

Used by provider = "keyless", and by provider = "auto" when no GEMINI_API_KEY / GROQ_API_KEY is set.
Only market data and the chart image are sent; there is nothing secret in a request.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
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
    key_env: str = ""  # empty = keyless, send no Authorization header at all
    max_tokens: int = 300
    reasoning_effort: str = "none"
    json_mode: bool = True
    retries_on_429: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


KILO = KeylessBackend("kilo", "https://ai-gateway.kilo.ai/api/v1", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
BLOCKRUN = KeylessBackend("blockrun", "https://blockrun.ai/api/v1", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
OVH_VL = KeylessBackend("ovh", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1", "qwen3-vl-30b-a3b")
POLLINATIONS_TEXT = KeylessBackend("pollinations", "https://text.pollinations.ai/openai", "openai", vision=False)

ZAI_BASE = "https://api.z.ai/api/paas/v4"
# glm-4.6v-flash is a reasoning model: thinking off keeps it ~3.5 s; if thinking runs, the JSON comes
# after reasoning_content, so leave room (max_tokens >= 1500).
ZAI_VISION = KeylessBackend("zai", ZAI_BASE, "glm-4.6v-flash", key_env="ZAI_API_KEY", max_tokens=1500, reasoning_effort="",
                            json_mode=False, retries_on_429=1, extra={"thinking": {"type": "disabled"}})
ZAI_TEXT = KeylessBackend("zai-text", ZAI_BASE, "glm-4.5-flash", vision=False, key_env="ZAI_API_KEY", max_tokens=600,
                          reasoning_effort="", json_mode=False, extra={"thinking": {"type": "disabled"}})

DEFAULT_CHAIN = (KILO, BLOCKRUN, OVH_VL)
ZAI_CHAIN = (ZAI_VISION, KILO, BLOCKRUN, OVH_VL, ZAI_TEXT)
ZAI_ONLY_CHAIN = (ZAI_VISION, ZAI_TEXT)


class KeylessChainPredictor:
    """Tries each backend in order until one gives a usable answer before the deadline.

    Backends without key_env share one client with no Authorization header; a backend with key_env
    gets its own client whose bearer comes from that env var (never logged)."""

    @property
    def model(self) -> str:
        return " > ".join(b.name for b in self.chain)

    def __init__(self, chain: tuple[KeylessBackend, ...] = DEFAULT_CHAIN, timeout_s: float = 8.0, daily_budget: int = 2000, name: str = "keyless"):
        self.name = name
        self.timeout_s = timeout_s
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s + 2))  # no auth header
        self._own: list[httpx.AsyncClient] = []
        self.chain: tuple[KeylessBackend, ...] = ()
        self._parts: list[OpenAICompatPredictor] = []
        for b in chain:
            client = self._http
            if b.key_env:
                key = os.environ.get(b.key_env, "")
                if not key:
                    continue  # skip a keyed backend whose key isn't set
                client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s + 2), headers={"Authorization": f"Bearer {key}"})
                self._own.append(client)
            self.chain += (b,)
            self._parts.append(OpenAICompatPredictor(
                "", b.model, b.base_url, timeout_s, daily_budget=daily_budget, name=b.name, client=client, max_tokens=b.max_tokens,
                reasoning_effort=b.reasoning_effort, extra_body=b.extra, json_mode=b.json_mode, retries_on_429=b.retries_on_429,
            ))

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
            Signal.NO_TRADE, 0.0, f"no {self.name} AI backend answered in time", self.name, (time.perf_counter() - t0) * 1000,
            timed_out=timed_out, error=None if timed_out else "; ".join(errors)[:300],
        )

    def backend_stats(self) -> dict[str, str | None]:
        return {b.name: p.last_error for b, p in zip(self.chain, self._parts, strict=True)}

    async def aclose(self) -> None:
        await self._http.aclose()
        for c in self._own:
            await c.aclose()
