"""Free AI backends for the next-candle call, most of them with no account and no API key.

All of them speak the OpenAI chat-completions format and accept a base64 PNG chart.
IMPORTANT: send NO Authorization header to the keyless ones. Kilo and OVHcloud reject a dummy
bearer token (401 INVALID_TOKEN / 403), while no header at all is treated as anonymous.

Measured 15 Dec 2026 with a real nextcandle chart:
  kilo-vl   nvidia/nemotron-3.5-super-vl:free (120B, vision)   1.7-2.3 s with reasoning_effort
            "none" (with reasoning on it needs >1000 tokens and ~8 s, and 400 tokens gives no content)
  kilo      nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free  1.1-2.6 s, vision
            Kilo's anonymous quota is about 200 requests/hour per IP, shared by all free models;
            when it runs out Kilo answers 429 "Sign up for free to continue"
  blockrun  nvidia/nemotron-3-nano-omni-30b-a3b-reasoning       2.0-3.2 s, vision, often 429
            ("free model capacity exhausted"); 10/min, 100/hour per IP
  ovh       qwen3-vl-30b-a3b                                    1.3-2.2 s when it answers,
            but mostly 429 on a shared IP; last keyless resort

Z.ai (needs a free ZAI_API_KEY, base https://api.z.ai/api/paas/v4):
  glm-4.6v-flash  vision; 3.5 s with thinking off when it answers, but usually 429 code 1305
                  "overloaded", and 35-63 s on other runs, so it sits after the keyless gateways
  glm-4.5-flash   text only, 3-6 s; very last resort

Per-IP limits: set NEXTCANDLE_KEYLESS_PROXIES="http://host:port,http://host2:port" and a backend
that answers 429 is retried through the next proxy. The working route is sticky; the direct
route is tried again after 30 minutes.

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

PROXY_ENV = "NEXTCANDLE_KEYLESS_PROXIES"
DIRECT_RETRY_S = 1800.0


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
    rotate_proxies: bool = False  # per-IP quota: on 429 try again through the next proxy
    extra: dict[str, Any] = field(default_factory=dict)


KILO_BASE = "https://ai-gateway.kilo.ai/api/v1"
KILO_VL = KeylessBackend("kilo-vl", KILO_BASE, "nvidia/nemotron-3.5-super-vl:free", max_tokens=600, rotate_proxies=True)
KILO = KeylessBackend("kilo", KILO_BASE, "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", rotate_proxies=True)
KILO_ULTRA_TEXT = KeylessBackend("kilo-ultra", KILO_BASE, "nvidia/nemotron-3-ultra-550b-a55b:free", vision=False, max_tokens=600, rotate_proxies=True)
BLOCKRUN = KeylessBackend("blockrun", "https://blockrun.ai/api/v1", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", rotate_proxies=True)
OVH_VL = KeylessBackend("ovh", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1", "qwen3-vl-30b-a3b")
POLLINATIONS_TEXT = KeylessBackend("pollinations", "https://text.pollinations.ai/openai", "openai", vision=False)

ZAI_BASE = "https://api.z.ai/api/paas/v4"
# glm-4.6v-flash is a reasoning model: thinking off keeps it fast; if thinking runs, the JSON comes
# after reasoning_content, so leave room (max_tokens >= 1500).
ZAI_VISION = KeylessBackend("zai", ZAI_BASE, "glm-4.6v-flash", key_env="ZAI_API_KEY", max_tokens=1500, reasoning_effort="",
                            json_mode=False, retries_on_429=1, extra={"thinking": {"type": "disabled"}})
ZAI_TEXT = KeylessBackend("zai-text", ZAI_BASE, "glm-4.5-flash", vision=False, key_env="ZAI_API_KEY", max_tokens=600,
                          reasoning_effort="", json_mode=False, extra={"thinking": {"type": "disabled"}})

DEFAULT_CHAIN = (KILO_VL, KILO, BLOCKRUN, OVH_VL)
ZAI_CHAIN = (*DEFAULT_CHAIN, ZAI_VISION, ZAI_TEXT)
ZAI_ONLY_CHAIN = (ZAI_VISION, ZAI_TEXT)


def proxies_from_env() -> tuple[str, ...]:
    return tuple(p.strip() for p in os.environ.get(PROXY_ENV, "").split(",") if p.strip())


class KeylessChainPredictor:
    """Tries each backend in order until one gives a usable answer before the deadline.

    Keyless backends get clients with no Authorization header; a backend with key_env gets its own
    client whose bearer comes from that env var (never logged)."""

    @property
    def model(self) -> str:
        return " > ".join(b.name for b in self.chain)

    def __init__(self, chain: tuple[KeylessBackend, ...] = DEFAULT_CHAIN, timeout_s: float = 8.0, daily_budget: int = 2000,
                 name: str = "keyless", proxies: tuple[str, ...] | None = None):
        self.name = name
        self.timeout_s = timeout_s
        self.routes: tuple[str | None, ...] = (None, *(proxies_from_env() if proxies is None else proxies))
        to = httpx.Timeout(timeout_s + 2)
        self._clients: dict[str | None, httpx.AsyncClient] = {r: httpx.AsyncClient(timeout=to, proxy=r) for r in self.routes}
        self._own: list[httpx.AsyncClient] = []
        self._route_state: dict[str, tuple[int, float]] = {}  # host -> (route index, when it moved off direct)
        self.chain: tuple[KeylessBackend, ...] = ()
        self._parts: list[list[OpenAICompatPredictor]] = []
        for b in chain:
            if b.key_env:
                key = os.environ.get(b.key_env, "")
                if not key:
                    continue  # skip a keyed backend whose key isn't set
                c = httpx.AsyncClient(timeout=to, headers={"Authorization": f"Bearer {key}"})
                self._own.append(c)
                clients = [c]
            else:
                clients = [self._clients[r] for r in (self.routes if b.rotate_proxies else (None,))]
            self.chain += (b,)
            self._parts.append([
                OpenAICompatPredictor("", b.model, b.base_url, timeout_s, daily_budget=daily_budget, name=b.name, client=c,
                                      max_tokens=b.max_tokens, reasoning_effort=b.reasoning_effort, extra_body=b.extra,
                                      json_mode=b.json_mode, retries_on_429=b.retries_on_429)
                for c in clients
            ])

    def _start_route(self, host: str, n: int) -> int:
        i, since = self._route_state.get(host, (0, 0.0))
        if i and time.monotonic() - since > DIRECT_RETRY_S:
            i = 0
        return min(i, n - 1)

    async def predict(self, image_png: bytes | None, market: dict[str, Any], deadline_s: float) -> Decision:
        t0 = time.perf_counter()
        limit = max(0.1, min(self.timeout_s, deadline_s))
        errors: list[str] = []
        for b, routes in zip(self.chain, self._parts, strict=True):
            host = httpx.URL(b.base_url).host
            i = self._start_route(host, len(routes))
            while True:
                left = limit - (time.perf_counter() - t0)
                if left < 1.0:
                    break
                d = await routes[i].predict(image_png if b.vision else None, market, left)
                if not d.error and not d.timed_out:
                    if i != self._route_state.get(host, (0, 0.0))[0]:
                        self._route_state[host] = (i, time.monotonic())
                    d.latency_ms = (time.perf_counter() - t0) * 1000
                    d.source = self.name
                    d.model = f"{b.name}:{b.model}" + (f" via proxy {i}" if i else "")
                    return d
                errors.append(f"{b.name}{f'@proxy{i}' if i else ''}: {d.error or 'timeout'}")
                if d.error and "HTTP 429" in d.error and i + 1 < len(routes):
                    i += 1
                    self._route_state[host] = (i, time.monotonic())
                    continue
                break
            if limit - (time.perf_counter() - t0) < 1.0:
                break
        timed_out = not errors or all(e.endswith("timeout") for e in errors)
        return Decision(
            Signal.NO_TRADE, 0.0, f"no {self.name} AI backend answered in time", self.name, (time.perf_counter() - t0) * 1000,
            timed_out=timed_out, error=None if timed_out else "; ".join(errors)[:300],
        )

    async def aclose(self) -> None:
        for c in [*self._clients.values(), *self._own]:
            await c.aclose()
