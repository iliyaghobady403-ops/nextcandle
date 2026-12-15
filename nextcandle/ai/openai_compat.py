"""Any OpenAI-compatible chat API with vision: Groq (default here), OpenRouter, a local server...

Also used for Z.ai (glm-4.6v-flash) and the keyless gateways; see keyless.py.

Groq free tier (checked Dec 2026, console.groq.com/docs/rate-limits): qwen/qwen3.8-27b,
10 requests/min, 100 requests/day, 8K tokens/min. Each image costs about 2K input tokens.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from typing import Any

import httpx
from pydantic import ValidationError

from ..models import Decision, Signal
from .gemini import DailyBudget, SignalOut
from .prompt import SYSTEM, build_prompt

log = logging.getLogger(__name__)

GROQ_BASE = "https://api.groq.com/openai/v1"
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"

_JSON = re.compile(r"\{.*\}", re.S)


def parse_signal_json(text: str) -> SignalOut:
    """Accept strict JSON, or JSON wrapped in prose/think tags; normalise 'NO TRADE' spellings."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = _JSON.search(text)
    if not m:
        raise ValueError("no JSON object in the reply")
    data = json.loads(m.group(0))
    sig = str(data.get("signal", "")).upper().replace(" ", "_").replace("-", "_")
    data["signal"] = {"HOLD": "NO_TRADE", "NONE": "NO_TRADE", "NOTRADE": "NO_TRADE"}.get(sig, sig)
    c = float(data.get("confidence", 0))
    data["confidence"] = c / 100 if c > 1 else c
    data["reason"] = str(data.get("reason", ""))[:300]
    return SignalOut.model_validate(data)


class OpenAICompatPredictor:
    def __init__(
        self,
        api_key: str,
        model: str = GROQ_VISION_MODEL,
        base_url: str = GROQ_BASE,
        timeout_s: float = 8.0,
        temperature: float = 0.2,
        daily_budget: int = 95,
        reasoning_effort: str = "none",
        name: str = "groq",
        client: httpx.AsyncClient | None = None,
        max_tokens: int = 300,
        extra_body: dict[str, Any] | None = None,
        json_mode: bool = True,
        retries_on_429: int = 0,
    ):
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body or {})
        self.json_mode = json_mode
        self.retries_on_429 = retries_on_429
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.budget = DailyBudget(daily_budget)
        self._http = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s + 2), headers={"Authorization": f"Bearer {api_key}"})
        self.last_error: str | None = None

    def _body(self, image_png: bytes | None, market: dict[str, Any]) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": build_prompt(market) + ' Reply only with {"signal": "BUY"|"SELL"|"NO_TRADE", "confidence": 0-1, "reason": "..."}.'}]
        if image_png:
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image_png).decode()}})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        body.update(self.extra_body)
        return body

    async def _call(self, image_png: bytes | None, market: dict[str, Any], limit: float = 60.0) -> SignalOut:
        t0 = time.perf_counter()
        body = self._body(image_png, market)
        for attempt in range(self.retries_on_429 + 1):
            r = await self._http.post(f"{self.base_url}/chat/completions", json=body)
            pause = 0.4 * (attempt + 1)
            # busy (e.g. Z.ai code 1305 "overloaded"): retry only while a real answer still fits in the window
            if r.status_code != 429 or attempt == self.retries_on_429 or limit - (time.perf_counter() - t0) - pause < 4.0:
                break
            await asyncio.sleep(pause)
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        msg = r.json()["choices"][0]["message"]
        return parse_signal_json(msg.get("content") or "")

    async def predict(self, image_png: bytes | None, market: dict[str, Any], deadline_s: float) -> Decision:
        t0 = time.perf_counter()
        limit = max(0.1, min(self.timeout_s, deadline_s))
        if not self.budget.take():
            return Decision(Signal.NO_TRADE, 0.0, "daily AI budget used up", self.name, error="budget")
        try:
            out = await asyncio.wait_for(self._call(image_png, market, limit), timeout=limit)
        except TimeoutError:
            return Decision(Signal.NO_TRADE, 0.0, f"no answer within {limit:.1f}s", self.name, (time.perf_counter() - t0) * 1000, timed_out=True)
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            self.last_error = f"unreadable answer: {str(e)[:150]}"
            return Decision(Signal.NO_TRADE, 0.0, "AI answer was not usable", self.name, (time.perf_counter() - t0) * 1000, error=self.last_error)
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
            log.warning("%s call failed: %s", self.name, self.last_error)
            return Decision(Signal.NO_TRADE, 0.0, "AI call failed", self.name, (time.perf_counter() - t0) * 1000, error=self.last_error)
        return Decision(Signal(out.signal), float(out.confidence), out.reason.strip(), self.name, (time.perf_counter() - t0) * 1000)

    async def aclose(self) -> None:
        await self._http.aclose()
