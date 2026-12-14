"""Gemini through the official google-genai SDK, with structured JSON output and a hard deadline."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..models import Decision, Signal
from .prompt import SYSTEM, build_prompt

log = logging.getLogger(__name__)


class SignalOut(BaseModel):
    signal: Literal["BUY", "SELL", "NO_TRADE"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=300)


class DailyBudget:
    """Counts requests per UTC day so the free tier is not burned through."""

    def __init__(self, limit: int):
        self.limit = limit
        self.day = dt.datetime.now(dt.UTC).date()
        self.used = 0

    def take(self) -> bool:
        today = dt.datetime.now(dt.UTC).date()
        if today != self.day:
            self.day, self.used = today, 0
        if self.limit and self.used >= self.limit:
            return False
        self.used += 1
        return True


class GeminiPredictor:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout_s: float = 8.0,
        thinking_level: str = "minimal",
        temperature: float = 0.2,
        daily_budget: int = 450,
        fallback_model: str = "",
        client: Any = None,
    ):
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
        self.client = client
        self.model = model
        self.fallback_model = fallback_model
        self.timeout_s = timeout_s
        self.thinking_level = thinking_level
        self.temperature = temperature
        self.budget = DailyBudget(daily_budget)
        self.last_error: str | None = None

    def _config(self) -> Any:
        from google.genai import types

        kw: dict[str, Any] = dict(
            system_instruction=SYSTEM,
            response_mime_type="application/json",
            response_schema=SignalOut,
            temperature=self.temperature,
            max_output_tokens=200,
        )
        if self.thinking_level:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level.upper())
        return types.GenerateContentConfig(**kw)

    async def _call(self, model: str, image_png: bytes | None, market: dict[str, Any]) -> SignalOut:
        from google.genai import types

        parts: list[Any] = []
        if image_png:
            parts.append(types.Part.from_bytes(data=image_png, mime_type="image/png"))
        parts.append(build_prompt(market))
        resp = await self.client.aio.models.generate_content(model=model, contents=parts, config=self._config())
        parsed = getattr(resp, "parsed", None)
        if isinstance(parsed, SignalOut):
            return parsed
        return SignalOut.model_validate_json(resp.text or "{}")

    async def predict(self, image_png: bytes | None, market: dict[str, Any], deadline_s: float) -> Decision:
        t0 = time.perf_counter()
        limit = max(0.1, min(self.timeout_s, deadline_s))
        if not self.budget.take():
            return Decision(Signal.NO_TRADE, 0.0, "daily Gemini budget used up", self.name, error="budget")
        try:
            try:
                out = await asyncio.wait_for(self._call(self.model, image_png, market), timeout=limit)
            except Exception as e:
                if not self.fallback_model or isinstance(e, TimeoutError) or "429" not in str(e):
                    raise
                left = limit - (time.perf_counter() - t0)
                out = await asyncio.wait_for(self._call(self.fallback_model, image_png, market), timeout=max(0.1, left))
        except TimeoutError:
            ms = (time.perf_counter() - t0) * 1000
            return Decision(Signal.NO_TRADE, 0.0, f"no answer within {limit:.1f}s", self.name, ms, timed_out=True)
        except Exception as e:  # rate limit, bad JSON, network: skip the trade, never crash the loop
            self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
            log.warning("gemini call failed: %s", self.last_error)
            return Decision(Signal.NO_TRADE, 0.0, "AI call failed", self.name, (time.perf_counter() - t0) * 1000, error=self.last_error)
        ms = (time.perf_counter() - t0) * 1000
        return Decision(Signal(out.signal), float(out.confidence), out.reason.strip(), self.name, ms)
