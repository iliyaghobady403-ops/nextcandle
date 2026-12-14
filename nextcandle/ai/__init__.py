from __future__ import annotations

import os

from ..config import Settings
from .base import Predictor
from .gemini import GeminiPredictor
from .mock import MockPredictor
from .openai_compat import GROQ_BASE, GROQ_VISION_MODEL, OpenAICompatPredictor

__all__ = ["Predictor", "GeminiPredictor", "MockPredictor", "OpenAICompatPredictor", "make_predictor", "ai_status"]

DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "groq": GROQ_VISION_MODEL}
KEY_ENV = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "groq": ("GROQ_API_KEY",), "openai-compatible": ("OPENAI_API_KEY",)}


def _key(provider: str, override_env: str = "") -> str | None:
    names = (override_env,) if override_env else KEY_ENV.get(provider, ())
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    return None


def ai_status(s: Settings) -> tuple[bool, str]:
    """(enabled, human reason) for the dashboard and logs."""
    if not s.ai.enabled:
        return False, "AI turned off in config (rules only)"
    if not _key(s.ai.provider, s.ai.api_key_env):
        env = s.ai.api_key_env or " / ".join(KEY_ENV.get(s.ai.provider, ("?",)))
        return False, f"AI off: {env} not set (rules only)"
    return True, f"{s.ai.provider}: {s.ai.model or DEFAULT_MODELS.get(s.ai.provider, '?')}"


def make_predictor(s: Settings) -> Predictor | None:
    ok, _ = ai_status(s)
    if not ok:
        return None
    key = _key(s.ai.provider, s.ai.api_key_env)
    assert key
    model = s.ai.model or DEFAULT_MODELS.get(s.ai.provider, "")
    if s.ai.provider == "gemini":
        return GeminiPredictor(key, model, s.ai.timeout_seconds, s.ai.thinking_level, s.ai.temperature, s.ai.daily_request_budget, s.ai.fallback_model)
    base = s.ai.base_url or (GROQ_BASE if s.ai.provider == "groq" else "")
    if not base:
        raise ValueError("ai.base_url is required for provider openai-compatible")
    return OpenAICompatPredictor(key, model, base, s.ai.timeout_seconds, s.ai.temperature, s.ai.daily_request_budget, s.ai.reasoning_effort, name=s.ai.provider)
