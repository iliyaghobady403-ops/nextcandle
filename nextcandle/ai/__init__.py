from __future__ import annotations

import os

from ..config import Settings
from .base import Predictor
from .gemini import GeminiPredictor
from .keyless import DEFAULT_CHAIN, ZAI_CHAIN, ZAI_ONLY_CHAIN, KeylessChainPredictor
from .mock import MockPredictor
from .openai_compat import GROQ_BASE, GROQ_VISION_MODEL, OpenAICompatPredictor

__all__ = ["Predictor", "GeminiPredictor", "MockPredictor", "OpenAICompatPredictor", "KeylessChainPredictor", "make_predictor", "ai_status", "resolve_provider"]

DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "groq": GROQ_VISION_MODEL, "zai": "glm-4.6v-flash"}
KEY_ENV = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "groq": ("GROQ_API_KEY",), "zai": ("ZAI_API_KEY",), "openai-compatible": ("OPENAI_API_KEY",)}


def _key(provider: str, override_env: str = "") -> str | None:
    names = (override_env,) if override_env else KEY_ENV.get(provider, ())
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    return None


def resolve_provider(s: Settings) -> str | None:
    """'auto' becomes gemini, groq or zai (first whose key is set), otherwise the keyless chain (if allowed)."""
    p = s.ai.provider
    if p != "auto":
        return p
    for cand in ("gemini", "groq", "zai"):
        if _key(cand):
            return cand
    return "keyless" if s.ai.allow_keyless else None


def ai_status(s: Settings) -> tuple[bool, str]:
    """(enabled, human reason) for the dashboard and logs."""
    if not s.ai.enabled:
        return False, "AI turned off in config (rules only)"
    p = resolve_provider(s)
    if p is None:
        return False, "AI off: no GEMINI_API_KEY / GROQ_API_KEY / ZAI_API_KEY and keyless is disabled (rules only)"
    if p == "keyless":
        return True, "keyless: free gateways, no key (kilo super-vl > kilo nano-omni > blockrun > ovh)"
    if not _key(p, s.ai.api_key_env):
        env = s.ai.api_key_env or " / ".join(KEY_ENV.get(p, ("?",)))
        return False, f"AI off: {env} not set (rules only)"
    if p == "zai":
        head = "kilo super-vl > kilo nano-omni > blockrun > ovh > " if s.ai.allow_keyless else ""
        return True, f"zai: {head}glm-4.6v-flash > glm-4.5-flash (text)"
    return True, f"{p}: {s.ai.model or DEFAULT_MODELS.get(p, '?')}"


def make_predictor(s: Settings) -> Predictor | None:
    ok, _ = ai_status(s)
    if not ok:
        return None
    p = resolve_provider(s)
    if p == "keyless":
        return KeylessChainPredictor(DEFAULT_CHAIN, timeout_s=s.ai.timeout_seconds, daily_budget=s.ai.daily_request_budget)
    if p == "zai":
        chain = ZAI_CHAIN if s.ai.allow_keyless else ZAI_ONLY_CHAIN
        return KeylessChainPredictor(chain, timeout_s=s.ai.timeout_seconds, daily_budget=s.ai.daily_request_budget, name="zai")
    key = _key(p, s.ai.api_key_env)
    assert key and p
    model = s.ai.model or DEFAULT_MODELS.get(p, "")
    if p == "gemini":
        return GeminiPredictor(key, model, s.ai.timeout_seconds, s.ai.thinking_level, s.ai.temperature, s.ai.daily_request_budget, s.ai.fallback_model)
    base = s.ai.base_url or (GROQ_BASE if p == "groq" else "")
    if not base:
        raise ValueError("ai.base_url is required for provider openai-compatible")
    return OpenAICompatPredictor(key, model, base, s.ai.timeout_seconds, s.ai.temperature, s.ai.daily_request_budget, s.ai.reasoning_effort, name=p)
