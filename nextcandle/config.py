"""Settings: a TOML file plus environment variables for secrets. Keys never live in the file."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

PROVIDERS = ("auto", "gemini", "groq", "zai", "keyless", "openai-compatible")

BROKERS = (
    "paper",
    "binance-spot-testnet",
    "binance-spot-live",
    "binance-futures-testnet",
    "binance-futures-live",
)


@dataclass
class CaptureCfg:
    lead_seconds: float = 10.0  # capture this many seconds before the candle closes
    mode: str = "render"  # "render" draws the chart locally; "browser" screenshots a URL with Playwright
    url: str = ""  # page to screenshot in browser mode
    candles: int = 120  # candles drawn on the chart image
    save_dir: str = "runs/shots"  # keep the last few images for the dashboard
    keep: int = 50


@dataclass
class AiCfg:
    enabled: bool = True  # also needs the provider's API key in the environment
    provider: str = "auto"  # "auto", "gemini" (GEMINI_API_KEY), "groq" (GROQ_API_KEY), "keyless" or "openai-compatible"
    allow_keyless: bool = True  # "auto" may fall back to free keyless gateways when no key is set
    model: str = ""  # empty = provider default (gemini-3.5-flash-lite / qwen/qwen3.8-27b)
    fallback_model: str = ""  # gemini only: second model when the first is rate limited
    base_url: str = ""  # openai-compatible only
    api_key_env: str = ""  # read the key from this env var instead of the provider default
    timeout_seconds: float = 8.0  # hard limit; a late answer becomes NO_TRADE
    thinking_level: str = "minimal"  # gemini
    reasoning_effort: str = "none"  # groq / openai-compatible
    send_image: bool = True
    send_strategy_votes: bool = True
    call_when: str = "always"  # "always", or "rules_fire": ask the AI only when the rule ensemble has a candidate (saves quota)
    daily_request_budget: int = 450  # stop calling the API after this many requests per UTC day
    temperature: float = 0.2


@dataclass
class StrategyCfg:
    names: list[str] = field(default_factory=list)  # empty = every registered strategy
    params_file: str = ""  # optional JSON written by `nextcandle optimize --save`
    min_agreement: float = 0.6  # rule-only mode: share of non-zero votes that must agree


@dataclass
class RiskCfg:
    trade_amount: float = 20.0  # quote currency per trade (USDT for BTCUSDT)
    max_trades: int = 50  # per session
    min_confidence: float = 0.65
    daily_loss_cap: float = 25.0  # stop for the UTC day after losing this much
    cooldown_candles: int = 1  # sit out this many candles after a losing trade
    kill_switch_file: str = "STOP"  # create this file and the bot stops opening trades


@dataclass
class ExecutionCfg:
    broker: str = "paper"
    i_understand_live_risk: bool = False  # must be true for *-live brokers
    fee_bps: float = 10.0  # paper fee per side (0.10%)
    slippage_bps: float = 2.0
    starting_balance: float = 1000.0
    hold_candles: int = 1  # close the position after this many candles
    ledger_path: str = "runs/ledger.jsonl"


@dataclass
class DashboardCfg:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8710


@dataclass
class Settings:
    symbol: str = "BTCUSDT"
    interval: str = "5m"
    data_source: str = "binance"
    history: int = 300
    capture: CaptureCfg = field(default_factory=CaptureCfg)
    ai: AiCfg = field(default_factory=AiCfg)
    strategy: StrategyCfg = field(default_factory=StrategyCfg)
    risk: RiskCfg = field(default_factory=RiskCfg)
    execution: ExecutionCfg = field(default_factory=ExecutionCfg)
    dashboard: DashboardCfg = field(default_factory=DashboardCfg)

    def validate(self) -> None:
        if self.execution.broker not in BROKERS:
            raise ValueError(f"execution.broker must be one of {BROKERS}")
        if self.execution.broker.endswith("-live") and not self.execution.i_understand_live_risk:
            raise ValueError(
                "live trading is off. Set execution.i_understand_live_risk = true if you really want real orders."
            )
        if not 0 < self.capture.lead_seconds < 60:
            raise ValueError("capture.lead_seconds must be between 0 and 60")
        if not 0 <= self.risk.min_confidence <= 1:
            raise ValueError("risk.min_confidence must be between 0 and 1")
        if self.ai.provider not in PROVIDERS:
            raise ValueError(f"ai.provider must be one of {PROVIDERS}")
        if self.ai.call_when not in ("always", "rules_fire"):
            raise ValueError("ai.call_when must be always or rules_fire")
        if self.risk.trade_amount <= 0:
            raise ValueError("risk.trade_amount must be positive")


def _merge(obj: Any, data: dict[str, Any]) -> Any:
    names = {f.name: f for f in fields(obj)}
    for k, v in data.items():
        if k not in names:
            raise ValueError(f"unknown setting {k!r} in [{type(obj).__name__}]")
        cur = getattr(obj, k)
        if is_dataclass(cur) and isinstance(v, dict):
            _merge(cur, v)
        else:
            setattr(obj, k, v)
    return obj


def load_settings(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Settings:
    s = Settings()
    if path:
        _merge(s, tomllib.loads(Path(path).read_text()))
    if overrides:
        _merge(s, overrides)
    s.validate()
    return s
