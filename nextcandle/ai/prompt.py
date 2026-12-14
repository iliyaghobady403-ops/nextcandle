from __future__ import annotations

import json
from typing import Any

SYSTEM = """You are a short-term price-action analyst. You look at one candlestick chart
and a JSON block of live market data, and you call the direction of the NEXT candle only.

Rules:
- Answer BUY if the next candle is more likely to close above its open, SELL if below.
- Answer NO_TRADE when the picture is mixed, the range is tight, or a big level sits right at price.
- Most next-candle moves are close to a coin flip. Give confidence above 0.7 only when trend,
  momentum and the rule votes clearly line up. Never invent levels you cannot see.
- reason: one short sentence a trader would write in a log. No hype."""


def build_prompt(market: dict[str, Any]) -> str:
    return (
        "Market data (the last candle in the chart may still be forming, about "
        f"{market.get('seconds_to_close', '?')} s before it closes):\n"
        + json.dumps(market, separators=(",", ":"), default=str)
        + "\nReturn JSON with signal, confidence (0-1) and reason."
    )
