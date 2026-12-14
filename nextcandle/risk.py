"""Risk gate: every trade has to pass all of these checks."""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass

from .config import RiskCfg
from .models import Decision, Signal


@dataclass
class Verdict:
    ok: bool
    reason: str


class RiskManager:
    def __init__(self, cfg: RiskCfg):
        self.cfg = cfg
        self.trades_taken = 0
        self.day = dt.datetime.now(dt.UTC).date()
        self.day_pnl = 0.0
        self.cooldown_left = 0
        self.killed = False

    def _roll_day(self) -> None:
        today = dt.datetime.now(dt.UTC).date()
        if today != self.day:
            self.day, self.day_pnl = today, 0.0

    def kill(self) -> None:
        self.killed = True

    def check(self, d: Decision) -> Verdict:
        self._roll_day()
        if self.killed or (self.cfg.kill_switch_file and os.path.exists(self.cfg.kill_switch_file)):
            return Verdict(False, "kill switch is on")
        if d.signal is Signal.NO_TRADE:
            return Verdict(False, "signal is NO_TRADE" + (" (timed out)" if d.timed_out else ""))
        if d.confidence < self.cfg.min_confidence:
            return Verdict(False, f"confidence {d.confidence:.2f} under {self.cfg.min_confidence:.2f}")
        if self.trades_taken >= self.cfg.max_trades:
            return Verdict(False, f"max trades ({self.cfg.max_trades}) reached")
        if self.cfg.daily_loss_cap and self.day_pnl <= -abs(self.cfg.daily_loss_cap):
            return Verdict(False, f"daily loss cap hit ({self.day_pnl:.2f})")
        if self.cooldown_left > 0:
            return Verdict(False, f"cooling down after a loss ({self.cooldown_left} candle(s) left)")
        return Verdict(True, "ok")

    def on_open(self) -> None:
        self.trades_taken += 1

    def on_candle(self) -> None:
        if self.cooldown_left > 0:
            self.cooldown_left -= 1

    def on_close(self, pnl: float) -> None:
        self._roll_day()
        self.day_pnl += pnl
        if pnl < 0:
            self.cooldown_left = self.cfg.cooldown_candles
