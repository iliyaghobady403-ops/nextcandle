"""Append-only JSONL log of every decision and trade, plus summary stats."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, kind: str, **data: Any) -> dict[str, Any]:
        row = {"ts": int(time.time() * 1000), "kind": kind, **data}
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        return row

    def rows(self, kind: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if kind is None or r.get("kind") == kind:
                    out.append(r)
        return out[-limit:] if limit else out

    def stats(self) -> dict[str, Any]:
        closed = [r for r in self.rows("close")]
        decisions = self.rows("decision")
        wins = sum(1 for r in closed if r.get("pnl", 0) > 0)
        pnl = sum(r.get("pnl", 0) for r in closed)
        scored = self.rows("score")
        hits = sum(1 for r in scored if r["hit"])
        return {
            "decisions": len(decisions),
            "trades": len(closed),
            "wins": wins,
            "win_rate": wins / len(closed) if closed else None,
            "pnl": round(pnl, 4),
            "signals_scored": len(scored),
            "signal_hit_rate": hits / len(scored) if scored else None,
        }
