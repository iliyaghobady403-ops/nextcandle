"""Small local dashboard. Binds to 127.0.0.1 by default; it has no login, so don't expose it."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

STATIC = Path(__file__).with_name("static")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)) or type(x).__name__ == "deque":
        return [_jsonable(v) for v in x]
    return x


def create_app(engine: Any) -> FastAPI:
    app = FastAPI(title="nextcandle", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def state() -> JSONResponse:
        s = engine.s
        trades = [r for r in engine.ledger.rows(limit=400) if r["kind"] in ("open", "close")][-40:]
        body = {
            **_jsonable(engine.state),
            "server_ms": int(time.time() * 1000) + int(engine.clock.offset_ms),
            "interval_ms": engine.step,
            "lead_s": s.capture.lead_seconds,
            "risk": {
                "trade_amount": s.risk.trade_amount,
                "min_confidence": s.risk.min_confidence,
                "max_trades": s.risk.max_trades,
                "trades_taken": engine.risk.trades_taken,
                "daily_loss_cap": s.risk.daily_loss_cap,
                "day_pnl": round(engine.risk.day_pnl, 4),
                "killed": engine.risk.killed,
            },
            "open_trades": [t.to_dict() | {"due": due} for due, t in engine.open_trades],
            "candles": [[c.open_time, c.open, c.high, c.low, c.close, c.volume, c.closed] for c in engine.candles[-140:]],
            "events": list(engine.events)[:40],
            "trades": trades,
            "ledger": engine.ledger.stats(),
            "scores": engine.scores.to_dict(),
        }
        return JSONResponse(body)

    @app.get("/api/chart.png")
    def chart() -> Response:
        p = Path(engine.s.capture.save_dir) / "latest.png"
        if not p.exists():
            return Response(status_code=404)
        return Response(p.read_bytes(), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/stop")
    def stop() -> dict[str, Any]:
        engine.risk.kill()
        engine._event("kill", "trading stopped from the dashboard")
        return {"killed": True}

    return app
