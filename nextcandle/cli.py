"""nextcandle command line."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import Settings, load_settings


def _settings(a: argparse.Namespace, **force: Any) -> Settings:
    over: dict[str, Any] = {}
    if getattr(a, "symbol", None):
        over["symbol"] = a.symbol.upper()
    if getattr(a, "interval", None):
        over["interval"] = a.interval
    for k, v in force.items():
        over.setdefault(k, {})
        if isinstance(v, dict):
            over[k] = {**over.get(k, {}), **v}
        else:
            over[k] = v
    cfg = a.config if getattr(a, "config", None) else ("nextcandle.toml" if Path("nextcandle.toml").exists() else None)
    return load_settings(cfg, over)


def _ensemble(s: Settings):
    from .strategies import Ensemble

    if s.strategy.params_file and Path(s.strategy.params_file).exists():
        return Ensemble.from_file(s.strategy.params_file, s.strategy.min_agreement)
    return Ensemble.default(s.strategy.names or None, s.strategy.min_agreement)


async def _candles(s: Settings, days: float | None, csv: str | None):
    from .data import BinanceData, interval_ms, load_candles

    if csv:
        return load_candles(csv)
    d = BinanceData()
    try:
        end = await d.server_time_ms()
        start = end - int((days or 30) * 86_400_000)
        c = await d.range(s.symbol, s.interval, start, end)
        return [x for x in c if x.close_time < end and x.open_time >= start - interval_ms(s.interval)]
    finally:
        await d.aclose()


async def _serve(engine, s: Settings, task) -> None:
    import uvicorn

    from .dashboard import create_app

    if not s.dashboard.enabled:
        await task
        return
    server = uvicorn.Server(uvicorn.Config(create_app(engine), host=s.dashboard.host, port=s.dashboard.port, log_level="warning"))
    print(f"dashboard: http://{s.dashboard.host}:{s.dashboard.port}")
    srv = asyncio.create_task(server.serve())
    try:
        await task
        if engine.state["status"].startswith("replay"):
            await srv  # keep showing the finished replay
    finally:
        server.should_exit = True


def cmd_run(a: argparse.Namespace, paper: bool = False) -> None:
    from .ai import ai_status, make_predictor
    from .data import BinanceData
    from .engine import Engine
    from .execution import make_broker

    force: dict[str, Any] = {}
    if paper:
        force["execution"] = {"broker": "paper"}
    if a.no_dashboard:
        force["dashboard"] = {"enabled": False}
    if a.port:
        force.setdefault("dashboard", {})["port"] = a.port
    if a.host:
        force.setdefault("dashboard", {})["host"] = a.host
    if a.ai_provider:
        force["ai"] = {"provider": a.ai_provider}
    if a.no_ai:
        force["ai"] = {"enabled": False}
    s = _settings(a, **force)
    ok, note = ai_status(s)
    print(f"nextcandle {__version__}: {s.symbol} {s.interval}, broker {s.execution.broker}, {note}")
    if s.execution.broker.endswith("-live"):
        print("LIVE TRADING with real money is ON.")

    async def main() -> None:
        engine = Engine(s, BinanceData(), make_broker(s), _ensemble(s), make_predictor(s), ai_note=note)
        await _serve(engine, s, asyncio.create_task(engine.run(max_cycles=a.cycles)))

    asyncio.run(main())


def cmd_demo(a: argparse.Namespace) -> None:
    from .ai import MockPredictor, ai_status, make_predictor
    from .data import ReplayData, load_candles
    from .engine import Engine
    from .execution import make_broker
    from .ledger import Ledger

    s = _settings(a, execution={"broker": "paper", "ledger_path": "runs/demo-ledger.jsonl"}, capture={"save_dir": "runs/demo-shots"})
    if a.port:
        s.dashboard.port = a.port
    if a.no_dashboard:
        s.dashboard.enabled = False
    path = a.csv or str(Path(__file__).parent / "sample_data" / "BTCUSDT_5m_sample.csv")
    candles = load_candles(path)
    Path(s.execution.ledger_path).unlink(missing_ok=True)
    pred = MockPredictor(confidence=0.7) if a.mock_ai else make_predictor(s)
    note = "mock AI (demo)" if a.mock_ai else ai_status(s)[1]
    print(f"demo: replaying {len(candles)} recorded candles from {path} (sample data, not live)")

    async def main() -> None:
        engine = Engine(s, ReplayData(candles), make_broker(s), _ensemble(s), pred, ledger=Ledger(s.execution.ledger_path), ai_note=note)
        await _serve(engine, s, asyncio.create_task(engine.replay(candles, start=a.start, pace_s=a.pace, max_cycles=a.cycles)))

    asyncio.run(main())


def cmd_backtest(a: argparse.Namespace) -> None:
    from .research import backtest

    s = _settings(a)
    candles = asyncio.run(_candles(s, a.days, a.csv))
    ens = _ensemble(s)
    r = backtest(candles, ens.members, fee_bps=a.fee_bps, min_agreement=s.strategy.min_agreement)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    print(f"{s.symbol} {s.interval}: {r['candles']} candles, fee {a.fee_bps} bps a side, up-candle share {r['up_candle_share']:.1%}, buy and hold {r['buy_and_hold_pct']:+.2f}%")
    _table(r["strategies"])


def _table(rows: dict[str, dict[str, Any]]) -> None:
    print(f"{'strategy':<22}{'signals':>8}{'hit rate':>10}{'95% CI':>16}{'p vs 50%':>10}{'gross bps':>11}{'net bps':>9}")
    for k, v in sorted(rows.items(), key=lambda kv: -(kv[1]["avg_net_bps"])):
        hr = "-" if v["hit_rate"] is None else f"{v['hit_rate']:.1%}"
        ci = f"{v['hit_rate_95ci'][0]:.1%}-{v['hit_rate_95ci'][1]:.1%}"
        print(f"{k:<22}{v['signals']:>8}{hr:>10}{ci:>16}{v['p_value_vs_50']:>10.3f}{v['avg_gross_bps']:>11.2f}{v['avg_net_bps']:>9.2f}")


def cmd_optimize(a: argparse.Namespace) -> None:
    if a.every:
        if not a.save:
            sys.exit("--every needs --save so the live loop can pick up the result")
        while True:
            started = time.time()
            try:
                _optimize_once(a, quiet=True)
            except Exception as e:  # network blip: try again next round
                print(f"optimize round failed: {e}", flush=True)
            time.sleep(max(60.0, a.every - (time.time() - started)))
    _optimize_once(a)


def _optimize_once(a: argparse.Namespace, quiet: bool = False) -> None:
    from .research import walk_forward
    from .strategies import Ensemble

    s = _settings(a)
    candles = asyncio.run(_candles(s, a.days, a.csv))
    r = walk_forward(candles, a.train, a.test, a.fee_bps, a.metric, a.min_signals, a.top_k, include_baselines=not a.no_baselines)
    members = r.pop("_members")
    if a.save and members:
        ens = Ensemble(members, min_agreement=0.5, min_voters=1)
        tmp = Path(a.save + ".tmp")
        tmp.write_text(json.dumps({**ens.to_dict(), "made_by": "nextcandle optimize", "oos": r["oos_topk_ensemble"], "at": int(time.time())}, indent=2))
        tmp.replace(a.save)
        hist = Path(a.save).with_name("optimize-history.jsonl")
        with hist.open("a") as f:
            f.write(json.dumps({"at": int(time.time()), "symbol": s.symbol, "interval": s.interval, "candles": r["candles"], "folds": r["folds"], "picks": [m.key for m in members], "oos_best_single": r["oos_best_single"], "oos_topk_ensemble": r["oos_topk_ensemble"], "oos_buy_and_hold_pct": r["oos_buy_and_hold_pct"]}) + "\n")
    if quiet:
        e = r["oos_topk_ensemble"]
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s.symbol} {s.interval}: {r['folds']} folds, picks {[m.key for m in members]}, OOS ensemble hit {e['hit_rate']} net {e['avg_net_bps']} bps", flush=True)
        return
    if a.json:
        print(json.dumps(r, indent=2, default=str))
        return
    print(f"{s.symbol} {s.interval}: {r['candles']} candles, {r['folds']} folds (train {a.train} / test {a.test}), fee {a.fee_bps} bps a side")
    print("Every number below is out-of-sample: picked on the train window, scored on the next window.")
    for label, key in (("best single pick per fold", "oos_best_single"), (f"top-{a.top_k} ensemble per fold", "oos_topk_ensemble")):
        v = r[key]
        hr = "-" if v["hit_rate"] is None else f"{v['hit_rate']:.1%}"
        print(f"  {label:<28} {v['signals']:>6} calls  hit {hr}  p={v['p_value_vs_50']:.3f}  gross {v['avg_gross_bps']:+.2f} bps  net {v['avg_net_bps']:+.2f} bps/trade  total {v['total_net_pct']:+.1f}%")
    print(f"  buy and hold over the same test windows: {r['oos_buy_and_hold_pct']:+.2f}%")
    print("\nEach strategy with its own train-picked parameters, out-of-sample:")
    _table(r["oos_by_strategy"])
    if a.save and members:
        print(f"\nsaved the last fold's picks to {a.save} (use strategy.params_file)")


def cmd_evaluate(a: argparse.Namespace) -> None:
    from .ai import ai_status, make_predictor
    from .research import evaluate_ai

    s = _settings(a, **({"ai": {"provider": a.ai_provider}} if a.ai_provider else {}))
    ok, note = ai_status(s)
    if not ok:
        sys.exit(f"evaluate needs an AI key: {note}")
    pred = make_predictor(s)
    candles = asyncio.run(_candles(s, a.days, a.csv))

    def progress(i: int, n: int, row: dict[str, Any]) -> None:
        print(f"  {i}/{n} ai={row['ai']} rules={row['rules']} move={row['move']:+d} {row['latency_ms']} ms {row['model']} {'LATE' if row['late'] else ''} {row['error'] or ''}", flush=True)

    deadline = min(s.ai.timeout_seconds, s.capture.lead_seconds - 0.3)
    r = asyncio.run(evaluate_ai(candles, pred, s.symbol, s.interval, a.samples, a.rpm, fee_bps=a.fee_bps, progress=progress, send_image=s.ai.send_image, deadline_s=deadline))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=2))
    print(f"\n{note}, {r['samples']} past candles: {r['ai_answered']} answered in time, {r['ai_late']} too late (skipped), {r['ai_errors']} errors; latency median {r['ai_latency_ms_median']} ms, p90 {r['ai_latency_ms_p90']} ms")
    _table({"ai": r["ai"], "rules (same candles)": r["rules_same_candles"], "coin flip": r["coin_flip_same_candles"]})


def cmd_fetch(a: argparse.Namespace) -> None:
    from .data import save_candles

    s = _settings(a)
    c = asyncio.run(_candles(s, a.days, None))
    save_candles(c, a.out)
    print(f"saved {len(c)} candles to {a.out}")


def cmd_strategies(a: argparse.Namespace) -> None:
    from .strategies import REGISTRY

    for n, st in REGISTRY.items():
        print(f"{n:<20} {st.family:<16} {st.title}")
        if a.verbose:
            print(f"{'':<20} {st.idea}")
            for u in st.sources:
                print(f"{'':<20} source: {u}")


def cmd_check(a: argparse.Namespace) -> None:
    from .ai import ai_status
    from .clock import ExchangeClock
    from .data import BinanceData
    from .execution.base import ENV_KEYS

    s = _settings(a)
    print(f"config ok: {s.symbol} {s.interval}, broker {s.execution.broker}")
    print("AI:", ai_status(s)[1])

    async def main() -> None:
        d = BinanceData()
        try:
            clk = ExchangeClock(d.server_time_ms)
            off = await clk.sync()
            c = await d.history(s.symbol, s.interval, 5)
            print(f"market data ok: last {s.symbol} close {c[-1].close}, clock offset {off:+.0f} ms, round trip {clk.rtt_ms:.0f} ms")
        finally:
            await d.aclose()
        if s.execution.broker != "paper":
            k, sec = ENV_KEYS[s.execution.broker]
            print(f"{k}: {'set' if os.environ.get(k) else 'MISSING'}, {sec}: {'set' if os.environ.get(sec) else 'MISSING'}")
            if os.environ.get(k) and os.environ.get(sec):
                from .execution import make_broker

                b = make_broker(s)
                try:
                    print("broker balance:", await b.balance())
                finally:
                    await b.aclose()

    asyncio.run(main())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="nextcandle", description="Next-candle signals from an AI model and classic price-action rules. Paper trading by default.")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("-c", "--config", help="TOML config (default: ./nextcandle.toml if it exists)")
        sp.add_argument("--symbol")
        sp.add_argument("--interval")

    for name, helptext in (("run", "trade with the broker from the config"), ("paper", "same as run, always paper trading")):
        sp = sub.add_parser(name, help=helptext)
        common(sp)
        sp.add_argument("--no-dashboard", action="store_true")
        sp.add_argument("--no-ai", action="store_true", help="rules only, even if a key is set")
        sp.add_argument("--ai-provider", choices=["auto", "gemini", "groq", "zai", "keyless", "openai-compatible"])
        sp.add_argument("--port", type=int)
        sp.add_argument("--host", help="dashboard bind address (default 127.0.0.1)")
        sp.add_argument("--cycles", type=int, help="stop after this many candles")
        sp.set_defaults(fn=(lambda a, paper=(name == "paper"): cmd_run(a, paper)))

    sp = sub.add_parser("demo", help="replay recorded candles through the whole loop, with the dashboard")
    common(sp)
    sp.add_argument("--csv")
    sp.add_argument("--pace", type=float, default=0.6, help="seconds per candle")
    sp.add_argument("--start", type=int, default=200)
    sp.add_argument("--cycles", type=int)
    sp.add_argument("--port", type=int)
    sp.add_argument("--mock-ai", action="store_true", help="fake AI answers so the AI path shows without a key")
    sp.add_argument("--no-dashboard", action="store_true")
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("backtest", help="score every strategy and the ensemble on past candles")
    common(sp)
    sp.add_argument("--days", type=float, default=30)
    sp.add_argument("--csv")
    sp.add_argument("--fee-bps", type=float, default=10.0, help="fee per side in basis points (10 = 0.10%%)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_backtest)

    sp = sub.add_parser("optimize", help="walk-forward: pick on train windows, report only on unseen test windows")
    common(sp)
    sp.add_argument("--days", type=float, default=90)
    sp.add_argument("--csv")
    sp.add_argument("--train", type=int, default=3000, help="train window in candles")
    sp.add_argument("--test", type=int, default=1000, help="test window in candles")
    sp.add_argument("--metric", choices=["net", "hit_rate"], default="net")
    sp.add_argument("--min-signals", type=int, default=30)
    sp.add_argument("--top-k", type=int, default=3)
    sp.add_argument("--fee-bps", type=float, default=10.0)
    sp.add_argument("--no-baselines", action="store_true")
    sp.add_argument("--save", help="write the latest picks as an ensemble JSON")
    sp.add_argument("--every", type=float, help="keep re-running every N seconds on fresh candles (needs --save)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_optimize)

    sp = sub.add_parser("evaluate", help="ask the AI about a sample of past candles and compare with the rules")
    common(sp)
    sp.add_argument("--ai-provider", choices=["auto", "gemini", "groq", "zai", "keyless", "openai-compatible"])
    sp.add_argument("--days", type=float, default=14)
    sp.add_argument("--csv")
    sp.add_argument("--samples", type=int, default=40)
    sp.add_argument("--rpm", type=float, default=4.0, help="requests per minute to stay under the free tier")
    sp.add_argument("--fee-bps", type=float, default=10.0)
    sp.add_argument("--out", help="save the full result as JSON")
    sp.set_defaults(fn=cmd_evaluate)

    sp = sub.add_parser("fetch", help="download candles to CSV")
    common(sp)
    sp.add_argument("--days", type=float, default=30)
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_fetch)

    sp = sub.add_parser("strategies", help="list the built-in strategies")
    sp.add_argument("-v", "--verbose", action="store_true")
    sp.set_defaults(fn=cmd_strategies)

    sp = sub.add_parser("check", help="check config, market data, clock and keys (keys are never printed)")
    common(sp)
    sp.set_defaults(fn=cmd_check)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "google_genai", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    a.fn(a)


if __name__ == "__main__":
    main()
