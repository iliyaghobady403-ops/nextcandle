"""Backtest, walk-forward optimisation and AI evaluation. Everything is scored the same way:

    a vote on candle i is a bet on candle i+1: enter at its open, exit at its close.
    return = direction * (close[i+1] / open[i+1] - 1) - 2 * fee

Numbers are reported against the 50% coin-flip line (exact binomial test) and buy-and-hold.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .models import Bars, Candle
from .strategies import REGISTRY, Ensemble, EnsembleMember


# ----------------------------------------------------------------- statistics
def binom_p_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial test (sum of outcomes at most as likely as k)."""
    if n == 0:
        return 1.0

    def logpmf(i: int) -> float:
        return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log(1 - p)

    lk = logpmf(k)
    total = sum(math.exp(logpmf(i)) for i in range(n + 1) if logpmf(i) <= lk + 1e-9)
    return min(1.0, total)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


@dataclass
class Score:
    signals: int = 0
    hits: int = 0
    ret_sum: float = 0.0  # sum of per-trade returns after fees (fraction)
    gross_sum: float = 0.0
    bars: int = 0
    rets: list[float] = field(default_factory=list, repr=False)

    @property
    def hit_rate(self) -> float | None:
        return self.hits / self.signals if self.signals else None

    def add(self, other: Score) -> None:
        self.signals += other.signals
        self.hits += other.hits
        self.ret_sum += other.ret_sum
        self.gross_sum += other.gross_sum
        self.bars += other.bars
        self.rets.extend(other.rets)

    def report(self) -> dict[str, Any]:
        lo, hi = wilson(self.hits, self.signals)
        return {
            "signals": self.signals,
            "coverage": round(self.signals / self.bars, 4) if self.bars else 0,
            "hit_rate": round(self.hit_rate, 4) if self.hit_rate is not None else None,
            "hit_rate_95ci": [round(lo, 4), round(hi, 4)],
            "p_value_vs_50": round(binom_p_two_sided(self.hits, self.signals), 4),
            "avg_gross_bps": round(self.gross_sum / self.signals * 1e4, 2) if self.signals else 0,
            "avg_net_bps": round(self.ret_sum / self.signals * 1e4, 2) if self.signals else 0,
            "total_net_pct": round(self.ret_sum * 100, 3),
        }


def next_returns(b: Bars) -> np.ndarray:
    """r[i] = return of candle i+1 (open to close). Last value is NaN."""
    r = np.full(len(b), np.nan)
    r[:-1] = b.c[1:] / b.o[1:] - 1
    return r


def score_votes(votes: np.ndarray, nxt: np.ndarray, start: int, stop: int, fee_bps: float) -> Score:
    v = votes[start:stop].astype(float)
    r = nxt[start:stop]
    m = (v != 0) & ~np.isnan(r) & (r != 0)
    g = v[m] * r[m]
    net = g - 2 * fee_bps / 1e4
    return Score(int(m.sum()), int((g > 0).sum()), float(net.sum()), float(g.sum()), int((~np.isnan(r)).sum()), net.tolist())


def buy_and_hold(b: Bars, start: int, stop: int) -> float:
    stop = min(stop, len(b) - 1)
    return float(b.c[stop] / b.o[start + 1] - 1) if stop > start + 1 else 0.0


# ----------------------------------------------------------------- backtest
def backtest(candles: list[Candle], members: list[EnsembleMember] | None = None, fee_bps: float = 10.0, warmup: int = 200, min_agreement: float = 0.6) -> dict[str, Any]:
    b = Bars.from_candles(candles)
    nxt = next_returns(b)
    rows = {}
    for name, s in REGISTRY.items():
        rows[name] = score_votes(s.series(b), nxt, warmup, len(b) - 1, fee_bps).report()
    ens = Ensemble(members, min_agreement) if members else Ensemble.default(min_agreement=min_agreement)
    rows["ensemble"] = score_votes(ens.series(b), nxt, warmup, len(b) - 1, fee_bps).report()
    return {
        "candles": len(b),
        "from": int(b.t[warmup]),
        "to": int(b.t[-1]),
        "fee_bps_per_side": fee_bps,
        "buy_and_hold_pct": round(buy_and_hold(b, warmup, len(b) - 1) * 100, 3),
        "up_candle_share": round(float((nxt[warmup:-1] > 0).mean()), 4),
        "strategies": rows,
    }


# ----------------------------------------------------------------- walk-forward
@dataclass
class Fold:
    train: tuple[int, int]
    test: tuple[int, int]
    picks: list[str]
    train_score: dict[str, Any]
    test_score: dict[str, Any]
    bh_pct: float


def _train_metric(s: Score, min_signals: int, metric: str) -> float:
    if s.signals < min_signals:
        return -math.inf
    if metric == "hit_rate":
        # shrink toward 50% so a lucky 7/10 doesn't beat a solid 280/500
        return (s.hits + 10) / (s.signals + 20)
    return s.ret_sum / s.signals  # average net return per trade


def walk_forward(
    candles: list[Candle],
    train_bars: int = 3000,
    test_bars: int = 1000,
    fee_bps: float = 10.0,
    metric: str = "net",
    min_signals: int = 30,
    top_k: int = 3,
    warmup: int = 200,
    strategies: list[str] | None = None,
    include_baselines: bool = True,
) -> dict[str, Any]:
    """Rolling train/test. In each fold every (strategy, params) pair is ranked on the TRAIN window only;
    the winner and a top-k ensemble are then scored on the following TEST window, which they never saw.
    Only test-window numbers are reported as results."""
    b = Bars.from_candles(candles)
    nxt = next_returns(b)
    names = strategies or [n for n, s in REGISTRY.items() if include_baselines or s.family != "baseline"]
    cache: dict[str, tuple[EnsembleMember, np.ndarray]] = {}
    for n in names:
        for p in REGISTRY[n].combos():
            m = EnsembleMember(n, p)
            cache[m.key] = (m, REGISTRY[n].series(b, **p))

    folds: list[Fold] = []
    oos_best, oos_ens = Score(), Score()
    oos_each: dict[str, Score] = {n: Score() for n in names}  # each strategy's own train-picked params, scored OOS
    bh_total = 1.0
    start = warmup
    while start + train_bars + test_bars <= len(b) - 1:
        tr = (start, start + train_bars)
        te = (tr[1], tr[1] + test_bars)
        ranked = []
        best_per: dict[str, tuple[float, str]] = {}
        for key, (m, v) in cache.items():
            sc = score_votes(v, nxt, *tr, fee_bps)
            val = _train_metric(sc, min_signals, metric)
            ranked.append((val, key, sc))
            if val > best_per.get(m.name, (-math.inf, ""))[0]:
                best_per[m.name] = (val, key)
        ranked.sort(key=lambda x: x[0], reverse=True)
        ranked = [r for r in ranked if r[0] > -math.inf]
        if not ranked:
            start += test_bars
            continue
        best_key = ranked[0][1]
        picks, seen = [], set()
        for _, key, _ in ranked:
            if cache[key][0].name not in seen:
                picks.append(key)
                seen.add(cache[key][0].name)
            if len(picks) == top_k:
                break
        tb = score_votes(cache[best_key][1], nxt, *te, fee_bps)
        oos_best.add(tb)
        ens = Ensemble([cache[k][0] for k in picks], min_agreement=0.5, min_voters=1)
        mat = np.vstack([cache[k][1] for k in picks])
        oos_ens.add(score_votes(ens.combine(mat)[0], nxt, *te, fee_bps))
        for n, (val, key) in best_per.items():
            if val > -math.inf:
                oos_each[n].add(score_votes(cache[key][1], nxt, *te, fee_bps))
        bh = buy_and_hold(b, *te)
        bh_total *= 1 + bh
        folds.append(Fold(tr, te, picks, ranked[0][2].report(), tb.report(), round(bh * 100, 3)))
        start += test_bars

    each = {n: s.report() for n, s in oos_each.items() if s.signals}
    leaderboard = sorted(each.items(), key=lambda kv: kv[1]["avg_net_bps"], reverse=True)
    return {
        "candles": len(b),
        "folds": len(folds),
        "train_bars": train_bars,
        "test_bars": test_bars,
        "metric": metric,
        "fee_bps_per_side": fee_bps,
        "oos_best_single": oos_best.report(),
        "oos_topk_ensemble": oos_ens.report(),
        "oos_by_strategy": dict(leaderboard),
        "oos_buy_and_hold_pct": round((bh_total - 1) * 100, 3),
        "last_picks": folds[-1].picks if folds else [],
        "fold_detail": [
            {"train_range": f.train, "test_range": f.test, "picks": f.picks, "train": f.train_score, "test": f.test_score, "buy_and_hold_pct": f.bh_pct}
            for f in folds
        ],
        "_members": [cache[k][0] for k in (folds[-1].picks if folds else [])],
    }


# ----------------------------------------------------------------- AI evaluation
async def evaluate_ai(
    candles: list[Candle],
    predictor: Any,
    symbol: str,
    interval: str,
    samples: int = 40,
    rpm: float = 4.0,
    warmup: int = 200,
    seed: int = 1,
    send_image: bool = True,
    fee_bps: float = 10.0,
    progress: Any = None,
    deadline_s: float = 9.7,
) -> dict[str, Any]:
    """Ask the AI on a random sample of past candles and compare with the rule ensemble on the SAME candles.
    The prompt carries no dates, so the model can't look the answer up from memory of the price history."""
    from .chart import render_chart
    from .indicators import snapshot

    b = Bars.from_candles(candles)
    nxt = next_returns(b)
    ens = Ensemble.default()
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(warmup, len(candles) - 1), min(samples, len(candles) - 1 - warmup)))
    ai, rules, rand = Score(), Score(), Score()
    rows = []
    gap = 60.0 / rpm if rpm else 0
    for n, i in enumerate(idx):
        t0 = time.monotonic()
        window = candles[i - 119 : i + 1]
        wb = Bars.from_candles(candles[max(0, i - 299) : i + 1])
        votes = ens.votes(wb)
        rd = ens.decide(wb)
        png = render_chart(window, symbol, interval) if send_image else None
        payload = {
            "symbol": symbol,
            "interval": interval,
            "seconds_to_close": 0,
            "indicators": snapshot(wb),
            "last_candles_ohlcv": [[k.open, k.high, k.low, k.close, round(k.volume, 4)] for k in window[-20:]],
            "ensemble": ens.summary(votes),
        }
        d = await predictor.predict(png, payload, deadline_s)
        r = nxt[i]
        one = np.zeros(len(b))
        for sc, sig in ((ai, d.signal.direction), (rules, rd.signal.direction), (rand, rng.choice([-1, 1]))):
            one[:] = 0
            one[i] = sig
            sc.add(score_votes(one, nxt, i, i + 1, fee_bps))
        rows.append({"i": i, "ai": str(d.signal), "conf": d.confidence, "rules": str(rd.signal), "move": int(np.sign(r)), "latency_ms": round(d.latency_ms), "late": d.timed_out, "error": d.error, "model": d.model, "reason": d.reason[:160]})
        if progress:
            progress(n + 1, len(idx), rows[-1])
        wait = gap - (time.monotonic() - t0)
        if wait > 0 and n < len(idx) - 1:
            await asyncio.sleep(wait)
    lat = [r["latency_ms"] for r in rows if not r["error"] and not r["late"]]
    return {
        "samples": len(idx),
        "ai_late": sum(1 for r in rows if r["late"]),
        "ai_answered": len(lat),
        "ai_latency_ms_p90": float(np.percentile(lat, 90)) if lat else None,
        "ai_backends": {m: sum(1 for r in rows if r["model"] == m) for m in {r["model"] for r in rows if r["model"]}},
        "ai": ai.report(),
        "rules_same_candles": rules.report(),
        "coin_flip_same_candles": rand.report(),
        "ai_errors": sum(1 for r in rows if r["error"]),
        "ai_latency_ms_median": float(np.median(lat)) if lat else None,
        "rows": rows,
    }
