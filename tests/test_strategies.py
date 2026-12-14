import numpy as np
import pytest

from nextcandle.models import Bars, Signal
from nextcandle.strategies import REGISTRY, Ensemble, EnsembleMember


def test_registry_has_named_strategies():
    assert len(REGISTRY) >= 20
    for s in REGISTRY.values():
        assert s.title and s.idea and s.family
        assert s.combos(), s.name


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_votes_shape_and_values(name, candles):
    b = Bars.from_candles(candles)
    v = REGISTRY[name].series(b)
    assert len(v) == len(b)
    assert set(np.unique(v)).issubset({-1, 0, 1})


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_votes_never_use_future_candles(name, candles):
    """The vote on bar i must be identical whether or not later bars exist."""
    b = Bars.from_candles(candles)
    for cut in (350, 500):
        for params in REGISTRY[name].combos()[:3]:
            full = REGISTRY[name].series(b, **params)[:cut]
            part = REGISTRY[name].series(b.slice(0, cut), **params)
            np.testing.assert_array_equal(full, part, err_msg=f"{name} {params} at {cut}")


@pytest.mark.parametrize("name", [n for n, s in REGISTRY.items() if s.family != "baseline"])
def test_strategies_cite_sources(name):
    assert REGISTRY[name].sources, f"{name} has no source video in sources.json"


def test_ensemble_combine_rules():
    e = Ensemble([EnsembleMember("momentum_last"), EnsembleMember("reversal_last"), EnsembleMember("donchian_breakout")], min_agreement=0.6)
    m = np.array([[1, 1, 0, -1], [1, -1, 0, -1], [1, 0, 0, 0]])
    d, agree = e.combine(m)
    assert d.tolist() == [1, 0, 0, -1]  # bar 1: 1 vs 1 split; bar 2: nobody; bar 3: two downs
    assert agree[0] == 1.0


def test_ensemble_decide_reports_votes(candles):
    e = Ensemble.default()
    d = e.decide(Bars.from_candles(candles))
    assert d.source == "ensemble"
    assert set(d.votes) == {m.key for m in e.members}
    if d.signal is Signal.NO_TRADE:
        assert d.confidence == 0.0
    else:
        assert 0.6 <= d.confidence <= 1.0


def test_unknown_strategy_rejected():
    with pytest.raises(KeyError):
        Ensemble([EnsembleMember("nope")])


def test_ensemble_roundtrip(tmp_path):
    e = Ensemble([EnsembleMember("pin_bar", {"wick_ratio": 3.0}, 2.0)], 0.7)
    p = tmp_path / "e.json"
    import json

    p.write_text(json.dumps(e.to_dict()))
    e2 = Ensemble.from_file(p)
    assert e2.members[0].params == {"wick_ratio": 3.0} and e2.members[0].weight == 2.0 and e2.min_agreement == 0.7
