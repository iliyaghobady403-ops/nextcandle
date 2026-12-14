from __future__ import annotations

from pathlib import Path

import pytest

from nextcandle.data import load_candles

SAMPLE = Path(__file__).resolve().parents[1] / "nextcandle" / "sample_data" / "BTCUSDT_5m_sample.csv"


@pytest.fixture(scope="session")
def candles():
    """700 recorded BTCUSDT 5m candles from Binance (Dec 2026)."""
    return load_candles(SAMPLE)


@pytest.fixture
def settings(tmp_path):
    from nextcandle.config import load_settings

    return load_settings(
        None,
        {
            "execution": {"ledger_path": str(tmp_path / "ledger.jsonl")},
            "capture": {"save_dir": str(tmp_path / "shots")},
            "risk": {"kill_switch_file": str(tmp_path / "STOP"), "min_confidence": 0.6},
            "dashboard": {"enabled": False},
        },
    )
