"""backfill_history.fetch のテスト (ネットワーク不要・yfinance はモック)"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backfill_history  # noqa: E402
import data_loader  # noqa: E402


def test_fetch_includes_end_date_and_drops_unfinished_bar(monkeypatch):
    calls = []

    def fake(ticker, **kwargs):
        calls.append(kwargs)
        idx = pd.DatetimeIndex(pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]))
        return pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 100}, index=idx)

    monkeypatch.setattr(data_loader.yf, "download", fake)
    # 12/02 の確定後・12/03 の場中という状況
    monkeypatch.setattr(data_loader, "finalized_through_date",
                        lambda now=None: pd.Timestamp("2026-12-02").date())

    data = backfill_history.fetch("AAA", "2026-11-01", "2026-12-02")

    assert calls[0]["end"] == "2026-12-03"  # yfinance の end は排他なので +1 日
    assert [str(d.date()) for d in data.index] == ["2026-12-01", "2026-12-02"]
    assert list(data.columns) == ["open", "high", "low", "close", "volume"]


def test_fetch_returns_none_on_failure(monkeypatch):
    monkeypatch.setattr(data_loader.time, "sleep", lambda _s: None)
    monkeypatch.setattr(data_loader.yf, "download", lambda *a, **k: pd.DataFrame())

    assert backfill_history.fetch("AAA", "2026-11-01", "2026-12-02") is None
