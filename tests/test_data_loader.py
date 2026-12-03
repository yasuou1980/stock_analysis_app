"""data_loader.fetch_ohlcv のテスト (ネットワーク不要・yfinance はモック)"""
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data_loader  # noqa: E402

ET = ZoneInfo("America/New_York")


def _frame(dates, multiindex=False):
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    df = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 100}, index=idx)
    if multiindex:
        df.columns = pd.MultiIndex.from_product([df.columns, ["AAA"]])
    return df


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(data_loader.time, "sleep", lambda _s: None)


def _patch_download(monkeypatch, side_effects):
    """yf.download を差し替え。side_effects の各要素は DataFrame か例外。呼び出し引数を記録して返す"""
    calls = []
    queue = list(side_effects)

    def fake(ticker, **kwargs):
        calls.append({"ticker": ticker, **kwargs})
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item.copy()

    monkeypatch.setattr(data_loader.yf, "download", fake)
    return calls


def test_end_date_is_made_inclusive_by_adding_one_day(monkeypatch):
    calls = _patch_download(monkeypatch, [_frame(["2026-12-01", "2026-12-02"])])

    data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-02")

    assert calls[0]["start"] == "2026-11-01"
    assert calls[0]["end"] == "2026-12-03"  # 指定終了日 + 1 日 (yfinance の end は排他)


def test_end_accepts_date_and_datetime(monkeypatch):
    calls = _patch_download(monkeypatch, [_frame(["2026-12-02"])])

    data_loader.fetch_ohlcv("AAA", datetime(2026, 11, 1), datetime(2026, 12, 31, 15, 0))

    assert calls[0]["end"] == "2027-01-01"  # 月跨ぎ・年跨ぎ


def test_download_options(monkeypatch):
    calls = _patch_download(monkeypatch, [_frame(["2026-12-02"])])

    data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-02")

    assert calls[0]["threads"] is False
    assert calls[0]["auto_adjust"] is True
    assert calls[0]["progress"] is False


def test_columns_are_normalized(monkeypatch):
    _patch_download(monkeypatch, [_frame(["2026-12-01", "2026-12-02"], multiindex=True)])

    data = data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-02")

    assert list(data.columns) == ["open", "high", "low", "close", "volume"]


def test_retries_then_succeeds(monkeypatch):
    calls = _patch_download(monkeypatch, [
        RuntimeError("rate limited"), pd.DataFrame(), _frame(["2026-12-01"]),
    ])

    data = data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-02")

    assert len(calls) == 3
    assert len(data) == 1


def test_raises_after_max_retries(monkeypatch):
    calls = _patch_download(monkeypatch, [RuntimeError("boom")])

    with pytest.raises(data_loader.DataFetchError, match="boom"):
        data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-02")

    assert len(calls) == data_loader._MAX_RETRIES


def test_empty_result_raises(monkeypatch):
    calls = _patch_download(monkeypatch, [pd.DataFrame()])

    with pytest.raises(data_loader.DataFetchError):
        data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-02")

    assert len(calls) == data_loader._MAX_RETRIES


def test_unfinished_bar_dropped_during_session(monkeypatch):
    _patch_download(monkeypatch, [_frame(["2026-12-01", "2026-12-02"])])
    midday = datetime(2026, 12, 2, 11, 0, tzinfo=ET)

    data = data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-02", now=midday)

    assert [str(d.date()) for d in data.index] == ["2026-12-01"]


def test_finalized_bar_kept_after_close(monkeypatch):
    _patch_download(monkeypatch, [_frame(["2026-12-01", "2026-12-02"])])
    evening = datetime(2026, 12, 2, 18, 0, tzinfo=ET)  # = 23:00 UTC (GitHub Actions の実行時刻)

    data = data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-02", now=evening)

    assert [str(d.date()) for d in data.index] == ["2026-12-01", "2026-12-02"]


def test_unfinished_bar_kept_when_disabled(monkeypatch):
    _patch_download(monkeypatch, [_frame(["2026-12-01", "2026-12-02"])])
    midday = datetime(2026, 12, 2, 11, 0, tzinfo=ET)

    data = data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-02",
                                   exclude_unfinished=False, now=midday)

    assert len(data) == 2


def test_us_eastern_today_is_independent_of_host_timezone():
    # 23:00 UTC (12/02) も 09:00 JST (12/03) も、米国東部では 12/02
    utc = datetime(2026, 12, 2, 23, 0, tzinfo=ZoneInfo("UTC"))
    jst = datetime(2026, 12, 3, 9, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    assert str(data_loader.us_eastern_today(utc)) == "2026-12-02"
    assert str(data_loader.us_eastern_today(jst)) == "2026-12-02"


def test_core_does_not_import_streamlit():
    code = "import sys, data_loader; sys.exit(1 if 'streamlit' in sys.modules else 0)"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
