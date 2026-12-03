"""batch_runner の異常系ガードのテスト (ネットワーク不要)"""
import logging
import logging.handlers
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import batch_runner  # noqa: E402
import data_loader  # noqa: E402


def test_save_to_text_with_empty_rows_lists_error_tickers(tmp_path):
    batch_runner.save_to_text(tmp_path, "2026-12-02", [], ["AAA", "BBB"])

    text = (tmp_path / "signals_2026-12-02.txt").read_text(encoding="utf-8")
    assert "取得失敗: AAA, BBB" in text
    for strategy in batch_runner.STRATEGIES:
        assert f"【{strategy}】" in text


def test_run_survives_all_tickers_failing(monkeypatch, tmp_path):
    config = {
        "batch": {"tickers": ["AAA", "BBB"], "results_dir": str(tmp_path)},
        "ticker_classes": {},
    }
    monkeypatch.setattr(batch_runner.toml, "load", lambda _path: config)
    monkeypatch.setattr(batch_runner, "load_data", lambda ticker, start, end: None)

    batch_runner.run(no_db=True)  # クラッシュしないこと

    reports = list(tmp_path.glob("signals_*.txt"))
    assert len(reports) == 1
    assert "取得失敗: AAA, BBB" in reports[0].read_text(encoding="utf-8")


def test_run_survives_all_failing_via_fetch_ohlcv(monkeypatch, tmp_path):
    """load_data ラッパー経由 (DataFetchError → None) でも全銘柄失敗で落ちない"""
    config = {
        "batch": {"tickers": ["AAA"], "results_dir": str(tmp_path)},
        "ticker_classes": {},
    }

    def always_fail(ticker, start, end):
        raise data_loader.DataFetchError("no data")

    monkeypatch.setattr(batch_runner.toml, "load", lambda _path: config)
    monkeypatch.setattr(batch_runner, "fetch_ohlcv", always_fail)

    batch_runner.run(no_db=True)

    assert "取得失敗: AAA" in next(tmp_path.glob("signals_*.txt")).read_text(encoding="utf-8")


def test_run_uses_us_eastern_today_as_end_and_config_lookback(monkeypatch, tmp_path):
    from datetime import date

    config = {
        "batch": {"tickers": ["AAA"], "results_dir": str(tmp_path), "lookback_days": 730},
        "ticker_classes": {},
    }
    seen = {}

    def fake_load(ticker, start, end):
        seen.update(start=start, end=end)

    monkeypatch.setattr(batch_runner.toml, "load", lambda _path: config)
    monkeypatch.setattr(batch_runner, "us_eastern_today", lambda: date(2026, 12, 2))
    monkeypatch.setattr(batch_runner, "load_data", fake_load)

    batch_runner.run(no_db=True)

    assert seen == {"start": "2024-12-02", "end": "2026-12-02"}


def test_setup_logging_uses_rotating_file_handler(tmp_path):
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers = []  # basicConfig が実際に効く状態にする
    try:
        batch_runner.setup_logging(tmp_path)
        rotating = [h for h in root.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
        assert len(rotating) == 1
        assert rotating[0].maxBytes == 5_000_000
        assert rotating[0].backupCount == 3
        assert Path(rotating[0].baseFilename) == (tmp_path / "batch.log").resolve()
    finally:
        for h in root.handlers:
            h.close()
        root.handlers = saved


def test_save_to_text_with_rows(tmp_path):
    rows = [{"strategy": "トレンドフォロー", "composite_signal": "BUY", "ticker": "AAA",
             "close": 10.0, "rsi": 55.0, "deviation": 1.5}]
    batch_runner.save_to_text(tmp_path, "2026-12-02", rows, [])

    text = (tmp_path / "signals_2026-12-02.txt").read_text(encoding="utf-8")
    assert "AAA" in text and "BUY" in text
    assert "取得失敗" not in text


def test_report_columns_match_dataframe():
    assert list(pd.DataFrame([], columns=batch_runner.REPORT_COLUMNS).columns) == batch_runner.REPORT_COLUMNS
