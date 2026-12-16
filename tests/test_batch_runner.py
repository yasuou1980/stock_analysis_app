"""batch_runner の異常系ガードのテスト (ネットワーク不要)"""
import logging
import logging.handlers
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import batch_runner  # noqa: E402
import data_loader  # noqa: E402


def test_save_to_text_with_empty_rows_lists_error_tickers(tmp_path):
    batch_runner.save_to_text(tmp_path, "2026-12-02", [], ["AAA", "BBB"])

    text = (tmp_path / "signals_2026-12-02.txt").read_text(encoding="utf-8")
    assert "データ日付 (signal_date): N/A" in text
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
             "close": 10.0, "rsi": 55.0, "deviation": 1.5, "signal_date": "2026-12-01"}]
    batch_runner.save_to_text(tmp_path, "2026-12-02", rows, [])

    text = (tmp_path / "signals_2026-12-02.txt").read_text(encoding="utf-8")
    assert "データ日付 (signal_date): 2026-12-01" in text
    row = next(line for line in text.splitlines() if "AAA" in line)
    assert row.split() == ["AAA", "🟢", "BUY", "10.00", "55.0", "+1.50%", "2026-12-01"]
    assert "取得失敗" not in text


def test_report_columns_match_dataframe():
    assert list(pd.DataFrame([], columns=batch_runner.REPORT_COLUMNS).columns) == batch_runner.REPORT_COLUMNS


@pytest.mark.parametrize("has_raw_signal", [False, True])
def test_migrates_legacy_db_and_keeps_latest_run(tmp_path, has_raw_signal):
    db_path = tmp_path / "signals.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date TEXT NOT NULL, ticker TEXT NOT NULL,
                signal_date TEXT NOT NULL, strategy TEXT NOT NULL,
                close REAL, composite_signal TEXT, rsi REAL, deviation REAL,
                UNIQUE(run_date, ticker, strategy)
            )
        """)
        conn.executemany("""
            INSERT INTO signals (run_date, ticker, signal_date, strategy, close)
            VALUES (?, 'AAA', ?, '逆張り', ?)
        """, [
            ("2026-11-30", "2026-11-27", 11.0),
            ("2026-11-28", "2026-11-27", 10.0),
            ("2026-11-27", "2026-11-25", 9.0),
        ])
        if has_raw_signal:
            conn.execute("ALTER TABLE signals ADD COLUMN raw_signal TEXT")
            conn.execute("UPDATE signals SET raw_signal = 'BUY' WHERE id = 1")

    batch_runner.save_to_db(db_path, [])
    batch_runner.save_to_db(db_path, [])  # 移行済みの DB で再実行

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("""
            SELECT id, run_date, signal_date, close, score, raw_signal FROM signals ORDER BY id
        """).fetchall() == [
            (1, "2026-11-30", "2026-11-27", 11.0, None, "BUY" if has_raw_signal else None),
            (3, "2026-11-27", "2026-11-25", 9.0, None, None),
        ]
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("""
                INSERT INTO signals (run_date, ticker, signal_date, strategy)
                VALUES ('2026-12-01', 'AAA', '2026-11-27', '逆張り')
            """)


def test_run_keeps_pre_and_post_close_signals_on_same_utc_date(monkeypatch, tmp_path):
    run_times = iter(datetime.fromisoformat(value).replace(tzinfo=timezone.utc) for value in (
        "2026-11-30T20:00:00", "2026-11-30T23:00:00", "2026-12-01T01:00:00",
    ))
    data = pd.DataFrame(
        {"close": [10.0, 12.0], "composite_signal": ["HOLD", "HOLD"], "rsi": 50.0, "deviation": 0.0},
        index=pd.to_datetime(["2026-11-27", "2026-11-30"]),
    )
    revised = data.assign(close=[10.0, 13.0])
    frames = iter([data.iloc[:1], data, revised])
    config = {"batch": {"tickers": ["AAA"], "results_dir": str(tmp_path)}}
    monkeypatch.setattr(batch_runner, "datetime", SimpleNamespace(now=lambda: next(run_times)))
    monkeypatch.setattr(batch_runner.toml, "load", lambda _path: config)
    monkeypatch.setattr(batch_runner, "load_data", lambda ticker, start, end: next(frames))
    monkeypatch.setattr(batch_runner, "compute_signals", lambda raw, params, strategy: raw)

    report = tmp_path / "signals_2026-11-30.txt"
    batch_runner.run()
    assert "データ日付 (signal_date): 2026-11-27" in report.read_text(encoding="utf-8")
    batch_runner.run()
    assert "データ日付 (signal_date): 2026-11-30" in report.read_text(encoding="utf-8")

    query = "SELECT run_date, signal_date, strategy, close FROM signals ORDER BY signal_date, strategy"
    strategies = sorted(batch_runner.STRATEGIES)
    with sqlite3.connect(tmp_path / "signals.db") as conn:
        assert conn.execute(query).fetchall() == [
            ("2026-11-30", "2026-11-27", strategy, 10.0) for strategy in strategies
        ] + [("2026-11-30", "2026-11-30", strategy, 12.0) for strategy in strategies]

        batch_runner.run()
        assert conn.execute(query).fetchall() == [
            ("2026-11-30", "2026-11-27", strategy, 10.0) for strategy in strategies
        ] + [("2026-12-01", "2026-11-30", strategy, 13.0) for strategy in strategies]
