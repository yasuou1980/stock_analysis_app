"""signal_tracker の履歴スキーマ互換・版別集計のテスト"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import batch_runner  # noqa: E402
import signal_tracker  # noqa: E402


def _batch_row(**overrides):
    row = {
        "run_date": "2026-07-06",
        "ticker": "NVDA",
        "strategy": "トレンドフォロー",
        "signal_date": "2026-07-06",
        "close": 100.0,
        "composite_signal": "BUY",
        "rsi": 60.0,
        "deviation": 5.0,
        "score": 6.2,
        "adx": 25.0,
        "ret_5d": 0.03,
        "ticker_class": "plain",
    }
    row.update(overrides)
    return row


def test_ingest_writes_extended_columns(tmp_path):
    signal_tracker.ingest([_batch_row()], tmp_path)
    hist = signal_tracker.load_history(tmp_path)
    assert list(hist.columns) == signal_tracker.HISTORY_COLUMNS
    assert hist.iloc[0]["score"] == 6.2
    assert hist.iloc[0]["ticker_class"] == "plain"


def test_ingest_backward_compatible_with_old_rows(tmp_path):
    """旧フォーマット (新列なし) の履歴 CSV に追記しても壊れない"""
    old = pd.DataFrame([{
        "signal_date": "2026-07-03", "ticker": "NVDA", "strategy": "トレンドフォロー",
        "signal": "HOLD", "close": 95.0, "rsi": 50.0, "deviation": 1.0,
    }])
    (tmp_path / signal_tracker.HISTORY_NAME).write_text(old.to_csv(index=False))

    signal_tracker.ingest([_batch_row()], tmp_path)
    hist = signal_tracker.load_history(tmp_path)
    assert len(hist) == 2
    old_row = hist[hist["signal_date"] == "2026-07-03"].iloc[0]
    assert np.isnan(old_row["score"])  # 旧行は NaN 埋め


def test_rows_without_new_fields_are_accepted(tmp_path):
    """新フィールドを持たない行 (旧 batch_runner 形式) も ingest できる"""
    row = _batch_row()
    for key in ("score", "adx", "ret_5d", "ticker_class"):
        row.pop(key)
    signal_tracker.ingest([row], tmp_path)
    hist = signal_tracker.load_history(tmp_path)
    assert len(hist) == 1
    assert np.isnan(hist.iloc[0]["score"])


@pytest.mark.parametrize("run_date, expected", [
    ("2026-11-28", "2026-11-27"),  # 土曜
    ("2026-11-29", "2026-11-27"),  # 日曜
    ("2026-11-30", "2026-11-27"),  # 月曜
    ("2026-12-01", "2026-11-30"),  # 火曜
])
def test_backfill_legacy_text_uses_previous_weekday(tmp_path, run_date, expected):
    (tmp_path / f"signals_{run_date}.txt").write_text(
        "【トレンドフォロー】\n  NVDA   🟢 BUY   100.00    60.0    +5.00%\n", encoding="utf-8",
    )

    signal_tracker.backfill_from_text(tmp_path)

    row = signal_tracker.load_history(tmp_path).iloc[0]
    assert (row.signal_date, row.ticker, row.signal, row.close) == (expected, "NVDA", "BUY", 100.0)


def test_backfill_header_date_keeps_new_bar_with_unchanged_close(tmp_path):
    line = "【トレンドフォロー】\n  NVDA   ⚪ HOLD   100.00    60.0    +5.00%\n"
    for run_date in ("2026-11-28", "2026-11-29"):
        (tmp_path / f"signals_{run_date}.txt").write_text(line, encoding="utf-8")
    (tmp_path / "signals_2026-11-30.txt").write_text(
        "  データ日付 (signal_date): 2026-11-30\n" + line, encoding="utf-8",
    )

    history = signal_tracker.backfill_from_text(tmp_path)

    assert sorted(history["signal_date"]) == ["2026-11-27", "2026-11-30"]


def test_backfill_round_trips_mixed_signal_dates_and_keeps_existing_history(tmp_path):
    run_date = "2026-11-30"
    rows = [
        _batch_row(run_date=run_date, signal_date="2026-11-27"),
        _batch_row(run_date=run_date, ticker="BRK-B", signal_date="2026-11-30",
                   rsi=np.nan, deviation=np.nan),
        _batch_row(run_date=run_date, ticker="SPY", signal_date="2026-11-30"),
    ]
    batch_runner.save_to_text(tmp_path, run_date, rows, [])
    report = tmp_path / "signals_2026-11-30.txt"
    assert "データ日付 (signal_date): 2026-11-27, 2026-11-30" in report.read_text(encoding="utf-8")
    signal_tracker.ingest([dict(rows[2], close=103.0)], tmp_path)

    history = signal_tracker.backfill_from_text(tmp_path).set_index("ticker")

    assert history["signal_date"].to_dict() == {
        "NVDA": "2026-11-27", "BRK-B": "2026-11-30", "SPY": "2026-11-30",
    }
    assert history.loc["BRK-B", ["rsi", "deviation"]].isna().all()
    assert history.loc["SPY", "close"] == 103.0
    assert history.loc["SPY", "score"] == 6.2


def test_summarize_by_version_splits_on_boundaries():
    onsets = pd.DataFrame({
        "signal_date": pd.to_datetime(["2026-05-01", "2026-05-02", "2026-06-15", "2026-07-06"]),
        "strategy": ["トレンドフォロー"] * 4,
        "signal": ["BUY"] * 4,
        "fwd_5d": [0.05, -0.02, 0.03, 0.01],
        "fwd_10d": [0.08, -0.04, 0.06, 0.02],
        "fwd_20d": [np.nan] * 4,
    })
    out = signal_tracker.summarize_by_version(onsets)
    versions = set(out["version"])
    assert any(v.startswith("v1") for v in versions)
    assert any(v.startswith("v2") for v in versions)
    assert any(v.startswith("v3") for v in versions)
    v1_5d = out[(out["version"].str.startswith("v1")) & (out["horizon"] == 5)].iloc[0]
    assert v1_5d["n"] == 2
    assert v1_5d["win_rate"] == 50.0


def test_write_report_contains_version_section(tmp_path, monkeypatch):
    # 版別集計が出るだけの履歴を用意 (v1/v2 期間に BUY onset)
    rows = []
    for d, sig in [("2026-05-01", "BUY"), ("2026-06-15", "BUY")]:
        rows.append(_batch_row(signal_date=d, composite_signal=sig))
        # フォワードリターン計算用に後続日の HOLD 行 (終値) を足す
    for i, d in enumerate(pd.bdate_range("2026-05-04", periods=40)):
        rows.append(_batch_row(signal_date=str(d.date()), composite_signal="HOLD",
                               close=100.0 + i))
    signal_tracker.ingest(rows, tmp_path)
    monkeypatch.setattr(signal_tracker, "fetch_split_events", lambda tickers, start=None, end=None: {t: {} for t in tickers})
    path = signal_tracker.write_report(tmp_path)
    text = path.read_text()
    assert "シグナル実績レポート" in text
    assert "ロジック版別実績" in text
    assert "ゲートで抑制されたシグナルの成績" in text


# ---------------------------------------------------------------------------
# 株式分割/併合の補正 (2026-09 の計測バグ修正)
# ---------------------------------------------------------------------------
def test_adjust_for_splits_makes_series_continuous():
    """未調整の株式併合 (1:10) を検出し、遡って価格を揃える"""
    idx = pd.date_range("2026-01-01", periods=6, freq="D")
    s = pd.Series([10.0, 10.5, 10.2, 102.0, 101.0, 110.0], index=idx)

    adj = signal_tracker.adjust_for_splits(s)

    # 併合日をまたぐリターンが桁違いにならない
    assert abs(adj.pct_change().iloc[3]) < 0.10
    # 併合後の価格はそのまま、併合前は約10倍にスケールされる
    assert adj.iloc[-1] == 110.0
    assert 99.0 < adj.iloc[0] < 106.0   # 10.0 が併合比率 10 倍でスケールされる


def test_adjust_for_splits_leaves_normal_series_untouched():
    """通常の値動き (3倍レバETFの急変を含む) は補正しない"""
    idx = pd.date_range("2026-01-01", periods=5, freq="D")
    s = pd.Series([100.0, 130.0, 95.0, 140.0, 120.0], index=idx)
    pd.testing.assert_series_equal(signal_tracker.adjust_for_splits(s), s)


def test_split_artifact_does_not_distort_forward_returns():
    """併合をまたぐ SELL の fwd リターンが -1000% 級にならない"""
    dates = pd.bdate_range("2026-01-01", periods=8)
    rows = []
    for i, d in enumerate(dates):
        # 5日目に 1:10 の併合 (10 → 100)
        close = 10.0 if i < 5 else 100.0
        rows.append({"signal_date": d.strftime("%Y-%m-%d"), "ticker": "SOXS",
                     "strategy": "トレンドフォロー",
                     "signal": "SELL" if i == 0 else "HOLD",
                     "close": close, "rsi": 50.0, "deviation": 0.0,
                     "score": np.nan, "adx": np.nan, "ret_5d": np.nan,
                     "ticker_class": "inverse_lev"})
    onsets = signal_tracker.compute_onset_performance(pd.DataFrame(rows), horizons=(5,))
    assert len(onsets) == 1
    assert abs(onsets["fwd_5d"].iloc[0]) < 0.10


# ---------------------------------------------------------------------------
# シャドー計測 (ゲートが止めたシグナルのフォワード検証, 2026-09)
# ---------------------------------------------------------------------------
def test_ingest_records_raw_signal(tmp_path):
    rows = [{"signal_date": "2026-09-02", "ticker": "AAPL", "strategy": "トレンドフォロー",
             "close": 100.0, "composite_signal": "HOLD", "raw_signal": "SELL",
             "rsi": 40.0, "deviation": -2.0}]
    signal_tracker.ingest(rows, tmp_path)
    hist = signal_tracker.load_history(tmp_path)
    assert hist.loc[0, "signal"] == "HOLD"
    assert hist.loc[0, "raw_signal"] == "SELL"


def test_suppressed_performance_tracks_gated_signals():
    """ゲートが止めた SELL のその後 (価格上昇 = 止めて正解) を直接計測できる"""
    dates = pd.bdate_range("2026-09-01", periods=8)
    rows = [{
        "signal_date": d.strftime("%Y-%m-%d"), "ticker": "AAPL", "strategy": "トレンドフォロー",
        "signal": "HOLD",                              # ゲート適用後
        "raw_signal": "SELL" if i == 0 else "HOLD",    # ゲート適用前
        "close": 100.0 + 2.0 * i,                      # その後上昇 → SELL は不正解 = 止めて正解
        "rsi": 40.0, "deviation": -2.0,
    } for i, d in enumerate(dates)]
    sup = signal_tracker.compute_suppressed_performance(pd.DataFrame(rows), horizons=(5,))
    assert len(sup) == 1
    assert sup["signal"].iloc[0] == "SELL" and sup["actual_signal"].iloc[0] == "HOLD"
    assert sup["fwd_5d"].iloc[0] < 0


def test_suppressed_performance_ignores_rows_without_raw_signal():
    """raw_signal の無い旧形式の行 (2026-09 以前) は対象外"""
    hist = pd.DataFrame([{"signal_date": "2026-06-01", "ticker": "AAPL", "strategy": "トレンドフォロー",
                          "signal": "SELL", "close": 100.0, "rsi": 40.0, "deviation": 0.0,
                          "raw_signal": np.nan}])
    assert signal_tracker.compute_suppressed_performance(hist).empty


# ---------------------------------------------------------------------------
# ベースレート超過 (エッジ) — 勝率だけでは「市場が上がっただけ」と区別できない
# ---------------------------------------------------------------------------
def test_compute_base_rates_splits_evenly():
    """A は毎日上昇・B は毎日下落 → 全観測を混ぜると上昇率はちょうど50%"""
    dates = pd.bdate_range("2026-01-01", periods=40)
    rows = []
    for i, d in enumerate(dates):
        rows.append({"signal_date": d.strftime("%Y-%m-%d"), "ticker": "A", "close": 100.0 + i})
        rows.append({"signal_date": d.strftime("%Y-%m-%d"), "ticker": "B", "close": 200.0 - i})
    hist = pd.DataFrame(rows)

    rates = signal_tracker.compute_base_rates(hist, (5,))

    assert rates[5]["up_rate"] == 50.0
    assert rates[5]["n"] > 0


def test_summarize_edge_buy():
    """BUY のエッジ = シグナルの勝率からベース上昇率を引いたもの"""
    onsets = pd.DataFrame({
        "strategy": ["トレンドフォロー"] * 3,
        "signal": ["BUY"] * 3,
        "fwd_5d": [0.05, -0.02, 0.03],
    })
    base_rates = {5: {"n": 50, "up_rate": 52.0, "avg_pct": 1.5}}

    out = signal_tracker.summarize(onsets, horizons=(5,), base_rates=base_rates)
    r = out.iloc[0]

    assert r["base_win_rate"] == 52.0
    assert r["edge_win_rate"] == r["win_rate"] - r["base_win_rate"]
    assert r["edge_avg_pct"] == r["avg_pct"] - r["base_avg_pct"]


def test_summarize_edge_sell_inverts_base():
    """SELL は fwd が符号反転済みのため、ベース側も反転して比較する"""
    onsets = pd.DataFrame({
        "strategy": ["トレンドフォロー"] * 3,
        "signal": ["SELL"] * 3,
        "fwd_5d": [0.05, -0.02, 0.03],
    })
    base_rates = {5: {"n": 50, "up_rate": 52.0, "avg_pct": 1.5}}

    out = signal_tracker.summarize(onsets, horizons=(5,), base_rates=base_rates)
    r = out.iloc[0]

    assert r["base_win_rate"] == 48.0     # 100 - up_rate
    assert r["base_avg_pct"] == -1.5      # -avg_pct


def test_summarize_without_base_rates_keeps_nan():
    """base_rates 省略時 (None) は4列とも NaN で、既存列は従来通り"""
    onsets = pd.DataFrame({
        "strategy": ["トレンドフォロー"] * 3,
        "signal": ["BUY"] * 3,
        "fwd_5d": [0.05, -0.02, 0.03],
    })

    out = signal_tracker.summarize(onsets, horizons=(5,))
    r = out.iloc[0]

    assert np.isnan(r["base_win_rate"])
    assert np.isnan(r["base_avg_pct"])
    assert np.isnan(r["edge_win_rate"])
    assert np.isnan(r["edge_avg_pct"])
    assert r["win_rate"] == 100.0 * (2 / 3)
    assert r["n"] == 3


def test_write_report_contains_edge_columns(tmp_path, monkeypatch):
    rows = []
    for i, d in enumerate(pd.bdate_range("2026-05-01", periods=45)):
        sig = "BUY" if i == 0 else "HOLD"
        rows.append(_batch_row(signal_date=str(d.date()), composite_signal=sig, close=100.0 + i))
    signal_tracker.ingest(rows, tmp_path)
    monkeypatch.setattr(signal_tracker, "fetch_split_events", lambda tickers, start=None, end=None: {t: {} for t in tickers})

    path = signal_tracker.write_report(tmp_path)
    text = path.read_text()

    assert "ベース" in text
    assert "エッジ" in text


# ---------------------------------------------------------------------------
# 過去データバックフィル (統計的検証力を上げるための基盤, 2026-09)
# ---------------------------------------------------------------------------
def _synthetic_ohlcv(n=400, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + 0.0006 + rng.normal(0, 0.02, n))
    idx = pd.bdate_range("2023-01-02", periods=n)
    return pd.DataFrame({
        "open": close, "high": close * 1.015, "low": close * 0.985, "close": close,
        "volume": np.where(np.arange(n) % 3 == 0, 2_000_000, 1_000_000),
    }, index=idx)


def test_backfill_rows_match_history_schema():
    """バックフィル出力は signals_history.csv と同一スキーマ = 既存の集計関数がそのまま使える"""
    import backfill_history

    data = _synthetic_ohlcv()
    rows = backfill_history.rows_for_ticker("TEST", data, "plain")
    df = pd.DataFrame(rows)

    assert set(signal_tracker.HISTORY_COLUMNS) <= set(df.columns)
    assert set(df["strategy"]) == {"トレンドフォロー", "逆張り", "押し目候補"}
    assert set(df["signal"]) <= {"BUY", "SELL", "HOLD"}
    assert set(df["raw_signal"]) <= {"BUY", "SELL", "HOLD"}
    # 既存の集計パイプラインが通る
    onsets = signal_tracker.compute_onset_performance(
        df.reindex(columns=signal_tracker.HISTORY_COLUMNS))
    assert not onsets.empty


def test_backfill_drops_only_the_warmup_window():
    """助走期間の除外は日付基準。位置スライスだと二重に切られて大量にデータを失う"""
    import backfill_history

    data = _synthetic_ohlcv()
    rows = backfill_history.rows_for_ticker("TEST", data, "plain")
    df = pd.DataFrame(rows)

    expected_start = data.index[backfill_history.WARMUP_TRADING_DAYS].date().isoformat()
    assert df["signal_date"].min() == expected_start
    # ret_5d は切り出し前の系列で計算するので先頭も NaN にならない
    assert df["ret_5d"].isna().sum() == 0


def test_backfill_applies_ticker_class_gates():
    """バックフィルも本番と同じゲートを通る (inverse は BUY が出ない)"""
    import backfill_history

    data = _synthetic_ohlcv()
    plain = pd.DataFrame(backfill_history.rows_for_ticker("TEST", data, "plain"))
    inverse = pd.DataFrame(backfill_history.rows_for_ticker("TEST", data, "inverse_lev"))

    assert (plain["signal"] == "BUY").any(), "前提条件エラー: plain で BUY が出ない合成データ"
    assert not (inverse["signal"] == "BUY").any()
    # ゲートに止められた BUY は raw_signal に残る (シャドー計測)
    assert (inverse["raw_signal"] == "BUY").any()


# ---------------------------------------------------------------------------
# Phase 1: クラス別ベースレート & 分割補正の精度改善
# ---------------------------------------------------------------------------
def test_group_base_rates_and_edge_in_bull_market_with_inverse_decay():
    """上昇相場で inverse ETF が減価しても、BUY/SELL のエッジは群別ベースで正しく計算される"""
    dates = pd.bdate_range("2026-01-01", periods=25)
    rows = []
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        # plain & long_lev は毎日上昇 (+2%/日, +4%/日)
        rows.append({
            "signal_date": ds, "ticker": "PLAIN1", "strategy": "トレンドフォロー",
            "signal": "BUY" if i == 0 else "HOLD",
            "close": 100.0 * (1.02 ** i), "rsi": 60.0, "deviation": 2.0,
            "score": np.nan, "adx": np.nan, "ret_5d": np.nan,
            "ticker_class": "plain", "raw_signal": np.nan,
        })
        rows.append({
            "signal_date": ds, "ticker": "LEV1", "strategy": "トレンドフォロー",
            "signal": "HOLD",
            "close": 100.0 * (1.04 ** i), "rsi": 65.0, "deviation": 4.0,
            "score": np.nan, "adx": np.nan, "ret_5d": np.nan,
            "ticker_class": "long_lev", "raw_signal": np.nan,
        })
        # inverse_lev は構造的減価で毎日下落 (-4%/日)
        rows.append({
            "signal_date": ds, "ticker": "INV1", "strategy": "トレンドフォロー",
            "signal": "SELL" if i == 0 else "HOLD",
            "close": 100.0 * (0.96 ** i), "rsi": 35.0, "deviation": -4.0,
            "score": np.nan, "adx": np.nan, "ret_5d": np.nan,
            "ticker_class": "inverse_lev", "raw_signal": np.nan,
        })

    hist = pd.DataFrame(rows)
    rates = signal_tracker.compute_base_rates(hist, horizons=(10,))

    # 既存キー (全体ベース) は後方互換で維持される
    assert 10 in rates
    assert rates[10]["n"] == rates[10]["buy"]["n"] + rates[10]["sell"]["n"]
    assert np.isclose(rates[10]["up_rate"], 100.0 * (2 / 3))  # 3銘柄中2銘柄が上昇
    # BUY許可群 (plain + long_lev) は上昇率 100%、SELL許可群 (inverse_lev) は上昇率 0%
    assert rates[10]["buy"]["up_rate"] == 100.0
    assert rates[10]["buy"]["avg_pct"] > 0
    assert rates[10]["sell"]["up_rate"] == 0.0
    assert rates[10]["sell"]["avg_pct"] < 0

    onsets = signal_tracker.compute_onset_performance(hist, horizons=(10,))
    summary = signal_tracker.summarize(onsets, horizons=(10,), base_rates=rates)

    buy_row = summary[summary["signal"] == "BUY"].iloc[0]
    sell_row = summary[summary["signal"] == "SELL"].iloc[0]

    # BUY (PLAIN1=plain) は自クラス (plain、上昇率 100%) の同日基準と比較されるため、
    # long_lev 混在の "buy" 群ではなく plain 基準に一致し、エッジは 0pt になる
    assert buy_row["base_win_rate"] == 100.0
    assert np.isclose(buy_row["base_avg_pct"], rates[10]["by_class"]["plain"]["avg_pct"])
    assert np.isclose(buy_row["edge_win_rate"], 0.0)
    assert np.isclose(buy_row["edge_avg_pct"], 0.0)

    # SELL (INV1=inverse_lev) は自クラス (inverse_lev、下落率 100%) の同日基準と比較され、
    # 減価だけの勝ちでエッジが水増しされない
    assert sell_row["base_win_rate"] == 100.0
    assert np.isclose(sell_row["base_avg_pct"], -rates[10]["sell"]["avg_pct"])
    assert np.isclose(sell_row["edge_win_rate"], 0.0)
    assert np.isclose(sell_row["edge_avg_pct"], 0.0)


def test_compute_base_rates_resolves_nan_ticker_class_from_config():
    """旧履歴の ticker_class=NaN 行は config.toml の [ticker_classes] から解決される (未記載は plain)"""
    dates = pd.bdate_range("2026-05-01", periods=15)
    rows = []
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        # config.toml に未記載 → plain (BUY許可群)
        rows.append({"signal_date": ds, "ticker": "NVDA", "close": 100.0 + i, "ticker_class": np.nan})
        # config.toml [ticker_classes].long_lev → BUY許可群
        rows.append({"signal_date": ds, "ticker": "SOXL", "close": 50.0 + i, "ticker_class": np.nan})
        # config.toml [ticker_classes].inverse_lev → SELL許可群
        rows.append({"signal_date": ds, "ticker": "SOXS", "close": 100.0 - i, "ticker_class": np.nan})

    rates = signal_tracker.compute_base_rates(pd.DataFrame(rows), horizons=(5,))
    assert rates[5]["buy"]["up_rate"] == 100.0
    assert rates[5]["buy"]["n"] == 20   # 2銘柄 × 10観測
    assert rates[5]["sell"]["up_rate"] == 0.0
    assert rates[5]["sell"]["n"] == 10  # 1銘柄 × 10観測


def test_summarize_returns_nan_when_group_base_missing():
    """対象群 (buy/sell) のベースレートが欠けた場合は全体ベースへフォールバックせず NaN にする"""
    dates = pd.bdate_range("2026-01-01", periods=15)
    # inverse_lev を含まない履歴 (sell 群が存在しない)
    hist = pd.DataFrame([
        {"signal_date": d.strftime("%Y-%m-%d"), "ticker": "NVDA", "close": 100.0 + i, "ticker_class": "plain"}
        for i, d in enumerate(dates)
    ])
    rates = signal_tracker.compute_base_rates(hist, horizons=(5,))
    assert "buy" in rates[5]
    assert "sell" not in rates[5]

    sell_onsets = pd.DataFrame({
        "strategy": ["トレンドフォロー"],
        "signal": ["SELL"],
        "fwd_5d": [0.05],
    })
    out = signal_tracker.summarize(sell_onsets, horizons=(5,), base_rates=rates)
    r = out.iloc[0]
    assert np.isnan(r["base_win_rate"])
    assert np.isnan(r["base_avg_pct"])
    assert np.isnan(r["edge_win_rate"])
    assert np.isnan(r["edge_avg_pct"])

    # 逆に inverse_lev のみの履歴 (buy 群が存在しない) → BUY が NaN になる
    inv_hist = pd.DataFrame([
        {"signal_date": d.strftime("%Y-%m-%d"), "ticker": "SOXS", "close": 100.0 - i, "ticker_class": "inverse_lev"}
        for i, d in enumerate(dates)
    ])
    inv_rates = signal_tracker.compute_base_rates(inv_hist, horizons=(5,))
    assert "sell" in inv_rates[5]
    assert "buy" not in inv_rates[5]

    buy_onsets = pd.DataFrame({
        "strategy": ["トレンドフォロー"],
        "signal": ["BUY"],
        "fwd_5d": [0.05],
    })
    out_buy = signal_tracker.summarize(buy_onsets, horizons=(5,), base_rates=inv_rates)
    rb = out_buy.iloc[0]
    assert np.isnan(rb["base_win_rate"])
    assert np.isnan(rb["base_avg_pct"])
    assert np.isnan(rb["edge_win_rate"])
    assert np.isnan(rb["edge_avg_pct"])


def test_adjust_for_splits_handles_2x_3x_and_reverse_3x_preserving_daily_move():
    """2分割・3分割・1対3併合を整数比で補正し、分割当日の実変動を 0% に潰さない"""
    idx = pd.bdate_range("2026-01-01", periods=6)

    # 2:1 分割 + 当日 +4% の実上昇 (100 → 52)
    s_2to1 = pd.Series([100.0, 100.0, 100.0, 52.0, 52.0, 52.0], index=idx)
    adj_2 = signal_tracker.adjust_for_splits(s_2to1)
    assert np.isclose(adj_2.iloc[0], 50.0)
    assert np.isclose(adj_2.iloc[-1], 52.0)
    assert np.isclose(adj_2.pct_change().iloc[3], 0.04)  # 0% に潰れず +4% が残る

    # 3:1 分割 + 当日 -3% の実下落 (90 → 29.1)
    s_3to1 = pd.Series([90.0, 90.0, 90.0, 29.1, 29.1, 29.1], index=idx)
    adj_3 = signal_tracker.adjust_for_splits(s_3to1)
    assert np.isclose(adj_3.iloc[0], 30.0)
    assert np.isclose(adj_3.iloc[-1], 29.1)
    assert np.isclose(adj_3.pct_change().iloc[3], -0.03)

    # 1:3 併合 + 当日 +5% の実上昇 (10 → 31.5)
    s_1to3 = pd.Series([10.0, 10.0, 10.0, 31.5, 31.5, 31.5], index=idx)
    adj_r3 = signal_tracker.adjust_for_splits(s_1to3)
    assert np.isclose(adj_r3.iloc[0], 30.0)
    assert np.isclose(adj_r3.iloc[-1], 31.5)
    assert np.isclose(adj_r3.pct_change().iloc[3], 0.05)


def test_splits_2x_3x_and_reverse_3x_do_not_distort_fwd_10d():
    """2分割・3分割・1対3併合をまたぐ fwd_10d に -50% 等の異常値が出ず、実リターンが反映される"""
    dates = pd.bdate_range("2026-01-01", periods=15)
    cases = [
        # (ticker, ticker_class, signal, pre_close, split_factor, split_day_ret)
        ("SPLIT2", "plain", "BUY", 100.0, 0.5, 0.04),      # 2:1 分割 + 当日 +4%
        ("SPLIT3", "plain", "BUY", 90.0, 1.0 / 3.0, -0.03),  # 3:1 分割 + 当日 -3%
        ("REV3", "inverse_lev", "SELL", 10.0, 3.0, 0.05),  # 1:3 併合 + 当日 +5%
    ]
    rows = []
    for ticker, tcls, sig, pre_px, factor, day_ret in cases:
        for i, d in enumerate(dates):
            close = pre_px if i < 5 else pre_px * factor * (1.0 + day_ret)
            rows.append({
                "signal_date": d.strftime("%Y-%m-%d"), "ticker": ticker,
                "strategy": "トレンドフォロー",
                "signal": sig if i == 0 else "HOLD",
                "close": close, "rsi": 50.0, "deviation": 0.0,
                "score": np.nan, "adx": np.nan, "ret_5d": np.nan,
                "ticker_class": tcls, "raw_signal": np.nan,
            })

    onsets = signal_tracker.compute_onset_performance(pd.DataFrame(rows), horizons=(10,))
    by_ticker = onsets.set_index("ticker")["fwd_10d"]

    # 2分割で -50% にならず、分割当日の実変動 +4% がそのまま 10d リターンに現れる
    assert np.isclose(by_ticker["SPLIT2"], 0.04)
    # 3分割で -67% にならず、-3% になる
    assert np.isclose(by_ticker["SPLIT3"], -0.03)
    # 1:3 併合で -200% にならず、SELL 符号反転で -5% になる
    assert np.isclose(by_ticker["REV3"], -0.05)


def test_adjust_for_splits_does_not_touch_large_normal_moves():
    """通常の大きな値動き (-25% や 3倍レバETFの急変 -35%/+40%/-56%) は誤補正されない"""
    idx = pd.bdate_range("2026-01-01", periods=6)
    # -25% 急落を含む通常銘柄
    s_drop25 = pd.Series([100.0, 102.0, 76.5, 80.0, 78.0, 82.0], index=idx)
    pd.testing.assert_series_equal(signal_tracker.adjust_for_splits(s_drop25), s_drop25)

    # 3倍レバETFの激しい値動き (-35%, +40%, -41%, -56% [step=0.4402])
    s_lev = pd.Series([100.0, 65.0, 91.0, 53.7, 23.64, 35.0], index=idx)
    pd.testing.assert_series_equal(signal_tracker.adjust_for_splits(s_lev), s_lev)


def test_adjust_for_splits_preserves_residual_on_1to10_and_multiple_splits():
    """1:10 併合 (SOXS 実測相当) や複数回分割でも整数比補正し当日残差を温存する"""
    idx = pd.bdate_range("2026-07-10", periods=6)
    # 1:10 併合 + 当日実変動 -1.12% (4.65 → 45.98 相当)
    s_soxs = pd.Series([4.08, 4.65, 45.98, 52.02, 54.85, 53.99], index=idx)
    adj = signal_tracker.adjust_for_splits(s_soxs)
    assert np.isclose(adj.iloc[1], 46.50)
    assert np.isclose(adj.pct_change().iloc[2], 45.98 / 46.50 - 1.0)

    # 同一系列に 2:1 分割 (+2%実変動) と 1:3 併合 (-4%実変動) が混在
    s_multi = pd.Series([100.0, 51.0, 51.0, 146.88, 150.0, 150.0], index=idx)
    adj_m = signal_tracker.adjust_for_splits(s_multi)
    assert np.isclose(adj_m.iloc[0], 150.0)          # 100 * 0.5 * 3.0
    assert np.isclose(adj_m.pct_change().iloc[1], 0.02)
    assert np.isclose(adj_m.pct_change().iloc[3], -0.04)
    assert np.isclose(adj_m.iloc[-1], 150.0)


# ---------------------------------------------------------------------------
# クロスレビュー不具合修正の再現テスト
# ---------------------------------------------------------------------------
def test_confirmed_splits_prevents_false_positive_on_crash():
    """確認済み分割イベントが空なら、100→46 (-54%) や 100→54 (-46%) を分割と誤認しない"""
    idx = pd.bdate_range("2026-01-01", periods=4)

    s_46 = pd.Series([100.0, 46.0, 46.0, 46.0], index=idx)
    adj_46 = signal_tracker.adjust_for_splits(s_46, confirmed={})
    pd.testing.assert_series_equal(adj_46, s_46)
    assert np.isclose(adj_46.pct_change().iloc[1], -0.54)

    s_54 = pd.Series([100.0, 54.0, 54.0, 54.0], index=idx)
    adj_54 = signal_tracker.adjust_for_splits(s_54, confirmed={})
    pd.testing.assert_series_equal(adj_54, s_54)
    assert np.isclose(adj_54.pct_change().iloc[1], -0.46)


def test_confirmed_splits_adjusts_only_confirmed_events():
    """confirmed を渡した場合は確認済みイベントのみ補正し、同系列の急落は補正しない"""
    idx = pd.bdate_range("2026-01-01", periods=5)
    # day1: 急落 100→46 (-54%, 分割なし), day3: 確認済み 2:1 分割 46→23
    s = pd.Series([100.0, 46.0, 46.0, 23.0, 23.0], index=idx)
    adj = signal_tracker.adjust_for_splits(s, confirmed={idx[3]: 2.0})

    assert np.isclose(adj.iloc[0], 50.0)
    assert np.isclose(adj.iloc[1], 23.0)
    assert np.isclose(adj.pct_change().iloc[1], -0.54)  # 急落が -8% に書き換わらない
    assert np.isclose(adj.pct_change().iloc[3], 0.0)    # 確認済み 2:1 分割は補正される

    # tz-aware タイムスタンプと 1:10 併合 (ratio=0.1) + 範囲外イベント無視
    tz_split_dt = pd.Timestamp(idx[2]).tz_localize("America/New_York")
    future_dt = pd.Timestamp(idx[-1] + pd.Timedelta(days=10))
    s_rev = pd.Series([10.0, 10.0, 102.0, 102.0, 102.0], index=idx)
    adj_rev = signal_tracker.adjust_for_splits(s_rev, confirmed={tz_split_dt: 0.1, future_dt: 2.0})
    assert np.isclose(adj_rev.iloc[0], 100.0)
    assert np.isclose(adj_rev.iloc[-1], 102.0)
    assert np.isclose(adj_rev.pct_change().iloc[2], 0.02)


def test_heuristic_skips_nan_and_large_date_gap():
    """ヒューリスティックは直前行 NaN (100→NaN→50) や 5 営業日超ギャップを分割扱いしない"""
    # 100 → NaN → 50 (欠損をまたぐ)
    idx_nan = pd.bdate_range("2026-01-01", periods=4)
    s_nan = pd.Series([100.0, np.nan, 50.0, 50.0], index=idx_nan)
    pd.testing.assert_series_equal(signal_tracker.adjust_for_splits(s_nan), s_nan)

    # 6 営業日ギャップ (2026-01-02 金 → 2026-01-12 月: 6 営業日超のため無補正)
    idx_gap6 = pd.DatetimeIndex(["2026-01-02", "2026-01-12", "2026-01-13"])
    s_gap6 = pd.Series([100.0, 50.0, 50.0], index=idx_gap6)
    pd.testing.assert_series_equal(signal_tracker.adjust_for_splits(s_gap6), s_gap6)

    # 境界: 5 営業日ギャップ (2026-01-02 金 → 2026-01-09 金: ちょうど 5 営業日は補正可)
    idx_gap5 = pd.DatetimeIndex(["2026-01-02", "2026-01-09", "2026-01-12"])
    s_gap5 = pd.Series([100.0, 50.0, 50.0], index=idx_gap5)
    adj_gap5 = signal_tracker.adjust_for_splits(s_gap5)
    assert np.isclose(adj_gap5.iloc[0], 50.0)
    assert np.isclose(adj_gap5.iloc[1], 50.0)

    # docstring にヒューリスティックの誤検出リスクが明記されていること
    assert "誤検出" in (signal_tracker.adjust_for_splits.__doc__ or "")


def test_fetch_split_events_with_mocked_yfinance(monkeypatch):
    """fetch_split_events は yfinance.Ticker.splits を遅延 import し、失敗銘柄のみ None を返す"""
    class _FakeHistoryWithError:
        _last_error = "HTTP 503"

    class _FakeTicker:
        def __init__(self, symbol):
            self.symbol = symbol
            if symbol == "SWALLOWED":
                self._price_history = _FakeHistoryWithError()

        @property
        def splits(self):
            if self.symbol == "NVDA":
                return pd.Series(
                    [10.0, 2.0, 4.0],
                    index=pd.DatetimeIndex([
                        "2024-06-10 00:00:00-04:00",  # 期間外 (前)
                        "2026-03-10 00:00:00-04:00",  # 期間内
                        "2026-09-01 00:00:00-04:00",  # 期間外 (後)
                    ]),
                )
            if self.symbol == "AAPL":
                return pd.Series(dtype=float)
            if self.symbol == "BROKEN":
                raise RuntimeError("network unreachable")
            if self.symbol == "SWALLOWED":
                return pd.Series(dtype=float)
            return pd.Series(dtype=float)

    fake_yf = type("FakeYF", (), {"Ticker": _FakeTicker})()
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)

    events = signal_tracker.fetch_split_events(
        ["NVDA", "AAPL", "BROKEN", "SWALLOWED"],
        start="2026-01-01",
        end="2026-06-30",
    )
    assert events["NVDA"] == {pd.Timestamp("2026-03-10"): 2.0}
    assert events["AAPL"] == {}
    assert events["BROKEN"] is None
    assert events["SWALLOWED"] is None


def test_split_events_propagates_across_pipeline_and_write_report(tmp_path, monkeypatch):
    """split_events が compute_* / write_report へ伝搬し、ネットワーク不可でも落ちない"""
    dates = pd.bdate_range("2026-05-01", periods=10)
    rows = []
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        # CRASH: 分割なし急落 100→46 (-54%)
        rows.append({
            "signal_date": ds, "ticker": "CRASH", "strategy": "トレンドフォロー",
            "signal": "BUY" if i == 0 else "HOLD",
            "raw_signal": "BUY" if i == 0 else "HOLD",
            "close": 100.0 if i < 2 else 46.0,
            "rsi": 50.0, "deviation": 0.0,
            "score": np.nan, "adx": np.nan, "ret_5d": np.nan,
            "ticker_class": "plain",
        })
        # FALLBACK: 取得失敗 (None) → ヒューリスティックで 1:10 併合補正される
        rows.append({
            "signal_date": ds, "ticker": "FALLBACK", "strategy": "トレンドフォロー",
            "signal": "HOLD",
            "raw_signal": "SELL" if i == 0 else "HOLD",
            "close": 10.0 if i < 2 else 100.0,
            "rsi": 50.0, "deviation": 0.0,
            "score": np.nan, "adx": np.nan, "ret_5d": np.nan,
            "ticker_class": "inverse_lev",
        })
    hist = pd.DataFrame(rows)
    split_events = {"CRASH": {}, "FALLBACK": None}

    onsets = signal_tracker.compute_onset_performance(hist, horizons=(5,), split_events=split_events)
    assert np.isclose(onsets.loc[onsets["ticker"] == "CRASH", "fwd_5d"].iloc[0], -0.54)

    rates = signal_tracker.compute_base_rates(hist, horizons=(5,), split_events=split_events)
    # CRASH の 0,1 日目の fwd_5d は -54% として維持される (ヒューリスティックだと -8% に歪む)
    assert rates[5]["buy"]["avg_pct"] < -20.0
    # FALLBACK は None のためヒューリスティックが効き、10→100 併合が 0% に補正される
    assert np.isclose(rates[5]["sell"]["avg_pct"], 0.0)

    sup = signal_tracker.compute_suppressed_performance(hist, horizons=(5,), split_events=split_events)
    assert len(sup) == 1
    assert np.isclose(sup["fwd_5d"].iloc[0], 0.0)

    # write_report: yfinance が全銘柄例外を投げても落ちない
    class _FailingTicker:
        def __init__(self, symbol):
            raise RuntimeError("offline")

    monkeypatch.setitem(sys.modules, "yfinance", type("FailYF", (), {"Ticker": _FailingTicker})())
    signal_tracker.save_history(hist.reindex(columns=signal_tracker.HISTORY_COLUMNS), tmp_path)
    report_path = signal_tracker.write_report(tmp_path)
    assert report_path is not None and report_path.exists()

    # write_report に split_events を明示渡しすると CRASH の -54% がそのまま反映される
    report_confirmed = signal_tracker.write_report(tmp_path, split_events=split_events)
    assert "-54.00%" in report_confirmed.read_text(encoding="utf-8")


def test_sell_base_rate_uses_down_rate_excluding_flat():
    """SELL ベース勝率は横ばい (0%) を勝ちに数えず、厳密な下落率 down_rate (< 0) を使う"""
    dates = pd.bdate_range("2026-01-01", periods=10)
    # 完全に横ばいの inverse_lev 銘柄 (全観測 fwd_5d == 0.0)
    flat_hist = pd.DataFrame([
        {
            "signal_date": d.strftime("%Y-%m-%d"), "ticker": "FLATINV",
            "strategy": "トレンドフォロー",
            "signal": "SELL" if i == 0 else "HOLD",
            "close": 100.0, "ticker_class": "inverse_lev",
        }
        for i, d in enumerate(dates)
    ])
    rates = signal_tracker.compute_base_rates(flat_hist, horizons=(5,))
    assert rates[5]["up_rate"] == 0.0
    assert rates[5]["down_rate"] == 0.0
    assert rates[5]["sell"]["up_rate"] == 0.0
    assert rates[5]["sell"]["down_rate"] == 0.0

    sell_onsets = pd.DataFrame({
        "strategy": ["トレンドフォロー"],
        "signal": ["SELL"],
        "fwd_5d": [0.0],  # 横ばいは負け (win_rate = 0%)
    })
    out = signal_tracker.summarize(sell_onsets, horizons=(5,), base_rates=rates)
    r = out.iloc[0]
    assert r["win_rate"] == 0.0
    assert r["base_win_rate"] == 0.0   # 旧実装の 100 - up_rate だと 100% になっていた
    assert r["edge_win_rate"] == 0.0

    # 上昇・横ばい・下落が 1/3 ずつのケース
    mixed_dates = pd.bdate_range("2026-01-01", periods=6)
    # 1日ホライズン: 100→110 (+10%), 110→110 (0%), 110→99 (-10%) → 3観測中 up=1/3, flat=1/3, down=1/3
    mixed_hist = pd.DataFrame([
        {"signal_date": mixed_dates[0].strftime("%Y-%m-%d"), "ticker": "M", "close": 100.0, "ticker_class": "inverse_lev"},
        {"signal_date": mixed_dates[1].strftime("%Y-%m-%d"), "ticker": "M", "close": 110.0, "ticker_class": "inverse_lev"},
        {"signal_date": mixed_dates[2].strftime("%Y-%m-%d"), "ticker": "M", "close": 110.0, "ticker_class": "inverse_lev"},
        {"signal_date": mixed_dates[3].strftime("%Y-%m-%d"), "ticker": "M", "close": 99.0, "ticker_class": "inverse_lev"},
    ])
    mixed_rates = signal_tracker.compute_base_rates(mixed_hist, horizons=(1,))
    assert np.isclose(mixed_rates[1]["sell"]["up_rate"], 100.0 / 3)
    assert np.isclose(mixed_rates[1]["sell"]["down_rate"], 100.0 / 3)
    sell_out = signal_tracker.summarize(
        pd.DataFrame({"strategy": ["トレンドフォロー"], "signal": ["SELL"], "fwd_1d": [0.05]}),
        horizons=(1,),
        base_rates=mixed_rates,
    )
    assert np.isclose(sell_out.iloc[0]["base_win_rate"], 100.0 / 3)


def test_summarize_legacy_base_rates_without_group_keys_still_works():
    """群キーを一切持たない旧形式の base_rates dict は後方互換で全体基準を使う"""
    onsets = pd.DataFrame({
        "strategy": ["トレンドフォロー"],
        "signal": ["SELL"],
        "fwd_5d": [0.05],
    })
    legacy_with_down = {5: {"n": 30, "up_rate": 40.0, "down_rate": 35.0, "avg_pct": 1.0}}
    out = signal_tracker.summarize(onsets, horizons=(5,), base_rates=legacy_with_down)
    assert out.iloc[0]["base_win_rate"] == 35.0
    assert out.iloc[0]["base_avg_pct"] == -1.0


def test_ticker_class_history_nan_then_plain_then_inverse_lev_masked_per_date():
    """NaN → plain → inverse_lev と遷移する銘柄で、plain 期間が後続の inverse_lev に上書きされない"""
    dates = pd.bdate_range("2026-01-01", periods=10)
    # 1日ホライズンで 9 観測:
    #   day 0..2: NaN         (config 未記載 → plain 補完 → BUY 群 3 観測, すべて上昇)
    #   day 3..5: plain       (明示値 plain → BUY 群 3 観測, すべて上昇)
    #   day 6..8: inverse_lev (明示値 inverse_lev → SELL 群 3 観測, すべて下落)
    #   day 9:    終点
    closes = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0, 108.0, 104.0, 100.0]
    classes = [np.nan, np.nan, np.nan, "plain", "plain", "plain", "inverse_lev", "inverse_lev", "inverse_lev", "inverse_lev"]
    hist = pd.DataFrame([
        {"signal_date": d.strftime("%Y-%m-%d"), "ticker": "SHIFTED", "close": c, "ticker_class": cls}
        for d, c, cls in zip(dates, closes, classes)
    ])

    rates = signal_tracker.compute_base_rates(hist, horizons=(1,))
    assert rates[1]["n"] == 9
    assert rates[1]["buy"]["n"] == 6
    assert rates[1]["buy"]["up_rate"] == 100.0
    assert rates[1]["sell"]["n"] == 3
    assert rates[1]["sell"]["down_rate"] == 100.0

    # config.toml に inverse_lev として載っている銘柄 (SOXS) でも、
    # NaN 期間は config (inverse_lev) で補完され、plain 明示期間は BUY 群に残る
    hist_soxs = hist.copy()
    hist_soxs["ticker"] = "SOXS"
    rates_soxs = signal_tracker.compute_base_rates(hist_soxs, horizons=(1,))
    # day 0..2 (NaN → config=inverse_lev) + day 6..8 (inverse_lev) = SELL 6 観測
    # day 3..5 (plain 明示) = BUY 3 観測
    assert rates_soxs[1]["buy"]["n"] == 3
    assert rates_soxs[1]["buy"]["up_rate"] == 100.0
    assert rates_soxs[1]["sell"]["n"] == 6
    assert rates_soxs[1]["sell"]["up_rate"] == 50.0
    assert rates_soxs[1]["sell"]["down_rate"] == 50.0


def test_load_ticker_class_config_uses_toml_without_tomllib(tmp_path):
    """Python 3.10 互換: tomllib を使わず toml パッケージで config.toml を読み込める"""
    import ast

    src = Path(signal_tracker.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert "tomllib" not in imported_modules
    assert "toml" in imported_modules

    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[ticker_classes]\ninverse_lev = ["SOXS", "SQQQ"]\nlong_lev = ["SOXL"]\n',
        encoding="utf-8",
    )
    mapping = signal_tracker._load_ticker_class_config(cfg)
    assert mapping == {"SOXS": "inverse_lev", "SQQQ": "inverse_lev", "SOXL": "long_lev"}


# ---------------------------------------------------------------------------
# Follow-up C: onset 商品クラス×同日付ベースレートと全銘柄基準の併記
# ---------------------------------------------------------------------------
def test_pre_gate_plain_sell_evaluated_against_plain_base_not_inverse():
    """ゲート導入前 (ticker_class=NaN) の plain SELL が inverse 群ではなく plain 基準で評価される"""
    dates = pd.bdate_range("2026-05-01", periods=10)
    rows = []
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        # plain 2 銘柄: NVDA は 5 日で -10% 下落 (SELL 正解)、AAPL は 5 日で +20% 上昇
        # → plain クラスの 5d 単純保有平均 = +5% (SELL 反転で -5%), 下落率 = 50%
        nvda_px = 100.0 if i < 5 else 90.0
        aapl_px = 100.0 if i < 5 else 120.0
        # inverse_lev (SOXS): 5 日で -40% 急落 (SELL 反転で +40%, 下落率 100%)
        soxs_px = 100.0 if i < 5 else 60.0
        # long_lev (SOXL): 5 日で +30% 急騰 (BUY クラス一致の検証用)
        soxl_px = 100.0 if i < 5 else 130.0
        rows.extend([
            {
                "signal_date": ds, "ticker": "NVDA", "strategy": "トレンドフォロー",
                "signal": "SELL" if i == 0 else "HOLD",
                "close": nvda_px, "ticker_class": np.nan,  # ゲート前: config から plain 解決
            },
            {
                "signal_date": ds, "ticker": "AAPL", "strategy": "トレンドフォロー",
                "signal": "HOLD",
                "close": aapl_px, "ticker_class": np.nan,
            },
            {
                "signal_date": ds, "ticker": "SOXS", "strategy": "トレンドフォロー",
                "signal": "HOLD",
                "close": soxs_px, "ticker_class": np.nan,  # config から inverse_lev 解決
            },
            {
                "signal_date": ds, "ticker": "SOXL", "strategy": "トレンドフォロー",
                "signal": "BUY" if i == 0 else "HOLD",
                "close": soxl_px, "ticker_class": np.nan,  # config から long_lev 解決
            },
        ])

    hist = pd.DataFrame(rows)
    onsets = signal_tracker.compute_onset_performance(hist, horizons=(5,))
    sell_onset = onsets[onsets["signal"] == "SELL"].iloc[0]
    buy_onset = onsets[onsets["signal"] == "BUY"].iloc[0]

    assert sell_onset["resolved_ticker_class"] == "plain"
    # plain 基準: 平均 (+20% - 10%)/2 = +5% → SELL 符号反転で -5%、下落率 = 50%
    assert np.isclose(sell_onset["base_fwd_5d"], -0.05)
    assert np.isclose(sell_onset["base_win_5d"], 0.5)
    # 全銘柄 (4 銘柄) 基準: 平均 (-10% +20% -40% +30%)/4 = 0%、下落率 = 2/4 = 50%
    assert np.isclose(sell_onset["base_all_fwd_5d"], 0.0)
    assert np.isclose(sell_onset["base_all_win_5d"], 0.5)

    # long_lev BUY は plain ではなく long_lev 基準 (+30%, 上昇率 100%) を使う
    assert buy_onset["resolved_ticker_class"] == "long_lev"
    assert np.isclose(buy_onset["base_fwd_5d"], 0.30)
    assert np.isclose(buy_onset["base_win_5d"], 1.0)

    summary = signal_tracker.summarize(onsets, horizons=(5,), base_rates=signal_tracker.compute_base_rates(hist, (5,)))
    s_row = summary[summary["signal"] == "SELL"].iloc[0]
    b_row = summary[summary["signal"] == "BUY"].iloc[0]

    # NVDA SELL: fwd = +10%, plain base = -5% → 平均エッジ +15pt, 勝率エッジ 100% - 50% = +50pt
    assert np.isclose(s_row["base_win_rate"], 50.0)
    assert np.isclose(s_row["edge_win_rate"], 50.0)
    assert np.isclose(s_row["base_avg_pct"], -5.0)
    assert np.isclose(s_row["edge_avg_pct"], 15.0)
    assert s_row["edge_n"] == 1
    assert s_row["edge_excluded_n"] == 0
    # 全銘柄基準 (併記): fwd = +10%, all base = 0% → 平均エッジ +10pt
    assert np.isclose(s_row["all_base_win_rate"], 50.0)
    assert np.isclose(s_row["all_edge_win_rate"], 50.0)
    assert np.isclose(s_row["all_edge_avg_pct"], 10.0)

    # SOXL BUY: 自クラス (long_lev) 基準なのでエッジ 0pt、全銘柄基準 (0%, 上昇率 50%) では +50pt / +30pt
    assert np.isclose(b_row["edge_win_rate"], 0.0)
    assert np.isclose(b_row["edge_avg_pct"], 0.0)
    assert np.isclose(b_row["all_edge_win_rate"], 50.0)
    assert np.isclose(b_row["all_edge_avg_pct"], 30.0)


def test_per_date_base_differs_between_bull_and_bear_onset_dates():
    """上昇日と下落日の onset でそれぞれ異なる日付別基準が使われ、エッジが日次差分の平均になる"""
    # 16 営業日:
    # - day 0 → day 5 (上昇局面): P1 +20%, P2 +10% → plain 平均 +15%, 上昇率 100%, 下落率 0%
    # - day 6 → day 11 (下落局面): P1 -5%, P2 -15% → plain 平均 -10%, 上昇率 0%, 下落率 100%
    dates = pd.bdate_range("2026-01-01", periods=16)
    p1_closes = [100.0] * 5 + [120.0] + [100.0] * 5 + [95.0] + [95.0] * 4
    p2_closes = [100.0] * 5 + [110.0] + [100.0] * 5 + [85.0] + [85.0] * 4

    rows = []
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        rows.append({
            "signal_date": ds, "ticker": "P1", "strategy": "トレンドフォロー",
            "signal": "BUY" if i in (0, 6) else "HOLD",
            "close": p1_closes[i], "ticker_class": "plain",
        })
        rows.append({
            "signal_date": ds, "ticker": "P2", "strategy": "トレンドフォロー",
            "signal": "SELL" if i in (0, 6) else "HOLD",
            "close": p2_closes[i], "ticker_class": "plain",
        })

    hist = pd.DataFrame(rows)
    onsets = signal_tracker.compute_onset_performance(hist, horizons=(5,))

    buy_onsets = onsets[onsets["signal"] == "BUY"].sort_values("signal_date")
    # 上昇日 (day 0) と下落日 (day 6) で基準が異なる
    assert np.isclose(buy_onsets.iloc[0]["base_fwd_5d"], 0.15)
    assert np.isclose(buy_onsets.iloc[0]["base_win_5d"], 1.0)
    assert np.isclose(buy_onsets.iloc[1]["base_fwd_5d"], -0.10)
    assert np.isclose(buy_onsets.iloc[1]["base_win_5d"], 0.0)

    sell_onsets = onsets[onsets["signal"] == "SELL"].sort_values("signal_date")
    assert np.isclose(sell_onsets.iloc[0]["base_fwd_5d"], -0.15)
    assert np.isclose(sell_onsets.iloc[0]["base_win_5d"], 0.0)
    assert np.isclose(sell_onsets.iloc[1]["base_fwd_5d"], 0.10)
    assert np.isclose(sell_onsets.iloc[1]["base_win_5d"], 1.0)

    summary = signal_tracker.summarize(onsets, horizons=(5,))
    buy_row = summary[summary["signal"] == "BUY"].iloc[0]
    sell_row = summary[summary["signal"] == "SELL"].iloc[0]

    # BUY: day0 (+20% - 15% = +5pt), day6 (-5% - (-10%) = +5pt) → 平均エッジ +5.0pt
    #      勝率 50% (1/2) - 平均基準勝率 50% ((100%+0%)/2) = 0.0pt
    assert buy_row["n"] == 2
    assert buy_row["edge_n"] == 2
    assert buy_row["edge_excluded_n"] == 0
    assert np.isclose(buy_row["base_win_rate"], 50.0)
    assert np.isclose(buy_row["edge_win_rate"], 0.0)
    assert np.isclose(buy_row["edge_avg_pct"], 5.0)

    # SELL: day0 (-10% - (-15%) = +5pt), day6 (+15% - 10% = +5pt) → 平均エッジ +5.0pt
    #       勝率 50% (1/2) - 平均基準勝率 50% ((0%+100%)/2) = 0.0pt
    assert sell_row["n"] == 2
    assert np.isclose(sell_row["base_win_rate"], 50.0)
    assert np.isclose(sell_row["edge_win_rate"], 0.0)
    assert np.isclose(sell_row["edge_avg_pct"], 5.0)


def test_missing_class_date_base_excluded_from_edge_with_count():
    """同日付・同クラスの基準が欠ける onset はエッジ計算から除外され、除外件数が記録される"""
    # 1) summarize での明示的な基準欠損 (3 件中 1 件欠損 + 全件欠損)
    partial = pd.DataFrame({
        "strategy": ["トレンドフォロー"] * 3,
        "signal": ["BUY"] * 3,
        "fwd_5d": [0.10, -0.04, 0.20],         # 3 件勝率 = 66.7%、基準あり 2 件の勝率 = 50.0%
        "base_fwd_5d": [0.02, -0.06, np.nan],  # 基準あり 2 件の平均 = -2.0%, 差分 = (+8%, +2%) → +5.0pt
        "base_win_5d": [0.50, 0.20, np.nan],   # 基準あり 2 件の平均基準勝率 = 35.0%
    })
    out = signal_tracker.summarize(partial, horizons=(5,))
    r = out.iloc[0]
    assert r["n"] == 3
    assert np.isclose(r["win_rate"], 100.0 * (2 / 3))
    assert r["edge_n"] == 2
    assert r["edge_excluded_n"] == 1
    # 除外された 3 件目は勝率エッジ・平均エッジの両方から除外される (50% - 35% = +15pt)
    assert np.isclose(r["base_win_rate"], 35.0)
    assert np.isclose(r["edge_win_rate"], 15.0)
    assert np.isclose(r["base_avg_pct"], -2.0)
    assert np.isclose(r["edge_avg_pct"], 5.0)

    all_missing = pd.DataFrame({
        "strategy": ["トレンドフォロー"] * 2,
        "signal": ["SELL"] * 2,
        "fwd_5d": [0.05, -0.02],
        "base_fwd_5d": [np.nan, np.nan],
        "base_win_5d": [np.nan, np.nan],
    })
    out_none = signal_tracker.summarize(all_missing, horizons=(5,))
    rn = out_none.iloc[0]
    assert rn["n"] == 2
    assert rn["edge_n"] == 0
    assert rn["edge_excluded_n"] == 2
    assert np.isnan(rn["base_win_rate"])
    assert np.isnan(rn["base_avg_pct"])
    assert np.isnan(rn["edge_win_rate"])
    assert np.isnan(rn["edge_avg_pct"])

    # 2) パネル欠損によって自然に基準が欠けるケース (compute_onset_performance → summarize)
    # SOLO (long_lev 単独銘柄) は day 5 の行が欠損しているが day 6 以降がある →
    # day 0 の fwd_5d は dropna 系列で計算される一方、パネル上の 5 営業日後 (day 5) の long_lev 基準は NaN。
    # day 6 の onset は day 11 まで欠損がないため基準あり (自クラス単独なのでエッジ 0pt)。
    dates = pd.bdate_range("2026-01-01", periods=13)
    rows = []
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        rows.append({
            "signal_date": ds, "ticker": "PLAIN1", "strategy": "トレンドフォロー",
            "signal": "HOLD", "close": 100.0 + i, "ticker_class": "plain",
        })
        if i != 5:
            rows.append({
                "signal_date": ds, "ticker": "SOLO", "strategy": "トレンドフォロー",
                "signal": "BUY" if i in (0, 6) else "HOLD",
                "close": 100.0 + 2 * i, "ticker_class": "long_lev",
            })
    hist = pd.DataFrame(rows)
    onsets = signal_tracker.compute_onset_performance(hist, horizons=(5,))
    assert len(onsets) == 2
    assert onsets["fwd_5d"].notna().all()
    assert pd.isna(onsets.sort_values("signal_date").iloc[0]["base_fwd_5d"])
    assert pd.notna(onsets.sort_values("signal_date").iloc[1]["base_fwd_5d"])

    nat_summary = signal_tracker.summarize(onsets, horizons=(5,))
    ns = nat_summary.iloc[0]
    assert ns["n"] == 2
    assert ns["edge_n"] == 1
    assert ns["edge_excluded_n"] == 1
    assert np.isclose(ns["edge_win_rate"], 0.0)
    assert np.isclose(ns["edge_avg_pct"], 0.0)


def test_write_report_shows_all30_reference_and_excluded_note(tmp_path, monkeypatch):
    """全30基準と、基準欠損・保有終了日の不一致を除外した件数が出力される。"""
    dates = pd.bdate_range("2026-05-01", periods=14)
    rows = []
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        rows.append(_batch_row(
            signal_date=ds, ticker="NVDA", composite_signal="HOLD",
            close=100.0 + i, ticker_class="plain",
        ))
        if i != 5:
            rows.append(_batch_row(
                signal_date=ds, ticker="SOXL", composite_signal="BUY" if i in (0, 2) else "HOLD",
                close=100.0 + 2 * i, ticker_class="long_lev",
            ))
    signal_tracker.ingest(rows, tmp_path)
    monkeypatch.setattr(
        signal_tracker,
        "fetch_split_events",
        lambda tickers, start=None, end=None: {t: {} for t in tickers},
    )

    path = signal_tracker.write_report(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "全30基準" in text
    assert "比較対象外:2件" in text


def test_unpriced_onset_does_not_use_previous_close():
    dates = pd.bdate_range("2026-05-01", periods=3)
    hist = pd.DataFrame([
        (dates[0], "A", "trend", "BUY", 100.0),
        (dates[1], "A", "trend", "HOLD", 110.0),
        (dates[2], "A", "trend", "BUY", np.nan),
        (dates[0], "B", "trend", "HOLD", 100.0),
        (dates[1], "B", "trend", "BUY", np.nan),
        (dates[2], "B", "trend", "HOLD", 150.0),
        (dates[1], "C", "trend", "HOLD", 100.0),
        (dates[2], "C", "trend", "BUY", 120.0),
    ], columns=["signal_date", "ticker", "strategy", "signal", "close"])

    onsets = signal_tracker.compute_onset_performance(hist, horizons=(1,))
    assert onsets.loc[onsets["ticker"] == "B", "base_fwd_1d"].iloc[0] == pytest.approx(0.2)
    assert onsets.loc[onsets["fwd_1d"].notna(), "ticker"].tolist() == ["A"]
    result = signal_tracker.summarize(onsets, horizons=(1,)).iloc[0]
    assert result["n"] == result["edge_n"] == result["all_edge_n"] == 1
    assert result["edge_excluded_n"] == result["all_edge_excluded_n"] == 0


def test_edge_excludes_onset_when_forward_dates_differ_from_baseline():
    dates = pd.bdate_range("2026-05-01", periods=6)
    hist = pd.DataFrame([
        (dates[0], "A", "trend", "BUY", 100.0),
        (dates[2], "A", "trend", "HOLD", 110.0),
        (dates[3], "A", "trend", "BUY", 100.0),
        (dates[4], "A", "trend", "HOLD", 105.0),
        (dates[5], "A", "trend", "HOLD", 120.0),
        *((d, "B", "trend", "HOLD", p) for d, p in zip(dates, [100., 95., 90., 100., 105., 120.])),
    ], columns=["signal_date", "ticker", "strategy", "signal", "close"])

    onsets = signal_tracker.compute_onset_performance(hist, horizons=(2,))
    # A の初回は銘柄の2本後が day 3、同日付基準の2営業日後が day 2。
    assert onsets["fwd_2d"].tolist() == pytest.approx([0.0, 0.2])
    assert onsets["base_fwd_2d"].tolist() == pytest.approx([0.0, 0.2])
    assert onsets["base_win_2d"].tolist() == pytest.approx([0.5, 1.0])

    result = signal_tracker.summarize(onsets, horizons=(2,)).iloc[0]
    assert result["n"] == 2
    assert result["edge_n"] == result["all_edge_n"] == 1
    assert result["edge_excluded_n"] == result["all_edge_excluded_n"] == 1
    assert result["edge_win_rate"] == result["all_edge_win_rate"] == pytest.approx(0.0)


def test_suppressed_base_includes_other_tickers_without_raw_signal():
    dates = pd.bdate_range("2026-09-03", periods=2)
    hist = pd.DataFrame([
        (dates[0], "A", "trend", "HOLD", "SELL", 100.0, "plain"),
        (dates[1], "A", "trend", "HOLD", "HOLD", 90.0, "plain"),
        (dates[0], "B", "trend", "HOLD", np.nan, 100.0, "plain"),
        (dates[1], "B", "trend", "HOLD", np.nan, 55.0, "plain"),
        (dates[0], "C", "trend", "HOLD", np.nan, 100.0, "inverse_lev"),
        (dates[1], "C", "trend", "HOLD", np.nan, 80.0, "inverse_lev"),
    ], columns=["signal_date", "ticker", "strategy", "signal", "raw_signal", "close", "ticker_class"])

    suppressed = signal_tracker.compute_suppressed_performance(
        hist, horizons=(1,), split_events={"B": {dates[1]: 2.0}},
    )
    assert suppressed["ticker"].tolist() == ["A"]
    onset = suppressed.iloc[0]
    assert onset["fwd_1d"] == pytest.approx(0.10)
    assert onset["base_fwd_1d"] == pytest.approx(0.0)
    assert onset["base_win_1d"] == pytest.approx(1 / 2)
    assert onset["base_all_fwd_1d"] == pytest.approx(0.20 / 3)
    assert onset["base_all_win_1d"] == pytest.approx(2 / 3)


def test_summarize_legacy_group_rates_without_overall_rates():
    onsets = pd.DataFrame({"strategy": ["trend", "trend"], "signal": ["BUY", "SELL"],
                           "fwd_1d": [0.1, 0.2]})
    base_rates = {1: {"buy": {"up_rate": 60.0, "avg_pct": 1.0},
                     "sell": {"up_rate": 70.0, "down_rate": 25.0, "avg_pct": -3.0}}}

    result = signal_tracker.summarize(onsets, horizons=(1,), base_rates=base_rates).set_index("signal")

    assert result["edge_win_rate"].to_dict() == {"BUY": 40.0, "SELL": 75.0}
    assert result["edge_avg_pct"].to_dict() == {"BUY": 9.0, "SELL": 17.0}
    assert result["all_edge_win_rate"].isna().all()
    assert result["all_edge_n"].eq(0).all()
    assert result["all_edge_excluded_n"].eq(1).all()
