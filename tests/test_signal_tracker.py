"""signal_tracker の履歴スキーマ互換・版別集計のテスト"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


def test_write_report_contains_version_section(tmp_path):
    # 版別集計が出るだけの履歴を用意 (v1/v2 期間に BUY onset)
    rows = []
    for d, sig in [("2026-05-01", "BUY"), ("2026-06-15", "BUY")]:
        rows.append(_batch_row(signal_date=d, composite_signal=sig))
        # フォワードリターン計算用に後続日の HOLD 行 (終値) を足す
    for i, d in enumerate(pd.bdate_range("2026-05-04", periods=40)):
        rows.append(_batch_row(signal_date=str(d.date()), composite_signal="HOLD",
                               close=100.0 + i))
    signal_tracker.ingest(rows, tmp_path)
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


def test_write_report_contains_edge_columns(tmp_path):
    rows = []
    for i, d in enumerate(pd.bdate_range("2026-05-01", periods=45)):
        sig = "BUY" if i == 0 else "HOLD"
        rows.append(_batch_row(signal_date=str(d.date()), composite_signal=sig, close=100.0 + i))
    signal_tracker.ingest(rows, tmp_path)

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

    # BUY は BUY許可群 (上昇率 100%) がベースになるため、全勝でもエッジは 0pt (全体ベース 66.7% で水増しされない)
    assert buy_row["base_win_rate"] == 100.0
    assert np.isclose(buy_row["base_avg_pct"], rates[10]["buy"]["avg_pct"])
    assert np.isclose(buy_row["edge_win_rate"], 0.0)

    # SELL は SELL許可群 (上昇率 0% → 反転で下落率 100%) がベースになるため、減価だけの勝ちでエッジが水増しされない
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


def test_summarize_falls_back_to_overall_when_group_base_missing():
    """該当群のベースレートが無い場合は全体ベースへフォールバックする"""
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
    # sell 群が無いので全体ベース (up_rate=100%, avg_pct>0) を反転して使用
    assert r["base_win_rate"] == 100.0 - rates[5]["up_rate"]
    assert np.isclose(r["base_avg_pct"], -rates[5]["avg_pct"])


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
