"""studies/g7_regime_study.py の単体テスト。

- 市場レジーム判定に未来参照がないこと (causality)
- SMA50 / SMA200 / AND / OR / LAG1 の境界条件
- 日付クラスタ単位ブートストラップの挙動と再現性
- Phase 1 のクラス別ベースレート (signal_tracker.compute_base_rates) との整合
- Yahoo 取得失敗時に捏造・フォールバックせず DataFetchError で停止すること
"""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import data_loader
from studies import g7_regime_study as mod


def _make_series(values, start="2024-01-01"):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


def test_compute_market_regime_no_lookahead():
    """時刻 t より先の価格を極端に変えても、t までのレジーム判定は一切変わらないこと。"""
    n = 120
    spy = _make_series(np.linspace(100.0, 120.0, n))
    qqq = _make_series(np.linspace(200.0, 180.0, n))
    base = mod.compute_market_regime(spy, qqq, sma_window=50, long_window=80)

    cutoff = 85
    spy_mut = spy.copy()
    qqq_mut = qqq.copy()
    spy_mut.iloc[cutoff:] = 1.0
    qqq_mut.iloc[cutoff:] = 10000.0
    mutated = mod.compute_market_regime(spy_mut, qqq_mut, sma_window=50, long_window=80)

    cols = ["spy_sma50", "qqq_sma50", "bear_or", "bear_and", "bear_or_lag1", "bear_200_or"]
    pd.testing.assert_frame_equal(base.iloc[:cutoff][cols], mutated.iloc[:cutoff][cols])


def test_compute_market_regime_boundaries_and_lag():
    """先頭 sma_window-1 日は NA、OR/AND/LAG1 が正しく計算されること。"""
    # 前半 50 日は 100 一定 → 50日目は SMA50=100、51日目から SPY 下落・QQQ 横ばい、52日目から両方下落
    spy_vals = [100.0] * 50 + [90.0, 85.0, 120.0]
    qqq_vals = [200.0] * 50 + [200.0, 180.0, 250.0]
    reg = mod.compute_market_regime(_make_series(spy_vals), _make_series(qqq_vals), sma_window=50, long_window=60)

    assert reg["bear_or"].iloc[:49].isna().all()
    # 50日目 (idx=49): close == sma50 → False
    assert reg["bear_or"].iloc[49] is np.bool_(False) or reg["bear_or"].iloc[49] == False  # noqa: E712
    # 51日目 (idx=50): SPY < SMA50, QQQ == SMA50 → bear_or=True, bear_and=False
    assert bool(reg["bear_or"].iloc[50]) is True
    assert bool(reg["bear_and"].iloc[50]) is False
    # 52日目 (idx=51): 両方 < SMA50 → bear_or=True, bear_and=True, lag1=True (idx=50のbear_or)
    assert bool(reg["bear_or"].iloc[51]) is True
    assert bool(reg["bear_and"].iloc[51]) is True
    assert bool(reg["bear_or_lag1"].iloc[51]) is True
    # 53日目 (idx=52): 両方急騰 → bear_or=False, lag1=True
    assert bool(reg["bear_or"].iloc[52]) is False
    assert bool(reg["bear_or_lag1"].iloc[52]) is True


def test_bootstrap_day_ci_clustered_and_reproducible():
    """同日複数銘柄がクラスタとして再標本化され、再現性があること。"""
    df = pd.DataFrame({
        "signal_date": pd.to_datetime([
            "2025-01-02", "2025-01-02", "2025-01-02",  # 日1: 3件すべて勝ち (+10%)
            "2025-01-03",                              # 日2: 1件負け (-10%)
            "2025-01-06", "2025-01-06",                # 日3: 2件勝ち (+5%)
        ]),
        "fwd_10d": [0.10, 0.10, 0.10, -0.10, 0.05, 0.05],
    })
    lo1, hi1 = mod.bootstrap_day_ci(df, "fwd_10d", base_value=50.0, is_win=True, reps=1000, seed=7)
    lo2, hi2 = mod.bootstrap_day_ci(df, "fwd_10d", base_value=50.0, is_win=True, reps=1000, seed=7)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 <= hi1

    # 空・単一日エッジケース
    assert all(np.isnan(x) for x in mod.bootstrap_day_ci(df.iloc[:0], "fwd_10d", 50.0, is_win=True))
    one_day = df[df["signal_date"] == "2025-01-02"]
    lo_one, hi_one = mod.bootstrap_day_ci(one_day, "fwd_10d", base_value=40.0, is_win=True)
    assert lo_one == pytest.approx(60.0)
    assert hi_one == pytest.approx(60.0)


def test_compute_class_and_regime_base_rates_uses_phase1_class_separation():
    """plain と inverse_lev が分離され、SELL ベース符号が正しく反転されること。"""
    dates = pd.bdate_range("2025-01-01", periods=20)
    rows = []
    for i, d in enumerate(dates):
        # plain 銘柄 AAPL: 毎日 +1% 上昇 (5d 上昇率 100% → SELL ベース下落率 0%)
        rows.append({
            "signal_date": d.strftime("%Y-%m-%d"), "ticker": "AAPL",
            "strategy": "トレンドフォロー", "signal": "HOLD", "raw_signal": "HOLD",
            "close": 100.0 * (1.01 ** i), "ticker_class": "plain",
        })
        # inverse_lev 銘柄 SOXS: 毎日 -1% 下落 (5d 上昇率 0% → SELL ベース下落率 100%)
        rows.append({
            "signal_date": d.strftime("%Y-%m-%d"), "ticker": "SOXS",
            "strategy": "トレンドフォロー", "signal": "HOLD", "raw_signal": "HOLD",
            "close": 100.0 * (0.99 ** i), "ticker_class": "inverse_lev",
        })
    hist = pd.DataFrame(rows)
    regime = pd.DataFrame({
        "bear_or": pd.Series([i % 2 == 0 for i in range(len(dates))], index=dates, dtype="boolean"),
        "bear_and": pd.Series([i % 2 == 0 for i in range(len(dates))], index=dates, dtype="boolean"),
        "bear_or_lag1": pd.Series([i % 2 == 1 for i in range(len(dates))], index=dates, dtype="boolean"),
        "bear_200_or": pd.Series([i % 2 == 0 for i in range(len(dates))], index=dates, dtype="boolean"),
    })
    res = mod.compute_class_and_regime_base_rates(hist, regime, horizons=(5,))
    h5 = res["horizons"][5]
    assert h5["plain"]["down_rate"] == pytest.approx(0.0)
    assert h5["plain"]["avg_short_pct"] < 0.0
    assert h5["sell_inv"]["down_rate"] == pytest.approx(100.0)
    assert h5["sell_inv"]["avg_short_pct"] > 0.0
    assert h5["overall"]["down_rate"] == pytest.approx(50.0)


def test_fetch_benchmark_closes_propagates_failure_without_fabrication():
    """Yahoo 取得失敗時に DataFetchError がそのまま送出されること。"""
    with patch.object(data_loader, "fetch_ohlcv", side_effect=data_loader.DataFetchError("network down")):
        with pytest.raises(data_loader.DataFetchError, match="network down"):
            mod.fetch_benchmark_closes("2022-01-01", "2026-12-03")
