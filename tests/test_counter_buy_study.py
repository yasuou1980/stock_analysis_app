"""studies/counter_buy_study.py の純関数 (厳格化条件・クールダウン・ブートストラップ) の回帰テスト"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("counter_buy_study", ROOT / "studies" / "counter_buy_study.py")
cbs = importlib.util.module_from_spec(_spec)
sys.modules["counter_buy_study"] = cbs
_spec.loader.exec_module(cbs)


def test_strict_trend_ok_requires_both_conditions():
    idx = pd.RangeIndex(30)
    ema200 = pd.Series(np.linspace(100, 110, 30), index=idx)          # 一貫して上向き
    close_above = ema200 + 1.0
    close_below = ema200 - 1.0
    assert cbs.strict_trend_ok(close_above, ema200).iloc[25]          # 上 かつ 上向き
    assert not cbs.strict_trend_ok(close_below, ema200).iloc[25]      # 200 日線の下
    falling = pd.Series(np.linspace(110, 100, 30), index=idx)
    assert not cbs.strict_trend_ok(falling + 1.0, falling).iloc[25]   # 上でも 200 日線が下向き
    assert not cbs.strict_trend_ok(close_above, ema200).iloc[:20].any()  # shift(20) が揃うまでは False


def test_strict_is_subset_of_current_condition():
    rng = np.random.default_rng(0)
    close = pd.Series(100 + rng.normal(0, 1, 400).cumsum())
    ema200 = close.ewm(span=200, adjust=False).mean()
    sma_long = close.ewm(span=40, adjust=False).mean()
    current = (close > ema200) | (sma_long > sma_long.shift(10))
    assert (~cbs.strict_trend_ok(close, ema200) | current).all()


def test_onset_mask_matches_swing_onset_bars():
    import swing
    sig = pd.Series(["HOLD", "BUY", "BUY", "HOLD", "BUY", "HOLD", "BUY"], index=pd.bdate_range("2026-01-05", periods=7))
    prices = pd.DataFrame({"close": 1.0}, index=sig.index)
    got = list(np.flatnonzero(cbs.onset_mask(sig == "BUY").to_numpy()))
    assert got == swing.onset_bars(sig, prices) == [1, 4, 6]


def test_apply_cooldown_window_boundary():
    # 10 営業日以内 (差 1〜10) は除外、差 11 は残す
    assert cbs.apply_cooldown([100, 110]) == [100]
    assert cbs.apply_cooldown([100, 111]) == [100, 111]
    assert cbs.apply_cooldown([100, 101, 102]) == [100]


def test_apply_cooldown_ref_and_chain():
    # 既定: 除外された onset も先行として数える (100 → 108 は除外、108 → 116 も除外)
    assert cbs.apply_cooldown([100, 108, 116]) == [100]
    # 連鎖: 残した onset だけを先行として数える (108 は除外だが 116 は 100 から 16 日空くので残る)
    assert cbs.apply_cooldown([100, 108, 116], chain=True) == [100, 116]
    # ref を別集合にできる (B の onset 列に対して A の onset でクールダウンを数える等)
    assert cbs.apply_cooldown([120], ref=[115]) == []
    assert cbs.apply_cooldown([120], ref=[100]) == [120]


def test_boot_ci_covers_mean_and_handles_small_n():
    df = pd.DataFrame({"signal_date": pd.bdate_range("2026-01-05", periods=40), "x": np.r_[np.ones(20) * 2, np.ones(20) * 4]})
    lo, hi = cbs.boot_ci(df, "x")
    assert lo <= df["x"].mean() <= hi
    assert np.isnan(cbs.boot_ci(df.head(2), "x")[0])


def test_boot_diff_ci_sign_and_empty_group():
    dates = pd.bdate_range("2026-01-05", periods=60)
    df = pd.DataFrame({"signal_date": dates, "x": np.r_[np.ones(30) * 5.0, np.ones(30) * -5.0]})
    keep = pd.Series(np.r_[np.ones(30, bool), np.zeros(30, bool)], index=df.index)
    point, lo, hi = cbs.boot_diff_ci(df, keep, "x")
    assert point == 10.0 and lo > 0
    assert all(np.isnan(v) for v in cbs.boot_diff_ci(df, pd.Series(True, index=df.index), "x"))


def test_episodes_groups_nearby_days():
    d = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-08", "2026-02-02", "2026-02-03"])
    assert cbs.episodes(d) == 2
    assert cbs.episodes([]) == 0
