"""コアの Streamlit 分離と戦略間で共通のシグナル計算を検証する。"""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from compare_phase3_signals import ROOT, synthetic_ohlcv
from test_signal_gates import default_params, run_signals
from backtester import backtest_strategy


def test_core_and_batch_run_with_streamlit_unavailable():
    code = """
import sys
sys.modules["streamlit"] = None

import backtester
import batch_runner
import pandas as pd
from swing import SIGNAL_PARAMS

close = pd.Series(range(100, 160), index=pd.bdate_range("2025-01-01", periods=60))
raw = pd.DataFrame({"close": close, "high": close + 1, "low": close - 1})
result = batch_runner.compute_signals(raw, SIGNAL_PARAMS, "押し目候補")
assert not result.empty
assert result["composite_signal"].eq("HOLD").all()
assert sys.modules["streamlit"] is None
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_strategies_share_start_date_and_keep_optional_nans():
    raw = synthetic_ohlcv()
    raw["optional"] = np.nan
    frames = {strategy: run_signals(raw, default_params(), strategy)
              for strategy in ("トレンドフォロー", "逆張り", "レジーム切替", "押し目候補")}
    for frame in frames.values():
        pd.testing.assert_index_equal(frame.index, raw.index[13:])
        assert frame["optional"].isna().all()
        assert frame["volatility"].first_valid_index() == raw.index[30]

    assert pd.isna(frames["トレンドフォロー"]["recent_high_100"].iloc[0])
    pullback = frames["押し目候補"]
    warmup = pullback.loc[pullback["sma200"].isna()]
    assert not warmup.empty
    assert warmup[["raw_signal", "composite_signal"]].eq("HOLD").all().all()


@pytest.mark.parametrize("ticker_class", ["plain", "inverse_lev"])
def test_regime_selects_standalone_signals(ticker_class):
    raw = synthetic_ohlcv()
    params = default_params(ticker_class=ticker_class)
    trend = run_signals(raw, params, "トレンドフォロー")
    counter = run_signals(raw, params, "逆張り")
    regime = run_signals(raw, params, "レジーム切替")

    signal_columns = ["raw_signal", "composite_signal"]
    for label, expected in (("TREND", trend), ("BREAKOUT", trend), ("COUNTER", counter)):
        dates = regime.index[regime["regime"] == label]
        assert not dates.empty
        pd.testing.assert_frame_equal(regime.loc[dates, signal_columns], expected.loc[dates, signal_columns])
    neutral = regime.loc[regime["regime"] == "NEUTRAL", signal_columns]
    assert not neutral.empty
    assert neutral.eq("HOLD").all().all()
    for source, score_columns in ((trend, ["trend_score", "exit_score"]),
                                  (counter, ["counter_score", "counter_exit_score"])):
        pd.testing.assert_frame_equal(regime[score_columns], source[score_columns])


def test_volatility_adjusted_backtest_waits_for_volatility():
    raw = synthetic_ohlcv()
    frame = run_signals(raw, default_params(), "トレンドフォロー").iloc[:18].copy()
    frame["composite_signal"] = "BUY"
    results = backtest_strategy(None, frame, 10_000, 0, 0, "固定リスク率 (Volatility Adjusted)",
                                {"target_risk": 0.02, "max_position_ratio": 0.9})
    assert [trade["date"] for trade in results["trades"]] == [raw.index[30]]
    assert np.isfinite(results["portfolio_values"]).all()
