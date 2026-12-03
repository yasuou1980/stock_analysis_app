"""Phase 4: プリセット/スライダー範囲、キャッシュキー、ユニバース読込のキャッシュ、最適化UIのガード。"""
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import optimizer_ui
import swing
import swing_ui
from test_signal_gates import default_params, make_ohlcv, run_signals
from ui_components import PARAMS_CONFIG, PRESETS, clamp_to_range
from utils import cache_key, df_hash


def price_frame(seed=0, n=300):
    rng = np.random.default_rng(seed)
    return make_ohlcv(100 * np.cumprod(1 + rng.normal(0.001, 0.02, n)))


# ---------------------------------------------------------------------------
# 要件1: プリセットとスライダー範囲
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("preset", list(PRESETS))
@pytest.mark.parametrize("key", list(PARAMS_CONFIG))
def test_preset_values_fit_slider_range(preset, key):
    label, lo, hi, default = PARAMS_CONFIG[key]
    assert lo <= default <= hi, f"{key} の既定値 {default} が範囲 [{lo}, {hi}] の外"
    if key in PRESETS[preset]:
        assert lo <= PRESETS[preset][key] <= hi, f"{preset}.{key}={PRESETS[preset][key]} が範囲 [{lo}, {hi}] の外"


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_slider_has_a_value_for_each_preset(preset):
    assert set(PARAMS_CONFIG) <= set(PRESETS[preset])


def test_long_window_slider_minimum_is_25():
    assert PARAMS_CONFIG['long_window'][1] == 25


def test_swing_preset_matches_swing_signal_params():
    preset = PRESETS["スイングトレード"]
    for key, value in swing.SIGNAL_PARAMS.items():
        assert preset[key] == value, key
    # SIGNAL_PARAMS に無い値は ADX しきい値 (指標計算側の既定 20) とバックテスト専用の買い増し閾値だけ
    assert set(preset) - set(swing.SIGNAL_PARAMS) == {'adx_threshold', 'pyramid_threshold'}
    assert preset['adx_threshold'] == 20


@pytest.mark.parametrize("strategy", swing.SWING_STRATEGIES)
def test_swing_preset_reproduces_candidate_tab_signals(strategy):
    """スイング候補タブ (SIGNAL_PARAMS) と個別分析タブのスイングプリセットで同じシグナルになる。"""
    raw = price_frame(seed=5, n=500)
    candidate = run_signals(raw, {**swing.SIGNAL_PARAMS, "ticker_class": "plain"}, strategy)
    detail = run_signals(raw, {**PRESETS["スイングトレード"], "ticker_class": "plain"}, strategy)
    pd.testing.assert_frame_equal(candidate, detail)


@pytest.mark.parametrize("preset", list(PRESETS))
@pytest.mark.parametrize("strategy", optimizer_ui.OPTIMIZABLE_STRATEGIES)
def test_optimizer_phase1_candidates_fit_slider_range(preset, strategy):
    base = {**PRESETS[preset], 'ticker_class': 'plain'}
    combos = optimizer_ui._build_combinations(optimizer_ui._phase1_grid(preset, strategy), base, preset, strategy)
    for params in combos:
        for key, (_, lo, hi, _) in PARAMS_CONFIG.items():
            assert lo <= params[key] <= hi, f"{preset}/{strategy}: {key}={params[key]}"


def test_clamp_to_range_keeps_type_and_bounds():
    assert clamp_to_range(60, 25, 200) == 60
    assert clamp_to_range(10, 25, 200) == 25
    assert clamp_to_range(300, 25, 200) == 200
    assert clamp_to_range(2.5, 1.5, 3.0) == 2.5


# ---------------------------------------------------------------------------
# 要件2: キャッシュキー
# ---------------------------------------------------------------------------
def test_df_hash_depends_on_content_not_object_identity():
    a = price_frame(seed=1)
    a["composite_signal"] = np.where(np.arange(len(a)) % 7 == 0, "BUY", "HOLD")  # object 列
    b = a.copy()
    b["composite_signal"] = ["".join(list(s)) for s in a["composite_signal"]]  # 別オブジェクトの同じ文字列
    assert df_hash(a) == df_hash(b)
    assert cache_key(a, {"x": 1}, "s") == cache_key(b, {"x": 1}, "s")


def test_df_hash_changes_with_values_index_columns_and_parts():
    a = price_frame(seed=1)
    base = df_hash(a)
    changed = a.copy()
    changed.iloc[10, 0] += 0.01
    assert df_hash(changed) != base
    assert df_hash(a.rename(columns={"open": "o"})) != base
    assert df_hash(a.set_axis(a.index + pd.Timedelta(days=1))) != base
    assert cache_key(a, {"x": 1}, "s") != cache_key(a, {"x": 2}, "s")


# ---------------------------------------------------------------------------
# 要件2: load_universe のキャッシュ
# ---------------------------------------------------------------------------
CONFIG = {"ticker_classes": {"long_lev": ["BBB"]}, "batch": {"lookback_days": 700}}


@pytest.fixture
def fake_load(monkeypatch):
    st.cache_data.clear()
    calls = []

    def load(ticker, start, end):
        calls.append(ticker)
        if ticker == "BAD":
            return None
        return price_frame(seed=len(ticker) + ord(ticker[0]), n=320)

    monkeypatch.setattr(swing_ui, "load_data", load)
    yield calls
    st.cache_data.clear()


def test_load_universe_is_cached_between_reruns(fake_load):
    first = swing_ui.load_universe(["AAA", "BBB"], CONFIG)
    assert fake_load == ["AAA", "BBB"]
    second = swing_ui.load_universe(["AAA", "BBB"], CONFIG)
    assert fake_load == ["AAA", "BBB"]  # 再描画では再取得も再計算もしない
    prices, frames, failed = second
    assert failed == [] and set(prices) == {"AAA", "BBB"}
    assert set(frames) == {(t, s) for t in ("AAA", "BBB") for s in swing.SWING_STRATEGIES}
    pd.testing.assert_frame_equal(frames[("AAA", "トレンドフォロー")], first[1][("AAA", "トレンドフォロー")])


def test_load_universe_cache_key_follows_tickers_and_classes(fake_load):
    swing_ui.load_universe(["AAA"], CONFIG)
    swing_ui.load_universe(["AAA", "BBB"], CONFIG)
    assert fake_load == ["AAA", "AAA", "BBB"]
    swing_ui.load_universe(["AAA", "BBB"], {**CONFIG, "ticker_classes": {"inverse_lev": ["BBB"]}})
    assert fake_load[3:] == ["AAA", "BBB"]
    # 結果に無関係な設定の変更ではキャッシュが外れない
    swing_ui.load_universe(["AAA", "BBB"], {**CONFIG, "swing": {"account_size": 123}})
    assert fake_load[3:] == ["AAA", "BBB"]


def test_load_universe_does_not_keep_failures_in_cache(fake_load):
    _, _, failed = swing_ui.load_universe(["AAA", "BAD"], CONFIG)
    assert failed == ["BAD"]
    swing_ui.load_universe(["AAA", "BAD"], CONFIG)
    assert fake_load.count("BAD") == 2  # 失敗した銘柄は次の再描画で取り直す


def test_load_universe_has_no_progress_widget(fake_load):
    with patch.object(st, "progress", side_effect=AssertionError("progress は使わない")):
        swing_ui.load_universe(["AAA"], CONFIG)


# ---------------------------------------------------------------------------
# 要件3: 最適化UIのガード
# ---------------------------------------------------------------------------
def run_optimization_app():
    from datetime import date as _date

    import optimizer_ui as _o
    import streamlit as _st

    _st.session_state.setdefault("params", {"short_window": 10, "long_window": 40, "adx_threshold": 20})
    _o.run_optimization("AAA", _date(2025, 1, 1), _date(2025, 12, 31), "スイングトレード", _st.session_state.get("strategy_for_test"))


def run_app(strategy):
    at = AppTest.from_function(run_optimization_app)
    at.session_state["strategy_for_test"] = strategy
    return at.run(timeout=30)


@pytest.mark.parametrize("strategy", ["押し目候補", "レジーム切替"])
def test_unsupported_strategy_returns_early_with_warning(strategy):
    with patch.object(optimizer_ui, "load_data", side_effect=AssertionError("データ取得まで進んではいけない")):
        at = run_app(strategy)
    assert not at.exception
    assert [w.value for w in at.warning] == ["この戦略はパラメータ自動最適化に対応していません。"]
    assert len(at.subheader) == 0


def test_apply_buttons_disabled_and_params_untouched_when_no_result():
    with patch.object(optimizer_ui, "load_data", return_value=price_frame(seed=2)), \
         patch.object(optimizer_ui, "_search_best", return_value=(-999, None, -999, None)):
        at = run_app("トレンドフォロー")
    assert not at.exception
    apply_buttons = [b for b in at.button if b.label.startswith("この設定を適用")]
    assert len(apply_buttons) == 2 and all(b.disabled for b in apply_buttons)
    assert at.session_state["params"] == {"short_window": 10, "long_window": 40, "adx_threshold": 20}


def test_apply_buttons_enabled_when_result_exists():
    best = {"short_window": 15, "long_window": 50, "adx_threshold": 24}
    with patch.object(optimizer_ui, "load_data", return_value=price_frame(seed=2)), \
         patch.object(optimizer_ui, "_search_best", return_value=(1.2, best, 30.0, best)):
        at = run_app("トレンドフォロー")
    assert not at.exception
    apply_buttons = [b for b in at.button if b.label.startswith("この設定を適用")]
    assert len(apply_buttons) == 2 and not any(b.disabled for b in apply_buttons)
