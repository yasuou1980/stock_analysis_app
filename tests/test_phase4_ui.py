"""Phase 4: プリセット/スライダー範囲、キャッシュキー、ユニバース読込のキャッシュ、最適化UIのガード。"""
from datetime import date
from pathlib import Path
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


# ---------------------------------------------------------------------------
# 要件3 (追補): 適用ボタンは最適化ボタンを押していない再実行でも処理される
# ---------------------------------------------------------------------------
INITIAL_PARAMS = {"short_window": 10, "long_window": 40, "adx_threshold": 20}


def optimize_then_apply_app():
    """サイドバーの「最適化を実行」(押した run だけ True) と、毎回の描画で呼ぶ結果表示を模す。"""
    from datetime import date as _date

    import optimizer_ui as _o
    import streamlit as _st

    _st.session_state.setdefault("params", {"short_window": 10, "long_window": 40, "adx_threshold": 20})
    if _st.button("最適化を実行"):
        _o.run_optimization("AAA", _date(2025, 1, 1), _date(2025, 12, 31), "スイングトレード", "トレンドフォロー")
    else:
        _o.render_optimization_result("AAA", "トレンドフォロー")


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    return at.run(timeout=30)


def test_apply_button_works_on_the_rerun_after_optimization():
    best_sharpe = {"short_window": 15, "long_window": 50, "adx_threshold": 24}
    best_ret = {"short_window": 20, "long_window": 65, "adx_threshold": 20}
    with patch.object(optimizer_ui, "load_data", return_value=price_frame(seed=2)), \
         patch.object(optimizer_ui, "_search_best", return_value=(1.2, best_sharpe, 30.0, best_ret)):
        at = AppTest.from_function(optimize_then_apply_app).run(timeout=30)
        assert [b.label for b in at.button] == ["最適化を実行"]  # 実行前は結果も適用ボタンも無い
        at = click(at, "最適化を実行")
        assert not at.exception
        assert at.session_state["params"] == INITIAL_PARAMS

        # 押下の再実行では「最適化を実行」は False。それでも結果と適用ボタンが描画され、押せば反映される
        at = click(at, "この設定を適用 (シャープレシオ)")
        assert not at.exception
        assert at.session_state["params"] == best_sharpe
        at = click(at, "この設定を適用 (リターン)")
        assert at.session_state["params"] == best_ret


def test_stale_result_for_other_ticker_or_strategy_is_not_rendered():
    def app():
        import optimizer_ui as _o
        import streamlit as _st

        _st.session_state["optimization_result"] = {
            "ticker": "AAA", "strategy_type": "トレンドフォロー", "tested": 5, "old_total": 100,
            "best_sharpe": 1.0, "best_p_sharpe": {"x": 1}, "best_ret": 2.0, "best_p_ret": {"x": 2}}
        _o.render_optimization_result("BBB", "トレンドフォロー")
        _o.render_optimization_result("AAA", "逆張り")

    at = AppTest.from_function(app).run(timeout=30)
    assert not at.exception and len(at.button) == 0


def test_apply_button_disabled_on_rerun_when_no_result():
    with patch.object(optimizer_ui, "load_data", return_value=price_frame(seed=2)), \
         patch.object(optimizer_ui, "_search_best", return_value=(-999, None, -999, None)):
        at = AppTest.from_function(optimize_then_apply_app).run(timeout=30)
        at = click(at, "最適化を実行")
        at.run(timeout=30)  # 次の再描画
    apply_buttons = [b for b in at.button if b.label.startswith("この設定を適用")]
    assert len(apply_buttons) == 2 and all(b.disabled for b in apply_buttons)
    assert at.session_state["params"] == INITIAL_PARAMS


def test_full_app_optimize_then_apply_updates_params():
    """app.py 全体: サイドバーの「最適化を実行」→ 結果の適用ボタン → session_state.params に反映。"""
    import data_loader

    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    best = {"short_window": 15, "long_window": 65, "adx_threshold": 24, "rsi_period": 15, "macd_fast": 15,
            "macd_slow": 32, "macd_signal": 7, "score_smooth_period": 3, "ema_slope_period": 5}
    st.cache_data.clear()
    try:
        with patch.object(data_loader, "fetch_ohlcv", lambda *a, **k: price_frame(seed=4, n=760)), \
             patch.object(optimizer_ui, "_search_best", return_value=(1.5, best, 40.0, best)):
            at = AppTest.from_file(app_path, default_timeout=120).run()
            assert not at.exception
            at = click(at, "最適化を実行")
            assert not at.exception
            assert any(b.label.startswith("この設定を適用") for b in at.button)
            at = click(at, "この設定を適用 (シャープレシオ)")
            assert not at.exception
            for key, value in best.items():
                assert at.session_state["params"][key] == value
            # 適用後の通常描画でも、同じ銘柄・戦略なら結果パネルは残る
            assert any(b.label.startswith("この設定を適用") for b in at.button)
    finally:
        st.cache_data.clear()
