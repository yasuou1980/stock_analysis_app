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


def test_df_hash_distinguishes_timezone_of_the_same_instants():
    """同じ時刻を UTC と NY 時間で表したインデックスは別のキーになる (行ハッシュは UTC の時刻しか見ない)"""
    utc = price_frame(seed=1).set_axis(pd.date_range("2026-01-02 21:00", periods=300, freq="D", tz="UTC"))
    ny = utc.set_axis(utc.index.tz_convert("America/New_York"))
    assert (utc.index == ny.index).all()  # 時刻としては同一
    assert df_hash(utc) != df_hash(ny)
    assert cache_key(utc, "p") != cache_key(ny, "p")
    # 同じ表現どうしは一致し、tz なし (naive) とも区別される
    assert df_hash(utc) == df_hash(utc.copy())
    assert df_hash(utc) != df_hash(utc.set_axis(utc.index.tz_localize(None)))


def test_df_hash_distinguishes_index_and_column_dtypes():
    base = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2026-01-01", periods=3))
    as_int = base.astype({"a": "int64"})
    assert df_hash(base) != df_hash(as_int)  # 値が同じでも列の dtype が違う
    as_int32 = as_int.astype({"a": "int32"})
    assert df_hash(as_int) != df_hash(as_int32)
    unit = base.set_axis(base.index.as_unit("s"))
    assert df_hash(base) != df_hash(unit)  # インデックスの dtype (datetime64[ns] / [s])


def test_df_hash_supports_multiindex():
    idx = pd.MultiIndex.from_product([["A", "B"], pd.date_range("2026-01-01", periods=3)])
    df = pd.DataFrame({"x": np.arange(6.0)}, index=idx)
    assert df_hash(df) == df_hash(df.copy())


# ---------------------------------------------------------------------------
# 要件2: load_universe のキャッシュ
# ---------------------------------------------------------------------------
CONFIG = {"ticker_classes": {"long_lev": ["BBB"]}, "batch": {"lookback_days": 700}}


@pytest.fixture
def fake_load(monkeypatch):
    st.cache_data.clear()
    calls = []

    def load(ticker, start, end, finalized_through=None):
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


def test_load_universe_cache_does_not_cross_1615_et(fake_load, monkeypatch):
    """16:14 ET の取得結果を、16:16 ET の再描画で使い回さない。確定対象日は全銘柄に同じものを渡す"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    clock = {"now": datetime(2026, 12, 2, 16, 14, tzinfo=et)}
    monkeypatch.setattr(swing_ui, "us_eastern_now", lambda: clock["now"])
    seen = []

    def load(ticker, start, end, finalized_through=None):
        seen.append((ticker, finalized_through))
        return price_frame(seed=3, n=320)

    monkeypatch.setattr(swing_ui, "load_data", load)

    swing_ui.load_universe(["AAA", "BBB"], CONFIG)
    swing_ui.load_universe(["AAA", "BBB"], CONFIG)
    assert seen == [("AAA", "2026-12-01"), ("BBB", "2026-12-01")]  # 16:15 前は前日まで・再描画はキャッシュ

    clock["now"] = datetime(2026, 12, 2, 16, 16, tzinfo=et)
    swing_ui.load_universe(["AAA", "BBB"], CONFIG)
    assert seen[2:] == [("AAA", "2026-12-02"), ("BBB", "2026-12-02")]  # 16:15 をまたいだら取り直す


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
        _o.render_optimization_result("AAA", "トレンドフォロー", _date(2025, 1, 1), _date(2025, 12, 31), "スイングトレード")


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


# ---------------------------------------------------------------------------
# 取引ゼロの最適化結果は最良候補にしない
# ---------------------------------------------------------------------------
class FakeProgress:
    def progress(self, _value):
        pass


def downtrend_frame(n=300):
    """下げ続ける相場: BUY が一度も出ず、取引ゼロ・リターン 0・シャープ 0 になる"""
    return make_ohlcv(100 * 0.995 ** np.arange(n))


def test_evaluate_performance_reports_trade_count():
    params = {**PRESETS["スイングトレード"], "ticker_class": "plain"}
    quiet = optimizer_ui.evaluate_performance(params, downtrend_frame(), "トレンドフォロー")
    assert quiet["trade_count"] == 0 and quiet["total_return"] == 0
    active = optimizer_ui.evaluate_performance(params, price_frame(seed=3, n=400), "トレンドフォロー")
    assert active["trade_count"] > 0


def test_search_best_ignores_zero_trade_combinations():
    results = {
        "idle": {"sharpe_ratio": 0.0, "total_return": 0.0, "trade_count": 0},
        "bad": {"sharpe_ratio": -0.5, "total_return": -8.0, "trade_count": 4},
        "ghost": {"sharpe_ratio": 9.9, "total_return": 99.0, "trade_count": 0},
    }
    combos = [{"name": n} for n in results]
    with patch.object(optimizer_ui, "evaluate_performance", lambda p, *_: results[p["name"]]):
        sharpe, p_sharpe, ret, p_ret = optimizer_ui._search_best(combos, None, "トレンドフォロー", FakeProgress())
    # 取引ゼロの "idle" (シャープ 0 > -0.5) や "ghost" ではなく、実際に取引した組み合わせが最良になる
    assert p_sharpe == {"name": "bad"} and sharpe == -0.5
    assert p_ret == {"name": "bad"} and ret == -8.0


def test_search_best_returns_none_when_every_combination_has_no_trades():
    combos = [{"name": "a"}, {"name": "b"}]
    idle = {"sharpe_ratio": 0.0, "total_return": 0.0, "trade_count": 0}
    with patch.object(optimizer_ui, "evaluate_performance", lambda *_: idle):
        assert optimizer_ui._search_best(combos, None, "トレンドフォロー", FakeProgress()) == (-999, None, -999, None)


def test_auto_optimize_silent_ignores_zero_trade_combinations():
    optimizer_ui.auto_optimize_silent.clear()
    idle = {"sharpe_ratio": 0.0, "total_return": 0.0, "trade_count": 0}
    with patch.object(optimizer_ui, "load_data", return_value=price_frame(seed=2)), \
         patch.object(optimizer_ui, "evaluate_performance", lambda *_: idle):
        assert optimizer_ui.auto_optimize_silent("ZZZ", "2025-01-01", "2025-12-31", "スイングトレード",
                                                 "トレンドフォロー", {"short_window": 10}) is None
    optimizer_ui.auto_optimize_silent.clear()


def full_params_optimize_app():
    """評価まで本物を通すため、指標計算に必要な全パラメータ (プリセット) を持つ session_state で最適化する"""
    from datetime import date as _date

    import optimizer_ui as _o
    import streamlit as _st
    from ui_components import PRESETS as _PRESETS

    _st.session_state.setdefault("params", {**_PRESETS["スイングトレード"]})
    if _st.button("最適化を実行"):
        _o.run_optimization("AAA", _date(2025, 1, 1), _date(2025, 12, 31), "スイングトレード", "トレンドフォロー")
    else:
        _o.render_optimization_result("AAA", "トレンドフォロー", _date(2025, 1, 1), _date(2025, 12, 31), "スイングトレード")


def test_apply_buttons_disabled_when_no_combination_trades():
    """評価まで本物を通し、全組み合わせが取引ゼロなら結果なし (適用ボタン無効・params 不変・Phase 2 は実行しない)"""
    with patch.object(optimizer_ui, "load_data", return_value=downtrend_frame()):
        at = AppTest.from_function(full_params_optimize_app).run(timeout=60)
        initial = dict(at.session_state["params"])
        at = click(at, "最適化を実行")
        assert not at.exception
        assert not any(m.value.startswith("##### Phase 2") for m in at.markdown)
        at.run(timeout=60)  # 次の再描画でも同じ
    apply_buttons = [b for b in at.button if b.label.startswith("この設定を適用")]
    assert len(apply_buttons) == 2 and all(b.disabled for b in apply_buttons)
    assert at.session_state["params"] == initial


# ---------------------------------------------------------------------------
# 探索グリッドはスライダー範囲内 / 結果は銘柄・戦略・期間・プリセットにひも付く
# ---------------------------------------------------------------------------
def in_slider_range(params):
    return all(lo <= params[key] <= hi for key, (_, lo, hi, _) in PARAMS_CONFIG.items() if key in params)


def test_long_term_best_at_grid_edge_is_not_rounded_by_the_slider():
    """短期 50・長期 200 が最良のとき、Phase 2 が短期 55・長期 225 を試し、適用時に 50・200 に丸められていた"""
    best = {"short_window": 50, "long_window": 200, "adx_threshold": 28}
    grid = optimizer_ui._phase2_grid(best, "長期投資", "トレンドフォロー")
    assert max(grid["short_window"]) <= PARAMS_CONFIG["short_window"][2]
    assert max(grid["long_window"]) <= PARAMS_CONFIG["long_window"][2]
    base = {**PRESETS["長期投資"], "ticker_class": "plain"}
    for params in optimizer_ui._build_combinations(grid, base, "長期投資", "トレンドフォロー"):
        assert (params["short_window"], params["long_window"]) not in {(55, 225), (55, 200), (50, 225)}
        assert in_slider_range(params)


@pytest.mark.parametrize("preset", list(PRESETS))
@pytest.mark.parametrize("strategy", optimizer_ui.OPTIMIZABLE_STRATEGIES)
def test_phase2_candidates_fit_slider_range_for_every_phase1_best(preset, strategy):
    base = {**PRESETS[preset], "ticker_class": "plain"}
    phase1 = optimizer_ui._build_combinations(optimizer_ui._phase1_grid(preset, strategy), base, preset, strategy)
    for best in phase1:
        grid = optimizer_ui._phase2_grid(best, preset, strategy)
        for params in optimizer_ui._build_combinations(grid, base, preset, strategy):
            assert in_slider_range(params), f"{preset}/{strategy}: best={best} -> {params}"


@pytest.mark.parametrize("strategy", optimizer_ui.OPTIMIZABLE_STRATEGIES)
def test_phase2_grid_is_clamped_even_when_the_best_sits_on_a_slider_edge(strategy):
    edge = ({"short_window": 50, "long_window": 200, "adx_threshold": 35} if strategy == "トレンドフォロー"
            else {"rsi_upper": 80, "rsi_lower": 20, "bb_std": 3.0})
    grid = optimizer_ui._phase2_grid(edge, "長期投資", strategy)
    for key, values in grid.items():
        _, lo, hi, _ = PARAMS_CONFIG[key]
        assert all(lo <= v <= hi for v in values), (key, values)


def test_run_optimization_only_tries_slider_representable_values():
    seen = []

    def spy(combos, raw, strategy, progress, offset=0, total=None):
        seen.append(list(combos))
        # Phase 1 の最良は端 (短期 50・長期 200) にする
        edge = max(combos, key=lambda p: (p["short_window"], p["long_window"])) if len(seen) == 1 else None
        return (1.0, edge, 10.0, edge) if edge else (-999, None, -999, None)

    def app():
        from datetime import date as _date

        import optimizer_ui as _o
        import streamlit as _st
        from ui_components import PRESETS as _PRESETS

        _st.session_state.setdefault("params", {**_PRESETS["長期投資"]})
        _o.run_optimization("AAA", _date(2025, 1, 1), _date(2025, 12, 31), "長期投資", "トレンドフォロー")

    with patch.object(optimizer_ui, "load_data", return_value=price_frame(seed=2)), \
         patch.object(optimizer_ui, "_search_best", spy):
        at = AppTest.from_function(app).run(timeout=30)
    assert not at.exception
    assert len(seen) == 2 and seen[1]
    assert all(in_slider_range(p) for combos in seen for p in combos)


def result_app(saved_context, shown_context):
    """保存された結果 (saved_context の条件のもの) を、shown_context の画面で表示する"""
    def app():
        from datetime import date as _date

        import optimizer_ui as _o
        import streamlit as _st

        saved, shown = _st.session_state["saved_context"], _st.session_state["shown_context"]
        best = {"short_window": 15, "long_window": 50, "adx_threshold": 24}
        _st.session_state["optimization_result"] = {
            **_o._context(*saved), "tested": 5, "old_total": 100,
            "best_sharpe": 1.0, "best_p_sharpe": best, "best_ret": 2.0, "best_p_ret": best}
        _st.session_state["params"] = {"short_window": 10}
        _o.render_optimization_result(*shown)
        _st.session_state["matches"] = _o.get_matching_result(*shown) is not None

    at = AppTest.from_function(app)
    at.session_state["saved_context"] = saved_context
    at.session_state["shown_context"] = shown_context
    return at.run(timeout=30)


from datetime import date as _d  # noqa: E402

SAVED = ("AAA", "トレンドフォロー", _d(2025, 1, 1), _d(2025, 12, 31), "スイングトレード")


def test_saved_result_is_shown_only_for_the_same_ticker_strategy_period_and_preset():
    at = result_app(SAVED, SAVED)
    assert len(at.button) == 2 and at.session_state["matches"] is True


@pytest.mark.parametrize("changed", [
    ("BBB", "トレンドフォロー", _d(2025, 1, 1), _d(2025, 12, 31), "スイングトレード"),   # 銘柄
    ("AAA", "逆張り", _d(2025, 1, 1), _d(2025, 12, 31), "スイングトレード"),             # 戦略
    ("AAA", "トレンドフォロー", _d(2024, 1, 1), _d(2025, 12, 31), "スイングトレード"),   # 開始日
    ("AAA", "トレンドフォロー", _d(2025, 1, 1), _d(2025, 12, 30), "スイングトレード"),   # 終了日
    ("AAA", "トレンドフォロー", _d(2025, 1, 1), _d(2025, 12, 31), "長期投資"),            # プリセット
], ids=["ticker", "strategy", "start", "end", "preset"])
def test_saved_result_is_hidden_and_not_applicable_when_context_changes(changed):
    at = result_app(SAVED, changed)
    assert not at.exception
    assert len(at.button) == 0 and at.session_state["matches"] is False
    assert at.session_state["params"] == {"short_window": 10}


def test_full_app_stale_result_disappears_when_preset_changes():
    """app.py 全体: 最適化したあとプリセットを変えると、前回の結果パネルも適用ボタンも出ない"""
    import data_loader

    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    best = {"short_window": 15, "long_window": 65, "adx_threshold": 24}
    st.cache_data.clear()
    try:
        with patch.object(data_loader, "fetch_ohlcv", lambda *a, **k: price_frame(seed=4, n=760)), \
             patch.object(optimizer_ui, "_search_best", return_value=(1.5, best, 40.0, best)), \
             patch.object(optimizer_ui, "auto_optimize_silent", return_value=None):
            at = AppTest.from_file(app_path, default_timeout=120).run()
            at = click(at, "最適化を実行")
            assert any(b.label.startswith("この設定を適用") for b in at.button)
            next(sb for sb in at.sidebar.selectbox if sb.label == "設定プリセット").select("長期投資")
            at = at.run()
            assert not at.exception
            assert not any(b.label.startswith("この設定を適用") for b in at.button)
    finally:
        st.cache_data.clear()


# ---------------------------------------------------------------------------
# スイングトレードのプリセットは自動最適化で上書きしない
# ---------------------------------------------------------------------------
def test_swing_preset_params_match_candidate_tab_and_are_not_auto_optimized():
    import data_loader

    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    optimized = {**PRESETS["スイングトレード"], "short_window": 17, "long_window": 61}
    raw = price_frame(seed=4, n=760)
    st.cache_data.clear()
    try:
        with patch.object(data_loader, "fetch_ohlcv", lambda *a, **k: raw), \
             patch.object(optimizer_ui, "auto_optimize_silent", return_value=optimized) as auto_opt:
            at = AppTest.from_file(app_path, default_timeout=120).run()
            assert not at.exception
            assert at.session_state["preset_choice"] == "スイングトレード"
            auto_opt.assert_not_called()  # 初回描画でも、再描画でも自動最適化しない
            at = at.run()
            auto_opt.assert_not_called()
            params = at.session_state["params"]
    finally:
        st.cache_data.clear()

    # 個別分析 (params) と候補一覧 (swing.SIGNAL_PARAMS) が同じシグナルパラメータ・同じシグナル
    for key, value in swing.SIGNAL_PARAMS.items():
        assert params[key] == value, key
    for strategy in swing.SWING_STRATEGIES:
        candidate = run_signals(raw, {**swing.SIGNAL_PARAMS, "ticker_class": "plain"}, strategy)
        detail = run_signals(raw, {**params, "ticker_class": "plain"}, strategy)
        pd.testing.assert_frame_equal(candidate, detail)


def test_other_presets_still_auto_optimize():
    import data_loader

    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    optimized = {**PRESETS["長期投資"], "short_window": 45}
    st.cache_data.clear()
    try:
        with patch.object(data_loader, "fetch_ohlcv", lambda *a, **k: price_frame(seed=4, n=760)), \
             patch.object(optimizer_ui, "auto_optimize_silent", return_value=optimized) as auto_opt:
            at = AppTest.from_file(app_path, default_timeout=120).run()
            auto_opt.assert_not_called()
            next(sb for sb in at.sidebar.selectbox if sb.label == "設定プリセット").select("長期投資")
            at = at.run()
            assert not at.exception
            auto_opt.assert_called_once()
            assert auto_opt.call_args.args[3] == "長期投資"
            assert at.session_state["params"]["short_window"] == 45
    finally:
        st.cache_data.clear()


def test_full_app_unsupported_strategy_keeps_detail_view():
    """app.py 全体: 未対応戦略で「最適化を実行」を押しても、警告だけ出して分析画面は消えない"""
    import data_loader

    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    st.cache_data.clear()
    try:
        with patch.object(data_loader, "fetch_ohlcv", lambda *a, **k: price_frame(seed=4, n=760)):
            at = AppTest.from_file(app_path, default_timeout=120).run()
            assert not at.exception
            at = next(s for s in at.selectbox if s.label == "戦略タイプ").set_value("押し目候補").run()
            assert not at.exception
            at = click(at, "最適化を実行")
            assert not at.exception
            assert "この戦略はパラメータ自動最適化に対応していません。" in [w.value for w in at.warning]
            assert any("プロフェッショナル株式戦略分析" in t.value for t in at.title)
    finally:
        st.cache_data.clear()
