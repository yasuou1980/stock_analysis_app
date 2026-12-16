import streamlit as st
import pandas as pd
from data_loader import load_data
from backtester import calculate_performance_metrics, resolve_ticker_class
from ui_components import PARAMS_CONFIG, cached_backtest, calculate_ui_signals, clamp_to_range
from utils import cache_key, load_config
from datetime import datetime, timedelta
import itertools


def evaluate_performance(params, raw_data, strategy_type):
    initial_capital = 10000
    commission_rate = 0.001
    slippage = 0.0005
    position_sizing_strategy = "固定リスク率 (Volatility Adjusted)"
    ps_params = {'target_risk': 0.02, 'max_position_ratio': 0.9}

    data_hash = cache_key(raw_data, params, strategy_type)
    data = calculate_ui_signals(data_hash, raw_data, params, strategy_type)
    if data.empty: return None

    pyramid_thr = float(params.get('pyramid_threshold', 0.10))
    results_hash = cache_key(data, initial_capital, commission_rate, slippage, position_sizing_strategy, ps_params, strategy_type, pyramid_thr)
    results = cached_backtest(results_hash, data, initial_capital, commission_rate, slippage, position_sizing_strategy, ps_params, strategy_type, pyramid_thr)
    metrics = calculate_performance_metrics(results['portfolio_values'], results['dates'])
    if not metrics:
        return metrics

    # 取引が 1 件も無い組み合わせは、リターン 0・シャープ 0 が「無難な最良」に見えてしまうため、
    # 取引件数を結果に含めて呼び出し側で除外できるようにする
    return {**metrics, 'trade_count': len(results.get('trades') or [])}


def _is_valid_result(metrics):
    """最良候補にしてよい評価結果か (指標が計算でき、かつ取引が 1 件以上ある)。"""
    return bool(metrics) and metrics.get('trade_count', 0) > 0


def _derive_trend_params(short_window, long_window, adx_threshold, preset_choice):
    """主要3パラメータから関連パラメータを自動導出する。

    トレンドフォローの9パラメータのうち、独立に意味があるのは
    short_window, long_window, adx_threshold の3つ。
    残りの6パラメータ（rsi_period, macd_fast/slow/signal, score_smooth_period,
    ema_slope_period）はこれらから導出できる相関の高いパラメータであるため、
    個別に探索するのは無駄な組み合わせ爆発を招く。
    """
    if preset_choice == "スイングトレード":
        return {
            'short_window': short_window,
            'long_window': long_window,
            'rsi_period': short_window,
            'macd_fast': short_window,
            'macd_slow': max(long_window // 2, short_window + 5),
            'macd_signal': max(short_window // 2, 5),
            'adx_threshold': adx_threshold,
            'score_smooth_period': 3,
            'ema_slope_period': 5,
        }
    else:  # 長期投資
        return {
            'short_window': short_window,
            'long_window': long_window,
            'rsi_period': max(short_window // 2, 14),
            'macd_fast': max(short_window // 2, 15),
            'macd_slow': max(long_window // 3, 30),
            'macd_signal': max(short_window // 4, 10),
            'adx_threshold': adx_threshold,
            'score_smooth_period': 5,
            'ema_slope_period': 8,
        }


def _clamp_grid(grid):
    """探索グリッドをスライダー範囲 (PARAMS_CONFIG) の内側に収める (重複は除く)。

    範囲外の値で最良になっても、適用時にスライダーが丸めて別の設定になってしまうため、
    探索の段階で範囲内の値だけを試す。
    """
    clamped = {}
    for key, values in grid.items():
        if key in PARAMS_CONFIG:
            _, lo, hi, _ = PARAMS_CONFIG[key]
            values = [clamp_to_range(v, lo, hi) for v in values]
        clamped[key] = sorted(set(values))
    return clamped


def _phase1_grid(preset_choice, strategy_type):
    """Phase 1 の粗い探索グリッドを返す。高速化のため要素数を絞っている。"""
    if strategy_type == "トレンドフォロー":
        if preset_choice == "スイングトレード":
            return {
                'short_window': [10, 15, 20],   # 3
                'long_window': [40, 50, 65],     # 3 (プリセット 40 = swing.SIGNAL_PARAMS を下限に配置)
                'adx_threshold': [20, 24],       # 2 (プリセット 20 を下限に合わせる)
            }  # = 18 通り
        else:  # 長期投資
            return {
                'short_window': [30, 40, 50],    # 3 (プリセット 40 を中央に配置)
                'long_window': [150, 200],       # 2
                'adx_threshold': [22, 28],       # 2 (プリセット 22 を下限に合わせる)
            }  # = 12 通り
    else:  # 逆張り
        return {
            'rsi_upper': [70, 75],   # 2
            'rsi_lower': [25, 30],   # 2
            'bb_std': [2.0, 2.5],    # 2
        }  # = 8 通り


def _build_combinations(param_grid, base_params, preset_choice=None, strategy_type=None):
    """パラメータグリッドから全組み合わせを生成する (値はスライダー範囲内に収める)。"""
    param_grid = _clamp_grid(param_grid)
    keys, values = zip(*param_grid.items())
    combinations = []
    for v in itertools.product(*values):
        p_comb = dict(zip(keys, v))
        temp_params = base_params.copy()

        if strategy_type == "トレンドフォロー":
            derived = _derive_trend_params(
                p_comb['short_window'], p_comb['long_window'],
                p_comb['adx_threshold'], preset_choice
            )
            temp_params.update(derived)
        else:
            temp_params.update(p_comb)

        # 導出パラメータも含め、スライダーで表現できる範囲に収める
        for key, (_, lo, hi, _) in PARAMS_CONFIG.items():
            if key in temp_params:
                temp_params[key] = clamp_to_range(temp_params[key], lo, hi)
        combinations.append(temp_params)
    return combinations


def _phase2_grid(phase1_best, preset_choice, strategy_type):
    """Phase 1 の最良パラメータ付近の精密探索グリッド (スライダー範囲内)。"""
    if strategy_type == "トレンドフォロー":
        sw = phase1_best['short_window']
        lw = phase1_best['long_window']
        adx = phase1_best['adx_threshold']
        if preset_choice == "スイングトレード":
            step_sw, step_lw, step_adx = 3, 7, 3
            min_sw, min_lw = 5, 25
        else:
            step_sw, step_lw, step_adx = 5, 25, 3
            min_sw, min_lw = 30, 100

        grid = {
            'short_window': [max(min_sw, sw - step_sw), sw + step_sw],
            'long_window': [max(min_lw, lw - step_lw), lw + step_lw],
            'adx_threshold': [adx - step_adx, adx + step_adx],
        }
    else:  # 逆張り
        ru = phase1_best.get('rsi_upper', 70)
        rl = phase1_best.get('rsi_lower', 30)
        bs = phase1_best.get('bb_std', 2.0)

        grid = {
            'rsi_upper': [ru - 3, ru + 3],
            'rsi_lower': [rl - 3, rl + 3],
            'bb_std': [round(bs - 0.25, 2), round(bs + 0.25, 2)],
        }
    return _clamp_grid(grid)


def _search_best(combinations, raw_data, strategy_type, progress_bar, offset=0, total=None):
    """組み合わせリストを評価して最良のシャープレシオ/リターンを返す。"""
    if total is None:
        total = len(combinations)

    best_sharpe = -999
    best_params_sharpe = None
    best_return = -999
    best_params_return = None

    for i, params in enumerate(combinations):
        metrics = evaluate_performance(params, raw_data, strategy_type)
        progress_bar.progress((offset + i + 1) / total)
        if _is_valid_result(metrics):
            sharpe = metrics.get('sharpe_ratio', 0)
            ret = metrics.get('total_return', 0)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params_sharpe = params.copy()
            if ret > best_return:
                best_return = ret
                best_params_return = params.copy()

    return best_sharpe, best_params_sharpe, best_return, best_params_return


@st.cache_data(show_spinner=False, ttl=3600)
def auto_optimize_silent(ticker, start_date_iso, end_date_iso, preset_choice, strategy_type, base_params):
    """UI なしで Phase 1 のみを実行して最良パラメータ (sharpe) を返す。

    戦略銘柄選択時の自動最適化用。キャッシュが効くため、同一条件での再実行は即時。
    対応戦略: トレンドフォロー / 逆張り（レジーム切替は None を返す）。
    """
    if strategy_type not in ("トレンドフォロー", "逆張り"):
        return None

    raw_data = load_data(ticker, start_date_iso, end_date_iso)
    if raw_data is None:
        return None

    grid = _phase1_grid(preset_choice, strategy_type)
    base = {**dict(base_params), 'ticker_class': resolve_ticker_class(ticker, load_config())}
    combos = _build_combinations(grid, base, preset_choice, strategy_type)

    best_sharpe = -999
    best_params = None
    for p in combos:
        metrics = evaluate_performance(p, raw_data, strategy_type)
        if _is_valid_result(metrics):
            sharpe = metrics.get('sharpe_ratio', -999)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = p.copy()

    return best_params


OPTIMIZABLE_STRATEGIES = ("トレンドフォロー", "逆張り")


def run_optimization(ticker, start_date, end_date, preset_choice, strategy_type):
    """最適化を実行して結果を表示する。未対応戦略なら警告だけ出して False を返す
    (呼び出し側はそのまま通常の分析画面を描画してよい)。それ以外は None
    (取得失敗を含む。呼び出し側は `is not False` で判定して st.stop() する)。"""
    if strategy_type not in OPTIMIZABLE_STRATEGIES:
        st.warning("この戦略はパラメータ自動最適化に対応していません。")
        return False

    st.subheader(f"⚙️ {strategy_type}戦略の2段階最適化を実行中...")

    raw_data = load_data(ticker, start_date.isoformat(), end_date.isoformat())
    if raw_data is None:
        st.error("データが取得できませんでした。最適化を中止します。")
        return

    base_params = st.session_state.get('params', {}).copy()
    base_params['ticker_class'] = resolve_ticker_class(ticker, load_config())

    # ========================================
    # Phase 1: 主要パラメータの粗い探索
    # ========================================
    phase1_grid = _phase1_grid(preset_choice, strategy_type)

    phase1_combos = _build_combinations(phase1_grid, base_params, preset_choice, strategy_type)
    phase2_est = 8  # Phase 2 は最大 2^3 = 8
    total_est = len(phase1_combos) + phase2_est

    # 旧方式との比較表示
    old_total = 19683 if strategy_type == "トレンドフォロー" else 864
    reduction_pct = f"{100 * (1 - total_est / old_total):.1f}"  # 26/19683 を「100%削減」と丸めない

    st.write(f"**Phase 1**: {len(phase1_combos)}通りの粗い探索 → **Phase 2**: 最良付近の精密探索（最大{phase2_est}通り）")
    st.write(f"合計: 約**{total_est}通り**（従来{old_total:,}通りから **{reduction_pct}%削減**）")

    progress_bar = st.progress(0)
    st.markdown("##### Phase 1: 主要パラメータの粗い探索")

    best_sharpe, best_p_sharpe, best_ret, best_p_ret = _search_best(
        phase1_combos, raw_data, strategy_type, progress_bar, 0, total_est
    )

    phase1_best = best_p_sharpe or best_p_ret
    if phase1_best is None:
        # 全組み合わせで取引が発生しなかった (または指標が計算できなかった)。
        # 無意味な Phase 2 は行わず、結果なし (適用ボタン無効) として表示する
        st.warning("Phase 1 で有効な結果 (取引が発生する組み合わせ) が得られませんでした。")
        actual_total = len(phase1_combos)
    else:
        # ========================================
        # Phase 2: 最良パラメータ付近の精密探索
        # ========================================
        st.markdown("##### Phase 2: 最良付近の精密探索")

        phase2_grid = _phase2_grid(phase1_best, preset_choice, strategy_type)
        phase2_combos = _build_combinations(phase2_grid, base_params, preset_choice, strategy_type)

        # Phase 1 で既に評価済みの組み合わせを除外
        phase1_hashes = {tuple(sorted(p.items())) for p in phase1_combos}
        phase2_combos = [p for p in phase2_combos if tuple(sorted(p.items())) not in phase1_hashes]

        actual_total = len(phase1_combos) + len(phase2_combos)

        s2, p_s2, r2, p_r2 = _search_best(
            phase2_combos, raw_data, strategy_type, progress_bar,
            len(phase1_combos), actual_total
        )

        # Phase 1 + Phase 2 の全体最良を決定
        if s2 is not None and s2 > best_sharpe:
            best_sharpe = s2
            best_p_sharpe = p_s2
        if r2 is not None and r2 > best_ret:
            best_ret = r2
            best_p_ret = p_r2

    # ========================================
    # 結果表示
    # ========================================
    # 適用ボタンは押下時の再実行 (最適化ボタンは False に戻る) でも描画・処理されなければならない。
    # 結果を session_state に保存し、毎回の描画で呼ばれる render_optimization_result に任せる
    # 結果は、最適化したときの銘柄・戦略・期間・プリセットにひも付けて保存する (どれかが変わったら表示・適用しない)
    st.session_state[OPT_RESULT_KEY] = {
        **_context(ticker, strategy_type, start_date, end_date, preset_choice),
        'tested': actual_total, 'old_total': old_total,
        'best_sharpe': best_sharpe, 'best_p_sharpe': best_p_sharpe, 'best_ret': best_ret, 'best_p_ret': best_p_ret,
    }
    render_optimization_result(ticker, strategy_type, start_date, end_date, preset_choice)


OPT_RESULT_KEY = "optimization_result"


def _iso(value):
    return value.isoformat() if hasattr(value, 'isoformat') else value


def _context(ticker, strategy_type, start_date, end_date, preset_choice):
    """最適化結果がどの条件のものかを表す値。"""
    return {'ticker': ticker, 'strategy_type': strategy_type,
            'start_date': _iso(start_date), 'end_date': _iso(end_date), 'preset_choice': preset_choice}


def get_matching_result(ticker, strategy_type, start_date=None, end_date=None, preset_choice=None):
    """保存済みの最適化結果のうち、現在の銘柄・戦略・期間・プリセットに一致するものを返す (無ければ None)。

    期間・プリセットは None を渡すと比較しない (銘柄と戦略だけで判定する)。
    """
    result = st.session_state.get(OPT_RESULT_KEY)
    if not result:
        return None
    current = _context(ticker, strategy_type, start_date, end_date, preset_choice)
    for key, value in current.items():
        if value is not None and result.get(key) != value:
            return None
    return result


def render_optimization_result(ticker, strategy_type, start_date=None, end_date=None, preset_choice=None):
    """直近の最適化結果と「この設定を適用」ボタン。最適化を実行していない再描画でも呼ぶこと。

    保存された結果が現在の銘柄・戦略・期間・プリセットのものでなければ何も描画しない
    (別の条件で最適化したパラメータを適用させない)。
    """
    result = get_matching_result(ticker, strategy_type, start_date, end_date, preset_choice)
    if not result:
        return
    st.subheader("🏆 最適化結果")
    st.write(f"テスト済み: **{result['tested']}通り**（従来{result['old_total']:,}通り）")

    col1, col2 = st.columns(2)
    with col1:
        _render_best(result['best_sharpe'], result['best_p_sharpe'], "最高シャープレシオ", "{:.2f}", "この設定を適用 (シャープレシオ)")
    with col2:
        _render_best(result['best_ret'], result['best_p_ret'], "最高リターン", "{:.2f}%", "この設定を適用 (リターン)")


def _render_best(best_value, best_params, metric_label, value_format, button_label):
    """最良結果の表示と適用ボタン。有効な結果が無い (None) ときはボタンを無効にし、params に None を入れない。"""
    if best_params is None:
        st.metric(metric_label, "—")
        st.info("有効な結果が得られませんでした (取引が発生しない等)。")
        st.button(button_label, disabled=True, key=f"apply_{metric_label}")
        return
    st.metric(metric_label, value_format.format(best_value))
    st.json(best_params)
    if st.button(button_label, key=f"apply_{metric_label}"):
        st.session_state.params = dict(best_params)
        st.rerun()
