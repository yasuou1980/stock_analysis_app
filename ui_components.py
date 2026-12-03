import pandas as pd
import streamlit as st
import logging
from datetime import datetime, timedelta
import swing
from backtester import backtest_strategy, calculate_indicators_and_signals
from utils import save_settings, load_settings


_cached_indicators = st.cache_data(calculate_indicators_and_signals)
cached_backtest = st.cache_data(backtest_strategy)

# --- サイドバーのプリセットとスライダー範囲 ---
# スイングトレードのプリセットは swing.SIGNAL_PARAMS (スイング候補タブ・日次バッチが使う値) をそのまま
# 参照する。二重管理すると個別分析タブと候補タブでシグナルが食い違う。
# SIGNAL_PARAMS に無い adx_threshold は、指標計算側の既定値 (backtester: params.get('adx_threshold', 20)) と
# 同じ 20 を明示する。pyramid_threshold はバックテスト専用でシグナルには影響しない。
SWING_PRESET = "スイングトレード"

PRESETS = {
    SWING_PRESET: {
        **swing.SIGNAL_PARAMS,
        'adx_threshold': 20,
        'pyramid_threshold': 0.06,
    },
    "長期投資": {
        'short_window': 40, 'long_window': 200, 'rsi_period': 30, 'macd_fast': 30, 'macd_slow': 60, 'macd_signal': 15,
        'bb_length': 20, 'bb_std': 2.0, 'stoch_k': 14, 'stoch_d': 3,
        'dev_upper': 10, 'dev_lower': -10, 'rsi_upper': 70, 'rsi_lower': 30, 'stoch_upper': 80, 'stoch_lower': 20,
        'adx_threshold': 22, 'score_smooth_period': 5, 'ema_slope_period': 8,
        'pyramid_threshold': 0.08,
    },
}

# キー: (表示名, 最小, 最大, 既定値)。プリセット値・既定値・最適化の導出値がすべて範囲内に収まること
# (tests/test_phase4_ui.py で検証)。範囲外の値を slider に渡すと StreamlitAPIException になる。
PARAMS_CONFIG = {
    'short_window': ('短期SMA', 5, 50, 20),
    'long_window': ('長期SMA', 25, 200, 40),
    'rsi_period': ('RSI期間', 7, 30, 14),
    'macd_fast': ('MACD短期', 5, 30, 12),
    'macd_slow': ('MACD長期', 15, 70, 26),
    'macd_signal': ('MACDシグナル', 5, 15, 9),
    'bb_length': ('BB期間', 10, 50, 20),
    'bb_std': ('BB標準偏差', 1.5, 3.0, 2.0),
    'stoch_k': ('Stoch %K', 5, 20, 14),
    'stoch_d': ('Stoch %D', 3, 10, 3),
    'adx_threshold': ('ADX閾値', 15, 35, 20),
    'score_smooth_period': ('スコア平滑化期間', 2, 7, 3),
    'ema_slope_period': ('EMAスロープ期間', 3, 13, 5),
    'dev_upper': ('乖離率 上限', 5, 25, 10),
    'dev_lower': ('乖離率 下限', -25, -5, -10),
    'rsi_upper': ('RSI 上限', 60, 80, 70),
    'rsi_lower': ('RSI 下限', 20, 40, 30),
    'stoch_upper': ('Stoch 上限', 70, 90, 80),
    'stoch_lower': ('Stoch 下限', 10, 30, 20),
}


def clamp_to_range(value, min_val, max_val):
    """スライダーの範囲内に収める。最適化の導出値や読み込んだ設定が範囲外でも画面を落とさない。"""
    return min(max(value, min_val), max_val)


def calculate_ui_signals(data_hash, data, params, strategy_type):
    try:
        return _cached_indicators(data_hash, data, params, strategy_type)
    except (KeyError, ValueError) as e:
        logging.getLogger(__name__).exception("指標計算のパラメータエラー")
        st.error(f"指標計算中にパラメータエラーが発生しました: {e}")
    except Exception as e:
        logging.getLogger(__name__).exception("指標計算の予期しないエラー")
        st.error(f"指標計算中に予期しないエラーが発生しました: {e}")
    return pd.DataFrame()


def setup_sidebar(TICKERS, PRESETS, params_config):
    from optimizer_ui import auto_optimize_silent

    st.sidebar.title("設定")

    # --- Session State Initialization ---
    if 'ticker' not in st.session_state: 
        st.session_state.ticker = TICKERS[0]
    if 'params' not in st.session_state:
        st.session_state.params = PRESETS["スイングトレード"].copy()
    if 'preset_choice' not in st.session_state:
        st.session_state.preset_choice = "スイングトレード"
    if 'strategy_type' not in st.session_state:
        st.session_state.strategy_type = "トレンドフォロー"

    # --- UI Components ---
    ticker_choice = st.sidebar.selectbox("ティッカー", TICKERS, index=TICKERS.index(st.session_state.ticker) if st.session_state.ticker in TICKERS else 0)
    if ticker_choice != st.session_state.ticker:
        # キャッシュはティッカー・期間ごとにキーが分かれているため、切替時に
        # 全消去しない。全消去すると全銘柄サマリーの再ダウンロードが一斉に走り、
        # Yahoo Finance のレート制限で全銘柄のデータ取得が失敗する。
        st.session_state.ticker = ticker_choice
        st.rerun()

    _strategy_options = ["トレンドフォロー", "逆張り", "押し目候補", "レジーム切替"]
    _strategy_idx = _strategy_options.index(st.session_state.strategy_type) if st.session_state.strategy_type in _strategy_options else 0
    strategy_type = st.sidebar.selectbox("戦略タイプ", _strategy_options, index=_strategy_idx)
    if strategy_type != st.session_state.strategy_type:
        st.session_state.strategy_type = strategy_type
        st.rerun()

    preset_choice = st.sidebar.selectbox("設定プリセット", list(PRESETS.keys()), index=list(PRESETS.keys()).index(st.session_state.preset_choice))
    if preset_choice != st.session_state.preset_choice:
        st.session_state.preset_choice = preset_choice
        st.session_state.params = PRESETS[preset_choice].copy()
        st.rerun()

    end_date = datetime.now().date()
    start_date = st.sidebar.date_input("開始日", end_date - timedelta(days=3*365))
    end_date = st.sidebar.date_input("終了日", end_date)

    # --- 戦略銘柄選択時の自動最適化 ---
    # ticker / strategy / preset / 期間 が変わったときに限り自動で軽量最適化を実行し、
    # 結果を params に反映する。キャッシュにより同一条件の再実行は即時。
    # スイングトレードのプリセットだけは対象外: 候補タブ (swing.SIGNAL_PARAMS 固定) と個別分析の
    # シグナルを一致させるため、固定値のまま使う。最適化結果は「この設定を適用」での明示適用のみ。
    opt_key = (ticker_choice, strategy_type, preset_choice,
               start_date.isoformat(), end_date.isoformat())
    if st.session_state.get('_last_opt_key') != opt_key:
        base_params_for_opt = PRESETS[preset_choice].copy()
        # 自動最適化はあくまで補助機能。データ取得失敗や計算エラーで
        # アプリ全体が落ちないよう、失敗時はプリセット値のまま続行する。
        optimized = None
        try:
            if preset_choice != SWING_PRESET:
                with st.sidebar.spinner("🔍 自動最適化中..."):
                    optimized = auto_optimize_silent(
                        ticker_choice, start_date.isoformat(), end_date.isoformat(),
                        preset_choice, strategy_type, base_params_for_opt
                    )
        except Exception as e:
            logging.getLogger(__name__).error(f"自動最適化に失敗しました ({ticker_choice}): {e}")
            optimized = None
            st.sidebar.warning("⚠️ 自動最適化に失敗したため、プリセット値を使用します")
        if optimized:
            st.session_state.params = optimized
            st.sidebar.success("✅ 自動最適化を適用しました")
        st.session_state._last_opt_key = opt_key

    st.sidebar.header("技術分析設定")

    # 動的に表示するパラメータを決定
    visible_params = list(params_config.keys())
    if strategy_type == "トレンドフォロー":
        visible_params = [p for p in visible_params if 'dev' not in p and 'lower' not in p and 'upper' not in p]
    elif strategy_type == "逆張り":
        visible_params = [p for p in visible_params if 'macd' not in p and 'window' not in p and p != 'adx_threshold'
                          and p != 'score_smooth_period' and p != 'ema_slope_period']
    elif strategy_type == "押し目候補":
        # 押し目候補が使うのは RSI 期間だけ (200日線の上 & RSI が売られ過ぎ)。
        # 残りはチャート表示用の指標にしか効かない
        visible_params = ['rsi_period']
    # レジーム切替: 全パラメータを表示

    # セッションステートのパラメータを直接更新
    for key in visible_params:
        label, min_val, max_val, _ = params_config[key]
        current_val = st.session_state.params.get(key, PRESETS[st.session_state.preset_choice].get(key, _))
        current_val = clamp_to_range(current_val, min_val, max_val)
        
        if isinstance(min_val, float) or isinstance(max_val, float) or isinstance(current_val, float):
             new_val = st.sidebar.slider(label, float(min_val), float(max_val), float(current_val))
        else:
             new_val = st.sidebar.slider(label, int(min_val), int(max_val), int(current_val))
        st.session_state.params[key] = new_val

    st.sidebar.header("バックテスト設定")
    initial_capital = st.sidebar.number_input("初期資金 ($)", 1000, 1000000, 10000, 1000)
    commission_rate = st.sidebar.slider("取引手数料 (%)", 0.0, 1.0, 0.1, 0.01) / 100
    slippage = st.sidebar.slider("スリッページ (%)", 0.0, 1.0, 0.05, 0.01) / 100

    st.sidebar.header("ポジションサイジング設定")
    position_sizing_strategy = st.sidebar.selectbox("戦略", ["固定リスク率 (Volatility Adjusted)", "固定ポートフォリオ比率"])
    ps_params = {}
    if position_sizing_strategy == "固定リスク率 (Volatility Adjusted)":
        ps_params['target_risk'] = st.sidebar.slider("目標リスク/取引 (%)", 0.5, 5.0, 2.0, 0.1) / 100
        ps_params['max_position_ratio'] = st.sidebar.slider("最大ポジション比率 (%)", 10.0, 100.0, 90.0, 1.0) / 100
    elif position_sizing_strategy == "固定ポートフォリオ比率":
        ps_params['fixed_ratio'] = st.sidebar.slider("固定比率 (%)", 1.0, 100.0, 25.0, 1.0) / 100

    st.sidebar.header("設定管理")
    if st.sidebar.button("設定保存"):
        save_settings({
            **st.session_state.params,
            **ps_params,
            'position_sizing_strategy': position_sizing_strategy,
            'ticker': st.session_state.ticker, 
            'start_date': start_date, 
            'end_date': end_date,
            'preset_choice': st.session_state.preset_choice,
            'strategy_type': st.session_state.strategy_type
        })

    if st.sidebar.button("設定読込"):
        if loaded := load_settings():
            st.session_state.params.update({k: v for k, v in loaded.items() if k in params_config})
            if 'ticker' in loaded and loaded['ticker'] in TICKERS:
                st.session_state.ticker = loaded['ticker']
            if 'preset_choice' in loaded and loaded['preset_choice'] in PRESETS:
                st.session_state.preset_choice = loaded['preset_choice']
            if 'strategy_type' in loaded:
                st.session_state.strategy_type = loaded['strategy_type']
            st.rerun()

    st.sidebar.header("最適化")
    run_optimization_clicked = st.sidebar.button("最適化を実行")

    st.sidebar.header("キャッシュ管理")
    if st.sidebar.button("データキャッシュをクリア"):
        st.cache_data.clear()
        st.success("✅ キャッシュをクリアしました")
        st.rerun()

    if st.sidebar.checkbox("デバッグ情報を表示"):
        st.sidebar.subheader("🐞 デバッグ情報")
        st.sidebar.write(f"**選択中のティッカー**: `{st.session_state.ticker}`")
        st.sidebar.write(f"**現在のプリセット**: `{st.session_state.preset_choice}`")
        st.sidebar.write(f"**現在の戦略**: `{st.session_state.strategy_type}`")
        st.sidebar.json(st.session_state.params, expanded=False)

    return st.session_state.ticker, start_date, end_date, st.session_state.params, initial_capital, commission_rate, slippage, position_sizing_strategy, ps_params, st.session_state.strategy_type, run_optimization_clicked
