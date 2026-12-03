import pandas as pd
import numpy as np


# --- Pure pandas/numpy technical indicator implementations ---
# Replaces pandas-ta to avoid numba dependency (incompatible with Python 3.14)

def _ema(series, length):
    """Exponential Moving Average"""
    return series.ewm(span=length, adjust=False).mean()


def _rsi(series, length=14):
    """Relative Strength Index"""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _macd(series, fast=12, slow=26, signal=9):
    """MACD (Moving Average Convergence Divergence)
    Returns DataFrame with columns: macd, macdh (histogram), macds (signal)
    """
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({'macd': macd_line, 'macdh': histogram, 'macds': signal_line}, index=series.index)


def _bbands(series, length=20, std=2.0):
    """Bollinger Bands
    Returns DataFrame with columns: bbl, bbm, bbu, bbb (bandwidth), bbp (percent)
    """
    bbm = series.rolling(window=length).mean()
    bb_std = series.rolling(window=length).std()
    bbu = bbm + std * bb_std
    bbl = bbm - std * bb_std
    bbb = (bbu - bbl) / bbm  # bandwidth
    bbp = (series - bbl) / (bbu - bbl)  # percent b
    return pd.DataFrame({'bbl': bbl, 'bbm': bbm, 'bbu': bbu, 'bbb': bbb, 'bbp': bbp}, index=series.index)


def _adx(df, length=14):
    """Average Directional Index with +DI / -DI
    Appends ADX_{length}, DMP_{length}, DMN_{length} columns to df.
    """
    high = df['high']
    low = df['low']
    close = df['close']

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    plus_dm = np.where((high - prev_high) > (prev_low - low), np.maximum(high - prev_high, 0), 0.0)
    minus_dm = np.where((prev_low - low) > (high - prev_high), np.maximum(prev_low - low, 0), 0.0)

    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)

    atr = true_range.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / atr)

    dx = (plus_di - minus_di).abs() / (plus_di + minus_di) * 100
    adx = dx.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()

    df[f'ADX_{length}'] = adx
    df[f'DMP_{length}'] = plus_di
    df[f'DMN_{length}'] = minus_di


def _stoch(df, k=14, d=3):
    """Stochastic Oscillator
    Appends stoch_k, stoch_d columns to df.
    """
    lowest_low = df['low'].rolling(window=k).min()
    highest_high = df['high'].rolling(window=k).max()
    stoch_k = 100 * (df['close'] - lowest_low) / (highest_high - lowest_low)
    stoch_d = stoch_k.rolling(window=d).mean()
    df['stoch_k'] = stoch_k
    df['stoch_d'] = stoch_d


def atr_series(data: pd.DataFrame, length: int = 14) -> pd.Series:
    """Average True Range - ボラティリティに基づく動的な値幅指標"""
    high = data['high']
    low = data['low']
    close = data['close']
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()


def _atr(df, length=14):
    df['atr'] = atr_series(df, length)


def _psar(df, af_start=0.02, af_step=0.02, af_max=0.2):
    """Parabolic SAR (Stop and Reverse) - 加速するストップライン指標"""
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    n = len(close)
    psar = np.zeros(n)
    psar_dir = np.ones(n)  # 1 = uptrend, -1 = downtrend

    if n < 2:
        df['psar'] = psar
        df['psar_dir'] = psar_dir
        return

    # 初期トレンド方向の判定
    if close[1] >= close[0]:
        psar_dir[0] = 1
        psar[0] = low[0]
        ep = high[0]
    else:
        psar_dir[0] = -1
        psar[0] = high[0]
        ep = low[0]

    af = af_start

    for i in range(1, n):
        prev_psar = psar[i - 1]
        prev_dir = psar_dir[i - 1]

        if prev_dir == 1:  # 上昇トレンド
            psar[i] = prev_psar + af * (ep - prev_psar)
            psar[i] = min(psar[i], low[i - 1])
            if i >= 2:
                psar[i] = min(psar[i], low[i - 2])

            if low[i] < psar[i]:  # トレンド反転 → 下降へ
                psar_dir[i] = -1
                psar[i] = ep
                ep = low[i]
                af = af_start
            else:
                psar_dir[i] = 1
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:  # 下降トレンド
            psar[i] = prev_psar + af * (ep - prev_psar)
            psar[i] = max(psar[i], high[i - 1])
            if i >= 2:
                psar[i] = max(psar[i], high[i - 2])

            if high[i] > psar[i]:  # トレンド反転 → 上昇へ
                psar_dir[i] = 1
                psar[i] = ep
                ep = high[i]
                af = af_start
            else:
                psar_dir[i] = -1
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)

    df['psar'] = psar
    df['psar_dir'] = psar_dir


# --- 商品クラス別シグナルゲート ---
# results/signals_history.csv の 59 営業日 / 245 onset (2026-04〜07) を
# フォワードリターンで検証して特定した、構造的な負けパターンの遮断ルール。
# 詳細は docs/signal_accuracy_2026-07.md を参照。

TICKER_CLASS_PLAIN = "plain"            # 現物個別株・非レバレッジETF
TICKER_CLASS_LONG_LEV = "long_lev"      # ロング型レバレッジETF (TQQQ/SOXL等)
TICKER_CLASS_INVERSE_LEV = "inverse_lev"  # インバース型レバレッジETF (SQQQ/SOXS等)


def resolve_ticker_class(ticker, config):
    """config.toml の [ticker_classes] からティッカーの商品クラスを引く。
    未定義のティッカーは plain 扱い。"""
    classes = (config or {}).get("ticker_classes", {})
    for cls, tickers in classes.items():
        if ticker in tickers:
            return cls
    return TICKER_CLASS_PLAIN


# 押し目候補の RSI しきい値 (「押し目候補」戦略。根拠は strategy_type == "押し目候補" の分岐参照)
PULLBACK_RSI_MAX = 35


def compute_signal_gates(data, ticker_class=TICKER_CLASS_PLAIN):
    """新規シグナル発火の可否ゲートを計算する (bool 配列の dict を返す)。

    実測で特定した負けパターンの遮断 (数値は 10 営業日後の勝率 / 平均):
    - buy_ok: インバース型レバETFのBUY禁止
        (逆張りBUY 31件 勝率19% 平均-13.9% / トレンドBUY 2件 勝率0%。
         構造的減価がある商品の押し目買い・順張り買いはどちらも機能しない)
    - trend_sell_ok / counter_sell_ok: **SELL はインバース型レバETFのみ許可**
        (G7, 2026-09: 4年1011営業日・1090 onset のバックフィル検証で統一)

        ベースレート超過 (エッジ) で見た 10 日後の実測:

        | 商品クラス | トレンドSELL | 逆張りSELL |
        |---|---|---|
        | inverse  | **+22.3pt** (140件/3銘柄) | **+18.2pt** (149件/3銘柄) |
        | plain    | -0.9pt (503件/20銘柄) | -2.6pt (210件/20銘柄) |
        | long_lev | -1.1pt (180件/7銘柄) | -4.7pt (223件/7銘柄) |

        * インバース型: 日次リバランスによる構造的減価が唯一の再現性ある
          ショート対象。2023〜2026 の4年連続でプラス (下落相場の 2022 のみ
          マイナス = 逆行局面では素直に負ける、という説明のつく振る舞い)
        * plain / long_lev: どの期間・どのバケットでも edge が正にならない。
          「構造が壊れてから売る」設計は本質的に遅行し、5〜20日の反発に轢かれる

        旧 G5 (逆張りSELL を RSI>=50 かつ 乖離率-3〜+15% に限定) は廃止した。
        この帯は現物株の想定で作られており、減価で乖離が大きくマイナスに沈む
        インバース型を構造的に締め出していた (該当 149 件のうち **131 件 (88%) を
        誤って遮断**。止められた群のエッジは +17.0pt = 止めたのが誤り)。

        手仕舞いは ATR トレイリングストップ側が担当する
    """
    n = len(data)
    true_arr = np.ones(n, dtype=bool)
    false_arr = np.zeros(n, dtype=bool)

    is_inverse = ticker_class == TICKER_CLASS_INVERSE_LEV

    buy_ok = false_arr if is_inverse else true_arr
    # SELL は両戦略ともインバース型のみ (G7)。減価継続の売りだけが実測でエッジを持つ
    trend_sell_ok = true_arr if is_inverse else false_arr
    counter_sell_ok = true_arr if is_inverse else false_arr

    return {
        'buy_ok': buy_ok,
        'trend_sell_ok': trend_sell_ok,
        'counter_sell_ok': counter_sell_ok,
    }


def _compute_trend_signals(data, params, gates):
    """トレンドスコアと利確スコアを記録し、シグナルと EMA スロープを返す。"""
    adx_threshold = params.get('adx_threshold', 20)
    adx_col = next((col for col in data.columns if col.startswith('ADX')), None)

    # 1. ADX+DI スコア & レンジ相場フィルタ
    adx_score = 0
    adx_trend_filter = np.ones(len(data), dtype=bool)
    if adx_col:
        dmp_col = next((col for col in data.columns if col.startswith('DMP')), None)
        dmn_col = next((col for col in data.columns if col.startswith('DMN')), None)

        if dmp_col and dmn_col:
            adx_buy = (data[adx_col] > adx_threshold) & (data[dmp_col] > data[dmn_col])
            adx_sell = (data[adx_col] > adx_threshold) & (data[dmn_col] > data[dmp_col])
            adx_score = np.where(adx_buy, 1.5, np.where(adx_sell, -1.5, 0))
        else:
            adx_score = np.where(data[adx_col] > adx_threshold, 1.0, -1.0)

        adx_trend_filter = (data[adx_col] >= adx_threshold).values

    # 2. RSI ゾーンスコア
    rsi_zone_score = np.where(data['rsi'] > 50, 0.5, np.where(data['rsi'] < 50, -0.5, 0))

    # 3. EMA クロスイベントボーナス
    ema_cross_up   = (data['sma_short'] > data['sma_long']) & (data['sma_short'].shift(1) <= data['sma_long'].shift(1))
    ema_cross_down = (data['sma_short'] < data['sma_long']) & (data['sma_short'].shift(1) >= data['sma_long'].shift(1))
    cross_bonus = np.where(ema_cross_up, 1.0, np.where(ema_cross_down, -1.0, 0))

    # 4. ブレイクアウトスコア（20日 + 50日/100日高値ボーナス）
    data['recent_high']     = data['close'].rolling(window=20).max().shift(1)
    data['recent_low']      = data['close'].rolling(window=20).min().shift(1)
    data['recent_high_50']  = data['close'].rolling(window=50).max().shift(1)
    data['recent_high_100'] = data['close'].rolling(window=100).max().shift(1)
    bo_20     = np.where(data['close'] > data['recent_high'], 1.5, 0.0)
    bo_50     = np.where(data['close'] > data['recent_high_50'], 1.0, 0.0)
    bo_100    = np.where(data['close'] > data['recent_high_100'], 1.0, 0.0)
    bo_down20 = np.where(data['close'] < data['recent_low'], -1.5, 0.0)
    breakout_score = bo_20 + bo_50 + bo_100 + bo_down20

    # 5. ボリンジャーバンドブレイクアウトスコア
    bb_trend_score = np.where(data['close'] > data['bbu'], 0.5, np.where(data['close'] < data['bbl'], -0.5, 0))

    # 6. MACDゼロライン越え
    macd_zero_cross_up   = (data['macd'] > 0) & (data['macd'].shift(1) <= 0)
    macd_zero_cross_down = (data['macd'] < 0) & (data['macd'].shift(1) >= 0)
    macd_zero_cross_score = np.where(macd_zero_cross_up, 2.0, np.where(macd_zero_cross_down, -2.0, 0))

    # 7. RSI 底・天井からの反転確認
    rsi_cross_up35   = (data['rsi'] > 35) & (data['rsi'].shift(1) <= 35)
    rsi_cross_down65 = (data['rsi'] < 65) & (data['rsi'].shift(1) >= 65)
    rsi_reversal_score = np.where(rsi_cross_up35, 2.0, np.where(rsi_cross_down65, -2.0, 0))

    # 8. ベアリッシュダイバージェンス（ペナルティを緩和: 強トレンド中の早期キル防止）
    # 比較対象の 15 本が揃うまでは、その指標のダイバージェンスを判定しない
    rolling_max_close = data['close'].rolling(window=15).max().shift(1)
    rolling_max_macdh = data['macdh'].rolling(window=15).max().shift(1)
    rolling_max_rsi = data['rsi'].rolling(window=15).max().shift(1)
    at_price_high = data['close'] >= rolling_max_close * 0.97
    macd_diverging = (data['macdh'] > 0) & (rolling_max_macdh > 0) & (data['macdh'] < rolling_max_macdh * 0.7)
    rsi_diverging = at_price_high & (data['rsi'] > 50) & (data['rsi'] < rolling_max_rsi * 0.9)
    # ダブルダイバージェンス(MACD+RSI) = -3.5、MACD単体 = -2.0、RSI単体 = -1.5
    double_div = at_price_high & macd_diverging & rsi_diverging
    bearish_div_score = np.where(double_div, -3.5,
                        np.where(at_price_high & macd_diverging, -2.0,
                        np.where(rsi_diverging, -1.5, 0)))

    # 9. EMAスロープスコア（トレンドの勢いを反映）
    ema_slope_period = params.get('ema_slope_period', 5)
    ema_slope = (data['sma_short'] - data['sma_short'].shift(ema_slope_period)) / data['sma_short'].shift(ema_slope_period) * 100
    ema_slope = ema_slope.fillna(0)
    ema_slope_score = np.where(ema_slope > 1.0, 1.0, np.where(ema_slope > 0.3, 0.5,
                      np.where(ema_slope < -1.0, -1.0, np.where(ema_slope < -0.3, -0.5, 0))))

    # 10. パラボリックSARスコア（加速するストップライン）
    _psar(data)
    psar_bearish_cross = (data['close'] < data['psar']) & (data['close'].shift(1) >= data['psar'].shift(1))
    psar_bullish_cross = (data['close'] > data['psar']) & (data['close'].shift(1) <= data['psar'].shift(1))
    psar_event_score = np.where(psar_bullish_cross, 1.5, np.where(psar_bearish_cross, -3.5, 0))
    psar_state_score = np.where(data['psar_dir'] == 1, 0.5, -0.5)

    # 11. 押し目買いシグナル（上昇トレンド確立後の RSI 戻り = +2.8）
    long_ma_rising = data['sma_long'] > data['sma_long'].shift(5)
    uptrend_confirmed = (data['close'] > data['sma_long']) & long_ma_rising
    # 直近5日以内にRSIが40未満に沈んだあと、当日50を上抜け
    rsi_recent_low = data['rsi'].rolling(window=5).min().shift(1) < 40
    rsi_cross_up_50 = (data['rsi'] >= 50) & (data['rsi'].shift(1) < 50)
    pullback_buy = uptrend_confirmed & rsi_recent_low & rsi_cross_up_50
    pullback_score = np.where(pullback_buy, 2.8, 0.0)

    # 12. スコア合算
    ema_state_score = np.where(data['sma_short'] > data['sma_long'], 0.5, -0.5)
    macd_hist_score = np.where(data['macdh'] > 0, 1.5, -1.5)

    # 常時スコア（状態ベース：毎日評価）
    state_scores = (ema_state_score + rsi_zone_score + macd_hist_score
                    + adx_score + bb_trend_score + ema_slope_score + psar_state_score)
    # イベントスコア（クロスオーバー等：発火日のみ非ゼロ）
    event_scores = (cross_bonus + breakout_score
                    + macd_zero_cross_score + rsi_reversal_score + bearish_div_score
                    + psar_event_score + pullback_score)

    # イベントスコアをEMA平滑化（数日間持続させる）
    score_smooth_period = params.get('score_smooth_period', 3)
    event_scores_series = pd.Series(event_scores, index=data.index)
    smoothed_events = event_scores_series.ewm(span=score_smooth_period, adjust=False).mean()
    # 平滑化で振幅が縮むため、元のスケールに近づける補正
    smoothed_events = smoothed_events * (score_smooth_period * 0.6)

    scores = state_scores + smoothed_events.values

    # レンジ相場ではスコア半減
    scores = np.where(adx_trend_filter, scores, scores * 0.5)

    data['trend_score'] = scores

    # 出来高フィルタ（条件を1.2倍に緩和し、シグナルを発生しやすく調整）
    if 'volume' in data.columns:
        vol_condition = (data['volume'] > data['vol_sma'] * 1.2).values
    else:
        vol_condition = np.ones(len(data), dtype=bool)

    # 月曜に確定する前週の終値を使い、必要本数が揃うまで閾値を補正しない。
    weekly_up = weekly_down = np.zeros(len(data), dtype=bool)
    if isinstance(data.index, pd.DatetimeIndex):
        wk_short = max(params['short_window'] // 5, 2)
        wk_long  = max(params['long_window'] // 5, 3)
        weekly_close = data['close'].resample('W-MON', closed='left', label='right').last().dropna()
        weekly_ema_s = _ema(weekly_close, wk_short)
        weekly_ema_l = weekly_close.ewm(span=wk_long, adjust=False, min_periods=max(wk_long, 5)).mean()
        weekly_spread = (weekly_ema_s - weekly_ema_l).reindex(data.index, method='ffill')
        weekly_up = weekly_spread.gt(0).to_numpy()
        weekly_down = weekly_spread.le(0).to_numpy()
    data['weekly_trend_up'] = ~weekly_down

    # トレンド強度に応じた適応的シグナル閾値
    if adx_col:
        adx_values = data[adx_col].values
        # 強いトレンド(ADX>30): 閾値を下げてエントリーしやすく
        # 通常トレンド(ADX 20-30): 標準閾値
        # 弱いトレンド(ADX<20): スコア半減で自然にフィルタ
        buy_threshold = np.where(adx_values > 30, 3.5,
                        np.where(adx_values > adx_threshold, 4.5, 5.5))
        sell_threshold = np.where(adx_values > 30, -3.0,
                         np.where(adx_values > adx_threshold, -4.0, -5.0))
    else:
        buy_threshold = np.full(len(data), 5.5)
        sell_threshold = np.full(len(data), -5.0)

    # MTF 不一致時のペナルティを閾値に加算（買い:+1.5 / 売り:-1.5）
    buy_threshold_adj  = buy_threshold  + np.where(weekly_down, 1.5, 0.0)
    sell_threshold_adj = sell_threshold + np.where(weekly_up, -1.5, 0.0)

    buy_raw     = (scores >= buy_threshold_adj)  & vol_condition
    buy_signal  = buy_raw & gates['buy_ok']
    # SELL は出来高フィルタを外す（薄商いの下落でエグジットが遅れるのを防ぐ）
    # 代わりに構造確認を要求: 中期EMA(50)を割り込むまで新規SELLを出さない。
    # 価格がEMA50より上での売りはレンジのダマシが多い（実測: 勝率0%・平均-23.7%）
    structure_broken = (data['close'] < data['ema50']).values
    sell_raw    = (scores <= sell_threshold_adj) & structure_broken
    sell_signal = sell_raw & gates['trend_sell_ok']

    # raw_signal = ゲート適用前の生シグナル (シャドー計測用)。
    # 最終シグナルと異なる行 = ゲートが止めたシグナル。その後の値動きを
    # 追跡することで、ゲートの妥当性をフォワードで直接検証できる
    raw_signal = np.where(buy_raw, "BUY", np.where(sell_raw, "SELL", "HOLD"))
    composite_signal = np.where(buy_signal, "BUY", np.where(sell_signal, "SELL", "HOLD"))

    # --- エグジット専用シグナル（利確スコア制）---
    exit_score = np.zeros(len(data))

    # 1. 価格とSMAの関係
    price_below_sma = (data['close'] < data['sma_short']) & (data['close'].shift(1) >= data['sma_short'].shift(1))
    sma_slope_negative = ema_slope < 0

    # 2. オシレーターのピークアウト検知
    macd_cross_down = (data['macdh'] < 0) & (data['macdh'].shift(1) >= 0)
    # RSIが高値圏（70）から下落し始めた初動を捉える
    rsi_overbought_turn = (data['rsi'].shift(1) >= 70) & (data['rsi'] < 65)

    # スコアの加算（シグナルの強さに応じて重み付け）
    exit_score += np.where(price_below_sma, 1.5, 0)
    exit_score += np.where(sma_slope_negative, 1.0, 0)
    exit_score += np.where(macd_cross_down, 1.5, 0)
    exit_score += np.where(psar_bearish_cross, 2.0, 0)
    exit_score += np.where(rsi_overbought_turn, 1.5, 0)
    # すでに計算済みのベアリッシュダイバージェンス（負の値）を利確スコアにも転用
    # ペナルティ緩和に伴い閾値も調整（-4.0 → -2.0）
    exit_score += np.where(bearish_div_score <= -2.0, 2.0, 0)

    data['exit_score'] = exit_score
    return raw_signal, composite_signal, ema_slope


def _compute_counter_signals(data, params, gates):
    """逆張りスコアと利確スコアを記録し、ゲート適用前後のシグナルを返す。"""
    stoch_upper = params.get('stoch_upper', 80)
    stoch_lower = params.get('stoch_lower', 20)
    rsi_upper = params.get('rsi_upper', 70)
    rsi_lower = params.get('rsi_lower', 30)

    # --- 方針1: 過熱圏「脱出」型トリガー（早すぎる売りの防止）---

    # 1. ストキャスティクスの反転確認
    # 買い: 売られすぎ圏でのゴールデンクロス（従来通り）
    stoch_buy_cross = ((data['stoch_k'] > data['stoch_d'])
                       & (data['stoch_k'].shift(1) <= data['stoch_d'].shift(1))
                       & (data['stoch_k'] < stoch_lower))
    # 売り: %Kが過熱圏を上から下抜けた瞬間（従来: 過熱圏内のデッドクロス）
    stoch_exit_overbought = ((data['stoch_k'] < stoch_upper)
                             & (data['stoch_k'].shift(1) >= stoch_upper))
    stoch_cross_score = np.where(stoch_buy_cross, 2.0,
                        np.where(stoch_exit_overbought, -2.0, 0))
    # 状態スコア: 過熱圏にいる間は0（従来: -1.0）→ 脱出時に-1.0
    stoch_state_score = np.where(data['stoch_k'] < stoch_lower, 1.0,
                        np.where(stoch_exit_overbought, -1.0, 0))

    # 2. RSIの反発確認
    # 買い: 売られすぎ圏からの反発（従来通り）
    rsi_rebound_buy = (data['rsi'] < rsi_lower) & (data['rsi'] > data['rsi'].shift(1))
    # 売り: RSIが過熱圏を上から下抜けた瞬間（従来: 過熱圏内で前日比マイナス）
    rsi_exit_overbought = (data['rsi'] < rsi_upper) & (data['rsi'].shift(1) >= rsi_upper)
    rsi_rebound_score = np.where(rsi_rebound_buy, 2.0,
                        np.where(rsi_exit_overbought, -2.0, 0))
    # 状態スコア: 過熱圏にいる間は0（従来: -1.0）→ 脱出時に-1.0
    rsi_state_score = np.where(data['rsi'] < rsi_lower, 1.0,
                      np.where(rsi_exit_overbought, -1.0, 0))

    # 3. ボリンジャーバンドと移動平均乖離率
    bb_score = np.where(data['close'] < data['bbl'], 1.5,
              np.where(data['close'] > data['bbu'], -1.5, 0))
    dev_score = np.where(data['deviation'] < params.get('dev_lower', -10), 1.5,
               np.where(data['deviation'] > params.get('dev_upper', 10), -1.5, 0))

    # --- 方針2: 上昇トレンド中の売りスコア減衰（バンドウォーク対策）---
    ema_slope_period_c = params.get('ema_slope_period', 5)
    ema_slope_c = ((data['sma_short'] - data['sma_short'].shift(ema_slope_period_c))
                   / data['sma_short'].shift(ema_slope_period_c) * 100).fillna(0)
    uptrend_momentum = (data['sma_short'] > data['sma_long']) & (ema_slope_c > 0)

    # 売りコンポーネントと買いコンポーネントを分離し、上昇中は売り側を減衰
    all_scores = [stoch_cross_score, stoch_state_score, rsi_rebound_score,
                  rsi_state_score, bb_score, dev_score]
    sell_component = sum(np.minimum(s, 0) for s in all_scores)
    buy_component = sum(np.maximum(s, 0) for s in all_scores)
    dampening = np.where(uptrend_momentum, 0.5, 1.0)
    counter_scores = buy_component + sell_component * dampening

    # --- 方針3: 直近安値ブレイクフィルター（価格ベースの確認）---
    recent_low_5d = data['close'].rolling(window=5).min().shift(1)
    price_break_down = data['close'] < recent_low_5d

    # --- 方針4: モメンタム連動型売り閾値 ---
    macdh_positive = data['macdh'] > 0
    ema_slope_strong = ema_slope_c > 0.3
    sell_threshold_c = np.where(macdh_positive & ema_slope_strong, -7.0,
                       np.where((data['macdh'] <= 0) | (ema_slope_c < 0), -3.0, -5.0))

    # --- 方針5: 落ちるナイフ回避フィルター（逆張りBUYの精度改善）---
    # 長期構造が崩れた銘柄（インバースETFの長期減価等）の押し目買いは
    # 実測で10日後勝率0%・平均-18%。長期トレンドが生きている場合のみ買う。
    long_ma_rising_c = data['sma_long'] > data['sma_long'].shift(10)
    long_trend_ok = (data['close'] > data['ema200']) | long_ma_rising_c
    # 乖離が深すぎる/RSIが極端に低い = 暴落モメンタム中（ナイフ）
    falling_knife = (data['deviation'] < -15) | (data['rsi'] < 20)
    # 反発の初動確認（陽転 or RSI上向き）が無い限りエントリーしない
    rebound_confirm = (data['close'] > data['close'].shift(1)) | (data['rsi'] > data['rsi'].shift(1))

    # 売られすぎ極値の当日は下落中であることが多いため、
    # 「直近3日以内にスコアが買い閾値に達した + 当日反発確認」でエントリー
    oversold_recent = (pd.Series(counter_scores, index=data.index)
                       .rolling(window=3, min_periods=1).max() >= 5.0)

    # 最終シグナル判定
    buy_raw_c = oversold_recent & long_trend_ok & ~falling_knife & rebound_confirm
    buy_signal_c = buy_raw_c & gates['buy_ok']

    # 従来の売り（ダウ理論的な直近安値割れ ＋ スコア低下）
    sell_signal_c = (counter_scores <= sell_threshold_c) & price_break_down

    # ▼ 修正: 逆張りの「利益を伸ばす」利確シグナル
    # 1. 利益確定: 過去5日以内にRSIが過熱圏に達しており、かつ今日「短期SMA」を下抜けた場合
    recently_overbought = data['rsi'].rolling(window=5).max() >= rsi_upper
    sma_break_down = (data['close'] < data['sma_short']) & (data['close'].shift(1) >= data['sma_short'].shift(1))
    profit_take_signal = recently_overbought & sma_break_down

    # 2. 早期撤退: エントリー後に勢いがなく、MACDがデッドクロスしてしまった場合
    # MACDクロス単独では発火させず、価格が短期SMAを割っていることを必須にする
    # （上昇トレンド中の一時的なモメンタム鈍化でのダマシ売りを防ぐ）
    macd_cross_down_c = (data['macdh'] < 0) & (data['macdh'].shift(1) >= 0)

    early_sell_signal_c = (profit_take_signal | macd_cross_down_c) & (data['close'] < data['sma_short'])

    # --- 方針6: 強い上昇トレンド中の逆張り売り禁止 ---
    # 長期EMAから+5%超乖離して上昇継続中の銘柄への過熱売りは
    # 実測で10日後勝率21%・平均-14%（踏み上げられる）。
    strong_uptrend_block = uptrend_momentum & (data['deviation'] > 5)

    # --- 逆張りExitスコア（平均回帰達成度: #4実装） ---
    counter_exit = np.zeros(len(data))
    counter_exit += np.where((data['rsi'] > 50) & (data['rsi'].shift(1) <= 50), 1.5, 0)
    counter_exit += np.where((data['close'] >= data['bbm']) & (data['close'].shift(1) < data['bbm'].shift(1)), 1.5, 0)
    stoch_dk_cross = ((data['stoch_k'] < data['stoch_d'])
                      & (data['stoch_k'].shift(1) >= data['stoch_d'].shift(1))
                      & (data['stoch_k'] > 50))
    counter_exit += np.where(stoch_dk_cross, 1.0, 0)
    counter_exit += np.where((data['close'] >= data['sma_short']) & (data['close'].shift(1) < data['sma_short'].shift(1)), 1.0, 0)
    counter_exit += np.where(data['rsi'] >= rsi_upper, 0.5, 0)
    data['counter_exit_score'] = counter_exit

    data['counter_score'] = counter_scores
    # 逆張りSELLは「強さが残る状態からの反落」のみ許可
    # (売られた後の売りは平均回帰と逆行する。実測 勝率32%→45%)
    sell_raw_c = (sell_signal_c | early_sell_signal_c) & ~strong_uptrend_block
    sell_final_c = sell_raw_c & gates['counter_sell_ok']
    raw_signal = np.where(buy_raw_c, "BUY", np.where(sell_raw_c, "SELL", "HOLD"))
    composite_signal = np.where(buy_signal_c, "BUY", np.where(sell_final_c, "SELL", "HOLD"))
    return raw_signal, composite_signal


def _compute_regime_signals(data, params, gates):
    """レジームを判定し、該当する単独戦略のシグナルを選ぶ。"""
    adx_col = next((col for col in data.columns if col.startswith('ADX')), None)
    # --- レジーム判定 (ADX + BBスクイーズ) ---
    bb_width_ma = data['bbb'].rolling(window=20).mean()
    bb_in_squeeze = data['bbb'] < bb_width_ma * 0.8
    bb_expanding = (data['bbb'] > data['bbb'].shift(1)) & bb_in_squeeze.shift(1, fill_value=False)
    if adx_col:
        adx_vals = data[adx_col]
        regime_arr = np.where(adx_vals >= 25, 'TREND',
                     np.where(bb_expanding, 'BREAKOUT',
                     np.where(adx_vals < 20, 'COUNTER', 'NEUTRAL')))
    else:
        regime_arr = np.where(bb_expanding, 'BREAKOUT', 'COUNTER')
    data['regime'] = regime_arr

    trend_raw, trend_signal, _ = _compute_trend_signals(data, params, gates)
    counter_raw, counter_signal = _compute_counter_signals(data, params, gates)
    is_trend = data['regime'].isin(['TREND', 'BREAKOUT'])
    is_counter = data['regime'] == 'COUNTER'
    data['raw_signal'] = np.select([is_trend, is_counter], [trend_raw, counter_raw], default="HOLD")
    data['composite_signal'] = np.select([is_trend, is_counter], [trend_signal, counter_signal], default="HOLD")

    # レジーム切替の既存の指標列名を維持する
    data['recent_high_r'] = data.pop('recent_high')
    data['recent_low_r'] = data.pop('recent_low')
    data['weekly_trend_up_r'] = data.pop('weekly_trend_up')


def calculate_indicators_and_signals(data_hash, _data, params, strategy_type="トレンドフォロー"):
    """技術指標とシグナルを計算する。data_hash は既存呼び出しとの互換用。"""
    data = _data.copy()
    # EMA（指数平滑移動平均）
    data['sma_short'] = _ema(data['close'], length=params['short_window'])
    data['sma_long']  = _ema(data['close'], length=params['long_window'])

    # RSI
    data['rsi'] = _rsi(data['close'], length=params['rsi_period'])

    # MACD
    macd_df = _macd(data['close'], fast=params['macd_fast'], slow=params['macd_slow'], signal=params['macd_signal'])
    data['macd']  = macd_df['macd']
    data['macdh'] = macd_df['macdh']
    data['macds'] = macd_df['macds']

    # ボリンジャーバンド
    bb_df = _bbands(data['close'], length=params['bb_length'], std=params['bb_std'])
    data['bbl'] = bb_df['bbl']
    data['bbm'] = bb_df['bbm']
    data['bbu'] = bb_df['bbu']
    data['bbb'] = bb_df['bbb']
    data['bbp'] = bb_df['bbp']

    # ADX (トレンド強度)
    _adx(data, length=14)

    # 出来高の移動平均 (20日)
    if 'volume' in data.columns:
        data['vol_sma'] = data['volume'].rolling(window=20).mean()
    else:
        data['vol_sma'] = 0

    # ストキャスティクス
    _stoch(data, k=params['stoch_k'], d=params['stoch_d'])

    # ATR（動的ストップロス用）
    _atr(data)

    # 長期EMA（構造的トレイル・レジーム検出用）
    data['ema21'] = _ema(data['close'], length=21)
    data['ema50'] = _ema(data['close'], length=50)
    data['ema200'] = _ema(data['close'], length=200)

    # 移動平均が 0 のバーだけ乖離率を 0 にする。
    sma_long = data['sma_long']
    nonzero_sma = sma_long.ne(0)
    data['deviation'] = ((data['close'] - sma_long) / sma_long.where(nonzero_sma) * 100).where(nonzero_sma, 0)

    data['volatility'] = data['close'].pct_change(fill_method=None).rolling(window=30).std()

    # 商品クラス別ゲート (実測の負けパターン遮断。詳細は compute_signal_gates 参照)
    ticker_class = params.get('ticker_class', TICKER_CLASS_PLAIN)
    gates = compute_signal_gates(data, ticker_class)

    if strategy_type == "トレンドフォロー":
        raw_signal, composite_signal, ema_slope = _compute_trend_signals(data, params, gates)
        data['raw_signal'] = raw_signal
        data['composite_signal'] = composite_signal
        data['ema_slope'] = ema_slope
        # 利確はバックテスト側で判定する
        data['exit_signal'] = "HOLD"
    elif strategy_type == "逆張り":
        data['raw_signal'], data['composite_signal'] = _compute_counter_signals(data, params, gates)
    elif strategy_type == "押し目候補":
        # 上昇トレンド (終値 > 200日単純平均) の中で RSI が売られ過ぎまで押した日。
        # スイング用の BUY 候補専用チャンネルで、SELL は出さない (手仕舞いの優位性は
        # 検証で確認できなかった: docs/signal_accuracy_2026-07.md 2026-11-08)。
        # 4年バックフィル 10日エッジ (銘柄補正済み): +1.25pt (年別 +1.3/+1.2/+1.0/+1.7,
        # IS≤2024 +1.22 / OOS2025〜 +1.28)、週あたり約2件。
        # 隣接しきい値 RSI<40 は +0.68pt (2025年マイナス)、RSI<45 は -0.25pt と、
        # 押しが深いほど良い単調な傾きがあり、<35 の優位性が偶然のしきい値でないことを支持する
        data['sma200'] = data['close'].rolling(window=200).mean()
        pullback_rsi = params.get('pullback_rsi', PULLBACK_RSI_MAX)
        # 200 日線が未確定の間は押し目候補を発火させない
        above_sma200 = data['close'] > data['sma200']
        pull_raw = (above_sma200 & (data['rsi'] < pullback_rsi)).fillna(False).to_numpy()
        data['raw_signal'] = np.where(pull_raw, "BUY", "HOLD")
        data['composite_signal'] = np.where(pull_raw & gates['buy_ok'], "BUY", "HOLD")
        # 押しの深さ (大きいほど深い)。履歴 CSV の score 列に記録する
        data['pullback_score'] = pullback_rsi - data['rsi']
    elif strategy_type == "レジーム切替":
        _compute_regime_signals(data, params, gates)

    # 戦略固有の指標やボラティリティの助走期間でも、基本指標が揃った行は使う
    return data.dropna(subset=['close', 'sma_short', 'sma_long', 'rsi', 'atr'])


def calculate_position_size(price, volatility, portfolio_value, strategy, params):
    if price <= 0 or portfolio_value <= 0: return 0
    if strategy == "固定リスク率 (Volatility Adjusted)":
        if pd.isna(volatility) or volatility == 0:
            return 0
        target_risk = params['target_risk']
        max_position_ratio = params['max_position_ratio']
        size_in_currency = (portfolio_value * target_risk) / volatility
        return min(size_in_currency / price, (portfolio_value * max_position_ratio) / price)
    elif strategy == "固定ポートフォリオ比率":
        fixed_ratio = params['fixed_ratio']
        return (portfolio_value * fixed_ratio) / price
    return 0


EXECUTION_MODES = ("close", "next_open")


class _PortfolioValues(list):
    """バーごとの資産額と、初回約定前の元本を保持する。"""

    def __init__(self, initial_capital):
        super().__init__()
        self.initial_capital = initial_capital


def backtest_strategy(data_hash, _data, initial_capital, commission_rate, slippage, position_sizing_strategy, ps_params, strategy_type="トレンドフォロー", pyramid_threshold=0.10, execution_mode="close"):
    """バックテストを実行する。data_hash は既存呼び出しとの互換用。

    各トレードには trade_id を付ける。新規 BUY ごとに採番し、ポジションが 0 に戻るまで
    PYRAMID_ADD / PARTIAL_TAKE_PROFIT / 全決済も同じ ID になる (calculate_trade_metrics が
    ラウンドトリップ単位の損益を出すためのキー)。

    execution_mode:
      "close"     シグナル当日の終値で約定し、損切り・トレーリングも終値で判定する (従来どおり)。
      "next_open" 寄り付きで既存ストップを判定してから、前バーの買い注文 (買い増しを含む) を処理する。
                  場中は有効なストップのうち高い水準を安値で判定する。
                  シグナルによる利確・手仕舞い (SELL / TAKE_PROFIT / 部分利確 /
                  時間切れ) は従来どおり当日終値。ATR・ボラティリティはシグナル確定バーの値を使う。
    """
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(f"execution_mode は {EXECUTION_MODES} のいずれかです: {execution_mode!r}")
    next_open = execution_mode == "next_open"
    if next_open and not {'open', 'low'} <= set(_data.columns):
        raise ValueError("execution_mode='next_open' には open / low 列が必要です")

    portfolio = {'cash': initial_capital, 'shares': 0}
    trade_id = 0
    pending_signal = None  # next_open: シグナルが出たバーの行。次のバー始値で約定する
    portfolio_values = _PortfolioValues(initial_capital)
    trades = []
    current_entry_price = 0
    stop_loss_price = 0
    trailing_stop_price = 0
    highest_price_since_entry = 0
    pyramid_count = 0
    max_pyramid_count = 2
    # pyramid_threshold はプリセットごとに指定（スイング: 0.06 / 長期: 0.08）
    stop_loss_atr_mult = 2.0
    trailing_atr_mult = 3.0
    hold_days = 0
    partial_taken = False
    entry_atr = 0
    exit_target_price = 0.0
    time_decay_days = 20
    time_stop_days_c = 10

    # ADX列とema_slope列の存在を事前に解決（毎行再計算を避ける）
    _adx_col_bt = next((c for c in _data.columns if isinstance(c, str) and c.startswith('ADX')), None)
    _has_ema_slope = 'ema_slope' in _data.columns

    def _bar_mode_of(r):
        if strategy_type == "レジーム切替":
            return r.get('regime', 'TREND')
        return 'COUNTER' if strategy_type == "逆張り" else 'TREND'

    def _attempt_buy(i, base_price, sig, pv):
        """新規エントリー、または建玉があれば条件を満たす場合の買い増し。

        base_price: 約定の基準価格 (close モードは終値、next_open モードは始値)。
        sig: ATR・ボラティリティ等を読むシグナル確定バーの行。pv: サイジング用の評価額。
        """
        nonlocal current_entry_price, stop_loss_price, trailing_stop_price, highest_price_since_entry
        nonlocal pyramid_count, hold_days, partial_taken, entry_atr, exit_target_price, trade_id
        if portfolio['shares'] == 0:
            buy_price = base_price * (1 + slippage)
            shares_to_buy = calculate_position_size(buy_price, sig['volatility'], pv, position_sizing_strategy, ps_params)
            cost = shares_to_buy * buy_price * (1 + commission_rate)
            if shares_to_buy > 0 and portfolio['cash'] >= cost:
                portfolio.update({'shares': shares_to_buy, 'cash': portfolio['cash'] - cost})
                current_entry_price = buy_price
                highest_price_since_entry = buy_price
                current_atr = sig.get('atr', 0)
                entry_atr = current_atr if current_atr > 0 else buy_price * 0.02
                partial_taken = False
                hold_days = 0
                if current_atr > 0:
                    stop_loss_price = buy_price - current_atr * stop_loss_atr_mult
                    trailing_stop_price = buy_price - current_atr * trailing_atr_mult
                else:
                    stop_loss_price = buy_price * 0.95
                    trailing_stop_price = buy_price * 0.92
                pyramid_count = 0
                bb_mid = sig.get('bbm', 0.0)
                exit_target_price = float(bb_mid) if _bar_mode_of(sig) == 'COUNTER' and pd.notna(bb_mid) else 0.0
                trade_id += 1
                trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'BUY', 'exit_reason': None,
                               'shares': shares_to_buy, 'price': buy_price, 'value': cost,
                               'pnl_pct': None, 'hold_days': None})
        elif pyramid_count < max_pyramid_count:
            pnl_pct = (base_price - current_entry_price) / current_entry_price
            if pnl_pct >= pyramid_threshold:
                buy_price = base_price * (1 + slippage)
                shares_to_add = calculate_position_size(buy_price, sig['volatility'], pv, position_sizing_strategy, ps_params) * 0.5
                cost = shares_to_add * buy_price * (1 + commission_rate)
                if shares_to_add > 0 and portfolio['cash'] >= cost:
                    total_shares = portfolio['shares'] + shares_to_add
                    current_entry_price = (portfolio['shares'] * current_entry_price + shares_to_add * buy_price) / total_shares
                    portfolio.update({'shares': total_shares, 'cash': portfolio['cash'] - cost})
                    pyramid_count += 1
                    trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'PYRAMID_ADD', 'exit_reason': None,
                                   'shares': shares_to_add, 'price': buy_price, 'value': cost,
                                   'pnl_pct': None, 'hold_days': None})

    def _protective_stop():
        if trailing_stop_price > stop_loss_price:
            return trailing_stop_price, 'TRAILING_STOP', 'trail'
        return stop_loss_price, 'STOP_LOSS', 'stop'

    def _execute_stop(i, base_price, action, reason):
        nonlocal current_entry_price, highest_price_since_entry, stop_loss_price, trailing_stop_price
        nonlocal pyramid_count, partial_taken, hold_days
        sell_price = base_price * (1 - slippage)
        revenue = portfolio['shares'] * sell_price * (1 - commission_rate)
        pnl_exit = (sell_price - current_entry_price) / current_entry_price
        trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': action, 'exit_reason': reason,
                       'shares': portfolio['shares'], 'price': sell_price, 'value': revenue,
                       'pnl_pct': round(pnl_exit * 100, 2), 'hold_days': hold_days})
        portfolio.update({'shares': 0, 'cash': portfolio['cash'] + revenue})
        current_entry_price = highest_price_since_entry = 0
        stop_loss_price = trailing_stop_price = 0
        pyramid_count = hold_days = 0
        partial_taken = False

    for i in range(len(_data)):
        row = _data.iloc[i]
        if next_open:
            open_price = row['open']
            stop_price, stop_action, stop_reason = _protective_stop()
            if portfolio['shares'] > 0 and stop_price > 0 and open_price <= stop_price:
                hold_days += 1
                _execute_stop(i, open_price, stop_action, stop_reason)
            elif pending_signal is not None:
                _attempt_buy(i, open_price, pending_signal, portfolio['cash'] + portfolio['shares'] * open_price)
            pending_signal = None

        if portfolio['shares'] > 0:
            hold_days += 1
            if next_open:
                stop_price, stop_action, stop_reason = _protective_stop()
                if stop_price > 0 and row['low'] <= stop_price:
                    _execute_stop(i, min(open_price, stop_price), stop_action, stop_reason)

        stopped_at_close = False
        if portfolio['shares'] > 0:
            highest_price_since_entry = max(highest_price_since_entry, row['close'])
            current_atr = row.get('atr', 0)
            pnl_pct_now = (row['close'] - current_entry_price) / current_entry_price

            if current_atr > 0:
                # +20% 超 & RSI 過熱: 2.2 / +10% 超: 2.8 / それ以下: 3.0
                if pnl_pct_now > 0.20 and row.get('rsi', 0) > 70:
                    dynamic_trailing_mult = 2.2
                elif pnl_pct_now > 0.10:
                    dynamic_trailing_mult = 2.8
                else:
                    dynamic_trailing_mult = trailing_atr_mult
                new_trailing = highest_price_since_entry - current_atr * dynamic_trailing_mult
                trailing_stop_price = max(trailing_stop_price, new_trailing)

            # next_open では引けで更新した水準を翌バーから使う。
            if not next_open:
                if stop_loss_price > 0 and row['close'] <= stop_loss_price:
                    _execute_stop(i, row['close'], 'STOP_LOSS', 'stop')
                    stopped_at_close = True
                elif trailing_stop_price > 0 and row['close'] <= trailing_stop_price:
                    _execute_stop(i, row['close'], 'TRAILING_STOP', 'trail')
                    stopped_at_close = True

        # --- エントリーロジック ---
        if row['composite_signal'] == "BUY":
            if next_open:
                pending_signal = row  # 次バーの始値で約定 (新規 / 買い増しの判定もそのとき行う)
            elif not stopped_at_close:
                current_portfolio_value = portfolio['cash'] + portfolio['shares'] * row['close']
                _attempt_buy(i, row['close'], row, current_portfolio_value)

        elif row['composite_signal'] == "SELL" and portfolio['shares'] > 0:
            pnl_pct = (row['close'] - current_entry_price) / current_entry_price if current_entry_price > 0 else 0
            sell_price = row['close'] * (1 - slippage)
            revenue = portfolio['shares'] * sell_price * (1 - commission_rate)
            trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'SELL', 'exit_reason': 'signal',
                           'shares': portfolio['shares'], 'price': sell_price, 'value': revenue,
                           'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
            portfolio.update({'shares': 0, 'cash': portfolio['cash'] + revenue})
            current_entry_price = 0; highest_price_since_entry = 0
            stop_loss_price = 0; trailing_stop_price = 0
            pyramid_count = 0; partial_taken = False; hold_days = 0

        elif portfolio['shares'] > 0:
            bar_mode = _bar_mode_of(row)
            pnl_pct = (row['close'] - current_entry_price) / current_entry_price if current_entry_price > 0 else 0
            r_pct = (entry_atr * stop_loss_atr_mult) / current_entry_price if current_entry_price > 0 else 0.04

            if bar_mode == 'COUNTER':
                # #5 目標価格到達 → 機械的利確
                if exit_target_price > 0 and row['close'] >= exit_target_price and pnl_pct > 0.005:
                    sell_price = row['close'] * (1 - slippage)
                    revenue = portfolio['shares'] * sell_price * (1 - commission_rate)
                    trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'TAKE_PROFIT', 'exit_reason': 'target',
                                   'shares': portfolio['shares'], 'price': sell_price, 'value': revenue,
                                   'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                    portfolio.update({'shares': 0, 'cash': portfolio['cash'] + revenue})
                    current_entry_price = 0; highest_price_since_entry = 0
                    stop_loss_price = 0; trailing_stop_price = 0
                    pyramid_count = 0; partial_taken = False; hold_days = 0

                # #4 逆張りExitスコア
                elif 'counter_exit_score' in _data.columns:
                    c_exit = row['counter_exit_score']
                    if c_exit >= 3.5 and pnl_pct > 0.01:
                        sell_price = row['close'] * (1 - slippage)
                        revenue = portfolio['shares'] * sell_price * (1 - commission_rate)
                        trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'TAKE_PROFIT', 'exit_reason': 'signal',
                                       'shares': portfolio['shares'], 'price': sell_price, 'value': revenue,
                                       'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                        portfolio.update({'shares': 0, 'cash': portfolio['cash'] + revenue})
                        current_entry_price = 0; highest_price_since_entry = 0
                        stop_loss_price = 0; trailing_stop_price = 0
                        pyramid_count = 0; partial_taken = False; hold_days = 0
                    elif c_exit >= 2.0 and portfolio['shares'] > 1 and not partial_taken and pnl_pct > 0.01:
                        shares_to_sell = portfolio['shares'] / 2.0
                        sell_price = row['close'] * (1 - slippage)
                        revenue = shares_to_sell * sell_price * (1 - commission_rate)
                        trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'PARTIAL_TAKE_PROFIT', 'exit_reason': 'partial',
                                       'shares': shares_to_sell, 'price': sell_price, 'value': revenue,
                                       'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                        portfolio.update({'shares': portfolio['shares'] - shares_to_sell, 'cash': portfolio['cash'] + revenue})
                        stop_loss_price = max(stop_loss_price, current_entry_price)
                        partial_taken = True
                    # #6 タイムストップ（10日超含み損）
                    elif hold_days >= time_stop_days_c and pnl_pct < 0:
                        sell_price = row['close'] * (1 - slippage)
                        revenue = portfolio['shares'] * sell_price * (1 - commission_rate)
                        trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'SELL', 'exit_reason': 'time',
                                       'shares': portfolio['shares'], 'price': sell_price, 'value': revenue,
                                       'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                        portfolio.update({'shares': 0, 'cash': portfolio['cash'] + revenue})
                        current_entry_price = 0; highest_price_since_entry = 0
                        stop_loss_price = 0; trailing_stop_price = 0
                        pyramid_count = 0; partial_taken = False; hold_days = 0
                elif hold_days >= time_stop_days_c and pnl_pct < 0:
                    sell_price = row['close'] * (1 - slippage)
                    revenue = portfolio['shares'] * sell_price * (1 - commission_rate)
                    trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'SELL', 'exit_reason': 'time',
                                   'shares': portfolio['shares'], 'price': sell_price, 'value': revenue,
                                   'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                    portfolio.update({'shares': 0, 'cash': portfolio['cash'] + revenue})
                    current_entry_price = 0; highest_price_since_entry = 0
                    stop_loss_price = 0; trailing_stop_price = 0
                    pyramid_count = 0; partial_taken = False; hold_days = 0

            else:  # TREND / BREAKOUT / NEUTRAL
                exited = False

                # 強トレンド判定: ADX > 28 または EMA slope > 1% (#3 時間減衰 Exit のスキップ条件)
                # numpy/pandas スカラーの曖昧な bool 変換を避けるため明示的に float へ変換する
                try:
                    _adx_val_bt = float(row[_adx_col_bt]) if _adx_col_bt else 0.0
                except (TypeError, ValueError):
                    _adx_val_bt = 0.0
                try:
                    _slope_val_bt = float(row['ema_slope']) if _has_ema_slope else 0.0
                except (TypeError, ValueError):
                    _slope_val_bt = 0.0
                if _adx_val_bt != _adx_val_bt:  # NaN チェック
                    _adx_val_bt = 0.0
                if _slope_val_bt != _slope_val_bt:
                    _slope_val_bt = 0.0
                is_strong_trend = (_adx_val_bt > 28.0) or (_slope_val_bt > 1.0)

                # #1 Chandelier Exit: EMA21構造トレイル（含み益8%超でEMA21割れ）
                # 初動ノイズでの早期キルを防ぐため閾値を 5% → 8% に引き上げ
                if not exited and pnl_pct > 0.08 and 'ema21' in _data.columns and row['close'] < row['ema21']:
                    sell_price = row['close'] * (1 - slippage)
                    revenue = portfolio['shares'] * sell_price * (1 - commission_rate)
                    trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'SELL', 'exit_reason': 'structure',
                                   'shares': portfolio['shares'], 'price': sell_price, 'value': revenue,
                                   'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                    portfolio.update({'shares': 0, 'cash': portfolio['cash'] + revenue})
                    current_entry_price = 0; highest_price_since_entry = 0
                    stop_loss_price = 0; trailing_stop_price = 0
                    pyramid_count = 0; partial_taken = False; hold_days = 0
                    exited = True

                # #2 Rマルチ部分利確（+1R = ATR×2の利益で50%利確）
                if not exited and not partial_taken and portfolio['shares'] > 1 and r_pct > 0 and pnl_pct >= r_pct:
                    shares_to_sell = portfolio['shares'] / 2.0
                    sell_price = row['close'] * (1 - slippage)
                    revenue = shares_to_sell * sell_price * (1 - commission_rate)
                    trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'PARTIAL_TAKE_PROFIT', 'exit_reason': 'partial',
                                   'shares': shares_to_sell, 'price': sell_price, 'value': revenue,
                                   'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                    portfolio.update({'shares': portfolio['shares'] - shares_to_sell, 'cash': portfolio['cash'] + revenue})
                    stop_loss_price = max(stop_loss_price, current_entry_price)
                    partial_taken = True

                # #3 時間減衰Exit（N日保有で+0.5R未満なら手仕舞い）
                # 強トレンド中(ADX>28 or EMA slope>1%)は踊り場でのキルを避けるためスキップ
                elif not exited and hold_days >= time_decay_days and r_pct > 0 and pnl_pct < (0.5 * r_pct) and not is_strong_trend:
                    sell_price = row['close'] * (1 - slippage)
                    revenue = portfolio['shares'] * sell_price * (1 - commission_rate)
                    trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'SELL', 'exit_reason': 'time',
                                   'shares': portfolio['shares'], 'price': sell_price, 'value': revenue,
                                   'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                    portfolio.update({'shares': 0, 'cash': portfolio['cash'] + revenue})
                    current_entry_price = 0; highest_price_since_entry = 0
                    stop_loss_price = 0; trailing_stop_price = 0
                    pyramid_count = 0; partial_taken = False; hold_days = 0
                    exited = True

                # 既存の利確スコアロジック（exit_score）
                elif not exited and 'exit_score' in _data.columns:
                    exit_score = row['exit_score']
                    if pnl_pct >= 0.15:
                        exit_threshold = 2.5; partial_threshold = 1.5
                    elif pnl_pct >= 0.08:
                        exit_threshold = 3.5; partial_threshold = 2.5
                    elif pnl_pct > 0.02:
                        exit_threshold = 4.5; partial_threshold = 99.0
                    else:
                        exit_threshold = 99.0; partial_threshold = 99.0

                    if exit_score >= exit_threshold:
                        sell_price = row['close'] * (1 - slippage)
                        revenue = portfolio['shares'] * sell_price * (1 - commission_rate)
                        trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'TAKE_PROFIT', 'exit_reason': 'signal',
                                       'shares': portfolio['shares'], 'price': sell_price, 'value': revenue,
                                       'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                        portfolio.update({'shares': 0, 'cash': portfolio['cash'] + revenue})
                        current_entry_price = 0; highest_price_since_entry = 0
                        stop_loss_price = 0; trailing_stop_price = 0
                        pyramid_count = 0; partial_taken = False; hold_days = 0
                    elif exit_score >= partial_threshold and portfolio['shares'] > 1 and not partial_taken:
                        shares_to_sell = portfolio['shares'] / 2.0
                        sell_price = row['close'] * (1 - slippage)
                        revenue = shares_to_sell * sell_price * (1 - commission_rate)
                        trades.append({'date': _data.index[i], 'trade_id': trade_id, 'action': 'PARTIAL_TAKE_PROFIT', 'exit_reason': 'partial',
                                       'shares': shares_to_sell, 'price': sell_price, 'value': revenue,
                                       'pnl_pct': round(pnl_pct * 100, 2), 'hold_days': hold_days})
                        portfolio.update({'shares': portfolio['shares'] - shares_to_sell, 'cash': portfolio['cash'] + revenue})
                        stop_loss_price = max(stop_loss_price, current_entry_price)
                        partial_taken = True

        portfolio_values.append(portfolio['cash'] + portfolio['shares'] * row['close'])

    return {'portfolio_values': portfolio_values, 'dates': _data.index, 'trades': trades}

def calculate_performance_metrics(_portfolio_values, _dates):
    if len(_portfolio_values) == 0: return {}
    equity = pd.Series(_portfolio_values, index=_dates)
    initial_capital = getattr(_portfolio_values, 'initial_capital', None)
    if initial_capital is not None:
        equity = pd.concat([pd.Series([initial_capital]), equity], ignore_index=True)
    returns = equity.pct_change().dropna()
    if returns.empty: return {}
    total_return = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
    pv_arr = equity.to_numpy()
    running_max = np.maximum.accumulate(pv_arr)
    max_dd = np.min((pv_arr - running_max) / running_max) * 100 if running_max.any() and (running_max > 0).any() else 0
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
    volatility = returns.std() * np.sqrt(252) * 100
    var_95 = returns.quantile(0.05) * 100
    skew = returns.skew()
    kurt = returns.kurtosis()
    return {'total_return': total_return, 'max_drawdown': max_dd, 'sharpe_ratio': sharpe, 'volatility': volatility, 'var_95': var_95, 'skewness': skew, 'kurtosis': kurt}

ENTRY_ACTIONS = ('BUY', 'PYRAMID_ADD')
FULL_EXIT_ACTIONS = ('SELL', 'STOP_LOSS', 'TRAILING_STOP', 'TAKE_PROFIT')
EXIT_ACTIONS = FULL_EXIT_ACTIONS + ('PARTIAL_TAKE_PROFIT',)


def _streak_lengths(is_win):
    """0 を起点に、連勝 (正) / 連敗 (負) の連続数の推移を返す。"""
    streaks = [0]
    current_streak = 0
    for win in is_win:
        if win:
            current_streak = max(current_streak + 1, 1) if current_streak >= 0 else 1
        else:
            current_streak = min(current_streak - 1, -1) if current_streak <= 0 else -1
        streaks.append(current_streak)
    return streaks


def _exit_breakdown(trades_df):
    """#7 Exit理由別分析（計測基盤）。決済行 1 件ずつの損益率で集計する。"""
    if 'exit_reason' not in trades_df.columns or 'pnl_pct' not in trades_df.columns:
        return None
    exit_trades = trades_df[trades_df['pnl_pct'].notna() & trades_df['exit_reason'].notna()].copy()
    if exit_trades.empty:
        return None
    breakdown = {}
    for reason in exit_trades['exit_reason'].unique():
        r_df = exit_trades[exit_trades['exit_reason'] == reason]
        wins_r = r_df[r_df['pnl_pct'] > 0]
        breakdown[reason] = {
            'count': int(len(r_df)),
            'win_rate': round(len(wins_r) / len(r_df) * 100, 1),
            'avg_pnl_pct': round(float(r_df['pnl_pct'].mean()), 2),
            'avg_hold_days': round(float(r_df['hold_days'].mean()), 1) if 'hold_days' in r_df.columns and r_df['hold_days'].notna().any() else 0,
        }
    return breakdown


def _unclosed_trade_metrics(open_trades):
    return {
        'open_trades': open_trades,
        'total_trades': 0,
        'total_pnl': 0,
        'avg_hold_days': 0,
        'max_hold_days': 0,
        'min_hold_days': 0,
        'win_rate': 0,
        'avg_win': 0,
        'avg_loss': 0,
        'profit_factor': 0,
        'max_win_streak': 0,
        'max_loss_streak': 0,
        'stop_loss_count': 0,
        'trailing_stop_count': 0,
    }


def calculate_trade_metrics(trades_df):
    """取引統計。trade_id 列があれば、ラウンドトリップ (新規 BUY から全決済まで) 単位で集計する。

    1 ラウンドトリップの損益 = 総回収額 (部分利確・全決済の受取) − 総投下資金 (BUY・買い増しの
    支払。手数料とスリッページを含む、value 列の合計)。これは口座残高の増減と一致する。
    全決済に至っていない (最終日に保有中の) ラウンドトリップは統計に含めず、open_trades に件数だけ出す。
    trade_id 列が無い旧形式の DataFrame は、従来どおり BUY と決済を先頭から 1 対 1 で対応させる。
    """
    if trades_df.empty:
        return _unclosed_trade_metrics(0)
    if 'trade_id' not in trades_df.columns or trades_df['trade_id'].isna().all():
        return _calculate_trade_metrics_legacy(trades_df)

    trips = []
    open_trades = 0
    for _, g in trades_df.groupby('trade_id', sort=True):
        entries = g[g['action'].isin(ENTRY_ACTIONS)]
        exits = g[g['action'].isin(EXIT_ACTIONS)]
        full_exits = g[g['action'].isin(FULL_EXIT_ACTIONS)]
        if entries.empty:
            continue
        if full_exits.empty:
            open_trades += 1
            continue
        invested = float(entries['value'].sum())
        recovered = float(exits['value'].sum())
        pnl = recovered - invested
        hold = (pd.to_datetime(full_exits['date'].iloc[-1]) - pd.to_datetime(entries['date'].iloc[0])).days
        trips.append({'pnl': pnl, 'ret': pnl / invested if invested > 0 else 0.0, 'hold_days': hold})

    if not trips:
        return _unclosed_trade_metrics(open_trades)

    holds = [t['hold_days'] for t in trips]
    metrics = {
        'avg_hold_days': np.mean(holds),
        'max_hold_days': np.max(holds),
        'min_hold_days': np.min(holds),
    }
    wins = [t for t in trips if t['pnl'] > 0]
    losses = [t for t in trips if t['pnl'] <= 0]
    total_profit = sum(t['pnl'] for t in wins)
    total_loss = abs(sum(t['pnl'] for t in losses))
    metrics['total_trades'] = len(trips)
    metrics['win_rate'] = len(wins) / len(trips) * 100
    metrics['avg_win'] = np.mean([t['ret'] for t in wins]) * 100 if wins else 0
    metrics['avg_loss'] = np.mean([t['ret'] for t in losses]) * 100 if losses else 0
    metrics['profit_factor'] = total_profit / total_loss if total_loss > 0 else float('inf') if total_profit > 0 else 0
    streaks = _streak_lengths([t['pnl'] > 0 for t in trips])
    metrics['max_win_streak'] = max(streaks)
    metrics['max_loss_streak'] = abs(min(streaks))
    metrics['stop_loss_count'] = len(trades_df[trades_df['action'] == 'STOP_LOSS'])
    metrics['trailing_stop_count'] = len(trades_df[trades_df['action'] == 'TRAILING_STOP'])
    metrics['total_pnl'] = sum(t['pnl'] for t in trips)
    metrics['open_trades'] = open_trades
    if (breakdown := _exit_breakdown(trades_df)):
        metrics['exit_breakdown'] = breakdown
    return metrics


def _calculate_trade_metrics_legacy(trades_df):
    """trade_id 列が無い旧形式用。BUY と決済を先頭から 1 対 1 で対応させる (買い増し・部分利確は考慮しない)。"""
    buys = trades_df[trades_df['action'] == 'BUY']
    # #7 TAKE_PROFIT を売り一覧に追加（従来のバグ修正）
    sells = trades_df[trades_df['action'].isin(FULL_EXIT_ACTIONS)]

    if sells.empty:
        return _unclosed_trade_metrics(len(buys))
    if buys.empty: return {}

    min_len = min(len(buys), len(sells))

    hold_periods = []
    trade_returns = []
    for i in range(min_len):
        buy_date = pd.to_datetime(buys.iloc[i]['date'])
        sell_date = pd.to_datetime(sells.iloc[i]['date'])
        hold_periods.append((sell_date - buy_date).days)
        buy_price = buys.iloc[i]['price']
        sell_price = sells.iloc[i]['price']
        if buy_price > 0:
            trade_returns.append((sell_price - buy_price) / buy_price)

    if not hold_periods: return {}

    metrics = {
        'avg_hold_days': np.mean(hold_periods),
        'max_hold_days': np.max(hold_periods),
        'min_hold_days': np.min(hold_periods),
    }

    if trade_returns:
        wins = [r for r in trade_returns if r > 0]
        losses = [r for r in trade_returns if r <= 0]
        total_trades = len(trade_returns)
        metrics['total_trades'] = total_trades
        metrics['win_rate'] = len(wins) / total_trades * 100 if total_trades > 0 else 0
        metrics['avg_win'] = np.mean(wins) * 100 if wins else 0
        metrics['avg_loss'] = np.mean(losses) * 100 if losses else 0
        total_profit = sum(wins) if wins else 0
        total_loss = abs(sum(losses)) if losses else 0
        metrics['profit_factor'] = total_profit / total_loss if total_loss > 0 else float('inf') if total_profit > 0 else 0
        streaks = _streak_lengths([r > 0 for r in trade_returns])
        metrics['max_win_streak'] = max(streaks)
        metrics['max_loss_streak'] = abs(min(streaks))
        metrics['stop_loss_count'] = len(trades_df[trades_df['action'] == 'STOP_LOSS'])
        metrics['trailing_stop_count'] = len(trades_df[trades_df['action'] == 'TRAILING_STOP'])

    if (breakdown := _exit_breakdown(trades_df)):
        metrics['exit_breakdown'] = breakdown

    return metrics
