"""シグナルのプレフィックス不変性、約定モード、取引集計を検証する。

close モードの golden は従来の約定明細と、同じバーの約定を反映した資産額を保持する。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtester import backtest_strategy, calculate_performance_metrics, calculate_trade_metrics
from test_signal_gates import default_params, make_ohlcv, run_signals

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "backtest_close_golden.json").read_text())
STRATEGIES = ("トレンドフォロー", "逆張り", "レジーム切替", "押し目候補")
SIZINGS = {
    "固定リスク率 (Volatility Adjusted)": {'target_risk': 0.02, 'max_position_ratio': 0.9},
    "固定ポートフォリオ比率": {'fixed_ratio': 0.5},
}


def golden_frame(seed):
    rng = np.random.default_rng(seed)
    return make_ohlcv(100 * np.cumprod(1 + rng.normal(0.0012, 0.02, 700)))


@pytest.mark.parametrize('strategy, seed', [
    ('トレンドフォロー', 5), ('逆張り', 2), ('レジーム切替', 5), ('押し目候補', 3),
])
def test_signals_are_invariant_to_extending_the_input(strategy, seed):
    raw = golden_frame(seed).iloc[:240]
    params = default_params(long_window=200)
    columns = ['raw_signal', 'composite_signal']
    full = run_signals(raw, params, strategy)[columns]
    assert full['composite_signal'].eq('BUY').any()
    for k in range(len(raw)):
        prefix = run_signals(raw.iloc[:k], params, strategy)[columns]
        expected = full.loc[full.index < raw.index[k]]
        pd.testing.assert_frame_equal(prefix, expected, obj=f"{strategy}, k={k}")


def test_weekly_filter_starts_with_the_fortieth_completed_week():
    dates = pd.bdate_range('2025-01-06', periods=206)
    closes = np.linspace(100, 80, len(dates))
    closes[204:] = 130  # 41 週目の金曜に週足が上向く。
    raw = make_ohlcv(closes).set_axis(dates)
    result = run_signals(raw, default_params(long_window=200), 'トレンドフォロー')
    weekly_up = result['weekly_trend_up']
    assert weekly_up.loc[:dates[199]].all()  # 40 週目の金曜までは準備期間。
    assert not weekly_up.loc[dates[200]:dates[204]].any()
    assert weekly_up.loc[dates[205]]  # 金曜の終値は翌週から使用する。


def normalize(trades):
    return [{k: (None if v is None else (str(v) if k == 'date' else v)) for k, v in t.items() if k != 'trade_id'}
            for t in trades]


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("sizing", list(SIZINGS))
@pytest.mark.parametrize("explicit_mode", [False, True])
def test_close_mode_matches_golden(seed, strategy, sizing, explicit_mode):
    data = run_signals(golden_frame(seed), default_params(), strategy)
    kwargs = {"execution_mode": "close"} if explicit_mode else {}
    result = backtest_strategy("x", data, 10000, 0.001, 0.0005, sizing, SIZINGS[sizing], strategy, 0.06, **kwargs)
    expected = GOLDEN[f"{seed}|{strategy}|{sizing}"]
    assert result['portfolio_values'] == expected['portfolio_values']
    assert normalize(result['trades']) == expected['trades']


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_trade_id_increments_on_buy_and_is_shared_until_flat(strategy):
    data = run_signals(golden_frame(3), default_params(), strategy)
    trades = backtest_strategy("x", data, 10000, 0.001, 0.0005, "固定リスク率 (Volatility Adjusted)",
                               SIZINGS["固定リスク率 (Volatility Adjusted)"], strategy, 0.06)['trades']
    assert trades
    current, shares = 0, 0.0
    for t in trades:
        if t['action'] == 'BUY':
            assert shares == pytest.approx(0, abs=1e-9)
            current += 1
            shares = t['shares']
        elif t['action'] == 'PYRAMID_ADD':
            shares += t['shares']
        elif t['action'] == 'PARTIAL_TAKE_PROFIT':
            shares -= t['shares']
        else:
            shares = 0.0
        assert t['trade_id'] == current


def test_unknown_execution_mode_is_rejected():
    data = run_signals(golden_frame(1), default_params(), "トレンドフォロー")
    with pytest.raises(ValueError):
        backtest_strategy("x", data, 10000, 0.001, 0.0005, "固定ポートフォリオ比率", {'fixed_ratio': 0.5},
                          "トレンドフォロー", 0.06, execution_mode="open")


def test_next_open_requires_open_and_low_columns():
    data = run_signals(golden_frame(1), default_params(), "トレンドフォロー").drop(columns=["open"])
    with pytest.raises(ValueError):
        backtest_strategy("x", data, 10000, 0.001, 0.0005, "固定ポートフォリオ比率", {'fixed_ratio': 0.5},
                          "トレンドフォロー", 0.06, execution_mode="next_open")


# ---------------------------------------------------------------------------
# 手組みのシナリオ: ピラミッディング + 部分利確 + 損切り + 最終日の保有
# ---------------------------------------------------------------------------
COMMISSION, SLIPPAGE = 0.001, 0.0005
FIXED_RATIO = {'fixed_ratio': 0.5}


def scenario_frame(bars):
    """bars: (open, high, low, close, signal) の並び。ATR=1・ボラティリティ=2% 固定。"""
    o, h, l, c, sig = zip(*bars)
    return pd.DataFrame({
        'open': o, 'high': h, 'low': l, 'close': c,
        'volatility': 0.02, 'atr': 1.0, 'composite_signal': sig,
    }, index=pd.bdate_range("2025-01-06", periods=len(bars)))


def flat(close, signal="HOLD"):
    return (close, close + 0.5, close - 0.5, close, signal)


# 1 本目: BUY → 買い増し → 部分利確 → SELL。2 本目: BUY → 損切り。3 本目: 最終日まで保有 (未決済)
CLOSE_SCENARIO = [
    flat(100, "BUY"),   # 0: 新規 BUY
    flat(101),          # 1
    flat(107, "BUY"),   # 2: +7% で買い増し (しきい値 6%)
    flat(108),          # 3: +1R 超 → 部分利確
    flat(110, "SELL"),  # 4: 全決済
    flat(100),          # 5
    flat(100, "BUY"),   # 6: 新規 BUY
    flat(99),           # 7
    flat(96),           # 8: 終値 ≤ 損切り (98) → STOP_LOSS
    flat(100),          # 9
    flat(100, "BUY"),   # 10: 新規 BUY → 最終日まで保有
    flat(101),          # 11
]


def run_scenario(bars, mode="close", *, commission=COMMISSION, slippage=SLIPPAGE):
    data = scenario_frame(bars)
    result = backtest_strategy("x", data, 10000, commission, slippage, "固定ポートフォリオ比率", FIXED_RATIO,
                               "トレンドフォロー", 0.06, execution_mode=mode)
    return result, pd.DataFrame(result['trades'])


def test_scenario_contains_pyramid_and_partial_take_profit():
    _, trades = run_scenario(CLOSE_SCENARIO)
    assert list(trades['action']) == ['BUY', 'PYRAMID_ADD', 'PARTIAL_TAKE_PROFIT', 'SELL', 'BUY', 'STOP_LOSS', 'BUY']
    assert list(trades['trade_id']) == [1, 1, 1, 1, 2, 2, 3]


def test_round_trip_pnl_matches_account_balance_change():
    """決済済みトレードの損益合計 = 口座残高の増減。未決済ポジションは別建てで除外する。"""
    result, trades = run_scenario(CLOSE_SCENARIO)
    metrics = calculate_trade_metrics(trades)

    # 3 本目 (未決済) の投下資金を除いた残高 = 決済済みトレードだけの損益
    open_cost = trades[trades['trade_id'] == 3]['value'].sum()
    open_shares = trades[trades['trade_id'] == 3]['shares'].sum()
    last_close = CLOSE_SCENARIO[-1][3]
    final_equity = result['portfolio_values'][-1]
    closed_pnl = (final_equity - 10000) - (open_shares * last_close - open_cost)
    assert metrics['total_pnl'] == pytest.approx(closed_pnl)

    # 手計算: 1 本目 = 受取 (部分利確 + SELL) − 支払 (BUY + 買い増し)
    t1 = trades[trades['trade_id'] == 1]
    expected_1 = t1[t1['action'].isin(['PARTIAL_TAKE_PROFIT', 'SELL'])]['value'].sum() \
        - t1[t1['action'].isin(['BUY', 'PYRAMID_ADD'])]['value'].sum()
    t2 = trades[trades['trade_id'] == 2]
    expected_2 = t2[t2['action'] == 'STOP_LOSS']['value'].sum() - t2[t2['action'] == 'BUY']['value'].sum()
    assert expected_1 > 0 > expected_2
    assert metrics['total_pnl'] == pytest.approx(expected_1 + expected_2)

    # 取引回数・勝率・PF はラウンドトリップ単位 (決済済み 2 件、未決済 1 件)
    assert metrics['total_trades'] == 2
    assert metrics['open_trades'] == 1
    assert metrics['win_rate'] == pytest.approx(50.0)
    assert metrics['profit_factor'] == pytest.approx(expected_1 / abs(expected_2))
    assert metrics['max_win_streak'] == 1 and metrics['max_loss_streak'] == 1


def test_flat_account_balance_equals_total_pnl():
    """最後に全決済して現金だけになるなら、最終資産 − 初期資本 = トレード損益合計。"""
    result, trades = run_scenario(CLOSE_SCENARIO[:10])
    metrics = calculate_trade_metrics(trades)
    assert metrics['open_trades'] == 0
    assert metrics['total_trades'] == 2
    assert metrics['total_pnl'] == pytest.approx(result['portfolio_values'][-1] - 10000)


@pytest.mark.parametrize('legacy', [False, True])
def test_trade_metrics_count_an_open_trade_without_any_exits(legacy):
    _, trades = run_scenario([flat(100, 'BUY')])
    if legacy:
        trades = trades.drop(columns='trade_id')
    metrics = calculate_trade_metrics(trades)
    assert metrics['open_trades'] == 1
    assert metrics['total_trades'] == 0
    assert (metrics['max_win_streak'], metrics['max_loss_streak']) == (0, 0)


def test_trade_metrics_count_zero_open_trades_for_an_empty_history():
    metrics = calculate_trade_metrics(pd.DataFrame())
    assert metrics['open_trades'] == metrics['total_trades'] == 0


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('exit_price, streaks', [(101, (1, 0)), (99, (0, 1))])
def test_trade_metrics_report_zero_for_the_absent_streak(legacy, exit_price, streaks):
    _, trades = run_scenario([flat(100, 'BUY'), flat(exit_price, 'SELL')], commission=0, slippage=0)
    if legacy:
        trades = trades.drop(columns='trade_id')
    metrics = calculate_trade_metrics(trades)
    assert (metrics['max_win_streak'], metrics['max_loss_streak']) == streaks


def test_legacy_frame_without_trade_id_falls_back_to_one_to_one():
    _, trades = run_scenario(CLOSE_SCENARIO[:10])
    legacy = trades.drop(columns=['trade_id'])
    metrics = calculate_trade_metrics(legacy)
    # 旧方式: BUY (新規のみ) と全決済を先頭から 1 対 1 対応
    assert metrics['total_trades'] == 2
    assert 'total_pnl' not in metrics
    assert 'open_trades' not in metrics


def test_round_trip_metrics_on_randomized_backtests_reconcile():
    for seed in (1, 3):
        data = run_signals(golden_frame(seed), default_params(), "トレンドフォロー")
        result = backtest_strategy("x", data, 10000, 0.001, 0.0005, "固定ポートフォリオ比率", {'fixed_ratio': 0.5},
                                   "トレンドフォロー", 0.06)
        trades = pd.DataFrame(result['trades'])
        metrics = calculate_trade_metrics(trades)
        last = trades['trade_id'].max()
        still_open = not trades[trades['trade_id'] == last]['action'].isin(
            ['SELL', 'STOP_LOSS', 'TRAILING_STOP', 'TAKE_PROFIT']).any()
        n_closed = trades['trade_id'].nunique() - int(still_open)
        assert metrics['total_trades'] == n_closed
        if not still_open:
            assert metrics['total_pnl'] == pytest.approx(result['portfolio_values'][-1] - 10000)


# ---------------------------------------------------------------------------
# next_open: 翌バー始値で買い、安値で損切り判定
# ---------------------------------------------------------------------------
def test_next_open_buys_at_next_bar_open():
    bars = [flat(100, "BUY"), (103, 104, 102.5, 103.5, "HOLD"), flat(104), flat(105)]
    _, trades = run_scenario(bars, "next_open")
    buy = trades.iloc[0]
    assert buy['action'] == 'BUY'
    assert buy['date'] == pd.bdate_range("2025-01-06", periods=4)[1]
    assert buy['price'] == pytest.approx(103 * (1 + SLIPPAGE))


def test_next_open_stop_uses_low_and_fills_at_stop_level():
    # 買値 ≈ 100.05、ATR=1 → 損切り ≈ 98.05。2 本目の安値だけが届き、終値は損切りより上
    bars = [flat(100, "BUY"), (100, 100.5, 99.5, 100, "HOLD"), (100, 100.5, 97.0, 99.5, "HOLD"), flat(100)]
    _, trades = run_scenario(bars, "next_open")
    stop = trades[trades['action'] == 'STOP_LOSS'].iloc[0]
    entry_price = trades.iloc[0]['price']
    assert stop['price'] == pytest.approx((entry_price - 2.0) * (1 - SLIPPAGE))
    # 同じ入力でも close モードは終値が 98 を割らないので損切りされない
    _, close_trades = run_scenario(bars, "close")
    assert 'STOP_LOSS' not in set(close_trades['action'])


def test_next_open_gap_down_fills_at_open():
    bars = [flat(100, "BUY"), flat(100), (95, 96, 94, 95.5, "HOLD"), flat(96)]
    _, trades = run_scenario(bars, "next_open")
    stop = trades[trades['action'] == 'STOP_LOSS'].iloc[0]
    assert stop['price'] == pytest.approx(95 * (1 - SLIPPAGE))


def test_next_open_uses_the_higher_protective_stop():
    bars = [flat(100, 'BUY'), flat(100), flat(104, 'BUY'), (104, 105, 97, 103, 'HOLD')]
    _, trades = run_scenario(bars, 'next_open', commission=0, slippage=0)
    assert list(trades['action']) == ['BUY', 'TRAILING_STOP']
    assert trades.iloc[-1]['price'] == 101


def test_next_open_gap_stop_cancels_the_pending_pyramid_order():
    bars = [flat(100, 'BUY'), flat(100), flat(112, 'BUY'), (107, 108, 97, 105, 'HOLD')]
    _, trades = run_scenario(bars, 'next_open', commission=0, slippage=0)
    assert list(trades['action']) == ['BUY', 'TRAILING_STOP']
    assert trades.iloc[-1]['price'] == 107
    assert trades.iloc[-1]['shares'] == 50


def test_next_open_pyramid_order_precedes_an_intraday_stop():
    bars = [flat(100, 'BUY'), flat(100), flat(112, 'BUY'), (110, 111, 108, 109, 'HOLD')]
    _, trades = run_scenario(bars, 'next_open', commission=0, slippage=0)
    assert list(trades['action']) == ['BUY', 'PYRAMID_ADD', 'TRAILING_STOP']
    assert trades.iloc[-1]['price'] == pytest.approx(109.2)
    assert trades.iloc[-1]['shares'] == pytest.approx(trades.iloc[:2]['shares'].sum())


def test_next_open_stop_does_not_discard_the_new_close_signal():
    bars = [flat(100, 'BUY'), flat(100), (100, 101, 95, 99, 'BUY'), flat(101)]
    result, trades = run_scenario(bars, 'next_open', commission=0, slippage=0)
    assert list(trades['action']) == ['BUY', 'STOP_LOSS', 'BUY']
    assert list(trades['trade_id']) == [1, 1, 2]
    assert trades.iloc[-1]['date'] == result['dates'][-1]
    assert trades.iloc[-1]['price'] == 101


def test_final_bar_intraday_stop_is_reflected_in_equity_and_return():
    bars = [flat(100, 'BUY'), flat(100), (100, 101, 95, 99, 'HOLD')]
    result, trades = run_scenario(bars, 'next_open', commission=0, slippage=0)
    assert result['portfolio_values'] == [10000, 10000, 9900]
    assert trades.iloc[-1]['price'] == 98
    assert calculate_trade_metrics(trades)['total_pnl'] == -100
    metrics = calculate_performance_metrics(result['portfolio_values'], result['dates'])
    assert metrics['total_return'] == pytest.approx(-1)


def test_close_equity_includes_first_bar_entry_and_final_bar_exit_costs():
    result, trades = run_scenario([flat(100, 'BUY'), flat(100, 'SELL')], commission=0.01, slippage=0)
    assert result['portfolio_values'] == [9950, 9900]
    assert calculate_trade_metrics(trades)['total_pnl'] == -100
    metrics = calculate_performance_metrics(result['portfolio_values'], result['dates'])
    assert metrics['total_return'] == pytest.approx(-1)
    assert metrics['max_drawdown'] == pytest.approx(-1)


def test_single_close_bar_return_uses_initial_capital():
    result, _ = run_scenario([flat(100, 'BUY')], commission=0.01, slippage=0)
    metrics = calculate_performance_metrics(result['portfolio_values'], result['dates'])
    assert result['portfolio_values'] == [9950]
    assert metrics['total_return'] == pytest.approx(-0.5)


def test_next_open_stop_on_entry_bar_and_account_reconciles():
    # 買った当日の安値が損切りに届く場合もその日のうちに約定する (swing.simulate_plan と同じ)
    bars = [flat(100, "BUY"), (100, 100.5, 97.5, 99.0, "HOLD"), flat(100), flat(100)]
    result, trades = run_scenario(bars, "next_open")
    assert list(trades['action']) == ['BUY', 'STOP_LOSS']
    assert trades['date'].iloc[0] == trades['date'].iloc[1]
    metrics = calculate_trade_metrics(trades)
    assert metrics['total_pnl'] == pytest.approx(result['portfolio_values'][-1] - 10000)


def test_next_open_signal_on_last_bar_is_not_executed():
    bars = [flat(100), flat(100), flat(100, "BUY")]
    _, trades = run_scenario(bars, "next_open")
    assert trades.empty


def test_next_open_runs_on_real_signals_and_reconciles():
    data = run_signals(golden_frame(3), default_params(), "トレンドフォロー")
    result = backtest_strategy("x", data, 10000, 0.001, 0.0005, "固定ポートフォリオ比率", {'fixed_ratio': 0.5},
                               "トレンドフォロー", 0.06, execution_mode="next_open")
    trades = pd.DataFrame(result['trades'])
    assert not trades.empty
    assert trades['trade_id'].is_monotonic_increasing
    assert all(np.isfinite(result['portfolio_values']))
