import numpy as np
import pandas as pd
import pytest

from studies import inverse_pair_study as study


def history(dates, signals, strategy=study.STRATEGIES[0]):
    return pd.DataFrame({"signal_date": dates, "ticker": "SOXS", "strategy": strategy, "signal": signals})


def test_onset_needs_observed_previous_trading_session():
    sessions = pd.bdate_range("2026-11-06", periods=9, name="Date")
    rows = history(sessions.delete(4), ["SELL", "SELL", "HOLD", "SELL", "SELL", "SELL", "BUY", "SELL"])
    assert study.sell_onsets(rows, sessions).signal_date.tolist() == sessions[[3, 8]].tolist()


def test_source_boundary_and_either_signal_deduplication():
    sessions = pd.bdate_range("2026-11-05", periods=5)
    backfill = history(sessions[:3], ["HOLD", "SELL", "SELL"])
    live = pd.concat([history(sessions[1:], ["HOLD", "HOLD", "SELL", "SELL"], strategy)
                      for strategy in study.STRATEGIES])
    combined, live_onsets = study.combine_sources(backfill, live, sessions)
    assert combined.signal_date.tolist() == sessions[[1, 3, 3]].tolist()
    assert len(live_onsets) == 2
    pooled = study.with_either(combined)
    assert pooled.loc[pooled.strategy == study.EITHER, "signal_date"].tolist() == sessions[[1, 3]].tolist()


def test_daily_plan_enters_next_session_and_requires_complete_horizon():
    sessions = pd.bdate_range("2026-08-03", periods=50)
    prices = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}, index=sessions)
    prices.loc[sessions[22], ["open", "high", "low", "close"]] = [90, 96, 89, 94]
    daily = study.collect_daily({ticker: prices for pairs in study.PAIRS.values() for ticker in pairs.values()},
                                sessions[20], sessions[-1])
    pair = daily[(daily.kind == "レバ") & (daily.ticker == "SOXS") & (daily.horizon == 20)].set_index("signal_date")
    trade = pair.loc[sessions[20]]
    assert trade.entry_date == sessions[21]
    assert trade.stop == 96
    assert (trade.exit_date, trade.exit, trade.reason) == (sessions[22], 90, "stop")
    assert trade.horizon_end == sessions[40]
    assert pair.index.max() == sessions[29]


def test_summary_weights_dates_equally_and_matches_ticker_baseline():
    dates = pd.bdate_range("2026-11-02", periods=4)
    daily = pd.DataFrame({"signal_date": dates[[0, 0, 1, 1, 2, 2]],
                          "ticker": ["SOXS", "SQQQ"] * 3,
                          "ret_pct": [12.0, 100.0, 0.0, 50.0, 0.0, 0.0]})
    onsets = pd.DataFrame({"signal_date": dates[[0, 0, 1, 3]], "ticker": ["SOXS", "SQQQ", "SOXS", "SOXS"]})
    result = study.summarize(daily, onsets, cost=0.1)
    assert (result["onsets"], result["trades"], result["tickers"], result["days"]) == (4, 3, 2, 2)
    assert (result["multi_days"], result["peak"]) == (1, 2)
    assert result["gross_pp"] == pytest.approx(((8 + 50) / 2 - 4) / 2)
    assert result["net_pp"] < result["gross_pp"]
    assert np.isnan(result["net_lo"])
    np.testing.assert_allclose(study.date_ci(np.full(5, 3.0)), [3.0, 3.0])


def test_is_does_not_use_prices_from_oos():
    dates = pd.to_datetime(["2024-12-10", "2024-12-30", "2025-01-02"])
    daily = pd.DataFrame({"signal_date": dates, "ticker": "SOXS", "kind": "レバ", "horizon": 10,
                          "regime": "上昇", "ret_pct": [5.0, 9.0, 1.0],
                          "horizon_end": pd.to_datetime(["2024-12-24", "2025-01-15", "2025-01-16"])})
    events = history(dates, ["SELL"] * 3).assign(regime="上昇")
    report = study.report(daily, events, events.iloc[:0], dates[0], dates[-1], 0.1)
    rule = report[(report.kind == "レバ") & (report.horizon == 10) & (report.strategy == study.EITHER)]
    scoped = rule[rule.scope.isin(["IS", "OOS"])].set_index("scope")
    assert scoped.loc["IS", ["onsets", "trades", "baseline_trades", "gross_pct"]].tolist() == [2, 1, 1, 5.0]
    assert scoped.loc["OOS", ["onsets", "trades", "baseline_trades", "gross_pct"]].tolist() == [1, 1, 1, 1.0]
