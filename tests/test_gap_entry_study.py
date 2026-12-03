"""タスク 5-3 の発注ルールと比較集計。ネットワークは使わない。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies"))

import gap_entry_study as ges  # noqa: E402
import swing  # noqa: E402


def _flat(n=40):
    idx = pd.bdate_range("2022-01-03", periods=n)
    return pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0}, index=idx)


def _random_ohlc(n=60, seed=0):
    rng = np.random.default_rng(seed)
    close = 50.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + rng.random(n) * 0.01)
    low = np.minimum(open_, close) * (1 - rng.random(n) * 0.01)
    idx = pd.bdate_range("2021-01-04", periods=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def test_next_open_matches_simulate_plan():
    prices = _random_ohlc()
    bars = [20, 25, 30, 55]  # 55 は 10 日後が系列の外
    got = ges.simulate_entries(prices, bars, "next_open")
    exp = swing.simulate_plan(prices, bars, ges.STOP_ATR_MULT, ges.MAX_HOLD_DAYS)
    assert len(got) == len(exp) == 3
    assert got["filled"].all()
    for col in ("entry", "stop", "exit", "ret_pct", "r_multiple"):
        assert got[col].to_numpy() == pytest.approx(exp[col].to_numpy())
    assert got["reason"].tolist() == exp["reason"].tolist()
    assert [pd.Timestamp(x).date() for x in got["signal_date"]] == [pd.Timestamp(x).date() for x in exp["signal_date"]]


def test_gap_rules_on_flat_market():
    prices = _flat()
    prices.iloc[21, prices.columns.get_loc("open")] = 100.8
    prices.iloc[21, prices.columns.get_loc("high")] = 101.0
    assert swing.atr_series(prices).iloc[20] == pytest.approx(1.0)
    bars = [20]

    nxt = ges.simulate_entries(prices, bars, "next_open")
    skip = ges.simulate_entries(prices, bars, "skip_gap")
    lim0 = ges.simulate_entries(prices, bars, "limit_0")
    lim25 = ges.simulate_entries(prices, bars, "limit_025")

    assert nxt["filled"].all() and nxt["entry"].iloc[0] == pytest.approx(100.8)
    assert not skip["filled"].any() and np.isnan(skip["ret_pct"].iloc[0])
    # 安値 99.5 が終値 100 にも 99.75 にも届く。寄りは上なので指値で約定し、10 日目の終値 100 で終わる。
    assert lim0["entry"].iloc[0] == pytest.approx(100.0)
    assert lim0["ret_pct"].iloc[0] == pytest.approx(0.0)
    assert lim0["reason"].iloc[0] == "time"
    assert lim25["entry"].iloc[0] == pytest.approx(99.75)
    assert lim25["ret_pct"].iloc[0] == pytest.approx(100.0 * (100.0 / 99.75 - 1.0))
    assert lim25["reason"].iloc[0] == "time"


def test_skip_boundary_is_strict_and_limit_uses_open_when_gapped_through():
    assert ges.resolve_entry("skip_gap", 100.5, 99.0, 100.0, 1.0) == pytest.approx(100.5)
    assert ges.resolve_entry("skip_gap", 100.5 + 1e-6, 99.0, 100.0, 1.0) is None
    # 寄りが指値より下なら始値約定。安値が指値の上なら見送り。
    assert ges.resolve_entry("limit_025", 99.0, 98.0, 100.0, 1.0) == pytest.approx(99.0)
    assert ges.resolve_entry("limit_0", 101.0, 100.2, 100.0, 1.0) is None
    assert ges.resolve_entry("limit_0", 101.0, 100.0, 100.0, 1.0) == pytest.approx(100.0)


def test_stop_on_entry_day_matches_simulate_plan():
    prices = _flat()
    prices.iloc[21, prices.columns.get_loc("low")] = 97.0
    got = ges.simulate_entries(prices, [20], "next_open").iloc[0]
    exp = swing.simulate_plan(prices, [20], 2.0, 10).iloc[0]
    assert got["reason"] == exp["reason"] == "stop"
    assert got["exit"] == pytest.approx(98.0)
    assert got["ret_pct"] == pytest.approx(-2.0) == pytest.approx(exp["ret_pct"])


def test_gap_buckets_follow_preregistered_edges():
    gaps = pd.Series([-1.0, -0.25, -0.1, 0.0, 0.25, 0.5, 0.5 + 1e-9])
    labels = list(ges.gap_bucket(gaps).astype(str))
    assert labels == [
        "(−∞, −0.25]", "(−∞, −0.25]",
        "(−0.25, 0]", "(−0.25, 0]",
        "(0, 0.5]", "(0, 0.5]",
        "(0.5, +∞)",
    ]


def test_calendar_midpoint_is_not_the_trade_count_median():
    # 件数は終盤に寄っていても、中点は初日と最終日の真ん中。
    dates = [pd.Timestamp("2022-01-03")] + [pd.Timestamp("2024-01-03")] * 9
    mid = ges.calendar_midpoint(dates)
    assert mid == pd.Timestamp("2022-01-03") + (pd.Timestamp("2024-01-03") - pd.Timestamp("2022-01-03")) / 2
    assert mid < pd.Timestamp("2024-01-03")


def test_judge_rule_keeps_the_preregistered_bar():
    good = dict(edge=1.0, edge_lo=0.2, base_edge=-0.5, n=40, n_tickers=12,
                n_is=20, n_oos=20, edge_is=0.4, edge_oos=1.2, net_edge=0.5, net_lo=0.1)
    assert ges.judge_rule(**good) == "採用推奨"
    assert ges.judge_rule(**{**good, "edge_lo": -0.1}) == "不採用"
    assert ges.judge_rule(**{**good, "edge": -0.2}) == "不採用"
    assert ges.judge_rule(**{**good, "edge": 0.1, "base_edge": 0.2, "edge_lo": 0.05}) == "不採用"
    assert ges.judge_rule(**{**good, "edge_oos": -0.1}) == "判断保留"
    assert ges.judge_rule(**{**good, "net_lo": -0.01}) == "判断保留"
    assert ges.judge_rule(**{**good, "n": 29}) == "判断保留"
    assert ges.judge_rule(**{**good, "n_tickers": 9}) == "判断保留"
    assert ges.judge_rule(**{**good, "n_is": 19}) == "判断保留"
    assert ges.overall_verdict(["基準", "不採用", "不採用", "不採用"]) == "不採用"
    assert ges.overall_verdict(["基準", "判断保留", "不採用"]) == "判断保留"
    assert ges.overall_verdict(["基準", "不採用", "採用推奨"]) == "採用推奨"


def test_summarize_rule_excess_is_return_minus_same_ticker_baseline():
    df = pd.DataFrame({
        "signal_date": [pd.Timestamp("2023-01-03"), pd.Timestamp("2023-01-03")],
        "ret_pct": [5.0, np.nan],
        "filled": [True, False],
        "ticker": ["AAA", "AAA"],
        "ticker_class": ["plain", "plain"],
        "gap_atr": [0.1, 1.2],
        "r_multiple": [0.4, np.nan],
        "mode": ["skip_gap", "skip_gap"],
    })
    out = ges.summarize_rule(
        df, pd.Series({"AAA": 1.0}), pd.Timestamp("2023-06-01"),
        base_edge=-0.5, judge=True, reps=50, seed=0,
    )
    assert out["n_eligible"] == 2 and out["n"] == 1
    assert out["fill_rate"] == pytest.approx(50.0)
    assert out["edge"] == pytest.approx(4.0)
    assert out["edge_lo"] == pytest.approx(4.0) and out["edge_hi"] == pytest.approx(4.0)
    assert out["verdict"] == "判断保留"  # 差はプラスだが 1 件


def _rule(mode, verdict, edge=-0.4):
    return {
        "mode": mode, "label": ges.RULE_LABEL[mode], "n_eligible": 10, "n": 10, "fill_rate": 100.0,
        "n_tickers": 8, "n_days": 7, "win_rate": 50.0, "avg": 0.2, "avg_r": 0.0, "avg_gap": 0.1,
        "edge": edge, "edge_lo": -0.5, "edge_hi": 0.3,
        "net_edge": edge - 0.2, "net_lo": -0.7, "net_hi": 0.1,
        "net_high_edge": edge - 1.0, "net_high_lo": -1.5, "net_high_hi": -0.2,
        "n_is": 5, "n_is_tickers": 4, "edge_is": edge, "is_lo": -0.8,
        "n_oos": 5, "n_oos_tickers": 4, "edge_oos": edge, "oos_lo": -0.8,
        "top_ticker": "NVDA", "top_share": 0.3, "long_lev_share": 0.2, "verdict": verdict,
    }


def _result(adopted):
    rules = [
        _rule("next_open", "基準", edge=-0.5),
        _rule("skip_gap", "採用推奨" if "skip_gap" in adopted else "不採用", edge=0.4),
        _rule("limit_0", "採用推奨" if "limit_0" in adopted else "不採用", edge=0.2),
        _rule("limit_025", "不採用", edge=-0.1),
    ]
    return {
        "meta": {
            "asof": "2026-12-03", "n_universe": 27, "n_plain": 20, "n_long_lev": 7,
            "n_eligible": 10, "start": "2022-03-15", "end": "2026-11-20", "mid": "2024-07-18",
            "reps": 2000, "seed": 0, "python": "3.11",
        },
        "daily": {"n": 100, "avg": 1.0, "win_rate": 50.0, "n_tickers": 27},
        "rules": rules,
        "gaps": [{
            "bucket": label, "n": 1, "n_tickers": 1, "n_days": 1, "win_rate": 50.0,
            "avg": 0.1, "avg_lo": 0.0, "avg_hi": 0.2, "edge": 0.0, "edge_lo": -0.1, "edge_hi": 0.1,
            "avg_gap": 0.0,
        } for label in ges.GAP_LABELS],
        "gap_dist": {"n": 4, "mean": 0.1, "p10": -0.4, "p50": 0.05, "p90": 0.8, "share_above_half": 0.25},
        "conclusion": "採用推奨" if adopted else "不採用",
        "adopted_modes": list(adopted),
    }


def test_report_mentions_a_production_diff_only_when_a_rule_is_adopted():
    rejected = ges.render_report(_result([]))
    assert "不採用" in rejected
    assert "skip_above" not in rejected
    assert "指値上限の表示は足さない" in rejected
    assert "NVDA" in rejected  # 25% 以上の集中は注意に残す

    adopted = ges.render_report(_result(["skip_gap"]))
    assert "skip_above" in adopted
    assert "超えたら成行を見送る" in adopted
    assert "本番には入れていない" in adopted
    assert "limit_price" not in adopted
