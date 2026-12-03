"""タスク 5-4: インバース SELL onset から対応ロングを買う検証。

リポジトリ直下で: python -m studies.inverse_pair_study --price-through 2026-12-02
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import swing


ROOT = Path(__file__).resolve().parents[1]
PAIRS = {
    "レバ": {"SOXS": "SOXL", "SQQQ": "TQQQ", "SPXS": "UPRO"},
    "非レバ": {"SOXS": "SMH", "SQQQ": "QQQ", "SPXS": "SPY"},
}
STRATEGIES = ("トレンドフォロー", "逆張り")
EITHER = "SELLいずれか"
HORIZONS = (10, 20)
COST = 0.1
IS_END, OOS_START = pd.Timestamp("2024-12-31"), pd.Timestamp("2025-01-01")
LIVE_START, LIVE_END = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-30")
KEY = ["signal_date", "ticker", "strategy"]
OHLC = ["open", "high", "low", "close"]


def load_history(path):
    history = pd.read_csv(path, usecols=[*KEY, "signal"], parse_dates=["signal_date"])
    return history.loc[
        history.ticker.isin(PAIRS["レバ"]) & history.strategy.isin(STRATEGIES)
    ].drop_duplicates(KEY, keep="last")


def fetch_prices(first, through):
    from swing_study import fetch_all

    warmup = first - pd.Timedelta(days=90)
    tickers = [ticker for pairs in PAIRS.values() for ticker in pairs.values()]
    years = (date.today() - warmup.date()).days / 365.25
    downloaded = fetch_all(tickers, max(years, 0), cache=None)
    prices = {}
    for ticker in tickers:
        if ticker not in downloaded:
            raise ValueError(f"Yahoo 日足を取得できません: {ticker}")
        data = downloaded[ticker].loc[warmup:through, OHLC]
        if (data.empty or not data.index.is_unique or not data.index.is_monotonic_increasing
                or data.index[-1] != through or (data.index < first).sum() < 20
                or not np.isfinite(data.to_numpy()).all() or (data <= 0).any().any()):
            raise ValueError(f"Yahoo 日足の期間または OHLC が不完全です: {ticker}")
        if prices and not data.index.equals(next(iter(prices.values())).index):
            raise ValueError(f"Yahoo 日足の営業日が他銘柄と一致しません: {ticker}")
        prices[ticker] = data
    return prices


def sell_onsets(history, sessions):
    """直前営業日の観測が欠ける日、先頭の SELL、連続 SELL は onset にしない。"""
    parts = []
    for _, group in history.groupby(["ticker", "strategy"]):
        signal = group.set_index("signal_date").signal.reindex(sessions)
        dates = signal.index[signal.eq("SELL") & signal.shift().isin(["BUY", "HOLD"])]
        parts.append(group.loc[group.signal_date.isin(dates), KEY])
    return pd.concat(parts, ignore_index=True) if parts else history[KEY].copy()


def combine_sources(backfill, live, sessions):
    backfill_onsets = sell_onsets(backfill, sessions)
    live_onsets = sell_onsets(live, sessions)
    combined = pd.concat([backfill_onsets, live_onsets[live_onsets.signal_date > backfill.signal_date.max()]],
                         ignore_index=True)
    return combined, live_onsets


def with_either(onsets):
    either = onsets.drop_duplicates(["signal_date", "ticker"]).assign(strategy=EITHER)
    return pd.concat([onsets, either], ignore_index=True)


def market_regimes(prices):
    labels = {}
    for inverse, ticker in PAIRS["非レバ"].items():
        close = prices[ticker].close.rename_axis("signal_date")
        labels[inverse] = pd.Series(np.where(close > close.shift(20), "上昇", "下落・横ばい"),
                                    index=close.index)
    return pd.DataFrame(labels).rename_axis(columns="ticker").stack().rename("regime").reset_index()


def collect_daily(prices, first, last):
    parts = []
    for kind, pairs in PAIRS.items():
        for inverse, ticker in pairs.items():
            data = prices[ticker]
            bars = np.flatnonzero((data.index >= first) & (data.index <= last))
            for horizon in HORIZONS:
                daily = swing.simulate_plan(data, bars, stop_atr_mult=2.0, max_hold_days=horizon)
                expiry = data.index.to_series().shift(-horizon)
                parts.append(daily.assign(kind=kind, ticker=inverse, horizon=horizon,
                                          horizon_end=daily.signal_date.map(expiry)))
    return pd.concat(parts, ignore_index=True)


def date_ci(values, reps=10_000):
    if len(values) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(values), (reps, len(values)))
    return np.percentile(values[draws].mean(axis=1), [2.5, 97.5])


def summarize(daily, onsets, cost):
    """銘柄・期間・局面ごとの基準を引き、同日のペアを等分した日付平均を推定。"""
    daily = daily.assign(baseline=daily.groupby("ticker").ret_pct.transform("mean"))
    trades = onsets.merge(daily, on=["signal_date", "ticker"], validate="one_to_one")
    trades["net"] = swing.net_ret_pct(trades.ret_pct, cost)
    trades["gross_edge"] = trades.ret_pct - trades.baseline
    trades["net_edge"] = trades.net - trades.baseline
    days = trades.groupby("signal_date")
    counts = days.size()
    means = days[["ret_pct", "baseline", "net", "gross_edge", "net_edge"]].mean()
    gross_low, gross_high = date_ci(means.gross_edge.to_numpy())
    net_low, net_high = date_ci(means.net_edge.to_numpy())
    return {
        "onsets": len(onsets), "trades": len(trades), "tickers": trades.ticker.nunique(), "days": len(days),
        "multi_days": int((counts > 1).sum()), "peak": int(counts.max()) if len(counts) else 0,
        "top5_pct": 100 * counts.nlargest(5).sum() / len(trades) if len(trades) else np.nan,
        "baseline_trades": len(daily), "gross_pct": means.ret_pct.mean(), "base_pct": means.baseline.mean(),
        "net_pct": means.net.mean(), "gross_pp": means.gross_edge.mean(), "net_pp": means.net_edge.mean(),
        "gross_lo": gross_low, "gross_hi": gross_high, "net_lo": net_low, "net_hi": net_high,
    }


def report(daily, onsets, live, first, last, cost):
    scopes = [("全期間", first, last), ("IS", first, IS_END), ("OOS", OOS_START, last)]
    scopes += [(str(year), pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31"))
               for year in range(first.year, last.year + 1)]
    scopes += [("ライブ10–11月", LIVE_START, LIVE_END)]
    rows = []
    for label, start, end in scopes:
        scoped_daily = daily[daily.signal_date.between(start, end)]
        if label == "IS":
            scoped_daily = scoped_daily[scoped_daily.horizon_end <= end]
        events = live if label == "ライブ10–11月" else onsets
        events = with_either(events[events.signal_date.between(start, end)])
        for regime in ("全局面", "上昇", "下落・横ばい") if label in {"全期間", "ライブ10–11月"} else ("全局面",):
            baseline = scoped_daily if regime == "全局面" else scoped_daily[scoped_daily.regime == regime]
            for kind in PAIRS:
                for horizon in HORIZONS:
                    subset = baseline[(baseline.kind == kind) & (baseline.horizon == horizon)]
                    for strategy in (*STRATEGIES, EITHER):
                        selected = events[events.strategy == strategy]
                        if regime != "全局面":
                            selected = selected[selected.regime == regime]
                        rows.append({"scope": label, "regime": regime, "kind": kind, "horizon": horizon,
                                     "strategy": strategy, **summarize(subset, selected, cost)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--price-through", type=date.fromisoformat, required=True,
                        help="Yahoo 価格の最終確定営業日、当日を含む (YYYY-MM-DD)")
    parser.add_argument("--cost", type=float, default=COST, help="片道コスト (%%)")
    args = parser.parse_args()
    if not 0 <= args.cost < 100:
        parser.error("片道コストは 0 以上 100 未満で指定してください")
    through = pd.Timestamp(args.price_through)
    backfill = load_history(ROOT / "results/signals_history_backfill.csv")
    live = load_history(ROOT / "results/signals_history.csv")
    first, last = backfill.signal_date.min(), max(backfill.signal_date.max(), live.signal_date.max())
    if through < last:
        parser.error(f"--price-through は履歴の最終日 {last.date()} 以降を指定してください")
    try:
        prices = fetch_prices(first, through)
    except (KeyError, ValueError) as error:
        parser.exit(1, f"価格取得・検証に失敗したため集計しません: {error}\n")
    sessions = prices["SPY"].index
    combined, live_onsets = combine_sources(backfill, live, sessions)
    regimes = market_regimes(prices)
    combined = combined.merge(regimes, on=["signal_date", "ticker"])
    live_onsets = live_onsets.merge(regimes, on=["signal_date", "ticker"])
    daily = collect_daily(prices, first, last).merge(regimes, on=["signal_date", "ticker"])
    print(f"シグナル日 {first.date()}〜{last.date()} / 価格最終日 {through.date()} / 片道 {args.cost:g}%",
          file=sys.stderr)
    for name, history in (("バックフィル", backfill), ("ライブ", live)):
        off_calendar = history.loc[~history.signal_date.isin(sessions), "signal_date"]
        print(f"{name}: {history.signal_date.nunique()} 日、Yahoo 営業日外 {off_calendar.nunique()} 日",
              file=sys.stderr)
    print(report(daily, combined, live_onsets, first, last, args.cost).to_csv(index=False, float_format="%.4f"),
          end="")


if __name__ == "__main__":
    main()
