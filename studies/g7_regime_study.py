#!/usr/bin/env python3
"""タスク 5-1: G7（plain トレンド SELL 禁止）の下落レジーム条件付き解除（G7改）検証。

事前登録 (docs/signal_accuracy_2026-07.md, 2026-12-01) との整合:
- ライブ v7 期間 (2026-09-03〜) は「plain のトレンド SELL は下落相場で正のエッジを持つ」
  という仮説を観察したデータそのものであり、G7 変更の判定には使わない。
  本スクリプトでは記述的分解（クラス別・ユニーク銘柄・日付クラスタ・週別）のみを行う。
- 独立データ検証には 4 年バックフィル (results/signals_history_backfill.csv) を使用する。
  バックフィル末尾 (2026-09-03〜2026-11-09) は v7 期間と重複するため、
  v7 以前でフォワード計算まで完結する厳密独立期間 (2022-10-31〜2026-09-02) を主評価とし、
  バックフィル全期間 (〜2026-11-09) を参考値として併記する。
- レジーム判定 (`SPY < SMA50` または `QQQ < SMA50`) は Yahoo Finance から取得した
  SPY/QQQ の終値を用い、シグナル日終値時点で既知の情報のみから算出する (未来参照なし)。
  Yahoo から取得できない場合は例外を送出して停止する (捏造・サイレント補完なし)。

使い方:
    python studies/g7_regime_study.py
    python studies/g7_regime_study.py --reps 5000 --seed 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import data_loader  # noqa: E402
import signal_tracker as st_  # noqa: E402

V7_START = pd.Timestamp("2026-09-03")
INDEP_END = pd.Timestamp("2026-09-02")
IS_END = pd.Timestamp("2024-12-31")
BENCHMARK_FETCH_START = "2022-01-01"
HORIZONS = (5, 10, 20)
STRATEGY_TREND = "トレンドフォロー"
LIVE_EPISODE_START = pd.Timestamp("2026-10-07")
LIVE_EPISODE_END = pd.Timestamp("2026-11-05")


def fetch_benchmark_closes(
    start: str = BENCHMARK_FETCH_START,
    end: str = "2026-12-03",
) -> pd.DataFrame:
    """Yahoo Finance から SPY/QQQ の終値系列を取得する。

    取得できない場合は DataFetchError を送出して即座に停止する (捏造禁止)。
    """
    spy = data_loader.fetch_ohlcv("SPY", start, end, exclude_unfinished=False)
    qqq = data_loader.fetch_ohlcv("QQQ", start, end, exclude_unfinished=False)
    df = pd.DataFrame({"spy_close": spy["close"], "qqq_close": qqq["close"]}).dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    if df.empty:
        raise data_loader.DataFetchError("SPY/QQQ の共通営業日データが空です")
    return df.sort_index()


def compute_market_regime(
    spy_close: pd.Series,
    qqq_close: pd.Series,
    sma_window: int = 50,
    long_window: int = 200,
) -> pd.DataFrame:
    """シグナル日終値時点で既知の情報のみから市場レジームを計算する (未来参照なし)。

    時刻 t の終値 close[t] と、直近 sma_window 営業日 [t - sma_window + 1 .. t] の
    単純移動平均 SMA(t) を比較する。日次バッチは米国市場引け後に当日の確定終値で
    シグナル計算を行うため、t 時点の close[t] および SMA(t) は完全に既知である。
    感度確認用に前営業日終値基準 (t-1) の `bear_or_lag1` および 200日線基準も併算する。
    """
    df = pd.DataFrame({
        "spy_close": spy_close,
        "qqq_close": qqq_close,
    }).sort_index().dropna()

    df["spy_sma50"] = df["spy_close"].rolling(sma_window, min_periods=sma_window).mean()
    df["qqq_sma50"] = df["qqq_close"].rolling(sma_window, min_periods=sma_window).mean()
    df["spy_sma200"] = df["spy_close"].rolling(long_window, min_periods=long_window).mean()
    df["qqq_sma200"] = df["qqq_close"].rolling(long_window, min_periods=long_window).mean()

    valid50 = df["spy_sma50"].notna() & df["qqq_sma50"].notna()
    df["spy_below_50"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df["qqq_below_50"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df["bear_or"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df["bear_and"] = pd.Series(pd.NA, index=df.index, dtype="boolean")

    df.loc[valid50, "spy_below_50"] = df.loc[valid50, "spy_close"] < df.loc[valid50, "spy_sma50"]
    df.loc[valid50, "qqq_below_50"] = df.loc[valid50, "qqq_close"] < df.loc[valid50, "qqq_sma50"]
    df.loc[valid50, "bear_or"] = df.loc[valid50, "spy_below_50"] | df.loc[valid50, "qqq_below_50"]
    df.loc[valid50, "bear_and"] = df.loc[valid50, "spy_below_50"] & df.loc[valid50, "qqq_below_50"]
    df["bear_or_lag1"] = df["bear_or"].shift(1)

    valid200 = df["spy_sma200"].notna() & df["qqq_sma200"].notna()
    df["bear_200_or"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df.loc[valid200, "bear_200_or"] = (
        (df.loc[valid200, "spy_close"] < df.loc[valid200, "spy_sma200"])
        | (df.loc[valid200, "qqq_close"] < df.loc[valid200, "qqq_sma200"])
    )
    return df


def resolve_history_classes(hist: pd.DataFrame) -> pd.DataFrame:
    """signal_tracker の Phase 1 ロジックで ticker_class を補完したコピーを返す。"""
    df = hist.copy()
    df["signal_date"] = pd.to_datetime(df["signal_date"])
    cls_map = st_._resolve_ticker_classes(df, df["ticker"].unique())
    df["ticker_class_resolved"] = df["ticker"].map(cls_map)
    return df


def compute_class_and_regime_base_rates(
    hist: pd.DataFrame,
    regime: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict:
    """Phase 1 の `signal_tracker.compute_base_rates()` を使ってクラス別・レジーム別ベースレートを算出。

    SELL シグナルの評価基準 (下落率 = 100 - up_rate, ショート平均 = -avg_pct):
    - `plain`: plain 20 銘柄の単純保有 (`compute_base_rates(plain_hist)`)
    - `buy_non_inv`: Phase 1 の `compute_base_rates(hist)[h]["buy"]` (plain + long_lev の 27 銘柄)
    - `sell_inv`: Phase 1 の `compute_base_rates(hist)[h]["sell"]` (inverse_lev 3 銘柄)
    - `overall`: 全 30 銘柄
    - `plain_bear` / `plain_bull`: `bear_or` が True / False の営業日に限定した plain 単純保有
    """
    df = resolve_history_classes(hist)
    plain_df = df[df["ticker_class_resolved"] == st_.TICKER_CLASS_PLAIN].copy()

    br_all = st_.compute_base_rates(df, horizons=horizons)
    br_plain = st_.compute_base_rates(plain_df, horizons=horizons)

    plain_px = st_._price_panel(plain_df)
    bear_flag = plain_px.index.map(regime["bear_or"])
    bear_dates = plain_px.index[bear_flag == True]  # noqa: E712
    bull_dates = plain_px.index[bear_flag == False]  # noqa: E712
    extra_regime_dates = {
        "plain_bear_and": plain_px.index[plain_px.index.map(regime["bear_and"]) == True],  # noqa: E712
        "plain_bear_lag1": plain_px.index[plain_px.index.map(regime["bear_or_lag1"]) == True],  # noqa: E712
        "plain_bear_200": plain_px.index[plain_px.index.map(regime["bear_200_or"]) == True],  # noqa: E712
    }

    out: dict = {
        "trading_days": len(plain_px),
        "bear_days": len(bear_dates),
        "bull_days": len(bull_dates),
        "horizons": {},
    }
    for h in horizons:
        if h not in br_plain:
            continue
        fwd = plain_px.shift(-h) / plain_px - 1
        bear_vals = fwd.loc[bear_dates].stack().dropna()
        bull_vals = fwd.loc[bull_dates].stack().dropna()

        def _sell_base(up_rate: float, avg_pct: float, n: int) -> dict:
            return {
                "n": int(n),
                "up_rate": float(up_rate),
                "down_rate": float(100.0 - up_rate),
                "avg_long_pct": float(avg_pct),
                "avg_short_pct": float(-avg_pct),
            }

        h_entry = {
            "plain": _sell_base(br_plain[h]["up_rate"], br_plain[h]["avg_pct"], br_plain[h]["n"]),
            "overall": _sell_base(br_all[h]["up_rate"], br_all[h]["avg_pct"], br_all[h]["n"]),
        }
        if "buy" in br_all[h]:
            h_entry["buy_non_inv"] = _sell_base(
                br_all[h]["buy"]["up_rate"], br_all[h]["buy"]["avg_pct"], br_all[h]["buy"]["n"]
            )
        if "sell" in br_all[h]:
            h_entry["sell_inv"] = _sell_base(
                br_all[h]["sell"]["up_rate"], br_all[h]["sell"]["avg_pct"], br_all[h]["sell"]["n"]
            )
        if not bear_vals.empty:
            h_entry["plain_bear"] = _sell_base(
                100.0 * (bear_vals > 0).mean(), 100.0 * bear_vals.mean(), len(bear_vals)
            )
        if not bull_vals.empty:
            h_entry["plain_bull"] = _sell_base(
                100.0 * (bull_vals > 0).mean(), 100.0 * bull_vals.mean(), len(bull_vals)
            )
        for key, dates_idx in extra_regime_dates.items():
            vals = fwd.loc[dates_idx].stack().dropna()
            if not vals.empty:
                h_entry[key] = _sell_base(
                    100.0 * (vals > 0).mean(), 100.0 * vals.mean(), len(vals)
                )
        out["horizons"][h] = h_entry
    return out


def bootstrap_day_ci(
    df: pd.DataFrame,
    col: str,
    base_value: float,
    *,
    is_win: bool,
    reps: int = 5000,
    seed: int = 42,
) -> tuple[float, float]:
    """日付クラスタ単位ブートストラップでエッジの 95% 信頼区間を算出する。

    同日に複数銘柄で発火するシグナルは市場要因を共有し独立ではないため、
    signal_date ごとに (sum, count) を集計し、日付単位で復元抽出する。
    """
    valid = df.dropna(subset=[col])
    if valid.empty:
        return (np.nan, np.nan)
    vals = (valid[col] > 0).astype(float) * 100.0 if is_win else valid[col].astype(float) * 100.0
    tmp = pd.DataFrame({"signal_date": valid["signal_date"], "val": vals})
    by_day = tmp.groupby("signal_date")["val"].agg(["sum", "size"])
    if len(by_day) == 1:
        point = float(by_day["sum"].iloc[0] / by_day["size"].iloc[0] - base_value)
        return (point, point)
    sums = by_day["sum"].to_numpy(dtype=float)
    sizes = by_day["size"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(by_day), size=(reps, len(by_day)))
    boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1) - base_value
    return (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))


def summarize_sell_group(
    df: pd.DataFrame,
    horizon: int,
    base_down_rate: float,
    base_avg_short: float,
    *,
    cond_down_rate: float | None = None,
    cond_avg_short: float | None = None,
    reps: int = 5000,
    seed: int = 42,
) -> dict:
    """SELL 群 (fwd_{h}d は符号反転済み) の統計量・エッジ・日付ブートストラップ 95% CI を集計。"""
    col = f"fwd_{horizon}d"
    g = df.dropna(subset=[col])
    if g.empty:
        return {
            "n": 0, "unique_tickers": 0, "unique_days": 0,
            "win_rate": np.nan, "avg_pct": np.nan, "median_pct": np.nan,
            "edge_wr": np.nan, "edge_wr_lo": np.nan, "edge_wr_hi": np.nan,
            "edge_avg": np.nan, "edge_avg_lo": np.nan, "edge_avg_hi": np.nan,
            "cond_edge_wr": np.nan, "cond_edge_wr_lo": np.nan, "cond_edge_wr_hi": np.nan,
            "cond_edge_avg": np.nan, "cond_edge_avg_lo": np.nan, "cond_edge_avg_hi": np.nan,
        }
    win_rate = float(100.0 * (g[col] > 0).mean())
    avg_pct = float(100.0 * g[col].mean())
    median_pct = float(100.0 * g[col].median())
    wr_lo, wr_hi = bootstrap_day_ci(g, col, base_down_rate, is_win=True, reps=reps, seed=seed)
    avg_lo, avg_hi = bootstrap_day_ci(g, col, base_avg_short, is_win=False, reps=reps, seed=seed + 1)

    res = {
        "n": int(len(g)),
        "unique_tickers": int(g["ticker"].nunique()),
        "unique_days": int(g["signal_date"].nunique()),
        "win_rate": win_rate,
        "avg_pct": avg_pct,
        "median_pct": median_pct,
        "edge_wr": float(win_rate - base_down_rate),
        "edge_wr_lo": wr_lo,
        "edge_wr_hi": wr_hi,
        "edge_avg": float(avg_pct - base_avg_short),
        "edge_avg_lo": avg_lo,
        "edge_avg_hi": avg_hi,
        "cond_edge_wr": np.nan,
        "cond_edge_wr_lo": np.nan,
        "cond_edge_wr_hi": np.nan,
        "cond_edge_avg": np.nan,
        "cond_edge_avg_lo": np.nan,
        "cond_edge_avg_hi": np.nan,
    }
    if cond_down_rate is not None and cond_avg_short is not None:
        cwr_lo, cwr_hi = bootstrap_day_ci(g, col, cond_down_rate, is_win=True, reps=reps, seed=seed + 2)
        cavg_lo, cavg_hi = bootstrap_day_ci(g, col, cond_avg_short, is_win=False, reps=reps, seed=seed + 3)
        res.update({
            "cond_edge_wr": float(win_rate - cond_down_rate),
            "cond_edge_wr_lo": cwr_lo,
            "cond_edge_wr_hi": cwr_hi,
            "cond_edge_avg": float(avg_pct - cond_avg_short),
            "cond_edge_avg_lo": cavg_lo,
            "cond_edge_avg_hi": cavg_hi,
        })
    return res


def extract_suppressed_trend_sell(
    hist: pd.DataFrame,
    regime: pd.DataFrame,
    *,
    start_date: pd.Timestamp | None = None,
    ticker_class: str | None = None,
) -> pd.DataFrame:
    """ゲート抑制されたトレンドフォロー SELL の onset を抽出し、レジーム情報を付与する。"""
    df = resolve_history_classes(hist)
    cls_map = df.drop_duplicates("ticker").set_index("ticker")["ticker_class_resolved"].to_dict()
    sup = st_.compute_suppressed_performance(df, horizons=HORIZONS)
    if sup.empty:
        return sup
    sup = sup[(sup["strategy"] == STRATEGY_TREND) & (sup["signal"] == "SELL")].copy()
    sup["ticker_class_resolved"] = sup["ticker"].map(cls_map)
    if start_date is not None:
        sup = sup[sup["signal_date"] >= start_date].copy()
    if ticker_class is not None:
        sup = sup[sup["ticker_class_resolved"] == ticker_class].copy()

    for col in ("bear_or", "bear_and", "bear_or_lag1", "bear_200_or", "spy_below_50", "qqq_below_50"):
        sup[col] = sup["signal_date"].map(regime[col])
    sup["year"] = sup["signal_date"].dt.year
    return sup.reset_index(drop=True)


def run_live_v7_descriptive(live_hist: pd.DataFrame, regime: pd.DataFrame, reps: int, seed: int) -> None:
    """パート 1: ライブ v7 抑制トレンド SELL の記述的分解 (判定には使用しない)。"""
    live = resolve_history_classes(live_hist)
    v7_hist = live[live["signal_date"] >= V7_START].copy()
    bases = compute_class_and_regime_base_rates(v7_hist, regime, horizons=HORIZONS)
    ts_all = extract_suppressed_trend_sell(live, regime, start_date=V7_START)

    print("=" * 88)
    print("パート 1: ライブ v7 期間 (2026-09-03〜) 抑制トレンド SELL の記述的分解")
    print("※ 仮説形成に用いたデータのため、G7 変更の判定には使用しない (事前登録 2026-12-01)")
    print("=" * 88)
    print(
        f"対象履歴: {v7_hist['signal_date'].min().date()} 〜 {v7_hist['signal_date'].max().date()} "
        f"({bases['trading_days']} 営業日, bear_or={bases['bear_days']}日 / bull={bases['bull_days']}日)"
    )

    b10 = bases["horizons"][10]
    print(
        f"v7 期間 10d ベース (SELL=下落側): "
        f"plain 下落率 {b10['plain']['down_rate']:.1f}% / 平均ショート {b10['plain']['avg_short_pct']:+.2f}% | "
        f"非インバース27(Phase1 buy) 下落率 {b10['buy_non_inv']['down_rate']:.1f}% / {b10['buy_non_inv']['avg_short_pct']:+.2f}% | "
        f"全30 下落率 {b10['overall']['down_rate']:.1f}% / {b10['overall']['avg_short_pct']:+.2f}%"
    )

    # クラス別分解
    llev_hist = v7_hist[v7_hist["ticker_class_resolved"] == "long_lev"]
    br_llev = st_.compute_base_rates(llev_hist, horizons=(10,))[10]
    print("\n■ 1-1. 商品クラス別分解 (v7 期間, 10d 確定)")
    print(f"  {'クラス':<10} {'onset':>5} {'10d確定':>7} {'銘柄':>4} {'日数':>4} {'勝率':>7} {'平均':>8} {'中央値':>8} {'クラス基準エッジ(勝率/平均)':>28}")
    print("  " + "-" * 84)
    for cls_name, b_down, b_avg in [
        ("plain", b10["plain"]["down_rate"], b10["plain"]["avg_short_pct"]),
        ("long_lev", 100.0 - br_llev["up_rate"], -br_llev["avg_pct"]),
    ]:
        sub = ts_all[ts_all["ticker_class_resolved"] == cls_name]
        s = summarize_sell_group(sub, 10, b_down, b_avg, reps=reps, seed=seed)
        print(
            f"  {cls_name:<10} {len(sub):>5} {s['n']:>7} {s['unique_tickers']:>4} {s['unique_days']:>4} "
            f"{s['win_rate']:>6.1f}% {s['avg_pct']:>+7.2f}% {s['median_pct']:>+7.2f}% "
            f"{s['edge_wr']:>+7.1f}pt [{s['edge_wr_lo']:+.1f},{s['edge_wr_hi']:+.1f}] / {s['edge_avg']:>+6.2f}pt"
        )
    s_tot = summarize_sell_group(ts_all, 10, b10["buy_non_inv"]["down_rate"], b10["buy_non_inv"]["avg_short_pct"], reps=reps, seed=seed)
    print(
        f"  {'合計(27)':<10} {len(ts_all):>5} {s_tot['n']:>7} {s_tot['unique_tickers']:>4} {s_tot['unique_days']:>4} "
        f"{s_tot['win_rate']:>6.1f}% {s_tot['avg_pct']:>+7.2f}% {s_tot['median_pct']:>+7.2f}% "
        f"{s_tot['edge_wr']:>+7.1f}pt [{s_tot['edge_wr_lo']:+.1f},{s_tot['edge_wr_hi']:+.1f}] / {s_tot['edge_avg']:>+6.2f}pt"
    )

    # plain の週別・日付クラスタ分解
    p10 = ts_all[(ts_all["ticker_class_resolved"] == "plain") & ts_all["fwd_10d"].notna()].copy()
    p10["week"] = p10["signal_date"].dt.to_period("W-FRI").astype(str)
    print("\n■ 1-2. plain 抑制トレンド SELL の週別分解 (v7 期間, 10d 確定 n=" + str(len(p10)) + ")")
    print(f"  {'週 (金曜区切り)':<22} {'件数':>4} {'銘柄':>4} {'日数':>4} {'BEAR件数':>8} {'勝率':>7} {'平均':>8}")
    print("  " + "-" * 64)
    for w, g in p10.groupby("week"):
        bear_cnt = int((g["bear_or"] == True).sum())  # noqa: E712
        print(
            f"  {w:<22} {len(g):>4} {g['ticker'].nunique():>4} {g['signal_date'].nunique():>4} "
            f"{bear_cnt:>4}/{len(g):<3} {100.0*(g['fwd_10d']>0).mean():>6.1f}% {100.0*g['fwd_10d'].mean():>+7.2f}%"
        )

    # エピソード集中度
    ep_sep = p10[p10["signal_date"] < LIVE_EPISODE_START]
    ep_oct = p10[(p10["signal_date"] >= LIVE_EPISODE_START) & (p10["signal_date"] <= LIVE_EPISODE_END)]
    ep_late = p10[p10["signal_date"] > LIVE_EPISODE_END]
    print("\n■ 1-3. 10月下落エピソード集中度 (plain 10d 確定)")
    for lbl, g in [
        ("9月 (09-03〜09-25)", ep_sep),
        ("10月下落イベント (10-07〜11-05)", ep_oct),
        ("11月中旬以降 (11-06〜)", ep_late),
    ]:
        share = 100.0 * len(g) / len(p10) if len(p10) else 0.0
        win = 100.0 * (g["fwd_10d"] > 0).mean() if len(g) else np.nan
        avg = 100.0 * g["fwd_10d"].mean() if len(g) else np.nan
        print(
            f"  {lbl:<30}: n={len(g):2d} ({share:5.1f}%) 銘柄={g['ticker'].nunique():2d} 日数={g['signal_date'].nunique():2d} "
            f"勝率={win:5.1f}% 平均={avg:+6.2f}%"
        )

    # 日付クラスタ (1日3件以上発火)
    day_cnt = p10.groupby("signal_date").size().sort_values(ascending=False)
    top_days = day_cnt[day_cnt >= 3]
    print(
        f"  日付集中度: 1日あたり最大 {int(day_cnt.max())} 件 / "
        f"3件以上同時発火日 {len(top_days)} 日で計 {int(top_days.sum())}/{len(p10)} 件 "
        f"({100.0*top_days.sum()/len(p10):.1f}%): "
        + ", ".join(f"{d.date()}({int(c)}件)" for d, c in top_days.items())
    )

    # v7 レジーム別 (記述的)
    print("\n■ 1-4. v7 期間 plain のレジーム別 (参考・記述的)")
    for lbl, flag in [("BEAR (SPY<50 or QQQ<50)", True), ("BULL (両方>=50)", False)]:
        g = p10[p10["bear_or"] == flag]
        s = summarize_sell_group(g, 10, b10["plain"]["down_rate"], b10["plain"]["avg_short_pct"], reps=reps, seed=seed)
        print(
            f"  {lbl:<25}: n={s['n']:2d} 銘柄={s['unique_tickers']:2d} 日数={s['unique_days']:2d} "
            f"勝率={s['win_rate']:5.1f}% 平均={s['avg_pct']:+6.2f}% 中央値={s['median_pct']:+6.2f}% "
            f"| plain無条件エッジ={s['edge_wr']:+5.1f}pt ({s['edge_avg']:+5.2f}pt)"
        )


def _print_regime_section(
    title: str,
    hist_slice: pd.DataFrame,
    regime: pd.DataFrame,
    reps: int,
    seed: int,
    *,
    show_detailed: bool = True,
) -> None:
    """バックフィル指定期間のレジーム別・年別・IS/OOS 検証を出力する。"""
    df = resolve_history_classes(hist_slice)
    bases = compute_class_and_regime_base_rates(df, regime, horizons=HORIZONS)
    pts = extract_suppressed_trend_sell(df, regime, ticker_class=st_.TICKER_CLASS_PLAIN)

    print("\n" + "=" * 88)
    print(title)
    print(
        f"期間: {df['signal_date'].min().date()} 〜 {df['signal_date'].max().date()} "
        f"({bases['trading_days']} 営業日: BEAR={bases['bear_days']}日 [{100.0*bases['bear_days']/bases['trading_days']:.1f}%], "
        f"BULL={bases['bull_days']}日)"
    )
    print("=" * 88)

    # 1. ホライズン×レジーム別
    for h in HORIZONS:
        bh = bases["horizons"][h]
        p_base = bh["plain"]
        b_base = bh["plain_bear"]
        u_base = bh["plain_bull"]
        buy_base = bh["buy_non_inv"]
        print(f"\n■ ホライズン {h} 営業日")
        print(
            f"  [ベースレート (SELL=下落側)] plain全期間: 下落率 {p_base['down_rate']:.2f}% / 平均ショート {p_base['avg_short_pct']:+.2f}% (n={p_base['n']})"
            f" | Phase1非インバース27: {buy_base['down_rate']:.2f}% / {buy_base['avg_short_pct']:+.2f}%"
        )
        print(
            f"  [レジーム別 plain ベース]     BEAR内: 下落率 {b_base['down_rate']:.2f}% / 平均ショート {b_base['avg_short_pct']:+.2f}% (n={b_base['n']})"
            f" | BULL内: {u_base['down_rate']:.2f}% / {u_base['avg_short_pct']:+.2f}% (n={u_base['n']})"
        )
        print(
            f"  {'区分':<24} {'n':>4} {'銘柄':>4} {'日数':>4} {'勝率':>6} {'平均':>7} {'中央値':>7} "
            f"{'plain無条件エッジ [95%CI]':>26} {'平均エッジ [95%CI]':>22} {'レジーム内エッジ':>16}"
        )
        print("  " + "-" * 124)

        specs = [
            ("全体 (plain 全SELL)", pts["bear_or"].notna(), p_base["down_rate"], p_base["avg_short_pct"]),
            ("BEAR (SPY<50 or QQQ<50)", pts["bear_or"] == True, b_base["down_rate"], b_base["avg_short_pct"]),  # noqa: E712
            ("BULL (両方>=50)", pts["bear_or"] == False, u_base["down_rate"], u_base["avg_short_pct"]),  # noqa: E712
            ("感度: BEAR_AND (両方<50)", pts["bear_and"] == True, bh["plain_bear_and"]["down_rate"], bh["plain_bear_and"]["avg_short_pct"]),  # noqa: E712
            ("感度: BEAR_LAG1 (前日終値)", pts["bear_or_lag1"] == True, bh["plain_bear_lag1"]["down_rate"], bh["plain_bear_lag1"]["avg_short_pct"]),  # noqa: E712
            ("感度: BEAR_200 (200日線)", pts["bear_200_or"] == True, bh["plain_bear_200"]["down_rate"], bh["plain_bear_200"]["avg_short_pct"]),  # noqa: E712
        ]
        for idx_s, (lbl, mask, c_down, c_avg) in enumerate(specs):
            s = summarize_sell_group(
                pts[mask],
                h,
                p_base["down_rate"],
                p_base["avg_short_pct"],
                cond_down_rate=c_down,
                cond_avg_short=c_avg,
                reps=reps,
                seed=seed + h * 100 + idx_s * 10,
            )
            print(
                f"  {lbl:<24} {s['n']:>4} {s['unique_tickers']:>4} {s['unique_days']:>4} "
                f"{s['win_rate']:>5.1f}% {s['avg_pct']:>+6.2f}% {s['median_pct']:>+6.2f}% "
                f"{s['edge_wr']:>+6.1f}pt [{s['edge_wr_lo']:+5.1f},{s['edge_wr_hi']:+5.1f}] "
                f"{s['edge_avg']:>+6.2f}pt [{s['edge_avg_lo']:+5.2f},{s['edge_avg_hi']:+5.2f}] "
                f"{s['cond_edge_wr']:>+6.1f}pt ({s['cond_edge_avg']:+5.2f})"
            )

    if not show_detailed:
        return

    # 2. 年別 (10d, 2022分離)
    plain_df = df[df["ticker_class_resolved"] == st_.TICKER_CLASS_PLAIN].copy()
    plain_px = st_._price_panel(plain_df)
    fwd10 = plain_px.shift(-10) / plain_px - 1
    bear_flag = plain_px.index.map(regime["bear_or"])

    print("\n■ 年別検証 (10d, plain 基準は各年の plain 単純保有 / 2022 は 10-31〜12-30 の 42 営業日)")
    print(
        f"  {'年':<5} {'区分':<6} {'n':>4} {'銘柄':>4} {'日数':>4} {'勝率':>6} {'平均':>7} "
        f"{'年ベース下落':>10} {'年別エッジ [95%CI]':>24} {'平均エッジ':>10} {'同レジーム内エッジ':>16}"
    )
    print("  " + "-" * 106)
    for yr in sorted(pts["year"].unique()):
        yr_mask_px = fwd10.index.year == yr
        yr_all = fwd10.loc[yr_mask_px].stack().dropna()
        yr_down = float(100.0 - 100.0 * (yr_all > 0).mean())
        yr_avg_s = float(-100.0 * yr_all.mean())

        yr_bear_vals = fwd10.loc[yr_mask_px & (bear_flag == True)].stack().dropna()  # noqa: E712
        yr_bull_vals = fwd10.loc[yr_mask_px & (bear_flag == False)].stack().dropna()  # noqa: E712
        yb_down = float(100.0 - 100.0 * (yr_bear_vals > 0).mean()) if len(yr_bear_vals) else np.nan
        yb_avg = float(-100.0 * yr_bear_vals.mean()) if len(yr_bear_vals) else np.nan
        yu_down = float(100.0 - 100.0 * (yr_bull_vals > 0).mean()) if len(yr_bull_vals) else np.nan
        yu_avg = float(-100.0 * yr_bull_vals.mean()) if len(yr_bull_vals) else np.nan

        for lbl, rmask, cd, ca in [
            ("BEAR", pts["bear_or"] == True, yb_down, yb_avg),  # noqa: E712
            ("BULL", pts["bear_or"] == False, yu_down, yu_avg),  # noqa: E712
            ("ALL", pts["bear_or"].notna(), yr_down, yr_avg_s),
        ]:
            sub = pts[(pts["year"] == yr) & rmask]
            s = summarize_sell_group(
                sub, 10, yr_down, yr_avg_s,
                cond_down_rate=cd if np.isfinite(cd) else None,
                cond_avg_short=ca if np.isfinite(ca) else None,
                reps=reps, seed=seed + int(yr),
            )
            print(
                f"  {yr:<5} {lbl:<6} {s['n']:>4} {s['unique_tickers']:>4} {s['unique_days']:>4} "
                f"{s['win_rate']:>5.1f}% {s['avg_pct']:>+6.2f}% "
                f"{yr_down:>9.1f}% {s['edge_wr']:>+6.1f}pt [{s['edge_wr_lo']:+5.1f},{s['edge_wr_hi']:+5.1f}] "
                f"{s['edge_avg']:>+8.2f}pt {s['cond_edge_wr']:>+7.1f}pt ({s['cond_edge_avg']:+5.2f})"
            )

    # 3. IS / OOS 分割 (10d)
    print("\n■ IS / OOS 分割検証 (10d, 基準は各分割期間の plain 単純保有)")
    splits = [
        ("IS (2022-10-31〜2024-12-31)", fwd10.index <= IS_END, pts["signal_date"] <= IS_END),
        ("IS ex-2022 (2023〜2024)", (fwd10.index >= "2023-01-01") & (fwd10.index <= IS_END),
         (pts["signal_date"] >= "2023-01-01") & (pts["signal_date"] <= IS_END)),
        ("OOS (2025-01-01〜2026-09-02)", fwd10.index >= "2025-01-01", pts["signal_date"] >= "2025-01-01"),
    ]
    for s_idx, (slbl, pm, dm) in enumerate(splits):
        sf = fwd10.loc[pm].stack().dropna()
        s_down = float(100.0 - 100.0 * (sf > 0).mean())
        s_avg_s = float(-100.0 * sf.mean())
        sb = fwd10.loc[pm & (bear_flag == True)].stack().dropna()  # noqa: E712
        su = fwd10.loc[pm & (bear_flag == False)].stack().dropna()  # noqa: E712
        sb_d, sb_a = float(100.0 - 100.0 * (sb > 0).mean()), float(-100.0 * sb.mean())
        su_d, su_a = float(100.0 - 100.0 * (su > 0).mean()), float(-100.0 * su.mean())
        print(f"  [{slbl}] plain 10d SELL基準: 下落率 {s_down:.1f}% / 平均ショート {s_avg_s:+.2f}% (BEAR内 {sb_d:.1f}% / {sb_a:+.2f}%)")
        for lbl, rmask, cd, ca in [
            ("BEAR", pts["bear_or"] == True, sb_d, sb_a),  # noqa: E712
            ("BULL", pts["bear_or"] == False, su_d, su_a),  # noqa: E712
            ("ALL", pts["bear_or"].notna(), s_down, s_avg_s),
        ]:
            s = summarize_sell_group(
                pts[dm & rmask], 10, s_down, s_avg_s,
                cond_down_rate=cd, cond_avg_short=ca,
                reps=reps, seed=seed + 500 + s_idx * 10,
            )
            print(
                f"    {lbl:<5}: n={s['n']:>3} 銘柄={s['unique_tickers']:>2} 日数={s['unique_days']:>3} "
                f"勝率={s['win_rate']:>5.1f}% 平均={s['avg_pct']:>+6.2f}% "
                f"| エッジ={s['edge_wr']:>+5.1f}pt [{s['edge_wr_lo']:+5.1f},{s['edge_wr_hi']:+5.1f}] "
                f"平均エッジ={s['edge_avg']:>+5.2f}pt [{s['edge_avg_lo']:+5.2f},{s['edge_avg_hi']:+5.2f}] "
                f"| レジーム内={s['cond_edge_wr']:>+5.1f}pt"
            )

    # 4. 現行 G7 vs G7改 シミュレーション比較 (10d)
    on_df = st_.compute_onset_performance(df, horizons=HORIZONS)
    inv_ts = on_df[
        (on_df["strategy"] == STRATEGY_TREND)
        & (on_df["signal"] == "SELL")
        & (on_df["ticker_class"] == st_.TICKER_CLASS_INVERSE_LEV)
    ].copy()
    plain_bear = pts[pts["bear_or"] == True].copy()  # noqa: E712
    g7_mod = pd.concat([inv_ts, plain_bear], ignore_index=True)

    print("\n■ 現行 G7 vs G7改（トレンドフォロー SELL 全体への影響, 10d）")
    for lbl, part in [
        ("現行 G7 (inverse のみ)", inv_ts),
        ("G7改 追加分 (plain & BEAR)", plain_bear),
        ("G7改 全体 (inverse + plain BEAR)", g7_mod),
    ]:
        g = part.dropna(subset=["fwd_10d"])
        print(
            f"  {lbl:<34}: n={len(g):>3} 銘柄={g['ticker'].nunique():>2} 日数={g['signal_date'].nunique():>3} "
            f"勝率={100.0*(g['fwd_10d']>0).mean():>5.1f}% 平均={100.0*g['fwd_10d'].mean():>+6.2f}% "
            f"中央値={100.0*g['fwd_10d'].median():>+6.2f}%"
        )

    # 5. 下落エピソード別 (連続 BEAR 区間, n>=5)
    bear_series = pd.Series(bear_flag == True, index=plain_px.index)  # noqa: E712
    ep_id = (bear_series != bear_series.shift(1)).cumsum()
    print("\n■ 主要下落エピソード別 (連続 BEAR 区間, 10d 確定 n>=5)")
    print(f"  {'期間':<23} {'BEAR日数':>8} {'n':>4} {'銘柄':>4} {'勝率':>7} {'平均':>8}")
    print("  " + "-" * 58)
    neg_eps = 0
    tot_eps = 0
    for _, s_ep in bear_series[bear_series].groupby(ep_id[bear_series]):
        d0, d1 = s_ep.index[0], s_ep.index[-1]
        sub = plain_bear[(plain_bear["signal_date"] >= d0) & (plain_bear["signal_date"] <= d1)].dropna(subset=["fwd_10d"])
        if len(sub) < 5:
            continue
        tot_eps += 1
        avg_v = float(100.0 * sub["fwd_10d"].mean())
        if avg_v < 0:
            neg_eps += 1
        print(
            f"  {d0.date()}〜{d1.date()} {len(s_ep):>7}d {len(sub):>4} {sub['ticker'].nunique():>4} "
            f"{100.0*(sub['fwd_10d']>0).mean():>6.1f}% {avg_v:>+7.2f}%"
        )
    print(f"  → 平均リターンがマイナスだったエピソード: {neg_eps}/{tot_eps}")


def main() -> None:
    ap = argparse.ArgumentParser(description="タスク 5-1: G7 下落レジーム条件付き解除の検証")
    ap.add_argument("--reps", type=int, default=5000, help="ブートストラップ反復回数 (既定: 5000)")
    ap.add_argument("--seed", type=int, default=42, help="乱数シード (既定: 42)")
    ap.add_argument(
        "--backfill-csv",
        type=Path,
        default=ROOT_DIR / "results" / "signals_history_backfill.csv",
        help="4年バックフィル CSV パス",
    )
    ap.add_argument(
        "--live-csv",
        type=Path,
        default=ROOT_DIR / "results" / "signals_history.csv",
        help="ライブ履歴 CSV パス",
    )
    args = ap.parse_args()

    # 1. Yahoo Finance から SPY / QQQ 取得 (取得不可なら停止、捏造なし)
    bench = fetch_benchmark_closes(start=BENCHMARK_FETCH_START, end="2026-12-03")
    regime = compute_market_regime(bench["spy_close"], bench["qqq_close"])
    print(
        f"SPY/QQQ 取得完了 (Yahoo Finance): {bench.index.min().date()} 〜 {bench.index.max().date()} "
        f"({len(bench)} 営業日, SMA50 確定開始: {regime['bear_or'].first_valid_index().date()})"
    )

    live_hist = pd.read_csv(args.live_csv, dtype={"signal_date": str, "ticker": str, "strategy": str, "signal": str})
    bf_hist = pd.read_csv(args.backfill_csv, dtype={"signal_date": str, "ticker": str, "strategy": str, "signal": str})
    bf_hist["signal_date"] = pd.to_datetime(bf_hist["signal_date"])

    # バックフィル日付と Yahoo ベンチマークの整合確認
    bf_dates = pd.DatetimeIndex(sorted(bf_hist["signal_date"].unique()))
    missing_dates = bf_dates.difference(regime.index)
    if len(missing_dates) > 0:
        raise RuntimeError(f"SPY/QQQ ベンチマークにバックフィル日付の欠落あり: {len(missing_dates)} 日")
    print(f"整合確認: バックフィル {len(bf_dates)} 営業日すべて Yahoo SPY/QQQ と完全一致 (欠落 0 日)\n")

    # パート 1: ライブ v7 記述的分解 (判定に使わない)
    run_live_v7_descriptive(live_hist, regime, reps=args.reps, seed=args.seed)

    # パート 2-A: 厳密独立データ (v7 期間 2026-09-03〜 を価格含め完全除外)
    bf_indep = bf_hist[bf_hist["signal_date"] <= INDEP_END].copy()
    _print_regime_section(
        "パート 2-A (主評価・厳密独立データ): 4年バックフィル v7以前 (2022-10-31〜2026-09-02)",
        bf_indep,
        regime,
        reps=args.reps,
        seed=args.seed,
        show_detailed=True,
    )

    # パート 2-B: バックフィル全期間 (参考: v7 重複分 2026-09-03〜11-09 含む)
    _print_regime_section(
        "パート 2-B (参考・v7重複期間含む): 4年バックフィル全期間 (2022-10-31〜2026-11-09)",
        bf_hist,
        regime,
        reps=args.reps,
        seed=args.seed,
        show_detailed=False,
    )


if __name__ == "__main__":
    main()
