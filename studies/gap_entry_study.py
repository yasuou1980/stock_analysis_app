#!/usr/bin/env python3
"""タスク 5-3: トレンドフォロー BUY の翌寄付ギャップと発注ルール比較。

本番の swing.py / backtester.py は変更しない。発注の違いはこのファイルの
simulate_entries() に閉じる。翌寄付成行は swing.simulate_plan() と同じ手仕舞い
（シグナル日 ATR×2 の損切り、10 営業日目の終値）になることをテストで固定する。

事前登録（この定数と judge_rule は、価格を見たあとで変えない）
- 対象は plain と long_lev。インバース型は BUY 禁止 (G1) のため入れない。
- 取得は swing_study と同じ 5.5 年。先頭は 200 日移動平均の助走で、評価できる
  シグナルは約 4 年。公表済みの負け年 (2022) を、結果を見てから窓の外へ出さない。
- ギャップ = (翌始値 − シグナル日終値) / シグナル日 ATR。帯はルールのしきい値だけ:
  (−∞, −0.25] / (−0.25, 0] / (0, 0.5] / (0.5, +∞)。
- ルールは 4 つだけ。基準の翌寄付成行、案1 (始値 > 終値+0.5ATR なら見送り)、
  案2a (指値=終値)、案2b (指値=終値−0.25ATR)。
- 差 = 約定リターン − その銘柄を同じ手仕舞いで毎日寄付買いした平均（手数料なし）。
- 95% 区間は日付単位ブートストラップ 2000 回、seed=0。
- 前半/後半は、評価できる onset の最初の日と最後の日の暦の中点。件数では切らない。
- コストは片道 0.1%（標準）と 0.5%（日本の米国株の標準手数料）。水準は
  cost_study の事前登録をそのまま使う。判定に使うのは 0.1% の純差。
- 採用推奨は次をすべて満たす案だけ。1 つでも欠ければ表示案を出さない。
  1. 差の点推定が基準（翌寄付成行）より高く、かつ 0 より大きい
  2. その差の 95% 下限が 0 より大きい
  3. 前半と後半の差の点推定がどちらも 0 より大きい
  4. 片道 0.1% の純差の点推定と 95% 下限がどちらも 0 より大きい
  5. 約定 30 件以上、ユニーク銘柄 10 以上、前半・後半が各 20 件以上
  1 と 2 だけ満たす場合は判断保留。1 または 2 を満たさない場合は不採用。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import swing  # noqa: E402

YEARS = 5.5
STOP_ATR_MULT = 2.0
MAX_HOLD_DAYS = 10
SKIP_GAP_ATR = 0.5
N_BOOT = 2000
BOOT_SEED = 0
COST_PRIMARY = 0.1
COST_HIGH = 0.5
MIN_N = 30
MIN_TICKERS = 10
MIN_HALF_N = 20

RULES = (
    ("next_open", "翌日寄付成行（基準）"),
    ("skip_gap", "案1: 高寄り見送り（終値+0.5ATR 超）"),
    ("limit_0", "案2a: 指値＝シグナル日終値"),
    ("limit_025", "案2b: 指値＝終値−0.25ATR"),
)
RULE_LABEL = dict(RULES)
LIMIT_OFFSET = {"limit_0": 0.0, "limit_025": 0.25}

GAP_BINS = [-np.inf, -0.25, 0.0, 0.5, np.inf]
GAP_LABELS = ["(−∞, −0.25]", "(−0.25, 0]", "(0, 0.5]", "(0.5, +∞)"]

TRADE_COLUMNS = list(swing.TRADE_COLUMNS) + ["gap_atr", "filled", "mode"]


def resolve_entry(mode: str, open_px: float, low_px: float, close_px: float, atr: float):
    """約定価格。見送りは None。

    指値は l <= limit で約定。寄りが指値以下なら始値、そうでなければ指値。
    高寄り見送りは始値 > 終値 + 0.5×ATR のときだけ（ちょうど 0.5 は約定）。
    """
    if mode == "next_open":
        if np.isfinite(open_px) and open_px > 0:
            return float(open_px)
        return None
    if mode == "skip_gap":
        if not (np.isfinite(open_px) and open_px > 0 and np.isfinite(close_px) and np.isfinite(atr)):
            return None
        if open_px > close_px + SKIP_GAP_ATR * atr:
            return None
        return float(open_px)
    if mode not in LIMIT_OFFSET:
        raise ValueError(mode)
    if not (np.isfinite(open_px) and np.isfinite(low_px) and np.isfinite(close_px) and np.isfinite(atr)):
        return None
    limit = float(close_px - LIMIT_OFFSET[mode] * atr)
    if not (limit > 0 and open_px > 0):
        return None
    if low_px > limit:
        return None
    if open_px <= limit:
        return float(open_px)
    return limit


def _exit_like_plan(o, h, l, c, index, i, entry, atr_i, stop_atr_mult, max_hold_days) -> dict:
    """swing.simulate_plan の手仕舞いを、エントリー価格だけ差し替えて再現する。"""
    last = i + max_hold_days
    risk = atr_i * stop_atr_mult
    initial_stop = stop = entry - risk
    target = np.inf
    exit_price, exit_bar, reason = c[last], last, "time"
    for d in range(i + 1, last + 1):
        if l[d] <= stop:
            exit_price, exit_bar, reason = min(o[d], stop), d, "stop"
            break
        if h[d] >= target:
            exit_price, exit_bar, reason = max(o[d], target), d, "target"
            break
    return {
        "entry_date": index[i + 1],
        "entry": entry,
        "stop": initial_stop,
        "exit_date": index[exit_bar],
        "exit": exit_price,
        "reason": reason,
        "ret_pct": 100.0 * (exit_price / entry - 1.0),
        "r_multiple": (exit_price - entry) / risk,
        "days": exit_bar - i,
    }


def simulate_entries(prices: pd.DataFrame, entry_bars, mode: str,
                     stop_atr_mult: float = STOP_ATR_MULT,
                     max_hold_days: int = MAX_HOLD_DAYS) -> pd.DataFrame:
    """onset ごとに約定の有無と、約定した場合の simulate_plan と同じ手仕舞い。

    見送りも 1 行残す（filled=False）。約定率の分母は、ATR と保有窓が揃った onset。
    """
    o, h, l, c = (prices[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    atr = swing.atr_series(prices).to_numpy()
    index = prices.index
    rows = []
    for i in entry_bars:
        last = i + max_hold_days
        if last >= len(c) or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        gap = (o[i + 1] - c[i]) / atr[i]
        entry = resolve_entry(mode, o[i + 1], l[i + 1], c[i], atr[i])
        row = {
            "signal_date": _as_date(index[i]),
            "entry_date": _as_date(index[i + 1]),
            "entry": np.nan,
            "stop": np.nan,
            "exit_date": pd.NaT,
            "exit": np.nan,
            "reason": "skip",
            "ret_pct": np.nan,
            "r_multiple": np.nan,
            "days": np.nan,
            "gap_atr": gap,
            "filled": entry is not None,
            "mode": mode,
        }
        if entry is not None:
            row.update(_exit_like_plan(o, h, l, c, index, i, entry, atr[i], stop_atr_mult, max_hold_days))
            row["exit_date"] = _as_date(row["exit_date"])
            row["entry_date"] = _as_date(row["entry_date"])
            row["filled"] = True
            row["mode"] = mode
        rows.append(row)
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)


def _as_date(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = pd.Timestamp(ts.date())
    return ts.normalize()


def gap_bucket(gap_atr: pd.Series) -> pd.Series:
    """事前登録した 4 帯。境界は右端を含む（−0.25、0、0.5 は左の帯ではなく右の帯）。"""
    return pd.cut(gap_atr, bins=GAP_BINS, labels=GAP_LABELS, right=True)


def date_bootstrap_ci(dates, values, reps: int = N_BOOT, seed: int = BOOT_SEED):
    """日付単位の平均の点推定と 95% 区間。同じ日の複数銘柄はまとめて再抽出する。"""
    values = np.asarray(values, dtype=float)
    dates = pd.to_datetime(pd.Series(dates)).to_numpy()
    ok = np.isfinite(values)
    values, dates = values[ok], dates[ok]
    if len(values) == 0:
        return (np.nan, np.nan, np.nan)
    point = float(values.mean())
    by = pd.DataFrame({"d": dates, "v": values}).groupby("d", sort=True)["v"].agg(["sum", "size"])
    if len(by) == 1:
        return (point, point, point)
    sums = by["sum"].to_numpy(dtype=float)
    sizes = by["size"].to_numpy(dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(by), size=(reps, len(by)))
    boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return (point, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))


def calendar_midpoint(dates) -> pd.Timestamp:
    """最初のシグナル日と最後のシグナル日の中点。件数の中央値ではない。"""
    series = pd.to_datetime(pd.Series(dates))
    start, end = pd.Timestamp(series.min()), pd.Timestamp(series.max())
    return start + (end - start) / 2


def judge_rule(*, edge, edge_lo, base_edge, n, n_tickers, n_is, n_oos,
               edge_is, edge_oos, net_edge, net_lo) -> str:
    """事前登録の 3 値判定。条件の追加・入替はしない。

    点推定と 95% 下限が基準を超えてプラスなら、半期・コスト・件数が欠けていても
    不採用にはしない（判断保留）。欠けた半期は「0 より大きい」を満たさない。
    """
    if not all(np.isfinite(x) for x in (edge, edge_lo, base_edge)):
        return "不採用"
    improved_positive = edge > base_edge and edge > 0 and edge_lo > 0
    if not improved_positive:
        return "不採用"
    halves_ok = all(np.isfinite(x) and x > 0 for x in (edge_is, edge_oos))
    net_ok = all(np.isfinite(x) and x > 0 for x in (net_edge, net_lo))
    robust = (
        n >= MIN_N and n_tickers >= MIN_TICKERS and n_is >= MIN_HALF_N and n_oos >= MIN_HALF_N
        and halves_ok and net_ok
    )
    return "採用推奨" if robust else "判断保留"


def overall_verdict(verdicts) -> str:
    labels = [v for v in verdicts if v != "基準"]
    if "採用推奨" in labels:
        return "採用推奨"
    if "判断保留" in labels:
        return "判断保留"
    return "不採用"


def every_day_mean(prices: pd.DataFrame, first: int,
                   stop_atr_mult: float = STOP_ATR_MULT,
                   max_hold_days: int = MAX_HOLD_DAYS) -> float:
    """同じ銘柄を、評価開始日以降の毎バーで寄付買いした平均リターン（%）。"""
    trades = swing.simulate_plan(prices, range(first, len(prices)), stop_atr_mult, max_hold_days)
    if trades.empty:
        return np.nan
    return float(trades["ret_pct"].mean())


def every_day_frame(prices: pd.DataFrame, first: int,
                    stop_atr_mult: float = STOP_ATR_MULT,
                    max_hold_days: int = MAX_HOLD_DAYS) -> pd.DataFrame:
    return swing.simulate_plan(prices, range(first, len(prices)), stop_atr_mult, max_hold_days)


def summarize_rule(df: pd.DataFrame, baseline: pd.Series, mid: pd.Timestamp, *,
                   base_edge: float, judge: bool, reps: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """1 ルールの件数・約定率・差・コスト・半期。df は見送り行を含む。"""
    work = df.copy()
    work["base_ret"] = work["ticker"].map(baseline)
    filled = work[work["filled"]].dropna(subset=["ret_pct", "base_ret"]).copy()
    filled["excess"] = filled["ret_pct"] - filled["base_ret"]
    filled["net"] = swing.net_ret_pct(filled["ret_pct"].to_numpy(), COST_PRIMARY)
    filled["net_excess"] = filled["net"] - filled["base_ret"]
    filled["net_high"] = swing.net_ret_pct(filled["ret_pct"].to_numpy(), COST_HIGH)
    filled["net_high_excess"] = filled["net_high"] - filled["base_ret"]

    n_eligible = int(len(work))
    n = int(len(filled))
    edge, lo, hi = date_bootstrap_ci(filled["signal_date"], filled["excess"], reps=reps, seed=seed)
    net_edge, net_lo, net_hi = date_bootstrap_ci(
        filled["signal_date"], filled["net_excess"], reps=reps, seed=seed)
    high_edge, high_lo, high_hi = date_bootstrap_ci(
        filled["signal_date"], filled["net_high_excess"], reps=reps, seed=seed)

    is_m = filled["signal_date"] <= mid
    oos_m = filled["signal_date"] > mid
    edge_is, is_lo, _is_hi = date_bootstrap_ci(filled.loc[is_m, "signal_date"], filled.loc[is_m, "excess"], reps=reps, seed=seed)
    edge_oos, oos_lo, _oos_hi = date_bootstrap_ci(
        filled.loc[oos_m, "signal_date"], filled.loc[oos_m, "excess"], reps=reps, seed=seed)

    if n:
        counts = filled["ticker"].value_counts()
        top_ticker = str(counts.index[0])
        top_share = float(counts.iloc[0] / n)
        long_share = float((filled["ticker_class"] == "long_lev").mean())
        n_tickers = int(filled["ticker"].nunique())
        n_days = int(filled["signal_date"].nunique())
        win = float((filled["ret_pct"] > 0).mean() * 100.0)
        avg = float(filled["ret_pct"].mean())
        avg_r = float(filled["r_multiple"].mean())
        avg_gap = float(filled["gap_atr"].mean())
        n_is = int(is_m.sum())
        n_oos = int(oos_m.sum())
        n_is_tickers = int(filled.loc[is_m, "ticker"].nunique())
        n_oos_tickers = int(filled.loc[oos_m, "ticker"].nunique())
    else:
        top_ticker, top_share, long_share = "", np.nan, np.nan
        n_tickers = n_days = n_is = n_oos = n_is_tickers = n_oos_tickers = 0
        win = avg = avg_r = avg_gap = np.nan

    mode = str(work["mode"].iloc[0]) if len(work) else ""
    verdict = "基準" if not judge else judge_rule(
        edge=edge, edge_lo=lo, base_edge=base_edge, n=n, n_tickers=n_tickers,
        n_is=n_is, n_oos=n_oos, edge_is=edge_is, edge_oos=edge_oos,
        net_edge=net_edge, net_lo=net_lo,
    )
    return {
        "mode": mode,
        "label": RULE_LABEL.get(mode, mode),
        "n_eligible": n_eligible,
        "n": n,
        "fill_rate": 100.0 * n / n_eligible if n_eligible else np.nan,
        "n_tickers": n_tickers,
        "n_days": n_days,
        "win_rate": win,
        "avg": avg,
        "avg_r": avg_r,
        "avg_gap": avg_gap,
        "edge": edge,
        "edge_lo": lo,
        "edge_hi": hi,
        "net_edge": net_edge,
        "net_lo": net_lo,
        "net_hi": net_hi,
        "net_high_edge": high_edge,
        "net_high_lo": high_lo,
        "net_high_hi": high_hi,
        "n_is": n_is,
        "n_is_tickers": n_is_tickers,
        "edge_is": edge_is,
        "is_lo": is_lo,
        "n_oos": n_oos,
        "n_oos_tickers": n_oos_tickers,
        "edge_oos": edge_oos,
        "oos_lo": oos_lo,
        "top_ticker": top_ticker,
        "top_share": top_share,
        "long_lev_share": long_share,
        "verdict": verdict,
    }


def summarize_gaps(filled: pd.DataFrame, reps: int = N_BOOT, seed: int = BOOT_SEED) -> list[dict]:
    """基準（翌寄付成行）の約定を、事前登録したギャップ帯で分ける。帯の追加はしない。"""
    work = filled.dropna(subset=["ret_pct", "base_ret", "gap_atr"]).copy()
    work["excess"] = work["ret_pct"] - work["base_ret"]
    work["bucket"] = gap_bucket(work["gap_atr"])
    rows = []
    for label in GAP_LABELS:
        sub = work[work["bucket"] == label]
        edge, lo, hi = date_bootstrap_ci(sub["signal_date"], sub["excess"], reps=reps, seed=seed)
        avg, avg_lo, avg_hi = date_bootstrap_ci(sub["signal_date"], sub["ret_pct"], reps=reps, seed=seed)
        n = int(len(sub))
        rows.append({
            "bucket": label,
            "n": n,
            "n_tickers": int(sub["ticker"].nunique()) if n else 0,
            "n_days": int(sub["signal_date"].nunique()) if n else 0,
            "win_rate": float((sub["ret_pct"] > 0).mean() * 100.0) if n else np.nan,
            "avg": avg,
            "avg_lo": avg_lo,
            "avg_hi": avg_hi,
            "edge": edge,
            "edge_lo": lo,
            "edge_hi": hi,
            "avg_gap": float(sub["gap_atr"].mean()) if n else np.nan,
        })
    return rows


def gap_distribution(gap_atr: pd.Series) -> dict:
    g = pd.Series(gap_atr, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if g.empty:
        return {"n": 0}
    return {
        "n": int(len(g)),
        "mean": float(g.mean()),
        "p10": float(g.quantile(0.10)),
        "p50": float(g.quantile(0.50)),
        "p90": float(g.quantile(0.90)),
        "share_above_half": float((g > SKIP_GAP_ATR).mean()),
    }


def _signal_api():
    """swing_study の import が Streamlit モックを入れてから backtester を読む。"""
    import swing_study
    from backtester import calculate_indicators_and_signals, resolve_ticker_class
    return swing_study, calculate_indicators_and_signals, resolve_ticker_class


def collect_onsets(prices: dict, config: dict):
    """トレンドフォロー BUY の onset。比較開始日は swing_study と同じ（3 戦略の遅い方）。"""
    _swing_study, calc, resolve = _signal_api()
    onsets, firsts, classes, cleaned = {}, {}, {}, {}
    errors = []
    for ticker, raw in prices.items():
        ticker_class = resolve(ticker, config)
        if ticker_class == "inverse_lev":
            continue
        try:
            frame = raw.sort_index()
            frame = frame[~frame.index.duplicated(keep="last")]
            needed = {"open", "high", "low", "close"}
            if not needed.issubset(frame.columns) or len(frame) < 220:
                raise RuntimeError(f"列または行数が足りない (rows={len(frame)})")
            params = {**swing.SIGNAL_PARAMS, "ticker_class": ticker_class}
            signals = {
                strategy: calc(None, frame.copy(), params, strategy)["composite_signal"]
                for strategy in ("押し目候補", "トレンドフォロー", "逆張り")
            }
            first_ts = max(sig.index[0] for sig in signals.values())
            first = frame.index.get_loc(first_ts)
            if isinstance(first, slice):
                first = int(first.start)
            first = int(first)
            bars = [i for i in swing.onset_bars(signals["トレンドフォロー"], frame) if i >= first]
            onsets[ticker] = bars
            firsts[ticker] = first
            classes[ticker] = ticker_class
            cleaned[ticker] = frame
        except Exception as exc:  # 1 銘柄の失敗を黙って落とすと標本が歪む
            errors.append((ticker, f"{type(exc).__name__}: {exc}"))
    return onsets, firsts, classes, cleaned, errors


def build_frames(prices: dict, onsets: dict, firsts: dict, classes: dict):
    """ルール別の全トレードと、銘柄ごとの毎日買い平均。"""
    frames = {mode: [] for mode, _label in RULES}
    baseline = {}
    daily_parts = []
    for ticker, bars in onsets.items():
        raw = prices[ticker]
        daily = every_day_frame(raw, firsts[ticker])
        baseline[ticker] = float(daily["ret_pct"].mean()) if not daily.empty else np.nan
        if not daily.empty:
            daily_parts.append(daily.assign(ticker=ticker))
        for mode, _label in RULES:
            part = simulate_entries(raw, bars, mode)
            part["ticker"] = ticker
            part["ticker_class"] = classes[ticker]
            frames[mode].append(part)
    out = {}
    for mode, parts in frames.items():
        out[mode] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TRADE_COLUMNS)
    daily_all = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame()
    return out, pd.Series(baseline, dtype=float), daily_all


def assemble(frames: dict, baseline: pd.Series, daily_all: pd.DataFrame, *,
             reps: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    bad = [t for t, v in baseline.items() if not np.isfinite(v)]
    if bad:
        raise RuntimeError("毎日買いの平均が計算できない銘柄: " + ", ".join(bad))
    mid = calendar_midpoint(frames["next_open"]["signal_date"])
    base_summary = summarize_rule(
        frames["next_open"], baseline, mid, base_edge=np.nan, judge=False, reps=reps, seed=seed)
    rules = [base_summary]
    for mode, _label in RULES:
        if mode == "next_open":
            continue
        rules.append(summarize_rule(
            frames[mode], baseline, mid, base_edge=base_summary["edge"], judge=True, reps=reps, seed=seed))
    filled = frames["next_open"]
    filled = filled[filled["filled"]].copy()
    filled["base_ret"] = filled["ticker"].map(baseline)
    return {
        "rules": rules,
        "gaps": summarize_gaps(filled, reps=reps, seed=seed),
        "gap_dist": gap_distribution(filled["gap_atr"]),
        "mid": mid,
        "span": (pd.Timestamp(frames["next_open"]["signal_date"].min()),
                 pd.Timestamp(frames["next_open"]["signal_date"].max())),
        "daily": {
            "n": int(len(daily_all)),
            "avg": float(daily_all["ret_pct"].mean()) if len(daily_all) else np.nan,
            "win_rate": float((daily_all["ret_pct"] > 0).mean() * 100.0) if len(daily_all) else np.nan,
            "n_tickers": int(daily_all["ticker"].nunique()) if len(daily_all) else 0,
        },
        "conclusion": overall_verdict([r["verdict"] for r in rules]),
        "adopted_modes": [r["mode"] for r in rules if r["verdict"] == "採用推奨"],
    }


def _gap_reading(gaps: list[dict]) -> str:
    """事前登録した 4 帯の読み。新しいしきい値の採用理由にはしない。"""
    finite = [g for g in gaps if np.isfinite(g.get("edge", np.nan))]
    if not finite:
        return "ギャップ帯の差は計算できなかった。"
    worst = min(finite, key=lambda g: g["edge"])
    best = max(finite, key=lambda g: g["edge"])
    if any(np.isfinite(g["edge_lo"]) and g["edge_lo"] > 0 for g in finite):
        bound = "差の95%下限が 0 を超えた帯がある。"
    else:
        bound = "差の95%下限が 0 を超えた帯は無い。"
    return (
        f"点推定が一番低いのは {worst['bucket']} の {_fmt(worst['edge'])}pt、"
        f"一番高いのは {best['bucket']} の {_fmt(best['edge'])}pt。{bound}"
        "帯の優劣から新しいしきい値は作っていない。"
    )


def _fmt(value, nd=2) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{nd}f}"


def _pct(value) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{100.0 * value:.1f}%"


def _ci(lo, hi) -> str:
    return f"[{_fmt(lo)}, {_fmt(hi)}]"


def _proposal(mode: str) -> str:
    if mode == "skip_gap":
        return """\
### 案1が採用条件を満たした場合の表示案（未適用）

`scan_candidates()` が `trade_plan()` に渡している価格はシグナル日の終値、ATR はシグナル日の ATR なので、
見送り価格は `close + 0.5 * atr` である。損切り株数の計算は変えない。

```python
# swing.trade_plan() の return に足す案。この差分は本番に入れていない。
"skip_above": entry + 0.5 * atr,  # 翌日始値がこの価格を超えたら成行を見送る
```

`format_candidates_text()` の見出しは「翌営業日の始値が skip_above 以下のときだけ寄り成行。超えたら見送り」とし、
列「見送り」に `skip_above` を出す。`simulate_plan()` の既定（翌寄付成行）は変えない。
"""
    offset = LIMIT_OFFSET[mode]
    return f"""\
### {RULE_LABEL[mode]} が採用条件を満たした場合の表示案（未適用）

指値はシグナル日終値 − {offset:g}×ATR。翌日安値が指値以下のときだけ約定し、寄りが指値以下なら始値約定。

```python
# swing.trade_plan() の return に足す案。この差分は本番に入れていない。
"limit_price": entry - {offset:g} * atr,
```

`format_candidates_text()` に列「指値」を足し、翌日この価格より下でしか買わない旨を見出しに書く。
約定しなければ見送りで、損切り株数の計算は変えない。`simulate_plan()` の既定は変えない。
"""


def render_report(result: dict) -> str:
    meta = result["meta"]
    rules = result["rules"]
    gaps = result["gaps"]
    dist = result["gap_dist"]
    daily = result["daily"]
    conclusion = result["conclusion"]
    lines = [
        "# タスク 5-3: トレンドフォロー BUY の翌寄付ギャップと発注ルール",
        "",
        "## 結論",
        "",
        f"**{conclusion}**。売買プランの本番コードは変えていない。",
        "",
    ]
    lines.append(_conclusion_body(conclusion, rules))
    lines += [
        "",
        "## 事前登録した方法",
        "",
        "価格を見る前に固定した。帯の追加、しきい値の移動、ルールの追加はしていない。",
        "",
        "- 対象はトレンドフォローの BUY onset（前バーが BUY でない最初の日）だけ。plain と long_lev。インバース型は除外。",
        "- 手仕舞いは `swing.simulate_plan` と同じ。買値 − シグナル日 ATR×2 を安値が割ったら `min(始値, 損切り)`、割れなければ 10 営業日目の終値。",
        "- 差は、同じ銘柄を評価開始日以降の毎バーで寄付買いした平均（手数料なし）を引いた値。開始日は `swing_study.py` と同じく 3 戦略の指標が揃った日。",
        "- 95% 区間は日付単位ブートストラップ 2000 回、seed=0。同じ日の複数銘柄は独立に数えない。",
        "- 前半/後半は、評価できる onset の初日と最終日の暦の中点。前半はその日以前。",
        "- コストは `swing.net_ret_pct`。片道 0.1% と 0.5%。純差は純リターンから、手数料なしの毎日買い平均を引いた値。判定に使うコストは 0.1% だけ。",
        "- 採用推奨は、差の点推定が基準より高く 0 超、差の 95% 下限が 0 超、前半と後半の差がどちらも 0 超、片道 0.1% の純差の点推定と 95% 下限が 0 超、約定 30 件以上・ユニーク 10 銘柄以上・各半期 20 件以上、をすべて満たす場合だけ。点推定と下限だけ満たす場合は判断保留。",
        "- 取得期間は 5.5 年（指標の助走を含む）。2022 年は公表済みの負け年なので、4 年ちょうどに切って窓の外へ出していない。",
        "",
        "## データ",
        "",
        f"- 取得日: {meta['asof']}",
        f"- 銘柄: ユニバース {meta['n_universe']}（plain {meta['n_plain']} / long_lev {meta['n_long_lev']}）。インバース型は除外。",
        f"- 評価できた onset: {meta['n_eligible']} 件、シグナル日 {meta['start']} 〜 {meta['end']}、中点 {meta['mid']}。",
        f"- 毎日寄付買い: {daily['n']} 件 / {daily['n_tickers']} 銘柄、勝率 {_fmt(daily['win_rate'], 1)}%、平均 {_fmt(daily['avg'])}%。",
        f"- ブートストラップ {meta['reps']} 回、seed {meta['seed']}。Python {meta['python']}。",
        "",
        "前回の `swing_study`（2026-11-11）はトレンドフォロー ATR×2 / 10 日が 667 件、差 −0.56pt、95% 区間 [−1.51, +0.37] だった。",
        "今回は同じ定義で、価格の終端がそのときの 2026-10-27 より先まで伸びている。分割調整で過去の価格も変わりうるので、667 との一致は求めていない。",
        "",
        "## ギャップ帯（基準の翌寄付成行）",
        "",
        "帯は案1・案2のしきい値そのもの。この表から新しいしきい値は作っていない。",
        "",
        f"ギャップ/ATR の分布（n={dist.get('n', 0)}）: 平均 {_fmt(dist.get('mean'))}、"
        f"10%点 {_fmt(dist.get('p10'))}、中央値 {_fmt(dist.get('p50'))}、90%点 {_fmt(dist.get('p90'))}、"
        f"0.5ATR 超の割合 {_pct(dist.get('share_above_half'))}。",
        "",
        "| ギャップ/ATR | 件数 | ユニーク | 日数 | 勝率% | 平均% | 平均95%区間 | 差pt | 差95%区間 | 帯の平均ギャップ |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|---:|",
    ]
    for g in gaps:
        lines.append(
            f"| {g['bucket']} | {g['n']} | {g['n_tickers']} | {g['n_days']} | {_fmt(g['win_rate'], 1)} | "
            f"{_fmt(g['avg'])} | {_ci(g['avg_lo'], g['avg_hi'])} | {_fmt(g['edge'])} | {_ci(g['edge_lo'], g['edge_hi'])} | "
            f"{_fmt(g['avg_gap'])} |"
        )
    lines += ["", _gap_reading(gaps)]
    lines += [
        "",
        "## 発注ルール",
        "",
        "約定率の分母は、ATR と 10 日の手仕舞い窓が揃った onset。平均と勝率と差は約定した取引だけ。",
        "",
        "| ルール | 対象 | 約定 | 約定率% | ユニーク | 日数 | 勝率% | 平均% | 差pt | 差95%区間 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rules:
        lines.append(
            f"| {r['label']} | {r['n_eligible']} | {r['n']} | {_fmt(r['fill_rate'], 1)} | {r['n_tickers']} | "
            f"{r['n_days']} | {_fmt(r['win_rate'], 1)} | {_fmt(r['avg'])} | {_fmt(r['edge'])} | "
            f"{_ci(r['edge_lo'], r['edge_hi'])} |"
        )
    lines += [
        "",
        f"純差は片道コストを `swing.net_ret_pct` に通した約定リターンから、手数料なしの毎日買い平均を引いた値。",
        "",
        "| ルール | 純差0.1% | 95%区間 | 純差0.5% | 95%区間 | 最大銘柄 | その割合 | long_lev割合 |",
        "|---|---:|---|---:|---|---|---:|---:|",
    ]
    for r in rules:
        lines.append(
            f"| {r['label']} | {_fmt(r['net_edge'])} | {_ci(r['net_lo'], r['net_hi'])} | "
            f"{_fmt(r['net_high_edge'])} | {_ci(r['net_high_lo'], r['net_high_hi'])} | "
            f"{r['top_ticker'] or '—'} | {_pct(r['top_share'])} | {_pct(r['long_lev_share'])} |"
        )
    lines += [
        "",
        "| ルール | 前半n | 前半銘柄 | 前半差 | 前半95%下限 | 後半n | 後半銘柄 | 後半差 | 後半95%下限 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rules:
        lines.append(
            f"| {r['label']} | {r['n_is']} | {r['n_is_tickers']} | {_fmt(r['edge_is'])} | {_fmt(r['is_lo'])} | "
            f"{r['n_oos']} | {r['n_oos_tickers']} | {_fmt(r['edge_oos'])} | {_fmt(r['oos_lo'])} | {r['verdict']} |"
        )
    lines += [
        "",
        "## 検証コードと本番の対応（未適用）",
        "",
        "発注の分岐は `studies/gap_entry_study.py` の `resolve_entry()` と `simulate_entries()` にある。",
        "翌寄付成行の手仕舞いは `swing.simulate_plan()` と同じ結果になることを `tests/test_gap_entry_study.py` で見ている。",
        "本番へ移すなら `simulate_plan` に `entry_mode` を足し、既定値 `next_open` の結果は今と変えない。",
        "",
        "```python",
        "def simulate_plan(..., entry_mode=\"next_open\", gap_skip_atr=0.5, limit_atr_offset=None):",
        "    # next_open: 翌始値（現行どおり）",
        "    # skip_gap: 翌始値 > 終値 + gap_skip_atr*ATR ならその onset を結果に入れない",
        "    # limit: 指値 = 終値 - limit_atr_offset*ATR。安値が指値以下のときだけ約定。",
        "    #         寄りが指値以下なら始値、上回っていれば指値。未約定は結果に入れない。",
        "    # 損切りと保有日数は現行のまま。損切り幅はシグナル日 ATR × 倍率で、基準は約定価格。",
        "```",
        "",
        "今回の判定では、この引数を本番に足す根拠は出ていない。" if conclusion != "採用推奨"
        else "採用条件を満たしたルールに対応する引数だけを、別タスクで既定値以外として足す余地がある。このコミットでは足していない。",
        "",
    ]
    if result["adopted_modes"]:
        lines.append("## 本番への反映案（未適用）")
        lines.append("")
        lines.append("下は採用条件を満たしたルールの表示案である。このリポジトリの `swing.py` には入れていない。")
        lines.append("")
        for mode in result["adopted_modes"]:
            lines.append(_proposal(mode))
    else:
        lines += [
            "## 本番への反映",
            "",
            "採用条件を満たしたルールが無いので、`trade_plan()` への指値上限・指値の表示追加は提案しない。",
            "",
        ]
    lines += [
        "## 注意",
        "",
        "- 指値は、翌日の安値が指値以下なら全量約定したとみなしている。板に残って約定しない日は数えていない。指値案に有利な近似である。",
        "- 日足では、指値約定と損切りのどちらが先かは分からない。同じ日に両方へ届いた場合は `simulate_plan` と同じく損切りを先にし、手仕舞い価格は `min(始値, 損切り)`。",
        "- 差には、シグナルの優劣と、指値で安く買えた分が混ざる。",
        "- 27 銘柄前後は半導体・ハイテクに偏り、同じ日にまとまって出る。日付ブートストラップはその相関の一部だけを区間に入れる。",
        "- 判定しきい値は変えていない。約定の 25% 以上が 1 銘柄のルールだけ、下に名前を書く。",
    ]
    concentrated = [r for r in rules if np.isfinite(r["top_share"]) and r["top_share"] >= 0.25]
    if concentrated:
        for r in concentrated:
            lines.append(f"- {r['label']}: 約定の {_pct(r['top_share'])} が {r['top_ticker']}。")
    else:
        lines.append("- 今回、約定の 25% 以上を 1 銘柄が占めたルールは無かった。")
    lines += [
        "- 片道 0.5% は判定条件に入れていない。表の純差 0.5% が 0 以下なら、日本の標準手数料ではその案は残らない。",
        "- 他担当が `backtester.py` / `swing.py` を改修中のため、このタスクでは本番ロジックを触っていない。",
        "",
        "## 作成ファイル",
        "",
        "- `studies/gap_entry_study.py`",
        "- `docs/study_5-3_gap_entry.md`",
        "- `tests/test_gap_entry_study.py`",
        "",
    ]
    return "\n".join(lines)


def _conclusion_body(conclusion: str, rules: list[dict]) -> str:
    bits = []
    for r in rules:
        if r["verdict"] == "基準":
            bits.append(
                f"基準の翌寄付成行は差 {_fmt(r['edge'])}pt、95%区間 {_ci(r['edge_lo'], r['edge_hi'])} "
                f"（約定 {r['n']} 件、ユニーク {r['n_tickers']}）。"
            )
        else:
            bits.append(
                f"{r['label']}は差 {_fmt(r['edge'])}pt、95%区間 {_ci(r['edge_lo'], r['edge_hi'])}、"
                f"片道0.1%の純差 {_fmt(r['net_edge'])}pt（下限 {_fmt(r['net_lo'])}）、判定は{r['verdict']}。"
            )
    tail = {
        "不採用": "事前登録した採用条件を満たす案は無い。指値上限の表示は足さない。",
        "判断保留": "点推定と95%下限がプラスに乗った案はあるが、半期・コスト・件数の条件は同時には満たしていない。表示は足さない。",
        "採用推奨": "採用条件を満たした案の表示差分を末尾に書いた。本番には入れていない。",
    }[conclusion]
    return "".join(bits) + tail


def render_failure(meta: dict, missing: list[str], errors: list[tuple[str, str]]) -> str:
    lines = [
        "# タスク 5-3: トレンドフォロー BUY の翌寄付ギャップと発注ルール",
        "",
        "## 結論",
        "",
        "**中断**。Yahoo から評価に必要な価格が揃わなかったため、数値は出していない。データを埋めていない。",
        "",
        "## できなかったこと",
        "",
    ]
    if missing:
        lines.append("- 取得できなかった銘柄: " + ", ".join(missing))
    if errors:
        lines.append("- 指標計算で止めた銘柄:")
        for ticker, message in errors:
            lines.append(f"  - {ticker}: {message}")
    lines += [
        "",
        f"取得を試みた日: {meta.get('asof', '')}",
        "",
        "本番コードは変更していない。",
        "",
    ]
    return "\n".join(lines)


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.date().isoformat()
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="タスク 5-3 ギャップエントリー検証")
    parser.add_argument("--cache", type=Path, default=None, help="価格 pickle の保存先（再実行用）")
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "study_5-3_gap_entry.md")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    import datetime as _dt
    meta = {
        "asof": _dt.date.today().isoformat(),
        "years": YEARS,
        "reps": N_BOOT,
        "seed": BOOT_SEED,
        "python": sys.version.split()[0],
    }
    swing_study, _calc, resolve = _signal_api()
    import toml
    config = toml.load(ROOT / "config.toml")
    wanted = [t for t in config["batch"]["tickers"] if resolve(t, config) != "inverse_lev"]
    print(f"価格を取得します（{len(config['batch']['tickers'])} 銘柄、{YEARS} 年）", flush=True)
    if args.cache is not None:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
    prices = swing_study.fetch_all(config["batch"]["tickers"], YEARS, args.cache)
    missing = [t for t in wanted if t not in prices or prices[t] is None or len(prices[t]) == 0]
    if missing:
        meta.update({"n_universe": len(wanted), "n_plain": 0, "n_long_lev": 0,
                     "n_eligible": 0, "start": "", "end": "", "mid": ""})
        args.report.write_text(render_failure(meta, missing, []), encoding="utf-8")
        print("取得できなかった銘柄: " + ", ".join(missing), file=sys.stderr)
        return 2

    print("シグナルを計算します", flush=True)
    onsets, firsts, classes, cleaned, errors = collect_onsets(prices, config)
    if errors or len(cleaned) != len(wanted):
        failed = sorted(set(wanted) - set(cleaned))
        args.report.write_text(render_failure(meta, failed, errors), encoding="utf-8")
        print(render_failure(meta, failed, errors), file=sys.stderr)
        return 2

    frames, baseline, daily = build_frames(cleaned, onsets, firsts, classes)
    result = assemble(frames, baseline, daily)
    start, end = result["span"]
    meta.update({
        "n_universe": len(wanted),
        "n_plain": sum(1 for v in classes.values() if v == "plain"),
        "n_long_lev": sum(1 for v in classes.values() if v == "long_lev"),
        "n_eligible": int(len(frames["next_open"])),
        "start": start.date().isoformat(),
        "end": end.date().isoformat(),
        "mid": pd.Timestamp(result["mid"]).date().isoformat(),
    })
    result["meta"] = meta
    result["daily"] = result["daily"]
    text = render_report(result)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = _jsonable({k: result[k] for k in ("rules", "gaps", "gap_dist", "daily", "conclusion", "adopted_modes", "meta")})
        args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text)
    print(f"\nwrote {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
