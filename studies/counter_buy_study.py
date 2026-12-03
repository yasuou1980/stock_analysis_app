#!/usr/bin/env python3
"""タスク 5-2: 逆張りBUY の「長期下落銘柄での重複被弾」対策の検証 (本番ロジックは変更しない)。

検証する案 (事前登録は docs/study_5-2_counter_buy.md):
    A  現行の逆張りBUY onset                          (基準)
    B  厳格化: onset 日に (close > ema200) & (ema200 > ema200.shift(20)) を満たすものだけ
    C  クールダウン: 同一銘柄で直近 10 営業日以内に A の onset があるものを除く
    D  B + C (B の onset 同士でクールダウンを数える)
    参考 (判定には使わない):
    B' D'  シグナル列そのものを厳格化条件でフィルタして onset を取り直したもの
    E      close > ema200 のみ (傾き条件なし)
    C~ D~  クールダウンの基準を「残した onset だけ」に取る (連鎖) 数え方

本番の `calculate_indicators_and_signals` (逆張り) をそのまま呼ぶので、ema200 / long_ma_rising_c の
定義は本番と一致する。売買の形は swing.simulate_plan (翌営業日寄り付き買い・ATR×2 損切り・10 営業日
引け手仕舞い、1R = ATR×2)。比較対象は「同じクラスの全銘柄を毎日買った場合」(同じ期間)。95% 区間は
日付単位のブートストラップ。

使い方:
    python studies/counter_buy_study.py --cache /tmp/cb_prices.pkl
結果の読み方と結論は docs/study_5-2_counter_buy.md を参照。
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import toml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if "streamlit" not in sys.modules:
    _mock_st = MagicMock()
    _mock_st.cache_data = lambda func=None, **kwargs: func if func is not None else (lambda f: f)
    sys.modules["streamlit"] = _mock_st

from backtester import calculate_indicators_and_signals, resolve_ticker_class  # noqa: E402
from data_loader import DataFetchError, fetch_ohlcv, us_eastern_today  # noqa: E402
import swing  # noqa: E402

STRATEGY = "逆張り"
START_FETCH = "2021-06-01"        # EMA200 の助走を含む (バックフィルと同程度)
SAMPLE_START = pd.Timestamp("2022-10-31")   # 4 年バックフィルの最初のシグナル日
MOTIVE_START = pd.Timestamp("2026-10-17")   # これ以降が動機データ (INTC 3 連発 2026-10-19 を含む期間)
IS_END = pd.Timestamp("2024-12-31")
STOP_ATR, HOLD_DAYS = 2.0, 10
COOLDOWN_DAYS = 10
COST_SIDE_PCT = 0.1               # 片道コスト (事前に決めた標準水準)
EMA200_SLOPE_LAG = 20

VARIANTS = ["A", "B", "C", "D"]
REFERENCE_VARIANTS = ["Bp", "Dp", "E", "Cc", "Dc"]
LABELS = {
    "A": "A 現行", "B": "B 厳格化", "C": "C クールダウン", "D": "D 厳格化+クールダウン",
    "Bp": "B' 厳格化(onset取り直し)", "Dp": "D' B'+クールダウン", "E": "E close>ema200のみ",
    "Cc": "C~ クールダウン(連鎖)", "Dc": "D~ B+クールダウン(連鎖)",
}


# ---------------------------------------------------------------------------
# 純関数 (tests/test_counter_buy_study.py で検証)
# ---------------------------------------------------------------------------
def strict_trend_ok(close: pd.Series, ema200: pd.Series, lag: int = EMA200_SLOPE_LAG) -> pd.Series:
    """厳格化案の long_trend_ok: 200 日線の上、かつ 200 日線が lag 営業日前より上 (下向きでない)。"""
    return (close > ema200) & (ema200 > ema200.shift(lag))


def onset_mask(is_buy: pd.Series) -> pd.Series:
    """BUY の立ち上がり (前バーが BUY でない)。swing.onset_bars と同じ定義。"""
    return is_buy & ~is_buy.shift(1, fill_value=False)


def apply_cooldown(positions, days: int = COOLDOWN_DAYS, ref=None, chain: bool = False) -> list[int]:
    """positions (バー位置) のうち、直近 days 営業日以内に先行 onset があるものを除いた残り。

    ref: 先行 onset を数える集合 (None なら positions 自身)。chain=True なら ref ではなく
    「残した onset」だけを先行として数える (除外した onset はクールダウンを延長しない)。
    直近 days 営業日以内 = ref に [i - days, i - 1] のバーが含まれる。
    """
    positions = sorted(int(p) for p in positions)
    ref_set = set(positions if ref is None else (int(p) for p in ref))
    kept: list[int] = []
    kept_set: set[int] = set()
    for i in positions:
        pool = kept_set if chain else ref_set
        if any((i - d) in pool for d in range(1, days + 1)):
            continue
        kept.append(i)
        kept_set.add(i)
    return kept


def boot_ci(df: pd.DataFrame, col: str, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """日付単位のブートストラップによる col の平均の 95% 区間 (同日の複数銘柄はまとめて再標本化)。"""
    if len(df) < 3:
        return (np.nan, np.nan)
    by_day = df.groupby("signal_date")[col].agg(["sum", "size"])
    sums, sizes = by_day["sum"].to_numpy(), by_day["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(by_day), (reps, len(by_day)))
    boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def boot_diff_ci(df: pd.DataFrame, keep: pd.Series, col: str, reps: int = 2000,
                 seed: int = 0) -> tuple[float, float, float]:
    """残存群 (keep=True) と除外群 (keep=False) の col 平均の差 (残存 − 除外) と日付ブートストラップ 95% 区間。

    どちらかの群が空のときは (nan, nan, nan)。日付ごとに両群の和と件数を持ち、日付を再標本化する。
    """
    a, b = df[keep.to_numpy()], df[~keep.to_numpy()]
    if a.empty or b.empty:
        return (np.nan, np.nan, np.nan)
    tab = pd.DataFrame({
        "ka": a.groupby("signal_date")[col].sum(), "na": a.groupby("signal_date")[col].size(),
        "kb": b.groupby("signal_date")[col].sum(), "nb": b.groupby("signal_date")[col].size(),
    }).fillna(0.0)
    v = tab.to_numpy()
    point = a[col].mean() - b[col].mean()
    idx = np.random.default_rng(seed).integers(0, len(tab), (reps, len(tab)))
    s = v[idx].sum(axis=1)                      # (reps, 4)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    diff = diff[np.isfinite(diff)]
    if len(diff) < reps * 0.5:
        return (float(point), np.nan, np.nan)
    return float(point), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def episodes(dates, gap_days: int = 5) -> int:
    """onset 日のかたまり数: 前の onset 日から gap_days 営業日 (近似: 暦日 gap_days*7/5) 以内に続くものは同一。"""
    d = pd.Series(sorted(pd.to_datetime(pd.Index(dates)).unique()))
    if d.empty:
        return 0
    gap = pd.Timedelta(days=int(np.ceil(gap_days * 7 / 5)))
    return int(1 + (d.diff().dropna() > gap).sum())


# ---------------------------------------------------------------------------
# データ取得と onset・トレードの構築
# ---------------------------------------------------------------------------
def fetch_prices(tickers, cache: Path | None) -> dict:
    if cache and cache.exists():
        return pickle.loads(cache.read_bytes())
    end = us_eastern_today()
    out = {}
    for t in tickers:
        try:
            out[t] = fetch_ohlcv(t, START_FETCH, end)
        except DataFetchError as e:
            print(f"  {t}: 取得失敗 ({e})", file=sys.stderr)
    if cache:
        cache.write_bytes(pickle.dumps(out))
    return out


def ticker_frames(raw: pd.DataFrame, ticker_class: str) -> pd.DataFrame:
    """本番の逆張りシグナル計算を呼び、onset 判定に必要な列とバー位置を付けて返す。"""
    params = {**swing.SIGNAL_PARAMS, "ticker_class": ticker_class}
    df = calculate_indicators_and_signals(None, raw.copy(), params, STRATEGY)
    df = df.copy()
    pos = raw.index.get_indexer(df.index)
    assert (pos >= 0).all(), "シグナル計算結果の index が元データに無い"
    df["pos"] = pos
    return df


def build_trades(prices: dict, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """全銘柄の onset (各案のフラグ付き) トレードと、毎日買いのベーストレードを作る。"""
    onset_rows, base_rows, meta = [], [], {"splits_suspect": []}
    for ticker, raw in prices.items():
        ticker_class = resolve_ticker_class(ticker, config)
        if ticker_class == "inverse_lev":
            continue                                   # G1: インバース型は BUY 禁止
        step = raw["close"].pct_change().abs()
        if (step > 0.5).any():
            meta["splits_suspect"].append((ticker, str(step.idxmax().date()), float(step.max())))
        df = ticker_frames(raw, ticker_class)
        close, ema200 = df["close"], df["ema200"]
        buy = df["composite_signal"] == "BUY"
        cond_ema = close > ema200
        strict = strict_trend_ok(close, ema200)
        rising40 = df["sma_long"] > df["sma_long"].shift(10)           # long_ma_rising_c
        onset_a = onset_mask(buy)
        pos = df["pos"].to_numpy()

        def positions(mask: pd.Series) -> list[int]:
            return [int(p) for p in pos[mask.to_numpy()]]

        pa = positions(onset_a)
        pb = positions(onset_a & strict)
        pe = positions(onset_a & cond_ema)
        pbp = positions(onset_mask(buy & strict))
        sets = {
            "A": pa, "B": pb, "E": pe, "Bp": pbp,
            "C": apply_cooldown(pa),
            "D": apply_cooldown(pb),
            "Dp": apply_cooldown(pbp),
            "Cc": apply_cooldown(pa, chain=True),
            "Dc": apply_cooldown(pb, chain=True),
        }
        union = sorted(set().union(*sets.values()))
        trades = swing.simulate_plan(raw, union, STOP_ATR, HOLD_DAYS)
        if not trades.empty:
            date_to_pos = {raw.index[p]: p for p in union}
            trades["pos"] = trades["signal_date"].map(date_to_pos)
            closes = raw["close"].to_numpy(dtype=float)
            trades["fwd10"] = [100.0 * (closes[p + HOLD_DAYS] / closes[p] - 1) for p in trades["pos"]]
            feat = df.set_index("pos")
            for name, s in (("close_gt_ema200", cond_ema), ("ema200_up20", df["ema200"] > df["ema200"].shift(EMA200_SLOPE_LAG)),
                            ("rising40", rising40)):
                trades[name] = trades["pos"].map(pd.Series(s.to_numpy(), index=pos))
            trades["ema200_gap_pct"] = trades["pos"].map(
                pd.Series((100.0 * (close / ema200 - 1)).to_numpy(), index=pos))
            trades["rsi"] = trades["pos"].map(pd.Series(df["rsi"].to_numpy(), index=pos))
            for name, plist in sets.items():
                s = set(plist)
                trades[f"in{name}"] = trades["pos"].isin(s)
            prev_a = {p: (p - max([q for q in pa if q < p], default=None)) if any(q < p for q in pa) else np.nan
                      for p in pa}
            trades["days_since_prev_A"] = trades["pos"].map(prev_a)
            trades = trades.assign(ticker=ticker, ticker_class=ticker_class)
            onset_rows.append(trades)
        # 毎日買い (ベース): EMA200 が計算できる最初の日以降の全バー
        first = int(df["pos"].iloc[0])
        base = swing.simulate_plan(raw, range(first, len(raw)), STOP_ATR, HOLD_DAYS)
        if not base.empty:
            closes = raw["close"].to_numpy(dtype=float)
            bpos = raw.index.get_indexer(base["signal_date"])
            base["fwd10"] = [100.0 * (closes[p + HOLD_DAYS] / closes[p] - 1) for p in bpos]
            base_rows.append(base.assign(ticker=ticker, ticker_class=ticker_class))
    onsets = pd.concat(onset_rows, ignore_index=True)
    base = pd.concat(base_rows, ignore_index=True)
    onsets = onsets[onsets["signal_date"] >= SAMPLE_START].reset_index(drop=True)
    base = base[base["signal_date"] >= SAMPLE_START].reset_index(drop=True)
    return onsets, base, meta


# ---------------------------------------------------------------------------
# 集計
# ---------------------------------------------------------------------------
def in_window(df: pd.DataFrame, lo=None, hi=None) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if lo is not None:
        m &= df["signal_date"] >= lo
    if hi is not None:
        m &= df["signal_date"] <= hi
    return df[m]


def add_excess(T: pd.DataFrame, B: pd.DataFrame) -> pd.DataFrame:
    """T の各トレードに、同じ期間・同じクラスのベース (B) との差を付ける。"""
    T = T.copy()
    cls = B.groupby("ticker_class").agg(b_ret=("ret_pct", "mean"), b_win=("ret_pct", lambda x: (x > 0).mean() * 100),
                                        b_fwd=("fwd10", "mean"), b_up=("fwd10", lambda x: (x > 0).mean() * 100))
    tk = B.groupby("ticker")["ret_pct"].mean().rename("b_tkr")
    T = T.join(cls, on="ticker_class").join(tk, on="ticker")
    T["ex_cls"] = T["ret_pct"] - T["b_ret"]
    T["ex_win"] = (T["ret_pct"] > 0) * 100.0 - T["b_win"]
    T["ex_tkr"] = T["ret_pct"] - T["b_tkr"]
    T["net_ret"] = swing.net_ret_pct(T["ret_pct"], COST_SIDE_PCT)
    T["ex_net"] = T["net_ret"] - T["b_ret"]
    T["ex_fwd"] = T["fwd10"] - T["b_fwd"]
    T["ex_fwdwin"] = (T["fwd10"] > 0) * 100.0 - T["b_up"]
    return T


def stats(T: pd.DataFrame) -> dict:
    """add_excess 済みのトレード集合の指標。"""
    if T.empty:
        return {"n": 0}
    lo, hi = boot_ci(T, "ex_cls")
    tlo, thi = boot_ci(T, "ex_tkr")
    return {
        "n": len(T), "tk": T["ticker"].nunique(), "days": T["signal_date"].nunique(),
        "ep": episodes(T["signal_date"]),
        "win": (T["ret_pct"] > 0).mean() * 100, "avg": T["ret_pct"].mean(), "net": T["net_ret"].mean(),
        "R": T["r_multiple"].mean(), "stop": (T["reason"] == "stop").mean() * 100,
        "ex": T["ex_cls"].mean(), "lo": lo, "hi": hi, "exwin": T["ex_win"].mean(),
        "extk": T["ex_tkr"].mean(), "tlo": tlo, "thi": thi, "exnet": T["ex_net"].mean(),
        "exfwd": T["ex_fwd"].mean(), "exfwdwin": T["ex_fwdwin"].mean(), "worst": T["ret_pct"].min(),
    }


def fmt(x, nd=2, signed=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def ci(lo, hi):
    return "-" if not (np.isfinite(lo) and np.isfinite(hi)) else f"[{lo:+.1f}, {hi:+.1f}]"


def table_main(rows: dict[str, dict]) -> str:
    head = ("| 案 | 件数 | 銘柄 | 発生日 | かたまり | 勝率% | 平均% | コスト込み平均% | 平均R | 損切り% | "
            "クラス比エッジpt | 95%区間 | 勝率エッジpt | 銘柄補正差pt | 95%区間 | 10日終値エッジpt | 10日終値 勝率エッジpt |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for name, s in rows.items():
        if s.get("n", 0) == 0:
            lines.append(f"| {name} | 0 | | | | | | | | | | | | | | | |")
            continue
        lines.append(
            f"| {name} | {s['n']} | {s['tk']} | {s['days']} | {s['ep']} | {fmt(s['win'], 1)} | {fmt(s['avg'], 2, True)} | "
            f"{fmt(s['net'], 2, True)} | {fmt(s['R'], 2, True)} | {fmt(s['stop'], 0)} | {fmt(s['ex'], 2, True)} | "
            f"{ci(s['lo'], s['hi'])} | {fmt(s['exwin'], 1, True)} | {fmt(s['extk'], 2, True)} | "
            f"{ci(s['tlo'], s['thi'])} | {fmt(s['exfwd'], 2, True)} | {fmt(s['exfwdwin'], 1, True)} |")
    return "\n".join(lines)


def variant_set(T: pd.DataFrame, v: str) -> pd.DataFrame:
    return T[T[f"in{v}"]]


def split_report(onsets: pd.DataFrame, base: pd.DataFrame, lo, hi, variants, label: str) -> str:
    T = add_excess(in_window(onsets, lo, hi), in_window(base, lo, hi))
    rows = {LABELS[v]: stats(variant_set(T, v)) for v in variants}
    return f"#### {label}\n\n{table_main(rows)}\n"


def excluded_report(onsets, base, lo, hi, label) -> str:
    """除外群 (A から案で落ちるもの) の成績と、残存群との差 (日付ブートストラップ 95% 区間)。"""
    T = add_excess(in_window(onsets, lo, hi), in_window(base, lo, hi))
    A = variant_set(T, "A")
    rows = {}
    out = [f"#### {label}\n",
           "| 案 | 残存 n | 除外 n | 除外群 ユニーク銘柄 | 残存 エッジpt | 除外 エッジpt | 差(残存−除外)pt | 95%区間 | "
           "除外群 勝率% | 除外群 平均R | 除外群 平均% |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in ["B", "C", "D", "Bp", "E", "Cc", "Dc"]:
        keep = A["inA"] & A[f"in{v}"] if v in ("B", "C", "D", "E", "Cc", "Dc") else A[f"in{v}"]
        if v == "Bp":       # B' は A の部分集合とは限らないので A 内の一致分だけで比較する
            keep = A["inBp"]
        ex = A[~keep.to_numpy()]
        kp = A[keep.to_numpy()]
        d, dlo, dhi = boot_diff_ci(A, keep, "ex_cls")
        out.append(
            f"| {LABELS[v]} | {len(kp)} | {len(ex)} | {ex['ticker'].nunique() if len(ex) else 0} | "
            f"{fmt(kp['ex_cls'].mean(), 2, True)} | {fmt(ex['ex_cls'].mean(), 2, True)} | {fmt(d, 2, True)} | "
            f"{ci(dlo, dhi)} | {fmt((ex['ret_pct'] > 0).mean() * 100 if len(ex) else np.nan, 1)} | "
            f"{fmt(ex['r_multiple'].mean() if len(ex) else np.nan, 2, True)} | "
            f"{fmt(ex['ret_pct'].mean() if len(ex) else np.nan, 2, True)} |")
    return "\n".join(out) + "\n"


def by_period_report(onsets, base, hi, variants, title) -> str:
    """年別・IS/OOS の エッジ(クラス比) と件数。年ごとのベースは同じ年・同じクラス。"""
    out = [f"#### {title}\n", "| 案 | " + " | ".join(["2022-10〜12", "2023", "2024", "2025", "2026〜", "IS(〜2024)", "OOS(2025〜)"]) + " |",
           "|---|" + "---|" * 7]
    spans = [(pd.Timestamp("2022-10-31"), pd.Timestamp("2022-12-31")), (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31")),
             (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31")), (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")),
             (pd.Timestamp("2026-01-01"), hi), (SAMPLE_START, IS_END), (pd.Timestamp("2025-01-01"), hi)]
    cache = []
    for lo_, hi_ in spans:
        hi_ = min(hi_, hi)
        cache.append(add_excess(in_window(onsets, lo_, hi_), in_window(base, lo_, hi_)))
    for v in variants:
        cells = []
        for T in cache:
            s = variant_set(T, v)
            cells.append("-" if s.empty else f"{fmt(s['ex_cls'].mean(), 1, True)} (n={len(s)})")
        out.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
    # 除外群 (A−B, A−C) の年別
    for v, name in (("B", "B除外群 (A−B)"), ("C", "C除外群 (A−C)")):
        cells = []
        for T in cache:
            A = variant_set(T, "A")
            ex = A[~A[f"in{v}"].to_numpy()]
            cells.append("-" if ex.empty else f"{fmt(ex['ex_cls'].mean(), 1, True)} (n={len(ex)})")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def period_spans(hi) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    ts = pd.Timestamp
    spans = [("2022-10〜12", SAMPLE_START, ts("2022-12-31")), ("2023", ts("2023-01-01"), ts("2023-12-31")),
             ("2024", ts("2024-01-01"), ts("2024-12-31")), ("2025", ts("2025-01-01"), ts("2025-12-31")),
             ("2026〜", ts("2026-01-01"), hi), ("IS(〜2024)", SAMPLE_START, IS_END), ("OOS(2025〜)", ts("2025-01-01"), hi)]
    return [(n, lo, min(h, hi)) for n, lo, h in spans]


def diff_in_window(onsets, base, lo, hi, v):
    """窓内の A を案 v の残存/除外に分け、(残存n, 除外n, 残存エッジ, 除外エッジ, 差) を返す (ベースは同じ窓・同じクラス)。"""
    T = add_excess(in_window(onsets, lo, hi), in_window(base, lo, hi))
    A = variant_set(T, "A")
    keep = A[f"in{v}"]
    kept, ex = A[keep.to_numpy()], A[~keep.to_numpy()]
    d = kept["ex_cls"].mean() - ex["ex_cls"].mean() if len(kept) and len(ex) else np.nan
    return len(kept), len(ex), kept["ex_cls"].mean() if len(kept) else np.nan, ex["ex_cls"].mean() if len(ex) else np.nan, d


def diff_by_period_report(onsets, base, hi, title) -> str:
    out = [f"#### {title}\n", "各セル: 残存n / 除外n、差 (残存エッジ − 除外エッジ, pt)\n",
           "| 案 | " + " | ".join(n for n, _, _ in period_spans(hi)) + " |", "|---|" + "---|" * 7]
    for v in ("B", "C", "D"):
        cells = []
        for _, lo, h in period_spans(hi):
            nk, ne, _, _, d = diff_in_window(onsets, base, lo, h, v)
            cells.append(f"{nk}/{ne}、{fmt(d, 1, True)}")
        out.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def judge(onsets, base, lo, hi) -> tuple[dict, str]:
    """事前登録の判定基準 (docs/study_5-2_counter_buy.md) を機械的に当てはめる。"""
    T = add_excess(in_window(onsets, lo, hi), in_window(base, lo, hi))
    A = variant_set(T, "A")
    res = {}
    for v in ("B", "C"):
        keep = A[f"in{v}"]
        kept, ex = A[keep.to_numpy()], A[~keep.to_numpy()]
        d, dlo, dhi = boot_diff_ci(A, keep, "ex_cls")
        c1 = len(kept) >= 30 and kept["ticker"].nunique() >= 10
        c2 = len(ex) > 0 and ex["ex_cls"].mean() < 0
        c3 = bool(np.isfinite(dlo) and dlo > 0)
        is_oos = [diff_in_window(onsets, base, a, b, v)[4] for _, a, b in period_spans(hi)[5:]]
        c4 = all(np.isfinite(x) and x > 0 for x in is_oos)
        split = any(np.isfinite(x) and x > 0 for x in is_oos) and any(np.isfinite(x) and x < 0 for x in is_oos)
        yrs = [diff_in_window(onsets, base, a, b, v) for _, a, b in period_spans(hi)[:5]]
        lenient = [y for y in yrs if y[0] > 0 and y[1] > 0 and (y[0] + y[1]) >= 5]
        strict = [y for y in yrs if y[0] >= 5 and y[1] >= 5]
        c5_len = bool(lenient) and sum(y[4] > 0 for y in lenient) > len(lenient) / 2
        c5_str = bool(strict) and sum(y[4] > 0 for y in strict) > len(strict) / 2
        if (np.isfinite(d) and d < 0) or split or (len(ex) > 0 and ex["ex_cls"].mean() > 0):
            verdict = "不採用"
        elif c1 and c2 and c3 and c4 and c5_len:
            verdict = "採用推奨"
        else:
            verdict = "判断保留"
        res[v] = dict(c1=c1, c2=c2, c3=c3, c4=c4, c5_lenient=c5_len, c5_strict=c5_str,
                      n_year_lenient=len(lenient), n_year_strict=len(strict), diff=d, lo=dlo, hi=dhi,
                      kept=len(kept), excluded=len(ex), verdict=verdict)
    lines = ["| 案 | ①残存30件・10銘柄以上 | ②除外群エッジ<0 | ③差>0 かつ区間下限>0 | ④IS/OOS とも差>0 | ⑤年別で過半 (緩い解釈 / 厳しい解釈) | 差 pt [95%区間] | 判定 |",
             "|---|---|---|---|---|---|---|---|"]
    yn = lambda b: "○" if b else "×"
    for v, r in res.items():
        lines.append(f"| {LABELS[v]} | {yn(r['c1'])} ({r['kept']}) | {yn(r['c2'])} (除外 {r['excluded']}) | {yn(r['c3'])} | {yn(r['c4'])} | "
                     f"{yn(r['c5_lenient'])} ({r['n_year_lenient']}年) / {yn(r['c5_strict'])} ({r['n_year_strict']}年) | "
                     f"{fmt(r['diff'], 2, True)} {ci(r['lo'], r['hi'])} | **{r['verdict']}** |")
    d_ok = res["B"]["verdict"] == "採用推奨" and res["C"]["verdict"] == "採用推奨"
    lines.append(f"\nD (B+C) は B と C がともに採用推奨のときのみ推奨: **{'推奨' if d_ok else '推奨しない'}**")
    return res, "\n".join(lines)


def by_class_report(onsets, base, lo, hi, variants, title) -> str:
    out = [f"#### {title}\n"]
    for cls in ("plain", "long_lev"):
        T = add_excess(in_window(onsets, lo, hi), in_window(base, lo, hi))
        T = T[T["ticker_class"] == cls]
        rows = {LABELS[v]: stats(variant_set(T, v)) for v in variants}
        out.append(f"**{cls}**\n\n{table_main(rows)}\n")
    return "\n".join(out)


def check_vs_backfill(onsets: pd.DataFrame, prices: dict, config: dict) -> str:
    """本番と同じ計算で出した A の onset が、4 年バックフィル CSV の逆張りBUY onset と一致するか。"""
    path = ROOT / "results" / "signals_history_backfill.csv"
    if not path.exists():
        return "(バックフィル CSV 無し)"
    bf = pd.read_csv(path, parse_dates=["signal_date"])
    bf = bf[(bf["strategy"] == STRATEGY)].sort_values(["ticker", "signal_date"])
    bf["prev"] = bf.groupby("ticker")["signal"].shift(1)
    csv_on = bf[(bf["signal"] == "BUY") & (bf["prev"] != "BUY")]
    csv_on = csv_on[csv_on["ticker_class"] != "inverse_lev"]
    csv_set = set(zip(csv_on["ticker"], csv_on["signal_date"]))
    mine = onsets[onsets["inA"]]
    mine_set = set(zip(mine["ticker"], mine["signal_date"]))
    # 10 日先が未確定の onset は simulate_plan に含まれないため、CSV 側も同じ条件 (10 日先まで確定) に揃える
    horizon_limit = {}
    for t, raw in prices.items():
        horizon_limit[t] = raw.index[len(raw) - 1 - HOLD_DAYS] if len(raw) > HOLD_DAYS else pd.Timestamp.min
    csv_cmp = {(t, d) for (t, d) in csv_set if d >= SAMPLE_START and d <= horizon_limit.get(t, pd.Timestamp.min)
               and d <= bf["signal_date"].max()}
    mine_cmp = {(t, d) for (t, d) in mine_set if d <= bf["signal_date"].max()}
    both = csv_cmp & mine_cmp
    only_csv, only_mine = csv_cmp - mine_cmp, mine_cmp - csv_cmp
    return (f"一致 {len(both)} / CSV のみ {len(only_csv)} / 本検証のみ {len(only_mine)} "
            f"(CSV onset {len(csv_cmp)}、2022-10-31〜{bf['signal_date'].max().date()}、10日先確定分のみ)\n"
            f"CSV のみ (先頭): {sorted(only_csv)[:6]}\n本検証のみ (先頭): {sorted(only_mine)[:6]}")


def live_cases(onsets: pd.DataFrame, base: pd.DataFrame) -> str:
    """ライブ v7 (2026-09-03〜) の逆張りBUY onset が各案でどう扱われるか (記述のみ。判定には使わない)。"""
    L = onsets[(onsets["inA"]) & (onsets["signal_date"] >= pd.Timestamp("2026-09-03"))].sort_values(["signal_date", "ticker"])
    if L.empty:
        return "(該当なし)"
    lines = ["| 日付 | 銘柄 | クラス | ema200比% | ema200上向き(20日) | 40日EMA上向き(10日) | 直前A onsetからの営業日 | "
             "B | C | D | B' | 10日リターン% (sim) | 損切り | 10日終値リターン% |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    mark = lambda b: "残す" if b else "**除外**"
    for r in L.itertuples():
        lines.append(
            f"| {r.signal_date.date()} | {r.ticker} | {r.ticker_class} | {fmt(r.ema200_gap_pct, 1, True)} | "
            f"{'Y' if r.ema200_up20 else 'N'} | {'Y' if r.rising40 else 'N'} | "
            f"{'-' if pd.isna(r.days_since_prev_A) else int(r.days_since_prev_A)} | {mark(r.inB)} | {mark(r.inC)} | "
            f"{mark(r.inD)} | {mark(r.inBp)} | {fmt(r.ret_pct, 1, True)} | {'損切り' if r.reason == 'stop' else ''} | {fmt(r.fwd10, 1, True)} |")
    s_rows = {}
    for v in ("A", "B", "C", "D"):
        s = L[L[f"in{v}"]]
        s_rows[v] = (len(s), s["ticker"].nunique() if len(s) else 0,
                     s["ret_pct"].mean() if len(s) else np.nan, (s["ret_pct"] > 0).mean() * 100 if len(s) else np.nan)
    lines.append("")
    lines.append("| 案 | 件数 | 銘柄 | 平均% (sim 10日) | 勝率% |\n|---|---|---|---|---|")
    for v, (n, k, avg, w) in s_rows.items():
        lines.append(f"| {LABELS[v]} | {n} | {k} | {fmt(avg, 2, True)} | {fmt(w, 1)} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="逆張りBUY 厳格化・クールダウンの検証 (タスク 5-2)")
    ap.add_argument("--cache", type=Path, default=None, help="価格データの保存・再利用先 (pickle)")
    ap.add_argument("--out", type=Path, default=None, help="結果の markdown を書き出すパス")
    args = ap.parse_args()

    config = toml.load(ROOT / "config.toml")
    tickers = [t for t in config["batch"]["tickers"] if resolve_ticker_class(t, config) != "inverse_lev"]
    prices = fetch_prices(tickers, args.cache)
    missing = [t for t in tickers if t not in prices]
    if missing:
        sys.exit(f"価格を取得できない銘柄があるため中止します (捏造しない): {missing}")
    onsets, base, meta = build_trades(prices, config)
    last_date = max(raw.index[-1] for raw in prices.values())
    judge_hi = MOTIVE_START - pd.Timedelta(days=1)

    parts = []
    emit = parts.append
    emit(f"# 5-2 検証結果 (自動生成)\n\n- データ: Yahoo (auto_adjust)、{len(prices)} 銘柄 (plain + long_lev)、最終バー {last_date.date()}")
    emit(f"- シグナル日 {SAMPLE_START.date()} 〜、判定サンプル = 〜{judge_hi.date()} (動機期間 {MOTIVE_START.date()}〜 を除外)")
    emit(f"- 毎日買いベース: {len(base)} トレード / A の onset: {int(onsets['inA'].sum())} 件 (10日先確定分)")
    if meta["splits_suspect"]:
        emit(f"- 日次 50% 超の変動 (分割の疑い): {meta['splits_suspect']}")
    emit("\n## 0. 本番計算とバックフィル CSV の一致確認\n\n" + check_vs_backfill(onsets, prices, config))
    emit("\n## 1. 主要比較 (10日・simulate_plan)\n")
    emit(split_report(onsets, base, SAMPLE_START, judge_hi, VARIANTS, "判定サンプル (〜2026-10-16)"))
    emit(split_report(onsets, base, SAMPLE_START, None, VARIANTS, "全期間 (動機期間を含む・参考)"))
    emit(split_report(onsets, base, MOTIVE_START, None, VARIANTS, "動機期間のみ (2026-10-17〜・記述のみ)"))
    emit("\n## 2. 除外群の中身 (A から落ちるもの) と残存群との差\n")
    emit(excluded_report(onsets, base, SAMPLE_START, judge_hi, "判定サンプル"))
    emit(excluded_report(onsets, base, SAMPLE_START, None, "全期間 (参考)"))
    emit("\n## 3. 年別・IS/OOS (判定サンプル)\n")
    emit(by_period_report(onsets, base, judge_hi, VARIANTS, "クラス比エッジ pt (件数)"))
    emit(diff_by_period_report(onsets, base, judge_hi, "残存群 − 除外群 の差 (期間別・判定サンプル)"))
    emit("\n## 3b. 事前登録の判定基準への当てはめ (判定サンプル)\n")
    emit(judge(onsets, base, SAMPLE_START, judge_hi)[1])
    emit("\n## 4. クラス別 (判定サンプル)\n")
    emit(by_class_report(onsets, base, SAMPLE_START, judge_hi, VARIANTS, "plain / long_lev"))
    emit("\n## 5. 参考 (判定には使わない: onset 取り直し・傾き条件なし・クールダウンの数え方)\n")
    emit(split_report(onsets, base, SAMPLE_START, judge_hi, ["A"] + REFERENCE_VARIANTS, "判定サンプル"))
    emit("\n## 6. ライブ v7 の逆張りBUY (2026-09-03〜・動機データ。判定には使わない)\n")
    emit(live_cases(onsets, base))
    text = "\n".join(parts)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
