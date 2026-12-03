#!/usr/bin/env python3
"""
シグナル実績トラッキング
日次バッチが出したシグナルを CSV に蓄積し、N営業日後のフォワードリターンで
「新規シグナル発生ベースの勝率」を自動計測してレポートを生成する。

設計:
- 蓄積先は results/signals_history.csv (git にコミットできるテキスト形式)
- 重複排除キーは (signal_date, ticker, strategy)。土日や休場日の再実行は
  signal_date が変わらないため自然に重複排除される
- 勝率は「新規シグナル発生」(前営業日と異なるシグナルに変わった日) のみで計測。
  連日同じシグナルが続く分を数えると重複カウントで精度が歪むため
- SELL シグナルの勝ちは「その後に価格が下がったこと」と定義する

使い方:
    python signal_tracker.py backfill   # 既存の signals_*.txt から履歴を再構築
    python signal_tracker.py report     # レポートのみ再生成
    (通常は batch_runner.py から自動で ingest + report が呼ばれる)
"""
import re
import sys
import logging
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
CONFIG_PATH = SCRIPT_DIR / "config.toml"
RESULTS_DIR_DEFAULT = SCRIPT_DIR / "results"
HISTORY_NAME = "signals_history.csv"
REPORT_NAME = "performance_report.txt"

TICKER_CLASS_PLAIN = "plain"
TICKER_CLASS_INVERSE_LEV = "inverse_lev"

# フォワードリターンの計測ホライズン (営業日)
HORIZONS = (5, 10, 20)

# score/adx/ret_5d/ticker_class は 2026-07 の計測強化で追加 (それ以前の行は NaN)
# raw_signal は 2026-09 のシャドー計測で追加: ゲート適用前の生シグナル。
# signal (最終) と raw_signal (生) が異なる行 = ゲートが抑制したシグナル
HISTORY_COLUMNS = ["signal_date", "ticker", "strategy", "signal", "close", "rsi", "deviation",
                   "score", "adx", "ret_5d", "ticker_class", "raw_signal"]

# シグナルロジックの変更履歴 (版別集計に使用)。
# ロジックを変更したら「新ロジックで初めて計算される signal_date」を追記する。
LOGIC_VERSIONS = [
    ("2026-04-09", "v1 初期ロジック"),
    ("2026-06-09", "v2 ナイフ回避・踏み上げ防止フィルタ"),
    ("2026-07-06", "v3 商品クラスゲート・SELL発火適正化"),
    ("2026-07-07", "v4 押し目リバウンドBUY追加"),
    ("2026-09-02", "v5 押し目リバウンドBUY撤回 (実測で予測を大幅に下回ったため)"),
    ("2026-09-02", "v6 plain銘柄のトレンドSELL禁止 (G6) + シャドー計測開始"),
    ("2026-09-03", "v7 SELLをインバース型限定に統一 (G7, 4年バックフィル検証)"),
]

_TXT_LINE_RE = re.compile(
    r"^\s+([A-Z]+)\s+(🟢 BUY|🔴 SELL|⚪ HOLD)\s+([\d.]+)\s+([\d.]+)\s+([+\-][\d.]+)%"
)
_SIGNAL_MAP = {"🟢 BUY": "BUY", "🔴 SELL": "SELL", "⚪ HOLD": "HOLD"}


# ---------------------------------------------------------------------------
# 履歴 CSV の読み書き
# ---------------------------------------------------------------------------
def load_history(results_dir: Path = RESULTS_DIR_DEFAULT) -> pd.DataFrame:
    path = results_dir / HISTORY_NAME
    if not path.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    df = pd.read_csv(path, dtype={"signal_date": str, "ticker": str, "strategy": str, "signal": str})
    # 旧フォーマットの CSV に後から追加された列を補完 (NaN 埋め)
    return df.reindex(columns=HISTORY_COLUMNS)


def save_history(df: pd.DataFrame, results_dir: Path = RESULTS_DIR_DEFAULT) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(["signal_date", "strategy", "ticker"]).reset_index(drop=True)
    df.to_csv(results_dir / HISTORY_NAME, index=False)


def last_signal_dates(results_dir: Path = RESULTS_DIR_DEFAULT) -> dict[tuple[str, str], str]:
    """履歴に記録済みの (ticker, strategy) ごとの最終 signal_date (ISO 文字列)。"""
    hist = load_history(results_dir)
    if hist.empty:
        return {}
    last = hist.groupby(["ticker", "strategy"])["signal_date"].max()
    return {k: str(v) for k, v in last.items()}


def ingest(rows: list[dict], results_dir: Path = RESULTS_DIR_DEFAULT) -> int:
    """batch_runner が計算した当日分のシグナルを履歴に追記する。

    rows は batch_runner.run() が組み立てる dict のリスト
    (signal_date / ticker / strategy / close / composite_signal / rsi / deviation を含む)。
    戻り値は追加された行数。
    """
    if not rows:
        return 0
    new = pd.DataFrame([
        {
            "signal_date": r["signal_date"],
            "ticker": r["ticker"],
            "strategy": r["strategy"],
            "signal": r["composite_signal"],
            "close": r["close"],
            "rsi": r.get("rsi", np.nan),
            "deviation": r.get("deviation", np.nan),
            "score": r.get("score", np.nan),
            "adx": r.get("adx", np.nan),
            "ret_5d": r.get("ret_5d", np.nan),
            "ticker_class": r.get("ticker_class", np.nan),
            "raw_signal": r.get("raw_signal", np.nan),
        }
        for r in rows
    ])
    hist = load_history(results_dir)
    before = len(hist)
    merged = pd.concat([hist, new], ignore_index=True)
    # 同一キーは後勝ち (再実行時に最新の計算結果を採用)
    merged = merged.drop_duplicates(subset=["signal_date", "ticker", "strategy"], keep="last")
    save_history(merged, results_dir)
    added = len(merged) - before
    logger.info(f"シグナル履歴に {added} 行追加 (合計 {len(merged)} 行)")
    return added


# ---------------------------------------------------------------------------
# 既存テキストレポートからのバックフィル
# ---------------------------------------------------------------------------
def backfill_from_text(results_dir: Path = RESULTS_DIR_DEFAULT) -> pd.DataFrame:
    """results/signals_*.txt を解析して履歴 CSV を再構築する。

    旧フォーマットには signal_date (データの日付) が無く実行日のみのため、
    - 全銘柄の終値が前回と同一の実行 (休場日の再実行) を除外し、
    - signal_date = 実行日の前日 (米国市場の終値確定日) として近似する。
    """
    rows = []
    for path in sorted(results_dir.glob("signals_*.txt")):
        m = re.search(r"signals_(\d{4}-\d{2}-\d{2})", path.name)
        if not m:
            continue
        run_date = m.group(1)
        strategy = None
        for line in path.read_text(encoding="utf-8").splitlines():
            sm = re.match(r"【(.+)】", line.strip())
            if sm:
                strategy = sm.group(1)
                continue
            lm = _TXT_LINE_RE.match(line)
            if lm and strategy:
                rows.append({
                    "run_date": run_date,
                    "ticker": lm.group(1),
                    "strategy": strategy,
                    "signal": _SIGNAL_MAP[lm.group(2)],
                    "close": float(lm.group(3)),
                    "rsi": float(lm.group(4)),
                    "deviation": float(lm.group(5)),
                })

    if not rows:
        logger.warning("バックフィル対象のテキストレポートが見つかりません")
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    df = pd.DataFrame(rows)

    # 休場日 (土日・祝日) の実行を除外: 終値パネルが前回保持分と完全一致なら新データなし
    kept_dates = []
    prev_panel = None
    for d in sorted(df["run_date"].unique()):
        panel = (df[df["run_date"] == d]
                 .pivot_table(index="ticker", columns="strategy", values="close")
                 .sort_index())
        if prev_panel is not None and panel.equals(prev_panel):
            continue
        kept_dates.append(d)
        prev_panel = panel

    df = df[df["run_date"].isin(kept_dates)].copy()
    # データの日付 ≒ 実行日の前日 (JST 朝の実行時点で確定している米国市場の終値)
    df["signal_date"] = (pd.to_datetime(df["run_date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    df = df.reindex(columns=HISTORY_COLUMNS)

    # 既存履歴とマージ (実測の signal_date を持つ新形式の行を優先)
    hist = load_history(results_dir)
    merged = pd.concat([df, hist], ignore_index=True)
    merged = merged.drop_duplicates(subset=["signal_date", "ticker", "strategy"], keep="last")
    save_history(merged, results_dir)
    logger.info(f"バックフィル完了: {len(kept_dates)} 営業日 / {len(merged)} 行")
    return merged


# ---------------------------------------------------------------------------
# フォワードリターン計測
# ---------------------------------------------------------------------------
# 併合・分割の判定パラメータ。
# 一般的な分割比率 (2, 3, 4, 5, 10, 20 およびその逆数) に対する相対誤差
# |step / r - 1| が SPLIT_TOLERANCE 以内なら、その整数比 r へ丸めて過去側を補正し、
# 分割当日の実際の日次変動成分 (残差) を温存する。
# 候補外の比率でも SPLIT_RATIO 以上 (または 1/SPLIT_RATIO 以下) の極端な跳ねは
# 最寄りの整数比に丸めて補正する。
# 4年バックフィル・本番履歴の3倍レバETF急変 (SOXS -56.0% [step=0.4402],
# SOXL +54.8% [step=1.5479], SOXS -40.9% [step=0.5905]) を実測検証し、
# ±10% 許容幅で誤検出ゼロかつ実測の 1:10 併合 (SOXS step=9.888) を正確に捕捉する設計。
SPLIT_RATIO = 4.0
SPLIT_CANDIDATES = (2, 3, 4, 5, 10, 20)
SPLIT_TOLERANCE = 0.10


def _detect_split_multiplier(
    step: float,
    candidates: tuple[int, ...] = SPLIT_CANDIDATES,
    tolerance: float = SPLIT_TOLERANCE,
    extreme_ratio: float = SPLIT_RATIO,
) -> float:
    """前日比 step から分割/併合の整数比倍率を推定する。該当しなければ 1.0。

    step / r - 1 は分割当日の実際の日次リターンに相当するため、
    |step / r - 1| <= tolerance を満たす最も近い候補比 r を返す。
    """
    if not np.isfinite(step) or step <= 0:
        return 1.0

    best_r = None
    best_err = float("inf")
    for k in candidates:
        for r in (float(k), 1.0 / k):
            err = abs(step / r - 1.0)
            if err <= tolerance and err < best_err:
                best_err = err
                best_r = r
    if best_r is not None:
        return best_r

    if step >= extreme_ratio:
        return float(max(2, round(step)))
    if step <= 1.0 / extreme_ratio:
        return 1.0 / float(max(2, round(1.0 / step)))
    return 1.0


def adjust_for_splits(
    series: pd.Series,
    ratio: float = SPLIT_RATIO,
    candidates: tuple[int, ...] = SPLIT_CANDIDATES,
    tolerance: float = SPLIT_TOLERANCE,
) -> pd.Series:
    """未調整の株式分割/併合を検出し、整数比で過去側を遡って補正する。

    yfinance の終値が分割/併合を反映しないまま記録されると、その日をまたぐ
    フォワードリターンが桁違いの値になり平均値を壊す
    (実例: SOXS 2026-07-15 に +889% の跳ね。トレンドSELLの10日平均が
     -1.5% → -21.3% と 14 倍に歪んだ)。

    前日比 step そのものを過去側へ乗算すると分割当日の実リターンが 0% に潰れるため、
    一般的な分割比率 (2, 3, 4, 5, 10, 20 およびその逆数) に近い極端なギャップを
    整数比に丸めて過去側へ乗算し、分割当日の残差 (実変動) を残す。
    """
    s = series.dropna()
    if len(s) < 2:
        return series

    prev = s.shift(1)
    step = s / prev
    valid = (s > 0) & (prev > 0) & np.isfinite(step)

    if candidates:
        min_k = min(candidates)
        upper_bound = min(min_k * (1.0 - tolerance), ratio)
        lower_bound = max((1.0 / min_k) * (1.0 + tolerance), 1.0 / ratio)
    else:
        upper_bound = ratio
        lower_bound = 1.0 / ratio

    suspect = valid & ((step >= upper_bound) | (step <= lower_bound))
    if not suspect.any():
        return series

    step_vals = step.to_numpy(dtype=float)
    mult_vals = np.ones(len(s), dtype=float)
    for pos in np.flatnonzero(suspect.to_numpy()):
        mult_vals[pos] = _detect_split_multiplier(
            float(step_vals[pos]),
            candidates=candidates,
            tolerance=tolerance,
            extreme_ratio=ratio,
        )

    if np.all(mult_vals == 1.0):
        return series

    # factor[j] = j より後に起きた全分割の整数倍率の積
    mult = pd.Series(mult_vals, index=s.index, dtype=float)
    factor = mult[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return series.reindex(s.index).mul(factor).reindex(series.index)


def _price_panel(hist: pd.DataFrame) -> pd.DataFrame:
    """signal_date × ticker の終値パネル (分割補正済み)。

    戦略間で終値は同一なので任意の戦略の行から構築する。呼び出し前に
    hist["signal_date"] は pd.to_datetime 済みであること。
    """
    return (hist.pivot_table(index="signal_date", columns="ticker", values="close", aggfunc="last")
            .sort_index()
            .apply(adjust_for_splits))


def _load_ticker_class_config(config_path: Path = CONFIG_PATH) -> dict[str, str]:
    """config.toml の [ticker_classes] を {ticker: ticker_class} 辞書として読み込む。"""
    if not config_path.exists():
        return {}
    try:
        with config_path.open("rb") as f:
            cfg = tomllib.load(f)
    except Exception as e:
        logger.warning(f"config.toml の読み込みに失敗しました ({config_path}): {e}")
        return {}
    mapping: dict[str, str] = {}
    for cls, tickers in cfg.get("ticker_classes", {}).items():
        for t in tickers:
            mapping[str(t)] = str(cls)
    return mapping


def _resolve_ticker_classes(
    hist: pd.DataFrame,
    tickers,
    config_path: Path = CONFIG_PATH,
) -> dict[str, str]:
    """各銘柄の ticker_class を解決する。

    hist 内の非欠損値を優先し、旧履歴等で NaN (または列なし) の銘柄は
    config.toml の [ticker_classes] から補完する (未記載は plain)。
    """
    from_hist: dict[str, str] = {}
    if "ticker_class" in hist.columns:
        valid = hist[hist["ticker_class"].notna()].copy()
        if not valid.empty:
            valid["ticker_class"] = valid["ticker_class"].astype(str).str.strip()
            valid = valid[valid["ticker_class"] != ""]
            if not valid.empty:
                if "signal_date" in valid.columns:
                    valid = valid.sort_values("signal_date")
                from_hist = valid.groupby("ticker")["ticker_class"].last().to_dict()

    missing = [t for t in tickers if t not in from_hist]
    cfg_map = _load_ticker_class_config(config_path) if missing else {}
    return {
        t: from_hist.get(t, cfg_map.get(t, TICKER_CLASS_PLAIN))
        for t in tickers
    }


def _summarize_forward_returns(vals: pd.Series) -> dict | None:
    vals = vals.dropna()
    if vals.empty:
        return None
    return {
        "n": len(vals),
        "up_rate": 100.0 * (vals > 0).mean(),
        "avg_pct": 100.0 * vals.mean(),
    }


def compute_base_rates(hist: pd.DataFrame, horizons=HORIZONS) -> dict:
    """「何もせず単純保有した場合」のフォワードリターン (ベースレート)。

    シグナルの勝率は、同期間に発火対象ユニバースを単純保有していただけの場合を
    上回って初めて意味を持つ。全体に加えて、BUY許可群 (ticker_class != 'inverse_lev')
    および SELL許可群 (ticker_class == 'inverse_lev') それぞれの単純保有リターンを返す。
    旧履歴で ticker_class が NaN の行は config.toml の [ticker_classes] から解決する。

    戻り値:
        {horizon: {
            "n": 全体観測数, "up_rate": 全体上昇率(%), "avg_pct": 全体平均リターン(%),
            "buy":  {"n": ..., "up_rate": ..., "avg_pct": ...},  # BUY許可群 (存在時)
            "sell": {"n": ..., "up_rate": ..., "avg_pct": ...},  # SELL許可群 (存在時)
        }}
    """
    if hist.empty:
        return {}

    hist = hist.copy()
    hist["signal_date"] = pd.to_datetime(hist["signal_date"])
    panel = _price_panel(hist)
    class_map = _resolve_ticker_classes(hist, panel.columns)
    buy_tickers = [t for t in panel.columns if class_map[t] != TICKER_CLASS_INVERSE_LEV]
    sell_tickers = [t for t in panel.columns if class_map[t] == TICKER_CLASS_INVERSE_LEV]

    rates = {}
    for n in horizons:
        fwd = panel.shift(-n) / panel - 1
        overall = _summarize_forward_returns(fwd.stack())
        if overall is None:
            continue
        entry = dict(overall)
        if buy_tickers:
            buy_base = _summarize_forward_returns(fwd[buy_tickers].stack())
            if buy_base is not None:
                entry["buy"] = buy_base
        if sell_tickers:
            sell_base = _summarize_forward_returns(fwd[sell_tickers].stack())
            if sell_base is not None:
                entry["sell"] = sell_base
        rates[n] = entry
    return rates


def compute_onset_performance(hist: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """新規シグナル発生ごとのフォワードリターンを計算する。

    戻り値: 1行 = 1つの新規シグナル発生。fwd_{n}d 列は営業日ベースの
    その後のリターン (SELL は符号反転済み = プラスなら「正解」)。
    """
    if hist.empty:
        return pd.DataFrame()

    hist = hist.copy()
    hist["signal_date"] = pd.to_datetime(hist["signal_date"])

    px = _price_panel(hist)

    onsets = []
    for (strategy, ticker), g in hist.groupby(["strategy", "ticker"]):
        g = g.sort_values("signal_date")
        prev_signal = None
        for _, r in g.iterrows():
            if r["signal"] != "HOLD" and r["signal"] != prev_signal:
                onsets.append(r)
            prev_signal = r["signal"]

    if not onsets:
        return pd.DataFrame()

    out = pd.DataFrame(onsets)
    series_cache = {t: px[t].dropna() for t in out["ticker"].unique()}
    for n in horizons:
        vals = []
        for r in out.itertuples():
            s = series_cache[r.ticker]
            i = s.index.searchsorted(r.signal_date, side="right") - 1
            if i < 0 or i + n >= len(s):
                vals.append(np.nan)
                continue
            ret = s.iloc[i + n] / s.iloc[i] - 1
            vals.append(ret if r.signal == "BUY" else -ret)
        out[f"fwd_{n}d"] = vals
    return out.reset_index(drop=True)


def compute_suppressed_performance(hist: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """ゲートが抑制したシグナル (シャドー計測) のフォワードリターン。

    raw_signal (ゲート適用前) を正とみなして onset を取り、その時点の最終シグナル
    (signal) が raw と異なる = ゲートに止められたものだけを返す。
    ゲートの遡及シミュレーションは「同じ状況で同じ onset が出た」という近似だが、
    こちらは実際に止めたシグナルのその後を直接測るため、ゲートの妥当性検証として厳密。
    2026-09 以降の行にのみ raw_signal がある。
    """
    if hist.empty or "raw_signal" not in hist.columns:
        return pd.DataFrame()
    shadow = hist[hist["raw_signal"].notna()].copy()
    if shadow.empty:
        return pd.DataFrame()
    shadow["actual_signal"] = shadow["signal"]
    shadow["signal"] = shadow["raw_signal"]
    onsets = compute_onset_performance(shadow, horizons)
    if onsets.empty:
        return onsets
    return onsets[onsets["actual_signal"] != onsets["signal"]].reset_index(drop=True)


def summarize(onsets: pd.DataFrame, horizons=HORIZONS, base_rates: dict | None = None) -> pd.DataFrame:
    """戦略×シグナル×ホライズンごとの 件数 / 勝率 / 平均 / 中央値。

    base_rates (compute_base_rates の戻り値) を渡すと、同期間に何もせず
    保有しただけの場合との差分 (エッジ) を追加で計算する。
    BUY は BUY許可群 ("buy")、SELL は SELL許可群 ("sell") のベースレートを優先し、
    該当群のデータが無い場合は全体ベースにフォールバックする。
    SELL は fwd_{n}d が符号反転済み (下落が「勝ち」) のため、比較対象のベースレートも反転させる。
    """
    if onsets.empty:
        return pd.DataFrame()
    recs = []
    for (strategy, signal), g in onsets.groupby(["strategy", "signal"]):
        for n in horizons:
            vals = g[f"fwd_{n}d"].dropna()
            if vals.empty:
                continue
            win_rate = 100.0 * (vals > 0).mean()
            avg_pct = 100.0 * vals.mean()

            horizon_base = base_rates.get(n) if base_rates else None
            if horizon_base is None:
                base_win_rate = base_avg_pct = edge_win_rate = edge_avg_pct = np.nan
            else:
                group_key = "sell" if signal == "SELL" else "buy"
                base = horizon_base.get(group_key) or horizon_base
                if signal == "SELL":
                    base_win_rate = 100.0 - base["up_rate"]
                    base_avg_pct = -base["avg_pct"]
                else:
                    base_win_rate = base["up_rate"]
                    base_avg_pct = base["avg_pct"]
                edge_win_rate = win_rate - base_win_rate
                edge_avg_pct = avg_pct - base_avg_pct

            recs.append({
                "strategy": strategy,
                "signal": signal,
                "horizon": n,
                "n": len(vals),
                "win_rate": win_rate,
                "avg_pct": avg_pct,
                "median_pct": 100.0 * vals.median(),
                "base_win_rate": base_win_rate,
                "base_avg_pct": base_avg_pct,
                "edge_win_rate": edge_win_rate,
                "edge_avg_pct": edge_avg_pct,
            })
    return pd.DataFrame(recs)


def summarize_by_version(onsets: pd.DataFrame, horizons=(5, 10)) -> pd.DataFrame:
    """ロジック版×戦略×シグナルごとの実績。境界は LOGIC_VERSIONS で定義。

    ロジック変更が精度を実際に改善したかを、変更後に発生したシグナルだけで
    確認するための集計。旧版の成績は変更後も不変なので、版をまたいだ
    比較がそのまま A/B 比較になる。
    """
    if onsets.empty:
        return pd.DataFrame()
    boundaries = [(pd.Timestamp(d), label) for d, label in LOGIC_VERSIONS]

    def version_of(ts):
        current = boundaries[0][1]
        for d, label in boundaries:
            if ts >= d:
                current = label
        return current

    o = onsets.copy()
    o["version"] = o["signal_date"].map(version_of)
    recs = []
    for (version, strategy, signal), g in o.groupby(["version", "strategy", "signal"]):
        for n in horizons:
            vals = g[f"fwd_{n}d"].dropna()
            if vals.empty:
                continue
            recs.append({
                "version": version,
                "strategy": strategy,
                "signal": signal,
                "horizon": n,
                "n": len(vals),
                "win_rate": 100.0 * (vals > 0).mean(),
                "avg_pct": 100.0 * vals.mean(),
            })
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# レポート生成
# ---------------------------------------------------------------------------
def write_report(results_dir: Path = RESULTS_DIR_DEFAULT, recent_days: int = 30) -> Path | None:
    hist = load_history(results_dir)
    if hist.empty:
        logger.warning("履歴が空のためレポートをスキップ")
        return None

    onsets = compute_onset_performance(hist)
    base_rates = compute_base_rates(hist)
    summary = summarize(onsets, base_rates=base_rates)

    dates = pd.to_datetime(hist["signal_date"]).sort_values().unique()
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("  シグナル実績レポート (新規シグナル発生ベース / 営業日換算)")
    lines.append(f"  対象期間: {pd.Timestamp(dates[0]).date()} 〜 {pd.Timestamp(dates[-1]).date()}"
                 f"  ({len(dates)} 営業日, {hist['ticker'].nunique()} 銘柄)")
    lines.append("=" * 72)
    lines.append("")
    lines.append("※ SELL の勝率は「シグナル後に価格が下落した割合」")
    lines.append("※ 直近のシグナルはホライズン分の将来データが揃うまで集計対象外")
    lines.append("※ ベース = 同期間の単純保有 (BUY=非インバース群 / SELL=インバース群、該当なし時は全銘柄)。エッジ(勝率差/平均差)がプラスで初めて価値がある")

    if summary.empty:
        lines.append("\n(集計可能な新規シグナルがまだありません)")
    else:
        has_base = base_rates and summary["base_win_rate"].notna().any()
        for strategy in summary["strategy"].unique():
            lines.append(f"\n【{strategy}】")
            if has_base:
                lines.append(f"  {'シグナル':<6} {'日数':>4} {'件数':>4} {'勝率':>7} {'ベース':>7} {'エッジ':>7}"
                             f" {'平均':>8} {'平均エッジ':>9}")
                lines.append("  " + "-" * 68)
            else:
                lines.append(f"  {'シグナル':<6} {'日数':>4} {'件数':>4} {'勝率':>7} {'平均':>8} {'中央値':>8}")
                lines.append("  " + "-" * 50)
            sub = summary[summary["strategy"] == strategy]
            for signal in ["BUY", "SELL"]:
                for r in sub[sub["signal"] == signal].itertuples():
                    if has_base and pd.notna(r.base_win_rate):
                        lines.append(
                            f"  {signal:<8} {r.horizon:>3}d {r.n:>4} {r.win_rate:>6.1f}% "
                            f"{r.base_win_rate:>6.1f}% {r.edge_win_rate:>+6.1f}pt"
                            f" {r.avg_pct:>+7.2f}% {r.edge_avg_pct:>+8.2f}pt"
                        )
                    else:
                        lines.append(
                            f"  {signal:<8} {r.horizon:>3}d {r.n:>4} {r.win_rate:>6.1f}% "
                            f"{r.avg_pct:>+7.2f}% {r.median_pct:>+7.2f}%"
                        )

    # ロジック版別の実績 (シグナル改善が効いたかの効果測定)
    version_summary = summarize_by_version(onsets)
    if not version_summary.empty:
        lines.append("\n【ロジック版別実績】(改善効果の測定用。新しい版ほどサンプル少)")
        for d, label in LOGIC_VERSIONS:
            lines.append(f"  ・{label}: {d} 〜")
        lines.append("")
        lines.append(f"  {'版':<4} {'戦略':<10} {'シグナル':<5} {'日数':>4} {'件数':>4} {'勝率':>7} {'平均':>8}")
        lines.append("  " + "-" * 58)
        for r in version_summary.itertuples():
            ver_tag = r.version.split()[0]
            lines.append(
                f"  {ver_tag:<4} {r.strategy:<10} {r.signal:<6} {r.horizon:>3}d {r.n:>4}"
                f" {r.win_rate:>6.1f}% {r.avg_pct:>+7.2f}%"
            )

    # シャドー計測: ゲートが実際に止めたシグナルのその後 (ゲートの妥当性検証)
    suppressed = compute_suppressed_performance(hist)
    lines.append("\n【ゲートで抑制されたシグナルの成績】(シャドー計測)")
    lines.append("  ※ 勝率が低いほどゲートが正しく機能している (止めて正解だった割合 = 100% - 勝率)")
    sup_summary = summarize(suppressed) if not suppressed.empty else pd.DataFrame()
    if sup_summary.empty:
        lines.append("  (2026-09 以降のシグナルから記録開始。まだ集計可能なデータなし)")
    else:
        lines.append(f"  {'戦略':<10} {'シグナル':<5} {'日数':>4} {'件数':>4} {'勝率':>7} {'平均':>8} {'中央値':>8}")
        lines.append("  " + "-" * 58)
        for r in sup_summary.itertuples():
            lines.append(
                f"  {r.strategy:<10} {r.signal:<6} {r.horizon:>3}d {r.n:>4} {r.win_rate:>6.1f}% "
                f"{r.avg_pct:>+7.2f}% {r.median_pct:>+7.2f}%"
            )

    # 直近の新規シグナルと途中経過 (シグナルロジック変更後の検証用)
    if not onsets.empty:
        cutoff = pd.Timestamp(dates[-1]) - pd.Timedelta(days=recent_days)
        recent = onsets[onsets["signal_date"] >= cutoff].sort_values("signal_date", ascending=False)
        if not recent.empty:
            lines.append(f"\n【直近 {recent_days} 日の新規シグナル】")
            lines.append(f"  {'日付':<12} {'戦略':<10} {'銘柄':<7} {'シグナル':<5}"
                         f" {'5d':>8} {'10d':>8} {'20d':>8}")
            lines.append("  " + "-" * 62)
            for r in recent.itertuples():
                def fmt(v):
                    return f"{100*v:+7.2f}%" if pd.notna(v) else "      - "
                lines.append(
                    f"  {r.signal_date.date()}  {r.strategy:<10} {r.ticker:<7} {r.signal:<6}"
                    f" {fmt(r.fwd_5d)} {fmt(r.fwd_10d)} {fmt(r.fwd_20d)}"
                )

    lines.append("")
    path = results_dir / REPORT_NAME
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"実績レポート生成 → {path}")
    return path


def update(rows: list[dict], results_dir: Path = RESULTS_DIR_DEFAULT) -> None:
    """batch_runner から呼ばれるエントリポイント: 追記 + レポート再生成"""
    ingest(rows, results_dir)
    write_report(results_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "backfill":
        backfill_from_text()
        write_report()
    elif cmd == "report":
        write_report()
    else:
        print(__doc__)
        sys.exit(1)
