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
from pathlib import Path

import numpy as np
import pandas as pd
import toml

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
_TXT_DATE = r"\d{4}-\d{2}-\d{2}"
_TXT_DATE_HEADER = "データ日付 (signal_date):"
_TXT_LINE_RE = re.compile(
    r"^\s+(\S+)\s+(🟢 BUY|🔴 SELL|⚪ HOLD)\s+([\d.]+|nan)\s+([\d.]+|nan)"
    rf"\s+([+\-][\d.]+%|N/A)(?:\s+({_TXT_DATE}))?\s*$"
)
_SIGNAL_MAP = {"🟢 BUY": "BUY", "🔴 SELL": "SELL", "⚪ HOLD": "HOLD"}


def backfill_from_text(results_dir: Path = RESULTS_DIR_DEFAULT) -> pd.DataFrame:
    """results/signals_*.txt を解析して履歴 CSV を再構築する。

    データ日付は行、ヘッダの順で参照する。旧形式は終値パネルが前回と
    同じ実行を省き、実行日より前の平日をデータ日付として近似する。
    """
    rows = []
    for path in sorted(results_dir.glob("signals_*.txt")):
        m = re.search(rf"signals_({_TXT_DATE})", path.name)
        if not m:
            continue
        run_date = m.group(1)
        header_dates = None
        header_date = None
        strategy = None
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith(_TXT_DATE_HEADER):
                header_dates = stripped.removeprefix(_TXT_DATE_HEADER).strip()
                if re.fullmatch(_TXT_DATE, header_dates):
                    header_date = header_dates
                continue
            sm = re.match(r"【(.+)】", stripped)
            if sm:
                strategy = sm.group(1)
                continue
            lm = _TXT_LINE_RE.match(line)
            if lm and strategy:
                ticker, signal, close, rsi, deviation, row_date = lm.groups()
                signal_date = row_date or header_date
                if header_dates is not None and signal_date is None:
                    continue  # データ日付が複数あるレポートでは行の日付が必要
                rows.append({
                    "run_date": run_date,
                    "signal_date": signal_date,
                    "ticker": ticker,
                    "strategy": strategy,
                    "signal": _SIGNAL_MAP[signal],
                    "close": float(close),
                    "rsi": float(rsi),
                    "deviation": np.nan if deviation == "N/A" else float(deviation.removesuffix("%")),
                })

    if not rows:
        logger.warning("バックフィル対象のテキストレポートが見つかりません")
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    df = pd.DataFrame(rows)

    # 終値による休場日の推定はデータ日付のない旧形式にだけ適用する。
    kept_dates = []
    prev_panel = None
    for run_date, report in df.groupby("run_date", sort=True):
        panel = (report.pivot_table(index="ticker", columns="strategy", values="close")
                 .sort_index())
        if prev_panel is not None and panel.equals(prev_panel):
            continue
        kept_dates.append(run_date)
        prev_panel = panel

    known_dates = df["signal_date"].notna()
    legacy = df.loc[~known_dates & df["run_date"].isin(kept_dates)].copy()
    legacy["signal_date"] = (pd.to_datetime(legacy["run_date"]) - pd.offsets.BDay()).dt.strftime("%Y-%m-%d")
    restored = pd.concat([legacy, df.loc[known_dates]], ignore_index=True).reindex(columns=HISTORY_COLUMNS)

    # 同じキーでは既存履歴を優先し、テキスト同士なら実測日付を持つ行を優先する。
    hist = load_history(results_dir)
    merged = pd.concat([restored, hist], ignore_index=True)
    merged = merged.drop_duplicates(subset=["signal_date", "ticker", "strategy"], keep="last")
    save_history(merged, results_dir)
    logger.info(f"バックフィル完了: {restored['signal_date'].nunique()} 営業日 / {len(merged)} 行")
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
MAX_SPLIT_GAP_BDAYS = 5


def _normalize_date(d) -> pd.Timestamp:
    """日付/タイムスタンプをタイムゾーンなしの日付 (00:00:00) に正規化する。"""
    ts = pd.Timestamp(d)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _index_as_naive_dates(index: pd.Index) -> pd.DatetimeIndex | None:
    """インデックスをタイムゾーンなしの日付 DatetimeIndex へ変換する (日付でなければ None)。"""
    if isinstance(index, pd.DatetimeIndex):
        idx = index.tz_localize(None) if index.tz is not None else index
        return idx.normalize()
    if pd.api.types.is_numeric_dtype(index):
        return None
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(index))
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        return idx.normalize()
    except Exception:
        return None


def fetch_split_events(
    tickers,
    start=None,
    end=None,
) -> dict[str, dict[pd.Timestamp, float] | None]:
    """yfinance の `Ticker(t).splits` から確認済みの株式分割/併合イベントを取得する。

    `yfinance` は遅延 import し、取得に失敗した銘柄 (ネットワーク不可・例外・
    yfinance 内部エラーを含む) は `None` を返す (呼び出し側はその銘柄だけ従来の
    ヒューリスティックにフォールバックする)。

    戻り値:
        {ticker: {分割日(tzなし正規化Timestamp): 分割比率(float)} | None}
        比率は yfinance 規約 (新株数 / 旧株数: 2:1 分割は 2.0、1:10 併合は 0.1)。
        期間内に分割が無い確認済み銘柄は空辞書 `{}`。
    """
    ticker_list = list(dict.fromkeys(str(t) for t in tickers))
    if not ticker_list:
        return {}

    try:
        import yfinance as yf
    except Exception as e:
        logger.warning(f"yfinance の読み込みに失敗しました: {e}")
        return {t: None for t in ticker_list}

    start_ts = _normalize_date(start) if start is not None else None
    end_ts = _normalize_date(end) if end is not None else None

    events: dict[str, dict[pd.Timestamp, float] | None] = {}
    for ticker in ticker_list:
        try:
            ticker_obj = yf.Ticker(ticker)
            raw = ticker_obj.splits
            # yfinance は hide_exceptions=True 時に例外を握りつぶして空 Series と
            # _price_history._last_error を残すことがあるため失敗として扱う
            price_hist = getattr(ticker_obj, "_price_history", None)
            last_err = getattr(price_hist, "_last_error", None)
            if isinstance(last_err, str) and last_err:
                logger.warning(f"分割イベントの取得に失敗しました ({ticker}): {last_err}")
                events[ticker] = None
                continue
            if raw is None:
                events[ticker] = None
                continue
            if not isinstance(raw, pd.Series):
                raw = pd.Series(raw)
            if raw.empty:
                events[ticker] = {}
                continue

            ticker_splits: dict[pd.Timestamp, float] = {}
            for dt, val in raw.items():
                if pd.isna(val):
                    continue
                ratio = float(val)
                if not np.isfinite(ratio) or ratio <= 0 or ratio == 1.0:
                    continue
                norm_dt = _normalize_date(dt)
                if start_ts is not None and norm_dt < start_ts:
                    continue
                if end_ts is not None and norm_dt > end_ts:
                    continue
                ticker_splits[norm_dt] = ratio
            events[ticker] = ticker_splits
        except Exception as e:
            logger.warning(f"分割イベントの取得に失敗しました ({ticker}): {e}")
            events[ticker] = None
    return events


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
    confirmed: dict | pd.Series | None = None,
) -> pd.Series:
    """未調整の株式分割/併合を補正し、過去側を遡って価格系列を連続化する。

    yfinance の終値が分割/併合を反映しないまま記録されると、その日をまたぐ
    フォワードリターンが桁違いの値になり平均値を壊す
    (実例: SOXS 2026-07-15 に +889% の跳ね。トレンドSELLの10日平均が
     -1.5% → -21.3% と 14 倍に歪んだ)。

    引数:
        confirmed: 確認済みの分割イベント ({日付: 分割比率} または pd.Series)。
            比率は yfinance の `Ticker.splits` と同一規約 (新株数 / 旧株数:
            2:1 分割は 2.0、1:10 併合は 0.1) で、分割日より前の終値を `1 / ratio`
            倍する。`confirmed` が渡された場合 (空辞書 `{}` を含む) は確認済み
            イベント **のみ** を補正し、ヒューリスティックは適用しない。
            `None` の場合のみヒューリスティックにフォールバックする。

    ヒューリスティック使用時 (`confirmed=None`) の注意:
        前日比 step そのものを過去側へ乗算すると分割当日の実リターンが 0% に潰れるため、
        一般的な分割比率 (2, 3, 4, 5, 10, 20 およびその逆数) に近い極端なギャップを
        整数比に丸めて過去側へ乗算し、分割当日の残差 (実変動) を残す。
        比較対象の前日終値が欠損をまたぐ (直前行が NaN、または日付間隔が
        5 営業日超) 場合は分割と判定しない。

        **誤検出リスク**: ヒューリスティックのみで判定する場合、許容誤差 ±10%
        (`tolerance=0.10`) の範囲内に入る「分割を伴わない急落・急騰」
        (例: `100 → 46` の -54% 下落や `100 → 54` の -46% 下落) を 2:1 分割と
        誤認して -8% / +8% 等へ書き換えてしまうリスクがある。正確な計測には
        `fetch_split_events()` 等から得た `confirmed` の受け渡しを推奨する。
    """
    if confirmed is not None:
        if len(series) < 2 or series.notna().sum() < 2 or len(confirmed) == 0:
            return series
        dt_idx = _index_as_naive_dates(series.index)
        if dt_idx is None:
            return series
        valid_dates = dt_idx[series.notna()]
        first_ts = valid_dates.min()
        last_ts = valid_dates.max()

        factor = np.ones(len(series), dtype=float)
        applied = False
        for dt, raw_ratio in confirmed.items():
            if pd.isna(raw_ratio):
                continue
            split_ratio = float(raw_ratio)
            if not np.isfinite(split_ratio) or split_ratio <= 0 or split_ratio == 1.0:
                continue
            split_dt = _normalize_date(dt)
            if first_ts < split_dt <= last_ts:
                factor[dt_idx < split_dt] /= split_ratio
                applied = True
        if not applied:
            return series
        return series.mul(pd.Series(factor, index=series.index, dtype=float))

    if len(series) < 2 or series.notna().sum() < 2:
        return series

    prev = series.shift(1)
    step = series / prev
    valid = series.notna() & prev.notna() & (series > 0) & (prev > 0) & np.isfinite(step)

    dt_idx = _index_as_naive_dates(series.index)
    if dt_idx is not None:
        days = dt_idx.to_numpy(dtype="datetime64[D]")
        bdays = np.busday_count(days[:-1], days[1:])
        gap_ok = np.zeros(len(series), dtype=bool)
        gap_ok[1:] = (bdays >= 0) & (bdays <= MAX_SPLIT_GAP_BDAYS)
        valid = valid & gap_ok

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
    mult_vals = np.ones(len(series), dtype=float)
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
    mult = pd.Series(mult_vals, index=series.index, dtype=float)
    factor = mult[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return series.mul(factor)


def _price_panel(hist: pd.DataFrame, split_events: dict | None = None) -> pd.DataFrame:
    """signal_date × ticker の終値パネル (分割補正済み)。

    戦略間で終値は同一なので任意の戦略の行から構築する。呼び出し前に
    hist["signal_date"] は pd.to_datetime 済みであること。
    split_events を渡すと銘柄ごとの確認済み分割イベントで補正し、
    該当銘柄の値が None (または未登録) の銘柄のみヒューリスティックを使う。
    """
    panel = (hist.pivot_table(index="signal_date", columns="ticker", values="close", aggfunc="last")
             .sort_index())
    if panel.empty:
        return panel
    if split_events is None:
        return panel.apply(adjust_for_splits)
    return panel.apply(lambda col: adjust_for_splits(col, confirmed=split_events.get(col.name)))


def _load_ticker_class_config(config_path: Path = CONFIG_PATH) -> dict[str, str]:
    """config.toml の [ticker_classes] を {ticker: ticker_class} 辞書として読み込む。"""
    if not config_path.exists():
        return {}
    try:
        with config_path.open("r", encoding="utf-8") as f:
            cfg = toml.load(f)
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
    """各銘柄の代表 ticker_class を解決する (互換・補助用)。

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


def _ticker_class_panel(
    hist: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
    config_path: Path = CONFIG_PATH,
) -> pd.DataFrame:
    """signal_date × ticker の商品クラスパネルを構築する。

    各 (signal_date, ticker) 行に記録された非欠損値を最優先し、
    欠損セルのみ config.toml の [ticker_classes] で補完する (未記載は plain)。
    これにより途中で商品クラスが変わった銘柄でも過去の明示値が後続値で上書きされない。
    """
    cls_panel = pd.DataFrame(np.nan, index=index, columns=columns, dtype=object)
    if "ticker_class" in hist.columns:
        raw = hist["ticker_class"]
        is_valid = raw.notna()
        if is_valid.any():
            stripped = raw[is_valid].astype(str).str.strip()
            stripped = stripped.where(stripped != "", np.nan)
            valid_rows = pd.DataFrame({
                "signal_date": hist.loc[is_valid, "signal_date"],
                "ticker": hist.loc[is_valid, "ticker"],
                "ticker_class": stripped,
            }).dropna(subset=["ticker_class"])
            if not valid_rows.empty:
                pivoted = valid_rows.pivot_table(
                    index="signal_date",
                    columns="ticker",
                    values="ticker_class",
                    aggfunc="last",
                )
                cls_panel = pivoted.reindex(index=index, columns=columns)

    if cls_panel.isna().any().any():
        cfg_map = _load_ticker_class_config(config_path)
        fallback = pd.Series(
            {t: cfg_map.get(t, TICKER_CLASS_PLAIN) for t in columns},
            index=columns,
            dtype=object,
        )
        cls_panel = cls_panel.fillna(fallback)
    return cls_panel


def _summarize_forward_returns(vals: pd.Series) -> dict | None:
    vals = vals.dropna()
    if vals.empty:
        return None
    return {
        "n": len(vals),
        "up_rate": 100.0 * (vals > 0).mean(),
        "down_rate": 100.0 * (vals < 0).mean(),
        "avg_pct": 100.0 * vals.mean(),
    }


def _daily_forward_stats(fwd: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """各日 (index) の有効銘柄に対する (平均リターン, 上昇率, 下落率) を返す。有効銘柄 0 件の日は NaN。"""
    if fwd.empty or fwd.shape[1] == 0:
        empty = pd.Series(np.nan, index=fwd.index, dtype=float)
        return empty, empty.copy(), empty.copy()
    valid = fwd.notna()
    counts = valid.sum(axis=1)
    denom = counts.where(counts > 0)
    avg = fwd.mean(axis=1)
    up = (fwd.gt(0) & valid).sum(axis=1).div(denom)
    down = (fwd.lt(0) & valid).sum(axis=1).div(denom)
    return avg, up, down


def _extract_dict_base(base: dict | None, signal: str) -> tuple[float, float]:
    """辞書形式のベースレートから (base_win_rate[%], base_avg_pct[%]) を取り出す。"""
    if base is None:
        return np.nan, np.nan
    if signal == "SELL":
        win_rate = base["down_rate"] if "down_rate" in base else 100.0 - base["up_rate"]
        avg_pct = -base["avg_pct"]
        if avg_pct == 0.0:
            avg_pct = 0.0
    else:
        win_rate = base["up_rate"]
        avg_pct = base["avg_pct"]
    return float(win_rate), float(avg_pct)


def _compute_onset_edge(
    valid: pd.DataFrame,
    horizon: int,
    base_prefix: str = "base",
) -> tuple[float, float, float, float, int, int]:
    """onset ごとの基準列から (base_win_rate, base_avg_pct, edge_win_rate, edge_avg_pct, edge_n, excluded_n) を計算する。

    基準が欠けるか、比較期間が異なる onset はエッジ計算から除外する。
    """
    base_fwd_col = f"{base_prefix}_fwd_{horizon}d"
    base_win_col = f"{base_prefix}_win_{horizon}d"
    same_end_date = valid.get(f"same_end_date_{horizon}d", True)
    total_n = len(valid)
    matched = valid[same_end_date & valid[base_fwd_col].notna() & valid[base_win_col].notna()]
    edge_n = len(matched)
    excluded_n = total_n - edge_n
    if edge_n == 0:
        return np.nan, np.nan, np.nan, np.nan, 0, excluded_n
    fwd_vals = matched[f"fwd_{horizon}d"]
    base_fwd = matched[base_fwd_col]
    base_win = matched[base_win_col]
    base_win_rate = float(100.0 * base_win.mean())
    base_avg_pct = float(100.0 * base_fwd.mean())
    matched_win_rate = float(100.0 * (fwd_vals > 0).mean())
    edge_win_rate = matched_win_rate - base_win_rate
    edge_avg_pct = float(100.0 * (fwd_vals - base_fwd).mean())
    return base_win_rate, base_avg_pct, edge_win_rate, edge_avg_pct, edge_n, excluded_n


def compute_base_rates(
    hist: pd.DataFrame,
    horizons=HORIZONS,
    split_events: dict | None = None,
) -> dict:
    """「何もせず単純保有した場合」のフォワードリターン (ベースレート)。

    シグナルの勝率は、同期間に発火対象ユニバースを単純保有していただけの場合を
    上回って初めて意味を持つ。全体に加えて、BUY許可群 (ticker_class != 'inverse_lev')、
    SELL許可群 (ticker_class == 'inverse_lev')、および商品クラス別 ("by_class") の
    単純保有リターンを返す。
    各観測は (signal_date, ticker) ごとの記録クラスを優先し、欠損行のみ config.toml の
    [ticker_classes] で補完したマスクで集計する。

    戻り値:
        {horizon: {
            "n": 全体観測数, "up_rate": 全体上昇率(%), "down_rate": 全体下落率(%),
            "avg_pct": 全体平均リターン(%),
            "buy":      {"n": ..., "up_rate": ..., "down_rate": ..., "avg_pct": ...},
            "sell":     {"n": ..., "up_rate": ..., "down_rate": ..., "avg_pct": ...},
            "by_class": {ticker_class: {"n": ..., "up_rate": ..., "down_rate": ..., "avg_pct": ...}},
        }}
    """
    if hist.empty:
        return {}

    hist = hist.copy()
    hist["signal_date"] = pd.to_datetime(hist["signal_date"])
    panel = _price_panel(hist, split_events=split_events)
    cls_panel = _ticker_class_panel(hist, panel.index, panel.columns)
    is_sell = cls_panel == TICKER_CLASS_INVERSE_LEV
    is_buy = ~is_sell
    classes = sorted({str(c) for c in pd.unique(cls_panel.to_numpy().ravel()) if pd.notna(c)})

    rates = {}
    for n in horizons:
        fwd = panel.shift(-n) / panel - 1
        overall = _summarize_forward_returns(fwd.stack())
        if overall is None:
            continue
        entry = dict(overall)
        buy_base = _summarize_forward_returns(fwd.where(is_buy).stack())
        if buy_base is not None:
            entry["buy"] = buy_base
        sell_base = _summarize_forward_returns(fwd.where(is_sell).stack())
        if sell_base is not None:
            entry["sell"] = sell_base
        by_class = {}
        for cls in classes:
            cls_base = _summarize_forward_returns(fwd.where(cls_panel == cls).stack())
            if cls_base is not None:
                by_class[cls] = cls_base
        if by_class:
            entry["by_class"] = by_class
        rates[n] = entry
    return rates


def compute_onset_performance(
    hist: pd.DataFrame,
    horizons=HORIZONS,
    split_events: dict | None = None,
) -> pd.DataFrame:
    """新規シグナル発生ごとのフォワードリターンと対応する基準リターンを計算する。

    戻り値: 1行 = 1つの新規シグナル発生。
    - fwd_{n}d: 営業日ベースのその後のリターン (SELL は符号反転済み = プラスなら「正解」)
    - resolved_ticker_class: (signal_date, ticker) で解決済みの商品クラス
    - base_fwd_{n}d / base_win_{n}d: 当該 onset の商品クラス×同 signal_date の
      単純保有フォワードリターン平均 / 勝率 (SELL は符号反転・厳密下落率)
    - base_all_fwd_{n}d / base_all_win_{n}d: 全銘柄×同 signal_date の
      単純保有フォワードリターン平均 / 勝率 (全30銘柄基準の併記用)
    - same_end_date_{n}d: onset と同日付基準の保有終了日が一致するか
    """
    return _compute_onset_performance(hist, horizons, split_events)


def _compute_onset_performance(hist, horizons, split_events, *, price_history=None) -> pd.DataFrame:
    if hist.empty:
        return pd.DataFrame()

    hist = hist.copy()
    hist["signal_date"] = pd.to_datetime(hist["signal_date"])

    if price_history is None:
        price_history = hist
    else:
        price_history = price_history.assign(signal_date=pd.to_datetime(price_history["signal_date"]))
    px = _price_panel(price_history, split_events=split_events)
    cls_panel = _ticker_class_panel(price_history, px.index, px.columns)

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

    out = pd.DataFrame(onsets).reset_index(drop=True)
    cfg_map: dict[str, str] | None = None
    resolved_classes: list[str] = []
    has_ticker_class_col = "ticker_class" in out.columns
    for r in out.itertuples():
        if r.signal_date in cls_panel.index and r.ticker in cls_panel.columns:
            resolved_classes.append(str(cls_panel.at[r.signal_date, r.ticker]))
        else:
            raw_cls = getattr(r, "ticker_class", np.nan) if has_ticker_class_col else np.nan
            if pd.notna(raw_cls) and str(raw_cls).strip():
                resolved_classes.append(str(raw_cls).strip())
            else:
                if cfg_map is None:
                    cfg_map = _load_ticker_class_config()
                resolved_classes.append(cfg_map.get(r.ticker, TICKER_CLASS_PLAIN))
    out["resolved_ticker_class"] = resolved_classes

    unique_classes = sorted(set(resolved_classes))
    series_cache = {t: px[t].dropna() for t in out["ticker"].unique() if t in px.columns}
    for n in horizons:
        vals = []
        base_end_dates = px.index.to_series().shift(-n)
        same_end_date = np.zeros(len(out), dtype=bool)
        for r in out.itertuples():
            s = series_cache.get(r.ticker)
            if s is None or s.empty:
                vals.append(np.nan)
                continue
            i = s.index.searchsorted(r.signal_date)
            if i == len(s) or s.index[i] != r.signal_date or i + n >= len(s):
                vals.append(np.nan)
                continue
            ret = s.iloc[i + n] / s.iloc[i] - 1
            vals.append(ret if r.signal == "BUY" else -ret)
            same_end_date[r.Index] = s.index[i + n] == base_end_dates.at[r.signal_date]
        out[f"fwd_{n}d"] = vals
        out[f"same_end_date_{n}d"] = same_end_date

        fwd_panel = px.shift(-n) / px - 1
        all_avg, all_up, all_down = _daily_forward_stats(fwd_panel)
        class_stats = {
            cls: _daily_forward_stats(fwd_panel.where(cls_panel == cls))
            for cls in unique_classes
        }

        base_fwds: list[float] = []
        base_wins: list[float] = []
        all_fwds: list[float] = []
        all_wins: list[float] = []
        for r in out.itertuples():
            d = r.signal_date
            if d in px.index:
                c_avg, c_up, c_down = class_stats[r.resolved_ticker_class]
                raw_c_avg = c_avg.at[d]
                raw_a_avg = all_avg.at[d]
                if r.signal == "BUY":
                    b_fwd = float(raw_c_avg) if pd.notna(raw_c_avg) else np.nan
                    b_win = float(c_up.at[d]) if pd.notna(c_up.at[d]) else np.nan
                    a_fwd = float(raw_a_avg) if pd.notna(raw_a_avg) else np.nan
                    a_win = float(all_up.at[d]) if pd.notna(all_up.at[d]) else np.nan
                else:
                    b_fwd = (0.0 if raw_c_avg == 0.0 else float(-raw_c_avg)) if pd.notna(raw_c_avg) else np.nan
                    b_win = float(c_down.at[d]) if pd.notna(c_down.at[d]) else np.nan
                    a_fwd = (0.0 if raw_a_avg == 0.0 else float(-raw_a_avg)) if pd.notna(raw_a_avg) else np.nan
                    a_win = float(all_down.at[d]) if pd.notna(all_down.at[d]) else np.nan
            else:
                b_fwd = b_win = a_fwd = a_win = np.nan
            base_fwds.append(b_fwd)
            base_wins.append(b_win)
            all_fwds.append(a_fwd)
            all_wins.append(a_win)

        out[f"base_fwd_{n}d"] = base_fwds
        out[f"base_win_{n}d"] = base_wins
        out[f"base_all_fwd_{n}d"] = all_fwds
        out[f"base_all_win_{n}d"] = all_wins
    return out


def compute_suppressed_performance(
    hist: pd.DataFrame,
    horizons=HORIZONS,
    split_events: dict | None = None,
) -> pd.DataFrame:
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
    onsets = _compute_onset_performance(shadow, horizons, split_events, price_history=hist)
    if onsets.empty:
        return onsets
    return onsets[onsets["actual_signal"] != onsets["signal"]].reset_index(drop=True)


def summarize(onsets: pd.DataFrame, horizons=HORIZONS, base_rates: dict | None = None) -> pd.DataFrame:
    """戦略×シグナル×ホライズンごとの 件数 / 勝率 / 平均 / 中央値 / エッジ。

    優先順:
    1. onsets に onset ごとのクラス×同日付基準列 (`base_fwd_{n}d` / `base_win_{n}d`) が
       ある場合、それを主基準としてエッジを計算する:
       - `edge_avg_pct` = onset ごとの (リターン − クラス・日付基準) の平均 (pt)
       - `edge_win_rate` = 基準あり onset 群の勝率 − 対応する基準勝率の平均 (pt)
       - 基準が欠けるか、保有終了日が異なる onset はエッジ計算から除外し、
         `edge_n` (計算対象件数) と `edge_excluded_n` (除外件数) を記録する。
    2. 上記列が無い旧形式の onsets では、`base_rates` 引数 (compute_base_rates の戻り値) を
       使う後方互換パスにフォールバックする (BUY="buy" / SELL="sell"、対象群欠損時は NaN、
       群キーを一切持たない旧形式 dict のみ全体基準を使用)。
    3. 全銘柄基準 (`all_base_*` / `all_edge_*`) も併記する (`base_all_fwd_{n}d` / `base_all_win_{n}d`
       があれば同日付全銘柄基準、無ければ `base_rates[n]` 全体基準を使用)。
    """
    if onsets.empty:
        return pd.DataFrame()
    recs = []
    for (strategy, signal), g in onsets.groupby(["strategy", "signal"]):
        for n in horizons:
            fwd_col = f"fwd_{n}d"
            valid = g[g[fwd_col].notna()]
            if valid.empty:
                continue
            vals = valid[fwd_col]
            win_rate = 100.0 * (vals > 0).mean()
            avg_pct = 100.0 * vals.mean()
            horizon_base = base_rates.get(n) if base_rates else None

            base_fwd_col = f"base_fwd_{n}d"
            base_win_col = f"base_win_{n}d"
            if base_fwd_col in g.columns and base_win_col in g.columns:
                (
                    base_win_rate,
                    base_avg_pct,
                    edge_win_rate,
                    edge_avg_pct,
                    edge_n,
                    edge_excluded_n,
                ) = _compute_onset_edge(valid, n)
            else:
                if horizon_base is None:
                    base = None
                elif "buy" in horizon_base or "sell" in horizon_base:
                    group_key = "sell" if signal == "SELL" else "buy"
                    base = horizon_base.get(group_key)
                else:
                    # 群キーを一切持たない旧形式 base_rates dict の後方互換
                    base = horizon_base

                base_win_rate, base_avg_pct = _extract_dict_base(base, signal)
                if np.isnan(base_win_rate):
                    edge_win_rate = edge_avg_pct = np.nan
                    edge_n = 0
                    edge_excluded_n = len(valid)
                else:
                    edge_win_rate = win_rate - base_win_rate
                    edge_avg_pct = avg_pct - base_avg_pct
                    edge_n = len(valid)
                    edge_excluded_n = 0

            all_fwd_col = f"base_all_fwd_{n}d"
            all_win_col = f"base_all_win_{n}d"
            if all_fwd_col in g.columns and all_win_col in g.columns:
                (
                    all_base_win_rate,
                    all_base_avg_pct,
                    all_edge_win_rate,
                    all_edge_avg_pct,
                    all_edge_n,
                    all_edge_excluded_n,
                ) = _compute_onset_edge(valid, n, base_prefix="base_all")
            elif horizon_base and "avg_pct" in horizon_base:
                all_base_win_rate, all_base_avg_pct = _extract_dict_base(horizon_base, signal)
                all_edge_win_rate = win_rate - all_base_win_rate
                all_edge_avg_pct = avg_pct - all_base_avg_pct
                all_edge_n = len(valid)
                all_edge_excluded_n = 0
            else:
                all_base_win_rate = all_base_avg_pct = all_edge_win_rate = all_edge_avg_pct = np.nan
                all_edge_n = 0
                all_edge_excluded_n = len(valid)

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
                "edge_n": edge_n,
                "edge_excluded_n": edge_excluded_n,
                "all_base_win_rate": all_base_win_rate,
                "all_base_avg_pct": all_base_avg_pct,
                "all_edge_win_rate": all_edge_win_rate,
                "all_edge_avg_pct": all_edge_avg_pct,
                "all_edge_n": all_edge_n,
                "all_edge_excluded_n": all_edge_excluded_n,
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
def write_report(
    results_dir: Path = RESULTS_DIR_DEFAULT,
    recent_days: int = 30,
    split_events: dict | None = None,
) -> Path | None:
    hist = load_history(results_dir)
    if hist.empty:
        logger.warning("履歴が空のためレポートをスキップ")
        return None

    dates = pd.to_datetime(hist["signal_date"]).sort_values().unique()
    if split_events is None:
        split_events = fetch_split_events(
            hist["ticker"].dropna().unique(),
            start=dates[0],
            end=dates[-1],
        )

    onsets = compute_onset_performance(hist, split_events=split_events)
    base_rates = compute_base_rates(hist, split_events=split_events)
    summary = summarize(onsets, base_rates=base_rates)

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("  シグナル実績レポート (新規シグナル発生ベース / 営業日換算)")
    lines.append(f"  対象期間: {pd.Timestamp(dates[0]).date()} 〜 {pd.Timestamp(dates[-1]).date()}"
                 f"  ({len(dates)} 営業日, {hist['ticker'].nunique()} 銘柄)")
    lines.append("=" * 72)
    lines.append("")
    lines.append("※ SELL の勝率は「シグナル後に価格が下落した割合」")
    lines.append("※ 直近のシグナルはホライズン分の将来データが揃うまで集計対象外")
    lines.append("※ ベース/エッジ (主) = 各 onset の商品クラス×同日付の単純保有基準 (SELL は符号反転・下落率)")
    lines.append("※ 全30基準 (併記) = 同日付の全銘柄単純保有基準に対する勝率差 / 平均差")
    lines.append("※ 基準の欠損または保有終了日の不一致はエッジ集計から除外")

    def _fmt_edge_tail(r) -> str:
        base_str = f"{r.base_win_rate:>6.1f}%" if pd.notna(r.base_win_rate) else f"{'-':>7}"
        edge_w_str = f"{r.edge_win_rate:>+6.1f}pt" if pd.notna(r.edge_win_rate) else f"{'-':>8}"
        edge_a_str = f"{r.edge_avg_pct:>+8.2f}pt" if pd.notna(r.edge_avg_pct) else f"{'-':>10}"
        if pd.notna(r.all_edge_win_rate) and pd.notna(r.all_edge_avg_pct):
            all_str = f"{r.all_edge_win_rate:>+6.1f}pt / {r.all_edge_avg_pct:>+7.2f}pt"
        else:
            all_str = f"{'-':>8} / {'-':>9}"
        excl_note = f" (比較対象外:{r.edge_excluded_n}件)" if r.edge_excluded_n > 0 else ""
        return f"{base_str} {edge_w_str} {r.avg_pct:>+7.2f}% {edge_a_str}   {all_str}{excl_note}"

    if summary.empty:
        lines.append("\n(集計可能な新規シグナルがまだありません)")
    else:
        has_base = (
            summary["base_win_rate"].notna().any()
            or summary["all_base_win_rate"].notna().any()
            or (summary["edge_excluded_n"] > 0).any()
        )
        for strategy in summary["strategy"].unique():
            lines.append(f"\n【{strategy}】")
            if has_base:
                lines.append(
                    f"  {'シグナル':<6} {'日数':>4} {'件数':>4} {'勝率':>7} {'ベース':>7} {'エッジ':>7}"
                    f" {'平均':>8} {'平均エッジ':>9}   {'全30基準(勝率/平均)'}"
                )
                lines.append("  " + "-" * 96)
            else:
                lines.append(f"  {'シグナル':<6} {'日数':>4} {'件数':>4} {'勝率':>7} {'平均':>8} {'中央値':>8}")
                lines.append("  " + "-" * 50)
            sub = summary[summary["strategy"] == strategy]
            for signal in ["BUY", "SELL"]:
                for r in sub[sub["signal"] == signal].itertuples():
                    if has_base:
                        lines.append(
                            f"  {signal:<8} {r.horizon:>3}d {r.n:>4} {r.win_rate:>6.1f}% {_fmt_edge_tail(r)}"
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
    suppressed = compute_suppressed_performance(hist, split_events=split_events)
    lines.append("\n【ゲートで抑制されたシグナルの成績】(シャドー計測)")
    lines.append("  ※ 勝率が低いほどゲートが正しく機能している (止めて正解だった割合 = 100% - 勝率)")
    sup_summary = summarize(suppressed) if not suppressed.empty else pd.DataFrame()
    if sup_summary.empty:
        lines.append("  (2026-09 以降のシグナルから記録開始。まだ集計可能なデータなし)")
    else:
        sup_has_base = (
            sup_summary["base_win_rate"].notna().any()
            or sup_summary["all_base_win_rate"].notna().any()
            or (sup_summary["edge_excluded_n"] > 0).any()
        )
        if sup_has_base:
            lines.append(
                f"  {'戦略':<10} {'シグナル':<5} {'日数':>4} {'件数':>4} {'勝率':>7} {'ベース':>7} {'エッジ':>7}"
                f" {'平均':>8} {'平均エッジ':>9}   {'全30基準(勝率/平均)'}"
            )
            lines.append("  " + "-" * 107)
            for r in sup_summary.itertuples():
                lines.append(
                    f"  {r.strategy:<10} {r.signal:<6} {r.horizon:>3}d {r.n:>4} {r.win_rate:>6.1f}% {_fmt_edge_tail(r)}"
                )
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
