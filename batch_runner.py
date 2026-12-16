#!/usr/bin/env python3
"""
バッチ実行スクリプト
定時実行でシグナルを計算し、SQLite に蓄積する。
Streamlit に依存しない独立スクリプトとして動作する。

使い方:
    python batch_runner.py              # 通常実行
    python batch_runner.py --dry-run    # DB 保存せず標準出力のみ
"""
import sys
import os
import argparse
import logging
import logging.handlers
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import toml

from backtester import calculate_indicators_and_signals, resolve_ticker_class
from data_loader import DataFetchError, fetch_ohlcv, us_eastern_today
import signal_tracker
import swing

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent

# 計算・記録する戦略。「押し目候補」は BUY 候補専用 (SELL なし)
STRATEGIES = ["トレンドフォロー", "逆張り", "押し目候補"]
RESULTS_DIR_DEFAULT = SCRIPT_DIR / "results"
# テキストレポートが参照する列 (rows が空でも DataFrame に必ず存在させる)
REPORT_COLUMNS = ["strategy", "composite_signal", "ticker", "close", "rsi", "deviation", "signal_date"]

# ---------------------------------------------------------------------------
# ロギング設定 (ファイル + 標準出力)
# ---------------------------------------------------------------------------
def setup_logging(results_dir: Path) -> logging.Logger:
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "batch.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.handlers.RotatingFileHandler(
                log_path, maxBytes=5_000_000, backupCount=3, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# データ取得 (Streamlit なし)
# ---------------------------------------------------------------------------
def load_data(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """data_loader.fetch_ohlcv (リトライ・タイムアウト付き) を呼ぶ。失敗時は None。

    end は当日を含む (yfinance の排他仕様は fetch_ohlcv が吸収する)。
    米国東部時間で当日の未確定バーは fetch_ohlcv が除外する。
    """
    try:
        return fetch_ohlcv(ticker, start, end)
    except DataFetchError as e:
        logging.getLogger(__name__).warning(f"  {ticker}: {e}")
        return None


# ---------------------------------------------------------------------------
# シグナル計算
# ---------------------------------------------------------------------------
def compute_signals(raw_data: pd.DataFrame, params: dict, strategy: str) -> pd.DataFrame:
    """シグナルを計算する。"""
    return calculate_indicators_and_signals(None, raw_data, params, strategy)


# ---------------------------------------------------------------------------
# 行の組み立て
# ---------------------------------------------------------------------------
def build_signal_rows(data: pd.DataFrame, ticker: str, strategy: str, ticker_class: str,
                      run_date: str, after: str | None = None) -> list[dict]:
    """シグナル計算済みデータから履歴・DB 用の行を組み立てる。

    after が None なら最新バー 1 本のみ。指定した場合は signal_date が
    after (ISO 日付文字列) より新しいバーをすべて古い順に返す。
    該当バーが無ければ空リスト。
    """
    score_col = {"逆張り": "counter_score", "押し目候補": "pullback_score"}.get(strategy, "trend_score")
    ret_5d_series = data["close"].pct_change(5)
    positions = range(len(data) - 1, len(data))
    if after is not None:
        positions = [i for i in range(len(data)) if str(data.index[i].date()) > after]

    out = []
    for i in positions:
        latest = data.iloc[i]
        ret_5d = ret_5d_series.iloc[i]
        out.append({
            "run_date":         run_date,
            "ticker":           ticker,
            "signal_date":      str(data.index[i].date()),
            "strategy":         strategy,
            "close":            round(float(latest["close"]), 4),
            "composite_signal": str(latest["composite_signal"]),
            "rsi":              round(float(latest.get("rsi", np.nan)), 2),
            "deviation":        round(float(latest.get("deviation", np.nan)), 4),
            # 検証用特徴量 (シグナル精度のバケット分析に使う)
            "score":            round(float(latest.get(score_col, np.nan)), 3),
            "adx":              round(float(latest.get("ADX_14", np.nan)), 2),
            "ret_5d":           round(float(ret_5d), 4) if pd.notna(ret_5d) else np.nan,
            "ticker_class":     ticker_class,
            # シャドー計測: ゲート適用前の生シグナル。抑制されたシグナルの
            # その後の値動きを追跡し、ゲートの妥当性をフォワードで検証する
            "raw_signal":       str(latest.get("raw_signal", latest["composite_signal"])),
        })
    return out


# ---------------------------------------------------------------------------
# DB 保存
# ---------------------------------------------------------------------------
def _create_signals_table(conn: sqlite3.Connection, table: str) -> None:
    conn.execute(f"""
        CREATE TABLE {table} (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date      TEXT NOT NULL,
            ticker        TEXT NOT NULL,
            signal_date   TEXT NOT NULL,
            strategy      TEXT NOT NULL,
            close         REAL,
            composite_signal TEXT,
            rsi           REAL,
            deviation     REAL,
            score         REAL,
            adx           REAL,
            ret_5d        REAL,
            ticker_class  TEXT,
            raw_signal    TEXT,
            UNIQUE(signal_date, ticker, strategy)
        )
    """)


def ensure_table(conn: sqlite3.Connection) -> None:
    with conn:
        # スキーマ確認から差し替えまでを一括でコミットし、並行起動時も移行を直列化する。
        conn.execute("BEGIN IMMEDIATE")
        existing = [r[1] for r in conn.execute("PRAGMA table_info(signals)")]
        if not existing:
            _create_signals_table(conn, "signals")
            return

        legacy_key = any(
            tuple(r[0] for r in conn.execute(
                "SELECT name FROM pragma_index_info(?) ORDER BY seqno", (index_name,)
            )) == ("run_date", "ticker", "strategy")
            for _, index_name, unique, *_ in conn.execute("PRAGMA index_list(signals)")
            if unique
        )
        if legacy_key:
            _create_signals_table(conn, "signals_new")
            columns = ", ".join('"' + col.replace('"', '""') + '"' for col in existing)
            # 同じデータ日の旧行が複数あれば、一番新しい実行の値を残す。
            conn.execute(f"""
                INSERT OR REPLACE INTO signals_new ({columns})
                SELECT {columns} FROM signals ORDER BY run_date, id
            """)
            conn.execute("DROP TABLE signals")
            conn.execute("ALTER TABLE signals_new RENAME TO signals")
            return

        for col, coltype in [("score", "REAL"), ("adx", "REAL"),
                             ("ret_5d", "REAL"), ("ticker_class", "TEXT"),
                             ("raw_signal", "TEXT")]:
            if col not in existing:
                conn.execute(f"ALTER TABLE signals ADD COLUMN {col} {coltype}")


def save_to_db(db_path: Path, rows: list[dict]) -> None:
    if not rows and not db_path.exists():
        return
    with sqlite3.connect(db_path) as conn:
        ensure_table(conn)
        conn.executemany("""
            INSERT OR REPLACE INTO signals
                (run_date, ticker, signal_date, strategy, close, composite_signal, rsi, deviation,
                 score, adx, ret_5d, ticker_class, raw_signal)
            VALUES
                (:run_date, :ticker, :signal_date, :strategy, :close, :composite_signal, :rsi, :deviation,
                 :score, :adx, :ret_5d, :ticker_class, :raw_signal)
        """, rows)


# ---------------------------------------------------------------------------
# テキスト書き出し
# ---------------------------------------------------------------------------
def save_to_text(results_dir: Path, run_date: str, rows: list[dict], errors: list[str],
                 extra_lines: list[str] | None = None) -> None:
    """日付ごとのテキストファイルに結果を書き出す。

    extra_lines はシグナル一覧の後ろに追記する行 (スイング候補の売買プラン)。
    """
    text_path = results_dir / f"signals_{run_date}.txt"
    # rows が空 (全銘柄取得失敗) でも列アクセスで KeyError にならないよう列を明示する
    df = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    signal_dates = sorted(df["signal_date"].dropna().unique())

    SIGNAL_LABEL = {"BUY": "🟢 BUY ", "SELL": "🔴 SELL", "HOLD": "⚪ HOLD"}

    lines: list[str] = []
    lines.append(f"{'=' * 60}")
    lines.append(f"  株式シグナルレポート  {run_date}")
    lines.append(f"  データ日付 (signal_date): {', '.join(signal_dates) or 'N/A'}")
    lines.append(f"{'=' * 60}")

    for strategy in STRATEGIES:
        sub = df[df["strategy"] == strategy].copy()
        lines.append(f"\n【{strategy}】")
        if strategy == "押し目候補":
            lines.append("  ※参考・未検証: 設計後の未知期間で不利な結果。売買の判断には使わない (docs 2026-11-11)")
        lines.append(f"  {'銘柄':<8} {'シグナル':<10} {'終値':>10}  {'RSI':>6}  {'乖離率':>8}  データ日付")
        lines.append(f"  {'-' * 62}")

        # BUY → SELL → HOLD の順に表示
        for sig_key in ["BUY", "SELL", "HOLD"]:
            for _, r in sub[sub["composite_signal"] == sig_key].iterrows():
                label = SIGNAL_LABEL.get(sig_key, sig_key)
                dev = f"{r['deviation']:+.2f}%" if not np.isnan(r["deviation"]) else "   N/A"
                date_suffix = f"  {r['signal_date']}" if pd.notna(r["signal_date"]) else ""
                lines.append(
                    f"  {r['ticker']:<8} {label:<10} {r['close']:>10.2f}  {r['rsi']:>6.1f}  {dev:>8}{date_suffix}"
                )

    if extra_lines:
        lines.extend(extra_lines)

    if errors:
        lines.append(f"\n⚠️  取得失敗: {', '.join(errors)}")

    lines.append(f"\n{'=' * 60}\n")
    text = "\n".join(lines)

    text_path.write_text(text, encoding="utf-8")
    logging.getLogger(__name__).info(f"テキスト保存完了 → {text_path}")


# ---------------------------------------------------------------------------
# メイン処理
# ---------------------------------------------------------------------------
def run(dry_run: bool = False, no_db: bool = False, signals_json: Path | None = None) -> None:
    config = toml.load(SCRIPT_DIR / "config.toml")
    batch_cfg = config.get("batch", {})

    tickers = batch_cfg.get("tickers", config.get("tickers", {}).get("default_tickers", []))
    lookback_days = int(batch_cfg.get("lookback_days", 730))
    results_dir = SCRIPT_DIR / batch_cfg.get("results_dir", "results")

    logger = setup_logging(results_dir)
    db_path = results_dir / "signals.db"

    # 取得の終了日は米国東部時間基準の「今日」 (UTC / JST どちらで動かしても
    # 直近の確定足が落ちない)。end は当日を含む扱い。run_date は従来どおりローカル日付
    end_date = us_eastern_today()
    start_date = end_date - timedelta(days=lookback_days)
    run_date = datetime.now().date().isoformat()

    # デフォルト分析パラメータ (スイングトレード設定。アプリの候補一覧と共通)
    params = dict(swing.SIGNAL_PARAMS)
    strategies = STRATEGIES
    swing_cfg = swing.swing_settings(config)
    frames: dict = {}              # (ticker, strategy) → シグナル計算済みデータ (スイング候補用)
    ticker_classes: dict = {}

    logger.info(f"=== バッチ開始: {run_date} | {len(tickers)} 銘柄 ===")
    rows: list[dict] = []          # 最新バーのみ (DB・テキスト用)
    history_rows: list[dict] = []  # 履歴 CSV 用 (記録済みより新しい全バー)
    errors: list[str] = []
    last_dates = signal_tracker.last_signal_dates(results_dir)

    for ticker in tickers:
        raw_data = load_data(ticker, start_date.isoformat(), end_date.isoformat())
        if raw_data is None:
            logger.warning(f"  {ticker}: データ取得失敗、スキップ")
            errors.append(ticker)
            continue

        ticker_class = resolve_ticker_class(ticker, config)
        ticker_classes[ticker] = ticker_class
        ticker_params = {**params, "ticker_class": ticker_class}

        for strategy in strategies:
            try:
                data = compute_signals(raw_data, ticker_params, strategy)
                if data.empty:
                    continue
                frames[(ticker, strategy)] = data
                row = build_signal_rows(data, ticker, strategy, ticker_class, run_date)[0]
                rows.append(row)
                # 履歴用: 記録済みの最終 signal_date より新しいバーをすべて追加する
                # (銘柄ごとに Yahoo の更新タイミングが違い、最新バーだけだと日が欠落するため)。
                # 記録が無い銘柄・戦略は従来どおり最新バー 1 本のみ
                last = last_dates.get((ticker, strategy))
                if last is None:
                    history_rows.append(row)
                else:
                    history_rows.extend(build_signal_rows(
                        data, ticker, strategy, ticker_class, run_date, after=last))
                sig = row["composite_signal"]
                logger.info(f"  {ticker:6s} [{strategy}] {sig}")
            except Exception as e:
                logger.error(f"  {ticker} / {strategy} 計算エラー: {e}", exc_info=True)
                errors.append(f"{ticker}/{strategy}")

    # スイング候補 (最新バーが BUY の銘柄) を売買プラン付きでレポートに追記する。
    # 失敗してもシグナル一覧の保存は続ける
    try:
        plan_lines = swing.format_candidates_text(
            swing.scan_candidates(frames, ticker_classes, swing_cfg), swing_cfg)
        plan_lines += swing.format_reference_text(swing.reference_signals(frames))
    except Exception as e:
        logger.error(f"スイング候補の作成エラー: {e}", exc_info=True)
        plan_lines = []

    if dry_run:
        logger.info("--- dry-run: DB・テキスト保存をスキップ ---")
        print(pd.DataFrame(rows).to_string(index=False))
        print("\n".join(plan_lines))
    elif no_db:
        save_to_text(results_dir, run_date, rows, errors, plan_lines)
    else:
        save_to_db(db_path, rows)
        logger.info(f"DB 保存完了: {len(rows)} 件 → {db_path}")
        save_to_text(results_dir, run_date, rows, errors, plan_lines)

    # シグナル実績トラッキング (履歴 CSV 追記 + 精度レポート再生成)
    # 失敗してもバッチ本体は成功扱いにする
    if not dry_run:
        try:
            signal_tracker.update(history_rows, results_dir)
        except Exception as e:
            logger.error(f"実績トラッキング更新エラー: {e}", exc_info=True)

    if signals_json is not None and not dry_run:
        from signal_export import write_snapshot

        try:
            write_snapshot(signals_json, rows, tickers, strategies, errors)
        except Exception as e:
            logger.error(f"Sites 用 JSON 出力失敗（前回のファイルを維持）: {e}")
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print("::warning title=Sites signal snapshot::New snapshot unavailable; previous snapshot retained")

    logger.info(f"=== バッチ完了: 成功 {len(rows)} 件 / エラー {len(errors)} 件 ===")
    if errors:
        logger.warning(f"エラー銘柄: {errors}")


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="株式シグナルバッチ実行")
    parser.add_argument("--dry-run", action="store_true", help="DB・テキスト保存せず結果を標準出力のみ")
    parser.add_argument("--no-db",   action="store_true", help="DB 保存をスキップしてテキストのみ保存 (CI 環境向け)")
    parser.add_argument("--signals-json", type=Path, help="Sites 用の公開シグナル JSON の出力先")
    args = parser.parse_args()
    run(dry_run=args.dry_run, no_db=args.no_db, signals_json=args.signals_json)
