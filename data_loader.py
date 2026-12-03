"""株価データ取得層。

コア関数 `fetch_ohlcv` は Streamlit に依存しない (バッチ・テストからそのまま呼べる)。
Streamlit 用の `load_data` は、それを `@st.cache_data` でラップしただけの薄いラッパー。
streamlit は `load_data` を初めて呼んだときに遅延 import する。
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_WAIT_SEC = 2
_DOWNLOAD_TIMEOUT_SEC = 120

# 米国市場の「確定足」判定に使うタイムゾーンと時刻。
# 引け (16:00 ET) の直後は Yahoo 側の日足が確定していないことがあるため、15 分の余裕を見る。
# 半日取引日 (13:00 引け) も保守的に 16:15 まで未確定扱いにする
US_EASTERN = ZoneInfo("America/New_York")
_BAR_FINALIZED_HOUR, _BAR_FINALIZED_MINUTE = 16, 15

# yfinance の HTTP バックエンド (curl_cffi) はスレッドセーフではなく、
# 複数スレッドから同じセッションに触れるとセグメンテーションフォルトで
# プロセスごと落ちる。Streamlit は再実行 (rerun) のたびに新しいスレッドで
# スクリプトを実行するため、yf.download を直接呼ぶと2回目以降の操作
# (銘柄切替等) でクラッシュする。すべてのダウンロードをこの専用スレッド
# 1本に閉じ込めることで、yfinance を常に同一スレッドから使う。
_YF_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yf-download")


class DataFetchError(Exception):
    """データ取得の失敗。st.cache_data は例外を結果としてキャッシュしないため、
    失敗を None として1時間キャッシュしてしまう問題を避けるために使う。"""


def us_eastern_now() -> datetime:
    return datetime.now(US_EASTERN)


def us_eastern_today(now: datetime | None = None) -> date:
    """米国東部時間基準の「今日」。UTC / JST どちらで実行しても同じ日付になる。"""
    return (now or us_eastern_now()).astimezone(US_EASTERN).date()


def _to_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.fromisoformat(str(value)).date()


def drop_unfinished_bar(data: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """進行中 (未確定) の当日バーを取り除く。

    米国東部時間の「今日」の日付のバーが、確定時刻 (16:15 ET) より前に取得された
    場合は、場中の暫定値なのでシグナル計算に使わない。
    """
    if data.empty:
        return data
    now_et = (now or us_eastern_now()).astimezone(US_EASTERN)
    last_bar_date = _to_date(data.index[-1])
    finalized = now_et.replace(hour=_BAR_FINALIZED_HOUR, minute=_BAR_FINALIZED_MINUTE,
                               second=0, microsecond=0)
    if last_bar_date == now_et.date() and now_et < finalized:
        return data.iloc[:-1]
    return data


def _download_in_worker(ticker, start, end):
    future = _YF_EXECUTOR.submit(
        yf.download, ticker, start=start, end=end,
        auto_adjust=True, progress=False, threads=False,
    )
    return future.result(timeout=_DOWNLOAD_TIMEOUT_SEC)


def fetch_ohlcv(ticker, start, end, *, exclude_unfinished: bool = True,
                now: datetime | None = None) -> pd.DataFrame:
    """Yahoo Finance から日足 OHLCV を取得する (Streamlit 非依存)。

    start / end は ISO 日付文字列・date・datetime のいずれか。**end は当日を含む**
    (yfinance の end は排他なので、内部で +1 日して渡す)。
    exclude_unfinished=True の場合、米国東部時間で当日の未確定バーは除外する。
    now はテスト用の現在時刻の注入。

    列名は小文字に正規化し NaN 行は落とす。リトライしても取得できなければ
    DataFetchError を送出する。
    """
    start_d, end_d = _to_date(start), _to_date(end)
    # yfinance の end は排他。呼び出し元が指定した終了日当日のバーを含めるため +1 日
    yf_start = start_d.isoformat()
    yf_end = (end_d + timedelta(days=1)).isoformat()

    last_error = None
    for attempt in range(_MAX_RETRIES):
        try:
            data = _download_in_worker(ticker, yf_start, yf_end)
        except Exception as e:
            last_error = e
            data = None

        if data is not None and not data.empty:
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data.columns = [str(col).lower() for col in data.columns]
            data = data.dropna()
            if exclude_unfinished:
                data = drop_unfinished_bar(data, now)
            if not data.empty:
                return data

        # レート制限や一時的な障害の可能性があるため、間隔を空けて再試行
        if attempt < _MAX_RETRIES - 1:
            time.sleep(_RETRY_WAIT_SEC * (attempt + 1))

    raise DataFetchError(
        f"No data returned for {ticker} ({start_d} - {end_d})"
        + (f": {last_error}" if last_error else "")
    )


# ---------------------------------------------------------------------------
# Streamlit 用ラッパー (streamlit は遅延 import)
# ---------------------------------------------------------------------------
_cached_fetch = None


def _get_cached_fetch():
    """`fetch_ohlcv` を `@st.cache_data` でラップした関数を一度だけ作る。

    成功した結果のみキャッシュされる (例外はキャッシュされない)。
    """
    global _cached_fetch
    if _cached_fetch is None:
        import streamlit as st

        @st.cache_data(ttl=3600, show_spinner=False)
        def _fetch_data(ticker, start_date_str, end_date_str):
            return fetch_ohlcv(ticker, start_date_str, end_date_str)

        _cached_fetch = _fetch_data
    return _cached_fetch


def load_data(ticker, start_date_str, end_date_str):
    """Yahoo Financeから株価データを読み込む (Streamlit キャッシュ付き)。失敗時は None を返す。

    失敗（レート制限・一時的な通信エラー等）は例外として伝播させることで
    キャッシュに残さない。次回の呼び出しで再度取得を試みる。
    """
    try:
        return _get_cached_fetch()(ticker, start_date_str, end_date_str)
    except Exception as e:
        logger.error(f"Data loading error for {ticker}: {e}")
        return None
