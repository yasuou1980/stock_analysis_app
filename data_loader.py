"""株価データ取得層。

コア関数 `fetch_ohlcv` は Streamlit に依存しない (バッチ・テストからそのまま呼べる)。
Streamlit 用の `load_data` は、それを `@st.cache_data` でラップしただけの薄いラッパー。
streamlit は `load_data` を初めて呼んだときに遅延 import する。
"""
import functools
import logging
import queue
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_WAIT_SEC = 2
# yf.download 1回の実行時間の上限 (実行開始から。順番待ちは含まない)
_DOWNLOAD_TIMEOUT_SEC = 120
# fetch_ohlcv 1回全体の上限 (順番待ち・リトライ・再試行前の待機をすべて含む)
_FETCH_DEADLINE_SEC = 180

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
#
# 例外はハングしたとき。実行中のスレッドは外から止められないので、見捨てて新しい
# スレッドに差し替える (そうしないと後続の銘柄がすべて失敗する)。見捨てたスレッドが
# 応答を受け取るまでの間は yfinance の呼び出しが2つ並ぶため、共有状態は
# `_discard_yfinance_state` で切り離す。
def _discard_yfinance_state():
    """yfinance がプロセス全体で共有する YfData (セッション・cookie・ロック) を手放す。

    YfData はシングルトンで、download のたびに中のセッションが差し替わる。そのままだと
    見捨てたスレッドが新スレッドのセッションを使ったり、握ったままのロックで新スレッドが
    止まったりする。登録を外すと次の呼び出しは新しいインスタンスを作り、
    見捨てたスレッドは古いインスタンスを持ち続ける。
    """
    try:
        from yfinance.data import SingletonMeta, YfData
        SingletonMeta._instances.pop(YfData, None)
    except Exception as e:  # 非公開 API なので yfinance の更新で変わりうる
        logger.warning(f"Could not reset yfinance shared state: {e}")


@dataclass
class _DownloadJob:
    fn: Callable
    deadline: float
    future: Future = field(default_factory=Future)
    started_at: float | None = None
    completed_at: float = float("inf")


class _DownloadWorker:
    """ジョブを1本の daemon スレッドで順に実行する。ハングしたスレッドは差し替えられる。

    ThreadPoolExecutor を使わないのは、そのスレッドがインタプリタ終了時に join され、
    ハングしたダウンロードがあるとプロセスが終われなくなるため。
    """

    def __init__(self):
        self._queue = queue.SimpleQueue()
        self._changed = threading.Condition()
        self._thread = None  # 現役のスレッド
        self._running: _DownloadJob | None = None

    def submit(self, fn, deadline: float) -> _DownloadJob:
        job = _DownloadJob(fn, deadline)
        with self._changed:
            self._queue.put(job)
            if self._thread is None:
                self._start_thread()
        return job

    def wait_for_start(self, job: _DownloadJob) -> float | None:
        with self._changed:
            while job.started_at is None:
                now = time.monotonic()
                remaining = job.deadline - now
                if remaining <= 0:
                    job.future.cancel()
                    return None
                if self._running is not None:
                    # 元の呼び出しが期限切れでも、後続の要求がハングから回復できる。
                    until_timeout = self._running.started_at + _DOWNLOAD_TIMEOUT_SEC - now
                    if until_timeout <= 0:
                        self._replace_thread()
                    else:
                        remaining = min(remaining, until_timeout)
                self._changed.wait(remaining)
            return job.started_at

    def abandon_if_overdue(self, job: _DownloadJob):
        with self._changed:
            if self._running is job and time.monotonic() >= job.started_at + _DOWNLOAD_TIMEOUT_SEC:
                self._replace_thread()

    def _replace_thread(self):
        """ロック保持中に、実行中のスレッドを見捨ててキューを引き継ぐ。"""
        logger.warning("Abandoning a hung yfinance worker thread")
        _discard_yfinance_state()
        self._running = None
        self._start_thread()

    def _start_thread(self):
        self._thread = threading.Thread(target=self._run, name="yf-download", daemon=True)
        self._thread.start()

    def _run(self):
        me = threading.current_thread()
        while True:
            job = self._queue.get()
            with self._changed:
                started_at = time.monotonic()
                if started_at >= job.deadline:
                    job.future.cancel()
                if not job.future.set_running_or_notify_cancel():
                    continue
                job.started_at = started_at
                self._running = job
                self._changed.notify_all()
            result, error = None, None
            try:
                result = job.fn()
            except BaseException as exc:
                error = exc
            with self._changed:
                job.completed_at = time.monotonic()
                if error is None:
                    job.future.set_result(result)
                else:
                    job.future.set_exception(error)
                if self._thread is not me:
                    return  # 見捨てられた後は次のジョブを取らずに終了
                self._running = None
                self._changed.notify_all()
            del job, result, error


_YF_EXECUTOR = _DownloadWorker()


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


def finalized_through_date(now: datetime | None = None) -> date:
    """「確定対象日」: この日付までの日足は確定済みとして使ってよい (米国東部時間で判定)。

    ET で 16:15 以降なら当日、それより前なら前日。取得の**開始時点**で一度だけ決めて固定し、
    取得の除外判定 (`fetch_ohlcv`) とキャッシュキー (`load_data` など) の両方に使う。
    こうしないと 16:15 をまたぐ取得・再描画で、古い結果が残る / 暫定足を採用する、が起きる。
    """
    now_et = (now or us_eastern_now()).astimezone(US_EASTERN)
    finalized_at = now_et.replace(hour=_BAR_FINALIZED_HOUR, minute=_BAR_FINALIZED_MINUTE,
                                  second=0, microsecond=0)
    today = now_et.date()
    return today if now_et >= finalized_at else today - timedelta(days=1)


def drop_unfinished_bar(data: pd.DataFrame, now: datetime | None = None,
                        finalized_through: date | None = None) -> pd.DataFrame:
    """確定対象日より後 (進行中・未確定) のバーを取り除く。

    finalized_through 未指定なら now (未指定なら現在時刻) から `finalized_through_date` で決める。
    """
    if data.empty:
        return data
    cutoff = finalized_through if finalized_through is not None else finalized_through_date(now)
    keep = [_to_date(ts) <= cutoff for ts in data.index]
    return data if all(keep) else data[keep]


def _download_in_worker(ticker, start, end, deadline):
    """専用スレッドで yf.download を実行する。deadline は time.monotonic() 基準。"""
    worker = _YF_EXECUTOR
    job = worker.submit(functools.partial(
        yf.download, ticker, start=start, end=end,
        auto_adjust=True, progress=False, threads=False,
    ), deadline)
    started_at = worker.wait_for_start(job)
    if started_at is None:
        raise TimeoutError(f"Timed out waiting for the download worker ({ticker})")
    timeout_at = min(started_at + _DOWNLOAD_TIMEOUT_SEC, deadline)
    try:
        result = job.future.result(timeout=max(0, timeout_at - time.monotonic()))
    except FutureTimeoutError:
        if job.future.done() and job.completed_at <= timeout_at:
            return job.future.result()
    else:
        # 呼び出し側が目覚める前に、期限を過ぎた結果が届いていることがある。
        if job.completed_at <= timeout_at:
            return result
    worker.abandon_if_overdue(job)
    raise TimeoutError(f"Download of {ticker} timed out after {timeout_at - started_at:.0f}s") from None


def fetch_ohlcv(ticker, start, end, *, exclude_unfinished: bool = True,
                now: datetime | None = None,
                finalized_through: date | str | None = None) -> pd.DataFrame:
    """Yahoo Finance から日足 OHLCV を取得する (Streamlit 非依存)。

    start / end は ISO 日付文字列・date・datetime のいずれか。**end は当日を含む**
    (yfinance の end は排他なので、内部で +1 日して渡す)。
    exclude_unfinished=True の場合、確定対象日 (`finalized_through_date`) より後のバーは除外する。
    確定対象日は**取得を始める時点**で決めて固定する (リトライや応答の遅れで 16:15 ET をまたいでも、
    開始時点の判定のまま)。呼び出し側がキャッシュキーに使った日付をそのまま渡したいときは
    finalized_through で指定する。now はテスト用の現在時刻の注入。

    列名は小文字に正規化し NaN 行は落とす。リトライしても取得できないか、
    全体で `_FETCH_DEADLINE_SEC` 秒を超えたら DataFetchError を送出する。
    """
    start_d, end_d = _to_date(start), _to_date(end)
    cutoff = _to_date(finalized_through) if finalized_through is not None else finalized_through_date(now)
    # yfinance の end は排他。呼び出し元が指定した終了日当日のバーを含めるため +1 日
    yf_start = start_d.isoformat()
    yf_end = (end_d + timedelta(days=1)).isoformat()

    deadline = time.monotonic() + _FETCH_DEADLINE_SEC
    last_error = None
    for attempt in range(_MAX_RETRIES):
        if attempt:
            # レート制限や一時的な障害の可能性があるため、間隔を空けて再試行
            wait = _RETRY_WAIT_SEC * attempt
            if time.monotonic() + wait >= deadline:
                break
            time.sleep(wait)
        if time.monotonic() >= deadline:
            break

        try:
            data = _download_in_worker(ticker, yf_start, yf_end, deadline)
        except Exception as e:
            last_error = e
            data = None

        if data is not None and not data.empty:
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data.columns = [str(col).lower() for col in data.columns]
            data = data.dropna()
            if exclude_unfinished:
                data = drop_unfinished_bar(data, finalized_through=cutoff)
            if not data.empty:
                return data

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
        def _fetch_data(ticker, start_date_str, end_date_str, finalized_through_str):
            # finalized_through_str は引数なのでキャッシュキーの一部になる。
            # 16:15 ET をまたぐと別キーになり、確定した当日足を取り直す
            return fetch_ohlcv(ticker, start_date_str, end_date_str,
                               finalized_through=finalized_through_str)

        _cached_fetch = _fetch_data
    return _cached_fetch


def load_data(ticker, start_date_str, end_date_str, finalized_through=None):
    """Yahoo Financeから株価データを読み込む (Streamlit キャッシュ付き)。失敗時は None を返す。

    確定対象日 (`finalized_through_date`) を呼び出し時に決め、キャッシュキーと取得の除外判定の
    両方に使う。複数銘柄をまとめて読む呼び出し側は、同じ日付を全銘柄に使うため finalized_through を渡す。

    失敗（レート制限・一時的な通信エラー等）は例外として伝播させることで
    キャッシュに残さない。次回の呼び出しで再度取得を試みる。
    """
    try:
        cutoff = _to_date(finalized_through) if finalized_through is not None else finalized_through_date()
        return _get_cached_fetch()(ticker, start_date_str, end_date_str, cutoff.isoformat())
    except Exception as e:
        logger.error(f"Data loading error for {ticker}: {e}")
        return None
