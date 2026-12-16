"""ダウンロードがハングしたときの data_loader のテスト (ネットワーク不要・yfinance はモック)"""
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data_loader  # noqa: E402


def _frame():
    idx = pd.DatetimeIndex(pd.to_datetime(["2026-12-01"]))
    return pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 100}, index=idx)


class FakeYahoo:
    """HANG で始まる銘柄は release() まで返さない。呼び出された銘柄とスレッドを記録する"""

    def __init__(self):
        self.calls = []
        self.threads = []
        self.entered = threading.Event()
        self._release = threading.Event()

    def __call__(self, ticker, **kwargs):
        self.calls.append(ticker)
        self.threads.append(threading.current_thread())
        if ticker.startswith("HANG"):
            self.entered.set()
            self._release.wait(10)
        return _frame()

    def release(self):
        self._release.set()
        for t in set(self.threads):  # 見捨てられたスレッドは終了する
            t.join(0.5)


@pytest.fixture
def yahoo(monkeypatch):
    fake = FakeYahoo()
    monkeypatch.setattr(data_loader.yf, "download", fake)
    monkeypatch.setattr(data_loader, "_YF_EXECUTOR", data_loader._DownloadWorker())
    monkeypatch.setattr(data_loader, "_DOWNLOAD_TIMEOUT_SEC", 0.2)
    monkeypatch.setattr(data_loader, "_FETCH_DEADLINE_SEC", 5)
    monkeypatch.setattr(data_loader, "_RETRY_WAIT_SEC", 0)
    yield fake
    fake.release()


def _fetch(ticker):
    return data_loader.fetch_ohlcv(ticker, "2026-11-01", "2026-12-01", finalized_through="2026-12-01")


class Background(threading.Thread):
    def __init__(self, ticker):
        super().__init__(daemon=True)
        self.ticker, self.data, self.error = ticker, None, None
        self.start()

    def run(self):
        try:
            self.data = _fetch(self.ticker)
        except Exception as e:
            self.error = e


def test_next_ticker_succeeds_after_hung_one(yahoo):
    with pytest.raises(data_loader.DataFetchError, match="timed out"):
        _fetch("HANG")

    assert len(_fetch("BBB")) == 1
    assert yahoo.threads[-1] not in yahoo.threads[:-1]  # 新しいスレッドで実行
    assert yahoo.calls == ["HANG"] * data_loader._MAX_RETRIES + ["BBB"]


def test_abandoned_thread_exits_without_taking_more_jobs(yahoo):
    with pytest.raises(data_loader.DataFetchError):
        _fetch("HANG")
    abandoned = list(yahoo.threads)

    yahoo.release()

    assert not any(t.is_alive() for t in abandoned)
    _fetch("BBB")
    assert yahoo.threads[-1] not in abandoned


def test_timed_out_queued_request_is_not_run_later(yahoo, monkeypatch):
    monkeypatch.setattr(data_loader, "_DOWNLOAD_TIMEOUT_SEC", 5)
    running = Background("HANG")
    assert yahoo.entered.wait(2)

    monkeypatch.setattr(data_loader, "_FETCH_DEADLINE_SEC", 0.2)
    with pytest.raises(data_loader.DataFetchError, match="waiting for the download worker"):
        _fetch("QUEUED")

    yahoo.release()
    running.join(2)
    assert len(running.data) == 1  # 実行中だった要求は影響を受けない
    monkeypatch.setattr(data_loader, "_FETCH_DEADLINE_SEC", 5)
    _fetch("CCC")
    assert yahoo.calls == ["HANG", "CCC"]


def test_queued_request_moves_to_new_worker(yahoo, monkeypatch):
    monkeypatch.setattr(data_loader, "_MAX_RETRIES", 1)
    hung = Background("HANG")
    assert yahoo.entered.wait(2)

    waiting = Background("BBB")  # ハング中のジョブの後ろに並ぶ
    hung.join(2)
    waiting.join(2)

    assert isinstance(hung.error, data_loader.DataFetchError)
    assert len(waiting.data) == 1
    assert yahoo.calls == ["HANG", "BBB"]


def test_request_that_starts_near_deadline_keeps_worker(yahoo, monkeypatch):
    monkeypatch.setattr(data_loader, "_DOWNLOAD_TIMEOUT_SEC", 5)
    worker = data_loader._YF_EXECUTOR
    submit = worker.submit
    queued = threading.Event()
    release_first = threading.Event()
    first_entered = threading.Event()

    def submit_and_signal(*args, **kwargs):
        result = submit(*args, **kwargs)
        queued.set()
        return result

    def download(ticker, **kwargs):
        if ticker == "FIRST":
            first_entered.set()
            release_first.wait(5)
        return yahoo(ticker, **kwargs)

    monkeypatch.setattr(data_loader.yf, "download", download)
    first = Background("FIRST")
    try:
        assert first_entered.wait(2)
        monkeypatch.setattr(worker, "submit", submit_and_signal)
        monkeypatch.setattr(data_loader, "_FETCH_DEADLINE_SEC", 0.5)
        short = Background("HANG-SHORT")
        assert queued.wait(2)
        release_first.set()
        assert yahoo.entered.wait(2)
        short.join(2)
        assert isinstance(short.error, data_loader.DataFetchError)
    finally:
        release_first.set()
        yahoo.release()
        first.join(2)

    assert len(first.data) == 1
    monkeypatch.setattr(data_loader, "_FETCH_DEADLINE_SEC", 5)
    assert len(_fetch("NEXT")) == 1
    assert yahoo.calls == ["FIRST", "HANG-SHORT", "NEXT"]
    assert len(set(yahoo.threads)) == 1


def test_later_request_recovers_if_expired_callers_download_hangs(yahoo, monkeypatch):
    monkeypatch.setattr(data_loader, "_DOWNLOAD_TIMEOUT_SEC", 0.75)
    monkeypatch.setattr(data_loader, "_FETCH_DEADLINE_SEC", 0.2)
    resets = []
    monkeypatch.setattr(data_loader, "_discard_yfinance_state", lambda: resets.append(time.monotonic()))

    with pytest.raises(data_loader.DataFetchError, match="timed out"):
        _fetch("HANG-SHORT")
    resets_before_full_timeout = resets.copy()
    monkeypatch.setattr(data_loader, "_FETCH_DEADLINE_SEC", 2)
    assert len(_fetch("NEXT")) == 1
    assert resets_before_full_timeout == []
    assert len(resets) == 1
    assert yahoo.calls == ["HANG-SHORT", "NEXT"]
    assert yahoo.threads[0] is not yahoo.threads[1]


def test_retry_does_not_submit_if_sleep_crosses_deadline(yahoo, monkeypatch):
    elapsed = 0
    waits = []

    def sleep(seconds):
        nonlocal elapsed
        waits.append(seconds)
        elapsed += seconds + 10  # OS のスケジューリングで起床が期限を過ぎた状況

    monkeypatch.setattr(data_loader, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    monkeypatch.setattr(data_loader, "_RETRY_WAIT_SEC", 2)
    calls = []

    def unavailable(*args):
        calls.append(args)
        raise RuntimeError("unavailable")

    monkeypatch.setattr(data_loader, "_download_in_worker", unavailable)
    with pytest.raises(data_loader.DataFetchError, match="unavailable"):
        _fetch("AAA")

    assert waits == [2]
    assert len(calls) == 1


def test_result_completed_after_fetch_deadline_is_discarded(yahoo, monkeypatch):
    elapsed = 0.0
    monkeypatch.setattr(data_loader, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(data_loader, "_DOWNLOAD_TIMEOUT_SEC", 10)

    def download(ticker, **kwargs):
        nonlocal elapsed
        # 呼び出し側が再開する前に、全体期限を過ぎた結果が届く。
        elapsed = 6.0
        return yahoo(ticker, **kwargs)

    monkeypatch.setattr(data_loader.yf, "download", download)
    with pytest.raises(data_loader.DataFetchError, match="timed out"):
        _fetch("LATE")

    assert yahoo.calls == ["LATE"]


def test_deadline_bounds_whole_fetch_including_retries(yahoo, monkeypatch):
    monkeypatch.setattr(data_loader, "_MAX_RETRIES", 100)
    monkeypatch.setattr(data_loader, "_FETCH_DEADLINE_SEC", 0.5)

    started = time.monotonic()
    with pytest.raises(data_loader.DataFetchError):
        _fetch("HANG")

    assert time.monotonic() - started < 1.5
    assert 2 <= len(yahoo.calls) <= 4  # 0.2 秒 × 2 回 + 残り時間


def test_timeout_raised_by_download_keeps_worker(yahoo, monkeypatch):
    def socket_timeout(ticker, **kwargs):
        yahoo.threads.append(threading.current_thread())
        raise TimeoutError("socket timeout")

    monkeypatch.setattr(data_loader.yf, "download", socket_timeout)

    with pytest.raises(data_loader.DataFetchError, match="socket timeout"):
        _fetch("AAA")

    assert len(set(yahoo.threads)) == 1


def test_abandoning_discards_yfinance_shared_state(yahoo):
    """実物の yfinance で確認: 差し替え後は別の YfData (セッション・ロック) になる"""
    from yfinance.data import YfData

    old = YfData()
    with pytest.raises(data_loader.DataFetchError):
        _fetch("HANG")
    new = YfData()

    assert new is not old
    assert new._cookie_lock is not old._cookie_lock
    assert new._session is not old._session


def test_hung_download_does_not_block_process_exit():
    code = """
import threading, data_loader
data_loader.yf.download = lambda *a, **k: threading.Event().wait()
data_loader._DOWNLOAD_TIMEOUT_SEC = 0.1
data_loader._RETRY_WAIT_SEC = 0
try:
    data_loader.fetch_ohlcv("AAA", "2026-11-01", "2026-12-01")
except data_loader.DataFetchError:
    pass
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr
