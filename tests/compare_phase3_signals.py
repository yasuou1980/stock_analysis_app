"""ベースコミットと現行のシグナルを比較する。

実行方法は python tests/compare_phase3_signals.py <ベースコミット>。
"""
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from test_signal_gates import make_ohlcv, run_signals
from swing import SIGNAL_PARAMS, SWING_STRATEGIES, atr_series

ROOT = Path(__file__).resolve().parents[1]


def synthetic_ohlcv():
    rng = np.random.default_rng(42)
    returns = rng.normal(0.001, 0.018, 800)
    return make_ohlcv(100 * np.cumprod(1 + returns))


def load_base_module(ref, name):
    revision_path = f"{ref}:{name}.py"
    source = subprocess.check_output(["git", "show", revision_path], cwd=ROOT)
    module = ModuleType(f"base_{name}")
    exec(compile(source, revision_path, "exec"), vars(module))
    return module


def main(ref):
    def fail_on_error(message):
        raise AssertionError(message)

    # ベースの計算だけを呼び出し、Streamlit の描画やキャッシュを介さない。
    legacy_streamlit = SimpleNamespace(cache_data=lambda function: function, error=fail_on_error)
    with patch.dict(sys.modules, {"streamlit": legacy_streamlit}):
        base_backtester = load_base_module(ref, "backtester")
        base_swing = load_base_module(ref, "swing")

    raw = synthetic_ohlcv()
    for length in (3, 14):
        pd.testing.assert_series_equal(atr_series(raw, length), base_swing.atr_series(raw, length),
                                       check_exact=True)
    print("ATR (length=3, 14) 完全一致")

    differences = 0
    for ticker_class in ("plain", "long_lev", "inverse_lev"):
        params = {**SIGNAL_PARAMS, "ticker_class": ticker_class}
        for strategy in (*SWING_STRATEGIES, "レジーム切替"):
            old = base_backtester.calculate_indicators_and_signals(None, raw, params, strategy)
            new = run_signals(raw, params, strategy)
            common = old.index.intersection(new.index)
            assert len(common) > 0
            matches = new.loc[common, "composite_signal"].eq(old.loc[common, "composite_signal"])
            print(f"{ticker_class:11s} {strategy}  {matches.sum():3d}/{len(common):3d}"
                  f" ({matches.mean():.2%})  開始日 {old.index[0].date()} → {new.index[0].date()}")
            if strategy in SWING_STRATEGIES:
                differences += int((~matches).sum())
                for date in matches.index[~matches]:
                    print(f"  {date.date()}  {old.at[date, 'composite_signal']}"
                          f" → {new.at[date, 'composite_signal']}")

    if differences:
        raise SystemExit(f"単独戦略の共通日付で {differences} 件の差分")


if __name__ == "__main__":
    main(sys.argv[1])
