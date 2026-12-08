import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

# The code uses flat imports (`from info import DataInput`), so put code/ on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
matplotlib.use("Agg")  # no GUI windows during tests


class FakeTicker:
    """Stands in for yf.Ticker so tests never hit the network."""

    def __init__(self, history: pd.DataFrame, ticker: str = "FAKE"):
        self._history = history
        self.ticker = ticker

    def history(self, period: str) -> pd.DataFrame:
        return self._history.copy()


def make_history(rows: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, rows))
    open_ = close + rng.normal(0, 0.5, rows)
    return pd.DataFrame(
        {
            "Open": open_,
            "Close": close,
            "High": np.maximum(open_, close) + 1,
            "Low": np.minimum(open_, close) - 1,
            "Volume": rng.integers(1_000, 10_000, rows).astype(float),
        },
        index=pd.date_range("2020-01-01", periods=rows, freq="D"),
    )


@pytest.fixture
def fake_ticker():
    return FakeTicker(make_history())
