import numpy as np
import pandas as pd
import pytest

from conftest import FakeTicker, make_history
from info import DataInput, get_lookback_period


@pytest.mark.parametrize("period, expected", [(1, 6), (5, 30), (30, 180)])
def test_lookback_is_six_times_prediction_period(period, expected):
    assert get_lookback_period(period) == expected


def test_lookback_custom_multiplier():
    assert get_lookback_period(4, multiplier=2) == 8


def test_data_input_sets_periods(fake_ticker):
    data_input = DataInput(fake_ticker, 5)
    assert data_input.prediction_period == 5
    assert data_input.lookback_period == 30


def test_get_data_has_all_features_and_no_missing_values(fake_ticker):
    df = DataInput(fake_ticker, 5).get_data()
    assert list(df.columns) == [
        "Close", "Open/Close", "High/Close", "Low/Close", "Volume", "Daily Returns",
        "Volume Change", "SMA 5/Close", "SMA 10/Close", "EMA 10/Close",
        "Rolling Std 10/Close",
    ]
    assert np.isfinite(df.to_numpy()).all()
    # the 10-day rolling features need 10 closes, so the first 9 rows are dropped
    assert len(df) == len(fake_ticker.history("5y")) - 9
    assert list(df.index) == list(range(len(df)))


def test_get_data_price_features_are_relative_to_close(fake_ticker):
    df = DataInput(fake_ticker, 5).get_data()
    history = fake_ticker.history("5y")
    source = history.iloc[9:]  # the rows get_data keeps
    np.testing.assert_allclose(df["Close"], source["Close"])
    for column in ("Open", "High", "Low"):
        np.testing.assert_allclose(df[f"{column}/Close"], source[column] / source["Close"])
    sma_5 = history["Close"].rolling(5).mean().iloc[9:]
    np.testing.assert_allclose(df["SMA 5/Close"], sma_5 / source["Close"])


def test_get_data_features_ignore_share_price_level():
    # the same price path at 10x the price should give identical features, apart from Close itself
    history = make_history()
    scaled = history.copy()
    scaled[["Open", "Close", "High", "Low"]] *= 10
    df = DataInput(FakeTicker(history), 5).get_data().drop(columns="Close")
    df_scaled = DataInput(FakeTicker(scaled), 5).get_data().drop(columns="Close")
    pd.testing.assert_frame_equal(df, df_scaled)


def test_get_data_drops_rows_with_infinite_volume_change():
    history = make_history()
    history.iloc[50, history.columns.get_loc("Volume")] = 0  # next row's pct_change is inf
    df = DataInput(FakeTicker(history), 5).get_data()
    assert np.isfinite(df.to_numpy()).all()
    assert len(df) == len(history) - 9 - 1
