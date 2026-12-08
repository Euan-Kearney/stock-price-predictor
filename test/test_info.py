import numpy as np
import pandas as pd
import pytest

from conftest import FakeTicker, make_history
from info import DataInput, calculate_rsi, get_lookback_period


@pytest.mark.parametrize("period, expected", [(1, 6), (5, 30), (30, 180)])
def test_lookback_is_six_times_prediction_period(period, expected):
    assert get_lookback_period(period) == expected


def test_lookback_custom_multiplier():
    assert get_lookback_period(4, multiplier=2) == 8


def test_rsi_is_nan_until_period_is_filled():
    rsi = calculate_rsi(pd.Series(np.arange(30, dtype=float)), period=14)
    assert rsi.iloc[:14].isna().all()
    assert rsi.iloc[14:].notna().all()


def test_rsi_rising_prices_near_100():
    rsi = calculate_rsi(pd.Series(np.arange(1, 50, dtype=float)))
    assert rsi.iloc[-1] == pytest.approx(100, abs=1e-3)


def test_rsi_falling_prices_near_0():
    rsi = calculate_rsi(pd.Series(np.arange(50, 1, -1, dtype=float)))
    assert rsi.iloc[-1] == pytest.approx(0, abs=1e-3)


def test_rsi_stays_within_bounds():
    rsi = calculate_rsi(make_history(300)["Close"]).dropna()
    assert ((rsi >= 0) & (rsi <= 100)).all()


def test_data_input_sets_periods(fake_ticker):
    data_input = DataInput(fake_ticker, 5)
    assert data_input.prediction_period == 5
    assert data_input.lookback_period == 30


def test_get_data_has_all_features_and_no_missing_values(fake_ticker):
    df = DataInput(fake_ticker, 5).get_data()
    assert list(df.columns) == [
        "Open", "Close", "High", "Low", "Volume", "Daily Returns", "Price Change",
        "High-Low Diff", "Close/Open Ratio", "Volume Change", "SMA 5", "SMA 10",
        "EMA 10", "Rolling Std 10", "RSI",
    ]
    assert np.isfinite(df.to_numpy()).all()
    # RSI needs 14 diffs, so the first 14 rows are dropped
    assert len(df) == len(fake_ticker.history("5y")) - 14
    assert list(df.index) == list(range(len(df)))


def test_get_data_derived_features_match_source(fake_ticker):
    df = DataInput(fake_ticker, 5).get_data()
    np.testing.assert_allclose(df["Price Change"], df["Close"] - df["Open"])
    np.testing.assert_allclose(df["High-Low Diff"], df["High"] - df["Low"])
    np.testing.assert_allclose(df["Close/Open Ratio"], df["Close"] / df["Open"])


def test_get_data_drops_rows_with_infinite_volume_change():
    history = make_history()
    history.iloc[50, history.columns.get_loc("Volume")] = 0  # next row's pct_change is inf
    df = DataInput(FakeTicker(history), 5).get_data()
    assert np.isfinite(df.to_numpy()).all()
    assert len(df) == len(history) - 14 - 1
