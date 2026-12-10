import numpy as np
import pandas as pd
import pytest

from conftest import FakeTicker, make_history
from info import (
    DataInput, analyst_features, earnings_features, earnings_reaction_days, get_lookback_period,
    market_features, rates_features, volatility_features,
)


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


def test_earnings_reaction_day_is_same_day_before_close_and_next_day_after():
    dates = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"], tz="America/New_York")  # Fri, Mon, Tue
    reports = pd.DatetimeIndex(
        ["2024-01-05 16:00", "2024-01-09 08:00", "2024-01-09 16:30"], tz="America/New_York"
    )
    # Friday after close -> Monday; Tuesday before open -> Tuesday; Tuesday after close -> past the data, left out
    assert list(earnings_reaction_days(reports, dates)) == list(dates[[1, 2]])


NY = "America/New_York"


def series(values, start="2024-01-01", tz=NY):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values), tz=tz), dtype=float)


def test_extra_features_are_forward_filled_never_back_filled():
    history = make_history(rows=40)
    extra = pd.DataFrame({"X": np.arange(40.0)}, index=history.index).drop(history.index[[0, 20]])
    df = DataInput(FakeTicker(history), 5, extra_features=extra).get_data()
    # row 0 has no earlier value and is dropped with the rolling rows anyway; row 20 takes row 19's value
    source = history.index[9:]
    assert df["X"].tolist() == [19.0 if d == history.index[20] else float(history.index.get_loc(d)) for d in source]


def test_market_residual_is_zero_when_the_stock_is_twice_the_market():
    rng = np.random.default_rng(0)
    market_returns = rng.normal(0, 0.01, 100)
    market = series(100 * np.cumprod(1 + market_returns))
    stock = series(50 * np.cumprod(1 + 2 * market_returns))
    features = market_features(stock, market, beta_days=20)
    np.testing.assert_allclose(features["Market Return"].iloc[1:], market_returns[1:])
    np.testing.assert_allclose(features["Residual Return"].iloc[25:], 0, atol=1e-12)


def _no_lookahead(make, inputs, cutoff=60, skip=()):
    """Features up to cutoff must not change when every input after cutoff does."""
    before = make(*inputs)
    changed = [s.copy() for s in inputs]
    for s in changed:
        s.iloc[cutoff + 1:] *= 1.7
    after = make(*changed)
    pd.testing.assert_frame_equal(before.iloc[:cutoff + 1].drop(columns=list(skip)), after.iloc[:cutoff + 1].drop(columns=list(skip)))


def test_market_volatility_and_rates_features_use_no_future_data():
    rng = np.random.default_rng(1)
    s = [series(100 + np.cumsum(rng.normal(0, 1, 120))) for _ in range(4)]
    _no_lookahead(lambda a, b: market_features(a, b, beta_days=20), s[:2])
    _no_lookahead(lambda a, b: volatility_features(a, b, s[0].index), s[:2])
    _no_lookahead(lambda a, b, c, d: rates_features(a, b, c, d, s[0].index), s)


def test_earnings_features_count_trading_days_and_reveal_surprise_on_reaction_day():
    dates = pd.bdate_range("2024-01-01", periods=40, tz=NY)
    earnings = pd.DataFrame(
        {"Surprise(%)": [5.0, np.nan]},
        index=pd.DatetimeIndex([dates[9] + pd.Timedelta(hours=16), dates[-1] + pd.Timedelta(days=7, hours=16)]),
    )  # one report after the close on day 9, one scheduled a week past the data
    f = earnings_features(earnings, dates, cap=30)
    assert f["Days To Earnings"].iloc[0] == 10 and f["Days To Earnings"].iloc[10] == 0
    assert f["Days Since Earnings"].iloc[10] == 0 and f["Days Since Earnings"].iloc[15] == 5
    assert f["Days To Earnings"].iloc[-1] == 6  # the scheduled report still counts down past the data
    assert f["Earnings Surprise"].iloc[:10].isna().all() and (f["Earnings Surprise"].iloc[10:] == 5.0).all()


def test_analyst_features_count_from_the_next_trading_day():
    dates = pd.bdate_range("2024-01-01", periods=30, tz=NY)
    grades = pd.DataFrame(
        {"Action": ["up", "main", "main"], "priceTargetAction": ["Raises", "Raises", "Lowers"]},
        index=pd.DatetimeIndex([dates[5].tz_localize(None) + pd.Timedelta(hours=14)] * 3, name="GradeDate"),
    )
    f = analyst_features(grades, dates, days=20)
    assert (f.iloc[:6] == 0).all().all()  # nothing until the day after the event
    assert f["Net Upgrades 20d"].iloc[6] == 1 and f["Net Target Revisions 20d"].iloc[6] == pytest.approx(1 / 3)
    assert (f.iloc[26:] == 0).all().all()  # out of the 20-day window again
