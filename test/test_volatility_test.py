import numpy as np
from sklearn.preprocessing import MinMaxScaler

from conftest import FakeTicker, make_history
from info import DataInput
from volatility_test import prepare_volatility_data, volatility_frame


def history(rows=200):
    data = make_history(rows)
    data["Log VIX"] = 3.0
    data["Days To Earnings"] = np.arange(rows)[::-1] % 60
    return data


def test_target_is_the_volatility_of_the_next_period_days():
    frame = volatility_frame(history(), 5)
    # last is the same measure over the past 5 days, so day t's target is day t + 5's last
    np.testing.assert_allclose(frame["target"].iloc[20:-5], frame["last"].iloc[25:])
    assert frame["target"].iloc[-5:].isna().all()


def test_flat_prices_around_a_gap_give_the_gaps_volatility():
    data = history()
    data[["Open", "High", "Low", "Close"]] = 100.0
    data.loc[data.index[50]:, ["Open", "High", "Low", "Close"]] = 110.0
    # the only move is one overnight gap, so over the 5 days that hold it the volatility is |log gap| / sqrt(5)
    np.testing.assert_allclose(volatility_frame(data, 5)["target"].iloc[49], 100 * np.log(np.log(1.1) / np.sqrt(5)))


def test_inputs_use_no_future_data():
    data, changed = history(), history()
    changed.iloc[101:, :5] *= 3
    inputs = ["vol_1", "vol_5", "vol_22", "last", "ewma", "vix", "earnings"]
    np.testing.assert_array_equal(volatility_frame(data, 5)[inputs].iloc[:101], volatility_frame(changed, 5)[inputs].iloc[:101])


def test_earnings_flag_covers_exactly_the_predicted_days():
    data = history()
    flag = volatility_frame(data, 5)["earnings"]
    assert ((flag == 1) == data["Days To Earnings"].isin([1, 2, 3, 4, 5])).all()


def test_each_window_gets_the_target_of_its_last_day():
    data_input = DataInput(FakeTicker(make_history()), 5)
    rows = len(data_input.get_data())
    data_input.targets = np.arange(rows)
    X, Y, _ = prepare_volatility_data(data_input, MinMaxScaler())
    assert Y.shape == (len(X), 1)
    assert Y[0, 0] == data_input.lookback_period - 1
    assert Y[-1, 0] == rows - 5 - 1  # the last day with 5 days after it
