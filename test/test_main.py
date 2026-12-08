import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

import main
from conftest import FakeTicker, make_history
from info import DataInput


# --- get_data ---

def test_get_data_returns_ticker_and_normalises_symbol(monkeypatch):
    seen = []

    def fake_ticker(symbol):
        seen.append(symbol)
        return SimpleNamespace(info={"regularMarketPrice": 123.0})

    monkeypatch.setattr(main.yf, "Ticker", fake_ticker)
    result = main.get_data("  aapl ")
    assert seen == ["AAPL"]
    assert result.info["regularMarketPrice"] == 123.0


def test_get_data_exits_on_invalid_ticker(monkeypatch):
    monkeypatch.setattr(main.yf, "Ticker", lambda s: SimpleNamespace(info={}))
    with pytest.raises(SystemExit, match="NOPE"):
        main.get_data("nope")


# --- prepare_data ---

def test_prepare_data_shapes(fake_ticker):
    data_input = DataInput(fake_ticker, 3)
    rows = len(data_input.get_data())
    lookback, prediction = data_input.lookback_period, data_input.prediction_period
    windows = rows - lookback - prediction + 1

    X, Y, final_window = main.prepare_data(data_input, MinMaxScaler(), MinMaxScaler())

    assert X.shape == (windows, lookback, 15)
    assert Y.shape == (windows, prediction)
    assert final_window.shape == (lookback, 15)


def test_prepare_data_windows_line_up_with_scaled_close(fake_ticker):
    data_input = DataInput(fake_ticker, 3)
    scaler_y = MinMaxScaler()
    X, Y, final_window = main.prepare_data(data_input, MinMaxScaler(), scaler_y)

    close = scaler_y.transform(data_input.get_data()[["Close"]]).flatten()
    lookback = data_input.lookback_period
    for i in (0, len(Y) - 1):
        np.testing.assert_allclose(Y[i], close[i + lookback : i + lookback + 3])
    # Window i+1 is window i shifted by one day
    np.testing.assert_allclose(X[1][:-1], X[0][1:])


def test_prepare_data_close_input_scaled_like_targets(fake_ticker):
    # run_model's naive baseline reads the last input Close as a prediction of y, so both must share a scale
    data_input = DataInput(fake_ticker, 3)
    X, Y, _ = main.prepare_data(data_input, MinMaxScaler(), MinMaxScaler(), fit_rows=50)
    close_idx = data_input.get_data().columns.get_loc("Close")
    # last input day of window i+1 is the first target day of window i
    np.testing.assert_allclose(X[1:, -1, close_idx], Y[:-1, 0])


def test_prepare_data_scales_to_unit_range_when_fit_on_all_rows(fake_ticker):
    X, Y, _ = main.prepare_data(DataInput(fake_ticker, 3), MinMaxScaler(), MinMaxScaler())
    assert X.min() >= 0 and X.max() <= 1
    assert Y.min() >= 0 and Y.max() <= 1


def test_prepare_data_fit_rows_only_fits_scaler_on_prefix(fake_ticker):
    data_input = DataInput(fake_ticker, 3)
    scaler_y = MinMaxScaler()
    main.prepare_data(data_input, MinMaxScaler(), scaler_y, fit_rows=50)
    close = data_input.get_data()["Close"]
    assert scaler_y.data_min_[0] == close.iloc[:50].min()
    assert scaler_y.data_max_[0] == close.iloc[:50].max()


def test_prepare_data_exits_when_history_too_short():
    data_input = DataInput(FakeTicker(make_history(rows=50)), 5)  # 36 rows -> 2 windows, needs 10
    with pytest.raises(SystemExit, match="Not enough price history"):
        main.prepare_data(data_input, MinMaxScaler(), MinMaxScaler())


# --- StockPredictionModel ---

@pytest.mark.parametrize("prediction_period", [1, 7])
def test_model_output_shape(prediction_period):
    model = main.StockPredictionModel(input_size=15, prediction_period=prediction_period)
    out = model(torch.rand(4, 12, 15))
    assert out.shape == (4, prediction_period)


def test_model_eval_is_deterministic():
    torch.manual_seed(0)
    model = main.StockPredictionModel(15, 3).eval()
    x = torch.rand(2, 10, 15)
    with torch.inference_mode():
        assert torch.equal(model(x), model(x))


# --- plot_predictions ---

def test_plot_predictions_saves_png(fake_ticker, tmp_path, monkeypatch):
    # plot_predictions saves to <parent of main.py's folder>/graphs
    monkeypatch.setattr(main, "__file__", str(tmp_path / "code" / "main.py"))
    monkeypatch.setattr(main.plt, "show", lambda: None)
    main.plot_predictions(DataInput(fake_ticker, 3), np.array([[1.0], [2.0], [3.0]]))
    main.plt.close("all")
    assert (tmp_path / "graphs" / "FAKE Projection.png").is_file()


# --- run_model ---

def test_run_model_plots_prediction_of_right_length(monkeypatch, capsys):
    captured = {}
    monkeypatch.setattr(
        main, "plot_predictions", lambda d, p: captured.update(prediction=p)
    )
    main.run_model(DataInput(FakeTicker(make_history(rows=40)), 2))  # small for speed
    prediction = captured["prediction"]
    assert prediction.shape == (2, 1)
    assert np.isfinite(prediction).all()
    out = capsys.readouterr().out
    assert "Naive last-close baseline" in out
    assert "the naive last-close guess | RMSE:" in out


def test_run_model_test_set_skips_windows_overlapping_training_targets(monkeypatch):
    batch_sizes = set()
    real_forward = main.StockPredictionModel.forward

    def spy_forward(self, x):
        batch_sizes.add(x.shape[0])
        return real_forward(self, x)

    monkeypatch.setattr(main.StockPredictionModel, "forward", spy_forward)
    monkeypatch.setattr(main, "plot_predictions", lambda d, p: None)
    data_input = DataInput(FakeTicker(make_history(rows=60)), 3)
    windows = len(data_input.get_data()) - data_input.lookback_period - 3 + 1
    train_split = int(windows * 0.8)

    main.run_model(data_input)

    # train, test (gap of prediction_period - 1), all windows, final window
    assert batch_sizes == {train_split, windows - train_split - 2, windows, 1}


def test_run_model_trains_final_model_for_best_test_epoch(monkeypatch, capsys):
    batch_sizes = []
    real_forward = main.StockPredictionModel.forward

    def spy_forward(self, x):
        batch_sizes.append(x.shape[0])
        return real_forward(self, x)

    monkeypatch.setattr(main.StockPredictionModel, "forward", spy_forward)
    monkeypatch.setattr(main, "plot_predictions", lambda d, p: None)
    data_input = DataInput(FakeTicker(make_history(rows=60)), 3)
    windows = len(data_input.get_data()) - data_input.lookback_period - 3 + 1

    main.run_model(data_input)

    best_epoch = int(re.search(r"best at epoch (\d+)", capsys.readouterr().out)[1])
    assert 1 <= best_epoch <= 200
    # the final model is the only one fed every window at once, once per epoch
    assert batch_sizes.count(windows) == best_epoch


def test_run_model_exits_when_gap_leaves_no_test_windows(monkeypatch):
    monkeypatch.setattr(main, "plot_predictions", lambda d, p: None)
    data_input = DataInput(FakeTicker(make_history(rows=60)), 5)  # 12 windows: 9 train, 4-day gap
    with pytest.raises(SystemExit, match="Not enough price history to test"):
        main.run_model(data_input)


# --- main (CLI) ---

def test_main_wires_arguments_through(monkeypatch, fake_ticker):
    calls = {}

    def fake_get_data(ticker):
        calls["ticker"] = ticker
        return fake_ticker

    def fake_run_model(data_input):
        calls["period"] = data_input.prediction_period

    monkeypatch.setattr(sys, "argv", ["main.py", "msft", "4"])
    monkeypatch.setattr(main, "get_data", fake_get_data)
    monkeypatch.setattr(main, "run_model", fake_run_model)
    main.main()
    assert calls == {"ticker": "msft", "period": 4}


@pytest.mark.parametrize("days", ["0", "31", "abc"])
def test_main_rejects_invalid_days(monkeypatch, days):
    monkeypatch.setattr(sys, "argv", ["main.py", "AAPL", days])
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 2  # argparse usage error
