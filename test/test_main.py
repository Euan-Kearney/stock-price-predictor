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

    X, Y, final_window = main.prepare_data(data_input, MinMaxScaler())

    features = len(data_input.get_data().columns) - 1  # every column but Close
    assert X.shape == (windows, lookback, features)
    assert Y.shape == (windows, prediction)
    assert final_window.shape == (lookback, features)


def test_prepare_data_targets_are_cumulative_log_returns_from_last_close(fake_ticker):
    data_input = DataInput(fake_ticker, 3)
    X, Y, final_window = main.prepare_data(data_input, MinMaxScaler())

    close = data_input.get_data()["Close"].to_numpy()
    lookback = data_input.lookback_period
    for i in (0, len(Y) - 1):
        last_close = close[i + lookback - 1]
        expected = 100 * np.log(close[i + lookback : i + lookback + 3] / last_close)
        np.testing.assert_allclose(Y[i], expected)
    # Window i+1 is window i shifted by one day
    np.testing.assert_allclose(X[1][:-1], X[0][1:])


def test_prepare_data_scales_inputs_to_unit_range_when_fit_on_all_rows(fake_ticker):
    X, _, _ = main.prepare_data(DataInput(fake_ticker, 3), MinMaxScaler())
    assert X.min() >= 0 and X.max() <= 1


def test_prepare_data_fit_rows_only_fits_scaler_on_prefix(fake_ticker):
    data_input = DataInput(fake_ticker, 3)
    scaler_X = MinMaxScaler()
    main.prepare_data(data_input, scaler_X, fit_rows=50)
    features = data_input.get_data().drop(columns="Close")
    np.testing.assert_array_equal(scaler_X.data_min_, features.iloc[:50].min())
    np.testing.assert_array_equal(scaler_X.data_max_, features.iloc[:50].max())


def test_prepare_data_exits_when_history_too_short():
    data_input = DataInput(FakeTicker(make_history(rows=50)), 5)  # 41 rows -> 7 windows, needs 10
    with pytest.raises(SystemExit, match="Not enough price history"):
        main.prepare_data(data_input, MinMaxScaler())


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
    data_input = DataInput(FakeTicker(make_history(rows=60)), 2)  # small for speed
    main.run_model(data_input, holdout_days=5)
    prediction = captured["prediction"]
    assert prediction.shape == (2, 1)
    assert np.isfinite(prediction).all()
    # predicted returns are turned back into prices near the last close, not left as raw model output
    last_close = data_input.get_data()["Close"].iloc[-1]
    np.testing.assert_allclose(prediction, last_close, rtol=0.2)
    out = capsys.readouterr().out
    assert re.search(r"Fold 4: RMSE [\d.]+% vs naive [\d.]+%", out)
    assert re.search(r"beats the naive last-close guess in \d of 4 folds", out)
    assert re.search(r"Holdout \(last 5 days, never used to choose anything\): RMSE [\d.]+% vs naive", out)


def test_run_model_walk_forward_holdout_and_final_batches(monkeypatch, capsys):
    batch_sizes, seeds = [], []
    real_forward, real_train = main.StockPredictionModel.forward, main.train_model

    def spy_forward(self, x):
        batch_sizes.append(x.shape[0])
        return real_forward(self, x)

    def spy_train(*args, seed, **kwargs):
        seeds.append(seed)
        return real_train(*args, seed=seed, **kwargs)

    monkeypatch.setattr(main.StockPredictionModel, "forward", spy_forward)
    monkeypatch.setattr(main, "train_model", spy_train)
    monkeypatch.setattr(main, "plot_predictions", lambda d, p: None)
    data_input = DataInput(FakeTicker(make_history(rows=100)), 3)  # 86 rows, 18-day lookback
    holdout = 10
    windows = len(data_input.get_data()) - data_input.lookback_period - 3 + 1
    # walk-forward and the holdout models only use windows whose targets end before the holdout
    train_windows = windows - holdout
    test_size = train_windows // 10

    main.run_model(data_input, holdout_days=holdout)

    # each fold trains on everything before its 10% test block, the last block ending at the last pre-holdout window
    train_ends = {train_windows - (4 - k) * test_size for k in range(4)}
    # test blocks skip prediction_period - 1 windows whose targets overlap training targets
    fold_test_windows = test_size - 2
    holdout_windows = holdout - 3 + 1
    assert set(batch_sizes) == train_ends | {fold_test_windows, train_windows, holdout_windows, windows, 1}

    # every model is trained once per seed: 4 folds, the holdout model and the final model
    assert sorted(seeds) == sorted(main.SEEDS * 6)
    # holdout and final models are fed all their windows at once, once per epoch, per seed
    best_epoch = int(re.search(r"At epoch (\d+)", capsys.readouterr().out)[1])
    assert 1 <= best_epoch <= main.MAX_EPOCHS
    assert batch_sizes.count(train_windows) == best_epoch * len(main.SEEDS)
    assert batch_sizes.count(windows) == best_epoch * len(main.SEEDS)


def test_holdout_test_targets_all_fall_in_the_holdout(monkeypatch):
    train_sizes = []
    real_ensemble = main.ensemble_predict

    def spy_ensemble(X_train, *args, **kwargs):
        train_sizes.append(len(X_train))
        return real_ensemble(X_train, *args, **kwargs)

    monkeypatch.setattr(main, "ensemble_predict", spy_ensemble)
    data_input = DataInput(FakeTicker(make_history(rows=100)), 3)
    close = data_input.get_data()["Close"].to_numpy()
    first_holdout_row = len(close) - 10

    _, _, predictions, y_test = main.holdout_test(data_input, epochs=2, holdout_days=10, seeds=(42, 1))

    assert predictions.shape == (2, 8, 3)  # seeds x holdout windows x days
    # the first holdout window predicts the first 3 holdout days from the last close before them
    expected_first = 100 * np.log(close[first_holdout_row:first_holdout_row + 3] / close[first_holdout_row - 1])
    np.testing.assert_allclose(y_test[0].numpy(), expected_first, rtol=1e-5)
    expected_last = 100 * np.log(close[-3:] / close[-4])
    np.testing.assert_allclose(y_test[-1].numpy(), expected_last, rtol=1e-5)
    # the last training window's targets end on the row before the holdout
    lookback = data_input.lookback_period
    assert train_sizes == [first_holdout_row - lookback - 3 + 1]


def test_holdout_test_exits_when_holdout_shorter_than_prediction_period():
    data_input = DataInput(FakeTicker(make_history(rows=100)), 5)
    with pytest.raises(SystemExit, match="at least as long as the prediction period"):
        main.holdout_test(data_input, holdout_days=4)


def test_ensemble_predict_gives_one_reproducible_prediction_per_seed():
    X, y = torch.rand(8, 5, 11), torch.rand(8, 2)
    predictions = main.ensemble_predict(X, y, 3, X[:4], seeds=(1, 2, 1))
    assert predictions.shape == (3, 4, 2)
    assert torch.equal(predictions[0], predictions[2])  # same seed, same model
    assert not torch.equal(predictions[0], predictions[1])


def test_run_model_forecast_averages_the_seeds(monkeypatch):
    captured, outputs = {}, []
    real_ensemble = main.ensemble_predict

    def spy_ensemble(*args, **kwargs):
        outputs.append(real_ensemble(*args, **kwargs))
        return outputs[-1]

    monkeypatch.setattr(main, "ensemble_predict", spy_ensemble)
    monkeypatch.setattr(main, "plot_predictions", lambda d, p: captured.update(prediction=p))
    data_input = DataInput(FakeTicker(make_history(rows=60)), 2)
    main.run_model(data_input, holdout_days=5)

    final = outputs[-1]  # the last ensemble is the forecast from all data
    assert final.shape == (len(main.SEEDS), 1, 2)
    last_close = data_input.get_data()["Close"].iloc[-1]
    expected = last_close * np.exp(final.mean(0).numpy().reshape(-1, 1) / 100)
    np.testing.assert_allclose(captured["prediction"], expected, rtol=1e-6)


def test_train_model_tests_every_epoch_only_with_test_data():
    X, y = torch.rand(8, 5, 15), torch.rand(8, 2)
    _, test_losses = main.train_model(X, y, 3, X, y)
    assert len(test_losses) == 3
    assert main.train_model(X, y, 3)[1] == []


def test_run_model_exits_when_gap_leaves_no_test_windows(monkeypatch):
    monkeypatch.setattr(main, "plot_predictions", lambda d, p: None)
    data_input = DataInput(FakeTicker(make_history(rows=60)), 5)  # 7 pre-holdout windows: no room for a test block
    with pytest.raises(SystemExit, match="Not enough price history to test"):
        main.run_model(data_input, holdout_days=5)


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
