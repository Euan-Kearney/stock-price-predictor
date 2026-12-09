import argparse
import sys
from pathlib import Path
import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from info import DataInput
from sklearn.preprocessing import MinMaxScaler

HOLDOUT_DAYS = 126  # ~6 months of trading days that no choice ever sees, to score the whole recipe
SEEDS = (42, 1, 2)  # one seed's result is too noisy to trust, see docs/grid_test_1.md
MAX_EPOCHS = 100  # only 5 of 360 grid test runs reached this cap, see docs/grid_test_1.md

def plot_predictions(data_input: DataInput, prediction):
    """
    Plots projected stock closing prices
    Args:
        data_input (DataInput): An instance of DataInput containing the data and lookback period.
        prediction: the numpy array of the projected stock prices, based on the model output
    """

    data_numpy = data_input.close.to_numpy()
    lookback = data_numpy[data_numpy.size - data_input.lookback_period:]
    projection = np.append(lookback, prediction.reshape(-1))
    x_values = np.arange(len(projection))

    plt.plot(
        x_values[: data_input.lookback_period],
        projection[: data_input.lookback_period],
        color="royalblue",
    )
    plt.plot(
        x_values[data_input.lookback_period - 1:],
        projection[data_input.lookback_period - 1:],
        color="crimson",
    )
    plt.title("Stock projection")
    plt.xlabel("Days")
    plt.ylabel("Price (USD)")
    graphs_dir = Path(__file__).resolve().parent.parent / "graphs"
    graphs_dir.mkdir(exist_ok=True)
    plt.savefig(graphs_dir / f"{data_input.data.ticker} Projection.png")
    plt.show()


class StockPredictionModel(nn.Module):
    def __init__(self, input_size, prediction_period, hidden_size=32, num_layers=2, dropout=0.25):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.fc = nn.Linear(self.hidden_size * 2, prediction_period)

    def forward(self, x):

        # initialise long and short term memory to 0
        h0 = torch.zeros(self.num_layers * 2, x.size(0),
                         self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers * 2, x.size(0),
                         self.hidden_size).to(x.device)

        # forward pass
        out, (hn, cn) = self.lstm(x, (h0, c0))

        # takes final index of the timestep
        out = self.fc(out[:, -1, :])
        return out


def get_data(ticker_symbol: str) -> yf.Ticker:
    """
    Retrieves the data for a Wall Street stock ticker
    Args:
        ticker_symbol (str): The Wall Street ticker symbol.
    Returns:
        yf.Ticker: The ticker data.
    """
    ticker_symbol = ticker_symbol.strip().upper()
    data = yf.Ticker(ticker_symbol)

    # Check if the ticker symbol is valid
    if data.info.get("regularMarketPrice") is None:
        sys.exit(f"Ticker symbol '{ticker_symbol}' is not available.")
    print(f"Data for {ticker_symbol} retrieved successfully.")
    return data


def prepare_data(
    data_input: DataInput,
    scaler_X: MinMaxScaler,
    fit_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepares the data for training the neural network.
    Args:
        data_input (DataInput): An instance of DataInput containing the data and lookback period.
        scaler_X (MinMaxScaler): Scaler for the input features.
        fit_rows (int | None): Fit the scaler on only the first fit_rows rows; all rows if None.
    Returns:
        tuple: The input windows (X), output labels (Y) and the most recent input window, as numpy arrays.
        Each label row is the cumulative log return, in %, from the window's last close to each predicted day.
    """

    data = data_input.get_data()
    lookback = data_input.lookback_period
    prediction = data_input.prediction_period
    window_count = len(data) - lookback - prediction + 1
    if window_count < 10:
        sys.exit("Not enough price history for this prediction period.")

    # Raw Close would tie the model to past price levels, so it only builds the targets
    features = data.drop(columns="Close")
    scaled_input = scaler_X.fit(features.iloc[:fit_rows]).transform(features)
    log_close = np.log(data["Close"].to_numpy())

    # Create input and output arrays for the neural network
    X = np.array([scaled_input[i: i + lookback] for i in range(window_count)])
    Y = np.array(
        [
            100 * (log_close[i + lookback: i + lookback + prediction] - log_close[i + lookback - 1])
            for i in range(window_count)
        ]
    )
    final_window = scaled_input[-lookback:]
    return X, Y, final_window


def train_model(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    X_test: torch.Tensor | None = None,
    y_test: torch.Tensor | None = None,
    lr: float = 0.01,
    seed: int = 42,
    loss_fn: nn.Module = nn.MSELoss(),
    **model_kwargs,
) -> tuple[StockPredictionModel, list[float]]:
    """
    Trains a fresh model with full-batch Adam, testing it after every epoch if test data is given.
    Args:
        X_train, y_train (torch.Tensor): Training input windows and output labels.
        epochs (int): Number of training epochs.
        X_test, y_test (torch.Tensor | None): Test input windows and output labels, or None to skip testing.
        lr (float): Adam learning rate.
        seed (int): Seed for the model's initial weights.
        loss_fn (nn.Module): Training loss. Test loss is always MSE, so scores stay comparable.
        model_kwargs: hidden_size, num_layers and dropout for StockPredictionModel.
    Returns:
        tuple: The trained model and its test MSE after each epoch (empty without test data).
    """
    torch.manual_seed(seed)
    model = StockPredictionModel(X_train.shape[2], y_train.shape[1], **model_kwargs)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    torch.manual_seed(22)
    test_losses = []
    for _ in range(epochs):
        model.train()
        loss = loss_fn(model(X_train), y_train)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if X_test is not None:
            # eval() turns dropout off for testing; train() above turns it back on
            model.eval()
            with torch.inference_mode():
                test_losses.append(nn.functional.mse_loss(model(X_test), y_test).item())
    return model, test_losses


def walk_forward(
    data_input: DataInput,
    window_count: int,
    epochs: int,
    folds: int = 4,
    seeds: tuple[int, ...] = SEEDS,
    **train_kwargs,
) -> tuple[int, list[float]]:
    """
    Walk-forward validation: each fold trains a fresh model on all windows before a point in time
    and tests it on the next 10% of windows, against a naive last-close guess.
    These folds also choose the epoch count, so their scores are optimistic; holdout_test gives the honest one.
    Args:
        data_input (DataInput): An instance of DataInput containing the data and lookback period.
        window_count (int): Number of windows to use, from the start of the windows prepare_data makes.
        epochs (int): Maximum epochs to train each fold for.
        folds (int): Number of walk-forward folds.
        seeds (tuple[int, ...]): Each fold trains one model per seed and averages their test losses.
        train_kwargs: Hyperparameters passed on to train_model.
    Returns:
        tuple: The epoch count that did best across the folds, to train the final model for,
        and each fold's model RMSE at that epoch, in % relative to the naive guess.
    """
    lookback, prediction = data_input.lookback_period, data_input.prediction_period
    test_size = window_count // 10
    results = []
    for k in range(folds):
        train_end = window_count - (folds - k) * test_size
        # Neighbouring windows share prediction - 1 target days, so skip the test windows whose targets were training targets
        test_start = train_end + prediction - 1
        test_end = train_end + test_size
        if test_start >= test_end:
            sys.exit("Not enough price history to test this prediction period.")

        # Rescale with a scaler fit only on the rows this fold's training windows cover, so test data doesn't leak in
        X_numpy, y_numpy, _ = prepare_data(
            data_input, MinMaxScaler(), train_end + lookback + prediction - 1
        )
        X = torch.from_numpy(X_numpy).float()
        y = torch.from_numpy(y_numpy).float()
        X_test, y_test = X[test_start:test_end], y[test_start:test_end]

        print(f"Fold {k + 1}/{folds}: training on {train_end} windows, testing on {len(X_test)}")
        test_losses = np.mean(
            [train_model(X[:train_end], y[:train_end], epochs, X_test, y_test, seed=seed, **train_kwargs)[1] for seed in seeds],
            axis=0,
        )

        # Naive forecast: every future day equals the window's last close, which is a 0% return
        naive_loss = (y_test ** 2).mean().item()
        results.append((np.array(test_losses), naive_loss))

    # Pick one epoch count for all folds by the mean model/naive loss ratio, so calm and volatile folds weigh equally
    mean_ratio = np.mean([losses / naive for losses, naive in results], axis=0)
    best_epoch = int(mean_ratio.argmin()) + 1

    # Targets are % log returns, so RMSE reads as a typical error in % of the share price
    rmse_changes = []
    for k, (losses, naive_loss) in enumerate(results):
        model_rmse = np.sqrt(losses[best_epoch - 1])
        naive_rmse = np.sqrt(naive_loss)
        rmse_changes.append((model_rmse / naive_rmse - 1) * 100)
        print(
            f"Fold {k + 1}: RMSE {model_rmse:.2f}% vs naive {naive_rmse:.2f}% ({rmse_changes[-1]:+.1f}% relative)"
        )
    wins = sum(change < 0 for change in rmse_changes)
    print(
        f"At epoch {best_epoch}, the test model beats the naive last-close guess in {wins} of {folds} folds "
        f"(average RMSE {np.mean(rmse_changes):+.1f}% relative to naive; optimistic, as these folds chose the epoch)"
    )
    return best_epoch, rmse_changes


def ensemble_predict(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    X_new: torch.Tensor,
    seeds: tuple[int, ...] = SEEDS,
    **train_kwargs,
) -> torch.Tensor:
    """
    Trains one model per seed and predicts X_new with each.
    Returns:
        torch.Tensor: Each seed's predictions, shaped (seeds, windows, prediction days).
    """
    predictions = []
    for seed in seeds:
        model, _ = train_model(X_train, y_train, epochs, seed=seed, **train_kwargs)
        model.eval()
        with torch.inference_mode():
            predictions.append(model(X_new))
    return torch.stack(predictions)


def holdout_test(
    data_input: DataInput,
    epochs: int = MAX_EPOCHS,
    folds: int = 4,
    holdout_days: int = HOLDOUT_DAYS,
    seeds: tuple[int, ...] = SEEDS,
    **train_kwargs,
) -> tuple[int, list[float], torch.Tensor, torch.Tensor]:
    """
    Scores the whole training recipe on the last holdout_days rows, which no choice ever sees:
    walk-forward picks the epoch count on the rows before them, one model per seed trains on all
    those rows, and the seeds' averaged predictions are compared with the naive last-close guess.
    Args:
        data_input (DataInput): An instance of DataInput containing the data and lookback period.
        epochs (int): Maximum epochs for walk-forward to choose from.
        folds (int): Number of walk-forward folds.
        holdout_days (int): Number of most recent rows to hold out.
        seeds (tuple[int, ...]): Seeds to train and average.
        train_kwargs: Hyperparameters passed on to train_model.
    Returns:
        tuple: The epoch count, each walk-forward fold's RMSE in % relative to naive,
        each seed's holdout predictions (seeds, windows, prediction days) and the holdout targets.
    """
    lookback, prediction = data_input.lookback_period, data_input.prediction_period
    if holdout_days < prediction:
        sys.exit("The holdout must be at least as long as the prediction period.")
    tune_rows = len(data_input.get_data()) - holdout_days
    train_windows = tune_rows - lookback - prediction + 1
    best_epoch, fold_changes = walk_forward(data_input, train_windows, epochs, folds, seeds, **train_kwargs)

    # Scaler fit on the rows before the holdout; the first test window's targets start on the first holdout row
    X_numpy, y_numpy, _ = prepare_data(data_input, MinMaxScaler(), tune_rows)
    X, y = torch.from_numpy(X_numpy).float(), torch.from_numpy(y_numpy).float()
    X_test, y_test = X[tune_rows - lookback:], y[tune_rows - lookback:]
    predictions = ensemble_predict(X[:train_windows], y[:train_windows], best_epoch, X_test, seeds, **train_kwargs)

    naive_rmse = y_test.pow(2).mean().sqrt().item()

    def rmse_change(pred: torch.Tensor) -> float:
        return ((pred - y_test).pow(2).mean().sqrt().item() / naive_rmse - 1) * 100

    model_rmse = (predictions.mean(0) - y_test).pow(2).mean().sqrt().item()
    single = ", ".join(f"{rmse_change(p):+.1f}%" for p in predictions)
    print(
        f"Holdout (last {holdout_days} days, never used to choose anything): RMSE {model_rmse:.2f}% "
        f"vs naive {naive_rmse:.2f}% ({rmse_change(predictions.mean(0)):+.1f}% relative, "
        f"{len(seeds)} seeds averaged; single seeds {single})"
    )
    return best_epoch, fold_changes, predictions, y_test


def run_model(data_input: DataInput, holdout_days: int = HOLDOUT_DAYS, seeds: tuple[int, ...] = SEEDS):
    """
    Scores the training recipe on a holdout, then follows it on all the data to forecast
    Args:
        data_input (DataInput): An instance of DataInput containing the data and lookback period.
        holdout_days (int): Number of most recent rows to score the recipe on.
        seeds (tuple[int, ...]): Seeds to train and average.
    """
    best_epoch, _, _, _ = holdout_test(data_input, holdout_days=holdout_days, seeds=seeds)

    # The same recipe on all the data, so the holdout score describes this forecast
    X_numpy, y_numpy, final_window_numpy = prepare_data(data_input, MinMaxScaler())
    X = torch.from_numpy(X_numpy).float()
    y = torch.from_numpy(y_numpy).float()
    final_window = torch.from_numpy(final_window_numpy).float().unsqueeze(0)
    print(f"Training {len(seeds)} models with all available data for {best_epoch} epochs")
    raw_prediction = ensemble_predict(X, y, best_epoch, final_window, seeds).mean(0)
    # The model predicts % log returns from the last close, so turn them back into prices
    last_close = data_input.get_data()["Close"].iloc[-1]
    prediction = last_close * np.exp(raw_prediction.numpy().reshape(-1, 1) / 100)
    print(f"prediction shape: {prediction.shape}")
    print(f"Predicted values: \n{prediction}")
    plot_predictions(data_input, prediction)


def main():
    parser = argparse.ArgumentParser(
        description="Predict future stock closing prices.")
    parser.add_argument("ticker", help="Wall Street ticker symbol, e.g. AAPL")
    parser.add_argument(
        "days",
        type=int,
        choices=range(1, 31),
        metavar="days",
        help="prediction period in days (1-30)",
    )
    args = parser.parse_args()

    data = get_data(args.ticker)
    input_data = DataInput(data, args.days)
    run_model(input_data)


# runs program
if __name__ == "__main__":
    main()
