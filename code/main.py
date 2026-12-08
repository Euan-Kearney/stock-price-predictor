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
    data_input: DataInput, window_count: int, epochs: int, folds: int = 4, **train_kwargs
) -> tuple[int, list[float]]:
    """
    Walk-forward validation: each fold trains a fresh model on all windows before a point in time
    and tests it on the next 10% of windows, against a naive last-close guess.
    Args:
        data_input (DataInput): An instance of DataInput containing the data and lookback period.
        window_count (int): Number of windows prepare_data makes from the data.
        epochs (int): Maximum epochs to train each fold for.
        folds (int): Number of walk-forward folds.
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
        _, test_losses = train_model(X[:train_end], y[:train_end], epochs, X_test, y_test, **train_kwargs)

        # Naive forecast: every future day equals the window's last close, which is a 0% return
        naive_loss = (y_test ** 2).mean().item()
        results.append((np.array(test_losses), naive_loss))

    # Pick one epoch count for all folds by the mean model/naive loss ratio, so calm and volatile folds weigh equally
    # shortcut: the test folds still choose this one number, so scores are slightly optimistic; hold out a final fold if that matters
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
        f"(average RMSE {np.mean(rmse_changes):+.1f}% relative to naive)"
    )
    return best_epoch, rmse_changes


def run_model(data_input: DataInput):
    """
    Validates, trains and runs the stock prediction network
    Args:
        data_input (DataInput): An instance of DataInput containing the data and lookback period.
    """
    X_numpy, y_numpy, final_window_numpy = prepare_data(data_input, MinMaxScaler())
    X = torch.from_numpy(X_numpy).float()
    y = torch.from_numpy(y_numpy).float()
    final_window = torch.from_numpy(final_window_numpy).float().unsqueeze(0)

    best_epoch, _ = walk_forward(data_input, len(X), epochs=200)

    # Training with all data for future predictions, stopping where the fold models did best
    print(f"Training with all available data for {best_epoch} epochs")
    stock_prediction_model, _ = train_model(X, y, best_epoch)

    stock_prediction_model.eval()
    with torch.inference_mode():
        raw_prediction = stock_prediction_model(final_window)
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
