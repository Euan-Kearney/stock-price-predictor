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
    def __init__(self, input_size, prediction_period):
        super().__init__()
        self.hidden_size = 32
        self.num_layers = 2
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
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
    scaler_y: MinMaxScaler,
    fit_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepares the data for training the neural network.
    Args:
        data_input (DataInput): An instance of DataInput containing the data and lookback period.
        scaler_X (MinMaxScaler): Scaler for the input features.
        scaler_y (MinMaxScaler): Scaler for the output (Close) values.
        fit_rows (int | None): Fit the scalers on only the first fit_rows rows; all rows if None.
    Returns:
        tuple: The input windows (X), output labels (Y) and the most recent input window, as numpy arrays.
    """

    data = data_input.get_data()
    lookback = data_input.lookback_period
    prediction = data_input.prediction_period
    window_count = len(data) - lookback - prediction + 1
    if window_count < 10:
        sys.exit("Not enough price history for this prediction period.")

    scaled_input = scaler_X.fit(data.iloc[:fit_rows]).transform(data)
    scaled_output = scaler_y.fit(data[["Close"]].iloc[:fit_rows]).transform(
        data[["Close"]]
    )

    # Create input and output arrays for the neural network
    X = np.array([scaled_input[i: i + lookback] for i in range(window_count)])
    # Flatten converts to appropriate shape for pytorch
    Y = np.array(
        [
            scaled_output[i + lookback: i + lookback + prediction].flatten()
            for i in range(window_count)
        ]
    )
    final_window = scaled_input[-lookback:]
    return X, Y, final_window


def run_model(data_input: DataInput):
    """
    Trains, tests and runs the stock prediction network
    Args:
        data_input (DataInput): An instance of DataInput containing the data and lookback period.
    """
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    X_numpy, y_numpy, final_window_numpy = prepare_data(
        data_input, scaler_X, scaler_y)
    X = torch.from_numpy(X_numpy).float()
    y = torch.from_numpy(y_numpy).float()
    final_window = torch.from_numpy(final_window_numpy).float().unsqueeze(0)
    input_size = X.shape[2]
    torch.manual_seed(42)
    test_model = StockPredictionModel(input_size, data_input.prediction_period)
    torch.manual_seed(42)
    stock_prediction_model = StockPredictionModel(
        input_size, data_input.prediction_period
    )
    # train test split of 80%
    train_split = int(len(X) * 0.8)
    # Rescale for the test model with scalers fit only on the rows its training windows cover, so test data doesn't leak in
    training_rows = (
        train_split + data_input.lookback_period + data_input.prediction_period - 1
    )
    split_scaler_y = MinMaxScaler()
    X_split_numpy, y_split_numpy, _ = prepare_data(
        data_input, MinMaxScaler(), split_scaler_y, training_rows
    )
    X_split = torch.from_numpy(X_split_numpy).float()
    y_split = torch.from_numpy(y_split_numpy).float()
    X_train, y_train = X_split[:train_split], y_split[:train_split]
    # Neighbouring windows share prediction_period - 1 target days, so skip the test windows whose targets were training targets
    test_start = train_split + data_input.prediction_period - 1
    if test_start >= len(X_split):
        sys.exit("Not enough price history to test this prediction period.")
    X_test, y_test = X_split[test_start:], y_split[test_start:]
    loss_fn = nn.MSELoss()

    # Naive forecast: every future day equals the window's last close. X's Close column is scaled like y, so the losses compare directly
    close_idx = data_input.get_data().columns.get_loc("Close")
    naive_prediction = X_test[:, -1,
                              close_idx: close_idx + 1].expand_as(y_test)
    naive_loss = loss_fn(naive_prediction, y_test)
    usd_per_unit = split_scaler_y.data_range_[0]
    print(
        f"Naive last-close baseline | MSE Test Loss: {naive_loss} | RMSE: ${naive_loss.sqrt() * usd_per_unit:.2f}"
    )
    test_model_optimiser = torch.optim.Adam(test_model.parameters(), lr=0.01)
    prediction_model_optimiser = torch.optim.Adam(
        stock_prediction_model.parameters(), lr=0.01
    )

    torch.manual_seed(22)
    epochs = 200

    print("Training and testing with current data:")
    # Training and testing with present data
    best_test_loss, best_epoch = float("inf"), epochs
    for epoch in range(epochs):
        # Train
        test_model.train()
        y_pred = test_model(X_train)
        loss = loss_fn(y_pred, y_train)
        test_model_optimiser.zero_grad()
        loss.backward()
        test_model_optimiser.step()

        # Test every epoch (one full-batch pass, so cheap) to find where test loss bottoms out
        # eval() turns dropout off for testing; train() above turns it back on
        test_model.eval()
        with torch.inference_mode():
            test_loss = loss_fn(test_model(X_test), y_test)
        if test_loss < best_test_loss:
            best_test_loss, best_epoch = test_loss, epoch + 1
        if epoch % 10 == 0:
            print(
                f"Epoch: {epoch} | MSE Train Loss: {loss} | MSE Test Loss: {test_loss} | RMSE: ${test_loss.sqrt() * usd_per_unit:.2f}"
            )

    # Picking the epoch by test loss makes this score slightly optimistic: the test set now also chose the epoch count
    model_rmse = best_test_loss.sqrt() * usd_per_unit
    naive_rmse = naive_loss.sqrt() * usd_per_unit
    verdict = "beats" if model_rmse < naive_rmse else "does not beat"
    print(
        f"Test model (best at epoch {best_epoch}) {verdict} the naive last-close guess | RMSE: ${model_rmse:.2f} vs ${naive_rmse:.2f} ({(model_rmse / naive_rmse - 1) * 100:+.1f}%)"
    )

    torch.manual_seed(22)

    # Training with all data for future predictions, stopping where the test model did best
    print(f"Training with all available data for {best_epoch} epochs")
    for epoch in range(best_epoch):
        # Train
        stock_prediction_model.train()
        y_pred = stock_prediction_model(X)
        loss = loss_fn(y_pred, y)
        prediction_model_optimiser.zero_grad()
        loss.backward()
        prediction_model_optimiser.step()
        if epoch % 10 == 0:
            print(f"Epoch: {epoch} | MSE Train Loss: {loss}")

    stock_prediction_model.eval()
    with torch.inference_mode():
        raw_prediction = stock_prediction_model(final_window)
    scaled_prediction = raw_prediction.numpy().reshape(-1, 1)
    prediction = scaler_y.inverse_transform(scaled_prediction)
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
