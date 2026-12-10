"""
Tests the LSTM on FAANG with its target switched from price to volatility over the next 5 and 10 days.
Holdout windows, history, seeds and hyperparameters are those of grid_test.py --earnings-check, so each run pairs
with a price run in docs/earnings_check_results.csv. Writes docs/volatility_prediction_results.csv (one row per
run) and docs/volatility_prediction_windows.csv (one row per holdout window).

Run from the project root: .venv/Scripts/python.exe code/volatility_test.py [--summary]
"""
import argparse
import contextlib
import io
import time
from multiprocessing import Pool
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression

import main as model
from grid_test import (
    CONFIRM_PERIODS, CONFIRM_WINDOWS, EARNINGS_OUT, FEATURE_ADDS, HOLDOUT, OUT, WINDOW_ROWS, build_candidates,
    load_history,
)
from info import DataInput

FAANG = ["META", "AAPL", "AMZN", "NFLX", "GOOGL"]
INPUT_SETS = {"current": [], "vix+earnings": FEATURE_ADDS["volatility"] + FEATURE_ADDS["earnings"]}
KEYS = ["ticker", "period", "window"]
# 100 x log volatility moves ~10x more than returns do, too far for Adam's 0.01 steps to reach in 100 epochs
TARGET_SCALE = 10
RESULTS_OUT = OUT.with_name("volatility_prediction_results.csv")
WINDOWS_OUT = OUT.with_name("volatility_prediction_windows.csv")
HISTORY_INPUTS = ["vol_1", "vol_5", "vol_22"]
# Every forecast of log volatility that is scored; the first three are naive guesses
NAIVE = ["ewma", "last", "average"]
FORECASTS = NAIVE + ["regression_history", "regression", "lstm"]

price_prepare_data = model.prepare_data


def volatility_frame(history: pd.DataFrame, period: int) -> pd.DataFrame:
    """
    For each day: past volatility, the volatility of the next period days (target) and their return.
    All are 100 x log, so differences read as % like the price model's returns. A day's variance is its squared
    overnight move plus the Garman-Klass range estimate, which is less noisy than the squared daily return.
    """
    open_, high, low, close = (np.log(history[c]) for c in ("Open", "High", "Low", "Close"))
    variance = (open_ - close.shift()) ** 2 + 0.5 * (high - low) ** 2 - (2 * np.log(2) - 1) * (close - open_) ** 2

    def log_vol(v: pd.Series) -> pd.Series:
        return 50 * np.log(v)  # 100 x log of the square root

    frame = pd.DataFrame({f"vol_{days}": log_vol(variance.rolling(days).mean()) for days in (1, 5, 22)})
    frame["last"] = log_vol(variance.rolling(period).mean())
    frame["ewma"] = log_vol(variance.ewm(alpha=0.06).mean())  # RiskMetrics' decay of 0.94
    frame["target"] = log_vol(variance.rolling(period).mean().shift(-period))
    # The same target from closes alone, to check that results don't depend on the range estimate
    frame["target_closes"] = log_vol((close.diff() ** 2).rolling(period).mean().shift(-period))
    frame["return"] = 100 * (close.shift(-period) - close)
    frame["vix"] = history["Log VIX"]
    frame["earnings"] = history["Days To Earnings"].between(1, period).astype(float)
    return frame


def prepare_volatility_data(data_input: DataInput, scaler, fit_rows: int | None = None):
    """main.prepare_data, with each window's targets replaced by data_input.targets at its last day."""
    X, _, final_window = price_prepare_data(data_input, scaler, fit_rows)
    first = data_input.lookback_period - 1
    return X, data_input.targets[first: first + len(X), None], final_window


def run(job: tuple) -> tuple[dict, pd.DataFrame]:
    """Trains and scores one input set, ticker, prediction period and holdout window."""
    inputs, ticker, history, period, window = job
    torch.set_num_threads(1)  # one process per core beats torch's threads on these small models
    start = time.time()
    frame = volatility_frame(history, period)  # on the full download, so rolling values are warm
    end = len(history) - window * HOLDOUT
    history, frame = history.iloc[end - WINDOW_ROWS:end], frame.iloc[end - WINDOW_ROWS:end]
    columns = INPUT_SETS[inputs]
    data_input = DataInput(
        SimpleNamespace(ticker=ticker, history=lambda period: history), period,
        extra_features=history[columns] if columns else None,
    )
    rows = len(data_input.get_data())
    assert rows == len(history) - 9, "get_data must drop only its 9 warm-up rows, or targets would be misaligned"
    frame = frame.iloc[-rows:]
    # Relative to the naive guess, as price targets are relative to the last close, so predicting 0 is naive
    data_input.targets = (frame["target"] - frame["ewma"]).to_numpy() / TARGET_SCALE

    with mock.patch.object(model, "prepare_data", prepare_volatility_data), contextlib.redirect_stdout(io.StringIO()):
        best_epoch, _, predictions, y_test = model.holdout_test(data_input)

    lookback, tune_rows = data_input.lookback_period, rows - HOLDOUT
    train = frame.iloc[lookback - 1: tune_rows - period]  # days whose targets all fall before the holdout
    test = frame.iloc[tune_rows - 1: rows - period].copy()
    assert np.allclose(y_test.numpy()[:, 0] * TARGET_SCALE, test["target"] - test["ewma"], atol=1e-3)

    # Naive guesses are shifted by their mean error in training, so the LSTM can't win by fixing a constant bias
    def unbiased(name: str, target: str = "target") -> pd.Series:
        return test[name] + (train[target] - train[name]).mean()

    out = pd.DataFrame({
        "ewma": unbiased("ewma"), "last": unbiased("last"), "average": train["target"].mean(),
        "lstm": test["ewma"] + predictions.mean(0).numpy()[:, 0] * TARGET_SCALE,
    }, index=test.index)
    for name, cols in {"regression_history": HISTORY_INPUTS, "regression": HISTORY_INPUTS + ["vix", "earnings"]}.items():
        out[name] = LinearRegression().fit(train[cols], train["target"]).predict(test[cols])
    out["closes_bias"] = (train["target_closes"] - train["target"]).mean()
    # 80% price ranges: the multiple of the naive volatility that held 80% of training returns, or a fixed width
    naive = train["ewma"] + (train["target"] - train["ewma"]).mean()
    out["range_multiple"] = (train["return"].abs() / np.exp(naive / 100)).quantile(0.8)
    out["range_fixed"] = train["return"].abs().quantile(0.8)
    out = out.join(test[["target", "target_closes", "return", "earnings"]])
    row = {"inputs": inputs, "ticker": ticker, "period": period, "window": window}
    out.insert(0, "date", out.index.date)
    for i, (k, v) in enumerate(row.items()):
        out.insert(i, k, v)
    mse = {name: ((out[name] - out["target"]) ** 2).mean() for name in FORECASTS}
    row |= {"holdout_start": history.index[-HOLDOUT].date(), "best_epoch": best_epoch}
    row |= {f"rmse_{name}": np.sqrt(mse[name]) for name in FORECASTS}
    return row | {"seconds": time.time() - start}, out


def change(mse: pd.Series, base: pd.Series) -> pd.Series:
    """RMSE in % relative to base's, from mean squared errors. Negative is better."""
    return (np.sqrt(mse / base) - 1) * 100


def summarise(results: pd.DataFrame, windows: pd.DataFrame):
    pd.set_option("display.width", 250, "display.max_columns", None)
    index = ["inputs", *KEYS]
    results = results.set_index(index).sort_index()
    errors = pd.DataFrame({n: (windows[n] - windows["target"]) ** 2 for n in FORECASTS}).join(windows[[*index, "earnings"]])
    price = pd.read_csv(EARNINGS_OUT)
    price = price[price["ticker"].isin(FAANG)].set_index(KEYS).sort_index()
    print("Price, RMSE vs naive:", price.groupby("period")["holdout"].agg(["mean", "median"]).round(2).to_dict(),
          f"mean {price['holdout'].mean():.2f}, beats naive {(price['holdout'] < 0).sum()}/{len(price)}, "
          f"direction {price['holdout_direction'].mean():.1f}% (up in {price['holdout_up_share'].mean():.1f}%)")
    print(price.pivot_table(index="period", columns="window", values="holdout").round(2),
          price.pivot_table(index="period", columns="ticker", values="holdout").round(2), sep="\n")

    mse = errors.groupby(index)[FORECASTS].mean()
    print("\nMean RMSE (log %):\n", (mse ** 0.5).groupby(["inputs", "period"]).mean().round(2))
    for name in ["lstm", "regression", "regression_history"]:
        for base in [*NAIVE, *(b for b in ("regression_history", "regression") if b != name)]:
            d = change(mse[name], mse[base])
            by_window = d.groupby(["inputs", "period", "window"]).mean()
            t = by_window.groupby(["inputs", "window"]).mean().groupby("inputs").agg(lambda w: w.mean() / (w.std() / 2))
            table = d.groupby(["inputs", "period"]).agg(mean="mean", median="median", wins=lambda x: (x < 0).sum(), runs="count")
            print(f"\n{name} vs {base}: RMSE %; window-level t {t.round(1).to_dict()}\n",
                  table.join(by_window.unstack()).round(2),
                  "\n", d.groupby(["inputs", "ticker"]).mean().unstack().round(2))

    split = errors.groupby(["inputs", "period", "earnings"])[FORECASTS].mean()
    print("\nRMSE vs EWMA, by whether the window holds an earnings reaction:\n",
          split.apply(lambda c: change(c, split["ewma"])).round(1))
    closes = windows["target_closes"] - windows["closes_bias"]
    closes = pd.DataFrame({n: (windows[n] - closes) ** 2 for n in FORECASTS}).join(windows[index]).groupby(index)[FORECASTS].mean()
    print("\nRMSE vs EWMA, volatility of closes only:\n",
          closes.apply(lambda c: change(c, closes["ewma"])).groupby(["inputs", "period"]).mean().round(1))

    hits = windows[index].copy()
    for name in ["lstm", "regression", "average"]:
        hits[name] = (windows[name] > windows["ewma"]) == (windows["target"] > windows["ewma"])
    hits["rose"] = windows["target"] > windows["ewma"]
    print("\nRight about volatility being above or below EWMA, %:\n",
          hits.groupby(["inputs", "period"])[["lstm", "regression", "average", "rose"]].mean().mul(100).round(1))

    inside = windows[["inputs", "period", "earnings"]].copy()
    inside["fixed"] = windows["return"].abs() <= windows["range_fixed"]
    for name in ["ewma", "regression", "lstm"]:
        inside[name] = windows["return"].abs() <= windows["range_multiple"] * np.exp(windows[name] / 100)
    ranges = ["fixed", "ewma", "regression", "lstm"]
    print("\n80% price range held the return, %:\n", inside.groupby(["inputs", "period"])[ranges].mean().mul(100).round(1),
          "\n", inside.groupby(["inputs", "period", "earnings"])[ranges].mean().mul(100).round(1))
    print("\nBest epoch:\n", results.groupby(["inputs", "period"])["best_epoch"].describe().round(1))


def run_all():
    histories = {t: load_history(t, 10) for t in FAANG}
    histories = {t: h.join(build_candidates(t, h)) for t, h in histories.items()}
    jobs = [(i, t, histories[t], p, w) for i in INPUT_SETS for t in FAANG for p in CONFIRM_PERIODS for w in range(CONFIRM_WINDOWS)]
    jobs.sort(key=lambda j: -j[3])  # longest first, so no core sits idle at the end
    rows, windows = [], []
    with Pool() as pool:
        for i, (row, out) in enumerate(pool.imap_unordered(run, jobs), 1):
            rows.append(row)
            windows.append(out)
            if i % 8 == 0 or i == len(jobs):  # checkpoint, so a long run that dies keeps what it finished
                print(f"{i}/{len(jobs)} runs done", flush=True)
                pd.DataFrame(rows).to_csv(RESULTS_OUT, index=False)
                pd.concat(windows).round(4).to_csv(WINDOWS_OUT, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--summary", action="store_true", help="only print the summary of the saved results")
    if not parser.parse_args().summary:
        run_all()
    summarise(pd.read_csv(RESULTS_OUT), pd.read_csv(WINDOWS_OUT))


if __name__ == "__main__":
    main()
