"""
Grid test of the model's hyperparameters over FAANG + NVIDIA and several prediction periods.

Stage 1 changes one hyperparameter at a time from the current defaults (seed runs measure noise).
Stage 2 tries every combination of the values that beat the defaults in stage 1.
Each run is scored two ways, as RMSE in % relative to the naive last-close guess (negative is better):
  cv      - mean over the walk-forward folds, on history with the last HOLDOUT rows removed
  holdout - the final model, trained like run_model on everything before the holdout,
            tested on windows whose targets all fall in the holdout, which no choice ever saw
Results are written to docs/grid_test_1_results.csv.
With --losses, it instead compares training loss functions on the default hyperparameters, at one
prediction period and several seeds, and writes docs/grid_test_1_losses.csv.

Run from the project root: .venv/Scripts/python.exe code/grid_test.py [--losses]
"""
import argparse
import contextlib
import io
import itertools
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yfinance as yf
from torch import nn
from sklearn.preprocessing import MinMaxScaler

from info import DataInput
from main import prepare_data, train_model, walk_forward

TICKERS = ["META", "AAPL", "AMZN", "NFLX", "GOOGL", "NVDA"]
# shortcut: 30 is left out because runs grow with the lookback (6x the period), add it with a faster machine
PERIODS = [1, 5, 10, 20]
HOLDOUT = 126  # ~6 months of trading days
EPOCHS = 100  # main.py allows 200, but timing runs picked epoch 3-4; best_epoch in the CSV shows any run hitting the cap
BASELINE = dict(lookback_multiplier=6, hidden_size=32, num_layers=2, dropout=0.25, lr=0.01, folds=4, seed=42)
SWEEP = dict(
    lookback_multiplier=[3, 10],
    hidden_size=[16, 64],
    num_layers=[1, 3],
    dropout=[0.0, 0.5],
    lr=[0.001, 0.03],
    folds=[2, 6],
    seed=[1],
)
OUT = Path(__file__).resolve().parent.parent / "docs" / "grid_test_1_results.csv"
# Targets are % log returns, so a Huber delta is the error size, in % of price, where it turns from squared to linear
LOSSES = {"mse": nn.MSELoss(), "mae": nn.L1Loss(), "huber_1": nn.HuberLoss(delta=1.0), "huber_3": nn.HuberLoss(delta=3.0)}
LOSS_PERIOD = 5
LOSS_SEEDS = [42, 1, 2]  # grid test 1 showed seed noise as large as any hyperparameter effect
LOSS_OUT = OUT.with_name("grid_test_1_losses.csv")


def run(job: tuple) -> dict:
    """Walk-forward and holdout scores for one ticker, prediction period and config."""
    stage, ticker, history, period, cfg = job
    torch.set_num_threads(1)  # one process per core beats torch's threads on these small models
    row = dict(stage=stage, ticker=ticker, period=period, **cfg)
    train_kwargs = dict(cfg)
    multiplier, folds = train_kwargs.pop("lookback_multiplier"), train_kwargs.pop("folds")
    train_kwargs["loss_fn"] = LOSSES[train_kwargs.pop("loss", "mse")]
    tune = DataInput(SimpleNamespace(ticker=ticker, history=lambda period: history.iloc[:-HOLDOUT]), period, multiplier)
    full = DataInput(SimpleNamespace(ticker=ticker, history=lambda period: history), period, multiplier)
    lookback = tune.lookback_period
    start = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            tune_rows = len(tune.get_data())  # features are causal, so these rows match full's first rows
            train_windows = tune_rows - lookback - period + 1
            best_epoch, changes = walk_forward(tune, train_windows, EPOCHS, folds, **train_kwargs)

            # Scaler fit on tuning rows only; the first test window's targets start on the first holdout row
            X, y, _ = prepare_data(full, MinMaxScaler(), tune_rows)
            X, y = torch.from_numpy(X).float(), torch.from_numpy(y).float()
            X_test, y_test = X[tune_rows - lookback:], y[tune_rows - lookback:]
            model, _ = train_model(X[:train_windows], y[:train_windows], best_epoch, **train_kwargs)
            model.eval()
            with torch.inference_mode():
                pred = model(X_test)
    except SystemExit as error:  # prepare_data and walk_forward exit when the history is too short
        return {**row, "error": str(error)}
    naive = (y_test ** 2).mean().item()
    final_up = y_test[:, -1] > 0
    return {
        **row,
        "best_epoch": best_epoch,
        "cv": np.mean(changes),
        "cv_fold_wins": sum(c < 0 for c in changes),
        "holdout": (np.sqrt(((pred - y_test) ** 2).mean().item() / naive) - 1) * 100,
        "holdout_naive_rmse": np.sqrt(naive),
        # MAE relative to naive, and how often the predicted move to the last day has the right sign
        "holdout_mae": ((pred - y_test).abs().mean() / y_test.abs().mean()).item() * 100 - 100,
        "holdout_direction": ((pred[:, -1] > 0) == final_up).float().mean().item() * 100,
        "holdout_up_share": final_up.float().mean().item() * 100,
        "seconds": time.time() - start,
    }


def run_stage(pool: Pool, stage: str, configs: list[dict], histories: dict, periods=PERIODS) -> pd.DataFrame:
    jobs = [(stage, t, histories[t], p, c) for c in configs for t in TICKERS for p in periods]
    # Longest jobs first, so no core sits idle at the end
    jobs.sort(key=lambda j: -j[3] * j[4]["lookback_multiplier"] * j[4]["hidden_size"] * j[4]["num_layers"])
    rows = []
    for i, row in enumerate(pool.imap_unordered(run, jobs), 1):
        rows.append(row)
        if i % 50 == 0 or i == len(jobs):
            print(f"{stage}: {i}/{len(jobs)} runs done", flush=True)
    return pd.DataFrame(rows)


def score(results: pd.DataFrame, params: list[str]) -> pd.DataFrame:
    """Mean scores per config, over every ticker and period."""
    return results.groupby(params).agg(
        cv=("cv", "mean"), holdout=("holdout", "mean"),
        holdout_beats_naive=("holdout", lambda h: (h < 0).mean()), best_epoch=("best_epoch", "median"),
        runs=("cv", "count"),
    ).round(2)


def compare_losses(histories: dict):
    configs = [{**BASELINE, "seed": seed, "loss": loss} for loss in LOSSES for seed in LOSS_SEEDS]
    with Pool() as pool:
        results = run_stage(pool, "loss", configs, histories, [LOSS_PERIOD])
    results.to_csv(LOSS_OUT, index=False)
    metrics = ["cv", "holdout", "holdout_mae", "holdout_direction", "best_epoch"]
    pd.set_option("display.width", 250)
    print(f"\nPeriod {LOSS_PERIOD}, mean over {len(TICKERS)} tickers x {len(LOSS_SEEDS)} seeds:\n",
          results.groupby("loss")[metrics].mean().round(2).to_string())
    print("\nHoldout RMSE vs naive by ticker (mean over seeds):\n",
          results.pivot_table(index="loss", columns="ticker", values="holdout").round(2).to_string())
    print(f"\nSaved {len(results)} runs to {LOSS_OUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--losses", action="store_true", help="compare training loss functions instead")
    args = parser.parse_args()
    histories = {t: yf.Ticker(t).history(period="5y") for t in TICKERS}
    for t, h in histories.items():
        print(f"{t}: {len(h)} rows, {h.index[0].date()} to {h.index[-1].date()}, holdout from {h.index[-HOLDOUT].date()}")
    OUT.parent.mkdir(exist_ok=True)
    if args.losses:
        return compare_losses(histories)
    params = list(BASELINE)

    with Pool() as pool:
        stage1 = [BASELINE] + [{**BASELINE, k: v} for k, values in SWEEP.items() for v in values]
        results = run_stage(pool, "1", stage1, histories)
        results.to_csv(OUT, index=False)

        # Stage 2: every combination of the 3 biggest stage 1 improvements and the defaults.
        # Fold counts change which windows cv tests on, so folds are picked on holdout instead.
        winners, gains = {}, {}
        for k in SWEEP:
            if k == "seed":
                continue
            others = [p for p in params if p != k]
            rows = results[results[others].eq(pd.Series(BASELINE)[others]).all(axis=1)]
            by_value = rows.groupby(k)["holdout" if k == "folds" else "cv"].mean()
            if by_value.idxmin() != BASELINE[k]:
                winners[k] = by_value.idxmin()
                gains[k] = by_value[BASELINE[k]] - by_value.min()
        winners = {k: winners[k] for k in sorted(gains, key=gains.get, reverse=True)[:3]}
        print(f"Stage 1 winners: {winners}")
        combos = [
            {**BASELINE, **dict(zip(winners, pick))}
            for pick in itertools.product(*[[BASELINE[k], v] for k, v in winners.items()])
        ]
        combos = [c for c in combos if c != BASELINE and sum(c[k] != BASELINE[k] for k in winners) > 1]
        if combos:
            results = pd.concat([results, run_stage(pool, "2", combos, histories)])
            results.to_csv(OUT, index=False)

    errors = results[results["error"].notna()] if "error" in results else results.iloc[:0]
    print(f"\n{len(errors)} runs failed:\n{errors[['ticker', 'period', *params, 'error']].to_string()}" if len(errors) else "")
    pd.set_option("display.width", 250)
    print("\nAll configs, best cv first:\n", score(results, params).sort_values("cv").to_string())
    print(f"\nSaved {len(results)} runs to {OUT}")


if __name__ == "__main__":
    main()
