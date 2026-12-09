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
With --ablation, it instead drops one feature group at a time on the default hyperparameters, with the
seeds' predictions averaged as run_model does, and writes docs/ablation_test_1_results.csv.
With --confirm, it instead retests the best ablations over several 6-month holdout windows, each scored on
the 5 years of history before its end, and writes docs/ablation_test_2_results.csv.

Run from the project root: .venv/Scripts/python.exe code/grid_test.py [--losses | --ablation | --confirm]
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

from info import DataInput
from main import MAX_EPOCHS, SEEDS, holdout_test

TICKERS = ["META", "AAPL", "AMZN", "NFLX", "GOOGL", "NVDA"]
# shortcut: 30 is left out because runs grow with the lookback (6x the period), add it with a faster machine
PERIODS = [1, 5, 10, 20]
HOLDOUT = 126  # ~6 months of trading days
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
# Columns of DataInput.get_data; Rolling Std 10/Close is in no group, so every ablation run keeps it
FEATURE_GROUPS = {
    "price_ratios": ["Open/Close", "High/Close", "Low/Close"],
    "moving_averages": ["SMA 5/Close", "SMA 10/Close", "EMA 10/Close"],
    "volume": ["Volume", "Volume Change"],
    "returns": ["Daily Returns"],
}
ABLATION_PERIODS = [1, 5]
ABLATION_OUT = OUT.with_name("ablation_test_1_results.csv")
# RSI, also tested in ablation test 2, was removed from the inputs because of that test
CONFIRM_DROPS = ["none", "moving_averages"]
# shortcut: 20 days left out, as it alone doubles the ~4h runtime; add it for a longer run
CONFIRM_PERIODS = [5, 10]
CONFIRM_WINDOWS = 4  # holdouts ending 0, 1, 2 and 3 holdout lengths ago, so they don't overlap
WINDOW_ROWS = 1254  # 5 years of trading days, the history main.py trains and tests on
CONFIRM_OUT = OUT.with_name("ablation_test_2_results.csv")


def run(job: tuple) -> dict:
    """Walk-forward and holdout scores for one ticker, prediction period and config."""
    stage, ticker, history, period, cfg = job
    torch.set_num_threads(1)  # one process per core beats torch's threads on these small models
    row = dict(stage=stage, ticker=ticker, period=period, **cfg)
    train_kwargs = dict(cfg)
    multiplier, folds = train_kwargs.pop("lookback_multiplier"), train_kwargs.pop("folds")
    seed = train_kwargs.pop("seed")  # one seed, or a tuple whose predictions are averaged like run_model's
    seeds = seed if isinstance(seed, tuple) else (seed,)
    train_kwargs["loss_fn"] = LOSSES[train_kwargs.pop("loss", "mse")]
    drop = [c for group in train_kwargs.pop("drop", "none").split("+") for c in FEATURE_GROUPS.get(group, [])]
    if "window" in train_kwargs:
        end = len(history) - train_kwargs.pop("window") * HOLDOUT
        history = history.iloc[end - WINDOW_ROWS:end]
        row["holdout_start"] = history.index[-HOLDOUT].date()
    data_input = DataInput(SimpleNamespace(ticker=ticker, history=lambda period: history), period, multiplier)
    if drop:
        # Columns are dropped after get_data's dropna, so every ablation scores the same rows and windows
        get_data = data_input.get_data
        data_input.get_data = lambda: get_data().drop(columns=drop)
    start = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            best_epoch, changes, predictions, y_test = holdout_test(
                data_input, MAX_EPOCHS, folds, HOLDOUT, seeds, **train_kwargs
            )
    except SystemExit as error:  # prepare_data and walk_forward exit when the history is too short
        return {**row, "error": str(error)}
    pred = predictions.mean(0)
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


def run_stage(pool: Pool, stage: str, configs: list[dict], histories: dict, periods=PERIODS, out=None) -> pd.DataFrame:
    jobs = [(stage, t, histories[t], p, c) for c in configs for t in TICKERS for p in periods]
    # Longest jobs first, so no core sits idle at the end
    jobs.sort(key=lambda j: -j[3] * j[4]["lookback_multiplier"] * j[4]["hidden_size"] * j[4]["num_layers"])
    rows = []
    for i, row in enumerate(pool.imap_unordered(run, jobs), 1):
        rows.append(row)
        if i % 50 == 0 or i == len(jobs):
            print(f"{stage}: {i}/{len(jobs)} runs done", flush=True)
            if out:  # checkpoint, so a long run that dies keeps what it finished
                pd.DataFrame(rows).to_csv(out, index=False)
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


def compare_ablation(histories: dict):
    configs = [{**BASELINE, "seed": SEEDS, "drop": drop} for drop in ["none", *FEATURE_GROUPS]]
    with Pool() as pool:
        results = run_stage(pool, "ablation", configs, histories, ABLATION_PERIODS)
    results.to_csv(ABLATION_OUT, index=False)
    metrics = ["cv", "holdout", "holdout_mae", "holdout_direction", "best_epoch"]
    pd.set_option("display.width", 250)
    print(f"\nMean over {len(TICKERS)} tickers x periods {ABLATION_PERIODS}, {len(SEEDS)} seeds averaged:\n",
          results.groupby("drop")[metrics].mean().round(2).to_string())
    print("\nHoldout RMSE vs naive by ticker and period:\n",
          results.pivot_table(index="drop", columns=["period", "ticker"], values="holdout").round(2).to_string())
    print(f"\nSaved {len(results)} runs to {ABLATION_OUT}")


def confirm_ablation(histories: dict):
    configs = [{**BASELINE, "seed": SEEDS, "drop": d, "window": w} for d in CONFIRM_DROPS for w in range(CONFIRM_WINDOWS)]
    with Pool() as pool:
        results = run_stage(pool, "confirm", configs, histories, CONFIRM_PERIODS, CONFIRM_OUT)
    results.to_csv(CONFIRM_OUT, index=False)
    pd.set_option("display.width", 250)
    print("\nHoldout RMSE vs naive, mean over tickers:\n",
          results.pivot_table(index="drop", columns=["holdout_start", "period"], values="holdout").round(2).to_string())
    print(f"\nSaved {len(results)} runs to {CONFIRM_OUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--losses", action="store_true", help="compare training loss functions instead")
    parser.add_argument("--ablation", action="store_true", help="drop one feature group at a time instead")
    parser.add_argument("--confirm", action="store_true", help="retest the best ablations over several holdouts")
    args = parser.parse_args()
    histories = {t: yf.Ticker(t).history(period="10y" if args.confirm else "5y") for t in TICKERS}
    for t, h in histories.items():
        print(f"{t}: {len(h)} rows, {h.index[0].date()} to {h.index[-1].date()}, holdout from {h.index[-HOLDOUT].date()}")
    OUT.parent.mkdir(exist_ok=True)
    if args.losses:
        return compare_losses(histories)
    if args.ablation:
        return compare_ablation(histories)
    if args.confirm:
        return confirm_ablation(histories)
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
