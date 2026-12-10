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
With --earnings-check, it runs the current inputs on the --confirm windows, splits each holdout's errors by whether
the window holds an earnings reaction, and writes docs/earnings_check_results.csv, the base for --features.
With --features GROUP [GROUP ...], it adds each new input group on the same windows, compares it with the base
runs and writes docs/feature_test_1_results.csv (or --out).
Downloads are cached in data_cache/, so tests share one copy of the data; delete the folder to refresh it.

Run from the project root: .venv/Scripts/python.exe code/grid_test.py [--losses | --ablation | --confirm |
    --earnings-check | --features GROUP ...]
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

from info import (
    DataInput, analyst_features, earnings_features, earnings_reaction_days, market_features,
    rates_features, volatility_features,
)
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
CACHE = Path(__file__).resolve().parent.parent / "data_cache"
EARNINGS_OUT = OUT.with_name("earnings_check_results.csv")
EARNINGS_WINDOWS_OUT = OUT.with_name("earnings_check_windows.csv")
# New input groups, each tested on top of the current inputs; columns come from build_candidates
FEATURE_ADDS = {
    "market": ["Market Return", "Residual Return"],
    "volatility": ["Log VIX", "VIX/VIX3M"],
    "earnings": ["Days To Earnings", "Days Since Earnings", "Earnings Surprise"],
    "rates": ["10Y Change 20d", "Curve Slope", "Credit 20d"],
    "analyst": ["Net Upgrades 20d", "Net Target Revisions 20d"],
}
# Decided before any feature test ran: a group is adopted only if all of these hold
ADOPT_T = 2.5  # window-level t, with 4 windows (3.2 is the 5% threshold)
ADOPT_WIN_SHARE = 28 / 48  # share of paired runs it must beat the base in


def load(name: str, fetch):
    """
    Returns data_cache/{name}.pkl, calling fetch() and saving its result first if the file doesn't exist.
    yfinance values change between downloads, so tests that must be comparable share one cached copy.
    Pickle keeps yfinance's timezone-aware index, which CSV would lose. Delete the folder to refresh.
    """
    path = CACHE / f"{name}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    data = fetch()
    if data is None or data.empty:  # yfinance returns empty frames on transient failures, which must not be frozen
        raise RuntimeError(f"No data downloaded for {name}")
    CACHE.mkdir(exist_ok=True)
    data.to_pickle(path)
    return data


def load_history(symbol: str, years: int) -> pd.DataFrame:
    """
    Cached daily bars for the given number of years, up to yesterday's close.
    Dates rather than period="10y", which yfinance returns empty for META; end is exclusive, so a run
    during market hours never caches today's unfinished bar.
    """
    today = pd.Timestamp.today().normalize()
    return load(
        f"{symbol}_{years}y",
        lambda: yf.Ticker(symbol).history(start=today - pd.DateOffset(years=years), end=today),
    )


def run(job: tuple) -> dict:
    """Walk-forward and holdout scores for one ticker, prediction period and config."""
    stage, ticker, history, period, cfg = job
    torch.set_num_threads(1)  # one process per core beats torch's threads on these small models
    row = dict(stage=stage, ticker=ticker, period=period, **cfg)
    train_kwargs = dict(cfg)
    multiplier, folds = train_kwargs.pop("lookback_multiplier"), train_kwargs.pop("folds")
    seed = train_kwargs.pop("seed")  # one seed, or a tuple whose predictions are averaged like run_model's
    seeds = seed if isinstance(seed, tuple) else (seed,)
    keep_windows = train_kwargs.pop("keep_windows", False)
    train_kwargs["loss_fn"] = LOSSES[train_kwargs.pop("loss", "mse")]
    drop = [c for group in train_kwargs.pop("drop", "none").split("+") for c in FEATURE_GROUPS.get(group, [])]
    add = [c for group in train_kwargs.pop("add", "none").split("+") for c in FEATURE_ADDS.get(group, [])]
    if "window" in train_kwargs:
        end = len(history) - train_kwargs.pop("window") * HOLDOUT
        history = history.iloc[end - WINDOW_ROWS:end]
        row["holdout_start"] = history.index[-HOLDOUT].date()
    data_input = DataInput(
        SimpleNamespace(ticker=ticker, history=lambda period: history), period, multiplier,
        extra_features=history[add] if add else None,
    )
    if add:  # the new columns are warmed up on the full download, so they must not cost the window any rows
        assert len(data_input.get_data()) == len(history) - 9, f"{add} left missing values in the window"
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
    if keep_windows:
        # The holdout is the last HOLDOUT rows of get_data, which are the history's last rows only if dropna cut nothing but the start
        assert len(data_input.get_data()) == len(history) - 9, "get_data dropped rows mid-series"
        dates = history.index[-HOLDOUT:]
        model_se, naive_se = ((pred - y_test) ** 2).mean(1), (y_test ** 2).mean(1)
        row["windows"] = [
            (dates[j], dates[j + period - 1], model_se[j].item(), naive_se[j].item()) for j in range(len(y_test))
        ]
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
                pd.DataFrame(rows).drop(columns="windows", errors="ignore").to_csv(out, index=False)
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


def earnings_check(histories: dict):
    """Splits the current model's holdout errors by whether each window's target days include an earnings reaction."""
    configs = [{**BASELINE, "seed": SEEDS, "window": w, "keep_windows": True} for w in range(CONFIRM_WINDOWS)]
    with Pool() as pool:
        results = run_stage(pool, "earnings", configs, histories, CONFIRM_PERIODS, EARNINGS_OUT)
    windows = results[["ticker", "period", "window", "windows"]].explode("windows").reset_index(drop=True)
    windows[["start", "end", "model_se", "naive_se"]] = pd.DataFrame(windows.pop("windows").tolist())
    for ticker, history in histories.items():
        earnings = load(f"{ticker}_earnings", lambda: yf.Ticker(ticker).get_earnings_dates(limit=100))
        reactions = earnings_reaction_days(earnings.index, history.index)
        rows = windows["ticker"] == ticker
        windows.loc[rows, "earnings"] = [
            ((reactions >= s) & (reactions <= e)).any() for s, e in windows.loc[rows, ["start", "end"]].itertuples(index=False)
        ]
    windows["earnings"] = windows["earnings"].astype(bool)  # filled one ticker at a time, so it starts as object dtype
    results.drop(columns="windows").to_csv(EARNINGS_OUT, index=False)
    windows.to_csv(EARNINGS_WINDOWS_OUT, index=False)
    earnings_summary(windows)
    print(f"\nSaved {len(results)} runs to {EARNINGS_OUT} and {len(windows)} windows to {EARNINGS_WINDOWS_OUT}")


def earnings_summary(windows: pd.DataFrame):
    """
    Model/naive MSE in holdout windows with and without an earnings reaction, and each group's share of the
    model's and the naive guess's squared error. Prints; takes earnings_check's windows or its saved CSV.
    """
    def split(g: pd.DataFrame) -> pd.Series:
        e, o = g[g["earnings"]], g[~g["earnings"]]
        return pd.Series({
            "earnings_windows_%": g["earnings"].mean() * 100,
            "ratio_earnings": e["model_se"].sum() / e["naive_se"].sum(),
            "ratio_other": o["model_se"].sum() / o["naive_se"].sum(),
            "naive_se_share_earnings_%": e["naive_se"].sum() / g["naive_se"].sum() * 100,
            "excess_se_earnings": (e["model_se"] - e["naive_se"]).sum() / len(g),
            "excess_se_other": (o["model_se"] - o["naive_se"]).sum() / len(g),
        })

    pd.set_option("display.width", 250)
    print("\nModel/naive MSE ratio in windows with and without an earnings reaction:\n",
          windows.groupby(["ticker", "period"]).apply(split).round(3).to_string(),
          "\n\nAll tickers:\n", windows.groupby("period").apply(split).round(3).to_string(),
          "\n\nBy ticker, both periods:\n", windows.groupby("ticker").apply(split).round(3).to_string())


def build_candidates(ticker: str, history: pd.DataFrame) -> pd.DataFrame:
    """Every FEATURE_ADDS column for one ticker, on its full download, so rolling features are warm in every window."""
    close, dates = history["Close"], history.index
    other = {s: load_history(s, 10)["Close"] for s in ["SPY", "^VIX", "^VIX3M", "^TNX", "^IRX", "HYG", "IEF"]}
    earnings = load(f"{ticker}_earnings", lambda: yf.Ticker(ticker).get_earnings_dates(limit=100))
    grades = load(f"{ticker}_grades", lambda: yf.Ticker(ticker).upgrades_downgrades)
    return pd.concat([
        market_features(close, other["SPY"]),
        volatility_features(other["^VIX"], other["^VIX3M"], dates),
        earnings_features(earnings, dates),
        rates_features(other["^TNX"], other["^IRX"], other["HYG"], other["IEF"], dates),
        analyst_features(grades, dates),
    ], axis=1)


def paired_summary(results: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """
    Each feature set's scores, and its paired differences from the base over ticker, period and window.
    Negative differences mean the set beat the base. The window-level t averages each window over tickers
    and periods first, which allows for the tickers in one window being correlated.
    """
    keys = ["ticker", "period", "window"]
    base = base.set_index(keys)
    rows = {}
    for name, g in [("base", base.reset_index()), *results.groupby("add")]:
        g = g.set_index(keys)
        d = g["holdout"] - base["holdout"].reindex(g.index)
        windows = d.groupby(level="window").mean()
        t = windows.mean() / (windows.std() / np.sqrt(len(windows))) if name != "base" else np.nan
        by_period = d.groupby(level="period").mean()
        rows[name] = {
            "cv": g["cv"].mean(), "holdout": g["holdout"].mean(), "holdout_median": g["holdout"].median(),
            "beats_naive_%": (g["holdout"] < 0).mean() * 100, "holdout_mae": g["holdout_mae"].mean(),
            "direction_%": g["holdout_direction"].mean(),
            "d_cv": (g["cv"] - base["cv"].reindex(g.index)).mean(),
            "d_holdout": d.mean(), "d_holdout_se": d.std() / np.sqrt(len(d)),
            "d_mae": (g["holdout_mae"] - base["holdout_mae"].reindex(g.index)).mean(),
            "better": f"{(d < 0).sum()}/{len(d)}", "window_t": t,
            "d_excl_best": d.drop(d.idxmin()).mean() if name != "base" else np.nan,
            **{f"d_{p}d": v for p, v in by_period.items()},
            "best_epoch": g["best_epoch"].median(),
            "adopt": name != "base" and d.mean() < 0 and -t >= ADOPT_T and (d < 0).mean() >= ADOPT_WIN_SHARE
                     and d.drop(d.idxmin()).mean() < 0 and (by_period < 0).all(),
        }
    return pd.DataFrame(rows).T


def compare_features(histories: dict, groups: list[str], base_csv: Path, base_add: str | None, out: Path):
    """Tests each group (or "a+b" combination) on top of the current inputs, over the --confirm windows and periods."""
    histories = {t: h.join(build_candidates(t, h)) for t, h in histories.items()}
    configs = [{**BASELINE, "seed": SEEDS, "add": g, "window": w} for g in groups for w in range(CONFIRM_WINDOWS)]
    with Pool() as pool:
        results = run_stage(pool, "features", configs, histories, CONFIRM_PERIODS, out)
    results.to_csv(out, index=False)
    base = pd.read_csv(base_csv)
    if base_add:
        base = base[base["add"] == base_add]
    pd.set_option("display.width", 300)
    print(f"\nBase: {base_csv.name}{f' ({base_add})' if base_add else ''}. Holdout RMSE vs naive, paired over tickers x periods x windows:\n",
          paired_summary(results, base).round(2).to_string())
    print("\nDelta holdout by ticker:\n", results.set_index(["ticker", "period", "window"]).groupby("add")["holdout"].apply(
        lambda h: (h - base.set_index(["ticker", "period", "window"])["holdout"].reindex(h.index)).groupby(level="ticker").mean()
    ).unstack().round(2).to_string())
    print(f"\nSaved {len(results)} runs to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--losses", action="store_true", help="compare training loss functions instead")
    parser.add_argument("--ablation", action="store_true", help="drop one feature group at a time instead")
    parser.add_argument("--confirm", action="store_true", help="retest the best ablations over several holdouts")
    parser.add_argument("--earnings-check", action="store_true", help="split holdout errors by earnings windows")
    parser.add_argument("--features", nargs="+", metavar="GROUP", help=f"add input groups ({', '.join(FEATURE_ADDS)}; a+b combines)")
    parser.add_argument("--base", default=EARNINGS_OUT.name, help="docs/ CSV whose runs are the base for --features")
    parser.add_argument("--base-add", help="the base CSV's add value to compare against, if it has several")
    parser.add_argument("--out", default="feature_test_1_results.csv", help="docs/ CSV for --features results")
    args = parser.parse_args()
    histories = {t: load_history(t, 5 if not (args.confirm or args.earnings_check or args.features) else 10) for t in TICKERS}
    for t, h in histories.items():
        print(f"{t}: {len(h)} rows, {h.index[0].date()} to {h.index[-1].date()}, holdout from {h.index[-HOLDOUT].date()}")
    OUT.parent.mkdir(exist_ok=True)
    if args.losses:
        return compare_losses(histories)
    if args.ablation:
        return compare_ablation(histories)
    if args.confirm:
        return confirm_ablation(histories)
    if args.earnings_check:
        return earnings_check(histories)
    if args.features:
        return compare_features(histories, args.features, OUT.with_name(args.base), args.base_add, OUT.with_name(args.out))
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
