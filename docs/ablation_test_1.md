# Ablation test 1: feature groups

**Short answer: removing any of the five feature groups did not make the model worse on the holdout, and every removal scored slightly better than the full feature set.** None of the improvements is clearly bigger than the noise, however. No group shows measurable value on data the model never saw. Dropping the moving averages or RSI gives the most consistent gains. Before removing either group from `main.py`, confirm the result with a wider test (see [Recommendations](#recommendations)).

## Setup

| | |
|---|---|
| Tickers | META, AAPL, AMZN, NFLX, GOOGL, NVDA |
| Prediction periods | 1 and 5 days |
| Data | 5 years of daily bars, 2021-12-09 to 2026-12-08 (1254 rows per ticker) |
| Holdout | The last 126 trading days (2026-06-10 to 2026-12-08), removed before any choice is made |
| Hyperparameters | The defaults, unchanged: lookback multiplier 6, hidden size 32, 2 layers, dropout 0.25, learning rate 0.01, 4 folds, MSE loss, 100-epoch cap |
| Seeds | 42, 1 and 2, averaged inside each run, exactly as `run_model` does |
| Runs | 72 (6 feature sets × 6 tickers × 2 periods), 0 failures, about 40 min on 8 CPU cores |

Each run follows the same steps as `holdout_test` in `main.py`. The feature set is the only thing that changes:

1. `walk_forward` picks the epoch count on the history before the holdout. Its fold scores give the **CV** score.
2. One model per seed is trained on all windows before the holdout. Their averaged predictions are tested on the holdout windows, which gives the **holdout** score.

Both scores are RMSE in % relative to the naive last-close guess. **Negative means the model beats the naive guess.**

### Feature groups

Each group was dropped on its own, and the other columns were kept.

| Group | Columns dropped |
|---|---|
| Price ratios | Open/Close, High/Close, Low/Close |
| Moving averages | SMA 5/Close, SMA 10/Close, EMA 10/Close |
| Volume | Volume, Volume Change |
| RSI | RSI |
| Returns | Daily Returns |

`Rolling Std 10/Close` is not in any of the five groups, so every run keeps it. Columns are dropped after `get_data` removes rows with missing values, so every feature set is scored on the same windows.

## Results

In the table:

- **Holdout beats naive** is the share of the 12 ticker/period combinations with a negative holdout score.
- **Δ vs full** is the mean paired difference over those 12 combinations, with its standard error after the ±. Negative means removing the group helped.
- **Better than full** counts the combinations where the ablated model's holdout score beats the full model's.
- **Δ holdout excl. NFLX 1d** repeats the Δ holdout column without the full model's one large miss (see finding 1).

| Features | CV mean | Holdout mean | Holdout median | Holdout beats naive | Holdout MAE | Direction hit rate | Δ CV vs full | Δ holdout vs full | Δ holdout excl. NFLX 1d | Better than full | Median best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Full (current)** | -0.50 | +0.98 | +0.41 | 33% | +0.86 | 49.1% | — | — | — | — | 15.5 |
| − price ratios | -0.29 | +0.39 | +0.01 | 50% | +0.29 | 48.4% | **+0.22 ± 0.08** | -0.58 ± 0.50 | -0.15 ± 0.28 | 6/12 | **3.5** |
| − moving averages | -0.44 | +0.22 | +0.14 | 50% | **+0.14** | 49.2% | +0.06 ± 0.11 | -0.75 ± 0.47 | **-0.32 ± 0.18** | **9/12** | 22 |
| − volume | -0.51 | +0.67 | +0.35 | 42% | +0.77 | 48.9% | -0.01 ± 0.07 | -0.31 ± 0.48 | -0.04 ± 0.44 | 7/12 | 10.5 |
| − RSI | **-0.63** | **+0.12** | +0.07 | 42% | +0.43 | 49.1% | -0.13 ± 0.11 | **-0.86 ± 0.47** | **-0.46 ± 0.27** | **9/12** | 17.5 |
| − returns | -0.50 | +0.49 | +0.11 | 50% | +0.75 | 50.0% | +0.00 ± 0.06 | -0.48 ± 0.56 | +0.02 ± 0.28 | 6/12 | 12 |

### By prediction period

| Features | CV, 1 day | Holdout, 1 day | CV, 5 days | Holdout, 5 days |
|---|---|---|---|---|
| Full (current) | -0.41 | +1.41 | -0.60 | +0.54 |
| − price ratios | -0.13 | +0.11 | -0.44 | +0.68 |
| − moving averages | -0.19 | +0.30 | -0.70 | +0.15 |
| − volume | -0.38 | +0.43 | -0.64 | +0.90 |
| − RSI | -0.42 | -0.15 | -0.85 | +0.39 |
| − returns | -0.32 | +0.07 | -0.68 | +0.91 |

The naive guess's holdout RMSE is 2.61% of the price at 1 day and 4.22% at 5 days.

### Holdout by ticker

| Features | Period | AAPL | AMZN | GOOGL | META | NFLX | NVDA |
|---|---|---|---|---|---|---|---|
| Full (current) | 1 | -0.36 | +2.34 | +0.48 | +0.34 | **+5.34** | +0.34 |
| − price ratios | 1 | -0.36 | -0.02 | +0.60 | -0.05 | +0.04 | +0.43 |
| − moving averages | 1 | -0.90 | +1.95 | +0.68 | -0.04 | -0.22 | +0.31 |
| − volume | 1 | -0.26 | +0.31 | -0.42 | +0.47 | +2.11 | +0.39 |
| − RSI | 1 | -0.45 | +1.24 | +0.22 | +0.05 | +0.08 | -2.05 |
| − returns | 1 | -0.41 | +0.85 | +0.25 | -0.03 | -0.65 | +0.40 |
| Full (current) | 5 | -0.30 | -1.62 | +1.73 | -0.13 | +1.96 | +1.60 |
| − price ratios | 5 | -1.00 | -0.35 | +2.24 | -0.09 | +2.33 | +0.96 |
| − moving averages | 5 | -1.00 | -0.60 | +0.75 | -0.10 | +0.90 | +0.95 |
| − volume | 5 | -1.10 | -1.67 | +1.22 | -0.09 | +5.88 | +1.18 |
| − RSI | 5 | -0.93 | -0.78 | +0.96 | -0.07 | +0.86 | +2.28 |
| − returns | 5 | -1.74 | -0.75 | +2.33 | -0.06 | +3.53 | +2.17 |

## Findings

1. **No feature group shows measurable value on the holdout.**
   - All five removals have a negative mean Δ holdout. In other words, the model did at least as well without each group.
   - None of the differences reaches 2 standard errors. The largest is RSI at -0.86 ± 0.47 (1.8 SE).
   - A single result drives part of this: the full model's +5.34 on NFLX at 1 day, where it missed badly even with 3 seeds averaged. Without that result, the price ratio, volume and return differences drop to about zero (-0.15, -0.04 and +0.02). That means removing them was neutral, not helpful.

2. **Dropping the moving averages is the most consistent improvement.**
   - It beats the full model in 9 of 12 cases, with the largest MAE gain (-0.72 ± 0.43).
   - Without the NFLX result its Δ is -0.32 ± 0.18 (1.8 SE). This is the tightest result in the test because its spread is the smallest.
   - SMA 5, SMA 10 and EMA 10 divided by Close are smoothed versions of recent returns, so they repeat information the model already gets from Daily Returns and the lookback window. Removing three redundant inputs gives the model less noise to fit.

3. **Dropping RSI has the best mean on every headline score, but it is less consistent.**
   - It has the best CV (-0.63), the best holdout (+0.12) and a Δ of -0.86 ± 0.47. It also beats the full model in 9 of 12 cases.
   - Without the NFLX result, its Δ is -0.46 ± 0.27. Part of that comes from one large gain on NVDA at 1 day (-2.05 against +0.34).
   - RSI is also built only from recent close-to-close changes, so it is redundant in the same way as the moving averages.

4. **The price ratios are the only group that CV says matters, but the holdout doesn't confirm it.**
   - Without them, CV gets worse by +0.22 ± 0.08 (2.75 SE), the only significant change in the test. The median best epoch also falls from 15.5 to 3.5, so the model mostly stops training at once and stays close to the naive guess.
   - On the holdout, the same change scores -0.58 ± 0.50, or neutral without the NFLX result. The intraday range (Open, High and Low against Close) gives a signal the walk-forward folds can find. Either that signal doesn't carry over to the holdout period, or it is too small to see in 12 comparisons.
   - CV is optimistic in every config because it also chooses the epoch (see grid test 1, finding 1), so this group's CV score is not strong evidence on its own.

5. **Volume and daily returns make no difference either way.** Both have Δ CV of about 0.00 and are neutral on the holdout once the NFLX result is excluded.

6. **No feature set has directional skill.** The holdout direction hit rate is 48.4–50.0% for all six sets. Holdout windows went up 47% of the time at 1 day and 49% at 5 days, so every set does no better than a coin flip. This repeats the result of the loss-function test.

7. **The full model is the least stable.** Its 33% holdout win rate is the lowest of the six sets. The three largest misses in the test all come from NFLX: the full 11-input model at 1 day (+5.34), and the models without volume (+5.88, 9 inputs) and without returns (+3.53, 10 inputs) at 5 days. More inputs give the LSTM more ways to fit noise in the 5-year history.

## Recommendations

1. **Don't remove any group from `main.py` based on this test alone.** No difference reaches 2 standard errors, and one holdout window covers all 12 comparisons.
2. **Run a confirmation test on the two best candidates:** drop the moving averages, drop RSI, and drop both together. This needs a decisive test:
   - more holdout windows, for example several rolling 6-month windows instead of one;
   - the 10- and 20-day periods as well.

   If the gain holds, remove the groups. This would leave 7 inputs, against 11 now, with no evidence of lost skill.
3. **Keep the price ratios for now.** They are the only group whose removal clearly hurts CV, and it does not help on the holdout.
4. **Expect only small gains from changing features.** Across hyperparameters, losses and now feature sets, no change has given directional skill. Every input except Volume is derived from this one ticker's own price history. New information, such as market or sector index returns, earnings dates or volatility indices, is more likely to help than reshuffling these columns.

## Limitations

- **12 paired comparisons, 1 holdout window:** all six tickers share the same 6 months, so the 12 comparisons are correlated rather than independent. That makes the standard errors optimistic.
- **Periods 10, 20 and 30 not tested:** they were left out to keep the test quick. The 5-day period accounts for about 80% of the runtime, and the 10- and 20-day periods would add about 3 hours.
- **One group at a time:** the groups are correlated with each other (moving averages, RSI and returns all come from recent close changes). Removing one may cost nothing only because another covers for it. Dropping several groups together was not tested.
- **The data is downloaded again each run:** yfinance values can change between downloads, so the full set here doesn't match grid test 1's numbers exactly. All six feature sets in this test share one download, so they are comparable with each other.

## Reproduce

```
.venv/Scripts/python.exe code/grid_test.py --ablation   # ~40 min on 8 cores
```

The groups are `FEATURE_GROUPS` in [code/grid_test.py](../code/grid_test.py). Every run's raw scores are in [ablation_test_1_results.csv](ablation_test_1_results.csv).

RSI has since been removed from the model's inputs, because of [ablation test 2](ablation_test_2.md), so a rerun of this command no longer tests it.
