# Earnings check: are the model's holdout misses concentrated around earnings?

**Short answer: yes. Around earnings the model does worse than the naive guess, and elsewhere it does slightly better.** Across all six tickers, the model's MSE is 3–4% above naive in holdout windows whose target days include an earnings reaction, and 0–1% below naive in the other windows. At 10 days, the earnings windows add more error than the rest of the holdout saves. That supports testing earnings features (group #3 in the [feature research](#why-this-test)), so they go into [feature test 1](feature_test_1.md).

NVDA drives most of the effect: without it, the model's MSE in earnings windows is only about 1% above naive. NFLX's three large misses are concentrated in earnings windows too, but NFLX is also slightly worse than naive outside them, so earnings explain only part of its misses.

## Why this test

Ablation tests 1 and 2 both recommended adding new information, such as market returns, volatility indices or earnings dates, instead of reshuffling the current inputs. Earnings dates are the only candidate known in advance. Before building features for them, this test checks the claim behind that idea: that the model's errors cluster around earnings.

## Setup

| | |
|---|---|
| Tickers | META, AAPL, AMZN, NFLX, GOOGL, NVDA |
| Prediction periods | 5 and 10 days |
| Holdout windows | The 4 windows from [ablation test 2](ablation_test_2.md), 2024-12-04 to 2026-12-08 |
| Inputs | The current 10 (ablation test 2's "− RSI" set) |
| Hyperparameters, seeds | The defaults; seeds 42, 1 and 2 averaged, as `run_model` does |
| Data | Cached in `data_cache/`: daily bars from 2016-12-09 to 2026-12-08, and yfinance's `get_earnings_dates(limit=100)` |
| Runs | 48, 0 failures, ~1 h on 8 cores |

Each run's holdout windows are kept, together with the dates their targets cover. A window is tagged as an **earnings window** if one of its target days is an earnings reaction day:

- the report day itself, for a report before 4pm New York time;
- the next trading day, for a report after the close. 93 of NFLX's 99 reports are stamped 16:00, so they count as after the close.

With about 2 reports in each 6-month holdout, 8% of the 5-day windows and 17% of the 10-day windows are earnings windows.

In the tables, **ratio** is the model's summed squared error divided by the naive guess's, over a group of windows. Below 1 means the model beats naive in that group.

## Results

| Period | Earnings windows | Ratio, earnings windows | Ratio, other windows | Share of naive error in earnings windows |
|---|---|---|---|---|
| 5 days | 8% | **1.033** | 0.999 | 20% |
| 10 days | 17% | **1.037** | 0.994 | 31% |

The earnings windows are 8% and 17% of the windows but carry 20% and 31% of the naive guess's error. Moves are about 2.5 times larger around earnings, as expected.

### By ticker (both periods)

| Ticker | Ratio, earnings windows | Ratio, other windows |
|---|---|---|
| AAPL | 0.980 | 0.973 |
| AMZN | 0.991 | 0.993 |
| GOOGL | 1.009 | 0.990 |
| META | 1.006 | 1.004 |
| NFLX | 1.041 | 1.020 |
| **NVDA** | **1.175** | 0.990 |

The model does relatively worse in earnings windows for 5 of 6 tickers at 5 days, and 4 of 6 at 10 days.

### By holdout window

| Holdout start | Ratio, earnings windows | Ratio, other windows |
|---|---|---|
| 2024-12-04 | 1.007 | 1.012 |
| 2025-06-09 | 1.050 | 0.941 |
| 2025-12-08 | 1.016 | 0.984 |
| 2026-06-10 | 1.060 | 1.016 |

Earnings windows are worse than the other windows in 3 of the 4 holdouts, all but 2024-12-04. The model beats naive outside earnings in 2 of them, 2025-06-09 and 2025-12-08.

### The largest misses

These are the 8 runs with a holdout score above +2 (worse than naive by more than 2%). In the table, excess error is the model's squared error minus naive's, summed over windows.

| Ticker | Period | Holdout start | Holdout | Share of excess error from earnings windows |
|---|---|---|---|---|
| NFLX | 10 | 2026-06-10 | +5.73 | 44% |
| NVDA | 10 | 2026-06-10 | +3.31 | 46% |
| NFLX | 10 | 2025-06-09 | +3.21 | 88% |
| GOOGL | 10 | 2024-12-04 | +2.99 | none (earnings windows were better than naive) |
| NVDA | 5 | 2026-06-10 | +2.81 | 41% |
| NFLX | 5 | 2025-06-09 | +2.69 | 59% |
| GOOGL | 10 | 2026-06-10 | +2.46 | 86% |
| GOOGL | 5 | 2026-06-10 | +2.16 | 74% |

In 7 of the 8, earnings windows carry 41–88% of the excess error while making up only 8–17% of the windows.

## Findings

1. **Earnings windows are where the model loses to naive.** Its ratio is above 1 in earnings windows at both periods and in all 4 holdouts. Elsewhere it is below 1 at both periods, but in only 2 of the 4 holdouts.
2. **This is consistent with the model making a confident prediction just before a jump it can't foresee.** The model doesn't know an earnings release is due. A model that knew could learn to predict close to 0% just before earnings, which is the naive guess, and keep its small gain everywhere else. This is the main argument for a days-to-earnings input.
3. **NVDA has the strongest effect** (1.175). Without it, the ratio in earnings windows falls from 1.033 to 1.013 at 5 days and from 1.037 to 1.008 at 10 days. NFLX's large misses are concentrated around earnings too, but NFLX is also worse than naive outside them (1.020), so earnings features are unlikely to fix NFLX completely.
4. **Single runs are noisy, even with 3 seeds.** These runs use the same inputs, windows and seeds as ablation test 2's "− RSI" set, but they score a mean holdout of −0.09 against −0.35, differing by 0.60 per run on average. The only known changes are 5 more leading rows of training data, because RSI's 14-day warm-up no longer exists, and a fresh download. A change of 5 rows at the start of 5 years of data moves single runs by this much, so feature sets must always be compared in pairs on identical data, as here and in [feature test 1](feature_test_1.md). These 48 runs are the base for that test.

## Limitations

- **This is a diagnostic, not a feature test.** It shows where the errors are, not whether an input can reduce them.
- **Report times come from yfinance.** A report stamped 16:00 that actually came out before the open would be assigned to the wrong day. Most of these companies report after the close, so this affects few reports.
- **Earnings windows are few:** about 10 per ticker, period and holdout, so the per-ticker ratios are noisy.

## Reproduce

```
.venv/Scripts/python.exe code/grid_test.py --earnings-check   # ~1 h on 8 cores
```

Downloads are cached in `data_cache/` (not committed). Delete the folder to download fresh data, which will move the windows to later dates. Every run's scores are in [earnings_check_results.csv](earnings_check_results.csv), and every holdout window's errors and tag are in [earnings_check_windows.csv](earnings_check_windows.csv).
