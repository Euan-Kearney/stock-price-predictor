# Feature test 1: market, volatility and earnings inputs

**Short answer: none of the three new input groups helps on the holdout, so none is adopted. Two of them make it worse.**

- **Earnings** (days to and since the report, last EPS surprise): holdout worse by +0.66 ± 0.20 (3.3 standard errors), better than the base in only 13 of 48 pairs.
- **Market** (SPY return and the stock's residual return): worse by +0.51 ± 0.27.
- **Volatility** (log VIX, VIX/VIX3M): neutral, +0.08 ± 0.17, although it gives the best CV gain of any change tested so far (−0.29).

All three improve CV, and none carries that gain to the holdout. This is the CV–holdout gap from grid test 1 again: extra inputs give the model more to fit in the walk-forward folds, and that fit doesn't carry forward in time.

## Setup

| | |
|---|---|
| Tickers | META, AAPL, AMZN, NFLX, GOOGL, NVDA |
| Prediction periods | 5 and 10 days |
| Holdout windows | The 4 windows from [ablation test 2](ablation_test_2.md), 2024-12-04 to 2026-12-08 |
| Base | The current 10 inputs: the 48 runs from the [earnings check](earnings_check.md), on the same cached data |
| Hyperparameters, seeds | The defaults; seeds 42, 1 and 2 averaged, as `run_model` does |
| Data | Cached in `data_cache/`: daily bars from 2016-12-09 to 2026-12-08 for the tickers, SPY, ^VIX and ^VIX3M, and yfinance's earnings dates |
| Runs | 144 (3 groups × 6 tickers × 2 periods × 4 windows), 0 failures, ~2.8 h on 8 cores |

Each group is added to the current inputs on its own:

| Group | Columns | Built by | Idea |
|---|---|---|---|
| market | Market Return, Residual Return | `market_features` | Return of SPY, and the stock's return minus β × SPY's, with β over 60 days. Short-term reversal is documented to be strongest in this residual. |
| volatility | Log VIX, VIX/VIX3M | `volatility_features` | Market fear, and the VIX term structure, which goes above 1 in stress |
| earnings | Days To Earnings, Days Since Earnings (both capped at 30 trading days), Earnings Surprise | `earnings_features` | The [earnings check](earnings_check.md) found the model loses to naive around earnings. Report dates are known in advance. |

The feature functions are in [code/info.py](../code/info.py), and `DataInput` takes them through `extra_features`. Each column is built on the full 10-year download before the 5-year window is cut, so rolling features are complete from the first row of every window. The harness asserts that each feature set scores the same rows and windows as the base. Tests check that no feature at date *t* changes when any input after *t* does. Earnings surprises are only visible from the reaction day on.

### Adoption rule

The rule was fixed before any run, in `ADOPT_T` and `ADOPT_WIN_SHARE` in [code/grid_test.py](../code/grid_test.py). A group is adopted only if all of these hold:

- Δ holdout < 0;
- window-level t ≤ −2.5;
- it beats the base in at least 28 of 48 pairs;
- Δ is still negative with its largest single gain removed;
- Δ is negative at both periods.

## Results

As in the ablation tests, scores are RMSE in % relative to the naive last-close guess, so negative is better. **Δ** is the paired difference from the base over the 48 combinations of ticker, period and window. **Window-level t** first averages each holdout window over tickers and periods; positive means worse here.

| Features | CV mean | Holdout mean | Holdout median | Holdout beats naive | Holdout MAE | Direction hit rate | Δ CV | Δ holdout | Δ holdout MAE | Better than base | Window-level t | Median best epoch | Adopt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Base (current)** | -1.09 | -0.09 | -0.16 | 56% | -0.18 | 52.5% | — | — | — | — | — | 16.5 | — |
| + market | -1.11 | +0.42 | +0.33 | 42% | +0.54 | 50.1% | -0.03 | **+0.51 ± 0.27** | +0.72 | 17/48 | +2.3 | 19 | no |
| + volatility | **-1.37** | **-0.01** | -0.11 | 56% | -0.19 | **53.8%** | **-0.29** | +0.08 ± 0.17 | -0.00 | 25/48 | +0.4 | 12.5 | no |
| + earnings | -1.18 | +0.57 | +0.61 | 40% | +0.51 | 52.0% | -0.10 | **+0.66 ± 0.20** | +0.70 | 13/48 | +2.1 | 7 | no |

### By prediction period

| Features | Δ holdout, 5 days | Better, 5 days | Δ holdout, 10 days | Better, 10 days |
|---|---|---|---|---|
| + market | +0.53 ± 0.27 | 8/24 | +0.49 ± 0.47 | 9/24 |
| + volatility | -0.02 ± 0.20 | 14/24 | +0.18 ± 0.28 | 11/24 |
| + earnings | +0.62 ± 0.27 | 7/24 | +0.71 ± 0.31 | 6/24 |

### By holdout window

Each cell is the mean Δ holdout over the 6 tickers and both periods.

| Features | 2024-12-04 | 2025-06-09 | 2025-12-08 | 2026-06-10 |
|---|---|---|---|---|
| + market | -0.03 | +0.70 | +0.98 | +0.38 |
| + volatility | +0.16 | +0.36 | +0.31 | -0.52 |
| + earnings | +0.95 | +0.23 | +1.40 | +0.07 |

### By ticker

Each cell is the mean Δ holdout over both periods and all 4 windows.

| Features | AAPL | AMZN | GOOGL | META | NFLX | NVDA |
|---|---|---|---|---|---|---|
| + market | +1.90 | +0.28 | +1.71 | +0.14 | -0.85 | -0.14 |
| + volatility | +0.18 | +0.33 | +0.56 | +0.31 | -0.64 | -0.27 |
| + earnings | +0.95 | +0.61 | +0.62 | +0.67 | +1.32 | -0.20 |

## Findings

1. **Earnings inputs make the model reliably worse.**
   - The holdout is worse by +0.66 ± 0.20, at both periods, in all 4 holdout windows, and for 5 of 6 tickers. Only NVDA improves (−0.20), the ticker whose errors the earnings check found most concentrated around earnings.
   - The model stops training earlier (median best epoch 7, against 16.5) and still makes larger errors. It does not learn to predict close to 0% before reports, the behaviour the earnings check suggested would help.
   - A likely reason: Earnings Surprise and the two capped day counts stay nearly constant for weeks, so together they act as a label for each quarter. With about 1,000 training windows, the LSTM can use that label to memorise each quarter's returns. That fits the walk-forward folds (CV improves by 0.10) but doesn't carry forward in time. This is a hypothesis; the test doesn't isolate it.

2. **Market inputs make it worse too, with erratic results by ticker.** Δ is +0.51 ± 0.27, better in only 17 of 48 pairs. It helps NFLX (−0.85) but hurts AAPL (+1.90) and GOOGL (+1.71). The documented residual-reversal effect needs a cross-section of many stocks and a strategy built on it. Given to a single-stock LSTM as one more input, it doesn't show up.

3. **Volatility inputs are the only neutral group, and they show the CV–holdout gap most clearly.**
   - Volatility gives the best CV change of anything tested so far (−0.29, from −1.09 to −1.37), the best holdout direction hit rate (53.8%), and no holdout change (+0.08 ± 0.17, 25/48).
   - Its effect swings between windows: −0.52 in the most recent and +0.16 to +0.36 in the other three. That is a regime effect, not a stable gain.

4. **CV is not a reliable guide for choosing inputs.** All three groups improved CV, while two clearly hurt the holdout. Grid test 1 found the same for hyperparameters. Any future feature work should be judged on the holdout windows only.

5. **This confirms the ceiling, not the expected improvement.** Before the test, the expected outcome was 0–1 groups adopted and a holdout of about −0.5% to −0.9% if one passed. The result is the low end: nothing adopted, and the holdout stays at about −0.09%.

## Recommendations

1. **Don't add any of the three groups to `main.py`.** None meets the adoption rule, and two make the holdout worse by more than 2 standard errors.
2. **Don't test combinations of them.** The combined test was conditional on two or more groups passing.
3. **Feature test 2 (rates/credit and analyst revisions) goes ahead against the same base**, as planned. Expectations are lower now, because this model gets worse on the holdout when given extra inputs of any kind tested so far.
4. **If you return to earnings later, try one input that only matters near the report,** such as a single "report within the prediction period" flag. It can't label quarters the way slowly changing surprise and day counts can.

## Limitations

- **4 windows:** the window-level t has 3 degrees of freedom, and each window's 5-year history overlaps the next by 4.5 years.
- **Errors by window type were not kept,** so this test can't show whether the earnings inputs reduced errors in earnings windows while increasing them elsewhere.
- **VIX closes at 4:15pm New York time, 15 minutes after stocks.** The volatility inputs weren't lagged, so they include 15 minutes of after-hours information. That would only flatter the group, and it still didn't help.
- **One architecture:** a model that pools many tickers would have more data to learn cross-asset effects such as residual reversal. This test can't rule them out for such a model.

## Reproduce

```
.venv/Scripts/python.exe code/grid_test.py --earnings-check                        # the base, ~1 h on 8 cores
.venv/Scripts/python.exe code/grid_test.py --features market volatility earnings   # ~2.8 h on 8 cores
```

The groups are `FEATURE_ADDS` in [code/grid_test.py](../code/grid_test.py). Every run's raw scores are in [feature_test_1_results.csv](feature_test_1_results.csv). The data comes from `data_cache/`. Deleting that folder downloads fresh data, which moves the windows to later dates.
