# Feature test 2: rates/credit and analyst inputs

**Short answer: neither group helps on the holdout, so neither is adopted.**

- **Analyst revisions** make the holdout worse by +0.71 ± 0.33, better than the base in only 18 of 48 pairs.
- **Rates and credit** are neutral on the holdout (+0.16 ± 0.34) but give the largest CV gain of any change tested so far (−0.61).

With [feature test 1](feature_test_1.md), all five new input groups have now been tested. None improves the holdout. Every one improves CV, and three make the holdout worse. **The model's inputs stay as they are.**

## Setup

The setup is the same as in [feature test 1](feature_test_1.md):

- the same 4 holdout windows, 6 tickers and 5- and 10-day periods;
- the same base: the 48 runs of the current 10 inputs from the [earnings check](earnings_check.md);
- the same cached data;
- the same adoption rule, fixed before any run.

Feature test 1 adopted nothing, so each group is added to the current inputs on its own. That makes 96 runs, 0 failures, ~2 h on 8 cores.

| Group | Columns | Built by | Idea |
|---|---|---|---|
| rates | 10Y Change 20d (^TNX), Curve Slope (^TNX − ^IRX), Credit 20d (HYG 20-day return − IEF's) | `rates_features` | Daily macro conditions: rate moves, the yield curve and credit stress. Changes rather than levels where possible, so the scaler fitted on training years still covers later ones. |
| analyst | Net Upgrades 20d, Net Target Revisions 20d | `analyst_features` | Upgrades minus downgrades, and the share of price-target changes that were raises minus the share that were lowers, over the last 20 trading days. Events count from the next trading day, because yfinance's timestamps have no timezone. |

**Two data issues shaped the analyst group:**
- Actual rating changes are rare. AMZN had 5 upgrades and 4 downgrades in 6 years, so price-target revisions carry most of the signal.
- Yahoo's coverage roughly doubled in 2022, so the revisions column uses a share rather than raw counts, which would drift over time. META's history only starts in 2021-05, so in its two oldest windows the 5-year history is partly empty.

Monthly macro data (CPI, unemployment, PMI) was left out on purpose. Five years gives only about 60 values, and using it correctly would mean aligning each value to its release date and its first-published version.

## Results

As before, scores are RMSE in % relative to naive, so negative is better. Δ is paired against the base, and a positive window-level t means worse.

| Features | CV mean | Holdout mean | Holdout median | Holdout beats naive | Holdout MAE | Direction hit rate | Δ CV | Δ holdout | Δ holdout MAE | Better than base | Window-level t | Median best epoch | Adopt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Base (current)** | -1.09 | -0.09 | -0.16 | 56% | -0.18 | 52.5% | — | — | — | — | — | 16.5 | — |
| + rates | **-1.69** | +0.07 | -0.07 | 52% | +0.23 | 52.0% | **-0.61** | +0.16 ± 0.34 | +0.41 | 20/48 | +0.3 | 10 | no |
| + analyst | -1.16 | +0.62 | +0.25 | 42% | +0.27 | 51.0% | -0.08 | **+0.71 ± 0.33** | +0.45 | 18/48 | +1.6 | 6 | no |

### By prediction period

| Features | Δ holdout, 5 days | Better, 5 days | Δ holdout, 10 days | Better, 10 days |
|---|---|---|---|---|
| + rates | +0.24 ± 0.40 | 9/24 | +0.09 ± 0.57 | 11/24 |
| + analyst | +0.98 ± 0.52 | 7/24 | +0.43 ± 0.42 | 11/24 |

### By holdout window

Each cell is the mean Δ holdout over the 6 tickers and both periods.

| Features | 2024-12-04 | 2025-06-09 | 2025-12-08 | 2026-06-10 |
|---|---|---|---|---|
| + rates | +1.28 | -1.07 | +0.80 | -0.36 |
| + analyst | +1.22 | +0.46 | +1.60 | -0.44 |

### By ticker

| Features | AAPL | AMZN | GOOGL | META | NFLX | NVDA |
|---|---|---|---|---|---|---|
| + rates | +0.08 | +1.80 | -0.08 | +0.54 | -1.28 | -0.09 |
| + analyst | +0.62 | +0.51 | +1.77 | +0.05 | +1.55 | -0.27 |

## Findings

1. **Analyst revisions make the model worse.**
   - Δ holdout is +0.71 ± 0.33, worse at both periods and in 3 of 4 windows.
   - The missing META history doesn't explain it. Without META's two oldest windows, Δ is still +0.73 ± 0.35 (17 of 46 better).
   - The model stops training earlier (median best epoch 6) and still makes larger errors. That matches the earnings inputs in feature test 1. Like Earnings Surprise, a 20-day count of revisions changes slowly and is easy to memorise.

2. **Rates and credit show the CV–holdout gap at its largest.**
   - CV improves by −0.61, from −1.09 to −1.69. That is the biggest CV change in any test of this project, twice the volatility group's.
   - On the holdout it is neutral and swings hard by window: −1.07 in one, +1.28 in another.
   - Macro conditions differ by regime, and each walk-forward fold's test block shares a regime with its recent training data, so the model can fit them there. The 6-month holdout windows test it on the next regime, where that fit doesn't hold.

3. **Across all five groups, a CV gain doesn't mean a holdout gain.**

   | Group | Δ CV | Δ holdout |
   |---|---|---|
   | rates | **-0.61** | +0.16 ± 0.34 |
   | volatility | -0.29 | +0.08 ± 0.17 |
   | earnings | -0.10 | **+0.66 ± 0.20** |
   | analyst | -0.08 | **+0.71 ± 0.33** |
   | market | -0.03 | **+0.51 ± 0.27** |

   Every group improves CV, and none improves the holdout. The two with the biggest CV gains are the two that are neutral on the holdout, but five groups are too few to tell whether a bigger CV gain means less harm. Input choices must be made on the holdout windows.

## Conclusion of the feature research

The research proposed new information, rather than new transforms of the stock's own prices, as the most promising route. Five groups of new information were tested: market, volatility, earnings, rates/credit and analyst. None improves this model's holdout, so **the current 10 inputs stay unchanged**, at a holdout of about −0.09% and CV of −1.09% against naive on these windows.

Before the tests, the expected outcome was 0–1 groups adopted, and a holdout of −0.5% to −0.9% if one passed. The result is the lower end of that range.

The consistent pattern is that each extra input makes the model fit the walk-forward folds better and later periods no better or worse. With about 1,000 overlapping training windows per ticker, this single-stock LSTM doesn't have enough data to learn weak relationships without also learning noise. The limit is the amount of data, not a lack of inputs.

## Recommendations

1. **Don't add either group to `main.py`.**
2. **Stop adding inputs to this model.** Five groups of new information and the earlier ablations all point the same way.
3. **Next, increase the amount of data rather than the number of inputs.** Training one model on all tickers together gives several times the windows, and it is how the published cross-sectional results are obtained. If you try it, test residual reversal again then, because that effect only exists across many stocks.
4. **Judge future changes on the holdout windows, not CV.** Consider removing walk-forward CV from the printed summary, or label it clearly as optimistic.

## Limitations

- **4 windows,** overlapping in training history, as in feature test 1.
- **The analyst data comes from Yahoo** through yfinance, with incomplete early history for META and timestamps without a timezone.
- **^TNX and ^IRX are yfinance index quotes,** not official Treasury yields. HYG − IEF stands in for a true credit spread.
- **One model and one hyperparameter set.** The groups might help a model with more data or stronger regularisation.

## Reproduce

```
.venv/Scripts/python.exe code/grid_test.py --earnings-check                                       # the base, ~1 h
.venv/Scripts/python.exe code/grid_test.py --features rates analyst --out feature_test_2_results.csv   # ~2 h on 8 cores
```

Every run's raw scores are in [feature_test_2_results.csv](feature_test_2_results.csv). The data comes from `data_cache/`. Deleting that folder downloads fresh data, which moves the windows to later dates.
