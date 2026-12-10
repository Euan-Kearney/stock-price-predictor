# Volatility prediction: switching the LSTM's target

**Short answer: volatility is predictable where price wasn't, but the LSTM isn't the best model for it.** Volatility is how far a stock moves, whichever direction it goes.

- **Price:** on FAANG, the LSTM's error was 0.1% lower than a naive guess's, which is within noise.
- **Volatility, same inputs:** switching the target alone wasn't enough. The LSTM beat one naive guess by 3% but was 5% worse than the harder one.
- **Volatility, plus VIX and earnings inputs:** the LSTM beat both naive guesses, by 12% and 6%. Almost all of that gain came from the days around earnings reports.
- **Linear regression:** it beat the same two naive guesses by 25% and 20%. The LSTM's error was 19% higher than the regression's, even with VIX and earnings inputs.

**Recommendation: rescope the project to volatility, with the linear regression as the model to beat.**

## Setup

| | |
|---|---|
| Tickers | META, AAPL, AMZN, NFLX, GOOGL |
| Target | Volatility over the next 5 or 10 trading days |
| Holdout windows | The 4 windows of 126 trading days from [ablation test 2](ablation_test_2.md), 2024-12-04 to 2026-12-08 |
| History per window | 5 years ending at the window's end, from the same cached data as the price runs |
| Hyperparameters, seeds | The defaults; seeds 42, 1 and 2 averaged |
| Runs | 80 (2 input sets × 5 tickers × 2 periods × 4 windows), 0 failures, ~1.9 h on 8 cores |

**Price results for comparison.** These are the 40 FAANG runs from the [earnings check](earnings_check.md), which use the current 10 inputs. Every volatility run pairs with one that has the same ticker, period and holdout. NVDA is left out of both, so the price scores differ slightly from that document's.

**Measuring volatility.** Each day's volatility combines the overnight move with the day's open, high, low and close (the Garman-Klass estimate). This is less noisy than using closing prices alone.

**LSTM input sets:**
- **Current:** the 10 inputs of the price model, so the target is the only change.
- **Current + VIX and earnings:** adds the volatility and earnings groups from [feature test 1](feature_test_1.md).

**What the LSTM is compared with:**

| Model | Forecast |
|---|---|
| EWMA (naive) | A weighted average of past volatility that favours recent days |
| Average (naive) | The stock's average volatility in training. This is the harder naive guess to beat. |
| Regression, history only | Linear regression on volatility over the last 1, 5 and 22 days |
| Regression | The same, plus VIX and whether a report is due within the period |

Scores are RMSE in % relative to a comparison model, on the log of volatility. **Negative means lower error.** EWMA is adjusted for its average error in training, so the LSTM gets no credit for fixing a constant bias.

**Pass rule.** This was fixed before the full run, and is adapted from feature test 1. Against the harder naive guess, the LSTM needs a window-level t of −2.5 or lower, at least 24 of 40 wins, a lower error at both periods, and a gain that survives removing its best run.

## Results

### Price against volatility

Cells show the mean RMSE change, with runs won out of 40 in brackets. The ± is one standard error.

| Model | vs average volatility | Window-level t | vs EWMA | Passes |
|---|---|---|---|---|
| **Price LSTM**, vs its own naive guess (no price change) | −0.1% ± 0.3 (23) | −0.5 | — | **no** |
| **Volatility LSTM**, current inputs | +5.1% ± 2.5 (15) | +1.0 | −3.3% (30) | **no** |
| **Volatility LSTM**, + VIX and earnings | −5.8% ± 2.6 (27) | −6.7 | −12.3% (31) | **yes** |
| Regression, history only | −2.7% ± 1.7 (22) | −0.6 | −10.0% (36) | no |
| **Regression** | **−19.8% ± 2.2 (36)** | −5.9 | **−24.6% (36)** | **yes** |

The price and volatility rows measure error against different naive guesses, so compare how clearly each model beats its own guess rather than the exact percentages.

### By prediction period

Change against average volatility, or against no price change for the price LSTM. Wins are out of 20.

| Model | 5 days | 10 days |
|---|---|---|
| Price LSTM | −0.2% (12) | −0.1% (11) |
| Volatility LSTM, current inputs | +3.6% (7) | +6.6% (8) |
| Volatility LSTM, + VIX and earnings | −7.6% (15) | −3.9% (12) |
| Regression | **−20.3% (19)** | **−19.2% (17)** |

### By ticker

Same comparison, averaged over both periods.

| Model | AAPL | AMZN | GOOGL | META | NFLX |
|---|---|---|---|---|---|
| Price LSTM | −1.9% | −0.4% | −0.3% | +0.3% | +1.6% |
| Volatility LSTM, current inputs | +8.8% | +5.4% | −0.4% | +3.0% | +8.7% |
| Volatility LSTM, + VIX and earnings | +1.3% | −14.5% | −3.9% | −0.8% | −10.9% |
| Regression | −16.5% | −26.7% | −14.6% | −17.6% | −23.4% |

### LSTM against regression

| LSTM inputs | Regression | LSTM's error vs the regression's | LSTM wins |
|---|---|---|---|
| Current | History only | +7.8% | 6/40 |
| Current + VIX and earnings | With VIX and earnings | +18.7% | 5/40 |

### Around earnings

Change against EWMA, for holdout windows with and without an earnings reaction. Earnings windows are 8% of the 5-day windows and 17% of the 10-day ones.

| Model | Earnings, 5 days | Earnings, 10 days | Other, 5 days | Other, 10 days |
|---|---|---|---|---|
| Average volatility | −14.8% | −19.1% | +0.2% | −2.3% |
| LSTM, current inputs | −3.5% | −7.4% | −1.9% | −2.7% |
| LSTM, + VIX and earnings | −37.1% | −32.8% | −1.9% | −3.2% |
| Regression | **−52.6%** | **−44.7%** | **−13.5%** | **−15.4%** |

### As a price range

A volatility forecast can be turned into a price range. These ranges were set to hold 80% of returns in training, and the table shows how many holdout returns they held. Closer to 80% is better.

| Range | All windows, 5 days | All windows, 10 days | Earnings, 5 days | Earnings, 10 days |
|---|---|---|---|---|
| Fixed width | 79.5% | 79.4% | 40.5% | 52.2% |
| LSTM, + VIX and earnings | 80.7% | 81.6% | 61.5% | 72.0% |
| Regression | 80.4% | 82.6% | **78.0%** | **82.8%** |

## Findings

1. **Volatility can be predicted from this data, and price couldn't.** The price LSTM beat its naive guess in 23 of 40 runs, close to chance. The regression beat the harder volatility guess in 36 of 40, for all 5 tickers and in all 4 holdouts.

2. **Changing the target isn't enough without the right inputs.** With the current inputs, the LSTM did worse than simply using each stock's average volatility. Those inputs say nothing about upcoming earnings or market-wide fear.

3. **The inputs that failed for price work for volatility.** On FAANG, adding earnings inputs to the price LSTM made it worse by 0.8 points, and adding VIX by 0.2. Adding both cut the volatility LSTM's error by 9%. A report date tells you a big move is likely, but not which way it will go.

4. **The LSTM's gain is nearly all from earnings.** In other windows it beat EWMA by only 2–3%, and did no better than average volatility. Most of its gain also came from AMZN and NFLX. It passes the rule, but it isn't a good all-round volatility model.

5. **The regression is the better model.** It won 35 of 40 runs against the LSTM with VIX and earnings inputs. Even without those inputs on either side, it won 34 of 40. With about 1,000 training windows per stock, a regression with a handful of inputs has less room to fit noise.

6. **Forecasts are better, not precise.** The regression's typical miss is still a factor of about 1.3, against 1.4 for the LSTM and 1.4–1.5 for average volatility. The clearest practical gain is around earnings, where a fixed-width 80% range held only 41–52% of returns and the regression's held 78–83%.

## Recommendations

1. **Rescope the project to volatility.** Show a likely price range instead of a single predicted price.
2. **Use the linear regression as the model to beat.** It's also more accurate and much faster to train.
3. **Give the LSTM one more test, with the regression's own inputs.** The regression gets ready-made volatility averages, while the LSTM has to work them out. If the LSTM still loses, ship the regression.
4. **Keep data from 2026-12-09 onward for a final check,** because these holdouts have now guided several decisions.

## Limitations

- **The LSTM's lead over average volatility depends on how volatility is measured.** Measured from closing prices alone, its 5-day lead shrinks and its 10-day lead disappears. The regression's lead shrinks but holds at both periods.
- **4 windows:** their training histories overlap, and the five stocks tend to move together, so the 40 runs aren't independent.
- **The regression's inputs were first tried on these same holdouts,** so its scores may be slightly optimistic.
- **Report dates are treated as known in advance.** Companies usually confirm them weeks ahead, but sometimes move them.
- **The regression's earnings input is more direct.** It's told whether a report falls within the period, while the LSTM gets a count of days to the report.
- **The LSTM's settings were tuned for price.** The only adjustment was dividing the volatility target by 10, so its size matches the price target's. Other settings might suit volatility better.
- **Earnings and VIX were tested separately on price, but together on volatility.**

## Reproduce

```
.venv/Scripts/python.exe code/volatility_test.py             # ~1.9 h on 8 cores
.venv/Scripts/python.exe code/volatility_test.py --summary   # reprint the summary from the saved results
```

Every run's scores are in [volatility_prediction_results.csv](volatility_prediction_results.csv), and every forecast is in [volatility_prediction_windows.csv](volatility_prediction_windows.csv). The data comes from `data_cache/`. Deleting that folder downloads fresh data, which moves the windows to later dates.
