# Ablation test 2: confirming the RSI and moving-average drops

**Short answer: dropping RSI is confirmed as an improvement. Dropping the moving averages is weaker, and dropping both does no better than dropping RSI alone.** Without RSI, holdout RMSE improves by 0.61 ± 0.19 points against the full feature set. The model beats the full set in 33 of 48 comparisons, at both prediction periods, in at least 3 of the 4 holdout windows at each period, and for 4 of the 6 tickers, with the other 2 unchanged. **Recommendation: remove RSI from the model's inputs and keep everything else.** Even after this change the model barely beats the naive guess. It is a small improvement, not new predictive skill.

This test follows up on [ablation test 1](ablation_test_1.md). That test used one holdout window and found no feature group with measurable value. Dropping RSI or the moving averages gave the most consistent gains, but neither result was clearly bigger than the noise.

## Setup

| | |
|---|---|
| Tickers | META, AAPL, AMZN, NFLX, GOOGL, NVDA |
| Prediction periods | 5 and 10 days |
| Holdout windows | 4 non-overlapping windows of 126 trading days (~6 months), covering 2024-12-04 to 2026-12-08 |
| History per window | The 1254 trading days (5 years) ending at the window's end, the same amount `main.py` uses |
| Data | One 10-year download per ticker, ending 2026-12-08 |
| Hyperparameters | The defaults, unchanged: lookback multiplier 6, hidden size 32, 2 layers, dropout 0.25, learning rate 0.01, 4 folds, MSE loss, 100-epoch cap |
| Seeds | 42, 1 and 2, averaged inside each run, exactly as `run_model` does |
| Runs | 192 (4 feature sets × 6 tickers × 2 periods × 4 windows), 0 failures, 32 CPU-hours (~4.1 h on 8 cores) |

| Window | Holdout dates | Training and CV history |
|---|---|---|
| 1 | 2024-12-04 to 2025-06-06 | 2020-06-11 to 2024-12-03 |
| 2 | 2025-06-09 to 2025-12-05 | 2020-12-09 to 2025-06-06 |
| 3 | 2025-12-08 to 2026-06-09 | 2021-06-11 to 2025-12-05 |
| 4 | 2026-06-10 to 2026-12-08 | 2021-12-09 to 2026-06-09 |

Window 4 is the holdout window from ablation test 1. For the full, no-RSI and no-moving-average sets, 14 of the 18 runs at 5 days repeat test 1's scores exactly. The other 4 differ by up to 1.35 points because yfinance returned slightly different prices on the second download (see grid test 1's reproducibility note).

Each run follows the same steps as `holdout_test` in `main.py`, on the history that ends at its window's end:

1. `walk_forward` picks the epoch count on the history before the holdout. Its fold scores give the **CV** score.
2. One model per seed is trained on all windows before the holdout. Their averaged predictions are tested on the holdout windows, which gives the **holdout** score.

Both scores are RMSE in % relative to the naive last-close guess. **Negative means the model beats the naive guess.**

| Feature set | Columns dropped | Inputs |
|---|---|---|
| Full (current) | none | 11 |
| − moving averages | SMA 5/Close, SMA 10/Close, EMA 10/Close | 8 |
| − RSI | RSI | 10 |
| − both | all four of the above | 7 |

## Results

In the tables:

- **Δ vs full** is the mean paired difference over the 48 combinations of ticker, period and window, with its standard error after the ±. Negative means the smaller feature set did better.
- **Better than full** counts the pairs where the smaller set's holdout score beats the full set's.
- **Window-level t** treats each holdout window as one sample, averaged over tickers and periods. This allows for the tickers within one window being correlated, so it is the stricter test. With 4 windows, t ≈ 3.2 is the 5% threshold.

| Features | CV mean | Holdout mean | Holdout median | Holdout beats naive | Holdout MAE | Direction hit rate | Δ CV vs full | Δ holdout vs full | Δ holdout MAE vs full | Better than full | Window-level t | Median best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Full (current)** | -1.01 | +0.26 | +0.13 | 46% | +0.24 | 51.5% | — | — | — | — | — | 8 |
| − moving averages | -1.08 | -0.10 | -0.09 | 54% | -0.12 | 52.7% | -0.06 ± 0.06 | -0.36 ± 0.17 | -0.36 ± 0.19 | 26/48 | 1.6 | 8.5 |
| **− RSI** | **-1.11** | **-0.35** | -0.09 | 54% | **-0.40** | **53.6%** | -0.10 ± 0.07 | **-0.61 ± 0.19** | **-0.63 ± 0.22** | **33/48** | **3.0** | 16 |
| − both | -1.08 | +0.23 | -0.00 | 50% | +0.29 | 50.5% | -0.06 ± 0.07 | -0.03 ± 0.32 | +0.05 ± 0.38 | 28/48 | 0.2 | 23 |

### By prediction period

| Features | Δ holdout, 5 days | Better, 5 days | Δ holdout, 10 days | Better, 10 days |
|---|---|---|---|---|
| − moving averages | -0.40 ± 0.24 | 16/24 | -0.32 ± 0.25 | 10/24 |
| − RSI | **-0.55 ± 0.23** | **18/24** | **-0.68 ± 0.32** | 15/24 |
| − both | +0.21 ± 0.54 | 12/24 | -0.28 ± 0.34 | 16/24 |

### By holdout window

Each cell is the mean Δ holdout against the full set over the 6 tickers. Negative means the smaller set did better.

| Features | Period | Window 1 | Window 2 | Window 3 | Window 4 |
|---|---|---|---|---|---|
| − moving averages | 5 | +0.15 | -0.86 | -0.56 | -0.32 |
| − moving averages | 10 | +0.36 | +0.08 | -0.49 | -1.23 |
| − RSI | 5 | -0.33 | -0.94 | -0.70 | -0.22 |
| − RSI | 10 | +0.29 | -0.62 | -0.72 | -1.65 |
| − both | 5 | +0.17 | **+1.33** | -0.35 | -0.32 |
| − both | 10 | -0.28 | -0.43 | -0.32 | -0.07 |

The full set's own holdout means by window, for reference:

| Period | Window 1 | Window 2 | Window 3 | Window 4 |
|---|---|---|---|---|
| 5 days | +0.42 | +0.11 | +0.16 | +0.38 |
| 10 days | +0.46 | -0.85 | -0.17 | +1.59 |

### By ticker

Each cell is the mean Δ holdout against the full set over both periods and all 4 windows.

| Features | AAPL | AMZN | GOOGL | META | NFLX | NVDA |
|---|---|---|---|---|---|---|
| − moving averages | -0.67 | -0.32 | -0.06 | -0.05 | -0.94 | -0.11 |
| − RSI | -1.14 | -0.34 | -0.41 | -0.04 | -1.76 | +0.01 |
| − both | -0.14 | +0.38 | -1.04 | +0.11 | -0.69 | +1.18 |

## Findings

1. **Dropping RSI is a real improvement, though a small one.**
   - The holdout improves by -0.61 ± 0.19 (3.2 standard errors over the 48 pairs), and MAE improves by about the same amount. The direction of the change matches ablation test 1, which used one window.
   - It improves holdout RMSE at both periods: in all 4 windows at 5 days, and in 3 of 4 at 10 days. It helps 4 of the 6 tickers and leaves META and NVDA unchanged (-0.04 and +0.01).
   - It is not driven by one result. Without its largest single gain (NFLX, window 2, 5 days, -4.78), the Δ is still -0.52 ± 0.18.
   - The stricter window-level test gives t = 3.0, just under the 5% threshold for 4 windows. The evidence is good but not conclusive.
   - CV agrees (-0.10 ± 0.07), so removing RSI does not shift the CV gap either way.
   - The one miss is window 1 at 10 days, where dropping RSI is slightly worse (+0.29). Dropping the moving averages is worse there too (+0.36). This window has the oldest training data.

2. **Dropping the moving averages helps less, and less consistently.**
   - The mean Δ is -0.36 ± 0.17, but the model beats the full set in only 26 of 48 pairs, about as often as chance. The mean comes from a few large gains, mostly on NFLX and AAPL.
   - It is worse than the full set in window 1 at both periods, and the window-level t is 1.6. This is not enough evidence to remove three inputs.

3. **Dropping both is no better than dropping RSI alone.**
   - The mean Δ is -0.03 ± 0.32. A single run explains most of the difference: NVDA in window 2 at 5 days scored +10.1 points worse than the full set. Without it, the Δ is -0.25 ± 0.24, still smaller than for RSI alone.
   - With only 7 inputs, the model trains for longer (median best epoch 23, against 8 for the full set) and is the most erratic of the four sets per ticker: NVDA +1.18, AMZN +0.38, GOOGL -1.04.
   - Removing the moving averages on top of RSI takes away the gain rather than adding to it. A likely reason is that once RSI is gone, the moving averages become the model's main summary of recent momentum.

4. **No feature set predicts direction.** The direction hit rate is 50.5–53.6%. In these holdouts, the move was up in 52% of windows on average, and in 59–62% of them in window 2. Always guessing "up" would do about as well as any feature set. This is the same result as every earlier test.

5. **The model still barely beats the naive guess.** The full set's mean holdout is +0.26 (worse than naive), and it beats naive in 46% of cases. Without RSI the mean is -0.35, and it beats naive in 54% of cases. The change moves the model from slightly worse than naive to slightly better. It doesn't give it real predictive skill.

## Recommendations

1. **Remove RSI from the model's inputs.** This is the only feature change with consistent evidence across windows, periods and tickers. It also makes `calculate_rsi` and its tests unused, so they can be deleted. The change goes in `DataInput.get_data` in [code/info.py](../code/info.py).
2. **Keep the moving averages.** The gain from dropping them is half the size, with no majority of wins, and they appear to matter once RSI is gone.
3. **Don't expect more from reshuffling these features.** Across hyperparameters, losses and two ablation tests, the best result is a model about 0.3% better than naive in RMSE, with no directional skill. As ablation test 1 recommended, new information (market or sector index returns, earnings dates, volatility indices) is the more promising next step.

## Limitations

- **4 windows:** the window-level test has only 3 degrees of freedom, so a t of 3.0 is borderline. More windows, going further back, would firm this up.
- **5- and 10-day periods only:** the 20- and 30-day periods were left out because each one alone would double the ~4-hour runtime. Test 1 covered 1 and 5 days in window 4, and RSI was the best drop there too.
- **The data ends on 2026-12-08:** the 10-day half was run after the 5-day half, with its data cut off at the same date, so both halves score the same windows.
- **The windows share training data:** each window's 5-year history overlaps the next by 4.5 years, so the windows are not fully independent.

## Reproduce

```
.venv/Scripts/python.exe code/grid_test.py --confirm   # ~4 h on 8 cores
```

The feature sets, periods and windows are `CONFIRM_DROPS`, `CONFIRM_PERIODS` and `CONFIRM_WINDOWS` in [code/grid_test.py](../code/grid_test.py). This test ran the two periods separately, with the data cut off at 2026-12-08. A rerun of the command will download data up to the day it runs, so its windows will be later. Every run's raw scores are in [ablation_test_2_results.csv](ablation_test_2_results.csv).

RSI has since been removed from the model's inputs, because of [ablation test 2](ablation_test_2.md), so a rerun of this command no longer tests it.
