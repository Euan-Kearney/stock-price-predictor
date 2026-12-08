# Grid test 1: hyperparameter tuning

**Short answer: none of the hyperparameter changes tested reliably beats the current defaults, so keep them.** The more important finding is about evaluation. The walk-forward score that `main.py` prints says the model beats the naive last-close guess in 96% of cases. On 6 months of data that no choice ever saw, the same pipeline beats the naive guess in only 33% of cases. Every config tested shows this gap.

A follow-up test of the training loss function ([Loss functions](#follow-up-loss-functions)) found the same pattern. MAE and Huber losses perform no differently from MSE, so keep MSE. Under every loss, the model predicts the direction of the move correctly only about 50% of the time on the holdout, which is no better than a coin flip.

## Setup

| | |
|---|---|
| Tickers | META, AAPL, AMZN, NFLX, GOOGL, NVDA |
| Prediction periods | 1, 5, 10, 20 days (30 was left out because runs grow with the lookback; see Limitations) |
| Data | 5 years of daily bars, 2021-12-08 to 2026-12-07 (1254 rows per ticker) |
| Holdout | The last 126 trading days (2026-06-09 to 2026-12-07), removed before any tuning |
| Epoch cap | 100 (`main.py` uses 200; only 5 of 360 runs reached 100) |
| Runs | 360: 336 in stage 1 and 24 in stage 2, 0 failures, 3h13m on 8 CPU cores |

Each run reproduces the real pipeline on the history before the holdout:

1. `walk_forward` picks the epoch count. Its fold scores give the **CV** score.
2. A final model is trained on every window before the holdout, as `run_model` does. It is then tested on the windows whose targets all fall in the holdout. This gives the **holdout** score.

Both scores are the model's RMSE as a percentage relative to the naive guess (every future day equals the last close). **Negative means the model is better than the naive guess.** Every score is averaged over the 24 combinations of ticker and prediction period.

**Stage 1** changes one hyperparameter at a time from the defaults (lookback multiplier 6, hidden size 32, 2 layers, dropout 0.25, learning rate 0.01, 4 folds, seed 42). One run changes only the seed, to measure noise.

**Stage 2** combines the stage 1 winners. The winners were chosen by CV score, except the fold count, which was chosen by holdout score because changing the fold count changes which windows CV tests on.

## Results

In the table:

- **Δ vs baseline** is the mean paired difference over the 24 ticker/period combinations, with its standard error after the ±.
- **Holdout beats naive** is the share of the 24 combinations where the model's holdout score is negative.
- **s/run** is the average time in seconds for one run (one ticker and period).

| Config | CV mean | Holdout mean | Holdout median | Holdout beats naive | Δ CV vs baseline | Δ holdout vs baseline | Median best epoch | s/run |
|---|---|---|---|---|---|---|---|---|
| **baseline (defaults)** | -1.68 | +0.93 | +0.43 | 33% | — | — | 22 | 245 |
| seed = 1 (noise check) | -1.41 | +2.44 | +0.97 | 33% | +0.28 ± 0.16 | +1.50 ± 1.61 | 14 | 232 |
| folds = 2 | **-2.00** | +0.65 | +0.19 | 46% | -0.32 ± 0.38 | -0.29 ± 0.37 | 17 | 156 |
| folds = 6 | -1.49 | +1.67 | +0.76 | 42% | +0.19 ± 0.19 | **+0.74 ± 0.27** | 17 | 305 |
| lookback multiplier = 3 | -1.44 | +1.24 | +0.58 | 38% | +0.24 ± 0.25 | +0.31 ± 0.56 | 17 | 124 |
| lookback multiplier = 10 | -1.69 | +1.36 | +0.23 | 38% | -0.01 ± 0.12 | +0.43 ± 0.50 | 13 | 378 |
| hidden size = 16 | -1.24 | +0.57 | +0.60 | 42% | +0.44 ± 0.22 | -0.36 ± 0.48 | 20 | 109 |
| hidden size = 64 | -1.50 | **+0.44** | -0.04 | 54% | +0.18 ± 0.19 | -0.49 ± 0.44 | 34 | 587 |
| layers = 1 | -1.33 | +0.46 | +0.38 | 46% | +0.35 ± 0.18 | -0.47 ± 0.41 | 19 | **86** |
| layers = 3 | -1.37 | +0.75 | +0.18 | 46% | +0.31 ± 0.22 | -0.18 ± 0.48 | 37 | 403 |
| dropout = 0 | -1.52 | +1.08 | +0.21 | 46% | +0.16 ± 0.14 | +0.14 ± 0.68 | 17 | 222 |
| dropout = 0.5 | -1.56 | +0.87 | +0.19 | 46% | +0.12 ± 0.10 | -0.06 ± 0.50 | 21 | 242 |
| learning rate = 0.001 | **-0.85** | +0.73 | **-0.02** | **58%** | **+0.83 ± 0.26** | -0.20 ± 0.39 | 23 | 250 |
| learning rate = 0.03 | -1.31 | +0.74 | +0.86 | 38% | +0.37 ± 0.21 | -0.20 ± 0.41 | 19 | 262 |
| stage 2: folds 2 + lookback 10 | -1.92 | +1.52 | +0.26 | 42% | -0.24 ± 0.39 | +0.58 ± 0.69 | 24 | 243 |

### Baseline by prediction period

| Period (days) | 1 | 5 | 10 | 20 |
|---|---|---|---|---|
| CV | -0.56 | -1.26 | -1.85 | -3.06 |
| Holdout | +1.54 | +0.35 | +1.65 | +0.19 |
| Naive holdout RMSE (% of price) | 2.62 | 4.20 | 5.55 | 7.33 |

### By ticker

The holdout row is the baseline config. The last row is over all 15 configs (60 runs per ticker).

| | AAPL | AMZN | GOOGL | META | NFLX | NVDA |
|---|---|---|---|---|---|---|
| Baseline holdout | -1.73 | -1.80 | +3.70 | +0.04 | +3.34 | +2.06 |
| Share of all runs where the holdout beats naive | 82% | 73% | 5% | 77% | 8% | 13% |

## Findings

1. **CV overstates the model's skill.**
   - In the baseline, CV says the model is 1.7% better than naive and wins in 96% of cases. On the holdout it is 0.9% worse and wins in 33%.
   - Every config shows the same gap, so the cause is the evaluation, not the hyperparameters.
   - The likely cause is that `walk_forward` picks the epoch whose test-fold loss is lowest. The CV figure is therefore the best of up to 100 noisy readings on the same test data. The existing `shortcut:` comment in `walk_forward` names this risk, and the grid shows it is large.
   - A regime change in the holdout period may add to the gap. One holdout window cannot separate the two causes.

2. **Seed noise is as large as any hyperparameter effect.**
   - Changing only the seed (42 → 1) moved the mean CV score by +0.28 and the mean holdout score by +1.50.
   - In one case (META, 5 days) the holdout score went from +0.1% to +37%, even though walk-forward picked almost the same epoch count (58 instead of 59). The new starting weights alone were enough to change the final model's predictions.
   - Every Δ in the table except two is within about 2 standard errors of zero, and all are smaller than the seed effect on the holdout.

3. **The stage 1 "winners" were noise, and combining them did not help.**
   - 2 folds (-0.32 ± 0.38 on CV) and a lookback multiplier of 10 (-0.01 ± 0.12) are not distinguishable from the baseline.
   - Together in stage 2 they scored -0.24 ± 0.39 on CV and +0.58 ± 0.69 (worse) on the holdout.

4. **Two changes are reliably worse:**
   - **6 folds:** worse on the holdout by +0.74 ± 0.27, and worse in 79% of cases.
   - **Learning rate 0.001:** worse on CV by +0.83 ± 0.26, and worse in 79% of cases. However, it has the best holdout median (-0.02) and win rate (58%), because a slower learner predicts returns close to 0%, which is close to the naive guess. Where the model has no real skill, staying close to naive helps.

5. **The ticker matters more than any hyperparameter.**
   - AAPL, AMZN and META beat naive on the holdout in 73–82% of runs.
   - GOOGL, NFLX and NVDA beat it in only 5–13%, whatever the config.

6. **The model often barely trains.**
   - 82 of 336 stage-1 runs (24%) picked epoch 1–3, where the model's output is close to its initial near-zero return, which is close to the naive guess.
   - The median best epoch is 19, and only 5 of 360 runs reached the 100-epoch cap.
   - The 200-epoch budget in `main.py` is about twice what is ever used.

7. **Smaller models are much cheaper at no measurable holdout cost.**
   - 1 layer runs 2.8× faster than the baseline (86 s vs 245 s) and hidden size 16 runs 2.2× faster.
   - Neither is worse on the holdout (-0.47 ± 0.41 and -0.36 ± 0.48), but both are slightly worse on CV (+0.35 ± 0.18 and +0.44 ± 0.22).
   - With 1 layer, PyTorch ignores the dropout setting because there is no gap between layers to apply it to.

## Recommendations

1. **Keep the current defaults.** No change has evidence behind it.
2. **Lower the epoch cap from 200 to 100.** This halves walk-forward time without changing results.
3. **Fix the evaluation before tuning further.** Have `run_model` report a final test block that epoch selection never sees, like this grid's holdout. Otherwise the "beats the naive guess in N of 4 folds" line will keep overstating the model's skill, and any future tuning will be chasing noise.
4. **In future grids, average over at least 3 seeds and several holdout windows.** With one seed and one window, no effect below about 1.5 points can be detected.
5. **Look outside the hyperparameters for improvements.** The model's best results come from staying close to the naive guess. Size, depth and dropout barely matter, so changes to features, targets or the loss function are more promising.

## Limitations

- **One-at-a-time sweep:** interactions between hyperparameters were only tested for the two stage-1 winners.
- **One seed per config:** finding 2 shows how much this limits precision.
- **One shared holdout window:** all six tickers' holdout windows cover the same 6 months, so they are correlated rather than 6 independent tests.
- **30-day period excluded:** runs grow with the lookback (6 × the period), and the 30-day period would have roughly doubled the runtime. To include it, add 30 to `PERIODS` in the script.
- **Epoch cap:** set to 100 instead of 200 to save time. Only 5 runs reached it, so this had little effect.

## Follow-up: loss functions

This test changes only the training loss and the ticker:

- **Hyperparameters:** the defaults, since the grid above found nothing better.
- **Prediction period:** fixed at 5 days.
- **Seeds:** 3 (42, 1 and 2), so each loss gets 18 runs (6 tickers × 3 seeds), 72 runs in total.
- **Runtime:** about 20 minutes, with 0 failures.

The scoring is unchanged from the grid above:

- **Epoch selection and RMSE scores** always use MSE on the test windows, so a loss can't win just by being scored on its own terms.
- **Two extra holdout metrics** were added, so MSE isn't favoured by MSE-based scoring:
  - **Holdout MAE:** mean absolute error relative to naive, in %.
  - **Direction:** how often the predicted move from the last close to day 5 has the right sign.

The losses tested:

| Loss | What it does |
|---|---|
| MSE (current) | Squared error. Large misses dominate. |
| MAE | Absolute error. Robust to outliers; predicts the median move. |
| Huber, δ = 1 | Squared below a 1% error, absolute above it. |
| Huber, δ = 3 | Squared below a 3% error, absolute above it. A typical 5-day move is about 4%. |

### Results (5-day period, mean over 6 tickers × 3 seeds)

In the table, "beats naive" is the share of the 18 runs with a negative score, and "Δ vs MSE" is the mean paired difference over the 18 ticker/seed pairs, with its standard error.

| Loss | CV | Holdout | Holdout median | Holdout beats naive | Holdout MAE | Direction hit rate | Δ holdout vs MSE | Median best epoch |
|---|---|---|---|---|---|---|---|---|
| **MSE** | -1.22 | +0.65 | +0.69 | 33% | +0.60 | 48.9% | — | 29 |
| MAE | -1.24 | +1.06 | +0.35 | 50% | +1.01 | 50.9% | +0.41 ± 0.74 | 27 |
| Huber, δ = 1 | -1.10 | +0.70 | +0.21 | 44% | +0.63 | 49.9% | +0.05 ± 0.53 | 17 |
| Huber, δ = 3 | -1.19 | +0.61 | +1.30 | 44% | +0.60 | 49.3% | -0.04 ± 0.33 | 20 |

Holdout RMSE vs naive by ticker (mean over the 3 seeds):

| Loss | AAPL | AMZN | GOOGL | META | NFLX | NVDA |
|---|---|---|---|---|---|---|
| MSE | -0.51 | -0.39 | +0.94 | -0.04 | +2.37 | +1.54 |
| MAE | -1.18 | -1.28 | +2.36 | +5.00 | -0.43 | +1.88 |
| Huber, δ = 1 | -1.41 | -0.92 | +2.02 | +2.36 | +0.27 | +1.87 |
| Huber, δ = 3 | +1.21 | -1.35 | +1.49 | -0.14 | +0.94 | +1.49 |

### Findings

1. **No loss function beats MSE.**
   - Every holdout difference from MSE is far inside one standard error: the largest is MAE at +0.41 ± 0.74. The CV differences are likewise within ±0.12 of MSE, with standard errors around 0.24.
   - For comparison, the per-seed mean holdout score of one loss moves by about 1 point between seeds (MSE: 0.46 to 0.99; MAE: 0.22 to 1.81). That is more than any difference between losses.

2. **MAE doesn't even win on its own metric.**
   - The MAE-trained model has the worst holdout MAE (+1.01, against +0.60 for MSE).
   - Its mean is pulled up by META (+5.0%), where one seed's final model went badly off. This is the same instability seen in grid test 1.
   - Its median (+0.35) and win rate (50%) look better than MSE's. That fits its behaviour: it usually stays close to the naive guess but occasionally misses badly.

3. **Huber with δ = 3 is the most consistent alternative, but not significantly better.**
   - Its paired standard error is the smallest (± 0.33) and it beats MSE in 12 of the 18 pairs.
   - Its mean difference, -0.04, is effectively zero, and its holdout median (+1.30) is the worst of the four.

4. **There is no directional skill under any loss.**
   - The holdout direction hit rate is 48.9–50.9% for all four losses.
   - The 5-day move was up in 49.6% of holdout windows on average across tickers, so the model does no better than a coin flip or than always guessing "up".

5. **The ticker effect from the main grid holds.** AMZN beats naive under every loss, while GOOGL and NVDA lose under every loss.

### Recommendation

**Keep MSE.** Changing the loss doesn't move results beyond seed noise. This supports recommendation 5 above: the limit is in what the inputs can predict, not in how the model is fitted.

### Reproducibility note

The MSE runs with seed 42 should match grid test 1's 5-day baseline:

- **AMZN, GOOGL, NVDA and NFLX** match exactly.
- **META and AAPL** differ by up to 0.9 points, because yfinance returned slightly different values for them when the data was downloaded again about 3.5 hours later.

The code path is unchanged. However, if future grid tests must be exactly comparable, they should save the downloaded price history and reuse it rather than downloading it again.

## Reproduce

```
.venv/Scripts/python.exe code/grid_test.py            # hyperparameter grid (~3h on 8 cores)
.venv/Scripts/python.exe code/grid_test.py --losses   # loss functions (~20 min)
```

The script is [code/grid_test.py](../code/grid_test.py). Every run's raw scores are in [grid_test_1_results.csv](grid_test_1_results.csv) and [grid_test_1_losses.csv](grid_test_1_losses.csv). The yfinance data moves forward each day, so a re-run will use a later 5-year window and give slightly different numbers.
