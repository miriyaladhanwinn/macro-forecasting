# Macro Forecasting — Do ML methods beat simple statistical forecasts?

**Research question:** given only data available up to last quarter, can a
machine-learning model forecast next-quarter US real GDP growth better than
a naive forecast — and can that be measured honestly, with no look-ahead
leakage?

This is portfolio project 2 of 3 from the DeepThinksFinance *Google Student
Researcher 2027 · India* application guide. It is not a Google project and
implies no placement.

## Dataset

- **statsmodels `macrodata`** — US macroeconomic series, quarterly,
  1959Q1–2009Q3 (203 quarters, zero missing values). Target: quarterly real
  GDP growth, `100 * (log(GDP_t) - log(GDP_{t-1}))`, in percentage points
  (mean 0.78pp, std 0.88pp; worst quarter −2.07pp in 1980Q2, best +3.86pp
  in 1978Q2).
- **Source:** bundled with statsmodels 0.15.0 (`sm.datasets.macrodata`);
  underlying series are public US government data (Federal Reserve / BEA).
  A local copy is saved at `data/macrodata.csv`.
- **Licence:** statsmodels BSD licence; underlying data public domain.
- **Features (8):** lags 1–4 of the growth rate, lags 1–2 of the
  unemployment rate, lags 1–2 of CPI inflation — all values the forecaster
  would actually have had at the forecast origin.

## Method — walk-forward, no leakage

- **Validation:** rolling-origin (walk-forward), expanding window,
  one-step-ahead. The first 100 usable rows train the first forecast; the
  window then grows by one quarter at a time. **98 one-step-ahead test
  quarters, 1985Q2–2009Q3.**
- **Leakage controls:** features are lags only (nothing contemporaneous,
  nothing from the future); the feature scaler is refit inside every
  training window, so no test-period information ever enters training.
- **Baseline 1 — naive:** forecast = last observed quarterly growth rate.
- **Baseline 2 — seasonal naive:** forecast = growth rate 4 quarters ago.
- **ML 1 — Ridge regression** (`alpha=1.0`) on the 8 lag features,
  standardised per window.
- **ML 2 — HistGradientBoostingRegressor** (defaults, `random_state=42`)
  on the same 8 features.
- **Metrics:** MAE and RMSE on the growth rate (percentage points); MAPE
  on the implied one-step-ahead GDP level
  (`level_{t-1} * exp(g_hat / 100)`); bias (mean error); win rate vs
  naive; a Diebold–Mariano test (one-step-ahead, HAC lag 0) of each ML
  model against naive.
- **Reproducibility:** the full run was executed twice end-to-end; every
  number in `results/metrics.json` was identical across runs.
  (Python 3.12.3, scikit-learn 1.9.1, pandas 2.1.4, numpy 1.26.4,
  statsmodels 0.15.0.)

## Results — test set, n = 98 quarters (1985Q2–2009Q3)

| Model | MAE (pp) | RMSE (pp) | Bias (pp) | Level MAPE | Win rate vs naive |
|---|---|---|---|---|---|
| Naive (last growth) | 0.529 | 0.651 | +0.00 | 0.529% | — |
| Seasonal naive | 0.562 | 0.716 | +0.07 | 0.562% | 0.490 |
| **Ridge** | **0.468** | **0.616** | +0.25 | **0.469%** | 0.531 |
| HistGradientBoosting | 0.526 | 0.676 | +0.17 | 0.527% | 0.520 |

- Ridge beats naive on average: MAE 0.47pp vs 0.53pp (~11% lower),
  RMSE 0.62pp vs 0.65pp. But the **Diebold–Mariano test finds the gain
  not statistically significant: DM = 0.51, p = 0.610**. The honest answer
  to the research question is therefore "slightly, on average — but not
  significantly."
- Gradient boosting does **not** beat naive at all: RMSE 0.68pp vs
  0.65pp, DM = −0.34, p = 0.731. More flexible does not mean better on
  100–200 quarterly observations.
- Ridge also carries a systematic bias: mean error +0.25pp — it
  over-forecasts growth on average, while naive is essentially unbiased
  (+0.00pp).

## Error analysis — where the models break

- **Recessions vs expansions (14 recession quarters in the test window,
  NBER dates 1990Q3–1991Q1, 2001Q1–2001Q4, 2007Q4–2009Q2):** every model
  is far worse in recessions. Ridge MAE 0.90pp in recessions vs 0.40pp in
  expansions; naive 0.73pp vs 0.49pp. Ridge's overall edge comes entirely
  from expansions — in recessions it is the *worst* of the four.
- **2008–09 crisis window (2008Q1–2009Q3):** naive MAE 0.80pp beats
  Ridge (1.05pp) and gradient boosting (1.04pp). The ML models had never
  seen a shock of that size in training and kept forecasting
  near-normal growth.
- **Worst single quarters:** Ridge's worst miss is 2009Q1 — forecast
  +0.75pp vs actual −1.66pp (error +2.41pp). Gradient boosting's worst is
  the same quarter (+0.94pp vs −1.66pp, error +2.60pp). Naive's worst is
  2000Q3 (forecast +1.93pp vs actual +0.08pp, error +1.85pp) — a
  sharp slowdown after the dot-com peak, not a crisis quarter.
- **Per-step predictions** for all 98 test quarters are in
  `results/per_step_predictions.csv`; full numbers in
  `results/metrics.json`.

## Honest limitations

- **Short series, one country, one era.** 203 quarters of US data ending
  in 2009. Nothing here says anything about other economies, about
  post-2009 regimes (zero lower bound, pandemic), or about longer
  horizons — every forecast is one quarter ahead only.
- **The "win" is not significant.** With 98 test points, the
  Diebold–Mariano test cannot distinguish Ridge from naive (p = 0.61).
  Claiming "ML beats naive" from the MAE gap alone would overstate the
  evidence.
- **No real-time data.** The series are final revised values, not the
  vintages a forecaster would have had in real time. Data revisions are a
  further source of error this experiment does not measure.
- **Ridge's bias is unexplained.** The +0.25pp mean over-forecast is a
  fact of this run, not a tuned-away artefact; a production forecaster
  would need to understand and correct it.
- **No hyperparameter search was run.** Ridge `alpha=1.0` and default
  gradient-boosting settings were fixed in advance and stated here, so
  the results are not cherry-picked — but a tuned model could do better
  (or, with selection on the test set, only look better).

## How to reproduce

```bash
pip install -r requirements.txt
python3 train.py   # writes results/metrics.json,
                   # results/per_step_predictions.csv, results/run_log.txt
```

## CV bullet

> Asked whether ML methods beat simple statistical forecasts of US real GDP growth; built a walk-forward pipeline over 98 one-step-ahead quarters (1985–2009) where Ridge regression cut MAE to 0.47pp vs 0.53pp for a naive forecast — but a Diebold–Mariano test found the gain not significant (p=0.61), and the model failed hardest in the 2008–09 crisis.
