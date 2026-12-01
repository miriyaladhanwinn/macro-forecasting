#!/usr/bin/env python3
"""Macro Forecasting — Do ML methods beat simple statistical forecasts?

Research question (DeepThinksFinance guide, project 2 of 3):
can a machine-learning model forecast next-quarter US real GDP growth better
than a naive forecast, when both are tested honestly with walk-forward
(rolling-origin) validation?

Design, with leakage controlled:
- Target: quarterly real GDP growth, g_t = 100 * (log(GDP_t) - log(GDP_{t-1})).
- Features use ONLY information available at the forecast origin: lags 1-4
  of the growth rate, lags 1-2 of the unemployment rate, lags 1-2 of CPI
  inflation. Nothing contemporaneous, nothing from the future.
- Walk-forward, expanding window, one-step-ahead: the first 100 growth
  observations train the first forecast; the training window then grows by
  one quarter at a time. The scaler is refit inside each window, so no
  test-period information ever leaks into training.
- Models: naive (last growth rate), seasonal naive (growth 4 quarters ago),
  Ridge regression on lag features, HistGradientBoostingRegressor on the
  same features.
- Metrics: MAE and RMSE on the growth rate (percentage points); MAPE on the
  implied one-step-ahead GDP level; bias (mean error); win rate vs naive;
  a Diebold-Mariano test (one-step-ahead, HAC lag 0) for the ML models
  against naive.

Data: statsmodels "macrodata" (US macro series, 1959Q1-2009Q3, quarterly;
public US government data via the Federal Reserve / BEA, distributed with
statsmodels under its BSD licence). No API keys, no sign-ins, no payment.
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RNG = 42
OUT = "/home/hatch/workspace/research-projects/macro-forecasting"
LOG = []


def log(msg):
    LOG.append(msg)
    print(msg)


# ---------------------------------------------------------------- data
ds = sm.datasets.macrodata.load_pandas()
df = ds.data.copy()
df["date"] = pd.PeriodIndex(year=df["year"].astype(int),
                            quarter=df["quarter"].astype(int), freq="Q")
df = df.set_index("date").sort_index()
df.to_csv(f"{OUT}/data/macrodata.csv")
log(f"Loaded statsmodels macrodata: {len(df)} quarters, "
    f"{df.index[0]} to {df.index[-1]}, nulls={int(df.isna().sum().sum())}")

# Target: quarterly real GDP growth (percent)
g = 100 * np.log(df["realgdp"]).diff()
g = g.dropna()  # 202 observations, 1959Q2..2009Q3
log(f"Growth series: n={len(g)}, mean={g.mean():.3f}pp, "
    f"std={g.std():.3f}pp, min={g.min():.2f}pp ({g.idxmin()}), "
    f"max={g.max():.2f}pp ({g.idxmax()})")

# Features: lags 1-4 of growth, lags 1-2 of unemployment and CPI inflation.
feat = pd.DataFrame(index=g.index)
for lag in (1, 2, 3, 4):
    feat[f"g_lag{lag}"] = g.shift(lag)
for lag in (1, 2):
    feat[f"unemp_lag{lag}"] = df["unemp"].reindex(g.index).shift(lag)
    feat[f"infl_lag{lag}"] = df["infl"].reindex(g.index).shift(lag)
data = feat.join(g.rename("y")).dropna()
log(f"Design matrix: {data.shape[0]} usable rows "
    f"({data.index[0]}..{data.index[-1]}), {data.shape[1] - 1} features")

X = data.drop(columns=["y"]).values
y = data["y"].values
idx = data.index
level_prev = df["realgdp"].reindex(idx).shift(1).values  # GDP level at t-1

# ------------------------------------------------- walk-forward setup
TEST_START = 100  # first 100 rows train the first forecast
n_test = len(data) - TEST_START
log(f"Walk-forward: expanding window, one-step-ahead, "
    f"{TEST_START} training rows initially, {n_test} test quarters "
    f"({idx[TEST_START]}..{idx[-1]})")

preds = {"naive": [], "seasonal_naive": [], "ridge": [], "hgb": []}
for t in range(TEST_START, len(data)):
    X_tr, y_tr = X[:t], y[:t]
    # Naive: last observed growth rate. Seasonal naive: same quarter last year.
    preds["naive"].append(y[t - 1])
    preds["seasonal_naive"].append(y[t - 4])
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X_tr, y_tr)
    preds["ridge"].append(float(ridge.predict(X[t : t + 1])[0]))
    hgb = HistGradientBoostingRegressor(random_state=RNG)
    hgb.fit(X_tr, y_tr)
    preds["hgb"].append(float(hgb.predict(X[t : t + 1])[0]))

res = pd.DataFrame({
    "quarter": idx[TEST_START:].astype(str),
    "actual_growth_pp": y[TEST_START:],
    "gdp_level_prev": level_prev[TEST_START:],
    **{k: np.array(v) for k, v in preds.items()},
})
# Implied one-step level forecast: level_{t-1} * exp(g_hat / 100)
actual_level = level_prev[TEST_START:] * np.exp(y[TEST_START:] / 100.0)
res["actual_level"] = actual_level
for k in preds:
    res[f"level_{k}"] = res["gdp_level_prev"] * np.exp(res[k] / 100.0)

# ------------------------------------------------------------- metrics
def metrics(col):
    err = res[col] - res["actual_growth_pp"]
    mape_level = np.mean(
        np.abs(res[f"level_{col}"] - res["actual_level"])
        / res["actual_level"]) * 100
    return {
        "mae_growth_pp": float(np.mean(np.abs(err))),
        "rmse_growth_pp": float(np.sqrt(np.mean(err ** 2))),
        "bias_mean_error_pp": float(np.mean(err)),
        "mape_level_pct": float(mape_level),
        "win_rate_vs_naive": (
            float(np.mean(np.abs(err) < np.abs(
                res["naive"] - res["actual_growth_pp"])))
            if col != "naive" else 1.0),
    }

summary = {k: metrics(k) for k in preds}

# Diebold-Mariano test, one-step-ahead (HAC lag 0): ML model vs naive.
# d_t = e_naive^2 - e_model^2; DM = mean(d) / sqrt(var(d)/n); ~N(0,1).
def diebold_mariano(model_col):
    d = ((res["naive"] - res["actual_growth_pp"]) ** 2
         - (res[model_col] - res["actual_growth_pp"]) ** 2)
    dm = d.mean() / np.sqrt(d.var(ddof=1) / len(d))
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(dm) / sqrt(2))))
    return {"dm_statistic": float(dm), "p_value_two_sided": float(p)}


summary["ridge"]["diebold_mariano_vs_naive"] = diebold_mariano("ridge")
summary["hgb"]["diebold_mariano_vs_naive"] = diebold_mariano("hgb")

# -------------------------------------------------------- error analysis
# NBER recessions overlapping the test window: 1990Q3-1991Q1,
# 2001Q1-2001Q4, 2007Q4-2009Q2 (NBER business-cycle dates).
rec_q = set()
for start, end in [("1990Q3", "1991Q1"), ("2001Q1", "2001Q4"),
                   ("2007Q4", "2009Q2")]:
    rec_q |= set(pd.period_range(start, end, freq="Q").astype(str))
res["in_recession"] = res["quarter"].isin(rec_q)
err_analysis = {}
for k in preds:
    err = (res[k] - res["actual_growth_pp"]).abs()
    err_analysis[k] = {
        "mae_recession_quarters_pp": float(err[res["in_recession"]].mean()),
        "mae_expansion_quarters_pp": float(err[~res["in_recession"]].mean()),
        "n_recession_quarters": int(res["in_recession"].sum()),
    }
worst = {}
for k in preds:
    err = (res[k] - res["actual_growth_pp"])
    i = int(np.argmax(np.abs(err)))
    worst[k] = {"quarter": res["quarter"].iloc[i],
                "actual_growth_pp": float(res["actual_growth_pp"].iloc[i]),
                "forecast_pp": float(res[k].iloc[i]),
                "error_pp": float(err.iloc[i])}

# 2008-09 crisis window specifically
crisis = res["quarter"].isin(pd.period_range("2008Q1", "2009Q3",
                                             freq="Q").astype(str))
crisis_mae = {k: float(np.abs(res[k] - res["actual_growth_pp"])[crisis].mean())
              for k in preds}

out = {
    "dataset": {
        "name": "statsmodels macrodata (US macro series)",
        "source": "statsmodels datasets, bundled with statsmodels 0.15.0; "
                  "underlying data are public US government series "
                  "(Federal Reserve / BEA)",
        "license": "statsmodels BSD licence; underlying data public domain",
        "coverage": f"{df.index[0]}..{df.index[-1]}, quarterly, "
                    f"n={len(df)} quarters, nulls=0",
        "target": "quarterly real GDP growth, "
                  "100*(log(GDP_t)-log(GDP_{t-1})), percentage points",
        "local_copy": "data/macrodata.csv",
    },
    "design": {
        "validation": "walk-forward (rolling-origin), expanding window, "
                      "one-step-ahead",
        "initial_training_rows": TEST_START,
        "test_quarters": n_test,
        "test_period": f"{idx[TEST_START]}..{idx[-1]}",
        "features": list(feat.columns),
        "feature_rule": "only values known at the forecast origin "
                        "(lags only); scaler refit inside each window",
        "models": {
            "naive": "forecast = last observed quarterly growth rate",
            "seasonal_naive": "forecast = growth rate 4 quarters ago",
            "ridge": "Ridge regression (alpha=1.0), standardised features",
            "hgb": "HistGradientBoostingRegressor (default depth/leaves, "
                   "random_state=42)",
        },
    },
    "metrics": summary,
    "error_analysis": {
        "by_regime": err_analysis,
        "worst_quarter_per_model": worst,
        "mae_crisis_window_2008Q1_2009Q3_pp": crisis_mae,
    },
}
with open(f"{OUT}/results/metrics.json", "w") as f:
    json.dump(out, f, indent=2)
res.to_csv(f"{OUT}/results/per_step_predictions.csv", index=False)
with open(f"{OUT}/results/run_log.txt", "w") as f:
    f.write("\n".join(LOG) + "\n")
    for k, m in summary.items():
        f.write(f"{k}: MAE={m['mae_growth_pp']:.4f}pp "
                f"RMSE={m['rmse_growth_pp']:.4f}pp "
                f"bias={m['bias_mean_error_pp']:.4f}pp "
                f"level MAPE={m['mape_level_pct']:.4f}%\n")

log("\n=== RESULTS (test set, n=%d, %s..%s) ===" % (
    n_test, idx[TEST_START], idx[-1]))
for k, m in summary.items():
    extra = ""
    if "diebold_mariano_vs_naive" in m:
        dm = m["diebold_mariano_vs_naive"]
        extra = (f" DM vs naive={dm['dm_statistic']:.2f} "
                 f"(p={dm['p_value_two_sided']:.3f})")
    log(f"{k:15s} MAE={m['mae_growth_pp']:.4f}pp "
        f"RMSE={m['rmse_growth_pp']:.4f}pp "
        f"bias={m['bias_mean_error_pp']:+.4f}pp "
        f"level MAPE={m['mape_level_pct']:.3f}% "
        f"win vs naive={m['win_rate_vs_naive']:.3f}{extra}")
log("Saved metrics.json, per_step_predictions.csv, run_log.txt")
