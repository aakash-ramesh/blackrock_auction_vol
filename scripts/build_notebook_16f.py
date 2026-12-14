"""Build Notebook 16f: stock-level bias correction layer on top of the champion."""

from pathlib import Path

import nbformat as nbf

DEST = Path(__file__).resolve().parents[1] / "notebooks" / "16f_stock_bias_correction.ipynb"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(r'''
# 16f — Stock-level bias correction

**Question:** does the champion (`lgbm_61_ratios_large_tuned`) keep making the same mistake on the same stock, and can we correct for it?

**Why we're testing it.** A quick check of the champion's 2022–2025 out-of-sample errors (actual minus forecast, in logs):
- **A constant per-stock bias is almost worthless.** Each stock's average error over 2022–2025 explains only 0.9% of error variance. The target is already measured against each stock's 20-day median, which acts like a per-stock intercept that moves every day.
- **A drifting bias is weak but real.** Each stock's average error within a year explains 1.8% of error variance. Its correlation with the same stock's previous-year bias is only 0.23–0.27, and a stock's recent errors correlate 0.055–0.078 with its next error.
- **The best possible gain is small.** Subtracting a share of recent errors improves log RMSE by 0.0008–0.0016, but only with the share chosen in hindsight.

So the bias has to vary over time, and it has to be estimated from the model's **own out-of-sample errors**: for day t, only errors up to t−1, all from models that never trained on those days. The correction is added after the model; the champion itself is unchanged.

**Design (fixed before running):**
1. **Error stream.** Out-of-sample champion forecasts for every eligible stock-day 2016–2025:
   - **2016–2021:** fitted here with the champion recipe, walk-forward by year. Windows expand until five years exist; 2016 tunes on Jan–Sep 2015 and validates on Oct–Dec 2015.
   - **2022–2025:** reuse 16a's champion forecasts.
2. **Estimators** (a positive bias means the model under-forecasts that stock):

| Family | How the bias is estimated | Parameters searched |
|---|---|---|
| `bias_rolling` | Mean error over the last N trading days × shrink k | N in 20/60/120/250/500; k from 0 to 1 |
| `bias_ewma` | Exponentially weighted mean of errors × shrink k | half-life 10/20/40/80/160/320/640 errors; k from 0 to 1 |
| `bias_kalman` | Kalman local level: the bias drifts slowly; each day's error is bias + noise. It shrinks automatically and adapts to history depth and gaps | drift-to-noise ratio q (1e-6 to 1e-3), starting uncertainty p0 (0.005 to 0.3) |
| `bias_kalman_group` | Kalman, but each new or reset stock starts at its size decile's average error from the previous year instead of 0 | as above |

3. **Settings searched for every family:**
   - error clip at ±0.5, ±1 or none, so one spike can't drag the bias
   - update on all days, or skip event days (quarterly and monthly expiry, month end, quarter end, early close)
   - correct all days, or regular days only
   - at each new year's model (refit), carry the bias, halve it, or reset it
4. **Honest tuning.** For test year Y, every setting is chosen on year Y−1's errors, with the bias warmed up on earlier years. Then the bias runs day by day through Y, updating every evening. A **hindsight** Kalman row, tuned on Y itself, shows the ceiling. It is **not a valid result**.
5. **Pass rule:** the usual one against the champion (at least 0.002 mean 2022–2024 log RMSE improvement, no year more than 0.002 worse, paired date-block bootstrap), plus total-shares bias and segment breakdowns.
'''),
    code(r'''
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

from auction_volume import bias_utils as bu
from auction_volume import challenger_utils as cu

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
sns.set_theme(style="whitegrid", context="notebook")

OUT = cu.output_dir("16f_stock_bias_correction")
FAMILIES = ["rolling", "ewma", "kalman", "kalman_group"]
NAME = {"rolling": "bias_rolling", "ewma": "bias_ewma", "kalman": "bias_kalman", "kalman_group": "bias_kalman_group"}
SHRINK = {"rolling": True, "ewma": True, "kalman": False, "kalman_group": False}
print(f"Outputs: {OUT}; smoke mode: {cu.SMOKE}; test years: {cu.TEST_YEARS}")
'''),
    md('## 1. The honest error stream\n\nThe walk-forward fits take about an hour; they are cached in `error_stream/`.'),
    code(r'''
stream, level1 = bu.build_error_stream(OUT)
level1.to_csv(OUT / "level1_models.csv", index=False)
display(level1)

eligible = cu.sql(f"SELECT year, count(*) AS eligible FROM read_parquet('{cu.PANEL}') WHERE eligible_target AND year >= 2016 GROUP BY 1").set_index("year")
by_year = stream.groupby("year").agg(rows=("err", "size"), rmse_log=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                                     mean_error=("err", "mean"), window_years=("window_years", "first"),
                                     source=("source", "first")).join(eligible)
display(by_year)
by_year.to_csv(OUT / "error_stream_by_year.csv")

assert stream["err"].notna().all(), "missing errors in the stream"
assert (by_year["rows"] == by_year["eligible"]).all(), "the stream does not cover every eligible row"
assert (stream["train_end_year"] < stream["year"]).all(), "an error came from a model that trained on its own year"
print("Checks passed: every eligible stock-day 2016-2025 has one out-of-sample error from a model trained only on earlier years.")
'''),
    code(r'''
# The walk-forward code must reproduce the champion exactly: refit 2022 here and compare with 16a.
if not cu.SMOKE:
    check, _ = bu.fit_level1(2022)
    ref = stream[stream.year == 2022][["date", "permno", "log_forecast"]]
    check = check.assign(date=pd.to_datetime(check["date"]).astype("datetime64[ns]")).merge(ref, on=["date", "permno"])
    gap = float(np.max(np.abs(np.log1p(check["forecast"]) - check["log_forecast"])))
    print(f"2022 refit vs 16a champion: {len(check):,} rows, max log difference {gap:.2e}")
    assert gap < 1e-9, "walk-forward code does not reproduce the 16a champion"
    del check
'''),
    code(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].bar(by_year.index, by_year["rmse_log"], color=["#9db4d8" if s == "walk-forward fit" else "#4c72b0" for s in by_year["source"]])
ax[0].set_xticks(by_year.index)
ax[0].set_ylim(by_year["rmse_log"].min() * 0.9, by_year["rmse_log"].max() * 1.03)
for x, (r, w) in enumerate(zip(by_year["rmse_log"], by_year["window_years"])):
    ax[0].text(by_year.index[x], r, f"{w}y", ha="center", va="bottom", fontsize=8)
ax[0].set(title="Level-1 log RMSE by year (label = training window; light = fitted here)", ylabel="Log RMSE")
ax[1].bar(by_year.index, by_year["mean_error"], color="#4c72b0")
ax[1].axhline(0, color="black", lw=0.8)
ax[1].set_xticks(by_year.index)
ax[1].set(title="Mean error by year (positive = under-forecast)", ylabel="Mean log error")
plt.tight_layout()
plt.savefig(OUT / "error_stream_by_year.png", bbox_inches="tight")
plt.show()
'''),
    md('## 2. How persistent is each stock\'s bias?'),
    code(r'''
agg = stream.groupby(["permno", "year"]).err.agg(mean_error="mean", rows="size")
stock_year = agg[agg["rows"] >= 50]["mean_error"].unstack()
persistence = pd.Series({y: stock_year[y].corr(stock_year[y - 1]) for y in stock_year.columns[1:]}, name="corr with previous year")
share = stream.groupby(["permno", "year"]).err.transform("mean").var() / stream["err"].var()
print(f"Share of error variance explained by stock-year average error, 2016-2025: {share:.4f}")
display(persistence.to_frame().T)
persistence.to_csv(OUT / "stock_bias_persistence.csv")
'''),
    md('## 3. Run every estimator over the stream\n\nEach configuration runs once over 2016–2025. Because every estimator only looks backwards, its value on any day is the honest forecast for that day. Statistics are kept per year, so tuning on Y−1 and testing on Y read from the same run.'),
    code(r'''
M = bu.stream_matrices(stream)
GROUP = bu.group_start(M)
CONFIGS, STATS = {}, {}
for family in FAMILIES:
    started = time.time()
    CONFIGS[family] = bu.config_grid(family)
    STATS[family] = bu.family_stats(M, family, CONFIGS[family], GROUP)
    print(f"{family}: {len(CONFIGS[family])} configurations in {time.time() - started:.0f}s")
'''),
    code(r'''
rows = []
for year in cu.TEST_YEARS:
    for family in FAMILIES:
        choice = bu.select(STATS[family], CONFIGS[family], M["year_list"], [year - 1], SHRINK[family])
        choice["test_rmse_before_floor"] = bu.stats_rmse(STATS[family], M["year_list"], [year], choice["config_index"], choice["apply"], choice["k"])
        rows.append({"test_year": year, "family": family, "candidate": NAME[family], "tuned_on": year - 1, **choice})
    hindsight = bu.select(STATS["kalman"], CONFIGS["kalman"], M["year_list"], [year], False)
    rows.append({"test_year": year, "family": "kalman", "candidate": "hindsight_kalman", "tuned_on": year, **hindsight,
                 "test_rmse_before_floor": hindsight["tune_rmse"]})
selected = pd.DataFrame(rows)
selected.to_csv(OUT / "selected_settings.csv", index=False)
show = ["test_year", "candidate", "tuned_on", "window", "half_life", "q", "p0", "clip", "skip_events", "boundary", "apply", "k",
        "no_correction_rmse", "tune_rmse"]
display(selected[[c for c in show if c in selected.columns]].assign(q=lambda d: d["q"].map(lambda v: "" if pd.isna(v) else f"{v:.0e}")))
'''),
    md('## 4. Corrected forecasts and the pass rule'),
    code(r'''
bias_cache = {}
def bias_for(family, choice):
    key = (family, choice["config_index"])
    if key not in bias_cache:
        bias_cache[key] = bu.family_bias(M, family, choice, GROUP)[0]
    return bias_cache[key]

di, si = M["di"], M["si"]
metric_rows = []
for year in cu.TEST_YEARS:
    base = cu.sql(f"SELECT * FROM read_parquet('{bu.LGBM_16A}/predictions/lgbm_improvements_predictions_{year}.parquet')")
    base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
    rows_y = np.flatnonzero(stream["year"].to_numpy() == year)
    part = stream.iloc[rows_y][["date", "permno", "log_forecast", "event_day"]].copy()
    for choice in selected[selected.test_year == year].to_dict("records"):
        b = bias_for(choice["family"], choice)[di[rows_y], si[rows_y]]
        applied = np.ones(len(part), bool) if choice["apply"] == "all" else ~part["event_day"].fillna(False).to_numpy(bool)
        corrected = part["log_forecast"].to_numpy() + choice["k"] * np.where(applied, b, 0.0)
        part[choice["candidate"]] = np.expm1(np.maximum(corrected, 0.0))
    out = base.merge(part.drop(columns=["log_forecast", "event_day"]), on=["date", "permno"], how="left", validate="one_to_one")
    assert out[selected.candidate.unique()].notna().all(axis=None)
    (OUT / "predictions").mkdir(exist_ok=True)
    bu.write_parquet(out, OUT / "predictions" / f"bias_correction_predictions_{year}.parquet")
    for name in selected.candidate.unique():
        metric_rows.append({"test_year": year, "candidate": name, "family": "bias correction",
                            **cu.forecast_metrics(out["auction_volume"].to_numpy(float), out[name].to_numpy(float))})

CANDIDATES = [NAME[f] for f in FAMILIES]
m16a = pd.read_csv(bu.LGBM_16A / "candidate_metrics.csv")
m16a = m16a[m16a.candidate.isin([cu.CHAMPION, bu.CHAMPION_TREE]) & m16a.test_year.isin(cu.TEST_YEARS)]
metrics = pd.concat([m16a, pd.DataFrame(metric_rows)], ignore_index=True)
metrics.to_csv(OUT / "candidate_metrics.csv", index=False)
annual = metrics.pivot_table(index="candidate", columns="test_year", values="rmse_log")
annual["development_mean"] = annual[cu.DEVELOPMENT_YEARS].mean(axis=1)
order = [cu.CHAMPION, bu.CHAMPION_TREE] + CANDIDATES + ["hindsight_kalman"]
display(annual.loc[order])
effects = annual.loc[CANDIDATES + ["hindsight_kalman"]] - annual.loc[bu.CHAMPION_TREE]
effects.to_csv(OUT / "effects_vs_champion.csv")
print("Change in log RMSE vs the champion (negative = better; hindsight_kalman is NOT a valid result)")
display(effects)
'''),
    code(r'''
GLOB = str(OUT / "predictions" / "bias_correction_predictions_*.parquet")
vs_champion, boot = cu.decision_table(metrics, GLOB, bu.CHAMPION_TREE, CANDIDATES)
vs_ridge, _ = cu.decision_table(metrics, GLOB, cu.CHAMPION, CANDIDATES)
pd.concat([vs_champion, vs_ridge]).to_csv(OUT / "candidate_selection.csv", index=False)
boot.to_csv(OUT / "date_block_bootstrap.csv", index=False)
print("Against the champion")
display(vs_champion)
print("Against the frozen ridge")
display(vs_ridge)

bias_table = metrics.pivot_table(index="candidate", columns="test_year", values="aggregate_bias").loc[order[1:]]
bias_table["development_mean"] = bias_table[cu.DEVELOPMENT_YEARS].mean(axis=1)
print("Total-shares bias (forecast / actual - 1)")
display(bias_table)
'''),
    md('## 5. Where does the correction help?'),
    code(r'''
segments = cu.segment_table(GLOB, [bu.CHAMPION_TREE] + CANDIDATES)
segments.to_csv(OUT / "segment_rmse.csv")
display(segments)

# History depth (errors the stock already had in the stream) and month of year.
depth = stream[["date", "permno"]].copy()
depth["prior_errors"] = stream.groupby("permno").cumcount()
preds = cu.sql(f"SELECT * FROM read_parquet('{GLOB}')")
preds["date"] = pd.to_datetime(preds["date"]).astype("datetime64[ns]")
preds = preds.merge(depth, on=["date", "permno"], how="left")
preds["depth"] = pd.cut(preds["prior_errors"], [-1, 19, 59, 249, 10 ** 6], labels=["<20", "20-59", "60-249", "250+"])
preds["month"] = preds["date"].dt.month
dev = preds[preds.date.dt.year.isin(cu.DEVELOPMENT_YEARS)]
def rmse_by(frame, col):
    out = {}
    for name in [bu.CHAMPION_TREE] + CANDIDATES:
        err = np.log1p(frame[name]) - frame["log1p_auction_volume"]
        out[name] = (err ** 2).groupby(frame[col], observed=True).mean() ** 0.5
    return pd.DataFrame(out)
by_depth = rmse_by(dev, "depth").assign(rows=dev.groupby("depth", observed=True).size())
display(by_depth)
by_depth.to_csv(OUT / "rmse_by_history_depth.csv")
BEST = vs_champion[vs_champion.candidate.isin(CANDIDATES)].sort_values("development_rmse_log").candidate.iloc[0]
monthly = {}
for year, frame in preds.groupby(preds.date.dt.year):
    r = rmse_by(frame, "month")
    monthly[year] = r[BEST] - r[bu.CHAMPION_TREE]
monthly = pd.DataFrame(monthly)
monthly.to_csv(OUT / "monthly_change_best.csv")
print(f"Best honest family on development years: {BEST}. Monthly change in log RMSE vs champion:")
display(monthly)
'''),
    code(r'''
fig, axes = plt.subplots(1, 3, figsize=(19, 5))
plot = effects[cu.TEST_YEARS].T
plot.plot(kind="bar", ax=axes[0], width=0.8, color=sns.color_palette(n_colors=len(plot.columns)))
axes[0].axhline(0, color="black", lw=0.8)
axes[0].axhline(-0.002, color="green", ls="--", lw=1, label="pass threshold (−0.002)")
axes[0].set(title="Change in log RMSE vs champion by year\n(hindsight_kalman is the invalid ceiling)", xlabel="Test year", ylabel="Change (lower is better)")
axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(fontsize=8)

for year in monthly.columns:
    axes[1].plot(monthly.index, monthly[year], marker="o", label=str(year))
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_xticks(range(1, 13))
axes[1].set(title=f"{BEST}: change vs champion by month of year", xlabel="Month", ylabel="Change in log RMSE (lower is better)")
axes[1].legend(title="Test year", fontsize=8)

# One stock's errors and the Kalman bias the correction used (2022-2025 settings of the last test year).
choice = selected[(selected.candidate == "bias_kalman") & (selected.test_year == cu.TEST_YEARS[-1])].iloc[0].to_dict()
bias_k = bias_for("kalman", choice)
counts = stream.groupby("permno").err.agg(["size", "mean"])
typical = counts[counts["size"] >= counts["size"].quantile(0.5)]["mean"].abs()
example = (typical - typical.quantile(0.9)).abs().idxmin()  # a clearly biased but not extreme stock
s = stream[stream.permno == example]
col = np.searchsorted(M["stocks"], example)
dates = pd.to_datetime(M["dates"])
axes[2].scatter(s["date"], np.clip(s["err"], -1.5, 1.5), s=3, color="#bbbbbb", label="daily error (clipped at ±1.5)")
axes[2].plot(dates, bias_k[:, col], color="#c44e52", lw=1.8, label="Kalman bias estimate")
axes[2].axhline(0, color="black", lw=0.8)
axes[2].set(title=f"Example stock (permno {example}, 90th-percentile bias): errors and Kalman bias", ylabel="Log error (positive = under-forecast)")
axes[2].legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.savefig(OUT / "bias_correction_results.png", bbox_inches="tight")
plt.show()
'''),
    md('## Conclusion data'),
    code(r'''
summary = {
    "development_rmse_log": annual.loc[order, "development_mean"].round(5).to_dict(),
    "confirmation_rmse_log": annual.loc[order, cu.CONFIRMATION_YEAR].round(5).to_dict(),
    "mean_development_change_vs_champion": effects["development_mean"].round(5).to_dict(),
    "passes_gate_vs_champion": vs_champion.loc[vs_champion.passes_gate == True, "candidate"].tolist(),
    "best_honest_family": BEST,
    "stock_year_variance_share": round(float(share), 4),
    "stock_bias_persistence": persistence.round(3).to_dict(),
    "smoke_mode": cu.SMOKE,
}
with open(OUT / "summary.json", "w") as handle:
    json.dump(summary, handle, indent=2, default=str)
display(summary)
'''),
    md(r'''
## Conclusion

Figures are from the full run. A change is corrected log RMSE minus champion log RMSE, so **negative means better**.

| Candidate | 2022 | 2023 | 2024 | Development mean | 2025 | Total-shares bias, development | Passes |
|---|---|---|---|---|---|---|---|
| Champion (no correction) | 0.5025 | 0.4547 | 0.4335 | 0.4636 | 0.4242 | −15.2% | — |
| `bias_rolling` | −0.0002 | −0.0006 | −0.0012 | −0.0007 | −0.0039 | −14.5% | no |
| `bias_ewma` | −0.0003 | −0.0009 | −0.0014 | −0.0009 | −0.0046 | −14.2% | no |
| `bias_kalman` | −0.0003 | −0.0009 | −0.0014 | −0.0009 | −0.0049 | −14.1% | no |
| `bias_kalman_group` | −0.0001 | −0.0009 | −0.0014 | −0.0008 | −0.0049 | −14.2% | no |
| `hindsight_kalman` (invalid ceiling) | −0.0004 | −0.0011 | −0.0016 | −0.0010 | −0.0059 | −13.9% | — |

**1. The error stream is trustworthy.** Refitting 2022 with the walk-forward code reproduced 16a's champion exactly (maximum log difference 0). Every eligible stock-day from 2016 to 2025 has exactly one error, from a model trained only on earlier years. The early models are weaker (log RMSE 0.61–0.66 with one to four years of history), so their errors are noisier.

**2. A per-stock bias exists, but it is small next to day-to-day noise.**
- Each stock's average error within a year explains 1.2% of error variance from 2016 to 2025.
- Year-to-year persistence is 0.32–0.58, higher than the 2022–2025 check suggested, so part of the bias carries across years.
- Even a clearly biased stock (90th percentile) drifts by only about 0.05 log points, while its daily errors swing ±1.

**3. The correction helps every year, but not enough.**
- Every estimator improves log RMSE in all four test years, so the gain is real and consistent.
- But the development gain is only 0.0007–0.0009, well short of the 0.002 rule.
- The paired log-MAE test does not favour it (the difference is +0.0000 to +0.0002). The correction trims large misses, which RMSE weights heavily, but leaves the typical error unchanged.
- 2025 gains more (−0.004 to −0.005), as with the 16e blend.

**4. The estimator choice barely matters, and neither does tuning.**
- All four families land within 0.0002 of each other, and starting new stocks at their size-decile bias adds nothing.
- The honest result (−0.0009) is almost the hindsight ceiling (−0.0010), so the limit is the signal itself, not the tuning.
- The chosen settings use very long memory: rolling windows of 250–500 days, EWMA half-lives of 80–640 errors, and very slow Kalman drift. They don't clip errors, and they usually halve the bias when the model is refitted.
- A follow-up check with an even wider Kalman grid (drift down to 1e−7, starting uncertainty down to 0.0005) found an optimum inside the grid with the same gain (−0.00084).

**5. Where it helps:**
- **Under-forecasting of total shares drops from −15.2% to about −14.1%.** No earlier experiment improved this.
- **The largest auctions improve:** log RMSE on the top 1% of volumes falls from 1.109 to 1.101.
- **History depth:** the gain is similar for stocks with long and short histories (about −0.0008 log RMSE for stocks with 250+ earlier errors, −0.0003 to −0.0009 for those with fewer). The exception is the rolling mean, which hurts the few stocks with fewer than 20 errors.
- **Gains appear in every month.** In 2024 and 2025 they are larger in the second half of the year. That fits the champion going stale as it ages, which is the motivation for the refit-frequency comparison.

**Decision:** no correction is adopted under the replacement rule. The correction is a consistent, almost free improvement in log RMSE and total-shares bias, but it is too small. Notebook 16g tests whether letting LightGBM learn how much to trust the bias does better than this fixed correction.
'''),
]

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python (blackrock-auction-vol)", "language": "python", "name": "blackrock-auction-vol"},
    "language_info": {"name": "python", "version": "3"},
})
nbf.write(notebook, DEST)
print(f"Wrote {DEST}")
