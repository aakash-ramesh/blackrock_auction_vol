"""Build Notebook 16g: stock-level bias as LightGBM features (level-2 stacking)."""

from pathlib import Path

import nbformat as nbf

DEST = Path(__file__).resolve().parents[1] / "notebooks" / "16g_stock_bias_features.ipynb"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(r'''
# 16g — Stock-level bias as LightGBM features

16f added each stock's estimated bias to the champion's forecast with a fixed shrink. This notebook gives the bias to LightGBM as **features**, so the model can learn **when to trust it and by how much**. For example, it can trust the bias more for small stocks, less on event days, or more when a stock's errors are consistent. It can also combine several views of the bias.

**Two-level stacking:**
1. **Level 1** is the champion. Its out-of-sample errors (the error stream built in 16f) feed the features.
2. **Level 2** is the champion recipe plus the bias features, trained and tested on the usual folds.

**The leakage rule:** a feature for stock i on day d uses only errors from days before d. Each of those errors comes from a level-1 model trained only on years before the error's year. In-sample residuals are never used: a boosted model's training errors are shrunk toward zero, so level 2 would learn the wrong trust.

**Features** (errors clipped at ±1; regular-day features skip event-day errors):

| Feature | What it captures |
|---|---|
| `bias_kalman` | Kalman local-level bias estimate; settings fitted on 2017–2020 errors only |
| `bias_kalman_var` | Uncertainty of that estimate (higher = less history or a long gap) |
| `bias_ewma20`, `bias_ewma120` | Short- and long-memory average error (half-lives of 20 and 120 errors) |
| `bias_event` | Average error on event days only (half-life of 8 events) |
| `bias_err_std60` | How erratic the stock's errors were over the last 60 trading days |
| `bias_err_count250` | Errors observed in the last 250 trading days (history depth) |
| `bias_pos_share60` | Share of under-forecasts over the last 60 trading days (sign consistency) |
| `bias_last_err` | Most recent error, if within the last 5 trading days |

**Early years:** level-1 errors for 2016–2019 come from models trained on 1–4 years of data. A drift check below compares those years with full-window years. If level-1 RMSE in 2016–2019 is more than 5% worse than in 2020–2021, the row's level-1 window length (`bias_source_window_years`, always 5 in test years) is added so the model can discount early errors.

| Candidate | Features |
|---|---|
| `lgbm_tuned_control` | the 61 champion features; should reproduce 16a's champion exactly |
| `lgbm_plus_kalman_bias` | + `bias_kalman` only: does learned trust beat 16f's fixed correction? |
| `lgbm_plus_bias_features` | + all bias features |

All candidates use the large-tier rows, the 8-setting champion search and the usual folds. The pass rule is applied against the control, against 16f's best correction and against the frozen ridge.
'''),
    code(r'''
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

from auction_volume import bias_utils as bu
from auction_volume import challenger_utils as cu

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
sns.set_theme(style="whitegrid", context="notebook")

OUT = cu.output_dir("16g_stock_bias_features")
OUT_16F = cu.output_dir("16f_stock_bias_correction")
print(f"Outputs: {OUT}; error stream from {OUT_16F}; smoke mode: {cu.SMOKE}")
'''),
    md('## 1. Error stream and Kalman settings for the features'),
    code(r'''
stream, level1 = bu.build_error_stream(OUT_16F)  # cached walk-forward forecasts from 16f
assert (stream["train_end_year"] < stream["year"]).all()
M = bu.stream_matrices(stream)

# Kalman settings for the feature: clip +-1, skip event days, carry across years (fixed);
# q and p0 chosen on 2017-2020 errors only, which precede every fold's validation year.
grid = bu.config_grid("kalman")
grid = grid[(grid["clip"] == 1.0) & grid["skip_events"] & (grid["boundary"] == "carry")].reset_index(drop=True)
stats = bu.family_stats(M, "kalman", grid)
KALMAN = bu.select(stats, grid, M["year_list"], [2017, 2018, 2019, 2020], shrink=False)
print("Kalman feature settings:", {k: KALMAN[k] for k in ["q", "p0", "clip", "skip_events", "boundary", "tune_rmse", "no_correction_rmse"]})
'''),
    code(r'''
features = bu.bias_features(M, KALMAN)
features["year"] = features["date"].dt.year
display(features[bu.BIAS_FEATURES].describe().T)
'''),
    md('## 2. Leakage checks'),
    code(r'''
# Independent recomputation: a plain per-stock loop, written separately from the vectorised code,
# rebuilds bias_kalman and bias_ewma20 for three stocks. Each value uses only errors before its day.
rows = []
for permno in stream.permno.value_counts().index[[0, 200, 600]]:
    slow = bu.slow_features_for_stock(stream, permno, KALMAN)
    fast = features[features.permno == permno][["date", "bias_kalman", "bias_ewma20"]]
    both = slow.merge(fast, on="date")
    rows.append({"permno": permno, "days": len(both),
                 "max_gap_kalman": float((both.slow_kalman - both.bias_kalman).abs().max()),
                 "max_gap_ewma20": float((both.slow_ewma20 - both.bias_ewma20.fillna(0)).abs().max())})
leak_check = pd.DataFrame(rows)
display(leak_check)
assert (leak_check[["max_gap_kalman", "max_gap_ewma20"]] < 1e-9).all(axis=None), "feature recomputation mismatch"

# bias_last_err must be the stock's previous error (within 5 trading dates), never the same day's.
position = pd.Series(np.arange(len(M["dates"])), index=pd.DatetimeIndex(M["dates"]))
s = stream[["date", "permno", "err"]].copy()
s["t"] = position.loc[pd.DatetimeIndex(s["date"])].to_numpy()
s["prev_err"] = np.clip(s.groupby("permno")["err"].shift(1), -1, 1)
s["gap"] = s["t"] - s.groupby("permno")["t"].shift(1)
s = s.merge(features[["date", "permno", "bias_last_err"]], on=["date", "permno"])
recent = s["gap"] <= 5
match_prev = float(np.mean(np.isclose(s.loc[recent, "prev_err"], s.loc[recent, "bias_last_err"])))
stale_nan = float(s.loc[~recent & s["gap"].notna(), "bias_last_err"].isna().mean())
print(f"bias_last_err equals the previous error on {match_prev:.4%} of rows with a recent previous error; "
      f"missing on {stale_nan:.2%} of rows whose previous error is older than 5 trading dates")
assert match_prev > 0.9999
'''),
    md('## 3. Do early-year errors look different? (drift check)'),
    code(r'''
level1_rmse = stream.groupby("year").err.apply(lambda e: float(np.sqrt(np.mean(e ** 2))))
early, full = level1_rmse.loc[2016:2019].mean(), level1_rmse.loc[2020:2021].mean()
ADD_WINDOW = bool(early > 1.05 * full)
drift = features.groupby("year").agg(mean_abs_kalman=("bias_kalman", lambda v: v.abs().mean()),
                                     sd_ewma120=("bias_ewma120", "std"), median_err_std60=("bias_err_std60", "median"))
drift["level1_rmse"] = level1_rmse
display(drift)
drift.to_csv(OUT / "feature_drift_by_year.csv")
print(f"Level-1 RMSE 2016-2019 mean {early:.4f} vs 2020-2021 {full:.4f}: add window-length feature = {ADD_WINDOW}")

FEATURES = list(bu.BIAS_FEATURES)
if ADD_WINDOW:
    features["bias_source_window_years"] = features["year"].map(bu.window_years).astype(float)
    FEATURES.append("bias_source_window_years")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sample = features.sample(min(len(features), 400_000), random_state=0)
sns.boxplot(data=sample, x="year", y="bias_kalman", ax=axes[0], showfliers=False, color="#9db4d8")
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set(title="Kalman bias feature by year (boxes = middle 50%, whiskers = 1.5 IQR)", xlabel="Year", ylabel="bias_kalman")
axes[1].plot(drift.index, drift["median_err_std60"], marker="o", label="median 60-day error std (feature)")
axes[1].plot(drift.index, drift["level1_rmse"], marker="o", label="level-1 log RMSE")
axes[1].set_xticks(drift.index)
axes[1].set(title="Early years: weaker level-1 models, noisier errors", xlabel="Year")
axes[1].legend()
plt.tight_layout()
plt.savefig(OUT / "feature_drift_by_year.png", bbox_inches="tight")
plt.show()
'''),
    md('## 4. Level-2 run\n\nAbout 1.5–2 hours on an 8 GB M2.'),
    code(r'''
FEATURE_TABLE = features[["date", "permno", "year"] + FEATURES]

def extra(test_year, phase):
    """Stock-level bias features for the rows a fold needs (tuning t-6..t-1, refit t-5..t)."""
    part = FEATURE_TABLE[(FEATURE_TABLE.year >= test_year - 6) & (FEATURE_TABLE.year <= test_year)]
    return part.drop(columns="year")

def candidate(name, features):
    configs = bu.TUNED_GRID[:1] if cu.SMOKE else bu.TUNED_GRID
    return {"name": name, "family": "LightGBM", "tier": "large", "features": features, "configs": configs,
            "fit": bu.lgbm_fit, "refit": bu.lgbm_refit, "importance": bu.lgbm_importance}

CANDIDATES = [
    candidate("lgbm_tuned_control", cu.RATIO_SET),
    candidate("lgbm_plus_kalman_bias", cu.RATIO_SET + ["bias_kalman"]),
    candidate("lgbm_plus_bias_features", cu.RATIO_SET + FEATURES),
]
NAMES = [c["name"] for c in CANDIDATES]
metrics, validation, importance = cu.run_experiment(CANDIDATES, OUT, tag="bias_features", extra=extra)
annual = metrics.pivot_table(index="candidate", columns="test_year", values="rmse_log")
display(annual.loc[[cu.CHAMPION] + NAMES])
'''),
    md('## 5. Results'),
    code(r'''
# 1. The control must reproduce 16a's champion.
m16a = pd.read_csv(bu.LGBM_16A / "candidate_metrics.csv")
reference = m16a[m16a.candidate == bu.CHAMPION_TREE].set_index("test_year").rmse_log
check = pd.DataFrame({"16a champion": reference, "16g control": annual.loc["lgbm_tuned_control"]}).dropna()
check["difference"] = check["16g control"] - check["16a champion"]
display(check)

# 2. Bring in 16f's best honest correction so all three approaches are judged on the same rows.
summary_16f = json.loads((OUT_16F / "summary.json").read_text())
BEST_16F = summary_16f["best_honest_family"]
GLOB = str(OUT / "predictions" / "bias_features_predictions_*.parquet")
for year in cu.TEST_YEARS:
    path = OUT / "predictions" / f"bias_features_predictions_{year}.parquet"
    frame = cu.sql(f"SELECT * FROM read_parquet('{path}')")
    f16 = cu.sql(f"SELECT date, permno, {BEST_16F} FROM read_parquet('{OUT_16F}/predictions/bias_correction_predictions_{year}.parquet')")
    for f in (frame, f16):
        f["date"] = pd.to_datetime(f["date"]).astype("datetime64[ns]")
    frame = frame.drop(columns=[BEST_16F], errors="ignore").merge(f16, on=["date", "permno"], how="left", validate="one_to_one")
    assert frame[BEST_16F].notna().all()
    bu.write_parquet(frame, path)
m16f = pd.read_csv(OUT_16F / "candidate_metrics.csv")
all_metrics = pd.concat([metrics, m16f[m16f.candidate == BEST_16F]], ignore_index=True)
all_metrics.to_csv(OUT / "candidate_metrics_with_16f.csv", index=False)
annual = all_metrics.pivot_table(index="candidate", columns="test_year", values="rmse_log")
annual["development_mean"] = annual[cu.DEVELOPMENT_YEARS].mean(axis=1)
order = [cu.CHAMPION, "lgbm_tuned_control", BEST_16F, "lgbm_plus_kalman_bias", "lgbm_plus_bias_features"]
display(annual.loc[order])
effects = annual.loc[[BEST_16F] + NAMES[1:]] - annual.loc["lgbm_tuned_control"]
effects.to_csv(OUT / "effects_vs_control.csv")
print("Change in log RMSE vs the control / champion (negative = better)")
display(effects)
'''),
    code(r'''
vs_control, boot = cu.decision_table(all_metrics, GLOB, "lgbm_tuned_control", [BEST_16F] + NAMES[1:])
vs_16f, _ = cu.decision_table(all_metrics, GLOB, BEST_16F, NAMES[1:])
vs_ridge, _ = cu.decision_table(all_metrics, GLOB, cu.CHAMPION, NAMES)
pd.concat([vs_control, vs_16f, vs_ridge]).to_csv(OUT / "candidate_selection.csv", index=False)
boot.to_csv(OUT / "date_block_bootstrap.csv", index=False)
print("Against the control (= champion)")
display(vs_control)
print(f"Against 16f's best fixed correction ({BEST_16F})")
display(vs_16f)
print("Against the frozen ridge")
display(vs_ridge)
bias_table = all_metrics.pivot_table(index="candidate", columns="test_year", values="aggregate_bias").loc[order[1:]]
bias_table["development_mean"] = bias_table[cu.DEVELOPMENT_YEARS].mean(axis=1)
print("Total-shares bias (forecast / actual - 1)")
display(bias_table)
'''),
    md('## 6. What did the model learn about the bias?'),
    code(r'''
share = (importance[importance.source_feature.isin(FEATURES)].groupby(["candidate", "source_feature"]).gain_share.mean()
         .reset_index().sort_values(["candidate", "gain_share"], ascending=[True, False]))
display(share.groupby("candidate").gain_share.sum().rename("total bias-feature gain share").to_frame())
display(share)
share.to_csv(OUT / "bias_feature_importance.csv", index=False)

# Learned trust: how much does the forecast move per unit of estimated bias?
# delta = log forecast of lgbm_plus_kalman_bias minus log forecast of the control, on development-year test rows.
preds = cu.sql(f"SELECT * FROM read_parquet('{GLOB}')")
preds["date"] = pd.to_datetime(preds["date"]).astype("datetime64[ns]")
preds = preds.merge(features[["date", "permno", "bias_kalman"]], on=["date", "permno"], how="left")
dev = preds[preds.date.dt.year.isin(cu.DEVELOPMENT_YEARS)].copy()
dev["delta"] = np.log1p(dev["lgbm_plus_kalman_bias"]) - np.log1p(dev["lgbm_tuned_control"])
dev["size"] = pd.cut(dev["size_percentile"], [-1, 0.33, 0.67, 2], labels=["small", "mid", "large"])
dev["day"] = np.where(dev["quarterly_options_expiry"] | dev["monthly_options_expiry"] | dev["is_last_trading_day_month"], "event", "regular")
dev["bias_bin"] = pd.qcut(dev["bias_kalman"], 20, duplicates="drop")
def slope(g):
    x, y = g["bias_kalman"], g["delta"]
    return float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())
trust_rows = [{"group": "all", "segment": "all", "trust": slope(dev)}]
for col in ["size", "day"]:
    for segment, g in dev.groupby(col, observed=True):
        trust_rows.append({"group": col, "segment": segment, "trust": slope(g)})
trust = pd.DataFrame(trust_rows).rename(columns={"trust": "forecast change per unit of bias"})
display(trust)
trust.to_csv(OUT / "learned_trust.csv", index=False)
'''),
    code(r'''
segments = cu.segment_table(GLOB, ["lgbm_tuned_control", BEST_16F] + NAMES[1:])
segments.to_csv(OUT / "segment_rmse.csv")
display(segments)
BEST = vs_control[vs_control.candidate.isin(NAMES[1:])].sort_values("development_rmse_log").candidate.iloc[0]
preds["month"] = preds["date"].dt.month
monthly = {}
for year, frame in preds.groupby(preds.date.dt.year):
    err_best = (np.log1p(frame[BEST]) - frame["log1p_auction_volume"]) ** 2
    err_ctrl = (np.log1p(frame["lgbm_tuned_control"]) - frame["log1p_auction_volume"]) ** 2
    monthly[year] = err_best.groupby(frame["month"]).mean() ** 0.5 - err_ctrl.groupby(frame["month"]).mean() ** 0.5
monthly = pd.DataFrame(monthly)
monthly.to_csv(OUT / "monthly_change_best.csv")
print(f"Best level-2 candidate: {BEST}. Monthly change in log RMSE vs control:")
display(monthly)
'''),
    code(r'''
fig, axes = plt.subplots(1, 3, figsize=(19, 5))
plot = effects[cu.TEST_YEARS].T
plot.plot(kind="bar", ax=axes[0], width=0.8, color=sns.color_palette(n_colors=len(plot.columns)))
axes[0].axhline(0, color="black", lw=0.8)
axes[0].axhline(-0.002, color="green", ls="--", lw=1, label="pass threshold (−0.002)")
axes[0].set(title="Change in log RMSE vs champion by year", xlabel="Test year", ylabel="Change (lower is better)")
axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(fontsize=8)

binned = dev.groupby("bias_bin", observed=True).agg(bias=("bias_kalman", "mean"), delta=("delta", "mean"))
axes[1].plot(binned["bias"], binned["delta"], marker="o", label="lgbm_plus_kalman_bias (learned)")
lim = np.array([binned["bias"].min(), binned["bias"].max()])
axes[1].plot(lim, lim, color="grey", ls="--", lw=1, label="full trust (forecast moves 1:1)")
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set(title="Learned trust: forecast change vs Kalman bias (2022–2024)", xlabel="bias_kalman (bin mean)",
            ylabel="Change in log forecast vs control")
axes[1].legend(fontsize=8)

for year in monthly.columns:
    axes[2].plot(monthly.index, monthly[year], marker="o", label=str(year))
axes[2].axhline(0, color="black", lw=0.8)
axes[2].set_xticks(range(1, 13))
axes[2].set(title=f"{BEST}: change vs champion by month", xlabel="Month", ylabel="Change in log RMSE (lower is better)")
axes[2].legend(title="Test year", fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "bias_features_results.png", bbox_inches="tight")
plt.show()
'''),
    md('## Conclusion data'),
    code(r'''
summary = {
    "kalman_feature_settings": {k: KALMAN[k] for k in ["q", "p0", "clip", "skip_events", "boundary"]},
    "window_length_feature_added": ADD_WINDOW,
    "control_matches_16a": float(check["difference"].abs().max()),
    "development_rmse_log": annual.loc[order, "development_mean"].round(5).to_dict(),
    "confirmation_rmse_log": annual.loc[order, cu.CONFIRMATION_YEAR].round(5).to_dict(),
    "mean_development_change_vs_champion": effects["development_mean"].round(5).to_dict(),
    "passes_gate_vs_champion": vs_control.loc[vs_control.passes_gate == True, "candidate"].tolist(),
    "passes_gate_vs_16f_best": vs_16f.loc[vs_16f.passes_gate == True, "candidate"].tolist(),
    "best_16f_family": BEST_16F,
    "learned_trust_overall": float(trust.iloc[0, 2]),
    "smoke_mode": cu.SMOKE,
}
with open(OUT / "summary.json", "w") as handle:
    json.dump(summary, handle, indent=2, default=str)
display(summary)
'''),
    md(r'''
## Conclusion

Figures are from the full run. A change is candidate log RMSE minus champion log RMSE, so **negative means better**.

| Candidate | 2022 | 2023 | 2024 | Development mean | 2025 | Total-shares bias, development | Passes |
|---|---|---|---|---|---|---|---|
| Control (= 16a champion) | 0.5025 | 0.4547 | 0.4335 | 0.4636 | 0.4242 | −15.2% | — |
| `bias_ewma` (16f fixed correction) | −0.0003 | −0.0009 | −0.0014 | −0.0009 | −0.0046 | −14.2% | no |
| `lgbm_plus_kalman_bias` | +0.0008 | −0.0002 | −0.0007 | −0.0001 | −0.0007 | −14.5% | no |
| `lgbm_plus_bias_features` | +0.0001 | −0.0000 | −0.0030 | −0.0010 | +0.0005 | −14.3% | no |

**1. The setup is sound.**
- The control reproduces 16a exactly (maximum difference 0), so any change comes from the bias features alone.
- Recomputing the features one stock at a time matches the vectorised version exactly. `bias_last_err` equals the previous error on 100% of rows, so no feature sees same-day or future errors.

**2. Neither feature model passes, and neither beats the fixed correction.**
- One Kalman feature: development −0.0001, and worse in 2022 (+0.0008).
- All ten bias features: development −0.0010, about the same as 16f's `bias_ewma` (−0.0009). But that average comes almost entirely from 2024 (−0.0030). The other development years are flat, and 2025 gets worse (+0.0005).
- The paired log-MAE test favours neither. In 2025 the full feature set is significantly worse than the control on log MAE (+0.0025, interval +0.0002 to +0.0046).
- Against `bias_ewma`, the feature models are worse in 2025 by 0.004–0.005.

**3. LightGBM learns to almost ignore the bias.**
- Overall, the forecast moves 0.06 log points for each log point of Kalman bias. The 16f correction applies 0.8–1.0.
- Trust is highest for small stocks (0.11) and near zero for large stocks (0.02). On event days it is negative (−0.17).
- The bias features together take about 6% of total gain. The most used is the bias uncertainty (`bias_kalman_var`, 1.7%), not the bias itself (`bias_kalman`, 0.2%).

**4. Why learning the trust fails where a fixed correction works.**
- **Training rows don't need the correction.** LightGBM is fitted on the same stocks and years it is scored on in training, so it already absorbs each stock's average level there. On those rows the past-error features add little, and the model learns low trust. In a new test year the stock-level miss comes back, and only an after-the-fact correction catches it.
- **The features mean different things in different years.** Training errors come from weaker earlier models: log RMSE 0.56–0.66 in 2016–2021, against 0.42–0.50 in 2022–2025. The typical 60-day error spread falls from 0.48 to 0.35. The bias even changes sign: mostly negative in 2019–2022, mostly positive in 2024–2025. A tree split learned on one range does not transfer cleanly. The window-length feature was added for this, but it does not fix it.

**5. Side effects are similar to 16f.**
- Total-shares under-forecasting improves from −15.2% to about −14.3%.
- The top 1% of volumes improve (1.109 → 1.100).
- Quarterly-expiry days improve with the full feature set (0.759 → 0.751), the only segment where it clearly beats `bias_ewma`.

**Decision:** bias as a LightGBM feature is not adopted. The fixed correction from 16f (`bias_ewma`) stays the better way to use stock-level bias: simpler, steadier, and stronger in 2025, though still below the replacement threshold. The next experiment compares refit frequencies (yearly, quarterly, monthly), with and without `bias_ewma`. The 16f monthly pattern suggests that part of the bias comes from the model going stale between yearly refits.
'''),
]

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python (blackrock-auction-vol)", "language": "python", "name": "blackrock-auction-vol"},
    "language_info": {"name": "python", "version": "3"},
})
nbf.write(notebook, DEST)
print(f"Wrote {DEST}")
