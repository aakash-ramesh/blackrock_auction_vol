"""Build Notebook 16h: refit-frequency pilot (yearly vs quarterly refits, 2024-2025)."""

from pathlib import Path

import nbformat as nbf

DEST = Path(__file__).resolve().parents[1] / "notebooks" / "16h_refit_frequency_pilot.ipynb"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(r'''
# 16h — Refit frequency pilot: yearly vs quarterly

The champion is refitted once a year, so by December it is a year older than in January. In 16f, the daily bias correction gained more in the second half of each year (2024: −0.0007 in January–June, −0.0019 in July–December), which suggests the model goes stale during the year. Against that, a quarterly refit swaps only about 5% of a five-year training window, and the target and ratio features already adapt to each stock's recent level.

**The question:** does refitting at the start of every quarter beat refitting once a year?

**Design (a pilot, fixed before running):**
- **Years:** 2024 and 2025, where the late-year signal in 16f was strongest.
- **Settings stay fixed:** each year uses the configuration and tree count that 16a tuned on data before that year. Only the final refit is repeated, so the comparison is about fresher data, not retuning.
- **Quarterly:** Q1 uses the yearly model. Q2, Q3 and Q4 each get a model refitted on the five years before the quarter starts (for example, Q3 2024 uses 1 July 2019 to 30 June 2024).
- **Sampling:** 16a's reservoir sample would draw an almost unrelated 1M rows for a shifted window, and that sampling noise would hide the effect. Here every refit takes the 1M rows with the smallest hash of (stock, date) inside its window, so overlapping windows share almost all their rows. The yearly refit is redone the same way.
- **Two seeds:** every hash-sampled refit is run with two LightGBM seeds. That gives two independent quarterly-vs-yearly comparisons (seed 1 and seed 2), and the yearly seed-2 minus seed-1 difference is the noise floor: a quarterly gain smaller than a seed-only change is not distinguishable from noise.

| Candidate | What it is |
|---|---|
| `yearly_16a` | 16a's champion forecasts |
| `yearly_reservoir` | 16a's recipe redone here; must reproduce `yearly_16a` exactly |
| `yearly` | yearly refit with hash sampling: **the reference** |
| `yearly_seed2` | `yearly` with another LightGBM seed |
| `quarterly` | refit at each quarter start, hash sampling, seed of `yearly` |
| `quarterly_seed2` | the same quarterly refits with the seed of `yearly_seed2` |

**Effect:** the average of the two paired changes, (`quarterly` − `yearly`) and (`quarterly_seed2` − `yearly_seed2`).

**Stop rule:** if that effect improves log RMSE by less than 0.001 on average across 2024–2025, refit frequency is not worth pursuing. Yearly refits stay, and monthly refits are not tested. If it clears 0.001, extend to 2022–2023, add monthly refits, and test with and without 16f's bias correction.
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
from auction_volume import refit_utils as ru

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
sns.set_theme(style="whitegrid", context="notebook")

OUT = cu.output_dir("16h_refit_frequency_pilot")
(OUT / "predictions").mkdir(exist_ok=True)
CANDIDATES = ["yearly_16a", "yearly_reservoir", "yearly", "yearly_seed2", "quarterly", "quarterly_seed2"]
PAIRS = {"seed 1": ("quarterly", "yearly"), "seed 2": ("quarterly_seed2", "yearly_seed2")}
print(f"Outputs: {OUT}; pilot years: {ru.PILOT_YEARS}; smoke mode: {cu.SMOKE}")
'''),
    md('## 1. Refits'),
    code(r'''
frames, metas = [], []
for year in ru.PILOT_YEARS:
    path = OUT / "predictions" / f"refit_pilot_predictions_{year}.parquet"
    frame, meta = ru.run_year(year)
    bu.write_parquet(frame, path)
    frames.append(frame)
    metas.append(meta)
pred = pd.concat(frames, ignore_index=True)
refits = pd.DataFrame([{"year": m["year"], "config_id": m["config_id"], "iterations": m["iterations"], **r}
                       for m in metas for r in m["refits"]])
refits.to_csv(OUT / "refit_windows.csv", index=False)
display(refits)
'''),
    md('''
## 2. Checks

- `yearly_reservoir` must equal `yearly_16a`, which shows the refit code here is the champion recipe.
- Q1 of each quarterly candidate must equal its yearly model.
- Each quarterly window should share most of its sampled rows with the yearly window (about 95% after one quarter, falling to about 85% after three).
'''),
    code(r'''
reproduction = pred.groupby("year").apply(
    lambda g: float(np.max(np.abs(np.log1p(g["yearly_reservoir"]) - np.log1p(g["yearly_16a"])))), include_groups=False)
print("Max |log difference| yearly_reservoir vs 16a:", reproduction.round(10).to_dict())
q1 = pred["quarter"] == 1
for quarterly, yearly in PAIRS.values():
    assert np.array_equal(pred.loc[q1, quarterly].to_numpy(), pred.loc[q1, yearly].to_numpy())
if not cu.SMOKE:
    assert reproduction.max() == 0, "the refit code does not reproduce the 16a champion"
print("Q1 of quarterly equals yearly: OK")
'''),
    md('## 3. Accuracy by year and by quarter'),
    code(r'''
def rmse(frame, column):
    return float(np.sqrt(np.mean((frame["log1p_auction_volume"] - np.log1p(frame[column])) ** 2)))

annual = pd.DataFrame({c: pred.groupby("year").apply(rmse, c, include_groups=False) for c in CANDIDATES}).T
annual["mean"] = annual.mean(axis=1)
by_quarter = pd.DataFrame({c: pred.groupby(["year", "quarter"]).apply(rmse, c, include_groups=False)
                           for c in CANDIDATES})
changes = pd.DataFrame({f"quarterly − yearly, {name}": by_quarter[q] - by_quarter[y] for name, (q, y) in PAIRS.items()})
changes["quarterly − yearly, average"] = changes.mean(axis=1)
changes["seed noise (yearly_seed2 − yearly)"] = by_quarter["yearly_seed2"] - by_quarter["yearly"]
changes["sample noise (16a − yearly)"] = by_quarter["yearly_16a"] - by_quarter["yearly"]
effect_by_year = pd.DataFrame({name: annual.loc[q] - annual.loc[y] for name, (q, y) in PAIRS.items()})
effect_by_year["average"] = effect_by_year.mean(axis=1)
effect_by_year["seed noise"] = annual.loc["yearly_seed2"] - annual.loc["yearly"]
effect_by_year.to_csv(OUT / "change_by_year.csv")
annual.to_csv(OUT / "rmse_by_year.csv")
by_quarter.to_csv(OUT / "rmse_by_quarter.csv")
changes.to_csv(OUT / "change_by_quarter.csv")
print("Log RMSE by year")
display(annual)
print("Change in log RMSE, quarterly vs yearly, by year (negative = better)")
display(effect_by_year)
print("Change in log RMSE vs yearly, by quarter (negative = better)")
display(changes)
'''),
    md('''
## 4. Paired date-block bootstrap

Days are resampled with replacement, keeping every stock on a day together, because errors on the same day are correlated. The intervals cover both the RMSE and the MAE change on the log scale. A change counts as real only if its interval excludes zero **and** it is larger than the seed noise floor.
'''),
    code(r'''
rows = []
for year in ru.PILOT_YEARS + ["both"]:
    for scope in ["full year", "Q2–Q4 only"]:
        frame = pred if year == "both" else pred[pred["year"] == year]
        if scope == "Q2–Q4 only":
            frame = frame[frame["quarter"] > 1]
        days = ru.day_sums(frame, ["yearly", "yearly_seed2", "quarterly", "quarterly_seed2"])
        tests = [("quarterly", "yearly"), ("quarterly_seed2", "yearly_seed2"), ("yearly_seed2", "yearly")]
        for number, (candidate, reference) in enumerate(tests):
            rows.append({"year": year, "scope": scope, "candidate": candidate, "reference": reference,
                         **ru.paired_bootstrap(days, candidate, reference, cu.SEED + number)})
boot = pd.DataFrame(rows)
boot.to_csv(OUT / "paired_bootstrap.csv", index=False)
display(boot)
'''),
    md('''
## 5. Does the gain grow with model age?

If the yearly model goes stale, the quarterly advantage should grow from month to month within each quarter and across the year, because the yearly model ages while the quarterly one is at most three months old.
'''),
    code(r'''
monthly = pd.DataFrame({
    year: pred[pred["year"] == year].groupby("month").apply(
        lambda g: np.mean([rmse(g, q) - rmse(g, y) for q, y in PAIRS.values()]), include_groups=False)
    for year in ru.PILOT_YEARS})
monthly_seed = pd.DataFrame({
    year: pred[pred["year"] == year].groupby("month").apply(
        lambda g: rmse(g, "yearly_seed2") - rmse(g, "yearly"), include_groups=False)
    for year in ru.PILOT_YEARS})
monthly.to_csv(OUT / "monthly_change_quarterly.csv")
print("Monthly change, quarterly − yearly (average of the two seeds)")
display(monthly)
print("Monthly seed noise, yearly_seed2 − yearly")
display(monthly_seed)

bias = pd.DataFrame({c: pred.groupby("year").apply(
    lambda g: g[c].sum() / g["auction_volume"].sum() - 1, include_groups=False) for c in CANDIDATES}).T
bias.to_csv(OUT / "total_shares_bias.csv")
print("Total-shares bias (forecast / actual − 1)")
display(bias)
'''),
    md('## 6. Figure'),
    code(r'''
fig, axes = plt.subplots(1, 1 + len(ru.PILOT_YEARS), figsize=(7 + 5 * len(ru.PILOT_YEARS), 5),
                         gridspec_kw={"width_ratios": [1.4] + [1] * len(ru.PILOT_YEARS)})
plot = changes.reset_index()
plot["label"] = "Q" + plot["quarter"].astype(str) + "\n" + plot["year"].astype(str)
x = np.arange(len(plot))
bars = ["quarterly − yearly, seed 1", "quarterly − yearly, seed 2", "seed noise (yearly_seed2 − yearly)"]
width = 0.27
colors = ["#4C72B0", "#55A868", "#DD8452"]
for i, column in enumerate(bars):
    axes[0].bar(x + (i - 1) * width, plot[column], width, label=column, color=colors[i])
axes[0].axhline(0, color="black", lw=0.8)
axes[0].axhline(-0.001, color="green", ls="--", lw=1, label="stop-rule line (−0.001)")
axes[0].set_xticks(x, plot["label"], rotation=0)
axes[0].set(title="Change in log RMSE vs yearly refit, by quarter", ylabel="Change (lower is better)")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

for ax, year in zip(axes[1:], ru.PILOT_YEARS):
    ax.plot(monthly.index, monthly[year], marker="o", color=colors[0], label="quarterly − yearly (2-seed average)")
    ax.plot(monthly_seed.index, monthly_seed[year], marker="o", color=colors[2], label="seed noise")
    for boundary in [3.5, 6.5, 9.5]:
        ax.axvline(boundary, color="black", ls=":", lw=1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(1, 13))
    ax.set(title=f"{year}: change by month (dotted lines = quarterly refits)", xlabel="Month",
           ylabel="Change in log RMSE")
    ax.legend(fontsize=8, loc="best")
plt.tight_layout()
plt.savefig(OUT / "refit_pilot_results.png", bbox_inches="tight")
plt.show()
'''),
    md('## Conclusion data'),
    code(r'''
both_full = boot[(boot.year == "both") & (boot.scope == "full year")].set_index("candidate")
mean_gain = float(effect_by_year.loc["mean", "average"])
summary = {
    "pilot_years": ru.PILOT_YEARS,
    "reproduces_16a_max_log_difference": float(reproduction.max()),
    "rmse_by_year": annual.round(5).to_dict(orient="index"),
    "mean_change_quarterly_vs_yearly": effect_by_year.loc["mean"].round(5).to_dict(),
    "mean_change_seed_noise": round(float(annual.loc["yearly_seed2", "mean"] - annual.loc["yearly", "mean"]), 5),
    "mean_change_sample_noise_16a": round(float(annual.loc["yearly_16a", "mean"] - annual.loc["yearly", "mean"]), 5),
    "bootstrap_both_years": both_full.round(5).to_dict(orient="index"),
    "passes_stop_rule": bool(mean_gain <= -0.001),
    "smoke_mode": cu.SMOKE,
}
with open(OUT / "summary.json", "w") as handle:
    json.dump(summary, handle, indent=2, default=str)
display(summary)
'''),
    md(r'''
## Conclusion

Figures are from the full run. A change is quarterly log RMSE minus yearly log RMSE, so **negative means better**.

| | 2024 | 2025 | Mean |
|---|---|---|---|
| Yearly refit (hash sample), log RMSE | 0.4324 | 0.4231 | 0.4278 |
| Quarterly − yearly, seed 1 | +0.0023 | −0.0011 | +0.0006 |
| Quarterly − yearly, seed 2 | +0.0012 | −0.0003 | +0.0004 |
| **Quarterly − yearly, average** | **+0.0017** | **−0.0007** | **+0.0005** |
| Seed noise (yearly seed 2 − seed 1) | −0.0003 | +0.0007 | +0.0002 |
| Sample noise (16a reservoir sample − hash sample) | +0.0011 | +0.0011 | +0.0011 |

**1. The setup is sound.** Refitting 2024 and 2025 with 16a's sample and seed reproduced the champion exactly (maximum log difference 0). The quarterly windows share 95%, 90% and 85% of their sampled rows with the yearly window, as designed, and Q1 of each quarterly run equals its yearly model.

**2. Quarterly refits do not help. The stop rule fails.**
- On average the quarterly refit is slightly **worse** (+0.0005), against the −0.001 needed to continue.
- The sign flips by year: worse in 2024 with both seeds (+0.0017), slightly better in 2025 (−0.0007).
- Every paired date-block RMSE interval includes zero, in both years and with both seeds (both years together: −0.0015 to +0.0027). On log MAE only 2025 with seed 2 marginally favours quarterly (−0.0022, upper bound −0.0000). Changing the seed alone moves 2025 log MAE by a similar amount (+0.0022), so this isn't evidence for quarterly refits.

**3. The quarter-to-quarter swings are noise, not staleness.**
- Single quarters move by up to ±0.005, but changing only the LightGBM seed moves them by up to ±0.004.
- The gain does not grow with model age. If the yearly model went stale, the quarterly advantage would grow through each quarter and towards December. The monthly changes show no such pattern in either year.
- One finding matters for the whole project: drawing a different 1M-row training sample from the same window changes annual log RMSE by about 0.001, half the pass threshold. Comparisons that share the same sampled rows (as all candidates in 16a–16g do) are not affected, but differences of 0.001 or less between models trained on different samples should be read as noise.

**4. What this says about 16f.** The bias correction's gain grew later in the year, but refitting does not reproduce that gain, so it was not the global model going stale. A likelier reason is that the correction's estimate improves as it collects more errors from the current year's model. What drifts is the level of individual stocks, which a daily per-stock correction tracks and a quarterly refit of the shared model does not.

**Decision:** keep **yearly refits**. Quarterly refits cost four times as many fits and give no measurable gain, so monthly refits are not tested. This is also the operational answer: refitting once a year, after tuning on the previous year, is enough for the daily model.
'''),
]

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python (blackrock-auction-vol)", "language": "python", "name": "blackrock-auction-vol"},
    "language_info": {"name": "python", "version": "3"},
})
nbf.write(notebook, DEST)
print(f"Wrote {DEST}")
