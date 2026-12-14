"""Refit-frequency pilot (Notebook 16h): yearly vs quarterly refits of the champion recipe.

The champion (lgbm_61_ratios_large_tuned) is tuned once a year on data before the test year.
Here the tuned settings (configuration and tree count) are kept fixed, and only the final refit
on the five-year rolling window is repeated at the start of each quarter.

Sampling: 16a draws the 1M refit rows with a reservoir sample, so a window shifted by one quarter
would get an almost unrelated sample, and sampling noise would swamp the effect of fresher data.
Here every refit takes the 1M rows with the smallest hash(permno, date) inside its window, so two
windows that overlap share almost all their sampled rows. The yearly refit is redone with the same
scheme, and the comparison quarterly vs yearly differs only in the window. Every refit is run with two
LightGBM seeds, giving two independent quarterly-vs-yearly comparisons and a seed-noise floor.
"""

import gc
import time

import numpy as np
import pandas as pd

from auction_volume import bias_utils as bu
from auction_volume import challenger_utils as cu
from auction_volume.challenger_utils import fit_preprocessor, apply_preprocessor

PILOT_YEARS = [2025] if cu.SMOKE else [2024, 2025]
QUARTER_STARTS = ["01-01", "04-01", "07-01", "10-01"]
REFIT_ROWS = cu.TIERS["large"]["refit"]


def champion_settings(year):
    """Configuration and tree count 16a selected for `year` (tuned on data before `year`)."""
    metrics = pd.read_csv(bu.LGBM_16A / "candidate_metrics.csv")
    row = metrics[(metrics.candidate == bu.CHAMPION_TREE) & (metrics.test_year == year)].iloc[0]
    config_id = 0 if cu.SMOKE else int(row["selected_config"])
    return config_id, bu.TUNED_GRID[config_id], int(row["iterations"])


def load_hashed(start, end, rows):
    """The `rows` eligible rows with start <= date < end that have the smallest hash(permno, date)."""
    frame = cu.sql(f"""
        SELECT * EXCLUDE (_h) FROM (
            SELECT {cu._select}, hash(permno, date) AS _h FROM read_parquet('{cu.PANEL}')
            WHERE eligible_target AND date >= DATE '{start}' AND date < DATE '{end}'
        ) ORDER BY _h LIMIT {rows}
    """)
    return frame.sort_values(["date", "permno"], kind="mergesort").reset_index(drop=True)


def shift_years(date, years):
    return f"{int(date[:4]) + years}{date[4:]}"


def refit_and_forecast(refit, test, config, iterations, seed):
    """Champion refit on `refit` rows; log forecasts for `test` (same steps as bias_utils.fit_level1)."""
    x_refit, prep = fit_preprocessor(refit, cu.CONTINUOUS, cu.BOOLEAN, cu.CATEGORICAL)
    y_refit, _ = cu.residual_target_and_base(refit, refit)
    mask = cu.feature_mask(prep, cu.RATIO_SET)
    model = bu.lgbm_refit(x_refit[:, mask], y_refit, config, max(25, iterations), seed)
    x_test = apply_preprocessor(test, prep, cu.CONTINUOUS, cu.BOOLEAN, cu.CATEGORICAL)
    _, test_base = cu.residual_target_and_base(
        refit[["auction_volume", "median20_auction_volume", "log1p_auction_volume"]], test)
    prediction_log = cu.final_log_prediction(model.predict(x_test[:, mask]), test_base,
                                             refit["log1p_auction_volume"].to_numpy(float))
    del x_refit, x_test, model
    gc.collect()
    return np.maximum(np.expm1(prediction_log), 0)


def run_year(year, log=print):
    """All forecasts for one test year, as one frame with a column per candidate."""
    started = time.time()
    config_id, config, iterations = champion_settings(year)
    seed = cu.SEED + 300 + year  # the 16a refit seed
    test = bu.load_dates(f"{year}-01-01", f"{year + 1}-01-01")
    out = test[["date", "permno", "auction_volume", "log1p_auction_volume"]].copy()
    path = bu.LGBM_16A / "predictions" / f"lgbm_improvements_predictions_{year}.parquet"
    champion = cu.sql(f"SELECT date, permno, {bu.CHAMPION_TREE} AS yearly_16a FROM read_parquet('{path}')")
    out = out.merge(champion, on=["date", "permno"], how="left", validate="one_to_one")
    meta = {"year": year, "config_id": config_id, "iterations": iterations, "refits": []}

    # 1. Reproduce 16a: reservoir sample of the yearly window, 16a seed.
    refit = bu.load_dates(f"{year - 5}-01-01", f"{year}-01-01", REFIT_ROWS, cu.SEED + 200 + year)
    out["yearly_reservoir"] = refit_and_forecast(refit, test, config, iterations, seed)
    log(f"[{time.time() - started:5.0f}s] {year} yearly_reservoir (16a reproduction)")

    # 2. Yearly refit with hash sampling, plus the same data with another LightGBM seed (noise floor).
    refit = load_hashed(f"{year - 5}-01-01", f"{year}-01-01", REFIT_ROWS)
    out["yearly"] = refit_and_forecast(refit, test, config, iterations, seed)
    out["yearly_seed2"] = refit_and_forecast(refit, test, config, iterations, cu.SEED + 400 + year)
    yearly_rows = set(zip(refit["permno"], refit["date"]))
    meta["refits"].append({"candidate": "yearly", "window": f"{year - 5}-01-01 to {year}-01-01",
                           "rows": len(refit), "shared_with_yearly": 1.0})
    log(f"[{time.time() - started:5.0f}s] {year} yearly + yearly_seed2 (hash sample)")

    # 3. Quarterly: Q1 is the yearly refit; Q2-Q4 refit on the five years before each quarter start.
    out["quarterly"], out["quarterly_seed2"] = out["yearly"], out["yearly_seed2"]
    dates = pd.to_datetime(out["date"])
    for q in range(1, 4):
        start = f"{year}-{QUARTER_STARTS[q]}"
        end = f"{year}-{QUARTER_STARTS[q + 1]}" if q < 3 else f"{year + 1}-01-01"
        refit = load_hashed(shift_years(start, -5), start, REFIT_ROWS)
        in_quarter = ((dates >= start) & (dates < end)).to_numpy()
        out.loc[in_quarter, "quarterly"] = refit_and_forecast(refit, test.loc[in_quarter], config, iterations, seed)
        out.loc[in_quarter, "quarterly_seed2"] = refit_and_forecast(refit, test.loc[in_quarter], config, iterations,
                                                                    cu.SEED + 400 + year)
        shared = np.mean([key in yearly_rows for key in zip(refit["permno"], refit["date"])])
        meta["refits"].append({"candidate": f"quarterly Q{q + 1}", "window": f"{shift_years(start, -5)} to {start}",
                               "rows": len(refit), "shared_with_yearly": float(shared)})
        log(f"[{time.time() - started:5.0f}s] {year} quarterly Q{q + 1} (window {shift_years(start, -5)} to {start}, "
            f"{shared:.1%} rows shared with yearly)")
    out["quarter"] = dates.dt.quarter.to_numpy()
    out["month"] = dates.dt.month.to_numpy()
    out["year"] = year
    return out, meta


def day_sums(frame, candidates):
    """Per-date counts and sums of squared and absolute log errors for each candidate."""
    parts = {"n": frame.groupby("date").size()}
    y = frame["log1p_auction_volume"].to_numpy(float)
    for c in candidates:
        e = y - np.log1p(frame[c].to_numpy(float))
        g = pd.DataFrame({"date": frame["date"], "se": e ** 2, "ae": np.abs(e)}).groupby("date")
        parts[f"se_{c}"], parts[f"ae_{c}"] = g["se"].sum(), g["ae"].sum()
    return pd.DataFrame(parts)


def paired_bootstrap(days, candidate, reference, seed, draws=2000):
    """Date-block bootstrap of the RMSE and MAE differences (log scale), candidate minus reference."""
    rng = np.random.default_rng(seed)
    n, se_c, se_r = days["n"].to_numpy(), days[f"se_{candidate}"].to_numpy(), days[f"se_{reference}"].to_numpy()
    ae_c, ae_r = days[f"ae_{candidate}"].to_numpy(), days[f"ae_{reference}"].to_numpy()
    idx = rng.integers(0, len(n), size=(draws, len(n)))
    nn = n[idx].sum(1)
    rmse = np.sqrt(se_c[idx].sum(1) / nn) - np.sqrt(se_r[idx].sum(1) / nn)
    mae = (ae_c[idx].sum(1) - ae_r[idx].sum(1)) / nn
    point_rmse = np.sqrt(se_c.sum() / n.sum()) - np.sqrt(se_r.sum() / n.sum())
    point_mae = (ae_c.sum() - ae_r.sum()) / n.sum()
    return {"rmse_change": point_rmse, "rmse_ci_2_5": np.quantile(rmse, 0.025), "rmse_ci_97_5": np.quantile(rmse, 0.975),
            "mae_change": point_mae, "mae_ci_2_5": np.quantile(mae, 0.025), "mae_ci_97_5": np.quantile(mae, 0.975)}
