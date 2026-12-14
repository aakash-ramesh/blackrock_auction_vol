"""Stock-level bias experiments (Notebooks 16f and 16g).

1. An honest error stream: out-of-sample errors of the champion recipe (lgbm_61_ratios_large_tuned)
   for every eligible stock-day 2016-2025. 2016-2021 come from walk-forward annual fits made here;
   2022-2025 reuse Notebook 16a's champion forecasts (same recipe, same seeds).
2. Bias estimators run day by day over that stream: rolling mean, EWMA and a Kalman local-level
   filter. The bias for day t only uses errors from days before t.
3. Bias features for LightGBM (16g), built from the same stream.

Error convention: err = log1p(actual) - log1p(forecast), so a positive bias means the model
under-forecasts that stock and the correction adds the bias to the log forecast.
"""

import gc
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from auction_volume import challenger_utils as cu
from auction_volume.challenger_utils import fit_preprocessor, apply_preprocessor

# ---------------------------------------------------------------------------
# Champion recipe (identical to Notebook 16a step D)
# ---------------------------------------------------------------------------

N_JOBS = 6
CAP = 3000
TUNED_GRID = [
    {"learning_rate": 0.05, "num_leaves": 63,  "min_child_samples": 300,  "subsample": 0.8, "colsample_bytree": 0.70, "reg_lambda": 5.0},
    {"learning_rate": 0.05, "num_leaves": 127, "min_child_samples": 500,  "subsample": 0.8, "colsample_bytree": 0.85, "reg_lambda": 10.0},
    {"learning_rate": 0.05, "num_leaves": 255, "min_child_samples": 1000, "subsample": 0.7, "colsample_bytree": 0.70, "reg_lambda": 20.0},
    {"learning_rate": 0.03, "num_leaves": 127, "min_child_samples": 200,  "subsample": 1.0, "colsample_bytree": 0.60, "reg_lambda": 5.0},
    {"learning_rate": 0.05, "num_leaves": 31,  "min_child_samples": 100,  "subsample": 0.8, "colsample_bytree": 0.85, "reg_lambda": 1.0},
    {"learning_rate": 0.03, "num_leaves": 255, "min_child_samples": 500,  "subsample": 0.8, "colsample_bytree": 0.85, "reg_lambda": 10.0},
    {"learning_rate": 0.05, "num_leaves": 127, "min_child_samples": 2000, "subsample": 0.9, "colsample_bytree": 0.60, "reg_lambda": 1.0},
    {"learning_rate": 0.03, "num_leaves": 63,  "min_child_samples": 1000, "subsample": 0.7, "colsample_bytree": 0.85, "reg_lambda": 20.0},
]
TUNED_GRID = [{"objective": "regression", "max_bin": 127, "reg_alpha": 0.1, "subsample_freq": 1, **c} for c in TUNED_GRID]


def lgbm_fit(x, y, x_val, y_val, config, seed):
    model = lgb.LGBMRegressor(n_estimators=CAP, random_state=seed, n_jobs=N_JOBS, deterministic=True,
                              force_col_wise=True, verbosity=-1, **config)
    model.fit(x, y, eval_set=[(x_val, y_val)], eval_metric="rmse",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model, int(model.best_iteration_)


def lgbm_refit(x, y, config, iterations, seed):
    model = lgb.LGBMRegressor(n_estimators=iterations, random_state=seed, n_jobs=N_JOBS, deterministic=True,
                              force_col_wise=True, verbosity=-1, **config)
    return model.fit(x, y)


def lgbm_importance(model):
    return model.booster_.feature_importance(importance_type="gain")


CHAMPION_TREE = "lgbm_61_ratios_large_tuned"
LGBM_16A = cu.EDA / "16a_lightgbm_improvements"  # full-run forecasts, also used in smoke mode
WALK_YEARS = list(range(2016, 2022))
REUSE_YEARS = [2022, 2023, 2024, 2025]
EVENT_COLUMNS = ["quarterly_options_expiry", "monthly_options_expiry", "is_last_trading_day_month",
                 "is_last_trading_day_quarter", "is_early_close"]


def load_dates(start, end, sample_rows=None, seed=cu.SEED):
    """Eligible rows with start <= date < end; same query and sampling as challenger_utils.load_period."""
    sample = f"USING SAMPLE {sample_rows} ROWS (reservoir, {seed})" if sample_rows else ""
    frame = cu.sql(f"""
        SELECT * FROM (
            SELECT {cu._select} FROM read_parquet('{cu.PANEL}')
            WHERE eligible_target
              AND date >= DATE '{start}' AND date < DATE '{end}'
        ) {sample}
    """)
    return frame.sort_values(["date", "permno"], kind="mergesort").reset_index(drop=True)


def level1_windows(year):
    """Training windows for the level-1 forecast of `year` (expanding until five years exist)."""
    if year == 2016:  # only 2015 exists: tune on Jan-Sep, validate on Oct-Dec, refit on all of 2015
        return {"tune": ("2015-01-01", "2015-10-01"), "validation": ("2015-10-01", "2016-01-01"),
                "refit": ("2015-01-01", "2016-01-01")}
    return {"tune": (f"{max(2015, year - 6)}-01-01", f"{year - 1}-01-01"),
            "validation": (f"{year - 1}-01-01", f"{year}-01-01"),
            "refit": (f"{max(2015, year - 5)}-01-01", f"{year}-01-01")}


def window_years(year):
    start, end = level1_windows(year)["refit"]
    return int(end[:4]) - int(start[:4])


def fit_level1(year, log=print):
    """Champion recipe trained only on data before `year`; forecasts every eligible row of `year`."""
    rows = cu.TIERS["large"]
    windows = level1_windows(year)
    tune = load_dates(*windows["tune"], rows["tune"], cu.SEED + year)
    validation = load_dates(*windows["validation"], rows["validation"], cu.SEED + 100 + year)
    refit = load_dates(*windows["refit"], rows["refit"], cu.SEED + 200 + year)
    test = load_dates(f"{year}-01-01", f"{year + 1}-01-01")

    x_tune, prep_tune = fit_preprocessor(tune, cu.CONTINUOUS, cu.BOOLEAN, cu.CATEGORICAL)
    x_validation = apply_preprocessor(validation, prep_tune, cu.CONTINUOUS, cu.BOOLEAN, cu.CATEGORICAL)
    y_tune, validation_base = cu.residual_target_and_base(tune, validation)
    y_validation_log = validation["log1p_auction_volume"].to_numpy(float)
    tune_log = tune["log1p_auction_volume"].to_numpy(float)
    tune_mask = cu.feature_mask(prep_tune, cu.RATIO_SET)
    best = None
    for number, config in enumerate(TUNED_GRID[:1] if cu.SMOKE else TUNED_GRID):
        model, iterations = lgbm_fit(x_tune[:, tune_mask], y_tune, x_validation[:, tune_mask],
                                     y_validation_log - validation_base, config, cu.SEED + year + number)
        prediction = cu.final_log_prediction(model.predict(x_validation[:, tune_mask]), validation_base, tune_log)
        rmse = float(np.sqrt(np.mean((y_validation_log - prediction) ** 2)))
        if best is None or rmse < best["validation_rmse_log"]:
            best = {"config_id": number, "config": config, "iterations": iterations, "validation_rmse_log": rmse}
        del model
    x_refit, prep = fit_preprocessor(refit, cu.CONTINUOUS, cu.BOOLEAN, cu.CATEGORICAL)
    y_refit, _ = cu.residual_target_and_base(refit, refit)
    mask = cu.feature_mask(prep, cu.RATIO_SET)
    model = lgbm_refit(x_refit[:, mask], y_refit, best["config"], max(25, best["iterations"]), cu.SEED + 300 + year)
    x_test = apply_preprocessor(test, prep, cu.CONTINUOUS, cu.BOOLEAN, cu.CATEGORICAL)
    _, test_base = cu.residual_target_and_base(refit[["auction_volume", "median20_auction_volume", "log1p_auction_volume"]], test)
    prediction_log = cu.final_log_prediction(model.predict(x_test[:, mask]), test_base,
                                             refit["log1p_auction_volume"].to_numpy(float))
    out = test[["date", "permno", "auction_volume", "log1p_auction_volume"]].copy()
    out["forecast"] = np.maximum(np.expm1(prediction_log), 0)
    meta = {"year": year, **{f"{k}_window": f"{v[0]} to {v[1]}" for k, v in windows.items()},
            "window_years": window_years(year), "rows_tune": len(tune), "rows_validation": len(validation),
            "rows_refit": len(refit), "rows_forecast": len(test), "config_id": best["config_id"],
            "iterations": max(25, best["iterations"]), "validation_rmse_log": best["validation_rmse_log"]}
    del tune, validation, refit, test, x_tune, x_validation, x_refit, x_test, model
    gc.collect()
    return out, meta


def write_parquet(frame, path):
    cu.con.register("frame_to_write", frame)
    cu.con.execute(f"COPY frame_to_write TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    cu.con.unregister("frame_to_write")


def build_error_stream(out_dir, log=print):
    """Level-1 forecasts 2016-2025 joined with event flags and size deciles.

    Walk-forward years are cached in out_dir/error_stream/; delete that folder to refit them.
    """
    stream_dir = out_dir / "error_stream"
    stream_dir.mkdir(parents=True, exist_ok=True)
    frames, metas = [], []
    started = time.time()
    for year in WALK_YEARS:
        path, meta_path = stream_dir / f"level1_{year}.parquet", stream_dir / f"level1_{year}.json"
        if path.exists() and meta_path.exists():
            frame, meta = cu.sql(f"SELECT * FROM read_parquet('{path}')"), json.loads(meta_path.read_text())
            log(f"[{time.time() - started:6.0f}s] {year}: loaded cached level-1 forecasts")
        else:
            frame, meta = fit_level1(year, log)
            write_parquet(frame, path)
            meta_path.write_text(json.dumps(meta, indent=2))
            log(f"[{time.time() - started:6.0f}s] {year}: fitted on {meta['refit_window']} "
                f"(config {meta['config_id']}, {meta['iterations']} trees)")
        frames.append(frame.assign(source="walk-forward fit"))
        metas.append(meta)
    for year in REUSE_YEARS:
        path = LGBM_16A / "predictions" / f"lgbm_improvements_predictions_{year}.parquet"
        frames.append(cu.sql(f"""SELECT date, permno, auction_volume, log1p_auction_volume, {CHAMPION_TREE} AS forecast
                                 FROM read_parquet('{path}')""").assign(source="Notebook 16a"))
        metas.append({"year": year, "refit_window": f"{year - 5}-01-01 to {year}-01-01", "window_years": 5,
                      "source": "Notebook 16a champion"})
    stream = pd.concat(frames, ignore_index=True)
    stream["date"] = pd.to_datetime(stream["date"]).astype("datetime64[ns]")
    stream["year"] = stream["date"].dt.year
    stream["log_forecast"] = np.log1p(stream["forecast"].to_numpy(float))
    stream["err"] = stream["log1p_auction_volume"].to_numpy(float) - stream["log_forecast"]
    stream["window_years"] = stream["year"].map(window_years)
    stream["train_end_year"] = stream["year"] - 1  # every level-1 model's refit window ends before its year
    flags = cu.sql(f"""
        SELECT date, permno, ({' OR '.join(f'coalesce({c}, false)' for c in EVENT_COLUMNS)}) AS event_day,
               size_decile, prior_auction_observations
        FROM read_parquet('{cu.PANEL}') WHERE eligible_target AND year >= 2016
    """)
    flags["date"] = pd.to_datetime(flags["date"]).astype("datetime64[ns]")
    stream = stream.merge(flags, on=["date", "permno"], how="left", validate="one_to_one")
    stream = stream.sort_values(["date", "permno"], kind="mergesort").reset_index(drop=True)
    return stream, pd.DataFrame(metas)


# ---------------------------------------------------------------------------
# Matrices: one row per trading date, one column per stock
# ---------------------------------------------------------------------------

def stream_matrices(stream):
    dates = np.sort(stream["date"].unique())
    stocks = np.sort(stream["permno"].unique())
    di = np.searchsorted(dates, stream["date"].to_numpy())
    si = np.searchsorted(stocks, stream["permno"].to_numpy())
    shape = (len(dates), len(stocks))
    E = np.full(shape, np.nan)
    E[di, si] = stream["err"].to_numpy(float)
    EV = np.zeros(shape, dtype=bool)
    EV[di, si] = stream["event_day"].fillna(False).to_numpy(bool)
    DEC = np.full(shape, np.nan)
    DEC[di, si] = stream["size_decile"].to_numpy(float)
    years = pd.DatetimeIndex(dates).year.to_numpy()
    return {"dates": dates, "stocks": stocks, "di": di, "si": si, "E": E, "EV": EV, "DEC": DEC,
            "years": years, "year_list": sorted(set(years))}


def group_start(M, clip=1.0):
    """Starting bias for a stock: mean (clipped) error of its size decile in the previous calendar year."""
    E, DEC, years = np.clip(M["E"], -clip, clip), M["DEC"], M["years"]
    start = np.zeros_like(E)
    for year in M["year_list"]:
        previous = years == year - 1
        current = years == year
        if not previous.any():
            continue
        e, d = E[previous].ravel(), DEC[previous].ravel()
        ok = np.isfinite(e) & np.isfinite(d)
        means = pd.Series(e[ok]).groupby(d[ok]).mean()
        block = DEC[current]
        start[current] = np.nan_to_num(pd.Series(block.ravel()).map(means).to_numpy().reshape(block.shape))
    return start


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

BOUNDARY = {"carry": 1.0, "halve": 0.5, "reset": 0.0}


def config_grid(family):
    common = [{"clip": c, "skip_events": s, "boundary": b}
              for c in (0.5, 1.0, np.inf) for s in (False, True) for b in BOUNDARY]
    if family == "rolling":
        rows = [{"window": w, **c} for w in (20, 60, 120, 250, 500) for c in common]
    elif family == "ewma":
        rows = [{"half_life": h, "alpha": 1 - 0.5 ** (1 / h), **c} for h in (10, 20, 40, 80, 160, 320, 640) for c in common]
    else:  # kalman, kalman_group
        rows = [{"q": q, "p0": p, **c} for q in (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3) for p in (0.005, 0.02, 0.08, 0.3) for c in common]
    return pd.DataFrame(rows)


def _new_stats(n_configs, n_years):
    return {"eb": np.zeros((n_configs, n_years, 2)), "bb": np.zeros((n_configs, n_years, 2)),
            "ee": np.zeros((n_years, 2)), "n": np.zeros((n_years, 2))}


def run_adaptive(M, configs, kind, group=None, record=False):
    """EWMA (kind="ewma") or Kalman local level (kind="kalman") for many configurations at once.

    Kalman: bias b_t = b_{t-1} + drift (variance q per trading day); error_t = b_t + noise (variance 1,
    so q and p0 are ratios to the noise variance). EWMA: fixed gain alpha per observed error.
    Each stock starts at its first appearance (at 0, or at `group` for Kalman with a group start).
    At each new calendar year (a new level-1 model) the boundary rule carries, halves or resets the bias.

    Returns accumulated statistics for honest selection, or (record=True, one configuration)
    the predicted bias for every stock-day (and the Kalman variance).
    """
    E, EV, years = M["E"], M["EV"], M["years"]
    T, S = E.shape
    C = len(configs)
    year_index = {y: i for i, y in enumerate(M["year_list"])}
    clip = configs["clip"].to_numpy(float)[:, None]
    skip = configs["skip_events"].to_numpy(bool)[:, None]
    halve = (configs["boundary"] == "halve").to_numpy()
    reset = (configs["boundary"] == "reset").to_numpy()
    if kind == "kalman":
        q = configs["q"].to_numpy(float)[:, None]
        p0 = configs["p0"].to_numpy(float)[:, None]
    else:
        alpha = configs["alpha"].to_numpy(float)[:, None]
    x = np.zeros((C, S))
    P = np.zeros((C, S))
    init = np.zeros((C, S), dtype=bool)
    stats = _new_stats(C, len(year_index))
    if record:
        bias_out, var_out = np.full((T, S), np.nan), np.full((T, S), np.nan)
    for t in range(T):
        if t > 0 and years[t] != years[t - 1]:
            x[halve] *= 0.5
            x[reset] = 0.0
            if kind == "kalman":
                P[halve] = 0.25 * P[halve] + 0.75 * np.broadcast_to(p0, P.shape)[halve]
            init[reset] = False  # reset stocks restart from 0 (or the group start) at their next error
        if kind == "kalman":
            P += q * init
        e_row = E[t]
        idx = np.flatnonzero(np.isfinite(e_row))
        if idx.size == 0:
            continue
        new = ~init[:, idx]
        if new.any():
            start = group[t, idx][None, :] if group is not None else 0.0
            x[:, idx] = np.where(new, start, x[:, idx])
            if kind == "kalman":
                P[:, idx] = np.where(new, p0, P[:, idx])
            init[:, idx] = True
        b = x[:, idx]
        e = e_row[idx]
        ev = EV[t, idx]
        if record:
            bias_out[t, idx] = b[0]
            if kind == "kalman":
                var_out[t, idx] = P[0, idx]
        else:
            y = year_index[years[t]]
            for typ, m in ((0, ~ev), (1, ev)):
                if m.any():
                    stats["eb"][:, y, typ] += b[:, m] @ e[m]
                    stats["bb"][:, y, typ] += np.einsum("ij,ij->i", b[:, m], b[:, m])
                    stats["ee"][y, typ] += float(e[m] @ e[m])
                    stats["n"][y, typ] += int(m.sum())
        ec = np.clip(e[None, :], -clip, clip)
        update = ~(skip & ev[None, :])
        if kind == "kalman":
            Pi = P[:, idx]
            gain = Pi / (Pi + 1.0) * update
            x[:, idx] = b + gain * (ec - b)
            P[:, idx] = (1.0 - gain) * Pi
        else:
            x[:, idx] = b + alpha * update * (ec - b)
    if record:
        return bias_out, (var_out if kind == "kalman" else None)
    return stats


def rolling_bias(M, window, clip, skip_events, boundary):
    """Mean of the stock's errors over the previous `window` trading dates (t-window .. t-1).

    Errors made by an earlier calendar year's model are weighted 1, 0.5 or 0 (carry, halve, reset).
    Fewer than 5 (weighted) errors gives 0.
    """
    E, EV, years = M["E"], M["EV"], M["years"]
    T = E.shape[0]
    V = np.clip(E, -clip, clip)
    if skip_events:
        V = np.where(EV, np.nan, V)
    observed = np.isfinite(V)
    C1 = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(np.where(observed, V, 0.0), axis=0)])
    N1 = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(observed, axis=0)])
    t = np.arange(T)
    lo = np.maximum(t - window, 0)
    year_start = np.searchsorted(years, years, side="left")  # dates are sorted, so years are too
    lo_same = np.maximum(lo, year_start)
    s_all, n_all = C1[t] - C1[lo], N1[t] - N1[lo]
    s_same, n_same = C1[t] - C1[lo_same], N1[t] - N1[lo_same]
    w = BOUNDARY[boundary]
    total = s_same + w * (s_all - s_same)
    count = n_same + w * (n_all - n_same)
    return np.where(count >= 5, total / np.maximum(count, 1e-12), 0.0)


def rolling_stats(M, configs):
    di, si = M["di"], M["si"]
    e = M["E"][di, si]
    ev = M["EV"][di, si].astype(int)
    year_index = {y: i for i, y in enumerate(M["year_list"])}
    yi = np.array([year_index[y] for y in M["years"]])[di]
    key = yi * 2 + ev
    n_keys = len(year_index) * 2
    stats = _new_stats(len(configs), len(year_index))
    stats["ee"] = np.bincount(key, weights=e * e, minlength=n_keys).reshape(-1, 2)
    stats["n"] = np.bincount(key, minlength=n_keys).reshape(-1, 2).astype(float)
    for c, row in enumerate(configs.itertuples()):
        b = rolling_bias(M, row.window, row.clip, row.skip_events, row.boundary)[di, si]
        stats["eb"][c] = np.bincount(key, weights=e * b, minlength=n_keys).reshape(-1, 2)
        stats["bb"][c] = np.bincount(key, weights=b * b, minlength=n_keys).reshape(-1, 2)
    return stats


def family_stats(M, family, configs, group=None):
    if family == "rolling":
        return rolling_stats(M, configs)
    return run_adaptive(M, configs, "ewma" if family == "ewma" else "kalman",
                        group=group if family == "kalman_group" else None)


def family_bias(M, family, config, group=None):
    """Predicted bias for every stock-day under one configuration (a dict or Series)."""
    if family == "rolling":
        return rolling_bias(M, int(config["window"]), config["clip"], bool(config["skip_events"]), config["boundary"]), None
    frame = pd.DataFrame([dict(config)])
    return run_adaptive(M, frame, "ewma" if family == "ewma" else "kalman",
                        group=group if family == "kalman_group" else None, record=True)


def select(stats, configs, year_list, tune_years, shrink):
    """Best configuration, apply mode and shrink on `tune_years` (pooled log RMSE).

    apply "all": correct every day; "regular": leave event days uncorrected.
    shrink=True picks k in [0, 1] by least squares on the tuning years; otherwise k = 1.
    """
    yi = [year_list.index(y) for y in tune_years]
    ee, n = stats["ee"][yi].sum(), stats["n"][yi].sum()
    best = None
    for apply, types in (("all", [0, 1]), ("regular", [0])):
        eb = stats["eb"][:, yi][:, :, types].sum(axis=(1, 2))
        bb = stats["bb"][:, yi][:, :, types].sum(axis=(1, 2))
        k = np.clip(np.divide(eb, bb, out=np.zeros_like(eb), where=bb > 0), 0, 1) if shrink else np.ones_like(eb)
        rmse = np.sqrt((ee - 2 * k * eb + k * k * bb) / n)
        c = int(np.argmin(rmse))
        if best is None or rmse[c] < best["tune_rmse"]:
            best = {"config_index": c, "apply": apply, "k": float(k[c]), "tune_rmse": float(rmse[c]),
                    "no_correction_rmse": float(np.sqrt(ee / n))}
    return {**best, **configs.iloc[best["config_index"]].to_dict()}


def stats_rmse(stats, year_list, years, config_index, apply, k):
    """Pooled log RMSE of one configuration on `years` (before the non-negative floor)."""
    yi = [year_list.index(y) for y in years]
    types = [0, 1] if apply == "all" else [0]
    ee, n = stats["ee"][yi].sum(), stats["n"][yi].sum()
    eb = stats["eb"][config_index][yi][:, types].sum()
    bb = stats["bb"][config_index][yi][:, types].sum()
    return float(np.sqrt((ee - 2 * k * eb + k * k * bb) / n))


# ---------------------------------------------------------------------------
# Bias features for LightGBM (Notebook 16g)
# ---------------------------------------------------------------------------

FEATURE_CLIP = 1.0


def _window_sums(V, window):
    observed = np.isfinite(V)
    C1 = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(np.where(observed, V, 0.0), axis=0)])
    C2 = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(np.where(observed, V * V, 0.0), axis=0)])
    N1 = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(observed, axis=0)])
    P1 = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(observed & (V > 0), axis=0)])
    t = np.arange(V.shape[0])
    lo = np.maximum(t - window, 0)
    return C1[t] - C1[lo], C2[t] - C2[lo], N1[t] - N1[lo], P1[t] - P1[lo]


def _ewma(V, alpha, update_mask):
    """EWMA over each stock's earlier observations; value recorded before the day's update."""
    T, S = V.shape
    x, init = np.zeros(S), np.zeros(S, dtype=bool)
    out = np.full((T, S), np.nan)
    for t in range(T):
        row = np.isfinite(V[t])
        init |= row
        out[t, init] = x[init]
        upd = row & update_mask[t]
        x[upd] += alpha * (V[t, upd] - x[upd])
    return out


def bias_features(M, kalman_config, smoke=False):
    """One row per stream stock-day; every value uses only errors from earlier days.

    All errors are clipped at +-1 before use. Regular-day features skip event-day errors;
    the event-day bias uses event-day errors only.
    """
    E, EV = M["E"], M["EV"]
    V = np.clip(E, -FEATURE_CLIP, FEATURE_CLIP)
    observed = np.isfinite(V)
    kal_bias, kal_var = run_adaptive(M, pd.DataFrame([dict(kalman_config)]), "kalman", record=True)
    regular = observed & ~EV
    ewma20 = _ewma(np.where(regular, V, np.nan), 1 - 0.5 ** (1 / 20), regular)
    ewma120 = _ewma(np.where(regular, V, np.nan), 1 - 0.5 ** (1 / 120), regular)
    events = observed & EV
    event_bias = _ewma(np.where(events, V, np.nan), 1 - 0.5 ** (1 / 8), events)
    s60, q60, n60, p60 = _window_sums(V, 60)
    _, _, n250, _ = _window_sums(V, 250)
    with np.errstate(invalid="ignore", divide="ignore"):
        std60 = np.where(n60 >= 10, np.sqrt(np.maximum(q60 / n60 - (s60 / n60) ** 2, 0)), np.nan)
        pos60 = np.where(n60 >= 10, p60 / n60, np.nan)
    last = pd.DataFrame(np.vstack([np.full((1, V.shape[1]), np.nan), V[:-1]])).ffill(limit=4).to_numpy()
    di, si = M["di"], M["si"]
    frame = pd.DataFrame({
        "date": M["dates"][di], "permno": M["stocks"][si],
        "bias_kalman": kal_bias[di, si], "bias_kalman_var": kal_var[di, si],
        "bias_ewma20": ewma20[di, si], "bias_ewma120": ewma120[di, si],
        "bias_event": event_bias[di, si], "bias_err_std60": std60[di, si],
        "bias_err_count250": n250[di, si], "bias_pos_share60": pos60[di, si],
        "bias_last_err": last[di, si],
    })
    return frame


BIAS_FEATURES = ["bias_kalman", "bias_kalman_var", "bias_ewma20", "bias_ewma120", "bias_event",
                 "bias_err_std60", "bias_err_count250", "bias_pos_share60", "bias_last_err"]


def slow_features_for_stock(stream, permno, kalman_config):
    """Independent per-stock recomputation (plain Python loop) of three features, for the leakage check."""
    s = stream[stream.permno == permno].sort_values("date")
    all_dates = np.sort(stream["date"].unique())
    x = p = None
    ew, out = 0.0, []
    previous_year = None
    position = {d: i for i, d in enumerate(all_dates)}
    last_t = None
    for row in s.itertuples():
        t = position[row.date]
        if previous_year is not None and row.year != previous_year and x is not None:
            if kalman_config["boundary"] == "halve":
                x, p = 0.5 * x, 0.25 * p + 0.75 * kalman_config["p0"]
            elif kalman_config["boundary"] == "reset":
                x = None
        if x is None:
            x, p = 0.0, kalman_config["p0"]
        else:
            p = p + kalman_config["q"] * (t - last_t)
        out.append({"date": row.date, "slow_kalman": x, "slow_ewma20": ew if len(out) else 0.0})
        e = float(np.clip(row.err, -kalman_config["clip"], kalman_config["clip"]))
        if not (kalman_config["skip_events"] and row.event_day):
            gain = p / (p + 1.0)
            x, p = x + gain * (e - x), (1 - gain) * p
        if not row.event_day:
            ew += (1 - 0.5 ** (1 / 20)) * (float(np.clip(row.err, -1, 1)) - ew)
        previous_year, last_t = row.year, t
    return pd.DataFrame(out)
