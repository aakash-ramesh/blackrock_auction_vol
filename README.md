# blackrock_auction_vol

Closing-auction volume prediction with leakage-safe daily features and rolling out-of-time evaluation.

## Where to start

- [`master_research/`](master_research/README.md): consolidated research, from the data through daily and intraday modeling.
- [`feature_template/`](feature_template/README.md): rebuilds the E0–E5 daily features from the raw data (load, clean, build, save), with the formula and source of every feature. [`feature_template/data_build/`](feature_template/data_build/) rebuilds the options data from OptionMetrics on WRDS.

## Environment

The EDA notebooks use `requirements-eda.txt`. Nonlinear model challengers additionally use LightGBM and scikit-learn:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-models.txt
```

## Notebook sequence

Run the numbered notebooks from the repository root. Notebook 05 generates the local, Git-ignored `enriched_daily_panel.parquet`; Notebook 09 freezes the global ridge benchmark; Notebook 16 evaluates nonlinear residual-model challengers against that frozen benchmark.

```bash
.venv/bin/jupyter nbconvert --to notebook --execute \
  notebooks/16_nonlinear_model_challengers.ipynb \
  --output-dir /tmp/blackrock_auction_vol_executed \
  --ExecutePreprocessor.kernel_name=python3 \
  --ExecutePreprocessor.timeout=-1
```

Notebook 16 is generated from `notebooks/build_notebook_16.py`, matching the existing generated-notebook convention. Its compact CSV, JSON, and PNG results are written under `outputs/eda/16_nonlinear_challengers/`; yearly prediction Parquet files are stored in the nested `predictions/` directory.


## Verified local continuation through November 4 2026

The original research remains intact. New reproducibility audits and controlled experiments extend it with verified nonlinear daily models, target comparisons, historical calibration, and noon and 15:30 updates.

- [Detailed project progress report](reports/project_progress_2026_11_04/project_progress_report.md) and [editable Word report](reports/project_progress_2026_11_04/NYSE_Closing_Auction_Project_Progress_Report.docx).
- [Daily panel reconstruction](outputs/reproduction/01_daily_panel/README.md): 23 checks.
- [Saved benchmark reconciliation](outputs/reproduction/02_benchmark_reconciliation/README.md): 81 checks; records the historical Notebook 16 summary discrepancy.
- [Verified compact nonlinear rerun](outputs/reproduction/03_compact_nonlinear/README.md): 60 checks, complete daily evaluation, saved models and preprocessing.
- [Target formulation comparison](outputs/experiments/17_target_formulations/README.md): 92 checks; retains the median-relative log target over tested direct-level and one-day-growth alternatives.
- [Ridge-only target comparison](outputs/experiments/21_ridge_target_definitions/README.md) covers 13 targets, including simple day-over-day growth, and scores all forecasts in auction shares. [Target stability plots](outputs/experiments/21_ridge_target_definitions/target_stability.md) and the [reader notebook](notebooks/21_ridge_target_definition_comparison.ipynb) show the results.
- [Stock and universe target stationarity](outputs/experiments/21_ridge_target_definitions/stock_vs_universe_stationarity.md) compares four individual stocks with daily universe aggregates and reports ADF and KPSS results across the fixed cohort.
- [Full-feature log-growth ridge comparison](outputs/experiments/22_full_feature_ridge_growth/README.md) crosses 58 and 99 daily features with one-day log growth and the current median-relative target.
- [Error diagnosis and calibration](outputs/experiments/18_error_diagnosis_calibration/README.md): 87 checks; no tested correction passes the combined gate.
- [15:30 intraday update](outputs/experiments/19_intraday_1530/README.md): 124 checks; ridge has the best aggregate point estimates and intraday LightGBM passes its information gate.
- [Noon update and matched timing comparison](outputs/experiments/20_intraday_noon/README.md): 124 checks plus timing/source audits; 15:30 improves on noon for both learned update families.

The daily squared-error LightGBM improves mean annual 2022–2024 log RMSE from 0.48764 to 0.46941 versus frozen ridge. On the separate, common regular-session universe, the 15:30 ridge update improves log RMSE from 0.46949 for the daily anchor to 0.45995. These two comparisons use different cohorts. The previously inspected 2025 period is confirmation evidence, not an untouched holdout. No production or economic execution claim is made.

## Spline residual experiment through November 16 2026

The [bounded spline experiment](outputs/experiments/21_spline_residual/README.md) tests a pooled penalized cubic-spline residual model and the identical spline plus a shrunk stock-specific residual effect. Both use the frozen 58-feature set, five-year rolling folds, previous-year validation, the median-relative log target, and verified daily anchors. The pooled spline improves modestly on frozen ridge but remains materially behind squared-error LightGBM. The shrunk stock effect is statistically indistinguishable from the pooled spline in development and is not retained. All 20 forecast and reconstruction checks pass.

The [tail-aware mixture experiment](outputs/experiments/22_tail_mixture/README.md) adds a historically selected spike-probability classifier and separate normal/spike residual regressors. Its log-space mixture improves development log RMSE from 0.46941 to 0.46852 and WAPE from 35.45% to 35.14%, with a favorable paired log-MAE interval. The gain is below the project's 0.002 practical RMSE threshold and negative aggregate bias worsens, so the model remains a promising challenger rather than replacing the daily LightGBM anchor. All 24 checks pass.

### Reproduce the new stages

Use the existing project model environment and run these scripts sequentially from the repository root:

```sh
python notebooks/reproduce_daily_panel.py
python notebooks/reconcile_saved_benchmarks.py
python notebooks/reproduce_compact_nonlinear.py
python notebooks/compare_target_formulations.py
python notebooks/diagnose_and_calibrate.py
python notebooks/build_intraday_1530_update.py
python notebooks/build_intraday_noon_update.py
python notebooks/compare_intraday_times.py
python notebooks/run_spline_residual_experiment.py
python notebooks/run_tail_mixture_experiment.py
```

For the macOS environment used in these runs, LightGBM required the local OpenMP library path:

```sh
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
```

Use an OpenMP installation appropriate to your own platform if that local path does not exist. Recorded environment versions and lockfiles are retained in the reproduction outputs. Report authoring additionally uses `requirements-reports.txt`.

### What is committed and what stays local

The repository includes new scripts, reader and executed notebooks, reports, fitted model files, preprocessing/reconstruction settings, numerical summaries, diagnostics, figures, validation checks, source fingerprints, and sample fingerprints. Approximately 6.95 GB of regenerated Parquet files (panels, sampled training rows and row-level forecasts) and local databases are omitted from this commit. An exact path/size inventory is in [generated_artifacts_not_committed.json](outputs/generated_artifacts_not_committed.json). Recreate those files by running the stages above with the existing source data. Fingerprints document the original run; exact reproduction can depend on the recorded software versions and sampling behavior.

The reader notebooks display committed compact results without retraining. Scripts that rebuild summaries or verify row-level forecasts require the regenerated local Parquet files. The noon comparison reuses historical sample keys produced by the 15:30 stage, so the stated order matters. Local virtual environments and rendering/cache files are not committed.


## Intraday continuation through November 16 2026

The original annual forecasts remain preserved. New retrospective studies are documented here:

- [21 — Frozen forecast robustness](outputs/experiments/21_intraday_robustness/README.md).
- [22 — Matched daily-only ridge control](outputs/experiments/22_intraday_ridge_control/README.md).
- [23 — Feature-group ablation](outputs/experiments/23_intraday_feature_ablation/findings.md).
- [24 — Historical correction shrinkage](outputs/experiments/24_intraday_shrinkage/findings.md).
- [25 — Direct metric-matched evaluation and forward-data audit](outputs/experiments/25_frozen_intraday_evaluation/README.md).
- [26 — Quarterly walk-forward audit](outputs/experiments/26_quarterly_intraday_audit/README.md).
- [Complete intraday research report](reports/intraday_progress_2026_11_16/intraday_research_report.md) and [editable Word report](reports/intraday_progress_2026_11_16/NYSE_Intraday_Forecasting_Research_Report.docx).

Reader notebooks 22–26 are in `notebooks/`. Each study's README and notebook identify its fitting and summary scripts. Run fitting stages in numerical order using the existing project environment and source data. Quarterly fitting saves actual sample keys, preprocessors, coefficients and full forecasts locally; the committed fingerprints and fold manifest document the run. Generated Parquet files and local databases are not included in this update. See [the publication inventory](outputs/intraday_publication_2026_11_16.json) for omitted files.

The quarterly audit passes 178 checks and improves on the daily anchor in all 16 quarters of 2022–2025. Its small development advantage over the annual intraday ridge is not established by the paired intervals. All years were previously inspected, so this remains retrospective evidence. The local forward-data audit finds core source coverage ending December 31, 2025; no new forward period was scored.

## Daily model experiments 16a–16h (through December 1 2026)

These notebooks try to improve the daily forecast made by the close of the previous trading day. Each one is tested against the Notebook 16 protocol: residual target against the 20-day median, five-year rolling windows, 2022–2024 development and 2025 confirmation. A candidate replaces the champion only if it is at least 0.002 better in mean development log RMSE, no development year is more than 0.002 worse, and a paired date-block log-MAE bootstrap favours it. The full story, covering why each idea was tried, how it was run and how it compared, is in the [daily model experiments report](reports/daily_model_experiments/daily_model_experiments_report.md) and its [Word version](reports/daily_model_experiments/NYSE_Closing_Auction_Daily_Model_Experiments.docx).

| Notebook | Question | Outcome |
| --- | --- | --- |
| `16a_lightgbm_improvements` | Ratio features, 3× training rows, wider tuning, linear trees | **Champion `lgbm_61_ratios_large_tuned`**: development log RMSE 0.4636, against 0.4879 for the frozen ridge |
| `16b_catboost_challenger` | CatBoost on the same rows and features | Ties the champion (0.4637); not adopted |
| `16c_regime_motivation` | Do market regimes leave room in the champion's errors? (analysis) | Hindsight ceiling about 0.001; weak case |
| `16d_hmm_regime_features` | HMM regime probabilities as LightGBM features | Every variant worse; rejected |
| `16e_sequence_neural_networks` | CNN + inception + LSTM on 60-day histories, MLP, 50/50 blend | No network passes; blend gain is diversification only |
| `16f_stock_bias_correction` | Per-stock bias, learned from honest out-of-sample errors, added after the champion | −0.0009 in development, every year better; below the threshold |
| `16g_stock_bias_features` | The same bias information as LightGBM features (two-level stacking) | Does not pass or beat 16f; model learns to trust the bias only about 6% |
| `16h_refit_frequency_pilot` | Quarterly instead of yearly refits (2024–2025 pilot) | No gain (+0.0005); yearly refits stay |

**Code.** Each notebook is generated by `notebooks/build_notebook_16X.py`; edit the builder, not the notebook. Shared helpers live in `notebooks/`:
- `challenger_utils.py`: protocol, data loading, folds and the replacement rule
- `regime_utils.py`: 16c and 16d
- `sequence_utils.py`: 16e
- `bias_utils.py`: honest error stream, bias estimators and bias features (16f and 16g)
- `refit_utils.py`: hash-sampled refits and paired bootstrap (16h)

**Running.** Run from `notebooks/` (or the repository root) with the project environment (`requirements-models.txt`), for example:

```bash
cd notebooks
python build_notebook_16f.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 16f_stock_bias_correction.ipynb
```

Set `CHALLENGER_SMOKE=1` for a quick end-to-end run on tiny samples; results then go to `outputs/eda/<name>_smoke/`. Run 16a before 16f–16h, which read its champion forecasts, and run 16f before 16g, which reads 16f's cached error stream. Approximate run times on the laptop used: 16f about 1 hour (mostly the walk-forward fits), 16g 1.5–2 hours and 16h about 17 minutes.

**Outputs.** Compact CSV, JSON and PNG results are committed under `outputs/eda/16X_*/`. The 16f, 16g and 16h folders each have a README explaining their mechanism and files. Row-level forecasts (`predictions/`) and 16f's cached walk-forward forecasts (`error_stream/`) are git-ignored (about 650 MB across the series); rerun the notebooks to rebuild them.
