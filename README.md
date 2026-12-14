# NYSE closing-auction volume forecasting

Research on predicting closing-auction volume for individual NYSE stocks, using daily information and intraday updates. The repository covers data quality, feature construction, rolling out-of-time model evaluation, and empirical analysis of auction activity.

## Start here

For a first read, use the **consolidated notebooks in [`master_research/`](master_research/README.md)**. They explain the research and collect the main results. The separate [`notebooks/`](notebooks/) directory holds the original detailed studies; the two notebook series have separate numbering. Reusable Python code lives in [`src/auction_volume/`](src/auction_volume/), and fitting/audit runners and notebook builders live in [`scripts/`](scripts/).

| If you want to… | Start with |
| --- | --- |
| Understand the data, target, and features | Master [01 — data quality](master_research/01_raw_data_eda_and_imputation.ipynb), [02 — targets](master_research/02_target_variables.ipynb), and [03 — features](master_research/03_features_and_transformations.ipynb) |
| See the daily-model conclusion | [Master 09 — daily results and decision](master_research/09_daily_model_results_and_decision.ipynb), then the [results ledger guide](outputs/experiments/31_daily_model_summary/README.md) |
| Understand the intraday updates | [Master 10 — intraday forecasts and controls](master_research/10_intraday_forecasts_controls_and_pairings.ipynb), then [11 — sequential updates and Kalman filters](master_research/11_sequential_intraday_and_kalman_filters.ipynb) |
| Study auction-volume relationships | [Master 13 — empirical literature study](master_research/13_auction_volume_empirical_literature_study.ipynb) and its [evidence tables](master_research/empirical_evidence/) |
| Build the standalone E0–E5 feature specifications | [Feature-template guide](feature_template/README.md) |
| Rebuild the modeling panel or run experiments | [Setup](#setup) and [reproduction guidance](#reproducing-the-analysis) below |

Read saved notebook outputs before executing them; some notebooks fit models and can take hours. Master notebook 09 summarizes completed studies without retraining. Master notebook 12 is reserved for execution-control work, so the numbering intentionally skips from 11 to 13.

**Contents:** [Repository map](#repository-map) · [Research workflow](#research-workflow) · [Setup](#setup) · [Data and artifacts](#data-and-artifacts) · [Reproduction](#reproducing-the-analysis) · [Detailed studies](#detailed-studies-and-reports)

## Repository map

| Location | Purpose and how to use it |
| --- | --- |
| [`master_research/`](master_research/README.md) | Main reading path: consolidated narrative and results. Its README indexes every master notebook. |
| [`notebooks/`](notebooks/) | Original numbered analysis notebooks and intraday sprint notebooks, with saved results. |
| [`src/auction_volume/`](src/auction_volume/) | Importable shared preprocessing, model, regime, sequence, bias, refit, and intraday harness code. |
| [`scripts/`](scripts/) | Runnable experiments, data reconstruction, audits, summaries, and notebook builders. Script basenames are preserved from the earlier layout. |
| [`feature_template/`](feature_template/README.md) | Standalone E0–E5 feature pipeline, formulas, and source-data rebuild notebooks. This is separate from the enriched modeling panel. |
| [`blackrock_data/`](blackrock_data/) | Source datasets, reference tables, configuration, manifests, and quality checks. |
| [`outputs/eda/`](outputs/eda/) | Original notebook results and the 16a–16h daily experiments: feature catalogs, benchmarks, metrics, and diagnostics. |
| [`outputs/reproduction/`](outputs/reproduction/) | Isolated panel reconstruction and audits of historical benchmarks. |
| [`outputs/experiments/`](outputs/experiments/) | Later daily/intraday studies, fitted artifacts, and consolidated audits. Each study's README or findings file explains its protocol and files. |
| [`reports/`](reports/) | Longer explanations of experiments, findings, and limitations; selected reports are linked below. |
| `requirements-*.txt` | Python dependencies for EDA, model experiments, and report authoring. |

Presentation folders contain supporting deliverables. The duplicated submission tree has been archived; [submission archive notes](submissions/README.md) document its location, checksum, and recovery instructions.

## Research workflow

1. **Inspect the source data:** master notebooks 01–03 explain quality, targets, and features.
2. **Build the enriched daily panel:** original Notebook 05 in `notebooks/` creates the panel; the reproduction script can rebuild it in an isolated output folder.
3. **Establish the daily baseline:** original notebooks 07–09 develop and freeze the ridge benchmark.
4. **Compare daily models:** original notebooks 16 and 16a–16h test nonlinear models and extensions. Master 04–09 consolidate daily-model research.
5. **Update forecasts intraday:** daily forecasts and trade checkpoints feed noon/15:30 corrections and sequential studies, consolidated in master 10–11.
6. **Inspect results:** numerical artifacts live under `outputs/`; `master_research/` and `reports/` explain the decisions.

The consolidated daily-model decision retains **tuned 61-source LightGBM** as the stock-level champion and **compact global ridge** as the linear benchmark. The preferred intraday pairing is that daily LightGBM forecast plus an **annual 15:30 ridge correction**. See master 09–11 and the [sequential-study decision](outputs/experiments/33_intraday_kalman/README.md) for comparisons and qualifications.

Daily studies generally use five-year rolling training windows, historical validation, 2022–2024 development scores, and separate 2025 confirmation. The 2025 period was previously inspected and is retrospective confirmation. Intraday studies have their own fitting windows and regular-session cohorts: compare models within a study's matched sample rather than ranking scores from different folders as one leaderboard. Forecast accuracy alone does not establish an execution benefit.

## Setup

Run commands from the repository root. The current locked environment targets **Python 3.13 on macOS Apple Silicon**, matching the available project interpreter. Historical reproduction runs used Python 3.11; their exact versions remain saved with individual studies.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-macos-arm64-py313.lock.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name auction-local
.venv/bin/jupyter lab
```

Select the `auction-local` kernel when opening notebooks. The panel-reconstruction script also expects this kernel name. The macOS library-path setting exposes the OpenMP runtime bundled with the locked scikit-learn wheel so LightGBM can load; set it before starting Jupyter or model scripts.

The editable install makes `auction_volume` available to scripts and notebook kernels without adding the old `notebooks/` helper directory to Python's search path. Re-run that install once in any existing project environment after adopting this layout. Keep the checkout in place while using the editable environment.

| Dependency file | Scope |
| --- | --- |
| [`requirements-eda.txt`](requirements-eda.txt) | DuckDB, pandas, NumPy, plotting, and Jupyter for data exploration |
| [`requirements-models.txt`](requirements-models.txt) | Includes EDA dependencies plus LightGBM, scikit-learn, CatBoost, XGBoost, HMMs, and PyTorch |
| [`requirements-reports.txt`](requirements-reports.txt) | Additional dependency for Word report authoring |
| [`requirements-macos-arm64-py313.lock.txt`](requirements-macos-arm64-py313.lock.txt) | Exact versions and distribution hashes for the combined EDA, model, and report environment on macOS Apple Silicon / Python 3.13 |

The EDA requirements declare `pyarrow` for Python Parquet I/O, plus SciPy and Statsmodels used directly by the statistical studies. On other platforms, or for EDA alone, install the appropriate `requirements-*.txt` file in a separate environment, then run `python -m pip install --no-deps -e .`; this resolves version ranges rather than reproducing the platform-specific lock. On macOS, LightGBM may also need an OpenMP runtime. Rebuilding OptionMetrics inputs requires a WRDS account with access to that dataset; see the feature-template guide.

To intentionally refresh the lockfile, use `uv` on the target platform, then validate the result in a fresh environment:

```bash
uv pip compile requirements-models.txt requirements-reports.txt \
  --python-version 3.13 --python-platform aarch64-apple-darwin \
  --generate-hashes --only-binary :all: \
  --output-file requirements-macos-arm64-py313.lock.txt
```

This lock provides a reproducible current software environment; it does not replace the historical study lockfiles or guarantee identical historical model scores. The operating system and separately installed native runtimes are outside the Python lock.

## Data and artifacts

Most stock-level tables use `date` and CRSP `permno` as keys. The source configuration covers 2011–2025; the daily modeling panel covers 2015–2025, using earlier history where needed for lagged features.

| Input location | Contents |
| --- | --- |
| [`blackrock_data/stock_daily/`](blackrock_data/stock_daily/) | CRSP daily data, closing-auction prints, and options aggregates |
| [`blackrock_data/stock_intraday/trade_checkpoints/`](blackrock_data/stock_intraday/trade_checkpoints/) | Intraday trade checkpoints used for forecast updates |
| [`blackrock_data/reference/`](blackrock_data/reference/) | Trading calendar, security identifiers, industry history, and TAQ–CRSP links |
| `blackrock_data/market/`, `sector/`, `events/`, and `rebalancing/` | Market/sector context and event or rebalance inputs |
| [`blackrock_data/quality/`](blackrock_data/quality/) | Coverage, anomalies, and upstream validation records |
| [`blackrock_data/config/project_config.json`](blackrock_data/config/project_config.json) | Source universe, date range, storage format, and checkpoint times |

For enriched-panel feature definitions, read the [feature catalog](outputs/eda/05_feature_engineering/enriched_feature_catalog.csv) and [approved feature list](outputs/eda/05_feature_engineering/approved_enriched_daily_features.csv). The standalone template documents its own formulas and timing separately.

Compact result tables, figures, fitted-model artifacts, and verification records are saved in the repository. **A clone does not contain every generated panel or row-level forecast.** Many large Parquet files, local databases, and prediction caches are Git-ignored and must be regenerated before fitting or rescoring. Reading saved results and rerunning a model have different prerequisites.

The [generated-artifact inventory](outputs/generated_artifacts_not_committed.json) and [intraday publication inventory](outputs/intraday_publication_2026_11_16.json) record omissions from those research releases. Each study's README documents its inputs, outputs, fingerprints, and software versions.

## Reproducing the analysis

### Rebuild the enriched daily panel

With the source files under `blackrock_data/` and the environment above installed:

```bash
.venv/bin/python scripts/reproduce_daily_panel.py
```

This executes original Notebook 05 with outputs redirected to `outputs/reproduction/01_daily_panel/`, producing `enriched_daily_panel.parquet` and validation records. It preserves the original `outputs/eda/05_feature_engineering/` artifacts. The [reconstruction guide](outputs/reproduction/01_daily_panel/README.md) explains the checks and data-treatment limits.

Some later experiments accept a panel-path override:

```bash
export AUCTION_DAILY_PANEL="$PWD/outputs/reproduction/01_daily_panel/enriched_daily_panel.parquet"
```

This works with `challenger_utils.py` and the intraday sprint workflow; it is not a universal setting for every historical notebook. Other notebooks may expect `outputs/eda/05_feature_engineering/enriched_daily_panel.parquet`, which original Notebook 05 builds.

### Choose a research branch

| Goal | Route and dependencies |
| --- | --- |
| Audit the historical daily reference | After panel reconstruction, run `scripts/reconcile_saved_benchmarks.py`. See the [reconciliation guide](outputs/reproduction/02_benchmark_reconciliation/README.md) for required saved Notebook 09 forecasts and the Notebook 16 discrepancy. |
| Reproduce the compact nonlinear audit | Run `scripts/reproduce_compact_nonlinear.py` after reconciliation; follow the [compact-rerun guide](outputs/reproduction/03_compact_nonlinear/README.md). This is distinct from the later tuned champion. |
| Refit tuned daily models or extensions | Use original notebooks 16a–16h and the [daily experiments report](reports/daily_model_experiments/daily_model_experiments_report.md). They require the enriched panel and frozen Notebook 09 benchmark artifacts. Run 16a before 16f–16h, and 16f before 16g. |
| Reproduce historical noon/15:30 studies | Follow the [15:30](outputs/experiments/19_intraday_1530/README.md) and [noon](outputs/experiments/20_intraday_noon/README.md) guides for daily-anchor prerequisites. The noon comparison reuses sample keys from the 15:30 stage. |
| Try a new intraday model | Follow the [sprint setup and harness guide](notebooks/intraday_sprint/README.md), then run its harness-check notebook. This route rebuilds the tuned daily anchors and incumbent directly. |

Historical audits can enforce exact input fingerprints. Saved manifests retain the original code paths and hashes from their research runs, including paths under the former `notebooks/` code layout. Use the recorded Git revision for exact historical source verification; a new run after this reorganization needs fresh audit records. Matching dimensions alone is insufficient. Scripts can also rewrite saved summaries under `outputs/`, so review the working-tree diff after a run.

Original notebooks 16 and 16a–16h are generated by `scripts/build_notebook_16*.py`; edit the corresponding builder when changing their source. Builders still write to `notebooks/`. Shared helpers include [`modeling_utils.py`](src/auction_volume/modeling_utils.py), [`challenger_utils.py`](src/auction_volume/challenger_utils.py), and the regime, sequence, bias, and refit utilities beside them. The sprint harness, event router, and calendar features live under [`auction_volume.intraday_sprint`](src/auction_volume/intraday_sprint/). For 16a–16h, `CHALLENGER_SMOKE=1` uses small samples and separate `_smoke` output folders; those results check execution, not model selection.

For example, regenerate a notebook from the repository root with `.venv/bin/python scripts/build_notebook_16a.py`, or `.venv/bin/python -m scripts.build_notebook_16a`. In notebook code, import helpers through the package:

```python
from auction_volume.modeling_utils import fit_preprocessor, forecast_metrics
from auction_volume.intraday_sprint.intraday_harness import Harness
```

Local `.build/`, `.chart-data-*/`, plotting/Jupyter caches, and the root `tmp/` workspace are Git-ignored. Render previews under `output/pdf/` are ignored by image pattern; final PDFs, editable sources, and the research summaries under `outputs/` remain available for version control.

After installing the package and EDA dependencies, run `.venv/bin/python -m unittest discover -s tests -v` for the package, helper, ignore-rule, and notebook-builder checks. Builders are tested in a temporary checkout so this check preserves saved analysis outputs.

## Detailed studies and reports

| Topic | References |
| --- | --- |
| Daily models, 16a–16h | [Report](reports/daily_model_experiments/daily_model_experiments_report.md): tuned LightGBM, CatBoost, regimes, neural networks, stock-bias corrections, and refit frequency |
| Target definitions | [Target formulations](outputs/experiments/17_target_formulations/README.md), [ridge targets](outputs/experiments/21_ridge_target_definitions/README.md), and [full-feature growth comparison](outputs/experiments/22_full_feature_ridge_growth/README.md) |
| Calibration and daily challengers | [Error diagnosis](outputs/experiments/18_error_diagnosis_calibration/README.md), [splines](outputs/experiments/21_spline_residual/README.md), [tail mixtures](outputs/experiments/22_tail_mixture/README.md), and [Tweedie/events](outputs/experiments/23_tweedie_and_rebalance/README.md) |
| Intraday controls and robustness | [Research report](reports/intraday_progress_2026_11_16/intraday_research_report.md), [daily-only control](outputs/experiments/22_intraday_ridge_control/README.md), [ablation](outputs/experiments/23_intraday_feature_ablation/findings.md), and [shrinkage](outputs/experiments/24_intraday_shrinkage/findings.md) |
| Intraday evaluation and pairing | [Frozen evaluation](outputs/experiments/25_frozen_intraday_evaluation/README.md), [quarterly audit](outputs/experiments/26_quarterly_intraday_audit/README.md), [anchor comparison](outputs/experiments/27_intraday_anchor_comparison/README.md), and [master audit](outputs/experiments/32_intraday_master_audit/README.md) |
| Sequential updates | [Kalman study and decision](outputs/experiments/33_intraday_kalman/README.md) |
| Execution-control research | [Literature/formulation memo](reports/optimal_control_literature_review_2026_11_18/research_memo.md) and [earlier simulation](outputs/experiments/24_execution_control/README.md) |
| Earlier reconstruction and handoff | [Project progress report](reports/project_progress_2026_11_04/project_progress_report.md) |
