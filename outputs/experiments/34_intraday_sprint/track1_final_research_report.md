# Track 1 research report
## Nonlinear 15:30 corrections for NYSE closing-auction volume

### 1. Executive summary

Track 1 tested whether nonlinear relationships in information available at 15:30 ET could improve stock-day forecasts of NYSE official closing-auction shares. The experiments held the daily LightGBM anchor fixed and compared nonlinear Ridge, standalone LightGBM and two Ridge–LightGBM hybrids with the incumbent 15:30 Ridge correction.

**No candidate passed the full development acceptance gate.** A3 nonlinear Ridge improved log RMSE and WAPE in every development year. Its equal-weight development log RMSE fell by 0.000275335 and WAPE fell by 0.040057 percentage points. The C1 blend delivered the largest development RMSE reduction, 0.000887345, while WAPE rose by 0.016826 percentage points. Both paired development log RMSE intervals lay below zero, but both gains fell short of 0.002. B1 worsened both metrics overall. C2 forward-only residual LightGBM improved 2024 log RMSE, with an interval below zero, and lacked comparable label history in the earlier folds.

The recovered stock-day forecasts show that C1 lowered squared log error at both ends of the realized auction-size distribution. In the middle deciles, increases in absolute share error outweighed the savings at the extremes. The results describe retrospective robustness, and the incumbent remains the reference under the adoption rule.

### 2. Research motivation

By 15:30, cumulative shares and trades can indicate unusual demand for liquidity. The implied response in the closing auction may depend on a stock’s normal trading intensity and auction participation. The working hypotheses were that above- and below-normal checkpoint activity could have different slopes, that the response could have curvature, and that historical daily and auction volume could moderate it.

Scheduled events provide another plausible source of heterogeneity. Index reconstitution, expiry and month-end trading can concentrate execution at the close and alter how informative an intraday surprise is. These hypotheses motivate flexible corrections and event diagnostics. The experiments measure predictive performance and do not estimate the causal effect of checkpoint activity on auction demand.

### 3. Incumbent forecasting methodology

Let $y_i$ denote actual auction shares and $a_i$ the saved daily anchor for stock-day $i$. The daily anchor uses annually out-of-time forecasts from the tuned 61-source LightGBM. The intraday target is

$$
z_i=\log(1+y_i)-\log(1+a_i).
$$

The correction uses 73 source predictors. These comprise 58 frozen daily controls, the log daily forecast, four prior checkpoint or price controls, and ten current checkpoint signals. The daily controls cover lagged auction activity, liquidity, trading history and calendar fields. The four prior controls are historical checkpoint volume and trades, the historical median auction-to-checkpoint ratio, and lagged price. The current signals are cumulative shares, dollars and trade count, recent 30-minute shares and their fraction of cumulative shares, VWAP, cumulative shares relative to daily ADV and historical checkpoint shares, trade-count surprise, and VWAP return from the prior close. The checkpoint historical windows use the preceding 20 stock rows and end before the current date. Current auction volume and current full-day volume are excluded from the inputs.

Of the 73 sources, 53 are continuous, 18 Boolean and two categorical. The preprocessor learns log transforms for skewed nonnegative inputs, continuous clipping at the 0.5th and 99.5th percentiles, median imputation, scaling, missingness indicators where applicable and categorical levels. Validation uses the tune preprocessing fit and test uses the refit preprocessing fit. Ridge uses mean squared loss with an unpenalized intercept. Its seven penalties run from $10^{-7}$ to $10^{-1}$ in powers of ten.

For an available checkpoint, the harness converts a correction into shares as follows.

$$
\hat y_i=\max\left(0,\operatorname{expm1}\left[
\operatorname{clip}\left(\log(1+a_i)+\hat z_i,q_{0.001},q_{0.999}\right)
\right]\right).
$$

The bounds are quantiles of log1p actual shares learned on the fitting partition. An unavailable checkpoint returns the daily anchor exactly. Early closes are excluded from evaluation. [Harness](../../../src/auction_volume/intraday_sprint/intraday_harness.py) · [Checkpoint construction](../../../scripts/build_intraday_1530_update.py) · [Preprocessing](../../../src/auction_volume/modeling_utils.py)

### 4. Experimental methodology

| Test fold | Tune | Validation | Refit | Scored stock-days |
|---|---|---|---|---:|
| 2022 | Jan–Sep 2021 | Oct–Dec 2021 | 2021 | 327,355 |
| 2023 | 2021 | 2022 | 2021–2022 | 316,159 |
| 2024 | 2021–2022 | 2023 | 2021–2023 | 312,482 |

The harness draws seeded reservoir samples with valid checkpoints, capped at 250,000 tune, 120,000 validation and 350,000 refit rows. The 2022 fold falls below all three caps. The base seed is 20261018, incremented by test year and role offsets of 0, 100 and 200, respectively. Refit is sampled separately from its full history. The test includes all eligible regular-session rows, including fallback rows. Selection minimizes validation log RMSE after harness forecast conversion using tune bounds. Final scoring uses refit bounds. Experiments A–C use the 2024 quick fold. Experiment D holds model definitions fixed and selects parameters within each of the three development folds. Track 1’s full evaluation excludes 2025.

Annual log RMSE is the root mean squared log1p forecast error. WAPE is $\sum_i|\hat y_i-y_i|/\sum_i y_i$, and signed aggregate bias is $\sum_i\hat y_i/\sum_i y_i-1$. Development metrics are equal-weight annual means. Pooled diagnostics use their corresponding stock-day populations.

The paired percentile bootstrap resamples circular blocks of 20 trading dates within each year, using 5,000 replicates with common date weights for candidate and incumbent. Each replicate retains the date cross-section, recomputes the annual metrics and differences the equal-weight development means. The gate requires all four conditions.

| Criterion | Rule |
|---|---|
| Development log RMSE gain | Incumbent minus candidate ≥ 0.002 |
| Worst annual log RMSE change | Candidate minus incumbent ≤ 0.002 |
| Development WAPE | Candidate ≤ incumbent |
| Paired development log RMSE interval | Upper endpoint of the 95% interval is strictly below zero |

Fit and scoring partitions remain chronological within each fold. The research team inspected 2024 while developing candidates, making the full comparison retrospective. The intervals are conditional on the saved forecasts and carry no adjustment for repeated specification exploration. [Sprint protocol](../../../notebooks/intraday_sprint/README.md) · [Fold, bootstrap and gate implementation](../../../src/auction_volume/intraday_sprint/intraday_harness.py)

### 5. Experiment A — Nonlinear Ridge

A0 retains the linear incumbent design. Let $s$ be the log of the checkpoint volume surprise ratio for finite, positive ratios. The ratio is cumulative checkpoint shares divided by their prior historical checkpoint average. A1 adds the two hinges $\max(s,0)$ and $\max(-s,0)$. A2 adds $s^2$ to A1. A3 adds four interactions to A1, crossing each hinge with log1p of both historical 20-row daily volume and historical 20-row auction volume. Undefined derived values remain missing for the preprocessor. Every specification retains the incumbent predictors.

**2023 validation log RMSE**

| Penalty | A0 | A1 | A2 | A3 |
| --- | --- | --- | --- | --- |
| 0.0000001 | 0.446738274 | 0.446725150 | 0.446644710 | 0.446591288 |
| 0.0000010 | 0.446541455 | 0.446527166 | 0.446454628 | 0.446402103 |
| 0.0000100 | 0.446463417 | 0.446447999 | 0.446382303 | 0.446330058 |
| 0.0001000 | 0.446472141 | 0.446452153 | 0.446391603 | 0.446319250 |
| 0.0010000 | 0.446160206 | 0.446120201 | 0.446059047 | 0.445970065 |
| 0.0100000 | 0.446116763 | 0.446015490 | 0.445952429 | 0.445888787 |
| 0.1000000 | 0.446823054 | 0.446438761 | 0.446442666 | 0.446307065 |

A3 at 0.01 achieved the lowest nonlinear validation RMSE, 0.445888787 versus 0.446116763 for A0. In 2024, A3 recorded log RMSE of 0.423194261, WAPE of 0.328815942 and signed bias of −0.139463880. The incumbent and A0 scored 0.423348778, 0.329182393 and −0.139496600. A3’s paired 2024 log RMSE difference was −0.000154517 [−0.000321052, +0.000010479]. Its WAPE difference was −0.000366451 [−0.000546260, −0.000177205]. The RMSE interval crossed zero. [Experiment A source](../../../notebooks/intraday_sprint/track1_nonlinear.ipynb) · [Executed Experiment A](track1_experiment_a_2024_executed.ipynb)

### 6. Experiment B — Standalone LightGBM

The standalone trees predict $z_i$ with the 73 incumbent sources and the same fit-partition-specific numeric encoding. Training used one thread, deterministic column-wise fitting and seed 20261018. Each configuration used its specified tree count.

| Configuration | Leaves | Depth | Learning rate | Trees | Minimum child samples | L2 penalty | 2023 validation log RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1 conservative | 7 | 3 | 0.05 | 300 | 200 | 10 | 0.447395923 |
| B2 moderate | 15 | 4 | 0.05 | 400 | 150 | 10 | 0.448969056 |
| B3 regularized | 15 | 4 | 0.03 | 600 | 300 | 30 | 0.448625791 |

B1 won validation and recorded 2024 log RMSE of 0.424776832, WAPE of 0.331486070 and bias of −0.126445663. It underpredicted in aggregate by less than the incumbent, while both accuracy measures deteriorated. The paired 2024 log RMSE difference was +0.001428054 [−0.001566259, +0.003822579]. The WAPE difference was +0.002303676 [−0.000072178, +0.004335650].

Grouped training split gain was led by checkpoint trade-count surprise (27.67%), checkpoint volume surprise (16.95%), lagged abnormal volume (7.31%), log daily forecast (5.16%) and the recent 30-minute volume share (4.85%). Grouping includes missingness flags and categorical levels with their original sources. Split gain describes training behavior. In 2024 B1 lowered RMSE on Russell reconstitution, quarterly expiry and short-history rows, while worsening it on FOMC and low-liquidity rows. These were descriptive results and motivated blending. [Experiment B source](../../../notebooks/intraday_sprint/track1_lightgbm.ipynb) · [Executed Experiment B](track1_experiment_b_2024_executed.ipynb)

### 7. Experiment C — Hybrid correction

C1 blends the two corrections in log space before applying the harness bounds and fallback. C2 adds a B1-configuration model of the remaining Ridge residual.

$$
\hat z_{\mathrm{C1}}=(1-\lambda)\hat z_{\mathrm{Ridge}}+\lambda\hat z_{\mathrm{B1}},
\qquad
\hat z_{\mathrm{C2}}=\hat z_{\mathrm{Ridge}}+\lambda\widehat r_{\mathrm{B1}}.
$$

For C2, a pilot Ridge selected penalty 0.01 using January–September 2021 to fit and Q4 2021 to validate. Ridge fitted on 2021 generated forward predictions for 2022. The residual learner fit 126,553 raw log-correction labels $r_i=z_i-\hat z_{\mathrm{Ridge},i}^{\mathrm{forward}}$ before validating on 2023. After weight selection, the refit sample yielded 233,705 labels. The 2022 labels came from Ridge fitted on 2021, and 2023 labels came from Ridge fitted on 2021–2022. Each pilot’s preprocessing was fitted before its label period. The deployed base Ridge retained the incumbent selection and refit procedure.

**2023 validation log RMSE**

| Weight | C1 | C2 |
| --- | --- | --- |
| 0.10 | 0.445768926 | 0.446219400 |
| 0.25 | 0.445445816 | 0.446724414 |
| 0.50 | 0.445427658 | 0.448495931 |

C1 selected 0.50 and improved on the incumbent validation RMSE of 0.446116763. C2 selected 0.10 among the tested positive weights. All tested C2 weights trailed the incumbent in validation.

| 2024 model | Log RMSE | WAPE | Signed bias | Paired log RMSE difference [95% CI] |
|---|---:|---:|---:|---|
| C1 | 0.423021829 | 0.329440036 | −0.133365892 | −0.000326949 [−0.001824064, +0.000851684] |
| C2 | 0.423063722 | 0.328969461 | −0.138926507 | −0.000285056 [−0.000496766, −0.000095840] |

C2’s paired WAPE difference was −0.000212932 [−0.000465920, +0.000013210]. The 2022 and 2023 tune partitions contain only 2021 history. Neither can supply a later calendar-year label block under the established procedure. A within-year scheme would define a different residual model, so C2 was excluded from the formal development gate. [Experiment C source](../../../notebooks/intraday_sprint/track1_hybrid.ipynb) · [Executed Experiment C](track1_experiment_c_2024_executed.ipynb)

### 8. Experiment D — Full development evaluation

A0 and fixed-specification A3 independently selected a penalty of 0.01 in every fold. C1 independently selected 0.50 in every fold. B1 kept its Experiment B configuration. A0 matched the incumbent share forecasts exactly before candidate fitting.

**Annual metrics**

| Model | Test year | Log RMSE | WAPE | Signed bias |
| --- | --- | --- | --- | --- |
| Incumbent | 2022 | 0.494829492 | 0.350773541 | -0.149489365 |
| Incumbent | 2023 | 0.445202443 | 0.335994317 | -0.119459890 |
| Incumbent | 2024 | 0.423348778 | 0.329182393 | -0.139496600 |
| A0 | 2022 | 0.494829492 | 0.350773541 | -0.149489365 |
| A0 | 2023 | 0.445202443 | 0.335994317 | -0.119459890 |
| A0 | 2024 | 0.423348778 | 0.329182393 | -0.139496600 |
| A3 | 2022 | 0.494346817 | 0.350337018 | -0.146571341 |
| A3 | 2023 | 0.445013629 | 0.335595586 | -0.119004767 |
| A3 | 2024 | 0.423194261 | 0.328815942 | -0.139463880 |
| B1 | 2022 | 0.496655496 | 0.352498194 | -0.145773831 |
| B1 | 2023 | 0.446441366 | 0.339756370 | -0.099011204 |
| B1 | 2024 | 0.424776832 | 0.331486070 | -0.126445663 |
| C1 | 2022 | 0.493124129 | 0.350190574 | -0.148306819 |
| C1 | 2023 | 0.444572719 | 0.336824419 | -0.109681135 |
| C1 | 2024 | 0.423021829 | 0.329440036 | -0.133365892 |

**Equal-weight development metrics**

| Model | Development log RMSE | Development WAPE | Development signed bias |
| --- | --- | --- | --- |
| Incumbent | 0.454460237 | 0.338650084 | -0.136148618 |
| A0 | 0.454460237 | 0.338650084 | -0.136148618 |
| A3 | 0.454184902 | 0.338249515 | -0.135013329 |
| B1 | 0.455957898 | 0.341246878 | -0.123743566 |
| C1 | 0.453572892 | 0.338818343 | -0.130451282 |

**Paired development differences versus incumbent**

Negative differences favor the candidate. WAPE differences use proportions.

| Model | Metric | Difference | 95% lower | 95% upper |
| --- | --- | --- | --- | --- |
| A0 | rmse_log | 0.000000000 | 0.000000000 | 0.000000000 |
| A0 | wape | 0.000000000 | 0.000000000 | 0.000000000 |
| A3 | rmse_log | -0.000275335 | -0.000364963 | -0.000186681 |
| A3 | wape | -0.000400568 | -0.000541924 | -0.000248628 |
| B1 | rmse_log | 0.001497660 | -0.000088131 | 0.003173962 |
| B1 | wape | 0.002596794 | 0.001388838 | 0.003844536 |
| C1 | rmse_log | -0.000887345 | -0.001632164 | -0.000133143 |
| C1 | wape | 0.000168259 | -0.000399100 | 0.000754308 |

| Model | Worst annual Δ log RMSE | Gain ≥ 0.002 | Annual change ≤ 0.002 | WAPE no worse | RMSE CI below zero | Full gate |
|---|---:|---|---|---|---|---|
| A0 | 0 | Fail | Pass | Pass | Fail | Fail |
| A3 | −0.000154517 | Fail | Pass | Pass | Pass | Fail |
| B1 | +0.001826004 | Fail | Pass | Fail | Fail | Fail |
| C1 | −0.000326949 | Fail | Pass | Fail | Pass | Fail |

A3 improved both accuracy metrics in all years. C1 improved log RMSE in all years and lowered WAPE only in 2022. B1 reduced absolute aggregate bias despite worse log RMSE and WAPE in every year. Reducing aggregate underprediction and improving stock-day absolute error measure different aspects of forecast quality. [Experiment D source](../../../notebooks/intraday_sprint/track1_full_evaluation.ipynb) · [Executed Experiment D](track1_experiment_d_2022_2024_executed.ipynb)

### 9. Diagnostic analysis

Experiment D retained aggregate results. The recovery repeated the fixed refit procedure with the recorded parameters and verified historical sample key fingerprints. A0 matched the incumbent exactly on all 955,996 stock-days, and all 36 model-year metric comparisons agreed with the saved tables within $5\times10^{-10}$. The recovered Parquet contains the common date–PERMNO keys, realized shares, final forecasts, daily anchor, checkpoint availability, and the supported event and historical liquidity fields. [Executed recovery](track1_prediction_recovery_2022_2024_executed.ipynb) · [Verified predictions](track1_experiment_d_candidate_predictions.parquet)

Volume bins are equal-count ranks within year, with ties broken by date and PERMNO. Predicted-volume bins use the incumbent forecast for every model. Realized-volume groups are **diagnostic only**. Historical liquidity bins use 0.10-width bands of the historical liquidity percentile, with missing values assigned separately. Corresponding bins are pooled across development years.

![Log RMSE and WAPE by volume and historical liquidity group](track1_report_deciles.png)

*Figure 1. Pooled log RMSE and WAPE by realized-volume decile, incumbent predicted-volume decile, and liquidity band. Realized-volume groups are diagnostic only.*

C1 reduced log RMSE in the smallest and largest realized-volume deciles and raised it in the middle eight. The two extreme deciles removed approximately 1,221 and 635 units of squared log error, respectively. The middle eight added approximately 1,040 units. Median absolute relative error improved at both extremes and worsened in deciles 3–9. Common bins based on the incumbent forecast also show lower C1 log RMSE at the extremes.

C1 raised forecasts on 51.25% of stock-days. The mean change was +1,318 shares and the median was +15 shares. In the largest realized-volume decile, the mean forecast increased by 9,145 shares and signed bias moved from −24.6090% to −23.9116%. In the smallest decile, forecasts fell by 25 shares on average and positive bias softened.

![C1 squared log error and absolute share-error decomposition](track1_report_share_error_decomposition.png)

*Figure 2. C1 error attribution by realized-volume decile, diagnostic only. Positive values on the left are squared log error reductions. Positive values on the right are increases in shares missed.*

Squared log error is sensitive to proportional misses even on small auctions. WAPE counts absolute shares missed. C1 reduced underforecast error by **608.8 million shares** and added **650.7 million shares** of overforecast error, leaving **41.9 million additional absolute share errors** pooled across development rows. The largest realized-volume decile saved 200.4 million absolute share errors. Increases across deciles 3–9 more than offset that saving. This additive pooled decomposition complements the equal-weight WAPE gate.

| Group | Stock-days | Incumbent log RMSE / WAPE | A3 log RMSE / WAPE | C1 log RMSE / WAPE |
|---|---:|---:|---:|---:|
| Event union | 92,523 | 0.639031 / 48.9313% | 0.638979 / 48.8943% | 0.635898 / 48.9083% |
| Other rows | 863,473 | 0.431861 / 28.7036% | 0.431533 / 28.6629% | 0.431263 / 28.7372% |

The event union covers month-end, quarterly expiry, Russell, MSCI, S&P 500 changes and FOMC. Event rows contributed 45.4% of C1’s net squared log error reduction and saved 12.4 million absolute share errors. Other rows added 54.3 million absolute share errors. C1 lowered log RMSE on Russell reconstitution (−0.02353) and quarterly expiry (−0.00651), while FOMC log RMSE rose. It improved the short-history segment by 0.01003. In the lowest liquidity band, C1 lowered log RMSE by 0.00609 and A3 lowered it by 0.00099. A3 lowered WAPE in all ten liquidity bands and log RMSE in nine.

![Daily and cumulative squared log error contributions](track1_report_daily_contributions.png)

*Figure 3. Daily and cumulative paired squared log error removed relative to incumbent Ridge. Positive values favor the correction.*

C1 improved 445 of 747 dates and 759 of 1,548 stocks. Its top five dates supplied 45.8% of net improvement and 14.2% of gross gains on improving dates. Its top 100 stocks supplied 58.4% of gross gains among improving stocks. A3 improved 454 dates and 996 stocks, with 41.5% of gross stock-level gains from its top 100 stocks. A3’s gains were smaller and more widely distributed. Stock, date, volume and event analyses are descriptive. The reported paired intervals apply at the aggregate evaluation level. [Completed diagnostics](track1_diagnostics_completed_2022_2024_executed.ipynb) · [Initial diagnostic source](../../../notebooks/intraday_sprint/track1_diagnostics.ipynb)

### 10. Conclusions

A3 was the most consistent candidate on log RMSE and WAPE. It improved both in every development year, with both paired development intervals below zero. C1 was strongest on log RMSE, and its gains coexisted with higher development WAPE and meaningful concentration across dates and stocks. Both missed the required RMSE gain. C1 also failed the WAPE criterion.

The results support incremental predictive value from nonlinear transformations and complementary Ridge and tree errors under this protocol. Their magnitude and the share-error trade-off leave the incumbent as the preferred forecast under the established gate. B1’s segment performance indicates that added flexibility can help under some trading conditions even when standalone accuracy deteriorates.

### 11. Limitations and future research

The gains are small relative to the adoption threshold, and repeated inspection of 2024 limits claims of independent validation. The date-block bootstrap addresses dependence under the specified block scheme and does not account for selection across research iterations. Event groups differ in size and may overlap. Segment and concentration estimates lack segment-specific uncertainty analysis. Realized-volume groups use outcome information and cannot directly define production rules.

C2 needs a historical label block entirely within tune. Future work could prespecify a forward within-year residual design or obtain earlier out-of-time anchor history and test a constant labeling rule across folds. Other testable directions include a correction loss that accounts for share error or a blend conditioned on forecast-time liquidity and scheduled events. These would require advance specification, event-level uncertainty analysis and a separate evaluation before any adoption decision.

To reproduce these results, use the existing .venv, the saved checkpoint and daily inputs, DYLD_LIBRARY_PATH=/usr/local/lib and AUCTION_DAILY_PANEL pointing to outputs/reproduction/01_daily_panel/enriched_daily_panel.parquet. Experiments A–C use the quick fold. Experiment D uses the explicit development-year list. The recovery notebook uses recorded selections and verifies chronological sample fingerprints, exact A0 parity and metric agreement. The completed diagnostic notebook consumes the verified Parquet without fitting models. [Setup and invocation](../../../notebooks/intraday_sprint/README.md)
