"""Build the literature-linked empirical companion notebook; execute with nbclient."""
from pathlib import Path
import nbformat as n
ROOT=Path(__file__).resolve().parents[1];cells=[]
def md(s):cells.append(n.v4.new_markdown_cell(s))
def code(s):cells.append(n.v4.new_code_cell(s))
md(r'''# 13 — Auction volume: literature hypotheses and fresh empirical evidence

**Research date: 30 November 2026.** This standalone study asks which factors accompany auction volume, which affect its concentration within daily trading, and which relationships remain after conditioning on other factors. Notebook 12 remains reserved for execution/control.

All estimates below are newly computed from the supplied BlackRock/CRSP and trade-checkpoint files. This is retrospective empirical research, not a causal study or a new untouched forecasting test. We use 2017–2025, report earlier/later subsamples, and disclose measurement gaps. Earlier forecasting research already inspected 2022–2025.

Read the conclusions with their outcome definition: **a larger auction in shares, a larger auction relative to its own norm, and a larger share of daily trading are different phenomena.**''')
code('''from pathlib import Path
import json, sys, subprocess, hashlib
import pandas as pd
import numpy as np
from IPython.display import display, Markdown, Image
ROOT=next(p for p in [Path.cwd().resolve(),*Path.cwd().resolve().parents] if (p/'blackrock_data').exists())
EVIDENCE=ROOT/'master_research/empirical_evidence'
def table(name): return pd.read_csv(EVIDENCE/f'{name}.csv')
def figure(name): display(Image(filename=str(EVIDENCE/f'{name}.png')))
pd.set_option('display.max_columns',20)
pd.set_option('display.max_rows',60)
pd.set_option('display.float_format',lambda x:f'{x:,.5f}')
# Set True to recompute from raw sources. Default reads the completed, source-hashed study.
REBUILD=False
if REBUILD:
    for name in ['research_auction_relationships.py','research_auction_partial_associations.py','research_auction_robustness.py','validate_auction_empirical_statistics.py']:
        subprocess.run([sys.executable,str(ROOT/'notebooks'/name)],cwd=ROOT,check=True)
assert json.loads((EVIDENCE/'verification.json').read_text())['completed']
display(table('environment') if (EVIDENCE/'environment.csv').exists() else pd.Series(json.loads((EVIDENCE/'environment.json').read_text()),name='Version'))''')
md('''## 1. Literature map and hypotheses

The linked primary sources below distinguish academic evidence, exchange research, and official event schedules. The accessible Bogousslavsky–Muravyev paper is a 2021 working-paper version of the 2023 Journal of Financial Markets article; we do not assume every draft estimate matches the published version.

- **H1 — Concentration:** auction share has risen over time. Test within our NYSE sample and a continuously covered cohort.
- **H2 — Calendar:** month-end and options-expiry days have larger relative auctions and greater auction concentration. Separate quarterly and ordinary events and estimate their overlapping effects jointly.
- **H3 — Neighbouring sessions:** activity is elevated around large calendar events. Our quarterly-expiry window is a proxy exercise; an expiry date is not a verified index-rebalance date.
- **H4 — Public news:** FOMC days exhibit unusual activity. The literature's announcement-window finding does not imply increased auction concentration; we test both outcomes separately.
- **H5 — Stock characteristics:** size, activity, liquidity, volatility, and recent history may explain scale and residual behaviour differently. These are exploratory associations, not universal directional claims from the literature.
- **H6 — Intraday information:** abnormal observed activity becomes more informative about auction volume as the session progresses. This is a local empirical hypothesis; higher correlation alone does not establish incremental forecast accuracy.

We cannot directly test passive ownership, index additions/deletions, earnings-event effects, order imbalance, causal impact on prices, or investor motives with these files.''')
code("refs=table('literature')\nfor r in refs.itertuples(): display(Markdown(f'**{r.id}: [{r.source}]({r.url})** — {r.testable_scope}'))")
md(r'''## 2. Measurement, sample construction and inference

Let $A_{it}$ be auction shares, $D_{it}$ CRSP daily shares, and $M_{it}$ the median of observed auctions in the **previous 20 stock rows**, excluding today. We require at least 15 valid prior auctions and $M_{it}>0$:

$$L_{it}=\log(1+A_{it}),\qquad R_{it}=\log(1+A_{it})-\log(1+M_{it}),\qquad F_{it}=A_{it}/D_{it}.$$

$F$ is retained only when $D>0$ and $0\le A\le D$; invalid fractions are missing, never clipped to one. Auction observations missing from the source are not imputed as zero. Supplied source-anomaly dates are excluded as outcomes; historical windows follow the existing project's convention of retaining source observations. Windows are formed before outcome filters, on the CRSP stock-row calendar. The median is not split-adjusted; corporate actions remain a possible measurement influence.

The main universe is unbalanced NYSE equities, including entrants and departures. The fixed-cohort check is explicitly survivor-conditioned. A stock-row history can skip missing observations, and 20 rows need not be 20 complete auctions.

**Inference:** calendar regressions use one equal-stock observation per date; factor sorts use one top-minus-bottom quintile difference per date. Both use heteroskedasticity/autocorrelation-consistent (HAC) uncertainty with 20 session lags. Calendar sensitivities use 5 and 60 lags. Subsample filters compress gaps in HAC time ordering, a limitation. False-discovery-rate $q$ values use Benjamini–Hochberg separately within each displayed outcome/period/model family; they do not cover every specification searched in the project. Confidence intervals are pointwise, not simultaneous. Statistical precision is not economic importance or causality.''')
code("display(table('coverage'))\ndisplay(table('sample_attrition'))\ndisplay(table('integrity'))\ndisplay(table('history_verification'))\ndisplay(table('universe_primary_exchange'))\ndisplay(table('universe_security_type'))\ndisplay(table('universe_share_type'))")
md('''The independent history check compares the SQL rolling reference against pandas `shift().rolling(20).median()` on eight deterministic securities. The source manifest records SHA-256 hashes of all input files. Sample attrition includes outcome eligibility and history/join requirements; invalid concentration rows remain available for the log-volume outcomes.''')
md('''## 3. Does the historical median actually track auction volume?

These correlations use the full eligible panel, not the earlier notebook's reservoir sample. Pooled raw and log correlations capture both persistent stock-size differences and within-stock variation. Within-stock log correlation subtracts each stock's mean before correlating. It is descriptive and is not a forecasting score.''')
code("display(table('anchor_correlations'))")
md('''The median's full-window log correlation is approximately **0.928**, while its within-stock log correlation is approximately **0.656**. The corresponding previous-auction correlations are weaker. This supports using a robust historical scale and studying departures from it. Correlation alone does not choose the best modelling target; Notebook 02 supplies chronological target comparisons.

The earlier notebook's within-stock estimate near 0.680 used a different sample. The difference here reflects the 2017–2025 window, minimum-history requirement, and full-panel calculation.''')
md('''## 4. Is trading increasingly concentrated in the closing auction?

We report daily equal-stock concentration and daily volume-weighted concentration, each averaged across dates. The weighted version uses only valid fraction rows in both numerator and denominator. The annual slope is a descriptive linear time trend with HAC(60) uncertainty, not an estimate of passive investing's causal effect.''')
code("display(table('concentration_trend'))\ndisplay(table('balanced_annual'))\nfigure('calendar_and_concentration')")
md('''Equal-stock concentration rises from **8.26% in 2017 to 14.91% in 2025**. The 2022–2025 increase persists in the continuously covered cohort. This supports the qualitative concentration trend described by the academic literature within our universe and dates. It does not establish that passive ownership caused the change, nor reproduce an all-US-exchanges estimate. Annual averages also show that the rise is uneven rather than monotonic every year.''')
md(r'''## 5. Calendar effects after controlling for overlaps

For daily equal-stock outcome $\bar Y_t$, estimate

$$\bar Y_t=\alpha_{\text{year-month}(t)}+\delta_{\text{weekday}(t)}+\beta^\top E_t+\theta^\top Z_{t-1}+\epsilon_t.$$

$E_t$ contains ordinary month-end, quarter-end, ordinary monthly expiry, quarterly expiry, scheduled FOMC, and early-close indicators. Ordinary month-end excludes quarter-end; ordinary expiry excludes quarterly expiry. $Z$ contains cross-stock mean lagged absolute return and prior 20-day volatility. There are no date fixed effects here because common date events would be absorbed.

These are adjusted associations conditional on this specification. Quarter-end coefficients are total quarter-end differences relative to a non-month-end reference, **not** increments above ordinary month-end. Quarterly expiry is not separated from coincident index rebalancing. An exponentiated coefficient describes a change in geometric $1+A$ relative to the historical anchor, not a percentage change in arithmetic mean auction shares.''')
code("cal=table('calendar_adjusted')\nmain=cal[(cal.period=='all')&(cal.hac_lags==20)].copy()\nmain['interpreted_effect']=np.where(main.outcome=='residual',100*np.expm1(main.coefficient),100*main.coefficient)\ndisplay(main[['outcome','event','event_days','coefficient','low','high','q_bh','interpreted_effect']])\ndisplay(Markdown('`interpreted_effect`: percent geometric lift for residuals; percentage-point change for concentration.'))\ndisplay(table('event_overlaps'))")
md('''Month-end, quarter-end and both expiry categories show positive adjusted associations with both relative auction size and concentration. Quarterly expiry is especially large: roughly **+1.89 log units** and **+20.64 percentage points** in concentration, after the stated controls. This supports a calendar-related concentration pattern, while attribution between options hedging and overlapping index rebalances remains unidentified.

Scheduled FOMC days show about **+0.080 log units** in relative auction size, but their concentration difference is approximately **−0.25 percentage points**, with its interval crossing zero. This qualifies the inference one might draw from news-related volume spikes: more activity does not necessarily mean a greater auction fraction. It does not refute the literature on the announcement window.

Short sessions have much smaller relative auctions; their concentration effect is inconclusive in this model. Session length is therefore a useful control when comparing volumes.''')
code("display(table('findings_ledger'))\ndisplay(cal[(cal.period!='all')&(cal.outcome=='residual')][['period','event','coefficient','low','high','q_bh']])\ndisplay(cal[(cal.period=='all')&(cal.outcome=='residual')][['hac_lags','event','coefficient','low','high']])\ndisplay(table('leave_year_out').groupby('event').coefficient.agg(['min','max']))")
md('''Sensitivity tables retain all estimated signs and intervals, including weaker findings. Leave-one-year-out results expose dependence on any single year; the earlier/later split is a robustness comparison using already observed history, not an untouched replication sample.''')
md('''## 6. Before and after event days

For each event episode, compare outcome on offset $k$ with the episode's mean on trading days −10 through −6. Bootstrap whole episodes 2,000 times using the fixed seed. Bands are pointwise 95% intervals; they do not adjust for examining eleven offsets, concurrent events or time-varying composition.

Quarterly-expiry patterns show elevated relative auction activity on the two preceding sessions and the first subsequent session. Evidence is weaker and uneven at other offsets. This provides **partial qualitative support** for activity around busy calendar dates. It does not reproduce NYSE's index-specific rebalance study, which uses verified rebalance events and a different baseline. The time-varying rolling median can itself affect post-event residuals.''')
code("figure('event_windows')\ndisplay(table('event_windows'))")
md('''### Why the FOMC +2 spike needs a calendar control

Scheduled decisions often fall on Wednesdays, so the second following session can coincide with Friday options expiry. The raw event window must not be read as a delayed news effect. The check below excludes month-end, expiry and early-close target dates, and excludes those dates from the pre-event baseline (requiring at least three clean baseline observations). Counts show how much information remains. The contrast changes the sample and is descriptive, rather than a causal isolation of FOMC news.''')
code("display(table('fomc_calendar_overlap_windows'))\nfigure('fomc_overlap_robustness')")
md('''At offset +2, **30 of 71** scheduled-FOMC episodes land on a busy calendar date. Excluding these target dates and cleaning the baseline reduces the relative-auction change from about **0.665 to 0.090 log units**. The concentration change falls from about **+6.64 to −0.33 percentage points**, with the cleaned interval crossing zero. This is a concrete example of an apparent event relationship explained largely by a competing calendar pattern; residual confounding can still remain.''')
md('''## 7. Verified index-event examples and calendar audits

The three Russell dates below were checked against the linked official 2023–2025 announcements. They show large relative auctions and concentration, but three market-wide episodes are insufficient for a causal event study. We have no constituent additions/deletions or weights with which to distinguish directly affected stocks. Other event flags in the project are not silently relabelled as verified rebalances.

The expiry audit checks that there is one supplied monthly-expiry flag per month; this is a coverage check, not external validation of every historical contract expiration. Options schedules differ by contract and stock. The FOMC audit retains unmatched dates rather than pretending that a weekend announcement is a trading session.''')
code("display(table('verified_russell_events')[['date','n','residual','fraction','weighted_share']])\naudit=table('expiry_month_audit')\ndisplay(audit[audit.monthly_flag_days!=1])\ndisplay(Markdown(f'{len(audit)} months audited; {(audit.monthly_flag_days==1).sum()} have one monthly flag.'))\nfomc=table('fomc_date_audit')\ndisplay(fomc.groupby(['meeting_type','is_matched']).size().rename('events').reset_index())\ndisplay(fomc[~fomc.is_matched])")
md('''## 8. Stock characteristics: scale, deviations and concentration

Each date, rank stocks on each factor and assign quintiles. Average the outcome within each quintile, then average those daily means across dates. Ties share the same percentile rank; bins need not have equal counts. The contrast is top minus bottom quintile with HAC(20) uncertainty across dates. These are univariate sorts; factor co-movement can explain apparent relationships. Full-panel Pearson and within-stock correlations are supplied as additional diagnostics, sensitive to tails.

Prior information includes size, ADV, turnover, Amihud illiquidity, quoted spread, realized volatility, absolute return, momentum, abnormal volume, and recent auction size. Same-day absolute return and daily volume are **ex post descriptive factors**, unavailable for the daily forecast.''')
code("figure('factor_contrasts')\nfc=table('factor_contrasts')\ndisplay(fc[(fc.period=='all')&(fc.outcome!='log_a')])\ndisplay(table('factor_correlations'))")
md('''Several useful qualifications emerge:

- Size has little univariate relationship with the median-relative residual, despite substantial differences in auction concentration. Historical scale normalization removes much of the level relationship.
- High-volatility stocks have slightly larger relative auctions (**+0.014 log units**) but much lower concentration (**−6.25 percentage points**) in the unconditional daily sorts. “High volatility means more auction trading” depends on the denominator and conditioning.
- Abnormal prior trading activity and recent relative auction size have much stronger residual associations than most static characteristics.
- Same-day activity is strongly associated with auction size, but daily total volume includes the auction itself. This relationship has a mechanical component and cannot be promoted to a pre-open predictor.
- High and low prior-auction residuals share the rolling reference used in today's target. Part of their association can arise from overlapping normalization; it is not direct proof of persistent latent institutional flow.''')
code("display(fc[(fc.period!='all')&(fc.outcome=='residual')][['period','factor','high_minus_low','low','high','q_bh']])\nprofiles=table('factor_profiles')\ndisplay(profiles[(profiles.period=='all')&(profiles.outcome=='residual')])")
md(r'''## 9. Conditional check: stock and date fixed effects

As an explicitly exploratory robustness analysis, select 400 securities by deterministic DuckDB hash ordering and retain their complete history. Estimate

$$Y_{it}=\alpha_i+\delta_t+\beta^\top X_{i,t-1}+u_{it}.$$

A separate ex-post specification adds current absolute return and abnormal volume. Nonnegative covariates use `log1p`; momentum and auction residual remain signed. Covariates, not outcomes, are winsorized at their sample 1st/99th percentiles, then standardized. These transformations use the full descriptive sample and cannot be reused unchanged as a chronological forecasting pipeline.

Use alternating projections to absorb both fixed effects, complete-case estimation, and two-way stock/date clustered covariance (stock meat + date meat − stock-date intersection meat), with absorbed-effects degrees-of-freedom correction. Intervals use the smaller cluster count for a conservative $t$ reference. This accommodates serial dependence within stocks and common within-date shocks under the usual two-way cluster assumptions; cross-stock dependence across different dates can remain. The absorbed-effects correction assumes a connected sample graph. Convergence and sample counts are reported below.

Coefficients are per standard deviation of the transformed covariate. These conditional coefficients have different estimands from top-minus-bottom sorts. Date effects absorb market-wide calendar variation, so this regression cannot identify calendar coefficients.''')
code("display(table('conditional_diagnostics'))\ndisplay(table('statistical_validation'))\nconditional=table('conditional_associations')\ndisplay(conditional[(conditional.model=='prior_only')&(conditional.outcome=='residual')])\ndisplay(conditional[(conditional.model=='ex_post_activity')&(conditional.outcome=='residual')])\ndisplay(conditional[conditional.outcome=='fraction'])")
md('''Recent relative auction size and prior abnormal trading volume retain positive conditional associations. The unconditional positive relationship with yesterday's absolute return largely disappears after conditioning; this qualifies a simple “large price move predicts a large auction” story. Size becomes positively associated within stocks conditional on the other variables, while the univariate residual sort was inconclusive. This illustrates why marginal plots should not be interpreted as structural coefficients.

The prior-only specification explains about **5.8% of within-stock-and-date residual variation** on this sample. Adding ex-post activity raises this to roughly **21.6%**. These are in-sample descriptive $R^2$ values, not out-of-sample performance improvements over our champion.''')
md(r'''## 10. Does intraday activity become more informative?

At checkpoint $j$, define observed activity $U_{itj}=\log(C_{itj}/\operatorname{median}_{20,\text{prior}}C_{itj})$, using positive, found, pre-close checkpoints and at least 15 prior valid observations. Here the history counts valid checkpoint observations, rather than all CRSP stock rows. The two conventions are disclosed rather than conflated.

Use exactly the same regular-session stock-days with all five valid signals within each year. Correlate $U$ with the auction median-relative residual. The same-sample restriction prevents availability changes between checkpoints from driving comparisons. These are associations of observed activity with volume, not price prediction.''')
code("display(table('intraday_common_sample'))\nfigure('intraday_common_sample')")
md('''The common-sample correlation increases from morning to 15:30 in every year examined. This supports the availability of progressively useful intraday volume information. It does not prove that a Kalman filter or all-checkpoint combination improves forecasts: Notebook 11's actual chronological comparison did not establish a qualifying improvement over the existing 15:30 ridge pairing.''')
md('''## 11. What is supported, qualified, contradicted, or untestable?

| Proposition | Assessment in this study | Practical implication |
|---|---|---|
| Auction concentration increased | Supported descriptively; fixed cohort gives the same direction | Account for changing auction intensity over time |
| Month-end/expiry raises relative auction activity | Supported with overlap controls and subsample checks | Calendar and event interactions are economically plausible |
| Elevated activity extends around busy events | Partial support; strongest near the event, proxy dates and baseline differ | Investigate nearby sessions without assuming a universal spillover window |
| FOMC-related activity implies higher auction concentration | Not established: relative size rises but concentration CI crosses zero | Separate total activity from allocation to the auction |
| Higher volatility means more auction concentration | Opposite sign in unconditional sorts; modest positive relative-size association | Outcome and conditioning matter; this is not a refutation of a precisely matched published coefficient |
| Yesterday's large absolute return is independently informative | Much weaker after conditioning on activity/history | Avoid attributing correlated features to distinct mechanisms |
| Later intraday activity is more informative | Supported in identical-sample correlations | Consistent with intraday corrections; forecast adoption still requires walk-forward tests |
| Passive ownership causes concentration growth | Untestable here | Obtain holdings and an identification design |
| Earnings reduce auction trading; imbalance drives price pressure | Untestable with current inputs | Obtain earnings timestamps, imbalance and pre-auction quotes |

No exact, matched published empirical specification is decisively refuted here. We find support for broad patterns and counterexamples to overly broad interpretations. Mechanisms remain hypotheses where required measurements are missing.''')
md('''## 12. Reproducibility and next research priorities

The analysis plan, source hashes, environment versions, numerical tables, stock-sample identifiers and figures live in `empirical_evidence/`. The 447 MB panel cache lives outside this folder under `outputs/experiments/34_auction_empirical_research/`; all tables can be rebuilt from the raw inputs using the research scripts listed below. Re-executing this notebook alone displays the completed evidence unless `REBUILD=True`.

1. `notebooks/research_auction_relationships.py`: raw histories, coverage, full-panel correlations, calendar models, sorts, event windows and main figures.
2. `notebooks/research_auction_partial_associations.py`: conditional fixed-effects sample and estimates.
3. `notebooks/research_auction_robustness.py`: common checkpoint sample, calendar and attrition audits, including FOMC event-window overlap.
4. `notebooks/validate_auction_empirical_statistics.py`: an independent unbalanced-panel check against explicit dummy OLS and statsmodels two-way clustered covariance, agreeing within numerical precision.

The next defensible extensions are verified historical rebalance calendars plus constituent weights; stock-specific optionability/expiry exposure; earnings timestamps; passive ownership; and timestamped quotes/imbalance. With present inputs, a matched walk-forward ablation can test the incremental forecasting value of identified relationships. This notebook does not refit or replace any forecast model and does not estimate causal execution impact.''')
code("display(pd.Series(json.loads((EVIDENCE/'verification.json').read_text()),name='Study verification'))\nmanifest=table('source_manifest')\ndisplay(manifest)\nfor name in ['research_auction_relationships.py','research_auction_partial_associations.py','research_auction_robustness.py','validate_auction_empirical_statistics.py']:\n    p=ROOT/'notebooks'/name\n    print(name,hashlib.sha256(p.read_bytes()).hexdigest())\nassert table('integrity').duplicate_keys.iloc[0]==0\nassert table('history_verification').passed.all()\nassert table('intraday_common_sample').groupby('yr').n.nunique().eq(1).all()\nassert table('conditional_diagnostics').max_change.max()<1e-8\nassert table('statistical_validation').passed.all()\nprint('Integrity, prior-only history, common-sample and fixed-effects convergence checks passed.')")
nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python (auction empirical)','language':'python','name':'auction-empirical'},'language_info':{'name':'python','version':'3.13'}})
n.write(nb,ROOT/'master_research/13_auction_volume_empirical_literature_study.ipynb')
print('Wrote',len(cells),'cells')
