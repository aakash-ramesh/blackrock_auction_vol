"""Author the complete draft from saved project evidence; does not train models.

Run with the project's .venv Python (DuckDB and pandas). Individual slide .tex
files are the editing interface. Do not rerun this authoring script after manual
slide edits unless you intend to regenerate slides 07 onward.
"""
from pathlib import Path
import csv, hashlib, json, shutil
import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLIDES = HERE / 'slides'
DATA = HERE / 'data'
manifest = []
def read(rel):
    p = ROOT / rel
    dest = DATA / (rel.replace('/', '__'))
    shutil.copyfile(p, dest)
    manifest.append({'source': rel, 'snapshot': str(dest.relative_to(HERE)), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
    return pd.read_csv(p)

summary = read('outputs/experiments/31_daily_model_summary/development_and_confirmation.csv')
annual = read('outputs/experiments/31_daily_model_summary/annual_results_ledger.csv')
target = read('outputs/experiments/21_ridge_target_definitions/development_metrics.csv')
stability = read('outputs/experiments/21_ridge_target_definitions/target_stability.csv')
catalog = read('outputs/eda/05_feature_engineering/enriched_feature_catalog.csv')
importance = read('outputs/eda/16a_lightgbm_improvements/feature_importance.csv')
intervals = read('outputs/experiments/28_daily_booster_comparison/paired_intervals.csv')
tweedie = read('outputs/experiments/23_tweedie_and_rebalance/development_metrics.csv')
grid = read('outputs/eda/16a_lightgbm_improvements/tuned_search_space.csv')
oracle = read('outputs/eda/16c_regime_motivation/q5_oracle_gain_upper_bound.csv')
trials = read('outputs/eda/16a_lightgbm_improvements/hyperparameter_validation.csv')

def esc(s):
    return str(s).replace('\\', r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
def val(cohort,candidate,metric='development_log_RMSE'):
    return float(summary[(summary.cohort==cohort)&(summary.candidate==candidate)].iloc[0][metric])
def values(cohort,candidates,metric='development_log_RMSE'):
    return [val(cohort,c,metric) for c in candidates]
def table(headers,rows,widths=None):
    spec='@{}'+('l'*(len(headers)-1)+'r')+'@{}' if widths is None else '@{}'+widths+'@{}'
    return '\\begin{center}\n\\begin{tabular}{'+spec+'}\n\\toprule\n'+' & '.join(r'\textbf{'+h+'}' for h in headers)+'\\\\'+'\n\\midrule\n'+'\n'.join(' & '.join(map(str,r))+r'\\[0.15cm]' for r in rows)+'\n\\bottomrule\n\\end{tabular}\n\\end{center}'
def bar(labels,nums,xmin=0,xmax=None,width='12cm',height='4cm',fmt='0.0000',color='Teal',xlabel='Development log RMSE (lower is better)'):
    # Numeric category coordinates let labels contain mathematical TeX safely.
    n=len(labels)
    coords=' '.join(f'({v:.8f},{n-i})' for i,v in enumerate(nums))
    labs=','.join('{'+esc(x)+'}' for x in labels[::-1])
    opts=f'deck,xbar,width={width},height={height},xmin={xmin},ymin=0.4,ymax={n+.6},ytick={{{",".join(str(i) for i in range(1,n+1))}}},yticklabels={{{labs}}},xmajorgrids=true,ymajorgrids=false,bar width=12pt,xlabel={{{xlabel}}},point meta=x,nodes near coords,nodes near coords style={{font=\\scriptsize,text=Navy,/pgf/number format/.cd,fixed,precision=4}},clip=true'
    if xmax is not None:opts+=f',xmax={xmax}'
    return '\\begin{center}\\begin{tikzpicture}\n\\begin{axis}['+opts+']\n\\addplot[fill='+color+',draw=none] coordinates {'+coords+'};\n\\end{axis}\n\\end{tikzpicture}\\end{center}'
def lines(years,series,width='12cm',height='4.1cm',ymin=0,ymax=None,ylabel='Log RMSE'):
    opts=f'deck,width={width},height={height},ymin={ymin},xtick={{{",".join(map(str,years))}}},xticklabel={{\\pgfmathprintnumber[1000 sep={{}}]{{\\tick}}}},ylabel={{{ylabel}}},legend style={{font=\\scriptsize,draw=none,at={{(0.5,-0.22)}},anchor=north,legend columns=-1}}'
    if ymax is not None:opts+=f',ymax={ymax}'
    colors=['Teal','Orange','Navy','Muted']
    body=''
    for i,(name,vs) in enumerate(series):
        body+='\\addplot['+colors[i%4]+',thick,mark=*,mark size=1.6pt] coordinates {'+' '.join(f'({x},{y:.7f})' for x,y in zip(years,vs))+'};\n\\addlegendentry{'+esc(name)+'}\n'
    return '\\begin{center}\\begin{tikzpicture}\n\\begin{axis}['+opts+']\n'+body+'\\end{axis}\n\\end{tikzpicture}\\end{center}'
slides=[]
def frame(n,slug,title,body,source,notes,time=45,appendix=False):
    name=f'{n:02}_{slug}.tex'
    text='% Edit this slide directly. Rebuild with build_final.sh.\n'
    text+='\\begin{frame}{'+title+'}\n'+body+'\n\\source{'+source+'}\n\\note{'+notes+' Suggested time: '+str(time)+' seconds.}\n\\end{frame}\n'
    (SLIDES/name).write_text(text)
    slides.append({'number':n,'file':name,'title':title,'seconds':time,'appendix':appendix,'source':source})

frame(7,'literature','Literature and modeling motivation',
table(['Study','Relevant finding','Design implication'],[
['Bogousslavsky and Muravyev (2023)',r'\shortstack[l]{Indexing and ETFs relate to\\closing-auction activity}',r'\shortstack[l]{Calendar and historical\\participation features}'],
['Kandel, Rindi and Bosetti (2012)',r'\shortstack[l]{Closing-auction design changes\\trading near the close}',r'\shortstack[l]{Venue-specific scope\\and liquidity controls}'],
[r'Bia{\l}kowski et al. (2008)',r'\shortstack[l]{Volume has common and\\stock-specific components}',r'\shortstack[l]{Stock histories plus\\market and sector inputs}']])+
r'\medskip\lead{Our question: which available signals improve the daily forecast?}',
'Sources: [L1] Journal of Financial Markets 66, 100852. [L2] Journal of Financial Intermediation 21, 23--49. [L3] Journal of Banking \& Finance 32, 1709--1722.',
r'These studies motivate hypotheses, not proof that our features improve forecasts. The VWAP study concerns intraday volume, so its relevance here is the component structure. Full links appear in the references. L1: https://experts.illinois.edu/en/publications/who-trades-at-the-close-implications-for-price-discovery-and-liqu/ . L2: https://didattica.unibocconi.it/mypage/upload/48636_20130115_025154_KRBIMPACTOFCLOSINGCALLAUCTIONJFI2012.PDF . L3: https://doi.org/10.1016/j.jbankfin.2007.09.023 .',55)

frame(8,'target','Target: deviation from the trailing auction median',r'''
\lead{Predict a log deviation from the trailing auction median}
\[
r_{i,t}=\log(1+A_{i,t})-\log(1+M_{20,i,t})
\]
\begin{itemize}\setlength{\itemsep}{0.5em}
\item $A_{i,t}$: official closing-auction shares for stock $i$ on date $t$.
\item $M_{20,i,t}$: median over the preceding 20 stock rows, excluding today.
\item The log reduces the scale of extreme values. The reference adapts to each stock.
\end{itemize}
\medskip
\textbf{Reconstruct the share forecast}
\[
\widehat A_{i,t}=\max\{0,\exp[\log(1+M_{20,i,t})+\widehat r_{i,t}]-1\}.
\]
''','Source: master research notebook 02. All candidate targets are evaluated after reconstruction to shares.',
'Missing references use a historical fitting-label median. The previous 20 stock rows can contain fewer than 20 observed auctions because missing values are skipped in the median. Final forecasts also use historically fitted bounds. Explain that a zero predicted residual corresponds to the median reference before bounds.',55)

target_names=['median20_log_residual','median60_log_residual','lag1_log_growth','log_volume']
tv=target[(target.selection=='log_rmse')&(target.bounds_policy=='common_bounds')].set_index('target')
frame(9,'target_comparison','The median-relative target wins the controlled ridge comparison',
bar(['20-row median residual','60-row median residual','One-day log growth','Direct log level'],[float(tv.loc[c,'rmse_log']) for c in target_names],xmin=.48,xmax=.503,height='3.7cm')+
r'\lead{One-day growth is competitive, but does not improve the selected target}'+
r'\small Both finalists reduce level drift. Growth also reverses strongly after an exceptional prior auction.',
'Source: 13-target ridge experiment. Same 58 sources, historical samples, log-RMSE selection and common forecast bounds.',
'2022--2024 equal-year averages. Current target 0.48811 versus growth 0.49098. The separate controlled tree study also retained the median-relative target. Stability tests on a balanced 1,003-stock cohort are descriptive and favor continuously covered stocks. Avoid treating a stationarity test as sufficient for target selection.',45)

g=catalog[catalog.approved_daily_feature.astype(str).str.lower()=='true'].groupby('group').size()
groups=['Auction history','Calendar','Liquidity','Returns and price','Size and history','Market state','Sector state','Security and corporate actions']
frame(10,'feature_families','Feature engineering starts with economically motivated families',
bar(['Auction history','Calendar','Liquidity','Returns and price','Size and history','Market state','Sector state','Security and actions'],[int(g[x]) for x in groups],xmax=29,width='11cm',height='4.6cm',xlabel='Approved source-feature count',fmt='0')+
r'\small\color{Teal}99 approved source features. The compact model retains 58, then adds 3 ratios for trees.',
'Source: enriched feature catalog. Counts describe source features before encoding and missing indicators.',
'Auction history 19, calendar 23 and liquidity 16 form the compact 58-source set. Returns/price, size/history, market, sector and corporate-action families were explored in the broader model. Counts of matrix columns differ after preprocessing.',40)

# Executed notebook 01 calendar EDA: descriptive medians on eligible observed labels.
calendar=[('Ordinary month dates',53637),('Month-end',97770),('Non-quarterly-expiry',53898),('Quarterly options expiry',371849)]
(DATA/'calendar_eda.json').write_text(json.dumps({'source':'master_research/01_raw_data_eda_and_imputation.ipynb, Calendar effects','values':calendar},indent=2))
frame(11,'calendar','Known calendar events help explain auction spikes',
bar([x[0] for x in calendar],[x[1]/1000 for x in calendar],xmax=440,width='10.8cm',height='3.8cm',xlabel='Median auction volume (thousands of shares)',fmt='0',color='Orange')+
r'\lead{Scheduled events provide information before the auction day}'+
r'\small These are pooled descriptive medians. Calendar groups overlap and the stock universe changes.',
'Source: raw-data EDA, eligible observed labels, 2015--2025. Each event is compared with its own complement.',
'The first comparison is last trading day of month versus other dates. The second is quarterly options expiry versus all non-quarterly-expiry dates. Do not interpret these as mutually exclusive buckets or causal effects. Model-based feature comparisons assess incremental predictive value.',40)

frame(12,'transformations','Historical transformations and explicit relative-activity features',r'''
\begin{columns}[T,onlytextwidth]
\begin{column}{0.46\textwidth}
\textbf{Fitted within each historical window}\par\medskip
\begin{itemize}\setlength{\itemsep}{0.5em}
\item Log skewed nonnegative inputs.
\item Clip at fitted predictor quantiles.
\item Impute missing values and add flags.
\item Encode categories and scale for ridge.
\end{itemize}
\end{column}
\begin{column}{0.49\textwidth}
\textbf{Three ratios added to the compact tree}\par
\begin{align*}
x_1&=\log\frac{1+A_{t-1}}{1+M_{20,t}}\\[0.15cm]
x_2&=\log\frac{1+\overline A_{5,t}}{1+M_{20,t}}\\[0.15cm]
x_3&=\log\frac{1+A_{t-1}}{1+M_{60,t}}
\end{align*}
\end{column}
\end{columns}
\medskip\lead{Every realized input ends at the preceding stock row}
''','Source: master research notebook 03 and daily preprocessing helpers.',
'Predictor clipping uses historical 0.5 and 99.5 percentiles. Forecast clipping is separate, using label 0.1 and 99.9 percentiles. The three ratios are logged smoothed ratios, not simple raw ratios. Ridge can express a log ratio by differencing logged inputs. Explicit ratios help trees split on relative activity directly.',45)

frame(13,'metrics','Evaluation metrics reflect different forecasting priorities',r'''
\small
\begin{tabularx}{\textwidth}{@{}p{2.3cm}p{5.0cm}X@{}}
\toprule\textbf{Metric}&\textbf{Definition}&\textbf{Role}\\\midrule
Log RMSE & $\sqrt{n^{-1}\sum_i [\log(1+\hat A_i)-\log(1+A_i)]^2}$ & Primary selection: proportional misses.\\[0.35cm]
Stock WAPE & $\sum_i|\hat A_i-A_i|/\sum_i A_i$ & Share-volume error across stock-days.\\[0.35cm]
Aggregate bias & $\sum_i\hat A_i/\sum_i A_i-1$ & Systematic total-share under/overprediction.\\[0.35cm]
Log MAE & $n^{-1}\sum_i|\log(1+\hat A_i)-\log(1+A_i)|$ & Paired uncertainty and typical log error.\\
\bottomrule\end{tabularx}
\medskip\lead{Use log RMSE to select, with WAPE and bias visible alongside it}
''','Source: master research notebook 04. Development summaries average annual 2022--2024 metrics equally.',
'Near zero the plus-one matters, so log error is only approximately multiplicative for large volumes. WAPE does not divide by each tiny actual observation. Raw MAE, raw RMSE, share R-squared, rank correlation and forecast coverage were also considered; definitions are in the appendix. A rank correlation can be high while totals are biased.',60)

frame(14,'folds','Every evaluation year follows historical tuning and refitting',
table(['Forecast year','Tuning fit','Validation','Final refit'],[['2022','2016--2020','2021','2017--2021'],['2023','2017--2021','2022','2018--2022'],['2024','2018--2022','2023','2019--2023'],['2025','2019--2023','2024','2020--2024']])+
r'''\small
\textbf{Development:} 2022--2024. \quad\textbf{Retrospective confirmation:} 2025.\par\medskip
\textbf{Challenger replacement:} at least 0.002 lower mean development log RMSE, no year more than 0.002 worse, and favorable paired log-MAE uncertainty.
''','Source: master research notebooks 04--06. All eligible test rows are scored. Earlier studies have documented rule variants.',
'No random train-test split. The preceding year selects penalties, tree count and configurations; final refitting includes that year. Histories update during the forecast year but model parameters stay fixed. All years were already inspected; 2025 is not an untouched holdout. Ridge finalist selection uses a practical tie rule, while later challenger replacement has additional conditions. Some spline/tail gates also require no WAPE deterioration. Resampling methods differ by study.',65)

frame(15,'ridge_model','Ridge provides the global linear benchmark',r'''
\lead{Shrink correlated coefficients while retaining an interpretable model}
\[
(\hat\alpha,\hat\beta)=\arg\min_{\alpha,\beta}
\left\{\frac{1}{n}\sum_i(r_i-\alpha-x_i^\top\beta)^2
+\lambda\sum_j\beta_j^2\right\}
\]
\medskip
\begin{itemize}\setlength{\itemsep}{0.55em}
\item One pooled model across stocks, with an unpenalized intercept.
\item Chronological validation selects shrinkage and the final recipe.
\item Test windows, weights, feature groups, targets and segmentation.
\end{itemize}
\medskip
\textbf{Selected recipe:} 58 sources, median-relative log target, uniform weights, five-year rolling fit.
''','Source: master research notebook 04. Coefficients describe conditional associations in transformed inputs.',
'Preprocessing is learned historically. The selected finalist uses tuning/validation/refit caps of 250k/120k/350k and a seven-penalty grid from 1e-7 to 1e-1. Ridge is not being presented as a causal explanation. The next slides summarize the specification search and separate models.',45)

base=['median20_fallback','median60_auction','avg5_auction','lag1_auction','global_ridge']
frame(16,'baselines','Ridge improves on simple historical volume rules',
bar(['20-row median with fallback','60-row median','5-row average','Previous auction','Initial global ridge'],values('Historical baselines',base),xmin=.4,xmax=.77,height='4cm')+
r'\lead{Learned adjustments add signal beyond a trailing historical level}',
'Source: historical baseline annual files, recomputed as equal-year 2022--2024 averages. Rule coverage differs.',
'The initial global ridge uses 99 sources and direct log level; it is not the final compact ridge. Unfallbacked historical rules are scored on available rows, while the fallback median and ridge cover the eligible universe. Therefore the unfallbacked rule comparisons also reflect slight sample differences. All headline baseline metrics are development-only despite some original tables averaging four years.',40)

ridge=['expanding_log_full','rolling5_log_full','rolling3_residual_full','rolling5_residual_auction_calendar','rolling5_residual_auction_calendar_liquidity','rolling5_residual_full','rolling5_residual_recent_full']
frame(17,'ridge_selection','A compact ridge is practically tied with the best global fit',
bar(['Expanding, log level, 99','Rolling 5y, log level, 99','Rolling 3y, residual, 99','Auction + calendar, 42','Compact + liquidity, 58','Full residual, 99','Recent-weighted full, 99'],values('Global ridge finalists',ridge),xmin=.48,xmax=.505,width='11.7cm',height='4.4cm')+
r'\small\color{Teal}Compact ridge: 0.48764. Best larger model: 0.48677. Gap: 0.00088.',
'Source: global ridge finalist study. Within 0.002 of best, prefer fewer source features.',
'The 58-source auction/calendar/liquidity model is within the practical tie range, so it becomes the frozen linear benchmark. The 42-source auction/calendar model falls outside that range. Rolling versus expanding, residual versus level, recent weights and broader inputs were compared. Fewer features is a tie-break, not a claim that the compact model has the lowest numerical score.',50)

seg=['rolling5_residual_auction_calendar_liquidity','interaction_size','split_size','split_size_liquidity_2x2','event_hybrid','history_hybrid']
frame(18,'segmentation','Separate stock models add too little to replace pooled ridge',
bar(['Global compact ridge','Size interactions','Independent size thirds','Size x liquidity split','Event specialists','Short-history specialist'],values('Ridge segmentation',seg),xmin=.482,xmax=.493,width='11.5cm',height='4.2cm')+
r'\lead{The best size split improves log RMSE by 0.00116, below 0.002}',
'Source: ridge segmentation study. Assignments use available daily characteristics and historical preprocessing.',
'Tested interactions, hard splits by size/liquidity/intensity, a 2x2 split, event specialists and a short-history specialist. The size split WAPE is 36.41 versus 36.80 percent for compact pooled ridge, but bias becomes more negative. Event and history specialists fall back to global models where necessary. The segmentation study uses a four-point penalty grid versus seven in the finalist study.',45)

compact=['rolling5_residual_auction_calendar_liquidity','lgbm_residual_58_l2','lgbm_residual_58_huber','blend50_residual_58_l2']
frame(19,'compact_trees','Nonlinear residual trees improve the verified compact benchmark',
bar(['Reconciled compact ridge','LightGBM squared error','LightGBM Huber','50/50 ridge + L2 tree'],values('Verified compact nonlinear',compact),xmin=.46,xmax=.495,height='3.9cm')+
r'\lead{Retain compact sources and squared-error loss for further tuning}',
'Source: verified compact rerun. Saved models and forecasts reconstructed; this study has its own preprocessing and samples.',
'Trees can capture threshold effects and interactions. The broader 99-source model trailed its compact counterpart in the original matched exploration. Huber had slightly better WAPE but worse primary log RMSE; fixed ridge/tree blending did not improve the standalone L2 tree. This verified study scores 0.46941, while the later tuning control scores 0.47254; do not conflate them.',45)

steps=['lgbm_58_control','lgbm_61_ratios','lgbm_61_ratios_large','lgbm_61_ratios_large_tuned','lgbm_61_ratios_large_linear']
frame(20,'lightgbm_steps','Most LightGBM improvement comes from ratios and more data',
bar(['A: 58-source control','B: three ratios','C: larger samples','D: eight-config tuning','E: linear trees on C'],values('LightGBM improvement series',steps),xmin=.455,xmax=.481,height='4cm')+
r'\small\textbf{Step gains:} ratios 0.00245; more rows 0.00469; tuning 0.00184.\par\medskip'+
r'\color{Teal}\textbf{D is the selected recipe. Linear trees fail the comparison with C.}',
'Source: published LightGBM improvement series. Development means use 2022--2024 annual log RMSE.',
'A/B base caps 250k/120k/350k; C/D large caps 750k/150k/1M. D searches eight regularization/complexity configurations. Individual tuning gain is below 0.002 but D as a complete candidate clears the rule versus A. C is slightly better on inspected 2025, which does not determine selection. Published D 0.46357 is distinct from the fresh selected-recipe refit 0.46402.',55)

imp=importance[(importance.candidate=='lgbm_61_ratios_large_tuned')&(importance.test_year.isin([2022,2023,2024]))].groupby('source_feature').gain_share.mean().nlargest(8)
pretty={'ratio_lag1_med20':'Previous auction / median20','ratio_avg5_med20':'Average5 / median20','ratio_lag1_med60':'Previous auction / median60','monthly_options_expiry':'Monthly options expiry','quarterly_options_expiry':'Quarterly options expiry','trading_days_to_month_end':'Days to month-end','is_last_trading_day_month':'Month-end','auction_cv20':'Auction coefficient of variation','auction_short_long_ratio':'Short / long auction activity'}
frame(21,'importance','Auction history and calendar information drive fitted tree gain',
bar([pretty.get(x,x.replace('_',' ')) for x in imp.index],list(100*imp),xmax=float(imp.max()*125),height='4.6cm',width='10.8cm',xlabel='Mean split-gain share across development fits (percent)',fmt='0.0')+
r'\small\color{Muted}Split gain describes fitted training use. Correlated features can share the same signal.',
'Source: published tuned LightGBM feature importance. Encoded-column gain is aggregated to each source feature.',
'These are mean gain shares across the three development fits, not causal importance and not out-of-sample permutation effects. Do not infer a feature has standalone predictive value simply because it has high gain. The ratio ablation gives stronger evidence for the three added ratios.',40)

fresh=['lightgbm_reference','catboost','xgboost']
frame(22,'booster_comparison','CatBoost ties LightGBM; XGBoost trails in the fresh comparison',
bar(['LightGBM refit','CatBoost','XGBoost'],values('Fresh booster comparison',fresh),xmin=.458,xmax=.473,height='3.3cm')+
table(['Model','Stock WAPE','2025 log RMSE'],[[n,f'{100*val("Fresh booster comparison",c,"development_WAPE"):.2f}'+r'\%',f'{val("Fresh booster comparison",c,"2025_log_RMSE"):.4f}'] for n,c in zip(['LightGBM','CatBoost','XGBoost'],fresh)]),
'Source: fresh matched four-fold booster comparison. Same fitting rows, sources, preprocessing and forecast bounds.',
'CatBoost depth 6/8 crossed with L2 3/10, learning rate .08. XGBoost four declared configurations vary depth, shrinkage and regularization. LightGBM reuses historically chosen eight-grid settings rather than rerunning its full search. CatBoost is ahead by only 0.000084, with higher WAPE; neither challenger passes replacement. The historical CatBoost result 0.46367 remains separately recorded.',55)

series=[]
for c,n in zip(fresh,['LightGBM','CatBoost','XGBoost']):
    q=annual[(annual.cohort=='Fresh booster comparison')&(annual.candidate==c)].sort_values('year')
    series.append((n,list(q.rmse_log)))
frame(23,'booster_years','The booster comparison is stable across yearly evaluations',
lines([2022,2023,2024,2025],series,ymin=.40,ymax=.53,height='3.8cm')+
r'\small CatBoost minus LightGBM: $-0.00008$; 95\% interval $[-0.00193,\,+0.00152]$.\par\medskip'+
r'XGBoost minus LightGBM: $+0.00263$; 95\% interval $[+0.00065,\,+0.00479]$.',
'Source: fresh booster study. Paired 20-session circular-block bootstrap, 5,000 draws; intervals are development differences.',
'Lower is better. 2025 is confirmation and must not be averaged into the displayed development intervals. CatBoost and LightGBM log errors are highly correlated, around .984 pooled. XGBoost loses most strongly in 2022. Intervals condition on the fitted models and omit research-selection and refitting uncertainty.',50)

frame(24,'splines','Additive splines do not match tree accuracy',r'''
\small
\[\widehat r_i=\alpha+\sum_j g_j(x_{ij})+z_i^\top\gamma,
\qquad \delta_s=\frac{n_s}{n_s+k}\overline e_s\]
''' +bar(['Verified compact LightGBM','Pooled cubic splines','Splines + shrunk stock effect'],values('Spline and tail audit',['lgbm_residual_58_l2','spline_residual_58','spline_residual_58_stock_effect']),xmin=.46,xmax=.494,height='3.3cm')+
r'\lead{Smooth effects help relative to ridge, but stock corrections add little}',
'Source: saved spline models reconstructed across all four evaluation years. Reference is the verified compact tree.',
'Cubic B-splines use quantile-spaced knots; binary and categorical columns pass linearly. Search knots 4/6/8 and normalized ridge strengths 1e-5/1e-4/1e-3. Stock correction shrinkage searches 25/100/250 and is zero for unseen stocks. A paired log-MAE interval for adding stock effects includes zero. Historical source ridge discrepancies are not used to claim a precise matched ridge improvement.',50)

frame(25,'tail_mixture','A tail-aware mixture detects spikes but adds little point accuracy',r'''
\small
\textbf{Spike classifier:} $p_i=P(r_i>q\mid x_i)$, with historical $q$.\par\medskip
\textbf{Component regressors:} normal residual $z_{0,i}$ and spike residual $z_{1,i}$.
\[\widehat r_i=(1-p_i)z_{0,i}+p_i z_{1,i}\]
'''+bar(['Verified compact LightGBM','Mixture in log space','Mixture in share space'],values('Spline and tail audit',['lgbm_residual_58_l2','tail_mixture_log_mean','tail_mixture_share_mean']),xmin=.46,xmax=.49,height='3cm')+
r'\small\color{Teal}Log mixture improves by 0.00090, below 0.002; aggregate underprediction worsens.',
'Source: saved tail-mixture study and four-year reconstruction. Historical 90th/95th residual-percentile thresholds.',
'A spike is relative to the stock historical median, not membership in the largest raw-volume stocks. AUC ranges .828--.923 across four years, but class ranking does not guarantee a good point forecast. Log-mixture WAPE 35.14 versus 35.45 percent; bias -16.08 versus -14.40 percent. Component and aggregate clipping occur at different stages in the two implementations.',55)

frame(26,'tweedie','Tweedie targets the conditional share mean',r'''
\lead{Changing the loss changes which errors the model prioritizes}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.47\textwidth}
\textbf{Squared log error}\par\medskip
Fit a median-relative log residual.\par\medskip
Balances proportional errors across a broad range of stock sizes.\par\medskip
Reconstruction can underpredict arithmetic share totals.
\end{column}
\begin{column}{0.47\textwidth}
\textbf{Tweedie loss with a log link}\par\medskip
Fit scaled raw shares with a historical median offset.\par\medskip
$\mathrm{Var}(A\mid x)\propto\mu^p$, with $p\in\{1.3,1.7\}$.\par\medskip
Evaluated separately for stock and daily-total accuracy.
\end{column}
\end{columns}
\medskip
\small\textbf{Daily-total WAPE:} $\displaystyle\frac{\sum_d|\sum_i\widehat A_{di}-\sum_i A_{di}|}{\sum_{d,i}A_{di}}$.
''','Source: matched log/Tweedie and event-feature study. Daily-total errors permit cancellation across stocks.',
'Use Tweedie as a distribution/loss choice, not a claim that observed auction volume follows an established Tweedie law. Training response is A divided by 1+historical median(A); initial score is log1p(M20)-log(scale). Each power uses its own deviance for early stopping; common validation deviance at p=1.5 compares powers. This study uses 180k/100k/300k row caps and a bounded tree setup, not the tuned champion budget.',55)

alltw=tweedie[tweedie.segment=='all'].set_index('model')
frame(27,'events_tradeoff','Event features help; aggregate and stock objectives diverge',
table(['Matched candidate','Log RMSE','Stock WAPE','Daily-total WAPE'],[[label,f'{alltw.loc[c,"log_rmse"]:.4f}',f'{100*alltw.loc[c,"share_wape"]:.2f}'+r'\%',f'{100*alltw.loc[c,"daily_total_wape"]:.2f}'+r'\%'] for c,label in [('log_control','Log control'),('log_events','Log + event history'),('tweedie','Tweedie'),('tweedie_events','Tweedie + event history')]])+
r'''\begin{itemize}\setlength{\itemsep}{0.45em}
\item Event inputs use known Russell-close dates and prior stock-specific event lifts.
\item Tweedie plus events reduces daily-total WAPE to 13.45\%, with worse stock error.
\end{itemize}
\medskip\lead{Event additions still need a matched test on the tuned champion}
''','Source: four-way loss/event study, equal-year 2022--2024 averages. Same study controls, separate from the tuned model.',
'Event additions: Russell-close flag, mean prior six same-type log lifts, lift count, lagged size percentile on event days. No current event outcome enters its history. Full point-in-time index membership and weights are unavailable. Russell improvements reflect only three development event dates. Matched log gain is .00314; do not claim this establishes .00314 on the tuned 61-source champion.',60)

# Fresh, historical HMM example: use forward-filtered fixed-three-state probability.
hp=ROOT/'outputs/experiments/29_regimes_neural_master_audit/hmm_features_2022.parquet'
hmm=duckdb.sql(f"select date,hmm3_p_stress from read_parquet('{hp}') where year(date)=2022 order by date").df()
hmm.to_csv(DATA/'hmm_2022_filtered_probabilities.csv',index=False)
coords=' '.join(f'({i},{float(v):.7f})' for i,v in enumerate(hmm.hmm3_p_stress) if pd.notna(v))
plot=r'\begin{center}\begin{tikzpicture}\begin{axis}[deck,width=12cm,height=3.4cm,ymax=1,xtick={0,62,125,188,250},xticklabels={Jan,Apr,Jul,Oct,Dec},ylabel={Stress-state probability}]\addplot[Teal,thick] coordinates {'+coords+r'};\end{axis}\end{tikzpicture}\end{center}'
frame(28,'hmm_motivation','Persistent market states do not guarantee predictable forecast errors',
plot+r'\small HMM inputs: activity, realized volatility, auction-share deviation and drawdown.\par\medskip'+
r'\lead{Forward filtering uses available history; smoothing would use later information}',
'Plot: fresh 2022 fixed-three-state HMM example. Motivation: saved regime diagnostics across 2022--2025.',
'The plot is a fresh worked historical example, not the original four-year HMM fit. Inputs are standardized historically. Original mean daily model error has lag-one correlation around .024 despite highly persistent regime inputs. Hindsight group-bias removal gains only about .00108 on the pooled four-year sample; it bounds that correction, not every possible regime use.',50)

hc=['lgbm_control','lgbm_plus_regime_inputs','lgbm_plus_hmm_k3','lgbm_plus_hmm_bic','lgbm_plus_inputs_and_hmm_bic']
frame(29,'hmm_results','HMM additions worsen out-of-time point forecasts',
bar(['Untuned large-tier control','Raw regime inputs','Fixed 3-state HMM','BIC-selected HMM','Raw inputs + BIC HMM'],values('HMM and regime inputs',hc),xmin=.46,xmax=.48,height='4cm')+
r'\lead{Retain the control: every tested addition worsens development and 2025}',
'Source: saved matched HMM study. The reference is the untuned large-tier tree, not the tuned champion.',
'Historical BIC searches 1--6 states and selects six in every saved fit. Full-covariance Gaussian HMMs use ten restarts; forward-filtered features contain calm/stress probabilities, ranked state, entropy, state age and expected inputs. Feature importance is not evidence of forecast value. Regime descriptions may help uncertainty work, which remains outside the point-forecast objective.',45)

frame(30,'final_decision','The daily model decision',
table(['Role','Selected model or evidence','Development log RMSE'],[
['Daily champion','Tuned 61-source LightGBM (published)',f'{val("LightGBM improvement series","lgbm_61_ratios_large_tuned"):.4f}'],
['Fresh refit check','Same selected LightGBM recipe',f'{val("Fresh booster comparison","lightgbm_reference"):.4f}'],
['Linear benchmark','Compact 58-source global ridge',f'{val("Global ridge finalists","rolling5_residual_auction_calendar_liquidity"):.4f}'],
['Close challenger','CatBoost in fresh matched study',f'{val("Fresh booster comparison","catboost"):.4f}']])+
r'''\medskip
\textbf{Why this choice:} clear improvement from the compact tree through ratios, larger samples and tuning.\par\medskip
\textbf{Research extensions:} event history for the champion; Tweedie for an aggregate-volume objective.
''','Source: consolidated daily-model results ledger. Rows retain their evidence type; this is a role summary, not one matched leaderboard.',
'Published tuning metrics use source study summaries; original tuned row forecasts are absent in this checkout. The fresh selected-recipe LightGBM, CatBoost and XGBoost have full saved forecasts and verification. The authoritative ridge is .48764 rather than the slightly different .48788 local tuning-study reference. Preserve both numbers and their provenance.',50)

# A predeclared stock and period, rather than selecting the most attractive fit.
pp=ROOT/'outputs/experiments/28_daily_booster_comparison/predictions/boosters_2024.parquet'
example=duckdb.sql(f"select date,auction_volume,lightgbm_reference from read_parquet('{pp}') where permno=47896 and date between '2024-01-01' and '2024-06-30' order by date").df()
assert len(example)>100
example.to_csv(DATA/'jpm_2024_h1_forecast.csv',index=False)
cs=[]
for col,color,label in [('auction_volume','Orange','Actual auction'),('lightgbm_reference','Teal','LightGBM forecast')]:
    co=' '.join(f'({i},{float(v)/1e6:.6f})' for i,v in enumerate(example[col]))
    cs.append(r'\addplot['+color+r',thick] coordinates {'+co+r'};\addlegendentry{'+label+'}')
explot=r'\begin{center}\begin{tikzpicture}\begin{axis}[deck,width=12.8cm,height=4.1cm,xtick={0,21,41,61,83,105},xticklabels={Jan,Feb,Mar,Apr,May,Jun},ylabel={Auction shares (millions)},legend style={font=\scriptsize,draw=none,at={(0.5,-0.2)},anchor=north,legend columns=-1}]'+''.join(cs)+r'\end{axis}\end{tikzpicture}\end{center}'
frame(31,'forecast_example','A daily forecast follows the level but can miss auction spikes',
r'\small JPM (PERMNO 47896), January--June 2024. Illustration from the fresh selected-recipe refit.'+explot,
'Source: saved out-of-time fresh booster forecasts. Stock and half-year fixed for illustration, not selected by forecast accuracy.',
'This example is not the original published tuned-model prediction panel. Model parameters were fitted before 2024; lagged histories update during 2024. One stock and one period cannot establish overall performance. Use this chart to explain why event and tail errors remain a limitation, without suggesting that all peaks are missed.',40)

frame(32,'conclusion','Daily-model conclusions and the intraday handoff',r'''
\lead{Tuned LightGBM is the selected daily stock-level forecast}
\begin{itemize}\setlength{\itemsep}{0.8em}
\item \textbf{Historical scale and known events matter.} A median-relative target and compact auction/calendar/liquidity features form the base.
\item \textbf{Inputs and training data deliver the clearest gains.} Explicit ratios and larger samples improve the tree.
\item \textbf{Residual limits remain.} Extreme auctions and aggregate underprediction require further work.
\end{itemize}
\vspace{0.4cm}
{\large\color{Teal}\bfseries Next: what does information arriving during the day add?}
''','Conclusions apply to the tested daily recipes and retrospectively evaluated years. Forecast accuracy does not establish execution savings.',
'Reiterate shared contribution by both groups if useful. Do not introduce intraday results here. Handoff: the next group starts from the daily forecast and investigates updates using same-day information. An untouched forward period and a cost-linked acceptance rule remain future validation needs.',40)

# Appendix: retained research and reviewer details, outside the 25-minute talk.
nn=['lgbm_61_ratios_large_tuned','nn_mlp_tabular','nn_cnn_lstm_sequence','nn_cnn_lstm_hybrid','blend_hybrid_lgbm']
frame(33,'neural_appendix','Appendix: neural models and the fixed blend',
bar(['Tuned LightGBM','Tabular MLP','CNN / Inception / LSTM','Hybrid sequence + tabular','50/50 hybrid + LightGBM'],values('Neural networks and blend',nn),xmin=.455,xmax=.493,height='4cm')+
r'\small Fixed blend: 0.46330 development and 0.41839 in 2025. The 0.00027 development gain fails replacement.',
'Source: saved four-year neural study. Fresh worked refits are separately reported in master notebook 07.',
'Each sequence has 60 prior stock rows and 13 channels. No architecture beats the champion alone. Two of three development years worsen for the fixed blend. Its large inspected-2025 gain does not justify adoption. Error diversification is real but the blend weight must be chosen historically for a valid tuned ensemble. Original and fresh missing-reference fallback behavior differs on rare-history rows.',0,True)

frame(34,'search_appendix','Appendix: tuning budgets and model settings',
table(['Family','Historical search','Tuning / validation / refit caps'],[
['Ridge','7 penalties, $10^{-7}$ to $10^{-1}$','250k / 120k / 350k'],
['Tuned LightGBM','8 complexity/regularization configurations','750k / 150k / 1M'],
['CatBoost',r'Depth 6/8 $\times$ L2 3/10','750k / 150k / 1M'],
['XGBoost','4 declared configurations','750k / 150k / 1M'],
['Spline',r'Knots 4/6/8 $\times$ 3 penalties','250k / 120k / 350k'],
['Tweedie/event','Powers 1.3/1.7; matched log controls','180k / 100k / 300k']])+
r'\small The full tuning-grid snapshot is saved with the presentation data.',
'Sources: model plans and saved validation tables. Hyperparameters are selected before each evaluation year.',
'The fresh booster LightGBM refit reuses historical selections. CatBoost and XGBoost each search four settings. These are bounded searches; results do not rank every possible implementation of a model family.',0,True)

frame(35,'extra_metrics','Appendix: additional metrics and aggregation',r'''
\small
\begin{tabularx}{\textwidth}{@{}p{2.6cm}X@{}}\toprule
\textbf{Diagnostic}&\textbf{Interpretation}\\\midrule
MAE in shares & Average absolute share miss per stock-day.\\[0.25cm]
RMSE in shares & Strongly emphasizes the largest share misses.\\[0.25cm]
Share $R^2$ & Squared-share error relative to an evaluation-sample constant mean.\\[0.25cm]
Spearman correlation & Rank association, including persistent differences in stock scale.\\[0.25cm]
Forecast coverage & Valid forecasts divided by eligible observed labels.\\[0.25cm]
Daily-total WAPE & Absolute errors after summing stocks within each date.\\\bottomrule\end{tabularx}
\medskip
\textbf{Development aggregation:} calculate each annual metric first, then average 2022--2024 equally.\par\medskip
\textbf{Bias:} opposite share errors can cancel. \textbf{Stock WAPE:} absolute errors cannot cancel.
''','Source: master research notebooks 04 and 08.',
'Do not substitute mean daily WAPE or daily-total WAPE for stock WAPE. On an identical sample daily-total WAPE cannot exceed stock WAPE. Annual averaging differs from pooling all stock-days before computing a nonlinear metric.',0,True)

frame(36,'limitations','Appendix: evidence and uncertainty limits',r'''
\begin{itemize}\setlength{\itemsep}{0.65em}
\item 2025 was previously inspected. All performance evidence is retrospective.
\item Published tuned results and fresh recipe refits differ slightly with samples and runtime.
\item Historical source studies differ in row budgets, controls and preprocessing.
\item Whole-date resampling preserves each date's cross-section. Only multi-session blocks also preserve short serial runs.
\item Intervals condition on fitted forecasts and omit refitting and repeated research choices.
\item Sparse annual events and missing index-constituent histories limit event claims.
\end{itemize}
''','Source: consolidated daily results and source-specific audit notes.',
'Tuning/HMM/neural and spline/tail source intervals use independent whole dates, despite some filenames saying date-block. Fresh booster supplementary intervals use 20-session blocks. Tweedie/event uses 20-session circular blocks within each year. Source ridge summary discrepancies are recorded in master notebooks 08--09.',0,True)

frame(37,'references','Appendix: references and project evidence',r'''
\scriptsize
\textbf{[L1] Bogousslavsky, V. and Muravyev, D. (2023).} Who trades at the close? Implications for price discovery and liquidity. \emph{Journal of Financial Markets}, 66, 100852.\par\smallskip
\url{https://doi.org/10.1016/j.finmar.2023.100852}\par\medskip
\textbf{[L2] Kandel, E., Rindi, B. and Bosetti, L. (2012).} The effect of a closing call auction on market quality and trading strategies. \emph{Journal of Financial Intermediation}, 21(1), 23--49.\par\smallskip
\href{https://didattica.unibocconi.it/mypage/upload/48636_20130115_025154_KRBIMPACTOFCLOSINGCALLAUCTIONJFI2012.PDF}{Author-hosted published article}\par\medskip
\textbf{[L3] Bia{\l}kowski, J., Darolles, S. and Le Fol, G. (2008).} Improving VWAP strategies: A dynamic volume approach. \emph{Journal of Banking \& Finance}, 32(9), 1709--1722.\par\smallskip
\url{https://doi.org/10.1016/j.jbankfin.2007.09.023}\par\medskip
\textbf{Project evidence:} master research notebooks 01--09; consolidated daily results in experiment 31; source snapshots and hashes accompany this deck.
''','External literature provides motivation. Forecast results come from this capstone\textquotesingle s saved experiments.',
'References checked against publisher, author-hosted or university primary sources. The per-slide notes and data source manifest identify the project artifacts. All presented model results are saved studies or labelled fresh historical refits, not new model training during slide preparation.',0,True)

header='\\input{theme.tex}\n\\begin{document}\n'
for i in range(1,7): header+=f'\\input{{slides/{i:02}_opening.tex}}\n'
for s in slides:
    if s['number']==33:header+='\\appendix\n'
    header+='\\input{slides/'+s['file']+'}\n'
(HERE/'daily_model_final.tex').write_text(header+'\\end{document}\n')
(DATA/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
(HERE/'slide_index.csv').write_text('number,file,title,suggested_seconds,section\n'+''.join(f'{s["number"]},{s["file"]},"{s["title"]}",{s["seconds"]},{"appendix" if s["appendix"] else "main"}\n' for s in slides))
notes='DAILY MODEL FINAL PRESENTATION - SPEAKER NOTES\n\n'
for p in sorted(SLIDES.glob('*.tex')):
    import re
    txt=p.read_text(); title=re.search(r'\\begin\{frame\}(?:\[.*?\])?(?:\{(.*?)\})?',txt)
    notes+=p.name+'\n'+txt[txt.find('\\note{')+6:txt.rfind('}\n\\end{frame}')].strip()+'\n\n'
(HERE/'speaker_notes.txt').write_text(notes)
print(f'Authored 32 main slides and 5 appendix slides; {len(manifest)} numerical source snapshots.')
