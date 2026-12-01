"""Apply the requested first-section editorial revision without touching later slides."""
from pathlib import Path
import csv, json, re, shutil
import pandas as pd

H = Path(__file__).resolve().parent
R = H.parents[1]
S = H / 'slides'
hist = pd.read_csv(H/'data/revised_target_histograms.csv')
meta = json.loads((H/'data/revised_histogram_metadata.json').read_text())
daily = pd.read_csv(R/'master_research/empirical_evidence/daily_panel.csv')
events = pd.read_csv(R/'master_research/empirical_evidence/calendar_raw_annual.csv')
for name in ['daily_panel.csv','calendar_raw_annual.csv','literature.csv']:
    shutil.copyfile(R/'master_research/empirical_evidence'/name,H/'data'/('literature_'+name))

def frame(file,title,body,source,notes,seconds):
    (S/file).write_text('% Revised opening section. Edit this slide directly.\n'+r'\begin{frame}{'+title+'}\n'+body+'\n'+r'\source{'+source+'}\n'+r'\note{'+notes+f' Suggested time: {seconds} seconds.'+'}\n'+r'\end{frame}'+'\n')

def histogram(target,width='6.8cm',height='3.8cm',title='',xlabel='',small=False):
    d=hist[hist.target==target]
    pts=' '.join(f'({v.x:.7f},{v.share_percent:.7f})' for v in d.itertuples())
    # Areas are rendered from observed bin proportions, in each target's native units.
    return r'\begin{tikzpicture}\begin{axis}[deck,width='+width+',height='+height+r',title={'+title+r'},title style={font=\small\bfseries},xlabel={'+xlabel+r'},ylabel={'+('' if small else r'Stock-days (\%)')+r'},tick label style={font='+ (r'\tiny' if small else r'\scriptsize')+r'},label style={font=\tiny},xticklabel style={/pgf/number format/.cd,fixed,precision=1},yticklabel style={/pgf/number format/.cd,fixed,precision=0},ymin=0,scaled x ticks=false,scaled y ticks=false,enlarge x limits=false]'+r'\addplot[const plot,fill=Teal!65,draw=Teal,thin] coordinates {'+pts+r'}\closedcycle;\end{axis}\end{tikzpicture}'

# 1: exact names from the midterm title page.
(S/'01_opening.tex').write_text(r'''
\begingroup
\setbeamercolor{background canvas}{bg=Navy}
\begin{frame}[plain]
\vspace{0.35cm}
{\color{white!65}\small\bfseries BLACKROCK CAPSTONE\par}
\vspace{1.0cm}
{\fontsize{29}{35}\selectfont\color{white}\bfseries Closing-Auction\\Volume Forecasting\par}
\vspace{0.7cm}
{\color{Mint}\Large\bfseries Group 2\par}
\vspace{0.5cm}
{\color{white!85}\large Aakash Ramesh\qquad Arjo Bhattacharya\par\medskip
Alisa Priyadarsini\qquad Ivan Sysoev\par}
\vfill
\note{Both groups worked on the daily and intraday models. Group 2 presents the daily model first; the next group presents intraday updates. Names are taken from the midterm title page. Suggested time: 20 seconds.}
\end{frame}
\endgroup
''')

frame('02_opening.tex','Project scope and objective',r'''
\textbf{Objective}\par\smallskip
Estimate closing-auction liquidity to inform how much a trader can plan to execute at the close.
\medskip
\small
\renewcommand{\arraystretch}{1.25}
\begin{tabularx}{\textwidth}{@{}p{2.7cm}X@{}}
\toprule
\textbf{Sponsor mandate} & \textbf{Requested deliverable}\\\midrule
Daily model & Predict end-of-day / closing-auction volume using information available through the previous close.\\[0.15cm]
Intraday model & Update the daily forecast using information that arrives during the trading day.\\[0.15cm]
Venue coverage & NYSE, Nasdaq, LSE, and ATS / dark pools in US or GB markets.\\[0.15cm]
Research handoff & A findings report and Python code / notebooks to reproduce the analysis.\\\bottomrule
\end{tabularx}
\par\medskip
\textbf{This presentation:} daily closing-auction volume for NYSE-primary US common stocks.
''','Source: BlackRock sponsor-brief excerpts supplied with the midterm materials.',
'The sponsor screenshots distinguish a broad multi-venue mandate from what our available sources and completed modeling cover. Do not imply that Nasdaq, LSE or ATS/dark-pool models were implemented. The stated strategic benefit is to optimize execution at the close. Forecast accuracy supports that decision; this work does not demonstrate execution savings. Original screenshots: midterm presentation/sources/sponsor\_brief\_excerpt\_1.png and sponsor\_brief\_excerpt\_2.png.',40)

frame('03_opening.tex','Data sources',r'''
\fontsize{8.5}{10.5}\selectfont
\renewcommand{\arraystretch}{1.18}
\begin{tabularx}{\textwidth}{@{}p{2.1cm}p{2.0cm}p{2.0cm}X@{}}
\toprule
\textbf{Data table} & \textbf{Source} & \textbf{Period} & \textbf{Information carried}\\\midrule
Auction daily & NYSE TAQ extracts & 2015--2025 & Official closing-auction shares and price; historical auction activity.\\[0.12cm]
Stock daily & CRSP & 2011--2025 & Daily volume, prices, returns, market capitalization and corporate-action fields.\\[0.12cm]
Market daily & CRSP-derived & 2011--2025 & Market returns, volume, volatility and breadth.\\[0.12cm]
Sector daily & CRSP-derived & 2011--2025 & Sector-level returns, activity and dispersion.\\[0.12cm]
Event calendar & Compiled calendar & 2011--2025 & Month/quarter/year boundaries, expiry dates and short sessions.\\[0.12cm]
Industry history & Dated CRSP reference & 1969--2025 & Industry classification with validity intervals; joined to study dates.\\[0.12cm]
Trade checkpoints & NYSE TAQ extracts & 2015--2025 & Cumulative and recent trading activity at five checkpoints; intraday work.\\[0.12cm]
Source anomalies & Supplied quality flags & 12 Aug 2019 & Identifies the date excluded because auction records are abnormally incomplete.\\\bottomrule
\end{tabularx}
''','Source: source-file inventory and extraction documentation. Stock-level tables join on PERMNO and date.',
'These are the eight directly read input tables documented in the raw-data audit. Source inventories and historical reference ranges are distinct from the modeling sample. Market and sector data are derived aggregates rather than independent exchange feeds. Industry-history coverage starts December 19, 1969, but only classifications valid on study dates enter the daily panel. Intraday checkpoint outcomes do not enter the prior-close daily model. Sources: midterm presentation/descriptive\_stats/tables/dataset\_inventory.csv and report.md; project data handoff.',40)

body=r'\begin{columns}[T,onlytextwidth]\begin{column}{0.49\textwidth}'+histogram('raw_volume',title='Auction volume',xlabel='Millions of shares')+r'\end{column}\begin{column}{0.49\textwidth}'+histogram('log_volume',title=r'$\log(1+\mathrm{auction\ shares})$',xlabel='Natural log units')+r'''\end{column}\end{columns}
\small\medskip
\begin{itemize}\setlength{\itemsep}{0.35em}
\item Raw shares have a long right tail: a few very large auctions dominate the scale.
\item Logs compress that range and make proportional differences easier to model.
\item The upper tail remains in model evaluation; only the plot range is capped.
\end{itemize}
'''
frame('04_opening.tex','Auction volume distribution',body,
f'Descriptive sample: {meta["common_reference_rows"]:,} stock-days, 2015--2025. Each plot displays its central 99\%.',
'Histograms are rebuilt from raw eligible auction labels and the same common-reference sample used for target-distribution comparisons. Select 200,000 eligible stock-days by deterministic hash ordering, then retain observed positive references, leaving 198,858. Each bin is a fraction of all retained sample observations, so displayed mass is approximately 99 percent. This sample is descriptive; no training rows are dropped by the display cap. Log compression does not prove normality.',40)

frame('05_opening.tex','Missing values and data treatment',r'''
\begin{itemize}\setlength{\itemsep}{0.8em}
\item \textbf{Missing auction labels:} retain as missing and exclude from supervised fitting and scoring. Do not replace with zero volume.
\item \textbf{Source anomaly:} exclude 12 August 2019 as a supervised outcome date.
\item \textbf{Missing continuous predictors:} use a median fitted on historical training data; add a missingness indicator when required.
\item \textbf{Categories and flags:} fit category levels historically; encode unknown levels and distinguish missing flags when required.
\item \textbf{Extreme inputs:} learn transformations, clipping thresholds and scaling inside each training window.
\item \textbf{Short auction histories:} use a training-label median when the target reference is unavailable; learn forecast bounds historically.
\end{itemize}
''','Sources: raw-data audit and model preprocessing / reconstruction specifications.',
'Continuous clipping uses the historical 0.5 and 99.5 percentiles; forecast bounds use label 0.1 and 99.9 percentiles. These are different operations. Binary fields use zero fill and a missing flag where needed. Rolling windows end before the forecast row; preserve missing history until fitting. A source anomaly is excluded as a label, while historical windows retain the recorded project treatment of that source row. No global full-sample median is used for imputation.',45)

# 6 and 7 replace the earlier words-only literature slide with claim/evidence/implication.
means=daily.groupby('yr').fraction.mean()*100
co=' '.join(f'({int(y)},{v:.6f})' for y,v in means.items())
plot=r'''\begin{tikzpicture}\begin{axis}[deck,width=7.6cm,height=4.0cm,ymax=18,ytick={0,5,10,15},xtick={2017,2019,2021,2023,2025},xticklabel={\pgfmathprintnumber[1000 sep={}]{\tick}},ylabel={Auction fraction (\%)}]\addplot[Teal,thick,mark=*,mark size=2pt] coordinates {'''+co+r'''};\end{axis}\end{tikzpicture}'''
frame('06_opening.tex','Literature review: auction concentration',r'''
\begin{columns}[T,onlytextwidth]
\begin{column}{0.40\textwidth}
\small\textbf{Published finding}\par\medskip
Bogousslavsky and Muravyev (2023) document growth in US closing-auction activity and links to indexing / ETFs.\par\bigskip
\textbf{Our evidence}\par\medskip
Average auction concentration rises from 8.26\% in 2017 to 14.91\% in 2025 in our NYSE sample.
\end{column}
\begin{column}{0.57\textwidth}
'''+plot+r'''
\end{column}\end{columns}
\medskip\textbf{Model implication:} use an adaptive historical auction reference and evaluate models chronologically.
''','Sources: Bogousslavsky and Muravyev (2023); project empirical study, 2017--2025.',
'The graph averages stock-level auction/daily-volume ratios within each date and then averages dates within a year. It is equal-stock concentration, not volume-weighted market share. Invalid fractions are excluded. It qualitatively supports growth in our universe; it is not a direct replication of the paper period or all-US population. Index holdings are unavailable, so we cannot identify an ETF or passive-ownership mechanism. Literature: https://doi.org/10.1016/j.finmar.2023.100852 . Empirical source: master\_research/empirical\_evidence/daily\_panel.csv.',50)

ev=events[(events.year.astype(str)=='all')&(events.outcome=='fraction')].set_index('event')
types=['month_only','quarter_end','quarterly_expiry']
eventco=' '.join(f'({i},{100*float(ev.loc[e,"event_mean"]):.6f})' for i,e in enumerate(types))
controlco=' '.join(f'({i},{100*float(ev.loc[e,"control_mean"]):.6f})' for i,e in enumerate(types))
evplot=r'''\begin{tikzpicture}\begin{axis}[deck,width=7.5cm,height=4.0cm,ybar,bar width=9pt,ymax=45,xtick={0,1,2},xticklabels={Month-end,Quarter-end,Quarterly expiry},xticklabel style={font=\tiny},ylabel={Auction fraction (\%)},legend style={font=\tiny,draw=none,at={(0.5,-0.2)},anchor=north,legend columns=-1}]
\addplot[fill=Muted!55,draw=none] coordinates {'''+controlco+r'''};\addlegendentry{Other dates}
\addplot[fill=Teal,draw=none] coordinates {'''+eventco+r'''};\addlegendentry{Event dates}
\end{axis}\end{tikzpicture}'''
frame('07_literature.tex','Literature review: calendar effects',r'''
\begin{columns}[T,onlytextwidth]
\begin{column}{0.40\textwidth}
\small\textbf{Published finding}\par\medskip
NYSE Research (2024) reports larger closing-auction fractions around quarterly options expiry and major index rebalances.\par\bigskip
\textbf{Our evidence}\par\medskip
Auction concentration is higher on month-end, quarter-end and quarterly-expiry dates.
\end{column}
\begin{column}{0.57\textwidth}
'''+evplot+r'''
\end{column}\end{columns}
\medskip\textbf{Model implication:} include known calendar flags and test historical event-response features.
''','Sources: NYSE Research, 16 September 2024; project calendar comparisons, 2017--2025.',
'Each event uses its own complement as control. Month-end here excludes quarter-end; quarter-end is separate. Quarterly expiry can overlap the other calendar categories. These are unadjusted descriptive means of daily equal-stock fractions, not causal estimates or verified index-rebalance effects. The separate adjusted project regressions retain positive associations. No expiry date is silently relabeled a rebalance. Source: master\_research/empirical\_evidence/calendar\_raw\_annual.csv. Literature: https://www.nyse.com/data-insights/nyse-introduces-daily-us-equity-market-statistics-report .',50)

selected=[('raw_volume','Raw shares','Millions of shares'),('log_volume','Log shares','Natural log units'),('median20_ratio','Median-relative ratio',r'$A_t/M_{20,t}$'),('lag1_pct_growth','One-day simple growth',r'$A_t/A_{t-1}-1$'),('median20_log_residual','Median-relative log residual','Log difference'),('lag1_log_growth','One-day log growth','Log difference')]
body=r'\centering\begin{tabular}{@{}cc@{}}'+'\n'
for i in range(0,6,2):
    body+=histogram(selected[i][0],width='6.8cm',height='2.05cm',title=selected[i][1],xlabel=selected[i][2],small=True)+' & '+histogram(selected[i+1][0],width='6.8cm',height='2.05cm',title=selected[i+1][1],xlabel=selected[i+1][2],small=True)+r'\\[-0.12cm]'+'\n'
body+=r'\end{tabular}'
frame('08_target.tex','Target variable exploration',body,
f'Six representative alternatives from 13 tested formulations. Same {meta["common_reference_rows"]:,} stock-days; central 99\% of each distribution.',
'All 13 targets: raw volume, square root, log level, one-day log growth, one-day simple growth, log residuals around median20/60 and mean20/60, median20 ratio, ADV20 ratio, ADV20 log residual, and median20 share residual. The six plots show representative families; the score comparison and stability evidence determine the retained target. Axes are native target units and are intentionally different. Source: raw reconstruction matching master notebook 02; data/revised\_target\_histograms.csv.',65)

# Keep the existing verified performance plot; replace its title and explanation.
p=S/'09_target_comparison.tex';text=p.read_text()
text=text.replace('Target comparison: median residual versus alternatives','Target variable comparison')
start=text.index(r'\lead{');end=text.index(r'\source{',start)
text=text[:start]+r'''
\small
\textbf{Selected target:} median-relative log residual.
\[
r_t=\log(1+A_t)-\log(1+M_{20,t}),\qquad
\widehat A_t=\max\{0,\exp[\log(1+M_{20,t})+\widehat r_t]-1\}.
\]
The log compresses large values. The trailing median removes persistent stock scale and adapts to changing volume levels.
\par\medskip
\textbf{Selection evidence:} lowest development log RMSE in the controlled ridge comparison, with much less level drift than direct log volume.
'''+text[end:]
text=text.replace('Suggested time: 40 seconds.','Suggested time: 55 seconds.')
p.write_text(text)

# Two matching feature tables, replacing the earlier feature-count and calendar plots.
def feature_table(rows):
    return r'''\fontsize{8.3}{10.4}\selectfont
\renewcommand{\arraystretch}{1.15}
\begin{tabularx}{\textwidth}{@{}p{1.75cm}p{4.0cm}p{3.0cm}X@{}}
\toprule\textbf{Feature family} & \textbf{Features considered} & \textbf{Transformations} & \textbf{Rationale}\\\midrule
'''+ '\n'.join(' & '.join(r)+r'\\[0.13cm]' for r in rows)+r'\bottomrule\end{tabularx}'

frame('10_feature_families.tex','Feature engineering: compact inputs',feature_table([
['Auction levels','Lags 1/2/5; means 5/20/60; medians 20/60',r'Prior-row windows; fitted $\log(1+x)$ where skewed','Typical stock-specific auction scale and recent activity.'],
['Auction variation','20/60-row standard deviation; coefficient of variation; short/long activity; prior spike','Rolling dispersion and ratios; prior-day flags','Distinguish stable activity from unusually volatile auction demand.'],
['Participation','Prior auction share; 20-row share mean/dispersion; auction / ADV20','Lagged shares and volume ratios','Measure how much ordinary trading tends to concentrate in the auction.'],
['Calendar','Weekday/month; distance to month/quarter/year-end; expiry; early close; gap flags','Historically fitted category encoding; binary event flags','Capture scheduled changes in participation and session length.'],
['Daily activity','Daily-volume lags; 5/20/60-row means; dispersion; abnormal volume; dollar volume','Lagged logs, rolling means and short/long ratios','Represent available trading activity beyond auction history.'],
['Trading frictions','Turnover, Amihud measure, quoted spread, high--low range','Lagged / rolling measures; fitted log and clipping','Capture differences in liquidity and trading costs.']
])+r'\par\medskip\small Compact base: 19 auction-history + 23 calendar + 16 liquidity sources = 58.',
'Sources: approved daily-feature catalog and historical preprocessing specifications.',
'Rows group the 58 source features rather than encoded matrix columns. Prior observation counts, days since last auction, and auction-history missingness are also included in the auction family. Log decisions, clipping thresholds, imputation and scale parameters are learned in each historical fitting window. No same-day realized auction share or final daily volume enters the daily forecast.',60)

frame('11_calendar.tex','Feature engineering: broader inputs and ratios',feature_table([
['Returns / price','Lagged returns, overnight gap, 5/20/60-row momentum and volatility, lagged price','Lagged signed returns; rolling moments; fitted clipping','Recent movement and uncertainty may shift auction demand.'],
['Size / history','Market cap, shares outstanding, coverage counts, cross-sectional percentiles','Lagged logs, prior-close ranks and history counts','Control scale and distinguish short histories or less-liquid stocks.'],
['Market / sector','Lagged return and volume; volatility, breadth and dispersion','Prior-close aggregates; rolling state measures','Test whether common market conditions add to stock history.'],
['Security / actions','Point-in-time industry; lagged dividend / distribution flags','Dated validity joins; historically fitted categories','Represent classification and known corporate-event information.'],
['Explicit ratios',r'Prior auction / median20; mean5 / median20; prior auction / median60',r'$\log[(1+x)/(1+m)]$ using prior-only histories','Give trees a direct relative-activity measure that linear log inputs can already express.'],
['Common treatment','Continuous, categorical and missing fields across families','Historical imputation / indicators; clipping; centering and scaling','Keep fitting and scoring consistent without using later observations.']
])+r'\par\medskip\small The broad catalog contains 99 sources. Adding three ratios to the compact 58 gives the 61-source tree.',
'Sources: feature catalog and ratio definitions. Broader candidate families are not all retained by the final daily model.',
'The broader catalog adds 11 return/price, 10 size/history, eight market, eight sector and four security/action sources to the compact 58. The ratio additions are separate from those 99. Continuous transformation rules are fit historically; do not imply every variable receives every transformation. Slide 12 retains the exact ratio equations as requested.',55)

frame('13_metrics.tex','Model evaluation metrics',r'''
\small
Let $e_i=\log(1+\widehat A_i)-\log(1+A_i)$.
\medskip
\renewcommand{\arraystretch}{1.15}
\begin{tabularx}{\textwidth}{@{}p{1.8cm}p{3.3cm}X@{}}
\toprule\textbf{Metric} & \textbf{Definition} & \textbf{Why it suits this problem}\\\midrule
Log RMSE & $\sqrt{n^{-1}\sum_i e_i^2}$ & Auction sizes span orders of magnitude. Proportional error lets small and large stocks contribute, while squaring penalizes serious relative misses.\\[0.22cm]
Stock WAPE & $\sum_i|\widehat A_i-A_i|/\sum_i A_i$ & Execution planning concerns shares. This measures total absolute share error without unstable division by each tiny auction.\\[0.22cm]
Aggregate bias & $\sum_i\widehat A_i/\sum_i A_i-1$ & Persistent over- or underprediction misstates total available liquidity, even when other errors look acceptable.\\[0.22cm]
Log MAE & $n^{-1}\sum_i|e_i|$ & A less outlier-sensitive companion checks whether gains are broad and supports paired uncertainty comparisons.\\\bottomrule
\end{tabularx}
\par\medskip
\textbf{Primary selection:} log RMSE. Report WAPE and bias alongside it.
''','Source: model-evaluation specifications. Development metrics average 2022--2024 annual values equally.',
'Raw-share MAE/RMSE, R-squared, rank correlation and coverage remain in the appendix. A pure share-RMSE objective can be dominated by the largest auctions, while MAPE gives unstable weights to tiny realized volumes. WAPE still emphasizes larger share errors by design. Bias permits cancellation, so it cannot replace WAPE. Log MAE uncertainty and the primary log RMSE practical threshold are deliberately different diagnostics.',65)

# Keep numbering stable: three EDA slides become two, and one literature slide becomes two.
print('Revised slides 1--11 and 13; slide 12, slide 14 and all later slides are untouched.')
