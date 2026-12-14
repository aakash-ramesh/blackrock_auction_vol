"""Fresh descriptive auction research. Run from project root; no forecasting refits."""
from pathlib import Path
import os, json, hashlib, sys, importlib.metadata
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/auction-empirical-mpl')
import duckdb
import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'master_research/empirical_evidence'
CACHE=ROOT/'outputs/experiments/34_auction_empirical_research'
OUT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
con=duckdb.connect(); con.execute("SET threads=4"); con.execute("SET memory_limit='3GB'")
con.execute(f"SET temp_directory='{CACHE/'temp'}'")
def sql(q): return con.execute(q).df()
def save(df,name): df.to_csv(OUT/f'{name}.csv',index=False); return df
def log(s): print(s,flush=True)
PLAN={'date':'2026-11-30','seed':20261130,'window':[2017,2025],
 'periods':{'early':[2017,2021],'later':[2022,2025]},
 'disclosure':'Retrospective association study; later years were previously inspected in model research. No untouched holdout or causal identification.',
 'outcomes':['log1p auction','log1p auction minus log1p strictly prior 20-row median','auction / positive CRSP daily volume (only 0<=fraction<=1)'],
 'calendar_tests':['month end excluding quarter end','quarter end','monthly expiry excluding quarterly expiry','quarterly expiry','scheduled FOMC','early close'],
 'factor_tests':['size','ADV20','turnover20','Amihud20','quoted spread lag1','volatility20','absolute return lag1','momentum20','abnormal volume lag1','auction lag1 relative to median20','same-day absolute return','same-day volume relative to ADV20'],
 'inference':'Date is the inference unit. Calendar regressions use daily equal-stock outcomes, year-month and weekday effects and HAC standard errors. Factor tests use daily top-minus-bottom quintile contrasts with HAC. Benjamini-Hochberg within explicitly labelled families.',
 'robustness':['early/later periods','exclude 2020','exclude short sessions','HAC 5/20/60','continuously covered 2022-25 stocks','month-end/quarter-end overlap controls'],
 'limitations':['No passive ownership, index constituent changes, earnings dates, indicative auction prices, order imbalance or timestamped pre-close quotes.','Do not use same-day returns/volume as daily forecast inputs.','Supplied options flags identify calendar dates, not stock-specific optionability or hedger flows.']}
(OUT/'analysis_plan.json').write_text(json.dumps(PLAN,indent=2))
references=[
 ('BM2023','Bogousslavsky and Muravyev (2023), Who trades at the close? Journal of Financial Markets 66; accessible 2021 working-paper version', 'https://www.aeaweb.org/conference/2021/preliminary/paper/H9T4hef7','Auction concentration growth; month-end/expiry spikes. Mechanisms require holdings and constituent data not available here.'),
 ('NYSE2022','NYSE Research (25 Aug 2022), Liquidity momentum around rebalances','https://www.nyse.com/data-insights/closing-auction-liquidity-momentum-around-rebalances','Elevated auction activity around rebalance dates; test adjacent days using supplied quarterly-expiry proxy, not verified rebalance labels.'),
 ('NYSE2024','NYSE Research (16 Sep 2024), Daily U.S. Equity Market Statistics','https://www.nyse.com/data-insights/nyse-introduces-daily-us-equity-market-statistics-report','Quarterly expiry and major rebalances typically increase auction fraction of trading.'),
 ('NYSE2019','NYSE Research (26 Jul 2019), Fed rate decisions and quote volatility','https://www.nyse.com/data-insights/fed-rate-decisions-and-quote-volatility','Activity rises near FOMC announcements; whole-day auction concentration is an extension, not a direct replication.'),
 ('BIS1079','BIS Working Paper 1079, Volume dynamics around FOMC announcements','https://www.bis.org/publications/working-paper-1079-volume-dynamics-around-fomc-announcements','Information resolution motivates a FOMC comparison; different windows and outcomes limit comparison.'),
 ('RUSSELL2025','FTSE Russell official 2025 reconstitution schedule','https://www.lseg.com/en/media-centre/press-releases/ftse-russell/2025/ftse-russell-announces-2025-us-indexes-reconstitution-schedule','2025 event effective after June 27 close.'),
 ('RUSSELL2024','FTSE Russell official 2024 reconstitution announcement','https://www.lseg.com/en/media-centre/press-releases/ftse-russell/2024/ftse-russell-begins-36th-annual-russell-reconstitution','2024 event effective after June 28 close.'),
 ('RUSSELL2023','FTSE Russell official 2023 schedule','https://www.lseg.com/content/dam/lseg/en_us/documents/media-centre/press-releases/2023/2023_russell_recon_schedule_announcement_-_3_1_23_final_4.pdf','2023 event effective after June 23 close.')]
save(pd.DataFrame(references,columns=['id','source','url','testable_scope']),'literature')
paths=[]
for pat in ['stock_daily/auction_daily/year=*/*.parquet','stock_daily/crsp_daily/year=*/*.parquet','stock_intraday/trade_checkpoints/year=*/*.parquet']:
 paths+=sorted((ROOT/'blackrock_data').glob(pat))
paths += [ROOT/'blackrock_data'/p for p in ['events/event_calendar.parquet','events/fomc_decisions.csv','quality/auction_source_anomalies.parquet']]
manifest=[]
for p in paths:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''): h.update(b)
 manifest.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':h.hexdigest()})
save(pd.DataFrame(manifest),'source_manifest')
(OUT/'environment.json').write_text(json.dumps({p:importlib.metadata.version(p) for p in ['duckdb','numpy','pandas','scipy','statsmodels','matplotlib','nbformat']},indent=2))
A=ROOT/'blackrock_data/stock_daily/auction_daily/year=*/*.parquet'
C=ROOT/'blackrock_data/stock_daily/crsp_daily/year=*/*.parquet'
E=ROOT/'blackrock_data/events/event_calendar.parquet'
AN=ROOT/'blackrock_data/quality/auction_source_anomalies.parquet'
F=ROOT/'blackrock_data/events/fomc_decisions.csv'
log('Building strictly lagged raw-data panel')
panel=CACHE/'panel.parquet'
query=f"""
WITH b AS (
SELECT c.date::DATE date,c.permno,c.ticker,c.daily_volume,c.return_total,c.market_cap_usd,c.shares_outstanding_thousands,
 c.daily_price_volume,c.bid,c.ask,c.security_type,c.share_type,c.close,c.primary_exchange,
 a.auction_volume,a.target_found,
 coalesce(an.exclude_from_model,false) excluded_anomaly
FROM read_parquet('{C}',hive_partitioning=true) c
LEFT JOIN (SELECT date,permno,auction_volume,target_found FROM read_parquet('{A}',hive_partitioning=true)) a USING(date,permno)
LEFT JOIN read_parquet('{AN}') an USING(date)
), h AS (
SELECT *, median(auction_volume) OVER w20 med20, median(auction_volume) OVER w60 med60,
 count(auction_volume) OVER w20 n20,lag(auction_volume) OVER w lag_auction,
 avg(daily_volume) OVER w20 adv20,
 avg(daily_volume/nullif(shares_outstanding_thousands*1000.,0)) OVER w20 turnover20,
 avg(abs(return_total)*1e6/nullif(daily_price_volume,0)) OVER w20 amihud20,
 lag(CASE WHEN ask>=bid AND bid>0 THEN 2*(ask-bid)/(ask+bid) END) OVER w spread_lag,
 stddev_samp(return_total) OVER w20 vol20,
 lag(abs(return_total)) OVER w absret_lag,
 lag(market_cap_usd) OVER w cap_lag,
 lag(daily_volume) OVER w / nullif(avg(daily_volume) OVER w20,0) abnormal_lag,
 exp(sum(CASE WHEN return_total>-1 THEN ln(1+return_total) END) OVER w20)-1 momentum20
FROM b WINDOW w AS (PARTITION BY permno ORDER BY date),
 w20 AS (PARTITION BY permno ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING),
 w60 AS (PARTITION BY permno ORDER BY date ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING)
)
SELECT h.*,year(h.date) yr,ln(1+auction_volume) log_a,
 ln(1+auction_volume)-ln(1+med20) residual,
 ln(1+lag_auction)-ln(1+med20) lag_residual,
 CASE WHEN daily_volume>0 AND auction_volume BETWEEN 0 AND daily_volume THEN auction_volume/daily_volume END fraction,
 abs(return_total) absret_current,daily_volume/nullif(adv20,0) abnormal_current,
 e.is_last_trading_day_month::INT month_end,e.is_last_trading_day_quarter::INT quarter_end,
 e.monthly_options_expiry::INT monthly_expiry,e.quarterly_options_expiry::INT quarterly_expiry,
 e.is_early_close::INT early_close,e.day_of_week,
 CASE WHEN f.meeting_type='Scheduled' THEN 1 ELSE 0 END fomc,
 CASE WHEN f.announcement_date IS NOT NULL THEN 1 ELSE 0 END any_fomc
FROM h JOIN read_parquet('{E}') e USING(date)
LEFT JOIN read_csv_auto('{F}') f ON h.date=f.announcement_date::DATE
WHERE h.date BETWEEN DATE '2017-01-01' AND DATE '2025-12-31'
 AND target_found AND auction_volume>=0 AND NOT excluded_anomaly AND med20>0 AND n20>=15
"""
con.execute(f"COPY ({query}) TO '{panel}' (FORMAT PARQUET)")
con.execute(f"CREATE VIEW p AS SELECT * FROM '{panel}'")
over=sql('SELECT yr,count(*) AS row_count,count(DISTINCT date) AS n_days,count(DISTINCT permno) stocks,sum(fraction IS NULL)::INT invalid_share_rows,avg(fraction) mean_share,median(fraction) median_share FROM p GROUP BY yr ORDER BY yr')
save(over,'coverage')
checks=sql('SELECT count(*) AS row_count,count(*)-count(DISTINCT(date,permno)) duplicate_keys,min(n20) min_history,sum(excluded_anomaly::INT) excluded_anomaly_rows FROM p')
assert checks.duplicate_keys.iloc[0]==0 and checks.excluded_anomaly_rows.iloc[0]==0 and checks.min_history.iloc[0]>=15
save(checks,'integrity')
# Recompute independent history for a deterministic small security set using raw joins.
ids=sql('SELECT DISTINCT permno FROM p ORDER BY permno LIMIT 8').permno.tolist()
rawhist=sql(f"""WITH b AS (SELECT c.date::DATE date,c.permno,a.auction_volume FROM read_parquet('{C}') c
 LEFT JOIN (SELECT date,permno,auction_volume FROM read_parquet('{A}')) a USING(date,permno)
 WHERE c.permno IN ({','.join(map(str,ids))})) SELECT * FROM b ORDER BY permno,date""")
rawhist['expected']=rawhist.groupby('permno').auction_volume.transform(lambda s:s.shift().rolling(20,min_periods=1).median())
actual=sql(f"SELECT date,permno,med20 FROM p WHERE permno IN ({','.join(map(str,ids))})")
z=actual.merge(rawhist[['date','permno','expected']],on=['date','permno'],validate='one_to_one')
assert np.allclose(z.med20,z.expected,equal_nan=True)
save(pd.DataFrame([{'check':'independent pandas shift rolling median','rows':len(z),'passed':True}]),'history_verification')
log(f'Panel built: {int(over.row_count.sum()):,} stock-days')
# Full panel correlations, not a reservoir sample.
rows=[]
for period,pred in [('all','true'),('early','yr<=2021'),('later','yr>=2022')]:
 for x in ['med20','lag_auction','adv20']:
  d=sql(f'''WITH v AS (SELECT permno,log_a y,ln(1+"{x}") x,auction_volume raw_y,"{x}" raw_x FROM p WHERE {pred} AND "{x}">=0),
  w AS (SELECT *,x-avg(x) OVER(PARTITION BY permno) wx,y-avg(y) OVER(PARTITION BY permno) wy FROM v)
  SELECT count(*) n,corr(raw_x,raw_y) raw_pearson,corr(x,y) log_pearson,corr(wx,wy) within_stock_log_pearson FROM w''')
  rows.append({'period':period,'reference':x,**d.iloc[0].to_dict()})
save(pd.DataFrame(rows),'anchor_correlations')
# Daily outcomes and controls; common calendar events have days, not millions of independent observations.
daily=sql('''SELECT date,yr,count(*) n,avg(residual) residual,median(residual) median_residual,
 avg(fraction) fraction,sum(auction_volume) auction_shares,
 sum(auction_volume) FILTER(WHERE fraction IS NOT NULL)/nullif(sum(daily_volume) FILTER(WHERE fraction IS NOT NULL),0) weighted_share,
 avg(vol20) vol20,avg(absret_lag) absret_lag,
 max(month_end) month_end,max(quarter_end) quarter_end,max(monthly_expiry) monthly_expiry,
 max(quarterly_expiry) quarterly_expiry,max(fomc) fomc,max(early_close) early_close,max(day_of_week) dow
 FROM p GROUP BY date,yr ORDER BY date''')
daily['month_only']=daily.month_end-daily.quarter_end
daily['expiry_only']=daily.monthly_expiry-daily.quarterly_expiry
daily['ym']=pd.to_datetime(daily.date).dt.strftime('%Y-%m')
daily['trend']=np.arange(len(daily))/252
assert (daily[['month_only','expiry_only']].min()>=0).all()
save(daily,'daily_panel')
EVENTS=['month_only','quarter_end','expiry_only','quarterly_expiry','fomc','early_close']
def periods(d):
 return [('all',d),('early',d[d.yr<=2021]),('later',d[d.yr>=2022]),('exclude2020',d[d.yr!=2020]),('regular_sessions',d[d.early_close==0])]
def calendar_fit(d,y,lags=20):
 features=[e for e in EVENTS if d[e].nunique()>1]
 X=pd.concat([d[features].astype(float),pd.get_dummies(d[['ym','dow']].astype(str),drop_first=True,dtype=float)],axis=1)
 # Standardized lagged controls; coefficients on event dummies remain unscaled.
 for c in ['vol20','absret_lag']:
  X[c]=(d[c]-d[c].mean())/d[c].std()
 X=sm.add_constant(X).astype(float)
 assert np.linalg.matrix_rank(X.to_numpy())==X.shape[1]
 fit=sm.OLS(d[y].to_numpy(),X).fit(cov_type='HAC',cov_kwds={'maxlags':lags,'use_correction':True})
 return fit,features
log('Estimating overlap-adjusted calendar effects and HAC uncertainty')
rows=[]
for label,d in periods(daily):
 for y in ['residual','fraction']:
  for lag in ([5,20,60] if label=='all' else [20]):
   fit,features=calendar_fit(d,y,lag)
   for e in features:
    ci=fit.conf_int().loc[e]
    rows.append(dict(period=label,outcome=y,hac_lags=lag,event=e,n_days=len(d),event_days=int(d[e].sum()),coefficient=fit.params[e],se=fit.bse[e],low=ci.iloc[0],high=ci.iloc[1],p=fit.pvalues[e]))
cal=pd.DataFrame(rows);cal['q_bh']=np.nan
for _,idx in cal.groupby(['period','outcome','hac_lags']).groups.items():cal.loc[idx,'q_bh']=multipletests(cal.loc[idx,'p'],method='fdr_bh')[1]
save(cal,'calendar_adjusted')
# Raw contrasts and annual results, including explicit overlap audit.
rows=[]
for e in EVENTS:
 for yr,d in [('all',daily),*list(daily.groupby('yr'))]:
  for y in ['residual','fraction']:
   a=d.loc[d[e]==1,y];b=d.loc[d[e]==0,y]
   rows.append(dict(event=e,year=yr,outcome=y,event_days=len(a),control_days=len(b),event_mean=a.mean(),control_mean=b.mean(),raw_gap=a.mean()-b.mean()))
save(pd.DataFrame(rows),'calendar_raw_annual')
save(daily.groupby(EVENTS).size().rename('days').reset_index(),'event_overlaps')
# Factor quintiles: rank stocks on each day, form equal-stock outcomes, then give every day equal weight.
FACTORS={'cap_lag':'Size (lagged market cap)','adv20':'Trading activity (prior ADV20)','turnover20':'Prior turnover','amihud20':'Prior Amihud illiquidity','spread_lag':'Prior quoted spread','vol20':'Prior realized volatility','absret_lag':'Prior absolute return','momentum20':'Prior momentum','abnormal_lag':'Prior abnormal trading volume','lag_residual':'Previous auction vs median','absret_current':'Same-day absolute return (ex post)','abnormal_current':'Same-day abnormal volume (ex post)'}
profiles=[];contrasts=[];corrs=[]
for f,label in FACTORS.items():
 log('Factor: '+f)
 q=sql(f'''WITH ranks AS (SELECT date,yr,residual,fraction,log_a,"{f}" x,
 percent_rank() OVER(PARTITION BY date ORDER BY "{f}") r FROM p WHERE isfinite("{f}"))
 SELECT date,yr,least(5,1+floor(r*5))::INT bin,count(*) n,avg(x) x,avg(residual) residual,avg(fraction) fraction,avg(log_a) log_a
 FROM ranks GROUP BY date,yr,bin ORDER BY date,bin''')
 for period,g in [('all',q),('early',q[q.yr<=2021]),('later',q[q.yr>=2022])]:
  for y in ['residual','fraction','log_a']:
   prof=g.groupby('bin').agg(n_days=('date','size'),mean_outcome=(y,'mean'),mean_x=('x','mean')).reset_index()
   prof['factor']=f;prof['period']=period;prof['outcome']=y;profiles.append(prof)
   wide=g.pivot(index='date',columns='bin',values=y).dropna(subset=[1,5])
   diff=wide[5]-wide[1]
   fit=sm.OLS(diff.to_numpy(),np.ones((len(diff),1))).fit(cov_type='HAC',cov_kwds={'maxlags':20,'use_correction':True})
   lo,hi=fit.conf_int()[0]
   contrasts.append(dict(factor=f,label=label,period=period,outcome=y,n_days=len(diff),high_minus_low=fit.params[0],se=fit.bse[0],low=lo,high=hi,p=fit.pvalues[0]))
 # Within-stock correlation on raw factor versus residual, and rank correlation using full panel.
 cc=sql(f'''WITH v AS (SELECT permno,yr,"{f}" x,residual y,log_a l FROM p WHERE isfinite("{f}")),
 w AS (SELECT *,x-avg(x) OVER(PARTITION BY permno) wx,y-avg(y) OVER(PARTITION BY permno) wy FROM v)
 SELECT count(*) n,corr(x,y) pearson_residual,corr(wx,wy) within_stock_pearson_residual,corr(x,l) pearson_log_level FROM w''')
 corrs.append({'factor':f,**cc.iloc[0].to_dict()})
fc=pd.DataFrame(contrasts);fc['q_bh']=np.nan
for _,idx in fc.groupby(['period','outcome']).groups.items():fc.loc[idx,'q_bh']=multipletests(fc.loc[idx,'p'],method='fdr_bh')[1]
save(fc,'factor_contrasts');save(pd.concat(profiles),'factor_profiles');save(pd.DataFrame(corrs),'factor_correlations')
# Balanced survivor robustness for trends; not a preferred universe.
nd=int(daily[daily.yr>=2022].shape[0])
con.execute(f'CREATE TEMP TABLE balanced AS SELECT permno FROM p WHERE yr>=2022 GROUP BY permno HAVING count(*)={nd}')
bal=sql('SELECT date,yr,avg(fraction) fraction,avg(residual) residual FROM p JOIN balanced USING(permno) WHERE yr>=2022 GROUP BY date,yr ORDER BY date')
save(bal.groupby('yr')[['fraction','residual']].mean().reset_index(),'balanced_annual')
trend=[]
for period,d in [('all',daily),('later',daily[daily.yr>=2022]),('balanced_later',bal.assign(trend=np.arange(len(bal))/252))]:
 for y in ['fraction']:
  X=sm.add_constant(d[['trend']]);fit=sm.OLS(d[y],X).fit(cov_type='HAC',cov_kwds={'maxlags':60})
  ci=fit.conf_int().loc['trend'];trend.append(dict(period=period,annual_slope=fit.params['trend'],low=ci.iloc[0],high=ci.iloc[1],p=fit.pvalues['trend'],days=len(d)))
save(pd.DataFrame(trend),'concentration_trend')
# Event windows: bootstrap whole event episodes, rather than individual stock-days.
rng=np.random.default_rng(PLAN['seed']);evrows=[]
for event in ['quarterly_expiry','fomc']:
 idx=np.flatnonzero(daily[event].to_numpy()==1)
 for off in range(-5,6):
  ii=idx[(idx+off>=0)&(idx+off<len(daily))];target=ii+off
  # Fixed pre-event baseline [-10,-6], enough buffer, one outcome per episode.
  valid=ii>=10;ii=ii[valid];target=target[valid]
  for y in ['residual','fraction']:
   arr=daily[y].to_numpy();vals=np.array([arr[j]-np.mean(arr[i-10:i-5]) for i,j in zip(ii,target)])
   boot=np.mean(rng.choice(vals,(2000,len(vals)),replace=True),axis=1)
   evrows.append(dict(event=event,offset=off,outcome=y,episodes=len(vals),mean_change=vals.mean(),low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
save(pd.DataFrame(evrows),'event_windows')
# Russell dates only where vintage official dates checked in this study (3 annual episodes).
russell_dates=pd.to_datetime(['2023-06-23','2024-06-28','2025-06-27'])
rs=daily[pd.to_datetime(daily.date).isin(russell_dates)].copy();assert len(rs)==3
save(rs,'verified_russell_events')
# Intraday observed activity normalization; five checkpoints on 2022-25 matched keys.
T=ROOT/'blackrock_data/stock_intraday/trade_checkpoints/year=*/*.parquet'
log('Computing checkpoint activity relationships')
intr=sql(f'''WITH b AS (
 SELECT date::DATE date,permno,checkpoint,cum_volume,checkpoint_data_found,checkpoint_after_market_close,
 median(cum_volume) OVER(PARTITION BY permno,checkpoint ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) prior_med,
 count(cum_volume) OVER(PARTITION BY permno,checkpoint ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) prior_n
 FROM read_parquet('{T}') WHERE checkpoint_data_found AND NOT checkpoint_after_market_close AND cum_volume>0
 ), j AS (SELECT b.*,p.residual,p.yr,ln(cum_volume/prior_med) activity FROM b JOIN p USING(date,permno)
 WHERE p.yr>=2022 AND p.early_close=0 AND prior_med>0 AND prior_n>=15)
 SELECT checkpoint,yr,count(*) n,corr(activity,residual) residual_pearson FROM j GROUP BY checkpoint,yr ORDER BY checkpoint,yr''')
save(intr,'intraday_activity')
# FOMC date audit, options calendar inspection and coverage attrition.
save(sql(f"SELECT announcement_date,meeting_type,EXISTS(SELECT 1 FROM p WHERE date=announcement_date::DATE) AS is_matched FROM read_csv_auto('{F}') WHERE announcement_date::DATE BETWEEN DATE '2017-01-01' AND DATE '2025-12-31'"),'fomc_date_audit')
save(sql('SELECT DISTINCT date,monthly_expiry,quarterly_expiry FROM p WHERE monthly_expiry=1 OR quarterly_expiry=1 ORDER BY date'),'expiry_dates')
# Influence: delete each year for main calendar coefficients.
influence=[]
for yr in sorted(daily.yr.unique()):
 fit,features=calendar_fit(daily[daily.yr!=yr],'residual')
 for e in features:influence.append(dict(excluded_year=int(yr),event=e,coefficient=fit.params[e]))
save(pd.DataFrame(influence),'leave_year_out')
# Figures with compact labels.
plt.rcParams.update({'figure.dpi':130,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(12,4))
y=daily.groupby('yr')[['fraction','weighted_share']].mean()*100
y.plot(ax=ax[0],marker='o');ax[0].set(ylabel='Auction fraction of daily volume (%)',title='Concentration: equal-stock and volume-weighted')
z=cal[(cal.period=='all')&(cal.outcome=='residual')&(cal.hac_lags==20)].reset_index(drop=True)
ax[1].errorbar(z.coefficient,np.arange(len(z)),xerr=[z.coefficient-z.low,z.high-z.coefficient],fmt='o',capsize=3)
ax[1].set_yticks(np.arange(len(z)),z.event);ax[1].axvline(0,color='gray',ls='--');ax[1].set(xlabel='Adjusted log-residual difference; 95% HAC CI',title='Calendar effects with overlap controls')
fig.tight_layout();fig.savefig(OUT/'calendar_and_concentration.png');plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(13,6))
for a,outcome,title in zip(ax,['residual','fraction'],['Auction vs own normal (log units)','Auction concentration (fraction units)']):
 z=fc[(fc.period=='all')&(fc.outcome==outcome)].reset_index(drop=True)
 a.errorbar(z.high_minus_low,np.arange(len(z)),xerr=[z.high_minus_low-z.low,z.high-z.high_minus_low],fmt='o',capsize=2)
 a.set_yticks(np.arange(len(z)),[FACTORS[f].replace(' (ex post)','*') for f in z.factor]);a.axvline(0,color='gray',ls='--');a.set(title=title,xlabel='Top minus bottom daily quintile; 95% HAC CI')
fig.tight_layout();fig.savefig(OUT/'factor_contrasts.png');plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,7))
ev=pd.DataFrame(evrows)
for row,event in enumerate(['quarterly_expiry','fomc']):
 for col,y in enumerate(['residual','fraction']):
  z=ev[(ev.event==event)&(ev.outcome==y)];a=axes[row,col]
  a.plot(z.offset,z.mean_change,marker='o');a.fill_between(z.offset,z.low,z.high,alpha=.2)
  a.axhline(0,color='gray',ls='--');a.axvline(0,color='gray',ls=':');a.set(title=f'{event}: {y}',xlabel='Trading days from event',ylabel='Change from pre-event [-10,-6] mean')
fig.tight_layout();fig.savefig(OUT/'event_windows.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4))
for yr,g in intr.groupby('yr'):ax.plot(g.checkpoint,g.residual_pearson,marker='o',label=str(yr))
ax.legend(ncol=4);ax.set(title='Same-checkpoint activity vs auction log residual',ylabel='Pearson correlation (annual matched rows)',xlabel='Checkpoint');fig.tight_layout();fig.savefig(OUT/'intraday_activity.png');plt.close(fig)
# Decision ledger is produced from estimates; classify uncertainty explicitly.
ledger=[]
for e in EVENTS:
 z=cal[(cal.period=='all')&(cal.outcome=='residual')&(cal.hac_lags==20)&(cal.event==e)].iloc[0]
 late=cal[(cal.period=='later')&(cal.outcome=='residual')&(cal.event==e)].iloc[0]
 status='positive association' if z.low>0 else ('negative association' if z.high<0 else 'inconclusive at 95%')
 ledger.append(dict(test=e,status=status,estimate=z.coefficient,low=z.low,high=z.high,q_bh=z.q_bh,later_estimate=late.coefficient,same_sign_later=np.sign(z.coefficient)==np.sign(late.coefficient)))
save(pd.DataFrame(ledger),'findings_ledger')
(OUT/'verification.json').write_text(json.dumps({'duplicate_keys':0,'strict_history_check_rows':len(z) if False else len(actual),'source_files':len(paths),'panel_rows':int(over.row_count.sum()),'balanced_stocks':int(con.sql('SELECT count(*) FROM balanced').fetchone()[0]),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'completed':True},indent=2))
log('Completed empirical study')
