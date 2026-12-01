"""Measurement and common-sample audits for the empirical notebook."""
from pathlib import Path
import duckdb,pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'master_research/empirical_evidence';B=ROOT/'blackrock_data'
c=duckdb.connect();c.execute('SET threads=4');c.execute("SET memory_limit='2GB'")
P=ROOT/'outputs/experiments/34_auction_empirical_research/panel.parquet'
T=B/'stock_intraday/trade_checkpoints/year=*/*.parquet'
q=f'''WITH b AS (
 SELECT date::DATE date,permno,checkpoint,cum_volume,
 median(cum_volume) OVER(PARTITION BY permno,checkpoint ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) prior_med,
 count(*) OVER(PARTITION BY permno,checkpoint ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) n20
 FROM read_parquet('{T}') WHERE checkpoint_data_found AND NOT checkpoint_after_market_close AND cum_volume>0
), j AS (SELECT b.*,p.residual,p.yr,ln(cum_volume/prior_med) activity FROM b JOIN '{P}' p USING(date,permno)
 WHERE p.yr>=2022 AND p.early_close=0 AND prior_med>0 AND b.n20>=15),
 common AS (SELECT date,permno FROM j GROUP BY date,permno HAVING count(DISTINCT checkpoint)=5)
 SELECT checkpoint,yr,count(*) n,corr(activity,residual) residual_pearson FROM j JOIN common USING(date,permno)
 GROUP BY checkpoint,yr ORDER BY checkpoint,yr'''
d=c.sql(q).df();assert d.groupby('yr').n.nunique().eq(1).all();d.to_csv(O/'intraday_common_sample.csv',index=False)
# Every options flag is a supplied calendar proxy. Count months with no flagged trading date.
e=pd.read_csv(O/'expiry_dates.csv',parse_dates=['date']);e['ym']=e.date.dt.to_period('M')
months=pd.period_range('2017-01','2025-12',freq='M')
a=pd.DataFrame({'month':months.astype(str),'monthly_flag_days':[int((e.ym==m).sum()) for m in months]})
a.to_csv(O/'expiry_month_audit.csv',index=False)
# Sequential filters: distinguish data coverage from exclusion of thin histories.
A=B/'stock_daily/auction_daily/year=*/*.parquet'
AN=B/'quality/auction_source_anomalies.parquet'
z=c.sql(f'''SELECT year(date) yr,count(*) raw_rows,sum(target_found::INT) observed_auctions,
 sum((target_found AND auction_volume>=0 AND NOT coalesce(exclude_from_model,false))::INT) nonanomalous_nonnegative
 FROM read_parquet('{A}') a LEFT JOIN read_parquet('{AN}') an USING(date)
 WHERE year(date)>=2017 GROUP BY 1 ORDER BY 1''').df()
z=z.merge(pd.read_csv(O/'coverage.csv')[['yr','row_count','invalid_share_rows']],on='yr',validate='one_to_one')
z['history_join_attrition']=z.nonanomalous_nonnegative-z.row_count;z.to_csv(O/'sample_attrition.csv',index=False)
print('Common sample, calendar flag and attrition audits complete')
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/auction-empirical-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4))
for yr,g in d.groupby('yr'):ax.plot(g.checkpoint,g.residual_pearson,marker='o',label=str(yr))
ax.legend(ncol=4);ax.set(title='Intraday activity: identical stock-days at all five checkpoints',ylabel='Pearson correlation with auction residual',xlabel='Checkpoint')
fig.tight_layout();fig.savefig(O/'intraday_common_sample.png',dpi=130);plt.close(fig)
# A visible FOMC +2 spike can overlap Friday expiry: explicitly audit the competing calendar.
v=pd.read_csv(O/'daily_panel.csv',parse_dates=['date']);busy=(v.month_end|v.monthly_expiry|v.early_close).astype(bool).to_numpy()
events=np.flatnonzero(v.fomc.to_numpy()==1);rng=np.random.default_rng(20261130);records=[]
for off in range(-5,6):
 pairs=[(i,i+off) for i in events if i>=10 and 0<=i+off<len(v)]
 for y in ['residual','fraction']:
  a=v[y].to_numpy();vals=[]
  for i,j in pairs:
   baseline=np.arange(i-10,i-5);baseline=baseline[~busy[baseline]]
   if not busy[j] and len(baseline)>=3: vals.append(a[j]-a[baseline].mean())
  vals=np.array(vals);boot=rng.choice(vals,(2000,len(vals)),replace=True).mean(axis=1)
  records.append(dict(offset=off,outcome=y,total_episodes=len(pairs),busy_target_days=sum(busy[j] for _,j in pairs),retained_episodes=len(vals),mean_change=vals.mean(),low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
w=pd.DataFrame(records);w.to_csv(O/'fomc_calendar_overlap_windows.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(11,4))
orig=pd.read_csv(O/'event_windows.csv')
for ax,y in zip(axes,['residual','fraction']):
 z=w[w.outcome==y];raw=orig[(orig.event=='fomc')&(orig.outcome==y)]
 ax.plot(raw.offset,raw.mean_change,marker='o',label='All target dates')
 ax.plot(z.offset,z.mean_change,marker='o',label='Exclude busy target/baseline dates');ax.fill_between(z.offset,z.low,z.high,alpha=.15)
 ax.axhline(0,color='gray',ls='--');ax.set(title=y,xlabel='Trading days from scheduled FOMC',ylabel='Change from pre-event baseline');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(O/'fomc_overlap_robustness.png',dpi=130);plt.close(fig)
print(w[w.offset==2].to_string(index=False))
