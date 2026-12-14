"""Exploratory conditional robustness following the main descriptive study.
Uses all available rows for a deterministic hash sample of at most 400 stocks.
Stock and date fixed effects; two-way stock/date clustered covariance.
"""
from pathlib import Path
import json
import duckdb,numpy as np,pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'master_research/empirical_evidence'
P=ROOT/'outputs/experiments/34_auction_empirical_research/panel.parquet'
c=duckdb.connect();c.execute('SET threads=4')
ids=c.sql(f'SELECT permno FROM "{P}" GROUP BY permno ORDER BY hash(permno,20261130) LIMIT 400').df()
ids.to_csv(OUT/'conditional_sample_stocks.csv',index=False)
cols=['cap_lag','adv20','turnover20','amihud20','spread_lag','vol20','absret_lag','momentum20','abnormal_lag','lag_residual','absret_current','abnormal_current']
d=c.sql(f"SELECT date,permno,yr,residual,fraction,{','.join(cols)} FROM '{P}' WHERE permno IN ({','.join(map(str,ids.permno))}) ORDER BY date,permno").df()
# Winsorization belongs only to the explanatory design; outcomes are not clipped.
prior=cols[:10];results=[];diagnostics=[]
def demean(a,g):
 n=np.bincount(g);s=np.zeros((len(n),a.shape[1]));np.add.at(s,g,a)
 return a-s[g]/n[g,None]
def meat(scores,g):
 s=np.zeros((g.max()+1,scores.shape[1]));np.add.at(s,g,scores)
 return s.T@s
for outcome in ['residual','fraction']:
 for model,features in [('prior_only',prior),('ex_post_activity',cols)]:
  f=d[['date','permno',outcome,*features]].replace([np.inf,-np.inf],np.nan).dropna().copy()
  x=f[features].copy()
  for name in features:
   if name not in ['momentum20','lag_residual']: x[name]=np.log1p(x[name].clip(lower=0))
  x=x.clip(x.quantile(.01),x.quantile(.99),axis=1)
  x=(x-x.mean())/x.std()
  g1=pd.factorize(f.permno)[0];g2=pd.factorize(f.date)[0]
  a=np.column_stack([f[outcome],x]).astype(float)
  change=np.inf
  for it in range(100):
   old=a.copy();a=demean(demean(a,g1),g2);change=np.max(abs(a-old))
   if change<1e-9: break
  assert change<1e-8,change
  y=a[:,0];X=a[:,1:];n,k=X.shape
  assert np.linalg.matrix_rank(X)==k
  inv=np.linalg.inv(X.T@X);beta=inv@X.T@y;err=y-X@beta;scores=X*err[:,None]
  G1=g1.max()+1;G2=g2.max()+1
  # Approximate absorbed-effect residual degrees of freedom; sample graph is assumed connected.
  df=n-k-G1-G2+1;assert df>0
  m1=meat(scores,g1)*(G1/(G1-1))*((n-1)/df)
  m2=meat(scores,g2)*(G2/(G2-1))*((n-1)/df)
  m12=(scores.T@scores)*(n/df)
  cov=inv@(m1+m2-m12)@inv
  assert np.all(np.diag(cov)>0)
  se=np.sqrt(np.diag(cov));crit=t.ppf(.975,min(G1,G2)-1)
  for i,name in enumerate(features):results.append(dict(outcome=outcome,model=model,factor=name,coefficient=beta[i],se=se[i],low=beta[i]-crit*se[i],high=beta[i]+crit*se[i],p=2*t.sf(abs(beta[i]/se[i]),min(G1,G2)-1),n_rows=n,n_stocks=G1,n_dates=G2))
  diagnostics.append(dict(outcome=outcome,model=model,complete_rows=n,available_rows=len(d),iterations=it+1,max_change=change,within_r2=1-err@err/(y@y)))
  print(model,outcome,n,'rows; converged',it+1,flush=True)
r=pd.DataFrame(results);r['q_bh']=np.nan
for _,idx in r.groupby(['outcome','model']).groups.items():r.loc[idx,'q_bh']=multipletests(r.loc[idx,'p'],method='fdr_bh')[1]
r.to_csv(OUT/'conditional_associations.csv',index=False)
pd.DataFrame(diagnostics).to_csv(OUT/'conditional_diagnostics.csv',index=False)
# Coverage and phenotype audits for interpretation, not extra significance tests.
for col in ['primary_exchange','security_type','share_type']:
 c.sql(f'SELECT {col},count(*) n,count(DISTINCT permno) stocks FROM "{P}" GROUP BY 1 ORDER BY n DESC').df().to_csv(OUT/f'universe_{col}.csv',index=False)
print('Conditional robustness complete',flush=True)
