from pathlib import Path
import sys,os,json
import numpy as np,pandas as pd,duckdb
ROOT=Path.cwd();OUT=ROOT/'final presentation/pptx/research';panel=OUT/'enriched_daily_panel.parquet'
if not panel.exists():
 n=json.load(open(ROOT/'notebooks/05_feature_engineering_enriched_daily_panel.ipynb'))
 ns={'Path':Path,'pd':pd,'np':np,'duckdb':duckdb,'display':lambda x:None,'PROJECT_ROOT':ROOT,'DATA':ROOT/'blackrock_data','OUT':OUT,'PANEL_PATH':panel}
 for name,rel in {'AUCTION':'stock_daily/auction_daily/year=*/auction_daily_*.parquet','CRSP':'stock_daily/crsp_daily/year=*/crsp_daily_*.parquet','MARKET':'market/market_daily.parquet','SECTOR':'sector/sector_daily.parquet','EVENTS':'events/event_calendar.parquet','INDUSTRY':'reference/industry_history.parquet','ANOMALIES':'quality/auction_source_anomalies.parquet'}.items():ns[name]=str(ROOT/'blackrock_data'/rel)
 ns['con']=duckdb.connect();ns['con'].execute("set threads=4");ns['con'].execute("set memory_limit='3GB'");ns['sql']=lambda q:ns['con'].execute(q).df()
 exec(''.join(n['cells'][3]['source']),ns);exec(''.join(n['cells'][5]['source']),ns)
os.environ['AUCTION_DAILY_PANEL']=str(panel);sys.path.insert(0,str(ROOT/'notebooks'))
from auction_volume import challenger_utils as cu
import lightgbm as lgb
from auction_volume.modeling_utils import fit_preprocessor,apply_preprocessor,forecast_metrics
reg=duckdb.sql("select date,regime_activity,regime_realized_vol,regime_auction_share_dev,regime_drawdown from read_parquet('outputs/experiments/29_regimes_neural_master_audit/hmm_features_2022.parquet')").df()
features=list(reg.columns[1:]);plan=json.load(open('outputs/experiments/28_daily_booster_comparison/experiment_plan.json'));metrics=[]
for yr in [2022,2023,2024,2025]:
 print('YEAR',yr,flush=True)
 frames=[cu.load_period(yr-6,yr-1,750000,cu.SEED+yr),cu.load_period(yr-1,yr,150000,cu.SEED+100+yr),cu.load_period(yr-5,yr,1000000,cu.SEED+200+yr),cu.load_period(yr,yr+1)]
 frames=[f.merge(reg,on='date',how='left',validate='many_to_one') for f in frames]
 tune,valid,refit,test=frames;config=next(x for x in plan['lightgbm_historical_choices'] if x['test_year']==yr);params=json.loads(config['config'])
 for name,extra in [('champion_control',[]),('champion_plus_regime',features)]:
  cont=cu.CONTINUOUS+extra
  xt,pt=fit_preprocessor(tune,cont,cu.BOOLEAN,cu.CATEGORICAL);xv=apply_preprocessor(valid,pt,cont,cu.BOOLEAN,cu.CATEGORICAL);mask=cu.feature_mask(pt,cu.RATIO_SET+extra)
  yt,vbase=cu.residual_target_and_base(tune,valid);yv=valid.log1p_auction_volume.to_numpy()-vbase
  model=lgb.LGBMRegressor(**params,n_estimators=3000,n_jobs=6,random_state=cu.SEED+yr,deterministic=True,force_col_wise=True,verbosity=-1)
  model.fit(xt[:,mask],yt,eval_set=[(xv[:,mask],yv)],callbacks=[lgb.early_stopping(100,verbose=False)])
  it=model.best_iteration_;del xt,xv,model
  xr,pr=fit_preprocessor(refit,cont,cu.BOOLEAN,cu.CATEGORICAL);xs=apply_preprocessor(test,pr,cont,cu.BOOLEAN,cu.CATEGORICAL);mask=cu.feature_mask(pr,cu.RATIO_SET+extra);y,base=cu.residual_target_and_base(refit,test)
  model=lgb.LGBMRegressor(**params,n_estimators=it,n_jobs=6,random_state=cu.SEED+yr,deterministic=True,force_col_wise=True,verbosity=-1).fit(xr[:,mask],y)
  predlog=cu.final_log_prediction(model.predict(xs[:,mask]),base,refit.log1p_auction_volume.to_numpy());pred=np.maximum(0,np.expm1(predlog));m=forecast_metrics(test.auction_volume.to_numpy(),pred);metrics.append({'year':yr,'model':name,'trees':it,**m});print(metrics[-1],flush=True)
  model.booster_.save_model(str(OUT/f'{name}_{yr}.txt'))
  pd.DataFrame({'date':test.date,'permno':test.permno,'actual':test.auction_volume,'prediction':pred}).to_csv(OUT/f'{name}_{yr}_predictions.csv',index=False)
  del xr,xs,model
 pd.DataFrame(metrics).to_csv(OUT/'regime_metrics.csv',index=False)
print('COMPLETE',flush=True)
