"""Matched daily/intraday metrics and circular date-block resampling."""

import numpy as np

COLS=['n','actual','sse_daily','sse_update','ae_daily','ae_update','pred_daily','pred_update']

METRICS=['rmse_log','wape','signed_bias','absolute_annual_bias']

def statistics(t):
 """Totals (...,8) -> (...,2 models,4 metrics); take annual stats before averaging."""
 n,a,sd,su,ed,eu,pd_,pu=np.moveaxis(np.asarray(t,dtype=float),-1,0)
 with np.errstate(divide='ignore',invalid='ignore'):
  bd=pd_/a-1;bu=pu/a-1
  daily=np.stack([np.sqrt(sd/n),ed/a,bd,np.abs(bd)],axis=-1)
  update=np.stack([np.sqrt(su/n),eu/a,bu,np.abs(bu)],axis=-1)
 return np.stack([daily,update],axis=-2)

def circular_weights(n,block,reps,seed):
 rng=np.random.default_rng(seed);starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
 ix=((starts[...,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
 w=np.zeros((reps,n),dtype=float);np.add.at(w,(np.arange(reps)[:,None],ix),1)
 return w
