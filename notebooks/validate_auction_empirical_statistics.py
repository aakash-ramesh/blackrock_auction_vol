from pathlib import Path
import ast,numpy as np,pandas as pd,statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
R=Path(__file__).resolve().parents[1];source=R/'notebooks/research_auction_partial_associations.py'
ns={'np':np}
for node in ast.parse(source.read_text()).body:
 if isinstance(node,ast.FunctionDef):exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
rng=np.random.default_rng(420);g1,g2=np.meshgrid(np.arange(30),np.arange(45),indexing='ij');g1=g1.ravel();g2=g2.ravel();keep=rng.random(len(g1))>.15;g1=g1[keep];g2=g2[keep]
X=rng.normal(size=(len(g1),3));y=X@np.array([.2,-.3,.4])+rng.normal(size=30)[g1]+rng.normal(size=45)[g2]+rng.normal(size=len(g1))
a=np.column_stack([y,X])
for _ in range(100):
 old=a.copy();a=ns['demean'](ns['demean'](a,g1),g2)
 if np.max(abs(a-old))<1e-12:break
w=a[:,1:];v=a[:,0];inv=np.linalg.inv(w.T@w);b=inv@w.T@v;u=v-w@b;s=w*u[:,None];n,k=w.shape;df=n-k-30-45+1
cov=inv@(ns['meat'](s,g1)*30/29*(n-1)/df+ns['meat'](s,g2)*45/44*(n-1)/df-s.T@s*n/df)@inv
D=pd.get_dummies(pd.DataFrame({'stock':g1.astype(str),'date':g2.astype(str)}),drop_first=True,dtype=float).to_numpy();full=np.column_stack([X,np.ones(n),D]);fit=sm.OLS(y,full).fit();ref=cov_cluster_2groups(fit,g1,g2)[0][:3,:3]
r=pd.DataFrame([{'check':'Absorbed coefficients vs explicit dummy OLS','max_absolute_difference':np.max(abs(b-fit.params[:3])),'passed':np.allclose(b,fit.params[:3],atol=1e-9)}, {'check':'Two-way covariance vs statsmodels explicit dummy covariance','max_absolute_difference':np.max(abs(cov-ref)),'passed':np.allclose(cov,ref,atol=1e-9)}]);assert r.passed.all();r.to_csv(R/'master_research/empirical_evidence/statistical_validation.csv',index=False);print(r.to_string(index=False))
