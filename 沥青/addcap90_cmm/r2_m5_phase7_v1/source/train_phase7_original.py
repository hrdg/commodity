"""W1-W4: training-cutoff phases, quarterly rolling refit, and double uncertainty."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import sys,json,importlib.util,warnings
from pathlib import Path
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
warnings.filterwarnings("ignore",category=FutureWarning)
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT.parent;OUT=ROOT/"results";OUT.mkdir(exist_ok=True);R17=RUNS/"asphalt_xgb_r1_r7_v1"
sp=importlib.util.spec_from_file_location("r17_w",R17/"code/run.py");rr=importlib.util.module_from_spec(sp);sys.modules[sp.name]=rr;sp.loader.exec_module(rr)
phase=rr.phase;HS=rr.p.HS;END=rr.p.END;KS=[-20,-10,-5,0,5,10,20];SEEDS=list(range(20261217,20261222))
_,_style,_rb,_=phase.prev.setup();dates,_daily,_bars,_votes,*_=phase.prev.load_inputs(_style,_rb)
x=pd.read_csv(R17/"results/input_fix4.csv.gz",parse_dates=["signal_date"],index_col=0).sort_index()
laball=pd.read_csv(phase.prev.LABELS,parse_dates=["signal_date","label_end"]);lab={h:laball[laball.h.eq(h)].set_index("signal_date").sort_index() for h in HS}
params=rr.make_xgb(20261217,.9,.9).get_params()
def model(seed,det=False):
 kw=params.copy();kw.update(random_state=seed,n_jobs=1)
 if det:kw.update(subsample=1.,colsample_bytree=1.)
 return XGBRegressor(**kw)
def one(job):
 kind,k,yr,h,z,test=job;y=z.net.to_numpy(float);imp=SimpleImputer(strategy="median",keep_empty_features=True);a=imp.fit_transform(x.loc[z.index]);b=imp.transform(x.loc[test])
 def fitpred(seed,det):
  g=model(seed,det).fit(a,y).get_booster().get_score(importance_type="gain");v=np.array([g.get("f"+str(i),0.) for i in range(a.shape[1])]);ids=np.argsort(-v,kind="stable")[:20];return model(seed,det).fit(a[:,ids],y).predict(b[:,ids]).astype(float)
 if kind=="phase":return kind,k,h,test,fitpred(SEEDS[0],True),np.array([fitpred(s,False) for s in SEEDS])
 return kind,k,h,test,fitpred(SEEDS[0],True),None
jobs=[]
for k in KS:
 for yr in range(2022,2027):
  cut,low,test=phase.prev.fold_bounds(yr,dates,family="end",k=k);test=test[test<=END]
  for h in HS:
   z=lab[h].loc[(lab[h].index>=low)&(lab[h].index<cut)&(lab[h].label_end<cut)&lab[h].net.notna()];assert len(z)>=100 and z.label_end.max()<cut<=test.min();jobs.append(("phase",k,yr,h,z,test))
# Calendar-quarter first BU session; 18 calendar months training, mature labels only.
cuts=[]
for yr in range(2022,2027):
 for mo in (1,4,7,10):
  d=dates[dates>=pd.Timestamp(yr,mo,1)][0];cuts.append(pd.Timestamp(d))
for i,cut in enumerate(cuts):
 low=cut-pd.DateOffset(months=18);nxt=cuts[i+1] if i+1<len(cuts) else END+pd.Timedelta(days=1);test=dates[(dates>=cut)&(dates<nxt)&(dates<=END)]
 for h in HS:
  z=lab[h].loc[(lab[h].index>=low)&(lab[h].index<cut)&lab[h].label_end.lt(cut)&lab[h].net.notna()];assert len(z)>=100 and z.label_end.max()<cut<=test.min();jobs.append(("quarter",str(cut.date()),0,h,z,test))
print("jobs",len(jobs),flush=True)
res=Parallel(n_jobs=7,verbose=2,max_nbytes=None)(delayed(one)(j) for j in jobs)
def long_from(rows,arm):
 return pd.DataFrame([dict(arm=arm,h=h,signal_date=d,prediction=float(v)) for _,_,h,test,v,_ in rows for d,v in zip(test,v)])
outs=[]
for k in KS:
 rows=[r for r in res if r[0]=="phase" and r[1]==k];outs.append(long_from(rows,f"K{k}"))
rr0=[r for r in res if r[0]=="phase" and r[1]==0];assert len(rr0)==20
rows=[r for r in res if r[0]=="quarter"];outs.append(long_from(rows,"W2_QUARTER"))
raw=pd.concat(outs,ignore_index=True);raw.to_csv(OUT/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
# Save the 35 phase x seed forecasts in compact long format.
ps=[]
for _,k,h,test,v,multi in [r for r in res if r[0]=="phase"]:
 for s,val in zip(SEEDS,multi):ps.extend(dict(k=k,seed=s,h=h,signal_date=d,prediction=float(z)) for d,z in zip(test,val))
pd.DataFrame(ps).to_csv(OUT/"w4_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
print(raw.groupby("arm").prediction.agg(["count","mean","std"]).to_string())
