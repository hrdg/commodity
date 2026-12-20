"""Recover the 20 final M5 models on common stable FIX0 feature lists."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import importlib.util,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.impute import SimpleImputer
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT.parent;OUT=ROOT/"results";OUT.mkdir(exist_ok=True);R17=RUNS/"asphalt_xgb_r1_r7_v1"
sp=importlib.util.spec_from_file_location("r17_for_v",R17/"code/run.py");rr=importlib.util.module_from_spec(sp);sys.modules[sp.name]=rr;sp.loader.exec_module(rr)
HS=rr.p.HS;END=rr.p.END;SEEDS=list(range(20261217,20261237))
x=pd.read_csv(R17/"results/input_fix0.csv.gz",parse_dates=["signal_date"]).set_index("signal_date").sort_index()
labs=pd.read_csv(rr.phase.prev.LABELS,parse_dates=["signal_date","label_end"]);lab={h:labs[labs.h.eq(h)].set_index("signal_date").sort_index() for h in HS}
selall=pd.read_csv(R17/"results/stable_selection.csv");selall=selall[selall.family.eq("FIX0")]
feature_order={c:i for i,c in enumerate(x.columns)}
rows=[];folds=[];choices=[]
for h in HS:
 for yr in range(2022,2027):
  ss=selall[(selall.h==h)&(selall.year==yr)].copy();ss["orig"]=ss.feature.map(feature_order)
  cols=ss.feature.to_numpy()[np.lexsort((ss.orig.to_numpy(),-ss.mean_gain.to_numpy(),ss.mean_rank.to_numpy()))[:20]].tolist();assert len(cols)==20
  cut=pd.Timestamp(yr,1,1);low=cut-pd.DateOffset(months=18);frame=lab[h];mask=(frame.index>=low)&(frame.index<cut)&frame.label_end.lt(cut)&frame.net.notna();tr=frame.loc[mask];test=x.index[(x.index.year==yr)&(x.index<=END)];assert len(tr)>=100 and tr.label_end.max()<cut
  imp=SimpleImputer(strategy="median",keep_empty_features=True);a=imp.fit_transform(x.loc[tr.index,cols]);b=imp.transform(x.loc[test,cols])
  choices.extend(dict(h=h,year=yr,feature=c,column_order=i) for i,c in enumerate(cols))
  for j,seed in enumerate(SEEDS):
   v=rr.make_xgb(seed,.9,.9).fit(a,tr.net.to_numpy(float)).predict(b).astype(float);assert np.isfinite(v).all()
   rows.extend(dict(arm="M5_INDIV",seed=j,h=h,year=yr,signal_date=d,prediction=float(x)) for d,x in zip(test,v))
  folds.append(dict(arm="M5_INDIV",h=h,year=yr,train_n=len(tr),first=tr.index.min(),last=tr.index.max(),cutoff=cut,max_label_end=tr.label_end.max(),test_n=len(test)))
raw=pd.DataFrame(rows);raw.to_csv(OUT/"m5_individual_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0});pd.DataFrame(folds).to_csv(OUT/"m5_folds.csv",index=False);pd.DataFrame(choices).to_csv(OUT/"m5_selected.csv",index=False)
avg=raw.groupby(["h","signal_date"],as_index=False).prediction.mean();prior=pd.read_csv(R17/"results/predictions.csv.gz",parse_dates=["signal_date"]);old=prior[prior.arm.eq("R4_FIX0")].set_index(["h","signal_date"]).prediction.sort_index();new=avg.set_index(["h","signal_date"]).prediction.sort_index();err=(new-old).abs().max();print("recovered R4_FIX0 max error",err,len(raw));assert err<1e-10
