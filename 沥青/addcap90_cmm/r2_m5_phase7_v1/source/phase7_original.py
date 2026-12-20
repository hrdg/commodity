import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import sys,importlib.util,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT.parent;OUT=ROOT/"results";R17=RUNS/"asphalt_xgb_r1_r7_v1"
sp=importlib.util.spec_from_file_location("r17_wr",R17/"code/run.py");rr=importlib.util.module_from_spec(sp);sys.modules[sp.name]=rr;sp.loader.exec_module(rr)
s=rr.s;phase=rr.phase;HS=rr.p.HS;END=rr.p.END;KS=[-20,-10,-5,0,5,10,20]
model,style,rb,_=phase.prev.setup();dates,daily_raw,bars,votes,*_=phase.prev.load_inputs(style,rb);T=s.load_module(s.T1_CODE,"w_replay_t");route,budget,_=s.load_parent_artifacts(rb,dates,daily_raw,bars,votes)
raw=pd.read_csv(OUT/"predictions.csv.gz",parse_dates=["signal_date"]);pan=lambda d,a:d[d.arm.eq(a)].pivot(index="signal_date",columns="h",values="prediction").sort_index()
ks=[pan(raw,f"K{k}") for k in KS];idx=ks[0].index
for z in ks[1:]:idx=idx.intersection(z.index)
assert len(idx)>1000
Kmean=sum(z.reindex(idx) for z in ks)/7
st=pd.read_csv(OUT/"w4_predictions.csv.gz",parse_dates=["signal_date"]);parts=[]
for k in KS:
 for s0 in range(20261217,20261222):
  z=st[(st.k==k)&(st.seed==s0)].pivot(index="signal_date",columns="h",values="prediction").reindex(idx);parts.append(z[list(HS)].to_numpy(float))
arr=np.stack(parts,axis=0);mu=arr.mean(0);sig=arr.std(0,ddof=1);W4=pd.DataFrame(mu,index=idx,columns=HS);C4=pd.Series((abs(mu)/(abs(mu)+sig+1e-8)).mean(1),index=idx)
am=np.stack([z.reindex(idx)[list(HS)].to_numpy() for z in ks]);C3=pd.Series((abs(am.mean(0))/(abs(am.mean(0))+am.std(0,ddof=1)+1e-8)).mean(1),index=idx)
W2=pan(raw,"W2_QUARTER");BASE=ks[3]
def target(px,start,pw,sd,risk):
 x=px.loc[start[:4]:];h=x.shift().rolling(252,min_periods=63);score=((x-h.mean())/h.std(ddof=0).replace(0,np.nan)).mean(1,skipna=False);d=np.sign(score).where(score.abs()>.45).ffill().fillna(0).reindex(sd).fillna(0)*(risk>0);sh=d*risk;led=rb.ledger(pw,sh.to_frame("BASE"),"base").set_index("date");rv=led.ret.rolling(20).std()*np.sqrt(252);high=T.causal_high(rv,.8).astype(float).reindex(sd).fillna(0);return sh*(1-.5*high)
all_d=[]
for w,start in [("early_202206","2022-06-01"),("legacy_202304","2023-04-17")]:
 pw=route.loc[start:END];sd=T.sd_for(dates,pw);risk=budget.reindex(sd);bt=target(BASE,start,pw,sd,risk);w1=target(Kmean,start,pw,sd,risk);tg=pd.DataFrame({"K0_annual":bt,"W1_cutoffs7":w1,"W2_quarterly":target(W2,start,pw,sd,risk),"W3_cutoff_U1":w1*C3.reindex(sd),"W4_cutoff_seed35":target(W4,start,pw,sd,risk)*C4.reindex(sd)},index=sd);assert tg.notna().all().all() and tg.abs().le(1+1e-12).all().all();tg.to_csv(OUT/f"w_targets_{w}.csv.gz",compression={"method":"gzip","mtime":0})
 for sc in ("base","double","delay"):
  d=rb.ledger(pw,tg,sc);d["window"]=w;d["scenario"]=sc;all_d.append(d)
d=pd.concat(all_d);d.to_csv(OUT/"daily.csv.gz",index=False,compression={"method":"gzip","mtime":0});pre=d.groupby(["window","scenario","strategy"]).equity.shift().fillna(rb.INITIAL);res=float((d.equity-pre-d.overnight-d.intraday+d.fee).abs().max());assert res<1e-6
rows=[]
for (w,sc,a),g in d.groupby(["window","scenario","strategy"]):rows.append(dict(window=w,scenario=sc,arm=a,**s.perf_group(g.sort_values("date"))))
pd.DataFrame(rows).to_csv(OUT/"metrics.csv",index=False);pd.DataFrame({"C_cutoff":C3,"C_seed_cutoff":C4}).to_csv(OUT/"confidence.csv")
print(pd.DataFrame(rows).round(4).to_string(index=False))
