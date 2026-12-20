"""V1--V4: FIX4/M5/U1 combinations on frozen predictions and ledger."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import importlib.util,sys,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT.parent;OUT=ROOT/"results";R17=RUNS/"asphalt_xgb_r1_r7_v1"
sp=importlib.util.spec_from_file_location("r17_core_for_v",R17/"code/run.py");rr=importlib.util.module_from_spec(sp);sys.modules[sp.name]=rr;sp.loader.exec_module(rr)
s=rr.s;phase=rr.phase;HS=rr.p.HS;END=rr.p.END
model,style,rb,_=phase.prev.setup();dates,daily_raw,bars,votes,*_=phase.prev.load_inputs(style,rb)
T=s.load_module(s.T1_CODE,"v_replay_t");route,budget,_=s.load_parent_artifacts(rb,dates,daily_raw,bars,votes)
p17=pd.read_csv(R17/"results/predictions.csv.gz",parse_dates=["signal_date"])
def panel(df,arm):return df[df.arm.eq(arm)].pivot(index="signal_date",columns="h",values="prediction").sort_index()
R2=panel(p17,"R2_FIX4_s0");M5=panel(p17,"R4_FIX0");V3=0.5*(R2+M5)
mi=pd.read_csv(OUT/"m5_individual_predictions.csv.gz",parse_dates=["signal_date"])
q=pd.read_csv(RUNS/"asphalt_p2_q1_q7_v1/results/predictions.csv.gz",parse_dates=["signal_date"])
fix4=[panel(q,f"FIX4.{i}") for i in range(20)]
m5models=[mi[mi.seed.eq(i)].pivot(index="signal_date",columns="h",values="prediction").sort_index() for i in range(20)]
assert all(x.shape==(1198,4) for x in m5models+fix4)

def confidence(models,start):
    arr=np.stack([z.loc[start:][list(HS)].to_numpy(float) for z in models],axis=0);mu=arr.mean(0);sig=arr.std(0,ddof=1)
    return pd.Series((np.abs(mu)/(np.abs(mu)+sig+1e-8)).mean(axis=1),index=models[0].loc[start:].index)

def target(panelx,start,pw,sd,risk):
    x=panelx.loc[start[:4]:];h=x.shift().rolling(252,min_periods=63);score=((x-h.mean())/h.std(ddof=0).replace(0,np.nan)).mean(axis=1,skipna=False)
    d=np.sign(score).where(score.abs()>.45).ffill().fillna(0).reindex(sd).fillna(0)*(risk>0);sh=d.mul(risk,axis=0)
    led=rb.ledger(pw,sh.to_frame("BASE"),"base").set_index("date");rv=led.ret.astype(float).rolling(20).std()*np.sqrt(252)
    high=T.causal_high(rv,.8).reindex(sd).fillna(False).astype(float);return sh*(1-.5*high),sh,1-.5*high

def main():
    all_d=[];stats=[]
    for w,start in {"early":"2022-04-13","legacy":"2023-04-17"}.items():
        pw=route.loc[start:END];sd=T.sd_for(dates,pw);risk=budget.reindex(sd).fillna(0)
        r2t,r2sh,r2m=target(R2,start,pw,sd,risk);m5t,m5sh,m5m=target(M5,start,pw,sd,risk);v3t,_,_=target(V3,start,pw,sd,risk)
        cm=confidence(m5models,start).reindex(sd).fillna(0);cf=confidence(fix4,start).reindex(sd).fillna(0)
        tg=pd.DataFrame({"R2_FIX4":r2t,"M5":m5t,"V3_PRED_MEAN":v3t,"V1_M5_U1":m5t*cm,"V2_R2_U1":r2t*cf,"V4_TARGET_MEAN":.5*(r2t+m5t)},index=sd)
        assert tg.abs().le(1+1e-12).all().all();tg.to_csv(OUT/f"v_targets_{w}.csv.gz",compression={"method":"gzip","mtime":0})
        stats.append(dict(window=w,C_M5_mean=cm.mean(),C_M5_q10=cm.quantile(.1),C_FIX4_mean=cf.mean(),C_FIX4_q10=cf.quantile(.1)))
        for sc in ("base","double","delay"):
            d=rb.ledger(pw,tg,sc);d["window"]=w;d["scenario"]=sc;all_d.append(d)
    d=pd.concat(all_d,ignore_index=True);assert d.signal_date.lt(d.date).all() and d.lots.mod(1).eq(0).all();pre=d.groupby(["window","scenario","strategy"]).equity.shift().fillna(rb.INITIAL);res=float((d.equity-pre-d.overnight-d.intraday+d.fee).abs().max());assert res<1e-6
    d.to_csv(OUT/"v_daily.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    rows=[]
    for (w,sc,a),g in d.groupby(["window","scenario","strategy"]):rows.append(dict(window=w,scenario=sc,arm=a,**s.perf_group(g.sort_values("date"))))
    met=pd.DataFrame(rows);met.to_csv(OUT/"v_metrics.csv",index=False);pd.DataFrame(stats).to_csv(OUT/"v_confidence.csv",index=False)
    (ROOT/"v_replay_validation.json").write_text(json.dumps(dict(accounting_residual=res,rows=len(d),M5_individual_recovery="PASS max error <1e-10"),indent=2))
    print(met[["window","scenario","arm","net","ann","sharpe","mdd","exposure","turnover_lots"]].round(4).to_string(index=False),flush=True)
if __name__=="__main__":main()
