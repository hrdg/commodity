#!/usr/bin/env python3
from __future__ import annotations
import importlib.util,json,os
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","1");os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np,pandas as pd,statsmodels.api as sm
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT.parent;OUT=ROOT/"results";SRC=RUNS/"asphalt_xgb_t1_t5_validation_v1/results/daily.csv.gz";PRED=RUNS/"asphalt_xgb_stability_h1_h8_v1/results/baseline_predictions.csv.gz";STYLE=RUNS/"asphalt_mix4_style_v1/code/run.py";LEDGER=RUNS/"asphalt_bu_risk_budget_v1/code/run.py"
WINS=("early","legacy");NORMS=("ORIG","ROLL252");SCEN=("base","double","delay");H=(30,35,40,50);START={"early":"2022-04-13","legacy":"2023-04-17"};INIT=1e6
def mod(p,n):s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def z1(p,m):
 p=p.astype(float).sort_index();x=p.shift()
 if m=="ROLL252":q=x.rolling(252,min_periods=63);return (p-q.mean())/q.std(ddof=0).replace(0,np.nan)
 if m=="ORIG":
  a=x.expanding(min_periods=63);b=x.rolling(252,min_periods=63);return .5*((p-a.mean())/a.std(ddof=0).replace(0,np.nan)+(p-b.mean())/b.std(ddof=0).replace(0,np.nan))
def hy(z):return np.sign(z).where(z.abs()>.45).ffill().fillna(0.).astype(float)
def cpct(s):
 v=s.to_numpy(float);o=np.full(len(v),np.nan)
 for i,x in enumerate(v):
  if i and np.isfinite(x):
   q=v[max(0,i-252):i];q=q[np.isfinite(q)]
   if len(q)>=63:o[i]=np.mean(q<=x)
 return pd.Series(o,index=s.index)
def chigh(s,q):return s.gt(s.shift().rolling(252,min_periods=63).quantile(q)).fillna(False)
def perf(g):
 r=g.ret.astype(float);v=(1+r).cumprod();return {"n":len(g),"net":float(v.iloc[-1]-1),"ann":float(v.iloc[-1]**(252/len(g))-1),"vol":float(r.std()*np.sqrt(252)),"sharpe":float(np.sqrt(252)*r.mean()/r.std()),"mdd":float((v/v.cummax().clip(lower=1)-1).min()),"exposure":float(g.exposure.abs().mean()),"fee":float(g.fee.sum()),"trade_days":int(g.traded_lots.gt(0).sum()),"turnover_lots":float(g.traded_lots.sum())}
def custom_ledger(path,day_target,night_target,scenario):
 cost=2 if scenario=="double" else 1;active_day=day_target.iloc[:-1] if scenario=="delay" else day_target.iloc[1:];active_night=night_target.iloc[:-1] if scenario=="delay" else night_target.iloc[1:];rows=[]
 eq=INIT;qty=0;prior=0.;last=None;exposure=0.
 for bar,(st,dt) in zip(path.itertuples(),active_day.items()):
  nt=active_night.loc[st]
  roll=last!=bar.contract;adjust=roll or np.sign(qty)!=np.sign(dt) or abs(dt-exposure)>=.1;new=int(dt*eq/(10*bar.ref)) if adjust else qty;out=abs(qty) if roll else 0;inside=abs(new) if roll else abs(new-qty);ofee=10*cost*(out*(1+.000051*bar.old_px)+inside*(1+.000051*bar.new_px));on=qty*10*(bar.old_px-prior);intra=new*10*(bar.mark-bar.new_px);eq+=on+intra-ofee;exposure=new*10*bar.mark/eq
  if abs(nt-dt)<1e-12:
   over,closer,cfee=new,0,0.0
  else:
   close_adj=np.sign(new)!=np.sign(nt) or abs(nt-exposure)>=.1;over=int(nt*eq/(10*bar.mark)) if close_adj else new;closer=abs(over-new);cfee=10*cost*closer*(1+.000051*bar.mark)
  eq-=cfee;rows.append((bar.Index,bar.contract,scenario,"V2",st,nt,over,out+inside+closer,max(out/bar.old_vol,inside/bar.new_vol),on,intra,ofee+cfee,eq,eq/(eq-on-intra+ofee+cfee)-1,over*10*bar.mark/eq,new));qty,prior,last=over,bar.mark,bar.contract
 return pd.DataFrame(rows,columns="date contract scenario strategy signal_date target lots traded_lots participation overnight intraday fee equity ret exposure day_lots".split())
def main():
 OUT.mkdir(parents=True,exist_ok=True);style=mod(STYLE,"v_style");rb=mod(LEDGER,"v_rb");pred=pd.read_csv(PRED,parse_dates=["signal_date"]);dates,daily,bars,votes=rb.load();p0,b=rb.setup(dates,daily,votes);path=rb.executions(p0,bars);mk=style.market(dates,daily);src=pd.read_csv(SRC,parse_dates=["date","signal_date"],dtype={"clock":str},low_memory=False)
 z={};score={};dr={}
 for w in WINS:
  for n in NORMS:
   for c in ("15","asof23"):
    p=pred[pred.arm.eq(c)&pred.group.eq("base")&pred.signal_date.dt.year.ge(2023 if w=="legacy" else 2022)];zs=[]
    for h in H:zs.append(z1(p[p.h.eq(h)].set_index("signal_date").sort_index().prediction,n))
    z[w,n,c]=pd.concat(zs,axis=1);score[w,n,c]=z[w,n,c].mean(axis=1,skipna=False);dr[w,n,c]=hy(score[w,n,c])
 parts=[];weights=[];states={}
 def run(hyp,w,n,cols,meta,sd):
  ww=pd.DataFrame(cols,index=sd);ww.index.name="signal_date";pw=path.loc[START[w]:"2026-12-16"]
  for sc in SCEN:
   q=rb.ledger(pw,ww,sc);q["hypothesis"]=hyp;q["window"]=w;q["normalization"]=n;q["scenario"]=sc;q["arm"]=q.strategy.map(lambda k:meta[k]["arm"]);parts.append(q)
  weights.append(ww.reset_index().assign(hypothesis=hyp,window=w,normalization=n))
 for w in WINS:
  pw=path.loc[START[w]:"2026-12-16"];sd=dates[dates.get_loc(pw.index[0])-2:dates.get_loc(pw.index[-1])];long=b.reindex(sd).Long15.fillna(0)
  for n in NORMS:
   d15=dr[w,n,"15"].reindex(sd).fillna(0);d23=dr[w,n,"asof23"].reindex(sd).fillna(0);conf=d15*d23<0;up=(d15>0)&(d23<0);down=(d15<0)&(d23>0);base=d15*long
   # shadow V_ONLY to derive ms and strict causal market factor.
   shadow=rb.ledger(pw,pd.DataFrame({"M":base}),"base").sort_values("date").set_index("date");r=shadow.ret;rv=r.rolling(20).std()*np.sqrt(252);ms=(1-.5*chigh(rv,.8).astype(float)).reindex(sd).fillna(1);mm=(1-.5*chigh(mk.sigma.reindex(sd),.8).astype(float));hz=z[w,n,"15"];az=z[w,n,"asof23"];v15=hz.var(axis=1,ddof=0);v23=az.var(axis=1,ddof=0);hdiv=np.sqrt((v15+v23)/2).reindex(sd);u=cpct(hdiv).fillna(.5);align15=np.sign(hz).eq(np.sign(dr[w,n,"15"].reindex(hz.index)).to_numpy()[:,None]).where(hz.notna()).mean(axis=1).reindex(sd).fillna(.5);align23=np.sign(az).eq(np.sign(dr[w,n,"asof23"].reindex(az.index)).to_numpy()[:,None]).where(az.notna()).mean(axis=1).reindex(sd).fillna(.5);align=(align15+align23)/2;states[w,n]=dict(sd=sd,d15=d15,d23=d23,conf=conf,up=up,down=down,ms=ms,mm=mm,u=u,align=align,hdiv=hdiv)
   # V1 grid
   cols={};meta={}
   for ul in (.25,.4,.5,.6):
    for us in (.5,.65,.8,1.):
     a=f"UL{ul:.2f}_US{us:.2f}";mc=pd.Series(np.where(up,ul,np.where(down,us,1)),index=sd);nm=f"V1_{w}_{n}_{a}";cols[nm]=(base*mc*ms).to_numpy();meta[nm]={"arm":a}
   run("V1",w,n,cols,meta,sd)
   # V4 conditions inside conflict.
   mc_base=pd.Series(np.where(conf,.5,1),index=sd);hcont=pd.Series(np.where(conf,.75-.5*u,1),index=sd);talign=pd.Series(np.where(conf,.25+.5*align,1),index=sd);ht=pd.Series(np.where(conf,.75-.5*(.5*u+.5*(1-align)),1),index=sd);v4={"S1_PRODUCT":mc_base,"HORIZON_CONT":hcont,"TERM_ALIGN":talign,"HORIZON_TERM":ht};cols={};meta={}
   for a,m in v4.items():nm=f"V4_{w}_{n}_{a}";cols[nm]=(base*m*ms).to_numpy();meta[nm]={"arm":a}
   run("V4",w,n,cols,meta,sd)
   # V5 priority.
   mc=mc_base;prod=mc*ms*mm;arms={"BASE":1.,"STRAT_ONLY":ms,"MARKET_ONLY":mm,"CONFLICT_ONLY":mc,"EITHER_ALL":np.minimum(np.minimum(mc,ms),mm),"PRODUCT_FLOOR25":prod.clip(lower=.25),"PRODUCT_FLOOR50":prod.clip(lower=.5),"CONFLICT_PRIORITY":np.where(conf,mc,np.minimum(ms,mm)),"VOL_PRIORITY":np.where((ms<1)|(mm<1),np.minimum(ms,mm),mc)};cols={};meta={}
   for a,m in arms.items():nm=f"V5_{w}_{n}_{a}";cols[nm]=(base*pd.Series(m,index=sd)).to_numpy();meta[nm]={"arm":a}
   run("V5",w,n,cols,meta,sd)
   # V2 custom day/night targets.
   v2={"V_ONLY":(pd.Series(1,index=sd),pd.Series(1,index=sd)),"S1_PRODUCT":(mc,mc),"UP_SYM_RECOVER":(pd.Series(np.where(conf,.5,1),index=sd),pd.Series(np.where(up,1,np.where(down,.5,1)),index=sd)),"UP25_N100":(pd.Series(np.where(up,.25,np.where(down,.5,1)),index=sd),pd.Series(np.where(up,1,np.where(down,.5,1)),index=sd)),"UP50_N100":(pd.Series(np.where(up,.5,np.where(down,.5,1)),index=sd),pd.Series(np.where(up,1,np.where(down,.5,1)),index=sd)),"UP25_N50":(pd.Series(np.where(up,.25,np.where(down,.5,1)),index=sd),pd.Series(np.where(up,.5,np.where(down,.5,1)),index=sd)),"BOTH_RECOVER":(pd.Series(np.where(conf,.5,1),index=sd),pd.Series(1,index=sd))}
   for a,(dm,nm) in v2.items():
    dt=base*ms*dm;nt=base*ms*nm
    for sc in SCEN:
     q=custom_ledger(pw,dt,nt,sc);q["hypothesis"]="V2";q["window"]=w;q["normalization"]=n;q["arm"]=a;q["strategy"]=f"V2_{w}_{n}_{a}";parts.append(q)
 dailyall=pd.concat(parts,ignore_index=True);dailyall["ret"]=dailyall.ret.astype(float);prior=dailyall.groupby(["hypothesis","scenario","strategy"]).equity.shift().fillna(INIT);err=float((dailyall.equity-prior-dailyall.overnight-dailyall.intraday+dailyall.fee).abs().max());assert err<1e-7 and dailyall.lots.mod(1).eq(0).all() and (dailyall.signal_date<dailyall.date).all()
 gc=["hypothesis","window","normalization","arm","strategy","scenario"];rows=[]
 for k,g in dailyall.groupby(gc,sort=True):rows.append({**dict(zip(gc,k)),**perf(g)})
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/"metrics.csv",index=False)
 # V3 event study using frozen unoverlaid BASE.
 evrows=[];sumrows=[]
 for w in WINS:
  pw=path.loc[START[w]:"2026-12-16"];sd=dates[dates.get_loc(pw.index[0])-2:dates.get_loc(pw.index[-1])]
  for n in NORMS:
   st=states[w,n];side=st["down"].astype(int)*-1;starts=(side.ne(0)&side.shift().ne(side)).to_numpy();dates_start=sd[starts]
   base=src[(src.hypothesis=="T3")&(src.arm=="BASE")&(src.target_vol==.15)&(src.window==w)&(src.normalization==n)&(src.scenario=="base")].sort_values("date").reset_index(drop=True);lr=np.log1p(base.ret);idxmap={v:i for i,v in enumerate(base.signal_date)}
   for t in dates_start:
    if t not in idxmap:continue
    i=idxmap[t];evrows.append((w,n,t,i))
   for Hh in (5,10,20,40):
    vals=[];non=[]
    for w,n,t,i in [e for e in evrows if e[0]==w and e[1]==n]:
     if i+Hh>len(base):continue
     z=lr.iloc[i:i+Hh];dirs=np.sign(base.target.iloc[i:i+Hh]);row=np.flatnonzero(dirs.ne(0)&dirs.ne(-1));flip=int(row[0]) if len(row) else Hh;pre=z.iloc[:flip].sum();post=z.iloc[flip:].sum();vals.append((pre+post,pre,post,flip<Hh,flip));
    if vals:
     a=np.array(vals,float);sumrows.append(dict(window=w,normalization=n,horizon=Hh,events=len(a),mean_total=a[:,0].mean(),mean_pre_flip=a[:,1].mean(),mean_post_flip=a[:,2].mean(),flip_rate=a[:,3].mean(),mean_days_to_flip=a[:,4].mean()))
 pd.DataFrame(sumrows).to_csv(OUT/"v3_summary.csv",index=False)
 dailyall.to_csv(OUT/"daily.csv.gz",index=False,compression="gzip");pd.concat(weights,ignore_index=True,sort=False).to_csv(OUT/"weights.csv.gz",index=False,compression="gzip")
 val={"rows":len(dailyall),"metrics":len(metrics),"accounting_residual":err,"v2_parent_reconcile":{},"checks":{"accounting":"PASS","integer_lots":"PASS","signal_before_execution":"PASS","independent_oos":"NOT_RUN"}}
 for w in WINS:
  for n in NORMS:
   for a in ("V_ONLY","S1_PRODUCT"):
    our=dailyall[(dailyall.hypothesis=="V2")&(dailyall.window==w)&(dailyall.normalization==n)&(dailyall.arm==a)&(dailyall.scenario=="base")].sort_values("date")
    srcmin=src[(src.hypothesis==("T5" if a=="V_ONLY" else "T3"))&(src.target_vol==.15)&(src.window==w)&(src.normalization==n)&(src.scenario=="base")&(src.arm==("STRAT_VOL_HALF" if a=="V_ONLY" else "S1_PRODUCT"))].sort_values("date");val["v2_parent_reconcile"][f"{w}_{n}_{a}"]=float((our.ret.to_numpy()-srcmin.ret.to_numpy()).__abs__().max())
 (OUT/"validation.json").write_text(json.dumps(val,indent=2)+"\n");print(json.dumps(val,indent=2))
if __name__=="__main__":main()
