#!/usr/bin/env python3
from __future__ import annotations
import hashlib, importlib.util, json, os, sys
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]; RUNS = ROOT.parent; OUT = ROOT / "results"
END = pd.Timestamp("2026-12-16"); WINDOWS = {"early": "2022-04-13", "legacy": "2023-04-17"}
CLOCKS = ("15", "asof23"); NORMS = ("ORIG", "ROLL252"); H = (30, 35, 40, 50); SC = ("base", "double", "delay")
PRED = RUNS / "asphalt_xgb_stability_h1_h8_v1/results/baseline_predictions.csv.gz"
STYLE = RUNS / "asphalt_mix4_style_v1/code/run.py"; LEDGER = RUNS / "asphalt_bu_risk_budget_v1/code/run.py"

def mod(path, name):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def z_one(p, method):
    p = p.astype(float).sort_index(); past = p.shift()
    if method == "ROLL252":
        q = past.rolling(252, min_periods=63); return (p - q.mean()) / q.std(ddof=0).replace(0, np.nan)
    if method == "ORIG":
        a, b = past.expanding(min_periods=63), past.rolling(252, min_periods=63)
        return 0.5 * ((p-a.mean())/a.std(ddof=0).replace(0,np.nan) + (p-b.mean())/b.std(ddof=0).replace(0,np.nan))
    raise KeyError(method)
def hyst(z):
    return np.sign(z).where(z.abs() > .45).ffill().fillna(0.0).astype(float)
def causal_pct(x):
    v = x.to_numpy(float); o = np.full(len(v), np.nan)
    for i, cur in enumerate(v):
        if i and np.isfinite(cur):
            q = v[max(0,i-252):i]; q = q[np.isfinite(q)]
            if len(q) >= 63: o[i] = np.mean(q <= cur)
    return pd.Series(o, index=x.index)
def causal_high(x, q):
    return x.gt(x.shift().rolling(252, min_periods=63).quantile(q)).fillna(False)
def perf(g):
    r = g.ret.astype(float); nav = (1+r).cumprod()
    return {"n":len(g),"net":float(nav.iloc[-1]-1),"ann":float(nav.iloc[-1]**(252/len(g))-1),"vol":float(r.std()*np.sqrt(252)),
            "sharpe":float(np.sqrt(252)*r.mean()/r.std()),"mdd":float((nav/nav.cummax().clip(lower=1)-1).min()),
            "exposure":float(g.exposure.abs().mean()),"max_exposure":float(g.exposure.abs().max()),"fee":float(g.fee.sum()),
            "trade_days":int(g.traded_lots.gt(0).sum()),"turnover_lots":float(g.traded_lots.sum()),"flat_share":float(g.target.eq(0).mean())}
def sd_for(dates, p): return dates[dates.get_loc(p.index[0])-2:dates.get_loc(p.index[-1])]

def main():
    OUT.mkdir(parents=True, exist_ok=True); style = mod(STYLE,"t_style"); rb = mod(LEDGER,"t_rb")
    pred = pd.read_csv(PRED, parse_dates=["signal_date"]); dates, daily, bars, votes = rb.load(); path0, b15 = rb.setup(dates,daily,votes); path=rb.executions(path0,bars)
    market=style.market(dates,daily); sigma_ann=market.sigma*np.sqrt(252)
    zcache={}; scorecache={}; dircache={}
    for w in WINDOWS:
        for c in CLOCKS:
            for n in NORMS:
                p=pred[pred.arm.eq(c)&pred.group.eq("base")&pred.signal_date.dt.year.ge(2023 if w=="legacy" else 2022)]
                zh={}
                for h in H:
                    q=p[p.h.eq(h)].set_index("signal_date").sort_index().prediction; zh[h]=z_one(q,n)
                zcache[w,c,n]=pd.DataFrame(zh); scorecache[w,c,n]=zcache[w,c,n].mean(axis=1,skipna=False); dircache[w,c,n]=hyst(scorecache[w,c,n])
    parts=[]; weights_out=[]; meta={}; shadow={}; states={}
    def ledger(hyp,w,n,target_vol,weights,scenario,metadata):
        d=rb.ledger(path.loc[WINDOWS[w]:END],weights,scenario); d["hypothesis"]=hyp; d["window"]=w; d["normalization"]=n; d["clock"]="15"; d["target_vol"]=target_vol; d["scenario"]=scenario
        d["arm"]=d.strategy.map(lambda x:metadata[x]["arm"]); parts.append(d)
    for w in WINDOWS:
        sd=sd_for(dates,path.loc[WINDOWS[w]:END]); long=b15.reindex(sd).Long15.fillna(0); d15=dircache[w,"15","ORIG"]; d23=dircache[w,"asof23","ORIG"]
        for n in NORMS:
            d15,d23=dircache[w,"15",n],dircache[w,"asof23",n]
            shadowd=rb.ledger(path.loc[WINDOWS[w]:END],pd.DataFrame({"BASE":d15.reindex(sd).fillna(0)*long}),"base").sort_values("date")
            r=shadowd.set_index("date").ret.astype(float); rv=r.rolling(20).std()*np.sqrt(252)
            mc=1-.5*d15.mul(d23).lt(0).astype(float); mv=(1-.5*causal_high(rv,.8).astype(float)).reindex(d15.index).fillna(1)
            z15,z23=zcache[w,"15",n],zcache[w,"asof23",n]; v15=z15.var(axis=1,ddof=0); v23=z23.var(axis=1,ddof=0); hdiv=np.sqrt((v15+v23)/2)
            mh=1-.5*causal_high(hdiv,.8).astype(float); states[w,n]=dict(mc=mc,mv=mv,mh=mh,hdiv=hdiv,rv=rv)
            # T2
            both=mc.lt(1)&mv.lt(1); s1risk=mc.lt(1)|mv.lt(1)
            mults={"S1_PRODUCT":mc*mv,"H_ONLY":mh,"MULTIPLY_FLOOR25":(mc*mv*mh).clip(lower=.25),"MIN":pd.concat([mc,mv,mh],axis=1).min(axis=1),
                   "AVG":(mc+mv+mh)/3,"THIRD_ON_BOTH_RISK":np.where(both,mh,1),"THIRD_ON_S1":np.where(s1risk,mh,1)}
            cols={};md={}
            for a,m in mults.items():
                name=f"T2_{w}_{n}_{a}"; cols[name]=(d15.reindex(sd).fillna(0)*long*pd.Series(m,index=d15.index).reindex(sd).fillna(1)).to_numpy();md[name]={"arm":a};meta[name]=md[name]
            wt=pd.DataFrame(cols,index=sd); weights_out.append(wt.reset_index().assign(hypothesis="T2",window=w,normalization=n))
            for sc in SC: ledger("T2",w,n,.15,wt,sc,md)
            # T3
            for budget in (.15,.175,.20,.225,.25):
                lb=(budget/sigma_ann).where(sigma_ann.gt(0),0).clip(upper=1).reindex(sd).fillna(0); cols={};md={}
                for a,m in {"BASE":pd.Series(1,index=d15.index),"S1_PRODUCT":mc*mv,"MULTIPLY_FLOOR25":(mc*mv*mh).clip(lower=.25)}.items():
                    name=f"T3_{w}_{n}_{budget:.3f}_{a}";cols[name]=(d15.reindex(sd).fillna(0)*lb*pd.Series(m,index=d15.index).reindex(sd).fillna(1)).to_numpy();md[name]={"arm":a};meta[name]=md[name]
                wt=pd.DataFrame(cols,index=sd);weights_out.append(wt.reset_index().assign(hypothesis="T3",window=w,normalization=n,target_vol=budget))
                for sc in SC: ledger("T3",w,n,budget,wt,sc,md)
            # T4
            cols={};md={}
            for cv in (.3,.4,.5,.6,.7):
                for vv in (.3,.4,.5,.6,.7):
                    a=f"C{cv:.1f}_V{vv:.1f}"; m=pd.Series(np.where(mc.lt(1),cv,1),index=d15.index)*pd.Series(np.where(mv.lt(1),vv,1),index=d15.index)
                    name=f"T4_{w}_{n}_{a}";cols[name]=(d15.reindex(sd).fillna(0)*long*m.reindex(sd).fillna(1)).to_numpy();md[name]={"arm":a};meta[name]=md[name]
            wt=pd.DataFrame(cols,index=sd);weights_out.append(wt.reset_index().assign(hypothesis="T4",window=w,normalization=n))
            for sc in SC: ledger("T4",w,n,.15,wt,sc,md)
            # T5
            rvsig=rv.reindex(d15.index); rvmarket=(market.r.rolling(20).std()*np.sqrt(252)).reindex(d15.index); ratio=rvsig/rvmarket; chg=ratio.diff(5)
            hs,hm,hr,hc=causal_high(rvsig,.8),causal_high(rvmarket,.8),causal_high(ratio,.8),causal_high(chg,.8)
            mult5={"BASE":pd.Series(1,index=d15.index),"STRAT_VOL_HALF":1-.5*hs.astype(float),"MARKET_VOL_HALF":1-.5*hm.astype(float),"RATIO_HALF":1-.5*hr.astype(float),
                   "RATIO_CHG5_HALF":1-.5*hc.astype(float),"EITHER_VOL_HALF":1-.5*(hs|hm|hr).astype(float),"BOTH_VOL_HALF":1-.5*(hs&hm&hr).astype(float),
                   "RATIO_CONT":(1-.5*causal_pct(ratio)).clip(.5,1).fillna(1)}
            cols={};md={}
            for a,m in mult5.items():
                name=f"T5_{w}_{n}_{a}";cols[name]=(d15.reindex(sd).fillna(0)*long*m.reindex(sd).fillna(1)).to_numpy();md[name]={"arm":a};meta[name]=md[name]
            wt=pd.DataFrame(cols,index=sd);weights_out.append(wt.reset_index().assign(hypothesis="T5",window=w,normalization=n))
            for sc in SC: ledger("T5",w,n,.15,wt,sc,md)
            # T1 mechanics use the original B15 shadow.
            g=shadowd[["date","signal_date","ret"]].copy(); g["hdiv"]=hdiv.reindex(pd.DatetimeIndex(g.signal_date)).to_numpy();g["h15"]=np.sqrt(v15).reindex(pd.DatetimeIndex(g.signal_date)).to_numpy();g["h23"]=np.sqrt(v23).reindex(pd.DatetimeIndex(g.signal_date)).to_numpy()
            g=g[g.signal_date>=pd.Timestamp("2024-01-03")].reset_index(drop=True);lr=np.log1p(g.ret)
            rows=[]
            for h in (5,10,20,40):
                fwd=lr.rolling(h).sum().shift(-(h-1));valid=fwd.notna();Y=fwd[valid]
                for feat in ("hdiv","h15","h23"):
                    x=pd.Series(g.loc[valid,feat].to_numpy(float));
                    if x.nunique()<2: continue
                    rho,p=spearmanr(x,Y);auc=roc_auc_score((Y<0).astype(int),x);hi=causal_high(pd.Series(g[feat].to_numpy(float),index=g.signal_date),.8).to_numpy()[valid.to_numpy()];a=Y[hi];b=Y[~hi]
                    fit=sm.OLS(Y.to_numpy(),sm.add_constant(hi.astype(float))).fit(cov_type="HAC",cov_kwds={"maxlags":h-1})
                    rows.append(dict(window=w,normalization=n,horizon=h,feature=feat,n=len(Y),rank_ic=rho,rank_p=p,loss_auc=auc,high_mean=a.mean(),low_mean=b.mean(),
                                     high_loss=(a<0).mean(),low_loss=(b<0).mean(),high_n=len(a),low_n=len(b),hac_t=fit.tvalues[1] if np.isfinite(fit.tvalues[1]) else np.nan))
            pd.DataFrame(rows).to_csv(OUT/f"t1_{w}_{n}.csv",index=False)
    dailyall=pd.concat(parts,ignore_index=True);dailyall["ret"]=dailyall.ret.astype(float)
    prior=dailyall.groupby(["hypothesis","scenario","strategy"]).equity.shift().fillna(1e6);res=float((dailyall.equity-prior-dailyall.overnight-dailyall.intraday+dailyall.fee).abs().max())
    assert res<1e-7 and dailyall.lots.mod(1).eq(0).all() and (dailyall.signal_date<dailyall.date).all()
    gc=["hypothesis","window","normalization","clock","target_vol","arm","strategy","scenario"]; mr=[]
    for k,g in dailyall.groupby(gc,sort=True):mr.append({**dict(zip(gc,k)),**perf(g)})
    metrics=pd.DataFrame(mr);metrics.to_csv(OUT/"metrics.csv",index=False)
    # T4 full grid and plateau summary.
    t4=metrics[(metrics.hypothesis=="T4")&(metrics.scenario=="base")].copy()
    t4[["conflict_mult","vol_mult"]]=t4.arm.str.extract(r"C([0-9.]+)_V([0-9.]+)").astype(float)
    t4[["window","normalization","conflict_mult","vol_mult","net","sharpe","mdd","exposure","fee"]].to_csv(OUT/"t4_grid.csv",index=False)
    t4.groupby(["window","normalization"]).agg(
        sharpe_median=("sharpe","median"),sharpe_min=("sharpe","min"),sharpe_max=("sharpe","max"),
        net_median=("net","median"),mdd_worst=("mdd","min"),cells=("sharpe","size")
    ).reset_index().to_csv(OUT/"t4_plateau.csv",index=False)
    yearly=[]
    for (hyp,w,n,arm,sc),g in dailyall.groupby(["hypothesis","window","normalization","arm","scenario"]):
        for y,q in g.groupby(g.date.dt.year):yearly.append(dict(hypothesis=hyp,window=w,normalization=n,arm=arm,scenario=sc,year=int(y),**perf(q)))
    pd.DataFrame(yearly).to_csv(OUT/"yearly_metrics.csv",index=False)
    # Paired net-return HAC for all scenarios and block bootstrap for base.
    controls={"T2":"S1_PRODUCT","T3":"BASE","T4":"C0.5_V0.5","T5":"BASE"}
    hacrows=[]; bootrows=[]; rng=np.random.default_rng(20261220)
    for (hyp,w,n,budget,sc),g in dailyall.groupby(["hypothesis","window","normalization","target_vol","scenario"]):
        ctrl_arm=controls[hyp]; ctrls=[s for s in g.strategy.unique() if g[g.strategy.eq(s)].arm.iloc[0]==ctrl_arm]
        if len(ctrls)!=1: continue
        ctrl=ctrls[0]; ret=g.pivot(index="date",columns="strategy",values="ret").sort_index(); arms=[s for s in ret.columns if s!=ctrl]
        for s in arms:
            diff=(ret[s]-ret[ctrl]).to_numpy(float);fit=sm.OLS(diff,np.ones((len(diff),1))).fit(cov_type="HAC",cov_kwds={"maxlags":10})
            hacrows.append(dict(hypothesis=hyp,window=w,normalization=n,target_vol=budget,scenario=sc,arm=g[g.strategy.eq(s)].arm.iloc[0],
                                contrast=f"{g[g.strategy.eq(s)].arm.iloc[0]}-{ctrl_arm}",n=len(diff),ann_delta=float(diff.mean()*252),hac_t=float(fit.tvalues[0]),hac_p=float(fit.pvalues[0])))
        if sc!="base": continue
        cols=[ctrl]+arms; R=ret[cols].to_numpy(float)
        for block in (60,120):
            draws_net=np.empty((2000,len(arms)));draws_sr=np.empty_like(draws_net)
            for st in range(0,2000,100):
                starts=rng.integers(len(R),size=(100,int(np.ceil(len(R)/block))))
                ix=(starts[:,:,None]+np.arange(block)).reshape(100,-1)[:,:len(R)]%len(R);S=R[ix]
                draws_net[st:st+100]=S[:,:,1:].mean(axis=1)-S[:,:,[0]].mean(axis=1)
                sr=S.mean(axis=1)*np.sqrt(252)/S.std(axis=1,ddof=1);draws_sr[st:st+100]=sr[:,1:]-sr[:,[0]]
            for j,s in enumerate(arms):
                for metric,draws,obs in (("net",draws_net,ret[s].mean()-ret[ctrl].mean()),("sharpe",draws_sr,(np.sqrt(252)*ret[s].mean()/ret[s].std())-(np.sqrt(252)*ret[ctrl].mean()/ret[ctrl].std()))):
                    lo,hi=np.quantile(draws[:,j],[.025,.975]);bootrows.append(dict(hypothesis=hyp,window=w,normalization=n,target_vol=budget,scenario=sc,arm=g[g.strategy.eq(s)].arm.iloc[0],
                                                                                    contrast=f"{g[g.strategy.eq(s)].arm.iloc[0]}-{ctrl_arm}",metric=metric,block=block,estimate=float(obs),low=float(lo),high=float(hi)))
    pd.DataFrame(hacrows).to_csv(OUT/"paired_hac.csv",index=False);pd.DataFrame(bootrows).to_csv(OUT/"paired_bootstrap.csv",index=False)
    # Conservative same-target comparison: shrink control to candidate mean target.
    rmrow=[]
    for (hyp,w,n,budget),g in dailyall[(dailyall.scenario=="base")&dailyall.hypothesis.isin(["T2","T3","T5"])].groupby(["hypothesis","window","normalization","target_vol"]):
        pwin=path.loc[WINDOWS[w]:END];sd=sd_for(dates,pwin);T=g.pivot(index="signal_date",columns="strategy",values="target").reindex(sd).fillna(0)
        ctrl_arm=controls[hyp];ctrl=[s for s in T.columns if g[g.strategy.eq(s)].arm.iloc[0]==ctrl_arm][0];ca=float(T.iloc[1:][ctrl].abs().mean())
        for s in T.columns:
            if s==ctrl:continue
            a=float(T.iloc[1:][s].abs().mean())
            if a<=0 or a>ca+1e-12:continue
            ratio=a/ca;M=rb.ledger(pwin,pd.DataFrame({"MATCH":T[ctrl]*ratio},index=sd),"base").sort_values("date").reset_index(drop=True);C=g[g.strategy.eq(s)].sort_values("date").reset_index(drop=True)
            diff=C.ret.to_numpy(float)-M.ret.to_numpy(float);fit=sm.OLS(diff,np.ones((len(diff),1))).fit(cov_type="HAC",cov_kwds={"maxlags":10});cp,mp=perf(C),perf(M)
            rmrow.append(dict(hypothesis=hyp,window=w,normalization=n,target_vol=budget,arm=g[g.strategy.eq(s)].arm.iloc[0],baseline_scale_down=ratio,
                              candidate_net=cp["net"],matched_net=mp["net"],candidate_sharpe=cp["sharpe"],matched_sharpe=mp["sharpe"],
                              candidate_mdd=cp["mdd"],matched_mdd=mp["mdd"],ann_delta=float(diff.mean()*252),hac_t=float(fit.tvalues[0]),hac_p=float(fit.pvalues[0])))
    pd.DataFrame(rmrow).to_csv(OUT/"risk_matched_down.csv",index=False)
    # T5 incremental predictive regression on B15 future returns.
    t5rows=[]
    for w in WINDOWS:
        sd=sd_for(dates,path.loc[WINDOWS[w]:END]);
        for n in NORMS:
            st=states[w,n];d=dailyall[(dailyall.hypothesis=="T5")&(dailyall.window==w)&(dailyall.normalization==n)&(dailyall.arm=="BASE")&(dailyall.scenario=="base")].sort_values("date").reset_index(drop=True)
            idx=pd.DatetimeIndex(d.signal_date)
            rv=pd.Series(st["rv"].reindex(idx).to_numpy(float));rvm=pd.Series((market.r.rolling(20).std()*np.sqrt(252)).reindex(idx).to_numpy(float));ratio=rv/rvm;chg=ratio.diff(5)
            for hh in (5,20):
                fwd=np.log1p(d.ret).rolling(hh).sum().shift(-(hh-1));X=pd.DataFrame({"conflict":st["mc"].reindex(idx).lt(1).astype(float).to_numpy(),"volrisk":st["mv"].reindex(idx).lt(1).astype(float).to_numpy(),"strat":rv,"market":rvm,"ratio":ratio,"ratio_chg5":chg})
                for col in ["strat","market","ratio","ratio_chg5"]:
                    valid=fwd.notna()&X[[col,"conflict","volrisk"]].notna().all(axis=1);Z=X.loc[valid,[col,"conflict","volrisk"]].copy();Z[col]=(Z[col]-Z[col].mean())/Z[col].std()
                    fit=sm.OLS(fwd.loc[valid],sm.add_constant(Z)).fit(cov_type="HAC",cov_kwds={"maxlags":hh-1})
                    t5rows.append(dict(window=w,normalization=n,horizon=hh,feature=col,n=int(fwd.notna().sum()),slope_per_sd=fit.params[col],t=fit.tvalues[col],p=fit.pvalues[col]))
    pd.DataFrame(t5rows).to_csv(OUT/"t5_predictive.csv",index=False)
    dailyall.to_csv(OUT/"daily.csv.gz",index=False,compression="gzip");pd.concat(weights_out,ignore_index=True,sort=False).to_csv(OUT/"weights.csv.gz",index=False,compression="gzip")
    validation={"daily_rows":len(dailyall),"metric_rows":len(metrics),"accounting_residual":res,"checks":{"accounting":"PASS","integer_lots":"PASS","signal_before_execution":"PASS","independent_oos":"NOT_RUN"},"source_sha256":{str(p):sha(p) for p in [PRED,STYLE,LEDGER,Path(__file__)]}}
    (OUT/"validation.json").write_text(json.dumps(validation,ensure_ascii=False,indent=2)+"\n");print(json.dumps(validation,indent=2))
if __name__=="__main__":main()
