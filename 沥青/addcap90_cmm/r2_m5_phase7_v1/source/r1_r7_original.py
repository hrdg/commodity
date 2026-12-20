"""R1--R7: bounded XGB stability tests. No seed, band or feature selection."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_k]="1"
import sys, json, hashlib, multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[1]; R=ROOT.parent; O=ROOT/"results"
SPEC=json.loads((ROOT/"strategy.json").read_text()); PARENT=R/SPEC["parent_run"]
sys.path.insert(0,str(PARENT/"code"))
import train as q
p=q.p; s=p.s; phase=p.phase
SEEDS=list(range(20261217,20261237)); COLS=q.COLS; BANDS=[.40,.44,.45,.46,.50]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(df,name):
    df.to_csv(O/name,index=False,compression={"method":"gzip","mtime":0} if name.endswith(".gz") else "infer")
def make_xgb(seed,subsample,colsample):
    m=phase.prev.make_model(seed)
    m.set_params(subsample=subsample,colsample_bytree=colsample)
    return m

def train_select(x,cols,lab,arm,seed,sub,col):
    preds=[]; folds=[]; sels=[]
    for h in p.HS:
        frame=lab[h]
        for yr in range(2022,2027):
            cut=pd.Timestamp(yr,1,1); low=cut-pd.DateOffset(months=18)
            mask=(frame.index>=low)&(frame.index<cut)&frame.label_end.lt(cut)&frame.net.notna()
            y=frame.loc[mask,"net"]; test=x.index[(x.index.year==yr)&(x.index<=p.END)]
            assert len(y)>=100 and frame.loc[mask,"label_end"].max()<cut
            from sklearn.impute import SimpleImputer
            imp=SimpleImputer(strategy="median",keep_empty_features=True)
            a=imp.fit_transform(x.loc[y.index,cols]); b=imp.transform(x.loc[test,cols])
            first=make_xgb(seed,sub,col).fit(a,y.to_numpy(float))
            gain=first.get_booster().get_score(importance_type="gain")
            gv=np.array([gain.get(f"f{i}",0.) for i in range(len(cols))])
            ids=np.argsort(-gv,kind="stable")[:20]
            final=make_xgb(seed,sub,col).fit(a[:,ids],y.to_numpy(float))
            val=final.predict(b[:,ids]).astype(float); assert np.isfinite(val).all()
            preds.extend(dict(arm=arm,clock="asof23",group="base",h=h,year=yr,signal_date=dt,prediction=float(v)) for dt,v in zip(test,val))
            folds.append(dict(arm=arm,h=h,year=yr,train_n=len(y),cutoff=cut,max_label_end=frame.loc[mask,"label_end"].max(),test_n=len(test)))
            sels.extend(dict(arm=arm,h=h,year=yr,feature=c,gain=float(gv[i]),selected=int(i in ids)) for i,c in enumerate(cols))
    return preds,folds,sels

def train_r4(x,lab,arm,selection,seeds=SEEDS):
    preds=[]; folds=[]; rows=[]
    from sklearn.impute import SimpleImputer
    for h in p.HS:
        frame=lab[h]
        for yr in range(2022,2027):
            cut=pd.Timestamp(yr,1,1); low=cut-pd.DateOffset(months=18)
            mask=(frame.index>=low)&(frame.index<cut)&frame.label_end.lt(cut)&frame.net.notna()
            y=frame.loc[mask,"net"]; test=x.index[(x.index.year==yr)&(x.index<=p.END)]
            assert len(y)>=100 and frame.loc[mask,"label_end"].max()<cut
            cols=selection[(h,yr)]; assert len(cols)==20 and len(set(cols))==20
            imp=SimpleImputer(strategy="median",keep_empty_features=True)
            a=imp.fit_transform(x.loc[y.index,cols]); b=imp.transform(x.loc[test,cols])
            vals=[]
            for seed in seeds:
                vals.append(make_xgb(seed,.9,.9).fit(a,y.to_numpy(float)).predict(b).astype(float))
            val=np.mean(vals,axis=0); assert np.isfinite(val).all()
            preds.extend(dict(arm=arm,clock="asof23",group="base",h=h,year=yr,signal_date=dt,prediction=float(v)) for dt,v in zip(test,val))
            folds.append(dict(arm=arm,h=h,year=yr,train_n=len(y),cutoff=cut,max_label_end=frame.loc[mask,"label_end"].max(),test_n=len(test)))
            rows.extend(dict(arm=arm,h=h,year=yr,feature=c,column_order=i) for i,c in enumerate(cols))
    return preds,folds,rows

def train_fixed(x,lab,arm,cols,seed=20261217):
    preds=[]; folds=[]; rows=[]
    from sklearn.impute import SimpleImputer
    for h in p.HS:
        frame=lab[h]
        for yr in range(2022,2027):
            cut=pd.Timestamp(yr,1,1); low=cut-pd.DateOffset(months=18)
            mask=(frame.index>=low)&(frame.index<cut)&frame.label_end.lt(cut)&frame.net.notna()
            y=frame.loc[mask,"net"]; test=x.index[(x.index.year==yr)&(x.index<=p.END)]
            assert len(y)>=100 and frame.loc[mask,"label_end"].max()<cut
            imp=SimpleImputer(strategy="median",keep_empty_features=True)
            a=imp.fit_transform(x.loc[y.index,cols]); b=imp.transform(x.loc[test,cols])
            val=make_xgb(seed,1.,1.).fit(a,y.to_numpy(float)).predict(b).astype(float); assert np.isfinite(val).all()
            preds.extend(dict(arm=arm,clock="asof23",group="base",h=h,year=yr,signal_date=dt,prediction=float(v)) for dt,v in zip(test,val))
            folds.append(dict(arm=arm,h=h,year=yr,train_n=len(y),cutoff=cut,max_label_end=frame.loc[mask,"label_end"].max(),test_n=len(test)))
            rows.extend(dict(arm=arm,h=h,year=yr,feature=c,column_order=i) for i,c in enumerate(cols))
    return preds,folds,rows

def train_r7(mats,stable,lab,arm):
    """Fold-specific frozen core20 plus equal-width pure-noise columns."""
    parts=arm.split("_"); core=parts[1]
    if parts[2]=="ALL4":
        i=int(parts[3]); noise_cols=COLS
    else:
        i=int(parts[2][1:]); j=int(parts[3][1:]); noise_cols=[COLS[j]]
    x=pd.concat([mats[core],mats[f"NOISE_{i:02d}"][noise_cols]],axis=1)
    assert x.columns.is_unique
    preds=[]; folds=[]; rows=[]
    from sklearn.impute import SimpleImputer
    for h in p.HS:
        frame=lab[h]
        for yr in range(2022,2027):
            cut=pd.Timestamp(yr,1,1); low=cut-pd.DateOffset(months=18)
            mask=(frame.index>=low)&(frame.index<cut)&frame.label_end.lt(cut)&frame.net.notna()
            y=frame.loc[mask,"net"]; test=x.index[(x.index.year==yr)&(x.index<=p.END)]
            assert len(y)>=100 and frame.loc[mask,"label_end"].max()<cut
            cols=stable[core][(h,yr)]+noise_cols
            imp=SimpleImputer(strategy="median",keep_empty_features=True)
            a=imp.fit_transform(x.loc[y.index,cols]); b=imp.transform(x.loc[test,cols])
            val=make_xgb(20261217,1.,1.).fit(a,y.to_numpy(float)).predict(b).astype(float)
            assert np.isfinite(val).all()
            preds.extend(dict(arm=arm,clock="asof23",group="base",h=h,year=yr,signal_date=dt,prediction=float(v)) for dt,v in zip(test,val))
            folds.append(dict(arm=arm,h=h,year=yr,train_n=len(y),cutoff=cut,max_label_end=frame.loc[mask,"label_end"].max(),test_n=len(test)))
            rows.extend(dict(arm=arm,h=h,year=yr,feature=c,column_order=i) for i,c in enumerate(cols))
    return preds,folds,rows

def train_r5(mats,stable,lab,arm,core,extra):
    """Fixed original top20 plus named retained additions; no new-factor selection."""
    x=mats[f"R5_{core}"]; assert set(extra)<=set(COLS)
    preds=[]; folds=[]; rows=[]
    from sklearn.impute import SimpleImputer
    for h in p.HS:
        frame=lab[h]
        for yr in range(2022,2027):
            cut=pd.Timestamp(yr,1,1); low=cut-pd.DateOffset(months=18)
            mask=(frame.index>=low)&(frame.index<cut)&frame.label_end.lt(cut)&frame.net.notna()
            y=frame.loc[mask,"net"]; test=x.index[(x.index.year==yr)&(x.index<=p.END)]
            assert len(y)>=100 and frame.loc[mask,"label_end"].max()<cut
            cols=stable[core][(h,yr)]+list(extra); assert len(cols)==len(set(cols))
            imp=SimpleImputer(strategy="median",keep_empty_features=True)
            a=imp.fit_transform(x.loc[y.index,cols]); b=imp.transform(x.loc[test,cols])
            val=make_xgb(20261217,1.,1.).fit(a,y.to_numpy(float)).predict(b).astype(float)
            assert np.isfinite(val).all()
            preds.extend(dict(arm=arm,clock="asof23",group="base",h=h,year=yr,signal_date=dt,prediction=float(v)) for dt,v in zip(test,val))
            folds.append(dict(arm=arm,h=h,year=yr,train_n=len(y),cutoff=cut,max_label_end=frame.loc[mask,"label_end"].max(),test_n=len(test)))
            rows.extend(dict(arm=arm,h=h,year=yr,feature=c,column_order=i) for i,c in enumerate(cols))
    return preds,folds,rows

def init_worker(mats,labels,stable):
    global MATS,LAB,STABLE
    MATS,LAB,STABLE=mats,labels,stable
def worker(job):
    kind=job["kind"]
    if kind=="select":
        return train_select(MATS[job["data"]],job["cols"],LAB,job["name"],job["seed"],job["sub"],job["col"])
    if kind=="r4":
        return train_r4(MATS[job["data"]],LAB,job["name"],STABLE[job["data"]])
    if kind=="fixed":
        return train_fixed(MATS[job["data"]],LAB,job["name"],job["cols"])
    if kind=="r7":
        return train_r7(MATS,STABLE,LAB,job["name"])
    if kind=="r5":
        return train_r5(MATS,STABLE,LAB,job["name"],job["core"],job["extra"])
    raise KeyError(kind)

def stable_rank(qsel,family,cols):
    rows=[]; chosen={}; js=[]; to_stable=[]
    f=qsel[qsel.arm.str.startswith(family+".")].copy()
    for h in p.HS:
        for yr in range(2022,2027):
            ranks=[]; gains=[]; sets=[]
            for seed in SEEDS:
                g=f[(f.arm==f"{family}.{seed-SEEDS[0]}")&(f.h==h)&(f.year==yr)].set_index("feature").reindex(cols)
                assert g.gain.notna().all()
                gv=g.gain.to_numpy(float); ranks.append(rankdata(-gv,method="average")); gains.append(gv)
                sets.append(set(g.index[g.selected.eq(1)]))
            mr=np.mean(ranks,axis=0); mg=np.mean(gains,axis=0)
            order=np.lexsort((np.arange(len(cols)),-mg,mr)); ids=order[:20]; sel=set(np.array(cols)[ids])
            chosen[(h,yr)]=[cols[i] for i in ids]
            for i,c in enumerate(cols):
                rows.append(dict(family=family,h=h,year=yr,feature=c,mean_rank=float(mr[i]),mean_gain=float(mg[i]),selected=int(i in ids)))
            for a in range(20):
                for b in range(a+1,20):
                    js.append(len(sets[a]&sets[b])/len(sets[a]|sets[b]))
            for a in range(20):
                to_stable.append(len(sets[a]&sel)/len(sets[a]|sel))
    return chosen,rows,js,to_stable

def perf(r):
    nav=(1+r).cumprod(); return dict(n=len(r),net=float(nav.iloc[-1]-1),ann=float(nav.iloc[-1]**(252/len(r))-1),
        vol=float(r.std(ddof=1)*np.sqrt(252)),sharpe=float(r.mean()/r.std(ddof=1)*np.sqrt(252)),
        mdd=float((nav/nav.cummax().clip(lower=1)-1).min()))

def main():
    O.mkdir(exist_ok=True)
    assert SPEC["parent_strategy_sha256"]==sha(PARENT/"strategy.json")
    cert=json.loads((ROOT/"data_certificate.json").read_text())
    assert sha(q.SOURCE)==cert["actual_sha256"] and cert["data_id"]==SPEC["data_id"]
    model,style,rb,_=phase.prev.setup()
    dates,daily_raw,bars,votes,x15,_,groups,lab,_,_=phase.prev.load_inputs(style,rb)
    base=phase.build_h10_features(model,dates,x15,groups["base"])[0]["CORE15_NIGHT8"]; idx=base.index
    raw=pd.read_csv(q.SOURCE,parse_dates=["datetime"]); raw=raw[raw.datetime<=p.END+pd.Timedelta(hours=23)]
    real=q.regroup(raw,idx); same=q.extra(real); night=q.eight(real,base.columns[28:])
    fix0=pd.concat([base.iloc[:,:28],night],axis=1); fix4=fix0.join(same)
    assert len(base.columns)==36 and len(fix4.columns)==40 and same.shape==(len(idx),4)
    mats={"BASE":base,"FIX0":fix0,"FIX4":fix4,"SAME":same}
    mats["R5_BASE"]=pd.concat([base,same],axis=1)
    mats["R5_FIX0"]=pd.concat([fix0,same],axis=1)
    for i in range(20):
        noise=pd.DataFrame(np.random.default_rng(7100+i).normal(size=same.shape),index=idx,columns=COLS).where(same.notna())
        mats[f"NOISE_{i:02d}"]=noise
    for k in ("BASE","FIX0","FIX4","SAME"): mats[k].to_csv(O/f"input_{k.lower()}.csv.gz",index_label="signal_date",compression={"method":"gzip","mtime":0})
    pd.DataFrame({"family":["BASE"]*36+["FIX4"]*40,"feature":list(base.columns)+list(fix4.columns)}).to_csv(O/"columns.csv",index=False)
    qpred=pd.read_csv(PARENT/"results/predictions.csv.gz",parse_dates=["signal_date"])
    qsel=pd.read_csv(PARENT/"results/selection.csv.gz")
    # Stable selections from original-only feature pools, used by R4 and R5 core.
    STABLE={}; sr=[]; stab=[]
    for fam in ("BASE","FIX0","FIX4"):
        ch,rows,js,ts=stable_rank(qsel,fam,list(mats[fam].columns)); STABLE[fam]=ch; sr+=rows
        N=mats[fam].shape[1]; expected=(20*20/N)/(40-20*20/N)
        stab.append(dict(family=fam,feature_count=N,mean_pairwise_jaccard=float(np.mean(js)),min_pairwise=float(np.min(js)),
                         random_expected_jaccard=float(expected),mean_jaccard_original_to_stable=float(np.mean(ts))))
    save(pd.DataFrame(sr),"stable_selection.csv"); pd.DataFrame(stab).to_csv(O/"selection_stability.csv",index=False)
    jobs=[]
    for fam in ("BASE","FIX4"):
        for i,seed in enumerate(SEEDS):
            jobs.append(dict(kind="select",name=f"R1_{fam}_s{i:02d}",data=fam,cols=list(mats[fam].columns),seed=seed,sub=.9,col=1.))
    for fam in ("BASE","FIX0","FIX4"):
        for j,seed in enumerate(SEEDS[:2]):
            jobs.append(dict(kind="select",name=f"R2_{fam}_s{j}",data=fam,cols=list(mats[fam].columns),seed=seed,sub=1.,col=1.))
        jobs.append(dict(kind="r4",name=f"R4_{fam}",data=fam))
    inputs=[]
    for core in ("BASE","FIX0"):
        for h in p.HS:
            for yr in range(2022,2027):
                inputs.append(dict(core=core,arm=f"R5_{core}_CORE20",h=h,year=yr,features="|".join(STABLE[core][(h,yr)])))
                for tag,extra in [("ADD_all",COLS)]+[(f"ADD_{i}",[c]) for i,c in enumerate(COLS)]:
                    key=f"R5_{core}_{tag}"
                    # One job per arm trains all 20 folds, not one job per fold.
                    inputs.append(dict(core=core,arm=key,h=h,year=yr,features="|".join(STABLE[core][(h,yr)]+extra)))
    pd.DataFrame(inputs).to_csv(O/"fixed_variant_inputs.csv",index=False)
    for core in ("BASE","FIX0"):
        jobs.append(dict(kind="r5",name=f"R5_{core}_CORE20",core=core,extra=[]))
        for tag,extra in [("ADD_all",COLS)]+[(f"ADD_{i}",[c]) for i,c in enumerate(COLS)]:
            jobs.append(dict(kind="r5",name=f"R5_{core}_{tag}",core=core,extra=extra))
    r7names=[f"R7_{core}_{tag}" for core in ("BASE","FIX0") for tag in
             [f"N{i:02d}_C{j}" for i in range(20) for j in range(4)]+[f"ALL4_{i:02d}" for i in range(20)]]
    for name in r7names:
        jobs.append(dict(kind="r7",name=name))
    print("jobs",len(jobs),flush=True)
    out=[]
    with mp.get_context("spawn").Pool(6,initializer=init_worker,initargs=(mats,lab,STABLE)) as pool:
        for i,res in enumerate(pool.imap_unordered(worker,jobs),1):
            out.append(res)
            if i%20==0: print("done",i,flush=True)
    pred=pd.concat([pd.DataFrame(o[0]) for o in out],ignore_index=True)
    folds=pd.concat([pd.DataFrame(o[1]) for o in out],ignore_index=True)
    fixed_rows=pd.concat([pd.DataFrame(o[2]) for o in out if o[2] and isinstance(o[2],list) and o[2] and "column_order" in o[2][0]],ignore_index=True)
    assert (folds.max_label_end<folds.cutoff).all() and folds.train_n.min()>=100
    # R2 seed invariance.
    r2check={}
    for fam in ("BASE","FIX0","FIX4"):
        a=pred[pred.arm==f"R2_{fam}_s0"].set_index(["h","signal_date"]).prediction.sort_index()
        b=pred[pred.arm==f"R2_{fam}_s1"].set_index(["h","signal_date"]).prediction.sort_index()
        err=float((a-b).abs().max()); r2check[fam]=err; assert err<1e-12
    print("R2",r2check,flush=True)
    # Build model panels and predeclared ensembles.
    panels={k:g.pivot(index="signal_date",columns="h",values="prediction").sort_index() for k,g in pred.groupby("arm")}
    def average_source(names,outname,source):
        parts=[]
        for n in names:
            g=source[source.arm==n][["h","signal_date","prediction"]].copy(); assert len(g)==4792
            parts.append(g)
        z=pd.concat(parts).groupby(["signal_date","h"],as_index=False).prediction.mean(); z["arm"]=outname; z["clock"]="asof23"; z["group"]="base"; z["year"]=z.signal_date.dt.year
        panels[outname]=z.pivot(index="signal_date",columns="h",values="prediction").sort_index()
        return z
    extra=[]
    for fam in ("BASE","FIX4"):
        extra.append(average_source([f"R1_{fam}_s{i:02d}" for i in range(20)],f"R1_{fam}_AVG",pred))
    for fam in ("BASE","FIX0","FIX4"):
        extra.append(average_source([f"{fam}.{i}" for i in range(20)],f"R3_{fam}",qpred))
        panels[f"{fam}.0"]=qpred[qpred.arm==f"{fam}.0"].pivot(index="signal_date",columns="h",values="prediction").sort_index()
    pred_out=pred[["arm","clock","group","h","year","signal_date","prediction"]].copy()
    save(pd.concat([pred_out]+extra,ignore_index=True),"predictions.csv.gz")
    save(folds,"folds.csv"); save(fixed_rows,"r5_inputs_by_fold.csv")
    print("fitted",len(panels),flush=True)

    # Replay from raw forecasts through the frozen risk/target/ledger functions.
    route,budget,_=s.load_parent_artifacts(rb,dates,daily_raw,bars,votes)
    T=s.load_module(s.T1_CODE,"r17_t"); windows=SPEC["fixed"]["windows"]
    evalnames=[n for n in panels if not (n.startswith("R2_") and n.endswith("_s1"))]
    r6signals={"ORIG_BASE":"BASE.0","ORIG_FIX4":"FIX4.0","R1_BASE_AVG":"R1_BASE_AVG","R1_FIX4_AVG":"R1_FIX4_AVG",
               "R2_BASE":"R2_BASE_s0","R2_FIX0":"R2_FIX0_s0","R2_FIX4":"R2_FIX4_s0",
               "R3_BASE":"R3_BASE","R3_FIX0":"R3_FIX0","R3_FIX4":"R3_FIX4","R4_BASE":"R4_BASE","R4_FIX0":"R4_FIX0","R4_FIX4":"R4_FIX4"}
    ledgers=[]; target_small=[]
    for w,start in windows.items():
        pw=route.loc[start:p.END]; sd=T.sd_for(dates,pw); risk=budget.reindex(sd).fillna(0)
        scores={}
        for n in set(evalnames)|set(r6signals.values()):
            x=panels[n].loc[start[:4]:]; hst=x.shift().rolling(252,min_periods=63)
            scores[n]=((x-hst.mean())/hst.std(ddof=0).replace(0,np.nan)).mean(axis=1,skipna=False)
        def target_for(score,band):
            dirs=np.sign(score).where(score.abs()>band).ffill().fillna(0).reindex(sd).fillna(0)*(risk>0)
            sh=dirs.mul(risk,axis=0)
            shl=rb.ledger(pw,sh.to_frame("BASE"),"base")
            rr=shl.set_index("date").ret.astype(float).rolling(20).std()*np.sqrt(252)
            high=T.causal_high(rr,.8).reindex(sd).fillna(False).astype(float)
            return sh*(1-.5*high)
        targets={n:target_for(scores[n],.45) for n in evalnames}
        for sig,src in r6signals.items():
            if src not in targets: targets[src]=target_for(scores[src],.45)
            byband={b:target_for(scores[src],b) for b in BANDS}
            targets[f"R6_{sig}"]=sum(byband.values())/len(BANDS)
        tg=pd.DataFrame(targets,index=sd); assert tg.abs().le(1+1e-12).all().all()
        d=rb.ledger(pw,tg,"base"); d["window"]=w
        assert d.signal_date.lt(d.date).all() and d.lots.mod(1).eq(0).all()
        pre=d.groupby("strategy").equity.shift().fillna(rb.INITIAL)
        assert (d.equity-pre-d.overnight-d.intraday+d.fee).abs().max()<1e-6
        ledgers.append(d)
        for n in ["BASE.0","FIX4.0","R1_BASE_AVG","R1_FIX4_AVG","R2_BASE_s0","R2_FIX4_s0","R3_BASE","R3_FIX4","R4_BASE","R4_FIX4"]+[f"R6_{x}" for x in r6signals]:
            target_small.append(tg[n].rename("target").to_frame().assign(window=w,arm=n,date=sd))
        print("replayed",w,len(targets),flush=True)
    led=pd.concat(ledgers,ignore_index=True); save(led,"daily.csv.gz")
    save(pd.concat(target_small).rename_axis("signal_date").reset_index(),"key_targets.csv.gz")
    metrics=[]
    for (w,a),g in led.groupby(["window","strategy"]):
        metrics.append(dict(window=w,arm=a,**s.perf_group(g.sort_values("date"))))
    met=pd.DataFrame(metrics); save(met,"metrics.csv")
    # R1 paired seeds to original published seed predictions.
    qm=pd.read_csv(PARENT/"results/metrics.csv")
    orig=qm[(qm.scenario=="base")&qm.arm.isin(["BASE","FIX4"])][["window","arm","seed","sharpe","net"]]
    r1rows=[]; r1sum=[]
    for w in windows:
        for fam in ("BASE","FIX4"):
            o=orig[(orig.window==w)&(orig.arm==fam)].sort_values("seed").sharpe.to_numpy()
            z=met[(met.window==w)&met.arm.str.match(f"R1_{fam}_s[0-9]+$")].sort_values("arm").sharpe.to_numpy()
            assert len(o)==len(z)==20
            delta=z-o
            for i in range(20): r1rows.append(dict(window=w,family=fam,seed=i,orig=o[i],r1=z[i],delta=delta[i]))
            r1sum.append(dict(window=w,family=fam,n=20,mean_delta=delta.mean(),median_delta=np.median(delta),min_delta=delta.min(),max_delta=delta.max(),positive=int((delta>0).sum()),
                              orig_mean=o.mean(),r1_mean=z.mean(),r1_avg_sharpe=met[(met.window==w)&(met.arm==f"R1_{fam}_AVG")].sharpe.iloc[0],
                              orig_default=o[0],r1_default=z[0]))
    save(pd.DataFrame(r1rows),"r1_paired.csv"); save(pd.DataFrame(r1sum),"r1_summary.csv")
    # R3 distribution and R4 comparison.
    r3=[]; r4=[]
    for w in windows:
        for fam in ("BASE","FIX0","FIX4"):
            o=orig[(orig.window==w)&(orig.arm==fam)].sort_values("seed").sharpe.to_numpy() if fam!="FIX0" else qm[(qm.scenario=="base")&(qm.arm=="FIX0")&(qm.seed.between(0,19))&(qm.window==w)].sharpe.to_numpy()
            r3row=met[(met.window==w)&(met.arm==f"R3_{fam}")].iloc[0]
            r3.append(dict(window=w,family=fam,orig_mean=o.mean(),orig_median=np.median(o),orig_min=o.min(),orig_max=o.max(),orig_std=o.std(ddof=1),R3_sharpe=r3row.sharpe,R3_net=r3row.net,R3_mdd=r3row.mdd,R3_range_pct=float((o<r3row.sharpe).mean())))
            r4row=met[(met.window==w)&(met.arm==f"R4_{fam}")].iloc[0]
            r4.append(dict(window=w,family=fam,R3_sharpe=r3row.sharpe,R4_sharpe=r4row.sharpe,delta_sr=r4row.sharpe-r3row.sharpe,
                           R3_net=r3row.net,R4_net=r4row.net,delta_net=r4row.net-r3row.net,R3_mdd=r3row.mdd,R4_mdd=r4row.mdd,R3_turn=r3row.turnover_lots,R4_turn=r4row.turnover_lots))
    save(pd.DataFrame(r3),"r3_summary.csv"); save(pd.DataFrame(r4),"r4_summary.csv")
    # R5 actual additions vs each fixed core; R6 ensemble vs 0.45.
    r5=[]; r6=[]
    for w in windows:
        for core in ("BASE","FIX0"):
            b=met[(met.window==w)&(met.arm==f"R5_{core}_CORE20")].iloc[0]
            for tag in ["ADD_all"]+[f"ADD_{i}" for i in range(4)]:
                c=met[(met.window==w)&(met.arm==f"R5_{core}_{tag}")].iloc[0]
                r5.append(dict(window=w,core=core,addition=tag,base_sharpe=b.sharpe,cand_sharpe=c.sharpe,delta_sr=c.sharpe-b.sharpe,
                               base_net=b.net,cand_net=c.net,base_mdd=b.mdd,cand_mdd=c.mdd))
        for sig in r6signals:
            b=met[(met.window==w)&(met.arm==r6signals[sig])].iloc[0]; c=met[(met.window==w)&(met.arm==f"R6_{sig}")].iloc[0]
            r6.append(dict(window=w,signal=sig,base_sharpe=b.sharpe,ensemble_sharpe=c.sharpe,delta_sr=c.sharpe-b.sharpe,
                           base_net=b.net,ensemble_net=c.net,delta_net=c.net-b.net,base_mdd=b.mdd,ensemble_mdd=c.mdd))
    save(pd.DataFrame(r5),"r5_summary.csv"); save(pd.DataFrame(r6),"r6_summary.csv")
    # R7 equal-width noise distributions for every actual R5 addition.
    r7=[]; r7sum=[]
    for w in windows:
        for core in ("BASE","FIX0"):
            b=met[(met.window==w)&(met.arm==f"R5_{core}_CORE20")].sharpe.iloc[0]
            for tag in ["ADD_all"]+[f"ADD_{i}" for i in range(4)]:
                actual=met[(met.window==w)&(met.arm==f"R5_{core}_{tag}")].sharpe.iloc[0]-b
                if tag=="ADD_all":
                    names=[f"R7_{core}_ALL4_{i:02d}" for i in range(20)]
                else:
                    names=[f"R7_{core}_N{i:02d}_C{j}" for i in range(20) for j in range(4)]
                vals=met[(met.window==w)&met.arm.isin(names)].set_index("arm").sharpe.reindex(names).to_numpy()-b
                for n,v in zip(names,vals): r7.append(dict(window=w,core=core,addition=tag,control=n,delta_sr=v))
                r7sum.append(dict(window=w,core=core,addition=tag,actual_delta=actual,n=len(vals),noise_mean=vals.mean(),noise_median=np.median(vals),
                                  noise_q95=np.quantile(vals,.95),noise_max=vals.max(),percentile_below=float((vals<actual).mean()),
                                  empirical_p=float((1+(vals>=actual).sum())/(len(vals)+1)),pass_window=bool(actual>np.quantile(vals,.95))))
    save(pd.DataFrame(r7),"r7_noise.csv"); r7s=pd.DataFrame(r7sum)
    save(r7s,"r7_summary.csv"); save(r7s.groupby(["core","addition"]).pass_window.all().reset_index(name="pass_both"),"r7_verdict.csv")
    # Model rank IC at all horizons for key signals.
    labs=pd.read_csv(phase.prev.LABELS,parse_dates=["signal_date","label_end"])
    ics=[]
    key=["BASE.0","FIX4.0","R1_BASE_AVG","R1_FIX4_AVG","R2_BASE_s0","R2_FIX0_s0","R2_FIX4_s0","R3_BASE","R3_FIX0","R3_FIX4","R4_BASE","R4_FIX0","R4_FIX4"]
    for n in key:
        for h in p.HS:
            y=labs[(labs.h==h)&(labs.label_end<=p.END)&labs.signal_date.between("2022-04-12",p.END)].set_index("signal_date").net.dropna()
            x=panels[n][h].reindex(y.index); ics.append(dict(arm=n,h=h,n=len(y),rankic=x.corr(y,method="spearman")))
    save(pd.DataFrame(ics),"rankic.csv")
    pre=led.groupby(["window","strategy"]).equity.shift().fillna(rb.INITIAL)
    max_res=float((led.equity-pre-led.overnight-led.intraday+led.fee).abs().max())
    valid=dict(strategy_sha256=sha(ROOT/"strategy.json"),code_sha_now=sha(Path(__file__)),r2_seed_invariance=r2check,
               trained_prediction_rows=len(pred),models_in_raw_configs=len(panels),ledger_rows=len(led),mature_folds=len(folds),
               accounting_max_residual=max_res,
               same_data_timing="inherits parent raw-input checks and frozen complete-bar mapping",live="BLOCKED",independent_forward="NOT_RUN")
    (ROOT/"validation.json").write_text(json.dumps(valid,indent=2))
    print(met[met.arm.isin(key)|met.arm.str.startswith("R5_")|met.arm.str.startswith("R6_")][["window","arm","net","ann","sharpe","mdd"]].to_string(index=False),flush=True)
    print(pd.read_csv(O/"r1_summary.csv").to_string(index=False)); print(pd.read_csv(O/"r4_summary.csv").to_string(index=False)); print(r7s.to_string(index=False)); print(pd.DataFrame(r6).to_string(index=False),flush=True)

if __name__=="__main__":
    main()
