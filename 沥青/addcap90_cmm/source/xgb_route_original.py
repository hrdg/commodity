from pathlib import Path
import hashlib
import importlib.util
import json
import os
import platform
import sys

sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT/"results/xgb"
STYLE = RUNS/"asphalt_mix4_style_v1"
sys.path.insert(0, str(RUNS/"asphalt_h60_18m_preflight_v1/code"))
import model as m
rb = m.rb
spec = importlib.util.spec_from_file_location("parent_style", STYLE/"code/run.py")
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
HORIZONS = (30,35,40,50)
GROUPS = ("base","Q","T","S","all")
WINDOWS = {"early":"2022-04-13","legacy":"2023-04-17"}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def input_check():
    strategy = ROOT/"strategy.json"
    assert digest(strategy) == "a4fbc64b320de61ae081c7a46a3fc65716a8abe76bc4e40895cc984e953fd6de"
    st = json.loads(strategy.read_text())
    cert = ROOT/st["certificate"]
    data = json.loads(cert.read_text())
    assert data["data_id"] == "BU4-20261216"
    assert data["decision"]["certified_for"] == ["historical_diagnostic_only"]
    assert "live" in data["decision"]["not_certified_for"]
    parent = STYLE/"results/validation.json"
    labels = RUNS/"asphalt_ledger6_v1/results/labels/labels.csv"
    expected = {ROOT/"protocol.md":st["sha256"]["protocol"],ROOT/"PRE_REPRO.md":st["sha256"]["pre"],
                parent:st["sha256"]["parent_validation"],labels:st["sha256"]["labels"],
                RUNS/"asphalt_h60_18m_preflight_v1/code/model.py":"b3c7794d1afd605ddb28fff7e34941f6805c895cb0c561c3bd6efa81844f8936",
                RUNS/"asphalt_ledger_follow4_v1/code/window.py":"9048f2a8255bdd8badfa9260b695c07cffe38a8d2d4707e5e57740fca3f1945c"}
    parent_hash = json.loads(parent.read_text())["sha256"]
    for p in rb.FILES+[Path(rb.__file__),STYLE/"code/run.py",
                       STYLE/"results/daily.csv",STYLE/"results/market.csv",
                       RUNS/"asphalt_mix4_calibration_v1/results/blend/daily.csv",
                       RUNS/"asphalt_ledger_follow4_v1/results/window/predictions.csv",
                       RUNS/"asphalt_mix4_exit_first_v1/results/predictions.csv"]:
        expected[p] = parent_hash[str(p)]
    for p, h in expected.items():
        assert digest(p) == h,(p,digest(p),h)
    return strategy,cert,labels,expected


def feature_panel(dates,daily,ep):
    pm = ep.at_time("15:00")
    assert pm.index.normalize().equals(dates)
    close,volume = pm.close.set_axis(dates),pm.volume.set_axis(dates)
    raw = m.features(close,volume)
    frame = style.market(dates,daily)
    active = daily[(daily.volume>0)&(daily.close>0)&(daily.hold>0)].copy()
    totals = daily.groupby("date")[["hold","volume"]].sum().reindex(dates)
    max_hold = active.groupby("date").hold.max().reindex(dates)
    turnover = (daily.close*daily.volume*10).groupby(daily.date).sum().reindex(dates).replace(0,np.nan)
    oi = totals.hold.where(totals.hold.gt(0))
    q = pd.DataFrame({f"q_oi_logdiff_{n}":np.log(oi/oi.shift(n)) for n in (1,5,20)})
    q["q_volume_oi"] = totals.volume/oi
    q["q_leader_share"] = max_hold/oi
    q["q_amihud20"] = (frame.r.abs()/turnover*1e8).rolling(20,min_periods=20).mean()
    price = daily.pivot(index="date",columns="contract",values="close").reindex(dates)
    near_idx = price.columns.get_indexer(frame.near)
    far_idx = price.columns.get_indexer(frame.far)
    arr = price.to_numpy()
    near = pd.Series(np.where(near_idx>=0,arr[np.arange(len(dates)),near_idx],np.nan),index=dates)
    far = pd.Series(np.where(far_idx>=0,arr[np.arange(len(dates)),far_idx],np.nan),index=dates)
    proxy = near/close-1
    t = pd.DataFrame(dict(t_spread=near-far,t_carry=frame.curve,t_proxy=proxy,
                          t_proxy_diff5=proxy.diff(5),t_proxy_diff22=proxy.diff(22)))
    s = pd.DataFrame({f"s_skew_{n}":frame.r.rolling(n,min_periods=n).skew() for n in (20,60)})
    result = pd.concat([raw,q,t,s],axis=1).replace([np.inf,-np.inf],np.nan)
    assert raw.shape[1] == 28 and result.columns.is_unique
    return result,dict(base=list(raw.columns),Q=list(raw.columns)+list(q.columns),
                       T=list(raw.columns)+list(t.columns),S=list(raw.columns)+list(s.columns),
                       all=list(result.columns))


def train(dates,x,labels,features):
    test_dates = dates[dates.year>=2022]
    predictions,folds,selected,fold_index = [],[],[],[]
    for group in GROUPS:
        names = features[group]
        for h in HORIZONS:
            lab = labels[labels.h.eq(h)].set_index("signal_date").sort_index()
            for year in range(2022,2027):
                cut = pd.Timestamp(year,1,1)
                lower = max(lab.index.min(),cut-pd.DateOffset(months=18))
                mask = (lab.index>=lower)&(lab.index<cut)&lab.label_end.lt(cut)&lab.net.notna()
                y = lab.loc[mask,"net"]
                test = test_dates[test_dates.year==year]
                assert len(y)>=100 and lab.loc[mask,"label_end"].max()<cut and len(test)
                imputer = SimpleImputer(strategy="median",keep_empty_features=True)
                a,b = imputer.fit_transform(x.loc[y.index,names]),imputer.transform(x.loc[test,names])
                first=m.model().fit(a,y.to_numpy())
                gain=first.get_booster().get_score(importance_type="gain")
                ids=np.argsort([-gain.get(f"f{i}",0.) for i in range(len(names))],kind="stable")[:20]
                model=m.model().fit(a[:,ids],y.to_numpy())
                predicted=model.predict(b[:,ids]).astype(float)
                predictions.extend(dict(group=group,h=h,year=year,signal_date=d,prediction=p) for d,p in zip(test,predicted))
                folds.append(dict(group=group,h=h,year=year,cutoff=cut,requested_lower=cut-pd.DateOffset(months=18),
                                  actual_lower=y.index.min(),train_n=len(y),last_label_end=lab.loc[mask,"label_end"].max(),
                                  truncated=lab.index.min()>cut-pd.DateOffset(months=18),test_n=len(test),
                                  feature_n=len(names),first_rounds=first.get_booster().num_boosted_rounds(),
                                  final_rounds=model.get_booster().num_boosted_rounds()))
                selected.extend(dict(group=group,h=h,year=year,rank=i+1,feature=names[j],
                                     gain=gain.get(f"f{j}",0.)) for i,j in enumerate(ids))
                fold_index.extend(dict(group=group,h=h,year=year,signal_date=dt,label_end=lab.loc[dt,"label_end"],
                                       label=val) for dt,val in y.items())
            print(f"trained {group} h={h}",flush=True)
    return pd.DataFrame(predictions),pd.DataFrame(folds),pd.DataFrame(selected),pd.DataFrame(fold_index)


def score(pred,window,group):
    p=pred[pred.group.eq(group)].copy()
    if window=="legacy":
        p=p[p.signal_date.dt.year.ge(2023)]
    p["strategy"]="net_"+p.h.astype(str)+"_18"
    return style.original_scores(p[["signal_date","strategy","prediction"]])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    strategy,cert,labels_path,inputs=input_check()
    dates,daily,bars,votes=rb.load()
    ep=pd.read_csv(rb.FILES[3],parse_dates=["datetime"]).set_index("datetime")
    labels=pd.read_csv(labels_path,parse_dates=["signal_date","label_end"])
    assert not labels.duplicated(["signal_date","h"]).any()
    x,groups=feature_panel(dates,daily,ep)
    cutoff=pd.Timestamp("2025-06-30")
    xc,gc=feature_panel(dates[dates<=cutoff],daily[daily.date.le(cutoff)],ep.loc[:cutoff+pd.Timedelta(hours=23)])
    assert groups==gc
    pd.testing.assert_frame_equal(x.loc[:cutoff],xc)
    modified=daily.copy()
    modified[["close","hold","volume"]]=modified[["close","hold","volume"]].astype(float)
    modified.loc[modified.date.gt(cutoff),["close","hold","volume"]]*=1.41
    altered=ep.copy()
    altered[["close","volume"]]=altered[["close","volume"]].astype(float)
    altered.loc[altered.index.normalize()>cutoff,["close","volume"]]*=1.41
    xp,_=feature_panel(dates,modified,altered)
    pd.testing.assert_frame_equal(x.loc[:cutoff],xp.loc[:cutoff])
    original = pd.read_csv(STYLE/"results/market.csv",parse_dates=["signal_date"]).set_index("signal_date")
    market=style.market(dates,daily)
    np.testing.assert_allclose(market.r,original.r,equal_nan=True,atol=1e-12)
    predictions,folds,selected,fold_index=train(dates,x,labels,groups)
    assert folds.first_rounds.eq(120).all() and folds.final_rounds.eq(120).all()
    assert len(folds)==100 and (folds.last_label_end<folds.cutoff).all()
    parent_early=pd.read_csv(RUNS/"asphalt_mix4_exit_first_v1/results/predictions.csv",parse_dates=["signal_date"])
    base=predictions[predictions.group.eq("base")].copy()
    base["strategy"]="net_"+base.h.astype(str)+"_18"
    merged=base.merge(parent_early,on=["signal_date","strategy"],validate="1:1",suffixes=("","_old"))
    assert len(merged)==len(base)
    pred_error=float(np.max(np.abs(merged.prediction-merged.prediction_old)))
    assert pred_error<1e-8
    scores={}; dirs={}
    for w in WINDOWS:
        for group in GROUPS:
            scores[w,group]=score(predictions,w,group)
            dirs[w,group]=style.directions(scores[w,group])
            sub=predictions[predictions.signal_date.le(cutoff)]
            pd.testing.assert_frame_equal(scores[w,group].loc[:cutoff],score(sub,w,group))
    test=pd.DataFrame({n:[.45,.46,-.45,-.46] for n in ("A","B","score")})
    assert style.directions(test).A_45.tolist()==[0,1,1,-1]
    path,baseweight=rb.setup(dates,daily,votes)
    path=rb.executions(path,bars)
    all_d,all_paths,all_weights=[],[],[]
    for window,start in WINDOWS.items():
        p=path.loc[start:"2026-12-16"]
        sd=dates[dates.get_loc(p.index[0])-2:dates.get_loc(p.index[-1])]
        weights=baseweight.reindex(sd)[["BH","Long15"]].copy()
        for group in GROUPS:
            for mode in ("A","B","score"):
                weights[f"{group}_{mode}"]=dirs[window,group][f"{mode}_45"].reindex(sd)*weights.Long15
        assert weights.notna().all().all() and len(weights)==len(p)+1
        for scenario in ("base","double","delay"):
            all_d.append(rb.ledger(p,weights,scenario).assign(window=window))
        all_paths.append(p.reset_index(names="date").assign(window=window))
        all_weights.append(weights.reset_index(names="signal_date").assign(window=window))
    d=pd.concat(all_d,ignore_index=True)
    paths=pd.concat(all_paths,ignore_index=True)
    weights=pd.concat(all_weights,ignore_index=True)
    prev=d.groupby(["window","scenario","strategy"]).equity.shift().fillna(rb.INITIAL)
    d["gross_ret"]=(d.overnight+d.intraday)/prev
    d["fee_ret"]=d.fee/prev
    assert np.allclose(d.gross_ret-d.fee_ret,d.ret,atol=1e-14,rtol=0)
    residual=float((d.equity-prev-d.overnight-d.intraday+d.fee).abs().max())
    assert residual<1e-6 and d.lots.mod(1).eq(0).all() and (d.signal_date<d.date).all()
    r=d.merge(paths,on=["window","date"],validate="m:1",suffixes=("","_path"))
    q=d.groupby(["window","scenario","strategy"]).lots.shift().fillna(0)
    roll=d.groupby(["window","scenario","strategy"]).contract.shift().ne(d.contract)
    out=np.where(roll,q.abs(),0); inside=(d.lots-q.where(~roll,0)).abs()
    fees=10*np.where(d.scenario.eq("double"),2.,1.)*(out*(1+.000051*r.old_px)+inside*(1+.000051*r.new_px))
    fee_error=float(np.max(np.abs(fees-d.fee)))
    assert fee_error<1e-6
    d["turnover"]=10*(out*r.old_px+inside*r.new_px)/prev
    archived=pd.read_csv(STYLE/"results/daily.csv",parse_dates=["date","signal_date"])
    repro={}
    for window in WINDOWS:
        for mode in ("A","B","score"):
            a=archived[archived.window.eq(window)&archived.strategy.eq(f"{mode}_45")].sort_values(["scenario","date"]).reset_index(drop=True)
            b=d[d.window.eq(window)&d.strategy.eq(f"base_{mode}")].sort_values(["scenario","date"]).reset_index(drop=True)
            for col in ("scenario","date","signal_date","contract","lots"):
                assert a[col].equals(b[col]),(window,mode,col)
            assert np.array_equal(np.sign(a.target),np.sign(b.target))
            err=float(np.max(np.abs(a.equity-b.equity))/rb.INITIAL)
            assert err<1e-8
            repro[f"{window}_{mode}"]=err
    smoke_path=path.loc["2023-04-17":"2023-05-05"]
    smoke_sd=dates[dates.get_loc(smoke_path.index[0])-2:dates.get_loc(smoke_path.index[-1])]
    smoke=weights[weights.window.eq("legacy")].set_index("signal_date").reindex(smoke_sd).drop(columns="window")
    one=rb.ledger(smoke_path,smoke,"base")
    pd.testing.assert_frame_equal(one,rb.ledger(smoke_path,smoke,"base"))
    summary=[]
    for (window,scenario,name),g in d.groupby(["window","scenario","strategy"]):
        mid=len(g)//2
        for period,f in [("full",g),("first_half",g.iloc[:mid]),("second_half",g.iloc[mid:]),
                         ("omit2025",g[g.date.dt.year.ne(2025)]),*g.groupby(g.date.dt.year)]:
            summary.append(dict(window=window,scenario=scenario,strategy=name,period=str(period),
                                **rb.perf(f),fee_ret_sum=f.fee_ret.sum(),gross_ret_sum=f.gross_ret.sum(),
                                turnover=f.turnover.sum(),traded_lots=int(f.traded_lots.sum()),
                                long_days=int(f.lots.gt(0).sum()),short_days=int(f.lots.lt(0).sum()),
                                flat_days=int(f.lots.eq(0).sum()),longest_lots=style.longest(f.lots),
                                **style.segment_stats(f)))
    summary=pd.DataFrame(summary)
    full=summary[summary.period.eq("full")].set_index(["window","scenario","strategy"])
    flags=[]
    for window in WINDOWS:
        for group in GROUPS[1:]:
            for mode in ("A","B","score"):
                name=f"{group}_{mode}"; ref=f"base_{mode}"
                a,b=full.loc[(window,"base",name)],full.loc[(window,"base",ref)]
                flags.append(dict(window=window,strategy=name,reference=ref,annual=a.ann>b.ann,
                                  sharpe=a.sharpe>b.sharpe,mdd=a.mdd>=b.mdd,
                                  double=full.loc[(window,"double",name),"ann"]>=full.loc[(window,"double",ref),"ann"],
                                  delay=full.loc[(window,"delay",name),"ann"]>=full.loc[(window,"delay",ref),"ann"]))
    decisions=pd.DataFrame(flags)
    decisions["window_pass"]=decisions[["annual","sharpe","mdd","double","delay"]].all(axis=1)
    decisions["both_windows_pass"]=decisions.groupby("strategy").window_pass.transform("all")
    paired=[]
    for window in WINDOWS:
        ret=d[d.window.eq(window)&d.scenario.eq("base")].pivot(index="date",columns="strategy",values="ret")
        names=[f"{g}_{mode}" for g in GROUPS[1:] for mode in ("A","B","score")]
        delta=np.column_stack([(ret[n]-ret["base_"+n.split("_")[1]]).to_numpy() for n in names])
        rng=np.random.default_rng(20261217)
        for block in (60,120):
            starts=rng.integers(len(delta),size=(2000,int(np.ceil(len(delta)/block))))
            observed=delta.mean(axis=0)*252
            samples=np.empty((2000,len(names)))
            for i in range(0,2000,100):
                ix=(starts[i:i+100,:,None]+np.arange(block)).reshape(-1,starts.shape[1]*block)[:,:len(delta)]%len(delta)
                samples[i:i+100]=delta[ix].mean(axis=1)*252
            crit=np.quantile(np.max(np.abs(samples-observed),axis=1),.95)
            for j,name in enumerate(names):
                lo,hi=np.quantile(samples[:,j],[.025,.975])
                paired.append(dict(window=window,strategy=name,block=block,estimate=observed[j],low=lo,high=hi,
                                   simultaneous_low=observed[j]-crit,simultaneous_high=observed[j]+crit,critical=crit))
    paired=pd.DataFrame(paired)
    decisions["statistical_support"]=decisions.strategy.map(paired.groupby("strategy").simultaneous_low.min().gt(0))
    decisions["historical_support"]=decisions.both_windows_pass & decisions.statistical_support
    feature_ic=[]
    for h in HORIZONS:
        lab=labels[labels.h.eq(h)].set_index("signal_date")
        lab=lab[lab.label_end.le(pd.Timestamp("2026-12-16"))]
        joined=x.join(lab[["net"]],how="inner")
        for name in x.columns:
            z=joined[[name,"net"]].dropna()
            feature_ic.append(dict(h=h,feature=name,eligible=len(joined),n=len(z),missing=len(joined)-len(z),
                                   rank_ic=z[name].corr(z.net,method="spearman")))
    prediction_ic=[]
    for (group,h),p in predictions.groupby(["group","h"]):
        lab=labels[labels.h.eq(h)&labels.label_end.le(pd.Timestamp("2026-12-16"))][["signal_date","net"]]
        z=p.merge(lab,on="signal_date",how="inner").dropna(subset=["prediction","net"])
        for period,frame in [("full",z),*z.groupby("year")]:
            prediction_ic.append(dict(group=group,h=h,period=str(period),n=len(frame),
                                      rank_ic=frame.prediction.corr(frame.net,method="spearman")))
    outputs=dict(features=x.reset_index(names="signal_date"),predictions=predictions,folds=folds,selected=selected,
                 fold_index=fold_index,weights=weights,path=paths,daily=d,summary=summary,
                 decisions=decisions,paired=paired,feature_ic=pd.DataFrame(feature_ic),prediction_ic=pd.DataFrame(prediction_ic),
                 scores=pd.concat([v.assign(window=w,group=g).reset_index(names="signal_date") for (w,g),v in scores.items()]))
    for name,frame in outputs.items():
        frame.to_csv(OUT/f"{name}.csv",index=False)
    validation=dict(command=f"{sys.executable} {Path(__file__)}",python=platform.python_version(),numpy=np.__version__,
                    pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,
                    scope="historical_diagnostic_only",data_id="BU4-20261216",folds=len(folds),
                    train_maturity="PASS",feature_cut_and_perturb="PASS 2025-06-30",
                    score_cut="PASS, model fold predictions frozen",strict_boundary="PASS",smoke_repeat="PASS",
                    base_prediction_max_error=pred_error,base_reproduction_normalized_equity=repro,
                    ledger_residual=residual,fee_error=fee_error,integer_lots="PASS",
                    segment_note="compounded daily net returns over contiguous same nonzero actual lot direction, not trade-level; boundary segments censored",
                    bootstrap="2000 circular paired draws per block/window, 60/120 days, seed 20261217; maximum centered absolute deviation across 12 comparisons",
                    pit="BLOCKED",independent_oos="NOT_RUN",fills_and_margin="NOT_RUN",future_profit="NOT_ASSESSED",
                    sha256={str(p):digest(p) for p in [strategy,cert,*inputs,Path(__file__),*sorted(OUT.glob("*.csv"))]})
    (OUT/"validation.json").write_text(json.dumps(validation,indent=2,ensure_ascii=False))
    print(json.dumps(validation,indent=2,ensure_ascii=False),flush=True)
    print("\nDECISIONS\n"+decisions.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
