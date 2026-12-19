from pathlib import Path
import hashlib
import json
import os
import platform
import sys

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT.parent
PARENT=RUNS/"asphalt_priority5_v1/results/mapping"
OUT=ROOT/"results"
sys.path.insert(0,str(RUNS/"asphalt_bu_risk_budget_v1/code"))
import run as rb
WINDOWS={"early":"2022-04-13","legacy":"2023-04-17"}
CANDIDATES=("half_conflict","flat_conflict","strong_half","causal_half")
END=pd.Timestamp("2026-12-16")
CUT=pd.Timestamp("2025-06-30")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    spec=ROOT/"strategy.json"
    assert digest(spec)=="9aa9efdf7e2d6eaee34ba1733a4cadfc861c8bc9caa5fe22af78e8bed5662b73"
    st=json.loads(spec.read_text())
    cert=ROOT/st["certificate"]
    c=json.loads(cert.read_text())
    assert c["data_id"]==st["data_id"] and c["decision"]["certified_for"]==["historical_diagnostic_only"]
    assert "live" in c["decision"]["not_certified_for"]
    assert c["coverage"]["universe"]=="BU" and c["coverage"]["timezone"]=="Asia/Shanghai"
    assert pd.Timestamp(c["coverage"]["start"])<=pd.Timestamp("2022-01-04")
    assert pd.Timestamp(c["coverage"]["end"])>=END
    assert set(["contract","date","signal_date","open","close","volume","hold","prediction","target"]).issubset(c["coverage"]["fields"])
    pv=PARENT/"validation.json"
    expected={ROOT/"PRE_REPRO.md":st["hashes"]["pre"],ROOT/"protocol.md":st["hashes"]["protocol"],
              pv:st["hashes"]["parent_validation"]}
    assert digest(pv)==expected[pv]
    parent=json.loads(pv.read_text())["sha256"]
    for p in [PARENT/"state.csv",PARENT/"daily.csv",PARENT/"path.csv",Path(rb.__file__),*rb.FILES]:
        expected[p]=parent[str(p)]
    for p,h in expected.items():
        assert digest(p)==h,(p,digest(p),h)
    return spec,cert,expected


def open_labels(path):
    p=path.copy()
    assert p.index.is_unique and p["asof"].is_unique
    entry=pd.Series(p.index,index=p.index)
    exit_date=entry.shift(-1)
    same_old=p.contract.shift(-1).notna()
    valid=(p.new_px.gt(0)&p.new_vol.gt(0)&p.old_px.shift(-1).gt(0)&p.old_vol.shift(-1).gt(0)&same_old)
    result=pd.DataFrame(dict(signal_date=p["asof"],entry_time=entry+pd.Timedelta(hours=9,minutes=15),
                             exit_time=exit_date+pd.Timedelta(hours=9,minutes=15),
                             entry_contract=p.contract,entry_price=p.new_px,
                             exit_price=p.old_px.shift(-1),valid=valid,
                             long_return=(p.old_px.shift(-1)/p.new_px-1).where(valid)))
    result=result.set_index("signal_date")
    assert (result.entry_time.dropna().dt.normalize()>result.entry_time.dropna().index).all()
    assert (result.exit_time.dropna()>result.entry_time[result.exit_time.notna()]).all()
    return result


def calculate(state,path):
    b=state[state.group.eq("base")].set_index("signal_date").sort_index()
    e=state[state.group.eq("T")].set_index("signal_date").sort_index()
    assert b.index.is_unique and b.index.equals(e.index)
    idx=b.index
    d=b.original_score
    enhanced=e.original_score
    valid=d.notna()&enhanced.notna()
    conflict=valid&(d*enhanced<0)
    labels=open_labels(path).reindex(idx)
    signed=(labels.long_return*d).where(conflict)
    counts=[]; means=[]; recent=[]; oldest=[]; first=[]; missing=[]
    for i,day in enumerate(idx):
        sample=signed.iloc[max(0,i-252):max(0,i-1)]
        matured=labels.exit_time.reindex(sample.index)
        decision=day+pd.Timedelta(hours=15)
        available=sample.notna()&matured.notna()&matured.lt(decision)
        values=sample[available]
        ts=matured[available]
        counts.append(len(values))
        means.append(values.mean() if len(values) else np.nan)
        recent.append(ts.max() if len(ts) else pd.NaT)
        oldest.append(sample.index.min() if len(sample) else pd.NaT)
        first.append(values.index.min() if len(values) else pd.NaT)
        missing.append(int((conflict.reindex(sample.index)&sample.isna()&matured.notna()&matured.lt(decision)).sum()))
    out=pd.DataFrame(index=idx)
    out["D"]=d; out["E"]=enhanced; out["Z_T"]=e.Z
    out["missing_direction"]=~valid
    out["no_direction"]=valid&(d.eq(0)|enhanced.eq(0))
    out["conflict"]=conflict
    out["strong"]=e.Z.abs().gt(.45)&e.Z.notna()
    out["sample_count"]=counts; out["sample_mean"]=means; out["recent_mature_time"]=recent
    out["sample_calendar_start"]=oldest; out["first_sample_signal"]=first; out["mature_missing_count"]=missing
    out["half_trigger"]=(out.sample_count>=20)&(out.sample_mean<0)
    out["base_ref"]=d.fillna(0)
    out["enhanced_ref"]=enhanced.fillna(0)
    out["half_all"]=.5*out.base_ref
    out["half_conflict"]=out.base_ref*(1-.5*conflict)
    out["flat_conflict"]=out.base_ref*(1-conflict)
    out["strong_half"]=out.base_ref*(1-.5*(conflict&out.strong))
    out["causal_half"]=out.base_ref*(1-.5*(conflict&out.half_trigger))
    for n in (63,126):
        out[f"lag_{n}"]=out.base_ref*(1-.5*conflict.shift(n,fill_value=False))
        out[f"circular_{n}"]=out.base_ref*(1-.5*np.roll(conflict.to_numpy(),n))
    out=out.join(labels.add_prefix("label_"))
    assert (out.recent_mature_time.dropna()<out.recent_mature_time.dropna().index+pd.Timedelta(hours=15)).all()
    return out


def performance(g):
    r=g.ret; nav=(1+r).cumprod(); sd=r.std()
    return dict(net=nav.iloc[-1]-1,ann=nav.iloc[-1]**(252/len(g))-1,vol=sd*np.sqrt(252),
                sharpe=np.sqrt(252)*r.mean()/sd if sd else np.nan,mdd=(nav/nav.cummax().clip(lower=1)-1).min(),
                exposure=g.exposure.abs().mean(),fee=g.fee.sum(),fee_ret=g.fee_ret.sum(),
                gross_ret=g.gross_ret.sum(),turnover=g.turnover.sum(),trade_days=int(g.traded_lots.gt(0).sum()),
                traded_lots=int(g.traded_lots.sum()))


def fixtures():
    d=pd.to_datetime(["2022-01-03","2022-01-04","2022-01-05","2022-01-06"])
    state=pd.concat([pd.DataFrame(dict(signal_date=d,group="base",original_score=[1,1,0,-1],Z=[1]*4)),
                     pd.DataFrame(dict(signal_date=d,group="T",original_score=[-1,1,-1,1],Z=[.45,.46,.5,np.nan]))])
    p=pd.DataFrame(dict(asof=d[:3],contract=["b","b","c"],new_px=[100,105,120],new_vol=[1,1,1],
                        old_px=[100,110,90],old_vol=[1,1,1]),index=pd.to_datetime(["2022-01-04","2022-01-05","2022-01-06"]))
    x=calculate(state,p)
    assert x.conflict.tolist()==[True,False,False,True]
    assert x.strong_half.tolist()==[1,1,0,-1]
    assert x.half_conflict.tolist()==[.5,1,0,-.5]
    assert x.sample_count.tolist()==[0,0,1,1] and not x.half_trigger.any()
    assert np.isclose(x.label_long_return.iloc[0],.1) and np.isclose(x.label_long_return.iloc[1],90/105-1)
    assert x.label_exit_time.iloc[0]==pd.Timestamp("2022-01-05 09:15")
    assert pd.isna(x.label_long_return.iloc[2])
    np.testing.assert_allclose(x.lag_63,x.base_ref)
    assert np.array_equal(np.roll(np.array([0,1,0,1]),4),[0,1,0,1])
    many=pd.bdate_range("2023-01-02",periods=30)
    s=pd.concat([pd.DataFrame(dict(signal_date=many,group="base",original_score=1.,Z=1.)),
                 pd.DataFrame(dict(signal_date=many,group="T",original_score=-1.,Z=-1.))])
    bars=pd.DataFrame(dict(asof=many[:-1],contract="b",new_px=100.,new_vol=1.,
                           old_px=99.,old_vol=1.),index=many[1:])
    y=calculate(s,bars)
    assert y.sample_count.iloc[20]==19 and not y.half_trigger.iloc[20]
    assert y.sample_count.iloc[21]==20 and y.half_trigger.iloc[21] and y.causal_half.iloc[21]==.5
    assert y.recent_mature_time.iloc[21]==many[21]+pd.Timedelta(hours=9,minutes=15)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    spec,cert,inputs=verify()
    fixtures()
    state=pd.read_csv(PARENT/"state.csv",parse_dates=["signal_date"])
    old=pd.read_csv(PARENT/"daily.csv",parse_dates=["date","signal_date"])
    oldpath=pd.read_csv(PARENT/"path.csv",parse_dates=["date","asof"])
    dates,daily,bars,votes=rb.load()
    path,base=rb.setup(dates,daily,votes); path=rb.executions(path,bars)
    cutdates=dates[dates<=CUT]
    cp,cb=rb.setup(cutdates,daily[daily.date.le(CUT)],votes[votes.index<=CUT])
    cp=rb.executions(cp,bars[bars.date.le(CUT)])
    pd.testing.assert_frame_equal(path.loc[:CUT],cp)
    modified=daily.copy()
    modified[["close","hold","volume"]]=modified[["close","hold","volume"]].astype(float)
    modified.loc[modified.date.gt(CUT),["close","hold","volume"]]*=1.31
    bp=bars.copy()
    for col in ("open","close","volume"):
        bp[col]=bp[col].astype(float)
        bp.loc[bp.date.gt(CUT),col]*=1.31
    altered_path,altered_base=rb.setup(dates,modified,votes)
    altered_path=rb.executions(altered_path,bp)
    pd.testing.assert_frame_equal(path.loc[:CUT],altered_path.loc[:CUT])
    all_state=[]; all_weights=[]; all_path=[]; ledger=[]
    for window,start in WINDOWS.items():
        st=state[state.window.eq(window)].copy()
        result=calculate(st,path)
        assert result.index.equals(dates[(dates>=result.index[0])&(dates<=result.index[-1])])
        short=calculate(st[st.signal_date.le(CUT)],cp)
        causal_cols=[c for c in result if not c.startswith("circular_") and not c.startswith("label_")]
        pd.testing.assert_frame_equal(result.loc[:CUT,causal_cols],short[causal_cols])
        pert=calculate(st,altered_path)
        pd.testing.assert_frame_equal(result.loc[:CUT,causal_cols],pert.loc[:CUT,causal_cols])
        pertstate=st.copy()
        pertstate.loc[pertstate.signal_date.gt(CUT),"original_score"]*=-1
        pertstate.loc[pertstate.signal_date.gt(CUT),"Z"]*=7
        changes=calculate(pertstate,path)
        pd.testing.assert_frame_equal(result.loc[:CUT,causal_cols],changes.loc[:CUT,causal_cols])
        p=path.loc[start:END]
        ref=oldpath[oldpath.window.eq(window)].set_index("date").drop(columns="window")
        pd.testing.assert_frame_equal(p,ref,check_exact=False,atol=1e-9,rtol=1e-9,check_freq=False,check_names=False)
        sd=dates[dates.get_loc(p.index[0])-2:dates.get_loc(p.index[-1])]
        weights=pd.DataFrame(index=sd)
        for name in ("base_ref","enhanced_ref","half_all",*CANDIDATES,"lag_63","lag_126","circular_63","circular_126"):
            weights[name]=result[name].reindex(sd)*base.Long15.reindex(sd)
        assert weights.notna().all().all() and weights.abs().le(1).all().all()
        for scenario in ("base","double","delay"):
            ledger.append(rb.ledger(p,weights,scenario).assign(window=window))
        all_weights.append(weights.reset_index(names="signal_date").assign(window=window))
        all_path.append(p.reset_index(names="date").assign(window=window))
        all_state.append(result.reset_index().assign(window=window))
    d=pd.concat(ledger,ignore_index=True); paths=pd.concat(all_path,ignore_index=True)
    weights=pd.concat(all_weights,ignore_index=True); signals=pd.concat(all_state,ignore_index=True)
    prev=d.groupby(["window","scenario","strategy"]).equity.shift().fillna(rb.INITIAL)
    d["gross_ret"]=(d.overnight+d.intraday)/prev
    d["fee_ret"]=d.fee/prev
    assert np.allclose(d.gross_ret-d.fee_ret,d.ret,atol=1e-14,rtol=0)
    residual=float((d.equity-prev-d.overnight-d.intraday+d.fee).abs().max())
    assert residual<1e-6 and d.lots.mod(1).eq(0).all() and (d.signal_date<d.date).all()
    p=d.merge(paths,on=["window","date"],suffixes=("","_path"),validate="m:1")
    qty=d.groupby(["window","scenario","strategy"]).lots.shift().fillna(0)
    roll=d.groupby(["window","scenario","strategy"]).contract.shift().ne(d.contract)
    out=np.where(roll,qty.abs(),0); inside=(d.lots-qty.where(~roll,0)).abs()
    fees=10*np.where(d.scenario.eq("double"),2.,1.)*(out*(1+.000051*p.old_px)+inside*(1+.000051*p.new_px))
    fee_error=float(np.abs(fees-d.fee).max())
    assert fee_error<1e-6
    d["turnover"]=10*(out*p.old_px+inside*p.new_px)/prev
    checks={}
    for w in WINDOWS:
        for name,ref in (("base_ref","base_original_score"),("enhanced_ref","T_original_score")):
            a=old[old.window.eq(w)&old.strategy.eq(ref)].sort_values(["scenario","date"]).reset_index(drop=True)
            b=d[d.window.eq(w)&d.strategy.eq(name)].sort_values(["scenario","date"]).reset_index(drop=True)
            for col in ("scenario","date","signal_date","contract","lots"):
                assert a[col].equals(b[col]),(w,name,col)
            err=float(np.max(np.abs(a.equity-b.equity))/rb.INITIAL)
            assert err<1e-8
            checks[f"{w}_{name}"]=err
    metrics=[]; event_rows=[]; categories=[]
    merged=d.merge(signals[["window","signal_date","conflict","missing_direction","no_direction","half_trigger","sample_count","sample_mean"]],
                   on=["window","signal_date"],validate="m:1")
    for (w,scenario,name),g in merged.groupby(["window","scenario","strategy"]):
        mid=len(g)//2
        for period,f in [("full",g),("first_half",g.iloc[:mid]),("second_half",g.iloc[mid:]),
                         ("omit2025",g[g.date.dt.year.ne(2025)]),*g.groupby(g.date.dt.year)]:
            metrics.append(dict(window=w,scenario=scenario,strategy=name,period=str(period),**performance(f),
                                conflict_days=int(f.conflict.sum()),no_direction_days=int(f.no_direction.sum()),
                                missing_direction_days=int(f.missing_direction.sum()),trigger_days=int(f.half_trigger.sum())))
        if name in ("base_ref",*CANDIDATES):
            group_id=g.conflict.ne(g.conflict.shift()).cumsum()
            for _,event in g[g.conflict].groupby(group_id[g.conflict]):
                event_rows.append(dict(window=w,scenario=scenario,strategy=name,start=event.date.iloc[0],
                                       end=event.date.iloc[-1],signal_start=event.signal_date.iloc[0],
                                       days=len(event),net_ret_sum=event.ret.sum(),gross_ret_sum=event.gross_ret.sum(),
                                       fee_ret_sum=event.fee_ret.sum(),traded_lots=int(event.traded_lots.sum())))
            for flag in (False,True):
                f=g[g.conflict.eq(flag)]
                categories.append(dict(window=w,scenario=scenario,strategy=name,conflict=flag,n=len(f),
                                       net_ret_sum=f.ret.sum(),gross_ret_sum=f.gross_ret.sum(),fee_ret_sum=f.fee_ret.sum()))
    metrics=pd.DataFrame(metrics)
    full=metrics[metrics.period.eq("full")].set_index(["window","scenario","strategy"])
    attribution=[]; decision=[]
    for w in WINDOWS:
        for name in CANDIDATES:
            x=d[d.window.eq(w)&d.scenario.eq("base")&d.strategy.eq(name)].set_index("date")
            y=d[d.window.eq(w)&d.scenario.eq("base")&d.strategy.eq("base_ref")].set_index("date")
            assert x.index.equals(y.index)
            gross=(x.gross_ret-y.gross_ret).sum(); fee=(x.fee_ret-y.fee_ret).sum(); net=(x.ret-y.ret).sum()
            assert abs(gross-fee-net)<1e-11
            sx,sy=min(1.,y.ret.std()/x.ret.std()),min(1.,x.ret.std()/y.ret.std())
            risk=(x.ret*sx-y.ret*sy).mean()*252
            attribution.append(dict(window=w,strategy=name,reference="base_ref",gross_difference=gross,fee_difference=fee,
                                    net_difference=net,strategy_scale=sx,reference_scale=sy,equal_vol_annual_diff=risk))
            a,b=full.loc[(w,"base",name)],full.loc[(w,"base","base_ref")]
            years=metrics[metrics.window.eq(w)&metrics.scenario.eq("base")&metrics.strategy.eq(name)&metrics.period.str.fullmatch(r"\d{4}")]
            periods=metrics[metrics.window.eq(w)&metrics.scenario.eq("base")&metrics.strategy.eq(name)&metrics.period.isin(["first_half","second_half"])]
            flags=dict(annual=a.ann>=.95*b.ann,sharpe=a.sharpe>b.sharpe,mdd=a.mdd>=b.mdd,
                       double_sharpe=full.loc[(w,"double",name),"sharpe"]>=full.loc[(w,"double","base_ref"),"sharpe"],
                       delay_sharpe=full.loc[(w,"delay",name),"sharpe"]>=full.loc[(w,"delay","base_ref"),"sharpe"],
                       equal_vol=risk>0,all_years_positive=years.net.gt(0).all(),both_halves_positive=periods.net.gt(0).all())
            decision.append(dict(window=w,strategy=name,**flags,window_pass=all(flags.values())))
    decisions=pd.DataFrame(decision)
    decisions["both_windows_pass"]=decisions.groupby("strategy").window_pass.transform("all")
    paired=[]
    for w in WINDOWS:
        ret=d[d.window.eq(w)&d.scenario.eq("base")].pivot(index="date",columns="strategy",values="ret")
        delta=np.column_stack([(ret[name]-ret.base_ref).to_numpy() for name in CANDIDATES])
        rng=np.random.default_rng(20261217)
        for block in (60,120):
            starts=rng.integers(len(delta),size=(2000,int(np.ceil(len(delta)/block))))
            obs=delta.mean(axis=0)*252; samples=np.empty((2000,len(CANDIDATES)))
            for i in range(0,2000,100):
                ix=(starts[i:i+100,:,None]+np.arange(block)).reshape(-1,starts.shape[1]*block)[:,:len(delta)]%len(delta)
                samples[i:i+100]=delta[ix].mean(axis=1)*252
            crit=np.quantile(np.max(np.abs(samples-obs),axis=1),.95)
            for j,name in enumerate(CANDIDATES):
                lo,hi=np.quantile(samples[:,j],[.025,.975])
                paired.append(dict(window=w,strategy=name,reference="base_ref",block=block,estimate=obs[j],
                                   low=lo,high=hi,simultaneous_low=obs[j]-crit,simultaneous_high=obs[j]+crit,critical=crit))
    paired=pd.DataFrame(paired)
    decisions["statistical_support"]=decisions.strategy.map(paired.groupby("strategy").simultaneous_low.min().gt(0))
    decisions["historical_support"]=decisions.both_windows_pass&decisions.statistical_support
    transitions=[]
    for w,g in signals.groupby("window"):
        for prev_flag in (False,True):
            for now_flag in (False,True):
                transitions.append(dict(window=w,previous=prev_flag,current=now_flag,
                                        n=int((g.conflict.shift().eq(prev_flag)&g.conflict.eq(now_flag)).sum())))
    outputs=dict(signals=signals,weights=weights,path=paths,daily=d,summary=metrics,events=pd.DataFrame(event_rows),
                 categories=pd.DataFrame(categories),transitions=pd.DataFrame(transitions),
                 attribution=pd.DataFrame(attribution),decisions=decisions,paired=paired)
    for name,frame in outputs.items():
        frame.to_csv(OUT/f"{name}.csv",index=False)
    info=dict(command=f"{sys.executable} {Path(__file__)}",python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
              scope="historical_diagnostic_only",data_id="BU-CONFLICT-20261216",parent_reproduction=checks,
              causal_timing="previous 252 signal calendar dates, only s<=t-2; next open maturity before t 15:00; min 20",
              full_market_path_cut_and_future_perturbation="PASS 2025-06-30",
              prediction_and_dynamic_prefix_perturbation="PASS frozen parent predictions, excludes noncausal circular controls",
              fixtures="PASS",ledger_residual=residual,fee_error=fee_error,integer_lots="PASS",
              circular="NONCAUSAL diagnostic only; excluded from candidate gates and bootstrap",
              bootstrap="2000 paired circular draws, 60/120 days, seed 20261217, 4 candidates max absolute centered",
              equal_risk="ex-post diagnostic not executable",pit="BLOCKED",independent_oos="NOT_RUN",
              fills_and_margin="NOT_RUN",future_profit="NOT_ASSESSED",
              sha256={str(p):digest(p) for p in [spec,cert,*inputs,Path(__file__),*sorted(OUT.glob("*.csv"))]})
    (OUT/"validation.json").write_text(json.dumps(info,indent=2,ensure_ascii=False))
    print(json.dumps(info,indent=2,ensure_ascii=False),flush=True)
    print("\nDECISIONS\n"+decisions.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
