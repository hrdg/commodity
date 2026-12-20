"""Research-only replay of seven-phase confidence on frozen BU targets."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import importlib.util,sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT.parent;OUT=ROOT/"results";OUT.mkdir(exist_ok=True)
RB=RUNS/"asphalt_bu_risk_budget_v1/code/run.py"
PBC=RUNS/"asphalt_addcap90_credit_pbc_v1/results"
S1=RUNS/"asphalt_xgb_t1_t5_validation_v1/results/weights.csv.gz"
CONF=RUNS/"asphalt_w1_w4_phase6_v1/results/confidence.csv"
V=RUNS/"asphalt_v1_v7_validation_v1/results"
STAGE=RUNS/"asphalt_s1_feature_stage2_v1/code/run.py"
WINDOWS={"common_790":"2023-09-04","published_652":"2024-04-02"};END="2026-12-09"
spec=importlib.util.spec_from_file_location("transfer_rb",RB);rb=importlib.util.module_from_spec(spec);spec.loader.exec_module(rb)
sp=importlib.util.spec_from_file_location("transfer_stage",STAGE);s=importlib.util.module_from_spec(sp);sys.modules[sp.name]=s;sp.loader.exec_module(s)
def combine(c,d,limit,mode):
    if mode=="SPARE":
        room=(limit-c.abs()).clip(lower=0)
        return (c+d.clip(lower=-room,upper=room)).clip(lower=-limit,upper=limit)
    return ((2*c+d)/3).clip(lower=-limit,upper=limit)
def main():
    st=json.loads((ROOT/"strategy.json").read_text());assert st["strategy_id"]=="BU-PHASE7-CONFIDENCE-TRANSFER-RESEARCH-v1"
    dates,daily,bars,votes=rb.load();path0,budget=rb.setup(dates,daily,votes);path=rb.executions(path0,bars)
    confidence=pd.read_csv(CONF,parse_dates=[0],index_col=0)["C_cutoff"];assert confidence.index.is_unique
    orig=pd.read_csv(PBC/"targets.csv.gz",parse_dates=["signal_date"]);orig=orig[orig.version.eq("pbc_report")]
    reference=pd.read_csv(PBC/"daily.csv.gz",parse_dates=["date","signal_date"]);reference=reference[(reference.version=="pbc_report")&reference.strategy.isin(["SPARE","THIRD"])]
    s1=pd.read_csv(S1,parse_dates=["signal_date"]);all_d=[];all_t=[];checks=[]
    for panel in ("early","legacy"):
        col=f"T2_{panel}_ROLL252_S1_PRODUCT"
        ss=s1[["signal_date",col]].dropna().set_index("signal_date")[col].sort_index();assert ss.index.is_unique
        vv=pd.read_csv(V/f"v_targets_{panel}.csv.gz",index_col=0,parse_dates=True).sort_index()
        for window,start in WINDOWS.items():
            old=orig[(orig.panel==panel)&(orig.window==window)].set_index("signal_date").sort_index()
            route=path.loc[start:END];idx=old.index;assert idx.is_unique and len(idx)==len(route)+1
            assert idx[1:].equals(pd.DatetimeIndex(route["asof"]))
            limit=budget.Long15.reindex(idx);c=confidence.reindex(idx)
            assert c.notna().all() and limit.notna().all() and c.between(0,1).all(),(panel,window,int(c.isna().sum()))
            z=vv.reindex(idx);base=ss.reindex(idx);assert z.notna().all().all() and base.notna().all()
            np.testing.assert_allclose((old.XGB+old.RES90).clip(lower=-limit,upper=limit),old.C,rtol=0,atol=1e-12)
            cols={"M5":z.M5,"M5_PHASE":z.M5*c,"M5_FIXED73":z.M5*.73,
                  "S1":base,"S1_PHASE":base*c,"S1_FIXED73":base*.73,
                  "R2_FIX4":z.R2_FIX4,"R2_PHASE":z.R2_FIX4*c,"R2_FIXED73":z.R2_FIX4*.73,
                  "V1":z.V1_M5_U1,"V2":z.V2_R2_U1}
            for mode in ("SPARE","THIRD"):
                np.testing.assert_allclose(combine(old.C,old.D20,limit,mode),old[mode],rtol=0,atol=1e-12)
                cols[mode]=old[mode];cols[f"{mode}_WHOLE"]=old[mode]*c;cols[f"{mode}_FIXED73"]=old[mode]*.73
                newc=(old.XGB*c+old.RES90).clip(lower=-limit,upper=limit)
                cols[f"{mode}_XGB"]=combine(newc,old.D20,limit,mode)
            weights=pd.DataFrame(cols,index=idx)
            assert weights.notna().all().all() and weights.abs().le(limit+1e-10,axis=0).all().all()
            all_t.append(weights.reset_index().assign(window=window,panel=panel,C=c.to_numpy()))
            for scenario in ("base","double","delay"):
                active=weights.copy()
                if window=="common_790" and scenario=="delay":active.iloc[0,:]=0.
                d=rb.ledger(route,active,scenario);d["window"]=window;d["panel"]=panel;d["scenario"]=scenario
                prev=d.groupby("strategy").equity.shift().fillna(rb.INITIAL)
                residual=float((d.equity-prev-d.overnight-d.intraday+d.fee).abs().max())
                assert residual<1e-6 and d.lots.mod(1).eq(0).all() and d.signal_date.lt(d.date).all()
                for mode in ("SPARE","THIRD"):
                    a=d[d.strategy.eq(mode)].sort_values("date").reset_index(drop=True)
                    b=reference[(reference.window==window)&(reference.panel==panel)&(reference.scenario==scenario)&(reference.strategy==mode)].sort_values("date").reset_index(drop=True)
                    assert len(a)==len(b)
                    for key in ("date","signal_date","contract","lots","traded_lots"):assert a[key].equals(b[key]),(window,panel,scenario,mode,key)
                    err=float((a.equity-b.equity).abs().max());assert err<1e-5
                    checks.append(dict(window=window,panel=panel,scenario=scenario,mode=mode,equity_max_error=err,accounting_error=residual))
                all_d.append(d)
    D=pd.concat(all_d,ignore_index=True);D.to_csv(OUT/"daily.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.concat(all_t,ignore_index=True).to_csv(OUT/"targets.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(checks).to_csv(OUT/"parent_reconciliation.csv",index=False)
    rows=[]
    for key,g in D.groupby(["window","panel","scenario","strategy"]):
        for period,part in [("full",g),*((str(y),h) for y,h in g.groupby(g.date.dt.year))]:
            rows.append(dict(zip(["window","panel","scenario","strategy"],key),period=period,**rb.perf(part.sort_values("date"))))
    pd.DataFrame(rows).to_csv(OUT/"metrics.csv",index=False)
    pairs=[("M5_PHASE","M5"),("S1_PHASE","S1"),("R2_PHASE","R2_FIX4"),
           ("SPARE_WHOLE","SPARE"),("SPARE_XGB","SPARE"),("THIRD_WHOLE","THIRD"),("THIRD_XGB","THIRD")]
    # Seven hypotheses: three single legs plus two positions each for two composites.
    contrasts=[];same=[]
    for (window,panel),g in D[D.scenario.eq("base")].groupby(["window","panel"]):
        wide=g.pivot(index="date",columns="strategy",values="ret").sort_index()
        names=list(dict.fromkeys([a for a,b in pairs]+[b for a,b in pairs]));ret=wide[names]
        observed=np.sqrt(252)*ret.mean()/ret.std(ddof=1);obs=np.array([observed[a]-observed[b] for a,b in pairs])
        for a,b in pairs:
            scale=float(wide[b].std()/wide[a].std())
            same.append(dict(window=window,panel=panel,arm=a,base=b,scale=scale,candidate_scaled_net=float((1+wide[a]*scale).prod()-1),reference_net=float((1+wide[b]).prod()-1),candidate_vol=float(wide[a].std()*np.sqrt(252)),reference_vol=float(wide[b].std()*np.sqrt(252)),note="post-hoc return rescaling, not integer-lot execution"))
        for L in (60,120):
            cnt=s.count_matrix(len(wide),L,4000,20261221);sh=s.sharpe_from_counts(ret.to_numpy(),cnt)
            draws=np.column_stack([sh[:,names.index(a)]-sh[:,names.index(b)] for a,b in pairs]);crit=float(np.quantile(np.max(np.abs(draws-obs),axis=1),.95))
            for j,(a,b) in enumerate(pairs):
                contrasts.append(dict(window=window,panel=panel,arm=a,base=b,block=L,n=len(wide),delta_sr=float(obs[j]),sim_low=float(obs[j]-crit),sim_high=float(obs[j]+crit),point_low=float(np.quantile(draws[:,j],.025)),point_high=float(np.quantile(draws[:,j],.975)),family_size=len(pairs)))
    pd.DataFrame(contrasts).to_csv(OUT/"paired.csv",index=False);pd.DataFrame(same).to_csv(OUT/"same_vol.csv",index=False)
    hashes={str(f.relative_to(RUNS)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (RB,S1,CONF,PBC/"targets.csv.gz",PBC/"daily.csv.gz",V/"v_targets_early.csv.gz",V/"v_targets_legacy.csv.gz",ROOT/"strategy.json",Path(__file__))}
    valid={"status":"HISTORICAL_ONLY","reconciled_groups":len(checks),"max_equity_reconciliation_error":max(x["equity_max_error"] for x in checks),"max_accounting_error":max(x["accounting_error"] for x in checks),"confidence_asof":"same signal date, after 23:00; t+1 open proxy","missing_confidence":0,"confidence_source":"W3 C_cutoff","pbc":"pbc_report frozen","data_vintage":"PARTIAL","independent_forward":"NOT_RUN","live":"BLOCKED","sha256":hashes}
    (ROOT/"validation.json").write_text(json.dumps(valid,indent=2,ensure_ascii=False));print(json.dumps(valid,indent=2),flush=True)
if __name__=="__main__":main()
