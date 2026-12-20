#!/usr/bin/env python3
"""Research-only frozen target substitution; preserve PBC-credit D20."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import numpy as np
import pandas as pd

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT / "results"
PBC = RUNS / "asphalt_addcap90_credit_pbc_v1/results"
V = RUNS / "asphalt_xgb_v1_v5_validation_v1/results/weights.csv.gz"
T = RUNS / "asphalt_xgb_t1_t5_validation_v1/results/weights.csv.gz"
LEDGER = RUNS / "asphalt_bu_risk_budget_v1/code/run.py"
STARTS = {"common_790": "2023-09-04", "published_652": "2024-04-02"}
END = "2026-12-09"

def load_module(p):
    s = importlib.util.spec_from_file_location("rb", p)
    obj = importlib.util.module_from_spec(s)
    s.loader.exec_module(obj)
    return obj

def read_target(path, col):
    d = pd.read_csv(path, usecols=["signal_date", col], parse_dates=["signal_date"])
    d = d.dropna(subset=[col]).set_index("signal_date")[col].sort_index()
    assert d.index.is_unique, col
    return d

def combine(c, d, limit, mode):
    if mode == "SPARE":
        room = (limit - c.abs()).clip(lower=0)
        return (c + d.clip(lower=-room, upper=room)).clip(lower=-limit, upper=limit)
    if mode == "THIRD":
        return ((2*c+d)/3).clip(lower=-limit, upper=limit)
    raise ValueError(mode)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rb = load_module(LEDGER)
    dates, daily, bars, votes = rb.load()
    path0, budget = rb.setup(dates, daily, votes)
    path = rb.executions(path0, bars)
    orig = pd.read_csv(PBC/"targets.csv.gz", parse_dates=["signal_date"])
    orig = orig[orig.version.eq("pbc_report")]
    reference = pd.read_csv(PBC/"daily.csv.gz", parse_dates=["date", "signal_date"])
    reference = reference[(reference.version=="pbc_report") & reference.strategy.isin(["SPARE","THIRD"])]
    all_daily, all_weights, checks = [], [], []
    for panel in ("early", "legacy"):
        candidate = {
            "S1_ROLL252": read_target(T, f"T2_{panel}_ROLL252_S1_PRODUCT"),
            "S1_ORIG": read_target(T, f"T2_{panel}_ORIG_S1_PRODUCT"),
            "V1_UL040_US080": read_target(V, f"V1_{panel}_ROLL252_UL0.40_US0.80"),
            "T5_EITHER_VOL": read_target(T, f"T5_{panel}_ROLL252_EITHER_VOL_HALF"),
        }
        for window, start in STARTS.items():
            old = orig[(orig.panel==panel)&(orig.window==window)].set_index("signal_date").sort_index()
            route = path.loc[start:END]
            idx = old.index
            assert len(idx)==len(route)+1 and idx[1:].equals(pd.DatetimeIndex(route["asof"]))
            limit = budget.Long15.reindex(idx)
            assert limit.notna().all()
            assert old[["XGB","RES90","D20","C","SPARE","THIRD"]].notna().all().all()
            np.testing.assert_allclose((old.XGB+old.RES90).clip(lower=-limit,upper=limit),old.C,rtol=0,atol=1e-12)
            for mode in ("SPARE", "THIRD"):
                np.testing.assert_allclose(combine(old.C,old.D20,limit,mode),old[mode],rtol=0,atol=1e-12)
            cols = {"BASE_SPARE": old.SPARE, "BASE_THIRD": old.THIRD}
            for name, series in candidate.items():
                s = series.reindex(idx)
                assert s.notna().all(), (panel, window, name, idx[s.isna()].tolist()[:3])
                assert (s.abs()<=limit+1e-10).all(), (name,"Long15 bound")
                c = (s+old.RES90).clip(lower=-limit,upper=limit)
                for mode in ("SPARE","THIRD"):
                    cols[f"{name}__{mode}"] = combine(c,old.D20,limit,mode)
            weights = pd.DataFrame(cols,index=idx)
            all_weights.append(weights.reset_index().assign(window=window,panel=panel))
            for scenario in ("base","double","delay"):
                active = weights.copy()
                if window=="common_790" and scenario=="delay":
                    active.iloc[0,:]=0.
                d = rb.ledger(route,active,scenario)
                d["window"],d["panel"] = window,panel
                prior=d.groupby("strategy").equity.shift().fillna(1_000_000.)
                err=(d.equity-prior-d.overnight-d.intraday+d.fee).abs().max()
                assert err<1e-7 and d.lots.mod(1).eq(0).all() and d.signal_date.lt(d.date).all()
                for mode in ("SPARE","THIRD"):
                    a=d[d.strategy.eq(f"BASE_{mode}")].sort_values("date").reset_index(drop=True)
                    b=reference[(reference.window==window)&(reference.panel==panel)&(reference.scenario==scenario)&(reference.strategy==mode)].sort_values("date").reset_index(drop=True)
                    assert len(a)==len(b)
                    for col in ("date","signal_date","contract","lots","traded_lots"):
                        assert a[col].equals(b[col]),(window,panel,scenario,mode,col)
                    error=float((a.equity-b.equity).abs().max())
                    assert error<1e-5,(window,panel,scenario,mode,error)
                    checks.append(dict(window=window,panel=panel,scenario=scenario,mode=mode,max_equity_error=error,accounting_error=float(err)))
                all_daily.append(d)
    df=pd.concat(all_daily,ignore_index=True)
    df.to_csv(OUT/"daily.csv.gz",index=False,compression="gzip")
    pd.concat(all_weights,ignore_index=True).to_csv(OUT/"targets.csv.gz",index=False,compression="gzip")
    pd.DataFrame(checks).to_csv(OUT/"baseline_reconciliation.csv",index=False)
    rows=[]
    for key,g in df.groupby(["window","panel","scenario","strategy"]):
        for period,part in [("full",g),*((str(y),h) for y,h in g.groupby(g.date.dt.year))]:
            rows.append(dict(zip(["window","panel","scenario","strategy"],key),period=period,**rb.perf(part)))
    pd.DataFrame(rows).to_csv(OUT/"metrics.csv",index=False)
    rng=np.random.default_rng(20261220)
    comparisons=[]
    matched=[]
    for (window,panel),g in df[df.scenario.eq("base")].groupby(["window","panel"]):
        wide=g.pivot(index="date",columns="strategy",values="ret").sort_index()
        pairs=[(name,f"BASE_{name.split('__')[1]}") for name in wide if "__" in name]
        diff=np.column_stack([(wide[a]-wide[b]).to_numpy() for a,b in pairs])
        obs=diff.mean(axis=0)*252
        for a,b in pairs:
            scale=float(wide[b].std()/wide[a].std())
            matched.append(dict(window=window,panel=panel,strategy=a,reference=b,
                candidate_vol=float(wide[a].std()*np.sqrt(252)),
                reference_vol=float(wide[b].std()*np.sqrt(252)),
                ex_post_scale=scale,
                candidate_scaled_net=float((1+wide[a]*scale).prod()-1),
                reference_net=float((1+wide[b]).prod()-1),
                note="post-hoc daily-return rescaling; not integer-lot execution"))
        for block in (60,120):
            n=len(wide);nb=int(np.ceil(n/block))
            ix=(rng.integers(n,size=(4000,nb))[:,:,None]+np.arange(block)).reshape(4000,-1)[:,:n]%n
            draws=diff[ix].mean(axis=1)*252
            crit=float(np.quantile(np.max(np.abs(draws-obs),axis=1),.95))
            for j,(a,b) in enumerate(pairs):
                comparisons.append(dict(window=window,panel=panel,strategy=a,reference=b,block=block,
                    annual_mean_diff=obs[j],point_low=np.quantile(draws[:,j],.025),point_high=np.quantile(draws[:,j],.975),
                    simultaneous_low=obs[j]-crit,simultaneous_high=obs[j]+crit))
    pd.DataFrame(comparisons).to_csv(OUT/"paired.csv",index=False)
    pd.DataFrame(matched).to_csv(OUT/"same_vol_diagnostic.csv",index=False)
    val={"status":"HISTORICAL_RESEARCH_ONLY","reconciled_groups":len(checks),
         "max_reconcile_equity_error":max(r["max_equity_error"] for r in checks),
         "max_accounting_error":max(r["accounting_error"] for r in checks),
         "rows":len(df),"pbc_credit":"INHERITED_PBC_REPORT_SNAPSHOT",
         "pit":"PARTIAL","independent_oos":"NOT_RUN","live":"NOT_ASSESSED",
         "sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [V,T,PBC/"targets.csv.gz",PBC/"daily.csv.gz",LEDGER,Path(__file__)]}}
    (OUT/"validation.json").write_text(json.dumps(val,indent=2)+"\n")
    print(json.dumps(val,indent=2))

if __name__=="__main__":
    main()
