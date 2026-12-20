#!/usr/bin/env python3
"""Frozen target-level ensembles; PBC D20 and previous ledger are unchanged."""
from pathlib import Path
import importlib.util
import hashlib
import json
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT / "results"
PARENT = RUNS / "asphalt_addcap90_xgb4_replacement_v1"

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def build_components(old, panel, parent):
    idx = old.index
    cols = {
        "ORIGINAL": old.XGB,
        "S1_ROLL252": parent.read_target(parent.T, f"T2_{panel}_ROLL252_S1_PRODUCT").reindex(idx),
        "S1_ORIG": parent.read_target(parent.T, f"T2_{panel}_ORIG_S1_PRODUCT").reindex(idx),
        "V1_UL040_US080": parent.read_target(parent.V, f"V1_{panel}_ROLL252_UL0.40_US0.80").reindex(idx),
        "T5_EITHER_VOL": parent.read_target(parent.T, f"T5_{panel}_ROLL252_EITHER_VOL_HALF").reindex(idx),
        "T5_STRAT": parent.read_target(parent.T, f"T5_{panel}_ROLL252_STRAT_VOL_HALF").reindex(idx),
        "T5_MARKET": parent.read_target(parent.T, f"T5_{panel}_ROLL252_MARKET_VOL_HALF").reindex(idx),
        "T5_RATIO": parent.read_target(parent.T, f"T5_{panel}_ROLL252_RATIO_HALF").reindex(idx),
    }
    c = pd.DataFrame(cols, index=idx)
    assert c.notna().all().all() and np.isfinite(c.to_numpy()).all()
    c["A"] = c[["S1_ROLL252", "S1_ORIG", "V1_UL040_US080"]].mean(axis=1)
    c["B"] = c[["T5_STRAT", "T5_MARKET", "T5_RATIO"]].mean(axis=1)
    c["A_T5"] = (c.A + c.T5_EITHER_VOL) / 2
    c["A_B"] = (c.A + c.B) / 2
    c["FLAT4"] = c[["S1_ROLL252", "S1_ORIG", "V1_UL040_US080", "T5_EITHER_VOL"]].mean(axis=1)
    c["ORIGINAL_A_T5"] = (c.ORIGINAL + c.A_T5) / 2
    return c

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parent = module(PARENT / "code/replay.py", "xgb4_parent")
    rb = parent.load_module(parent.LEDGER)
    dates, daily, bars, votes = rb.load()
    route0, budget = rb.setup(dates, daily, votes)
    path = rb.executions(route0, bars)
    old = pd.read_csv(parent.PBC / "targets.csv.gz", parse_dates=["signal_date"])
    old = old[old.version.eq("pbc_report")]
    ref = pd.read_csv(PARENT / "results/daily.csv.gz", parse_dates=["date", "signal_date"])
    all_daily, all_weights, diagnostics, reconciled = [], [], [], []
    for panel in ("early", "legacy"):
        for window, start in parent.STARTS.items():
            p = old[(old.panel == panel) & (old.window == window)].set_index("signal_date").sort_index()
            idx = p.index
            route = path.loc[start:parent.END]
            assert len(idx) == len(route) + 1 and idx[1:].equals(pd.DatetimeIndex(route["asof"]))
            limit = budget.Long15.reindex(idx)
            assert limit.notna().all() and p[["XGB", "RES90", "D20", "SPARE", "THIRD"]].notna().all().all()
            components = build_components(p, panel, parent)
            assert components.abs().le(limit + 1e-10, axis=0).all().all()
            weights = {}
            for arm in components:
                c = (components[arm] + p.RES90).clip(lower=-limit, upper=limit)
                for mode in ("SPARE", "THIRD"):
                    weights[f"{arm}__{mode}"] = parent.combine(c, p.D20, limit, mode)
                diagnostics.append({
                    "window":window,"panel":panel,"arm":arm,
                    "target_corr_original": components[arm].corr(components.ORIGINAL),
                    "direction_agreement_original": (np.sign(components[arm]) == np.sign(components.ORIGINAL)).mean(),
                    "avg_abs_target": components[arm].abs().mean(),
                    "avg_abs_target_diff": (components[arm] - components.ORIGINAL).abs().mean(),
                    "days_changed": int((components[arm]-components.ORIGINAL).abs().gt(1e-12).sum()),
                    "c_cap_days": int((components[arm]+p.RES90).abs().gt(limit+1e-12).sum()),
                    "spare_diff_days": int((weights[f"{arm}__SPARE"]-p.SPARE).abs().gt(1e-12).sum()),
                })
            w = pd.DataFrame(weights, index=idx)
            assert w.abs().le(limit+1e-10,axis=0).all().all()
            all_weights.append(w.reset_index().assign(window=window,panel=panel))
            for scenario in ("base","double","delay"):
                active=w.copy()
                if window=="common_790" and scenario=="delay":
                    active.iloc[0,:]=0
                g=rb.ledger(route,active,scenario)
                g["window"],g["panel"]=window,panel
                previous=g.groupby("strategy").equity.shift().fillna(1_000_000.)
                err=(g.equity-previous-g.overnight-g.intraday+g.fee).abs().max()
                assert err<1e-7 and g.lots.mod(1).eq(0).all() and g.signal_date.lt(g.date).all()
                for arm in ("ORIGINAL","S1_ROLL252","S1_ORIG","V1_UL040_US080","T5_EITHER_VOL"):
                    for mode in ("SPARE","THIRD"):
                        candidate=f"{arm}__{mode}"
                        parent_name=f"BASE_{mode}" if arm=="ORIGINAL" else candidate
                        a=g[g.strategy.eq(candidate)].sort_values("date").reset_index(drop=True)
                        b=ref[(ref.window==window)&(ref.panel==panel)&(ref.scenario==scenario)&(ref.strategy==parent_name)].sort_values("date").reset_index(drop=True)
                        assert len(a)==len(b)==len(route),(panel,window,scenario,arm,mode,len(a),len(b))
                        for col in ("date","signal_date","contract","lots","traded_lots"):
                            assert a[col].equals(b[col]),(panel,window,scenario,arm,mode,col)
                        for col,tol in [("target",1e-12),("equity",1e-5),("fee",1e-6),("ret",1e-12)]:
                            np.testing.assert_allclose(a[col],b[col],rtol=0,atol=tol,err_msg=f"{panel} {window} {scenario} {arm} {mode} {col}")
                        reconciled.append({"window":window,"panel":panel,"scenario":scenario,"strategy":candidate,
                                           "max_equity_error":float((a.equity-b.equity).abs().max()),
                                           "max_account_error":float(err)})
                all_daily.append(g)
    df=pd.concat(all_daily,ignore_index=True)
    df.to_csv(OUT/"daily.csv.gz",index=False,compression="gzip")
    pd.concat(all_weights,ignore_index=True).to_csv(OUT/"targets.csv.gz",index=False,compression="gzip")
    pd.DataFrame(diagnostics).to_csv(OUT/"component_diagnostics.csv",index=False)
    pd.DataFrame(reconciled).to_csv(OUT/"parent_reconciliation.csv",index=False)
    metrics=[]
    for keys,g in df.groupby(["window","panel","scenario","strategy"]):
        for label,part in [("full",g),*((str(year),p) for year,p in g.groupby(g.date.dt.year))]:
            metrics.append({**dict(zip(["window","panel","scenario","strategy"],keys)),
                            "period":label,"start":part.date.min(),"end":part.date.max(),
                            "n":len(part),**rb.perf(part)})
    pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
    matched, pairs_out = [], []
    rng=np.random.default_rng(20261220)
    for (window,panel),g in df[df.scenario.eq("base")].groupby(["window","panel"]):
        wide=g.pivot(index="date",columns="strategy",values="ret").sort_index()
        names=[x for x in wide.columns if not x.startswith("ORIGINAL__")]
        pairs=[(x,"ORIGINAL__"+x.split("__")[1]) for x in names]
        diff=np.column_stack([(wide[a]-wide[b]).to_numpy() for a,b in pairs])
        obs=diff.mean(axis=0)*252
        for a,b in pairs:
            scale=float(wide[b].std()/wide[a].std())
            matched.append({"window":window,"panel":panel,"strategy":a,"reference":b,
                            "ex_post_scale":scale,"candidate_scaled_net":(1+wide[a]*scale).prod()-1,
                            "reference_net":(1+wide[b]).prod()-1,
                            "note":"post-hoc return rescaling; not executable integer-lot ledger"})
        for block in (60,120):
            n=len(wide);nb=int(np.ceil(n/block))
            starts=rng.integers(n,size=(4000,nb))
            ix=(starts[:,:,None]+np.arange(block)).reshape(4000,-1)[:,:n]%n
            # memory bounded: bootstrap integer counts then matrix multiply
            counts=np.zeros((4000,n),dtype=np.int16)
            np.add.at(counts,(np.repeat(np.arange(4000),n),ix.ravel()),1)
            draws=counts @ diff * (252.0/n)
            crit=np.quantile(np.max(np.abs(draws-obs),axis=1),.95)
            for j,(a,b) in enumerate(pairs):
                lo,hi=np.quantile(draws[:,j],[.025,.975])
                pairs_out.append({"window":window,"panel":panel,"strategy":a,"reference":b,
                                  "block":block,"n":n,"annual_mean_diff":obs[j],"point_low":lo,"point_high":hi,
                                  "simultaneous_low":obs[j]-crit,"simultaneous_high":obs[j]+crit,"critical":crit,
                                  "family_size":len(pairs)})
    pd.DataFrame(pairs_out).to_csv(OUT/"paired.csv",index=False)
    pd.DataFrame(matched).to_csv(OUT/"same_vol.csv",index=False)
    source=[parent.T,parent.V,parent.PBC/"targets.csv.gz",PARENT/"results/daily.csv.gz",parent.LEDGER,Path(__file__),ROOT/"strategy.json"]
    val={"status":"HISTORICAL_RESEARCH_ONLY","reconciled_groups":len(reconciled),
         "max_parent_equity_error":max(x["max_equity_error"] for x in reconciled),
         "max_accounting_error":max(x["max_account_error"] for x in reconciled),
         "rows":len(df),"credit":"inherited PBC report date mapping",
         "independent_oos":"NOT_RUN","raw_pit":"NOT_RUN","vintage":"PARTIAL",
         "actual_fills_capacity_margin":"NOT_RUN","live_profitability":"NOT_ASSESSED",
         "sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source}}
    (OUT/"validation.json").write_text(json.dumps(val,indent=2)+"\n")
    print(json.dumps(val,indent=2))

if __name__=="__main__":
    main()
