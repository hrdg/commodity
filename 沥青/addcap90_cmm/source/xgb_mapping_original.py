from pathlib import Path
import hashlib
import json
import os
import platform
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT / "results"
PARENT = RUNS / "asphalt_mix4_calibration_v1"
EARLY = RUNS / "asphalt_mix4_exit_first_v1"
sys.path.insert(0, str(RUNS / "asphalt_bu_risk_budget_v1/code"))
import run as rb

STRATEGY_HASH = "10e288c49df34f0a3a82db73a1cf33d8aa0084df487e8872a34987daa7b5d8ed"
GROUPS = ((3, 4, 5, 6, 7), (15, 20, 26, 30), (41, 58, 59))
MODES = ("A", "B", "score")
RULES = ("M", "C", "R")
WINDOWS = {"long": "2021-04-09", "early": "2022-04-13", "legacy": "2023-04-17"}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def market(dates, daily):
    active = daily[(daily.volume > 0) & (daily.close > 0) & (daily.hold > 0)].sort_values(
        ["date", "hold", "contract"], ascending=[True, False, True])
    prices = daily.pivot(index="date", columns="contract", values="close").reindex(dates)
    leaders = active.drop_duplicates("date").set_index("date").contract.reindex(dates)
    returns = np.log(prices / prices.shift())
    chosen = returns.columns.get_indexer(leaders.shift())
    ret = pd.Series(np.where(chosen >= 0, returns.values[np.arange(len(dates)), chosen], np.nan), index=dates)
    sigma = ret.rolling(60, min_periods=60).std(ddof=1)
    components = {n: (ret.rolling(n, min_periods=n).sum() / (sigma * np.sqrt(n)).where(sigma.gt(0))).clip(-1, 1)
                  for group in GROUPS for n in group}
    blocks = [pd.concat([components[n] for n in group], axis=1).mean(axis=1, skipna=False) for group in GROUPS]
    momentum = pd.concat(blocks, axis=1).mean(axis=1, skipna=False)
    pool = active[(active.volume > 1000) & ((active.expiry_date-active.date).dt.days > 30)]
    curves = []
    for date, g in pool.groupby("date", sort=True):
        first = g.iloc[0]
        far = g[(g.expiry_date-first.expiry_date).dt.days.abs().ge(30)]
        if far.empty:
            curves.append((date, first.contract, None, np.nan, 0., True))
            continue
        second = far.iloc[0]
        near, distant = sorted((first, second), key=lambda x: x.expiry_date)
        gap = (distant.expiry_date-near.expiry_date).days
        curve = 365*np.log(near.close/distant.close)/gap
        curves.append((date, near.contract, distant.contract, curve, np.sign(curve), False))
    c = pd.DataFrame(curves, columns=["date", "near", "far", "curve", "C", "missing_pair"]).set_index("date").reindex(dates)
    c["missing_pair"] = c.missing_pair.astype("boolean").fillna(True).astype(bool)
    c["C"] = c.C.fillna(0.)
    out = pd.DataFrame(dict(r=ret, sigma=sigma, M=momentum, C=c.C, curve=c.curve,
                            near=c.near, far=c.far, missing_pair=c.missing_pair,
                            long15=(.15/(sigma*np.sqrt(252))).where(sigma.gt(0), 0.).clip(upper=1)))
    out["R"] = (out.M + out.C)/2
    out.index.name = "signal_date"
    return out


def original_scores(pred):
    zs = {}
    for h in (30, 35, 40, 50):
        p = pred[pred.strategy.eq(f"net_{h}_18")].set_index("signal_date").sort_index().prediction
        assert p.index.is_unique and len(p)
        past = p.shift()
        for mode in ("A", "B"):
            hist = past.expanding(min_periods=63) if mode == "A" else past.rolling(252, min_periods=63)
            zs[mode, h] = (p-hist.mean())/hist.std(ddof=0).replace(0, np.nan)
    scores = {mode: pd.concat([zs[mode, h] for h in (30, 35, 40, 50)], axis=1).mean(axis=1, skipna=False)
              for mode in ("A", "B")}
    scores["score"] = (scores["A"]+scores["B"])/2
    return pd.DataFrame(scores)


def directions(scores):
    return pd.DataFrame({f"{mode}_45": np.sign(scores[mode]).where(scores[mode].abs().gt(.45)).ffill().fillna(0.)
                         for mode in MODES})


def targets(mkt, dirs):
    frame = pd.DataFrame(index=mkt.index)
    frame["BH"] = 1.
    frame["Long15"] = mkt.long15
    frame["Trend15"] = sum(np.sign(mkt.r.rolling(n, min_periods=n).sum()) for n in (20, 60, 120))/3*mkt.long15
    for rule in RULES:
        frame[f"rule_{rule}"] = mkt[rule]*mkt.long15
    if dirs is not None:
        for mode in MODES:
            d = dirs[f"{mode}_45"].reindex(frame.index).fillna(0)
            frame[f"{mode}_45"] = d*mkt.long15
            frame[f"{mode}_scaled"] = .75*d*mkt.long15
            for rule in RULES:
                frame[f"{mode}_plus_{rule}"] = (.75*d+.25*mkt[rule])*mkt.long15
    return frame


def longest(v):
    sign = np.sign(pd.Series(v)).reset_index(drop=True)
    group = sign.ne(sign.shift()).cumsum()
    sizes = sign[sign.ne(0)].groupby(group[sign.ne(0)]).size()
    return int(sizes.max()) if len(sizes) else 0


def segment_stats(g):
    sign = np.sign(g.lots).reset_index(drop=True)
    group = sign.ne(sign.shift()).cumsum()
    ret = g.ret.reset_index(drop=True)
    values = [(1+ret[group.eq(k)]).prod()-1 for k in group[sign.ne(0)].unique()]
    wins, losses = [x for x in values if x > 0], [x for x in values if x < 0]
    return dict(segments=len(values), segment_win_rate=len(wins)/len(values) if values else np.nan,
                segment_payoff_ratio=np.mean(wins)/-np.mean(losses) if wins and losses else np.nan)


def hand_fixture():
    dates = pd.bdate_range("2022-01-03", periods=70)
    rows = []
    for i, date in enumerate(dates):
        price = 100*np.exp(.001*i+.002*np.sin(i))
        rows.extend([(date,"BU1",price,2000,5000,pd.Timestamp("2023-01-15")),
                     (date,"BU2",price*.95,2000,4000,pd.Timestamp("2023-03-15"))])
    daily = pd.DataFrame(rows,columns=["date","contract","close","volume","hold","expiry_date"])
    result = market(dates,daily)
    t = dates[-1]
    expected_r = np.log(daily.loc[daily.date.eq(t)&daily.contract.eq("BU1"),"close"].iloc[0] /
                        daily.loc[daily.date.eq(dates[-2])&daily.contract.eq("BU1"),"close"].iloc[0])
    assert np.isclose(result.loc[t,"r"],expected_r)
    r = result.r.loc[:t]
    sigma = r.iloc[-60:].std(ddof=1)
    groups = [np.mean([np.clip(r.iloc[-n:].sum()/(sigma*np.sqrt(n)),-1,1) for n in group]) for group in GROUPS]
    assert np.isclose(result.loc[t,"M"],np.mean(groups))
    assert np.isclose(result.loc[t,"curve"],365*np.log(1/.95)/59)
    assert result.loc[t,"C"] == 1 and np.isclose(result.loc[t,"R"],(result.loc[t,"M"]+1)/2)
    without_far = daily[~(daily.date.eq(t)&daily.contract.eq("BU2"))]
    missing = market(dates,without_far).loc[t]
    assert missing.missing_pair and missing.C == 0 and np.isclose(missing.R,missing.M/2)


def verify_inputs():
    assert digest(ROOT/"strategy.json") == STRATEGY_HASH
    st = json.loads((ROOT/"strategy.json").read_text())
    cert_path = ROOT/st["certificate"]
    cert = json.loads(cert_path.read_text())
    assert cert["data_id"] == st["data_id"] and cert["version"] == st["version"]
    assert cert["decision"]["certified_for"] == ["historical_diagnostic_only"]
    assert "live" in cert["decision"]["not_certified_for"]
    hashes = {
        ROOT/"PRE_REPRO.md": st["hashes"]["pre"],
        ROOT/"data_requirement.json": st["hashes"]["requirements"],
        PARENT/"results/blend/validation.json": st["hashes"]["parent_validation"],
        EARLY/"results/predictions.csv": st["hashes"]["early_predictions"],
        EARLY/"results/daily.csv": st["hashes"]["early_daily"],
    }
    parent = json.loads((PARENT/"results/blend/validation.json").read_text())["sha256"]
    for p in rb.FILES + [Path(rb.__file__), PARENT/"code/blend.py", PARENT/"results/blend/daily.csv",
                         PARENT/"results/blend/scores.csv",
                         RUNS/"asphalt_ledger_follow4_v1/results/window/predictions.csv"]:
        hashes[p] = parent[str(p)]
    for path, expected in hashes.items():
        assert digest(path) == expected, (path, digest(path), expected)
    return st, cert_path, hashes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st, cert_path, inputs = verify_inputs()
    dates, daily, bars, votes = rb.load()
    market_frame = market(dates, daily)
    legacy_pred = pd.read_csv(RUNS/"asphalt_ledger_follow4_v1/results/window/predictions.csv", parse_dates=["signal_date"])
    early_pred = pd.read_csv(EARLY/"results/predictions.csv", parse_dates=["signal_date"])
    ss = original_scores(legacy_pred)
    se = original_scores(early_pred)
    old_scores = pd.read_csv(PARENT/"results/blend/scores.csv", parse_dates=["signal_date"]).set_index("signal_date")
    pd.testing.assert_frame_equal(ss, old_scores, check_exact=False, atol=1e-10, rtol=1e-10)
    signal = {"early": directions(se), "legacy": directions(ss)}
    sample = pd.DataFrame({"A": [.45,.46,-.45,-.46], "B": [.45,.46,-.45,-.46], "score": [.45,.46,-.45,-.46]})
    assert directions(sample).A_45.tolist() == [0,1,1,-1]
    hand_fixture()
    cut = pd.Timestamp("2025-06-30")
    truncated = market(dates[dates <= cut], daily[daily.date.le(cut)])
    pd.testing.assert_frame_equal(market_frame.loc[:cut], truncated)
    perturbed = daily.copy()
    perturbed[["close", "hold", "volume"]] = perturbed[["close", "hold", "volume"]].astype(float)
    perturbed.loc[perturbed.date.gt(cut), ["close", "hold", "volume"]] *= 1.37
    changed = market(dates, perturbed)
    pd.testing.assert_frame_equal(market_frame.loc[:cut], changed.loc[:cut])
    for cohort in signal:
        before = targets(market_frame, signal[cohort]).loc[:cut]
        after = targets(changed, signal[cohort]).loc[:cut]
        pd.testing.assert_frame_equal(before, after)
    fullpath, base = rb.setup(dates, daily, votes)
    fullpath = rb.executions(fullpath, bars)
    assert np.allclose(market_frame.long15.reindex(base.index), base.Long15, atol=1e-14)
    assert np.allclose(targets(market_frame, None).Trend15.reindex(base.index), base.Trend15, atol=1e-14)
    paths, frames, weights_out = [], [], []
    for window, start in WINDOWS.items():
        path = fullpath.loc[start:"2026-12-16"]
        sd = dates[dates.get_loc(path.index[0])-2:dates.get_loc(path.index[-1])]
        source = market_frame.reindex(sd)
        assert source[["r", "sigma", "M", "C", "R"]].notna().all().all()
        assert source.sigma.gt(0).all() and source.near.notna().all()
        target = targets(market_frame, None if window == "long" else signal[window]).reindex(sd)
        assert target.notna().all().all() and target.abs().le(1+1e-12).all().all()
        assert len(path)+1 == len(target)
        for scenario in ("base", "double", "delay"):
            ledger = rb.ledger(path, target, scenario)
            assert len(ledger) == len(path)*len(target.columns)
            frames.append(ledger.assign(window=window))
        paths.append(path.reset_index(names="date").assign(window=window))
        weights_out.append(target.reset_index(names="signal_date").assign(window=window))
    d = pd.concat(frames, ignore_index=True)
    paths = pd.concat(paths, ignore_index=True)
    weights = pd.concat(weights_out, ignore_index=True)
    prev = d.groupby(["window","scenario","strategy"]).equity.shift().fillna(rb.INITIAL)
    d["fee_ret"] = d.fee/prev
    d["gross_ret"] = (d.overnight+d.intraday)/prev
    assert np.allclose(d.gross_ret-d.fee_ret,d.ret,rtol=0,atol=1e-14)
    residual = float((d.equity-prev-d.overnight-d.intraday+d.fee).abs().max())
    assert residual < 1e-7 and d.lots.mod(1).eq(0).all() and (d.signal_date < d.date).all()
    rows = d.merge(paths,on=["window","date"],validate="m:1",suffixes=("","_path"))
    qty = d.groupby(["window","scenario","strategy"]).lots.shift().fillna(0)
    roll = d.groupby(["window","scenario","strategy"]).contract.shift().ne(d.contract)
    traded_out = np.where(roll,qty.abs(),0)
    traded_in = (d.lots-qty.where(~roll,0)).abs()
    fee = 10*np.where(d.scenario.eq("double"),2.,1.)*(traded_out*(1+.000051*rows.old_px)+traded_in*(1+.000051*rows.new_px))
    fee_error = float(np.abs(fee-d.fee).max())
    assert fee_error < 1e-9
    d["turnover"] = 10*(traded_out*rows.old_px+traded_in*rows.new_px)/prev
    # Rebuild a short independent ledger after restarting capital, as a smoke check.
    smoke_path = fullpath.loc["2023-04-17":"2023-05-05"]
    smoke_dates = dates[dates.get_loc(smoke_path.index[0])-2:dates.get_loc(smoke_path.index[-1])]
    smoke_weights = targets(market_frame,signal["legacy"]).reindex(smoke_dates)
    smoke = rb.ledger(smoke_path,smoke_weights,"base")
    assert len(smoke) == len(smoke_path)*len(smoke_weights.columns)
    pd.testing.assert_frame_equal(smoke, rb.ledger(smoke_path,smoke_weights,"base"))
    old = pd.read_csv(PARENT/"results/blend/daily.csv",parse_dates=["date","signal_date"])
    oldearly = pd.read_csv(EARLY/"results/daily.csv",parse_dates=["date","signal_date"])
    checks = {}
    for window, modes in [("legacy",MODES),("early",("A","score"))]:
        for mode in modes:
            a = (old if window == "legacy" else oldearly)
            a = a[(a.strategy.eq(f"{mode}_45" if window=="legacy" else f"{mode}_fixed")) &
                  (True if window=="legacy" else a.window.eq("early"))].sort_values(["scenario","date"]).reset_index(drop=True)
            b = d[d.window.eq(window)&d.strategy.eq(f"{mode}_45")].sort_values(["scenario","date"]).reset_index(drop=True)
            for col in ("scenario","date","signal_date","contract","lots"):
                assert a[col].equals(b[col]), (window,mode,col)
            assert np.array_equal(np.sign(a.target),np.sign(b.target))
            err = float(np.max(np.abs(a.equity-b.equity))/rb.INITIAL)
            assert err < 1e-8
            checks[f"{window}_{mode}"] = err
    metrics = []
    for (w, sc, name), g in d.groupby(["window","scenario","strategy"]):
        for period, f in [("full",g),("omit2025",g[g.date.dt.year.ne(2025)]),*g.groupby(g.date.dt.year)]:
            metrics.append(dict(window=w,scenario=sc,strategy=name,period=str(period),**rb.perf(f),
                                fee_ret_sum=f.fee_ret.sum(),turnover=f.turnover.sum(),
                                traded_lots=int(f.traded_lots.sum()),flat_days=int(f.lots.eq(0).sum()),
                                long_days=int(f.lots.gt(0).sum()),short_days=int(f.lots.lt(0).sum()),
                                longest_direction=longest(f.lots),**segment_stats(f)))
    metrics = pd.DataFrame(metrics)
    full = metrics[metrics.period.eq("full")].set_index(["window","scenario","strategy"])
    omit = metrics[metrics.period.eq("omit2025")].set_index(["window","scenario","strategy"])
    attrs, flags, corr = [], [], []
    for window in WINDOWS:
        ret = d[d.window.eq(window)&d.scenario.eq("base")].pivot(index="date",columns="strategy",values="ret")
        names = [f"rule_{x}" for x in RULES]+([] if window == "long" else [f"{mode}_plus_{rule}" for mode in MODES for rule in RULES])
        for name in names:
            reference = "Long15" if name.startswith("rule_") else name.split("_")[0]+"_45"
            x,y = ret[name],ret[reference]
            sx,sy = min(1.,y.std()/x.std()),min(1.,x.std()/y.std())
            risk = (x*sx-y*sy).mean()*252
            def mdd(r):
                nav=(1+r).cumprod()
                return (nav/nav.cummax().clip(lower=1)-1).min()
            attrs.append(dict(window=window,strategy=name,reference=reference,scale_strategy=sx,scale_reference=sy,
                              annual_diff_equal_vol=risk,strategy_mdd=mdd(x*sx),reference_mdd=mdd(y*sy)))
            a,b = full.loc[(window,"base",name)],full.loc[(window,"base",reference)]
            if name.startswith("rule_"):
                bh = full.loc[(window,"base","BH")]
                f = dict(ann_reference=a.ann>b.ann,sharpe_reference=a.sharpe>b.sharpe,
                         ann_control=a.ann>bh.ann,sharpe_control=a.sharpe>bh.sharpe,mdd=a.mdd>=bh.mdd,
                         double=full.loc[(window,"double",name),"ann"]>full.loc[(window,"double",reference),"ann"],
                         delay=full.loc[(window,"delay",name),"ann"]>full.loc[(window,"delay",reference),"ann"],
                         omit2025=True,risk=risk>0)
            else:
                control = full.loc[(window,"base",name.split("_")[0]+"_scaled")]
                f = dict(ann_reference=a.ann>b.ann,sharpe_reference=a.sharpe>b.sharpe,
                         ann_control=a.ann>control.ann,sharpe_control=a.sharpe>control.sharpe,mdd=a.mdd>=b.mdd,
                         double=full.loc[(window,"double",name),"ann"]>=full.loc[(window,"double",reference),"ann"],
                         delay=full.loc[(window,"delay",name),"ann"]>=full.loc[(window,"delay",reference),"ann"],
                         omit2025=omit.loc[(window,"base",name),"ann"]>=omit.loc[(window,"base",reference),"ann"],
                         risk=risk>0)
            flags.append(dict(window=window,strategy=name,reference=reference,**f,window_pass=all(f.values())))
        target = weights[weights.window.eq(window)].set_index("signal_date")
        for left in ret.columns:
            for right in ret.columns:
                if left >= right:
                    continue
                x,y=target[left],target[right]
                corr.append(dict(window=window,left=left,right=right,correlation=x.corr(y),
                                 return_correlation=ret[left].corr(ret[right]),
                                 disagreement_fraction=float((np.sign(x)!=np.sign(y)).mean()),
                                 opposing_fraction=float((np.sign(x)*np.sign(y)<0).mean()),n=len(x)))
    paired = []
    for window in WINDOWS:
        ret=d[d.window.eq(window)&d.scenario.eq("base")].pivot(index="date",columns="strategy",values="ret")
        names=[f"rule_{x}" for x in RULES]+([] if window=="long" else [f"{mode}_plus_{rule}" for mode in MODES for rule in RULES])
        delta=np.column_stack([(ret[n]-ret["Long15" if n.startswith("rule_") else n.split("_")[0]+"_45"]).to_numpy() for n in names])
        rng=np.random.default_rng(20261217)
        for block in (60,120):
            starts=rng.integers(len(delta),size=(5000,int(np.ceil(len(delta)/block))))
            obs=delta.mean(axis=0)*252
            sampled=np.empty((5000,len(names)))
            for i in range(0,5000,100):
                ix=(starts[i:i+100,:,None]+np.arange(block)).reshape(-1,starts.shape[1]*block)[:,:len(delta)]%len(delta)
                sampled[i:i+100]=delta[ix].mean(axis=1)*252
            crit=np.quantile(np.max(np.abs(sampled-obs),axis=1),.95)
            for j,name in enumerate(names):
                lo,hi=np.quantile(sampled[:,j],[.025,.975])
                paired.append(dict(window=window,strategy=name,block=block,estimate=obs[j],low=lo,high=hi,
                                   simultaneous_low=obs[j]-crit,simultaneous_high=obs[j]+crit,critical=crit))
    paired=pd.DataFrame(paired)
    decisions=pd.DataFrame(flags)
    decisions["required_windows_pass"] = decisions.apply(
        lambda row: bool(decisions[(decisions.strategy.eq(row.strategy)) &
                                  decisions.window.isin(["long","legacy"] if row.strategy.startswith("rule_") else ["early","legacy"])]
                         .window_pass.all()),axis=1)
    decisions["historical_support"] = decisions.apply(
        lambda row: bool(paired[(paired.strategy.eq(row.strategy)) &
                               paired.window.isin(["long","legacy"] if row.strategy.startswith("rule_") else ["early","legacy"])]
                         .simultaneous_low.gt(0).all()),axis=1)
    outputs=dict(market=market_frame.reset_index(),scores_early=se.reset_index(names="signal_date"),
                 scores_legacy=ss.reset_index(names="signal_date"),weights=weights,path=paths,daily=d,
                 summary=metrics,attribution=pd.DataFrame(attrs),decisions=decisions,paired=paired,correlations=pd.DataFrame(corr))
    for name,frame in outputs.items():
        frame.to_csv(OUT/f"{name}.csv",index=False)
    info=dict(command=f"{sys.executable} {Path(__file__)}",python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
              certificate_data_id=st["data_id"],certificate_version=st["version"],scope="historical_diagnostic_only",
              first_prediction_comparison="PASS; frozen predictions only, not upstream PIT",original_replay=checks,
              market_cut_and_perturbation="PASS 2025-06-30",boundary_and_hand_fixture="PASS",
              smoke_repeat="PASS",ledger_residual=residual,fee_error=fee_error,integer_lots="PASS",
              window_days={w:int(len(fullpath.loc[s:"2026-12-16"])) for w,s in WINDOWS.items()},
              missing_pair_by_window={w:int(market_frame.reindex(dates[dates.get_loc(pd.Timestamp(s))-2:dates.get_loc(pd.Timestamp("2026-12-16"))]).missing_pair.sum()) for w,s in WINDOWS.items()},
              segment_note="compounded daily net returns of contiguous nonzero actual lot direction, not trade-level P&L; boundary segments may be censored",
              bootstrap="5000 circular paired draws, 60/120 blocks, seed 20261217, common indices by window/block, simultaneous max absolute centered deviation",
              risk_note="post-hoc equal volatility scaling of net daily returns, not tradable",
              pit="BLOCKED",independent_holdout="NOT_RUN",fills_and_margin="NOT_RUN",future_profit="NOT_ASSESSED",
              sha256={str(p):digest(p) for p in [ROOT/"strategy.json",cert_path,*inputs,Path(__file__),*sorted(OUT.glob("*.csv"))]})
    (OUT/"validation.json").write_text(json.dumps(info,indent=2,ensure_ascii=False))
    print(json.dumps(info,indent=2,ensure_ascii=False),flush=True)
    print("\nDECISIONS\n"+decisions.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
