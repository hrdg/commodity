from pathlib import Path
import hashlib
import json
import platform
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SRC = ROOT.parent / "asphalt_vote3_refresh_20261217_v1"
DATA = SRC / "data"
FILES = [DATA / "raw_price/daily_contracts.csv", DATA / "raw_price/contract_metadata.csv",
         DATA / "intraday15_actual_extended.csv", DATA / "bu9999_intraday_endpoints_extended.csv",
         ROOT.parent / "asphalt_vote3_all_fixes_v1/results/targets.csv",
         SRC / "results/vote3_daily_20261216.csv"]
START, END = pd.Timestamp("2021-04-09"), pd.Timestamp("2026-12-16")
INITIAL = 1_000_000.


def load():
    daily = pd.read_csv(FILES[0], parse_dates=["date"])
    meta = pd.read_csv(FILES[1], parse_dates=["expiry_date"])
    daily = daily.merge(meta[["contract", "expiry_date"]], how="left", validate="m:1")
    assert not daily.duplicated(["date", "contract"]).any()
    bars = pd.read_csv(FILES[2], parse_dates=["datetime"])
    bars["date"] = bars.datetime.dt.normalize()
    bars["hm"] = bars.datetime.dt.strftime("%H:%M")
    ep = pd.read_csv(FILES[3], parse_dates=["datetime"])
    dates = pd.DatetimeIndex(ep.loc[ep.datetime.dt.hour.eq(15), "datetime"].dt.normalize()).sort_values()
    assert dates.is_unique
    raw = pd.read_csv(FILES[4], parse_dates=["date"])
    votes = raw[raw.schedule.eq("12m")].pivot(index="date", columns="variant", values="target")
    votes = votes[["expanding_z", "oof_quantile_reset"]].copy()
    votes.columns = ["A", "Q"]
    leg = pd.read_csv(FILES[5], parse_dates=["signal_date"]).set_index("signal_date")
    assert votes.A.equals(leg.majority_target.astype(float).rename("A"))
    votes["P"] = leg["60d_28_top20_direction"]
    assert votes.isin([-1, 0, 1]).all().all()
    return dates, daily, bars, votes


def setup(dates, daily, votes):
    active = daily[(daily.volume > 0) & (daily.close > 0) & (daily.hold > 0)].sort_values(
        ["date", "hold", "contract"], ascending=[True, False, True])
    prices = daily.pivot(index="date", columns="contract", values="close").reindex(dates)
    leaders = active.drop_duplicates("date").set_index("date").contract.reindex(dates)
    ret = np.log(prices / prices.shift())
    chosen = ret.columns.get_indexer(leaders.shift())
    r = pd.Series(np.where(chosen >= 0, ret.values[np.arange(len(dates)), chosen], np.nan), index=dates)
    sigma = r.rolling(60).std() * np.sqrt(252)
    size = (.15 / sigma).where(sigma.gt(0), 0.).clip(upper=1)
    trend = sum(np.sign(r.rolling(n).sum()) for n in [20, 60, 120]) / 3
    days = dates[(dates >= START) & (dates <= END)]
    prev = dates[dates.get_loc(START)-2:dates.get_loc(days[-1])]
    pool = active[(active.volume > 1000) & ((active.expiry_date-active.date).dt.days > 30)]
    by_day = {d: x for d, x in pool.groupby("date")}
    route, curves, current = [], {}, None
    for t in prev:
        f = by_day[t]
        top = f.iloc[0]
        far = f[(f.expiry_date - top.expiry_date).dt.days.abs() >= 30]
        curves[t] = (np.sign((top.close - far.iloc[0].close) *
                     (far.iloc[0].expiry_date - top.expiry_date).days) if len(far) else 0)
        if t == prev[0]:
            continue
        cur = f[f.contract == current]
        if cur.empty:
            current = top.contract
        else:
            old = cur.iloc[0]
            later = f[(f.expiry_date > old.expiry_date) & (f.hold > 1.2 * old.hold)]
            if not later.empty:
                current = later.iloc[0].contract
        route.append((t, current, prices.loc[t, current]))
    path = pd.DataFrame(route, index=days, columns=["asof", "contract", "ref"])
    v = votes.reindex(prev)
    k = size.loc[prev]
    b = pd.Series(curves)
    m = trend.loc[prev]
    assert v.notna().all().all() and k.gt(0).all() and m.notna().all()
    weights = pd.DataFrame(dict(BH=1., Long15=k, A=v.A, Q=v.Q, A15=v.A*k, Q15=v.Q*k,
        Consensus15=v.A.where(v.A == v.Q, 0)*k, P60=v.P*k, Curve15=b*k, Trend15=m*k,
        Raw15=(v.P+b+m)/3*k))
    assert weights.abs().le(1).all().all()
    return path, weights


def executions(path, bars):
    op = bars.loc[bars.hm.eq("09:15")].set_index(["date","contract"])
    mark = (bars[bars.hm.between("09:00","15:00") & bars.volume.gt(0)]
            .sort_values("datetime").groupby(["date","contract"]).tail(1)
            .set_index(["date","contract"]))
    assert op.index.is_unique
    keys = pd.MultiIndex.from_arrays([path.index, path.contract])
    prior = pd.MultiIndex.from_arrays([path.index, path.contract.shift().fillna(path.contract)])
    path = path.copy()
    for key, prefix in [(keys, "new"), (prior, "old")]:
        x = op.loc[key]
        assert (x.open.gt(0) & x.volume.gt(0)).all()
        path[prefix+"_px"] = x.open.to_numpy()
        path[prefix+"_vol"] = x.volume.to_numpy()
    path["mark"] = mark.loc[keys].close.to_numpy()
    path["clock"] = mark.loc[keys].hm.to_numpy()
    assert path.mark.gt(0).all() and path.ref.gt(0).all()
    return path


def ledger(path, weights, scenario):
    cost = 2 if scenario == "double" else 1
    active = weights.iloc[:-1] if scenario == "delay" else weights.iloc[1:]
    assert (active.index.to_numpy() <= path["asof"].to_numpy()).all()
    rows = []
    for name in active:
        equity, qty, prior, last, exposure = INITIAL, 0, 0., None, 0.
        scaled = name not in ("BH","A","Q","X28","X46")
        for bar, (stamp, target) in zip(path.itertuples(), active[name].items()):
            roll = last != bar.contract
            adjust = roll or np.sign(qty) != np.sign(target) or (scaled and abs(target-exposure) >= .1)
            new = int(target*equity/(10*bar.ref)) if adjust else qty
            out = abs(qty) if roll else 0
            inside = abs(new) if roll else abs(new-qty)
            fee = 10*cost*(out*(.000051*bar.old_px+1)+inside*(.000051*bar.new_px+1))
            overnight = qty*10*(bar.old_px-prior)
            intraday = new*10*(bar.mark-bar.new_px)
            before = equity
            equity += overnight + intraday - fee
            assert equity > 0 and np.isfinite(equity)
            exposure = new*10*bar.mark/equity
            rows.append((bar.Index, bar.contract, scenario, name, stamp, target, new,
                         out+inside, max(out/bar.old_vol, inside/bar.new_vol), overnight,
                         intraday, fee, equity, equity/before-1, exposure))
            qty, prior, last = new, bar.mark, bar.contract
    return pd.DataFrame(rows, columns="date contract scenario strategy signal_date target lots traded_lots participation overnight intraday fee equity ret exposure".split())


def perf(g):
    r = g.ret
    nav = (1+r).cumprod()
    return dict(net=nav.iloc[-1]-1, ann=nav.iloc[-1]**(252/len(g))-1,
                vol=r.std()*np.sqrt(252), sharpe=np.sqrt(252)*r.mean()/r.std(),
                mdd=(nav/nav.cummax().clip(lower=1)-1).min(),
                exposure=g.exposure.abs().mean(), max_exposure=g.exposure.abs().max(),
                fee=g.fee.sum(), trade_days=g.traded_lots.gt(0).sum(),
                peak_participation=g.participation.max())


def summarize(d):
    rows = []
    for (scenario, name), g in d.groupby(["scenario","strategy"]):
        y = g.date.dt.year
        for label, group in [("full",g), ("recent",g[y>=2024])]+[
                (f"{k}",g[y==k]) for k in y.unique()]+[
                (f"omit{k}",g[y!=k]) for k in y.unique()]:
            rows.append(dict(scenario=scenario, strategy=name, period=label, **perf(group)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"metrics.csv",index=False)
    print(table.query("scenario=='base' and period=='full'").round(4).to_string(index=False))
    r = d[d.scenario.eq("base")].pivot(index="date",columns="strategy",values="ret")
    rng = np.random.default_rng(20261217)
    start = rng.integers(len(r),size=(5000,int(np.ceil(len(r)/60))))
    ix = (start[:,:,None]+np.arange(60)).reshape(5000,-1)[:,:len(r)] % len(r)
    pairs = []
    for name in r:
        for ref in ["BH","Long15"]:
            delta = (r[name]-r[ref]).to_numpy()
            lo,hi = np.quantile(delta[ix].mean(axis=1)*252,[.025,.975])
            pairs.append(dict(strategy=name,reference=ref,delta=delta.mean()*252,low=lo,high=hi))
    pd.DataFrame(pairs).to_csv(OUT/"paired.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    dates, daily, bars, votes = load()
    path, weights = setup(dates, daily, votes)
    assert len(path) == 1380
    cut = pd.Timestamp("2024-06-28")
    p, w = setup(dates[dates<=cut],daily[daily.date<cut],votes[votes.index<cut])
    pd.testing.assert_frame_equal(p,path.loc[:cut])
    pd.testing.assert_frame_equal(w,weights.loc[:w.index[-1]])
    path = executions(path,bars)
    d = pd.concat([ledger(path, weights, s) for s in ("base","delay","double")], ignore_index=True)
    assert (d.signal_date < d.date).all() and d.groupby("date").contract.nunique().eq(1).all()
    assert d.groupby(["scenario","strategy"]).size().eq(1380).all()
    prev = d.groupby(["scenario","strategy"]).equity.shift().fillna(INITIAL)
    residual = (d.equity-prev-d.overnight-d.intraday+d.fee).abs().max()
    assert residual < 1e-7 and (d.lots % 1 == 0).all()
    rows = d.join(path, on="date",rsuffix="_path")
    q = d.groupby(["scenario","strategy"]).lots.shift().fillna(0)
    roll = d.groupby(["scenario","strategy"]).contract.shift().ne(d.contract)
    fees = 10 * np.where(d.scenario=="double",2.,1.) * (
        np.where(roll,q.abs(),0)*(1+.000051*rows.old_px)
        + (d.lots-q.where(~roll,0)).abs()*(1+.000051*rows.new_px))
    assert np.allclose(fees,d.fee,rtol=0,atol=1e-9)
    d.to_csv(OUT/"daily.csv",index=False)
    path.to_csv(OUT/"path.csv",index_label="date")
    weights.to_csv(OUT/"weights.csv",index_label="signal_date")
    summarize(d)
    files = FILES+[ROOT/"PLAN.md",ROOT/"NO61.md",Path(__file__),ROOT/"code/check_official.py"]
    info = dict(when=datetime.now().astimezone().isoformat(), python=platform.python_version(),
        pandas=pd.__version__,numpy=np.__version__,days=len(path),rolls=int(path.contract.ne(path.contract.shift()).sum()-1),
        prices="PASS",fee_identity="PASS",same_path="PASS",balance_error_max=residual,
        prefix="PASS through 2024-06-28, frozen signals only",raw_pit="BLOCKED",independent_forward="NOT_RUN",
        fills_and_margin="NOT_RUN",future_profit="NOT_ASSESSED",
        sha256={str(f.relative_to(ROOT.parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (OUT/"validation.json").write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
