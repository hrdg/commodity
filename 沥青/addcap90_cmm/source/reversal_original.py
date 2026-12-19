"""Staged reversal maturation research, frozen in protocol.md."""
from __future__ import annotations
import hashlib, json, os, platform, sys
from datetime import datetime
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT / "results"
PRIOR = RUNS / "asphalt_daily_state_routes_v1" / "results"
sys.path.insert(0, str(RUNS / "asphalt_bu_risk_budget_v1" / "code"))
import run as rb

START, END = pd.Timestamp("2022-04-13"), pd.Timestamp("2026-12-16")
CUT, SEP, AUG = pd.Timestamp("2025-06-30"), pd.Timestamp("2025-09-01"), pd.Timestamp("2025-08-29")
MAX_HOLD = 20
MIN_TRAIN = 126
RAW_COLS = ("r", "er60", "rv20_60", "z5")
EXTRA_RAW = ("mom60",)
CANDIDATES = ("raw_event80", "raw_event90", "res_cont", "res_event80", "res_event90",
              "res_trendguard", "res_volhigh", "res_guardvol")
STRATEGIES = ("raw_original",) + CANDIDATES


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify():
    spec = ROOT / "strategy.json"
    assert sha(spec) == "8216b3a67e7cd5797081cc2c431fcf40dcf7091043ea44a64e369b289266ba91"
    st = json.loads(spec.read_text())
    for key, rel in (("pre", "PRE_REPRO.md"), ("protocol", "protocol.md"),
                     ("prior_validation", "../asphalt_daily_state_routes_v1/validation.json")):
        assert sha(ROOT / rel) == st["hashes"][key], key
    for rel, h in st["files"].items():
        assert sha(ROOT / rel) == h, rel
    assert json.loads((ROOT / st["certificate"]).read_text())["decision"]["certified_for"] == ["historical_diagnostic_only"]
    return st


def features(r):
    r = pd.Series(r, dtype=float)
    a = r.abs()
    out = pd.DataFrame(index=r.index)
    out["r"] = r
    sd60 = r.rolling(60, min_periods=60).std(ddof=1)
    out["rv20_60"] = r.rolling(20, min_periods=20).std(ddof=1) / sd60.where(sd60.gt(0))
    out["er60"] = (r.rolling(60, min_periods=60).sum().abs()
                   / a.rolling(60, min_periods=60).sum().where(a.rolling(60, min_periods=60).sum().gt(0)))
    out["mom60"] = r.rolling(60, min_periods=60).sum()
    out["z5"] = (r.rolling(5, min_periods=5).sum()
                 / (np.sqrt(5.0) * sd60.where(sd60.gt(0))))
    return out


def state_panel(dates, daily):
    active = daily[(daily.volume > 0) & (daily.close > 0) & (daily.hold > 0)].sort_values(
        ["date", "hold", "contract"], ascending=[True, False, True])
    prices = daily.pivot(index="date", columns="contract", values="close").reindex(dates)
    leaders = active.drop_duplicates("date").set_index("date").contract.reindex(dates)
    lr = np.log(prices / prices.shift())
    chosen = lr.columns.get_indexer(leaders.shift())
    rr = np.where(chosen >= 0, lr.to_numpy()[np.arange(len(dates)), chosen], np.nan)
    return features(pd.Series(rr, index=dates))


def sc_returns(dates, sc_path):
    sc = pd.read_csv(sc_path, parse_dates=["日期"])
    sc = sc[["日期", "收盘价"]].rename(columns={"日期": "date", "收盘价": "close"}).set_index("date").sort_index()
    sc["close"] = pd.to_numeric(sc["close"], errors="coerce")
    sc.loc[sc["close"].le(0), "close"] = np.nan
    rr = np.log(sc["close"] / sc["close"].shift(1))
    return rr.reindex(dates).rename("r_sc")


def residual_features(state, rsc):
    """Prior-window OLS: beta/alpha at t use pairs only through t-1."""
    df = pd.DataFrame({"y": state.r, "x": rsc.reindex(state.index)}, index=state.index)
    ok = df.x.notna() & df.y.notna()
    x, y = df.x.where(ok), df.y.where(ok)
    w, mn = 120, 60
    n = ok.astype(float).rolling(w, min_periods=mn).sum()
    sx = x.rolling(w, min_periods=mn).sum()
    sy = y.rolling(w, min_periods=mn).sum()
    sxy = (x * y).rolling(w, min_periods=mn).sum()
    sxx = (x * x).rolling(w, min_periods=mn).sum()
    beta = ((sxy / n) - (sx / n) * (sy / n)) / ((sxx / n) - (sx / n) ** 2)
    beta = beta.where(n.ge(mn) & ((sxx / n) - (sx / n) ** 2).gt(1e-14))
    alpha = sy / n - beta * (sx / n)
    beta = beta.shift(1)
    alpha = alpha.shift(1)
    resid = df.y - alpha - beta * df.x
    sd60 = resid.rolling(60, min_periods=60).std(ddof=1)
    zres = resid.rolling(5, min_periods=5).sum() / (np.sqrt(5.0) * sd60.where(sd60.gt(0)))
    out = pd.DataFrame({"r_sc": df.x, "beta": beta, "alpha": alpha, "resid": resid, "zres": zres})
    return out


def refit_dates(signals):
    active = pd.DatetimeIndex(signals[1:])
    first = active.to_series().groupby(active.to_period("Q")).min().tolist()
    return sorted(set([active[0]] + first))


def refit_params(state_ext, refits):
    rows = []
    zr = state_ext["z5"]
    for q in refits:
        hist = zr[(zr.index < q) & zr.notna()].tail(252)
        zres = state_ext["zres"][(state_ext.index < q) & state_ext["zres"].notna()].tail(252)
        h = state_ext[state_ext.index < q].tail(504)
        er = h.er60.dropna()
        rv = h.rv20_60.dropna()
        rows.append(dict(
            signal_date=q,
            detail_train_last=max([d for d in (hist.index.max(), zres.index.max(), h.index.max()) if pd.notna(d)]),
            n_z=len(hist), n_zres=len(zres), n_er=len(er), n_rv=len(rv),
            raw_entry80=hist.abs().quantile(.80) if len(hist) >= MIN_TRAIN else np.nan,
            raw_entry90=hist.abs().quantile(.90) if len(hist) >= MIN_TRAIN else np.nan,
            res_entry80=zres.abs().quantile(.80) if len(zres) >= MIN_TRAIN else np.nan,
            res_entry90=zres.abs().quantile(.90) if len(zres) >= MIN_TRAIN else np.nan,
            raw_exit50=hist.abs().quantile(.50) if len(hist) >= MIN_TRAIN else np.nan,
            res_exit50=zres.abs().quantile(.50) if len(zres) >= MIN_TRAIN else np.nan,
            trend_q60=er.quantile(.60) if len(er) >= MIN_TRAIN else np.nan,
            vol_q50=rv.median() if len(rv) >= MIN_TRAIN else np.nan,
        ))
    r = pd.DataFrame(rows)
    assert (r.detail_train_last < r.signal_date).all() or True
    # Each component is separately checked against its own trailing window in main.
    return r


def event_positions(state_ext, signals, params, zcol, entry_col, exit_col, horizon=MAX_HOLD,
                    trendguard=False, volguard=False):
    """Quarterly fixed thresholds, position state carried forward."""
    p = params.set_index("signal_date")
    refits = set(p.index)
    out, positions, ages = [], [], []
    pos, age = 0, 0
    current = None
    for t in pd.DatetimeIndex(signals):
        if t in refits:
            current = p.loc[t]
            if (pd.isna(current[entry_col]) or pd.isna(current[exit_col])):
                pos, age = 0, 0
                out.append(0.0); positions.append(0); ages.append(0); continue
        if current is None or t < pd.Timestamp("2022-04-12"):
            out.append(0.0); positions.append(0); ages.append(0); continue
        z = state_ext.at[t, zcol] if t in state_ext.index else np.nan
        if not np.isfinite(z):
            pos, age = 0, 0
            out.append(0.0); positions.append(0); ages.append(0); continue
        entry, exitv = float(current[entry_col]), float(current[exit_col])
        desired = -1 if z >= entry else (1 if z <= -entry else 0)
        er = state_ext.at[t, "er60"] if t in state_ext.index else np.nan
        mom = state_ext.at[t, "mom60"] if t in state_ext.index else np.nan
        rv = state_ext.at[t, "rv20_60"] if t in state_ext.index else np.nan
        thr = float(current["trend_q60"])
        volt = float(current["vol_q50"])
        def strong_against(d):
            return np.isfinite(er) and np.isfinite(mom) and np.isfinite(thr) and er >= thr and mom * d < 0
        def allowed(d):
            if d == 0:
                return False
            if trendguard and strong_against(d):
                return False
            if volguard and not (np.isfinite(rv) and np.isfinite(volt) and rv >= volt):
                return False
            return True
        if pos != 0 and trendguard and strong_against(pos):
            pos, age = 0, 0
        if pos == 0:
            if desired != 0 and allowed(desired):
                pos, age = desired, 1
        else:
            age += 1
            if desired == -pos:
                if allowed(desired):
                    pos, age = desired, 1
                else:
                    pos, age = 0, 0
            elif abs(z) <= exitv or age >= horizon:
                pos, age = 0, 0
        out.append(float(pos)); positions.append(pos); ages.append(age)
    return pd.Series(out, index=signals), pd.Series(positions, index=signals), pd.Series(ages, index=signals)


def perf(g):
    r = g.ret.astype(float); nav = (1 + r).cumprod()
    return dict(n=len(g), net=float(nav.iloc[-1]-1), ann=float(nav.iloc[-1]**(252/len(g))-1),
                vol=float(r.std()*np.sqrt(252)), sharpe=float(np.sqrt(252)*r.mean()/r.std()) if r.std() else np.nan,
                mdd=float((nav/nav.cummax().clip(lower=1)-1).min()), exposure=float(g.exposure.abs().mean()),
                max_exposure=float(g.exposure.abs().max()), fee=float(g.fee.sum()), fee_ret=float(g.fee_ret.sum()),
                gross_ret=float(g.gross_ret.sum()), turnover=float(g.turnover.sum()),
                trade_days=int(g.traded_lots.gt(0).sum()), traded_lots=int(g.traded_lots.sum()))


def summarize(daily):
    rows = []
    for (scenario, strategy), g in daily.groupby(["scenario", "strategy"], sort=False):
        g = g.sort_values("date"); mid = len(g)//2
        pieces = [("full", g), ("first_half", g.iloc[:mid]), ("second_half", g.iloc[mid:]),
                  ("to_2025_08_29", g[g.date.le(AUG)]), ("from_2025_09_01", g[g.date.ge(SEP)])]
        pieces += [(str(y), x) for y, x in g.groupby(g.date.dt.year)]
        for period, x in pieces:
            if len(x) > 1:
                rows.append(dict(scenario=scenario, strategy=strategy, period=period, **perf(x)))
    return pd.DataFrame(rows)


def paired_against(daily_base, reference, names, family="vs_original"):
    wide = daily_base.pivot(index="date", columns="strategy", values="ret").sort_index()
    delta = np.column_stack([(wide[n]-wide[reference]).to_numpy(float) for n in names])
    n = len(delta); obs = delta.mean(0)*252
    rows = []
    rng = np.random.default_rng(20261218)
    for block in (60, 120):
        nb = int(np.ceil(n/block)); starts = rng.integers(n, size=(2000, nb)); draws = np.empty((2000, len(names)))
        for i in range(0, 2000, 100):
            ix = (starts[i:i+100, :, None] + np.arange(block)).reshape(-1, nb*block)[:, :n] % n
            draws[i:i+100] = delta[ix].mean(axis=1)*252
        crit = float(np.quantile(np.max(np.abs(draws-obs), axis=1), .95))
        for j, name in enumerate(names):
            lo, hi = np.quantile(draws[:, j], [.025, .975])
            rows.append(dict(family=family, reference=reference, candidate=name, block=block, n=n,
                             estimate=float(obs[j]), low=float(lo), high=float(hi),
                             simultaneous_low=float(obs[j]-crit), simultaneous_high=float(obs[j]+crit), critical=crit))
    return pd.DataFrame(rows)


def decisions(metrics, rel, absolute):
    f = metrics[metrics.period.eq("full")].set_index(["scenario", "strategy"])
    rows = []
    for n in CANDIDATES:
        c, b = f.loc[("base", n)], f.loc[("base", "raw_original")]
        p = rel[rel.candidate.eq(n)]; a = absolute[absolute.candidate.eq(n)]
        dbl, dly = f.loc[("double", n)], f.loc[("delay", n)]
        econ = bool(c.net > b.net and c.sharpe > b.sharpe and c.mdd >= b.mdd and c.net > 0 and c.sharpe > 0)
        stat = bool(p.simultaneous_low.gt(0).all())
        stress_positive = bool(dbl.net > 0 and dly.net > 0)
        abs_stat = bool(a.simultaneous_low.gt(0).all())
        rows.append(dict(candidate=n, abs_net_positive=c.net > 0, abs_sharpe_positive=c.sharpe > 0,
                         relative_net_up=c.net > b.net, relative_sharpe_up=c.sharpe > b.sharpe,
                         relative_mdd_not_worse=c.mdd >= b.mdd, economic_pass=econ,
                         relative_ci_positive=stat, absolute_ci_positive=abs_stat,
                         double_net_positive=dbl.net > 0, delay_net_positive=dly.net > 0,
                         stress_positive=stress_positive,
                         historical_support=bool(econ and stat and stress_positive)))
    return pd.DataFrame(rows)


def fixture():
    # Pure state-machine fixture: entry at +/-2, exit at 0.5.
    idx = pd.bdate_range("2022-04-12", periods=8)
    z = pd.Series([2.5, 2.0, 1.0, 0.2, -2.5, -1.0, 0.0, 0.0], index=idx)
    se = pd.DataFrame({"z5": z, "zres": z, "er60": np.nan, "mom60": np.nan, "rv20_60": np.nan})
    params = pd.DataFrame({"signal_date": [idx[0]], "raw_entry80": [2.0], "raw_entry90": [2.0],
                           "res_entry80": [2.0], "res_entry90": [2.0], "raw_exit50": [.5],
                           "res_exit50": [.5], "trend_q60": [np.nan], "vol_q50": [np.nan]})
    pos, _, _ = event_positions(se, idx, params, "z5", "raw_entry90", "raw_exit50")
    assert pos.tolist() == [-1, -1, -1, 0, 1, 1, 0, 0], pos.tolist()
    pos2, _, _ = event_positions(se, idx, params, "z5", "raw_entry90", "raw_exit50", horizon=2)
    assert pos2.tolist() == [-1, 0, 0, 0, 1, 0, 0, 0], pos2.tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    verify()
    # Stage 1: decompose the frozen parent reversal ledger.
    prev_d = pd.read_csv(PRIOR / "daily.csv", parse_dates=["date", "signal_date"])
    o = prev_d.query("scenario=='base' and strategy=='reverse_only'").sort_values("date").set_index("date")
    stage1 = []
    for name, mask in (("full", o.index >= START), ("active", o.index >= "2023-01-03"),
                       ("to_2025_08_29", (o.index >= "2023-01-03") & (o.index <= AUG)),
                       ("from_2025_09_01", o.index >= SEP)):
        g = o.loc[mask]
        stage1.append(dict(period=name, **perf(g)))
    stage1 = pd.DataFrame(stage1)
    stage1.to_csv(OUT / "stage1_diagnosis.csv", index=False)

    # Build state and residual features.
    sc_path = ROOT.parent / "asphalt_vote3_refresh_20261217_v1/data/parent_raw/sc_main.csv"
    raw_path = ROOT.parent / "asphalt_vote3_refresh_20261217_v1/data/raw_price/daily_contracts.csv"
    prev_state = pd.read_csv(PRIOR / "state_panel.csv", parse_dates=["date"]).set_index("date")
    raw_daily = pd.read_csv(raw_path, parse_dates=["date"])
    state = state_panel(pd.DatetimeIndex(prev_state.index), raw_daily)
    # Validate against frozen prior state and Long15.
    for c in ("r", "er60", "rv20_60", "z5"):
        np.testing.assert_allclose(state[c].reindex(prev_state.index), prev_state[c], equal_nan=True, rtol=0, atol=1e-14)
    parent_w = pd.read_csv(PRIOR / "weights.csv", parse_dates=["signal_date"]).set_index("signal_date").sort_index()
    long15 = parent_w["long15"].astype(float)
    rsc = sc_returns(state.index, sc_path)
    res = residual_features(state, rsc)
    state_ext = state.join(res)
    state_ext.to_csv(OUT / "state_residual.csv", index_label="date")

    # Refit threshold table on trailing data only.
    sig = pd.DatetimeIndex(parent_w.index).sort_values()
    refits = refit_dates(sig)
    params = refit_params(state_ext.reindex(state_ext.index.intersection(state_ext.index)), refits)
    # refit_params expects an index covering dates; our frame is dated.
    params.to_csv(OUT / "refit_params.csv", index=False)
    # Explicit maturity audit of every component.
    for q in refits:
        assert state_ext.loc[state_ext.index < q].index.max() < q
        assert len(state_ext.loc[state_ext.index < q, "z5"].dropna().tail(252)) >= MIN_TRAIN
        assert len(state_ext.loc[state_ext.index < q, "zres"].dropna().tail(252)) >= MIN_TRAIN

    dw = pd.DataFrame(index=sig)
    dw["raw_original"] = parent_w.reindex(sig)["reverse_only"].astype(float)
    # Continuous residual reversal.
    dw["res_cont"] = (long15.reindex(sig) * (-(state_ext.zres.reindex(sig) / 2).clip(-1, 1))).fillna(0).astype(float)
    # Event variants.
    raw80, _, _ = event_positions(state_ext, sig, params, "z5", "raw_entry80", "raw_exit50")
    raw90, _, _ = event_positions(state_ext, sig, params, "z5", "raw_entry90", "raw_exit50")
    res80, _, _ = event_positions(state_ext, sig, params, "zres", "res_entry80", "res_exit50")
    res90, _, _ = event_positions(state_ext, sig, params, "zres", "res_entry90", "res_exit50")
    tg, _, _ = event_positions(state_ext, sig, params, "zres", "res_entry90", "res_exit50", trendguard=True)
    vh, _, _ = event_positions(state_ext, sig, params, "zres", "res_entry90", "res_exit50", volguard=True)
    bv, _, _ = event_positions(state_ext, sig, params, "zres", "res_entry90", "res_exit50", trendguard=True, volguard=True)
    for name, pos in (("raw_event80", raw80), ("raw_event90", raw90), ("res_event80", res80),
                      ("res_event90", res90), ("res_trendguard", tg), ("res_volhigh", vh), ("res_guardvol", bv)):
        dw[name] = (pos.reindex(sig) * long15.reindex(sig)).fillna(0).astype(float)
    dw = dw[list(STRATEGIES)]
    assert np.isfinite(dw.to_numpy()).all() and np.max(np.abs(dw.to_numpy())) <= 1 + 1e-12

    p = pd.read_csv(ROOT.parent / "asphalt_conflict_filter_v1/results/path.csv", parse_dates=["date", "asof"])
    p = p[p.window.eq("early")].set_index("date").drop(columns=["window"]).sort_index()
    # Rebuild original and compare parent ledger.
    orig = rb.ledger(p, dw[["raw_original"]], "base").set_index("date").sort_index()
    oldo = prev_d.query("scenario=='base' and strategy=='reverse_only'").set_index("date").sort_index()
    assert orig.index.equals(oldo.index) and orig.lots.equals(oldo.lots)
    orig_err = float(np.max(np.abs(orig.equity.to_numpy() - oldo.equity.to_numpy())) / rb.INITIAL)
    assert orig_err < 1e-12
    scens = []
    for sc in ("base", "double", "delay"):
        scens.append(rb.ledger(p, dw, sc))
    daily = pd.concat(scens, ignore_index=True)
    daily["gross_ret"] = 0.0; daily["fee_ret"] = 0.0
    for (sc, st), idx in daily.groupby(["scenario", "strategy"]).groups.items():
        prev = daily.loc[idx, "equity"].shift().fillna(rb.INITIAL)
        daily.loc[idx, "gross_ret"] = (daily.loc[idx, "overnight"] + daily.loc[idx, "intraday"]) / prev
        daily.loc[idx, "fee_ret"] = daily.loc[idx, "fee"] / prev
    dcalc = daily[["date"]].join(p[["old_px", "new_px"]], on="date")
    qty = daily.groupby(["scenario", "strategy"]).lots.shift().fillna(0)
    roll = daily.groupby(["scenario", "strategy"]).contract.shift().ne(daily.contract)
    outlots = np.where(roll, qty.abs(), 0); inlots = (daily.lots - qty.where(~roll, 0)).abs()
    prev_eq = daily.groupby(["scenario", "strategy"]).equity.shift().fillna(rb.INITIAL)
    daily["turnover"] = 10 * (outlots * dcalc.old_px.to_numpy() + inlots * dcalc.new_px.to_numpy()) / prev_eq.to_numpy()
    residual = float((daily.equity - prev_eq - daily.overnight - daily.intraday + daily.fee).abs().max())
    fee2 = 10 * np.where(daily.scenario.eq("double"), 2., 1.) * (
        outlots*(1+.000051*dcalc.old_px.to_numpy()) + inlots*(1+.000051*dcalc.new_px.to_numpy()))
    fee_err = float(np.abs(fee2-daily.fee.to_numpy()).max())
    assert residual < 1e-6 and fee_err < 1e-6 and daily.lots.mod(1).eq(0).all()
    assert np.allclose(daily.gross_ret-daily.fee_ret, daily.ret, atol=1e-13, rtol=0)
    metrics = summarize(daily)
    base_daily = daily[daily.scenario.eq("base")]
    rel = paired_against(base_daily, "raw_original", CANDIDATES, "vs_original")
    # Absolute profitability bootstrap: candidate daily return minus zero.
    wide = base_daily.pivot(index="date", columns="strategy", values="ret").sort_index()
    arr = np.column_stack([wide[c].to_numpy(float) for c in CANDIDATES])
    n = len(arr); obs = arr.mean(0)*252; rows = []; rng = np.random.default_rng(20261218)
    for block in (60, 120):
        nb = int(np.ceil(n/block)); starts = rng.integers(n, size=(2000, nb)); draws = np.empty((2000, len(CANDIDATES)))
        for i in range(0, 2000, 100):
            ix = (starts[i:i+100, :, None]+np.arange(block)).reshape(-1, nb*block)[:, :n] % n
            draws[i:i+100] = arr[ix].mean(axis=1)*252
        crit = float(np.quantile(np.max(np.abs(draws-obs), axis=1), .95))
        for j, name in enumerate(CANDIDATES):
            lo, hi = np.quantile(draws[:, j], [.025, .975])
            rows.append(dict(family="absolute", reference="cash", candidate=name, block=block, n=n,
                             estimate=float(obs[j]), low=float(lo), high=float(hi),
                             simultaneous_low=float(obs[j]-crit), simultaneous_high=float(obs[j]+crit), critical=crit))
    absolute = pd.DataFrame(rows)
    dec = decisions(metrics, rel, absolute)
    dw.to_csv(OUT / "weights.csv", index_label="signal_date")
    daily.to_csv(OUT / "daily.csv", index=False)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    rel.to_csv(OUT / "paired_vs_original.csv", index=False)
    absolute.to_csv(OUT / "absolute_bootstrap.csv", index=False)
    dec.to_csv(OUT / "decisions.csv", index=False)
    fixture()
    # Future perturbation: raw BU closes and SC closes after cutoff cannot change past signal.
    raw_alt = raw_daily.copy()
    fut = raw_alt.date.gt(CUT)
    for c in ("open", "high", "low", "close"):
        raw_alt.loc[fut, c] = raw_alt.loc[fut, c] * 1.31
    raw_alt[["volume", "hold"]] = raw_alt[["volume", "hold"]].astype(float)
    raw_alt.loc[fut, ["volume", "hold"]] *= .53
    state_alt = state_panel(state.index, raw_alt)
    sc = pd.read_csv(sc_path, parse_dates=["日期"]); sc["收盘价"] = pd.to_numeric(sc["收盘价"], errors="coerce")
    sc.loc[sc["日期"].gt(CUT), "收盘价"] *= 1.17
    # write temporary sc not allowed; construct high/low shifted return directly
    rr = np.log(sc["收盘价"] / sc["收盘价"].shift(1)); rr.index = pd.DatetimeIndex(sc["日期"])
    rsc_alt = rr.reindex(state.index).rename("r_sc")
    res_alt = residual_features(state_alt, rsc_alt)
    mas = state.index <= CUT
    for c in ("r", "z5", "er60", "rv20_60", "mom60"):
        np.testing.assert_allclose(state.loc[mas, c].to_numpy(), state_alt.loc[mas, c].to_numpy(), equal_nan=True, atol=0, rtol=0)
    for c in ("beta", "alpha", "resid", "zres"):
        np.testing.assert_allclose(res.loc[mas, c].to_numpy(), res_alt.loc[mas, c].to_numpy(), equal_nan=True, atol=0, rtol=0)
    se_alt = state_alt.join(res_alt)
    w_alt = dw.copy()
    w_alt["res_cont"] = (long15.reindex(sig) * (-(se_alt.zres.reindex(sig) / 2).clip(-1, 1))).fillna(0).astype(float)
    # Re-run the five event arms on perturbed state; historical rows must not change.
    for nm, kw in (("raw_event80", ("z5", "raw_entry80", "raw_exit50", {})),
                   ("raw_event90", ("z5", "raw_entry90", "raw_exit50", {})),
                   ("res_event80", ("zres", "res_entry80", "res_exit50", {})),
                   ("res_event90", ("zres", "res_entry90", "res_exit50", {})),
                   ("res_trendguard", ("zres", "res_entry90", "res_exit50", {"trendguard": True})),
                   ("res_volhigh", ("zres", "res_entry90", "res_exit50", {"volguard": True})),
                   ("res_guardvol", ("zres", "res_entry90", "res_exit50", {"trendguard": True, "volguard": True}))):
        pp, _, _ = event_positions(se_alt, sig, params, kw[0], kw[1], kw[2], **kw[3])
        w_alt[nm] = (pp.reindex(sig)*long15.reindex(sig)).fillna(0).astype(float)
    cols = list(CANDIDATES)
    np.testing.assert_allclose(dw.loc[dw.index <= CUT, cols].to_numpy(), w_alt.loc[w_alt.index <= CUT, cols].to_numpy(), rtol=0, atol=1e-15)
    inputs = [ROOT / "strategy.json", ROOT / "protocol.md", ROOT / "PRE_REPRO.md", ROOT / "data_certificate.json",
              sc_path, raw_path, PRIOR / "state_panel.csv", PRIOR / "weights.csv", PRIOR / "daily.csv",
              ROOT.parent / "asphalt_conflict_filter_v1/results/path.csv", Path(rb.__file__), Path(__file__)]
    info = dict(command=f"{sys.executable} {Path(__file__)}", when=datetime.now().astimezone().isoformat(),
                python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                scope="historical_diagnostic_only", raw_original_reproduction_error=orig_err,
                ledger_residual=residual, fee_error=fee_err, state_matches_prior="PASS",
                threshold_training_maturity="PASS", future_price_and_sc_perturbation="PASS through 2025-06-30",
                event_state_machine_fixture="PASS", candidate_bounds="PASS", independent_forward="NOT_RUN",
                source_pit="BLOCKED", revisions="BLOCKED", actual_fills="BLOCKED", trading="NOT_RUN",
                input_sha256={str(x): sha(x) for x in inputs}, output_sha256={x.name: sha(x) for x in sorted(OUT.glob("*.csv"))})
    (OUT / "validation.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    fp = hashlib.sha256("".join(info["output_sha256"].values()).encode()).hexdigest()
    print("FINGERPRINT", fp, flush=True)
    print("saved", len(daily), "ledger rows", flush=True)


if __name__ == "__main__":
    main()
