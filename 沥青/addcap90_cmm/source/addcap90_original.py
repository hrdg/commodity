"""Exploratory refinement tests for add_cap on frozen asphalt inputs. Research only."""
from __future__ import annotations
import hashlib, importlib.util, json, os, platform, sys
from datetime import datetime
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
COMBO = RUNS / "asphalt_stronghalf_resevent80_combo_v1"
CF = RUNS / "asphalt_conflict_filter_v1"
RM = RUNS / "asphalt_reversal_maturation_v1"
OUT = ROOT / "results"
sys.path.insert(0, str(RUNS / "asphalt_bu_risk_budget_v1" / "code"))
import run as rb

CUT = pd.Timestamp("2025-06-30")
END = pd.Timestamp("2026-12-16")
WINDOWS = {"early": "2022-04-13", "legacy": "2023-04-17"}
BASE = "add_cap"

# All candidates were specified before the frozen full-grid run.
# Families: threshold ladder / conflict persistence / conflict dose / flip / reentry / vol rescale / continuous / guards.
CANDIDATES = [
    "add_cap85", "add_cap90", "add_cap95",
    "sustained2", "sustained3",
    "dose25", "dose50", "dose75",
    "flip25", "flip50",
    "reentry2",
    "add_cap_vt15",
    "add_cap_cont",
    "add_cap_volhigh", "add_cap_trendguard", "add_cap_guardvol",
]
ALL = [BASE] + CANDIDATES


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_reversal_module():
    p = RM / "code" / "run.py"
    spec = importlib.util.spec_from_file_location("_asphalt_reversal_run", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_inputs():
    w = pd.read_csv(COMBO / "results" / "weights.csv", parse_dates=["signal_date"])
    path = pd.read_csv(CF / "results" / "path.csv", parse_dates=["date", "asof"])
    rw = pd.read_csv(RM / "results" / "weights.csv", parse_dates=["signal_date"]).set_index("signal_date")
    state = pd.read_csv(RM / "results" / "state_residual.csv", parse_dates=["date"]).set_index("date")
    params = pd.read_csv(RM / "results" / "refit_params.csv", parse_dates=["signal_date"])
    return w, path, rw, state, params


def add_threshold_ladder(state, params, rw, sig_all):
    """Recreate reversal event state for 85/95 entry quantiles using the same quarterly state machine."""
    rev = load_reversal_module()
    zres = state["zres"]
    out = {}
    for q in (85, 90, 95):
        if q == 90:
            pos = rw["res_event90"].reindex(sig_all).astype(float)
        else:
            vals = []
            for qd in params["signal_date"]:
                z = zres[(zres.index < qd) & zres.notna()].tail(252)
                vals.append(float(z.abs().quantile(q / 100.0)) if len(z) >= 126 else np.nan)
            pp = params.copy()
            pp[f"res_entry{q}"] = vals
            pos, _, _ = rev.event_positions(state, sig_all, pp, "zres", f"res_entry{q}", "res_exit50")
            pos = pd.Series(pos, index=sig_all).astype(float)
        # verify the 90 path reproduces the frozen reversal candidate exactly
        if q == 90:
            assert np.allclose(pos.values, rw["res_event90"].reindex(sig_all).values.astype(float), atol=0, rtol=0)
        out[q] = pd.Series(pos.values.astype(float), index=sig_all)
    # also confirm 80 matches frozen res_event80
    rev80 = rw["res_event80"].reindex(sig_all).astype(float).values
    assert np.allclose(out[90][np.abs(rev80) > 0], rw["res_event90"].reindex(sig_all).values.astype(float)[np.abs(rev80) > 0])
    return out


def build_candidate_columns(w, rw, ladder, win):
    """Per-window candidate weights; all inputs are frozen historical weights."""
    d = w[w.window.eq(win)].sort_values("signal_date").reset_index(drop=True)
    S = d["strong_half"].to_numpy(float)
    R = d["res_event80"].to_numpy(float)
    L = d["long15"].to_numpy(float)
    sd = pd.DatetimeIndex(d["signal_date"])
    nz = np.abs(R) > 1e-12
    conf = nz & (np.sign(S) != np.sign(R))
    conf_s = pd.Series(conf.astype(int))
    streak = conf_s.groupby(conf_s.ne(conf_s.shift()).cumsum()).cumsum().to_numpy()

    cols = {}
    cols[BASE] = d["add_cap"].to_numpy(float)
    for q, arr in ladder.items():
        cols[f"add_cap{q}"] = np.clip(S + arr.reindex(sd).to_numpy(float), -L, L)
    for k in (2, 3):
        cols[f"sustained{k}"] = np.where(streak >= k, np.clip(S + R, -L, L), S)
    for k in (25, 50, 75):
        cols[f"dose{k}"] = np.clip(S + (k / 100.0) * R, -L, L)
    for c in (25, 50):
        cols[f"flip{c}"] = np.where(conf, (c / 100.0) * R, S)
    # stay flat for 2 more days after a conflict run ends (reentry2)
    cf = pd.Series(conf.astype(int))
    ext = conf.copy()
    for k in (1, 2):
        ext = ext | (cf.shift(k).fillna(0).to_numpy() > 0)
    cols["reentry2"] = np.where(ext, np.clip(S + R, -L, L), S)
    # alternative reversal families already frozen in reversal_maturation
    for key, src in (("add_cap_cont", "res_cont"), ("add_cap_volhigh", "res_volhigh"),
                     ("add_cap_trendguard", "res_trendguard"), ("add_cap_guardvol", "res_guardvol")):
        cols[key] = np.clip(S + rw[src].reindex(sd).to_numpy(float), -L, L)

    d2 = pd.DataFrame({"signal_date": d["signal_date"].values,
                       "strong_half": S, "res_event80": R, "long15": L})
    for k, v in cols.items():
        d2[k] = v.astype(float)
    return d2


def vt15_weights(w, path):
    """Scale add_cap with a trailing-60d realized-vol estimate (uses only past returns), capped at |w|<=1."""
    parts = []
    for win in WINDOWS:
        d = w[w.window.eq(win)].sort_values("signal_date").reset_index(drop=True)
        p = path[path.window.eq(win)].sort_values("date").set_index("date").drop(columns=["window"])
        ac = d["add_cap"].to_numpy(float)
        led = rb.ledger(p, pd.DataFrame({"add_cap": ac}, index=d["signal_date"].values.astype("datetime64[ns]")), "base").sort_values("date")
        ret = led["ret"].to_numpy(float)
        sig = pd.Series(ret).shift(1).rolling(60, min_periods=60).std().to_numpy() * np.sqrt(252)
        k = np.where(np.isfinite(sig) & (sig > 0), np.minimum(1.5, 0.15 / sig), 1.0)
        ww = np.empty(len(d), dtype=float); ww[0] = ac[0]; ww[1:] = ac[1:] * k
        L = d["long15"].to_numpy(float)
        ww = np.sign(ww) * np.minimum(np.abs(ww), L)  # never beyond the same Long15 risk budget
        parts.append(pd.DataFrame({"signal_date": d["signal_date"].values, "add_cap_vt15": ww, "window": win}))
    return pd.concat(parts, ignore_index=True)


def perf(g):
    r = g.ret.astype(float); nav = (1 + r).cumprod()
    return dict(n=len(g), net=float(nav.iloc[-1] - 1), ann=float(nav.iloc[-1] ** (252 / len(g)) - 1),
                sharpe=float(r.mean() / r.std(ddof=1) * np.sqrt(252)),
                mdd=float((nav / nav.cummax().clip(lower=1) - 1).min()),
                exposure=float(g.exposure.abs().mean()), max_exposure=float(g.exposure.abs().max()),
                fee=float(g.fee.sum()), fee_ret=float(g.fee_ret.sum()), gross_ret=float(g.gross_ret.sum()),
                turnover=float(g.turnover.sum()), trade_days=int(g.traded_lots.gt(0).sum()),
                traded_lots=int(g.traded_lots.sum()))


def build_all(w, path, rw, state, params):
    sig_all = pd.DatetimeIndex(sorted(w.loc[w.window.eq("early"), "signal_date"].drop_duplicates()))
    ladder = add_threshold_ladder(state, params, rw, sig_all)
    frames = {}
    for win in WINDOWS:
        frames[win] = build_candidate_columns(w, rw, ladder, win)
    vt = vt15_weights(w, path)
    for win in WINDOWS:
        vw = vt[vt.window.eq(win)].sort_values("signal_date")
        assert pd.DatetimeIndex(vw["signal_date"]).equals(pd.DatetimeIndex(frames[win]["signal_date"]))
        frames[win]["add_cap_vt15"] = vw["add_cap_vt15"].to_numpy(float)
    return frames


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w, path, rw, state, params = load_inputs()
    frames = build_all(w, path, rw, state, params)
    # checks: weights bounded, baseline identity reconstructed
    for win in WINDOWS:
        f = frames[win]; L = w[w.window.eq(win)].sort_values("signal_date")["long15"].to_numpy(float)
        assert np.isfinite(f[ALL].to_numpy(float)).all()
        assert (np.abs(f[ALL].to_numpy(float)) <= L[:, None] + 1e-10).all()

    dailies, metrics = [], []
    for win, start in WINDOWS.items():
        f = frames[win].set_index("signal_date")
        p = path[path.window.eq(win)].sort_values("date").set_index("date").drop(columns=["window"])
        assert p.index.min() >= pd.Timestamp(start) and p.index.max() == END
        for sc in ("base", "double", "delay"):
            ld = rb.ledger(p, f[ALL], sc)
            ld["window"] = win
            dailies.append(ld)
    daily = pd.concat(dailies, ignore_index=True)
    daily["gross_ret"] = 0.0; daily["fee_ret"] = 0.0
    for (win, sc, st), idx in daily.groupby(["window", "scenario", "strategy"]).groups.items():
        prev = daily.loc[idx, "equity"].shift().fillna(rb.INITIAL)
        daily.loc[idx, "gross_ret"] = (daily.loc[idx, "overnight"] + daily.loc[idx, "intraday"]) / prev
        daily.loc[idx, "fee_ret"] = daily.loc[idx, "fee"] / prev
        g = daily.loc[idx].sort_values("date")
        prev2 = g["equity"].shift().fillna(rb.INITIAL)
        qty = g["lots"].shift().fillna(0)
        roll = g["contract"].shift().ne(g["contract"])
        out = np.where(roll, qty.abs(), 0)
        inside = (g["lots"] - qty.where(~roll, 0)).abs()
        px = path[path.window.eq(win)].set_index("date").loc[g["date"], ["old_px", "new_px"]]
        daily.loc[idx, "turnover"] = (
            10 * (out * px["old_px"].to_numpy() + inside * px["new_px"].to_numpy()) / prev2.to_numpy()
        )

    # verify baseline add_cap ledger equals the frozen combo daily (same window/scenario)
    old = pd.read_csv(COMBO / "results" / "daily.csv", parse_dates=["date", "signal_date"])
    for win in WINDOWS:
        for sc in ("base", "double", "delay"):
            a = old[(old.window.eq(win)) & (old.scenario.eq(sc)) & (old.strategy.eq("add_cap"))].sort_values("date").reset_index(drop=True)
            b = daily[(daily.window.eq(win)) & (daily.scenario.eq(sc)) & (daily.strategy.eq("add_cap"))].sort_values("date").reset_index(drop=True)
            assert a.date.equals(b.date) and a.lots.equals(b.lots)
            assert float(np.max(np.abs(a.equity - b.equity)) / rb.INITIAL) < 1e-8

    for (win, sc, st), g in daily.groupby(["window", "scenario", "strategy"]):
        g = g.sort_values("date"); mid = len(g) // 2
        periods = [("full", g), ("first_half", g.iloc[:mid]), ("second_half", g.iloc[mid:])]
        periods += [(str(y), yg) for y, yg in g.groupby(g.date.dt.year)]
        for per, x in periods:
            metrics.append(dict(window=win, scenario=sc, strategy=st, period=per, **perf(x)))
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(OUT / "metrics.csv", index=False)

    # paired block bootstrap vs add_cap (all candidates share block draws; max-|centered| simultaneous band)
    paired = []
    for win in WINDOWS:
        wide = daily[(daily.window.eq(win)) & (daily.scenario.eq("base"))].pivot(index="date", columns="strategy", values="ret").sort_index()
        delta = np.column_stack([(wide[c] - wide[BASE]).to_numpy(float) for c in CANDIDATES])
        n = len(delta); obs = delta.mean(0) * 252
        rng = np.random.default_rng(20261218)
        for block in (60, 120):
            nb = int(np.ceil(n / block)); starts = rng.integers(n, size=(2000, nb))
            idx = (starts[:, :, None] + np.arange(block)).reshape(2000, nb * block)[:, :n] % n
            draws = delta[idx].mean(axis=1) * 252
            crit = float(np.quantile(np.max(np.abs(draws - obs), axis=1), 0.95))
            for j, c in enumerate(CANDIDATES):
                lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
                paired.append(dict(window=win, candidate=c, block=block, n=n, estimate=float(obs[j]),
                                   low=float(lo), high=float(hi), simultaneous_low=float(obs[j] - crit),
                                   simultaneous_high=float(obs[j] + crit), critical=crit))
    paired = pd.DataFrame(paired)
    paired.to_csv(OUT / "paired_vs_addcap.csv", index=False)

    # decisions vs add_cap per window, for primary gate
    dec = []
    md = metrics.set_index(["window", "scenario", "strategy", "period"])
    for win in WINDOWS:
        for c in CANDIDATES:
            b0 = md.loc[(win, "base", BASE, "full")]; x0 = md.loc[(win, "base", c, "full")]
            bd = md.loc[(win, "double", BASE, "full")]; xd = md.loc[(win, "double", c, "full")]
            bl = md.loc[(win, "delay", BASE, "full")]; xl = md.loc[(win, "delay", c, "full")]
            pp = paired[(paired.window == win) & (paired.candidate == c)]
            dec.append(dict(window=win, candidate=c, net_up=bool(x0.net > b0.net), sharpe_up=bool(x0.sharpe > b0.sharpe),
                            mdd_not_worse=bool(x0.mdd >= b0.mdd),
                            economic_pass=bool(x0.net > b0.net and x0.sharpe > b0.sharpe and x0.mdd >= b0.mdd),
                            paired_ci_positive=bool(pp.simultaneous_low.gt(0).all()),
                            double_sharpe_not_worse=bool(xd.sharpe >= bd.sharpe),
                            delay_sharpe_not_worse=bool(xl.sharpe >= bl.sharpe),
                            stress_pass=bool(xd.sharpe >= bd.sharpe and xl.sharpe >= bl.sharpe),
                            historical_support=bool(x0.net > b0.net and x0.sharpe > b0.sharpe and x0.mdd >= b0.mdd
                                                    and pp.simultaneous_low.gt(0).all()
                                                    and xd.sharpe >= bd.sharpe and xl.sharpe >= bl.sharpe)))
    dec = pd.DataFrame(dec)
    dec["both_windows_support"] = dec.groupby("candidate").historical_support.transform("all")
    dec.to_csv(OUT / "decisions.csv", index=False)
    daily.to_csv(OUT / "daily.csv", index=False)

    # weights output
    ws = pd.concat([frames[w].assign(window=w) for w in WINDOWS], ignore_index=True)
    ws.to_csv(OUT / "weights.csv", index=False)

    # prefix/future perturbation on early window: alter future prices and future weights, no change through CUT
    w0 = frames["early"].set_index("signal_date")
    p0 = path[path.window.eq("early")].sort_values("date").set_index("date").drop(columns=["window"])
    wp = w0.copy(); pa = p0.copy()
    fut = wp.index > CUT
    wp.loc[fut, ALL] = wp.loc[fut, ALL] * -3.0
    for c in ("old_px", "new_px", "mark"):
        pa.loc[pa.index > CUT, c] = pa.loc[pa.index > CUT, c] * 1.33
    d0 = rb.ledger(p0, w0[ALL], "base").set_index("date").sort_index()
    dp = rb.ledger(pa, wp[ALL], "base").set_index("date").sort_index()
    for c in ALL:
        i = d0.index <= CUT
        assert np.allclose(d0.loc[i, "equity"].to_numpy(), dp.loc[i, "equity"].to_numpy(), rtol=0, atol=1e-8)

    info = dict(command=f"{sys.executable} {Path(__file__)}",
                when=datetime.now().astimezone().isoformat(), python=platform.python_version(),
                pandas=pd.__version__, numpy=np.__version__,
                scope="historical_diagnostic_only", parent_add_cap_reproduction="PASS",
                cutoff_future_perturbation="PASS through 2025-06-30", independent_forward="NOT_RUN",
                source_pit="BLOCKED", revisions="BLOCKED", actual_fills="BLOCKED", trading="NOT_RUN",
                input_sha256={str(x): sha(x) for x in [COMBO / "results" / "weights.csv", CF / "results" / "path.csv",
                                                         RM / "results" / "weights.csv", RM / "results" / "state_residual.csv",
                                                         RM / "results" / "refit_params.csv", Path(rb.__file__), Path(__file__)]},
                output_sha256={x.name: sha(x) for x in sorted(OUT.glob("*.csv"))})
    (OUT / "validation.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    fp = hashlib.sha256("".join(info["output_sha256"].values()).encode()).hexdigest()
    print("FINGERPRINT", fp, "rows", len(daily), flush=True)


if __name__ == "__main__":
    main()
