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
import sklearn
from sklearn.impute import SimpleImputer
import xgboost

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT / "results/model"
sys.path.insert(0, str(RUNS / "asphalt_bu_risk_budget_v1/code"))
import run as rb

PLAN_HASH = "217ea934eb5f8d0ca13e69c1cfbc215995bd28bebe20777c025716a282203917"
GRID = RUNS / "asphalt_next3_v1/results/grid"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def features(close, volume):
    v = np.log1p(volume)
    x = pd.DataFrame({f"ret_{n}": np.log(close / close.shift(n))
                      for n in (1, 2, 3, 5, 10, 20, 40, 60)})
    for n in (5, 10, 20, 40, 60):
        x[f"vol_{n}"] = np.log(close).diff().rolling(n).std()
        x[f"price_ma_gap_{n}"] = close / close.rolling(n).mean() - 1
        x[f"volume_mean_{n}"] = v / v.rolling(n).mean() - 1
        x[f"volume_std_{n}"] = v.diff().rolling(n).std()
    return x.replace([np.inf, -np.inf], np.nan)


def model():
    return xgboost.XGBRegressor(n_estimators=120, max_depth=2, learning_rate=.04,
        min_child_weight=10, subsample=.9, colsample_bytree=.9, reg_lambda=10,
        n_jobs=1, random_state=20261217, objective="reg:squarederror")


def train(dates, x, close, opening, name):
    dt = dates.to_series()
    y, ends = np.log(close.shift(-60) / opening.shift(-1)), dt.shift(-60)
    chunks, folds, selected = [], [], []
    for year in range(2021, min(2026, dates[-1].year) + 1):
        cutoff = pd.Timestamp(year, 1, 1)
        lower = max(pd.Timestamp("2019-01-02"), cutoff - pd.DateOffset(months=18))
        tr = ends.lt(cutoff) & y.notna() & dt.ge(lower)
        test = dt.dt.year.eq(year)
        assert tr.sum() >= 120 and ends[tr].max() < cutoff
        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        a, b = imp.fit_transform(x.loc[tr]), imp.transform(x.loc[test])
        first = model().fit(a, y.loc[tr].to_numpy())
        gain = first.get_booster().get_score(importance_type="gain")
        ids = np.argsort([-gain.get(f"f{i}", 0.) for i in range(28)], kind="stable")[:20]
        pred = model().fit(a[:, ids], y.loc[tr].to_numpy()).predict(b[:, ids])
        chunks.append(pd.Series(pred.astype(float), index=dates[test]))
        folds.append(dict(strategy=name, year=year, lower=str(lower.date()),
            train_n=int(tr.sum()), first_train=str(dt[tr].min().date()),
            last_train=str(dt[tr].max().date()), max_label_end=str(ends[tr].max().date()),
            cutoff=str(cutoff.date()), test_n=int(test.sum())))
        selected.extend(dict(strategy=name, year=year, rank=i+1, feature=x.columns[j],
                             gain=gain.get(f"f{j}", 0.)) for i, j in enumerate(ids))
    p = pd.concat(chunks)
    hist = p.shift().expanding(min_periods=63)
    z = (p-hist.mean()) / hist.std(ddof=0).replace(0, np.nan)
    direction = np.sign(z).where(z.abs() > .45).ffill().fillna(0)
    return pd.DataFrame({"prediction": p, "z": z, "direction": direction,
                         "label": y.reindex(p.index), "label_end": ends.reindex(p.index)}), folds, selected


def proxy(dates, daily, bars):
    valid = daily[(daily.volume > 0) & (daily.hold > 0)].sort_values(
        ["date", "hold", "contract"], ascending=[True, False, True])
    leaders = valid.drop_duplicates("date").sort_values("date")
    # Use the latest available snapshot strictly before each trading day.
    schedule = pd.merge_asof(pd.DataFrame({"date": dates}), leaders[["date", "contract"]]
        .rename(columns={"date": "selection_date"}), left_on="date", right_on="selection_date",
        direction="backward", allow_exact_matches=False)
    endpoints = bars[bars.hm.isin(["09:15", "15:00"])].set_index(["date", "contract", "hm"])
    assert endpoints.index.is_unique
    records = []
    index_close, previous_contract, previous_day = np.nan, None, None
    for row in schedule.itertuples(index=False):
        def get(day, contract, hm, col):
            key = (day, contract, hm)
            return endpoints.at[key, col] if key in endpoints.index else np.nan
        newopen = get(row.date, row.contract, "09:15", "open")
        newclose = get(row.date, row.contract, "15:00", "close")
        volume = get(row.date, row.contract, "15:00", "volume")
        oldopen = get(row.date, previous_contract, "09:15", "open") if previous_contract else np.nan
        oldclose = get(previous_day, previous_contract, "15:00", "close") if previous_contract else np.nan
        if previous_contract is None and np.isfinite(newopen) and newopen > 0 and np.isfinite(newclose) and newclose > 0:
            index_open, index_close = newopen, newclose
        elif all(np.isfinite(v) and v > 0 for v in (index_close, oldopen, oldclose, newopen, newclose)):
            index_open = index_close * oldopen / oldclose
            index_close = index_open * newclose / newopen
        else:
            index_open, index_close = np.nan, np.nan
        records.append(dict(date=row.date, selection_date=row.selection_date, contract=row.contract,
            previous_contract=previous_contract, new_open=newopen, new_close=newclose,
            old_open=oldopen, old_prior_close=oldclose, volume=volume,
            index_open=index_open, index_close=index_close))
        previous_contract, previous_day = row.contract, row.date
    return pd.DataFrame(records).set_index("date")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert digest(ROOT / "PLAN.md") == PLAN_HASH
    assert digest(GRID / "predictions.csv") == "05b828ec54794ad5d92f9681b80e20c7d283ccd2d31d088830520f8d9361f3f2"
    assert digest(GRID / "daily.csv") == "82f8ed2edffbcdf5917ac010775639350766e7420abc564d55d5a26cfba1510f"
    dates, daily, bars, votes = rb.load()
    path, base = rb.setup(dates, daily, votes)
    path = rb.executions(path, bars)
    ep = pd.read_csv(rb.FILES[3], parse_dates=["datetime"]).set_index("datetime")
    pm, am = ep.at_time("15:00"), ep.at_time("09:15")
    assert pm.index.normalize().equals(dates) and am.index.normalize().equals(dates)
    c, op, vol = pm.close.set_axis(dates), am.open.set_axis(dates), pm.volume.set_axis(dates)
    x = features(c, vol)
    baseline, folds, selected = train(dates, x, c, op, "baseline")
    cut = pd.Timestamp("2024-06-28")
    dates_cut = dates[dates <= cut]
    truncated, _, _ = train(dates_cut, features(c.loc[dates_cut], vol.loc[dates_cut]),
                            c.loc[dates_cut], op.loc[dates_cut], "cut")
    cut_error = float((baseline.loc[truncated.index, "prediction"] - truncated.prediction).abs().max())
    assert cut_error < 1e-6 and baseline.loc[truncated.index, "direction"].equals(truncated.direction)
    old = pd.read_csv(GRID / "predictions.csv", parse_dates=["signal_date"])
    old = old[old.strategy.eq("h60_18m")].set_index("signal_date")
    assert baseline.index.equals(old.index)
    pred_error = float((baseline.prediction-old.prediction).abs().max())
    assert pred_error < 1e-6 and baseline.direction.equals(old.direction)
    alt = proxy(dates, daily, bars)
    alt.to_csv(OUT / "proxy_coverage.csv", index_label="date")
    assert (alt.selection_date < alt.index).all()
    stale = alt.selection_date.ne(pd.Series(dates, index=dates).shift())
    stale.iloc[0] = False
    blocked = alt[["index_open", "index_close", "volume"]].isna().any(axis=1) | alt.volume.lt(0)
    predictions = {"baseline": baseline}
    proxy_cut_errors = {}
    if not blocked.any():
        xa = features(alt.index_close, alt.volume)
        alt_cut = proxy(dates_cut, daily[daily.date < cut], bars[bars.date <= cut])
        pd.testing.assert_frame_equal(alt.loc[:cut], alt_cut)
        xa_cut = features(alt_cut.index_close, alt_cut.volume)
        for name, xx, cc, oo in [("label", x, alt.index_close, alt.index_open),
                                  ("features", xa, c, op),
                                  ("both", xa, alt.index_close, alt.index_open)]:
            predictions[name], f, s = train(dates, xx, cc, oo, name)
            folds.extend(f)
            selected.extend(s)
            xc = xa_cut if name in ("features", "both") else x.loc[dates_cut]
            cc_cut = alt_cut.index_close if name in ("label", "both") else c.loc[dates_cut]
            oo_cut = alt_cut.index_open if name in ("label", "both") else op.loc[dates_cut]
            p_cut, _, _ = train(dates_cut, xc, cc_cut, oo_cut, name + "_cut")
            error = float((predictions[name].loc[p_cut.index, "prediction"] - p_cut.prediction).abs().max())
            assert error < 1e-6 and predictions[name].loc[p_cut.index, "direction"].equals(p_cut.direction)
            proxy_cut_errors[name] = error
    else:
        print(f"PROXY BLOCKED: {int(blocked.sum())} dates lack continuous endpoint index or volume", flush=True)
    weights = base[["BH", "Long15"]].copy()
    for name, p in predictions.items():
        weights[name] = p.direction.loc[base.index] * base.Long15
    d = pd.concat([rb.ledger(path, weights, s) for s in ("base", "double", "delay")], ignore_index=True)
    assert len(path) == 1380 and (d.signal_date < d.date).all()
    oldd = pd.read_csv(GRID / "daily.csv", parse_dates=["date"])
    nav_errors = {}
    for scenario in ("base", "double", "delay"):
        a = d.query("scenario == @scenario and strategy == 'baseline'").set_index("date")
        b = oldd.query("scenario == @scenario and strategy == 'h60_18m'").set_index("date")
        assert a.index.equals(b.index)
        nav_errors[scenario] = float((a.equity-b.equity).abs().max()/rb.INITIAL)
        assert nav_errors[scenario] < 1e-8
    prev = d.groupby(["scenario", "strategy"]).equity.shift().fillna(rb.INITIAL)
    residual = float((d.equity-prev-d.overnight-d.intraday+d.fee).abs().max())
    assert residual < 1e-7
    metrics = []
    for (scenario, name), g in d.groupby(["scenario", "strategy"]):
        periods = [("full", g), ("recent", g[g.date.dt.year >= 2024]),
                   ("omit2025", g[g.date.dt.year != 2025]), *g.groupby(g.date.dt.year)]
        metrics.extend(dict(scenario=scenario, strategy=name, period=str(period), **rb.perf(frame))
                       for period, frame in periods)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    full = metrics[metrics.period.eq("full")].set_index(["scenario", "strategy"])
    decisions = []
    for name in predictions:
        b = full.loc[("base", name)]
        threshold = bool(b["ann"] >= .12 and b.sharpe >= 1 and b.mdd >= -.20)
        strict = threshold and all(
            b["ann"] > full.loc[("base", ref), "ann"] and b.sharpe > full.loc[("base", ref), "sharpe"]
            and all(full.loc[(s, name), "ann"] > full.loc[(s, ref), "ann"] for s in ("double", "delay"))
            for ref in ("BH", "Long15"))
        decisions.append(dict(strategy=name, threshold=threshold, strict_winner=bool(strict)))
    pd.DataFrame(decisions).to_csv(OUT / "decisions.csv", index=False)
    rng = np.random.default_rng(20261217)
    ix = (rng.integers(len(path), size=(2000, int(np.ceil(len(path)/60))))[:, :, None]
          + np.arange(60)).reshape(2000, -1)[:, :len(path)] % len(path)
    pairs = []
    for scenario, group in d.groupby("scenario"):
        r = group.pivot(index="date", columns="strategy", values="ret")
        for name in predictions:
            for ref in ("BH", "Long15", "baseline"):
                delta = (r[name]-r[ref]).to_numpy()
                lo, hi = np.quantile(delta[ix].mean(axis=1)*252, [.025, .975])
                pairs.append(dict(scenario=scenario, strategy=name, reference=ref,
                    delta=delta.mean()*252, low=lo, high=hi))
    pd.DataFrame(pairs).to_csv(OUT / "paired.csv", index=False)
    pd.concat([p.assign(strategy=n) for n, p in predictions.items()]).rename_axis("signal_date").to_csv(OUT / "predictions.csv")
    pd.DataFrame(folds).to_csv(OUT / "folds.csv", index=False)
    pd.DataFrame(selected).to_csv(OUT / "selected.csv", index=False)
    d.to_csv(OUT / "daily.csv", index=False)
    path.to_csv(OUT / "path.csv", index_label="date")
    weights.to_csv(OUT / "weights.csv", index_label="signal_date")
    files = rb.FILES + [ROOT / "PLAN.md", Path(__file__), Path(rb.__file__),
                        GRID / "predictions.csv", GRID / "daily.csv"]
    info = dict(command=f"{sys.executable} {Path(__file__)}", python=platform.python_version(),
        pandas=pd.__version__, numpy=np.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__,
        prediction_error=pred_error, direction_match=True, truncated_prediction_error=cut_error,
        truncated_direction_match=True, nav_errors=nav_errors, ledger_residual=residual,
        proxy_truncated_prediction_errors=proxy_cut_errors,
        stale_selection_days=int(stale.sum()), stale_selection_dates=[str(v.date()) for v in alt.index[stale]],
        proxy_blocked_days=int(blocked.sum()), proxy_first_blocked=str(alt.index[blocked][0].date()) if blocked.any() else None,
        proxy_status="BLOCKED" if blocked.any() else "PASS",
        direction_agreement={n: float(p.direction.eq(baseline.direction).mean()) for n,p in predictions.items()},
        raw_pit="BLOCKED", independent_forward="NOT_RUN", future_profit="NOT_ASSESSED",
        sha256={str(p): digest(p) for p in files})
    (OUT / "validation.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
