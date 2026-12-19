"""Frozen S5-S1 state-difference CMM grid and joint family inference."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT / "results"
PROGRESS = OUT / "progress"
HORIZON = RUNS / "asphalt_cmm_horizon_grid_v1"
H20 = RUNS / "asphalt_cmm_h20_grid_v1"
HORIZONS_V1 = RUNS / "asphalt_cmm_horizons_v1"

FROZEN = {
    ROOT / "strategy.json": "68af202e9fcdd4b8fb34b064ba234b9a1fa578c276a7f4dc64003783ad89c1d4",
    ROOT / "PRE_REPRO.md": "53968a836ea6ac69d6fde333525f1652798bd2f7597fe59d7740a4d442d58672",
    HORIZON / "code/run.py": "52ecb9dd9d96addbfbe77324ab85cd2db6e1d50fa758b9b66614d02ffd07898b",
    H20 / "code/run.py": "0ffa4798eef28d5d2a30e0f5cf6a18f8c47562d8cfae50cf33bec944f9db9b67",
    HORIZON / "results/signals.csv.gz": "f3e3e751cd3fa0cb6861ad6732cf19a2c4dfe8520fbaf329cfd74401cfa0b1dd",
    HORIZON / "results/daily.csv.gz": "0ceb0417a192548374e1f88ef611b2d79214cebf27bf37a12a88943755c9c0fc",
    H20 / "results/signals.csv.gz": "1a905f7b2f86ea128936e4f5875a1cc8894a5733b51b57f4165d99822df84536",
    H20 / "results/daily.csv.gz": "25b9f79a4f9b8a36d9f4d5e74f7f230d376dd098a1ee36614890a9f72917ae41",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load():
    for path, digest in FROZEN.items():
        assert sha(path) == digest, path
    parent = module(HORIZON / "code/run.py", "horizon_grid_parent")
    _grid_spec, hmod, grid, gs, engine, ps, panel, daily, path, state, pool = parent.load()
    spec = json.loads((ROOT / "strategy.json").read_text())
    assert not spec["formal_use"] and spec["status"] == "research_only"
    assert spec["execution_start"] == "2024-04-02"
    assert spec["execution_end"] == "2026-12-09"
    return spec, parent, hmod, grid, gs, engine, ps, panel, daily, path, state, pool


def formation_s5s1(raw, returns, window, limits):
    """Causal monthly S5-minus-S1 sum of the frozen same-contract log returns."""
    dates = raw.index
    a, rr = raw.to_numpy(), returns.to_numpy()
    out = np.full((len(dates), len(raw.columns)), np.nan)
    for i, t in enumerate(dates):
        start_t = t - pd.DateOffset(months=window)
        if dates[0] > start_t:
            continue
        start = dates.searchsorted(start_t, side="right")
        y = rr[start:i + 1]
        for j in range(a.shape[1]):
            xx = a[start:i + 1, j]
            ok = np.isfinite(xx) & np.isfinite(y)
            if ok.sum() < limits[0]:
                continue
            vals, ry = xx[ok], y[ok]
            edges = np.quantile(vals, [.2, .4, .6, .8])
            states = (vals[:, None] > edges).sum(axis=1)
            low, high = states == 0, states == 4
            if low.sum() >= limits[1] and high.sum() >= limits[1]:
                out[i, j] = ry[high].sum() - ry[low].sum()
    return pd.DataFrame(out, index=dates, columns=raw.columns)


def compute_grid(cmm, z, label, label_end, window, blocks, caps, grid, minimum):
    """Monthly positive-ICIR selection and causal z-score aggregation."""
    dates = cmm.index
    values, zvals = cmm.to_numpy(), z.to_numpy()
    yy, ee = label.to_numpy(), label_end.to_numpy()
    score = np.full((len(dates), len(caps)), np.nan)
    selected_n = np.zeros((len(dates), len(caps)), dtype=int)
    available_n = np.zeros((len(dates), len(caps)), dtype=int)
    records = []
    for _month, group in pd.Series(np.arange(len(dates)), index=dates).groupby(dates.to_period("M")):
        cutoff = int(group.iloc[0])
        if cutoff < blocks * 126:
            continue
        boundaries = [cutoff - (blocks - k) * 126 for k in range(blocks + 1)]
        ics, ns, maxends = [], [], []
        for k in range(blocks):
            lo, hi = boundaries[k:k + 2]
            eligible = np.isfinite(yy[lo:hi]) & (ee[lo:hi] < dates[hi].to_datetime64())
            ic, n = grid.rank_corr_matrix(values[lo:hi], np.where(eligible, yy[lo:hi], np.nan))
            ic[n < minimum] = np.nan
            ics.append(ic)
            ns.append(n)
            maxends.append(np.where(eligible, ee[lo:hi], np.datetime64("NaT")))
        ics = np.asarray(ics)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            avg, sd = np.mean(ics, axis=0), np.std(ics, axis=0, ddof=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                ir = avg / sd
        valid = np.all(np.isfinite(ics), axis=0) & (sd > 1e-10) & (ir > 0)
        best = sorted(np.flatnonzero(valid), key=lambda j: (-ir[j], j))
        idx = group.to_numpy()
        for rank, j in enumerate(best):
            block_max = []
            for b, e in enumerate(maxends):
                lo, hi = boundaries[b:b + 2]
                ok = np.isfinite(values[lo:hi, j]) & ~pd.isna(e)
                block_max.append(pd.Timestamp(e[ok].max()))
            records.append({
                "fold": dates[cutoff], "window": window, "blocks": blocks,
                "rank": rank + 1, "factor": cmm.columns[j], "state": "S5-S1",
                "ICIR": ir[j], "ic_values": "|".join(map(str, ics[:, j])),
                "pair_counts": "|".join(str(n[j]) for n in ns),
                "max_label_end": max(block_max),
                "min_per_block": minimum,
            })
        for k, cap in enumerate(caps):
            take = best[:cap]
            selected_n[idx, k] = len(take)
            if len(take) >= min(cap, 10):
                zz = zvals[np.ix_(idx, take)]
                available_n[idx, k] = np.isfinite(zz).sum(axis=1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    val = np.nanmean(zz, axis=1)
                val[available_n[idx, k] < np.ceil(.7 * len(take))] = np.nan
                score[idx, k] = val
    return score, selected_n, available_n, records


def save_pickle(path, obj, identity):
    tmp = path.with_suffix(".tmp")
    pd.to_pickle({"identity": identity, "data": obj}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, identity):
    if not path.exists():
        return None
    obj = pd.read_pickle(path)
    if obj["identity"] != identity:
        return None
    return obj["data"]


def candidate_names(spec):
    return [
        f"W{w}_K{k}_H{h}_B{b}"
        for w in map(int, spec["formation_months"])
        for h in spec["horizons"]
        for b in spec["icir_blocks_126d"]
        for k in spec["factor_caps"]
    ]


def is_candidate_name(name):
    parts = str(name).split("_")
    if len(parts) != 4:
        return False
    try:
        return (
            parts[0].startswith("W") and parts[1].startswith("K")
            and parts[2].startswith("H") and parts[3].startswith("B")
            and all(int(x[1:]) >= 0 for x in parts)
        )
    except ValueError:
        return False


def build_signals(spec, hmod, grid, engine, raw, returns, path):
    dates = raw.index
    labels = {h: hmod.compute_labels(path, dates, h) for h in spec["horizons"]}
    sig = pd.DataFrame(index=dates)
    for h, (y, e) in labels.items():
        sig[f"label_h{h}"], sig[f"label_end_h{h}"] = y, e
    selections, coverage = [], []
    state_diff = {}
    score_cols = {}
    # Checkpoints bind the frozen inputs and the reviewed grid-algorithm version;
    # downstream ledger/output refactors do not invalidate unchanged fold scores.
    identity = (
        "S5S1_GRID_V1:"
        + sha(ROOT / "strategy.json")
        + ":"
        + sha(ROOT / "PRE_REPRO.md")
    )
    PROGRESS.mkdir(parents=True, exist_ok=True)
    for ws, limits in spec["formation_months"].items():
        w = int(ws)
        cmm = formation_s5s1(raw, returns, w, limits)
        state_diff[w] = cmm
        z = engine.zscores(cmm)
        for h in spec["horizons"]:
            for b in spec["icir_blocks_126d"]:
                key = f"W{w}_H{h}_B{b}"
                checkpoint = PROGRESS / (key + ".pkl")
                result = load_checkpoint(checkpoint, identity)
                if result is None:
                    result = compute_grid(
                        cmm, z, *labels[h], w, b, spec["factor_caps"],
                        grid, spec["min_per_block"])
                    score, sel, avail, rows = result
                    for row in rows:
                        row["h"] = h
                        assert row["max_label_end"] < row["fold"]
                    result = score, sel, avail, rows
                    save_pickle(checkpoint, result, identity)
                score, sel, avail, rows = result
                for row in rows:
                    assert row["max_label_end"] < row["fold"]
                selections.extend(rows)
                for j, cap in enumerate(spec["factor_caps"]):
                    name = f"W{w}_K{cap}_H{h}_B{b}"
                    score_cols[name] = score[:, j]
                    coverage.append(pd.DataFrame({
                        "date": dates, "strategy": name,
                        "selected_n": sel[:, j], "available_n": avail[:, j],
                    }))
                print("completed", key, flush=True)
    sig = pd.concat([sig, pd.DataFrame(score_cols, index=dates)], axis=1)
    return sig, pd.DataFrame(selections), pd.concat(coverage, ignore_index=True), state_diff, labels[20]


def strict_controls(spec, parent_mod, hmod, grid, gs, engine, ps, panel, path, state,
                    raw, returns, state_diff, label20):
    """Reconcile parent strict-63 CMM and retain a same-coordinate S5-S1 control."""
    dates = panel.index
    label, end = label20
    parent_cmm, _ = grid.formation(
        raw, returns, 9, gs["formation_months"]["9"])
    par_score, _, _, _ = parent_mod.compute_grid(
        grid, parent_cmm, label, end, 9, 4, [15], engine.zscores, 63)
    archived = pd.read_csv(
        HORIZONS_V1 / "results/signals.csv", index_col="date", parse_dates=True)
    np.testing.assert_allclose(
        par_score[:, 0], archived["W9_K15_H20"].reindex(dates).to_numpy(),
        atol=1e-12, rtol=0, equal_nan=True)
    d9 = state_diff[9]
    new_score, _, _, _ = compute_grid(
        d9, engine.zscores(d9), label, end, 9, 4, [15], grid, 63)
    controls = pd.DataFrame({
        "PARENT_STRICT63_W9_K15_H20_B4": par_score[:, 0],
        "S5S1_STRICT63_W9_K15_H20_B4": new_score[:, 0],
    }, index=dates)
    strict_daily = grid.replay_family(
        gs, engine, ps, path, state, controls, "strict63",
        spec["execution_start"], controls.columns.tolist())
    old = pd.read_csv(H20 / "results/daily.csv.gz", parse_dates=["date", "signal_date"])
    old = old[old.strategy.eq("STRICT_W9_K15_H20_B4")].sort_values(["scenario", "date"])
    new = strict_daily[
        strict_daily.strategy.eq("PARENT_STRICT63_W9_K15_H20_B4")
    ].sort_values(["scenario", "date"])
    assert len(old) == len(new) and np.array_equal(
        old.date.to_numpy(), new.date.to_numpy())
    assert np.array_equal(old.lots.to_numpy(), new.lots.to_numpy())
    assert np.array_equal(old.traded_lots.to_numpy(), new.traded_lots.to_numpy())
    np.testing.assert_allclose(old.target, new.target, rtol=0, atol=1e-12)
    np.testing.assert_allclose(old.equity, new.equity, rtol=0, atol=1e-5)
    np.testing.assert_allclose(old.fee, new.fee, rtol=0, atol=1e-8)
    print("parent strict-63 signal and independently reset ledger PASS", flush=True)
    rb = engine.module(ps["files"]["ledger"]["path"])
    rows = []
    for name in controls.columns:
        for scenario in spec["scenarios"]:
            group = strict_daily[
                strict_daily.strategy.eq(name) & strict_daily.scenario.eq(scenario)
            ].sort_values("date")
            rows.append({"strategy": name, "scenario": scenario, **rb.perf(group)})
    return controls, strict_daily, pd.DataFrame(rows)


def metrics_table(daily, rb):
    rows = []
    for (scenario, name), group in daily.groupby(["scenario", "strategy"]):
        if is_candidate_name(name):
            w, k, h, b = [int(x[1:]) for x in name.split("_")]
        else:
            w = k = h = b = None
        periods = [("full", group), ("ex2026", group[group.date.dt.year < 2026])]
        periods += [(str(y), g) for y, g in group.groupby(group.date.dt.year)]
        for period, g in periods:
            if len(g):
                rows.append({
                    "scenario": scenario, "strategy": name, "period": period,
                    "formation": w, "cap": k, "horizon": h, "blocks": b,
                    **rb.perf(g),
                })
    return pd.DataFrame(rows)


def prediction_tables(spec, sig, daily):
    dates = pd.DatetimeIndex(
        daily.loc[daily.scenario.eq("base"), "signal_date"].unique()).sort_values()
    s = sig.reindex(dates)
    common = np.ones(len(s), bool)
    for h in spec["horizons"]:
        common &= s[f"label_h{h}"].notna().to_numpy()
    prediction, phases = [], []
    for w in map(int, spec["formation_months"]):
        for h in spec["horizons"]:
            y = s[f"label_h{h}"]
            for b in spec["icir_blocks_126d"]:
                for k in spec["factor_caps"]:
                    name = f"W{w}_K{k}_H{h}_B{b}"
                    for sample, base_mask in [("own", np.ones(len(s), bool)),
                                              ("common_horizons", common)]:
                        ok = base_mask & s[name].notna().to_numpy() & y.notna().to_numpy()
                        x, yy = s.loc[ok, name], y.loc[ok]
                        ic = spearmanr(x, yy).statistic if len(x) >= 3 else np.nan
                        prediction.append({
                            "strategy": name, "sample": sample, "n": len(x),
                            "rankic": ic, "start": x.index.min(), "end": x.index.max(),
                        })
                    for phase in range(h):
                        sub = s[[name, f"label_h{h}"]].iloc[phase::h].dropna()
                        ic = spearmanr(sub.iloc[:, 0], sub.iloc[:, 1]).statistic if len(sub) >= 3 else np.nan
                        phases.append({
                            "strategy": name, "phase": phase, "n": len(sub), "rankic": ic,
                        })
    return pd.DataFrame(prediction), pd.DataFrame(phases)


def neighbors(spec, metrics):
    base = metrics.query(
        "scenario=='base' and period=='full' and horizon.notna()").copy()
    rows, summary = [], []
    for h in spec["horizons"]:
        sub = base[base.horizon.eq(h)].sort_values(["sharpe", "strategy"], ascending=[False, True])
        best = sub.iloc[0]
        coords = [int(best.formation), int(best.cap), int(best.blocks)]
        axes = [
            list(map(int, spec["formation_months"])),
            spec["factor_caps"],
            spec["icir_blocks_126d"],
        ]
        for axis in range(3):
            i = axes[axis].index(coords[axis])
            for j in [i - 1, i + 1]:
                if 0 <= j < len(axes[axis]):
                    xyz = coords.copy()
                    xyz[axis] = axes[axis][j]
                    n = sub[
                        sub.formation.eq(xyz[0]) & sub.cap.eq(xyz[1])
                        & sub.blocks.eq(xyz[2])
                    ].iloc[0]
                    rows.append({
                        "horizon": h, "winner": best.strategy,
                        "winner_sharpe": best.sharpe,
                        "axis": ["formation", "cap", "blocks"][axis],
                        "neighbor": n.strategy, "net": n.net, "sharpe": n.sharpe,
                        "passes": n.net > 0 and n.sharpe >= .8 * best.sharpe,
                    })
        rr = [x for x in rows if x["horizon"] == h]
        summary.append({
            "horizon": h, "winner": best.strategy, "net": best.net,
            "sharpe": best.sharpe, "neighbors": len(rr),
            "passing": sum(x["passes"] for x in rr),
        })
    return pd.DataFrame(rows), pd.DataFrame(summary)


def _circular_samples(delta, starts, lengths, n, batch=250):
    doubled = np.vstack([delta, delta])
    prefix = np.vstack([np.zeros((1, delta.shape[1])), np.cumsum(doubled, axis=0)])
    parts = []
    for first in range(0, len(starts), batch):
        st = starts[first:first + batch]
        total = np.zeros((len(st), delta.shape[1]))
        for j, length in enumerate(lengths):
            total += prefix[st[:, j] + length] - prefix[st[:, j]]
        parts.append(total / n)
    return np.vstack(parts)


def family_inference(spec, daily, parent_daily):
    base = daily[daily.scenario.eq("base")]
    newr = base.pivot(index="date", columns="strategy", values="ret")
    parent = parent_daily[
        parent_daily.strategy.map(is_candidate_name)
        | parent_daily.strategy.eq("Long15")
    ].drop_duplicates(["date", "strategy"])
    assert not parent.duplicated(["date", "strategy"]).any()
    parr = parent.pivot(index="date", columns="strategy", values="ret")
    cols = candidate_names(spec)
    assert len(cols) == 675 and len(set(cols)) == 675
    assert newr.index.equals(parr.index) and len(newr) == 652
    assert all(c in newr.columns for c in cols) and all(c in parr.columns for c in cols)
    long_new, long_parent = newr["Long15"], parr["Long15"]
    np.testing.assert_allclose(long_new, long_parent, atol=1e-15, rtol=0)

    delta_parent = (newr[cols] - parr[cols]).to_numpy(dtype=float) * 252.0
    new_names, parent_names = cols, cols
    delta_long = np.column_stack([
        ((newr[new_names] - long_new.to_numpy()[:, None]).to_numpy(dtype=float)),
        ((parr[parent_names] - long_parent.to_numpy()[:, None]).to_numpy(dtype=float)),
    ]) * 252.0

    boot = spec["familywise_inference"]
    n = len(newr)
    out_parent, out_long, summary = [], [], []
    for block in boot["circular_blocks_days"]:
        count = int(np.ceil(n / block))
        lengths = np.full(count, block, dtype=int)
        lengths[-1] = n - block * (count - 1)
        rng = np.random.default_rng(boot["seed"])
        starts = rng.integers(n, size=(boot["draws"], count))
        for family, delta, labels, model_labels in [
            ("s5s1_vs_parent_cmm", delta_parent, cols, ["s5s1"] * len(cols)),
            ("candidates_vs_long15", delta_long, cols + cols,
             ["s5s1"] * len(cols) + ["parent_cmm"] * len(cols)),
        ]:
            center = delta.mean(axis=0)
            samples = _circular_samples(delta, starts, lengths, n)
            radius = float(np.quantile(np.max(np.abs(samples - center), axis=1), .95))
            lo, hi = np.quantile(samples, [.025, .975], axis=0)
            target = out_parent if family == "s5s1_vs_parent_cmm" else out_long
            for i, name in enumerate(labels):
                target.append({
                    "family": family,
                    "model": model_labels[i],
                    "strategy": name,
                    "reference": name if family == "s5s1_vs_parent_cmm" else "Long15",
                    "block": block, "n": n, "draws": boot["draws"],
                    "family_size": len(labels),
                    "annual_mean_delta": center[i],
                    "point_low": lo[i], "point_high": hi[i],
                    "family_low": center[i] - radius,
                    "family_high": center[i] + radius,
                })
            summary.append({
                "family": family, "block": block, "draws": boot["draws"],
                "family_size": len(labels),
                "positive_family_low": int(np.sum(center - radius > 0)),
                "negative_family_high": int(np.sum(center + radius < 0)),
                "radius": radius,
            })
    assert len(out_parent) == 675 * 2 and len(out_long) == 1350 * 2
    return pd.DataFrame(out_parent), pd.DataFrame(out_long), pd.DataFrame(summary)


def structure_table(daily):
    rows = []
    base = daily[
        daily.scenario.eq("base") & daily.strategy.map(is_candidate_name)]
    for name, g in base.groupby("strategy"):
        pos = np.sign(g.lots.to_numpy())
        rows.append({
            "strategy": name, "long_days": int((pos > 0).sum()),
            "short_days": int((pos < 0).sum()), "flat_days": int((pos == 0).sum()),
            "reversals": int((pos[:-1] * pos[1:] < 0).sum()),
            "direction_changes": int((np.diff(pos) != 0).sum()),
            "trading_days": int(g.traded_lots.gt(0).sum()),
            "lots": float(g.traded_lots.sum()), "fees": float(g.fee.sum()),
        })
    return pd.DataFrame(rows)


def main():
    (spec, parent_mod, hmod, grid, gs, engine, ps, panel, daily,
     path, state, pool) = load()
    OUT.mkdir(exist_ok=True)
    PROGRESS.mkdir(exist_ok=True)
    raw, parent_cmm, _parent_mom, returns, _ = engine.compute_features(
        panel, daily, panel.index, pool, ps)
    print("features", raw.shape, flush=True)
    sig, selections, coverage, state_diff, label20 = build_signals(
        spec, hmod, grid, engine, raw, returns, path)
    controls, strict_daily, strict_metrics = strict_controls(
        spec, parent_mod, hmod, grid, gs, engine, ps, panel, path, state,
        raw, returns, state_diff, label20)
    names = candidate_names(spec)
    assert len(names) == 675 and all(c in sig.columns for c in names)
    ledger = grid.replay_family(
        gs, engine, ps, path, state, sig, "s5s1", spec["execution_start"], names)
    assert ledger.date.nunique() == 652
    rb = engine.module(ps["files"]["ledger"]["path"])
    metrics = metrics_table(ledger, rb)
    prediction, phases = prediction_tables(spec, sig, ledger)
    neigh, platform = neighbors(spec, metrics)
    parent_daily = pd.concat([
        pd.read_csv(HORIZON / "results/daily.csv.gz", usecols=[
            "date", "strategy", "scenario", "ret"], parse_dates=["date"]),
        pd.read_csv(H20 / "results/daily.csv.gz", usecols=[
            "date", "strategy", "scenario", "ret"], parse_dates=["date"]),
    ], ignore_index=True)
    parent_daily = parent_daily[parent_daily.scenario.eq("base")]
    paired_parent, family_long, family_summary = family_inference(
        spec, ledger, parent_daily)
    structure = structure_table(ledger)

    grid.save_gzip(sig.rename_axis("date").reset_index(), OUT / "signals.csv.gz")
    grid.save_gzip(selections, OUT / "selections.csv.gz")
    grid.save_gzip(coverage, OUT / "coverage.csv.gz")
    grid.save_gzip(ledger, OUT / "daily.csv.gz")
    grid.save_gzip(controls.rename_axis("date").reset_index(),
                   OUT / "strict63_signals.csv.gz")
    grid.save_gzip(strict_daily, OUT / "strict63_daily.csv.gz")
    metrics.to_csv(OUT / "metrics.csv", index=False)
    prediction.to_csv(OUT / "prediction.csv", index=False)
    phases.to_csv(OUT / "phases.csv", index=False)
    neigh.to_csv(OUT / "neighbors.csv", index=False)
    platform.to_csv(OUT / "platform.csv", index=False)
    paired_parent.to_csv(OUT / "paired_vs_parent.csv", index=False)
    family_long.to_csv(OUT / "family_vs_long15.csv", index=False)
    family_summary.to_csv(OUT / "family_summary.csv", index=False)
    strict_metrics.to_csv(OUT / "strict63_metrics.csv", index=False)
    structure.to_csv(OUT / "structure.csv", index=False)
    summary = {
        "strategies": len(names), "monthly_selection_rows": len(selections),
        "ledger_rows": len(ledger), "execution_days": int(ledger.date.nunique()),
        "paired_vs_parent_rows": len(paired_parent),
        "family_vs_long15_rows": len(family_long),
        "frozen_sha256": {str(k.relative_to(RUNS)): v for k, v in FROZEN.items()},
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(platform.to_string(index=False), flush=True)
    print(family_summary.to_string(index=False), flush=True)
    print("saved", len(names), "S5-S1 candidates", flush=True)


if __name__ == "__main__":
    main()
