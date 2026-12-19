"""Replay CMM candidates as a third leg alongside frozen add_cap90.

All combinations are point-in-time target mappings. Returns are produced only
by the frozen real-contract ledger.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT / "results"
V4 = RUNS / "asphalt_rulebased_ts_sharpcombine_v4"
CMM = RUNS / "asphalt_cmm_ensemble_v1"
RB_DIR = RUNS / "asphalt_bu_risk_budget_v1"

START = pd.Timestamp("2024-04-02")
END = pd.Timestamp("2026-12-09")
CUT = pd.Timestamp("2025-06-30")
PANELS = ("early", "legacy")
CANDIDATES = ("D20", "DOavg", "DOvote")
SCHEMES = ("add", "spare", "third")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def combine(c: np.ndarray, x: np.ndarray, long15: np.ndarray, scheme: str):
    """Frozen target-only mappings; unused by the ledger for same-day trading."""
    c, x, long15 = map(lambda v: np.asarray(v, dtype=float), (c, x, long15))
    if scheme == "add":
        return np.clip(c + x, -long15, long15)
    if scheme == "spare":
        room = np.maximum(long15 - np.abs(c), 0.0)
        return np.clip(c + np.clip(x, -room, room), -long15, long15)
    if scheme == "third":
        return np.clip((2.0 * c + x) / 3.0, -long15, long15)
    raise KeyError(scheme)


def build_targets(v4: pd.DataFrame, cmm: pd.DataFrame, panel: str) -> pd.DataFrame:
    initial = cmm.set_index("signal_date").copy()
    old = v4[v4["panel"].eq(panel)].set_index("signal_date").reindex(initial.index)
    assert len(initial) == 653 and len(old) == 653
    assert initial.index.equals(old.index) and old[["C", "Long15"]].notna().all().all()
    assert initial.index[0] == pd.Timestamp("2024-03-29")
    assert initial.index[-1] == pd.Timestamp("2026-12-08")
    np.testing.assert_allclose(initial["Long15"], old["Long15"], atol=1e-14, rtol=0)

    c = old["C"].to_numpy(float)
    budget = old["Long15"].to_numpy(float)
    targets = pd.DataFrame(index=initial.index)
    targets["C_addcap90"] = c
    targets["Long15"] = budget
    targets["BH"] = 1.0
    targets["two_thirds_C"] = np.clip((2.0 / 3.0) * c, -budget, budget)
    for name in CANDIDATES:
        x = initial[name].to_numpy(float)
        assert np.isfinite(x).all() and np.all(np.abs(x) <= budget + 1e-12)
        targets[name] = x
        for scheme in SCHEMES:
            targets[f"{scheme}_{name}"] = combine(c, x, budget, scheme)
    finite = np.isfinite(targets.to_numpy(float)).all()
    bounded = targets.drop(columns=["BH"]).abs().le(targets["Long15"], axis=0).all().all()
    assert finite and bounded
    return targets


def verify_prefix_and_bounds(targets: pd.DataFrame):
    c = targets["C_addcap90"].to_numpy(float)
    long15 = targets["Long15"].to_numpy(float)
    short = targets.loc[:CUT]
    for name in CANDIDATES:
        x = targets[name].to_numpy(float)
        for scheme in SCHEMES:
            full = combine(c, x, long15, scheme)
            left = combine(
                short["C_addcap90"].to_numpy(float),
                short[name].to_numpy(float),
                short["Long15"].to_numpy(float),
                scheme,
            )
            np.testing.assert_array_equal(full[: len(left)], left)


def account_checks(daily: pd.DataFrame):
    grouped = daily.groupby(["panel", "scenario", "strategy"], sort=False)
    prev = grouped["equity"].shift().fillna(1_000_000.0)
    np.testing.assert_allclose(
        daily["equity"] - prev,
        daily["overnight"] + daily["intraday"] - daily["fee"],
        atol=1e-6,
        rtol=0,
    )
    assert (daily["signal_date"] < daily["date"]).all()
    assert (daily["lots"] % 1 == 0).all()


def add_extra_periods(metrics: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Add ex-2026 and annual summaries using the same frozen performance function."""
    # rb is injected on the DataFrame attrs to keep this helper explicit.
    perf = metrics.attrs["perf"]
    out = metrics[metrics["period"].ne("ex2026")].copy()
    rows = []
    for (panel, sc, strategy), g in daily.groupby(["panel", "scenario", "strategy"]):
        h = g[g["date"].dt.year.lt(2026)]
        rows.append(
            dict(panel=panel, scenario=sc, strategy=strategy, period="ex2026", **perf(h))
        )
    out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
    out.attrs.update(metrics.attrs)
    return out


def bootstrap_deltas(daily: pd.DataFrame, combo_names: list[str]):
    rows = []
    rng = np.random.default_rng(20261219)
    for panel in PANELS:
        wide = (
            daily[
                daily["panel"].eq(panel)
                & daily["scenario"].eq("base")
                & daily["strategy"].isin(["C_addcap90", *combo_names])
            ]
            .pivot(index="date", columns="strategy", values="ret")
            .sort_index()
        )
        assert len(wide) == 652 and not wide.isna().any().any()
        delta = np.column_stack(
            [(wide[name] - wide["C_addcap90"]).to_numpy(float) for name in combo_names]
        )
        n, obs = len(delta), delta.mean(0) * 252
        for block in (60, 120):
            nb = int(np.ceil(n / block))
            # Shared draws make bands simultaneous across all nine combinations.
            starts = rng.integers(n, size=(2000, nb))
            ix = (starts[:, :, None] + np.arange(block)).reshape(2000, nb * block)[:, :n] % n
            draws = delta[ix].mean(axis=1) * 252
            crit = float(np.quantile(np.max(np.abs(draws - obs), axis=1), 0.95))
            for j, name in enumerate(combo_names):
                lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
                rows.append(
                    dict(
                        panel=panel,
                        combination=name,
                        block=block,
                        n=n,
                        annual_mean_delta=float(obs[j]),
                        low=float(lo),
                        high=float(hi),
                        simultaneous_low=float(obs[j] - crit),
                        simultaneous_high=float(obs[j] + crit),
                        critical=crit,
                    )
                )
    return pd.DataFrame(rows)


def bootstrap_vs_matched(daily: pd.DataFrame, controls: pd.DataFrame, combo_names: list[str]):
    """Diagnostic only: compare each combo with ex-post average-exposure-scaled C."""
    rows = []
    rng = np.random.default_rng(20261219)
    for panel in PANELS:
        actual = (
            daily[
                daily["panel"].eq(panel)
                & daily["scenario"].eq("base")
                & daily["strategy"].isin(combo_names)
            ]
            .pivot(index="date", columns="strategy", values="ret")
            .sort_index()
        )
        matched = (
            controls[controls["panel"].eq(panel)]
            .pivot(index="date", columns="strategy", values="ret")
            .sort_index()
        )
        delta = np.column_stack(
            [(actual[name] - matched["match_" + name]).to_numpy(float) for name in combo_names]
        )
        n, obs = len(delta), delta.mean(0) * 252
        for block in (60, 120):
            nb = int(np.ceil(n / block))
            starts = rng.integers(n, size=(2000, nb))
            ix = (starts[:, :, None] + np.arange(block)).reshape(2000, nb * block)[:, :n] % n
            draws = delta[ix].mean(axis=1) * 252
            crit = float(np.quantile(np.max(np.abs(draws - obs), axis=1), 0.95))
            for j, name in enumerate(combo_names):
                rows.append(
                    dict(
                        panel=panel,
                        combination=name,
                        reference="match_" + name,
                        block=block,
                        n=n,
                        annual_mean_delta=float(obs[j]),
                        simultaneous_low=float(obs[j] - crit),
                        simultaneous_high=float(obs[j] + crit),
                        critical=crit,
                    )
                )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rb = module(RB_DIR / "code/run.py", "asphalt_frozen_ledger")
    v4_path = V4 / "results/targets.csv"
    cmm_path = CMM / "results/targets.csv"
    cmm_daily_path = CMM / "results/daily.csv.gz"
    route_path = RB_DIR / "results/path.csv"

    v4 = pd.read_csv(v4_path, parse_dates=["signal_date"])
    cmm = pd.read_csv(cmm_path, parse_dates=["signal_date"])
    route = pd.read_csv(
        route_path, index_col="date", parse_dates=["date", "asof"]
    ).loc[START:END]
    assert len(route) == 652
    assert route.index.min() == START and route.index.max() == END
    combo_names = [f"{s}_{c}" for s in SCHEMES for c in CANDIDATES]
    standalone = ["C_addcap90", "two_thirds_C", "BH", "Long15", *CANDIDATES]
    all_targets = []
    dailies = []
    for panel in PANELS:
        targets = build_targets(v4, cmm, panel)
        verify_prefix_and_bounds(targets)
        assert targets.index[1:].equals(pd.DatetimeIndex(route["asof"]))
        all_targets.append(targets.assign(panel=panel).rename_axis("signal_date").reset_index())
        cols = standalone + combo_names
        for scenario in ("base", "double", "delay"):
            d = rb.ledger(route, targets[cols], scenario)
            d["panel"] = panel
            dailies.append(d)
    daily = pd.concat(dailies, ignore_index=True)
    account_checks(daily)

    # Fresh 2024 accounts for the three CMM legs must reproduce their parent
    # ledger exactly; this validates target order, dates, prices and lots.
    parent = pd.read_csv(cmm_daily_path, parse_dates=["date", "signal_date"])
    parent = parent[parent["strategy"].isin(CANDIDATES)]
    actual = daily[daily["panel"].eq("early") & daily["strategy"].isin(CANDIDATES)]
    keys = ["strategy", "scenario", "date"]
    a = parent.set_index(keys).sort_index()
    z = actual.set_index(keys).sort_index()
    assert a.index.equals(z.index) and a.index.is_unique
    for col in ("signal_date", "contract", "lots", "traded_lots", "target"):
        if col == "target":
            np.testing.assert_allclose(a[col], z[col], atol=1e-12, rtol=0)
        else:
            assert a[col].equals(z[col]), col
    np.testing.assert_allclose(a["equity"], z["equity"], atol=1e-5, rtol=0)
    np.testing.assert_allclose(a["fee"], z["fee"], atol=1e-7, rtol=0)

    # Metrics use the same frozen performance definitions as the parent ledger.
    metric_rows = []
    for (panel, scenario, strategy), g in daily.groupby(
        ["panel", "scenario", "strategy"], sort=False
    ):
        g = g.sort_values("date")
        pieces = [("full", g), *[(str(y), h) for y, h in g.groupby(g["date"].dt.year)]]
        for period, h in pieces:
            metric_rows.append(
                dict(
                    panel=panel,
                    scenario=scenario,
                    strategy=strategy,
                    period=period,
                    **rb.perf(h),
                )
            )
    metrics = pd.DataFrame(metric_rows)

    # A post-hoc equal-average-exposure control. It is diagnostic only.
    exposure = (
        metrics[
            metrics["scenario"].eq("base")
            & metrics["period"].eq("full")
            & metrics["strategy"].ne("BH")
        ]
        .set_index(["panel", "strategy"])
        ["exposure"]
    )
    controls = []
    for panel in PANELS:
        targets = build_targets(v4, cmm, panel)
        for combo in combo_names:
            factor = float(exposure.loc[(panel, combo)] / exposure.loc[(panel, "C_addcap90")])
            # Two-sided exposure matching; the same Long15 ceiling still applies.
            targets[f"match_{combo}"] = np.clip(
                factor * targets["C_addcap90"], -targets["Long15"], targets["Long15"]
            )
        found = [f"match_{c}" for c in combo_names]
        for scenario in ("base",):
            d = rb.ledger(route, targets[found], scenario)
            d["panel"] = panel
            controls.append(d)
    control_daily = pd.concat(controls, ignore_index=True)
    for (panel, scenario, strategy), g in control_daily.groupby(
        ["panel", "scenario", "strategy"]
    ):
        for period, h in [("full", g), ("ex2026", g[g["date"].dt.year.lt(2026)])]:
            metric_rows.append(
                dict(
                    panel=panel,
                    scenario=scenario,
                    strategy=strategy,
                    period=period,
                    **rb.perf(h),
                )
            )
    metrics = pd.DataFrame(metric_rows).sort_values(
        ["panel", "scenario", "strategy", "period"]
    )
    metrics.attrs["perf"] = rb.perf
    metrics = add_extra_periods(metrics, daily).sort_values(
        ["panel", "scenario", "strategy", "period"]
    )

    paired = bootstrap_deltas(daily, combo_names)
    matched_paired = bootstrap_vs_matched(daily, control_daily, combo_names)

    diag = []
    for panel in PANELS:
        targets = build_targets(v4, cmm, panel)
        active = targets.iloc[1:]
        rets = (
            daily[
                daily["panel"].eq(panel)
                & daily["scenario"].eq("base")
                & daily["strategy"].isin(["C_addcap90", *combo_names])
            ]
            .pivot(index="date", columns="strategy", values="ret")
            .sort_index()
        )
        for candidate in CANDIDATES:
            c, x = active["C_addcap90"], active[candidate]
            both = c.ne(0) & x.ne(0)
            for scheme in SCHEMES:
                name = f"{scheme}_{candidate}"
                w = active[name]
                diag.append(
                    dict(
                        panel=panel,
                        combination=name,
                        candidate=candidate,
                        scheme=scheme,
                        average_abs_target_c=float(c.abs().mean()),
                        average_abs_target_x=float(x.abs().mean()),
                        average_abs_target_combo=float(w.abs().mean()),
                        changed_days_vs_c=int(w.ne(c).sum()),
                        both_nonzero_days=int(both.sum()),
                        same_direction_days=int((both & (np.sign(c) == np.sign(x))).sum()),
                        opposite_direction_days=int((both & (np.sign(c) != np.sign(x))).sum()),
                        return_corr_with_c=float(rets[name].corr(rets["C_addcap90"])),
                    )
                )
    diagnostics = pd.DataFrame(diag)

    # Primary compact table for report.
    primary = metrics[
        metrics["scenario"].eq("base")
        & metrics["period"].eq("full")
        & metrics["strategy"].isin(standalone + combo_names)
    ].copy()
    primary.to_csv(OUT / "primary.csv", index=False)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    paired.to_csv(OUT / "paired.csv", index=False)
    matched_paired.to_csv(OUT / "matched_paired.csv", index=False)
    diagnostics.to_csv(OUT / "diagnostics.csv", index=False)
    daily.to_csv(OUT / "daily.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    control_daily.to_csv(
        OUT / "matched_controls_daily.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.concat(all_targets, ignore_index=True).to_csv(OUT / "targets.csv", index=False)

    validation = dict(
        status="PASS_LOCAL_REPLAY",
        days=652,
        execution_start=str(START.date()),
        execution_end=str(END.date()),
        panels=list(PANELS),
        combinations=combo_names,
        target_bounds="PASS",
        prefix_invariance="PASS",
        no_same_day_execution="PASS",
        account_identity="PASS",
        cmm_parent_rows=len(a),
        cmm_parent_lots="EXACT",
        cmm_parent_equity_max_abs_error=float(np.max(np.abs(a["equity"] - z["equity"]))),
        cmm_parent_fee_max_abs_error=float(np.max(np.abs(a["fee"] - z["fee"]))),
        upstream_pit="PARTIAL",
        independent_forward="NOT_RUN",
        live="NOT_CERTIFIED",
        python=platform.python_version(),
        sources={
            str(p.relative_to(RUNS)): sha(p)
            for p in (
                ROOT / "PRE_REPRO.md",
                ROOT / "strategy.json",
                Path(__file__),
                v4_path,
                cmm_path,
                cmm_daily_path,
                route_path,
                RB_DIR / "code/run.py",
            )
        },
    )
    (OUT / "validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n"
    )
    cols = ["panel", "strategy", "net", "ann", "sharpe", "mdd", "exposure", "fee", "trade_days"]
    print(primary[cols].round(6).to_string(index=False))
    print("validation", validation["status"], validation["days"], validation["cmm_parent_rows"])


if __name__ == "__main__":
    main()
