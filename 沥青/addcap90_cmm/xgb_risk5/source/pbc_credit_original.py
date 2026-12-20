"""Rebuild D20 on PBC report dates and replay the published BU labels."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT / "results"
LABELS = {
    "XGB": "BU-LEG-XGB28-TS5-STRONGHALF-v1",
    "RES90": "BU-LEG-BUSC-RES-EVENT90-v1",
    "D20": "BU-LEG-CMM-S5S1-W6-K30-ICIR630-H20-v1",
    "C": "BU-ADDCAP90-v1",
    "SPARE": "BU-ADDCAP90-SPARE-D20-v1",
    "THIRD": "BU-ADDCAP90-THIRD-D20-v1",
}
VERSIONS = ["original", "pbc_report"]
CREDIT = ["credit_chg3", "credit_z36"]


def read(file, dates):
    return pd.read_csv(file, parse_dates=dates, float_precision="round_trip")


def rebuild_d20(inputs, parent, context):
    mapped = read(inputs["credit"], ["date", "report_available"]).set_index("date")
    assert (mapped.report_available.dropna() < mapped.report_available.dropna().index).all()
    raw = context["raw"].copy()
    assert mapped.index.equals(raw.index) and set(CREDIT) <= set(raw)
    engine_path = RUNS / "asphalt_cmm_credit_pbc_v1/code/replay.py"
    engine = parent.module(engine_path, "pbc20_frozen_engine")
    expected = read(inputs["credit_score"], ["date"]).set_index("date")
    scores = {}
    max_error = {}
    for version, ref in (("original", "original"), ("pbc_report", "pbc_report_original")):
        panel = raw.copy()
        if version == "pbc_report":
            panel[CREDIT] = mapped[CREDIT]
        score, picks = engine.make_score(context, panel, *context["labels"][20])
        np.testing.assert_allclose(score, expected[ref], equal_nan=True, rtol=0, atol=1e-12)
        assert score.isna().equals(expected[ref].isna())
        max_error[version] = float((score - expected[ref]).abs().max())
        picks.assign(version=version).to_csv(OUT / f"selected_{version}.csv.gz", index=False)
        scores[version] = score
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT / "scores.csv.gz", index_label="signal_date")
    return scores, max_error


def targets_for(parent, panel, scores, residual, idx, window):
    old = panel.loc[idx]
    weights = pd.DataFrame({"XGB": old.S, "RES90": residual.loc[idx]}, index=idx)
    limit = old.Long15
    weights["C"] = (weights.XGB + weights.RES90).clip(-limit, limit)
    np.testing.assert_allclose(weights.C, old.C, rtol=0, atol=1e-12)
    # Use the archived arithmetic representation after checking S + R90.
    weights["C"] = old.C
    new_targets = {}
    for version in VERSIONS:
        score = scores.loc[idx, version].copy()
        if window == "common_790":
            # The extra opening row is the 790-day ledger's flat delay
            # initialization. The live signals start one row later.
            score.iloc[0] = score.iloc[1]
        assert score.notna().all()
        frame = weights.assign(D20=np.sign(score) * limit)
        frame["SPARE"] = parent.combine_targets(frame.C, frame.D20, limit, "spare")
        frame["THIRD"] = parent.combine_targets(frame.C, frame.D20, limit, "third")
        assert np.isfinite(frame).all().all() and frame.abs().le(limit + 1e-12, axis=0).all().all()
        new_targets[version] = frame
    return new_targets


def compare_daily(got, expected):
    got, expected = [x.sort_values("date").reset_index(drop=True) for x in (got, expected)]
    for col in ("date", "signal_date", "contract", "lots", "traded_lots"):
        assert got[col].equals(expected[col]), col
    for col, tolerance in {"target": 1e-12, "equity": 1e-5, "fee": 1e-6, "ret": 1e-12}.items():
        np.testing.assert_allclose(got[col], expected[col], rtol=0, atol=tolerance, err_msg=col)
    return float((got.equity - expected.equity).abs().max())


def paired(parent, daily):
    rows = []
    for window, sample in daily.query("scenario == 'base'").groupby("window"):
        matrix = sample.pivot(index="date", columns=["panel", "version", "strategy"], values="ret")
        pairs = []
        for panel in ("early", "legacy"):
            for tag in ("D20", "SPARE", "THIRD"):
                pairs.append(((panel, "pbc_report", tag), (panel, "original", tag)))
            for tag in ("SPARE", "THIRD"):
                pairs.append(((panel, "pbc_report", tag), (panel, "original", "C")))
        diff = np.column_stack([(matrix[a] - matrix[b]).to_numpy() for a, b in pairs])
        delta = 252 * diff.mean(axis=0)
        for block, weights in parent.bootstrap_weights(len(matrix)).items():
            draws = 252 * np.einsum("ij,jk->ik", weights, diff) / len(matrix)
            width = np.quantile(np.max(np.abs(draws - delta), axis=1), .95)
            for (a, b), effect in zip(pairs, delta):
                rows.append(dict(window=window, panel=a[0], strategy=a[2],
                                 reference=b[2], reference_version=b[1], block=block,
                                 annual_arithmetic_delta=effect, lo=effect-width, hi=effect+width))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    spec = json.loads((ROOT / "strategy.json").read_text())
    inputs = {k: RUNS / v["path"] for k, v in spec["source_files"].items()}
    for key, file in inputs.items():
        assert sha256(file.read_bytes()).hexdigest() == spec["source_files"][key]["sha256"], key
    sub = importlib.util.spec_from_file_location(
        "parent", RUNS / "asphalt_addcap90_h3_earliest_v1/code/earliest.py",
    )
    parent = importlib.util.module_from_spec(sub)
    sub.loader.exec_module(parent)
    context = parent.load_context()
    scores, max_error = rebuild_d20(inputs, parent, context)
    residual = read(inputs["residual"], ["signal_date"]).set_index("signal_date").res_event90
    expected_standalone = read(inputs["credit_ledger"], ["date", "signal_date"])
    all_daily, all_targets, reconciled, accounting = [], [], [], []
    for window, (start, n) in spec["windows"].items():
        route = context["path"].loc[start:spec["end"]]
        assert len(route) == n
        published = window == "published_652"
        prefix = "published" if published else "early"
        archived_targets = read(inputs[f"{prefix}_targets"], ["signal_date"])
        archived = read(inputs[f"{prefix}_ledger"], ["date", "signal_date"])
        pieces = []
        for panel in spec["panels"]:
            old = context["v4"].query("panel == @panel").set_index("signal_date").sort_index()
            available = archived_targets.query("panel == @panel") if published else archived_targets
            available = available.set_index("signal_date")
            idx = available.index
            assert len(idx) == n + 1 and idx[1:].equals(pd.DatetimeIndex(route["asof"]))
            frames = targets_for(parent, old, scores, residual, idx, window)
            archive_ids = (
                dict(C="C_addcap90", SPARE="spare_D20", THIRD="third_D20", D20="D20")
                if published else dict(C=f"{panel}__C", SPARE=f"{panel}__spare__D20",
                                       THIRD=f"{panel}__third__D20")
            )
            for tag, ref in archive_ids.items():
                np.testing.assert_allclose(frames["original"][tag].iloc[1:],
                                           available[ref].iloc[1:], rtol=0, atol=1e-12)
            for version, frame in frames.items():
                all_targets.append(frame.rename_axis("signal_date").reset_index()
                                   .assign(window=window, panel=panel, version=version))
                for scenario in spec["scenarios"]:
                    weights = frame.copy()
                    if window == "common_790" and scenario == "delay":
                        weights.iloc[0, :] = 0.0
                    daily = context["rb"].ledger(route, weights, scenario)
                    for tag, g in daily.groupby("strategy"):
                        if version == "original" and tag in archive_ids:
                            legacy_label = archive_ids[tag]
                            key = "strategy" if published else "arm_id"
                            ref = archived[(archived[key] == legacy_label) &
                                           (archived.panel == panel) & (archived.scenario == scenario)]
                            equity_error = compare_daily(g, ref)
                            reconciled.append(dict(window=window, panel=panel, strategy=tag,
                                                   version=version, scenario=scenario,
                                                   max_equity_error=equity_error))
                        if tag == "D20" and not published:
                            arm = "original" if version == "original" else "pbc_report_original"
                            ref = expected_standalone.query("arm_id == @arm and scenario == @scenario")
                            compare_daily(g, ref)
                    pieces.append(daily.assign(window=window, panel=panel, version=version))
        sample = pd.concat(pieces, ignore_index=True)
        sample["arm_id"] = sample.panel + "__" + sample.version + "__" + sample.strategy
        metadata = sample[["arm_id", "panel", "version", "strategy"]].drop_duplicates()
        audit, _ = parent.accounting_audit(sample, route, metadata, context["pmod"])
        accounting.append(audit.assign(window=window))
        all_daily.append(sample)

    daily = pd.concat(all_daily, ignore_index=True)
    untouched = daily[daily.strategy.isin(["XGB", "RES90", "C"])]
    versions = [untouched.query("version == @v").reset_index(drop=True).drop(
        columns=["version", "arm_id"],
    ) for v in VERSIONS]
    pd.testing.assert_frame_equal(*versions)
    rows = []
    groups = ["window", "panel", "version", "scenario", "strategy"]
    for key, g in daily.groupby(groups):
        series = [("full", g), *((str(y), s) for y, s in g.groupby(g.date.dt.year))]
        for period, part in series:
            rows.append(dict(zip(groups, key), label=LABELS[key[-1]], period=period,
                             start=part.date.min().date(), end=part.date.max().date(), n=len(part),
                             **context["rb"].perf(part)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    daily.to_csv(OUT / "daily.csv.gz", index=False)
    pd.concat(all_targets, ignore_index=True).to_csv(OUT / "targets.csv.gz", index=False)
    pd.concat(accounting, ignore_index=True).to_csv(OUT / "accounting.csv", index=False)
    pd.DataFrame(reconciled).to_csv(OUT / "baseline_reconciliation.csv", index=False)
    paired(parent, daily).to_csv(OUT / "paired.csv", index=False)
    validation = dict(status="PASS", score_max_abs_error=max_error,
                      baseline_ledger_groups=len(reconciled), accounting_groups=sum(map(len, accounting)),
                      shares_replayed_rows=len(daily), noncredit_legs_exact=True,
                      d20_matches_prior_790=True, first_publication_vintages="NOT_VERIFIED")
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(metrics.query("scenario == 'base' and period == 'full'")[
        ["window", "panel", "version", "strategy", "net", "ann", "sharpe", "mdd", "exposure"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
