#!/usr/bin/env python3
"""Replay five frozen strategy targets; no upstream retraining or live signals."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from replay import ledger, performance  # shared archived BU contract ledger

END = "2026-12-09"
SINGLE_END = "2026-12-16"
STARTS = {"early": "2022-04-13", "legacy": "2023-04-17"}
SINGLES = ("S1_ROLL252", "S1_ORIG", "V1_UL040_US080", "T5_EITHER_VOL_HALF")


def run():
    path = pd.read_csv(ROOT / "data/contract_path.csv.gz", parse_dates=["date", "asof"]).set_index("date").sort_index()
    targets = pd.read_csv(ROOT / "data/xgb_targets.csv.gz", parse_dates=["signal_date"], float_precision="round_trip")
    components = pd.read_csv(ROOT / "data/spare_b_components.csv.gz", parse_dates=["signal_date"], float_precision="round_trip")
    all_daily = []
    for panel, start in STARTS.items():
        group = targets[targets.panel.eq(panel)].set_index("signal_date").sort_index()
        route = path.loc[start:SINGLE_END]
        if group.index.has_duplicates or len(group) != len(route) + 1 or not group.index[1:].equals(pd.DatetimeIndex(route["asof"])):
            raise ValueError(f"{panel}: single-strategy signal/route mismatch")
        if group[list(SINGLES)].isna().any().any():
            raise ValueError(f"{panel}: missing target")
        if (group[list(SINGLES)].abs().gt(group.Long15 + 1e-10, axis=0)).any().any():
            raise ValueError(f"{panel}: target exceeds Long15")
        all_daily.append(ledger(route, group[list(SINGLES)], "base").assign(panel=panel, experiment="single"))

        g = components[components.panel.eq(panel)].set_index("signal_date").sort_index()
        route = path.loc["2023-09-04":END]
        if g.index.has_duplicates or len(g) != len(route) + 1 or not g.index[1:].equals(pd.DatetimeIndex(route["asof"])):
            raise ValueError(f"{panel}: SPARE-B signal/route mismatch")
        if g.isna().any().any():
            raise ValueError(f"{panel}: missing SPARE-B component")
        sub = group.reindex(g.index)
        if sub[["T5_STRAT", "T5_MARKET", "T5_RATIO"]].isna().any().any():
            raise ValueError(f"{panel}: missing T5 component")
        np.testing.assert_allclose(sub.Long15, g.Long15, atol=1e-12, rtol=0)
        b = sub[["T5_STRAT", "T5_MARKET", "T5_RATIO"]].mean(axis=1)
        c = (b + g.RES90).clip(lower=-g.Long15, upper=g.Long15)
        room = (g.Long15 - c.abs()).clip(lower=0)
        spare = (c + g.D20_PBC.clip(lower=-room, upper=room)).clip(lower=-g.Long15, upper=g.Long15)
        np.testing.assert_allclose(spare, g["B__SPARE"], atol=1e-12, rtol=0)
        wt = pd.DataFrame({"SPARE_B": spare, "SPARE_ORIGINAL_PBC": g["BASE__SPARE"]}, index=g.index)
        all_daily.append(ledger(route, wt, "base").assign(panel=panel, experiment="spare_b"))
    daily = pd.concat(all_daily, ignore_index=True)
    if not daily.signal_date.lt(daily.date).all() or not daily.lots.mod(1).eq(0).all():
        raise ValueError("execution dates or integer lots invalid")
    return daily, performance(daily)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=None, help="optional output directory")
    args = ap.parse_args()
    daily, metrics = run()
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        daily.to_csv(args.output / "daily.csv", index=False)
        metrics.to_csv(args.output / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
