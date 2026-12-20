#!/usr/bin/env python3
"""Replay historical target snapshots, not model training or live signals."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from replay import ledger, performance

WINDOWS = {"common_790": "2023-09-04", "published_652": "2024-04-02"}
END = "2026-12-09"
ARMS = ["M5", "R2_FIX4", "V1", "R2_PHASE"]

def main():
    route = pd.read_csv(ROOT.parent / "xgb_risk5/data/contract_path.csv.gz", parse_dates=["date", "asof"]).set_index("date").sort_index()
    targets = pd.read_csv(ROOT / "data/targets.csv.gz", parse_dates=["signal_date"], float_precision="round_trip")
    expected = pd.read_csv(ROOT / "results/metrics.csv")
    results = []
    for window, start in WINDOWS.items():
        path = route.loc[start:END]
        for panel in ("early", "legacy"):
            g = targets[(targets.window == window) & (targets.panel == panel)].set_index("signal_date").sort_index()
            if g.index.has_duplicates or len(g) != len(path) + 1 or not g.index[1:].equals(pd.DatetimeIndex(path["asof"])):
                raise ValueError(f"{window}/{panel}: timeline mismatch")
            if g[ARMS + ["C"]].isna().any().any() or not g.C.between(0, 1).all():
                raise ValueError("missing or invalid frozen targets")
            np.testing.assert_allclose(g.R2_PHASE, g.R2_FIX4 * g.C, rtol=0, atol=1e-12)
            d = ledger(path, g[ARMS], "base").assign(panel=panel)
            assert d.signal_date.lt(d.date).all() and d.lots.mod(1).eq(0).all()
            results.append(performance(d).assign(window=window))
    result = pd.concat(results, ignore_index=True)
    chk = result.merge(expected, on=["window", "panel", "scenario", "strategy"], validate="one_to_one", suffixes=("", "_reference"))
    if len(chk) != len(result) or len(chk) != len(expected):
        raise ValueError("metric set mismatch")
    for metric in ("net", "ann", "sharpe", "mdd", "exposure"):
        np.testing.assert_allclose(chk[metric], chk[metric + "_reference"], atol=1e-9, rtol=0, err_msg=metric)
    print(result[["window", "panel", "strategy", "net", "ann", "sharpe", "mdd", "exposure"]].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("PASS: targets, execution alignment, accounting and archived metrics")

if __name__ == "__main__":
    main()
