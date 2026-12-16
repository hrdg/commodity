#!/usr/bin/env python3
"""Historical replay of a saved, derived decision panel; not a live signal builder."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data" / "derived_daily.csv"
COLUMNS = ("date", "ret", "A", "P", "B", "B_weak", "C_valid", "C_neg")
FLAGS = ("B_weak", "C_valid", "C_neg")
WINDOWS = {"full": ("2017-05-08", "2026-11-04"),
           "late": ("2021-01-04", "2026-07-29")}


def load_panel(path=DATA):
    raw = pd.read_csv(path, dtype={name: str for name in FLAGS})
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    raw = raw.loc[:, COLUMNS].copy()
    if raw.empty or raw.isna().any().any():
        raise ValueError("panel must be nonempty and contain no missing inputs")
    raw["date"] = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="raise")
    if raw.date.duplicated().any() or not raw.date.is_monotonic_increasing:
        raise ValueError("dates must be unique and strictly increasing")
    for name in FLAGS:
        if not raw[name].isin(["True", "False"]).all():
            raise ValueError(f"{name} must contain True or False")
        raw[name] = raw[name].eq("True").astype(float)
    for name in ("ret", "A", "P", "B"):
        raw[name] = pd.to_numeric(raw[name], errors="raise")
        if not np.isfinite(raw[name]).all():
            raise ValueError(f"{name} must be finite")
    if not raw["A"].isin([0, 1]).all() or not raw["B"].isin([0, 1]).all():
        raise ValueError("A and B must be binary")
    if not raw["P"].between(0, 1).all():
        raise ValueError("P must be between 0 and 1")
    if ((raw.C_neg > raw.C_valid) | (raw.B + raw.B_weak > 1)).any():
        raise ValueError("inconsistent derived flags")
    return raw.set_index("date")


def backtest(panel):
    """Replay targets with next-row execution and 3bp per unit absolute turnover."""
    a, b, p = panel.A, panel.B, panel.P
    targets = {
        "baseline": p * a,
        "AB_EQUAL": p * (a + b) / 2,
        "asymmetric": p * (a * (1 - .5 * panel.B_weak * panel.C_neg)
                           + .5 * (1 - a) * b),
    }
    out = pd.DataFrame(index=panel.index)
    for name, target in targets.items():
        held = target.shift(1, fill_value=0)
        turnover = held.diff().abs()
        turnover.iloc[0] = abs(held.iloc[0])
        out[f"{name}_target"] = target
        out[f"{name}_held_d1"] = held
        out[f"{name}_pnl_3bp_d1"] = held * panel.ret - .0003 * turnover
    return out


def metrics(pnl, held):
    """Parent convention: calendar-year CAGR, sample daily volatility, no risk-free rate."""
    if len(pnl) < 2 or pnl.isna().any() or held.isna().any():
        raise ValueError("metrics require at least two complete observations")
    nav = (1 + pnl).cumprod()
    years = (pnl.index[-1] - pnl.index[0]).days / 365.25
    std = pnl.std(ddof=1)
    if years <= 0 or std == 0 or (nav <= 0).any():
        raise ValueError("metrics undefined for this series")
    return {"start": str(pnl.index[0].date()), "end": str(pnl.index[-1].date()),
            "n": len(pnl), "total_return": float(nav.iloc[-1] - 1),
            "cagr": float(nav.iloc[-1] ** (1 / years) - 1),
            "vol": float(std * np.sqrt(252)),
            "sharpe": float(pnl.mean() / std * np.sqrt(252)),
            "mdd": float((nav / nav.cummax() - 1).min()),
            "exposure": float(held.reindex(pnl.index).mean()),
            "turnover": float(held.diff().abs().fillna(held.abs()).reindex(pnl.index).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DATA)
    args = parser.parse_args()
    result = backtest(load_panel(args.panel))
    rows = []
    for candidate in ("baseline", "AB_EQUAL", "asymmetric"):
        for window, (start, end) in WINDOWS.items():
            rows.append({"candidate": candidate, "window": window,
                         **metrics(result.loc[start:end, f"{candidate}_pnl_3bp_d1"],
                                   result[f"{candidate}_held_d1"])})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
