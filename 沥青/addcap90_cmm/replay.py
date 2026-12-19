"""Replay the published add_cap90 + CMM D20 snapshot.

This file replays frozen targets, not the upstream training or live execution.
It mirrors the archived parent ledger including the 0.10 rebalance band.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INITIAL = 1_000_000.0
START, END = "2024-04-02", "2026-12-09"


def combine(s, r, d, limit):
    """Return add90, SPARE-D20 and THIRD-D20 target weights."""
    s, r, d, limit = np.broadcast_arrays(
        *[np.asarray(x, dtype=float) for x in (s, r, d, limit)]
    )
    if not all(np.isfinite(x).all() for x in (s, r, d, limit)):
        raise ValueError("input contains a missing or non-finite value")
    if np.any(limit < 0) or np.any(np.abs(d) > limit + 1e-12):
        raise ValueError("invalid target risk limit or D20")
    c = np.clip(s + r, -limit, limit)
    room = np.maximum(limit - np.abs(c), 0)
    spare = np.clip(c + np.clip(d, -room, room), -limit, limit)
    third = np.clip((2 * c + d) / 3, -limit, limit)
    return c, spare, third


def ledger(path, weights, scenario):
    """Frozen real-contract accounting. Targets are not hard position caps."""
    cost = 2 if scenario == "double" else 1
    active = weights.iloc[:-1] if scenario == "delay" else weights.iloc[1:]
    if len(active) != len(path) or not (active.index.to_numpy() <= path["asof"].to_numpy()).all():
        raise ValueError("signal and execution dates do not align")
    rows = []
    for name in active:
        equity, qty, prior, last, exposure = INITIAL, 0, 0.0, None, 0.0
        for bar, (signal_date, target) in zip(path.itertuples(), active[name].items()):
            roll = last != bar.contract
            scaled = name != "BH"
            adjust = roll or np.sign(qty) != np.sign(target) or (
                scaled and abs(target - exposure) >= 0.1
            )
            new = int(target * equity / (10 * bar.ref)) if adjust else qty
            out = abs(qty) if roll else 0
            inside = abs(new) if roll else abs(new - qty)
            fee = 10 * cost * (
                out * (1 + 0.000051 * bar.old_px)
                + inside * (1 + 0.000051 * bar.new_px)
            )
            overnight = qty * 10 * (bar.old_px - prior)
            intraday = new * 10 * (bar.mark - bar.new_px)
            before = equity
            equity += overnight + intraday - fee
            if equity <= 0 or not np.isfinite(equity):
                raise ValueError("invalid account equity")
            exposure = new * 10 * bar.mark / equity
            rows.append((bar.Index, name, scenario, signal_date, bar.contract, target,
                         new, out + inside, overnight, intraday, fee, equity,
                         equity / before - 1, exposure))
            qty, prior, last = new, bar.mark, bar.contract
    return pd.DataFrame(rows, columns=[
        "date", "strategy", "scenario", "signal_date", "contract", "target",
        "lots", "traded_lots", "overnight", "intraday", "fee", "equity", "ret",
        "exposure",
    ])


def performance(daily):
    rows = []
    for (panel, scenario, strategy), g in daily.groupby(["panel", "scenario", "strategy"]):
        r = g["ret"]
        nav = (1 + r).cumprod()
        sd = r.std(ddof=1)
        rows.append(dict(
            panel=panel, scenario=scenario, strategy=strategy, n=len(g),
            net=nav.iloc[-1]-1, ann=nav.iloc[-1] ** (252/len(g))-1,
            sharpe=np.sqrt(252)*r.mean()/sd if sd > 0 else np.nan,
            mdd=(nav/nav.cummax().clip(lower=1)-1).min(),
            exposure=g.exposure.abs().mean(), fee=g.fee.sum(),
            trade_days=int(g.traded_lots.gt(0).sum()),
        ))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"output")
    args = parser.parse_args()
    path = pd.read_csv(ROOT/"data/path.csv", index_col="date", parse_dates=["date", "asof"]).loc[START:END]
    sublegs = pd.read_csv(ROOT/"data/sublegs.csv", parse_dates=["signal_date"])
    parent = pd.read_csv(ROOT/"data/targets.csv", parse_dates=["signal_date"])
    if len(path) != 652:
        raise ValueError("expected 652 execution dates")
    all_daily = []
    for panel, g in sublegs.groupby("panel"):
        g = g.set_index("signal_date").sort_index()
        expected = parent[parent.panel.eq(panel)].set_index("signal_date").sort_index()
        if not g.index.equals(expected.index) or not g.index[1:].equals(pd.DatetimeIndex(path["asof"])):
            raise ValueError("incomplete signal timeline")
        c, spare, third = combine(g.strong_half, g.res_event90, g.D20, g.long15)
        for actual, key in [(c, "C_addcap90"), (spare, "spare_D20"), (third, "third_D20")]:
            np.testing.assert_allclose(actual, expected[key], rtol=0, atol=1e-12)
        weights = pd.DataFrame(dict(C_addcap90=c, spare_D20=spare, third_D20=third,
                                    D20=g.D20, Long15=g.long15, BH=1), index=g.index)
        for scenario in ("base", "double", "delay"):
            all_daily.append(ledger(path, weights, scenario).assign(panel=panel))
    daily = pd.concat(all_daily, ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output/"daily.csv", index=False)
    metrics = performance(daily)
    metrics.to_csv(args.output/"metrics.csv", index=False)
    print(metrics[metrics.scenario.eq("base")].to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
