import unittest
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import ROOT, START, END, combine, ledger, performance


class ReplayTest(unittest.TestCase):
    def test_three_legs_and_bounds(self):
        c, spare, third = combine([0.3, 0.3, 0.6], [0, 0, 0],
                                   [0.6, -0.6, -0.6], [0.6]*3)
        np.testing.assert_allclose(c, [0.3, 0.3, 0.6])
        np.testing.assert_allclose(spare, [0.6, 0, 0.6])
        np.testing.assert_allclose(third, [0.4, 0, 0.2])

    def test_frozen_replay_against_archived_metrics(self):
        path = pd.read_csv(ROOT/"data/path.csv", index_col="date", parse_dates=["date", "asof"]).loc[START:END]
        source = pd.read_csv(ROOT/"data/sublegs.csv", parse_dates=["signal_date"])
        expected = pd.read_csv(ROOT/"results/metrics.csv")
        pieces = []
        for panel, g in source.groupby("panel"):
            g = g.set_index("signal_date").sort_index()
            c, spare, third = combine(g.strong_half, g.res_event90, g.D20, g.long15)
            w = pd.DataFrame(dict(C_addcap90=c, spare_D20=spare, third_D20=third,
                                  D20=g.D20, Long15=g.long15, BH=1), index=g.index)
            for scenario in ("base", "double", "delay"):
                pieces.append(ledger(path, w, scenario).assign(panel=panel))
        actual = performance(pd.concat(pieces, ignore_index=True))
        keys = ["panel", "scenario", "strategy"]
        parent = expected[expected.period.eq("full")].set_index(keys).sort_index()
        got = actual.set_index(keys).sort_index()
        parent = parent.loc[got.index]
        for field in ("net", "ann", "sharpe", "mdd", "exposure", "fee"):
            np.testing.assert_allclose(got[field], parent[field], atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
