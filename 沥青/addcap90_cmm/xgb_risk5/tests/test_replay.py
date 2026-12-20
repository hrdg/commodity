"""Check all published headlines against the frozen target/path replay."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("risk5_replay", ROOT / "replay.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class ReplayTest(unittest.TestCase):
    def test_frozen_headlines(self):
        daily, actual = mod.run()
        self.assertEqual(len(daily), 11264)
        self.assertTrue(daily.signal_date.lt(daily.date).all())
        t = pd.read_csv(ROOT / "results/t_metrics.csv")
        v = pd.read_csv(ROOT / "results/v1_metrics.csv")
        b = pd.read_csv(ROOT / "results/spare_b_metrics.csv")
        for row in actual.itertuples():
            if row.strategy == "S1_ROLL252":
                expected = t[(t.hypothesis == "T2") & (t.arm == "S1_PRODUCT") & (t.normalization == "ROLL252") & (t.window == row.panel)]
            elif row.strategy == "S1_ORIG":
                expected = t[(t.hypothesis == "T2") & (t.arm == "S1_PRODUCT") & (t.normalization == "ORIG") & (t.window == row.panel)]
            elif row.strategy == "T5_EITHER_VOL_HALF":
                expected = t[(t.hypothesis == "T5") & (t.arm == "EITHER_VOL_HALF") & (t.normalization == "ROLL252") & (t.window == row.panel)]
            elif row.strategy == "V1_UL040_US080":
                expected = v[(v.normalization == "ROLL252") & (v.window == row.panel)]
            else:
                name = "B__SPARE" if row.strategy == "SPARE_B" else "ORIGINAL__SPARE"
                expected = b[(b.strategy == name) & (b.panel == row.panel)]
            self.assertEqual(len(expected), 1, (row.panel, row.strategy))
            for field in ("net", "ann", "sharpe", "mdd", "exposure", "fee"):
                np.testing.assert_allclose(getattr(row, field), expected.iloc[0][field], rtol=0, atol=1e-8, err_msg=f"{row.panel} {row.strategy} {field}")


if __name__ == "__main__":
    unittest.main()
