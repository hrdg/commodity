import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as bt


class ReplayTests(unittest.TestCase):
    def test_parent_all_rows(self):
        result = bt.backtest(bt.load_panel())
        reference = pd.read_csv(Path(__file__).parent / "data" / "parent_reference.csv",
                                parse_dates=["date"]).set_index("date")
        self.assertTrue(result.index.equals(reference.index))
        self.assertEqual(list(result.columns), list(reference.columns))
        np.testing.assert_allclose(result, reference, rtol=0, atol=1e-14)

    def test_parent_metrics(self):
        result = bt.backtest(bt.load_panel())
        expected = pd.read_csv(Path(__file__).parent / "data" / "parent_metrics.csv")
        for _, row in expected.iterrows():
            candidate = row["candidate"]
            start, end = bt.WINDOWS[row["window"]]
            actual = bt.metrics(result.loc[start:end, f"{candidate}_pnl_3bp_d1"],
                                result[f"{candidate}_held_d1"])
            for name in ("start", "end", "n"):
                self.assertEqual(actual[name], row[name])
            for name in ("total_return", "cagr", "vol", "sharpe", "mdd",
                         "exposure", "turnover"):
                np.testing.assert_allclose(actual[name], row[name], rtol=0, atol=1e-12)

    def test_hand_calculation_and_causality(self):
        panel = pd.DataFrame({
            "ret": [0, .02, -.01], "A": [1., 0., 1.], "P": [1., 1., 1.],
            "B": [0., 1., 0.], "B_weak": [1., 0., 1.],
            "C_valid": [1., 1., 1.], "C_neg": [1., 0., 1.]},
            index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]))
        out = bt.backtest(panel)
        np.testing.assert_allclose(out.asymmetric_target, [.5, .5, .5])
        np.testing.assert_allclose(out.asymmetric_held_d1, [0, .5, .5])
        np.testing.assert_allclose(out.asymmetric_pnl_3bp_d1, [0, .00985, -.005])
        np.testing.assert_allclose(out.baseline_pnl_3bp_d1, [0, .0197, -.0003])
        pd.testing.assert_frame_equal(bt.backtest(panel.iloc[:2]), out.iloc[:2])

    def test_invalid_inputs_rejected(self):
        raw = pd.read_csv(bt.DATA)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.csv"
            for column, value in [("ret", np.nan), ("B_weak", "unknown"),
                                  ("C_valid", False)]:
                broken = raw.iloc[:2].copy()
                if column == "B_weak":
                    broken[column] = broken[column].astype(object)
                broken.loc[0, column] = value
                broken.to_csv(path, index=False)
                with self.subTest(column=column), self.assertRaises(ValueError):
                    bt.load_panel(path)
            raw.iloc[[1, 0]].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                bt.load_panel(path)


if __name__ == "__main__":
    unittest.main()
