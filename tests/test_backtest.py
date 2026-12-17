import unittest

import numpy as np
import pandas as pd

from src import backtest as bt


class BacktestTests(unittest.TestCase):
    def test_flat_stake_rule_uses_only_available_information(self):
        # No outcomes are passed to the decision rule.
        np.testing.assert_array_equal(bt.stakes([.5, .50001, .25, .6], [2, 2, 4, 1.5]), [0, 1, 0, 0])
        for odds in (1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                bt.stakes([.5], [odds])
        with self.assertRaises(ValueError):
            bt.stakes([.2, .8], [2.])

    def test_half_time_settlement_matches_hand_examples(self):
        rows = pd.DataFrame({"event_id": list("abcd"), "commence_time": ["2024-01-01"] * 4,
                             "HTHG": [0, 1, 1, np.nan], "HTAG": [0, 0, 1, 0],
                             "FTHG": [1, 1, 3, 1], "FTAG": [0, 1, 2, 1],
                             "ht_draw_pinnacle": [2.5, 3, 2, 2], "forecast": [.5, .6, .4, .8]})
        settled = bt.settle(rows, "forecast")
        self.assertEqual(settled.event_id.tolist(), list("abc"))
        self.assertEqual(settled.stake.tolist(), [1, 1, 0])
        np.testing.assert_allclose(settled.net, [1.5, -1., 0.])
        np.testing.assert_allclose(settled.stress, [1.47, -1., 0.])
        with self.assertRaises(ValueError):
            bt.settle(pd.concat([rows, rows]), "forecast")

    def test_returns_and_drawdown_match_hand_ledger(self):
        ledger = pd.DataFrame({"commence_time": ["2023-01-01", "2023-01-02", "2023-01-02",
                                                "2023-01-03", "2023-01-04"],
                               "stake": [1, 1, 1, 1, 0], "net": [1.5, -1., -1., 1., 0.],
                               "stress": [1.47, -1., -1., .98, 0.]})
        sample = bt.daily(ledger)
        totals = bt.totals(sample, np.array([[0, 1, 2, 3], [3, 3, 3, 3]]))
        self.assertEqual(totals["stake"].tolist(), [4, 0])
        self.assertEqual(totals["net"].tolist(), [.5, 0.])
        self.assertAlmostEqual(totals["return"][0], .125)
        self.assertAlmostEqual(totals["stress"][0], .45)
        self.assertEqual(totals["drawdown"].tolist(), [2., 0.])
        self.assertTrue(np.isnan(totals["return"][1]))

    def test_paired_date_bootstrap_preserves_bet_groups(self):
        market = pd.DataFrame({"event_id": ["a", "b", "c"],
                               "commence_time": ["2023-01-01", "2023-01-01", "2023-01-02"],
                               "stake": [1, 1, 0], "net": [1., -1., 0.], "stress": [.98, -1., 0.]})
        model = market.assign(net=[2., -1., 0.], stress=[1.96, -1., 0.])
        # Sample the first day twice, then the last day twice.
        results = bt.paired({"Market": market, "D": model}, np.array([[0, 0], [1, 1]]))
        self.assertEqual(results["D"]["stake"].value, 2)
        self.assertAlmostEqual(results["D"]["net_delta"].value, 1.)
        self.assertAlmostEqual(results["D"]["net_delta"].low, .05)
        self.assertAlmostEqual(results["D"]["net_delta"].high, 1.95)
        self.assertAlmostEqual(results["D"]["return_delta"].value, .5)
        self.assertEqual(results["D"]["return_delta"].valid, 1)
        with self.assertRaises(ValueError):
            bt.paired({"Market": market, "D": model.iloc[:-1]}, np.array([[0, 1]]))
