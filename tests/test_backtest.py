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
