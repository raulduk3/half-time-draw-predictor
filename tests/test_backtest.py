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
