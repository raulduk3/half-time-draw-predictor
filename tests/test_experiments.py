import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import experiments as exp


class SelectionTests(unittest.TestCase):
    def test_settings_and_primary_model_use_validation_only(self):
        labels = np.array([1, 0, 1, 0])
        trials = {"A": [(1, [.5] * 4), (2, [.75, .25, .75, .25])],
                  "B": [(3, [.75, .25, .75, .25])],
                  "C": [(1, [0, 1, 0, 1])], "D": [(1, [.4] * 4)]}
        selected, primary = exp.choose(labels, trials)
        self.assertEqual(primary, "A")
        self.assertEqual(selected["A"]["setting"], 2)
        self.assertEqual(selected["A"]["brier"], .0625)
        self.assertEqual(selected["C"]["brier"], 1.)
        # Change outcomes after the validation cutoff. The selected rows stay fixed.
        rows = pd.DataFrame({"Date": pd.to_datetime(["2022-04-29"] * 4 + ["2022-04-30"]),
                             "y_ht_draw": [*labels, 0]})
        for outcome in [0, 1]:
            rows.loc[4, "y_ht_draw"] = outcome
            before = exp.before_test(rows, pd.Timestamp("2022-04-30"))
            self.assertEqual(exp.choose(before.y_ht_draw.to_numpy(), trials), (selected, primary))
