import unittest

import pandas as pd

from src import holdout as h


class HoldoutTests(unittest.TestCase):
    def test_unique_pre_kickoff_pairs(self):
        frame = pd.DataFrame({"League": "League", "Match": ["A vs B", "A vs B", "C vs D",
                                                            "E vs F", "G vs H", "I vs J"],
                              "Start Time": "2026-04-20 01:30:00", "source": "league.csv",
                              "source_row": range(6), **{c: 4. for c in h.FT + h.HT}})
        frame.loc[2, h.FT[1]] = float("inf")
        frame.loc[3, h.HT[1]] = 1.
        frame.loc[4, h.HT[0]] = None
        frame.loc[5, h.FT[0]] = 2.
        rows = h.opening_prices(frame)
        self.assertEqual(rows.source_row.tolist(), [5])
        self.assertAlmostEqual(rows.early.item(), .25)
        self.assertEqual(rows.commence_time.item(), pd.Timestamp("2026-04-19 17:30Z"))
