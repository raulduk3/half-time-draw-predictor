import unittest

import numpy as np
import pandas as pd

from src import scoreless as s


class ScorelessTests(unittest.TestCase):
    def test_scoreless_target(self):
        games = pd.DataFrame({"HTHG": [0, 1, 0, 2], "HTAG": [0, 1, 1, 0], "FTHG": 3})
        np.testing.assert_array_equal(s.target(games), [1, 0, 0, 0])
        for bad in (np.nan, -1, .5, np.inf):
            with self.assertRaises(ValueError):
                s.target(games.assign(HTAG=bad))

    def test_first_half_chances(self):
        shots = pd.DataFrame({"game_id": [1, 1, 1, 1, 2], "Minute": [0, 29, 30, 46, 60],
                              "h_a": list("haaha"), "Shot xG": [.2, .3, .5, .6, .9]})
        early = s.early_chances(shots).set_index("game_id")
        np.testing.assert_allclose(early.loc[1], [1, .2, 1, .3])
        np.testing.assert_allclose(early.loc[2], [0, 0, 0, 0])

        def shot(period, minute, result):
            return {"period": period, "minute": minute, "type": {"name": "Shot"},
                    "team": {"id": 7}, "shot": {"statsbomb_xg": .25, "outcome": {"name": result}}}

        events = [shot(1, 46, "Saved"), shot(2, 46, "Goal")]
        self.assertEqual(s.level_chances(events, [7, 8])["home_xg"], .25)
        events = [shot(1, 3, "Goal"), shot(1, 4, "Saved")]
        self.assertEqual(s.level_chances(events, [7, 8])["home_shots"], 1)
