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

    def test_prior_form_only(self):
        games = pd.DataFrame({"Date": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-03",
                                                     "2024-01-04", "2024-01-05"]),
                              "league": "E0", "HomeTeam": list("AACBA"), "AwayTeam": list("BCADB"),
                              "home_xg": [.2, .8, .4, .1, .7], "away_xg": [.4, .3, .5, .2, .1]})
        original = s.prior_form(games, ["xg"])
        self.assertAlmostEqual(original.home_xg_for.iloc[1], (.2 + 4 * .3) / 5)
        self.assertAlmostEqual(original.away_xg_against.iloc[2], (.4 + 4 * .3) / 5)
        games.loc[1:, "home_xg"] = 5
        changed = s.prior_form(games.iloc[::-1], ["xg"])
        pd.testing.assert_frame_equal(original.iloc[:3].sort_values(s.KEY).reset_index(drop=True),
                                      changed.iloc[:3].sort_values(s.KEY).reset_index(drop=True))
        self.assertNotEqual(original.home_xg_for.iloc[-1], changed.home_xg_for.iloc[-1])

    def test_scoreless_prices(self):
        rows = pd.DataFrame({"Date": ["2024-04-01"], "league": "E0", "HomeTeam": "A",
                             "AwayTeam": "B", "Match_ID": "x", "Bookie_OU_HT_0_5": "book",
                             s.UNDER: 3., s.OVER: 1.4, "Odd_X_HT": 2.})
        self.assertAlmostEqual(s.direct_prices(rows)[0], 1.4 / 4.4)
        for other in (rows.assign(Match_ID="y"), rows.assign(HomeTeam="C")):
            with self.assertRaises(ValueError):
                s.direct_prices(pd.concat([rows, other]))
        for bad in (np.nan, np.inf, 1.):
            with self.assertRaises(ValueError):
                s.direct_prices(rows.assign(Over_HT_0_5=bad))
