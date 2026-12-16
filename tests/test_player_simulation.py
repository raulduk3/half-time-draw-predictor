import unittest

import numpy as np
import pandas as pd

from src import player_simulation as sim


class PlayerTests(unittest.TestCase):
    def test_player_identity(self):
        starters = pd.DataFrame([
            [1, "home", 10, "D'Ángelo"], [1, "away", 20, "D'Ángelo"],
            [2, "home", 10, "D'Ángelo"], [2, "home", 30, "D Angelo"],
            [3, "home", 10, "D'Ángelo"], [4, "away", 10, "D'Ángelo"],
        ], columns=["game_id", "side", "player_id", "name"])
        shots = pd.DataFrame([
            [1, "home", 53], [1, "home", 53], [1, "away", 55],
            [2, "home", 53], [3, "home", 53], [3, "home", 56],
            [4, "home", 53], [5, "home", 53],
        ], columns=["game_id", "side", "shooter_id"])
        shots["name"] = "D&#039;Angelo"
        linked = sim.link_players(starters, shots)
        self.assertEqual(linked.player_id.tolist(), [10, 10, 20])
        self.assertEqual(linked.game_id.tolist(), [1, 1, 1])

    def test_prior_player_stats(self):
        dates = pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-02",
                                "2023-01-03", "2024-07-01", "2025-01-01"])
        starts = pd.DataFrame(dict(Date=dates, player_id=7, game_id=range(6), side="home"))
        # The second start had no shots. The fourth has no archive coverage.
        starts.loc[3, "game_id"] = np.nan
        linked = pd.DataFrame(dict(game_id=[0, 2, 4], player_id=7, xg=[.2, .4, .9]))
        chances = pd.DataFrame(dict(game_id=[0, 2, 4], side="away", xg=[.3, .2, .8]))
        prior = sim.prior_stats(starts, linked, chances)
        self.assertEqual(prior.starts.tolist(), [0, 1, 1, 3, 3, 3])
        self.assertEqual(prior.shots.tolist(), [0, 1, 1, 2, 2, 2])
        np.testing.assert_allclose(prior.xg, [0, .2, .2, .6, .6, .6])
        np.testing.assert_allclose(prior.against, [0, .3, .3, .5, .5, .5])
        linked.loc[1:, "xg"] = 0
        changed = sim.prior_stats(starts, linked, chances)
        pd.testing.assert_frame_equal(prior.iloc[:3], changed.iloc[:3])
        self.assertAlmostEqual(changed.iloc[-1].xg, .2)
