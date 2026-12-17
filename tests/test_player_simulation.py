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

    def test_half_draw_simulation(self):
        home = np.array([0., 0., 1., .6])
        away = np.array([0., np.log(2), 1., .3])
        exact = sim.draw_probability(home, away)
        # Sum P(H=k) * P(A=k) directly for the two nontrivial cases.
        from math import exp, factorial
        def series(h, a):
            return exp(-h-a) * sum((h*a)**k / factorial(k)**2 for k in range(20))
        np.testing.assert_allclose(exact, [1., .5, series(1, 1), series(.6, .3)], atol=1e-12, rtol=0)
        sample = sim.simulate(home, away, 100_000)
        np.testing.assert_array_equal(sample, sim.simulate(home, away, 100_000))
        np.testing.assert_allclose(sample, exact, atol=.006, rtol=0)
        with self.assertRaises(ValueError):
            sim.draw_probability([-1], [.2])

    def test_player_holdout(self):
        from src import player_study as study

        rows = []
        for i, year in enumerate([2021, 2021, 2022, 2022, 2023, 2023, 2024, 2025]):
            row = dict(Date=pd.Timestamp(year, 8, i+1), league="E0", HomeTeam="A",
                       AwayTeam="B", match=str(i), market=.36 + .03*i)
            row["market_logit"] = np.log(row["market"] / (1 - row["market"]))
            for side in ["home", "away"]:
                row.update({side+"_xg": .35+i/80, side+"_shots": 3+i/10,
                            side+"_against": .3+i/30, side+"_known": 10})
            rows.append(row)
        frame = pd.DataFrame(rows)
        scores = frame[study.KEY].assign(HTHG=[0, 1, 0, 1, 1, 1, 1, 1], HTAG=[0, 0, 1, 1, 0, 1, 1, 1])
        scores["result"] = scores.HTHG.eq(scores.HTAG).astype(int)
        dev = scores.iloc[:6]
        first, settings = study.forecasts(frame, dev)
        self.assertEqual(first.match.tolist(), ["6", "7"])
        self.assertTrue({"result", "HTHG", "HTAG"}.isdisjoint(first))
        self.assertTrue(0 <= settings["player_weight"] <= 1)
        frame.loc[7, ["market_logit", "home_xg"]] = [1., 1.]
        second, changed = study.forecasts(frame, dev)
        self.assertEqual(settings, changed)
        pd.testing.assert_series_equal(first.iloc[0], second.iloc[0])
        with self.assertRaises(ValueError):
            study.forecasts(frame, scores)
        with self.assertRaises(ValueError):
            study.forecasts(frame.assign(result=0), dev)
        with self.assertRaises(ValueError):
            study.forecasts(frame.assign(match="same"), dev)
