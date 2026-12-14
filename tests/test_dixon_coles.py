import unittest
import warnings

import numpy as np
import pandas as pd

from src.dixon_coles import DixonColes


class DixonColesTests(unittest.TestCase):
    def test_fit_converges_on_premier_league(self):
        matches = pd.read_parquet(
            "data/processed/mega_dataset_v2.parquet",
            filters=[("league", "==", "E0")],
            columns=["HomeTeam", "AwayTeam", "Date", "HTHG", "HTAG"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            model = DixonColes(xi=0.001).fit(matches)
        self.assertAlmostEqual(model.get_team_strengths()["attack"].sum(), 0.0)
        probability = model.predict_draw_proba("Everton", "Man United")
        self.assertTrue(0 < probability < 1)

    def test_gradient_matches_finite_differences(self):
        model = DixonColes()
        model.n_teams_ = 3
        x = np.array([0.2, -0.3, 0.1, -0.1, 0.2, -0.4, 0.1, -0.08])
        home = np.array([0, 0, 1, 1, 2, 1])
        away = np.array([0, 1, 0, 1, 0, 3])
        home_idx = np.array([0, 0, 1, 1, 2, 2])
        away_idx = np.array([1, 2, 0, 2, 0, 1])
        weights = np.arange(1, 7) / 21

        def objective(params):
            return model._loss_and_gradient(params, home, away, home_idx, away_idx, weights)

        for rho, expected_loss in [(-0.08, 3.2203130918), (0.0, 3.2136946555), (0.95, 4.6956085090)]:
            x[-1] = rho
            loss, gradient = objective(x)
            self.assertAlmostEqual(loss, expected_loss, places=9)
            step = 1e-6
            numerical = [
                (objective(x + dx)[0] - objective(x - dx)[0]) / (2 * step)
                for dx in np.eye(len(x)) * step
            ]
            np.testing.assert_allclose(gradient, numerical, atol=1e-8)
