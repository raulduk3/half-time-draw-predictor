import unittest

import pandas as pd

from src.predict_v4 import V4Predictor
from src.update_data import compute_features_for_new_rows


class PredictionTests(unittest.TestCase):
    def test_bundled_models_load_match_history(self):
        predictor = V4Predictor.load()
        self.assertIsNotNone(predictor.data_freshness())
        home = predictor._get_team_form("Everton", as_home=True)
        away = predictor._get_team_form("Man United", as_home=False)
        self.assertIn("home_gf_r5", home)
        self.assertIn("away_gf_r5", away)
        self.assertFalse(home.keys() & away.keys())

    def test_form_uses_prior_half_time_scores_in_both_venues(self):
        matches = pd.DataFrame({
            "Date": pd.to_datetime(["2026-01-01", "2026-01-04", "2026-01-07"]),
            "HomeTeam": ["A", "B", "A"], "AwayTeam": ["B", "A", "B"],
            "HTHG": [1, 0, 3], "HTAG": [0, 2, 2],
            "FTHG": [4, 3, 4], "FTAG": [2, 5, 3],
            "HS": [10, 8, 1], "AS": [9, 14, 1],
            "HST": [3, 1, 1], "AST": [2, 9, 1],
            "league": "E0", "home_gf_r5": None, "away_gf_r5": None,
            "home_hs_r5": None, "home_as_r5": None, "home_days_since_last": None,
        })
        result = compute_features_for_new_rows(matches.iloc[:1], matches.iloc[1:])
        last = result.iloc[-1]
        self.assertEqual(last.home_gf_r5, 1.5)
        self.assertEqual(last.away_gf_r5, 0)
        self.assertEqual(last.home_hs_r5, 12)
        self.assertEqual(last.home_as_r5, 12)
        self.assertEqual(last.home_days_since_last, 3)
        self.assertEqual(result.iloc[1].away_gf_r5, 1)

    def test_leeds_united_matches_leeds(self):
        from src.utils import resolve_team_name

        self.assertEqual(resolve_team_name("Leeds United", ["Leeds", "DC United"]), "Leeds")
        self.assertEqual(resolve_team_name("Man United", ["Man City", "Man United"]), "Man United")
