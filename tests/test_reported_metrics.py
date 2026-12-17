import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src import v4_steps as steps
from src.predict_v4 import V4Predictor


class ReportedMetrics(unittest.TestCase):
    def test_market_probabilities_sum_to_one(self):
        odds = pd.DataFrame([[2., 3., 4.], [9., 2., 5.]], columns=["B365H", "B365D", "B365A"])
        components = []
        for col in odds:
            rotated = odds.rename(columns={col: "B365D", "B365D": col})
            components.append(steps.normalized_draw_prob(rotated))
        np.testing.assert_allclose(np.sum(components, axis=0), 1, atol=1e-14, rtol=0)

    def test_reported_market_uses_normalized_full_time_odds(self):
        odds = pd.DataFrame({"B365H": [2., 4.], "B365D": [4., 2.], "B365A": [4., 4.],
                             "ht_draw_odds": [2., 4.]})
        probabilities, valid, auc, brier = steps.market_scores(odds, np.array([0., 1.]))
        np.testing.assert_array_equal(probabilities, [.25, .50])
        self.assertTrue(valid.all())
        self.assertEqual(auc, 1.)
        self.assertEqual(brier, (.25**2 + .50**2) / 2)

    def test_constant_brier_uses_scored_sample_labels(self):
        train = np.array([1, 0, 0, 0])
        test = np.array([1, 1, 1, 0])
        constant = steps.constant_forecast(train, test)
        np.testing.assert_array_equal(constant, [.25] * 4)
        self.assertEqual(steps.scores(test, constant)[1], (3 * .75**2 + .25**2) / 4)
        self.assertEqual(steps.scores(train, constant)[1], .25 * .75)

    def test_auc_matches_hand_count_with_ties(self):
        # The first positive beats both negatives. The other ties one and loses to one.
        auc, _ = steps.scores([1, 0, 1, 0], [.9, .6, .3, .3])
        self.assertEqual(auc, (2 + .5) / 4)

    def test_brier_matches_hand_calculation(self):
        _, brier = steps.scores([1, 0, 1, 0], [.9, .6, .3, .3])
        self.assertAlmostEqual(brier, (.01 + .36 + .49 + .09) / 4)

    def test_scores_use_aligned_test_labels_and_probabilities(self):
        from tests.test_split_and_fit import script_calls

        self.assertEqual(script_calls("steps.scores"), [("y_test", "pa_te_cal"), ("y_test", "pb_b_te_cal")])
        self.assertEqual(script_calls("steps.market_scores"), [("test_df", "y_test")])
        odds = pd.DataFrame({"B365H": [2., 2., 4.], "B365D": [4., np.nan, 2.], "B365A": 4.})
        y = np.array([0, 0, 1])
        _, valid, auc, brier = steps.market_scores(odds, y)
        np.testing.assert_array_equal(valid, [True, False, True])
        self.assertEqual((auc, brier), (1., .15625))
        _, calibrated = steps.calibrate([.1, .2, .3, .4], [0, 1, 0, 1], [.1, .2, .4])
        np.testing.assert_allclose(calibrated, [.01, .5, .99])
        self.assertAlmostEqual(steps.scores(y, calibrated)[1], (.0001 + .25 + .0001) / 3)

    def test_inverted_edge_uses_unrounded_calibrated_probabilities(self):
        predictor = V4Predictor()
        predictor.history = Mock(teams={}, league_features=Mock(return_value={}))
        predictor.feat_a = ["log_draw_odds"]
        predictor.feat_b = ["dc_draw_prob"]
        predictor.scaler_a = Mock(transform=lambda values: values)
        predictor.lr_a = Mock()
        predictor.lr_a.predict_proba.return_value = np.array([[.9, .1]])
        predictor.best_b = "LightGBM"
        predictor.lgb_b = Mock()
        predictor.lgb_b.predict.return_value = [.8]
        predictor.iso_a, predictor.iso_b = Mock(), Mock()
        predictor.iso_a.predict.return_value = [.53456]
        predictor.iso_b.predict.return_value = [.42124]
        result = predictor.predict("Home", "Away", 2., 3., 4., match_date="2020-01-02")
        predictor.iso_a.predict.assert_called_once_with([.1])
        predictor.iso_b.predict.assert_called_once_with([.8])
        self.assertEqual(result["model_a_prob"], .5346)
        self.assertEqual(result["model_b_prob"], .4212)
        self.assertAlmostEqual(steps.edge(.53456, .42124), .11332)
        self.assertEqual(result["inverted_edge"], .1133)
        self.assertEqual(result["edge_pct"], 11.33)
