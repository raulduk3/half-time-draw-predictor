import ast
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src import v4_steps as steps


def script_calls(function):
    """Read call arguments without importing or executing the training script."""
    tree = ast.parse(Path("src/train_v4.py").read_text())
    return [tuple(ast.unparse(arg) for arg in call.args)
            for call in ast.walk(tree) if isinstance(call, ast.Call)
            and ast.unparse(call.func) == function]


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.rows = pd.DataFrame({
            "Date": pd.date_range("2024-01-01", periods=10).repeat(4),
            "log_draw_odds": np.arange(40, dtype=float),
            "home_gf_r5": np.arange(40, dtype=float) + 10,
            "y_ht_draw": [0, 1] * 20,
        })
        self.rows.loc[28, "Date"] = self.rows.loc[27, "Date"]
        self.train, self.val, self.test = steps.split_rows(self.rows)

    # Both sides contain 2024-01-07.
    @unittest.expectedFailure
    def test_validation_starts_after_training_ends(self):
        self.assertLess(self.train.Date.max(), self.val.Date.min())

    # Both sides contain 2024-01-09.
    @unittest.expectedFailure
    def test_test_period_starts_after_validation_ends(self):
        self.assertLess(self.val.Date.max(), self.test.Date.min())

    # Changing only test rows added home_gf_r5 to Model B.
    @unittest.expectedFailure
    def test_feature_selection_excludes_test_rows(self):
        def selected(frame):
            train, _, _ = steps.split_rows(frame)
            return (steps.select_market_features(train, steps.MODEL_A_FEATURES),
                    steps.select_model_b_features(frame))

        self.rows.loc[20:, "home_gf_r5"] = np.nan
        changed = self.rows.copy()
        changed.loc[self.test.index, "home_gf_r5"] = 9.
        changed.loc[self.test.index, "log_ps_draw"] = 9.
        self.assertEqual(selected(self.rows), selected(changed))

    # Model B admitted api_draw_mean, api_draw_sharp and n_bookmakers.
    @unittest.expectedFailure
    def test_model_b_excludes_market_and_outcome_columns(self):
        frame = self.rows.assign(HTHG=1, HTAG=1, FTHG=2, FTAG=3, HS=2, PSH=3.,
                                 B365D=2., AvgD=4., PSCD=3., odds_spread_draw=.3,
                                 api_draw_mean=3., api_draw_sharp=3., n_bookmakers=4)
        self.assertEqual(steps.select_model_b_features(frame), ["home_gf_r5"])

    def test_medians_use_training_rows_only(self):
        self.assertEqual(script_calls("steps.training_medians"),
                         [("train_df", "MODEL_A_FEATURES", "model_b_features")])
        for extreme in (-1e6, 1e6):
            frame = self.rows.copy()
            frame.loc[28:, ["home_gf_r5", "log_draw_odds"]] = extreme
            frame.loc[0, ["home_gf_r5", "log_draw_odds"]] = np.nan
            train, _, _ = steps.split_rows(frame)
            a, b = steps.training_medians(train, ["log_draw_odds"], ["home_gf_r5", "away_xg_r5"])
            self.assertEqual(a, {"log_draw_odds": 14.})
            self.assertEqual(b, {"home_gf_r5": 24., "away_xg_r5": 0.})
            np.testing.assert_array_equal(steps.build_X(train.iloc[:1], list(b), b), [[24., 0.]])

    def test_scaler_uses_training_rows_only(self):
        self.assertEqual(script_calls("steps.scale_market"), [("Xa_tr", "Xa_va", "Xa_te")])
        for extreme in (-1e6, 1e6):
            scaler, train, val, test = steps.scale_market([[1.], [5.]], [[extreme]], [[-extreme]])
            np.testing.assert_array_equal(scaler.mean_, [3.])
            np.testing.assert_array_equal(scaler.scale_, [2.])
            np.testing.assert_array_equal(train, [[-1.], [1.]])
            self.assertEqual(val.item(), (extreme - 3) / 2)
            self.assertEqual(test.item(), (-extreme - 3) / 2)


class FitTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.train, self.val, self.test = np.split(np.arange(20, dtype=float)[:, None], [14, 17])
        self.y = np.arange(14) % 2
        self.v = np.array([0, 1, 0])
        self.t = 1 - self.v

    def boosters(self):
        self.assertEqual(script_calls("steps.fit_xgboost"),
                         [("Xb_tr", "Xb_va", "Xb_te", "y_train", "y_val", "y_test", "model_b_features")])
        self.assertEqual(script_calls("steps.fit_lightgbm"),
                         [("Xb_tr", "Xb_va", "Xb_te", "y_train", "y_val", "model_b_features")])
        # Inspect the numerical libraries' inputs. Drive the real Optuna objective once.
        trial = steps.optuna.trial.FixedTrial(dict(
            max_depth=4, eta=.1, subsample=.8, colsample_bytree=.8,
            min_child_weight=40, gamma=1., alpha=1., **{"lambda": 2.}))
        study = Mock(best_params={}, best_value=.75)
        def optimize(objective, **kwargs):
            self.assertEqual(objective(trial), .5)  # Validation middle row is the only positive.
        study.optimize.side_effect = optimize
        with patch.object(steps.optuna, "create_study", return_value=study), \
             patch.object(steps.xgb, "train") as xgb, patch.object(steps.lgb, "train") as lgb:
            xgb.return_value.predict.side_effect = lambda matrix: matrix.get_data().toarray()[:, 0] / 20
            lgb.return_value.predict.side_effect = lambda values: values[:, 0] / 20
            args = (self.train, self.val, self.test, self.y, self.v)
            steps.fit_xgboost(*args, self.t, ["id"])
            steps.fit_lightgbm(*args, ["id"])
        self.assertEqual(xgb.call_count, 2)
        self.assertEqual(lgb.call_count, 1)
        return xgb.call_args_list, lgb.call_args

    def test_estimator_fits_exclude_held_out_rows(self):
        self.assertEqual(script_calls("steps.fit_market"), [("Xa_tr_s", "y_train")])
        with patch.object(steps.LogisticRegression, "fit", autospec=True) as fit:
            steps.fit_market(self.train, self.y)
            fit.assert_called_once()
            np.testing.assert_array_equal(fit.call_args.args[1], self.train)
            np.testing.assert_array_equal(fit.call_args.args[2], self.y)
        xgb, lgb = self.boosters()
        for call in xgb:
            np.testing.assert_array_equal(call.args[1].get_data().toarray(), self.train)
            np.testing.assert_array_equal(call.args[1].get_label(), self.y)
        np.testing.assert_array_equal(lgb.args[1].data, self.train)
        np.testing.assert_array_equal(lgb.args[1].label, self.y)

    def test_team_model_tuning_stays_inside_training(self):
        for name in ["steps.tune_elo", "steps.tune_decay"]:
            self.assertEqual(script_calls(name), [("train_df",)])
        self.assertEqual(script_calls("steps.fit_team_features"), [("train_df", "best_k", "best_xi")])
        frame = pd.DataFrame({"Date": pd.date_range("2020-01-01", periods=100),
                              "HomeTeam": "A", "AwayTeam": "B", "HTHG": np.arange(100) % 2, "HTAG": 0})
        train, _, _ = steps.split_rows(frame)
        with patch.object(steps, "tune_k_factor", wraps=steps.tune_k_factor) as tune:
            with patch.object(steps.EloRatingSystem, "fit", autospec=True,
                              side_effect=steps.EloRatingSystem.fit) as fit_elo:
                steps.tune_elo(train)
            self.assertEqual(fit_elo.call_count, 7)
            for call in fit_elo.call_args_list:
                pd.testing.assert_frame_equal(call.args[1][train.columns], train.iloc[:49])
            pd.testing.assert_frame_equal(tune.call_args.args[0], frame.iloc[:70])
        with patch.object(steps, "DixonColesEnsemble") as model:
            model.return_value.predict_draw.side_effect = lambda rows: np.full(len(rows), .4)
            steps.tune_decay(train)
            fits = model.return_value.fit.call_args_list
            predictions = model.return_value.predict_draw.call_args_list
            self.assertEqual(len(fits), 5)
            self.assertEqual(len(predictions), len(fits))
            for fit, predict in zip(fits, predictions):
                pd.testing.assert_frame_equal(fit.args[0], train.iloc[:49])
                pd.testing.assert_frame_equal(predict.args[0], train.iloc[49:])

    def test_model_b_selection_excludes_test_rows(self):
        xgb, lgb = self.boosters()
        for call in xgb:
            [(validation, _)] = call.kwargs["evals"]
            np.testing.assert_array_equal(validation.get_data().toarray(), self.val)
            np.testing.assert_array_equal(validation.get_label(), self.v)
        [validation] = lgb.kwargs["valid_sets"]
        np.testing.assert_array_equal(validation.data, self.val)
        np.testing.assert_array_equal(validation.label, self.v)
        self.assertEqual(script_calls("steps.select_model_b")[0][:2], ("b_lgb_va_auc", "b_xgb_va_auc"))
        for test in [self.t, self.v]:
            winner, selected, _ = steps.select_model_b(.6, .7, self.t, self.v, test, 1 - test)
            self.assertEqual(winner, "XGBoost")
            np.testing.assert_array_equal(selected, self.v)

    def test_calibrators_use_validation_only(self):
        self.assertEqual(script_calls("steps.calibrate"),
                         [("pa_va", "y_val", "pa_te"), ("pb_b_va", "y_val", "pb_b_te")])
        for test in [self.test, -self.test]:
            model, _ = steps.calibrate(self.val[:, 0], self.v, test[:, 0])
            np.testing.assert_array_equal(model.X_thresholds_, [14, 15, 16])
            np.testing.assert_array_equal(model.y_thresholds_, [0, .5, .5])

    # All three validation IDs (14, 15, 16) entered both operations.
    @unittest.expectedFailure
    def test_selection_and_calibration_rows_are_disjoint(self):
        xgb, _ = self.boosters()
        selection_ids = xgb[0].kwargs["evals"][0][0].get_data().toarray()[:, 0]
        self.assertEqual(script_calls("steps.calibrate")[1][:2], ("pb_b_va", "y_val"))
        _, validation, test = steps.select_model_b(.6, .7, self.val, self.val, self.test, self.test)
        with patch.object(steps, "IsotonicRegression") as isotonic:
            isotonic.return_value.predict.return_value = np.full(len(test), .5)
            steps.calibrate(validation[:, 0], self.v, test[:, 0])
            calibration_ids = isotonic.return_value.fit.call_args.args[0]
        self.assertEqual(set(selection_ids).intersection(calibration_ids), set())
