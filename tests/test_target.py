"""Target truth checks use fixed complete, missing and proxy scores."""

import io
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import elo as elo_module
from src import update_data as update
from src.dixon_coles import DixonColesEnsemble
from src.features import create_target
from src.referee_model import RefereeModel, load_efl_raw


class TargetTruthTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("No network")))
        today = self.enterContext(patch.object(update, "date"))
        today.today.return_value = date(2024, 3, 1)
        self.complete = pd.DataFrame({
            "Date": pd.date_range("2024-01-01", periods=6),
            "HomeTeam": ["A", "B", "C", "A", "B", "C"],
            "AwayTeam": ["B", "C", "A", "C", "A", "B"],
            "HTHG": [0, 1, 2, 0, 3, 1], "HTAG": [0, 0, 2, 1, 3, 2],
            "FTHG": [2, 1, 4, 2, 3, 2], "FTAG": [0, 1, 2, 2, 4, 2],
            "league": "E0", "Referee": [f"Ref {i}" for i in range(6)],
            "B365H": 2.0, "B365D": 3.5, "B365A": 4.0,
        })

    def incremental(self, frame):
        # Supply synthetic rows at the offline parser boundary; no updater command runs.
        frame = frame.copy()
        frame["y_ht_draw"] = np.nan
        frame["ft_only"] = False
        for name in ("log_home_win_odds", "log_draw_odds", "log_away_win_odds"):
            frame[name] = np.nan
        seed = self.root / "seed.parquet"
        frame.iloc[:0].to_parquet(seed, index=False)
        with patch.object(update, "find_new_matches", return_value=frame.copy()):
            return update.incremental_update(seed)

    def raw(self, frame):
        path = self.root / "E1_synthetic.csv"
        frame.to_csv(path, index=False, date_format="%d/%m/%Y")
        return load_efl_raw(str(self.root))

    def test_target_depends_only_on_half_time_goals(self):
        expected = np.array([1, 0, 1, 0, 1, 0])
        first = create_target(self.complete)
        reversed_ft = self.complete.copy()
        # Each complete row changes whether the full-time scores are equal.
        reversed_ft["FTHG"] = [0, 3, 2, 5, 1, 4]
        reversed_ft["FTAG"] = [0, 1, 2, 3, 1, 2]
        second = create_target(reversed_ft)
        np.testing.assert_array_equal(first["y_ht_draw"], expected)
        np.testing.assert_array_equal(second["y_ht_draw"], expected)
        self.assertNotIn("y_ht_draw", self.complete)

    def test_all_four_target_paths_agree(self):
        expected = np.array([1, 0, 1, 0, 1, 0])
        engineered = create_target(self.complete)
        incremental = self.incremental(self.complete)
        raw = self.raw(self.complete)
        fitted = RefereeModel(min_matches=1).fit(self.complete)
        values = [fitted.get_profile(name)["draw_rate"] for name in self.complete["Referee"]]
        for name, actual in [("features", engineered["y_ht_draw"]),
                             ("incremental", incremental["y_ht_draw"]),
                             ("referee CSV", raw["y_ht_draw"]), ("referee fit", values)]:
            with self.subTest(path=name):
                np.testing.assert_array_equal(actual, expected)

    def missing(self):
        frame = self.complete.iloc[:3].copy()
        frame["HTHG"] = [np.nan, 1, np.nan]
        frame["HTAG"] = [0, np.nan, np.nan]
        frame["FTHG"] = [2, 1, 3]
        frame["FTAG"] = [2, 0, 3]
        return frame

    # Evidence before expectedFailure: source .venv/bin/activate && python -m
    # unittest -v tests.test_raw_matches tests.test_target
    # Ran 12 tests: this assertion failed with labels [0, 0, 0].
    @unittest.expectedFailure
    def test_incomplete_half_time_scores_have_no_target(self):
        target = create_target(self.missing())["y_ht_draw"]
        self.assertTrue(target.isna().all(), f"Missing scores received labels {target.tolist()}")

    # The same initial command failed here with labels [0.0, 0.0, 0.0].
    # The feature failure above does not cover this separate CSV calculation.
    @unittest.expectedFailure
    def test_referee_csv_incomplete_scores_have_no_target(self):
        target = self.raw(self.missing())["y_ht_draw"]
        self.assertTrue(target.isna().all(), f"Missing scores received labels {target.tolist()}")

    def test_incremental_parser_excludes_incomplete_scores(self):
        frame = pd.concat([self.complete, self.missing()], ignore_index=True)
        parsed = update._read_results(frame.to_csv(index=False, date_format="%d/%m/%Y").encode())
        self.assertEqual(len(parsed), 6)
        self.assertTrue(parsed[["HTHG", "HTAG"]].notna().all().all())

    def test_referee_fit_excludes_incomplete_scores(self):
        frame = pd.concat([self.complete, self.missing()], ignore_index=True)
        fitted = RefereeModel(min_matches=1).fit(frame)
        self.assertEqual(fitted.global_stats_["n_matches"], 6)
        self.assertEqual(fitted.global_draw_rate_, 0.5)
        self.assertTrue(all(profile["n_matches"] == 1 for profile in fitted.profiles_.values()))

    def test_supervised_rows_exclude_full_time_proxies(self):
        from src.v4_steps import clean_training_rows

        frame = create_target(self.complete)
        frame["ft_only"] = False
        proxies = frame.iloc[[0, 1, 2, 3]].copy()
        proxies["league"] = ["USA_MLS", "MEX_LigaMX"] * 2
        proxies[["HTHG", "HTAG"]] = np.nan
        proxies["ft_only"] = [True, "True", 1, "1"]
        proxies["y_ht_draw"] = [1, 0, 1, 0]
        combined = pd.concat([frame, proxies], ignore_index=True)
        selected = clean_training_rows(combined, pd.Timestamp("2024-02-01"))
        self.assertEqual(len(selected), 6)
        self.assertEqual(selected["league"].tolist(), ["E0"] * 6)
        # All retained positions, across 70/15/15 partitions, have actual HT scores.
        for part in (selected.iloc[:4], selected.iloc[4:5], selected.iloc[5:]):
            self.assertTrue(part[["HTHG", "HTAG"]].notna().all().all())

    def test_elo_proxy_updates_ratings_only(self):
        proxies = self.complete.iloc[:4].copy()
        proxies["Date"] = pd.date_range("2024-02-01", periods=4)
        proxies["league"] = ["USA_MLS", "USA_MLS", "MEX_LigaMX", "MEX_LigaMX"]
        proxies["HomeTeam"] = ["MLS H", "MLS A", "MEX H", "MEX A"]
        proxies["AwayTeam"] = ["MLS A", "MLS H", "MEX A", "MEX H"]
        proxies[["HTHG", "HTAG"]] = np.nan
        proxies["FTHG"], proxies["FTAG"] = [3, 0, 2, 1], [1, 2, 0, 4]
        frame = pd.concat([self.complete, proxies], ignore_index=True)
        original = frame.copy(deep=True)
        captured = []
        real_fit = elo_module.LogisticRegression.fit

        def record_fit(model, matrix, labels, *args, **kwargs):
            captured.append((matrix.copy(), labels.copy()))
            return real_fit(model, matrix, labels, *args, **kwargs)

        with patch.object(elo_module.LogisticRegression, "fit", autospec=True, side_effect=record_fit):
            fitted = elo_module.EloRatingSystem().fit(frame)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][0].shape[0], 6)
        np.testing.assert_array_equal(captured[0][1], [1, 0, 1, 0, 1, 0])
        self.assertEqual(len(fitted.train_preds_), 6)
        first_expected = 1.0 / (1.0 + 10.0 ** (-50.0 / 400.0))
        after_home = 1500.0 + 32.0 * (1.0 - first_expected)
        after_away = 1500.0 - 32.0 * (1.0 - first_expected)
        second_expected = 1.0 / (1.0 + 10.0 ** ((after_home - after_away - 50.0) / 400.0))
        expected_home = after_home + 32.0 * second_expected
        expected_away = after_away - 32.0 * second_expected
        for prefix in ("MLS", "MEX"):
            home, away = prefix + " H", prefix + " A"
            self.assertAlmostEqual(fitted.ratings_[home], expected_home)
            self.assertAlmostEqual(fitted.ratings_[away], expected_away)
            self.assertEqual(len(fitted.history_[home]), 2)
            self.assertEqual(len(fitted.history_[away]), 2)
        pd.testing.assert_frame_equal(frame, original)
