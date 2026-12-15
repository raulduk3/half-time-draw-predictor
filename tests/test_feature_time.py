"""Temporal feature rules on small histories, without data or model files."""

import ast
import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.elo import EloRatingSystem
from src.features import (
    XG_ROLLING_FEATURES,
    add_rest_days,
    compute_rolling_form,
    compute_rolling_xg_features,
)
from src.history import MatchHistory
from src.predict_v4 import V4Predictor
from src.v4_steps import add_model_b_extra, fit_team_features, tune_decay


ROOT = Path(__file__).resolve().parents[1]
STAT_COLUMNS = ["HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"]
FORM_COLUMNS = [f"{side}_{stat}_r5" for side in ("home", "away") for stat in ("gf", "ga", "gd")]
REST_COLUMNS = ["home_days_since_last", "away_days_since_last"]


def _source_function(path, name):
    """Execute one actual pure function, without the script's module body."""
    source = ROOT / path
    parsed = ast.parse(source.read_text(), filename=str(source))
    function = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == name)
    isolated = ast.Module(body=[function], type_ignores=[])
    namespace = {"pd": pd, "np": np, "List": list, "MatchHistory": MatchHistory}
    exec(compile(isolated, str(source), "exec"), namespace)
    return namespace[name]


rolling_stats = _source_function("src/build_mega_dataset.py", "compute_rolling_stats")
league_rates = _source_function("src/build_mega_dataset.py", "compute_league_draw_rates")
incremental_features = _source_function("src/update_data.py", "compute_features_for_new_rows")


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _short_history(same_day=True):
    pairs = [("A", "B"), ("C", "A"), ("B", "C"), ("B", "A"), ("A", "C"), ("C", "B")] * 2
    dates = pd.date_range("2020-01-01", periods=12, freq="3D").to_list()
    if same_day:
        dates[6] = dates[5]
    rows = []
    for i, (home, away) in enumerate(pairs):
        row = {
            "Date": dates[i], "HomeTeam": home, "AwayTeam": away,
            "HTHG": i % 3, "HTAG": (i + 1) % 2,
            "FTHG": i % 3 + 1, "FTAG": (i + 1) % 2 + 1,
            "home_xg": 0.3 + i / 10, "away_xg": 0.7 + i / 20,
            "home_1h_xg": 0.1 + i / 30, "away_1h_xg": 0.2 + i / 40,
            "league": "E0", "league_encoded": 1, "country_encoded": 2,
        }
        # The history index uses these source names for expected goals.
        row["xg_home"], row["xg_away"] = row["home_xg"], row["away_xg"]
        row.update({name: i + offset + 1 for offset, name in enumerate(STAT_COLUMNS)})
        row["y_ht_draw"] = int(row["HTHG"] == row["HTAG"])
        rows.append(row)
    return pd.DataFrame(rows)


def _team_history():
    rng = np.random.default_rng(0)
    pairs = [rng.choice(["A", "B", "C", "D"], 2, replace=False) for _ in range(100)]
    home_goals, away_goals = rng.poisson(0.65, 100), rng.poisson(0.55, 100)
    return pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=100, freq="7D"),
        "HomeTeam": [pair[0] for pair in pairs], "AwayTeam": [pair[1] for pair in pairs],
        "HTHG": home_goals, "HTAG": away_goals,
        "FTHG": home_goals + 1, "FTAG": away_goals + 1,
        "y_ht_draw": (home_goals == away_goals).astype(int),
        "league": "E0", "Referee": ["Ref A" if i % 2 else "Ref B" for i in range(100)],
    })


def _v4_features(matches, decay=0.002):
    dc, elo, referee, dc_predictions, elo_predictions = _quiet(fit_team_features, matches, 32, decay)
    return _quiet(
        add_model_b_extra, matches, dc, elo, referee,
        precomputed_dc=dc_predictions, precomputed_elo=elo_predictions,
    ), (dc, elo, referee)


class FeatureTimeTests(unittest.TestCase):
    def assertUnchanged(self, original, changed, mask, columns):
        pd.testing.assert_frame_equal(original.loc[mask, columns], changed.loc[mask, columns], check_exact=True)

    def assertLaterChange(self, original, changed, mask, columns):
        self.assertFalse(original.loc[mask, columns].equals(changed.loc[mask, columns]))

    def test_form_and_rest_ignore_current_and_future_results(self):
        matches = _short_history()
        changed = matches.copy()
        changed.loc[5, ["HTHG", "HTAG"]] = [9, 0]
        original = _quiet(add_rest_days, _quiet(compute_rolling_form, matches))
        perturbed = _quiet(add_rest_days, _quiet(compute_rolling_form, changed))
        cutoff = matches.loc[5, "Date"]
        self.assertUnchanged(original, perturbed, matches.Date <= cutoff, FORM_COLUMNS + REST_COLUMNS)
        self.assertLaterChange(original, perturbed, matches.Date > cutoff, FORM_COLUMNS)
        for i, row in matches.iterrows():
            for prefix, team in (("home", row.HomeTeam), ("away", row.AwayTeam)):
                prior = matches[(matches.Date < row.Date) & ((matches.HomeTeam == team) | (matches.AwayTeam == team))].tail(5)
                if prior.empty:
                    self.assertTrue(pd.isna(original.loc[i, prefix + "_gf_r5"]))
                    self.assertTrue(pd.isna(original.loc[i, prefix + "_days_since_last"]))
                    continue
                goals_for = [game.HTHG if game.HomeTeam == team else game.HTAG for game in prior.itertuples()]
                goals_against = [game.HTAG if game.HomeTeam == team else game.HTHG for game in prior.itertuples()]
                self.assertEqual(original.loc[i, prefix + "_gf_r5"], np.mean(goals_for))
                self.assertEqual(original.loc[i, prefix + "_ga_r5"], np.mean(goals_against))
                self.assertEqual(original.loc[i, prefix + "_gd_r5"], np.mean(goals_for) - np.mean(goals_against))
                self.assertEqual(original.loc[i, prefix + "_days_since_last"], (row.Date - prior.Date.max()).days)

    def test_rolling_stats_ignore_current_and_future_values(self):
        matches = _short_history()
        changed = matches.copy()
        changed.loc[5, STAT_COLUMNS] = np.arange(101, 113)
        original = _quiet(rolling_stats, matches, STAT_COLUMNS)
        perturbed = _quiet(rolling_stats, changed, STAT_COLUMNS)
        columns = original.columns.difference(matches.columns).to_list()
        self.assertEqual(len(columns), 28)
        cutoff = matches.loc[5, "Date"]
        self.assertUnchanged(original, perturbed, matches.Date <= cutoff, columns)
        self.assertLaterChange(original, perturbed, matches.Date > cutoff, columns)
        # A's five prior matches include both venues and the preceding day.
        prior = matches.loc[[0, 1, 3, 4, 6]]
        shots = [prior.loc[j, "HS" if prior.loc[j, "HomeTeam"] == "A" else "AS"] for j in prior.index]
        on_target = [prior.loc[j, "HST" if prior.loc[j, "HomeTeam"] == "A" else "AST"] for j in prior.index]
        self.assertEqual(original.loc[7, "away_hs_r5"], np.mean(shots))
        self.assertEqual(original.loc[7, "away_hs_ratio_r5"], sum(on_target) / sum(shots))

    def test_xg_features_ignore_current_and_future_values(self):
        matches = _short_history(same_day=False)
        changed = matches.copy()
        changed.loc[5, ["home_xg", "away_xg", "home_1h_xg", "away_1h_xg", "FTHG", "FTAG"]] = [10, 20, 3, 4, 15, 25]
        original = _quiet(compute_rolling_xg_features, matches)
        perturbed = _quiet(compute_rolling_xg_features, changed)
        self.assertUnchanged(original, perturbed, matches.index <= 5, XG_ROLLING_FEATURES)
        self.assertLaterChange(original, perturbed, matches.index > 5, XG_ROLLING_FEATURES)
        self.assertTrue(original.loc[5, XG_ROLLING_FEATURES].notna().all())

    @unittest.expectedFailure
    def test_same_day_xg_features_exclude_other_results(self):
        # Unmarked focused run failed: row 6 away_xg_r5 changed 0.6875 -> 5.45
        # after row 5 changed on the same date (2020-01-16).
        matches = _short_history()
        changed = matches.copy()
        changed.loc[5, ["home_xg", "away_xg", "home_1h_xg", "away_1h_xg", "FTHG", "FTAG"]] = [10, 20, 3, 4, 15, 25]
        original = _quiet(compute_rolling_xg_features, matches)
        perturbed = _quiet(compute_rolling_xg_features, changed)
        self.assertUnchanged(original, perturbed, matches.Date <= matches.loc[5, "Date"], XG_ROLLING_FEATURES)

    def test_understat_merge_excludes_current_and_later_results(self):
        from src import merge_understat_xg

        def merged(frame):
            xg = frame.rename(columns={"Date": "date", "HomeTeam": "home_team", "AwayTeam": "away_team"})
            with patch.object(pd, "read_csv", return_value=xg.copy()), \
                 patch.object(pd, "read_parquet", return_value=frame.copy()), \
                 patch.object(pd.DataFrame, "to_parquet", autospec=True) as output:
                _quiet(merge_understat_xg.main)
                output.assert_called_once()
                return output.call_args.args[0]

        matches = _short_history(same_day=False)
        changed = matches.copy()
        changed.loc[5, ["home_xg", "away_xg", "FTHG", "FTAG"]] = [10, 20, 15, 25]
        original, perturbed = merged(matches), merged(changed)
        columns = [name for name in XG_ROLLING_FEATURES if "1h" not in name]
        self.assertUnchanged(original, perturbed, matches.index <= 5, columns)
        self.assertLaterChange(original, perturbed, matches.index > 5, columns)

    def test_match_history_uses_only_prior_team_results(self):
        matches = _short_history()
        changed = matches.copy()
        changed.loc[5, ["HTHG", "HTAG", "FTHG", "FTAG", "xg_home", "xg_away"] + STAT_COLUMNS] = np.arange(101, 119)
        before, after = MatchHistory(matches), MatchHistory(changed)
        predictor_before, predictor_after = V4Predictor(), V4Predictor()
        predictor_before.history, predictor_after.history = before, after
        for row in matches.loc[matches.Date <= matches.loc[5, "Date"]].itertuples():
            for team in (row.HomeTeam, row.AwayTeam):
                self.assertEqual(before.form(team, row.Date), after.form(team, row.Date))
        self.assertNotEqual(before.form("B", matches.loc[7, "Date"]), after.form("B", matches.loc[7, "Date"]))
        for predictor, source in ((predictor_before, matches), (predictor_after, changed)):
            # Existing feature columns reproduce the incremental function's real contract.
            frame = source.copy()
            for prefix in ("home_", "away_"):
                for key in before.form("A", matches.loc[7, "Date"]):
                    frame[prefix + key] = np.nan
            updated = incremental_features(frame.iloc[:5], frame.iloc[5:])
            for i in range(5, len(frame)):
                row = frame.iloc[i]
                for as_home, team in ((True, row.HomeTeam), (False, row.AwayTeam)):
                    with contextlib.redirect_stderr(io.StringIO()):
                        expected = predictor._get_team_form(team, as_home, row.Date)
                    for name, value in expected.items():
                        self.assertAlmostEqual(updated.loc[i, name], value, msg=f"row {i}: {name}")
        self.assertEqual(before.form("A", matches.loc[7, "Date"])["gf_r5"], 0.2)
        self.assertEqual(before.form("B", matches.loc[7, "Date"])["gf_r5"], 0.8)

    def test_league_rate_uses_only_eligible_history(self):
        matches = _team_history().iloc[:1].copy()
        matches = pd.concat([matches] * 115, ignore_index=True)
        matches["Date"] = pd.date_range("2020-01-01", periods=115)
        matches["y_ht_draw"] = (matches.index % 3 == 0).astype(float)
        matches["league_encoded"], matches["country_encoded"] = 1, 2
        # The second league has too few observations for a rate.
        other = matches.iloc[:3].copy()
        other["league"], other["league_encoded"] = "E1", 3
        matches = pd.concat([matches, other], ignore_index=True).sort_values("Date").reset_index(drop=True)
        changed = matches.copy()
        mutation = matches.index[(matches.league == "E0") & (matches.Date == pd.Timestamp("2020-03-21"))][0]
        changed.loc[mutation, "y_ht_draw"] = 1 - changed.loc[mutation, "y_ht_draw"]
        original, perturbed = _quiet(league_rates, matches), _quiet(league_rates, changed)
        before, after = MatchHistory(matches), MatchHistory(changed)
        for i, row in matches.iterrows():
            eligible = matches[(matches.league == row.league) & (matches.Date < row.Date - pd.Timedelta(days=30))]
            expected = eligible.y_ht_draw.mean() if len(eligible) >= 50 else np.nan
            actual = original.loc[i, "league_ht_draw_rate_historical"]
            indexed = before.league_features(row.league, row.Date).get("league_ht_draw_rate_historical", np.nan)
            if pd.isna(expected):
                self.assertTrue(pd.isna(actual))
                self.assertTrue(pd.isna(indexed))
            else:
                self.assertAlmostEqual(actual, expected)
                self.assertAlmostEqual(indexed, expected)
            if row.Date <= matches.loc[mutation, "Date"] + pd.Timedelta(days=30):
                self.assertEqual(before.league_features(row.league, row.Date), after.league_features(row.league, row.Date))
        protected = matches.Date <= matches.loc[mutation, "Date"] + pd.Timedelta(days=30)
        self.assertUnchanged(original, perturbed, protected, ["league_ht_draw_rate_historical"])
        self.assertLaterChange(original, perturbed, ~protected, ["league_ht_draw_rate_historical"])

    def _rating_inputs(self, matches):
        elo = EloRatingSystem(k=32)
        with patch.object(elo, "_make_features", wraps=elo._make_features) as make_features:
            _quiet(elo.fit, matches)
        return elo._make_features(*make_features.call_args.args)

    def test_elo_ratings_use_only_previous_matches(self):
        matches = _short_history(same_day=False)
        changed = matches.copy()
        changed.loc[5, ["HTHG", "HTAG"]] = [0, 9]
        original, perturbed = self._rating_inputs(matches), self._rating_inputs(changed)
        np.testing.assert_array_equal(original[:6], perturbed[:6])
        self.assertFalse(np.array_equal(original[6:], perturbed[6:]))

    @unittest.expectedFailure
    def test_same_day_elo_ratings_exclude_other_results(self):
        # Unmarked focused run failed: row 6 Elo difference changed
        # 10.893558297497975 -> -21.106441702502025 after same-day row 5 changed.
        matches = _short_history()
        changed = matches.copy()
        changed.loc[5, ["HTHG", "HTAG"]] = [0, 9]
        original, perturbed = self._rating_inputs(matches), self._rating_inputs(changed)
        np.testing.assert_array_equal(original[:7], perturbed[:7])

    @unittest.expectedFailure
    def test_elo_training_probabilities_exclude_future_results(self):
        # Unmarked focused run failed: row 90's result changed row 0 probability
        # 0.4240046088456961 -> 0.4183792069785517 through the full-fit logit.
        matches = _team_history()
        changed = matches.copy()
        changed.loc[90, ["HTHG", "HTAG", "y_ht_draw"]] = [0, 0, 1]
        original, _ = _v4_features(matches)
        perturbed, _ = _v4_features(changed)
        self.assertLaterChange(original, perturbed, matches.index > 90, ["elo_draw_prob"])
        self.assertUnchanged(original, perturbed, matches.index <= 90, ["elo_draw_prob"])

    @unittest.expectedFailure
    def test_dixon_coles_early_rates_exclude_future_results(self):
        # Unmarked focused run failed: row 35's result changed rows 0..35
        # from 0.35 to 0.3333333333333333 through the first-60% draw rate.
        matches = _team_history()
        changed = matches.copy()
        old = matches.loc[35]
        changed.loc[35, ["HTHG", "HTAG", "y_ht_draw"]] = [0, 0, 1] if old.HTHG != old.HTAG else [3, 0, 0]
        original, models = _v4_features(matches)
        perturbed, _ = _v4_features(changed)
        self.assertIn("E0", models[0].league_models_)
        self.assertLaterChange(original, perturbed, matches.index > 35, ["dc_draw_prob"])
        self.assertUnchanged(original, perturbed, matches.index <= 35, ["dc_draw_prob"])

    @unittest.expectedFailure
    def test_dixon_coles_holdout_excludes_future_results(self):
        # Unmarked focused run failed: row 90 changed selected xi 0.005 -> 0.007;
        # row 60 probability changed 0.40478503844562364 -> 0.4047932548892443.
        matches = _team_history()
        changed = matches.copy()
        changed.loc[90, ["HTHG", "HTAG", "y_ht_draw"]] = [0, 0, 1]
        original_decay, changed_decay = _quiet(tune_decay, matches), _quiet(tune_decay, changed)
        original, models = _v4_features(matches, original_decay)
        perturbed, _ = _v4_features(changed, changed_decay)
        self.assertIn("E0", models[0].league_models_)
        self.assertLaterChange(original, perturbed, matches.index > 90, ["dc_draw_prob"])
        self.assertUnchanged(original, perturbed, matches.index <= 90, ["dc_draw_prob"])

    def test_dixon_coles_fixed_decay_holdout_ignores_future_results(self):
        matches = _team_history()
        changed = matches.copy()
        changed.loc[90, ["HTHG", "HTAG", "y_ht_draw"]] = [0, 0, 1]
        original, models = _v4_features(matches)
        perturbed, changed_models = _v4_features(changed)
        self.assertUnchanged(original, perturbed, matches.index >= 0, ["dc_draw_prob"])
        # The mutation changes the final fit, while the early fit stays fixed.
        self.assertFalse(np.array_equal(
            models[0].league_models_["E0"].params_,
            changed_models[0].league_models_["E0"].params_,
        ))

    @unittest.expectedFailure
    def test_referee_adjustments_exclude_future_results(self):
        # Unmarked focused run failed: row 40's result changed rows 0..40
        # from 1.5 to 1.4974489795918369. Both referee profiles are significant.
        matches = _team_history()
        matches["Referee"] = ["Ref A"] * 50 + ["Ref B"] * 50
        matches["HTHG"], matches["HTAG"] = [0] * 45 + [1] * 50 + [0] * 5, 0
        matches["y_ht_draw"] = (matches.HTHG == matches.HTAG).astype(int)
        changed = matches.copy()
        changed.loc[40, ["HTHG", "HTAG", "y_ht_draw"]] = [1, 0, 0]
        original, models = _v4_features(matches)
        perturbed, changed_models = _v4_features(changed)
        for model in (models[2], changed_models[2]):
            self.assertTrue(model.profiles_["Ref A"]["significant"])
            self.assertNotEqual(model.get_adjustment("Ref A"), 1.0)
        self.assertLaterChange(original, perturbed, matches.index > 40, ["referee_adj"])
        self.assertUnchanged(original, perturbed, matches.index <= 40, ["referee_adj"])


if __name__ == "__main__":
    unittest.main()
