"""Synthetic facts verify all four candidates without external files."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import candidates as cand


class CandidateTests(unittest.TestCase):
    @staticmethod
    def fixture(day="2020-01-01", **changes):
        row = {
            "Date": day, "league": "E0", "HomeTeam": "Home", "AwayTeam": "Away",
            "HTHG": 0, "HTAG": 0, "ft_only": False,
            "B365H": 2.0, "B365D": 4.0, "B365A": 4.0,
        }
        row.update(changes)
        return row

    def population(self, count=24):
        scores = [(0, 0), (1, 0), (1, 1), (0, 2)]
        return pd.DataFrame([
            self.fixture(
                pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
                league="E0" if i % 3 else "E1", HomeTeam=f"Team{i % 4}",
                AwayTeam=f"Team{(i + 1) % 4}", HTHG=scores[i % 4][0],
                HTAG=scores[i % 4][1], B365H=1.5 + (i % 5) * .4,
                B365D=2.2 + (i % 4) * .7, B365A=1.8 + (i % 7) * .3,
            ) for i in range(count)
        ])

    def test_logistic_market_curve_matches_hand_calculation(self):
        rows = pd.DataFrame([
            self.fixture(B365H=2, B365D=4, B365A=4),
            self.fixture(B365H=3, B365D=3, B365A=3),
            self.fixture(B365H=4, B365D=2, B365A=4),
        ])
        X = cand.features(rows, rows.iloc[:0])
        np.testing.assert_allclose(X.market_draw, [.25, 1 / 3, .5])
        np.testing.assert_allclose(X.market_draw_logit, [-np.log(3), -np.log(2), 0])
        train = pd.concat([rows.iloc[[0]].assign(HTHG=1, HTAG=0)] * 6 +
                          [rows.iloc[[2]]] * 6, ignore_index=True)
        fitted = cand.fit_candidate("A", cand.features(train, train.iloc[:0]), train)
        self.assertGreater(fitted.classifier_.coef_[0, 0], 0)
        self.assertTrue(np.all(np.diff(fitted.predict_proba(X)) > 0))
        fitted.classifier_.coef_[0, 0] = 2
        fitted.classifier_.intercept_[0] = 0
        np.testing.assert_allclose(fitted.predict_proba(X), [.1, .2, .5])
        reverse = train.assign(HTHG=1 - train.HTHG)
        constrained = cand.fit_candidate("A", cand.features(reverse, reverse.iloc[:0]), reverse)
        self.assertEqual(constrained.classifier_.coef_[0, 0], 0)
        np.testing.assert_allclose(constrained.predict_proba(X), [.5] * 3)

    def test_league_adjustment_shrinks_and_handles_unseen_leagues(self):
        rows = pd.DataFrame([
            self.fixture(league=league, HTHG=int(not draw), HTAG=0)
            for league, labels in (("Common", [0, 1] * 15), ("Rare", [1] * 6),
                                   ("Frequent", [1] * 30))
            for draw in labels
        ])
        X = cand.features(rows, rows.iloc[:0])
        small = cand.fit_candidate("B", X, rows, {"C": .05})
        large = cand.fit_candidate("B", X, rows, {"C": 100})
        encoder = small.transformer_.named_transformers_["league"]
        offsets = dict(zip(encoder.categories_[0], small.classifier_.coef_[0, 1:]))
        self.assertGreater(offsets["Rare"], 0)
        self.assertLess(offsets["Rare"], offsets["Frequent"])
        self.assertLess(np.linalg.norm(small.classifier_.coef_[0, 1:]),
                        np.linalg.norm(large.classifier_.coef_[0, 1:]))
        unseen = cand.features(pd.DataFrame([self.fixture(league="Unseen")]), rows.iloc[:0])
        transformed = small.transformer_.transform(unseen)
        np.testing.assert_array_equal(transformed[0, 1:], np.zeros(3))
        z = small.classifier_.intercept_[0] + small.classifier_.coef_[0, 0] * -np.log(3)
        self.assertAlmostEqual(small.predict_proba(unseen)[0], 1 / (1 + np.exp(-z)))

    def test_favorite_strength_and_direction_match_hand_values(self):
        rows = pd.DataFrame([
            self.fixture(B365H=2, B365D=4, B365A=4),
            self.fixture(B365H=4, B365D=4, B365A=2),
            self.fixture(B365H=3, B365D=3, B365A=3),
        ])
        X = cand.features(rows, rows.iloc[:0])
        np.testing.assert_allclose(X[["market_home", "market_draw", "market_away"]],
                                   [[.5, .25, .25], [.25, .25, .5], [1 / 3] * 3])
        np.testing.assert_allclose(X.favorite_gap, [.25, .25, 0])
        np.testing.assert_array_equal(X.favorite_direction, [1, -1, 0])

    def test_spline_knots_ignore_held_out_prices(self):
        train = self.population()
        held = pd.DataFrame([
            self.fixture("2021-01-01", B365H=10000, B365D=1.001, B365A=10000),
            self.fixture("2021-01-02", B365H=1.001, B365D=10000, B365A=10000),
        ])
        combined = pd.concat([train, held], ignore_index=True)
        X = cand.features(combined, train)
        alone = cand.features(train, train)
        setting = {"C": 1., "n_knots": 3}
        first = cand.fit_candidate("C", X.iloc[:len(train)], train, setting)
        second = cand.fit_candidate("C", alone, train, setting)
        columns = ["market_draw_logit", "favorite_gap"]
        first_splines = first.transformer_.named_transformers_["smooth"].bsplines_
        second_splines = second.transformer_.named_transformers_["smooth"].bsplines_
        for column, one, two in zip(columns, first_splines, second_splines):
            np.testing.assert_array_equal(one.t, two.t)
            self.assertAlmostEqual(one.t[3], alone[column].min())
            self.assertAlmostEqual(one.t[-4], alone[column].max())
            self.assertGreater(X.iloc[len(train):][column].max(), alone[column].max())

    def test_team_history_uses_unique_prior_fixtures_at_quote_time(self):
        history = pd.DataFrame([
            self.fixture("2020-01-01", HomeTeam="Team", AwayTeam="X", HTHG=1),
            self.fixture("2020-01-01", HomeTeam="Team", AwayTeam="X", HTHG=1),
            self.fixture("2020-01-02", HomeTeam="X", AwayTeam="Team", HTHG=0, HTAG=2),
            self.fixture("2020-01-03", HomeTeam="Team", AwayTeam="X"),
            self.fixture("2020-01-04", HomeTeam="Team", AwayTeam="X", HTHG=9),
            self.fixture("2020-01-01", HomeTeam="Team", AwayTeam="Y", HTHG=9, HTAG=9),
            self.fixture("2020-01-01", HomeTeam="Team", AwayTeam="Y", league="E1", HTHG=np.nan),
            self.fixture("2020-01-02", HomeTeam="Team", AwayTeam="Z", HTHG=3),
            self.fixture("2020-01-02", HomeTeam="Team", AwayTeam="Z", HTHG=0, HTAG=3),
            self.fixture("2020-01-01", HomeTeam="Team", AwayTeam="W", HTHG=8, ft_only=True),
        ], index=[4] * 10)
        rows = pd.DataFrame([
            self.fixture("2020-01-05", as_of="2020-01-03T12:00:00Z", HomeTeam="Team", AwayTeam="X"),
            self.fixture("2020-01-05", as_of="2020-01-03T12:00:00Z", HomeTeam="X", AwayTeam="Team"),
        ], index=[7, 3])
        original = history.copy(deep=True)
        X = cand.features(rows, history)
        np.testing.assert_array_equal(X.home_history_count, [2, 2])
        np.testing.assert_array_equal(X.away_history_count, [2, 2])
        self.assertAlmostEqual(X.loc[7, "home_ht_gf"], (3 + 10 * .75) / 12)
        self.assertAlmostEqual(X.loc[7, "home_ht_ga"], (0 + 10 * .75) / 12)
        self.assertAlmostEqual(X.loc[7, "home_ht_gf"], X.loc[3, "away_ht_gf"])
        pd.testing.assert_frame_equal(history, original)
        with self.assertRaisesRegex(ValueError, "Quote date"):
            cand.features(rows.assign(as_of="2020-01-06"), history)

    def test_team_rates_use_past_league_information_only(self):
        history = pd.DataFrame([
            self.fixture("2020-01-01", HomeTeam="Team", AwayTeam="X"),
            self.fixture("2020-01-02", HomeTeam="Y", AwayTeam="Team", HTHG=1, HTAG=1),
            self.fixture("2020-01-03", HomeTeam="Team", AwayTeam="Z", HTHG=2),
            self.fixture("2020-01-01", league="Other", HTHG=100),
            self.fixture("2020-01-04", HomeTeam="Team", HTHG=100),
            self.fixture("2020-01-05", HomeTeam="Team", HTHG=100),
        ])
        rows = pd.DataFrame([
            self.fixture("2020-01-04", HomeTeam="Team", AwayTeam="New"),
            self.fixture("2020-01-04", league="Cold", HomeTeam="Team", AwayTeam="New"),
        ])
        X = cand.features(rows, history)
        np.testing.assert_allclose(X.loc[0, ["league_ht_goal_mean", "league_scoreless_rate",
                                             "league_goal_draw_rate"]].to_numpy(float), [2 / 3, 1 / 3, .5])
        np.testing.assert_allclose(X.loc[0, ["home_ht_gf", "home_ht_ga", "home_scoreless_rate",
                                             "home_goal_draw_rate"]].to_numpy(float), [29 / 39, 23 / 39, 1 / 3, .5])
        np.testing.assert_allclose(X.loc[0, ["away_ht_gf", "away_ht_ga", "away_scoreless_rate",
                                             "away_goal_draw_rate"]].to_numpy(float), [2 / 3, 2 / 3, 1 / 3, .5])
        np.testing.assert_allclose(X.loc[1, cand.TEAM_COLUMNS].to_numpy(float), [.5] * 8)
        np.testing.assert_allclose(X[["home_history_count", "away_history_count"]], [[3, 0], [0, 0]])

    def test_two_part_draw_probability_matches_hand_calculation(self):
        scores = [(0, 0)] * 2 + [(1, 1)] * 2 + [(1, 0)] * 4
        rows = pd.DataFrame([self.fixture(HTHG=h, HTAG=a) for h, a in scores])
        X = cand.features(rows, rows.iloc[:0])
        with patch.object(cand, "_fit_binary", wraps=cand._fit_binary) as fit:
            model = cand.fit_candidate("D", X, rows)
        self.assertEqual(model.fit_rows_, 8)
        self.assertEqual(model.conditional_fit_rows_, 6)
        np.testing.assert_array_equal(fit.call_args_list[0].args[1], [1, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(fit.call_args_list[1].args[1], [1, 1, 0, 0, 0, 0])
        matrix = model.transformer_.transform(X)
        np.testing.assert_allclose(model.classifier_.predict_proba(matrix)[:, 1], .25, atol=1e-6)
        np.testing.assert_allclose(model.conditional_classifier_.predict_proba(matrix)[:, 1], 1 / 3, atol=1e-6)
        np.testing.assert_allclose(model.predict_proba(X), .25 + .75 / 3, atol=1e-6)
        all_scoreless = rows.assign(HTHG=0, HTAG=0)
        certain = cand.fit_candidate("D", X, all_scoreless)
        self.assertEqual(certain.conditional_fit_rows_, 0)
        np.testing.assert_allclose(certain.predict_proba(X), 1 - 1e-9)

    def test_each_candidate_ignores_current_and_future_results(self):
        rows = self.population()
        same_day = pd.DataFrame([self.fixture(rows.loc[16, "Date"], HomeTeam="Other", AwayTeam="Team0")])
        history = pd.concat([rows, same_day], ignore_index=True)
        changed = history.copy(deep=True)
        changed.loc[changed.Date >= rows.loc[16, "Date"], ["HTHG", "HTAG"]] = [8, 7]
        original = cand.features(rows, history)
        altered = cand.features(rows, changed)
        pd.testing.assert_frame_equal(original.iloc[:17], altered.iloc[:17])
        self.assertFalse(original.iloc[17:][cand.TEAM_COLUMNS].equals(altered.iloc[17:][cand.TEAM_COLUMNS]))
        for name in cand.SETTINGS:
            with self.subTest(candidate=name):
                model = cand.fit_candidate(name, original.iloc[:12], rows.iloc[:12])
                np.testing.assert_array_equal(model.predict_proba(original.iloc[:17]),
                                              model.predict_proba(altered.iloc[:17]))

    def test_candidate_fit_and_prediction_features_agree(self):
        rows = self.population().iloc[[8, 2, 14, 0, 18, 4, 10, 6, 12, 16, 20, 22, 1, 3, 5, 7]].copy()
        original = rows.copy(deep=True)
        batch = cand.features(rows, rows)
        individual = pd.concat([cand.features(rows.iloc[[i]], rows) for i in range(len(rows))])
        pd.testing.assert_frame_equal(batch, individual)
        self.assertFalse({"HTHG", "HTAG", "y_ht_draw"} & set(batch.columns))
        for name in cand.SETTINGS:
            with self.subTest(candidate=name):
                with patch.object(cand, "_fit_binary", wraps=cand._fit_binary) as fit:
                    model = cand.fit_candidate(name, batch, rows)
                np.testing.assert_array_equal(fit.call_args_list[0].args[0],
                                              model.transformer_.transform(individual))
                np.testing.assert_array_equal(model.predict_proba(batch), model.predict_proba(individual))
        pd.testing.assert_frame_equal(rows, original)


if __name__ == "__main__":
    unittest.main()
