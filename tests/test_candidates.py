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


if __name__ == "__main__":
    unittest.main()
