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


if __name__ == "__main__":
    unittest.main()
