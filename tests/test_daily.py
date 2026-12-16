import unittest
from unittest.mock import patch

import pandas as pd

from src.half_models import FirstHalf, KEY, SCORES


class DailyTests(unittest.TestCase):
    def test_external_forecast(self):
        x = pd.DataFrame([
            ["2020-08-01", "D1", "Home", "Away", 1, 0, 2, 1, False],
            ["2020-08-02", "D1", "Away", "Home", 0, 1, 2, 1, False],
        ], columns=KEY + SCORES + ["ft_only"])
        x.Date = pd.to_datetime(x.Date)
        cutoff = pd.Timestamp("2021-01-01")
        with patch("src.half_models.DixonColes") as dc:
            dc.return_value.fit.return_value.predict_draw_proba.return_value = .4
            model = FirstHalf(x, cutoff)
            p = model.predict("D1", "Home", "Away", cutoff)
            # Both venue ratios equal one. Each side has a 0.5 first-half rate.
            self.assertAlmostEqual(p["venue_poisson"], .4657596075936404)
            self.assertEqual(p["ht_dixon_coles"], .4)
            self.assertEqual(model.predict("D1", "Unknown", "Away", cutoff), {})
            for league, day in [("E0", cutoff), ("D1", x.Date.max())]:
                with self.assertRaises(ValueError):
                    model.predict(league, "Home", "Away", day)
            for bad in (x.assign(ft_only=True), x.assign(Date=cutoff), x.assign(HTHG=3),
                        x.assign(HTAG=None), pd.concat([x, x])):
                with self.assertRaises(ValueError):
                    FirstHalf(bad, cutoff)

    def test_daily_ranking(self):
        from src.agent_trial import baseline, rank
        from math import exp
        # Equal full-time prices give a draw logit of log(1/2).
        p = 1 / (1 + exp(-(.3880941456180672 - .6846015684970469 * .6931471805599453)))
        a, b = [dict(id=str(price), **baseline([3, price, 3], [3, 3, 3])) for price in (2, 3)]
        self.assertAlmostEqual(a["stage3_a"], p)
        self.assertAlmostEqual(b["market"], 1/3)
        self.assertEqual(a["break_even"], .5)
        self.assertFalse(a["selected"])
        self.assertTrue(b["selected"])
        self.assertEqual(rank([a, b]), [b, a])
        with self.assertRaises(ValueError):
            rank([a, a])
        with self.assertRaises(ValueError):
            baseline([3, 2, 4], [3, 1, 3])

    def test_paired_agent_returns(self):
        from src.agent_trial import comparison
        rows = [dict(id=str(i), kickoff=f"2026-12-{17+i}T15:00:00Z", action=action,
                     price=price, draw=win) for i, (action, price, win) in enumerate([
                         ("keep", 2.5, True), ("reject", 2., False), ("reject", 3., True)])]
        result = comparison(rows)
        self.assertEqual(result["stage3_net"], 2.5)
        self.assertEqual(result["agent_net"], 1.5)
        self.assertEqual(result["difference"], -1)
        self.assertAlmostEqual(result["agent_stress"], 1.47)
        self.assertAlmostEqual(result["stage3_stress"], 2.43)
        self.assertEqual(result["rejected_winners"], 1)
        self.assertEqual(result["intervals_95"]["net_delta"], [-6., 3.])
        self.assertEqual(comparison([])["settled"], 0)
        self.assertIsNone(comparison(rows[:1])["intervals_95"]["net_delta"])
        with self.assertRaises(ValueError):
            comparison(rows + rows)
