import unittest

import pandas as pd

from src import holdout as h


class HoldoutTests(unittest.TestCase):
    def test_unique_pre_kickoff_pairs(self):
        frame = pd.DataFrame({"League": "League", "Match": ["A vs B", "A vs B", "C vs D",
                                                            "E vs F", "G vs H", "I vs J"],
                              "Start Time": "2026-04-20 01:30:00", "source": "league.csv",
                              "source_row": range(6), **{c: 4. for c in h.FT + h.HT}})
        frame.loc[2, h.FT[1]] = float("inf")
        frame.loc[3, h.HT[1]] = 1.
        frame.loc[4, h.HT[0]] = None
        frame.loc[5, h.FT[0]] = 2.
        rows = h.opening_prices(frame)
        self.assertEqual(rows.source_row.tolist(), [5])
        self.assertAlmostEqual(rows.early.item(), .25)
        self.assertEqual(rows.commence_time.item(), pd.Timestamp("2026-04-19 17:30Z"))

    def test_movement_precedes_decision(self):
        base = {"Competition_Code": "ARG", "Home_Team": "A", "Away_Team": "B",
                "Kickoff_UTC": "2026-04-20T19:00Z", "source": "sample.csv"}
        for market in ("FT", "HT"):
            for point in ("Open", "Close"):
                key = f"Bet365_{market}_1X2_{point}_"
                for field in ("Home", "Draw", "Away"):
                    base[key + field] = 3.
                base[key + "Time"] = "2026-04-20T15:00Z" if point == "Open" else "2026-04-20T18:00Z"
        rows = []
        for i, (ft, ht) in enumerate([("17", "18"), ("18", "18"), ("18", "17"),
                                       ("17", "19"), ("15", "18"), ("17", "20")]):
            row = dict(base, Match_ID=i, Home_Team=str(i), source_row=i)
            row["Bet365_FT_1X2_Close_Time"] = f"2026-04-20T{ft}:00Z"
            row["Bet365_HT_1X2_Close_Time"] = f"2026-04-20T{ht}:00Z"
            row["Bet365_FT_1X2_Close_Draw"] = 1.5
            rows.append(row)
        out, audit = h.movement_prices(pd.DataFrame(rows))
        self.assertEqual(out.Match_ID.tolist(), [0])
        self.assertAlmostEqual(out.early.item(), 1/3)
        self.assertAlmostEqual(out.late.item(), .5)
        self.assertEqual(audit["ordered"], 1)

    def test_independent_dates(self):
        times = pd.Series(pd.to_datetime(["2026-02-22T20:00Z", "2026-03-02T23:59Z",
                                         "2026-03-03T00:00Z", "2026-12-14T23:59Z",
                                         "2026-12-15T00:00Z"], utc=True))
        self.assertEqual(h.independent(times).tolist(), [False, False, True, True, False])

    def test_frozen_ledger(self):
        plan = pd.DataFrame({"event_id": list("abcd"), "source": "fixtures", "source_row": range(4),
                             "commence_time": pd.Timestamp("2026-07-01T17:00Z"),
                             "price": [2.5, 2., 2., 3.], "Market": [.4, .5, .55, .6],
                             "Market_stake": [0, 0, 1, 1], "Adjusted": [.5, .6, .5, .5],
                             "Adjusted_stake": [1, 1, 0, 1]})
        scores = pd.DataFrame({"source": "fixtures", "source_row": [2, 1, 3, 0],
                               "HTHG": [1, 0, None, 0], "HTAG": [0, 1, 1, 0]})
        ledger = h.settlement(plan, scores)
        settled = ledger.dropna(subset=["net"])
        self.assertEqual(settled.net.tolist(), [0., 0., -1., 1.5, -1., 0.])
        self.assertAlmostEqual(settled.stress.sum(), -.53)
        self.assertEqual(ledger.net.isna().sum(), 2)
        reversed_scores = scores.assign(HTHG=scores.HTAG)
        self.assertEqual(h.settlement(plan, reversed_scores).stake.tolist(), ledger.stake.tolist())
        with self.assertRaisesRegex(ValueError, "stake changed"):
            h.settlement(plan.assign(Adjusted_stake=1), scores)
        with self.assertRaisesRegex(ValueError, "Missing source"):
            h.settlement(plan, scores.iloc[1:])
