import unittest

import pandas as pd

from src import team_changes as tc


def starters():
    records = []
    for day in pd.date_range("2023-08-01", periods=7, freq="7D"):
        for i in range(22):
            records.append([day, "E0", "North", "South", "home" if i < 11 else "away",
                            i, "Centre-Forward" if i == 0 else "Centre-Back"])
    return pd.DataFrame(records, columns=tc.KEY + ["side", "player_id", "position"])


class TeamChangeTests(unittest.TestCase):
    def test_prior_starters(self):
        data = starters()
        data.loc[110, "player_id"] = 25
        a = tc.changes(data)
        self.assertEqual(a[tc.CHANGES].values.tolist(), [[1, 0, 0, 1], [0, 0, 0, 0]])
        data.loc[132:, "player_id"] += 50
        data["HTHG"] = 17
        b = tc.changes(data.iloc[::-1])
        pd.testing.assert_series_equal(a.iloc[0], b.iloc[0])
        self.assertEqual(b.iloc[1].absent_attack, 1)
        self.assertEqual(b.iloc[1].absent_defence, 21)
        with self.assertRaises(ValueError):
            tc.changes(data.assign(Date=data.Date.min()))

    def test_availability_cutoff(self):
        data = starters()
        with self.assertRaises(ValueError):
            tc.changes(data.iloc[1:])
        with self.assertRaises(ValueError):
            tc.changes(data.assign(player_id=1))
        sides = data.iloc[[0, 11]][tc.KEY + ["side"]].copy()
        sides["observed_at"] = "2023-07-31T20:00:00Z"
        sides["injured"], sides["doubtful"] = [1, 2], [0, 1]
        self.assertEqual(tc.availability(sides).injured.tolist(), [3])
        for date in ("2023-08-01T00:00:00Z", "2023-10-01T12:00:00Z", "2023-06-01T00:00:00Z",
                     "2023-07-31T20:00:00"):
            sides.loc[0, "observed_at"] = date
            self.assertTrue(tc.availability(sides).empty)

    def test_sealed_periods(self):
        frame = pd.DataFrame({"Date": pd.to_datetime(["2022-07-01", "2023-06-30", "2023-07-01",
                                                      "2024-06-30", "2024-07-01", "2024-07-02"]),
                              "league": "E0", "HomeTeam": "A", "AwayTeam": "B",
                              "market_logit": [-.3, .1, .2, -.4, .2, .4], "match": range(6)})
        labels = frame[tc.KEY].assign(result=[0, 1, 1, 0, 1, 0])
        train, valid, test = tc.partitions(frame, labels.iloc[:4])
        self.assertEqual([len(train), len(valid), len(test)], [2, 2, 2])
        self.assertNotIn("result", test)
        frozen = tc.fit(train, valid, [])
        frame.loc[4:, "market_logit"] = 3.
        a, b, _ = tc.partitions(frame, labels.iloc[:4])
        self.assertEqual(frozen, tc.fit(a, b, []))
        with self.assertRaises(ValueError):
            tc.partitions(frame, labels)
        with self.assertRaises(ValueError):
            tc.fit(train, labels.iloc[4:], [])
        with self.assertRaises(ValueError):
            tc.partitions(frame.assign(result=0), labels.iloc[:4])
        with self.assertRaises(ValueError):
            tc.partitions(frame.assign(match=1), labels.iloc[:4])
