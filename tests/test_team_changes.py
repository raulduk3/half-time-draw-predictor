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
