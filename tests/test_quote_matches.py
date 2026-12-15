"""Synthetic proofs for quote identity and pre-kickoff price requirements."""

from copy import deepcopy
import unittest

import numpy as np
import pandas as pd

from src.quote_matches import FIXTURE_COLUMNS, match_quotes


class QuoteMatchTests(unittest.TestCase):
    def _event(self, name="base", **updates):
        row = {
            "event_id": name, "league": "E0", "home_team": "Manchester United",
            "away_team": "West Ham United", "commence_time": "2024-01-06T15:00:00Z",
            "snapshot_ts": "2024-01-06T11:00:00Z", "ht_draw_pinnacle": 2.25,
        }
        row.update(updates)
        return row

    def _ft(self, ht, **updates):
        row = {key: value for key, value in ht.items() if key != "ht_draw_pinnacle"}
        row["bookmaker_odds"] = {"pinnacle": {"home": 1.8, "draw": 3.5, "away": 4.1},
                                 "bet365": {"home": 8.0, "draw": 9.0, "away": 10.0}}
        row.update(updates)
        return row

    def _fixtures(self):
        return pd.DataFrame([["2024-01-06", "Man United", "West Ham", "E0"]], columns=FIXTURE_COLUMNS)

    def test_backtest_requires_matching_pre_kickoff_quotes(self):
        scenarios = [
            ("accepted", {}, {}, None),
            ("exact_seven_days", {"snapshot_ts": "2023-12-30T15:00:00Z"}, {}, None),
            ("offset_same_instant", {}, {"snapshot_ts": "2024-01-06T12:00:00+01:00"}, None),
            ("late", {"snapshot_ts": "2024-01-06T15:00:00Z"}, {}, "not_pre_kickoff"),
            ("after", {"snapshot_ts": "2024-01-06T15:00:01Z"}, {}, "not_pre_kickoff"),
            ("stale", {"snapshot_ts": "2023-12-30T14:59:59Z"}, {}, "stale_quote"),
            ("missing_ht", {"ht_draw_pinnacle": np.nan}, {}, "invalid_ht_price"),
            ("invalid_ht", {"ht_draw_pinnacle": 1.0}, {}, "invalid_ht_price"),
            ("infinite_ht", {"ht_draw_pinnacle": np.inf}, {}, "invalid_ht_price"),
            ("bad_timestamp", {"snapshot_ts": "invalid"}, {}, "invalid_timestamp"),
            ("naive_timestamp", {"snapshot_ts": "2024-01-06T11:00:00"}, {}, "invalid_timestamp"),
            ("wrong_snapshot", {}, {"snapshot_ts": "2024-01-06T10:59:59Z"}, "ft_metadata_mismatch"),
            ("wrong_kickoff", {}, {"commence_time": "2024-01-06T15:01:00Z"}, "ft_metadata_mismatch"),
            ("wrong_league", {}, {"league": "E1"}, "ft_metadata_mismatch"),
            ("wrong_home", {}, {"home_team": "Man United"}, "ft_metadata_mismatch"),
            ("wrong_event", {}, {"event_id": "another"}, "missing_ft_quote"),
            ("other_book_only", {}, {"bookmaker_odds": {"bet365": {"home": 1.8, "draw": 3.5, "away": 4.1}}}, "invalid_ft_pinnacle_prices"),
            ("incomplete_ft", {}, {"bookmaker_odds": {"pinnacle": {"home": 1.8, "draw": 3.5}}}, "invalid_ft_pinnacle_prices"),
            ("invalid_ft", {}, {"bookmaker_odds": {"pinnacle": {"home": 1.8, "draw": np.inf, "away": 4.1}}}, "invalid_ft_pinnacle_prices"),
            ("boolean_ft", {}, {"bookmaker_odds": {"pinnacle": {"home": True, "draw": 3.5, "away": 4.1}}}, "invalid_ft_pinnacle_prices"),
            ("reserved", {"commence_time": "2026-02-23T00:00:00Z", "snapshot_ts": "2026-02-22T12:00:00Z"}, {}, "reserved_after_test_period"),
            ("early", {"commence_time": "2022-04-29T23:59:59Z", "snapshot_ts": "2022-04-29T12:00:00Z"}, {}, "outside_test_period"),
        ]
        for name, ht_updates, ft_updates, reason in scenarios:
            with self.subTest(name=name):
                ht = self._event(name, **ht_updates)
                ft = self._ft(ht, **ft_updates)
                accepted, rejected = match_quotes(self._fixtures(), pd.DataFrame([ht]), pd.DataFrame([ft]))
                self.assertEqual(len(accepted) + len(rejected), 1)
                if reason is None:
                    self.assertEqual(len(accepted), 1)
                    self.assertTrue(rejected.empty)
                    self.assertEqual(accepted.loc[0, "HomeTeam"], "Man United")
                    self.assertEqual(accepted.loc[0, "AwayTeam"], "West Ham")
                    self.assertEqual(accepted.loc[0, ["ft_home", "ft_draw", "ft_away"]].tolist(), [1.8, 3.5, 4.1])
                    self.assertEqual(accepted.loc[0, "ht_draw_pinnacle"], 2.25)
                    self.assertFalse(any(column.startswith("B365") for column in accepted))
                else:
                    self.assertTrue(accepted.empty)
                    self.assertEqual(rejected.reason.tolist(), [reason])

        # Inclusive UTC dates cover every instant on the declared final date.
        for kickoff, snapshot in [("2022-04-30T00:00:00Z", "2022-04-29T23:59:59Z"),
                                  ("2026-02-22T23:59:59Z", "2026-02-22T12:00:00Z")]:
            with self.subTest(boundary=kickoff):
                ht = self._event(commence_time=kickoff, snapshot_ts=snapshot)
                fixtures = self._fixtures()
                fixtures["Date"] = kickoff[:10]
                accepted, rejected = match_quotes(fixtures, pd.DataFrame([ht]), pd.DataFrame([self._ft(ht)]))
                self.assertEqual(len(accepted), 1)
                self.assertTrue(rejected.empty)

    def test_ambiguous_or_duplicate_events_cannot_create_bets(self):
        ht = self._event()
        ft = self._ft(ht)
        fixtures = self._fixtures()
        cases = [
            (pd.concat([fixtures, fixtures]), [ht], [ft], ["ambiguous_fixture"]),
            (fixtures, [ht, deepcopy(ht)], [ft], ["duplicate_event_id"] * 2),
            (fixtures, [ht, self._event("other_id")], [ft, self._ft(self._event("other_id"))], ["duplicate_fixture_quotes"] * 2),
            (fixtures, [ht], [ft, deepcopy(ft)], ["ambiguous_ft_quote"]),
            (fixtures, [self._event(home_team="Manchester Unite")], [self._ft(self._event(home_team="Manchester Unite"))], ["unmatched_fixture"]),
            (fixtures, [self._event(home_team="West Ham United", away_team="Manchester United")], [self._ft(self._event(home_team="West Ham United", away_team="Manchester United"))], ["unmatched_fixture"]),
            (fixtures.assign(league="E1"), [self._event(league="E1")], [self._ft(self._event(league="E1"))], ["unmatched_fixture"]),
            (fixtures, [self._event(event_id="")], [self._ft(self._event(event_id=""))], ["invalid_event_identity"]),
        ]
        for index, (fixture_rows, ht_rows, ft_rows, reasons) in enumerate(cases):
            with self.subTest(case=index):
                accepted, rejected = match_quotes(fixture_rows, pd.DataFrame(ht_rows), pd.DataFrame(ft_rows))
                self.assertTrue(accepted.empty)
                self.assertEqual(rejected.reason.tolist(), reasons)
                self.assertEqual(rejected.source_row.tolist(), list(range(len(ht_rows))))

        # Extra fixture fields cannot affect identity or price selection.
        accepted, rejected = match_quotes(fixtures, pd.DataFrame([ht]), pd.DataFrame([ft]))
        other, other_rejected = match_quotes(fixtures.assign(unused_field="unread"), pd.DataFrame([ht]), pd.DataFrame([ft]))
        pd.testing.assert_frame_equal(accepted, other)
        pd.testing.assert_frame_equal(rejected, other_rejected)
        empty, empty_rejected = match_quotes(fixtures, pd.DataFrame(columns=list(ht)), pd.DataFrame([ft]))
        self.assertTrue(empty.empty)
        self.assertTrue(empty_rejected.empty)


if __name__ == "__main__":
    unittest.main()
