"""Fixed facts verify candidate input validation and calendar boundaries."""

import unittest

import numpy as np
import pandas as pd

from src.clean_matches import clean_matches, strict_periods


class CleanMatchTests(unittest.TestCase):
    @staticmethod
    def fixture(day="2017-01-01", **changes):
        row = {
            "Date": day, "league": "E0", "HomeTeam": "Home", "AwayTeam": "Away",
            "HTHG": 0, "HTAG": 0, "ft_only": False, "B365H": 2.0,
            "B365D": 3.5, "B365A": 4.0, "y_ht_draw": 1,
        }
        row.update(changes)
        return row

    def test_candidate_inputs_require_complete_scores_and_prices(self):
        good = self.fixture()
        rows = [good, good.copy(), self.fixture("2017-01-02", HTHG=2, HTAG=1, y_ht_draw=0)]
        reasons = {}

        def invalid(reason, **changes):
            day = str((pd.Timestamp("2017-02-01") + pd.Timedelta(days=len(reasons))).date())
            rows.append(self.fixture(day, **changes))
            reasons[len(rows) - 1] = reason

        invalid("invalid_date", Date="bad-date")
        invalid("invalid_identity", HomeTeam=" ")
        invalid("invalid_identity", AwayTeam="Home")
        for column, value in (("HTHG", np.nan), ("HTAG", np.nan), ("HTHG", -1),
                              ("HTAG", 0.5), ("HTHG", np.inf), ("HTHG", "bad")):
            invalid("invalid_half_time_score", **{column: value})
        for value in (True, "True", 1, "1", "1.0"):
            invalid("full_time_proxy", ft_only=value)
        invalid("invalid_proxy_flag", ft_only="unknown")
        invalid("invalid_proxy_flag", ft_only=None)
        for column in ("B365H", "B365D", "B365A"):
            for value in (1, 0, -2, np.inf, np.nan, "bad"):
                invalid("invalid_market_price", **{column: value})
        invalid("invalid_half_time_label", y_ht_draw=0)
        invalid("invalid_half_time_label", y_ht_draw=None)

        # No league wins an ambiguous identity, regardless of score or price.
        cross = len(rows)
        rows.extend([self.fixture("2017-06-01", league="E0"),
                     self.fixture("2017-06-01", league="E1", HTHG=1, y_ht_draw=0)])
        reasons.update({cross: "ambiguous_cross_league", cross + 1: "ambiguous_cross_league"})
        conflict = len(rows)
        rows.extend([self.fixture("2017-07-01"), self.fixture("2017-07-01", B365D=3.6)])
        reasons.update({conflict: "conflicting_duplicate", conflict + 1: "conflicting_duplicate"})
        reasons[1] = "identical_duplicate"
        frame = pd.DataFrame(rows)
        original = frame.copy(deep=True)
        accepted, rejected = clean_matches(frame)
        self.assertEqual(accepted.index.tolist(), [0, 2])
        self.assertEqual(accepted["y_ht_draw"].tolist(), [1, 0])
        self.assertEqual(rejected["reason"].to_dict(), reasons)
        self.assertEqual(len(accepted) + len(rejected), len(frame))
        pd.testing.assert_frame_equal(frame, original)
        again, no_rejects = clean_matches(accepted)
        pd.testing.assert_frame_equal(again, accepted)
        self.assertTrue(no_rejects.empty)
        with self.assertRaisesRegex(ValueError, "HTAG"):
            clean_matches(frame.drop(columns="HTAG"))

        # An absent proxy flag still fails the cleaner. The replay can
        # supply it only after confirmation against one complete raw row.
        from src.experiments import verify_missing_flags
        raw = pd.DataFrame([self.fixture(HomeTeam="Münster")])
        held = raw.assign(ft_only=None, HomeTeam="Münster".encode().decode("latin-1"))
        verified = verify_missing_flags(held, raw)
        self.assertTrue(held.ft_only.isna().all())
        self.assertFalse(verified.ft_only.iloc[0])
        self.assertEqual(verified.HomeTeam.iloc[0], held.HomeTeam.iloc[0])
        self.assertEqual(len(clean_matches(verified)[0]), 1)
        for invalid in (raw.iloc[:0], raw.assign(HTHG=1), raw.assign(HTAG=None),
                        raw.assign(B365A=9), pd.concat([raw, raw])):
            with self.assertRaises(ValueError):
                verify_missing_flags(held, invalid)

        # Source index labels do not replace positional fixture checks.
        duplicate_index = pd.DataFrame([good, good, self.fixture("2017-01-02")], index=[9, 9, 9])
        selected, removed = clean_matches(duplicate_index)
        self.assertEqual(len(selected), 2)
        self.assertEqual(removed["reason"].tolist(), ["identical_duplicate"])

        # Nullable pandas columns must reject absent facts without raising.
        for score_type in ("Int64", "Float64"):
            nullable = pd.DataFrame([
                good,
                self.fixture("2017-01-03", HTHG=pd.NA),
                self.fixture("2017-01-04", HTAG=pd.NA),
                self.fixture("2017-01-05", B365D=pd.NA),
                self.fixture("2017-01-06", y_ht_draw=pd.NA),
                self.fixture("2017-01-07"),
                self.fixture("2017-01-07", HTAG=pd.NA),
                self.fixture("2017-01-08", ft_only=pd.NA),
                self.fixture("2017-01-09", HomeTeam=pd.NA),
            ]).astype({
                "HTHG": score_type, "HTAG": score_type, "y_ht_draw": score_type,
                "B365H": "Float64", "B365D": "Float64", "B365A": "Float64",
                "ft_only": "boolean", "league": "string", "HomeTeam": "string",
                "AwayTeam": "string",
            })
            original = nullable.copy(deep=True)
            with self.subTest(score_type=score_type):
                selected, removed = clean_matches(nullable)
                self.assertEqual(selected.index.tolist(), [0])
                self.assertEqual(removed["reason"].to_dict(), {
                    1: "invalid_half_time_score", 2: "invalid_half_time_score",
                    3: "invalid_market_price", 4: "invalid_half_time_label",
                    5: "conflicting_duplicate", 6: "conflicting_duplicate",
                    7: "invalid_proxy_flag", 8: "invalid_identity",
                })
                pd.testing.assert_frame_equal(nullable, original)

    def test_candidate_periods_have_disjoint_dates(self):
        rows = [self.fixture(day) for day in [
            "2018-08-18 23:59", "2018-08-19 00:00", "2018-08-19 20:00",
            "2022-04-29", "2022-04-30 00:00", "2022-04-30 20:00", "2022-05-01",
        ]]
        frame = pd.DataFrame(rows, index=[20, 22, 24, 26, 28, 30, 32])
        original = frame.copy(deep=True)
        train, validation, test = strict_periods(frame, "2018-08-19", "2022-04-30")
        self.assertEqual(train.index.tolist(), [20])
        self.assertEqual(validation.index.tolist(), [22, 24, 26])
        self.assertEqual(test.index.tolist(), [28, 30, 32])
        date_sets = [set(pd.to_datetime(part["Date"], format="mixed").dt.normalize())
                     for part in (train, validation, test)]
        self.assertFalse(date_sets[0] & date_sets[1])
        self.assertFalse(date_sets[1] & date_sets[2])
        self.assertEqual(sum(map(len, (train, validation, test))), len(frame))
        pd.testing.assert_frame_equal(frame, original)

        # Later results, invalid later prices, and same-date test conflicts never
        # enter the independent train-period clean operation.
        changed = frame.copy(deep=True)
        changed.loc[changed.index[1:], "y_ht_draw"] = 0
        changed.loc[changed.index[1:], "B365H"] = np.nan
        changed = pd.concat([changed, changed.iloc[[4]].assign(league="E1")])
        later_train, _, later_test = strict_periods(changed, "2018-08-19", "2022-04-30")
        first_clean, _ = clean_matches(train)
        later_clean, _ = clean_matches(later_train)
        pd.testing.assert_frame_equal(first_clean, later_clean)
        self.assertEqual(later_test.index.tolist(), [28, 30, 32, 28])
        for boundaries in [("bad-date", "2022-04-30"), ("2022-04-30", "2018-08-19"),
                           ("2022-04-30", "2022-04-30")]:
            with self.assertRaises(ValueError):
                strict_periods(frame, *boundaries)
        with self.assertRaises(ValueError):
            strict_periods(frame.assign(Date="bad-date"), "2018-08-19", "2022-04-30")


if __name__ == "__main__":
    unittest.main()
