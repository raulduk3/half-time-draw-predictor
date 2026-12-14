"""Fixed raw matches exercise the offline builder and update paths."""

import io
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import features
from src import update_data as update

# The script imports its sibling as ``features`` when it runs from src/.
with patch.dict(sys.modules, {"features": features}):
    from src import build_mega_dataset as builder


class RawMatchTruthTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = self.root / "raw" / "E0"
        self.raw.mkdir(parents=True)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("No network")))
        self.today = self.enterContext(patch.object(update, "date"))
        self.today.today.return_value = date(2024, 2, 1)
        self.matches = pd.DataFrame({
            "Date": ["02/01/2024", "06/01/2024", "10/01/2024"],
            "HomeTeam": ["A", "B", "C"], "AwayTeam": ["B", "C", "A"],
            "HTHG": [0, 2, 1], "HTAG": [0, 1, 1],
            "FTHG": [2, 2, 1], "FTAG": [0, 2, 3],
            "B365H": [2.0, 3.0, 4.0], "B365D": [3.5, 3.0, 3.25],
            "B365A": [4.0, 2.5, 1.9], "PSH": [2.1, 3.2, 4.2],
            "PSD": [3.6, 3.1, 3.3], "PSA": [4.1, 2.6, 1.95],
        })

    def build(self, frame):
        frame.to_csv(self.raw / "2324.csv", index=False)
        real_path = Path

        def local_path(value):
            return self.raw.parent if value == "data/raw_all" else real_path(value)

        with patch.object(builder, "Path", side_effect=local_path):
            return builder.load_and_process_all_data()

    def test_builder_preserves_valid_raw_matches(self):
        # Three valid rows, one null in each required field, one bad date.
        invalid = []
        for name in ("Date", "HomeTeam", "AwayTeam", "HTHG", "HTAG"):
            row = self.matches.iloc[0].copy()
            row[name] = np.nan
            invalid.append(row)
        row = self.matches.iloc[0].copy()
        row["Date"] = "invalid-date"
        invalid.append(row)
        # The second file lacks a required column and must contribute no rows.
        self.matches.drop(columns="HTAG").to_csv(self.raw / "missing.csv", index=False)
        result, stats, _ = self.build(pd.concat([self.matches, pd.DataFrame(invalid)]))
        expected = self.matches.copy()
        expected["Date"] = pd.to_datetime(expected["Date"], format="%d/%m/%Y")
        pd.testing.assert_frame_equal(
            result[expected.columns].reset_index(drop=True), expected,
            check_dtype=False,
        )
        self.assertEqual(result["league"].tolist(), ["E0"] * 3)
        self.assertEqual(result["season"].tolist(), ["2324"] * 3)
        self.assertEqual(stats["loaded_files"], 1)
        self.assertEqual(stats["skipped_files"], 1)
        self.assertEqual(stats["total_matches"], 3)

    def test_incremental_rows_match_builder_rows(self):
        built, _, _ = self.build(self.matches)
        existing = built.iloc[:1].copy()
        existing["ft_only"] = False
        seed = self.root / "history.parquet"
        existing.to_parquet(seed, index=False)
        # One known row, two new rows, one duplicate, one incomplete result.
        feed = pd.concat([self.matches, self.matches.iloc[[1]], self.matches.iloc[[2]]]).copy()
        feed.iloc[-1, feed.columns.get_loc("HTAG")] = np.nan
        payload = feed.to_csv(index=False).encode()
        parsed = update._read_results(payload)
        self.assertEqual(len(parsed), 4)
        cache = self.raw / "2324.csv"
        cache.write_bytes(payload)
        with patch.object(update, "_season_files", return_value=[("E0", "2324", cache)]):
            updated = update.incremental_update(seed)
        self.assertEqual(len(updated), 3)
        self.assertFalse(updated.duplicated(update.MATCH_KEY).any())
        fields = [*update.MATCH_KEY, "HTHG", "HTAG", "FTHG", "FTAG", "y_ht_draw",
                  "B365H", "B365D", "B365A", "PSH", "PSD", "PSA",
                  "log_home_win_odds", "log_draw_odds", "log_away_win_odds"]
        pd.testing.assert_frame_equal(updated[fields], built[fields], check_dtype=False)

    def test_market_features_match_raw_odds(self):
        from src.v4_steps import engineer_market_features

        frame = self.matches.copy()
        frame["AvgH"], frame["AvgD"], frame["AvgA"] = [2.2, 3.3, 4.4], 3.25, 2.75
        frame["BWD"], frame["IWD"], frame["WHD"] = 3.7, [3.2, np.nan, 3.8], 3.4
        original = frame.copy(deep=True)
        result = engineer_market_features(features.transform_odds(frame))
        for source, transformed in [
            ("B365H", "log_home_win_odds"), ("B365D", "log_draw_odds"),
            ("B365A", "log_away_win_odds"), ("PSH", "log_ps_home"),
            ("PSD", "log_ps_draw"), ("PSA", "log_ps_away"),
            ("AvgH", "log_avg_home"), ("AvgD", "log_avg_draw"),
            ("AvgA", "log_avg_away"),
        ]:
            self.assertEqual(result[source].tolist(), frame[source].tolist())
            np.testing.assert_allclose(result[transformed], [math.log(x) for x in frame[source]], atol=1e-12)
        # Independent spreads use all five prices and ignore a missing quote.
        np.testing.assert_allclose(result["odds_spread_draw"], [0.5, 0.7, 0.55], atol=1e-12)
        pd.testing.assert_frame_equal(frame, original)


if __name__ == "__main__":
    unittest.main()
