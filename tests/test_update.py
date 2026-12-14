import io
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pandas as pd

from src import update_data as update


HEADER = "Date,HomeTeam,AwayTeam,HTHG,HTAG,FTHG,FTAG\n"


class UpdateTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(
            update, RAW_DIR=root, MEGA_PATH=root / "history.parquet",
            LEAGUES={"E0": ("england", "E0")},
        ))
        self.today = self.enterContext(patch.object(update, "date", create=True))
        self.today.today.return_value = date(2026, 12, 14)
        pd.DataFrame({
            "league": ["E0", "E1", "E0"],
            "Date": pd.to_datetime(["2026-02-23", "2026-08-31", "2026-02-21"]),
            "HomeTeam": ["Everton", "Leeds", "MÃ¼nster"],
            "AwayTeam": ["Man United", "Burnley", "Watford"],
        }).to_parquet(update.MEGA_PATH)

    def test_delayed_results_and_season_rollover(self):
        previous = HEADER + (
            "21/02/2026,Münster,Watford,0,0,1,1\n"
            "23/02/2026,Everton,Man United,1,1,1,2\n"
            "23/02/2026,Café,Arsenal,0,0,1,1\n"
            "23/02/2026,Café,Arsenal,0,0,1,1\n"
        )
        current = HEADER + (
            "02/09/2026,Münster,Leeds,1,0,2,1\n"
            "02/09/2026,Man United,Everton,,,,\n"
        )
        feeds = {"2526": previous.encode("latin1"), "2627": current.encode("utf-8-sig")}

        def fetch(request, timeout):
            return io.BytesIO(feeds[request.full_url.split("/")[-2]])

        with patch("urllib.request.urlopen", side_effect=fetch):
            self.assertEqual(update.download_current_season(), 2)
        new = update.find_new_matches().sort_values("Date")
        self.assertEqual(new["HomeTeam"].tolist(), ["Café", "Münster"])
        self.assertEqual(new["Date"].dt.strftime("%F").tolist(), ["2026-02-23", "2026-09-02"])

    def test_reject_bad_feed_without_overwriting_cache(self):
        self.today.today.return_value = date(2026, 6, 30)
        cache = update.RAW_DIR / "E0" / "2526.csv"
        cache.parent.mkdir()
        cache.write_text(HEADER + "01/05/2026,Leeds,Everton,1,1,1,1\n")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b"<html>error</html>")):
            with self.assertRaises(RuntimeError):
                update.download_current_season(force=True)
        self.assertEqual(update.find_new_matches()["HomeTeam"].tolist(), ["Leeds"])
        with patch("urllib.request.urlopen", side_effect=HTTPError("", 304, "", {}, None)):
            self.assertEqual(update.download_current_season(), 0)
