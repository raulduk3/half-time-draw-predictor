import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote_from_bytes
from zoneinfo import ZoneInfo

from src import scan_v4


class ScanTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"ODDS_API_KEY": ""}))

    def cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("sys.argv", ["scan_v4.py", *args]), redirect_stdout(stdout), redirect_stderr(stderr):
            scan_v4.main()
        return stdout.getvalue(), stderr.getvalue()

    def test_live_feed_preserves_division_referee_and_future_kickoffs(self):
        data = (
            "Div,Date,Time,HomeTeam,AwayTeam,Referee,B365H,B365D,B365A\n"
            "E0,14/12/2026,17:59,Hull,Tottenham,A Smith,4,3,2\n"
            "E0,14/12/2026,18:00,Hull,Tottenham,A Smith,4,3,2\n"
            "E0,14/12/2026,20:00,Hull,Tottenham,T Harrington,4.75,3.7,1.73\n"
            "F2,bad,17:00,Sochaux,Montpellier,,3.5,3.1,1.91\n"
        ).encode("utf-8-sig")
        with patch.object(scan_v4, "datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 12, 14, 18, tzinfo=ZoneInfo("Europe/London"))
            fixtures = scan_v4.fetch_fdco_fixtures("data:text/csv," + quote_from_bytes(data))
        self.assertEqual(fixtures, [{
            "home": "Hull", "away": "Tottenham", "league": "E0", "date": "2026-12-14",
            "referee": "T Harrington", "b365h": 4.75, "b365d": 3.7, "b365a": 1.73,
        }])

    def test_feed_uses_one_complete_book_and_accepts_latin1(self):
        data = (
            "Div,Date,HomeTeam,AwayTeam,B365H,B365D,B365A,PSH,PSD,PSA\n"
            "D2,31/12/2099,Preußen Münster,Hannover,2,,4,2.2,3.3,4.4\n"
            "D2,31/12/2099,Kiel,Hannover,2,,4,,3.3,\n"
            "D2,31/12/2099,Kiel,Hannover,2,inf,4,,,\n"
        ).encode("latin1")
        fixtures = scan_v4.fetch_fdco_fixtures("data:text/csv," + quote_from_bytes(data))
        self.assertEqual([(f["home"], f["b365h"], f["b365d"], f["b365a"]) for f in fixtures],
                         [("Preußen Münster", 2.2, 3.3, 4.4)])

    def test_empty_feed_does_not_leak_diagnostics_or_demo_matches(self):
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            output, errors = self.cli("--json")
        self.assertIn("offline", errors)
        self.assertEqual(json.loads(output), [])

    def test_csv_dates_are_json_strings_and_expired_rows_disappear(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matches.csv"
            header = "home,away,b365h,b365d,b365a,league,date\n"
            past = "Everton,Man United,3.7,3.75,1.91,E0,01/01/2000\n"
            path.write_text(header + past + "Hull,Tottenham,4.75,3.7,1.73,E0,2099-03-02\n")
            output, _ = self.cli("--fixtures", str(path), "--show-pass", "--json")
            self.assertEqual([r["date"] for r in json.loads(output)], ["2099-03-02"])
            path.write_text(header + past)
            output, _ = self.cli("--fixtures", str(path), "--json")
            self.assertEqual(json.loads(output), [])

    def test_explicit_demo_stays_offline_and_respects_filters(self):
        with patch.dict(os.environ, {"ODDS_API_KEY": "unused"}), \
             patch("src.odds_api.fetch_all_soccer_ht_odds", side_effect=AssertionError("network")):
            output, _ = self.cli("--demo", "--json", "--show-pass")
            self.assertEqual(len(json.loads(output)), 5)
            output, _ = self.cli("--demo", "--json", "--min-edge", "1")
            self.assertEqual(json.loads(output), [])

    def test_manual_match_excludes_demo_and_respects_text_filters(self):
        args = ("--no-fetch", "--match", "Everton", "Man United", "3.7", "3.75", "1.91", "E0")
        output, _ = self.cli(*args, "--json", "--show-pass")
        self.assertEqual([r["home_team"] for r in json.loads(output)], ["Everton"])
        output, _ = self.cli(*args, "--show-pass")
        self.assertIn("Everton vs Man United", output)
        output, _ = self.cli(*args, "--min-edge", "1")
        self.assertNotIn("Everton vs Man United", output)

    def test_picks_include_league_and_recent_results(self):
        from src.picks import build_picks_report

        data = ("Div,Date,HomeTeam,AwayTeam,B365H,B365D,B365A\n"
                "E0,31/12/2099,Everton,Man United,3.7,3.75,1.91\n").encode("utf-8-sig")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data)):
            picks = build_picks_report(min_edge=-1, top_n=1)
        self.assertEqual(len(picks), 1)
        context = picks[0]["context"]
        self.assertEqual(context["league"]["name"], "Premier League")
        self.assertEqual(len(context["home_recent"]), 5)
        self.assertEqual(len(context["away_recent"]), 5)
        self.assertGreater(context["h2h"]["meetings"], 0)
        json.dumps(picks, allow_nan=False)

    def test_optional_odds_outage_keeps_predictions(self):
        with patch.dict(os.environ, {"ODDS_API_KEY": "unused"}), \
             patch("src.odds_api.fetch_all_soccer_ht_odds", side_effect=OSError("offline")):
            output, errors = self.cli("--match", "Everton", "Man United", "3.7", "3.75", "1.91",
                                      "E0", "--json", "--show-pass")
        self.assertEqual(len(json.loads(output)), 1)
        self.assertIn("offline", errors)
