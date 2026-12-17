import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src import agent_trial as trial, daily, daily_prices, lineup_feed, lineups


class LineupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "other agent"
        self.enterContext(patch.object(trial, "ROOT", self.root / "paper"))
        self.enterContext(patch.object(lineups, "ROOT", self.root / "checks"))
        self.now = datetime(2026, 12, 17, 19, 5, tzinfo=UTC)
        self.kick = self.now + timedelta(minutes=55)
        self.clock = self.enterContext(patch.object(lineups, "datetime"))
        self.clock.now.return_value = self.now
        self.market = self.enterContext(patch.object(daily, "datetime"))
        self.market.now.return_value = self.now
        self.raw = daily_prices.snapshot("Test | North v South | 2026-12-17", self.kick,
                                         "Test", "https://example.org/offer", [3]*3, [3]*3, self.now)
        self.fetch = self.enterContext(patch.object(daily_prices, "fetch", return_value=([self.raw], [])))
        self.web = self.enterContext(patch.object(daily_prices, "get", side_effect=OSError("offline")))
        self.game = daily.card(self.raw, None, self.now)
        self.sheet = dict(fixture=self.game["fixture"], kickoff=self.game["kickoff"],
                          source="https://example.org/lineups", published_at=self.now.isoformat(),
                          observed_at=self.now.isoformat(),
                          starters={t: [t+str(n) for n in range(11)] for t in ("North", "South")})

    def test_lineup_schedule(self):
        for minutes, expected in ((61, None), (60, "early"), (31, "early"),
                                  (30, "late"), (1, "late"), (0, None), (-1, None)):
            self.assertEqual(lineups.window(self.game, self.kick - timedelta(minutes=minutes)), expected)
        with patch.object(lineups.subprocess, "run", side_effect=OSError("offline")) as run:
            result = lineups.scan("UTC")
            self.assertEqual(len(result["requests"]), 1)
            run.assert_not_called()
            for _ in range(2):
                self.assertEqual(lineups.scan("UTC", "reviewer")["recommendation"], "NO BET")
            self.assertEqual(run.call_count, 1)
            later = self.kick - timedelta(minutes=20)
            self.clock.now.return_value = self.market.now.return_value = later
            self.raw["quotes"][0]["observed_at"] = later.isoformat()
            lineups.scan("UTC", "reviewer")
            self.assertEqual(run.call_count, 2)
            self.raw["quotes"][0]["ht_1x2"][1] = 2
            self.assertEqual(lineups.scan("UTC", "reviewer")["requests"], [])
            self.assertEqual(run.call_count, 2)
        self.assertFalse(trial.ROOT.exists())
        self.raw["quotes"][0]["ht_1x2"][1] = 3
        self.raw["kickoff"] = (later + timedelta(minutes=25)).isoformat()

        def reviewer(argv, **kwargs):
            self.assertEqual(argv, ["reviewer with spaces"])
            request, = json.loads(kwargs["input"])["requests"]
            row = dict(token=request["token"], action="reject", reason="No official team sheet.")
            return subprocess.CompletedProcess(argv, 0, json.dumps(dict(agent="Other", decisions=[row])))

        with patch.object(lineups.subprocess, "run", side_effect=reviewer) as run:
            for _ in range(2):
                result = lineups.scan("UTC", "reviewer with spaces")
                self.assertEqual(result["passes"][0]["reason"], "No official team sheet.")
                self.assertFalse(result["requests"])
            run.assert_called_once()

    def test_lineup_evidence(self):
        lineups.evidence(self.sheet, self.game, self.now)
        players = self.sheet["starters"]
        for change in [dict(fixture="other"), dict(kickoff=self.now.isoformat()),
                       dict(source="file:///local"), dict(published_at=self.kick.isoformat()),
                       dict(observed_at=self.kick.isoformat()),
                       dict(published_at=(self.kick - timedelta(days=1)).isoformat()),
                       dict(starters=dict(players, North=players["South"])),
                       dict(starters=dict(players, North=players["North"][:-1])),
                       dict(starters={"Other": players["North"], "South": players["South"]})]:
            with self.assertRaises(ValueError):
                lineups.evidence(dict(self.sheet, **change), self.game, self.now)
        game = dict(self.game, fixture="E0 | North v South | 2026-12-17")
        sides = [dict(homeAway=side, team=dict(displayName=club),
                      roster=[dict(starter=True, athlete=dict(displayName=p)) for p in players[club]])
                 for side, club in [("away", "South"), ("home", "North")]]
        event = dict(id="12", date=self.kick.isoformat(), status={"type": {"state": "pre"}},
                     competitors=sides)
        schedule = {"events": [dict(event, competitions=[event])]}
        data = dict(header=dict(league={"slug": "eng.1"}, competitions=[event]), rosters=sides)
        self.web.side_effect = None
        self.web.return_value.json.side_effect = [schedule, data, data, data]
        cache = {}
        with patch.object(lineup_feed, "datetime") as clock:
            clock.now.return_value = self.now
            self.assertEqual(lineup_feed.lookup(game, cache)["starters"], players)
            sides[0]["roster"][0]["starter"] = False
            self.assertNotIn("starters", lineup_feed.lookup(game, cache))
            event["status"]["type"]["state"] = "in"
            with self.assertRaises(ValueError):
                lineup_feed.lookup(game, cache)

    def test_lineup_review(self):
        trial.record(self.game, self.now)
        original = {p: p.read_bytes() for p in trial.ROOT.rglob("*.json")}
        token = lineups.scan("UTC")["requests"][0]["token"]
        row = dict(token=token, action="keep", reason="Both teams retained their defensive starters.",
                   against="The market probability is lower.")
        submission = dict(agent="Offline reviewer", decisions=[row])
        with self.assertRaises(ValueError):
            lineups.review(submission, "UTC")
        row["sheet"] = self.sheet
        self.clock.now.return_value = self.now + timedelta(minutes=16)
        with self.assertRaises(ValueError):
            lineups.review(submission, "UTC")
        self.clock.now.return_value = self.now + timedelta(minutes=1)
        self.market.now.return_value = self.now + timedelta(minutes=2)
        quote = self.raw["quotes"][0]
        quote["observed_at"] = self.market.now.return_value.isoformat()
        self.clock.now.side_effect = [self.now + timedelta(minutes=1)] + [self.market.now.return_value]*2
        result = lineups.review(submission, "UTC")
        self.assertEqual(result["recommendation"], "BET")
        self.assertEqual(result["picks"][0]["reason"], row["reason"])
        self.clock.now.side_effect = None
        self.clock.now.return_value = self.market.now.return_value
        with self.assertRaises(ValueError):
            lineups.review(submission, "UTC")
        for field, changed in [("ft_1x2", [3, 3.1, 3]), ("book", "Other"),
                               ("ht_1x2", [3, 3.2, 3]), ("observed_at", self.now.isoformat())]:
            with patch.dict(quote, {field: changed}):
                self.assertEqual(lineups.scan("UTC")["recommendation"], "NO BET")
        self.fetch.return_value = [], ["missing"]
        self.assertEqual(lineups.scan("UTC")["picks"], [])
        self.assertEqual({p: p.read_bytes() for p in trial.ROOT.rglob("*.json")}, original)

    def test_portable_command(self):
        self.root.mkdir(parents=True)
        project = Path(__file__).resolve().parents[1]
        folder = self.root / "different checkout"
        shutil.copytree(project / "src", folder / "src", ignore=shutil.ignore_patterns("__pycache__"))
        command = shutil.copy(project / "half-time", folder)
        env = dict(os.environ, HALF_TIME_HOME=str(self.root / "private"), PYTHONPATH="")
        result = subprocess.run([sys.executable, command, "--report"], cwd=self.root,
                                env=env, check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(result.stdout)["selected"], 0)
        self.assertFalse((folder / "data").exists())
        with patch.dict(sys.modules, {"pandas": None, "src.half_models": None}):
            game = daily_prices.snapshot("D1 | North v South | 2026-12-17", self.kick,
                                         "Test", "https://example.org/offer", [3]*3, [3]*3, self.now)
            panel = daily.card(game, None, self.now)["models"]
            self.assertEqual(set(panel["probabilities"]), {"market", "A"})
        self.fetch.return_value = [], ["offline"]
        result = lineups.scan("UTC")
        self.assertEqual((result["recommendation"], result["errors"]), ("NO BET", ["offline"]))
        self.fetch.return_value = [self.raw], []
        result = lineups.scan("UTC", str(self.root / "missing reviewer"))
        self.assertIn("Reviewer unavailable", result["errors"][0])
        self.assertEqual(result["picks"], [])
