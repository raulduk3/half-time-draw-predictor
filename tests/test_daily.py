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

    def test_today_only(self):
        from datetime import UTC, datetime, timedelta
        from zoneinfo import ZoneInfo
        from src.daily_prices import nesine, sg_prices, today

        now = datetime(2026, 12, 16, 23, tzinfo=UTC)
        zone = ZoneInfo("America/Chicago")
        kick = now + timedelta(hours=3)
        def market(kind, subtype):
            return {"MTID": kind, "MST": subtype, "MS": 1, "MBS": 1,
                    "MSD": 0, "MED": kick.timestamp()*1000,
                    "OCA": [{"N": n, "O": 1.5+n} for n in [2, 1, 3]]}
        game = dict(TYPE=1, GT=1, ESD=kick.timestamp()*1000, ED=kick.timestamp()*1000,
                    HN="A", AN="B", LC=22, MA=[market(1, 1), market(7, 88)])
        data = {"EA": [game], "LA": [{"LID": 22, "N": "Test"}]}
        good, = nesine(data, now, zone)
        self.assertEqual(good["quotes"][0]["ht_1x2"], [2.5, 3.5, 4.5])
        self.assertEqual(today([good], now, zone), ([good], []))
        self.assertFalse(today([good, good], now, zone)[0])
        self.assertEqual(today([good], kick, zone), ([], []))
        self.assertEqual(today([good], now, ZoneInfo("UTC")), ([], []))
        game["MA"][1]["MBS"] = 3
        self.assertIn("restriction", next(nesine(data, now, zone)))
        game["MA"].pop()
        self.assertFalse(today(list(nesine(data, now, zone)), now, zone)[0])
        cells = "".join(f'<div class="table-active py-1 text-center">{name}</div>'
                        f'<div class="col-2 py-1">1.01</div>'
                        f'<div class="col-2 font-weight-bold py-1">{price}</div>'
                        for name, price in [("A", 2), ("Draw", 3), ("B", 4)])
        page = '>01 | 1X2</div>'+cells+'<div class="container mt-3">10 | Halftime 1X2</div>'+cells
        self.assertEqual(sg_prices(page, "A", "B"), [[2, 3, 4], [2, 3, 4]])
        with self.assertRaises(ValueError):
            sg_prices(page, "B", "A")


    def setUp(self):
        from datetime import UTC, datetime, timedelta
        from src.daily import card
        from src.daily_prices import snapshot
        self.now = datetime(2026, 12, 16, 19, tzinfo=UTC)
        self.kick = self.now + timedelta(minutes=30)
        game = snapshot("League | X v Y | 2026-12-16", self.kick, "Test", "https://example.org/test",
                        [3, 3, 3], [3, 3, 3], self.now)
        self.game = card(game, None, self.now)

    def test_named_match(self):
        from math import exp, log
        from src import daily, daily_prices

        def offer(away, price):
            return daily_prices.snapshot(
                f"League | North v {away} | 2026-12-16", self.kick, "Test",
                "https://example.org/test", [3, 3, 3], [3, price, 3], self.now)

        match = offer("Atlético", 3)
        other = offer("South", 2)
        with patch.object(daily_prices, "fetch") as fetch, patch.object(daily, "datetime") as clock:
            clock.now.return_value = self.now
            fetch.return_value = ([other, match], [])
            ambiguous = daily.named_match("North", "UTC")
            self.assertCountEqual(ambiguous["candidates"], [match["fixture"], other["fixture"]])
            self.assertEqual(ambiguous["recommendation"], "NO BET")
            self.assertNotIn("models", ambiguous)
            for query in ("Nor", "South v North"):
                self.assertEqual(daily.named_match(query, "UTC")["candidates"], [])

            result = daily.named_match("NORTH vs Atletico", "UTC")
            self.assertEqual(result["fixture"], match["fixture"])
            # Equal full-time prices give draw odds of 1:2 in Model A's logit.
            a = 1 / (1 + exp(-(.3880941456180672 - .6846015684970469 * log(2))))
            blend = (a + 1 / 3) / 2
            self.assertAlmostEqual(result["models"]["A"]["p"], a)
            self.assertAlmostEqual(result["models"]["market"]["p"], 1 / 3)
            self.assertAlmostEqual(result["probability"], blend)
            self.assertAlmostEqual(result["break_even"], 1 / 3)
            self.assertAlmostEqual(result["expected_return"], 3 * blend - 1)
            self.assertEqual(result["recommendation"], "BET")

            short = daily.named_match("South", "UTC")
            self.assertEqual(short["fixture"], other["fixture"])
            self.assertEqual(short["break_even"], .5)
            self.assertLess(short["expected_return"], 0)
            self.assertEqual(short["recommendation"], "NO BET")

            fetch.return_value = ([other, dict(match, quotes=[])], [])
            missing = daily.named_match("Atlético", "UTC")
            self.assertEqual(missing["fixture"], match["fixture"])
            self.assertEqual(missing["recommendation"], "NO BET")
            self.assertEqual(missing["reason"], "No complete current price pair.")
            self.assertNotIn("probability", missing)

    def test_match_lineups(self):
        from src import daily, daily_prices, lineup_feed

        game = daily_prices.snapshot(
            "UE Conference | North v South | 2026-12-16", self.kick, "Test",
            "https://example.org/test", [3, 3, 3], [3, 3, 3], self.now)
        starters = {club: [f"{club} {i}" for i in range(1, 12)] for club in ("North", "South")}
        # The feed lists the away side first and includes substitutes.
        teams = [{"homeAway": side, "team": {"displayName": name}}
                 for side, name in [("away", "South"), ("home", "North")]]
        schedule = {"events": [{"id": "123", "date": game["kickoff"],
                                "competitions": [{"competitors": teams}]}]}
        event = {"id": "123", "date": game["kickoff"], "status": {"type": {"state": "pre"}}}
        rosters = []
        for team in teams:
            names = starters[team["team"]["displayName"]]
            players = [{"starter": True, "athlete": {"displayName": name}} for name in names]
            players.append({"starter": False, "athlete": {"displayName": "Substitute"}})
            rosters.append(dict(team, roster=players))
        summary = {"header": {"league": {"slug": "uefa.europa.conf"}, "competitions": [event]},
                   "rosters": rosters}

        with (patch.object(daily_prices, "fetch", return_value=([game], [])),
              patch.object(daily_prices, "get") as get,
              patch.object(daily, "datetime") as clock,
              patch.object(lineup_feed, "datetime") as feed_clock):
            clock.now.return_value = feed_clock.now.return_value = self.now
            get.return_value.json.side_effect = [schedule, summary]
            full = daily.named_match("North v South", "UTC")
            lead = full["lineups"]
            self.assertEqual(lead["starters"], starters)
            self.assertEqual(lead["status"], "Verify against a dated official team sheet")
            self.assertEqual(lead["observed_at"], self.now.isoformat())
            self.assertTrue(lead["source"].endswith("/summary?event=123"))

            get.return_value.json.side_effect = [schedule, dict(summary, rosters=[teams[0], rosters[1]])]
            missing = daily.named_match("North v South", "UTC")
            self.assertEqual(missing["lineups"]["status"], "Starters unavailable")
            self.assertNotIn("starters", missing["lineups"])
            self.assertEqual(missing["models"], full["models"])
            self.assertEqual(missing["probability"], full["probability"])
            self.assertEqual(missing["recommendation"], full["recommendation"])

            # A pre-match status cannot override the actual time of receipt.
            get.return_value.json.side_effect = [schedule, summary]
            feed_clock.now.return_value = self.kick
            with self.assertRaisesRegex(ValueError, "has started"):
                lineup_feed.lookup(game)

    def test_card(self):
        from src.daily import fixture_id
        from src.prematch import candidate_a
        game = self.game
        self.assertEqual(game["id"], fixture_id("League | X v Y | 2026-12-16"))
        self.assertEqual(len(game["id"]), 20)
        self.assertEqual((game["price"], game["break_even"]), (3, 1 / 3))
        self.assertAlmostEqual(game["models"]["probabilities"]["market"], 1 / 3)
        self.assertAlmostEqual(game["models"]["probabilities"]["A"], candidate_a([3, 3, 3]))
        self.assertIsNone(game["restriction"])
        self.assertFalse(set(game) & {"selected", "recommendation", "gross_edge"})

    def test_scores(self):
        import json
        from pathlib import Path
        import tempfile
        from src import research

        config = research.settings()
        self.assertEqual(config, {"top": 3, "weights": {"default": 1.0}})
        other = {"quote": dict(self.game["quote"], book="Other", ht_1x2=[3.5, 2.2, 3.5])}
        wide = dict(self.game, id="b" * 20, alternatives=[other])
        row = research.score(wide, config["weights"])
        values = {name: m["p"] for name, m in row["models"].items()}
        self.assertEqual(set(values), {"A", "market", "market:Other"})
        self.assertAlmostEqual(values["market:Other"], (1/2.2) / (1/2.2 + 2/3.5))
        self.assertAlmostEqual(row["probability"], sum(values.values()) / 3)
        self.assertAlmostEqual(row["expected_return"], row["probability"] * 3 - 1)
        self.assertAlmostEqual(row["spread"], max(values.values()) - min(values.values()))
        self.assertTrue(row["models"]["market"]["same_book"])
        self.assertFalse(row["models"]["A"]["same_book"])
        self.assertEqual(row["clear"], ["A", "market:Other"])
        only_a = research.score(self.game, {"default": 0, "A": 2})
        self.assertAlmostEqual(only_a["probability"], values["A"])
        empty = research.score(self.game, {"default": 0})
        self.assertIsNone(empty["expected_return"])
        self.assertEqual(research.picks([empty], 3), {"best_value": [], "most_likely": []})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            for bad in [dict(config, top=0), dict(config, weights={"A": 1}), dict(config, extra=1),
                        dict(config, weights={"default": -1}), dict(config, top=1.5)]:
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    research.settings(path)
            path.write_text(json.dumps(dict(config, top=1)))
            with patch.dict("os.environ", {"HALF_TIME_RESEARCH": str(path)}):
                self.assertEqual(research.settings()["top"], 1)
        with self.assertRaises(ValueError):
            research.estimates(dict(self.game, models={"probabilities": {"A": 1.5}, "notes": []}))

    def test_board_picks(self):
        from datetime import timedelta
        from src import daily, daily_prices

        def game(club, ht, ft=(3, 3, 3), observed=None):
            return daily_prices.snapshot(
                f"League | {club} v Visitors | 2026-12-16", self.kick, "Example Book",
                "https://example.org/price", list(ft), list(ht), observed or self.now)

        games = [game("Value", [3.4, 3.2, 3.4]), game("Likely", [4, 2.2, 4], ft=(3, 2.6, 3)),
                 dict(game("Excluded", [3, 5, 3]), restriction="Multiple selections"),
                 dict(game("Exchange", [3, 6, 3]), exchange=True, restriction="Reference only"),
                 game("Stale", [3, 9, 3], observed=self.now - timedelta(minutes=20))]
        with patch.object(daily_prices, "fetch", return_value=(games, [])), \
                patch.object(daily, "datetime") as clock:
            clock.now.return_value = self.now
            board = daily.board("America/Chicago")
        names = lambda rows: [r["fixture"].split(" | ")[1] for r in rows]
        self.assertEqual(names(board["best_value"]), ["Value v Visitors", "Likely v Visitors"])
        self.assertEqual(names(board["most_likely"]), ["Likely v Visitors", "Value v Visitors"])
        self.assertEqual(names(board["games"]), names(board["best_value"]))
        self.assertGreater(board["best_value"][0]["expected_return"], board["best_value"][1]["expected_return"])
        self.assertGreater(board["most_likely"][0]["probability"], board["most_likely"][1]["probability"])
        self.assertEqual(len(board["restricted"]), 1)
        self.assertEqual(len(board["exchanges"]), 1)
        self.assertNotIn("Stale v Visitors", names(board["games"]))
        self.assertEqual(board["settings"]["top"], 3)
        self.assertEqual(board["errors"], [])
        self.assertFalse({"recommendation", "picks", "paper_review"} & set(board))
        self.assertIsNone(board["window_minutes"])
        with patch.object(daily_prices, "fetch", return_value=(games, [])), \
                patch.object(daily, "datetime") as clock:
            clock.now.return_value = self.now
            soon = daily.board("America/Chicago", timedelta(minutes=10))
        self.assertEqual((soon["games"], soon["best_value"], soon["window_minutes"]), ([], [], 10))

    def test_portable_command(self):
        import os
        from pathlib import Path
        import shutil
        import subprocess
        import sys
        import tempfile
        from src import daily, daily_prices

        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "different checkout"
            shutil.copytree(project / "src", folder / "src", ignore=shutil.ignore_patterns("__pycache__"))
            command = shutil.copy(project / "half-time", folder)
            env = dict(os.environ, PYTHONPATH="")
            result = subprocess.run([sys.executable, command, "--help"], cwd=root, env=env,
                                    check=True, capture_output=True, text=True)
            self.assertIn("best half-time draw bets", result.stdout)
            self.assertFalse((folder / "data").exists())
        with patch.dict(sys.modules, {"pandas": None, "src.half_models": None}):
            game = daily_prices.snapshot("D1 | North v South | 2026-12-17", self.kick,
                                         "Test", "https://example.org/offer", [3]*3, [3]*3, self.now)
            panel = daily.card(game, None, self.now)["models"]
            self.assertEqual(set(panel["probabilities"]), {"market", "A"})
