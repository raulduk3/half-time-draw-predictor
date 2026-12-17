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

    def test_daily_ranking(self):
        from src.agent_trial import baseline, rank
        from src import daily
        from math import exp
        # Equal full-time prices give a draw logit of log(1/2).
        p = 1 / (1 + exp(-(.3880941456180672 - .6846015684970469 * .6931471805599453)))
        a, b = [dict(id=str(price), **baseline([3, price, 3], [3, 3, 3])) for price in (2, 3)]
        self.assertAlmostEqual(a["stage3_a"], p)
        self.assertAlmostEqual(b["market"], 1/3)
        self.assertEqual(a["break_even"], .5)
        self.assertFalse(a["selected"])
        self.assertTrue(b["selected"])
        self.assertEqual(rank([a, b]), [b, a])
        with self.assertRaises(ValueError):
            rank([a, a])
        with self.assertRaises(ValueError):
            baseline([3, 2, 4], [3, 1, 3])
        snapshot = {"fixture": self.game["fixture"], "kickoff": self.game["kickoff"],
                    "quotes": [self.game["quote"]]}
        with patch.object(daily.daily_prices, "fetch", return_value=([snapshot], [])), \
                patch.object(daily, "datetime") as clock:
            clock.now.return_value = self.now
            board = daily.board("America/Chicago")
            self.assertEqual(board["paper_review"], [self.game])
            self.assertEqual(board["recommendation"], "NO BET")
            daily.trial.review(self.review, self.now)
            self.assertEqual(daily.board("America/Chicago")["paper_review"], [])
            self.assertEqual(daily.trial.report()["selected"], 1)

    def test_paired_agent_returns(self):
        from src.agent_trial import comparison
        rows = [dict(id=str(i), kickoff=f"2026-12-{17+i}T15:00:00Z", action=action,
                     price=price, draw=win) for i, (action, price, win) in enumerate([
                         ("keep", 2.5, True), ("reject", 2., False), ("reject", 3., True)])]
        result = comparison(rows)
        self.assertEqual(result["stage3_net"], 2.5)
        self.assertEqual(result["agent_net"], 1.5)
        self.assertEqual(result["difference"], -1)
        self.assertAlmostEqual(result["agent_stress"], 1.47)
        self.assertAlmostEqual(result["stage3_stress"], 2.43)
        self.assertEqual(result["rejected_winners"], 1)
        self.assertEqual(result["intervals_95"]["net_delta"], [-6., 3.])
        self.assertEqual(comparison([])["settled"], 0)
        self.assertIsNone(comparison(rows[:1])["intervals_95"]["net_delta"])
        with self.assertRaises(ValueError):
            comparison(rows + rows)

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
        import tempfile
        from pathlib import Path
        from datetime import UTC, datetime, timedelta
        from src import agent_trial as trial
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch.object(trial, "ROOT", Path(folder.name)))
        self.now = datetime(2026, 12, 16, 19, tzinfo=UTC)
        from src.daily import card
        from src.daily_prices import snapshot
        game = snapshot("League | X v Y | 2026-12-16", self.now + timedelta(minutes=30),
                        "Test", "https://example.org/test", [3, 3, 3], [3, 3, 3], self.now)
        self.game = card(game, None, self.now)
        self.review = dict(agent="agent v1", decisions=[
            dict(id=self.game["id"], action="reject", reason="Both team estimates fall short")])

    def test_research_ranking(self):
        import json
        from pathlib import Path
        import tempfile
        from src import research

        config = research.settings()
        self.assertEqual(config, {"rank_by": "blend_edge", "top": 5, "weights": {"default": 1.0}})
        other = {"quote": dict(self.game["quote"], book="Other", ht_1x2=[3.5, 2.2, 3.5])}
        wide = dict(self.game, id="b" * 20, alternatives=[other])
        rows = research.rank([self.game, wide], dict(config, top=1))
        self.assertEqual([r["id"] for r in rows], [wide["id"], self.game["id"]])
        first, second = rows
        self.assertEqual((first["rank"], first["research"], second["research"]), (1, True, False))
        self.assertAlmostEqual(first["models"]["market:Other"]["p"], (1/2.2) / (1/2.2 + 2/3.5))
        self.assertTrue(first["models"]["market"]["same_book"])
        self.assertFalse(first["models"]["A"]["same_book"])
        self.assertEqual(first["count"], second["count"] + 1)
        values = {name: m["p"] for name, m in second["models"].items()}
        self.assertAlmostEqual(second["blend"], sum(values.values()) / len(values))
        self.assertAlmostEqual(second["blend_edge"], second["blend"] * 3 - 1)
        self.assertEqual(second["best"], "A")
        self.assertEqual(second["clear"], ["A"])
        # Only Stage 3 A counts when every other weight is zero.
        only_a = research.score(self.game, {"default": 0, "A": 2})
        self.assertAlmostEqual(only_a["blend"], self.game["stage3_a"])
        self.assertIsNone(research.score(self.game, {"default": 0})["blend_edge"])
        for rule in ("spread", "best_edge"):
            self.assertEqual(research.rank([self.game, wide], dict(config, rank_by=rule))[0]["id"], wide["id"])
        self.assertEqual(first["best"], "A")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "research.json"
            for bad in [dict(config, rank_by="price"), dict(config, top=-1), dict(config, weights={"A": 1}),
                        dict(config, weights={"default": -1}), dict(config, extra=1)]:
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    research.settings(path)
            path.write_text(json.dumps(dict(config, top=2)))
            with patch.dict("os.environ", {"HALF_TIME_RESEARCH": str(path)}):
                self.assertEqual(research.settings()["top"], 2)
        with self.assertRaises(ValueError):
            research.estimates(dict(self.game, models={"probabilities": {"A": 1.5}}))

    def test_model_panel(self):
        from datetime import timedelta
        from src import agent_trial as trial, daily, daily_prices

        def game(club, price):
            return daily_prices.snapshot(
                f"League | {club} v Visitors | 2026-12-16", self.now + timedelta(minutes=30),
                "Example Book", "https://example.org/price", [3, 3, 3], [3, price, 3], self.now)

        games = [game("North", 3), game("Below", 2), dict(game("Excluded", 5), restriction="Multiple selections")]
        with patch.object(daily_prices, "fetch", return_value=(games, [])), \
                patch.object(daily, "datetime") as clock:
            clock.now.return_value = self.now
            board = daily.board("America/Chicago")
        self.assertEqual(len(board["research"]), 2)
        self.assertEqual(board["research"][0]["fixture"], "League | North v Visitors | 2026-12-16")
        self.assertEqual(board["research_settings"]["rank_by"], "blend_edge")
        self.assertEqual(len(list((trial.ROOT / "panel").glob("*.json"))), 3)
        self.assertEqual(len(list((trial.ROOT / "forecasts").glob("*.json"))), 1)
        with self.assertRaises(ValueError):
            trial.observe(dict(self.game, result=1), self.now)
        with self.assertRaises(ValueError):
            trial.observe(self.game, self.now + timedelta(minutes=16))
        later = self.now + timedelta(hours=3)
        pending = trial.due(later)
        self.assertEqual(len(pending), 3)
        scores = {"North": [0, 0], "Below": [1, 0], "Excluded": [2, 2]}
        trial.settle([dict(row, status="final", source="https://example.org/result",
                           ht=next(v for k, v in scores.items() if k in row["fixture"]))
                      for row in pending], later)
        self.assertEqual(trial.due(later), [])
        result = trial.report()
        self.assertEqual(result["selected"], 1)
        panel = result["model_scores"]
        self.assertEqual(panel["settled_games"], 3)
        market = panel["models"]["market"]
        # The excluded offer has a book under 100%, so its own market clears 5.00 once: +4 units.
        self.assertEqual((market["games"], market["paper_bets"], market["paper_units"]), (3, 1, 4.))
        self.assertAlmostEqual(market["draw_rate"], 2 / 3)
        stage3 = panel["models"]["A"]
        # Stage 3 A clears 3.00 and 5.00, and both halves end level: +2 and +4 units.
        self.assertEqual((stage3["paper_bets"], stage3["paper_units"]), (2, 6.))
        self.assertIn("blend", panel["models"])
        path = next((trial.ROOT / "panel").glob("*.json"))
        path.write_text(path.read_text().replace("Visitors", "Guests"))
        with self.assertRaises(ValueError):
            trial.report()

    def test_agent_veto(self):
        from datetime import timedelta
        from src import agent_trial as trial
        trial.record(self.game, self.now)
        decision, = self.review["decisions"]
        for bad in [dict(action="add"), dict(reason=" "), dict(id="b"*20), dict(price=5)]:
            with self.assertRaises(ValueError):
                trial.review(dict(self.review, decisions=[{**decision, **bad}]), self.now)
        for minutes in (-1, 16, 30):
            with self.assertRaises(ValueError):
                trial.review(self.review, self.now + timedelta(minutes=minutes))
        late = dict(fixture=self.game["fixture"], published_at=self.now.isoformat(),
                    observed_at=self.game["kickoff"], source="https://example.org/news",
                    kind="lineup", text="Unavailable")
        with self.assertRaises(ValueError):
            trial.review(dict(self.review, facts={decision["id"]: [late]}), self.now)
        self.assertEqual(trial.review(self.review, self.now)["kept"], [])
        with self.assertRaises(ValueError):
            trial.review(self.review, self.now)

    def test_sealed_agent_trial(self):
        from datetime import timedelta
        from src import agent_trial as trial
        with self.assertRaises(ValueError):
            trial.record(self.game, self.now - timedelta(days=7))
        with self.assertRaises(ValueError):
            trial.record(dict(self.game, observed_at="2026-01-01T00:00:00Z"), self.now)
        trial.record(self.game, self.now)
        with self.assertRaises(ValueError):
            trial.record(dict(self.game, result=1), self.now)
        self.assertEqual(trial.record(dict(self.game, price=10), self.now), self.game)
        trial.review(self.review, self.now)
        later = self.now + timedelta(hours=3)
        self.assertEqual(trial.report()["settled"], 0)
        goal = dict(trial.due(later)[0], status="final", source="https://example.org/result", ht=[1, 0])
        for bad in [dict(ht=[1, None]), dict(fixture="another"), dict(status="live"), dict(ft=[2, 0])]:
            with self.assertRaises(ValueError):
                trial.settle([{**goal, **bad}], later)
        with self.assertRaises(ValueError):
            trial.settle([goal], self.now)
        trial.settle([goal], later)
        self.assertEqual(trial.report()["difference"], 1)
        with self.assertRaises(ValueError):
            trial.settle([goal], later)
        path = next((trial.ROOT / "forecasts").glob("*.json"))
        path.write_text(path.read_text().replace("X v Y", "X v Z"))
        with self.assertRaises(ValueError):
            trial.report()

    def test_daily_picks(self):
        from datetime import timedelta
        from src import agent_trial as trial, daily, daily_prices

        def game(club, price):
            return daily_prices.snapshot(
                f"League | {club} v Visitors | 2026-12-16", self.now + timedelta(minutes=30),
                "Example Book", "https://example.org/price", [3, 3, 3], [3, price, 3], self.now)

        games = [game("North", 2.5), game("West", 3), game("South", 2.7), game("Below", 2),
                 dict(game("Excluded", 5), restriction="Multiple selections"),
                 dict(game("Exchange", 6), exchange=True, restriction="Reference only")]
        with patch.object(daily_prices, "fetch", return_value=(games, [])), \
                patch.object(daily, "datetime") as clock:
            clock.now.return_value = self.now
            before = daily.board("America/Chicago")
            self.assertEqual(before["recommendation"], "NO BET")
            self.assertEqual(before["picks"], [])
            high, middle, low = before["paper_review"]
            games[0] = game("North", 2.4)
            self.assertEqual([g["id"] for g in daily.board("America/Chicago")["paper_review"]],
                             [high["id"], middle["id"]])
            games[0] = game("North", 2.5)
            decisions = [
                dict(id=low["id"], action="keep", reason="Both venue estimates clear 40%."),
                dict(id=high["id"], action="reject", reason="The other quotes contradict this price."),
                dict(id=middle["id"], action="keep", reason="The direct price supports a level half.")]
            result = trial.review(dict(agent="offline", decisions=decisions), self.now)
            after = daily.board("America/Chicago")
            for output in (result, after):
                self.assertEqual(output["recommendation"], "BET")
                self.assertEqual([x["fixture"] for x in output["picks"]],
                                 ["League | South v Visitors | 2026-12-16", "League | North v Visitors | 2026-12-16"])
                pick = output["picks"][1]
                self.assertEqual(pick["recommendation"], "BET")
                self.assertEqual(pick["bet"], "Half-time draw")
                self.assertEqual(pick["kickoff"], "2026-12-16T19:30:00+00:00")
                self.assertEqual((pick["book"], pick["price"], pick["break_even"]), ("Example Book", 2.5, .4))
                self.assertEqual(pick["reason"], "Both venue estimates clear 40%.")
                self.assertEqual(pick["source"], "https://example.org/price")
                self.assertGreater(pick["stage3_a"], pick["break_even"])
                rejected, = output["passes"]
                self.assertEqual(rejected["recommendation"], "NO BET")
                self.assertEqual(rejected["fixture"], "League | West v Visitors | 2026-12-16")
                self.assertEqual(rejected["reason"], "The other quotes contradict this price.")
            self.assertEqual([g["recommendation"] for g in after["ranked"]],
                             ["NO BET", "BET", "BET", "NO BET"])

            # Old paper reviews had no real-money decision. Do not upgrade them on a later scan.
            path = trial.ROOT / "reviews" / (middle["id"] + ".json")
            old = trial.read(path)
            old.pop("recommendation")
            path.unlink()
            trial.seal(path, old)
            self.assertEqual([g["id"] for g in daily.board("America/Chicago")["picks"]], [low["id"]])

            # One price still clears the threshold but differs from the reviewed price.
            games[0], games[2] = game("North", 2.4), game("South", 1.8)
            changed = daily.board("America/Chicago")
            self.assertEqual(changed["picks"], [])
            self.assertEqual(changed["recommendation"], "NO BET")
            self.assertEqual(trial.report()["selected"], 3)
            clock.now.return_value = self.now + timedelta(minutes=30)
            self.assertEqual(daily.board("America/Chicago")["picks"], [])
