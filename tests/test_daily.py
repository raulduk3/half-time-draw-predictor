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
