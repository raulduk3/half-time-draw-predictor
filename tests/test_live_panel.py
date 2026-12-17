from datetime import timedelta
import unittest

from src import live_teams
from src.prematch import assess, instant


class LivePanelTests(unittest.TestCase):
    def test_live_source(self):
        now = instant("2026-12-01T13:00Z")
        match = dict(id=7, kickoff_time="2026-12-01T15:00Z", team_h=1, team_a=2, started=False,
                     finished=False, provisional_start_time=False)
        feed = dict(teams=[dict(id=1, name="North"), dict(id=2, name="South")],
                    elements=[dict(team=1, status="i", news_added="2026-11-30T12:00Z", news="Out",
                                   web_name="Forward", element_type=4),
                              dict(team=2, status="a", element_type=2)])
        news = live_teams.fixture_news(7, [match], feed, now)
        quote = dict(fixture=news["fixture"], book="Test", observed_at=now.isoformat(),
                     source="https://example.org/price", ht_1x2=[2, 3, 4])
        snapshot = dict(fixture=news["fixture"], kickoff=match["kickoff_time"], quotes=[quote])
        self.assertEqual(len(assess(live_teams.attach(snapshot, news), now)["context"]), 1)
        with self.assertRaises(ValueError):
            live_teams.attach(dict(snapshot, fixture="other"), news)
        with self.assertRaises(ValueError):
            live_teams.fixture_news(7, [match], feed, now + timedelta(hours=2))
        with self.assertRaises(ValueError):
            live_teams.fixture_news(7, [dict(match, started=True)], feed, now)
        with self.assertRaises(ValueError):
            assess(live_teams.attach(snapshot, news), now - timedelta(minutes=5))

        players = [dict(id=i, element_type=4, team=1 if i < 12 else 2, web_name=str(i))
                   for i in range(1, 25)]
        calendar = [dict(match, finished=True, event=n, id=n, kickoff_time=f"2026-11-{n:02d}T15:00Z")
                    for n in range(1, 6)]
        # A current fixture must never cause a call for its gameweek's player statistics.
        calendar.append(dict(match, event=6, finished=True))
        def load_round(n):
            self.assertIn(n, range(1, 6))
            return {"elements": [dict(id=i, stats={"starts": 1}, explain=[{"fixture": n}])
                                 for i in range(1, 23)]}
        news["prior"] = live_teams.recent_starters(dict(match, event=6), calendar,
                                                    {"elements": players}, now, load_round)
        news["squad_ids"] = dict(home=list(range(1, 12)), away=list(range(12, 25)))
        sheet = dict(fixture=news["fixture"], source="https://example.org/club",
                     observed_at=now.isoformat(), published_at=now.isoformat(),
                     home=list(range(1, 12)), away=list(range(13, 24)))
        changes = live_teams.compare_sheet(sheet, news, now)
        self.assertEqual(changes["features"]["absent_attack"], 1)
        with self.assertRaises(ValueError):
            live_teams.compare_sheet(sheet, news, now - timedelta(minutes=1))
        with self.assertRaises(ValueError):
            live_teams.compare_sheet(dict(sheet, away=[12] * 11), news, now)

        from src.live_prices import snapshot as prices
        ticker, full = "KXEPL1H-ABC", "KXEPLGAME-ABC"
        details = dict(main_game_event_ticker=full, status="not_started", league="EPL",
                       home_team_id=1, tie_id=2, away_team_id=3)
        game = dict(details=details, start_date=match["kickoff_time"], related_event_tickers=[ticker, full])
        markets = [dict(event_ticker=event, custom_strike={"soccer_team": i}, status="active",
                        yes_sub_title=name + (" 1st Half" if event == ticker else ""),
                        yes_ask_dollars=i / 10, yes_ask_size_fp=20, open_time="2026-12-01T09:00Z")
                   for event in [ticker, full] for i, name in enumerate(["North", "Tie", "South"], 1)]
        args = ("https://example.org", now)
        observed = prices(game, ticker, markets[::-1], *args)
        self.assertEqual(observed["quotes"][0]["ht_1x2"], [10, 5, 1 / .3])
        with self.assertRaises(ValueError):
            prices(game, ticker, markets[:-1], *args)
        markets[0]["event_ticker"] = "other"
        with self.assertRaises(ValueError):
            prices(game, ticker, markets, *args)

    def test_model_panel(self):
        from unittest.mock import patch
        from src import model_panel as panel
        sample = dict(fixture="E0 | North v South | 2026-12-01", kickoff="2026-12-01T15:00Z",
                      as_of="2026-12-01T14:00Z", ht_draw=.43, book="bet365",
                      stage3_a_reference={"ht_draw": .41},
                      quotes=[dict(ft_1x2=[2, 3, 4], observed_at="2026-12-01T14:00Z")])
        with patch.object(panel, "legacy", side_effect=ValueError("stale")) as old, \
             patch.object(panel, "stage_three", return_value={"B": .4, "C": .4, "D": .4}) as stage:
            replay = panel.diagnostic(sample, replay=True)
            old.assert_not_called()
            stage.assert_not_called()
            self.assertEqual(set(replay["probabilities"]), {"market", "A"})
            result = panel.diagnostic(sample)
            self.assertIn("B", result["probabilities"])
            self.assertNotIn("V4_B", result["probabilities"])
            self.assertIn("stale", result["notes"][0])
            self.assertIsNone(panel.identify(dict(sample, fixture="E0 | North v South | 2026-12-02")))

    def test_bet_decision(self):
        from src.model_panel import decision
        prices = {"market": .4, "calibrated": .4, "A": .4, "B": .4, "V4_B": .99}
        for odds in (2, 4):
            result = decision({"probabilities": prices}, odds)
            self.assertAlmostEqual(result["research_blend"], .4)
            self.assertEqual(result["gross_break_even"], 1 / odds)
            self.assertEqual(result["recommendation"], "NO BET")
            self.assertNotIn("V4_B", result["weights"])
        del prices["B"]
        self.assertIsNone(decision({"probabilities": prices}, 4)["research_blend"])
        for bad in (1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                decision({"probabilities": prices}, bad)
