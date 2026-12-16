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
