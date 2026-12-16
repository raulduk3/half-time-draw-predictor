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
