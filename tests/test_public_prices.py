"""Offline examples for the daily football price feeds."""

from datetime import UTC, datetime, timedelta
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src import daily_prices as prices, live_prices, poly_prices, stake_prices


class PublicPrices(unittest.TestCase):
    now = datetime(2026, 12, 17, 18, tzinfo=UTC)
    kick = now + timedelta(hours=2)
    zone = ZoneInfo("America/Chicago")

    def test_public_source_markets(self):
        def market(kind, label, odds):
            outcomes = [dict(extId=str(n), name=name, odds=price, active=True, playable=True)
                        for n, (name, price) in enumerate(zip(["North", "empate", "South"], odds), 1)]
            return dict(templateExtId=kind, extId=kind, name=label, provider="betradar",
                        status="active", specifiers="", outcomes=outcomes[::-1])

        ft = market("1", "1x2", [2, 4, 5])
        ht = market("60", "1º Mitad - 1x2", [3, 2.25, 4])

        def read(*markets):
            game = {"groups": [{"templates": [{"markets": markets}]}]}
            return stake_prices._prices(game, "North", "South")

        self.assertEqual(read(ht, ft, ft), [[2, 4, 5], [3, 2.25, 4]])
        for other in [dict(ht, name="1x2"), dict(ht, status="closed"), dict(ht, extId="1"),
                      dict(ht, specifiers="period=2"), dict(ht, outcomes=ht["outcomes"][1:])]:
            with self.subTest(market=other), self.assertRaises(ValueError):
                read(ft, other)
        with self.assertRaises(ValueError):
            read(ft, ht, market("60", "1º Mitad - 1x2", [3, 2.6, 4]))

        # Polymarket links a child event to its parent. The two sets of YES asks differ.
        kick = self.kick.isoformat()
        common = dict(active=True, closed=False, archived=False, endDate=kick)
        title = "North vs. South"
        event = dict(common, id="10", slug="match", gameId="42", title=title, startTime=kick,
                     sport={"name": "Cup"}, teams=[
                         dict(ordering=side, id=code, abbreviation=code, name=name)
                         for side, code, name in [("away", "s", "South"), ("home", "n", "North")]])
        child = dict(common, id="11", parentEventId=10, gameId="42", slug="match-halftime-result",
                     title=title+" - Halftime Result", startTime=kick)

        def leg(parent, code, label, ask):
            slug = parent["slug"] + "-" + code
            return dict(common, id=slug, slug=slug, events=[parent] if parent is child else [],
                        sportsMarketType="soccer_halftime_result" if parent is child else "moneyline",
                        groupItemTitle=label, gameStartTime=kick, startDate=self.now.isoformat(),
                        acceptingOrders=True, outcomes='["Yes", "No"]', bestAsk=ask)

        event["markets"] = [leg(event, "s", "South", .2), leg(event, "n", "North", .5),
                            leg(event, "draw", "Draw (North vs. South)", .25)]
        halves = [leg(child, "draw", "Draw", .4), leg(child, "away", "South", .25),
                  leg(child, "home", "North", .2)]
        game = poly_prices._game(event, halves, self.now, self.kick + timedelta(hours=1))
        self.assertEqual(game["quotes"][0]["ft_1x2"], [2, 4, 5])
        self.assertEqual(game["quotes"][0]["ht_1x2"], [5, 2.5, 4])
        self.assertTrue(game["exchange"] and game["restriction"])
        for change in [dict(gameId="other"), dict(parentEventId=99), dict(startTime=self.now.isoformat())]:
            with self.subTest(change=change), patch.dict(child, change), self.assertRaises(ValueError):
                poly_prices._game(event, halves, self.now, self.kick + timedelta(hours=1))

        # Kalshi must obtain all six legs from one response, in either order.
        half, full = "KXCUP1H-ABC", "KXCUPGAME-ABC"
        details = dict(main_game_event_ticker=full, league="Cup", status="not_started",
                       home_team_id=1, tie_id=2, away_team_id=3)
        match = dict(details=details, title=title, start_date=kick, related_event_tickers=[half, full])
        legs = [dict(event_ticker=key, ticker=key+"-"+code, custom_strike={"soccer_team": i},
                     yes_sub_title=name + (" 1st Half" if key == half else ""), status="active",
                     open_time=self.now.isoformat(), yes_ask_dollars=ask, yes_ask_size_fp=10)
                for key, asks in [(half, [.2, .4, .25]), (full, [.5, .25, .2])]
                for i, (code, name, ask) in enumerate(zip(["N", "TIE", "S"], ["North", "Tie", "South"], asks), 1)]
        with patch.object(live_prices, "datetime", wraps=datetime) as clock, \
                patch.object(live_prices, "_get") as get:
            clock.now.return_value = self.now
            for markets in (legs[::-1], legs[:-1]):
                get.side_effect = [({"milestones": [match]}, ""), ({"markets": legs[:3]}, ""),
                                   ({"markets": markets}, "https://example.org/markets")]
                (row,), errors = live_prices.daily(self.zone)
                self.assertEqual(errors, [])
                if len(markets) == 6:
                    self.assertEqual(row["quotes"][0]["ht_1x2"], [5, 2.5, 4])
                    self.assertEqual(row["quotes"][0]["ft_1x2"], [2, 4, 5])
                    self.assertTrue(row["exchange"] and row["restriction"])
                else:
                    self.assertIn("skip", row)

    def test_source_merge(self):
        def offer(league, home, away, book, price, ft, age=0):
            name = prices.fixture(league, home, away, self.kick)
            return prices.snapshot(name, self.kick, book, "https://example.org/price",
                                   ft, [3, price, 4], self.now - timedelta(minutes=age))

        def other(book, price, age=0):
            return offer("UE Conference", "Gent", "SK Brann", book, price, [2, 4, 5], age)

        best = offer("international-clubs/uefa-conference-league", "KAA Gent", "SK Brann",
                     "Alpha", 2.5, [1.9, 3.7, 4.5])
        second = other("Beta", 2.4)
        restricted = dict(other("Multi", 3.5), restriction="Multiple selections")
        with patch.object(prices, "_books", return_value=([second, restricted], [])), \
                patch.object(stake_prices, "fetch", return_value=([best], [])), \
                patch.object(live_prices, "daily", side_effect=TimeoutError("timeout")), \
                patch.object(poly_prices, "fetch", return_value=([], ["Incomplete exchange data"])):
            rows, errors = prices.fetch(self.zone)
        self.assertCountEqual(errors, ["Kalshi: timeout", "Incomplete exchange data"])
        rows += [other("Expired", 4, 16), other("Future", 5, -1)]
        (winner,), skipped = prices.today(rows[::-1], self.now, self.zone)
        self.assertEqual(winner["fixture"], "UE Conference | Gent v SK Brann | 2026-12-17")
        quote, = winner["quotes"]
        self.assertEqual(quote["book"], "Alpha")
        self.assertEqual(quote["ht_1x2"], [3, 2.5, 4])
        self.assertEqual(quote["ft_1x2"], [1.9, 3.7, 4.5])
        self.assertEqual([a["quote"]["book"] for a in winner["alternatives"]], ["Beta", "Multi"])
        self.assertEqual([x["reason"] for x in skipped], ["Expired or future price"] * 2)
        for problem, conflict in [("Duplicate fixture", best),
                                  ("Conflicting kickoff times", dict(second, kickoff="2026-12-17T20:05Z"))]:
            ready, skipped = prices.today([best, conflict], self.now, self.zone)
            self.assertEqual(ready, [])
            self.assertEqual(skipped[0]["reason"], problem)
