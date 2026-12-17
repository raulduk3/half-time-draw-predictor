"""Read pre-match 1X2 quotes from the public HTML of Stake Argentina."""

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import json
import re
from time import monotonic, sleep

import requests


STAKE = "https://pba.stake.bet.ar/sports/soccer"
LEAGUES = ("international-clubs/uefa-conference-league", "guatemala/liga-nacional-apertura",
           "india/indian-super-league", "iran/pro-league", "kuwait/kuwait-league", "vietnam/v-league-1",
           "england/premier-league", "spain/la-liga", "germany/bundesliga",
           "italy/serie-a", "france/ligue-1")
ERRORS = (requests.RequestException, KeyError, TypeError, ValueError, AttributeError, OverflowError)


def _page(url, field, required):
    from src.daily_prices import get

    html = get(url).content.decode("utf-8")
    rows = []
    for body in re.findall(r'<script[^>]*data-sveltekit-fetched[^>]*>(.*?)</script>', html, re.S):
        if field not in body:
            continue
        data = json.loads(json.loads(body)["body"])["data"][field]
        if required in data:
            rows.append(data)
        elif field == "slugTournament" and data.get("liveUpcoming") == 0:
            return {"fixtureList": []}
    if len(rows) != 1:
        raise ValueError(f"Missing or ambiguous Stake {field}")
    return rows[0]


def _identity(game, league):
    tournament = game["tournament"]
    data = game["data"]
    if (tournament["category"]["slug"] + "/" + tournament["slug"] != league
            or not re.fullmatch(r"[a-z0-9-]+", game["slug"])
            or not re.fullmatch(r"sr:match:[0-9]+", game["extId"])
            or game["status"] != "active" or data["isOutright"] is not False
            or game["eventStatus"]["matchStatus"] != "No Iniciado"):
        raise ValueError("Unverified pre-match fixture")
    teams = {t["qualifier"]: (t["name"], t["extId"]) for t in data["teams"]}
    if len(data["teams"]) != 2 or teams.keys() != {"home", "away"}:
        raise ValueError("Unverified team order")
    home, away = teams["home"], teams["away"]
    if not all(x.strip() for x in home + away) or home[1] == away[1] or home[0] == away[0]:
        raise ValueError("Unverified teams")
    return (game["slug"], game["extId"], home, away, parsedate_to_datetime(data["startTime"]))


def _prices(game, home, away):
    # The same market can appear in several tabs. Accept only identical copies.
    markets = {}
    for group in game["groups"]:
        for template in group["templates"]:
            for market in template["markets"]:
                kind = market["templateExtId"]
                if kind not in ("1", "60"):
                    continue
                if (market["status"] != "active" or market["provider"] != "betradar" or market["specifiers"] != ""
                        or market["extId"] != kind or markets.setdefault(kind, market) != market):
                    raise ValueError("Inactive or ambiguous 1X2 market")
    prices = []
    for kind, label in (("1", "1x2"), ("60", "1º Mitad - 1x2")):
        if kind not in markets or markets[kind]["name"] != label:
            raise ValueError(f"Missing {label}")
        legs = sorted(markets[kind]["outcomes"], key=lambda x: x["extId"])
        if ([(x["extId"], x["name"]) for x in legs] != [("1", home), ("2", "empate"), ("3", away)]
                or not all(x["active"] is True and x["playable"] is True for x in legs)):
            raise ValueError("Unverified 1X2 selections")
        prices.append([x["odds"] for x in legs])
    return prices


def fetch(zone):
    from src.daily_prices import fixture, snapshot, upcoming

    games, errors, schedule = [], [], []
    next_request = 0

    def read(url, field, required):
        nonlocal next_request
        sleep(max(0, next_request - monotonic()))
        next_request = monotonic() + 1.5
        return _page(url, field, required)

    def limited(error):
        if isinstance(error, requests.HTTPError) and getattr(error.response, "status_code", None) == 429:
            errors.append("Stake Argentina: rate limit reached. Coverage is incomplete.")
            return True
        return False

    for league in LEAGUES:
        try:
            page = read(f"{STAKE}/{league}", "slugTournament", "fixtureList")
            rows = page["fixtureList"]
            if not isinstance(rows, list):
                raise ValueError("Missing fixture list")
        except ERRORS as error:
            if limited(error):
                return games, errors
            errors.append(f"Stake {league}: {error}")
            continue
        for row in rows:
            try:
                kick = parsedate_to_datetime(row["data"]["startTime"])
                if upcoming(kick, datetime.now(UTC), zone):
                    identity = _identity(row, league)
                    home, away = identity[2][0], identity[3][0]
                    name = fixture(league, home, away, kick)
                    schedule.append((league, identity, name, home, away, kick))
            except ERRORS as error:
                errors.append(f"Stake {league}: {error}")

    for league, identity, name, home, away, kick in schedule:
        url = f"{STAKE}/{league}/{identity[0]}"
        try:
            game = read(url, "slugFixture", "groups")
            now = datetime.now(UTC)
            if _identity(game, league) != identity or not upcoming(kick, now, zone):
                raise ValueError("Fixture changed or started")
            games.append(snapshot(name, kick, "Stake Argentina", url, *_prices(game, home, away), now))
        except ERRORS as error:
            if limited(error):
                break
            games.append({"fixture": name, "kickoff": kick.isoformat(), "skip": str(error)})
    return games, errors
