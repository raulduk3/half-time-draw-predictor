"""Paired public Polymarket YES asks for reference only."""
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from itertools import batched
import json
import re

import requests

from src.prematch import instant

POLY = "https://gamma-api.polymarket.com"
HALF = "soccer_halftime_result"
SUFFIX = "-halftime-result"


def _get(path, **params):
    response = requests.get(POLY + path, params=params, timeout=8, allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Unexpected Polymarket response")
    return response.json()


def _halves(now, end):
    params = dict(closed="false", sports_market_types=HALF, limit=100,
                  end_date_min=now.isoformat(), end_date_max=end.isoformat())
    groups = defaultdict(list)
    for _ in range(12):
        page = _get("/markets/keyset", **params)
        for leg in page["markets"]:
            event, = leg["events"]
            slug = event["slug"]
            if not re.fullmatch(r"[a-z0-9-]{1,100}-halftime-result", slug):
                raise ValueError("Unknown half-time event slug")
            groups[slug.removesuffix(SUFFIX)].append(leg)
        if not page.get("next_cursor"):
            return groups
        params["after_cursor"] = page["next_cursor"]
    raise ValueError("Half-time event page limit reached")


def _active(record, kick):
    return (record["active"] is True and record["closed"] is False and record["archived"] is False
            and not record.get("live") and not record.get("ended") and instant(record["endDate"]) == kick)


def _prices(legs, kind, expected, kick, observed):
    by_slug = {leg["slug"]: leg for leg in legs}
    if len(legs) != 3 or len(expected) != 3 or set(by_slug) != set(expected):
        raise ValueError("Missing or ambiguous 1X2 market")
    prices = []
    for slug, label in expected.items():
        leg = by_slug[slug]
        if (leg["sportsMarketType"] != kind or leg["groupItemTitle"] != label
                or not _active(leg, kick) or datetime.fromisoformat(leg["gameStartTime"]) != kick
                or instant(leg["startDate"]) > observed or leg["acceptingOrders"] is not True
                or json.loads(leg["outcomes"]) != ["Yes", "No"] or not 0 < leg["bestAsk"] < 1):
            raise ValueError("Unverified selection, time or YES ask")
        prices.append(1 / leg["bestAsk"])
    return prices


def _game(event, halves, observed, end):
    from src.daily_prices import snapshot

    kick = instant(event["startTime"])
    slug, title = event["slug"], event["title"]
    teams = {team["ordering"]: team for team in event["teams"]}
    home, away = teams["home"], teams["away"]
    h, a = home["name"], away["name"]
    if (not observed < kick < end or not _active(event, kick)
            or not event["gameId"] or not event["id"] or not event["sport"]["name"]
            or len(event["teams"]) != 2 or not home["id"] or not away["id"]
            or home["id"] == away["id"] or not h or not a or h == a or title != f"{h} vs. {a}"):
        raise ValueError("Unverified fixture or kickoff")
    children = [leg["events"][0] for leg in halves]
    if len({child["id"] for child in children}) != 1 or not children[0]["id"]:
        raise ValueError("Ambiguous half-time event")
    for child in children:
        if (child["slug"] != slug + SUFFIX or child["title"] != title + " - Halftime Result"
                or str(child["parentEventId"]) != event["id"] or child["gameId"] != event["gameId"]
                or instant(child["startTime"]) != kick or not _active(child, kick)):
            raise ValueError("Mismatched half-time event")
    full = [leg for leg in event["markets"] if leg["sportsMarketType"] == "moneyline"]
    if len({leg["id"] for leg in full + halves if leg["id"]}) != 6:
        raise ValueError("Missing or duplicate market ID")
    # Dict insertion order defines home, draw, away independently of API order.
    ft = _prices(full, "moneyline", {
        slug + "-" + home["abbreviation"]: h,
        slug + "-draw": f"Draw ({title})",
        slug + "-" + away["abbreviation"]: a,
    }, kick, observed)
    ht = _prices(halves, HALF, {
        slug + SUFFIX + "-home": h,
        slug + SUFFIX + "-draw": "Draw",
        slug + SUFFIX + "-away": a,
    }, kick, observed)
    name = f"Polymarket/{event['sport']['name']} | {h} v {a} | {kick.date()}"
    url = f"{POLY}/events?slug={slug}&slug={slug}{SUFFIX}"
    game = snapshot(name, kick, "Polymarket (gross YES asks)", url, ft, ht, observed)
    game["restriction"] = "Reference only. Prices exclude fees and come from separate requests."
    game["exchange"] = True
    return game


def fetch(zone):
    """Get today's remaining pairs. Use the local calendar for the midnight cutoff."""
    games, errors = [], []
    now = datetime.now(UTC)
    tomorrow = now.astimezone(zone).date() + timedelta(days=1)
    end = datetime.combine(tomorrow, datetime.min.time(), zone).astimezone(UTC)
    try:
        halves = _halves(now, end)
        for batch in batched(halves, 50):
            events = _get("/events", slug=batch, limit=50)
            observed = datetime.now(UTC)
            for slug in batch:
                try:
                    event, = [row for row in events if row["slug"] == slug]
                    games.append(_game(event, halves[slug], observed, end))
                except (KeyError, TypeError, ValueError) as error:
                    errors.append(f"Polymarket {slug}: {error}")
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        errors.append(f"Polymarket: {error}")
    return games, errors
