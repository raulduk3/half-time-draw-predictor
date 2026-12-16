"""Public Premier League fixture and availability data. No credentials or result requests."""

from datetime import UTC, datetime
import json
from urllib.request import urlopen

from src.prematch import instant

ROOT = "https://fantasy.premierleague.com/api/"
FIXTURES = ROOT + "fixtures/?future=1"
NEWS = ROOT + "bootstrap-static/"
NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Coventry City": "Coventry",
         "Hull City": "Hull", "Ipswich Town": "Ipswich"}


def fixture_news(fixture_id, fixtures, feed, observed):
    games = [f for f in fixtures if f["id"] == fixture_id]
    if len(games) != 1:
        raise ValueError("Expected one upcoming Premier League fixture")
    game = games[0]
    if (game["started"] is not False or game["finished"] or game["provisional_start_time"]
            or instant(game["kickoff_time"]) <= observed):
        raise ValueError("Fixture not confirmed as upcoming")
    ids = (game["team_h"], game["team_a"])
    teams = {row["id"]: NAMES.get(row["name"], row["name"]) for row in feed["teams"]}
    home, away = [teams[i] for i in ids]
    if home == away:
        raise ValueError("Ambiguous teams")
    kickoff = game["kickoff_time"]
    fixture = f"E0 | {home} v {away} | {instant(kickoff).date()}"
    counts = {"injured": 0, "doubtful": 0}
    facts = []
    seen = set()
    for player in feed["elements"]:
        team = player["team"]
        if team not in ids or player["element_type"] not in (1, 2, 3, 4):
            continue
        seen.add(team)
        if player["status"] not in ("i", "d"):
            continue
        if not player["news"] or instant(player["news_added"]) > observed:
            raise ValueError("Undated or late availability report")
        label = "injured" if player["status"] == "i" else "doubtful"
        counts[label] += 1
        facts.append({"fixture": fixture, "source": NEWS, "observed_at": observed.isoformat(),
                      "published_at": player["news_added"], "kind": "news",
                      "text": f"{teams[team]} | {player['web_name']} | FPL {label} | {player['news']}"})
    if seen != set(ids):
        raise ValueError("Missing team data")
    return {"fixture": fixture, "kickoff": kickoff, "facts": facts, "team_ids": ["E0", home, away],
            "fixture_source": FIXTURES, "availability": counts, "observed_at": observed.isoformat()}


def fetch(fixture_id):
    with urlopen(FIXTURES, timeout=15) as response:
        fixtures = json.load(response)
    with urlopen(NEWS, timeout=15) as response:
        feed = json.load(response)
    return fixture_news(fixture_id, fixtures, feed, datetime.now(UTC))


def attach(snapshot, news):
    if snapshot["fixture"] != news["fixture"] or instant(snapshot["kickoff"]) != instant(news["kickoff"]):
        raise ValueError("Quote and Premier League fixture differ")
    return {**snapshot, "facts": snapshot.get("facts", []) + news["facts"]}
