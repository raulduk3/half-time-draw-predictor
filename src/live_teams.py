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
    now = datetime.now(UTC)
    news = fixture_news(fixture_id, fixtures, feed, now)
    game = next(f for f in fixtures if f["id"] == fixture_id)
    news["squad_ids"] = {
        side: [p["id"] for p in feed["elements"] if p["team"] == game[key] and p["element_type"] <= 4]
        for side, key in [("home", "team_h"), ("away", "team_a")]
    }

    def load_round(week):
        with urlopen(ROOT + f"event/{week}/live/", timeout=15) as response:
            return json.load(response)

    with urlopen(ROOT + "fixtures/", timeout=15) as response:
        calendar = json.load(response)
    news["prior"] = recent_starters(game, calendar, feed, now, load_round)
    return news


def attach(snapshot, news):
    if snapshot["fixture"] != news["fixture"] or instant(snapshot["kickoff"]) != instant(news["kickoff"]):
        raise ValueError("Quote and Premier League fixture differ")
    return {**snapshot, "facts": snapshot.get("facts", []) + news["facts"]}


def recent_starters(game, fixtures, feed, now, load_round):
    """Use only finished earlier rounds. Skip ambiguous double gameweeks and transfers."""
    from collections import Counter

    recent = {}
    for team in (game["team_h"], game["team_a"]):
        prior = sorted([f for f in fixtures if team in (f["team_h"], f["team_a"])
                        and f["finished"] and f["event"] and f["kickoff_time"]
                        and instant(f["kickoff_time"]).date() < now.date()
                        and f["event"] < game["event"]], key=lambda f: f["kickoff_time"])
        recent[team] = prior[-5:]
        if len({f["event"] for f in recent[team]}) != 5:
            return None
    rounds = {f["event"] for games in recent.values() for f in games}
    history = {week: load_round(week) for week in sorted(rounds)}
    sides = {}
    for team, games in recent.items():
        squad = {p["id"]: p for p in feed["elements"] if p["team"] == team and p["element_type"] <= 4}
        counts = Counter()
        for gameweek in games:
            players = history[gameweek["event"]]["elements"]
            xi = [p["id"] for p in players if p["id"] in squad and p["stats"]["starts"] == 1
                  and [x["fixture"] for x in p["explain"]] == [gameweek["id"]]]
            if len(xi) != 11 or len(set(xi)) != 11:
                return None
            counts.update(xi)
        side = "home" if team == game["team_h"] else "away"
        sides[side] = [{"id": i, "name": squad[i]["web_name"], "role": squad[i]["element_type"],
                        "starts": n} for i, n in counts.items() if n >= 4]
    return {"regulars": sides, "sources": [ROOT + f"event/{n}/live/" for n in sorted(rounds)]}


def compare_sheet(sheet, news, cutoff):
    from src.prematch import fields, sourced

    fields(sheet, {"fixture", "home", "away", "source", "observed_at", "published_at"})
    sourced(sheet, news["fixture"])
    if not instant(sheet["published_at"]) <= instant(sheet["observed_at"]) <= cutoff < instant(news["kickoff"]):
        raise ValueError("Team sheet unavailable at decision time")
    sides = ("home", "away")
    for side in sides:
        ids = sheet[side]
        if (not isinstance(ids, list) or len(ids) != 11 or not all(type(i) is int for i in ids)
                or not set(ids) <= set(news["squad_ids"][side])):
            raise ValueError("Expected eleven confirmed FPL IDs per team")
    if len(set(sheet["home"] + sheet["away"])) != 22:
        raise ValueError("Duplicate starter")
    if not news["prior"]:
        return None
    regulars = news["prior"]["regulars"]
    absent = {side: [p for p in regulars[side] if p["id"] not in sheet[side]] for side in sides}
    roles = [p["role"] for players in absent.values() for p in players]
    return {"missing_regulars": absent,
            "features": {"absent_attack": roles.count(4), "absent_defence": roles.count(1) + roles.count(2),
                         "absent_other": roles.count(3), "imbalance": abs(len(absent["home"]) - len(absent["away"]))}}
