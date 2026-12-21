"""Public pre-match roster leads. ESPN retrieval time is not a publication time."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from src import daily_prices
from src.prematch import instant

API = "https://site.api.espn.com/apis/site/v2/sports/soccer"
LEAGUES = {"E0": "eng.1", "E1": "eng.2", "SP1": "esp.1", "I1": "ita.1",
           "F1": "fra.1", "D1": "ger.1", "N1": "ned.1", "UE Conference": "uefa.europa.conf",
           "Guatemala Ulusal Lig, Açılış Playoff": "gua.1"}
CUP = {"AS Monaco": "Monaco", "Lincoln Red Imps": "Red Imps", "Sint-Truidense": "Sint Truiden",
       "Ajax Amsterdam": "Ajax", "FC Twente": "Twente Enschede", "KAA Gent": "Gent",
       "Brighton & Hove Albion": "Brighton", "SC Freiburg": "Freiburg",
       "Borac Banja Luka": "Borac", "Red Star Belgrade": "Crvena Zvezda"}


def teams(game):
    return game["fixture"].split(" | ")[1].split(" v ")


def check_starters(players, game):
    if not isinstance(players, dict) or len(players) != 2 or set(players) != set(teams(game)):
        raise ValueError("Expected both teams for this fixture")
    names = set()
    for side in players.values():
        if not isinstance(side, list) or len(side) != 11:
            raise ValueError("Expected eleven starters per team")
        for name in side:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Missing starter name")
            names.add(" ".join(name.casefold().split()))
    if len(names) != 22:
        raise ValueError("Ambiguous starter names")


def identity(league, rows):
    if len(rows) != 2 or {r["homeAway"] for r in rows} != {"home", "away"}:
        raise ValueError("Ambiguous ESPN sides")
    aliases = CUP if league == "UE Conference" else daily_prices.ALIASES
    clubs = daily_prices.CLUBS.get(league, {})
    names = {r["homeAway"]: r["team"]["displayName"] for r in rows}
    return [aliases.get(n, clubs.get(n, n)) for n in (names["home"], names["away"])]


def lookup(game):
    league, _, _ = game["fixture"].split(" | ")
    if league not in LEAGUES:
        return {"status": "No ESPN mapping for this competition"}
    slug = LEAGUES[league]
    kick = instant(game["kickoff"])
    day = kick.astimezone(ZoneInfo("America/New_York"))
    url = f"{API}/{slug}/scoreboard?dates={day:%Y%m%d}"
    events = daily_prices.get(url).json()["events"]
    matches = [e["id"] for e in events if instant(e["date"]) == kick
               and len(e["competitions"]) == 1
               and identity(league, e["competitions"][0]["competitors"]) == teams(game)]
    if len(matches) != 1 or not matches[0].isdigit():
        return {"status": "No unique ESPN fixture"}
    source = f"{API}/{slug}/summary?event={matches[0]}"
    data = daily_prices.get(source).json()
    now = datetime.now(UTC)
    header = data["header"]
    event, = header["competitions"]
    rows = data["rosters"]
    if (header["league"]["slug"] != slug or event["id"] != matches[0]
            or event["status"]["type"]["state"] != "pre" or instant(event["date"]) != kick
            or now >= kick or identity(league, rows) != teams(game)):
        raise ValueError("ESPN match differs or has started")
    lead = {"source": source, "observed_at": now.isoformat(), "status": "Starters unavailable"}
    sides = dict(zip(("home", "away"), teams(game)))
    players = {sides[r["homeAway"]]: [p["athlete"]["displayName"] for p in r.get("roster", [])
                                     if p.get("starter") is True] for r in rows}
    if all(len(side) == 11 for side in players.values()):
        check_starters(players, game)
        lead.update(starters=players, status="Verify against a dated official team sheet")
    return lead
