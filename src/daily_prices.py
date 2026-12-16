"""Read public football schedules and paired 1X2 quotes. Times are retrieval times."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from html import unescape
import re
from zoneinfo import ZoneInfo

import requests

from src.prematch import draw_probability, instant

SG = "https://sgodds.com/football/current-odds"
NESINE = "https://cdnbulten.nesine.com/api/bulten/getprebultenfull"
LEAGUES = {"English Premier": "E0", "English League Champ": "E1", "French League": "F1",
           "Spanish League": "SP1", "Italian League": "I1", "German League": "D1",
           "Dutch League": "N1", "İngiltere Premier Lig": "E0", "Almanya Bundesliga": "D1",
           "İtalya Serie A": "I1", "İspanya La Liga": "SP1", "Fransa Ligue 1": "F1",
           "Polonya Ekstraklasa": "Poland Ekstraklasa", "Danimarka Süper Lig": "Denmark Superliga"}
ALIASES = {"Manchester City": "Man City", "Manchester Utd": "Man United", "Nottingham": "Nott'm Forest",
           "Wolverhampton": "Wolves", "Hull City": "Hull", "E Frankfurt": "Ein Frankfurt",
           "Cologne": "FC Koln", "Monchengladbach": "M'gladbach", "Athletic Bilbao": "Ath Bilbao",
           "Atletico Madrid": "Ath Madrid", "Celta de Vigo": "Celta", "Espanyol": "Espanol",
           "Real Betis": "Betis", "PSV": "PSV Eindhoven", "Alkmaar": "AZ Alkmaar",
           "ADO Den Haag": "Den Haag", "Twente Enschede": "Twente", "AC Monza": "Monza",
           "FC St Pauli": "St Pauli", "Deportivo": "La Coruna", "Sheffield Utd": "Sheffield United",
           "West Bromwich": "West Brom"}


def upcoming(kickoff, now, zone):
    return kickoff > now and kickoff.astimezone(zone).date() == now.astimezone(zone).date()


def fixture(league, home, away, kickoff):
    code = LEAGUES.get(league, league)
    if league in LEAGUES:
        home, away = ALIASES.get(home, home), ALIASES.get(away, away)
    return f"{code} | {home} v {away} | {kickoff.astimezone(UTC).date()}"


def snapshot(name, kick, book, url, ft, ht, when):
    for odds in (ht, ft):
        draw_probability(odds)
    quote = dict(fixture=name, source=url, book=book, observed_at=when.isoformat(),
                 ft_1x2=ft, ht_1x2=ht)
    return {"fixture": name, "kickoff": kick.astimezone(UTC).isoformat(), "quotes": [quote]}


def nesine(feed, now, zone):
    leagues = {x["LID"]: x["N"] for x in feed["LA"]}
    for game in feed["EA"]:
        if game["TYPE"] != 1 or game["GT"] != 1:
            continue
        kick = datetime.fromtimestamp(game["ESD"] / 1000, UTC)
        if not upcoming(kick, now, zone):
            continue
        name = fixture(leagues[game["LC"]], game["HN"], game["AN"], kick)
        try:
            if game["ED"] != game["ESD"]:
                raise ValueError("Uncertain kickoff")
            markets = []
            for kind, subtype in [(1, 1), (7, 88)]:
                matches = [m for m in game["MA"] if (m["MTID"], m["MST"]) == (kind, subtype)
                           and m["MS"] == 1 and m["MSD"] <= now.timestamp()*1000 < m["MED"] <= game["ESD"]]
                if len(matches) != 1:
                    raise ValueError("Missing or ambiguous full-time or half-time 1X2")
                markets.append(matches[0])
            odds = []
            for m in markets:
                legs = sorted(m["OCA"], key=lambda r: r["N"])
                if [x["N"] for x in legs] != [1, 2, 3]:
                    raise ValueError("Missing or ambiguous selection")
                odds.append([x["O"] for x in legs])
            record = snapshot(name, kick, "Nesine", NESINE, *odds, now)
            if markets[1]["MBS"] != 1:
                record["restriction"] = "Half-time market requires multiple selections"
            yield record
        except (KeyError, TypeError, ValueError) as error:
            yield {"fixture": name, "kickoff": kick.isoformat(), "skip": str(error)}


def sg_schedule(html, now, zone):
    chunks = re.split(r'<div class="col-12 lead font-weight-bold">([^<]+)</div>', html)
    if len(chunks) == 1:
        raise ValueError("Unknown fixture page")
    for day, block in zip(chunks[1::2], chunks[2::2]):
        for row in block.split('<div class="row border-bottom py-1 m-0">')[1:]:
            link = re.search(r'<a href="(https://sgodds\.com/football/current-odds/[^"]+)"[^>]*>([^<]+)</a>', row)
            cells = re.findall(r'<div class="col py-1">(.*?)</div>', row, re.S)
            if not link or len(cells) < 2:
                continue
            time = re.search(r'\d\d:\d\d', cells[0])
            if not time:
                continue
            kick = datetime.strptime(day + " " + time[0], "%a, %d %b %Y %H:%M").replace(
                tzinfo=ZoneInfo("Asia/Singapore")).astimezone(UTC)
            if upcoming(kick, now, zone):
                home, away = unescape(link[2]).split(" vs ")
                yield (fixture(unescape(cells[1]), home, away, kick), kick, link[1], home, away)


def sg_prices(html, home, away):
    """Take the bold current column from each named market, never the opening column."""
    prices = []
    for header in ("01 | 1X2", "10 | Halftime 1X2"):
        parts = html.split(">" + header + "</div>")
        if len(parts) != 2:
            raise ValueError("Missing or ambiguous 1X2 market")
        block = parts[1].split('<div class="container mt-3">')[0]
        values = re.findall(r'table-active py-1 text-center">([^<]*)</div>'
                            r'<div class="col-2 py-1">[^<]*</div>'
                            r'<div class="col-2 font-weight-bold py-1">([\d.]+)</div>', block)
        if [unescape(label).strip() for label, _ in values] != [home, "Draw", away]:
            raise ValueError("Unverified team or market order")
        prices.append([float(v) for _, v in values])
    return prices


def get(url):
    response = requests.get(url, timeout=12)
    response.raise_for_status()
    if response.url != url:
        raise ValueError("Price source redirected")
    return response


def sg_quote(item):
    name, kick, url, home, away = item
    try:
        page = get(url).content.decode("utf-8")
        ft, ht = sg_prices(page, home, away)
        return snapshot(name, kick, "Singapore Pools via sgodds", url, ft, ht, datetime.now(UTC))
    except (requests.RequestException, ValueError) as error:
        return {"fixture": name, "kickoff": kick.isoformat(), "skip": str(error)}


def fetch(zone):
    games, errors = [], []
    try:
        feed = get(NESINE).json()["sg"]
        games.extend(nesine(feed, datetime.now(UTC), zone))
    except (requests.RequestException, ValueError, TypeError, KeyError) as error:
        errors.append(f"Nesine: {error}")
    try:
        page = get(SG).content.decode("utf-8")
        schedule = list(sg_schedule(page, datetime.now(UTC), zone))
        with ThreadPoolExecutor(3) as pool:
            games.extend(pool.map(sg_quote, schedule))
    except (requests.RequestException, ValueError, TypeError, KeyError) as error:
        errors.append(f"sgodds: {error}")
    return games, errors


def today(games, now, zone):
    upcoming_games = [g for g in games if upcoming(instant(g["kickoff"]), now, zone)]
    # A single offer takes precedence over a multi-only line for the same fixture.
    singles = {g["fixture"] for g in upcoming_games if g.get("quotes") and not g.get("restriction")}
    upcoming_games = [g for g in upcoming_games if g["fixture"] not in singles
                      or (g.get("quotes") and not g.get("restriction"))]
    counts = Counter(g["fixture"] for g in upcoming_games)
    ready, skipped = [], []
    for game in upcoming_games:
        name = game["fixture"]
        problem = game.get("skip")
        if counts[name] != 1:
            problem = "Duplicate fixture"
        elif not game.get("quotes") or "ft_1x2" not in game["quotes"][-1]:
            problem = problem or "Missing price pair"
        if problem:
            skipped.append({"fixture": name, "reason": problem})
        else:
            ready.append(game)
    return ready, skipped
