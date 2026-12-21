"""Read public football schedules and paired 1X2 quotes. Times are retrieval times."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from html import unescape
import re
from zoneinfo import ZoneInfo

import requests

from src import live_prices, poly_prices, stake_prices
from src.prematch import draw_probability, instant

AGE = timedelta(minutes=15)

SG = "https://sgodds.com/football/current-odds"
NESINE = "https://cdnbulten.nesine.com/api/bulten/getprebultenfull"
SOURCES = [SG, NESINE, stake_prices.STAKE, live_prices.API, poly_prices.POLY]
LEAGUES = {"English Premier": "E0", "English League Champ": "E1", "French League": "F1",
           "england/premier-league": "E0", "france/ligue-1": "F1", "italy/serie-a": "I1",
           "spain/la-liga": "SP1", "germany/bundesliga": "D1",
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

# Keep cup aliases local to the competition. Never match on kickoff alone.
COMPETITIONS = {"UEFA Konferans Ligi": "UE Conference",
        "india/indian-super-league": "Indian S League", "Hindistan Süper Ligi": "Indian S League",
        "iran/pro-league": "İran Pro Ligi", "kuwait/kuwait-league": "Kuveyt Premier Ligi",
        "vietnam/v-league-1": "Vietnam V-Ligi",
        "international-clubs/uefa-conference-league": "UE Conference",
        "İngiltere Lig Kupası": "English League Cup", "İngiltere 2. Lig": "English League Two",
        "Suudi Arabistan Pro Lig": "Saudi League", "İspanya Kral Kupası": "Spanish Cup",
        "guatemala/liga-nacional-apertura": "Guatemala Ulusal Lig, Açılış Playoff"}
CLUBS = {
    "Indian S League": {"Mohun Bagan Super Giant": "Mohun Bagan", "Bengaluru FC": "Bengaluru",
                        "East Bengal FC": "East Bengal", "SC East Bengal": "East Bengal"},
    "İran Pro Ligi": {"Mes Shahr-e Babak": "Mes Shahr e Babak", "Tractor Tabriz": "TS Tabriz",
                      "Nassaji Mazandaran FC": "Nassaji Maz.", "Sepahan SC": "M. Sepahan",
                      "Aluminium Arak": "Aluminium A."},
    "Kuveyt Premier Ligi": {"Al Arabi": "AL Arabi", "Al Salmiyah": "AL Salmiya SC"},
    "Vietnam V-Ligi": {"Cong An Ha Noi FC": "Cong An Nhan Dan", "Haiphong FC": "Hai Phong"},
    "UE Conference": {
        "CSKA Sofya": "CSKA Sofia", "Kızıl Yıldız": "Crvena Zvezda",
        "Zalgiris Kaunas": "Kauno Zalgiris", "FK Kauno Zalgiris": "Kauno Zalgiris",
        "SC Friburgo": "Freiburg", "Banja Luka": "Borac", "FK Borac Banja Luka": "Borac",
        "Riga": "Riga FC", "Iberia 1999": "Iberia Tbilisi", "Nordsjælland": "Nordsjaelland",
        "Kuopion": "KuPS", "KF Egnatia R.": "Egnatia", "Pafos FC": "Pafos",
        "Heart of Midlothian FC": "Hearts", "Atalanta BC": "Atalanta", "Mjallby": "Mjallby AIF",
        "Ajax Ámsterdam": "Ajax", "Getafe CF": "Getafe", "Panathinaikos Atenas": "Panathinaikos",
        "Brighton & Hove Albion FC": "Brighton", "Twente": "Twente Enschede",
        "FC Twente Enschede": "Twente Enschede", "K. Almaty": "Kairat Almaty",
        "Hajduk Split": "Hajduk", "KAA Gent": "Gent", "Brann": "SK Brann",
        "Lincoln Red": "Red Imps", "AGF Aarhus": "Aarhus", "FC Lugano": "Lugano",
        "St. Truidense": "Sint Truiden", "St. Truidense VV": "Sint Truiden",
        "Un. Craiova": "CSU Craiova", "CS Universitatea Craiova 1948": "CSU Craiova",
        "Kopenhag": "FC Copenhagen", "FC Copenhague": "FC Copenhagen"},
    "Saudi League": {"AL Riyadh": "Al Riyadh", "AL Ittihad": "Al Ittihad", "Al Hilal": "Al Hilal (KSA)"},
    "Spanish Cup": {"Andorra": "FC Andorra", "S. Gijon": "Sporting Gijon", "Ath Bilbao": "Athletic Bilbao"},
    "Guatemala Ulusal Lig, Açılış Playoff": {"CSD Xelajú MC": "Xelaju", "Xelajú MC": "Xelaju",
                                            "CSD Municipal": "Municipal"},
}


def upcoming(kickoff, now, zone):
    return kickoff > now and kickoff.astimezone(zone).date() == now.astimezone(zone).date()


def fixture(league, home, away, kickoff):
    code = LEAGUES.get(league, COMPETITIONS.get(league, league))
    aliases = ALIASES if league in LEAGUES else CLUBS.get(code, {})
    home, away = aliases.get(home, home), aliases.get(away, away)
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


def _books(zone):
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


def fetch(zone):
    """Isolate source failures. Preserve a deterministic order across downloads."""
    games, errors = [], []
    readers = {"Bookmakers": _books, "Stake": stake_prices.fetch,
               "Kalshi": live_prices.daily, "Polymarket": poly_prices.fetch}
    with ThreadPoolExecutor(len(readers)) as pool:
        jobs = {name: pool.submit(reader, zone) for name, reader in readers.items()}
        for name, task in jobs.items():
            try:
                rows, problems = task.result()
                games.extend(rows)
                errors.extend(problems)
            except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError, OverflowError) as exc:
                errors.append(f"{name}: {exc}")
    return games, errors


def today(games, now, zone):
    """Select a complete snapshot per fixture. Never combine legs from different books."""
    groups = defaultdict(list)
    ready, skipped = [], []
    for game in games:
        if not upcoming(instant(game["kickoff"]), now, zone):
            continue
        name = game["fixture"]
        try:
            if game.get("skip"):
                raise ValueError(game["skip"])
            if not game.get("quotes"):
                raise ValueError("Missing price pair")
            quote = game["quotes"][-1]
            if quote["fixture"] != name or not quote["book"]:
                raise ValueError("Unverified quote")
            observed = instant(quote["observed_at"])
            if observed > now or now - observed > AGE:
                raise ValueError("Expired or future price")
            draw_probability(quote["ht_1x2"])
            draw_probability(quote["ft_1x2"])
            if game.get("exchange") and not game.get("restriction"):
                raise ValueError("Exchange quotes require a restriction")
        except (KeyError, TypeError, ValueError) as exc:
            skipped.append({"fixture": name, "reason": str(exc)})
            continue
        groups[name].append(game)

    for name, rows in groups.items():
        if len({instant(g["kickoff"]) for g in rows}) != 1:
            skipped.append({"fixture": name, "reason": "Conflicting kickoff times"})
            continue
        if len({g["quotes"][-1]["book"] for g in rows}) != len(rows):
            skipped.append({"fixture": name, "reason": "Duplicate fixture"})
            continue
        # Prefer singles, then the highest draw price, with a stable tie-break.
        def priority(g):
            q = g["quotes"][-1]
            return bool(g.get("restriction")), -q["ht_1x2"][1], q["book"]
        best, *others = sorted(rows, key=priority)
        if others:
            best = dict(best, alternatives=[dict(quote=g["quotes"][-1], restriction=g.get("restriction"))
                                            for g in others])
        ready.append(best)
    return ready, skipped
