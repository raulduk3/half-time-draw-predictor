"""Today's half-time draw board: every single, every forecast, and the two best picks."""

from collections import Counter
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from zoneinfo import ZoneInfo

from src import daily_prices, live_teams, model_panel, prematch, research


def fixture_id(name):
    return sha256(json.dumps(name).encode()).hexdigest()[:20]


def premier_news(games):
    """One pair of free public downloads for all Premier League fixtures today."""
    if not any(game["fixture"].startswith("E0 | ") for game in games):
        return {}
    fixtures = daily_prices.get(live_teams.FIXTURES).json()
    players = daily_prices.get(live_teams.NEWS).json()
    observed = datetime.now(UTC)
    relevant = {prematch.instant(g["kickoff"]) for g in games}
    news = {}
    for match in fixtures:
        if not match["kickoff_time"] or prematch.instant(match["kickoff_time"]) not in relevant:
            continue
        item = live_teams.fixture_news(match["id"], fixtures, players, observed)
        if item["fixture"] in news:
            raise ValueError("Ambiguous Premier League match")
        news[item["fixture"]] = item
    return news


def card(game, news, now):
    """One offer with every available forecast. Stage 3 A uses the same book's full-time prices."""
    raw = {k: game[k] for k in ("fixture", "kickoff", "quotes")}
    if news:
        raw = live_teams.attach(raw, news)
    result = prematch.assess(raw, now)
    quote = result["quotes"][-1]
    panel = model_panel.diagnostic(result, availability=news["availability"] if news else None)
    price = quote["ht_1x2"][1]
    return {"id": fixture_id(game["fixture"]), "fixture": game["fixture"], "kickoff": result["kickoff"],
            "observed_at": quote["observed_at"], "quote": quote, "price": price, "break_even": 1 / price,
            "models": panel, "alternatives": game.get("alternatives", []),
            "facts": result["context"], "restriction": game.get("restriction")}


LINEUP_WINDOW = timedelta(minutes=75)


def board(timezone, window=None):
    """Score today's singles. With a window, keep only games that start within it, for a lineup check."""
    zone = ZoneInfo(timezone)
    config = research.settings()
    raw, errors = daily_prices.fetch(zone)
    now = datetime.now(UTC)
    games, skipped = daily_prices.today(raw, now, zone)
    try:
        news = premier_news(games)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        news = {}
        errors.append(f"FPL unavailable: {exc}")
    offers, restricted, exchanges = [], [], []
    for game in games:
        try:
            item = card(game, news.get(game["fixture"]), datetime.now(UTC))
        except (KeyError, ValueError, TypeError, OSError) as exc:
            skipped.append({"fixture": game["fixture"], "reason": str(exc)})
            continue
        if game.get("exchange"):
            exchanges.append(item)
        elif item["restriction"]:
            restricted.append(item)
        else:
            offers.append(item)
    now = datetime.now(UTC)

    def current(items):
        kept = []
        for item in items:
            kickoff = prematch.instant(item["kickoff"])
            if not daily_prices.upcoming(kickoff, now, zone) or (window and kickoff - now > window):
                continue
            if now - prematch.instant(item["observed_at"]) > daily_prices.AGE:
                skipped.append({"fixture": item["fixture"], "reason": "Expired price"})
                continue
            kept.append(item)
        return kept

    offers, restricted, exchanges = current(offers), current(restricted), current(exchanges)
    rows = research.score_all(offers, config)
    counts = Counter(q["book"] for item in offers + restricted + exchanges
                     for q in [item["quote"], *(alt["quote"] for alt in item["alternatives"])])
    return {"date": str(now.astimezone(zone).date()), "zone": timezone, "as_of": now.isoformat(),
            "window_minutes": window and int(window.total_seconds() // 60),
            "sources": daily_prices.SOURCES, "price_pairs_by_source": counts, "errors": errors,
            **research.picks(rows, config["top"]), "games": rows, "settings": config,
            "restricted": restricted, "exchanges": exchanges, "skipped": skipped}


def run(args):
    return board(args.zone, LINEUP_WINDOW if args.lineups else None)
