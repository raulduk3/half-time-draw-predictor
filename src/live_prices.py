"""Public Kalshi soccer asks. Prices are gross decimal equivalents, before exchange fees."""
from datetime import UTC, datetime
import re

import requests

API = "https://external-api.kalshi.com/trade-api/v2"
BOOK = "Kalshi exchange (gross YES asks, before fees)"


def _get(resource, **params):
    response = requests.get(f"{API}/{resource}", params=params, timeout=10)
    response.raise_for_status()
    return response.json(), response.url


def available(series):
    """List open first-half contracts with future kickoffs. Example: KXUECL1H."""
    if not re.fullmatch("KX[A-Z0-9]+1H", series):
        raise ValueError("Expected a first-half series ticker")
    data, _ = _get("events", series_ticker=series, status="open", with_milestones="true", limit=100)
    events = {row["event_ticker"] for row in data["events"]}
    return [(ticker, m["start_date"], m["title"]) for m in data["milestones"]
            if m["details"].get("status") == "not_started"
            and datetime.fromisoformat(m["start_date"]) > datetime.now(UTC)
            for ticker in m["related_event_tickers"] if ticker in events]


def _fixture(m, ticker, now):
    details = m["details"]
    full = ticker.replace("1H-", "GAME-", 1)
    if (not re.fullmatch(r"KX[A-Z0-9]+1H-[A-Z0-9]+", ticker)
            or details["main_game_event_ticker"] != full
            or not {ticker, full}.issubset(m["related_event_tickers"])
            or details["status"] != "not_started"
            or datetime.fromisoformat(m["start_date"]) <= now):
        raise ValueError("Fixture does not match or has started")
    return full


def snapshot(m, ticker, markets, source, observed):
    full = _fixture(m, ticker, observed)
    d = m["details"]
    order = [d[k] for k in ("home_team_id", "tie_id", "away_team_id")]
    legs = {(r["event_ticker"], r["custom_strike"]["soccer_team"]): r for r in markets}
    if len(markets) != 6 or set(legs) != {(event, team) for event in (ticker, full) for team in order} or len(set(order)) != 3:
        raise ValueError("Require two complete 1X2 markets for one fixture")
    home, tie, away = [legs[full, i]["yes_sub_title"] for i in order]
    if tie != "Tie" or home == away or legs[ticker, order[1]]["yes_sub_title"] != "Tie 1st Half":
        raise ValueError("Invalid soccer draw market")
    for row in markets:
        ask = float(row["yes_ask_dollars"])
        if (row["status"] != "active" or not 0 < ask < 1 or not float(row["yes_ask_size_fp"]) > 0
                or datetime.fromisoformat(row["open_time"]) > observed):
            raise ValueError("Missing or inactive YES ask")
    def prices(event):
        return [1 / float(legs[event, i]["yes_ask_dollars"]) for i in order]
    fixture = f"{d['league']} | {home} v {away} | {m['start_date']}"
    quote = dict(fixture=fixture, source=source, book=BOOK, observed_at=observed.isoformat(),
                 ht_1x2=prices(ticker), ft_1x2=prices(full))
    return dict(fixture=fixture, kickoff=m["start_date"], quotes=[quote])


def fetch(ticker):
    """Retrieve all six asks in one response. Reject any mismatch or missing leg."""
    if not re.fullmatch(r"KX[A-Z0-9]+1H-[A-Z0-9]+", ticker):
        raise ValueError("Expected a first-half event ticker")
    stamps, _ = _get("milestones", related_event_ticker=ticker, limit=2)
    m, = stamps["milestones"]
    full = _fixture(m, ticker, datetime.now(UTC))
    listing, _ = _get("markets", event_ticker=ticker, status="open", limit=4)
    sides = [row["ticker"].removeprefix(ticker + "-") for row in listing["markets"]]
    if len(sides) != 3 or "TIE" not in sides:
        raise ValueError("Require three first-half markets")
    wanted = ",".join(f"{event}-{side}" for event in (ticker, full) for side in sides)
    data, source = _get("markets", tickers=wanted)
    return snapshot(m, ticker, data["markets"], source, datetime.now(UTC))


def daily(zone):
    """Discover today's first-half events. Get both three-way markets per batch."""
    from collections import defaultdict
    from src.daily_prices import upcoming

    games, errors = [], []
    now = datetime.now(UTC)
    params = dict(type="soccer_tournament_multi_leg", minimum_start_date=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  limit=500)
    events = {}
    for _ in range(5):
        page, _ = _get("milestones", **params)
        for m in page["milestones"]:
            if not upcoming(datetime.fromisoformat(m["start_date"]), now, zone):
                continue
            for ticker in m["related_event_tickers"]:
                if not re.fullmatch(r"KX[A-Z0-9]+1H-[A-Z0-9]+", ticker):
                    continue
                try:
                    full = _fixture(m, ticker, now)
                except (KeyError, ValueError):
                    games.append(dict(fixture=m["title"], kickoff=m["start_date"],
                                      skip="Kalshi requires a matching full-time GAME event"))
                    continue
                events[ticker] = (m, full)
        if not page.get("cursor"):
            break
        params["cursor"] = page["cursor"]
    else:
        errors.append("Kalshi: incomplete fixture list")

    # Series data identifies the team tickers only. Never use these older prices.
    sides = defaultdict(list)
    for series in sorted({key.split("-")[0] for key in events}):
        try:
            data, _ = _get("markets", series_ticker=series, status="open", limit=1000)
            for leg in data["markets"]:
                event = leg["event_ticker"]
                if event in events and leg["ticker"].startswith(event + "-"):
                    sides[event].append(leg["ticker"][len(event)+1:])
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            errors.append(f"Kalshi {series}: {exc}")
    wanted = {}
    for ticker, (m, full) in events.items():
        suffixes = sides[ticker]
        if len(suffixes) != 3 or len(set(suffixes)) != 3 or "TIE" not in suffixes:
            games.append(dict(fixture=m["title"], kickoff=m["start_date"], skip="Incomplete Kalshi market"))
            continue
        wanted[ticker] = [f"{key}-{side}" for key in (ticker, full) for side in suffixes]
    for offset in range(0, len(wanted), 12):
        batch = list(wanted)[offset:offset+12]
        tickers = ",".join(leg for key in batch for leg in wanted[key])
        try:
            data, url = _get("markets", tickers=tickers, limit=100)
            observed = datetime.now(UTC)
            by_event = defaultdict(list)
            for leg in data["markets"]:
                by_event[leg["event_ticker"]].append(leg)
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            errors.append(f"Kalshi: {exc}")
            continue
        for ticker in batch:
            m, full = events[ticker]
            try:
                game = snapshot(m, ticker, by_event[ticker] + by_event[full], url, observed)
                game["exchange"] = True
                game["restriction"] = "Kalshi YES asks exclude fees. Reference only."
                games.append(game)
            except (KeyError, TypeError, ValueError) as exc:
                games.append(dict(fixture=m["title"], kickoff=m["start_date"], skip=f"Kalshi: {exc}"))
    return games, errors
