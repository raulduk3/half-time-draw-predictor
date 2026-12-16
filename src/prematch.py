"""One pre-match snapshot in, one half-time draw assessment out. No fitting or I/O in assess."""

from datetime import UTC, datetime
from math import exp, isfinite, log
from urllib.parse import urlsplit


def draw_probability(prices):
    """Decimal odds in home, draw, away order, with proportional margin removal."""
    if not isinstance(prices, list) or len(prices) != 3 or not all(
        type(x) in (int, float) and isfinite(x) and x > 1 for x in prices
    ):
        raise ValueError("Expected three finite decimal prices above one")
    inverse = [1 / x for x in prices]
    return inverse[1] / sum(inverse)


def market_update(quotes):
    if not isinstance(quotes, list) or len(quotes) not in (1, 2):
        raise ValueError("Supply one current quote and at most one earlier quote")
    current = draw_probability(quotes[-1]["ht_1x2"])
    previous = draw_probability(quotes[0]["ht_1x2"]) if len(quotes) == 2 else None
    return {"ht_draw": current, "previous_ht_draw": previous,
            "change_pp": None if previous is None else 100 * (current - previous)}


def instant(value):
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("Supply a timestamp with a UTC offset")
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Missing UTC offset")
    return stamp.astimezone(UTC)


def check_times(snapshot, cutoff):
    if cutoff.tzinfo is None or cutoff >= instant(snapshot["kickoff"]):
        raise ValueError("The assessment must precede kickoff")
    times = [instant(q["observed_at"]) for q in snapshot["quotes"]]
    if not times or times[-1] > cutoff or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Quotes must be in time order and available by the cutoff")
    for fact in snapshot.get("facts", []):
        if not instant(fact["published_at"]) <= instant(fact["observed_at"]) <= cutoff:
            raise ValueError("Fact unavailable at the cutoff")
    return times
