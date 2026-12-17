"""One pre-match snapshot in, one half-time draw assessment out. No fitting or I/O in assess."""

import argparse
from datetime import UTC, datetime
import json
from math import exp, isfinite, log
import sys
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


def fields(row, required, optional=()):
    if not isinstance(row, dict) or required - row.keys() or row.keys() - required - set(optional):
        raise ValueError(f"Expected {sorted(required)} with optional fields {sorted(optional)}")


def sourced(record, fixture):
    if record["fixture"] != fixture:
        raise ValueError("Mixed fixtures")
    url = urlsplit(record["source"])
    if url.scheme != "https" or not url.hostname or url.username is not None:
        raise ValueError("Supply a public HTTPS source")


def evidence(snapshot, times):
    context = []
    for fact in snapshot.get("facts", []):
        fields(fact, {"fixture", "kind", "text", "source", "published_at", "observed_at"})
        sourced(fact, snapshot["fixture"])
        if fact["kind"] not in ("lineup", "news", "match_fact") or not fact["text"].strip():
            raise ValueError("Expected a lineup, news or match fact")
        published = instant(fact["published_at"])
        if instant(fact["observed_at"]) >= times[-1]:
            timing = "no_later_quote"
        elif len(times) == 2 and times[0] < published:
            timing = "between_quotes"
        else:
            timing = "before_or_at_first_quote"
        context.append({**fact, "timing": timing})
    return context


# The two fitted parameters of the frozen Stage 3 candidate A (not V4).
# SHA-256 of models/experiments/A/model.pkl:
# e97194f9c2d0b4c2e220f6a1e2cc468dba9203b87738586d821d52aabf1896eb
FIT_END = "2018-08-18"
VALIDATION_END = "2022-04-29"


def candidate_a(prices):
    p = min(max(draw_probability(prices), 1e-12), 1 - 1e-12)
    logit = 0.3880941456180672 + 0.6846015684970469 * log(p / (1 - p))
    return min(max(1 / (1 + exp(-logit)), 1e-9), 1 - 1e-9)


def assess(snapshot, cutoff):
    fields(snapshot, {"fixture", "kickoff", "quotes"}, {"facts"})
    quotes = snapshot["quotes"]
    if not isinstance(snapshot.get("facts", []), list):
        raise ValueError("Expected a list of facts")
    if not isinstance(quotes, list) or not quotes:
        raise ValueError("Missing quotes")
    fixture = snapshot["fixture"]
    if not isinstance(fixture, str) or not fixture.strip():
        raise ValueError("Missing fixture identifier")
    for quote in quotes:
        fields(quote, {"fixture", "book", "source", "observed_at", "ht_1x2"}, {"ft_1x2"})
        sourced(quote, fixture)
        if not quote["book"].strip() or quote["book"] != quotes[0]["book"]:
            raise ValueError("Use one bookmaker for both quotes")
    times = check_times(snapshot, cutoff)
    if times[0].date().isoformat() <= VALIDATION_END:
        raise ValueError("Quote overlaps training or validation")
    reference = None
    if len(quotes) == 2 and "ft_1x2" in quotes[0]:
        draw_probability(quotes[0]["ft_1x2"])
    if "ft_1x2" in quotes[-1]:
        reference = {"ht_draw": candidate_a(quotes[-1]["ft_1x2"]),
                     "fit_end": FIT_END, "validation_end": VALIDATION_END}
    return {"fixture": fixture, "kickoff": snapshot["kickoff"], "as_of": cutoff.isoformat(),
            "quote_age_seconds": (cutoff - times[-1]).total_seconds(),
            "book": quotes[0]["book"], "quotes": quotes, **market_update(quotes),
            "stage3_a_reference": reference, "context": evidence(snapshot, times)}


def main():
    parser = argparse.ArgumentParser(description="Check one match, rank today's games or review the paper trial.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", metavar="ISO_TIME", help="Use a historical decision time")
    mode.add_argument("--series", help="List public first-half events, e.g. KXUECL1H")
    mode.add_argument("--kalshi", metavar="TICKER", help="Get public exchange asks")
    mode.add_argument("--fpl", type=int, metavar="ID", help="Get Premier League team news")
    mode.add_argument("--demo", action="store_true", help="Verify the full panel on a synthetic match offline")
    mode.add_argument("--today", action="store_true", help="Rank today's upcoming fixtures for paper review")
    mode.add_argument("--lineups", action="store_true", help="Check singles in the hour before kickoff")
    mode.add_argument("--lineup-review", action="store_true", help="Check lineup decisions from JSON and refresh prices")
    parser.add_argument("--reviewer", metavar="PROGRAM", help="Optional executable for one JSON batch per window")
    mode.add_argument("--review", action="store_true", help="Record agent decisions from JSON before kickoff")
    mode.add_argument("--pending", action="store_true", help="List completed fixtures due for a score check")
    mode.add_argument("--settle", action="store_true", help="Attach final half-time scores from JSON")
    mode.add_argument("--report", action="store_true", help="Compare Stage 3 A with the agent's paper decisions")
    parser.add_argument("--zone", default="America/Chicago", help="Local time zone for --today")
    parser.add_argument("--with-quotes", action="store_true", help="Pair --fpl with JSON on stdin")
    parser.add_argument("--research", metavar="FILE",
                        help="JSON with research weights, rank_by and top (default src/research.json)")
    args = parser.parse_args()
    if args.reviewer and not args.lineups:
        parser.error("--reviewer requires --lineups")
    if args.with_quotes and args.fpl is None:
        parser.error("--with-quotes requires --fpl")
    if args.research:
        import os
        os.environ["HALF_TIME_RESEARCH"] = args.research
    try:
        if args.demo:
            from src.full_panel import demo
            print(json.dumps(demo(), allow_nan=False))
            return 0
        if args.lineups or args.lineup_review:
            from src import lineups
            result = (lineups.review(json.load(sys.stdin), args.zone) if args.lineup_review
                      else lineups.scan(args.zone, args.reviewer))
            print(json.dumps(result, allow_nan=False))
            return 0
        if args.today or args.review or args.pending or args.settle or args.report:
            from src.daily import run
            print(json.dumps(run(args), allow_nan=False))
            return 0
        from src import model_panel
        news = sheet = None
        if args.series or args.kalshi:
            from src import live_prices
            if args.series:
                print(json.dumps(live_prices.available(args.series)))
                return 0
            snapshot = live_prices.fetch(args.kalshi)
        elif args.fpl is not None:
            from src import live_teams
            news = live_teams.fetch(args.fpl)
            if not args.with_quotes:
                print(json.dumps({**news, "recommendation": "NO BET",
                                  "reason": "No half-time prices supplied."}))
                return 0
            supplied = json.load(sys.stdin)
            sheet = supplied.pop("confirmed", None)
            snapshot = live_teams.attach(supplied, news)
        else:
            snapshot = json.load(sys.stdin)
        now = datetime.now(UTC)
        cutoff = instant(args.replay) if args.replay is not None else now
        if cutoff > now:
            raise ValueError("The decision time cannot be in the future")
        stats = snapshot.pop("player_stats", None)
        if stats is not None and args.replay is not None:
            raise ValueError("Player diagnostics are unavailable in historical mode")
        result = assess(snapshot, cutoff)
        if stats is not None:
            from src.full_panel import player_forecast
            result["player_simulation"] = player_forecast(stats, result)
        result["mode"] = "replay" if args.replay is not None else "live"
        if news:
            result["availability"] = news["availability"]
            result["fixture_source"] = news["fixture_source"]
            result["prior"] = news["prior"]
            if sheet is not None:
                result["confirmed"] = sheet
                result["changes"] = live_teams.compare_sheet(sheet, news, cutoff)
        panel = model_panel.diagnostic(result, replay=args.replay is not None,
                                       availability=result.get("availability"))
        price = snapshot["quotes"][-1]["ht_1x2"][1]
        result["models"] = panel
        result["decision"] = model_panel.decision(panel, price)
        print(json.dumps(result, allow_nan=False))
    except (ValueError, KeyError, TypeError, OverflowError, AttributeError, OSError, ImportError) as error:
        print(json.dumps({"error": str(error), "recommendation": "NO BET"}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
