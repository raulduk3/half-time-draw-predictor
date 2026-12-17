"""Daily pre-match board. Only positive Stage 3 A singles enter the prospective comparison."""

from collections import Counter
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from src import agent_trial as trial, daily_prices, live_teams, model_panel, prematch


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
    restriction = game.get("restriction")
    raw = {k: game[k] for k in ("fixture", "kickoff", "quotes")}
    if news:
        raw = live_teams.attach(raw, news)
    result = prematch.assess(raw, now)
    quote = result["quotes"][-1]
    panel = model_panel.diagnostic(result, availability=news["availability"] if news else None,
                                   history_end=trial.START)
    name = game["fixture"]
    league, teams, day = name.split(" | ")
    if league in {*model_panel.LEAGUES, "E1", "N1"}:
        try:
            from src.half_models import reference
            model = reference(league)
            home, away = teams.split(" v ")
            estimates = model.predict(league, home, away, day)
            panel["probabilities"].update(estimates)
            panel["notes"].append(f"External methods use history through {model.last.date()}."
                                  if estimates else "No verified venue history for both clubs.")
        except (ValueError, OSError, RuntimeWarning, ImportError) as exc:
            panel["notes"].append(f"External methods unavailable: {exc}")
    values = trial.baseline(quote["ht_1x2"], quote["ft_1x2"])
    if restriction:
        values["selected"] = False
    return {"id": trial.checksum(name)[:20], "fixture": name, "kickoff": result["kickoff"],
            "observed_at": quote["observed_at"], "quote": quote, **values, "models": panel,
            "alternatives": game.get("alternatives", []),
            "facts": result["context"], "restriction": restriction,
            "recommendation": "NO BET"}


def same_offer(saved, item):
    return (prematch.instant(saved["kickoff"]) == prematch.instant(item["kickoff"])
            and all(saved["quote"][k] == item["quote"][k] for k in ("book", "ft_1x2", "ht_1x2")))


def board(timezone, *, lineup_window=None):
    zone = ZoneInfo(timezone)
    raw, errors = daily_prices.fetch(zone)
    now = datetime.now(UTC)
    games, skipped = daily_prices.today(raw, now, zone)
    if lineup_window is not None:
        end = now + lineup_window
        games = [g for g in games if prematch.instant(g["kickoff"]) <= end]
        near = {g["fixture"] for g in raw if prematch.instant(g["kickoff"]) <= end}
        skipped = [s for s in skipped if s["fixture"] in near]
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
    ranked, review, kept, reviewed = [], [], [], []
    for item in trial.rank(offers):
        if not daily_prices.upcoming(prematch.instant(item["kickoff"]), now, zone):
            continue
        if now - prematch.instant(item["observed_at"]) > trial.AGE:
            skipped.append({"fixture": item["fixture"], "reason": "Expired price"})
            continue
        if item["selected"] and lineup_window is None:
            saved = trial.record(item, now)
            key = item["id"]
            path = trial.ROOT / "reviews" / (key + ".json")
            decision = None
            if path.exists():
                decision = trial.read(path)
                if decision["forecast"] != trial.checksum(saved):
                    raise ValueError("Review does not match the original quote")
                if decision["action"] == "keep":
                    kept.append({**saved, "reason": decision["reason"]})
            if decision and decision["action"] == "reject":
                item.update(review="reject", reason=decision["reason"])
                reviewed.append(dict(saved, recommendation="NO BET", reason=item["reason"]))
            elif not same_offer(saved, item):
                item.update(review="changed", reason="The current offer or kickoff differs from the original one.")
                reviewed.append(item)
            elif decision:
                # Older reviews only authorized a paper selection.
                if decision["action"] == "keep" and decision.get("recommendation") == "BET":
                    item.update(review="keep", recommendation="BET", reason=decision["reason"])
                else:
                    item.update(review="paper only", reason="The earlier review covered a paper bet only.")
                reviewed.append(item)
            elif now - prematch.instant(saved["observed_at"]) > trial.AGE:
                item.update(review="expired", reason="The original review window expired.")
                reviewed.append(item)
            else:
                review.append(saved)
        ranked.append(item)
    def current(items):
        return [item for item in items
                if daily_prices.upcoming(prematch.instant(item["kickoff"]), now, zone)
                and now - prematch.instant(item["observed_at"]) <= trial.AGE]

    restricted, exchanges = current(restricted), current(exchanges)
    counts = Counter(q["book"] for item in ranked + restricted + exchanges
                     for q in [item["quote"], *(alt["quote"] for alt in item["alternatives"])])
    return {"date": str(now.astimezone(zone).date()), "zone": timezone, "as_of": now.isoformat(),
            "sources": daily_prices.SOURCES, "price_pairs_by_source": counts, "errors": errors,
            **trial.shortlist(reviewed), "paper_review": trial.rank(review),
            "previously_kept_at_original_price": trial.rank(kept),
            "ranked": ranked, "restricted": restricted, "exchanges": exchanges, "skipped": skipped}


def run(args):
    import json
    import sys
    if args.today:
        return board(args.zone)
    if args.pending:
        return trial.due(datetime.now(UTC))
    if args.report:
        return trial.report()
    submission = json.load(sys.stdin)
    operation = trial.review if args.review else trial.settle
    return operation(submission, datetime.now(UTC))
