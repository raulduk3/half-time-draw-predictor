"""One paper unit on every Stage 3 A selection. The agent may only remove bets.
A separate panel keeps every model forecast for every single offer, for later scoring."""

from collections import Counter
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

from src.prematch import assess, candidate_a, draw_probability, instant

STATE = Path(os.environ.get("HALF_TIME_HOME") or "data/processed")
ROOT = STATE / "daily_trial"
START = datetime(2026, 12, 16, tzinfo=UTC)
AGE = timedelta(minutes=15)


def baseline(ht, ft):
    p = draw_probability(ht)
    a = candidate_a(ft)
    return {"stage3_a": a, "market": p, "price": ht[1], "break_even": 1 / ht[1],
            "gross_edge": a * ht[1] - 1, "selected": a * ht[1] > 1}


def rank(games):
    """Order by gross expected units per stake, then a stable fixture ID."""
    counts = Counter(g["id"] for g in games)
    if any(n != 1 for n in counts.values()):
        raise ValueError("Duplicate event")
    return sorted(games, key=lambda g: (-g["gross_edge"], g["id"]))


def comparison(rows):
    """Compare both rules on identical fixtures. Bootstrap whole dates, including passes."""
    if not rows:
        return {"settled": 0, "verdict": "No settled Stage 3 A selections"}
    import numpy as np
    import pandas as pd
    from src import backtest

    f = pd.DataFrame(rows)
    if (not f.id.is_unique or not f.action.isin(["keep", "reject"]).all()
            or not f.draw.isin([True, False]).all() or not np.isfinite(f.price).all()
            or not f.price.gt(1).all()):
        raise ValueError("Invalid paired ledger")
    base = f.assign(event_id=f.id, commence_time=f.kickoff, stake=1,
                    net=np.where(f.draw, f.price - 1, -1.),
                    stress=np.where(f.draw, (f.price - 1) * .98, -1.))
    ai = base.copy()
    ai.loc[f.action.eq("reject"), ["stake", "net", "stress"]] = 0
    stats = backtest.paired({"Market": base, "Agent": ai})["Agent"]
    change = stats["net_delta"]
    days = len(backtest.daily(base))
    clear = days > 1 and min(change.low, stats["stress"].low, stats["net"].low) > 0
    return {"settled": len(f), "dates": days, "kept": int(ai.stake.sum()),
            "rejected": int(f.action.eq("reject").sum()),
            "rejected_winners": int((f.draw & f.action.eq("reject")).sum()),
            "stage3_net": float(base.net.sum()), "agent_net": float(ai.net.sum()),
            "stage3_stress": float(base.stress.sum()), "agent_stress": float(ai.stress.sum()),
            "difference": float(change.value),
            "intervals_95": {k: [float(stats[k].low), float(stats[k].high)] if days > 1 else None
                             for k in ("net", "stress", "net_delta")},
            "verdict": "Passed paper criteria" if clear else "No reliable improvement shown"}


def checksum(record):
    return sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def seal(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump({"data": record, "sha256": checksum(record)}, f, allow_nan=False)


def read(path):
    saved = json.loads(path.read_text())
    if checksum(saved["data"]) != saved["sha256"]:
        raise ValueError("Changed paper record")
    return saved["data"]


def choices(records, required):
    result = {}
    for row in records:
        if (set(row) != {"id", "action", "reason"} or row["id"] in result
                or row["action"] not in ("keep", "reject") or not isinstance(row["reason"], str)
                or not row["reason"].strip()):
            raise ValueError("One reason and keep/reject required per selection")
        result[row["id"]] = row
    if set(result) != set(required):
        raise ValueError("Review all and only the original selections")
    return result


def record(game, now):
    """Keep the first eligible offer for the fixture. No results enter this path."""
    when, kick = instant(game["observed_at"]), instant(game["kickoff"])
    if not START <= when <= now < kick or now - when > AGE:
        raise ValueError("Expired or retrospective trial")
    if not game["selected"] or game.get("restriction") or game["gross_edge"] <= 0:
        raise ValueError("Only Stage 3 A single selections can enter")
    if game["id"] != checksum(game["fixture"])[:20] or set(game) & {"result", "draw", "ht", "score"}:
        raise ValueError("Require a fixture key and no results")
    path = ROOT / "forecasts" / (game["id"] + ".json")
    if not path.exists():
        seal(path, game)
    return read(path)


PANEL = ("id", "fixture", "kickoff", "observed_at", "quote", "price", "break_even", "selected",
         "restriction", "alternatives", "models")


def observe(game, now):
    """Keep the first model panel for every single offer, selected or not. No results enter this path."""
    when, kick = instant(game["observed_at"]), instant(game["kickoff"])
    if not START <= when <= now < kick or now - when > AGE:
        raise ValueError("Expired or retrospective panel")
    if game["id"] != checksum(game["fixture"])[:20] or set(game) & {"result", "draw", "ht", "score"}:
        raise ValueError("Require a fixture key and no results")
    path = ROOT / "panel" / (game["id"] + ".json")
    if not path.exists():
        seal(path, {key: game[key] for key in PANEL})
    return read(path)


def _records():
    """One record per fixture. A Stage 3 A forecast takes the place of its panel."""
    found = {}
    for folder in ("forecasts", "panel"):
        for path in sorted((ROOT / folder).glob("*.json")):
            found.setdefault(path.stem, read(path))
    return found


def _entry(key):
    for folder in ("forecasts", "panel"):
        path = ROOT / folder / (key + ".json")
        if path.exists():
            return read(path)
    raise ValueError("Unknown selection")


def _forecast(key):
    if len(key) != 20 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid event id")
    path = ROOT / "forecasts" / (key + ".json")
    if not path.exists():
        raise ValueError("Unknown selection")
    return read(path)


def shortlist(reviewed):
    """Return the reviewed matches in model order, without a second price download."""
    picks, passes = [], []
    for game in rank(reviewed):
        quote = game["quote"]
        row = {key: game[key] for key in ("id", "fixture", "kickoff", "price", "observed_at",
                                         "stage3_a", "market", "break_even", "gross_edge", "reason")}
        row.update(bet="Half-time draw", book=quote["book"], source=quote["source"],
                   recommendation=game["recommendation"])
        if game["recommendation"] == "BET":
            picks.append(row)
        else:
            passes.append(row)
    return {"recommendation": "BET" if picks else "NO BET", "picks": picks, "passes": passes}


def review(submission, now):
    agent = submission["agent"]
    if not isinstance(agent, str) or not agent.strip():
        raise ValueError("Supply the agent and model version")
    rows = submission["decisions"]
    actions = choices(rows, [r["id"] for r in rows])
    evidence = submission.get("facts", {})
    if (not isinstance(evidence, dict) or not set(evidence) <= set(actions)
            or set(submission) - {"agent", "decisions", "facts"}):
        raise ValueError("Supply evidence only for submitted decisions")
    pending, reviewed = [], []
    for key, action in actions.items():
        game = _forecast(key)
        seen = instant(game["observed_at"])
        if not seen <= now < instant(game["kickoff"]) or now - seen > AGE:
            raise ValueError("Review must precede kickoff and use a recent quote")
        path = ROOT / "reviews" / (key + ".json")
        if path.exists():
            raise ValueError("Decision already recorded")
        facts = []
        if key in evidence:
            data = {"fixture": game["fixture"], "kickoff": game["kickoff"],
                    "quotes": [game["quote"]], "facts": evidence[key]}
            facts = assess(data, now)["context"]
        recommendation = "NO BET"
        if action["action"] == "keep":
            if not game["selected"] or game.get("restriction") or game["stage3_a"] <= game["break_even"]:
                raise ValueError("A bet requires an eligible single above break-even")
            recommendation = "BET"
        pending.append((path, {**action, "recommendation": recommendation,
                               "agent": agent, "facts": facts, "forecast": checksum(game),
                               "reviewed_at": now.isoformat()}))
        reviewed.append(dict(game, recommendation=recommendation, reason=action["reason"]))
    result = shortlist(reviewed)
    for path, payload in pending:
        seal(path, payload)
    return {"reviewed": len(pending), "kept": [k for k, r in actions.items() if r["action"] == "keep"],
            **result}


def due(now):
    pending = []
    for key, game in sorted(_records().items()):
        if (instant(game["kickoff"]) + timedelta(hours=2) <= now
                and not (ROOT / "results" / (key + ".json")).exists()):
            pending.append({k: game[k] for k in ("id", "fixture", "kickoff")})
    return pending


def settle(results, now):
    from src.prematch import sourced

    outstanding = {g["id"]: g for g in due(now)}
    pending = {}
    for row in results:
        key = row["id"]
        expected = outstanding.get(key)
        if (not expected or key in pending or set(row) != {*expected, "source", "ht", "status"}
                or any(row[k] != v for k, v in expected.items()) or row["status"] != "final"):
            raise ValueError("Expected one final result for the exact outstanding fixture")
        sourced(row, expected["fixture"])
        if not isinstance(row["ht"], list) or len(row["ht"]) != 2 or not all(
                type(v) is int and v >= 0 for v in row["ht"]):
            raise ValueError("Require both half-time goals")
        pending[key] = {**row, "forecast": checksum(_entry(key)), "recorded_at": now.isoformat()}
    for key, result in pending.items():
        seal(ROOT / "results" / (key + ".json"), result)
    return {"recorded": len(pending)}


def model_scores():
    """Score each forecast and the research blend on every settled game. Paper units: one unit
    on each game where that forecast clears break-even at the recorded price."""
    from src import research

    weights = research.settings()["weights"]
    totals = {}
    games = 0
    for key, game in sorted(_records().items()):
        result = ROOT / "results" / (key + ".json")
        if not result.exists():
            continue
        score = read(result)
        allowed = {checksum(read(ROOT / folder / result.name)) for folder in ("forecasts", "panel")
                   if (ROOT / folder / result.name).exists()}
        if score["forecast"] not in allowed:
            raise ValueError("Score does not match the recorded forecast")
        draw = score["ht"][0] == score["ht"][1]
        values = research.estimates(game)
        mixed = research.blend(values, weights)
        if mixed is not None:
            values["blend"] = mixed
        games += 1
        for name, p in values.items():
            t = totals.setdefault(name, {"games": 0, "error": 0., "forecast": 0., "draws": 0,
                                         "bets": 0, "units": 0.})
            t["games"] += 1
            t["error"] += (p - draw) ** 2
            t["forecast"] += p
            t["draws"] += draw
            if p * game["price"] > 1:
                t["bets"] += 1
                t["units"] += game["price"] - 1 if draw else -1.
    scores = {name: {"games": t["games"], "brier": t["error"] / t["games"],
                     "mean_forecast": t["forecast"] / t["games"], "draw_rate": t["draws"] / t["games"],
                     "paper_bets": t["bets"], "paper_units": t["units"]}
              for name, t in sorted(totals.items())}
    return {"settled_games": games, "models": scores}


def report():
    rows = []
    reviewers = Counter()
    total = default = 0
    for path in sorted((ROOT / "forecasts").glob("*.json")):
        total += 1
        game = read(path)
        result = ROOT / "results" / path.name
        if not result.exists():
            continue
        score = read(result)
        decision = ROOT / "reviews" / path.name
        action = "keep"  # No timely review means no intervention, even after a loss.
        if decision.exists():
            choice = read(decision)
            if choice["forecast"] != checksum(game):
                raise ValueError("Review does not match forecast")
            reviewers[choice["agent"]] += 1
            action = choice["action"]
        else:
            default += 1
        if score["forecast"] != checksum(game):
            raise ValueError("Score does not match forecast")
        rows.append(dict(id=game["id"], kickoff=game["kickoff"], price=game["price"],
                         action=action, draw=score["ht"][0] == score["ht"][1]))
    stats = comparison(rows)
    if total > len(rows):
        stats["verdict"] = "Incomplete settlement"
    elif len(reviewers) > 1:
        stats["verdict"] = "Mixed reviewers. Descriptive results only."
    return {"selected": total, "outstanding": total-len(rows), "default_keep": default,
            "reviewers": dict(reviewers), **stats, "model_scores": model_scores(),
            "recommendation": "NO BET"}
