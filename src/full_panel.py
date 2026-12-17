"""Offline installation check. All quotes, lineup changes and player inputs are synthetic."""

from datetime import UTC, datetime, timedelta
import json
from math import isfinite, log

from src import model_panel, prematch

REQUIRED = {"market", "calibrated", "A", "B", "C", "D", "V4_A", "V4_B",
            "venue_poisson", "ht_dixon_coles", "injuries", "lineup", "joint"}


def players(features, market):
    """Apply the frozen player study to a row of prior lineup statistics."""
    import pandas as pd
    from src import player_simulation, player_study, team_changes

    frozen = json.loads((model_panel.FROZEN / "players.json").read_text())
    frame = pd.DataFrame([features])
    frame["market_logit"] = log(market / (1 - market))
    home, away = player_study.rates(frame, frozen["goals"])
    base = team_changes.predict(frame, frozen["market"])
    exact = player_simulation.draw_probability(home, away)
    simulated = player_simulation.simulate(home, away, frozen["repeats"], frozen["seed"])
    return {"exact": float(exact[0]), "simulated": float(simulated[0]),
            "blend": float((base + frozen["player_weight"] * (exact - base))[0]),
            "player_weight": frozen["player_weight"]}


def demo():
    from src.daily_prices import snapshot

    now = datetime(2026, 12, 17, 14, tzinfo=UTC)
    sample = snapshot("E0 | Arsenal v Chelsea | 2026-12-17", now + timedelta(hours=1),
                      "Synthetic", "https://example.org/demo", [2.2, 3.4, 3.6], [3.1, 2.05, 4.2], now)
    result = prematch.assess(sample, now)
    result["changes"] = {"features": {"absent_attack": 1, "absent_defence": 0,
                                      "absent_other": 1, "imbalance": 0}}
    panel = model_panel.diagnostic(result, availability={"injured": 2, "doubtful": 1},
                                   bundled=True, history_end=datetime(2026, 12, 16, tzinfo=UTC))
    values = panel["probabilities"]
    missing = REQUIRED - values.keys()
    if missing:
        raise ValueError(f"Missing forecasts: {sorted(missing)}. " + " ".join(panel["notes"]))
    simulation = players(dict(home_shots=4.1, away_shots=3.5, home_xg=.45, away_xg=.36,
                              home_against=.34, away_against=.39), values["market"])
    if not all(isfinite(x) and 0 <= x <= 1 for x in [*values.values(), *simulation.values()]):
        raise ValueError("Invalid forecast")
    return {"mode": "synthetic offline example", "fixture": result["fixture"],
            "models": panel, "player_simulation": simulation,
            "research_blend": model_panel.decision(panel, 2.05)["research_blend"],
            "recommendation": "NO BET", "reason": "Synthetic input. No live offer."}


def player_forecast(stats, result):
    """Use a sourced, complete team sheet and per-player totals through an earlier day."""
    import pandas as pd
    from src import player_simulation
    from src.experiments import KEY

    teams = model_panel.identify(result)
    if not teams:
        raise ValueError("The player study requires a supported league")
    prematch.fields(stats, {"fixture", "source", "published_at", "observed_at", "through",
                            "home", "away"})
    prematch.sourced(stats, result["fixture"])
    cutoff = prematch.instant(result["as_of"])
    published = prematch.instant(stats["published_at"])
    if (not published <= prematch.instant(stats["observed_at"]) <= cutoff
            or prematch.instant(stats["through"]).date() >= published.date()
            or published < prematch.instant(result["kickoff"]) - timedelta(hours=2)):
        raise ValueError("Expected an earlier day of statistics and a pre-match team sheet")
    rows = []
    match = dict(zip(KEY, [result["kickoff"], *teams]))
    for side in ("home", "away"):
        if not isinstance(stats[side], list) or len(stats[side]) != 11:
            raise ValueError("Supply eleven verified starters per team")
        for row in stats[side]:
            prematch.fields(row, {"player_id", "starts", "shots", "xg", "against"})
            if (not isinstance(row["player_id"], str) or not row["player_id"].strip()
                    or any(type(row[k]) is not int for k in ("starts", "shots"))
                    or any(type(row[k]) not in (float, int) or not isfinite(row[k]) or row[k] < 0
                           for k in ("starts", "shots", "xg", "against"))
                    or row["xg"] > row["shots"] or not row["starts"] and (row["shots"] or row["against"])):
                raise ValueError("Invalid prior player totals")
            rows.append(dict(match, side=side, **row))
    frame = pd.DataFrame(rows)
    features = player_simulation.lineup_features(frame, frame).iloc[0].to_dict()
    return players(features, result["ht_draw"])
