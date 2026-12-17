"""Blend every available forecast for each single and choose the two best half-time draw bets."""

import json
import os
from math import isfinite
from pathlib import Path

from src.prematch import draw_probability

DEFAULT = Path(__file__).with_name("research.json")
# Forecasts built on the offered book's own half-time prices. Its margin keeps them below break-even.
SAME_BOOK = {"market", "calibrated", "lineup", "injuries", "joint"}


def settings(path=None):
    """Read the weights and the number of games in each pick list. HALF_TIME_RESEARCH can name another file."""
    path = Path(path or os.environ.get("HALF_TIME_RESEARCH") or DEFAULT)
    config = json.loads(path.read_text())
    weights = config.get("weights") if isinstance(config, dict) else None
    if (set(config) != {"weights", "top"} or not isinstance(weights, dict) or "default" not in weights
            or type(config["top"]) is not int or config["top"] < 1
            or not all(isinstance(k, str) and type(v) in (int, float) and isfinite(v) and v >= 0
                       for k, v in weights.items())):
        raise ValueError("Settings need weights with a default and a positive top")
    return config


def estimates(game):
    """Every model forecast, plus the margin-free draw probability of each other bookmaker."""
    values = dict(game["models"]["probabilities"])
    for alt in game.get("alternatives", []):
        quote = alt["quote"]
        values["market:" + quote["book"]] = draw_probability(quote["ht_1x2"])
    for name, p in values.items():
        if not (isinstance(p, (int, float)) and isfinite(p) and 0 <= p <= 1):
            raise ValueError(f"Invalid forecast from {name}")
    return values


def weight(name, weights):
    if name in weights:
        return weights[name]
    if name.startswith("market:"):
        return weights.get("other_markets", weights["default"])
    return weights["default"]


def blend(values, weights):
    total = sum(weight(name, weights) for name in values)
    if not total:
        return None
    return sum(weight(name, weights) * p for name, p in values.items()) / total


def score(game, weights):
    """The blended probability that the half ends level, and the expected return of one unit at the price."""
    price = game["price"]
    values = estimates(game)
    models = {name: {"p": p, "edge": p * price - 1, "weight": weight(name, weights),
                     "same_book": name in SAME_BOOK}
              for name, p in sorted(values.items())}
    probability = blend(values, weights)
    quote = game["quote"]
    return {"id": game["id"], "fixture": game["fixture"], "kickoff": game["kickoff"],
            "book": quote["book"], "source": quote["source"], "observed_at": game["observed_at"],
            "price": price, "break_even": 1 / price, "probability": probability,
            "expected_return": None if probability is None else probability * price - 1,
            "spread": max(values.values()) - min(values.values()),
            "clear": [name for name, m in models.items() if m["edge"] > 0],
            "count": len(models), "notes": game["models"]["notes"], "models": models}


def score_all(games, config):
    """Every single, highest expected return first."""
    rows = [score(game, config["weights"]) for game in games]
    rows.sort(key=lambda r: (r["probability"] is None, -(r["expected_return"] or 0), r["id"]))
    return rows


def picks(rows, top):
    """The best expected return and the most likely level half. Both lists draw on the same rows."""
    rated = [r for r in rows if r["probability"] is not None]
    value = sorted(rated, key=lambda r: (-r["expected_return"], r["id"]))[:top]
    likely = sorted(rated, key=lambda r: (-r["probability"], r["id"]))[:top]
    return {"best_value": value, "most_likely": likely}
