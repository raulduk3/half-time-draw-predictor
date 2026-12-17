"""Rank today's games for research. Weight every available forecast. The ranking never selects a bet."""

import json
import os
from math import isfinite
from pathlib import Path

from src.prematch import draw_probability

DEFAULT = Path(__file__).with_name("research.json")
RANK_BY = ("blend_edge", "best_edge", "spread")
# Forecasts built on the offered book's own half-time prices. Its margin keeps them below break-even.
SAME_BOOK = {"market", "calibrated", "lineup", "injuries", "joint"}


def settings(path=None):
    """Read the weights and the ranking rule. HALF_TIME_RESEARCH can name another file."""
    path = Path(path or os.environ.get("HALF_TIME_RESEARCH") or DEFAULT)
    config = json.loads(path.read_text())
    weights = config.get("weights") if isinstance(config, dict) else None
    if (set(config) != {"weights", "rank_by", "top"} or not isinstance(weights, dict)
            or "default" not in weights or config["rank_by"] not in RANK_BY
            or type(config["top"]) is not int or config["top"] < 0
            or not all(isinstance(k, str) and type(v) in (int, float) and isfinite(v) and v >= 0
                       for k, v in weights.items())):
        raise ValueError("Research settings need weights with a default, rank_by and top")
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
    price = game["price"]
    values = estimates(game)
    models = {name: {"p": p, "edge": p * price - 1, "weight": weight(name, weights),
                     "same_book": name in SAME_BOOK}
              for name, p in sorted(values.items())}
    mixed = blend(values, weights)
    best = max(models, key=lambda name: (models[name]["edge"], name))
    quote = game["quote"]
    return {"id": game["id"], "fixture": game["fixture"], "kickoff": game["kickoff"],
            "book": quote["book"], "source": quote["source"], "observed_at": game["observed_at"],
            "price": price, "break_even": 1 / price,
            "blend": mixed, "blend_edge": None if mixed is None else mixed * price - 1,
            "best": best, "best_edge": models[best]["edge"],
            "spread": max(values.values()) - min(values.values()),
            "clear": [name for name, m in models.items() if m["edge"] > 0],
            "count": len(models), "stage3_a_selected": game["selected"], "models": models}


def rank(games, config):
    """Highest first by the chosen measure. Mark the first `top` games for research."""
    rows = [score(game, config["weights"]) for game in games]
    key = config["rank_by"]
    rows.sort(key=lambda r: (r[key] is None, -(r[key] or 0), -r["spread"], r["id"]))
    for position, row in enumerate(rows, 1):
        row.update(rank=position, research=position <= config["top"])
    return rows
