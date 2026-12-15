"""Freeze Stage 3 choices on validation matches before the joint replay."""

import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


NAMES = ("A", "B", "C", "D")
ROOT = Path("models/experiments")
KEY = ["Date", "league", "HomeTeam", "AwayTeam"]
PRICES = ["B365H", "B365D", "B365A"]
COLUMNS = KEY + PRICES + ["HTHG", "HTAG", "ft_only", "y_ht_draw"]


def before_test(frame, cutoff):
    return frame.loc[frame.Date < cutoff].copy()


def choose(labels, trials):
    """Prefer the first setting and simplest model on an exact tie."""
    selected = {}
    for name in NAMES:
        scores = []
        for setting, forecast in trials[name]:
            p = np.asarray(forecast, dtype=float)
            if p.shape != labels.shape or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
                raise ValueError(f"Invalid validation probabilities from {name}")
            scores.append({"setting": setting, "brier": float(np.mean((p - labels) ** 2))})
        selected[name] = {**min(scores, key=lambda x: x["brier"]), "trials": scores}
    return selected, min(NAMES, key=lambda name: selected[name]["brier"])
