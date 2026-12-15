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


def _model_path(name, root):
    if name not in NAMES:
        raise ValueError("Unrecognized candidate")
    return root / name / "model.pkl"


def save_model(name, model, root=ROOT):
    path = _model_path(name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps(model, protocol=5)
    with path.open("xb") as output:
        output.write(blob)
    return hashlib.sha256(blob).hexdigest()


def load_model(name, digest, root=ROOT):
    blob = _model_path(name, root).read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Candidate {name} has changed since selection")
    return pickle.loads(blob)


def match_ids(rows):
    return (rows.Date.dt.strftime("%Y-%m-%d") + "|" + rows.league + "|" +
            rows.HomeTeam + "|" + rows.AwayTeam)


def attach_candidates(reference, predictions):
    """Join once by fixture identity, in the original Stage 2 order."""
    if (not reference.match.is_unique or not predictions.match.is_unique
            or set(reference.match) != set(predictions.match)):
        raise ValueError("Reference and candidate fixtures differ")
    result = reference.copy()
    aligned = predictions.set_index("match").loc[result.match]
    for name in NAMES:
        result["Candidate " + name] = aligned[name].to_numpy()
    return result
