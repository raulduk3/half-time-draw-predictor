"""Forecast a 0–0 half separately from other half-time draws."""

from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.backtest import stakes
from src.evaluate import fit_market
from src.experiments import KEY

UNDER = "Under_HT_0_5"
OVER = "Over_HT_0_5"


def target(scores):
    half = scores[["HTHG", "HTAG"]].to_numpy(float)
    if not (np.isfinite(half) & (half >= 0) & (half % 1 == 0)).all():
        raise ValueError("Require two complete half-time scores")
    return (half == 0).all(axis=1).astype(int)


def early_chances(shots):
    """Understat lacks a period flag. Use only match minutes 0 through 29."""
    if (not shots.Minute.between(0, 120).all() or not shots.h_a.isin(["h", "a"]).all()
            or not shots["Shot xG"].between(0, 1).all() or shots.isna().any().any()):
        raise ValueError("Invalid shot")
    games = pd.DataFrame({"game_id": shots.game_id.unique()})
    for side, name in [("h", "home"), ("a", "away")]:
        early = shots.loc[shots.Minute.lt(30) & shots.h_a.eq(side)]
        groups = early.groupby("game_id")["Shot xG"]
        games[name + "_shots"] = games.game_id.map(groups.size()).fillna(0)
        games[name + "_xg"] = games.game_id.map(groups.sum()).fillna(0)
    return games


def level_chances(events, team_ids):
    """StatsBomb period one, through the first goal, including added time."""
    counts = dict(home_shots=0, away_shots=0, home_xg=0., away_xg=0.)
    for event in events:
        if event["period"] != 1:
            continue
        kind = event["type"]["name"]
        if kind == "Own Goal Against":
            break
        if kind == "Shot":
            shot = event["shot"]
            side = ("home", "away")[team_ids.index(event["team"]["id"])]
            quality = float(shot["statsbomb_xg"])
            if not 0 <= quality <= 1:
                raise ValueError("Invalid first-half xG")
            counts[side + "_shots"] += 1
            counts[side + "_xg"] += quality
            if shot["outcome"]["name"] == "Goal":
                break
    return counts
