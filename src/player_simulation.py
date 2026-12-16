"""Estimate first-half score distributions from historical starter records."""

from html import unescape
import unicodedata

import numpy as np
import pandas as pd

from src import team_changes as tc
from src.experiments import KEY


def _name(value):
    text = unicodedata.normalize("NFKD", unescape(value).casefold())
    return "".join(c for c in text if c.isalnum())


def link_players(starters, shots):
    """Accept one-to-one identities within a single team and game only."""
    keys = ["game_id", "side"]
    identity = keys + ["full_name"]

    def unique(rows, player):
        rows = rows.dropna(subset=keys + ["name", player]).copy()
        rows["full_name"] = rows.name.map(_name)
        one_id = rows.groupby(identity)[player].transform("nunique").eq(1)
        one_name = rows.groupby(keys + [player]).full_name.transform("nunique").eq(1)
        return rows[one_id & one_name & rows.full_name.ne("")]

    lookup = unique(starters, "player_id")[identity + ["player_id"]].drop_duplicates()
    return unique(shots, "shooter_id").merge(lookup, on=identity, validate="many_to_one")


def prior_stats(starts, linked, chances):
    """Sum earlier days only. An uncovered fixture contributes no exposure."""
    rows = starts[["Date", "player_id", "game_id", "side"]].copy()
    rows["Date"] = pd.to_datetime(rows.Date).dt.normalize()
    rows.loc[rows.Date >= tc.TEST, "game_id"] = np.nan
    rows["starts"] = rows.game_id.notna().astype(int)
    credits = linked.groupby(["game_id", "player_id"]).xg.agg(shots="size", xg="sum")
    conceded = chances.groupby(["game_id", "side"]).xg.sum().rename("against")
    rows["opponent"] = rows.side.map({"home": "away", "away": "home"})
    rows = rows.join(credits, on=["game_id", "player_id"]).join(conceded, on=["game_id", "opponent"])
    keys = ["player_id", "Date"]
    daily = rows.groupby(keys, sort=True)[["starts", "shots", "xg", "against"]].sum()
    totals = daily.groupby(level=0).cumsum()
    prior = totals.groupby(level=0).shift(fill_value=0)
    return rows[keys].join(prior, on=keys)


def lineup_features(starters, prior):
    """Shrink sparse histories toward fixed per-start means for ten starts."""
    rows = starters[KEY + ["side"]].copy()
    if (not rows.side.isin(["home", "away"]).all()
            or not rows.groupby(KEY + ["side"]).size().eq(11).all()
            or not starters.groupby(KEY).player_id.nunique().eq(22).all()):
        raise ValueError("Require two distinct starting elevens")
    for stat, mean in {"shots": .35, "xg": .035, "against": .385}.items():
        rows[stat] = (prior[stat] + 10 * mean) / (prior.starts + 10)
    rows["known"] = prior.starts.gt(0)
    sides = rows.groupby(KEY + ["side"]).agg(shots=("shots", "sum"), xg=("xg", "sum"),
                                            against=("against", "mean"), known=("known", "sum"))
    wide = sides.unstack("side")
    wide.columns = [f"{side}_{stat}" for stat, side in wide.columns]
    return wide.reset_index()


def draw_probability(home, away):
    """Sum P(H=k) P(A=k) over every tied score via the Bessel series."""
    h, a = np.asarray(home, float), np.asarray(away, float)
    if h.shape != a.shape or not np.isfinite(h+a).all() or (h < 0).any() or (a < 0).any():
        raise ValueError("Expected paired nonnegative goal rates")
    return np.exp(-h-a) * np.i0(2 * np.sqrt(h*a))


def simulate(home, away, repeats=20_000, seed=42):
    """Draw independent first-half goals in batches to bound memory use."""
    rng = np.random.default_rng(seed)
    rates = np.column_stack((home, away))
    draws = np.empty(len(rates))
    for start in range(0, len(rates), 64):
        batch = rates[start:start+64]
        scores = rng.poisson(batch, size=(repeats, *batch.shape))
        draws[start:start+64] = (scores[:, :, 0] == scores[:, :, 1]).mean(axis=0)
    return draws
