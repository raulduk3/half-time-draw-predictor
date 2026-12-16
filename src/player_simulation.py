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
