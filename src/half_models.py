"""Two first-half draw diagnostics. See docs/licenses and the pinned references in README."""

from functools import lru_cache
from math import isfinite
import warnings

import numpy as np
import pandas as pd

from src.dixon_coles import DixonColes
from src.player_simulation import draw_probability

SCORES = ["HTHG", "HTAG", "FTHG", "FTAG"]
KEY = ["Date", "league", "HomeTeam", "AwayTeam"]
LIVE_CUTOFF = pd.Timestamp("2022-04-30")


class FirstHalf:
    """One league, fixed cutoff, genuine half-time scores only."""

    def __init__(self, frame, cutoff):
        x = frame[KEY + SCORES + ["ft_only"]].copy()
        if (x.empty or x.isna().any().any() or x.Date.ge(cutoff).any() or x.ft_only.ne(False).any()
                or x.league.nunique() != 1 or x.duplicated(KEY).any() or x.HomeTeam.eq(x.AwayTeam).any()
                or not (x[SCORES].ge(0) & x[SCORES].mod(1).eq(0)).all().all()
                or (x.HTHG > x.FTHG).any() or (x.HTAG > x.FTAG).any()):
            raise ValueError("Require one prior league with verified half-time scores")
        self.league = x.league.iloc[0]
        self.last = x.Date.max()
        self.means = x[SCORES].mean()
        if min(self.means.FTHG, self.means.FTAG) <= 0:
            raise ValueError("Insufficient league history")
        # MatchDashboard's venue-specific ratios with five prior matches.
        self.home = self._ratios(x, "HomeTeam")
        self.away = self._ratios(x, "AwayTeam")
        # futboltipster's HT target and decay, with the project's bounded solver.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self.dc = DixonColes(xi=.0025, max_goals=8).fit(x)

    def _ratios(self, x, key):
        groups = x.groupby(key)
        cols = ["FTHG", "FTAG"]
        return ((groups[cols].sum() / self.means[cols] + 5)
                .div(groups.size() + 5, axis="index"))

    def predict(self, league, home, away, day):
        if league != self.league or home == away or self.last >= pd.Timestamp(day):
            raise ValueError("Unverified league, team or forecast date")
        if home not in self.home.index or away not in self.away.index:
            return {}
        ratio = self.home.loc[home] * self.away.loc[away]
        p = draw_probability(self.means.HTHG * ratio.FTHG, self.means.HTAG * ratio.FTAG)
        values = {"venue_poisson": float(p), "ht_dixon_coles": self.dc.predict_draw_proba(home, away)}
        if not all(isfinite(v) and 0 <= v <= 1 for v in values.values()):
            raise ValueError("Invalid first-half draw forecast")
        return values


@lru_cache(maxsize=32)
def reference(league):
    from src.scoreless_data import HISTORY

    x = pd.read_parquet(HISTORY, columns=KEY + SCORES + ["ft_only"],
                        filters=[("Date", "<", LIVE_CUTOFF), ("Date", ">=", pd.Timestamp("2019-07-01")),
                                 ("league", "==", league), ("ft_only", "==", False)])
    x = x.dropna().drop_duplicates(KEY, keep=False)
    return FirstHalf(x, LIVE_CUTOFF)
