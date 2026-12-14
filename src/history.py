from pathlib import Path

import numpy as np
import pandas as pd


PROCESSED = Path("data/processed")
BUNDLED = PROCESSED / "mega_dataset_v2.parquet"
ENRICHED = PROCESSED / "mega_dataset_v3.parquet"
LOCAL = PROCESSED / "current"
UPDATED = LOCAL / "matches.parquet"


def dataset_path() -> Path:
    return next((p for p in (UPDATED, ENRICHED) if p.is_file()), BUNDLED)


class MatchHistory:
    """Index both sides of each match in date order for pre-match lookups."""

    def __init__(self, matches: pd.DataFrame):
        sides = []
        for team, side, other, venue, opponent in [
            ("HomeTeam", "H", "A", "home", "away"),
            ("AwayTeam", "A", "H", "away", "home"),
        ]:
            fields = {
                team: "team", "Date": "Date", f"HT{side}G": "gf", f"HT{other}G": "ga",
                f"xg_{venue}": "xg", f"xg_{opponent}": "xga", f"FT{side}G": "goals",
            }
            fields.update({side + stat: stat.lower() for stat in ("S", "ST", "C", "F", "Y", "R")})
            sides.append(matches.filter(items=fields).rename(columns=fields))

        games = pd.concat(sides, ignore_index=True).sort_values("Date", kind="stable")
        self.teams = games.groupby("team", sort=False).indices
        self.dates = pd.DatetimeIndex(games["Date"])
        self.stats = games.drop(columns=["Date", "team"]).to_numpy(dtype=float)
        self.columns = games.columns.drop(["Date", "team"])
        self.leagues = {}
        self.encodings = {}
        if "league" in matches:
            columns = ["league", "Date", "y_ht_draw", "league_encoded", "country_encoded"]
            for league, group in matches.filter(items=columns).groupby("league"):
                group = group.sort_values("Date")
                encoded = group.filter(items=["league_encoded", "country_encoded"])
                self.encodings[league] = encoded.ffill().iloc[-1].dropna().to_dict()
                if "y_ht_draw" in group:
                    outcomes = group.set_index("Date")["y_ht_draw"].dropna()
                    self.leagues[league] = outcomes.expanding(min_periods=50).mean()

    def form(self, team: str, before: pd.Timestamp) -> dict[str, float]:
        positions = self.teams.get(team)
        if positions is None:
            return {}
        stop = self.dates.take(positions).searchsorted(before)
        if not stop:
            return {}
        recent = positions[max(0, stop - 5):stop]
        result = {"days_since_last": (before - self.dates[recent[-1]]).days}
        data = dict(zip(self.columns, self.stats[recent].T))
        for name in ("gf", "ga", "xg", "xga"):
            if name in data:
                values = data[name]
                if np.isfinite(values).sum() >= (3 if name.startswith("x") else 1):
                    result[name + "_r5"] = np.nanmean(values)
        if "gf_r5" in result and "ga_r5" in result:
            result["gd_r5"] = result["gf_r5"] - result["ga_r5"]
        if "xg_r5" in result and "xga_r5" in result:
            result["xg_diff_r5"] = result["xg_r5"] - result["xga_r5"]
            diff = data["goals"] - data["xg"]
            if np.isfinite(diff).sum() >= 3:
                result["goals_minus_xg_r5"] = np.nanmean(diff)

        for stat in ("s", "st", "c", "f", "y", "r"):
            if stat in data and np.isfinite(data[stat]).any():
                result[f"h{stat}_r5"] = result[f"a{stat}_r5"] = np.nanmean(data[stat])
        if "s" in data and "st" in data:
            valid = np.isfinite(data["s"]) & np.isfinite(data["st"])
            shots = data["s"][valid].sum()
            if shots > 0:
                result["hs_ratio_r5"] = result["as_ratio_r5"] = data["st"][valid].sum() / shots
        return result

    def league_features(self, league: str, before: pd.Timestamp) -> dict[str, float]:
        result = self.encodings.get(league, {}).copy()
        rates = self.leagues.get(league)
        if rates is not None:
            end = rates.index.searchsorted(before - pd.Timedelta(days=30))
            if end and pd.notna(rates.iloc[end - 1]):
                result["league_ht_draw_rate_historical"] = rates.iloc[end - 1]
        return result
