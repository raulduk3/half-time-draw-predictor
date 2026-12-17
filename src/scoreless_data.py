"""Read pinned public inputs. Only the explicit fetch command uses the network."""

import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src.experiments import KEY, digest
from src.merge_understat_xg import TEAM_MAP
from src.scoreless import UNDER, OVER, direct_prices, early_chances, level_chances

ROOT = Path("data/processed/scoreless")
FLASH = ROOT / "prices_public/flash"
ZIP = ROOT / "shots_public/Final.zip"
HISTORY = Path("data/processed/mega_dataset_v2.parquet")
FIXTURES = Path("data/xg/understat_all_xg.csv")
PERIOD = ROOT / "level.csv"
SOURCES = json.loads(Path(__file__).with_name("scoreless_sources.json").read_text())
DIVISIONS = {"Championship": "E1", "League One": "E2", "League Two": "E3", "Premier League": "E0",
             "Ligue 1": "F1", "Ligue 2": "F2", "2 Bundesliga": "D2", "Bundesliga": "D1",
             "Serie A": "I1", "Serie B": "I2", "Laliga": "SP1", "Laliga2": "SP2"}
SHOTS = {"Total_Shots_Home_HT": "home_shots", "Total_Shots_Away_HT": "away_shots",
         "Shots_On_Target_Home_HT": "home_on", "Shots_On_Target_Away_HT": "away_on"}
DRAW = ["Odd_1_HT", "Odd_X_HT", "Odd_2_HT"]


def sources(fetch=False):
    files = {FLASH / item["name"]: item for item in SOURCES["prices"]}
    files[ZIP] = SOURCES["shots"]
    for path, item in files.items():
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(item["url"], timeout=90) as response:
                path.write_bytes(response.read())
        if digest(path) != item["sha256"]:
            raise ValueError(f"Source digest mismatch: {path}")


def prices():
    columns = ["Match_ID", "Date", "Div", "Home", "Away", "Bookie_OU_HT_0_5", UNDER, OVER,
               *DRAW, *SHOTS]
    rows = pd.concat([pd.read_csv(FLASH / item["name"], usecols=columns)
                      for item in SOURCES["prices"]], ignore_index=True)
    rows["Date"] = pd.to_datetime(rows.Date, format="%d/%m/%Y", errors="coerce")
    rows["league"] = rows.Div.str[:-10].map(DIVISIONS)
    for side in ["Home", "Away"]:
        rows[side + "Team"] = [SOURCES["aliases"].get(lg, {}).get(team, team)
                               for lg, team in zip(rows.league, rows[side])]
    prices = rows[[UNDER, OVER]].apply(pd.to_numeric, errors="coerce")
    valid = ((prices > 1) & np.isfinite(prices)).all(axis=1)
    valid &= rows.Bookie_OU_HT_0_5.notna() & ~rows.Match_ID.duplicated(keep=False)
    valid &= ~rows.duplicated(["Date", "Home", "Away"], keep=False)
    rows = rows.loc[valid].dropna(subset=KEY).drop_duplicates(KEY, keep=False).copy()
    rows["market"] = direct_prices(rows)
    rows["logit"] = np.log(rows.market / (1 - rows.market))
    return rows.rename(columns=SHOTS)


def history():
    columns = KEY + ["HTHG", "HTAG", "ft_only"]
    matches = pd.read_parquet(HISTORY, columns=columns, filters=[
        ("Date", ">=", pd.Timestamp("2020-07-01")), ("league", "in", list(DIVISIONS.values()))])
    matches = matches.dropna(subset=KEY).drop_duplicates(KEY, keep=False)
    return matches.loc[matches.ft_only.eq(False)].copy()


def understat():
    columns = ["Match ID", "Minute", "Shot xG", "Playing Team", "Opponent", "h_a",
               "x", "y", "Player ID", "Situation", "Shot Type", "Season"]
    shots = pd.read_csv(ZIP, usecols=columns, low_memory=False).rename(columns={"Match ID": "game_id"})
    if shots.duplicated().any():
        raise ValueError("Duplicate shot")
    shots["home_team"] = shots["Playing Team"].where(shots.h_a.eq("h"), shots.Opponent)
    shots["away_team"] = shots.Opponent.where(shots.h_a.eq("h"), shots["Playing Team"])
    games = early_chances(shots)
    identity = ["game_id", "home_team", "away_team"]
    fixtures = pd.read_csv(FIXTURES, usecols=identity + ["date", "league"])
    ids = shots[identity].drop_duplicates().merge(fixtures, on=identity, validate="one_to_one")
    if len(ids) != len(games):
        raise ValueError("Unresolved Understat identity")
    names = {**TEAM_MAP, "Nottingham Forest": "Nott'm Forest", "GFC Ajaccio": "Ajaccio GFCO"}
    ids["HomeTeam"] = ids.home_team.replace(names)
    ids["AwayTeam"] = ids.away_team.replace(names)
    ids["Date"] = pd.to_datetime(ids.date).dt.normalize()
    ids["league"] = ids.league.str[:3].map(dict(ENG="E0", FRA="F1", GER="D1", ITA="I1", ESP="SP1"))
    return ids[KEY + ["game_id"]].dropna().drop_duplicates(KEY, keep=False).merge(
        games, on="game_id", validate="one_to_one")


def fetch_period():
    """Build the no-price diagnostic from StatsBomb Open Data, season 2015/16."""
    if PERIOD.exists():
        return
    revision = SOURCES["statsbomb"]
    pending = {}
    for competition, league in [(2, "E0"), (11, "SP1"), (12, "I1")]:
        url = f"https://raw.githubusercontent.com/hudl/open-data/{revision}/data/matches/{competition}/27.json"
        with urlopen(url, timeout=60) as response:
            for match in json.load(response):
                pending[match["match_id"]] = league, match
    records = []
    url = "https://codeload.github.com/hudl/open-data/tar.gz/" + revision
    with urlopen(url, timeout=120) as response, tarfile.open(fileobj=response, mode="r|gz") as files:
        for member in files:
            if "/data/events/" not in member.name or not member.name.endswith(".json"):
                continue
            mid = int(Path(member.name).stem)
            if mid not in pending:
                continue
            league, game = pending.pop(mid)
            events = json.load(files.extractfile(member))
            teams = [game[s][s + "_id"] for s in ("home_team", "away_team")]
            names = [game[s][s + "_name"] for s in ("home_team", "away_team")]
            ht, total = [0, 0], [0, 0]
            ends = set()
            for i, event in enumerate(events, 1):
                if event["index"] != i or event["period"] not in (1, 2):
                    raise ValueError("Bad period or event sequence")
                kind = event["type"]["name"]
                if kind == "Half End":
                    ends.add(event["period"])
                own = kind == "Own Goal Against"
                if own or (kind == "Shot" and event["shot"]["outcome"]["name"] == "Goal"):
                    side = teams.index(event["team"]["id"]) ^ int(own)
                    total[side] += 1
                    ht[side] += int(event["period"] == 1)
            if ends != {1, 2} or total != [game["home_score"], game["away_score"]]:
                raise ValueError("Incomplete match")
            records.append(dict(Date=game["match_date"], league=league, Match_ID=mid,
                                HomeTeam=names[0], AwayTeam=names[1], HTHG=ht[0], HTAG=ht[1],
                                **level_chances(events, teams)))
            if not pending:
                break
    if pending or len(records) != 1140:
        raise ValueError("Missing event files")
    pd.DataFrame(records).sort_values(["Date", "league", "Match_ID"]).to_csv(PERIOD, index=False)
