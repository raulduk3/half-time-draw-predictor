"""Reconstruct the two team tables from pinned sources. This command reads no results."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import lzma
from pathlib import Path

import pandas as pd
import requests

from src.experiments import KEY, digest
from src.lineup_study import STARTERS, INJURIES
from src.scoreless_data import HISTORY

SOURCES = json.loads(Path(__file__).with_name("team_sources.json").read_text())
CODES = {"GB1": "E0", "ES1": "SP1", "IT1": "I1", "FR1": "F1", "L1": "D1", "BE1": "B1",
         "TR1": "T1", "NL1": "N1", "PO1": "P1", "SC1": "SC0", "GR1": "G1"}
FPL_NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Sheffield Utd": "Sheffield United"}


def starters(calendar):
    folder = STARTERS.parent
    for item in SOURCES["lineups"]:
        path = folder / item["name"]
        if not path.exists():
            with requests.get(item["url"], stream=True, timeout=90) as source:
                source.raise_for_status()
                tmp = path.with_suffix(".part")
                with tmp.open("wb") as output:
                    output.writelines(source.iter_content(1024 * 1024))
                if digest(tmp) != item["sha256"]:
                    raise ValueError("Unexpected lineup download")
                tmp.replace(path)
        if digest(path) != item["sha256"]:
            raise ValueError(f"Changed archive: {path}")
    clubs = ["home_club_id", "away_club_id"]
    games = pd.read_csv(folder / "games.csv", usecols=["game_id", "date", "competition_id", *clubs],
                        parse_dates=["date"]).rename(columns={"date": "Date"})
    games["league"] = games.competition_id.map(CODES)
    games = games[games.league.notna() & games.Date.ge("2019-07-01")].copy()
    for side, club in zip(["HomeTeam", "AwayTeam"], clubs):
        games[side] = [SOURCES["clubs"][lg].get(str(k)) for lg, k in zip(games.league, games[club])]
    games = games.dropna(subset=KEY).drop_duplicates(KEY, keep=False).drop_duplicates("game_id", keep=False)
    games = games.merge(calendar, on=KEY, validate="one_to_one")
    cols = ["date", "game_id", "club_id", "player_id", "player_name", "position", "type"]
    raw = pd.read_csv(folder / "game_lineups.csv", usecols=cols, parse_dates=["date"])
    rows = raw[raw.type.eq("starting_lineup")].merge(games, on="game_id", validate="many_to_one")
    rows = rows.rename(columns={"player_name": "name"})
    home = rows.club_id.eq(rows.home_club_id)
    rows["side"] = home.map({True: "home", False: "away"})
    valid = (home | rows.club_id.eq(rows.away_club_id)) & rows.date.eq(rows.Date)
    valid &= rows.player_id.gt(0) & rows.name.notna() & rows.position.notna()
    valid &= ~rows.duplicated(["game_id", "player_id"], keep=False)
    groups = [rows.game_id, rows.side]
    valid &= rows.player_id.groupby(groups).transform("size").eq(11)
    valid &= rows.position.eq("Goalkeeper").groupby(groups).transform("sum").eq(1)
    keep = valid.groupby(rows.game_id).transform("all") & rows.groupby("game_id").player_id.transform("size").eq(22)
    result = rows.loc[keep, KEY + ["side", "player_id", "name", "position"]].copy()
    result["player_id"] = result.player_id.astype(int)
    return result.sort_values(KEY + ["side", "player_id"])


def snapshot(row):
    stamp = pd.to_datetime(row.path, format="cache/%Y/%m/%d/%H%M.json.xz")
    path = INJURIES.parent / "availability" / stamp.strftime("%Y-%m-%d_%H%M.json")
    if not path.exists():
        url = f"https://raw.githubusercontent.com/Randdalf/fplcache/{SOURCES['fpl_revision']}/{row.path}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        if sha256(response.content).hexdigest() != row.sha256:
            raise ValueError("Changed FPL snapshot")
        data = json.loads(lzma.decompress(response.content))
        teams = {t["id"]: FPL_NAMES.get(t["name"], t["name"]) for t in data["teams"]}
        fields = ["code", "first_name", "second_name", "web_name", "element_type", "status", "news", "news_added"]
        players = [dict(team=teams[p["team"]], **{k: p[k] for k in fields})
                   for p in data["elements"] if p["element_type"] in (1, 2, 3, 4)]
        path.write_text(json.dumps(dict(path=row.path, sha256=row.sha256, players=players), ensure_ascii=False))
    if digest(path) != row.cache_hash:
        raise ValueError("Changed player availability")
    return json.loads(path.read_text())["players"]


def injuries(calendar):
    rows = pd.read_csv(Path(__file__).with_name("fpl_snapshots.tsv"), sep="\t")
    games = calendar[calendar.league.eq("E0")].sort_values(KEY)
    (INJURIES.parent / "availability").mkdir(exist_ok=True)
    records = []
    with ThreadPoolExecutor(4) as pool:
        for row, players in zip(rows.itertuples(), pool.map(snapshot, rows.itertuples())):
            when = pd.Timestamp(row.observed_at)
            day = when.tz_convert("UTC").normalize().tz_localize(None) + pd.Timedelta(days=1)
            for game in games[games.Date.eq(day)].to_dict("records"):
                for side in ("home", "away"):
                    team = [p for p in players if p["team"] == game[side.title() + "Team"]]
                    if not team:
                        raise ValueError("Missing team")
                    record = dict(**game, side=side, observed_at=row.observed_at)
                    for flag, field in [("i", "injured"), ("d", "doubtful")]:
                        cases = [p for p in team if p["status"] == flag]
                        if any(not p["news_added"] or pd.Timestamp(p["news_added"]) > when for p in cases):
                            raise ValueError("Late FPL news")
                        names = sorted((p["first_name"] + " " + p["second_name"]).strip() for p in cases)
                        record[field] = len(names)
                        record[field + "_names"] = json.dumps(names, ensure_ascii=False)
                    records.append(record)
    return pd.DataFrame(records)


if __name__ == "__main__":
    calendar = pd.read_parquet(HISTORY, columns=KEY).dropna().drop_duplicates(KEY, keep=False)
    for path, make, key in [(STARTERS, starters, "starter_hash"), (INJURIES, injuries, "sides_hash")]:
        path.parent.mkdir(parents=True, exist_ok=True)
        output = make(calendar).to_csv(index=False).encode()
        if sha256(output).hexdigest() != SOURCES[key]:
            raise ValueError(f"Unexpected table: {path}")
        if not path.exists():
            path.write_bytes(output)
        if digest(path) != SOURCES[key]:
            raise ValueError(f"Preserve and inspect changed input: {path}")
        print(path, digest(path))
