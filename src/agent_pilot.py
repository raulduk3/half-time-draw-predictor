"""One blind retrospective trial. Archived odds lack observation times."""

import argparse
import json
from pathlib import Path
import re
from urllib.parse import quote
from xml.etree import ElementTree
from zipfile import ZipFile

import pandas as pd

from src import agent_trial as trial
from src.experiments import digest
from src.half_models import FirstHalf, KEY, SCORES

OUT = Path("data/processed/agent_pilot")
BASE = ("https://raw.githubusercontent.com/santos-guidev/Dados_Futebol/"
        "4440cb0dd959fe6f2961ccdb23d83e92c1a62c2c/Bases_de_Dados/FootyStats/")
FILES = json.loads(Path(__file__).with_name("pilot_sources.json").read_text())
SPLIT = pd.Timestamp("2025-07-01")
END = pd.Timestamp("2026-01-01")
HEAD = {"B": "Id_Jogo", "C": "League", "E": "Date", "G": "Home", "H": "Away",
        "I": "Goals_H_HT", "J": "Goals_A_HT", "L": "Goals_H_FT", "M": "Goals_A_FT",
        "Q": "Odd_H_HT", "R": "Odd_D_HT", "S": "Odd_A_HT",
        "Z": "Odd_H_FT", "AA": "Odd_D_FT", "AB": "Odd_A_FT"}


def source(name):
    path = OUT / "sources" / name
    if not path.exists():
        import requests
        league, year = path.stem.rsplit("_", 1)
        url = BASE + quote(f"{league}_{year}{int(year)+1}.xlsx")
        response = requests.get(url, timeout=25)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    if digest(path) != FILES[name]:
        raise ValueError(f"Source changed: {name}")
    return path


def sheet(name, columns):
    """Read only the specified columns of the pinned, inline-string workbooks."""
    with ZipFile(source(name)) as book:
        rows = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
    keys = ["B", "E", "C", "G", "H", *columns]
    def extract(row):
        values = {}
        for cell in row:
            key = re.sub(r"\d+$", "", cell.get("r"))
            if key in keys:
                values[key] = "".join(cell.itertext())
        return [values.get(k) for k in keys]

    if extract(rows[0]) != [HEAD[k] for k in keys]:
        raise ValueError("Unknown sheet format")
    f = pd.DataFrame([extract(row) for row in rows[1:]], columns=["match", *KEY, *columns])
    f.Date = pd.to_datetime(f.Date.astype(float), unit="D", origin="1899-12-30").dt.normalize()
    if (f[KEY + ["match"]].isna().any().any() or not f.match.is_unique or f.duplicated(KEY).any()
            or not f.league.eq(name.split("_")[0]).all()):
        raise ValueError("Unresolved fixtures")
    f[columns] = f[columns].astype(float)
    return f


def dataset(test, columns):
    return pd.concat([sheet(name, columns) for name in FILES if name.endswith("_2025.xlsx") == test],
                     ignore_index=True)


def freeze():
    train = dataset(False, list("IJLM")).rename(columns=dict(zip("IJLM", SCORES)))
    train["ft_only"] = False
    odds = ["Q", "R", "S", "Z", "AA", "AB"]
    test = dataset(True, odds)
    if (train.Date.max() >= SPLIT or test.Date.min() < SPLIT or set(train.match) & set(test.match)
            or not test.match.is_unique or test.duplicated(KEY).any()):
        raise ValueError("Invalid split")
    test = test[(test.Date < END) & test[odds].gt(1).all(axis=1)]
    selected = []
    for league, games in test.groupby("league"):
        model = FirstHalf(train[train.league.eq(league)], SPLIT)
        for row in games.itertuples():
            item = trial.baseline([row.Q, row.R, row.S], [row.Z, row.AA, row.AB])
            if item["selected"]:
                external = model.predict(league, row.HomeTeam, row.AwayTeam, row.Date)
                selected.append(dict(match=row.match, id=trial.checksum(row.match)[:10],
                                     kickoff=str(row.Date.date()), **item, **external))
    plan = {"train": len(train), "test": len(test), "last_train": str(train.Date.max().date()),
            "first_test": str(test.Date.min().date()), "last_test": str(test.Date.max().date()),
            "selected": len(selected), "games": trial.rank(selected)}
    seal_path = OUT / "plan.json"
    trial.seal(seal_path, plan)
    keys = ["id", "price", "stage3_a", "market", "venue_poisson", "ht_dixon_coles"]
    cards = [{k: game.get(k) for k in keys} for game in plan.pop("games")]
    (OUT / "blind.json").write_text(json.dumps(cards, allow_nan=False))
    print(plan)


def settle(reviews):
    plan = trial.read(OUT / "plan.json")
    actions = trial.choices(reviews, [g["id"] for g in plan["games"]])
    trial.seal(OUT / "decisions.json", {"plan": trial.checksum(plan), "actions": actions})
    results = dataset(True, ["I", "J"]).set_index("match")
    rows = []
    for g in plan["games"]:
        score = results.loc[g["match"], ["I", "J"]].astype(float)
        if not (score.ge(0) & score.mod(1).eq(0)).all():
            raise ValueError("Incomplete half-time result")
        rows.append({**g, **actions[g["id"]], "draw": bool(score.I == score.J)})
    trial.seal(OUT / "ledger.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["freeze", "settle", "report"])
    args = parser.parse_args()
    if args.step == "freeze":
        freeze()
    else:
        if args.step == "settle":
            import sys
            settle(json.load(sys.stdin))
        print(json.dumps(trial.comparison(trial.read(OUT / "ledger.json")), indent=2))
