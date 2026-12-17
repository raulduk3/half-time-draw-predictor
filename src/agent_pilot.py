"""One blind retrospective  Archived odds lack observation times."""

from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
from urllib.parse import quote
from xml.etree import ElementTree
from zipfile import ZipFile

import pandas as pd

from src.prematch import candidate_a, draw_probability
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


# Record helpers from the former daily trial, unchanged.
def baseline(ht, ft):
    p = draw_probability(ht)
    a = candidate_a(ft)
    return {"stage3_a": a, "market": p, "price": ht[1], "break_even": 1 / ht[1],
            "gross_edge": a * ht[1] - 1, "selected": a * ht[1] > 1}


def rank(games):
    """Order by gross expected units per stake, then a stable fixture ID."""
    counts = Counter(g["id"] for g in games)
    if any(n != 1 for n in counts.values()):
        raise ValueError("Duplicate event")
    return sorted(games, key=lambda g: (-g["gross_edge"], g["id"]))


def comparison(rows):
    """Compare both rules on identical fixtures. Bootstrap whole dates, including passes."""
    if not rows:
        return {"settled": 0, "verdict": "No settled Stage 3 A selections"}
    import numpy as np
    import pandas as pd
    from src import backtest

    f = pd.DataFrame(rows)
    if (not f.id.is_unique or not f.action.isin(["keep", "reject"]).all()
            or not f.draw.isin([True, False]).all() or not np.isfinite(f.price).all()
            or not f.price.gt(1).all()):
        raise ValueError("Invalid paired ledger")
    base = f.assign(event_id=f.id, commence_time=f.kickoff, stake=1,
                    net=np.where(f.draw, f.price - 1, -1.),
                    stress=np.where(f.draw, (f.price - 1) * .98, -1.))
    ai = base.copy()
    ai.loc[f.action.eq("reject"), ["stake", "net", "stress"]] = 0
    stats = backtest.paired({"Market": base, "Agent": ai})["Agent"]
    change = stats["net_delta"]
    days = len(backtest.daily(base))
    clear = days > 1 and min(change.low, stats["stress"].low, stats["net"].low) > 0
    return {"settled": len(f), "dates": days, "kept": int(ai.stake.sum()),
            "rejected": int(f.action.eq("reject").sum()),
            "rejected_winners": int((f.draw & f.action.eq("reject")).sum()),
            "stage3_net": float(base.net.sum()), "agent_net": float(ai.net.sum()),
            "stage3_stress": float(base.stress.sum()), "agent_stress": float(ai.stress.sum()),
            "difference": float(change.value),
            "intervals_95": {k: [float(stats[k].low), float(stats[k].high)] if days > 1 else None
                             for k in ("net", "stress", "net_delta")},
            "verdict": "Passed paper criteria" if clear else "No reliable improvement shown"}


def checksum(record):
    return sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def seal(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump({"data": record, "sha256": checksum(record)}, f, allow_nan=False)


def read(path):
    saved = json.loads(path.read_text())
    if checksum(saved["data"]) != saved["sha256"]:
        raise ValueError("Changed paper record")
    return saved["data"]


def choices(records, required):
    result = {}
    for row in records:
        if (set(row) != {"id", "action", "reason"} or row["id"] in result
                or row["action"] not in ("keep", "reject") or not isinstance(row["reason"], str)
                or not row["reason"].strip()):
            raise ValueError("One reason and keep/reject required per selection")
        result[row["id"]] = row
    if set(result) != set(required):
        raise ValueError("Review all and only the original selections")
    return result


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
            item = baseline([row.Q, row.R, row.S], [row.Z, row.AA, row.AB])
            if item["selected"]:
                external = model.predict(league, row.HomeTeam, row.AwayTeam, row.Date)
                selected.append(dict(match=row.match, id=checksum(row.match)[:10],
                                     kickoff=str(row.Date.date()), **item, **external))
    plan = {"train": len(train), "test": len(test), "last_train": str(train.Date.max().date()),
            "first_test": str(test.Date.min().date()), "last_test": str(test.Date.max().date()),
            "selected": len(selected), "games": rank(selected)}
    seal_path = OUT / "plan.json"
    seal(seal_path, plan)
    keys = ["id", "price", "stage3_a", "market", "venue_poisson", "ht_dixon_coles"]
    cards = [{k: game.get(k) for k in keys} for game in plan.pop("games")]
    (OUT / "blind.json").write_text(json.dumps(cards, allow_nan=False))
    print(plan)


def settle(reviews):
    plan = read(OUT / "plan.json")
    actions = choices(reviews, [g["id"] for g in plan["games"]])
    seal(OUT / "decisions.json", {"plan": checksum(plan), "actions": actions})
    results = dataset(True, ["I", "J"]).set_index("match")
    rows = []
    for g in plan["games"]:
        score = results.loc[g["match"], ["I", "J"]].astype(float)
        if not (score.ge(0) & score.mod(1).eq(0)).all():
            raise ValueError("Incomplete half-time result")
        rows.append({**g, **actions[g["id"]], "draw": bool(score.I == score.J)})
    seal(OUT / "ledger.json", rows)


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
        print(json.dumps(comparison(read(OUT / "ledger.json")), indent=2))
