"""Retrospective team-sheet study. Freeze predictions before reading any test scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src import candidates, experiments, scoreless_data as data, team_changes as tc
from src.experiments import KEY, PRICES, digest
from src.scoreless_study import paired_error

BASE = Path("data/processed/team_changes")
OUT = BASE / "run"
STARTERS = BASE / "lineups/starters.csv"
INJURIES = BASE / "injuries/sides.csv"
AVAILABILITY = ["injured", "doubtful"]
PANEL = ["market", "calibrated", "A", "B", "C", "D"]
IDS = KEY + ["match"]
LEAGUES = ["E0", "D1", "I1", "F1", "SP1"]


def prices():
    """Read prices and identities only, never score or performance fields."""
    ft = ["Odd_1_FT", "Odd_X_FT", "Odd_2_FT"]
    cols = ["Match_ID", "Div", "Date", "Home", "Away", "Bookie_1X2_HT", "Bookie_1X2_FT",
            *data.DRAW, *ft]
    frames = []
    for item in data.SOURCES["prices"]:
        path = data.FLASH / item["name"]
        if digest(path) != item["sha256"]:
            raise ValueError("Archive changed")
        frames.append(pd.read_csv(path, usecols=cols))
    rows = pd.concat(frames, ignore_index=True)
    rows["Date"] = pd.to_datetime(rows.Date, format="%d/%m/%Y")
    rows["league"] = rows.Div.str[:-10].map(data.DIVISIONS)
    for side in ("Home", "Away"):
        rows[side + "Team"] = [data.SOURCES["aliases"].get(lg, {}).get(name, name)
                               for lg, name in zip(rows.league, rows[side])]
    rows = rows.rename(columns={"Match_ID": "match", **dict(zip(ft, PRICES))})
    rows = rows.dropna(subset=IDS).drop_duplicates(KEY, keep=False).drop_duplicates("match", keep=False)
    odds = rows[data.DRAW + PRICES].to_numpy(float)
    valid = (np.isfinite(odds) & (odds > 1)).all(axis=1)
    same = rows.Bookie_1X2_HT.eq("bet365") & rows.Bookie_1X2_FT.eq("bet365")
    rows = rows[valid & same & rows.league.isin(LEAGUES)].copy()
    implied = 1 / rows[data.DRAW].to_numpy(float)
    rows["market"] = implied[:, 1] / implied.sum(axis=1)
    rows["market_logit"] = np.log(rows.market / (1 - rows.market))
    rows["price"] = rows.Odd_X_HT
    return rows[IDS + PRICES + ["market", "market_logit", "price"]]


def history(held_out):
    # The parquet filter separates outcomes before they reach feature or model code.
    date_filter = ("Date", ">=" if held_out else "<", tc.TEST)
    cols = KEY + ["HTHG", "HTAG", "ft_only"]
    frame = pd.read_parquet(data.HISTORY, columns=cols,
                            filters=[date_filter, ("league", "in", LEAGUES)])
    frame = frame.drop_duplicates(KEY, keep=False)
    scores = frame[["HTHG", "HTAG"]].to_numpy(float)
    valid = (np.isfinite(scores) & (scores >= 0) & (scores == np.floor(scores))).all(axis=1)
    frame = frame.loc[valid & frame.ft_only.eq(False)].copy()
    frame["result"] = frame.HTHG.eq(frame.HTAG).astype(int)
    return frame


def weights(valid):
    """Nonnegative weights sum to one. Use no test information to set them."""
    if valid.Date.min() < tc.VALIDATION or valid.Date.max() >= tc.TEST:
        raise ValueError("Only validation rows can determine weights")
    x, y = valid[PANEL].to_numpy(float), valid.result.to_numpy(float)
    n = len(PANEL)
    opt = minimize(lambda w: np.mean((x @ w - y) ** 2), np.ones(n) / n,
                   bounds=[(0, 1)] * n, constraints={"type": "eq", "fun": lambda w: sum(w) - 1},
                   method="SLSQP", options={"ftol": 1e-12})
    if not opt.success:
        raise ValueError(opt.message)
    w = np.where(opt.x < 1e-8, 0., opt.x)
    return dict(zip(PANEL, (w / sum(w)).tolist()))


def fit_study(frame, development, with_injuries):
    train, valid, test = tc.partitions(frame, development)
    valid = valid.copy()
    rules = {"calibrated": [], "lineup": tc.CHANGES}
    if with_injuries:
        rules.update(injuries=AVAILABILITY, joint=tc.CHANGES + AVAILABILITY)
    models = {key: tc.fit(train, valid, extra) for key, extra in rules.items()}
    names = ["market", *models]
    for part in (valid, test):
        for name, model in models.items():
            part[name] = tc.predict(part, model)
    meta = {"models": models, "periods": [[len(part), str(part.Date.min().date()),
                                          str(part.Date.max().date())] for part in (train, valid, test)]}
    if not with_injuries:
        # Freeze all historical team rates at the end of training, even during validation.
        past = development.loc[development.Date < tc.VALIDATION, KEY + ["HTHG", "HTAG"]]
        frozen = experiments.frozen_models()
        for part in (valid, test):
            x = candidates.features(part[KEY + PRICES], past)
            for name, model in frozen.items():
                part[name] = model.predict_proba(x)
        meta["weights"] = weights(valid)
        test["blend"] = sum(test[k] * w for k, w in meta["weights"].items())
        names += [*frozen, "blend"]
    meta["forecasts"] = names
    return test[IDS + ["price"] + names], meta


def freeze():
    if OUT.exists():
        raise FileExistsError("The run exists. Preserve the original forecast files.")
    development = history(False)
    quotes = prices()
    starters = pd.read_csv(STARTERS, parse_dates=["Date"])
    rows = starters[starters.league.isin(LEAGUES) & starters.Date.ge("2021-07-01")]
    changes = tc.changes(rows)
    main = quotes.merge(changes, on=KEY, validate="one_to_one")
    health = tc.availability(pd.read_csv(INJURIES, parse_dates=["Date"]))
    subset = main.merge(health, on=KEY, validate="one_to_one")
    specs = {"all": main, "england": subset}
    manifest = {"inputs": {str(p): digest(p) for p in (STARTERS, INJURIES, data.HISTORY)},
                "primary": "lineup minus calibrated Brier", "studies": {}}
    plans = {}
    for name, frame in specs.items():
        plans[name], manifest["studies"][name] = fit_study(frame, development, name == "england")
    OUT.mkdir()
    for name, plan in plans.items():
        path = OUT / f"{name}.parquet"
        plan.to_parquet(path, index=False)
        manifest["studies"][name]["sha256"] = digest(path)
    (OUT / "freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def settle():
    if (OUT / "settled.json").exists():
        raise FileExistsError("Use report for saved results.")
    meta = json.loads((OUT / "freeze.json").read_text())
    if any(digest(Path(path)) != sha for path, sha in meta["inputs"].items()):
        raise ValueError("Inputs changed")
    plans = {}
    for name, study in meta["studies"].items():
        path = OUT / f"{name}.parquet"
        if digest(path) != study["sha256"]:
            raise ValueError("Forecasts changed")
        plans[name] = pd.read_parquet(path)
    results = history(True)
    hashes = {}
    for name, plan in plans.items():
        ledger = plan.merge(results[KEY + ["result"]], on=KEY, how="left", validate="one_to_one")
        if ledger.result.isna().any() or ledger.Date.min() < tc.TEST:
            raise ValueError("Missing outcome or overlapping periods")
        path = OUT / f"{name}_ledger.parquet"
        ledger.to_parquet(path, index=False)
        hashes[name] = digest(path)
    (OUT / "settled.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(hashes)


def report():
    frozen = json.loads((OUT / "freeze.json").read_text())
    scores = {}
    for name, sha in json.loads((OUT / "settled.json").read_text()).items():
        path = OUT / f"{name}_ledger.parquet"
        if digest(path) != sha:
            raise ValueError("Ledger changed")
        f = pd.read_parquet(path)
        study = frozen["studies"][name]
        metrics = {}
        for col in study["forecasts"]:
            p, y = f[col], f.result
            metrics[col] = {"brier": float(((p-y)**2).mean()),
                            "log_loss": float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()),
                            "delta": paired_error(f, col, "calibrated", y)}
        scores[name] = {"matches": len(f), "dates": f.Date.nunique(), "metrics": metrics,
                        "lineup_vs_direct": paired_error(f, "lineup", "market", f.result)}
        if name == "england":
            scores[name]["joint_vs_injuries"] = paired_error(f, "joint", "injuries", f.result)
        else:
            scores[name]["blend_vs_direct"] = paired_error(f, "blend", "market", f.result)
    content = json.dumps(scores, allow_nan=False, indent=2)
    (OUT / "report.json").write_text(content + "\n")
    print(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["freeze", "settle", "report"])
    {"freeze": freeze, "settle": settle, "report": report}[parser.parse_args().step]()
