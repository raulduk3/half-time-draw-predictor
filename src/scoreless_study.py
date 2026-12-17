"""Offline chronological comparisons for first-half under 0.5 goals."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from math import isfinite

import numpy as np
import pandas as pd

from src import backtest, evaluate, scoreless, scoreless_data as data
from src.experiments import KEY, digest

OUT = data.ROOT / "run"
CUTS = {"early": ("2023-07-01", "2024-07-01"),
        "half": ("2025-01-01", "2025-07-01"),
        "level": ("2016-01-01", "2016-03-01")}
MODELS = ["Constant", "League", "Form", "Chances"]
PRICED = ["Direct", "Market", "PriceOnly", "PriceForm", "PriceChances"]
SCORES = ["HTHG", "HTAG"]


def fixtures(study, history, quotes):
    if study == "level":
        games = pd.read_csv(data.PERIOD, parse_dates=["Date"])
        return games, ["shots", "xg"]
    if study == "early":
        teams = ["E0", "I1", "F1", "SP1", "D1"]
        base = history[history.league.isin(teams) & history.Date.lt("2025-07-01")]
        games = base.merge(data.understat(), on=KEY, how="left", validate="one_to_one")
        games = games.merge(quotes.drop(columns=list(data.SHOTS.values())), on=KEY,
                            how="left", validate="one_to_one")
        return games, ["shots", "xg"]
    # Require leagues with first-half shot coverage in the 2024/25 fitting period.
    base = history[~history.league.isin(["SP1", "SP2"]) & history.Date.ge("2024-07-01")]
    return base.merge(quotes, on=KEY, how="left", validate="one_to_one"), ["shots", "on"]


def draw_forecast(plan, selected):
    odds = selected[data.DRAW].to_numpy(float)
    valid = (np.isfinite(odds) & (odds > 1)).all(axis=1)
    implied = 1 / odds[valid]
    direct = np.full(len(plan), np.nan)
    direct[valid] = implied[:, 1] / implied.sum(axis=1)
    # Keep the market's conditional probability of a scoring draw fixed.
    plan["DrawDirect"] = np.where(direct >= plan.Direct, direct, np.nan)
    scoring_draw = (plan.DrawDirect - plan.Direct) / (1 - plan.Direct)
    plan["DrawChances"] = plan.PriceChances + (1 - plan.PriceChances) * scoring_draw


def build(study, history, quotes):
    games, stats = fixtures(study, history, quotes)
    games = games.sort_values(KEY).reset_index(drop=True)
    scoreless.target(games)
    games["home_goals"], games["away_goals"] = games.HTHG, games.HTAG
    past = scoreless.prior_form(games, ["goals", *stats])
    chance = [col for col in past if any(f"_{stat}_" in col for stat in stats)]
    source = KEY + ["Match_ID", *SCORES]
    if study != "level":
        source += ["market", "logit", scoreless.UNDER, *data.DRAW]
    matched = games[games.Match_ID.notna()][source].merge(past, on=KEY, validate="one_to_one")
    eligible = matched.loc[(matched.home_history >= 3) & (matched.away_history >= 3)]
    plan, meta = scoreless.forecasts(eligible, *CUTS[study], chance)
    meta.update(matched=len(matched), eligible=len(eligible), features=chance)
    if study != "level":
        draw_forecast(plan, eligible.loc[plan.index])
        plan = scoreless.decide(plan, "PriceChances")
    return plan, meta


def inputs():
    data.sources()
    return {str(path): digest(path) for path in [data.HISTORY, data.FIXTURES, data.PERIOD,
            Path(data.__file__).with_name("scoreless_sources.json")]}


def freeze():
    if OUT.exists():
        raise FileExistsError("Use settle or report. Preserve the original decisions.")
    manifest = {"inputs": inputs(), "studies": {}, "seed": 42, "repeats": 2000,
                "primary": "early / PriceChances versus Direct",
                "rule": "one paper unit if PriceChances * Under_HT_0_5 > 1"}
    history, quotes = data.history(), data.prices()
    plans = {}
    for name in CUTS:
        plans[name], meta = build(name, history, quotes)
        manifest["studies"][name] = meta
    OUT.mkdir()
    for name, plan in plans.items():
        path = OUT / f"{name}.parquet"
        plan.to_parquet(path, index=False)
        manifest["studies"][name]["sha256"] = digest(path)
    (OUT / "freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def settle():
    marker = OUT / "ledger.json"
    if marker.exists():
        raise FileExistsError("Use report to inspect settled results.")
    manifest = json.loads((OUT / "freeze.json").read_text())
    if inputs() != manifest["inputs"]:
        raise ValueError("Inputs changed after freeze")
    history = data.history().merge(data.prices()[KEY + ["Match_ID"]], on=KEY, validate="one_to_one")
    hashes = {}
    for name, meta in manifest["studies"].items():
        path = OUT / f"{name}.parquet"
        if digest(path) != meta["sha256"]:
            raise ValueError("Forecasts changed after freeze")
        plan = pd.read_parquet(path)
        if name == "level":
            games = pd.read_csv(data.PERIOD, parse_dates=["Date"])
            ledger = plan.merge(games[KEY + ["Match_ID", *SCORES]], on=KEY + ["Match_ID"],
                                how="left", validate="one_to_one")
            ledger["result"] = scoreless.target(ledger)
        else:
            ledger = scoreless.settle(plan, history)
        output = OUT / f"{name}_ledger.parquet"
        ledger.to_parquet(output, index=False)
        hashes[name] = digest(output)
    marker.write_text(json.dumps(hashes, indent=2) + "\n")
    print(hashes)


def paired_error(frame, candidate, reference, result):
    delta = (frame[candidate] - result) ** 2 - (frame[reference] - result) ** 2
    days = delta.groupby(frame.Date).agg(["sum", "size"])
    if days.empty:
        return None
    n = len(days)
    indices = np.random.default_rng(42).integers(n, size=(2000, n))
    sampled = days["sum"].to_numpy()[indices].sum(axis=1) / days["size"].to_numpy()[indices].sum(axis=1)
    return asdict(evaluate.interval(np.r_[delta.mean(), sampled]))


def metric_json(group):
    def bounds(value):
        return {key: number if isfinite(number) else None for key, number in asdict(value).items()}

    return {"group": group.name, "matches": group.n, "scoreless": group.draws,
            "scores": {col: {metric: bounds(v) for metric, v in values.items()}
                       for col, values in group.scores.items()},
            "differences": [dict(metric=m, model=model, best=winners, fixed=bounds(fixed),
                                 reselected=bounds(reselected), verdict=evaluate.verdict(fixed, m))
                            for m, model, winners, fixed, reselected in group.comparisons],
            "bins": [dict(model=model, bin=i, matches=n, predicted=bounds(p), observed=bounds(y))
                     for model, i, n, p, y in group.calibration]}


def report():
    hashes = json.loads((OUT / "ledger.json").read_text())
    analysis = {}
    for name, sha in hashes.items():
        path = OUT / f"{name}_ledger.parquet"
        if digest(path) != sha:
            raise ValueError("Ledger changed")
        frame = pd.read_parquet(path)
        priced = name != "level"
        names = MODELS + (PRICED if priced else [])
        ref = "Direct" if priced else "Form"
        stats = {"n": len(frame), "days": frame.Date.nunique(), "scoreless": int(frame.result.sum()),
                 "paired_brier": {}, "brier": {}}
        for col in names:
            stats["brier"][col] = float(((frame[col] - frame.result) ** 2).mean())
            stats["paired_brier"][col] = paired_error(frame, col, ref, frame.result)
        if priced:
            for col in ["PriceOnly", "PriceForm", "Market"]:
                stats["paired_brier"]["PriceChances-" + col] = paired_error(
                    frame, "PriceChances", col, frame.result)
            played = frame[frame.stake.eq(1)]
            stats["wins"] = int(played.result.sum())
            stats["selected_error"] = paired_error(played, "PriceChances", "Direct", played.result)
            stats["expected"] = {col: float(played[col].sum()) for col in ["Direct", "PriceChances"]}
            days = backtest.daily(frame.rename(columns={"Date": "commence_time"}))
            n = len(days)
            indices = np.vstack([np.arange(n), np.random.default_rng(42).integers(n, size=(2000, n))])
            replay = backtest.totals(days, indices)
            stats["paper"] = {k: asdict(evaluate.interval(v)) for k, v in replay.items()
                              if np.isfinite(v[0])}
            draws = frame.dropna(subset=["DrawDirect", "DrawChances"])
            outcome = draws.HTHG.eq(draws.HTAG).astype(int)
            stats["draw"] = {"n": len(draws), "direct": float(((draws.DrawDirect - outcome)**2).mean()),
                             "combined": float(((draws.DrawChances - outcome)**2).mean()),
                             "change": paired_error(draws, "DrawChances", "DrawDirect", outcome)}
            # Reuse the standard evaluator on the frozen table, including calibration bins.
            rng = np.random.default_rng(42)
            candidates = [col for col in names if col not in evaluate.BASELINES]
            groups = [("Full period", frame), *frame.groupby("league")]
            reports = [evaluate.summarize(label, part, candidates, 2000, rng) for label, part in groups]
            detail = json.dumps([metric_json(g) for g in reports], allow_nan=False)
            (OUT / f"{name}_metrics.json").write_text(detail + "\n")
        analysis[name] = stats
    content = json.dumps(analysis, indent=2, allow_nan=False, default=np.generic.item)
    (OUT / "summary.json").write_text(content + "\n")
    print(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["fetch", "freeze", "settle", "report"])
    command = parser.parse_args().step
    if command == "fetch":
        data.sources(fetch=True)
        data.fetch_period()
        print("Public sources ready.")
    else:
        {"freeze": freeze, "settle": settle, "report": report}[command]()


if __name__ == "__main__":
    main()
