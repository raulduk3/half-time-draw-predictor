"""Offline study of player-based half-time draw forecasts. Run freeze, settle, then report."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate, lineup_study as ls, player_simulation as sim
from src import scoreless_data as data, team_archive, team_changes as tc
from src.experiments import KEY, digest
from src.scoreless_study import metric_json, paired_error

OUT = Path("data/processed/player_simulation")
INPUTS = (ls.STARTERS, data.ZIP, data.FIXTURES, data.HISTORY)
MODELS = ["Direct", "Players", "Blend"]


def historical_shots():
    """Restrict the match IDs before any shot statistics or player links."""
    fields = ["game_id", "date", "league", "home_team", "away_team"]
    fixtures = pd.read_csv(data.FIXTURES, usecols=fields)
    fixtures["Date"] = pd.to_datetime(fixtures.date).dt.normalize()
    fixtures = fixtures.loc[fixtures.Date.lt(tc.TEST)].copy()
    names = {**data.TEAM_MAP, "Nottingham Forest": "Nott'm Forest", "GFC Ajaccio": "Ajaccio GFCO"}
    fixtures["HomeTeam"] = fixtures.home_team.replace(names)
    fixtures["AwayTeam"] = fixtures.away_team.replace(names)
    fixtures["league"] = fixtures.league.str[:3].map(
        dict(ENG="E0", FRA="F1", GER="D1", ITA="I1", ESP="SP1"))
    fixtures = fixtures.dropna(subset=KEY).drop_duplicates(KEY, keep=False)
    columns = ["Match ID", "Player", "Player ID", "Minute", "Shot xG", "h_a",
               "Playing Team", "Opponent", "x", "y", "Situation", "Shot Type"]
    shots = pd.read_csv(data.ZIP, usecols=columns, low_memory=False).rename(
        columns={"Match ID": "game_id", "Player": "name", "Shot xG": "xg"})
    shots = shots[shots.game_id.isin(fixtures.game_id)].copy()
    if (shots.duplicated().any() or not shots.Minute.between(0, 120).all()
            or not shots.h_a.isin(["h", "a"]).all() or not shots.xg.between(0, 1).all()):
        raise ValueError("Invalid historical shot archive")
    shots["side"] = shots.h_a.map({"h": "home", "a": "away"})
    shots["home_team"] = shots["Playing Team"].where(shots.h_a.eq("h"), shots.Opponent)
    shots["away_team"] = shots.Opponent.where(shots.h_a.eq("h"), shots["Playing Team"])
    identity = ["game_id", "home_team", "away_team"]
    games = shots[identity].drop_duplicates().merge(fixtures, on=identity, validate="one_to_one")
    if len(games) != shots.game_id.nunique() or not games.game_id.is_unique:
        raise ValueError("Shot archive and fixture identities differ")
    raw_id = shots["Player ID"].astype("string")
    shots["shooter_id"] = raw_id.where(raw_id.str.fullmatch(r"\d+"), raw_id.str.extract(r"\((\d+)\)$", expand=False))
    if shots.shooter_id.isna().any():
        raise ValueError("Unknown shot player ID format")
    return games[KEY + ["game_id"]], shots.loc[shots.Minute < 30, [
        "game_id", "side", "name", "shooter_id", "xg"]]


def inputs():
    if (digest(ls.STARTERS) != team_archive.SOURCES["starter_hash"]
            or digest(data.ZIP) != data.SOURCES["shots"]["sha256"]):
        raise ValueError("Unexpected starters or shots")
    players = pd.read_csv(ls.STARTERS, parse_dates=["Date"])
    players = players[players.league.isin(ls.LEAGUES)]
    games, shots = historical_shots()
    starts = players.merge(games, on=KEY, how="left", validate="many_to_one")
    shots = shots[shots.game_id.isin(starts.game_id)]
    linked = sim.link_players(starts, shots)
    priors = sim.prior_stats(starts, linked, shots)
    features = sim.lineup_features(starts, priors)
    quotes = ls.prices()[ls.IDS + ["market", "market_logit"]]
    coverage = {"historical_games": starts.game_id.nunique(), "shots": len(shots),
                "linked": len(linked), "last_history": str(starts.loc[starts.game_id.notna(), "Date"].max().date())}
    return quotes.merge(features, on=KEY, validate="one_to_one"), coverage


def design(frame):
    """One row per side. The opponent supplies the defensive context."""
    blocks = []
    for side, other in (("home", "away"), ("away", "home")):
        blocks.append(np.column_stack((np.full(len(frame), side == "home"),
                                        frame[side+"_shots"], frame[side+"_xg"],
                                        frame[other+"_against"])))
    return np.vstack(blocks)


def rates(frame, model):
    eta = design(frame) @ model["coef"] + model["intercept"]
    return np.split(np.exp(eta), 2)


def fit_goals(train, valid):
    from sklearn.linear_model import PoissonRegressor
    from sklearn.preprocessing import StandardScaler

    if train.Date.max() >= tc.VALIDATION or valid.Date.min() < tc.VALIDATION or valid.Date.max() >= tc.TEST:
        raise ValueError("Invalid player model periods")
    x = design(train)
    scaler = StandardScaler().fit(x)
    y = np.concatenate((train.HTHG, train.HTAG))
    trials = []
    for alpha in (.01, .1, 1.):
        fitted = PoissonRegressor(alpha=alpha, max_iter=500).fit(scaler.transform(x), y)
        coef = fitted.coef_ / scaler.scale_
        model = dict(alpha=alpha, coef=coef.tolist(), intercept=float(fitted.intercept_ - coef @ scaler.mean_))
        p = sim.draw_probability(*rates(valid, model))
        model["validation_brier"] = float(((p - valid.result)**2).mean())
        trials.append(model)
    return min(trials, key=lambda trial: trial["validation_brier"])


def forecasts(frame, development):
    train, valid, test = tc.partitions(frame, development)
    train = train.merge(development[KEY + ["HTHG", "HTAG"]], on=KEY, validate="one_to_one")
    market = tc.fit(train, valid, [])
    goals = fit_goals(train, valid)
    base = tc.predict(valid, market)
    diff = sim.draw_probability(*rates(valid, goals)) - base
    # Least squares on validation alone, constrained to a convex combination.
    norm = diff @ diff
    weight = float(np.clip(diff @ (valid.result.to_numpy() - base) / norm, 0, 1)) if norm else 0.
    meta = {"periods": [[len(part), str(part.Date.min().date()), str(part.Date.max().date())]
                        for part in (train, valid, test)],
            "market": market, "goals": goals, "player_weight": weight,
            "primary": "Blend minus Market Brier, paired by date", "repeats": 20_000, "seed": 42}
    test = test.sort_values(ls.IDS)
    plan = test[ls.IDS + ["home_known", "away_known"]].copy()
    plan["Constant"] = train.result.mean()
    plan["League"] = test.league.map(train.groupby("league").result.mean()).fillna(train.result.mean())
    plan["Market"] = tc.predict(test, market)
    plan["Direct"] = test.market
    h, a = rates(test, goals)
    plan["home_rate"], plan["away_rate"] = h, a
    plan["Players"] = sim.draw_probability(h, a)
    plan["Blend"] = plan.Market + weight * (plan.Players - plan.Market)
    plan["simulated"] = sim.simulate(h, a, meta["repeats"], meta["seed"])
    if not plan[[*evaluate.BASELINES, *MODELS]].apply(lambda col: col.between(0, 1)).all().all():
        raise ValueError("Invalid probability")
    return plan, meta


def freeze():
    if OUT.exists():
        raise FileExistsError("Preserve the existing forecast. Use report after settlement.")
    frame, coverage = inputs()
    plan, meta = forecasts(frame, ls.history(False))
    meta["coverage"] = coverage
    meta["inputs"] = {str(path): digest(path) for path in INPUTS}
    OUT.mkdir()
    path = OUT / "forecast.parquet"
    plan.to_parquet(path, index=False)
    meta["sha256"] = digest(path)
    content = json.dumps(meta, indent=2, allow_nan=False)
    (OUT / "freeze.json").write_text(content + "\n")
    print(content)


def settle():
    path = OUT / "ledger.parquet"
    if path.exists():
        raise FileExistsError("Already settled. Use report.")
    meta = json.loads((OUT / "freeze.json").read_text())
    forecast = OUT / "forecast.parquet"
    if digest(forecast) != meta["sha256"] or any(
            digest(p) != meta["inputs"][str(p)] for p in INPUTS):
        raise ValueError("Input or forecast changed")
    plan = pd.read_parquet(forecast)
    if plan.Date.min() < tc.TEST or set(plan) & {"result", "HTHG", "HTAG"}:
        raise ValueError("Expected sealed forecasts")
    results = ls.history(True)[KEY + ["result", "HTHG", "HTAG"]]
    ledger = plan.merge(results, how="left", on=KEY, validate="one_to_one")
    if ledger.result.isna().any():
        raise ValueError("Missing test result")
    ledger.to_parquet(path, index=False)
    (OUT / "ledger.sha256").write_text(digest(path) + "\n")
    print(len(ledger), digest(path))


def report():
    path = OUT / "ledger.parquet"
    if digest(path) != (OUT / "ledger.sha256").read_text().strip():
        raise ValueError("Ledger changed")
    frame = pd.read_parquet(path)
    rng = np.random.default_rng(42)
    details = []
    for label, part in evaluate.groups(frame.assign(date=frame.Date), {}):
        metrics = metric_json(evaluate.summarize(label, part, MODELS, 2000, rng))
        metrics["draws"] = metrics.pop("scoreless")
        metrics["paired_brier"] = {name: paired_error(part, name, "Market", part.result)
                                   for name in MODELS}
        details.append(metrics)
    (OUT / "metrics.json").write_text(json.dumps(details, allow_nan=False) + "\n")
    zero = np.exp(-frame.home_rate - frame.away_rate)
    one = zero * frame.home_rate * frame.away_rate
    tie = frame.result.eq(1)
    summary = {
        "matches": len(frame), "dates": frame.Date.nunique(), "draws": int(tie.sum()),
        "known_starters": float((frame.home_known + frame.away_known).mean()),
        "simulation_mae": float((frame.simulated - frame.Players).abs().mean()),
        "predicted_draws": {name: float(frame[name].sum()) for name in [*evaluate.BASELINES, *MODELS]},
        "scores": {name: {m: v["value"] for m, v in scores.items()}
                   for name, scores in details[0]["scores"].items()},
        "paired_brier": details[0]["paired_brier"],
        "ties_expected_observed": {
            label: [float(expected.sum()), int((tie & observed).sum())]
            for label, expected, observed in [("0-0", zero, frame.HTHG.eq(0)),
                                              ("1-1", one, frame.HTHG.eq(1)),
                                              ("2+ each", frame.Players-zero-one, frame.HTHG.ge(2))]},
    }
    content = json.dumps(summary, indent=2, allow_nan=False)
    (OUT / "summary.json").write_text(content + "\n")
    print(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    steps = {"freeze": freeze, "settle": settle, "report": report}
    parser.add_argument("step", choices=steps)
    steps[parser.parse_args().step]()
