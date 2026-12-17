"""Forecast a 0–0 half separately from other half-time draws."""

from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.backtest import stakes
from src.evaluate import fit_market
from src.experiments import KEY

UNDER = "Under_HT_0_5"
OVER = "Over_HT_0_5"


def target(scores):
    half = scores[["HTHG", "HTAG"]].to_numpy(float)
    if not (np.isfinite(half) & (half >= 0) & (half == np.floor(half))).all():
        raise ValueError("Require two complete half-time scores")
    return (half == 0).all(axis=1).astype(int)


def early_chances(shots):
    """Understat lacks a period flag. Use only match minutes 0 through 29."""
    if (not shots.Minute.between(0, 120).all() or not shots.h_a.isin(["h", "a"]).all()
            or not shots["Shot xG"].between(0, 1).all() or shots.isna().any().any()):
        raise ValueError("Invalid shot")
    games = pd.DataFrame({"game_id": shots.game_id.unique()})
    for side, name in [("h", "home"), ("a", "away")]:
        early = shots.loc[shots.Minute.lt(30) & shots.h_a.eq(side)]
        groups = early.groupby("game_id")["Shot xG"]
        games[name + "_shots"] = games.game_id.map(groups.size()).fillna(0)
        games[name + "_xg"] = games.game_id.map(groups.sum()).fillna(0)
    return games


def level_chances(events, team_ids):
    """StatsBomb period one, through the first goal, including added time."""
    counts = dict(home_shots=0, away_shots=0, home_xg=0., away_xg=0.)
    for event in events:
        if event["period"] != 1:
            continue
        kind = event["type"]["name"]
        if kind == "Own Goal Against":
            break
        if kind == "Shot":
            shot = event["shot"]
            side = ("home", "away")[team_ids.index(event["team"]["id"])]
            quality = float(shot["statsbomb_xg"])
            if not 0 <= quality <= 1:
                raise ValueError("Invalid first-half xG")
            counts[side + "_shots"] += 1
            counts[side + "_xg"] += quality
            if shot["outcome"]["name"] == "Goal":
                break
    return counts


def prior_form(games, stats):
    """Shrink each team's last 12 matches toward four prior league observations."""
    if games.duplicated(KEY).any() or games[KEY].isna().any().any():
        raise ValueError("Missing or repeated fixture")
    names = [f"{side}_{stat}_{use}" for side in ("home", "away")
             for stat in stats for use in ("for", "against")]
    names.extend(["home_history", "away_history"])
    columns = [f"{side}_{stat}" for stat in stats for side in ("home", "away")]
    form = games[KEY + columns].copy()
    form["Date"] = pd.to_datetime(form.Date).dt.normalize()
    histories = defaultdict(lambda: deque(maxlen=12))
    totals = defaultdict(lambda: np.zeros(len(columns)))
    counts = defaultdict(lambda: np.zeros(len(columns)))
    records = []
    for date, daily in form.groupby("Date", sort=True):
        updates = []
        for values in daily.itertuples(index=False, name=None):
            _, league, home, away, *actual = values
            means = totals[league] / np.maximum(counts[league], 1)
            features = []
            coverage = []
            for team in (home, away):
                history = histories[league, team]
                while history and (date - history[0][0]).days > 365:
                    history.popleft()
                past = np.array([v for _, v in history]).reshape(-1, len(columns))
                n = np.isfinite(past).sum(axis=0)
                coverage.append(np.isfinite(past).all(axis=1).sum())
                features.extend((np.nansum(past, axis=0) + 4 * means) / (n + 4))
                actual = np.array(actual, dtype=float)
                updates.append((history, league, actual))
                actual = actual.reshape(-1, 2)[:, ::-1].ravel()
            records.append([date, league, home, away, *features, *coverage])
        for history, league, actual in updates:
            history.append((date, actual))
            totals[league] += np.nan_to_num(actual)
            counts[league] += np.isfinite(actual)
    return pd.DataFrame(records, columns=KEY + names)


def direct_prices(rows):
    book = rows["Bookie_OU_HT_0_5"].astype("string").str.strip()
    if (rows[KEY + ["Match_ID"]].isna().any().any() or rows.duplicated(KEY).any()
            or rows.Match_ID.duplicated().any() or book.fillna("").eq("").any()):
        raise ValueError("Require one named book and one price pair per match")
    prices = rows[[UNDER, OVER]].to_numpy(float)
    if not (np.isfinite(prices) & (prices > 1)).all():
        raise ValueError("Invalid first-half 0.5 goal price")
    implied = 1 / prices
    return implied[:, 0] / implied.sum(axis=1)


def forecasts(games, validation_start, test_start, chance_features):
    """Select penalty by validation Brier score. Never refit on later scores."""
    train = games[games.Date < validation_start]
    valid = games[(games.Date >= validation_start) & (games.Date < test_start)]
    test = games[games.Date >= test_start]
    if any(part.empty for part in (train, valid, test)) or games.duplicated(KEY).any():
        raise ValueError("Require three nonempty periods and unique matches")
    y = target(train)
    labels = target(valid)
    report = {"periods": [[len(frame), str(frame.Date.min().date()), str(frame.Date.max().date())]
                          for frame in (train, valid, test)], "penalties": {}}
    output = test[KEY + ["Match_ID"]].copy()
    output["Constant"] = y.mean()
    rates = pd.Series(y, index=train.index).groupby(train.league).mean()
    output["League"] = test.league.map(rates).fillna(y.mean())
    market = []
    if "market" in games:
        market = ["logit"]
        output["Direct"] = test.market
        curve = fit_market(valid.assign(result=labels))
        output["Market"] = np.clip(curve.predict(test.market), .01, .99)
        output["price"] = test[UNDER]
    goals = [col for col in games if "_goals_" in col]
    variants = {"Form": goals, "Chances": goals + chance_features}
    if market:
        variants.update(PriceOnly=market, PriceForm=market + goals,
                        PriceChances=market + goals + chance_features)
    for name, columns in variants.items():
        scale = StandardScaler().fit(train[columns])
        x = scale.transform(train[columns])
        v = scale.transform(valid[columns])
        trials = []
        for c in (.001, .01, .1, 1.):
            fit = LogisticRegression(C=c, random_state=42, max_iter=500).fit(x, y)
            loss = np.mean((fit.predict_proba(v)[:, 1] - labels) ** 2)
            trials.append((float(loss), c, fit))
        loss, c, fit = min(trials, key=lambda item: item[0])
        report["penalties"][name] = {"C": c, "validation_brier": loss}
        output[name] = fit.predict_proba(scale.transform(test[columns]))[:, 1]
    return output, report


def decide(plan, name):
    decisions = plan.copy()
    decisions["stake"] = stakes(plan[name], plan.price)
    return decisions


def settle(plan, results):
    if plan.Match_ID.isna().any() or not plan.stake.isin([0, 1]).all():
        raise ValueError("Invalid decision")
    ledger = plan.merge(results[KEY + ["Match_ID", "HTHG", "HTAG"]],
                        on=KEY + ["Match_ID"], how="left", validate="one_to_one")
    ledger["result"] = target(ledger)
    win = ledger.result.eq(1)
    ledger["net"] = ledger.stake * np.where(win, ledger.price - 1, -1.)
    ledger["stress"] = ledger.stake * np.where(win, (ledger.price - 1) * .98, -1.)
    return ledger
