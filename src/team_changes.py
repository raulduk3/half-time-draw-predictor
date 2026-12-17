"""Estimate changes in regular starters without reading scores or current match statistics."""

from collections import Counter, defaultdict, deque

import pandas as pd

from src.experiments import KEY

ATTACK = {"Centre-Forward", "Right Winger", "Left Winger", "Second Striker", "Attacking Midfield"}
DEFENCE = {"Goalkeeper", "Centre-Back", "Left-Back", "Right-Back", "Defensive Midfield"}
CHANGES = ["absent_attack", "absent_defence", "absent_other", "imbalance"]


def missing_regulars(previous, current):
    """A regular started at least four of the last five league matches."""
    if len(previous) != 5:
        raise ValueError("Require five prior starting teams")
    counts = Counter(player for eleven in previous for player in eleven)
    missing = {}
    for player, n in counts.items():
        if n >= 4 and player not in current:
            role = next(eleven[player] for eleven in reversed(previous) if player in eleven)
            missing[player] = role
    return missing


def changes(starters):
    columns = KEY + ["side", "player_id", "position"]
    rows = starters[columns].copy()
    rows["Date"] = pd.to_datetime(rows.Date).dt.normalize()
    if rows.isna().any().any() or not rows.side.isin(["home", "away"]).all():
        raise ValueError("Incomplete starter record")
    records = []
    history = defaultdict(lambda: deque(maxlen=5))
    for key, match in rows.groupby(KEY, sort=True):
        date, league, home, away = key
        season = date.year - int(date.month < 7)
        if len(match) != 22 or not match.player_id.is_unique or home == away:
            raise ValueError("Require two distinct starting elevens")
        lost = []
        for side, team in [("home", home), ("away", away)]:
            xi = match.loc[match.side.eq(side)]
            if len(xi) != 11:
                raise ValueError("Incomplete starting eleven")
            current = dict(zip(xi.player_id, xi.position))
            recent = history[season, league, team]
            if recent and recent[-1][0] >= date:
                raise ValueError("Repeated team on same date")
            if len(recent) == 5:
                lost.append(missing_regulars([players for _, players in recent], current))
            recent.append((date, current))
        if len(lost) == 2:
            roles = [role for team in lost for role in team.values()]
            attack = sum(r in ATTACK for r in roles)
            defence = sum(r in DEFENCE for r in roles)
            records.append([*key, attack, defence, len(roles) - attack - defence,
                            abs(len(lost[0]) - len(lost[1]))])
    return pd.DataFrame(records, columns=KEY + CHANGES)


def availability(sides):
    """Only use status snapshots archived before 00:00 UTC on the match date."""
    rows = sides[KEY + ["side", "observed_at", "injured", "doubtful"]].copy()
    when = pd.to_datetime(rows.observed_at, utc=True, format="mixed", errors="coerce")
    cutoff = pd.to_datetime(rows.Date, utc=True).dt.normalize()
    counts = rows[["injured", "doubtful"]]
    valid = (counts.ge(0) & counts.mod(1).eq(0)).all(axis=1)
    valid &= when.lt(cutoff) & when.ge(cutoff - pd.Timedelta(days=7))
    valid &= rows.observed_at.astype(str).str.endswith(("Z", "+00:00"))
    if rows.duplicated(KEY + ["side"]).any() or not rows.side.isin(["home", "away"]).all():
        raise ValueError("Ambiguous availability report")
    rows = rows[valid].copy()
    paired = rows.groupby(KEY).side.transform("size").eq(2)
    return rows[paired].groupby(KEY, as_index=False)[["injured", "doubtful"]].sum()


VALIDATION = pd.Timestamp("2023-07-01")
TEST = pd.Timestamp("2024-07-01")


def partitions(inputs, development):
    """Never accept a test outcome, even if an inner join would discard it."""
    if (inputs.empty or inputs[KEY].isna().any().any() or inputs.duplicated(KEY).any()
            or set(inputs) & {"HTHG", "HTAG", "result", "y_ht_draw"}
            or ("match" in inputs and inputs.match.duplicated().any())):
        raise ValueError("Require unique fixtures without outcomes")
    if (development.Date.isna().any() or development.Date.ge(TEST).any()
            or development.duplicated(KEY).any() or not development.result.isin([0, 1]).all()):
        raise ValueError("Invalid or held-out result in development")
    before = inputs[inputs.Date < TEST].merge(development[KEY + ["result"]], on=KEY,
                                              validate="one_to_one")
    parts = (before[before.Date < VALIDATION], before[before.Date >= VALIDATION],
             inputs[inputs.Date >= TEST].copy())
    if any(x.empty for x in parts):
        raise ValueError("Three non-empty periods required")
    return parts


def predict(frame, model):
    import numpy as np

    logit = model["intercept"] + frame[model["columns"]].to_numpy(float) @ model["coef"]
    return 1 / (1 + np.exp(-logit))


def fit(train, validation, extra):
    """Select regularization on validation only. Export the frozen linear predictor."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if (train.Date.max() >= VALIDATION or validation.Date.min() < VALIDATION
            or validation.Date.max() >= TEST or not set(extra) <= set(CHANGES + ["injured", "doubtful"])):
        raise ValueError("Invalid model inputs or periods")
    columns = ["market_logit", *extra]
    scaler = StandardScaler().fit(train[columns])
    x = scaler.transform(train[columns])
    trials = []
    for c in (.01, .1, 1.):
        model = LogisticRegression(C=c, random_state=42).fit(x, train.result)
        coef = model.coef_[0] / scaler.scale_
        params = {"columns": columns, "C": c, "coef": coef.tolist(),
                  "intercept": float(model.intercept_[0] - coef @ scaler.mean_)}
        p = predict(validation, params)
        params["validation_brier"] = float(((p - validation.result) ** 2).mean())
        trials.append(params)
    return min(trials, key=lambda x: x["validation_brier"])
