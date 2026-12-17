"""Stage 3 estimators and strictly prior, shared forecast inputs.

``features`` never fits a transformation. Call it once for the full ordered
forecast population, then fit each candidate on the selected training rows.
All estimators return a one-dimensional draw probability from ``predict_proba``.
"""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


SETTINGS = {
    "A": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "B": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "C": [
        {"C": 0.1, "n_knots": 3},
        {"C": 1.0, "n_knots": 3},
        {"C": 1.0, "n_knots": 5},
    ],
    "D": [{"C": 0.1}, {"C": 1.0}],
}
TEAM_PRIOR_STRENGTH = 10.0
# A league without prior results gets fixed neutral values, never future data.
COLD_GOALS = 0.5
COLD_RATE = 0.5
MARKET_COLUMNS = ["market_draw_logit"]
TEAM_COLUMNS = [
    f"{side}_{stat}"
    for side in ("home", "away")
    for stat in ("ht_gf", "ht_ga", "scoreless_rate", "goal_draw_rate")
]
D_COLUMNS = MARKET_COLUMNS + ["favorite_gap", "favorite_direction"] + TEAM_COLUMNS + [
    "league_ht_goal_mean", "league_scoreless_rate", "league_goal_draw_rate",
]


def _dates(values):
    dates = pd.to_datetime(values, format="mixed", errors="raise", utc=True)
    if dates.isna().any():
        raise ValueError("Forecast and history dates must be complete")
    return dates.dt.tz_localize(None).dt.normalize()


def _complete_scores(rows):
    scores = rows[["HTHG", "HTAG"]].apply(pd.to_numeric, errors="coerce")
    values = scores.to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1)
    valid &= (values >= 0).all(axis=1) & (values == np.floor(values)).all(axis=1)
    if "ft_only" in rows:
        valid &= ~rows["ft_only"].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
    return scores, valid


def _history_rows(history):
    required = ["Date", "league", "HomeTeam", "AwayTeam", "HTHG", "HTAG"]
    if history.empty:
        return pd.DataFrame(columns=required)
    rows = history.copy(deep=True).reset_index(drop=True)
    rows = rows.dropna(subset=["Date", "league", "HomeTeam", "AwayTeam"])
    rows["Date"] = _dates(rows["Date"])
    fixture_keys = ["Date", "HomeTeam", "AwayTeam"]
    cross_league = rows.groupby(fixture_keys, sort=False)["league"].transform("nunique").gt(1)
    rows = rows.loc[~cross_league].copy()
    keys = ["Date", "league", "HomeTeam", "AwayTeam"]
    # Check identity before score validity. An invalid copy cannot resolve an
    # ambiguous league or a conflicting result in favor of another copy.
    scores, valid = _complete_scores(rows)
    rows[["HTHG", "HTAG"]] = scores
    score_fields = ["HTHG", "HTAG"]
    for column in ("FTHG", "FTAG"):
        if column in rows:
            rows[column] = pd.to_numeric(rows[column], errors="coerce")
            score_fields.append(column)
    conflict = rows.groupby(keys, sort=False, dropna=False)[score_fields].transform("nunique", dropna=False).gt(1).any(axis=1)
    return rows.loc[valid & ~conflict].drop_duplicates(keys).sort_values("Date", kind="stable")


def _team_features(frame, history, cutoffs):
    # Totals: fixtures, goals for, goals against, scoreless, goalful, goalful draw.
    league_totals = defaultdict(lambda: np.zeros(6, dtype=float))
    team_totals = defaultdict(lambda: np.zeros(6, dtype=float))
    prior = _history_rows(history)
    events = list(prior[["Date", "league", "HomeTeam", "AwayTeam", "HTHG", "HTAG"]].itertuples(index=False, name=None))
    columns = TEAM_COLUMNS + [
        "league_ht_goal_mean", "league_scoreless_rate", "league_goal_draw_rate",
        "home_history_count", "away_history_count",
    ]
    values = {column: np.empty(len(frame), dtype=float) for column in columns}
    leagues = frame["league"].to_numpy()
    home_teams = frame["HomeTeam"].to_numpy()
    away_teams = frame["AwayTeam"].to_numpy()
    cutoff_values = cutoffs.to_numpy()
    cursor = 0
    for position in np.argsort(cutoff_values, kind="stable"):
        cutoff = pd.Timestamp(cutoff_values[position])
        while cursor < len(events) and events[cursor][0] < cutoff:
            _, league, home, away, hg, ag = events[cursor]
            scoreless = float(hg + ag == 0)
            goalful = 1.0 - scoreless
            goal_draw = float(hg == ag) * goalful
            league_totals[league] += [1, hg + ag, 0, scoreless, goalful, goal_draw]
            team_totals[(league, home)] += [1, hg, ag, scoreless, goalful, goal_draw]
            team_totals[(league, away)] += [1, ag, hg, scoreless, goalful, goal_draw]
            cursor += 1
        league = leagues[position]
        totals = league_totals[league]
        goal_mean = totals[1] / (2 * totals[0]) if totals[0] else COLD_GOALS
        scoreless_rate = totals[3] / totals[0] if totals[0] else COLD_RATE
        goal_draw_rate = totals[5] / totals[4] if totals[4] else COLD_RATE
        values["league_ht_goal_mean"][position] = goal_mean
        values["league_scoreless_rate"][position] = scoreless_rate
        values["league_goal_draw_rate"][position] = goal_draw_rate
        for side, team in (("home", home_teams[position]), ("away", away_teams[position])):
            stats = team_totals[(league, team)]
            strength = TEAM_PRIOR_STRENGTH
            values[f"{side}_history_count"][position] = stats[0]
            values[f"{side}_ht_gf"][position] = (stats[1] + strength * goal_mean) / (stats[0] + strength)
            values[f"{side}_ht_ga"][position] = (stats[2] + strength * goal_mean) / (stats[0] + strength)
            values[f"{side}_scoreless_rate"][position] = (stats[3] + strength * scoreless_rate) / (stats[0] + strength)
            values[f"{side}_goal_draw_rate"][position] = (stats[5] + strength * goal_draw_rate) / (stats[4] + strength)
    return values


def features(frame, history):
    """Return shared inputs in the original row order, without outcome columns.

    ``as_of`` overrides ``Date`` for a recorded quote. Neither a match on that
    date nor a later match can contribute to its history. Team identities are
    scoped to league; prior fixtures at both venues contribute to team rates.
    """
    required = ["Date", "HomeTeam", "AwayTeam", "league", "B365H", "B365D", "B365A"]
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing forecast inputs: {sorted(missing)}")
    if frame[["HomeTeam", "AwayTeam", "league"]].isna().any().any():
        raise ValueError("Team identities and league codes must be complete")
    prices = frame[["B365H", "B365D", "B365A"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or not (prices > 1).all():
        raise ValueError("Prices must be finite decimal values greater than one")
    implied = 1.0 / prices
    normalized = implied / implied.sum(axis=1, keepdims=True)
    draw = np.clip(normalized[:, 1], 1e-12, 1 - 1e-12)
    result = pd.DataFrame({
        "market_home": normalized[:, 0],
        "market_draw": normalized[:, 1],
        "market_away": normalized[:, 2],
        "market_draw_logit": np.log(draw / (1 - draw)),
        "favorite_gap": np.abs(normalized[:, 0] - normalized[:, 2]),
        "favorite_direction": np.sign(normalized[:, 0] - normalized[:, 2]),
        "league": frame["league"].astype(str).to_numpy(),
    }, index=frame.index)
    match_dates = _dates(frame["Date"])
    cutoffs = _dates(frame["as_of"] if "as_of" in frame else frame["Date"])
    if (cutoffs.to_numpy() > match_dates.to_numpy()).any():
        raise ValueError("Quote date cannot follow the match date")
    for column, values in _team_features(frame, history, cutoffs).items():
        result[column] = values
    return result


class _ConstantProbability:
    def __init__(self, probability):
        self.probability = float(probability)

    def predict_proba(self, X):
        positive = np.full(len(X), self.probability)
        return np.column_stack([1 - positive, positive])


def _fit_binary(X, labels, C, positive_slope=False):
    if len(labels) == 0 or np.unique(labels).size < 2:
        return _ConstantProbability(np.mean(labels) if len(labels) else COLD_RATE)
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=500, tol=1e-7, random_state=0)
    model.fit(X, labels)
    # The constrained one-variable optimum is the constant empirical rate if
    # the unconstrained logistic slope is negative. Never reverse market order.
    if positive_slope and model.coef_[0, 0] < 0:
        model.coef_[0, 0] = 0.0
        rate = float(np.mean(labels))
        model.intercept_[0] = np.log(rate / (1 - rate))
    return model


class CandidateModel:
    """A fitted, pickle-safe estimator with one shared prediction path."""

    def __init__(self, name, setting, transformer, classifier, conditional=None):
        self.name = name
        self.setting = dict(setting)
        self.transformer_ = transformer
        self.classifier_ = classifier
        self.conditional_classifier_ = conditional

    def predict_proba(self, X):
        matrix = self.transformer_.transform(X)
        first = self.classifier_.predict_proba(matrix)[:, 1]
        if self.name == "D":
            conditional = self.conditional_classifier_.predict_proba(matrix)[:, 1]
            first = first + (1 - first) * conditional
        return np.clip(first, 1e-9, 1 - 1e-9)


def fit_candidate(name, X, rows, setting=None):
    """Fit on supplied training rows only; derive labels from complete HT scores.

    The caller selects rows and settings using training and validation periods.
    All spline knots, category sets and scales are fitted on ``X`` alone.
    """
    if name not in SETTINGS:
        raise ValueError(f"Unknown candidate: {name}")
    if len(X) != len(rows) or len(X) == 0:
        raise ValueError("Training inputs and outcome rows must have equal nonzero length")
    setting = dict(SETTINGS[name][0] if setting is None else setting)
    scores, valid = _complete_scores(rows)
    if not valid.all():
        raise ValueError("Training labels require complete actual half-time scores")
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "A":
        transformers = [("market", "passthrough", MARKET_COLUMNS)]
    elif name == "B":
        transformers = [("market", "passthrough", MARKET_COLUMNS), ("league", encoder, ["league"])]
    elif name == "C":
        splines = SplineTransformer(n_knots=setting.get("n_knots", 3), degree=3, include_bias=False, extrapolation="constant")
        transformers = [
            ("smooth", splines, ["market_draw_logit", "favorite_gap"]),
            ("direction", "passthrough", ["favorite_direction"]),
            ("league", encoder, ["league"]),
        ]
    else:
        transformers = [("rates", StandardScaler(), D_COLUMNS), ("league", encoder, ["league"])]
    transformer = ColumnTransformer(transformers, remainder="drop")
    matrix = transformer.fit_transform(X)
    hg, ag = scores.to_numpy(dtype=float).T
    labels = (hg == ag).astype(int)
    conditional = None
    if name == "D":
        scoreless = (hg + ag == 0).astype(int)
        goalful = scoreless == 0
        classifier = _fit_binary(matrix, scoreless, setting["C"])
        conditional = _fit_binary(matrix[goalful], labels[goalful], setting["C"])
    else:
        classifier = _fit_binary(matrix, labels, setting["C"], positive_slope=name == "A")
    model = CandidateModel(name, setting, transformer, classifier, conditional)
    model.fit_rows_ = len(rows)
    model.conditional_fit_rows_ = int((hg + ag > 0).sum()) if name == "D" else None
    return model
