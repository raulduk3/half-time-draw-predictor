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
