"""Match local Pinnacle quotes to fixture identities without result access.

The full-time columns are Pinnacle prices. They are never Bet365 prices.
No forecast, result, training script, network request or file write enters this
module. Each source half-time row enters exactly one returned frame.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
QUOTE_FOLDER = ROOT / "data" / "historical_ht_odds"
TEST_START = pd.Timestamp("2022-04-30", tz="UTC")
TEST_END_EXCLUSIVE = pd.Timestamp("2026-02-23", tz="UTC")
MAX_QUOTE_AGE = pd.Timedelta(days=7)
FIXTURE_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "league"]
METADATA_COLUMNS = ["event_id", "league", "home_team", "away_team",
                    "commence_time", "snapshot_ts"]
OUTPUT_COLUMNS = FIXTURE_COLUMNS + [
    "event_id", "snapshot_ts", "commence_time", "ht_draw_pinnacle",
    "ft_home", "ft_draw", "ft_away", "source_row",
]

# Explicit source-name -> V2-name aliases. An alias applies only in its league.
# These are spelling/name variants, never a nearest-name or date-only match.
# Names absent here must match the supplied fixture name exactly.
TEAM_ALIASES = {
    "E0": {
        "Brighton and Hove Albion": "Brighton",
        "Leeds United": "Leeds",
        "Manchester City": "Man City",
        "Manchester United": "Man United",
        "Newcastle United": "Newcastle",
        "Nottingham Forest": "Nott'm Forest",
        "Tottenham Hotspur": "Tottenham",
        "West Ham United": "West Ham",
        "Wolverhampton Wanderers": "Wolves",
    },
    "D1": {
        "1. FC Heidenheim": "Heidenheim",
        "1. FC Köln": "FC Koln",
        "Bayer Leverkusen": "Leverkusen",
        "Borussia Dortmund": "Dortmund",
        "Borussia Monchengladbach": "M'gladbach",
        "Eintracht Frankfurt": "Ein Frankfurt",
        "FC Heidenheim": "Heidenheim",
        "FC St. Pauli": "St Pauli",
        "FSV Mainz 05": "Mainz",
        "Hamburger SV": "Hamburg",
        "SC Freiburg": "Freiburg",
        "SV Darmstadt 98": "Darmstadt",
        "TSG Hoffenheim": "Hoffenheim",
        "VfB Stuttgart": "Stuttgart",
        "VfL Bochum": "Bochum",
        "VfL Wolfsburg": "Wolfsburg",
    },
    "F1": {
        "AS Monaco": "Monaco",
        "Paris Saint Germain": "Paris SG",
        "RC Lens": "Lens",
        "Stade de Reims": "Reims",
    },
    "I1": {
        "AC Milan": "Milan",
        "AS Roma": "Roma",
        "Atalanta BC": "Atalanta",
        "Hellas Verona": "Verona",
        "Hellas Verona FC": "Verona",
        "Inter Milan": "Inter",
    },
    "SP1": {
        "Alavés": "Alaves",
        "Almería": "Almeria",
        "Athletic Bilbao": "Ath Bilbao",
        "Atlético Madrid": "Ath Madrid",
        "CA Osasuna": "Osasuna",
        "Celta Vigo": "Celta",
        "Cádiz CF": "Cadiz",
        "Elche CF": "Elche",
        "Espanyol": "Espanol",
        "Granada CF": "Granada",
        "Rayo Vallecano": "Vallecano",
        "Real Betis": "Betis",
        "Real Sociedad": "Sociedad",
    },
}


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def _timestamp(value):
    """Require an explicit timezone; compare all quote instants in UTC."""
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        return pd.NaT
    return timestamp.tz_convert("UTC")


def _price(value):
    if isinstance(value, (bool, np.bool_)):
        return np.nan
    try:
        price = float(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan
    return price if np.isfinite(price) and price > 1 else np.nan


def _metadata(row):
    return (
        _text(row["event_id"]), _text(row["league"]),
        _text(row["home_team"]), _text(row["away_team"]),
        _timestamp(row["commence_time"]), _timestamp(row["snapshot_ts"]),
    )


def _require(frame, columns, source):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{source} lacks columns: {sorted(missing)}")


def _fixture_counts(fixtures):
    # Select only identities. Extra result/feature columns are never accessed.
    keys = fixtures.loc[:, FIXTURE_COLUMNS].copy()
    keys["Date"] = pd.to_datetime(keys["Date"], errors="coerce", utc=True).dt.normalize().dt.tz_localize(None)
    for column in ("HomeTeam", "AwayTeam", "league"):
        keys[column] = keys[column].map(_text)
    valid = keys["Date"].notna() & keys[["HomeTeam", "AwayTeam", "league"]].ne("").all(axis=1)
    return Counter(keys.loc[valid, FIXTURE_COLUMNS].itertuples(index=False, name=None))


def match_quotes(fixtures, half_time, full_time):
    """Return accepted and rejected source rows in source order.

    Only the four fixture identity columns are used. Both quote tables must
    identify the same event, source team names, league, kickoff and snapshot.
    Half-time quotes must precede kickoff by at most seven days. The inclusive
    test dates are 2022-04-30 through 2026-02-22 in UTC. Later records remain
    reserved. Duplicate event IDs, fixture keys and exact FT records fail
    closed; the function never chooses a preferred copy or snapshot.

    ``source_row`` is the zero-based half-time input position. It reconciles
    every input record, including duplicates. Rejected rows have ``reason``.
    Full-time output prices always come from ``bookmaker_odds['pinnacle']``.
    """
    _require(fixtures, FIXTURE_COLUMNS, "fixtures")
    _require(half_time, METADATA_COLUMNS + ["ht_draw_pinnacle"], "half-time quotes")
    _require(full_time, METADATA_COLUMNS + ["bookmaker_odds"], "full-time quotes")
    fixture_counts = _fixture_counts(fixtures)
    ht_rows = half_time.loc[:, METADATA_COLUMNS + ["ht_draw_pinnacle"]].to_dict("records")
    ft_rows = full_time.loc[:, METADATA_COLUMNS + ["bookmaker_odds"]].to_dict("records")
    event_counts = Counter(_text(row["event_id"]) for row in ht_rows)
    ft_by_metadata = defaultdict(list)
    ft_events = set()
    for row in ft_rows:
        metadata = _metadata(row)
        ft_events.add(metadata[0])
        if all(metadata[:4]) and all(pd.notna(value) for value in metadata[4:]):
            ft_by_metadata[metadata].append(row)

    records = []
    for position, row in enumerate(ht_rows):
        metadata = _metadata(row)
        event_id, league, home, away, kickoff, snapshot = metadata
        aliases = TEAM_ALIASES.get(league, {})
        date = kickoff.tz_localize(None).normalize() if pd.notna(kickoff) else pd.NaT
        record = dict(zip(FIXTURE_COLUMNS, [date, aliases.get(home, home), aliases.get(away, away), league]))
        record.update(event_id=event_id, snapshot_ts=snapshot, commence_time=kickoff,
                      ht_draw_pinnacle=_price(row["ht_draw_pinnacle"]),
                      ft_home=np.nan, ft_draw=np.nan, ft_away=np.nan,
                      source_row=position, reason="")
        key = tuple(record[column] for column in FIXTURE_COLUMNS)
        if not all(metadata[:4]) or home == away:
            record["reason"] = "invalid_event_identity"
        elif event_counts[event_id] != 1:
            record["reason"] = "duplicate_event_id"
        elif pd.isna(kickoff) or pd.isna(snapshot):
            record["reason"] = "invalid_timestamp"
        elif kickoff >= TEST_END_EXCLUSIVE:
            record["reason"] = "reserved_after_test_period"
        elif kickoff < TEST_START:
            record["reason"] = "outside_test_period"
        elif snapshot >= kickoff:
            record["reason"] = "not_pre_kickoff"
        elif kickoff - snapshot > MAX_QUOTE_AGE:
            record["reason"] = "stale_quote"
        elif not np.isfinite(record["ht_draw_pinnacle"]):
            record["reason"] = "invalid_ht_price"
        elif not ft_by_metadata.get(metadata):
            record["reason"] = "ft_metadata_mismatch" if event_id in ft_events else "missing_ft_quote"
        elif len(ft_by_metadata[metadata]) != 1:
            record["reason"] = "ambiguous_ft_quote"
        else:
            bookmakers = ft_by_metadata[metadata][0]["bookmaker_odds"]
            pinnacle = bookmakers.get("pinnacle", {}) if isinstance(bookmakers, dict) else {}
            prices = [_price(pinnacle.get(outcome)) for outcome in ("home", "draw", "away")] if isinstance(pinnacle, dict) else [np.nan] * 3
            record.update(zip(("ft_home", "ft_draw", "ft_away"), prices))
            if not np.isfinite(prices).all():
                record["reason"] = "invalid_ft_pinnacle_prices"
            elif fixture_counts[key] == 0:
                record["reason"] = "unmatched_fixture"
            elif fixture_counts[key] != 1:
                record["reason"] = "ambiguous_fixture"
        records.append(record)

    # Different source event IDs can still refer to one canonical fixture.
    # Refuse every otherwise eligible copy, even if the prices differ.
    eligible = Counter(tuple(row[column] for column in FIXTURE_COLUMNS)
                       for row in records if not row["reason"])
    for row in records:
        if not row["reason"] and eligible[tuple(row[column] for column in FIXTURE_COLUMNS)] != 1:
            row["reason"] = "duplicate_fixture_quotes"
    result = pd.DataFrame.from_records(records, columns=OUTPUT_COLUMNS + ["reason"])
    accepted = result.loc[result["reason"].eq(""), OUTPUT_COLUMNS].reset_index(drop=True)
    rejected = result.loc[result["reason"].ne("")].reset_index(drop=True)
    return accepted, rejected


def load_quotes(fixtures):
    """Read only local quote fields, then run the pure identity matcher."""
    half_time = pd.read_csv(QUOTE_FOLDER / "ht_draw_odds.csv",
                            usecols=METADATA_COLUMNS + ["ht_draw_pinnacle"])
    with (QUOTE_FOLDER / "historical_h2h_odds.json").open(encoding="utf-8") as source:
        full_time = pd.DataFrame(json.load(source))
    return match_quotes(fixtures, half_time, full_time)
