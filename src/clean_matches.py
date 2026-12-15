"""Pure, offline validation of match facts for candidate experiments.

Split the reference population before calling ``clean_matches`` on each fit
period. Do not pass held-out rows to a train-period cleaning operation: duplicate
checks intentionally examine only the supplied frame. These helpers neither
read files nor alter the source frame or the reference test population.
"""

import numpy as np
import pandas as pd


MATCH_COLUMNS = (
    "Date", "league", "HomeTeam", "AwayTeam", "HTHG", "HTAG", "ft_only",
    "B365H", "B365D", "B365A", "y_ht_draw",
)
IDENTITY_COLUMNS = ("Date", "league", "HomeTeam", "AwayTeam")
FACT_COLUMNS = ("HTHG", "HTAG", "ft_only", "B365H", "B365D", "B365A", "y_ht_draw")


def _dates(values):
    """Use calendar dates consistently, including mixed timestamp formats."""
    return pd.to_datetime(values, format="mixed", errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()


def clean_matches(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return accepted facts and rejected source rows with one primary reason.

    Keep source order, index labels and extra columns. Accepted dates use
    midnight, identities lose surrounding spaces, and numeric facts use numeric
    types. Derive accepted labels independently from complete halftime scores.
    Reject stored labels that disagree with those scores, including absent labels.

    A fixture key contains the date, league and both team names. Copies of the
    same dated teams across leagues are ambiguous, so reject all copies. Within
    a league, reject all copies if any required fact differs. Otherwise retain
    the first copy and reject later copies. Extra, unused feature columns do not
    determine fixture identity or factual equality.

    The reason order is date, identity, cross-league ambiguity, fixture conflict,
    score, proxy flag, price, label and repeated identical facts. Thus each input
    row appears exactly once in either result, with one auditable primary reason.
    """
    missing = sorted(set(MATCH_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Missing match columns: {', '.join(missing)}")
    if not frame.columns.is_unique:
        raise ValueError("Match columns must be unique")

    work = frame.copy(deep=True).reset_index(drop=True)
    reasons = pd.Series("", index=work.index, dtype="string")

    def reject(mask, reason):
        reasons.loc[mask & reasons.eq("")] = reason

    work["Date"] = _dates(work["Date"])
    reject(work["Date"].isna(), "invalid_date")
    for name in ("league", "HomeTeam", "AwayTeam"):
        work[name] = work[name].astype("string").str.strip()
    valid_identity = work[["league", "HomeTeam", "AwayTeam"]].notna().all(axis=1)
    valid_identity &= work[["league", "HomeTeam", "AwayTeam"]].ne("").all(axis=1)
    valid_identity &= work["HomeTeam"].ne(work["AwayTeam"]).fillna(False)
    reject(~valid_identity, "invalid_identity")

    # Preserve unknown flags for duplicate checks, but normalize valid forms.
    flags = work["ft_only"].astype("string").str.strip().str.lower()
    false_flag = flags.isin(("false", "0", "0.0"))
    true_flag = flags.isin(("true", "1", "1.0"))
    work["ft_only"] = flags.mask(false_flag, "false").mask(true_flag, "true")
    for name in ("HTHG", "HTAG", "B365H", "B365D", "B365A", "y_ht_draw"):
        work[name] = pd.to_numeric(work[name], errors="coerce")

    identifiable = valid_identity & work["Date"].notna()
    identified = work.loc[identifiable]
    cross_league = identified.groupby(
        ["Date", "HomeTeam", "AwayTeam"], sort=False, dropna=False,
    )["league"].transform("nunique").gt(1)
    reject(cross_league.reindex(work.index, fill_value=False), "ambiguous_cross_league")

    groups = identified.groupby(list(IDENTITY_COLUMNS), sort=False, dropna=False)
    conflicts = groups[list(FACT_COLUMNS)].transform("nunique", dropna=False).gt(1).any(axis=1)
    reject(conflicts.reindex(work.index, fill_value=False), "conflicting_duplicate")

    scores = work[["HTHG", "HTAG"]].to_numpy(dtype=float, na_value=np.nan)
    complete_scores = pd.Series(
        (np.isfinite(scores) & (scores >= 0) & (scores == np.floor(scores))).all(axis=1),
        index=work.index,
    )
    reject(~complete_scores, "invalid_half_time_score")
    reject(true_flag, "full_time_proxy")
    reject(~(false_flag | true_flag), "invalid_proxy_flag")
    odds = work[["B365H", "B365D", "B365A"]].to_numpy(dtype=float, na_value=np.nan)
    valid_odds = pd.Series((np.isfinite(odds) & (odds > 1)).all(axis=1), index=work.index)
    reject(~valid_odds, "invalid_market_price")
    verified_label = work["HTHG"].eq(work["HTAG"]).fillna(False).astype(int)
    reject(~work["y_ht_draw"].eq(verified_label).fillna(False), "invalid_half_time_label")

    repeated = work.duplicated(subset=list(IDENTITY_COLUMNS), keep="first")
    reject(repeated, "identical_duplicate")
    keep = reasons.eq("").to_numpy()
    accepted = work.loc[keep].copy()
    accepted["HTHG"] = accepted["HTHG"].astype(int)
    accepted["HTAG"] = accepted["HTAG"].astype(int)
    accepted["ft_only"] = False
    accepted["y_ht_draw"] = verified_label.loc[keep].to_numpy(dtype=int)
    accepted.index = frame.index[keep]
    rejected = frame.iloc[np.flatnonzero(~keep)].copy()
    rejected["reason"] = reasons.loc[~keep].to_numpy()
    return accepted, rejected


def strict_periods(
    frame: pd.DataFrame, validation_start, test_start,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by calendar date without reading outcomes or moving test rows.

    Train ends before validation_start. Validation ends before test_start. All
    rows on either boundary belong to the later period. Preserve source order,
    source columns and index labels. Fail on invalid dates instead of silently
    losing rows. The caller owns the reconstruction of the reference test set;
    this helper does not replace that reference with a new positional split.
    """
    if "Date" not in frame:
        raise ValueError("Missing match column: Date")
    bounds = _dates(pd.Series([validation_start, test_start]))
    if bounds.isna().any() or bounds.iloc[0] >= bounds.iloc[1]:
        raise ValueError("Period boundaries must be valid, increasing dates")
    dates = _dates(frame["Date"])
    if dates.isna().any():
        raise ValueError("Period rows must have valid dates")
    validation_start, test_start = bounds.iloc[0], bounds.iloc[1]
    return (
        frame.loc[dates < validation_start].copy(),
        frame.loc[(dates >= validation_start) & (dates < test_start)].copy(),
        frame.loc[dates >= test_start].copy(),
    )
