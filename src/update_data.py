"""
Data Update Pipeline — Half-Time Draw Predictor
================================================
INCREMENTAL update: downloads new match results, appends to existing
dataset, computes rolling features only for new rows.

Does NOT retrain ML models (Model A/B). Updates:
  - Mega dataset with new matches + rolling features
  - Dixon-Coles attack/defense parameters
  - Elo ratings
  - Referee draw-rate profiles

Usage:
    python src/update_data.py              # incremental update
    python src/update_data.py --full       # rebuild local data from the bundled history
    python src/update_data.py --dry-run    # show current freshness
    python src/update_data.py --download-only  # just download CSVs
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import pickle
import urllib.request
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import pandas as pd
import numpy as np

sys.path.insert(0, ".")

from src.history import BUNDLED, LOCAL, UPDATED, MatchHistory, dataset_path

# ── Config ────────────────────────────────────────────────────────────────────

RAW_DIR       = Path("data/raw_all")
MEGA_PATH     = dataset_path()

BASE_URL = "https://www.football-data.co.uk"

LEAGUES = {
    "E0":  ("england", "E0"),
    "E1":  ("england", "E1"),
    "E2":  ("england", "E2"),
    "E3":  ("england", "E3"),
    "SP1": ("spain",   "SP1"),
    "SP2": ("spain",   "SP2"),
    "D1":  ("germany", "D1"),
    "D2":  ("germany", "D2"),
    "I1":  ("italy",   "I1"),
    "I2":  ("italy",   "I2"),
    "F1":  ("france",  "F1"),
    "F2":  ("france",  "F2"),
    "N1":  ("netherlands", "N1"),
    "B1":  ("belgium", "B1"),
    "P1":  ("portugal", "P1"),
    "G1":  ("greece",  "G1"),
    "T1":  ("turkey",  "T1"),
    "SC0": ("scotland", "SC0"),
    "SC1": ("scotland", "SC1"),
    "SC2": ("scotland", "SC2"),
    "SC3": ("scotland", "SC3"),
    "EC":  ("england", "EC"),
}

MATCH_KEY = ["league", "Date", "HomeTeam", "AwayTeam"]

# ── Download ──────────────────────────────────────────────────────────────────

def _season_start(day: date) -> int:
    return day.year if day.month >= 7 else day.year - 1


def _season_files(history_path: Path):
    today = date.today()
    current = _season_start(today)
    latest = {}
    if history_path.exists():
        history = pd.read_parquet(history_path, columns=["league", "Date"])
        history["Date"] = pd.to_datetime(history["Date"])
        latest = history.dropna().groupby("league")["Date"].max().to_dict()
    for league in LEAGUES:
        first = _season_start(latest.get(league, today))
        for year in range(min(first, current), current + 1):
            season = f"{year % 100:02d}{(year + 1) % 100:02d}"
            yield league, season, RAW_DIR / league / f"{season}.csv"


def _read_results(data: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(data), encoding="latin1")
    df.columns = df.columns.str.strip()
    scores = ["HTHG", "HTAG", "FTHG", "FTAG"]
    required = ["Date", "HomeTeam", "AwayTeam", *scores]
    if not set(required).issubset(df.columns):
        raise ValueError("Missing match columns")
    dates = df["Date"]
    df["Date"] = pd.to_datetime(dates, format="%d/%m/%Y", errors="coerce")
    for fmt in ("%d/%m/%y", "%Y-%m-%d"):
        if df["Date"].isna().any():
            df["Date"] = df["Date"].fillna(pd.to_datetime(dates, format=fmt, errors="coerce"))
    for col in scores:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required)
    df = df[df["Date"] <= pd.Timestamp(date.today())]
    if df.empty:
        raise ValueError("No completed matches")
    return df


def download_current_season(force: bool = False, history_path: Optional[Path] = None) -> int:
    """Refresh each league from its last recorded season through the current season."""
    updated = unchanged = 0
    for league_code, season, out_file in _season_files(history_path or MEGA_PATH):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        div = LEAGUES[league_code][1]
        url = f"{BASE_URL}/mmz4281/{season}/{div}.csv"

        try:
            req = urllib.request.Request(url)
            if out_file.exists() and not force:
                mtime = os.path.getmtime(out_file)
                req.add_header("If-Modified-Since",
                    time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime(mtime)))

            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            df = _read_results(data)
            out_file.write_bytes(data)
            updated += 1
            print(f"  ✅ {league_code}/{season}: {len(df)} matches", file=sys.stderr)

        except urllib.error.HTTPError as e:
            if e.code == 304 and out_file.exists():
                unchanged += 1
                print(f"  — {league_code}/{season}: up to date", file=sys.stderr)
            else:
                print(f"  ❌ {league_code}/{season}: HTTP {e.code}", file=sys.stderr)
        except (OSError, ValueError) as e:
            print(f"  ❌ {league_code}/{season}: {e}", file=sys.stderr)

    if not updated and not unchanged:
        raise RuntimeError("All league downloads failed. Check the connection and data source.")
    return updated


# ── Incremental Feature Computation ──────────────────────────────────────────

def compute_features_for_new_rows(existing_df: pd.DataFrame,
                                   new_rows: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([existing_df, new_rows], ignore_index=True)
    history = MatchHistory(combined)
    features = []
    for row in new_rows.itertuples(index=False):
        values = history.league_features(row.league, row.Date)
        for prefix, team in (("home_", row.HomeTeam), ("away_", row.AwayTeam)):
            for name, value in history.form(team, row.Date).items():
                values[prefix + name] = value
        features.append(values)
    frame = pd.DataFrame(features, index=combined.index[len(existing_df):])
    columns = combined.columns.intersection(frame.columns)
    combined.loc[frame.index, columns] = frame[columns]
    return combined.sort_values("Date", kind="stable").reset_index(drop=True)


# ── Incremental Update ───────────────────────────────────────────────────────

def find_new_matches(history_path: Optional[Path] = None) -> pd.DataFrame:
    """Select completed fixtures, even if another league has more recent results."""
    existing = pd.read_parquet(history_path or MEGA_PATH, columns=MATCH_KEY)
    existing["Date"] = pd.to_datetime(existing["Date"])
    latest = existing["Date"].max()
    print(f"  Existing dataset: {len(existing)} matches through {latest.date()}", file=sys.stderr)

    results = []
    for league, season, csv_file in _season_files(history_path or MEGA_PATH):
        if not csv_file.exists():
            continue
        try:
            df = _read_results(csv_file.read_bytes())
        except (OSError, ValueError) as e:
            print(f"  ❌ {league}/{season}: {e}", file=sys.stderr)
            continue
        results.append(df.copy().assign(league=league, season=season))

    if not results:
        return pd.DataFrame()

    combined = pd.concat(results, ignore_index=True).drop_duplicates(MATCH_KEY)
    for col in ("HomeTeam", "AwayTeam"):
        latin1_to_utf8_names = {
            name.encode("utf-8").decode("latin1"): name
            for name in combined[col].unique() if not name.isascii()
        }
        existing[col] = existing[col].replace(latin1_to_utf8_names)
    known = pd.MultiIndex.from_frame(existing)
    new = combined[~pd.MultiIndex.from_frame(combined[MATCH_KEY]).isin(known)]
    print(f"  Found {len(new)} new matches total", file=sys.stderr)
    return new.reset_index(drop=True).copy()


def incremental_update(history_path: Path) -> Optional[pd.DataFrame]:
    """
    Incrementally update the mega dataset with new matches.
    Returns updated DataFrame or None if no updates needed.
    """
    new_matches = find_new_matches(history_path)
    if new_matches.empty:
        return None

    existing = pd.read_parquet(history_path)
    existing["Date"] = pd.to_datetime(existing["Date"])

    new_matches["y_ht_draw"] = (new_matches["HTHG"] == new_matches["HTAG"]).astype(float)
    new_matches["ft_only"] = False
    for col in ("country", "league_name", "league_tier"):
        if col in existing:
            new_matches[col] = new_matches["league"].map(existing.groupby("league")[col].last())

    # Add log odds
    for odds_col, log_col in [("B365H", "log_home_win_odds"),
                                ("B365D", "log_draw_odds"),
                                ("B365A", "log_away_win_odds")]:
        if odds_col in new_matches.columns:
            new_matches[log_col] = np.log(new_matches[odds_col].clip(lower=1.01))
        else:
            new_matches[log_col] = np.nan

    return compute_features_for_new_rows(existing, new_matches.reindex(columns=existing.columns))


def refit_submodels(df: pd.DataFrame, destination: Path) -> None:
    """Re-fit Dixon-Coles and Elo on the updated dataset."""
    from src.dixon_coles import DixonColesEnsemble
    from src.elo import EloRatingSystem
    from src.referee_model import RefereeModel

    df_ht = df[df["HTHG"].notna() & df["HTAG"].notna()].copy()

    print(f"  Fitting Dixon-Coles on {len(df)} matches...", file=sys.stderr)
    dc = DixonColesEnsemble(xi=0.001)
    dc.fit(df, ft_only_leagues=["USA_MLS", "MEX_LigaMX"])
    dc.save(str(destination / "dixon_coles.pkl"))
    print("  ✅ Dixon-Coles updated", file=sys.stderr)

    print(f"  Fitting Elo on {len(df)} matches...", file=sys.stderr)
    elo = EloRatingSystem()
    elo.fit(df)
    elo.save(str(destination / "elo.pkl"))
    print("  ✅ Elo updated", file=sys.stderr)

    if "Referee" in df_ht.columns:
        df_ref = df_ht[df_ht["Referee"].notna()].copy()
        if len(df_ref) > 1000:
            print(f"  Fitting referee model on {len(df_ref)} matches...", file=sys.stderr)
            ref = RefereeModel()
            ref.fit(df_ref)
            with open(destination / "referee_model.pkl", "wb") as f:
                pickle.dump(ref, f)
            print("  ✅ Referee model updated", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Update half-time draw predictor data")
    parser.add_argument("--full", action="store_true",
                        help="Rebuild local data from the bundled history and season files")
    parser.add_argument("--skip-refit", action="store_true",
                        help="Skip refitting Dixon-Coles/Elo")
    parser.add_argument("--download-only", action="store_true",
                        help="Only download CSVs, don't rebuild")
    parser.add_argument("--force-download", action="store_true",
                        help="Force re-download even if files are current")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show current data freshness")
    args = parser.parse_args()

    history_path = BUNDLED if args.full else MEGA_PATH
    if not history_path.is_file():
        parser.error(f"Restore the match history at {history_path}.")

    if args.dry_run:
        df = pd.read_parquet(history_path, columns=["Date", "league"])
        latest = pd.to_datetime(df["Date"]).max()
        print(f"Current dataset: {len(df)} matches, {df['league'].nunique()} leagues")
        print(f"Latest match: {latest.date()}")
        print(f"Age: {(pd.Timestamp.today() - latest).days} days")
        return

    try:
        n_updated = download_current_season(force=args.force_download, history_path=history_path)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    print(f"  {n_updated} league files updated", file=sys.stderr)
    if args.download_only:
        return

    pending = LOCAL / "refit_pending"
    df = incremental_update(history_path)
    if df is None:
        if not args.full and (args.skip_refit or not pending.exists()):
            print("No new completed matches in the available files.", file=sys.stderr)
            return
        df = pd.read_parquet(history_path)

    LOCAL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as temp:
        stage = Path(temp)
        df.to_parquet(stage / UPDATED.name, index=False)
        if args.skip_refit:
            pending.touch()
        else:
            refit_submodels(df, stage)
            for model in stage.glob("*.pkl"):
                model.replace(LOCAL / model.name)
        (stage / UPDATED.name).replace(UPDATED)
        if not args.skip_refit:
            pending.unlink(missing_ok=True)
    print(f"Update complete. {len(df)} matches through {df['Date'].max().date()}", file=sys.stderr)


if __name__ == "__main__":
    main()
