"""
V4 Scanner — Upcoming Fixture Scanner Ranked by Inverted Edge
=============================================================
Fetches upcoming fixtures, runs the V4 two-model predictor on each,
and ranks by inverted edge (Model A − Model B).

SIGNAL: Positive inverted edge = market prices HT draw HIGHER than fundamentals

Sources (in priority order):
  1. football-data.co.uk fixtures CSV (public: https://www.football-data.co.uk/fixtures.csv)
  2. Manual --match arguments
  3. --demo mode (hardcoded example fixtures)

Filters:
  - Upcoming matches only (UK time when the feed includes kickoff times)
  - Matches with odds available
  - Only shows positive-edge matches (default min_edge=0.0)

Date parsing: football-data.co.uk uses dd/mm/yyyy format.

Usage:
    python src/scan_v4.py                    # fetch live from football-data.co.uk
    python src/scan_v4.py --demo             # run example matches
    python src/scan_v4.py --fixtures file.csv
    python src/scan_v4.py --match "Everton" "Man United" 3.70 3.75 1.91 E0
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import urllib.request
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, ".")

UK = ZoneInfo("Europe/London")

FDCO_URL    = "https://www.football-data.co.uk/fixtures.csv"

STRONG_EDGE  = 0.05
VALUE_EDGE   = 0.03
MARGINAL_EDGE = 0.01


def _parse_date(value: str) -> Optional[date]:
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def _odds(values: Iterable[Optional[str]]) -> Optional[tuple[float, ...]]:
    try:
        odds = tuple(float(value) for value in values)
    except (ValueError, TypeError):
        return None
    return odds if len(odds) == 3 and all(isfinite(v) and v > 1 for v in odds) else None


def _read_fixtures(raw: bytes, *, require_date: bool) -> List[Dict]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin1")
    rows = csv.DictReader(io.StringIO(text))
    aliases = {"hometeam": "home", "awayteam": "away", "div": "league"}
    columns = [name.strip().lower() for name in rows.fieldnames or []]
    rows.fieldnames = [aliases.get(name, name) for name in columns]
    required = {"home", "away"}
    if require_date:
        required.add("date")
    missing = required.difference(rows.fieldnames)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")
    books = [("b365h", "b365d", "b365a"), ("psh", "psd", "psa")]
    if not any(set(book).issubset(columns) for book in books):
        raise ValueError("CSV needs B365H/D/A or PSH/D/A odds")

    now = datetime.now(UK)
    fixtures = []
    for row in rows:
        home = (row["home"] or "").strip()
        away = (row["away"] or "").strip()
        if not home or not away:
            continue
        day = _parse_date((row["date"] or "").strip()) if "date" in row else now.date()
        if day is None or day < now.date():
            continue
        kickoff = (row.get("time") or "").strip()
        if kickoff and day == now.date():
            try:
                if datetime.strptime(kickoff, "%H:%M").time() <= now.time():
                    continue
            except ValueError:
                continue

        for book in books:
            odds = _odds(row.get(name) for name in book)
            if odds:
                break
        else:
            continue
        fixtures.append({
            "home": home, "away": away,
            "b365h": odds[0], "b365d": odds[1], "b365a": odds[2],
            "league": (row.get("league") or "").strip(),
            "referee": (row.get("referee") or "").strip() or None,
            "date": day.isoformat(),
        })
    return fixtures


def fetch_fdco_fixtures(url: str = FDCO_URL) -> List[Dict]:
    """Fetch upcoming matches with complete odds from football-data.co.uk."""
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            fixtures = _read_fixtures(resp.read(), require_date=True)
    except (OSError, ValueError, csv.Error) as e:
        print(f"  Warning: could not fetch fixtures from football-data.co.uk: {e}", file=sys.stderr)
        return []

    print(f"  Fetched {len(fixtures)} upcoming fixtures with odds from football-data.co.uk", file=sys.stderr)
    return fixtures


def load_fixtures_from_csv(csv_path: str) -> List[Dict]:
    """Load a local CSV. A file without a date column defaults to today."""
    return _read_fixtures(Path(csv_path).read_bytes(), require_date=False)


def _enrich_with_ht_odds(results: List[Dict]) -> List[Dict]:
    """
    If ODDS_API_KEY is set, fetch real HT draw odds and attach to results.
    Adds: ht_draw_odds_real, ht_bookmaker, ht_best_odds, ht_best_bookmaker, ht_n_books.
    """
    import os
    if not os.environ.get("ODDS_API_KEY"):
        return results

    try:
        from src.odds_api import fetch_all_soccer_ht_odds
    except ImportError:
        return results

    print("  Fetching real HT draw odds...", file=sys.stderr)
    try:
        leagues = sorted({r["league"] for r in results if r["league"]})
        ht_odds = fetch_all_soccer_ht_odds(leagues=leagues or None)
    except (OSError, ValueError) as error:
        print(f"  Warning: optional half-time odds unavailable: {error}", file=sys.stderr)
        return results
    if not ht_odds:
        return results

    # Build lookup: normalize team names for matching
    ht_lookup = {}
    for o in ht_odds:
        key = (o["home"].lower(), o["away"].lower())
        ht_lookup[key] = o

    matched = 0
    for r in results:
        home_l = r["home_team"].lower()
        away_l = r["away_team"].lower()

        # Try exact match first, then fuzzy
        ht = ht_lookup.get((home_l, away_l))
        if not ht:
            # Try fuzzy matching on home team
            ht_homes = [k[0] for k in ht_lookup]
            from difflib import get_close_matches
            home_match = get_close_matches(home_l, ht_homes, n=1, cutoff=0.6)
            if home_match:
                for key, val in ht_lookup.items():
                    if key[0] == home_match[0]:
                        away_match = get_close_matches(away_l, [key[1]], n=1, cutoff=0.6)
                        if away_match:
                            ht = val
                            break

        if ht:
            matched += 1
            real_odds = ht["ht_draw_odds"]
            r["ht_draw_odds_real"] = real_odds
            r["ht_bookmaker"] = ht["bookmaker"]
            r["ht_best_odds"] = ht["best_ht_draw_odds"]
            r["ht_best_bookmaker"] = ht["best_bookmaker"]
            r["ht_n_books"] = ht["n_books"]

    print(f"  Matched {matched}/{len(results)} fixtures with real HT odds", file=sys.stderr)
    return results


def run_scan(
    fixtures:   List[Dict],
    paths_file: str   = "models/v4/v4_paths.json",
    *,
    enrich: bool = True,
) -> List[Dict]:
    """Run V4 predictor on all fixtures, return sorted results."""
    from src.predict_v4 import V4Predictor

    print("Loading V4 predictor...", file=sys.stderr)
    predictor = V4Predictor.load(paths_file=paths_file)

    results = []
    for fix in fixtures:
        try:
            r = predictor.predict(
                home_team = str(fix.get("home", "")),
                away_team = str(fix.get("away", "")),
                b365h     = float(fix["b365h"]),
                b365d     = float(fix["b365d"]),
                b365a     = float(fix["b365a"]),
                league    = str(fix.get("league", "")),
                referee   = fix.get("referee"),
                match_date = fix.get("date"),
            )
            r["date"] = fix.get("date", datetime.now(UK).date().isoformat())
            results.append(r)
        except Exception as e:
            print(f"  Warning: failed to predict {fix.get('home')} vs {fix.get('away')}: {e}", file=sys.stderr)

    # Sort by inverted edge descending
    results.sort(key=lambda x: x["inverted_edge"], reverse=True)

    return _enrich_with_ht_odds(results) if enrich and results else results


def print_scan_results(visible: List[Dict], total: int, min_edge: Optional[float]) -> None:
    """Pretty-print scanner results ranked by inverted edge."""

    print("\n" + "═" * 76)
    print("  V4 SCANNER — HALF-TIME DRAW VALUE FINDER")
    print("  Ranked by INVERTED EDGE (Model A market − Model B fundamentals)")
    print("  Positive edge = market rates draw higher than fundamentals")
    print("═" * 76)
    threshold = f" with edge ≥ {min_edge:.0%}" if min_edge is not None else " shown"
    print(f"  {total} fixtures scanned  |  {len(visible)}{threshold}  |  "
          f"Today: {datetime.now(UK).date()}")
    print()

    if not visible:
        print("  No fixtures match the filter.")
        return

    # Check if any results have real HT odds
    has_ht = any("ht_draw_odds_real" in r for r in visible)

    # Table header
    ht_col = "  HT-odds" if has_ht else ""
    print(f"  {'#':>2}  {'Date':>10}  {'Match':<35} {'Lg':>6}  {'D-odds':>7}  "
          f"{'MktA':>6} {'FndB':>6} {'Edge':>7}  {'Rating':<14}{ht_col}")
    print(f"  {'-'*2}  {'-'*10}  {'-'*35} {'-'*6}  {'-'*7}  "
          f"{'-'*6} {'-'*6} {'-'*7}  {'-'*14}{'  '+'-'*8 if has_ht else ''}")

    for i, r in enumerate(visible, 1):
        match_str = f"{r['home_team']} vs {r['away_team']}"
        if len(match_str) > 35:
            match_str = match_str[:32] + "..."
        edge_str = f"{r['edge_pct']:+.2f}%"
        edge_val = r["inverted_edge"]

        if edge_val >= STRONG_EDGE:     rating_display = f"★★★ {r['rating']}"
        elif edge_val >= VALUE_EDGE:    rating_display = f"★★  {r['rating']}"
        elif edge_val >= MARGINAL_EDGE: rating_display = f"★   {r['rating']}"
        else:                           rating_display = f"—   {r['rating']}"

        ht_str = ""
        if has_ht and "ht_draw_odds_real" in r:
            ht_str = f"  {r['ht_draw_odds_real']:>7.2f}"
        elif has_ht:
            ht_str = "       —"

        print(f"  {i:>2}  {r.get('date',''):>10}  {match_str:<35} {r['league']:>6}  "
              f"{r['b365d']:>7.2f}  "
              f"{r['model_a_prob']:>6.1%} {r['model_b_prob']:>6.1%} {edge_str:>7}  "
              f"{rating_display:<14}{ht_str}")

    print()

    # Detailed view for top matches (up to 5)
    top_n = min(len(visible), 5)
    if top_n > 0 and visible[0]["inverted_edge"] >= MARGINAL_EDGE:
        print("─" * 76)
        print(f"  TOP {top_n} MATCH DETAILS:")
        from src.predict_v4 import V4Predictor
        for r in visible[:top_n]:
            V4Predictor.print_result(r)

    # Summary stats
    if len(visible) >= 3:
        edges = [r["inverted_edge"] for r in visible]
        print("─" * 76)
        print(f"  EDGE SUMMARY:")
        print(f"    Count:  {len(visible)}")
        print(f"    Mean:   {np.mean(edges):+.4f}")
        print(f"    Max:    {np.max(edges):+.4f}")
        strong = sum(1 for e in edges if e >= STRONG_EDGE)
        value  = sum(1 for e in edges if VALUE_EDGE <= e < STRONG_EDGE)
        marg   = sum(1 for e in edges if MARGINAL_EDGE <= e < VALUE_EDGE)
        print(f"    Strong Value (≥5%): {strong}")
        print(f"    Value      (3-5%): {value}")
        print(f"    Marginal   (1-3%): {marg}")

    print("═" * 76)


# ── Demo fixtures ─────────────────────────────────────────────────────────────

DEMO_FIXTURES = [
    {"home": "Everton",   "away": "Man United", "b365h": 3.70, "b365d": 3.75, "b365a": 1.91,
     "league": "E0",      "date": "2026-02-22"},
    {"home": "Alaves",    "away": "Girona",      "b365h": 2.30, "b365d": 3.00, "b365a": 3.50,
     "league": "SP1",     "date": "2026-02-22"},
    {"home": "LA Galaxy", "away": "NYCFC",       "b365h": 2.25, "b365d": 3.60, "b365a": 2.80,
     "league": "USA_MLS", "date": "2026-02-22"},
    {"home": "Leeds United", "away": "Sheffield Utd", "b365h": 2.10, "b365d": 3.40, "b365a": 3.50,
     "league": "E1",         "date": "2026-02-22"},
    {"home": "Bayern Munich", "away": "Dortmund",     "b365h": 1.60, "b365d": 4.00, "b365a": 5.50,
     "league": "D1",          "date": "2026-02-22"},
]


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="V4 Scanner — rank HT draw fixtures by inverted edge"
    )
    parser.add_argument("--demo",     action="store_true",
                        help="Run demo with example matches (no network needed)")
    parser.add_argument("--fetch",    action="store_true", default=True,
                        help="Fetch live fixtures from football-data.co.uk (default)")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Disable live fixture fetching")
    parser.add_argument("--fixtures", type=str, default=None,
                        help="CSV file with upcoming fixtures")
    parser.add_argument("--match",    nargs="+", action="append", default=[],
                        help="Manual match: home away b365h b365d b365a [league] [date]")
    parser.add_argument("--min-edge", type=float, default=0.0,
                        help="Minimum inverted edge to display (default 0.0)")
    parser.add_argument("--show-pass", action="store_true",
                        help="Show matches with negative edge (PASS) too")
    parser.add_argument("--paths",    default="models/v4/v4_paths.json")
    parser.add_argument("--json",     action="store_true",
                        help="Output results as JSON (machine-readable)")
    args = parser.parse_args()

    fixtures = []
    if args.demo:
        print("  Running demo with example matches...", file=sys.stderr)
        fixtures.extend(DEMO_FIXTURES)
    elif not args.no_fetch and not args.fixtures and not args.match:
        fixtures = fetch_fdco_fixtures()

    if args.fixtures:
        try:
            fixtures.extend(load_fixtures_from_csv(args.fixtures))
        except (OSError, ValueError, csv.Error) as e:
            parser.error(str(e))

    for m in args.match:
        if not 5 <= len(m) <= 7:
            parser.error("--match needs home away b365h b365d b365a [league] [date]")
        odds = _odds(m[2:5])
        if not odds:
            parser.error("--match needs three finite odds greater than 1")
        day = _parse_date(m[6]) if len(m) > 6 else datetime.now(UK).date()
        if day is None:
            parser.error("Invalid match date. Use YYYY-MM-DD.")
        fixtures.append({
            "home": m[0], "away": m[1],
            "b365h": odds[0], "b365d": odds[1], "b365a": odds[2],
            "league": m[5] if len(m) > 5 else "",
            "date": day.isoformat(),
        })

    if not fixtures:
        print("No fixtures to scan. Use --demo or --match args.", file=sys.stderr)
        if args.json:
            print("[]")
        return

    results = run_scan(fixtures, paths_file=args.paths, enrich=not (args.demo or args.no_fetch))
    min_edge = None if args.show_pass else args.min_edge
    visible = [r for r in results if min_edge is None or r["inverted_edge"] >= min_edge]
    if args.json:
        print(json.dumps(visible, indent=2))
    else:
        print_scan_results(visible, len(results), min_edge)


if __name__ == "__main__":
    main()
