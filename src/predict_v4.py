"""
V4 Match Predictor — Half-Time Draw
=====================================
Unified, canonical prediction interface for the V4 two-model system.

Architecture:
  MODEL A — Market estimate: LogisticRegression on market features
  MODEL B — Fundamentals:    XGBoost on team, league and referee statistics
  SIGNAL  — Inverted Edge = Model A − Model B
             Positive = market prices draw HIGHER than fundamentals

Usage:
    python src/predict_v4.py 'Home' 'Away' --odds H/D/A [--league CODE] [--referee NAME]

    python src/predict_v4.py 'Everton' 'Man United' --odds 3.70/3.75/1.91
    python src/predict_v4.py 'Alaves' 'Girona' --odds 2.30/3.00/3.50 --league SP1
    python src/predict_v4.py 'LA Galaxy' 'NYCFC' --odds 2.25/3.60/2.80 --league USA_MLS

    # Or legacy --b365h/--b365d/--b365a flags:
    python src/predict_v4.py 'Leeds United' 'Sheffield Utd' --b365h 2.2 --b365d 3.3 --b365a 3.6

Loads from: models/v4/v4_paths.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from src.history import LOCAL, UPDATED, MatchHistory, dataset_path

DEFAULT_PATHS = "models/v4/v4_paths.json"


class V4Predictor:
    """
    V4 two-model predictor for P(HT draw).

    Model A — Market: log-odds LR (calibrated)
    Model B — Fundamentals: XGBoost/LightGBM on non-odds stats + DC + Elo (calibrated)
    Inverted Edge = Model A − Model B
    """

    STRONG_VALUE_EDGE = 0.05
    VALUE_EDGE        = 0.03
    MARGINAL_EDGE     = 0.01

    def __init__(self):
        self.lr_a      = None
        self.scaler_a  = None
        self.iso_a     = None
        self.feat_a    = None
        self.medians_a = {}

        self.xgb_b     = None
        self.lgb_b     = None
        self.iso_b     = None
        self.feat_b    = None
        self.medians_b = {}
        self.best_b    = "XGBoost"

        self.dc        = None
        self.elo       = None
        self.ref_model = None

        self.history          = None
        self.mega_df          = None
        self.global_draw_rate = 0.42

    @classmethod
    def load(
        cls,
        paths_file: str = DEFAULT_PATHS,
        mega_path: Optional[str] = None,
    ) -> "V4Predictor":
        p = cls()

        if not Path(paths_file).exists():
            raise FileNotFoundError(
                f"{paths_file} not found. Run 'python src/train_v4.py' first."
            )

        with open(paths_file) as f:
            paths = json.load(f)

        standard = Path(paths_file).resolve() == Path(DEFAULT_PATHS).resolve() and mega_path is None
        if standard and UPDATED.is_file():
            for key in ("dc_path", "elo_path", "referee_path"):
                local = LOCAL / Path(paths[key]).name
                if local.is_file():
                    paths[key] = local

        # Model A
        with open(paths["model_a_lr"],         "rb") as f: p.lr_a      = pickle.load(f)
        # Patch for sklearn 1.7.x: multi_class was removed but predict_proba still references it
        if not hasattr(p.lr_a, 'multi_class'):
            p.lr_a.multi_class = 'auto'
        with open(paths["model_a_scaler"],      "rb") as f: p.scaler_a  = pickle.load(f)
        with open(paths["model_a_calibrator"],  "rb") as f: p.iso_a     = pickle.load(f)
        with open(paths["model_a_features"])         as f: p.feat_a    = json.load(f)
        with open(paths["model_a_medians"])          as f: p.medians_a = json.load(f)

        # Model B
        import xgboost as xgb_lib
        import lightgbm as lgb_lib

        xgb_path = paths.get("model_b_xgb", "")
        lgb_path = paths.get("model_b_lgb", "")
        if xgb_path and Path(xgb_path).exists():
            p.xgb_b = xgb_lib.Booster()
            p.xgb_b.load_model(xgb_path)
        if lgb_path and Path(lgb_path).exists():
            p.lgb_b = lgb_lib.Booster(model_file=lgb_path)

        with open(paths["model_b_calibrator"],  "rb") as f: p.iso_b     = pickle.load(f)
        with open(paths["model_b_features"])         as f: p.feat_b    = json.load(f)
        with open(paths["model_b_medians"])          as f: p.medians_b = json.load(f)
        p.best_b = paths.get("model_b_best", "XGBoost")

        # Sub-models
        from src.dixon_coles import DixonColesEnsemble
        from src.elo import EloRatingSystem

        dc_path  = paths.get("dc_path",      "models/v4/dixon_coles.pkl")
        elo_path = paths.get("elo_path",     "models/v4/elo.pkl")
        ref_path = paths.get("referee_path", "models/v4/referee_model.pkl")

        if Path(dc_path).exists():
            p.dc = DixonColesEnsemble.load(dc_path)
        if Path(elo_path).exists():
            p.elo = EloRatingSystem.load(elo_path)
        if Path(ref_path).exists():
            with open(ref_path, "rb") as f:
                p.ref_model = pickle.load(f)

        source = mega_path or (dataset_path() if standard else paths.get("mega_dataset"))
        if not source or not Path(source).is_file():
            raise FileNotFoundError(f"Match history unavailable: {source}. Restore the dataset or check the manifest.")
        p.mega_df = pd.read_parquet(source)
        p.mega_df["Date"] = pd.to_datetime(p.mega_df["Date"])
        if p.mega_df.empty:
            raise ValueError(f"No matches in {source}.")
        p.history = MatchHistory(p.mega_df)
        print(f"  Dataset up to: {p.data_freshness().date()}", file=sys.stderr)
        return p

    def data_freshness(self) -> Optional[pd.Timestamp]:
        if self.mega_df is None or self.mega_df.empty:
            return None
        return self.mega_df["Date"].max()

    def _get_team_form(self, team_name: str, as_home: bool, match_date=None) -> Dict[str, float]:
        from src.utils import resolve_team_name

        team = resolve_team_name(team_name, list(self.history.teams))
        if not team:
            return {}
        day = match_date if match_date is not None else pd.Timestamp.today().normalize()
        form = self.history.form(team, day)
        days = form.get("days_since_last")
        if days is not None and days > 7:
            print(f"  Last result for {team} was {days} days before the fixture.", file=sys.stderr)
        prefix = "home_" if as_home else "away_"
        return {prefix + name: value for name, value in form.items()}

    # ── Core predict ──────────────────────────────────────────────────────────

    def predict(
        self,
        home_team: str,
        away_team: str,
        b365h:     float,
        b365d:     float,
        b365a:     float,
        league:    str           = "",
        referee:   Optional[str] = None,
        match_date: Optional[str] = None,
    ) -> Dict:
        import xgboost as xgb_lib

        if not all(np.isfinite(o) and o > 1 for o in (b365h, b365d, b365a)):
            raise ValueError("Decimal odds must be finite and greater than 1.")
        day = pd.Timestamp(match_date or pd.Timestamp.today()).normalize()
        log_h, log_d, log_a = np.log([b365h, b365d, b365a])

        row_a = {
            "log_home_win_odds": log_h,
            "log_draw_odds":     log_d,
            "log_away_win_odds": log_a,
        }
        xa     = np.array([[row_a.get(f, self.medians_a.get(f, 0.0)) for f in self.feat_a]], dtype=np.float32)
        xa_s   = self.scaler_a.transform(xa)
        pa_raw = self.lr_a.predict_proba(xa_s)[0, 1]
        pa_cal = float(np.clip(self.iso_a.predict([pa_raw])[0], 0.01, 0.99))

        # Market implied (direct, for reference)
        total          = (1/b365h) + (1/b365d) + (1/b365a)
        market_implied = float((1/b365d) / total) if total > 0 else self.global_draw_rate

        # ── Model B: fundamentals ─────────────────────────────────────────────
        row_b = self.history.league_features(league, day)
        row_b.update(self._get_team_form(home_team, as_home=True, match_date=day))
        row_b.update(self._get_team_form(away_team, as_home=False, match_date=day))

        match_row = pd.DataFrame([{
            "HomeTeam": home_team,
            "AwayTeam": away_team,
            "league":   league,
            "Date":     day,
            "B365H": b365h, "B365D": b365d, "B365A": b365a,
        }])
        if referee:
            match_row["Referee"] = referee

        dc_prob  = self.global_draw_rate
        elo_prob = self.global_draw_rate
        ref_adj  = 1.0

        if self.dc is not None:
            dc_prob = float(np.clip(self.dc.predict_draw(match_row)[0], 0.01, 0.99))
        if self.elo is not None:
            elo_prob = float(np.clip(self.elo.predict_draw(match_row)[0], 0.01, 0.99))
        if self.ref_model is not None and referee:
            ref_adj = float(np.clip(self.ref_model.predict_draw_adjustment(match_row)[0], 0.5, 2.0))

        row_b["dc_draw_prob"]  = dc_prob
        row_b["elo_draw_prob"] = elo_prob
        row_b["referee_adj"]   = ref_adj

        xb = np.array([[row_b.get(f, self.medians_b.get(f, 0.0)) for f in self.feat_b]], dtype=np.float32)

        if self.best_b == "LightGBM" and self.lgb_b is not None:
            pb_raw = float(self.lgb_b.predict(xb)[0])
        elif self.best_b == "XGBoost" and self.xgb_b is not None:
            dmat   = xgb_lib.DMatrix(xb, feature_names=self.feat_b)
            pb_raw = float(self.xgb_b.predict(dmat)[0])
        else:
            raise FileNotFoundError(f"Model B is unavailable: {self.best_b}")

        pb_cal = float(np.clip(self.iso_b.predict([pb_raw])[0], 0.01, 0.99))

        # ── Inverted Edge ─────────────────────────────────────────────────────
        inverted_edge = pa_cal - pb_cal

        # ── Bet rating ────────────────────────────────────────────────────────
        if inverted_edge >= self.STRONG_VALUE_EDGE:
            rating      = "STRONG VALUE"
            rating_icon = "★★★"
        elif inverted_edge >= self.VALUE_EDGE:
            rating      = "VALUE"
            rating_icon = "★★"
        elif inverted_edge >= self.MARGINAL_EDGE:
            rating      = "MARGINAL"
            rating_icon = "★"
        else:
            rating      = "PASS"
            rating_icon = "—"

        return {
            "home_team":      home_team,
            "away_team":      away_team,
            "league":         league,
            "model_a_prob":   round(pa_cal, 4),
            "market_implied": round(market_implied, 4),
            "model_b_prob":   round(pb_cal, 4),
            "dc_draw_prob":   round(dc_prob, 4),
            "elo_draw_prob":  round(elo_prob, 4),
            "referee_adj":    round(ref_adj, 4),
            "inverted_edge":  round(inverted_edge, 4),
            "edge_pct":       round(inverted_edge * 100, 2),
            "rating":         rating,
            "rating_icon":    rating_icon,
            "b365h":          b365h,
            "b365d":          b365d,
            "b365a":          b365a,
        }

    @staticmethod
    def print_result(r: Dict, wide: bool = True) -> None:
        w   = 60 if wide else 50
        bar = "═" * w

        if r["inverted_edge"] >= 0.05:   edge_str = f"  ← STRONG VALUE {r['rating_icon']}"
        elif r["inverted_edge"] >= 0.03: edge_str = f"  ← VALUE {r['rating_icon']}"
        elif r["inverted_edge"] >= 0.01: edge_str = f"  ← MARGINAL {r['rating_icon']}"
        else:                            edge_str = "  ← PASS"

        print(f"\n{bar}")
        print(f"  {r['home_team']} vs {r['away_team']}"
              + (f"  [{r['league']}]" if r["league"] else ""))
        print(bar)
        print(f"  ODDS: Home {r['b365h']}  |  Draw {r['b365d']}  |  Away {r['b365a']}")
        print(f"  B365 implied FT draw prob: {r['market_implied']:.1%}  (FT odds proxy)")
        print()
        print(f"  ┌─ MODEL A — Market Estimate ───────────────────────┐")
        print(f"  │  P(HT draw) = {r['model_a_prob']:.1%}  (logistic on B365 log-odds)    │")
        print(f"  └────────────────────────────────────────────────────┘")
        print()
        print(f"  ┌─ MODEL B — Fundamentals Estimate ─────────────────┐")
        print(f"  │  P(HT draw) = {r['model_b_prob']:.1%}  (team stats only — NO odds)    │")
        print(f"  │                                                    │")
        print(f"  │  Components:                                       │")
        print(f"  │    Dixon-Coles:  {r['dc_draw_prob']:.1%}  (Poisson attack/defence)    │")
        print(f"  │    Elo ratings:  {r['elo_draw_prob']:.1%}  (rolling team strength)    │")
        print(f"  │    Referee adj: ×{r['referee_adj']:.3f}  (draw-rate multiplier)       │")
        print(f"  └────────────────────────────────────────────────────┘")
        print()

        edge_bar = ("█" * min(int(abs(r["inverted_edge"]) * 200), 30)).ljust(30)
        sign     = "+" if r["inverted_edge"] > 0 else ""
        print(f"  INVERTED EDGE (A − B): {sign}{r['edge_pct']:.2f}%{edge_str}")
        print(f"  [{edge_bar}]  Market {r['model_a_prob']:.1%} vs Fundamentals {r['model_b_prob']:.1%}")
        print()
        print(f"  BET RATING: {r['rating']} {r['rating_icon']}")

        print(bar)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="V4 Half-Time Draw Predictor — Two-Model Architecture",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/predict_v4.py 'Everton' 'Man United' --odds 3.70/3.75/1.91
  python src/predict_v4.py 'Alaves' 'Girona' --odds 2.30/3.00/3.50 --league SP1
  python src/predict_v4.py 'LA Galaxy' 'NYCFC' --odds 2.25/3.60/2.80 --league USA_MLS
  python src/predict_v4.py 'Leeds' 'Sheffield Utd' --b365h 2.2 --b365d 3.3 --b365a 3.6
        """
    )
    parser.add_argument("home",     help="Home team name")
    parser.add_argument("away",     help="Away team name")

    # Convenience: single slash-separated odds string
    parser.add_argument("--odds",   default=None,
                        help="Odds as Home/Draw/Away (e.g. 3.70/3.75/1.91)")

    # Legacy individual flags
    parser.add_argument("--b365h",  type=float, default=None, help="B365 home win odds")
    parser.add_argument("--b365d",  type=float, default=None, help="B365 draw odds")
    parser.add_argument("--b365a",  type=float, default=None, help="B365 away win odds")

    parser.add_argument("--league",  default="",  help="League code (e.g. E0, SP1, USA_MLS)")
    parser.add_argument("--referee", default=None, help="Referee name (optional)")
    parser.add_argument("--paths",   default="models/v4/v4_paths.json",
                        help="Paths manifest file (default: models/v4/v4_paths.json)")
    parser.add_argument("--json",    action="store_true",
                        help="Output result as JSON instead of pretty-print")
    args = parser.parse_args()

    # Parse odds
    if args.odds:
        parts = args.odds.split("/")
        if len(parts) != 3:
            parser.error("--odds must be in format H/D/A (e.g. 3.70/3.75/1.91)")
        try:
            b365h, b365d, b365a = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            parser.error("--odds values must be numeric")
    elif args.b365h and args.b365d and args.b365a:
        b365h, b365d, b365a = args.b365h, args.b365d, args.b365a
    else:
        parser.error("Provide odds via --odds H/D/A  OR  --b365h X --b365d X --b365a X")

    if not all(np.isfinite(o) and o > 1 for o in (b365h, b365d, b365a)):
        parser.error("Decimal odds must be finite and greater than 1.")
    print("Loading V4 predictor...", file=sys.stderr)
    predictor = V4Predictor.load(paths_file=args.paths)

    result = predictor.predict(
        home_team = args.home,
        away_team = args.away,
        b365h     = b365h,
        b365d     = b365d,
        b365a     = b365a,
        league    = args.league,
        referee   = args.referee,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        V4Predictor.print_result(result)


if __name__ == "__main__":
    main()
