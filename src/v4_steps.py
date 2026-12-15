"""Import-safe calculations used by the V4 training script."""

import lightgbm as lgb
import xgboost as xgb
import optuna
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

from src.features import XG_ROLLING_FEATURES
from src.dixon_coles import DixonColesEnsemble
from src.elo import EloRatingSystem, tune_k_factor
from src.referee_model import RefereeModel

TARGET = "y_ht_draw"
MODEL_A_FEATURES = [
    "log_home_win_odds", "log_draw_odds", "log_away_win_odds",
    # Pinnacle log-odds (sharpest book, lowest vig)
    "log_ps_home", "log_ps_draw", "log_ps_away",
    # Market average log-odds (consensus across books)
    "log_avg_home", "log_avg_draw", "log_avg_away",
    # Multi-book disagreement signal
    "odds_spread_draw",
]
ODDS_KEYWORDS    = ["odds", "PSC", "MaxC", "AvgC", "BFEC", "log_ps_", "log_avg_", "odds_spread"]
# Raw odds columns to exclude from Model B candidate features
RAW_ODDS_COLS    = {
    "B365H", "B365D", "B365A", "PSH", "PSD", "PSA",
    "MaxH", "MaxD", "MaxA", "AvgH", "AvgD", "AvgA",
    "BWH", "BWD", "BWA", "IWH", "IWD", "IWA", "WHH", "WHD", "WHA",
}
EXCLUDE_COLS     = {
    "Date", "HomeTeam", "AwayTeam", "HTHG", "HTAG", "FTHG", "FTAG",
    "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
    "league", "season", "country", "league_tier", "league_name",
    TARGET, "ft_only", "Referee",
} | RAW_ODDS_COLS
COVERAGE_THRESHOLD = 0.55


def clean_training_rows(df, today, target=TARGET):
    df = df[df["Date"] <= today].copy()
    df = df.dropna(subset=[target, "B365H", "B365D", "B365A"]).copy()
    df = df[~df["ft_only"].astype(str).isin(["True", "1"])].copy()
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def engineer_market_features(df):
    # B365 log-odds (always available)
    for col, src in [("log_home_win_odds", "B365H"), ("log_draw_odds", "B365D"), ("log_away_win_odds", "B365A")]:
        if col not in df.columns and src in df.columns:
            df[col] = np.log(df[src].clip(lower=1.01))

    # Pinnacle log-odds
    for col, src in [("log_ps_home", "PSH"), ("log_ps_draw", "PSD"), ("log_ps_away", "PSA")]:
        if src in df.columns:
            df[col] = np.log(df[src].clip(lower=1.01))

    # Market average log-odds
    for col, src in [("log_avg_home", "AvgH"), ("log_avg_draw", "AvgD"), ("log_avg_away", "AvgA")]:
        if src in df.columns:
            df[col] = np.log(df[src].clip(lower=1.01))

    # Multi-book disagreement: spread between max and min draw odds across available books
    draw_cols = [c for c in ["B365D", "PSD", "BWD", "IWD", "WHD"] if c in df.columns]
    if len(draw_cols) >= 2:
        draw_matrix = df[draw_cols]
        df["odds_spread_draw"] = draw_matrix.max(axis=1) - draw_matrix.min(axis=1)
        print(f"    odds_spread_draw: computed from {len(draw_cols)} books ({draw_cols})")
    return df


def tune_elo(train_df):
    print("\n  [4a] Tuning Elo K-factor (replay_and_predict, no look-ahead)...")
    k_res  = tune_k_factor(train_df, k_values=[8, 12, 16, 20, 24, 32, 40],
                            train_frac=0.70, val_frac=0.30)
    best_k = int(k_res["best_k"])
    print(f"    → Using K = {best_k}")
    return k_res, best_k


def tune_decay(train_df):
    print("\n  [4b] Tuning Dixon-Coles xi on inner train split...")
    XI_CANDIDATES = [0.001, 0.002, 0.003, 0.005, 0.007]

    # Inner split: first 70% of train for xi fitting, last 30% for xi evaluation
    n_xi_tr  = int(len(train_df) * 0.70)
    xi_tr_df = train_df.iloc[:n_xi_tr].copy()
    xi_va_df = train_df.iloc[n_xi_tr:].copy()
    xi_y_va  = (xi_va_df["HTHG"] == xi_va_df["HTAG"]).astype(float).values

    best_xi, best_xi_auc = XI_CANDIDATES[1], 0.0  # default 0.002
    for xi in XI_CANDIDATES:
        dc_xi = DixonColesEnsemble(xi=xi)
        dc_xi.fit(xi_tr_df, ft_only_leagues=["USA_MLS", "MEX_LigaMX"])
        xi_preds = dc_xi.predict_draw(xi_va_df)
        valid_xi = np.isfinite(xi_preds) & (xi_preds > 0)
        if valid_xi.sum() > 10 and len(set(xi_y_va[valid_xi])) > 1:
            xi_auc = roc_auc_score(xi_y_va[valid_xi], xi_preds[valid_xi])
        else:
            xi_auc = 0.0
        print(f"    xi={xi:.3f} → val AUC = {xi_auc:.4f}")
        if xi_auc > best_xi_auc:
            best_xi_auc = xi_auc
            best_xi     = xi
    print(f"    → Using xi = {best_xi}")
    return best_xi


def fit_team_features(train_df, best_k, best_xi):
    print("\n  [4c] Building leakage-free DC training features (60/40 split)...")
    n_dc_split     = int(len(train_df) * 0.60)
    dc_early_tr    = train_df.iloc[:n_dc_split].copy()
    dc_early_hold  = train_df.iloc[n_dc_split:].copy()

    dc_early = DixonColesEnsemble(xi=best_xi)
    dc_early.fit(dc_early_tr, ft_only_leagues=["USA_MLS", "MEX_LigaMX"])

    train_dc_preds = np.zeros(len(train_df))
    for i in range(n_dc_split):
        row    = train_df.iloc[i]
        league = row.get("league", None)
        if league and league in dc_early.league_models_:
            train_dc_preds[i] = dc_early.league_models_[league].train_draw_rate_
        else:
            train_dc_preds[i] = dc_early.global_draw_rate_
    holdout_dc = dc_early.predict_draw(dc_early_hold)
    train_dc_preds[n_dc_split:] = holdout_dc
    train_dc_preds = np.clip(train_dc_preds, 0.01, 0.99)
    del dc_early  # free memory

    print("\n  [4d] Fitting final DC on full training data...")
    dc = DixonColesEnsemble(xi=best_xi)
    dc.fit(train_df, ft_only_leagues=["USA_MLS", "MEX_LigaMX"])
    print(f"    Dixon-Coles: fitted on {len(train_df):,} training rows  xi={best_xi}")

    print("\n  [4e] Fitting Elo and building leakage-free training features...")
    elo = EloRatingSystem(k=best_k, home_adv=50)
    elo.fit(train_df)

    elo.ratings_ = {}
    elo.history_ = {}
    train_elo_preds = np.clip(elo.replay_and_predict(train_df), 0.01, 0.99)
    print(f"    Elo: K={best_k}  leakage-free training features generated")

    ref_model = RefereeModel()
    ref_model.fit(train_df)
    print(f"    Referee model: fitted")
    return dc, elo, ref_model, train_dc_preds, train_elo_preds


def add_model_b_extra(split_df: pd.DataFrame, dc, elo, ref_model,
                      precomputed_dc: np.ndarray = None,
                      precomputed_elo: np.ndarray = None) -> pd.DataFrame:
    out = split_df.copy()
    # DC
    if precomputed_dc is not None:
        out["dc_draw_prob"] = precomputed_dc
    else:
        try:
            out["dc_draw_prob"] = np.clip(dc.predict_draw(split_df), 0.01, 0.99)
        except Exception as e:
            print(f"    DC fallback ({e})")
            out["dc_draw_prob"] = 0.42
    # Elo
    if precomputed_elo is not None:
        out["elo_draw_prob"] = precomputed_elo
    else:
        try:
            out["elo_draw_prob"] = np.clip(elo.predict_draw(split_df), 0.01, 0.99)
        except Exception as e:
            print(f"    Elo fallback ({e})")
            out["elo_draw_prob"] = 0.42
    # Referee
    try:
        out["referee_adj"] = np.clip(ref_model.predict_draw_adjustment(split_df), 0.5, 2.0)
    except Exception:
        out["referee_adj"] = 1.0
    return out


def select_model_b_features(df):
    candidate_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    coverage       = {c: df[c].notna().mean() for c in candidate_cols}
    odds_features  = [c for c in candidate_cols if any(k in c for k in ODDS_KEYWORDS)]
    non_odds_cands = [c for c in candidate_cols if c not in odds_features]
    model_b_base   = [c for c in non_odds_cands if coverage.get(c, 0) >= COVERAGE_THRESHOLD]

    print(f"    Candidate columns: {len(candidate_cols)}")
    print(f"    Odds features: {len(odds_features)}")
    print(f"    Model B base features: {len(model_b_base)} (coverage ≥ {COVERAGE_THRESHOLD:.0%})")

    # VALIDATION 2: Leakage check
    print("\n  ── VALIDATION 2: Leakage check (no odds in Model B) ──")
    for f in model_b_base:
        if any(k in f for k in ODDS_KEYWORDS):
            raise ValueError(f"ODDS LEAK DETECTED in Model B: '{f}'")
    print(f"  ✓ PASS: All {len(model_b_base)} Model B features verified odds-free")
    return model_b_base


def assemble_model_b_features(df, model_b_base):
    xg_in_data = [f for f in XG_ROLLING_FEATURES if f in df.columns]
    xg_extra   = [f for f in xg_in_data if f not in model_b_base]  # avoid duplicates
    if xg_extra:
        print(f"    xG features added to Model B: {xg_extra}")
    model_b_features = model_b_base + xg_extra + ["dc_draw_prob", "elo_draw_prob", "referee_adj"]
    print(f"    Model B final feature count: {len(model_b_features)}")
    print(f"      ({len(model_b_base)} rolling stats + {len(xg_extra)} xG features"
          f" + dc_draw_prob + elo_draw_prob + referee_adj)")
    return model_b_features


def split_rows(df):
    n = len(df)
    t = int(n * 0.70)
    v = int(n * 0.85)

    train_df = df.iloc[:t].copy()
    val_df   = df.iloc[t:v].copy()
    test_df  = df.iloc[v:].copy()
    return train_df, val_df, test_df


def select_market_features(train_df, candidates):
    active_a_features = [f for f in candidates if f in train_df.columns and train_df[f].notna().mean() > 0.10]
    print(f"    Model A features (active): {len(active_a_features)} of {len(candidates)}")
    for f in active_a_features:
        cov = train_df[f].notna().mean()
        print(f"      {f}: {cov:.0%} coverage")
    return active_a_features


def training_medians(train_df, market_features, model_b_features):
    train_medians_a = {c: float(train_df[c].median()) for c in market_features}
    # xG features default to 0.0 median when entirely missing (pre-merge datasets)
    train_medians_b = {
        c: (float(train_df[c].median()) if c in train_df.columns and train_df[c].notna().any() else 0.0)
        for c in model_b_features
    }
    return train_medians_a, train_medians_b


def build_X(split_df: pd.DataFrame, features: list, medians: dict) -> np.ndarray:
    X = np.zeros((len(split_df), len(features)), dtype=np.float32)
    for j, col in enumerate(features):
        vals = pd.to_numeric(split_df[col], errors="coerce").values if col in split_df.columns else np.full(len(split_df), np.nan)
        X[:, j] = np.where(np.isfinite(vals), vals, medians.get(col, 0.0))
    return X


def scale_market(Xa_tr, Xa_va, Xa_te):
    scaler_a = StandardScaler()
    Xa_tr_s  = scaler_a.fit_transform(Xa_tr)
    Xa_va_s  = scaler_a.transform(Xa_va)
    Xa_te_s  = scaler_a.transform(Xa_te)
    return scaler_a, Xa_tr_s, Xa_va_s, Xa_te_s


def normalized_draw_prob(df_s: pd.DataFrame) -> np.ndarray:
    h = pd.to_numeric(df_s["B365H"], errors="coerce").values
    d = pd.to_numeric(df_s["B365D"], errors="coerce").values
    a = pd.to_numeric(df_s["B365A"], errors="coerce").values
    with np.errstate(divide="ignore", invalid="ignore"):
        total = (1/h) + (1/d) + (1/a)
        prob  = (1/d) / total
    return prob


def scores(labels, probabilities):
    return roc_auc_score(labels, probabilities), brier_score_loss(labels, probabilities)


def market_scores(test_df, y_test):
    mkt_test_raw = normalized_draw_prob(test_df)
    valid_m = np.isfinite(mkt_test_raw) & (mkt_test_raw > 0)
    auc, brier = scores(y_test[valid_m], mkt_test_raw[valid_m])
    return mkt_test_raw, valid_m, auc, brier


def fit_market(Xa_tr_s, y_train):
    lr_a = LogisticRegression(C=0.1, max_iter=2000, random_state=42, solver="lbfgs")
    lr_a.fit(Xa_tr_s, y_train)
    return lr_a


def calibrate(validation, y_val, test):
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(validation, y_val)
    calibrated = np.clip(calibrator.predict(test), 0.01, 0.99)
    return calibrator, calibrated


def edge(pa_te_cal, pb_b_te_cal):
    return pa_te_cal - pb_b_te_cal


def constant_forecast(y_train, y_test):
    return np.full(len(y_test), y_train.mean())


def fit_xgboost(Xb_tr, Xb_va, Xb_te, y_train, y_val, y_test, model_b_features):
    dtrain_b = xgb.DMatrix(Xb_tr, label=y_train, feature_names=model_b_features)
    dval_b   = xgb.DMatrix(Xb_va, label=y_val,   feature_names=model_b_features)
    dtest_b  = xgb.DMatrix(Xb_te, label=y_test,  feature_names=model_b_features)

    def xgb_b_objective(trial):
        params = {
            "objective":        "binary:logistic",
            "eval_metric":      "auc",
            "tree_method":      "hist",
            "max_depth":        trial.suggest_int("max_depth", 3, 7),
            "eta":              trial.suggest_float("eta", 0.01, 0.2, log=True),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 20, 200),
            "gamma":            trial.suggest_float("gamma", 0.0, 5.0),
            "alpha":            trial.suggest_float("alpha", 0.0, 5.0),
            "lambda":           trial.suggest_float("lambda", 1.0, 15.0),
            "n_jobs":           -1,
            "seed":             42,
            "verbosity":        0,
        }
        bst = xgb.train(
            params, dtrain_b, num_boost_round=500,
            evals=[(dval_b, "val")], early_stopping_rounds=30,
            verbose_eval=False,
        )
        return roc_auc_score(y_val, bst.predict(dval_b))

    study_b = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study_b.optimize(xgb_b_objective, n_trials=30, show_progress_bar=True)

    print(f"    Best val AUC: {study_b.best_value:.4f}")
    print(f"    Best params:  {study_b.best_params}")

    best_params_b = {
        "objective": "binary:logistic", "eval_metric": "auc",
        "tree_method": "hist", "n_jobs": -1, "seed": 42, "verbosity": 0,
        **study_b.best_params,
    }
    xgb_b = xgb.train(
        best_params_b, dtrain_b, num_boost_round=1000,
        evals=[(dval_b, "val")], early_stopping_rounds=30,
        verbose_eval=False,
    )
    print(f"    XGB best iteration: {xgb_b.best_iteration}")

    pb_xgb_tr = xgb_b.predict(dtrain_b)
    pb_xgb_va = xgb_b.predict(dval_b)
    pb_xgb_te = xgb_b.predict(dtest_b)
    return study_b, xgb_b, pb_xgb_tr, pb_xgb_va, pb_xgb_te


def fit_lightgbm(Xb_tr, Xb_va, Xb_te, y_train, y_val, model_b_features):
    lgb_tr_b = lgb.Dataset(Xb_tr, label=y_train, feature_name=model_b_features)
    lgb_va_b = lgb.Dataset(Xb_va, label=y_val,   reference=lgb_tr_b)

    lgb_params_b = {
        "objective":         "binary",
        "metric":            "auc",
        "boosting_type":     "gbdt",
        "learning_rate":     0.05,
        "num_leaves":        31,
        "max_depth":         6,
        "min_child_samples": 100,
        "subsample":         0.8,
        "colsample_bytree":  0.8,
        "reg_alpha":         0.5,
        "reg_lambda":        2.0,
        "random_state":      42,
        "verbose":           -1,
        "n_jobs":            -1,
    }
    lgb_b = lgb.train(
        lgb_params_b, lgb_tr_b, num_boost_round=1000, valid_sets=[lgb_va_b],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
    )

    pb_lgb_tr = lgb_b.predict(Xb_tr)
    pb_lgb_va = lgb_b.predict(Xb_va)
    pb_lgb_te = lgb_b.predict(Xb_te)
    return lgb_b, pb_lgb_tr, pb_lgb_va, pb_lgb_te


def select_model_b(b_lgb_va_auc, b_xgb_va_auc, pb_lgb_va, pb_xgb_va, pb_lgb_te, pb_xgb_te):
    if b_lgb_va_auc >= b_xgb_va_auc:
        best_b_name  = "LightGBM"
        pb_b_va      = pb_lgb_va
        pb_b_te      = pb_lgb_te
        print(f"    → Using LightGBM (val AUC {b_lgb_va_auc:.4f} ≥ XGB {b_xgb_va_auc:.4f})")
    else:
        best_b_name  = "XGBoost"
        pb_b_va      = pb_xgb_va
        pb_b_te      = pb_xgb_te
        print(f"    → Using XGBoost (val AUC {b_xgb_va_auc:.4f} > LGB {b_lgb_va_auc:.4f})")
    return best_b_name, pb_b_va, pb_b_te
