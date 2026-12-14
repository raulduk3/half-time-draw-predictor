"""Import-safe calculations used by the V4 training script."""

import numpy as np
import pandas as pd

TARGET = "y_ht_draw"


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
