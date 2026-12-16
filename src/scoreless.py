"""Forecast a 0–0 half separately from other half-time draws."""

from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.backtest import stakes
from src.evaluate import fit_market
from src.experiments import KEY

UNDER = "Under_HT_0_5"
OVER = "Over_HT_0_5"


def target(scores):
    half = scores[["HTHG", "HTAG"]].to_numpy(float)
    if not (np.isfinite(half) & (half >= 0) & (half % 1 == 0)).all():
        raise ValueError("Require two complete half-time scores")
    return (half == 0).all(axis=1).astype(int)
