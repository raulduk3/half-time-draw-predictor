"""Offline replay at verified half-time draw prices. All stakes are hypothetical units."""

import numpy as np
import pandas as pd

from src.evaluate import interval


def stakes(probabilities, draw_prices):
    p = np.asarray(probabilities, dtype=float)
    prices = np.asarray(draw_prices, dtype=float)
    if p.shape != prices.shape or p.ndim != 1:
        raise ValueError("Supply a probability and a price for each match")
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid probability")
    if not (np.isfinite(prices) & (prices > 1)).all():
        raise ValueError("Invalid half-time draw price")
    return (p * prices > 1).astype(int)
