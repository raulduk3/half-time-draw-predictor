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


def settle(rows, forecast):
    """Keep decisions fixed in the lower-payout scenario. Exclude unsettled matches."""
    if rows.event_id.isna().any() or rows.event_id.duplicated().any():
        raise ValueError("Require unique event identifiers")
    prices = rows.ht_draw_pinnacle
    stake = stakes(rows[forecast], prices)
    half = rows[["HTHG", "HTAG"]]
    complete = (np.isfinite(half) & (half >= 0) & (half % 1 == 0)).all(axis=1)
    result = rows[["event_id", "commence_time", "ht_draw_pinnacle"]].copy()
    result["forecast"] = rows[forecast]
    result["stake"] = stake
    result["draw"] = rows.HTHG.eq(rows.HTAG)
    result["net"] = stake * np.where(result.draw, prices - 1, -1.)
    result["stress"] = stake * np.where(result.draw, (prices - 1) * .98, -1.)
    return result.loc[complete].reset_index(drop=True)


def daily(ledger):
    """Settle one UTC kickoff date together so fixture order cannot change drawdown."""
    date = pd.to_datetime(ledger.commence_time, utc=True).dt.normalize()
    if date.isna().any():
        raise ValueError("Missing kickoff")
    return ledger.groupby(date, sort=True)[["stake", "net", "stress"]].sum()


def totals(days, indices):
    amounts = days.stake.to_numpy()[indices].sum(axis=1)
    curve = days.net.to_numpy()[indices].cumsum(axis=1)
    net = curve[:, -1]
    high = np.maximum.accumulate(np.maximum(curve, 0), axis=1)
    return {
        "stake": amounts,
        "net": net,
        "return": np.divide(net, amounts, out=np.full(len(indices), np.nan), where=amounts > 0),
        "drawdown": (high - curve).max(axis=1),
        "stress": days.stress.to_numpy()[indices].sum(axis=1),
    }


def paired(ledgers, draws=None, *, repeats=2000, seed=42):
    """Bootstrap entire dates, with the same ordered blocks for every forecast."""
    reference = ledgers["Market"]
    if reference.empty:
        raise ValueError("No settled fixtures")
    n = len(daily(reference))
    if draws is None:
        draws = np.random.default_rng(seed).integers(0, n, size=(repeats, n))
    indices = np.vstack([np.arange(n), draws])
    stats = {}
    for name, ledger in ledgers.items():
        keys = ["event_id", "commence_time"]
        if not ledger[keys].equals(reference[keys]):
            raise ValueError("Unpaired dates or events")
        stats[name] = totals(daily(ledger), indices)
    for values in stats.values():
        for key in ("net", "return"):
            values[key + "_delta"] = values[key] - stats["Market"][key]
    return {name: {k: interval(v) for k, v in values.items()} for name, values in stats.items()}
