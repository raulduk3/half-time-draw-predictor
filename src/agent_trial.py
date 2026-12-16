"""One paper unit on every Stage 3 A selection. The agent may only remove bets."""

from collections import Counter
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

from src.prematch import candidate_a, draw_probability, instant

ROOT = Path("data/processed/daily_trial")
START = datetime(2026, 12, 16, tzinfo=UTC)
AGE = timedelta(minutes=15)


def baseline(ht, ft):
    p = draw_probability(ht)
    a = candidate_a(ft)
    return {"stage3_a": a, "market": p, "price": ht[1], "break_even": 1 / ht[1],
            "gross_edge": a * ht[1] - 1, "selected": a * ht[1] > 1}


def rank(games):
    """Freeze all selections, including those outside the displayed shortlist."""
    counts = Counter(g["id"] for g in games)
    if any(n != 1 for n in counts.values()):
        raise ValueError("Duplicate event")
    return sorted(games, key=lambda g: (-g["gross_edge"], g["id"]))


def comparison(rows):
    """Compare both rules on identical fixtures. Bootstrap whole dates, including passes."""
    if not rows:
        return {"settled": 0, "verdict": "No settled Stage 3 A selections"}
    import numpy as np
    import pandas as pd
    from src import backtest

    f = pd.DataFrame(rows)
    if (not f.id.is_unique or not f.action.isin(["keep", "reject"]).all()
            or not f.draw.isin([True, False]).all() or not np.isfinite(f.price).all()
            or not f.price.gt(1).all()):
        raise ValueError("Invalid paired ledger")
    base = f.assign(event_id=f.id, commence_time=f.kickoff, stake=1,
                    net=np.where(f.draw, f.price - 1, -1.),
                    stress=np.where(f.draw, (f.price - 1) * .98, -1.))
    ai = base.copy()
    ai.loc[f.action.eq("reject"), ["stake", "net", "stress"]] = 0
    stats = backtest.paired({"Market": base, "Agent": ai})["Agent"]
    change = stats["net_delta"]
    days = len(backtest.daily(base))
    clear = days > 1 and min(change.low, stats["stress"].low, stats["net"].low) > 0
    return {"settled": len(f), "dates": days, "kept": int(ai.stake.sum()),
            "rejected": int(f.action.eq("reject").sum()),
            "rejected_winners": int((f.draw & f.action.eq("reject")).sum()),
            "stage3_net": float(base.net.sum()), "agent_net": float(ai.net.sum()),
            "stage3_stress": float(base.stress.sum()), "agent_stress": float(ai.stress.sum()),
            "difference": float(change.value),
            "intervals_95": {k: [float(stats[k].low), float(stats[k].high)] if days > 1 else None
                             for k in ("net", "stress", "net_delta")},
            "verdict": "Passed paper criteria" if clear else "No reliable improvement shown"}
